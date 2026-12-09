import requests

from ai_engine.inference.client import BackendClient
from ai_engine.incident import build_incident


class FakeResponse:
    def __init__(self, status_code, body=None):
        self.status_code = status_code
        self._body = body or {}
        self.text = str(self._body)

    def json(self):
        return self._body


class FakeSession:
    def __init__(self, responses):
        self.responses = list(responses)
        self.headers = {}
        self.calls = []
        self.closed = False

    def post(self, url, data=None, files=None, timeout=None):
        self.calls.append(("post", url, data, files))
        item = self.responses.pop(0)
        if isinstance(item, Exception):
            raise item
        return item

    def get(self, url, timeout=None):
        self.calls.append(("get", url, None, None))
        return self.responses.pop(0)

    def close(self):
        self.closed = True


def incident():
    return build_incident("NG-00001", "CAM-01", "Junction", 0.9, 0.9, 0.95, 0.7, "possible_collision")


def test_successful_submission():
    session = FakeSession([FakeResponse(201, {"incident_id": "NG-00001"})])
    client = BackendClient(session=session, api_key="key", retries=1, retry_backoff=0)
    result = client.submit_incident(incident())
    assert result["ok"] is True
    assert result["attempts"] == 1
    assert session.calls[0][1].endswith("/api/v1/incidents")


def test_duplicate_is_not_retried():
    session = FakeSession([FakeResponse(409, {"detail": "duplicate"})])
    client = BackendClient(session=session, retries=2, retry_backoff=0)
    result = client.submit_incident(incident())
    assert result["ok"] is False
    assert result["duplicate"] is True
    assert result["attempts"] == 1


def test_retries_connection_errors():
    session = FakeSession([requests.ConnectionError("down"), FakeResponse(201, {})])
    client = BackendClient(session=session, retries=2, retry_backoff=0)
    result = client.submit_incident(incident())
    assert result["ok"] is True
    assert result["attempts"] == 2


def test_gives_up_after_retries_without_raising():
    session = FakeSession([FakeResponse(500), FakeResponse(500), FakeResponse(500)])
    client = BackendClient(session=session, retries=2, retry_backoff=0)
    result = client.submit_incident(incident())
    assert result["ok"] is False
    assert result["attempts"] == 3


def test_client_error_not_retried():
    session = FakeSession([FakeResponse(401, {"detail": "bad key"})])
    client = BackendClient(session=session, retries=3, retry_backoff=0)
    result = client.submit_incident(incident())
    assert result["ok"] is False
    assert result["attempts"] == 1


def test_missing_snapshot_still_submits(tmp_path):
    session = FakeSession([FakeResponse(201, {})])
    client = BackendClient(session=session, retries=0, retry_backoff=0)
    result = client.submit_incident(incident(), tmp_path / "missing.jpg")
    assert result["ok"] is True
    assert session.calls[0][3] is None


def test_health_and_close():
    session = FakeSession([FakeResponse(200, {"status": "ok"})])
    client = BackendClient(session=session)
    assert client.health()["ok"] is True
    client.close()
    assert session.closed is True
