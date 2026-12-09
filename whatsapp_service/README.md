# NexGuard WhatsApp Service

Local Node.js bridge between the NexGuard backend and WhatsApp Web. It sends a
text alert plus the incident snapshot, then reports the WhatsApp acknowledgement
back to the backend. The backend is the only caller; this service never receives
camera frames.

## Requirements

- Node.js 20 or newer.
- Google Chrome/Chromium installed locally.
- A phone with WhatsApp and an active internet connection for the QR pairing.

This uses the unofficial `whatsapp-web.js` automation library. WhatsApp does not
officially support it, so a dedicated number is strongly recommended. The
library can break when WhatsApp Web changes.

## Installation

```bash
cd whatsapp_service
npm install
```

`npm install` downloads a Chromium build by default. If Chrome is already
installed (for example at `/usr/bin/google-chrome`) and you want to skip that
download:

```bash
PUPPETEER_SKIP_DOWNLOAD=1 npm install
```

The current workspace uses the system Chrome through
`WHATSAPP_CHROME_PATH=/usr/bin/google-chrome`.

## Configuration

All variables live in the repository `.env` (see `.env.example`):

| Variable | Meaning |
| --- | --- |
| `WHATSAPP_DRY_RUN` | `true` accepts requests but sends nothing. Keep this on until the QR flow is verified. |
| `WHATSAPP_SERVICE_HOST` / `WHATSAPP_SERVICE_PORT` | HTTP bind address, default `127.0.0.1:8001`. |
| `WHATSAPP_API_KEY` | Shared secret checked against `X-API-Key`. |
| `WHATSAPP_TARGET_NUMBER` | Recipient in international format, digits only. |
| `WHATSAPP_CHROME_PATH` | Chrome binary used by Puppeteer. |
| `WHATSAPP_SESSION_DIR` | Persisted WhatsApp Web login, default `whatsapp_service/session`. |
| `WHATSAPP_ACK_TIMEOUT_MS` | How long to wait for a delivery acknowledgement. |
| `WHATSAPP_MAX_IMAGE_BYTES` | Maximum snapshot size, default 5 MiB. |

The target number and the API key are validated at startup. In live mode the
service refuses to start without a target number.

## First run and QR pairing

```bash
cp .env.example .env   # first time only; then edit the values
cd whatsapp_service
npm start
```

On the first live run a QR code is printed in the terminal. Scan it from the
target phone: WhatsApp -> Settings -> Linked devices -> Link a device. The
session is stored under `WHATSAPP_SESSION_DIR`; later restarts do not need a QR
code unless the phone logs the device out.

Open `http://127.0.0.1:8001/health` to see `ready`, `state` and whether a QR code
is pending. The HTTP server starts before the WhatsApp session is ready, so the
backend can start in parallel. Dispatch requests return `503` until `ready` is
true.

## HTTP API

`POST /dispatch` requires `X-API-Key` and multipart form data:

- `payload` - JSON string with at least `incident_id`, `camera_id`,
  `classification`, `confidence`, `timestamp`; optional `location`, `notes`.
- `snapshot` - optional JPEG/PNG file.

Example:

```bash
curl -sS -X POST http://127.0.0.1:8001/dispatch \
  -H "X-API-Key: $WHATSAPP_API_KEY" \
  -F 'payload={"incident_id":"NG-00001","camera_id":"CAM-01","classification":"accident","confidence":0.92,"timestamp":"2026-01-01T10:00:00+00:00","location":"Main junction"}' \
  -F 'snapshot=@storage/evidence/NG-00001/snapshot.jpg'
```

Response fields include `ok`, `status` (`delivered`, `accepted`, `dry_run`),
`message_id`, `ack` and `duplicate`. Messages are deduplicated by incident ID in
`session/dispatch_ledger.json`; a repeated request for an already-sent incident
returns `duplicate: true` without sending again.

`GET /health` is public. `GET /` reports the service version.

## Tests

```bash
npm test
```

The suite covers configuration, formatting, constant-time API-key checks, the
persisted deduplication ledger, multipart dispatch, size limits, acknowledgements
and the full dry-run HTTP path. It does not need a phone, a QR code or a live
WhatsApp session.

## Limitations

- The phone must remain online and linked; logging out invalidates the session.
- Delivery acknowledgement depends on the recipient being online. If
  `WHATSAPP_ACK_TIMEOUT_MS` expires, the backend records `accepted` with the
  message ID instead of waiting forever. Later acknowledgements are tracked in
  the local ledger and are visible in logs, but the backend does not poll them.
- WhatsApp compresses images; the backend evidence directory remains the
  authoritative original.
- Only one target number per service instance is supported.
- This is a local-only service: bind it to `127.0.0.1` and never expose it to a
  network.
