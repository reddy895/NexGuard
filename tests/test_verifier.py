import pytest

from ai_engine.accident_analysis.verifier import AccidentVerifier


def test_single_high_frame_never_confirms():
    verifier = AccidentVerifier(threshold=0.6, confirm_frames=3, cooldown_seconds=60)
    result = verifier.observe(0.0, 0.99, 0.99, 0.99, "possible_collision")
    assert result.confirmed is False
    assert result.reason == "need_2_more_frames"


def test_persistent_evidence_confirms_once_then_cooldown():
    verifier = AccidentVerifier(threshold=0.6, confirm_frames=3, cooldown_seconds=60)
    results = [verifier.observe(t, 0.9, 0.9, 0.9, "possible_collision") for t in (0.0, 0.1, 0.2)]
    assert results[-1].confirmed is True
    assert results[-1].reason == "persistent_evidence"

    later = [verifier.observe(t, 0.9, 0.9, 0.9, "possible_collision") for t in (1.0, 1.1, 1.2)]
    assert all(not r.confirmed for r in later)
    assert later[-1].reason == "cooldown_suppressed"


def test_resets_on_low_score():
    verifier = AccidentVerifier(threshold=0.6, confirm_frames=2)
    verifier.observe(0.0, 0.9, 0.9, 0.9)
    result = verifier.observe(0.1, 0.1, 0.1, 0.1)
    assert result.consecutive_confirmations == 0
    assert result.confirmed is False


def test_without_temporal_model_weights_are_renormalised():
    verifier = AccidentVerifier(threshold=0.6, confirm_frames=1)
    result = verifier.observe(0.0, None, 0.8, 0.4, "hard_braking")
    assert 0.4 <= result.score <= 0.8
    assert result.temporal_probability is None


def test_invalid_configuration_rejected():
    with pytest.raises(ValueError):
        AccidentVerifier(confirm_frames=0)
    with pytest.raises(ValueError):
        AccidentVerifier(threshold=1.5)
