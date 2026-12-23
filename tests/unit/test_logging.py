"""M0 unit tests for app.logging (spec: tests/unit/test_logging.py)."""

from __future__ import annotations

import json
import logging
import uuid

import pytest

from app.logging import JsonFormatter, get_logger, setup_logging


def _capture_log_line(record_kwargs: dict[str, object]) -> str:
    """Format one record through JsonFormatter and return the JSON line."""
    record = logging.LogRecord(
        name="bank_compliance.test",
        level=logging.INFO,
        pathname=__file__,
        lineno=1,
        msg="test message",
        args=(),
        exc_info=None,
    )
    for key, value in record_kwargs.items():
        setattr(record, key, value)
    return JsonFormatter().format(record)


def test_output_is_valid_json_with_required_fields() -> None:
    line = _capture_log_line({"node": "guard", "event": "node_started"})
    payload = json.loads(line)
    assert payload["level"] == "INFO"
    assert payload["event"] == "node_started"
    assert payload["node"] == "guard"
    assert "ts" in payload


def test_ts_is_parseable_iso_format() -> None:
    from datetime import datetime

    payload = json.loads(_capture_log_line({"event": "x"}))
    datetime.fromisoformat(payload["ts"])  # raises if not ISO


def test_user_text_is_not_written() -> None:
    line = _capture_log_line(
        {
            "event": "answer_generated",
            "node": "answer",
            "user_text": "my phone is 0532 123 45 67",
        }
    )
    assert "0532" not in line
    assert "phone" not in line
    payload = json.loads(line)
    assert "user_text" not in payload


def test_user_text_in_event_field_becomes_invalid() -> None:
    line = _capture_log_line(
        {
            "event": "answer for my phone 0532 123 45 67",
            "node": "answer",
        }
    )
    payload = json.loads(line)
    assert "0532" not in line
    assert "phone" not in line
    assert payload["event"] == "invalid"
    assert payload["node"] == "answer"


def test_error_field_with_class_name_is_written_as_is() -> None:
    payload = json.loads(_capture_log_line({"error": "ValueError", "event": "provider_error"}))
    assert payload["error"] == "ValueError"
    assert payload["event"] == "provider_error"


@pytest.mark.parametrize(
    "code",
    [
        "GoogleModelNotFoundError",
        "ResourceExhausted",
        "DeadlineExceeded",
        "ServiceUnavailable",
        "TimeoutError",
    ],
)
def test_provider_error_codes_are_written_as_is(code: str) -> None:
    payload = json.loads(_capture_log_line({"error": code, "event": "provider_error"}))
    assert payload["error"] == code


@pytest.mark.parametrize(
    ("field", "leaky_value"),
    [
        ("request_id", "user 0532 123 45 67"),
        ("thread_id", "sk-test-secret-value-0123456789"),
        ("node", "answer for my phone"),
        ("event", "answer for my phone 0532 123 45 67"),
        ("error", "call failed api_key=AIzaSyTestSecretValue0123456789"),
        ("error", "invalid key lsv2_abcdefghijklmnopqrstuvwx"),
        ("duration_ms", "took 500 ms"),
    ],
)
def test_pii_and_secrets_in_every_emitted_field_are_replaced(field: str, leaky_value: str) -> None:
    extras = {field: leaky_value}
    if field != "event":
        extras["event"] = "provider_error"
    line = _capture_log_line(extras)
    payload = json.loads(line)
    for leak in ("0532", "sk-test", "AIzaSy", "lsv2_", "api_key", "phone", "took 500"):
        assert leak not in line
    assert payload[field] == "invalid"


def test_safe_id_fields_pass_through() -> None:
    request_id = str(uuid.uuid4())
    thread_id = str(uuid.uuid4())
    payload = json.loads(
        _capture_log_line(
            {
                "request_id": request_id,
                "thread_id": thread_id,
                "node": "answer_node",
                "event": "answer.started",
                "duration_ms": 12.5,
            }
        )
    )
    assert payload["request_id"] == request_id
    assert payload["thread_id"] == thread_id
    assert payload["node"] == "answer_node"
    assert payload["event"] == "answer.started"
    assert payload["duration_ms"] == 12.5


@pytest.mark.parametrize("field", ["event", "node", "error", "request_id"])
@pytest.mark.parametrize(
    "sensitive_value",
    ["05321234567", "sk-abc123", "hunter2", "ahmet"],
)
def test_sensitive_values_matching_the_old_regexes_are_invalid(
    field: str, sensitive_value: str
) -> None:
    # Round 2 accepted these by shape; round 3 emits only allow-listed values
    # or UUIDs, so each must come out as "invalid" with the raw value gone.
    extras: dict[str, object] = {"node": "guard", "event": "provider_error"}
    extras[field] = sensitive_value
    line = _capture_log_line(extras)
    payload = json.loads(line)
    assert payload[field] == "invalid"
    assert sensitive_value not in line


@pytest.mark.parametrize("field", ["request_id", "thread_id"])
def test_non_uuid_id_field_is_invalid(field: str) -> None:
    # A bare hex string is identifier-shaped but not a UUID.
    payload = json.loads(_capture_log_line({field: "a1b2c3d4", "event": "provider_error"}))
    assert payload[field] == "invalid"


def test_id_field_longer_than_64_chars_is_invalid() -> None:
    payload = json.loads(_capture_log_line({"node": "n" * 65}))
    assert payload["node"] == "invalid"


def test_unknown_extra_fields_are_not_written() -> None:
    line = _capture_log_line(
        {"event": "x", "user_text": "my phone is 0532 123 45 67", "notes": "api_key=abc123"}
    )
    payload = json.loads(line)
    assert "user_text" not in payload
    assert "notes" not in payload
    assert "0532" not in line
    assert "abc123" not in line


def test_setup_logging_sends_json_lines_to_stdout(capsys: pytest.CaptureFixture[str]) -> None:
    setup_logging()
    request_id = str(uuid.uuid4())
    get_logger().info("ready", extra={"event": "startup", "request_id": request_id})
    line = capsys.readouterr().out.strip()
    payload = json.loads(line)
    assert payload["event"] == "startup"
    assert payload["request_id"] == request_id
    assert payload["level"] == "INFO"
    assert "ts" in payload


def test_psycopg_pool_logger_cannot_print_connection_strings(capsys) -> None:  # type: ignore[no-untyped-def]
    import logging

    from app.logging import setup_logging

    setup_logging()
    logging.getLogger("psycopg.pool").warning(
        "error connecting in 'pool-1': postgresql://user:SECRET-PW@host/db"
    )
    out = capsys.readouterr()
    assert "SECRET-PW" not in out.out + out.err
