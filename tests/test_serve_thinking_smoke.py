"""tools/smoke/serve_thinking_preservation.py helpers (candidates DR-840, DR-857): no server."""

from __future__ import annotations

import json

import pytest

from tools.smoke import serve_thinking_preservation as smoke


def test_request_log_records_end_at_lf_only(tmp_path):
    # DR-840: a raw U+2028 or NEL inside a JSON string is data, not a line end.
    log = tmp_path / "log.jsonl"
    record = {"event": "request_done", "result": {"text": "a\u2028b\u2029c\u0085d"}}
    log.write_text(json.dumps(record, ensure_ascii=False) + "\n\n" + json.dumps({"event": "x"}) + "\n", encoding="utf-8")
    events = smoke.read_events(log)
    assert [e["event"] for e in events] == ["request_done", "x"]
    assert events[0]["result"]["text"] == "a\u2028b\u2029c\u0085d"


def test_a_failed_or_unlinked_response_is_not_a_success():
    # DR-857: telemetry alone does not make a failed Response a pass.
    ok = {"object": "response", "status": "completed", "previous_response_id": "resp_1"}
    smoke.check_response(ok, "resp_1")
    smoke.check_response({**ok, "status": "incomplete", "previous_response_id": None}, None)
    for bad in ({**ok, "status": "failed"}, {**ok, "object": "error"}, {**ok, "previous_response_id": "resp_2"},
                {"error": {"message": "boom"}}):
        with pytest.raises(smoke.TestFailure):
            smoke.check_response(bad, "resp_1")
