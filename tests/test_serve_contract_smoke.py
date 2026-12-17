"""tools/smoke/serve_contract.py readiness wait (RX-251): no network, a fake clock."""

from __future__ import annotations

import json
import urllib.error

import pytest

from tools.smoke import serve_contract


def test_a_stalled_health_endpoint_fails_inside_the_configured_deadline(monkeypatch: pytest.MonkeyPatch) -> None:
    clock = [0.0]
    timeouts: list[float] = []

    def stalled(_request: object, timeout: float) -> None:
        timeouts.append(timeout)
        clock[0] += timeout  # the endpoint accepts and never answers: the call lasts its whole timeout
        raise urllib.error.URLError("timed out")

    monkeypatch.setattr(serve_contract.urllib.request, "urlopen", stalled)
    monkeypatch.setattr(serve_contract.time, "monotonic", lambda: clock[0])
    monkeypatch.setattr(serve_contract.time, "sleep", lambda seconds: clock.__setitem__(0, clock[0] + seconds))
    with pytest.raises(serve_contract.ContractError, match="did not become healthy within 2s"):
        serve_contract.wait_for_health("http://127.0.0.1:1", 2.0)
    assert clock[0] <= 2.0 + 1e-6
    assert timeouts and max(timeouts) <= 2.0


def _sse(*frames: str) -> serve_contract.Response:
    return serve_contract.Response(200, "text/event-stream", "".join(f + "\n\n" for f in frames).encode())


def _chunk(id_="c1", delta=None, finish=None, usage=None, choices=None):
    payload = {"id": id_, "choices": choices if choices is not None else
               [{"index": 0, "delta": delta if delta is not None else {}, "finish_reason": finish}]}
    if usage is not None:
        payload["usage"] = usage
    return "data: " + json.dumps(payload, ensure_ascii=False)


_USAGE = {"prompt_tokens": 3, "completion_tokens": 1, "total_tokens": 4}


def _chat(*, usage_choices=None, usage_id="c1", heartbeat=False, text="hi"):
    frames = [_chunk(delta={"role": "assistant"}), _chunk(delta={"content": text}), _chunk(finish="stop")]
    if heartbeat:
        frames.insert(2, ": keep-alive")
    frames.append(_chunk(usage_id, usage=_USAGE, choices=usage_choices if usage_choices is not None else []))
    frames.append("data: [DONE]")
    return _sse(*frames)


def test_chat_stream_checks_heartbeats_usage_choice_unicode_and_identity() -> None:
    parse = serve_contract.parse_openai_stream
    assert parse(_chat())[0] == "hi"
    # DR-421: a comment-only heartbeat frame is not malformed.
    assert parse(_chat(heartbeat=True))[0] == "hi"
    # DR-418: the compatibility usage chunk carries one empty choice; real output in it is refused.
    assert parse(_chat(usage_choices=[{"index": 0, "delta": {}, "finish_reason": None}]))[0] == "hi"
    with pytest.raises(serve_contract.ContractError, match="real output"):
        parse(_chat(usage_choices=[{"index": 0, "delta": {"content": "x"}, "finish_reason": None}]))
    # DR-322: U+2028 inside a JSON string is data, not a line break.
    assert parse(_chat(text="a b c"))[0] == "a b c"
    # DR-322: a final event without its blank line is not a complete stream.
    cut = serve_contract.Response(200, "text/event-stream", _chat().body[:-1])
    with pytest.raises(serve_contract.ContractError, match="unterminated"):
        parse(cut)
    # DR-660: a usage chunk of another response id is not part of this response.
    with pytest.raises(serve_contract.ContractError, match="response id"):
        parse(_chat(usage_id="c2"))


def _event(seq, type_, **fields):
    return f"event: {type_}\ndata: " + json.dumps({"type": type_, "sequence_number": seq, **fields})


_RUSAGE = {"input_tokens": 2, "output_tokens": 1, "total_tokens": 3,
           "input_tokens_details": {"cached_tokens": 0}, "output_tokens_details": {"reasoning_tokens": 0}}


def _responses(*, created=True, final_id="r1", usage=None, skip_item=False):
    item = {"id": "m1", "type": "message", "content": [{"type": "output_text", "text": "hi"}]}
    final = {"id": final_id, "status": "completed", "output": [item], "usage": usage or _RUSAGE}
    frames, seq = [], 0

    def add(type_, **fields):
        nonlocal seq
        frames.append(_event(seq, type_, **fields))
        seq += 1

    if created:
        add("response.created", response={"id": "r1"})
    if not skip_item:
        add("response.output_item.added", output_index=0, item={})
    add("response.output_text.delta", output_index=0, delta="hi")
    if not skip_item:
        add("response.output_item.done", output_index=0, item=item)
    add("response.completed", response=final)
    return _sse(*frames)


def test_responses_stream_needs_its_lifecycle_and_sane_usage() -> None:
    parse = serve_contract.parse_responses_stream
    assert parse(_responses())[0] == "hi"
    # DR-419: a lone terminal, or deltas outside an opened Item, are not a stream.
    only_terminal = _sse(_event(0, "response.completed", response={"id": "r1", "status": "completed", "output": [],
                                                                     "usage": _RUSAGE}))
    for bad in (only_terminal, _responses(created=False), _responses(skip_item=True), _responses(final_id="r2")):
        with pytest.raises(serve_contract.ContractError):
            parse(bad)
    # DR-661: cached/reasoning counts are non-negative and bounded by their totals.
    for details in ({"input_tokens_details": {"cached_tokens": 999}}, {"output_tokens_details": {"reasoning_tokens": -1}}):
        with pytest.raises(serve_contract.ContractError):
            parse(_responses(usage={**_RUSAGE, **details}))


def test_anthropic_prompt_tokens_sum_the_cache_counters() -> None:
    # DR-315: cold, partially cached and entirely cached replies all add up to the count_tokens figure.
    count = serve_contract.anthropic_usage_prompt_tokens
    base = {"output_tokens": 1}
    assert count({**base, "input_tokens": 10, "cache_creation_input_tokens": None, "cache_read_input_tokens": 0}) == 10
    assert count({**base, "input_tokens": 4, "cache_creation_input_tokens": 2, "cache_read_input_tokens": 4}) == 10
    assert count({**base, "input_tokens": 0, "cache_creation_input_tokens": 0, "cache_read_input_tokens": 10}) == 10
    with pytest.raises(serve_contract.ContractError):
        count({**base, "input_tokens": 4, "cache_creation_input_tokens": -1, "cache_read_input_tokens": 4})


def test_a_retained_record_fails_the_persistence_check(monkeypatch: pytest.MonkeyPatch) -> None:
    # DR-420: a store that ignores store:false/delete answers the retrieval (the call sites in exercise() use this).
    def refused(base, method, path, payload=None, *, timeout=300):
        raise serve_contract.ContractError(f"{method} {path} returned HTTP 404: gone")

    monkeypatch.setattr(serve_contract, "request", refused)
    serve_contract.expect_unavailable("http://x", "GET", "/v1/responses/r")
    monkeypatch.setattr(serve_contract, "request", lambda *a, **k: serve_contract.Response(200, "application/json", b"{}"))
    with pytest.raises(serve_contract.ContractError, match="must be unavailable"):
        serve_contract.expect_unavailable("http://x", "GET", "/v1/responses/r")
