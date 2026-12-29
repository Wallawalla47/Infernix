"""tools/streaming_http SSE decoding and the Serve client's use of it (RX-239, RX-240, RX-241): no network."""

from __future__ import annotations

import json
import sys

import pytest

from tools.infernix_serve.client import InfernixServeClient, ProtocolRequest, ServeProtocolError
from tools.streaming_http.client import HttpExchangeResult
from tools.streaming_http.sse import SseDecodeError, SseDecoder, SseEvent


def chunk_frame(text: str = "hi", **extra: object) -> str:
    payload = {"id": "chatcmpl_a", "choices": [{"index": 0, "delta": {"content": text}}], **extra}
    return "data: " + json.dumps(payload) + "\n\n"


def finish_frame(reason: str = "stop") -> str:
    return "data: " + json.dumps({"id": "chatcmpl_a", "choices": [{"index": 0, "delta": {}, "finish_reason": reason}]}) + "\n\n"


def test_an_unfinished_event_at_eof_is_discarded() -> None:
    decoder = SseDecoder()
    assert [e.data for e in decoder.feed(b"data: one\n\n", 1)] == ["one"]
    assert decoder.feed(b"data: [DONE]", 2) == []
    assert decoder.finish(3) == []
    # A line terminator without the blank line is still an incomplete event.
    decoder = SseDecoder()
    decoder.feed(b"data: [DONE]\n", 2)
    assert decoder.finish(3) == []


def test_a_final_blank_line_made_of_a_lone_carriage_return_still_completes_the_event() -> None:
    decoder = SseDecoder()
    assert [e.data for e in decoder.feed(b"data: x\r\n\r", 1)] == ["x"]  # RX-522: no wait for the next chunk
    assert decoder.finish(2) == []


def test_id_and_retry_only_blocks_are_state_not_events() -> None:
    decoder = SseDecoder()
    assert decoder.feed(b"id: 7\n\nretry: 500\n\n: comment\n\n", 1) == []
    events = decoder.feed(b"data: payload\n\n", 2)
    assert [(e.data, e.event_id, e.retry_ms) for e in events] == [("payload", "7", 500)]


def test_an_event_without_data_is_not_dispatched_but_an_empty_data_line_is() -> None:
    decoder = SseDecoder()
    assert decoder.feed(b"event: ping\n\n", 1) == []
    assert [(e.event, e.data) for e in decoder.feed(b"event: x\ndata:\n\n", 2)] == [("x", "")]


class FakeExchange:
    """A PreparedExchange whose execute() replays fixed chunks."""

    def __init__(
        self, chunks: list[bytes], *, error: str | None = None, body: bytes = b"", cancelled: bool = False
    ) -> None:
        self.chunks = chunks
        self.error = error
        self.cancelled = cancelled
        self.body = body
        self.cancel_ns = None

    def execute(self, *, on_sent=None, on_body_sent=None, on_headers=None, on_chunk=None) -> HttpExchangeResult:
        from tools.streaming_http.client import HttpResponseHead

        head = HttpResponseHead(200, "OK", {"content-type": "text/event-stream" if on_chunk else "application/json"}, 1)
        if on_headers is not None:
            on_headers(head)
        for index, data in enumerate(self.chunks):
            if on_chunk is not None:
                on_chunk(data, 10 + index)
        return HttpExchangeResult(
            sent_ns=0, body_sent_ns=0, ended_ns=100, status=200, headers=head.headers,
            body=self.body, error=self.error, cancelled=self.cancelled,
        )


def run_stream(wire: str):
    from tools.infernix_serve.client import PreparedServeExchange

    request = ProtocolRequest("openai_chat", "/v1/chat/completions", {})
    return PreparedServeExchange(request, b"{}", FakeExchange([wire.encode()])).execute()


def test_a_terminal_frame_missing_its_blank_line_is_not_a_complete_stream() -> None:
    result = run_stream(chunk_frame("x") + "data: [DONE]")
    assert "model_output" in {e.kind for e in result.events}
    assert "terminal" not in {e.kind for e in result.events}


def test_metadata_only_frames_do_not_abort_the_following_output() -> None:
    result = run_stream("id: 1\n\n" + chunk_frame("x") + finish_frame() + "data: [DONE]\n\n")
    assert result.protocol_error is None
    kinds = [e.kind for e in result.events]
    assert "model_output" in kinds and kinds[-1] == "terminal"


class GetClient(InfernixServeClient):
    def __init__(self, exchange: FakeExchange) -> None:
        self._exchange = exchange
        self._api_key = None
        outer = self

        class Http:
            def prepare(self, *_args: object) -> FakeExchange:
                return outer._exchange

        self._http = Http()


@pytest.mark.parametrize("failure", [{"error": "read failed: connection reset"}, {"cancelled": True}])
def test_discovery_refuses_a_listing_whose_exchange_reported_a_transport_error(failure: dict) -> None:
    body = json.dumps({"data": [{"id": "m"}]}).encode()
    client = GetClient(FakeExchange([], body=body, **failure))
    with pytest.raises(ServeProtocolError, match="connection reset|cancel"):
        client.discover_model()
    assert GetClient(FakeExchange([], body=body)).discover_model() == "m"


def test_sse_bom_cr_terminators_empty_event_names_and_ascii_retry() -> None:
    # RX-521: one leading BOM is stripped, also split across chunks; a later BOM stays in its value.
    for parts in ([b"\xef\xbb\xbfdata: hello\n\n"], [b"\xef", b"\xbb\xbfdata: hello\n\n"], [b"\xef\xbb", b"\xbf", b"data: hello\n\n"]):
        decoder = SseDecoder()
        events = [e for part in parts for e in decoder.feed(part, 1)]
        assert [e.data for e in events] == ["hello"]
    assert [e.data for e in SseDecoder().feed(b"data: a\n\ndata: \xef\xbb\xbfb\n\n", 1)] == ["a", "﻿b"]
    # RX-522: a CR-terminated frame is dispatched on the chunk that completed it, not the next one.
    decoder = SseDecoder()
    events = decoder.feed(b"data: hello\r\r", 10)
    assert [(e.data, e.received_ns) for e in events] == [("hello", 10)]
    assert [(e.data, e.received_ns) for e in decoder.feed(b"data: two\r\n\r\n", 99)] == [("two", 99)]
    # A CRLF split across chunks is one terminator: the LF at the head of the next chunk must not end a line again.
    decoder = SseDecoder()
    assert decoder.feed(b"data: a\r", 1) == []
    assert [e.data for e in decoder.feed(b"\n\r\n", 2)] == ["a"]
    decoder = SseDecoder()
    assert [e.data for e in decoder.feed(b"data: a\r\n\r", 1)] == ["a"]
    assert [e.data for e in decoder.feed(b"\ndata: b\n\n", 2)] == ["b"]  # the split LF is not a second blank line
    # RX-524: absent, empty and custom-then-empty event names dispatch as "message" unless one is set.
    decoder = SseDecoder()
    got = decoder.feed(b"data: 1\n\nevent:\ndata: 2\n\nevent: x\nevent:\ndata: 3\n\nevent: y\ndata: 4\n\n", 1)
    assert [(e.event, e.data) for e in got] == [("message", "1"), ("message", "2"), ("message", "3"), ("y", "4")]
    # RX-525: retry takes ASCII digits only; others leave the previous value.
    decoder = SseDecoder()
    decoder.feed(b"retry: 250\n\n", 1)
    events = decoder.feed("retry: ٣٢\ndata: a\n\nretry: ²\ndata: b\n\nretry: 7\ndata: c\n\n".encode(), 2)
    assert [(e.data, e.retry_ms) for e in events] == [("a", 250), ("b", 250), ("c", 7)]


def test_retry_over_integer_limit_is_a_protocol_error():
    limit = sys.get_int_max_str_digits()
    if not limit:
        pytest.skip("integer conversion limit disabled")
    with pytest.raises(SseDecodeError, match="retry"):
        SseDecoder().feed(b"retry: " + b"9" * (limit + 1) + b"\n\n", 1)


class _FakeSocket:
    def __init__(self, response: bytes) -> None:
        import io
        self._io = io.BytesIO(response)
        self.closed = False

    def makefile(self, mode="rb", buffering=None):
        return self._io

    def sendall(self, data) -> None:
        pass

    def settimeout(self, value) -> None:
        pass

    def shutdown(self, how) -> None:
        pass

    def close(self) -> None:
        self.closed = True

    _real_close = close


def _execute(response: bytes):
    import http.client
    from tools.streaming_http.client import PreparedExchange

    connection = http.client.HTTPConnection("localhost")
    connection.sock = _FakeSocket(response)
    return PreparedExchange(connection, "GET", "/", b"", {}).execute()


def test_http_client_reports_cut_transfers_and_skips_interim_responses() -> None:
    head = b"HTTP/1.1 200 OK\r\n"
    # RX-523: a fixed-length body that ends early is a transport error; the complete one and a close-delimited one pass.
    cut = _execute(head + b"Content-Length: 10\r\n\r\nabc")
    assert cut.error is not None and "IncompleteRead" in cut.error
    ok = _execute(head + b"Content-Length: 3\r\n\r\nabc")
    assert ok.error is None and ok.body == b"abc"
    closed = _execute(head + b"Connection: close\r\n\r\nabc")
    assert closed.error is None and closed.body == b"abc"
    # DR-423: the terminating chunk needs its whole size line and the blank line that ends the trailer.
    chunked = head + b"Transfer-Encoding: chunked\r\n\r\n3\r\nabc\r\n"
    assert _execute(chunked + b"0\r\n\r\n").error is None
    assert _execute(chunked + b"0\r\n\r\n").body == b"abc"
    assert "IncompleteRead" in (_execute(chunked + b"0").error or "")
    assert "IncompleteRead" in (_execute(chunked + b"0\r\n").error or "")
    # DR-422: Early Hints precede the final response and are not it.
    hinted = _execute(b"HTTP/1.1 103 Early Hints\r\nLink: </a>; rel=preload\r\n\r\n" + head + b"Content-Length: 2\r\n\r\nok")
    assert (hinted.status, hinted.body, hinted.error) == (200, b"ok", None)
    assert _execute(b"HTTP/1.1 100 Continue\r\n\r\n" + head + b"Content-Length: 2\r\n\r\nok").status == 200


def _sse(adapter, *items):
    """Feeds (event, payload) pairs to an adapter; returns every ProtocolEvent."""
    out = []
    for name, payload in items:
        out += adapter.consume(SseEvent(name, json.dumps(payload), 1))
    return out


def test_responses_terminal_must_belong_to_the_accepted_response() -> None:
    from tools.infernix_serve.openai_responses import ResponsesStreamAdapter

    def created(i):
        return ("message", {"type": "response.created", "response": {"id": i}})

    done = ("message", {"type": "response.completed", "response": {"id": "r1", "status": "completed"}})
    assert [e.kind for e in _sse(ResponsesStreamAdapter(), created("r1"), done)] == ["accepted", "terminal"]
    for terminal in (
        ("message", {"type": "response.completed", "response": {"id": "r2", "status": "completed"}}),
        ("message", {"type": "response.completed"}),
        ("message", {"type": "response.completed", "response": {"id": "r1", "status": "failed"}}),
    ):
        with pytest.raises(ServeProtocolError):
            _sse(ResponsesStreamAdapter(), created("r1"), terminal)
    with pytest.raises(ServeProtocolError):  # a terminal with no accepted response
        _sse(ResponsesStreamAdapter(), done)


def test_chat_reasoning_spellings_count_once() -> None:
    from tools.infernix_serve.openai_chat import ChatStreamAdapter

    def chunk(delta):
        return ("message", {"id": "c", "choices": [{"index": 0, "delta": delta}]})

    only = _sse(ChatStreamAdapter(), chunk({"reasoning": "think"}))
    assert [(e.kind, e.output) for e in only] == [("model_output", "think")]
    both = _sse(ChatStreamAdapter(), chunk({"reasoning_content": "think", "reasoning": "think"}))
    assert [(e.kind, e.output) for e in both] == [("model_output", "think")]


def test_anthropic_tool_header_is_output_and_the_lifecycle_is_required() -> None:
    from tools.infernix_serve.anthropic import AnthropicStreamAdapter

    start = ("message_start", {"type": "message_start", "message": {"id": "m"}})
    block = ("content_block_start", {"type": "content_block_start", "index": 0,
                                     "content_block": {"type": "tool_use", "id": "t", "name": "lookup", "input": {}}})
    stop_block = ("content_block_stop", {"type": "content_block_stop", "index": 0})
    delta = ("message_delta", {"type": "message_delta", "delta": {"stop_reason": "tool_use"}})
    stop = ("message_stop", {"type": "message_stop"})
    events = _sse(AnthropicStreamAdapter(), start, block, stop_block, delta, stop)
    assert [(e.kind, e.output) for e in events] == [
        ("accepted", ""), ("model_output", "lookup"), ("metadata", ""), ("metadata", ""), ("terminal", "")]
    text = ("content_block_delta", {"type": "content_block_delta", "index": 0,
                                    "delta": {"type": "text_delta", "text": "x"}})
    for bad in ((text, stop),  # no message or block start, no stop reason
                (start, text),  # a delta outside an open block
                (start, block, stop),  # message_stop with a block open and no stop reason
                (start, start)):
        with pytest.raises(ServeProtocolError):
            _sse(AnthropicStreamAdapter(), *bad)


def test_output_after_the_terminal_is_a_protocol_error() -> None:
    wire = chunk_frame("a") + finish_frame() + "data: [DONE]\n\n" + chunk_frame("late")
    result = run_stream(wire)
    assert result.protocol_error is not None and "after the protocol terminal" in result.protocol_error
    assert run_stream(chunk_frame("a") + finish_frame() + "data: [DONE]\n\n").protocol_error is None


def test_output_after_an_error_event_is_a_protocol_error_and_never_observed() -> None:
    # RX-730: a failed stream (its error event) ends the output; Chat's closing [DONE] may still follow it.
    error = "data: " + json.dumps({"error": {"message": "engine failed", "code": "internal_error"}}) + "\n\n"
    observed = []
    from tools.infernix_serve.client import PreparedServeExchange

    request = ProtocolRequest("openai_chat", "/v1/chat/completions", {})
    late = PreparedServeExchange(request, b"{}", FakeExchange([(chunk_frame("a") + error + chunk_frame("late")).encode()]))
    result = late.execute(on_event=observed.append)
    assert result.protocol_error is not None and "after the protocol error" in result.protocol_error
    assert [e.output for e in observed if e.kind == "model_output"] == ["a"]
    closed = run_stream(chunk_frame("a") + error + "data: [DONE]\n\n")
    assert closed.protocol_error is None and [e.kind for e in closed.events][-2:] == ["error", "terminal"]


def test_a_long_stream_is_classified_in_linear_time() -> None:
    # RX-716: each frame is checked against the exchange's own state, not a rescan of every earlier event.
    import time

    from tools.infernix_serve.client import PreparedServeExchange

    def run(frames: int) -> float:
        # one receive chunk per frame, as a server streams them
        wire = [chunk_frame("x").encode()] * frames + [finish_frame().encode(), b"data: [DONE]\n\n"]
        request = ProtocolRequest("openai_chat", "/v1/chat/completions", {})
        started = time.perf_counter()
        result = PreparedServeExchange(request, b"{}", FakeExchange(wire)).execute()
        assert result.protocol_error is None and len(result.events) == frames + 2
        return time.perf_counter() - started

    run(2000)  # warm-up
    assert run(32000) < 40 * run(2000)  # 16x the frames: linear is ~16x, quadratic ~256x


def test_responses_output_before_created_is_a_protocol_error() -> None:
    # RX-744: a delta before response.created is not the accepted response's first output.
    from tools.infernix_serve.openai_responses import ResponsesStreamAdapter

    delta = ("message", {"type": "response.output_text.delta", "delta": "x"})
    created = ("message", {"type": "response.created", "response": {"id": "r1"}})
    with pytest.raises(ServeProtocolError):
        _sse(ResponsesStreamAdapter(), delta, created)
    failed = ("message", {"type": "response.failed", "response": {"error": {"message": "x"}}})
    assert [e.kind for e in _sse(ResponsesStreamAdapter(), failed)] == ["error"]  # an early failure stays allowed


def test_a_lone_done_is_no_completion_but_a_finished_empty_reply_is() -> None:
    # DR-817
    assert "done" not in {e.event_type for e in run_stream("data: [DONE]\n\n").events}
    lone = run_stream("data: [DONE]\n\n")
    assert lone.protocol_error is not None and "finish_reason" in lone.protocol_error
    empty = run_stream(finish_frame() + "data: [DONE]\n\n")  # a reply with no output still has its finish chunk
    assert empty.protocol_error is None and empty.events[-1].kind == "terminal"


def test_an_observer_failure_is_not_a_malformed_stream_and_a_sequence_input_is_a_list() -> None:
    # DR-816, DR-889
    from collections import UserList

    from tools.infernix_serve.client import PreparedServeExchange
    from tools.infernix_serve.openai_responses import responses_request

    def broken(_event) -> None:
        raise ValueError("observer bug")

    request = ProtocolRequest("openai_chat", "/v1/chat/completions", {})
    exchange = PreparedServeExchange(request, b"{}", FakeExchange([(chunk_frame("a") + finish_frame()).encode()]))
    with pytest.raises(ValueError, match="observer bug"):
        exchange.execute(on_event=broken)
    items = UserList([{"role": "user", "content": "hi"}])
    payload = responses_request("m", items, 4, store=False).payload
    assert type(payload["input"]) is list and json.dumps(payload)


@pytest.mark.parametrize("error", [OSError("log sink full"), TimeoutError("sink timed out"), BrokenPipeError("pipe")])
def test_an_observer_io_error_is_the_callers_not_a_transport_failure(error) -> None:
    # RX-880: the observer's OSError/TimeoutError must not become `result.error`; the connection is still released.
    import http.client
    from tools.streaming_http.client import PreparedExchange

    def raising(*args):
        raise error

    for callback in ("on_chunk", "on_headers", "on_sent", "on_body_sent"):
        connection = http.client.HTTPConnection("localhost")
        sock = connection.sock = _FakeSocket(b"HTTP/1.1 200 OK\r\nContent-Length: 2\r\n\r\nok")
        exchange = PreparedExchange(connection, "GET", "/", b"", {})
        with pytest.raises(type(error)) as caught:
            exchange.execute(**{callback: raising})
        assert caught.value is error
        assert connection.sock is None  # closed by the exchange's own cleanup


def test_prepared_exchange_releases_its_connection_when_cancelled_or_never_built() -> None:
    import http.client
    from tools.streaming_http.client import PreparedExchange, StreamingHttpClient, HttpClientError

    # DR-382: cancelled before start, the connection is closed without any execute().
    connection = http.client.HTTPConnection("localhost")
    sock = connection.sock = _FakeSocket(b"")
    exchange = PreparedExchange(connection, "GET", "/", b"", {})
    exchange.cancel()
    assert sock.closed and connection.sock is None
    assert exchange.execute().cancelled
    # DR-383: a header the connection refuses closes the connection it was handed.
    client = StreamingHttpClient("http://localhost:1", 1.0)
    built = []

    def connect():
        c = http.client.HTTPConnection("localhost")
        c.sock = _FakeSocket(b"")
        built.append(c.sock)
        return c

    client._new_connection = connect
    with pytest.raises(Exception):
        client.prepare("GET", "/", b"", {"Bad\nName": "x"})
    assert built and built[0].closed
    assert HttpClientError


def test_responses_summary_and_custom_tool_deltas_are_model_output() -> None:
    # RX-531, DR-295
    from tools.infernix_serve.openai_responses import ResponsesStreamAdapter

    adapter = ResponsesStreamAdapter()
    _sse(adapter, ("message", {"type": "response.created", "response": {"id": "r1"}}))
    for name in ("response.reasoning_summary_text.delta", "response.custom_tool_call_input.delta"):
        events = _sse(adapter, ("message", {"type": name, "delta": "x"}))
        assert [(e.kind, e.output) for e in events] == [("model_output", "x")]
        assert _sse(adapter, ("message", {"type": name, "delta": ""}))[0].kind == "metadata"


def _data(payload: dict) -> str:
    return "data: " + json.dumps(payload) + "\n\n"


def _chunk(delta: dict, *, index: int = 0, finish: str | None = None, **top: object) -> str:
    choice = {"index": index, "delta": delta, "finish_reason": finish}
    return _data({"id": "chatcmpl_a", "choices": [choice], **top})


def test_a_chat_tool_delta_counts_its_name_and_arguments_only() -> None:
    # IC-D447: ids, indices and types are framing.
    def call(index: int, name: str | None = None, arguments: str | None = None) -> dict:
        function = {key: value for key, value in (("name", name), ("arguments", arguments)) if value is not None}
        entry: dict = {"index": index, "function": function}
        if name is not None:
            entry.update(id=f"call_{index}", type="function")
        return entry

    def outputs(*calls: dict) -> list[tuple[str, str]]:
        wire = _chunk({"tool_calls": list(calls)})
        return [(e.kind, e.output) for e in run_stream(wire).events]

    assert outputs(call(0, "lookup", "")) == [("model_output", "lookup")]
    assert outputs(call(0, "lookup", '{"a":1}')) == [("model_output", 'lookup{"a":1}')]
    assert outputs(call(0, arguments='{"a"')) == [("model_output", '{"a"')]
    assert outputs(call(0, "one", ""), call(1, "two", "{}")) == [("model_output", "onetwo{}")]
    assert outputs({"index": 0, "type": "custom", "custom": {"name": "shell", "input": "ls"}}) == [
        ("model_output", "shellls")]
    for empty in (call(0, arguments=""), {"index": 0}, {"index": 0, "id": "call_0", "type": "function"},
                  {"index": 0, "function": {}}):
        assert outputs(empty) == [("metadata", "")], empty


def test_chat_output_after_a_choice_finished_or_from_another_completion_is_refused() -> None:
    # IC-D448
    from tools.infernix_serve.client import PreparedServeExchange

    done = "data: [DONE]\n\n"
    request = ProtocolRequest("openai_chat", "/v1/chat/completions", {})
    call = {"tool_calls": [{"index": 0, "function": {"arguments": "{}"}}]}
    for late, message in (
        (_chunk({"content": "late"}), "after the choice finished"),
        (_chunk({"reasoning": "late"}), "after the choice finished"),
        (_chunk(call), "after the choice finished"),
        (_data({"id": "chatcmpl_b", "choices": [{"index": 0, "delta": {"content": "late"}}]}), "another completion"),
        (_data({"id": "chatcmpl_b", "choices": []}), "another completion"),
    ):
        observed: list = []
        wire = _chunk({"content": "a"}) + _chunk({}, finish="stop") + late + done
        result = PreparedServeExchange(request, b"{}", FakeExchange([wire.encode()])).execute(on_event=observed.append)
        assert result.protocol_error is not None and message in result.protocol_error, (late, result.protocol_error)
        assert [e.output for e in observed if e.kind == "model_output"] == ["a"]

    # What real servers send stays accepted: final content in the finish chunk, another choice still writing, a
    # repeated empty finish, a usage trailer with or without choices, and a missing, null or empty id.
    wire = (
        _data({"id": "", "choices": []})
        + _chunk({"role": "assistant"})
        + _data({"id": None, "choices": [{"index": 1, "delta": {"content": "b"}}]})
        + _data({"choices": [{"index": 0, "delta": {"content": "c"}, "finish_reason": ""}]})
        + _chunk({"content": "d"}, finish="stop")
        + _chunk({"content": "e"}, index=1, finish="length")
        + _chunk({}, finish="stop")
        + _chunk({"content": ""})
        + _data({"id": "chatcmpl_a", "choices": [], "usage": {"completion_tokens": 4}})
        + done
    )
    result = run_stream(wire)
    assert result.protocol_error is None, result.protocol_error
    assert [e.output for e in result.events if e.kind == "model_output"] == ["b", "c", "d", "e"]
    early = run_stream(_data({"error": {"message": "x"}}) + done)
    assert early.protocol_error is None and [e.kind for e in early.events] == ["error", "terminal"]


def test_anthropic_adds_no_output_after_the_stop_reason_and_reopens_no_block() -> None:
    # IC-D449
    from tools.infernix_serve.anthropic import AnthropicStreamAdapter

    def event(type_: str, **fields: object) -> tuple[str, dict]:
        return "message", {"type": type_, **fields}

    def start(index: int = 0) -> tuple[str, dict]:
        return event("content_block_start", index=index, content_block={"type": "text", "text": ""})

    def text(index: int = 0, value: str = "x") -> tuple[str, dict]:
        return event("content_block_delta", index=index, delta={"type": "text_delta", "text": value})

    def stop(index: int = 0) -> tuple[str, dict]:
        return event("content_block_stop", index=index)

    begin = event("message_start", message={"id": "m"})
    reason = event("message_delta", delta={"stop_reason": "end_turn"})
    end = event("message_stop")
    for bad, message in (
        ((begin, start(), text(), stop(), reason, start(1)), "after the stop reason"),
        ((begin, start(), text(), reason, text()), "output after the stop reason"),
        ((begin, start(), text(), stop(), start()), "no fresh index"),
    ):
        with pytest.raises(ServeProtocolError, match=message):
            _sse(AnthropicStreamAdapter(), *bad)
    usage = event("message_delta", delta={}, usage={"output_tokens": 2})
    signature = event("content_block_delta", index=1, delta={"type": "signature_delta", "signature": "s"})
    events = _sse(AnthropicStreamAdapter(), begin, event("ping"), start(), text(), stop(), usage, start(1),
                  text(1, "y"), reason, signature, stop(1), usage, event("ping"), end)
    assert [e.output for e in events if e.kind == "model_output"] == ["x", "y"]
    assert events[-1].kind == "terminal"
    assert [e.kind for e in _sse(AnthropicStreamAdapter(), begin, reason, event("error", error={}))][-1] == "error"


def test_responses_events_of_another_response_or_a_done_item_are_refused() -> None:
    # IC-D448's siblings in the Responses client.
    from tools.infernix_serve.openai_responses import ResponsesStreamAdapter

    def event(type_: str, **fields: object) -> tuple[str, dict]:
        return "message", {"type": type_, **fields}

    created = event("response.created", response={"id": "r1"})
    delta = event("response.output_text.delta", output_index=0, item_id="a", delta="x")
    done = event("response.output_item.done", output_index=0, item={"id": "a"})
    with pytest.raises(ServeProtocolError, match="another response"):
        _sse(ResponsesStreamAdapter(), created, event("response.in_progress", response={"id": "r2"}))
    with pytest.raises(ServeProtocolError, match="after its item was done"):
        _sse(ResponsesStreamAdapter(), created, delta, done, delta)
    events = _sse(ResponsesStreamAdapter(), created, event("response.in_progress", response={"id": "r1"}), delta,
                  done, event("response.output_text.delta", output_index=1, item_id="b", delta="y"),
                  event("response.output_text.delta", delta="z"))
    assert [e.output for e in events if e.kind == "model_output"] == ["x", "y", "z"]
