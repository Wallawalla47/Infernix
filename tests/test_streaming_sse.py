"""tools/streaming_http SSE decoding and the Serve client's use of it (RX-239, RX-240, RX-241): no network."""

from __future__ import annotations

import json

import pytest

from tools.infernix_serve.client import InfernixServeClient, ProtocolRequest, ServeProtocolError
from tools.streaming_http.client import HttpExchangeResult
from tools.streaming_http.sse import SseDecoder


def chunk_frame(text: str = "hi", **extra: object) -> str:
    payload = {"id": "chatcmpl_a", "choices": [{"index": 0, "delta": {"content": text}}], **extra}
    return "data: " + json.dumps(payload) + "\n\n"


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
    assert decoder.feed(b"data: x\r\n\r", 1) == []
    assert [e.data for e in decoder.finish(2)] == ["x"]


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
    result = run_stream("id: 1\n\n" + chunk_frame("x") + "data: [DONE]\n\n")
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
