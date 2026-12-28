"""Anthropic Messages request encoding and semantic SSE classification."""

from __future__ import annotations

import json
from typing import Any, Sequence

from tools.infernix_serve.client import ProtocolEvent, ProtocolRequest, ServeProtocolError
from tools.streaming_http.sse import SseEvent


def anthropic_request(
    model: str,
    messages: Sequence[dict[str, Any]],
    max_output_tokens: int,
    *,
    system: str | None = None,
    tools: Sequence[dict[str, Any]] | None = None,
    stream: bool = True,
) -> ProtocolRequest:
    if max_output_tokens <= 0:
        raise ValueError("Anthropic max_output_tokens must be positive")
    payload: dict[str, Any] = {
        "model": model,
        "messages": list(messages),
        "max_tokens": max_output_tokens,
        "temperature": 0,
        "thinking": {"type": "disabled"},
        "stream": stream,
    }
    if system is not None:
        payload["system"] = [
            {
                "type": "text",
                "text": system,
                "cache_control": {"type": "ephemeral"},
            }
        ]
    if tools is not None:
        payload["tools"] = list(tools)
        payload["tool_choice"] = {"type": "auto"}
    return ProtocolRequest(
        protocol="anthropic_messages",
        path="/v1/messages",
        payload=payload,
        stream=stream,
    )


class AnthropicStreamAdapter:
    """Classifies a Messages stream and enforces its lifecycle: message_start, then content blocks
    (start, deltas, stop), then message_delta with a stop reason, then message_stop. An index names one block,
    and after the stop reason no block starts and none adds output."""

    def __init__(self) -> None:
        self._started = False
        self._open_blocks: set[int] = set()
        self._closed_blocks: set[int] = set()
        self._stop_reason = False

    def consume(self, event: SseEvent) -> list[ProtocolEvent]:
        events = self._classify(event)
        kind = events[0].event_type
        payload = events[0].payload or {}
        index = payload.get("index")
        if kind == "message_start":
            if self._started:
                raise ServeProtocolError("Anthropic stream repeats message_start")
            self._started = True
        elif kind in {"content_block_start", "content_block_delta", "content_block_stop", "message_delta",
                      "message_stop"} and not self._started:
            raise ServeProtocolError(f"Anthropic {kind} before message_start")
        elif kind == "content_block_start":
            if self._stop_reason:
                raise ServeProtocolError("Anthropic content_block_start after the stop reason")
            if not isinstance(index, int) or index in self._open_blocks or index in self._closed_blocks:
                raise ServeProtocolError("Anthropic content_block_start has no fresh index")
            self._open_blocks.add(index)
        elif kind == "content_block_delta":
            if index not in self._open_blocks:
                raise ServeProtocolError("Anthropic content_block_delta outside an open content block")
            if self._stop_reason and events[0].kind == "model_output":
                raise ServeProtocolError("Anthropic output after the stop reason")
        elif kind == "content_block_stop":
            if index not in self._open_blocks:
                raise ServeProtocolError("Anthropic content_block_stop for a block that is not open")
            self._open_blocks.discard(index)
            self._closed_blocks.add(index)
        elif kind == "message_delta":
            delta = payload.get("delta")
            if isinstance(delta, dict) and delta.get("stop_reason") is not None:
                self._stop_reason = True
        elif kind == "message_stop":
            if self._open_blocks or not self._stop_reason:
                raise ServeProtocolError("Anthropic message_stop before its blocks closed or a stop reason")
        return events

    def _classify(self, event: SseEvent) -> list[ProtocolEvent]:
        try:
            payload = json.loads(event.data)
        except json.JSONDecodeError as error:
            raise ServeProtocolError("Anthropic SSE data is not JSON") from error
        if not isinstance(payload, dict):
            raise ServeProtocolError("Anthropic SSE payload is not an object")
        event_type = payload.get("type")
        if not isinstance(event_type, str):
            raise ServeProtocolError("Anthropic SSE payload has no type")
        if event.event != "message" and event.event != event_type:
            raise ServeProtocolError("Anthropic event header and payload type differ")
        if event_type == "message_start":
            message = payload.get("message")
            response_id = message.get("id") if isinstance(message, dict) else None
            return [
                ProtocolEvent(
                    "accepted",
                    event_type,
                    event.received_ns,
                    payload=payload,
                    response_id=response_id if isinstance(response_id, str) else None,
                )
            ]
        if event_type == "content_block_start":
            block = payload.get("content_block")
            name = block.get("name") if isinstance(block, dict) else None
            # A tool call the model emitted (tool_use, or the server-run server_tool_use) is visible output at
            # its header; results of hosted tools and empty text/thinking blocks are metadata.
            if (isinstance(block, dict) and block.get("type") in {"tool_use", "server_tool_use"}
                    and isinstance(name, str) and name):
                return [
                    ProtocolEvent(
                        "model_output",
                        event_type,
                        event.received_ns,
                        payload=payload,
                        output=name,
                    )
                ]
        if event_type == "content_block_delta":
            delta = payload.get("delta")
            output = ""
            if isinstance(delta, dict):
                for key in ("text", "thinking", "partial_json"):
                    value = delta.get(key)
                    if isinstance(value, str) and value:
                        output += value
            if output:
                return [
                    ProtocolEvent(
                        "model_output",
                        event_type,
                        event.received_ns,
                        payload=payload,
                        output=output,
                    )
                ]
        if event_type == "message_stop":
            return [ProtocolEvent("terminal", event_type, event.received_ns, payload=payload)]
        if event_type == "error":
            error = payload.get("error")
            return [
                ProtocolEvent(
                    "error",
                    event_type,
                    event.received_ns,
                    payload=payload,
                    error_code=(
                        error.get("type") if isinstance(error, dict) and isinstance(error.get("type"), str) else None
                    ),
                    error_message=(
                        error.get("message")
                        if isinstance(error, dict) and isinstance(error.get("message"), str)
                        else None
                    ),
                )
            ]
        return [
            ProtocolEvent("metadata", event_type, event.received_ns, payload=payload)
        ]
