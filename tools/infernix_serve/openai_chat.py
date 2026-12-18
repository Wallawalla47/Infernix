"""OpenAI Chat Completions request encoding and stream classification."""

from __future__ import annotations

import json
from typing import Any, Sequence

from tools.infernix_serve.client import ProtocolEvent, ProtocolRequest, ServeProtocolError
from tools.streaming_http.sse import SseEvent


def chat_request(
    model: str,
    messages: Sequence[dict[str, Any]],
    max_output_tokens: int,
    *,
    stream: bool = True,
    tools: Sequence[dict[str, Any]] | None = None,
    reasoning_effort: str | None = None,
) -> ProtocolRequest:
    if max_output_tokens <= 0:
        raise ValueError("Chat max_output_tokens must be positive")
    payload: dict[str, Any] = {
        "model": model,
        "messages": list(messages),
        "max_completion_tokens": max_output_tokens,
        "temperature": 0,
        "stream": stream,
    }
    if reasoning_effort is None:
        payload["enable_thinking"] = False
    else:
        payload["reasoning_effort"] = reasoning_effort
    if stream:
        payload["stream_options"] = {"include_usage": True}
    if tools is not None:
        payload["tools"] = list(tools)
        payload["tool_choice"] = "auto"
    return ProtocolRequest(
        protocol="openai_chat",
        path="/v1/chat/completions",
        payload=payload,
        stream=stream,
    )


class ChatStreamAdapter:
    def __init__(self) -> None:
        self._finished = False  # a choice carried its finish_reason, or the stream reported an error

    def consume(self, event: SseEvent) -> list[ProtocolEvent]:
        if event.data == "[DONE]":
            # [DONE] closes a response that finished (even one with no output: its finish chunk still arrives); a
            # lone [DONE] is no completion.
            if not self._finished:
                raise ServeProtocolError("OpenAI Chat [DONE] without a finish_reason or an error before it")
            return [ProtocolEvent("terminal", "done", event.received_ns)]
        try:
            payload = json.loads(event.data)
        except json.JSONDecodeError as error:
            raise ServeProtocolError("OpenAI Chat SSE data is not JSON") from error
        if not isinstance(payload, dict):
            raise ServeProtocolError("OpenAI Chat SSE payload is not an object")
        if isinstance(payload.get("error"), dict):
            self._finished = True
            error = payload["error"]
            return [
                ProtocolEvent(
                    "error",
                    "error",
                    event.received_ns,
                    payload=payload,
                    error_code=error.get("code") if isinstance(error.get("code"), str) else None,
                    error_message=(
                        error.get("message") if isinstance(error.get("message"), str) else None
                    ),
                )
            ]
        response_id = payload.get("id") if isinstance(payload.get("id"), str) else None
        choices = payload.get("choices")
        if not isinstance(choices, list):
            raise ServeProtocolError("OpenAI Chat SSE payload has no choices array")
        normalized: list[ProtocolEvent] = []
        for choice in choices:
            if not isinstance(choice, dict):
                raise ServeProtocolError("OpenAI Chat choice is not an object")
            delta = choice.get("delta")
            if not isinstance(delta, dict):
                raise ServeProtocolError("OpenAI Chat choice has no delta object")
            if choice.get("finish_reason") is not None:
                self._finished = True
            if delta.get("role") == "assistant":
                normalized.append(
                    ProtocolEvent(
                        "accepted",
                        "assistant_role",
                        event.received_ns,
                        payload=payload,
                        response_id=response_id,
                    )
                )
            outputs: list[str] = []
            # Servers spell reasoning `reasoning_content` or `reasoning` (infernix-serve sends both with the
            # same text): count it once.
            reasoning = delta.get("reasoning_content")
            if not (isinstance(reasoning, str) and reasoning):
                reasoning = delta.get("reasoning")
            for value in (delta.get("content"), reasoning):
                if isinstance(value, str) and value:
                    outputs.append(value)
            tool_calls = delta.get("tool_calls")
            if isinstance(tool_calls, list) and tool_calls:
                outputs.append(json.dumps(tool_calls, ensure_ascii=False, separators=(",", ":")))
            if outputs:
                normalized.append(
                    ProtocolEvent(
                        "model_output",
                        "delta",
                        event.received_ns,
                        payload=payload,
                        response_id=response_id,
                        output="".join(outputs),
                    )
                )
        if not normalized:
            normalized.append(
                ProtocolEvent(
                    "metadata",
                    "chunk",
                    event.received_ns,
                    payload=payload,
                    response_id=response_id,
                )
            )
        return normalized
