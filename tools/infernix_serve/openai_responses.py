"""OpenAI Responses request encoding and semantic SSE classification."""

from __future__ import annotations

import json
from typing import Any, Sequence

from tools.infernix_serve.client import ProtocolEvent, ProtocolRequest, ServeProtocolError
from tools.streaming_http.sse import SseEvent


def responses_request(
    model: str,
    input_value: str | Sequence[dict[str, Any]],
    max_output_tokens: int,
    *,
    store: bool,
    previous_response_id: str | None = None,
    stream: bool = True,
) -> ProtocolRequest:
    if max_output_tokens < 0:
        raise ValueError("Responses max_output_tokens must be non-negative")
    payload: dict[str, Any] = {
        "model": model,
        # Any non-string sequence becomes a list: the JSON encoder takes only list and tuple.
        "input": input_value if isinstance(input_value, str) else list(input_value),
        "max_output_tokens": max_output_tokens,
        "temperature": 0,
        "reasoning": {"effort": "none"},
        "store": store,
        "stream": stream,
    }
    if previous_response_id is not None:
        payload["previous_response_id"] = previous_response_id
    return ProtocolRequest(
        protocol="openai_responses",
        path="/v1/responses",
        payload=payload,
        stream=stream,
    )


class ResponsesStreamAdapter:
    _OUTPUT_TYPES = {
        "response.output_text.delta",
        "response.reasoning_text.delta",
        "response.function_call_arguments.delta",
        "response.reasoning_summary_text.delta",
        "response.custom_tool_call_input.delta",
    }
    _TERMINAL_TYPES = {
        "response.completed",
        "response.incomplete",
        "response.failed",
    }

    _TERMINAL_STATUS = {
        "response.completed": "completed",
        "response.incomplete": "incomplete",
        "response.failed": "failed",
    }

    def __init__(self) -> None:
        self._created_id: str | None = None
        self._done_items: set[tuple[int, str]] = set()  # (output_index, item id) after output_item.done

    def consume(self, event: SseEvent) -> list[ProtocolEvent]:
        try:
            payload = json.loads(event.data)
        except json.JSONDecodeError as error:
            raise ServeProtocolError("Responses SSE data is not JSON") from error
        if not isinstance(payload, dict):
            raise ServeProtocolError("Responses SSE payload is not an object")
        event_type = payload.get("type")
        if not isinstance(event_type, str):
            raise ServeProtocolError("Responses SSE payload has no type")
        if event.event != "message" and event.event != event_type:
            raise ServeProtocolError("Responses event header and payload type differ")
        response = payload.get("response")
        response_id = response.get("id") if isinstance(response, dict) else None
        if not isinstance(response_id, str):
            response_id = None
        if event_type in self._TERMINAL_TYPES and (self._created_id is not None or event_type != "response.failed"):
            # The terminal belongs to the response that was accepted: same id, and the status its type names.
            # (A failure may come before any response.created.)
            if self._created_id is None:
                raise ServeProtocolError("Responses terminal event before response.created")
            if not isinstance(response, dict) or response_id != self._created_id:
                raise ServeProtocolError("Responses terminal event does not belong to the accepted response")
            if response.get("status") != self._TERMINAL_STATUS[event_type]:
                raise ServeProtocolError(f"{event_type} carries status {response.get('status')!r}")
        # One stream is one response: another id would attach another response's events to this sample.
        if event_type != "response.created" and self._created_id and response_id and response_id != self._created_id:
            raise ServeProtocolError(f"Responses {event_type} belongs to another response")
        if event_type == "response.output_item.done":
            item = payload.get("item")
            item_id = item.get("id") if isinstance(item, dict) else None
            output_index = payload.get("output_index")
            if isinstance(item_id, str) and item_id and isinstance(output_index, int):
                self._done_items.add((output_index, item_id))
        if event_type == "response.created":
            if response_id is None or self._created_id is not None:
                raise ServeProtocolError("Responses response.created has no id, or repeats")
            self._created_id = response_id
            return [
                ProtocolEvent(
                    "accepted",
                    event_type,
                    event.received_ns,
                    payload=payload,
                    response_id=response_id,
                )
            ]
        if event_type in self._OUTPUT_TYPES:
            # RX-744: output belongs to an accepted response; a delta before response.created is not its first
            # output (an early error, handled above and below, stays permitted).
            if self._created_id is None:
                raise ServeProtocolError("Responses output event before response.created")
            delta = payload.get("delta")
            if isinstance(delta, str) and delta:
                output_index, item_id = payload.get("output_index"), payload.get("item_id")
                if (isinstance(output_index, int) and isinstance(item_id, str)
                        and (output_index, item_id) in self._done_items):
                    raise ServeProtocolError(f"Responses {event_type} after its item was done")
                return [
                    ProtocolEvent(
                        "model_output",
                        event_type,
                        event.received_ns,
                        payload=payload,
                        response_id=response_id,
                        output=delta,
                    )
                ]
        if event_type in self._TERMINAL_TYPES:
            if event_type == "response.failed":
                error = response.get("error") if isinstance(response, dict) else None
                return [
                    ProtocolEvent(
                        "error",
                        event_type,
                        event.received_ns,
                        payload=payload,
                        response_id=response_id,
                        error_code=(
                            error.get("code") if isinstance(error, dict) and isinstance(error.get("code"), str) else None
                        ),
                        error_message=(
                            error.get("message")
                            if isinstance(error, dict) and isinstance(error.get("message"), str)
                            else None
                        ),
                    )
                ]
            return [
                ProtocolEvent(
                    "terminal",
                    event_type,
                    event.received_ns,
                    payload=payload,
                    response_id=response_id,
                )
            ]
        return [
            ProtocolEvent(
                "metadata",
                event_type,
                event.received_ns,
                payload=payload,
                response_id=response_id,
            )
        ]
