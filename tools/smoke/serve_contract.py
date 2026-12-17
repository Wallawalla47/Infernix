"""Exercise the implemented Infernix HTTP product contract with the standard library."""

from __future__ import annotations

import argparse
import json
import re
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from typing import Any

# A one-pixel PNG. The target frontend performs its normal resize/patch expansion.
_IMAGE_DATA_URI = (
    "data:image/png;base64,"
    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mNk+A8AAQUB"
    "AScY42YAAAAASUVORK5CYII="
)


class ContractError(RuntimeError):
    pass


@dataclass(frozen=True)
class Response:
    status: int
    content_type: str
    body: bytes


def request(
    base_url: str,
    method: str,
    path: str,
    payload: Any | None = None,
    *,
    timeout: float = 300,
) -> Response:
    body = None
    headers = {"Accept": "application/json"}
    if payload is not None:
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        headers["Content-Type"] = "application/json"
    req = urllib.request.Request(
        base_url + path, data=body, headers=headers, method=method
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as response:
            return Response(
                status=response.status,
                content_type=response.headers.get_content_type(),
                body=response.read(),
            )
    except urllib.error.HTTPError as error:
        detail = error.read().decode("utf-8", errors="replace")
        raise ContractError(
            f"{method} {path} returned HTTP {error.code}: {detail}"
        ) from error


def json_response(
    base_url: str,
    method: str,
    path: str,
    payload: Any | None = None,
    *,
    timeout: float = 300,
) -> dict[str, Any]:
    response = request(base_url, method, path, payload, timeout=timeout)
    if response.status != 200 or response.content_type != "application/json":
        raise ContractError(
            f"{method} {path} returned status={response.status} content-type={response.content_type}"
        )
    try:
        value = json.loads(response.body)
    except json.JSONDecodeError as error:
        raise ContractError(f"{method} {path} returned invalid JSON") from error
    if not isinstance(value, dict):
        raise ContractError(f"{method} {path} did not return a JSON object")
    return value


def wait_for_health(base_url: str, timeout: float) -> None:
    deadline = time.monotonic() + timeout
    last_error: Exception | None = None
    while (remaining := deadline - time.monotonic()) > 0:
        try:
            if json_response(base_url, "GET", "/health", timeout=remaining) == {"status": "ok"}:
                return
        except (ContractError, OSError) as error:  # URLError and socket timeouts are OSErrors
            last_error = error
        time.sleep(min(0.25, max(0.0, deadline - time.monotonic())))
    raise ContractError(
        f"server did not become healthy within {timeout:g}s: {last_error}"
    )


def sse_frames(body: bytes) -> list[list[str]]:
    """The frames of an SSE body as their non-comment lines. Lines end at LF, CRLF or a lone CR only (never at
    Unicode separators such as U+2028 inside a JSON string); every frame, the last included, must be ended by a
    blank line; a frame holding only comments (a keep-alive heartbeat) is dropped."""
    text = body.decode("utf-8")
    if text.startswith("﻿"):
        text = text[1:]
    lines = re.split(r"\r\n|\r|\n", text)
    frames: list[list[str]] = []
    current: list[str] = []
    for line in lines[:-1]:
        if line == "":
            if current:
                frames.append(current)
            current = []
        elif not line.startswith(":"):
            current.append(line)
    if lines[-1] != "" or current:
        raise ContractError("SSE stream ends in an unterminated event")
    return frames


def sse_field(frame: list[str], name: str) -> list[str]:
    values = []
    for line in frame:
        field, sep, value = line.partition(":")
        if field == name:
            values.append(value[1:] if sep and value.startswith(" ") else value)
    return values


def non_negative_int(value: Any) -> bool:
    return type(value) is int and value >= 0


def require_usage(usage: Any, prompt_key: str, completion_key: str) -> tuple[int, int]:
    if not isinstance(usage, dict):
        raise ContractError("response usage is not an object")
    prompt = usage.get(prompt_key)
    completion = usage.get(completion_key)
    if not isinstance(prompt, int) or prompt <= 0:
        raise ContractError(f"invalid {prompt_key}: {prompt!r}")
    if not isinstance(completion, int) or completion < 0:
        raise ContractError(f"invalid {completion_key}: {completion!r}")
    return prompt, completion


def anthropic_usage_prompt_tokens(usage: Any) -> int:
    """The prompt's whole token count from Messages usage: uncached input plus cache creation and cache reads
    (the counters are separate; creation is null when the prefix cache is off)."""
    if not isinstance(usage, dict):
        raise ContractError("response usage is not an object")
    counters = [usage.get("input_tokens"), usage.get("cache_read_input_tokens", 0)]
    creation = usage.get("cache_creation_input_tokens")
    counters.append(0 if creation is None else creation)
    if not all(non_negative_int(value) for value in counters):
        raise ContractError(f"invalid Anthropic prompt token counters: {counters!r}")
    if not non_negative_int(usage.get("output_tokens")):
        raise ContractError(f"invalid output_tokens: {usage.get('output_tokens')!r}")
    return sum(counters)


def expect_unavailable(base_url: str, method: str, path: str, payload: Any | None = None) -> None:
    """The request must be refused with a client error (the record is not retained)."""
    try:
        request(base_url, method, path, payload)
    except ContractError as error:
        if "returned HTTP 4" in str(error):
            return
        raise
    raise ContractError(f"{method} {path} succeeded for a Response that must be unavailable")


def openai_nonstream(
    base_url: str,
    model: str,
    messages: list[dict[str, Any]],
    *,
    max_tokens: int,
    stop: list[str] | None = None,
) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "model": model,
        "messages": messages,
        "max_completion_tokens": max_tokens,
        "temperature": 0,
    }
    if stop is not None:
        payload["stop"] = stop
    response = json_response(base_url, "POST", "/v1/chat/completions", payload)
    choices = response.get("choices")
    if not isinstance(choices, list) or len(choices) != 1:
        raise ContractError("OpenAI response must contain exactly one choice")
    choice = choices[0]
    message = choice.get("message") if isinstance(choice, dict) else None
    if not isinstance(message, dict) or not isinstance(message.get("content"), str):
        raise ContractError("OpenAI response is missing assistant content")
    if choice.get("finish_reason") not in {"stop", "length", "tool_calls"}:
        raise ContractError(
            f"invalid OpenAI finish_reason: {choice.get('finish_reason')!r}"
        )
    prompt, completion = require_usage(
        response.get("usage"), "prompt_tokens", "completion_tokens"
    )
    if completion > max_tokens:
        raise ContractError("OpenAI output exceeds the requested token budget")
    usage = response["usage"]
    if usage.get("total_tokens") != prompt + completion:
        raise ContractError("OpenAI total_tokens does not equal prompt + completion")
    return response


def parse_openai_stream(response: Response) -> tuple[str, str, str, dict[str, Any]]:
    if response.status != 200 or response.content_type != "text/event-stream":
        raise ContractError(
            f"OpenAI stream returned status={response.status} content-type={response.content_type}"
        )
    content: list[str] = []
    reasoning: list[str] = []
    finish_reason: str | None = None
    usage: dict[str, Any] | None = None
    saw_role = False
    saw_done = False
    response_id: str | None = None
    for frame in sse_frames(response.body):
        lines = sse_field(frame, "data")
        if len(lines) != 1 or len(frame) != 1:
            raise ContractError(f"malformed OpenAI SSE block: {frame!r}")
        if lines[0] == "[DONE]":
            if saw_done:
                raise ContractError("OpenAI stream emitted [DONE] more than once")
            saw_done = True
            continue
        if saw_done:
            raise ContractError("OpenAI stream emitted data after [DONE]")
        try:
            event = json.loads(lines[0])
        except json.JSONDecodeError as error:
            raise ContractError("OpenAI stream contained invalid JSON") from error
        if not isinstance(event, dict):
            raise ContractError("OpenAI stream event is not an object")
        # One response: every chunk, the usage chunk included, carries the same id.
        if not isinstance(event.get("id"), str) or response_id not in (None, event["id"]):
            raise ContractError("OpenAI stream chunks do not share one response id")
        response_id = event["id"]
        choices = event.get("choices")
        if not isinstance(choices, list):
            raise ContractError("OpenAI stream event is missing choices")
        event_usage = event.get("usage")
        if event_usage is not None:
            # The usage chunk has no choices, or (compatibility mode) one empty choice: no delta content, no finish.
            if choices and not (
                len(choices) == 1
                and isinstance(choices[0], dict)
                and choices[0].get("delta") == {}
                and choices[0].get("finish_reason") is None
            ):
                raise ContractError("OpenAI usage event contains real output in its choice")
            if usage is not None:
                raise ContractError("OpenAI stream emitted usage more than once")
            if finish_reason is None:
                raise ContractError(
                    "OpenAI stream emitted usage before its finish event"
                )
            usage = event_usage
            continue
        if usage is not None:
            raise ContractError("OpenAI stream emitted an event after usage")
        if len(choices) != 1:
            raise ContractError("ordinary OpenAI stream event must contain one choice")
        if finish_reason is not None:
            raise ContractError("OpenAI stream emitted an event after its finish event")
        choice = choices[0]
        delta = choice.get("delta")
        if not isinstance(delta, dict):
            raise ContractError("OpenAI stream choice is missing delta")
        if "role" in delta:
            if saw_role or delta.get("role") != "assistant":
                raise ContractError("invalid or duplicate assistant-role event")
            saw_role = True
        if "content" in delta:
            if not isinstance(delta["content"], str):
                raise ContractError("OpenAI content delta is not a string")
            content.append(delta["content"])
        if "reasoning_content" in delta:
            if not isinstance(delta["reasoning_content"], str):
                raise ContractError("OpenAI reasoning delta is not a string")
            reasoning.append(delta["reasoning_content"])
        reason = choice.get("finish_reason")
        if reason is not None:
            if finish_reason is not None or reason not in {
                "stop",
                "length",
                "tool_calls",
            }:
                raise ContractError(
                    f"invalid or duplicate OpenAI finish reason: {reason!r}"
                )
            finish_reason = reason
    if not saw_role or not saw_done or finish_reason is None or usage is None:
        raise ContractError(
            "OpenAI stream did not complete its role/finish/usage/[DONE] contract"
        )
    prompt, completion = require_usage(usage, "prompt_tokens", "completion_tokens")
    if usage.get("total_tokens") != prompt + completion:
        raise ContractError(
            "OpenAI streamed total_tokens does not equal prompt + completion"
        )
    return "".join(content), "".join(reasoning), finish_reason, usage


def response_text(response: dict[str, Any]) -> tuple[str, str]:
    output = response.get("output")
    if not isinstance(output, list):
        raise ContractError("Responses output is not an array")
    content: list[str] = []
    reasoning: list[str] = []
    for item in output:
        if not isinstance(item, dict):
            raise ContractError("Responses output contains a non-object Item")
        item_type = item.get("type")
        parts = item.get("content", [])
        if item_type in {"message", "reasoning"} and not isinstance(parts, list):
            raise ContractError(f"Responses {item_type} content is not an array")
        for part in parts:
            if not isinstance(part, dict) or not isinstance(part.get("text"), str):
                raise ContractError("Responses text content part has the wrong shape")
            if part.get("type") == "output_text":
                content.append(part["text"])
            elif part.get("type") == "reasoning_text":
                reasoning.append(part["text"])
            else:
                raise ContractError(
                    f"unexpected Responses content type: {part.get('type')!r}"
                )
    return "".join(content), "".join(reasoning)


def require_responses_usage(usage: Any) -> tuple[int, int]:
    prompt, completion = require_usage(usage, "input_tokens", "output_tokens")
    if usage.get("total_tokens") != prompt + completion:
        raise ContractError("Responses total_tokens does not equal input + output")
    input_details = usage.get("input_tokens_details")
    output_details = usage.get("output_tokens_details")
    if not isinstance(input_details, dict) or not non_negative_int(
        input_details.get("cached_tokens")
    ):
        raise ContractError("Responses cached-token usage is missing or negative")
    if not isinstance(output_details, dict) or not non_negative_int(
        output_details.get("reasoning_tokens")
    ):
        raise ContractError("Responses reasoning-token usage is missing or negative")
    if input_details["cached_tokens"] > prompt or output_details["reasoning_tokens"] > completion:
        raise ContractError("Responses cached or reasoning tokens exceed their totals")
    return prompt, completion


def responses_nonstream(
    base_url: str,
    model: str,
    input_value: Any,
    *,
    store: bool,
    previous_response_id: str | None = None,
) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "model": model,
        "input": input_value,
        "max_output_tokens": 16,
        "temperature": 0,
        "store": store,
    }
    if previous_response_id is not None:
        payload["previous_response_id"] = previous_response_id
    response = json_response(base_url, "POST", "/v1/responses", payload)
    if response.get("object") != "response" or response.get("status") not in {
        "completed",
        "incomplete",
    }:
        raise ContractError("Responses non-streaming envelope has the wrong shape")
    if not isinstance(response.get("id"), str) or not response["id"].startswith(
        "resp_"
    ):
        raise ContractError("Responses non-streaming envelope has an invalid id")
    if response.get("model") != model or response.get("store") is not store:
        raise ContractError("Responses non-streaming request fields were not echoed")
    _, completion = require_responses_usage(response.get("usage"))
    if completion > payload["max_output_tokens"]:
        raise ContractError("Responses output exceeds the requested token budget")
    response_text(response)
    return response


def parse_responses_stream(response: Response) -> tuple[str, str, dict[str, Any]]:
    if response.status != 200 or response.content_type != "text/event-stream":
        raise ContractError(
            "Responses stream returned "
            f"status={response.status} content-type={response.content_type}"
        )
    content: list[str] = []
    reasoning: list[str] = []
    terminal: dict[str, Any] | None = None
    expected_sequence = 0
    created_id: str | None = None
    open_items: set[int] = set()
    for frame in sse_frames(response.body):
        event_lines = sse_field(frame, "event")
        data_lines = sse_field(frame, "data")
        if len(event_lines) != 1 or len(data_lines) != 1 or len(frame) != 2 or data_lines[0] == "[DONE]":
            raise ContractError(f"malformed Responses SSE block: {frame!r}")
        try:
            event = json.loads(data_lines[0])
        except json.JSONDecodeError as error:
            raise ContractError("Responses stream contained invalid JSON") from error
        if not isinstance(event, dict):
            raise ContractError("Responses stream event is not an object")
        event_type = event.get("type")
        if event_type != event_lines[0]:
            raise ContractError("Responses SSE event name differs from JSON type")
        if event.get("sequence_number") != expected_sequence:
            raise ContractError("Responses sequence_number is not contiguous")
        if terminal is not None:
            raise ContractError(
                "Responses stream emitted data after its terminal event"
            )
        # Lifecycle: response.created opens the stream and names the response; items open before their deltas
        # and close before the terminal event, which belongs to the same response.
        if expected_sequence == 0 and event_type != "response.created":
            raise ContractError("Responses stream did not begin with response.created")
        expected_sequence += 1
        envelope = event.get("response")
        if event_type == "response.created":
            if not isinstance(envelope, dict) or not isinstance(envelope.get("id"), str):
                raise ContractError("response.created has no Response id")
            created_id = envelope["id"]
        elif event_type == "response.output_item.added":
            if not non_negative_int(event.get("output_index")) or event["output_index"] in open_items:
                raise ContractError("Responses output item opened twice or without an index")
            open_items.add(event["output_index"])
        elif event_type == "response.output_item.done":
            if event.get("output_index") not in open_items:
                raise ContractError("Responses output item closed without being opened")
            open_items.discard(event["output_index"])
        elif "output_index" in event and event["output_index"] not in open_items:
            raise ContractError(f"{event_type} outside an open output item")
        if event_type == "response.output_text.delta":
            if not isinstance(event.get("delta"), str):
                raise ContractError("Responses output_text delta is not a string")
            content.append(event["delta"])
        elif event_type == "response.reasoning_text.delta":
            if not isinstance(event.get("delta"), str):
                raise ContractError("Responses reasoning delta is not a string")
            reasoning.append(event["delta"])
        elif event_type in {
            "response.completed",
            "response.incomplete",
            "response.failed",
        }:
            value = event.get("response")
            if not isinstance(value, dict):
                raise ContractError("Responses terminal event is missing its Response")
            if value.get("id") != created_id or open_items:
                raise ContractError("Responses terminal event is for another Response or leaves Items open")
            terminal = value
    if terminal is None or terminal.get("status") not in {"completed", "incomplete"}:
        raise ContractError("Responses stream did not terminate successfully")
    terminal_content, terminal_reasoning = response_text(terminal)
    if "".join(content) != terminal_content or "".join(reasoning) != terminal_reasoning:
        raise ContractError("Responses deltas do not reconstruct terminal output Items")
    require_responses_usage(terminal.get("usage"))
    return terminal_content, terminal_reasoning, terminal


def exercise(base_url: str, model: str) -> dict[str, Any]:
    models = json_response(base_url, "GET", "/v1/models")
    entries = models.get("data")
    if (
        models.get("object") != "list"
        or not isinstance(entries, list)
        or len(entries) != 1
    ):
        raise ContractError("model-list response has the wrong shape")
    if entries[0].get("id") != model or entries[0].get("owned_by") != "infernix":
        raise ContractError(
            "model-list response does not identify the configured Infernix model"
        )
    single_model = json_response(base_url, "GET", f"/v1/models/{model}")
    if single_model.get("id") != model:
        raise ContractError("single-model response has the wrong id")

    anthropic_prompt = {
        "model": model,
        "max_tokens": 4,
        "messages": [{"role": "user", "content": "Reply briefly."}],
    }
    counted = json_response(
        base_url, "POST", "/v1/messages/count_tokens", anthropic_prompt
    )
    input_tokens = counted.get("input_tokens")
    if not isinstance(input_tokens, int) or input_tokens <= 0:
        raise ContractError("count_tokens returned a non-positive input_tokens value")

    messages = [{"role": "user", "content": "Reply with a single short word."}]
    stops = ["__INFERNIX_SMOKE_UNLIKELY_STOP__"]
    nonstream = openai_nonstream(base_url, model, messages, max_tokens=4, stop=stops)
    message = nonstream["choices"][0]["message"]
    if nonstream["usage"]["completion_tokens"] <= 0:
        raise ContractError("OpenAI request completed without producing a token")
    if not message.get("content") and not message.get("reasoning_content"):
        raise ContractError("OpenAI request completed without publishing output bytes")
    stream_payload = {
        "model": model,
        "messages": messages,
        "max_completion_tokens": 4,
        "temperature": 0,
        "stop": stops,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    streamed = request(base_url, "POST", "/v1/chat/completions", stream_payload)
    content, reasoning, stream_finish, stream_usage = parse_openai_stream(streamed)
    if not content and not reasoning:
        raise ContractError("OpenAI stream completed without publishing output bytes")
    if (
        not 0
        < stream_usage["completion_tokens"]
        <= stream_payload["max_completion_tokens"]
    ):
        raise ContractError("OpenAI stream violated its output token budget")
    if stream_usage["prompt_tokens"] != nonstream["usage"]["prompt_tokens"]:
        raise ContractError("OpenAI input token count changed for the same messages")

    responses_input = "Reply with a single short word."
    response_count = json_response(
        base_url,
        "POST",
        "/v1/responses/input_tokens",
        {"model": model, "input": responses_input},
    )
    if response_count.get("object") != "response.input_tokens" or not isinstance(
        response_count.get("input_tokens"), int
    ):
        raise ContractError("Responses input_tokens returned the wrong shape")
    response_sync = responses_nonstream(base_url, model, responses_input, store=False)
    response_prompt_tokens, response_output_tokens = require_responses_usage(
        response_sync.get("usage")
    )
    if response_prompt_tokens != response_count["input_tokens"]:
        raise ContractError("Responses input_tokens differs from generation usage")
    # store:false: the Response is not retained for retrieval or as a continuation anchor.
    unstored_id = response_sync.get("id")
    expect_unavailable(base_url, "GET", f"/v1/responses/{unstored_id}")
    expect_unavailable(
        base_url, "POST", "/v1/responses",
        {"model": model, "input": "Continue.", "max_output_tokens": 4, "store": False,
         "previous_response_id": unstored_id},
    )
    response_stream_payload = {
        "model": model,
        "input": responses_input,
        "max_output_tokens": 16,
        "temperature": 0,
        "store": False,
        "stream": True,
    }
    response_stream = request(
        base_url, "POST", "/v1/responses", response_stream_payload
    )
    _, _, response_stream_terminal = parse_responses_stream(response_stream)
    streamed_input_tokens, streamed_output_tokens = require_responses_usage(
        response_stream_terminal.get("usage")
    )
    if streamed_output_tokens > response_stream_payload["max_output_tokens"]:
        raise ContractError("Responses stream violated its output token budget")
    if streamed_input_tokens != response_count["input_tokens"]:
        raise ContractError("Responses stream input count differs from input_tokens")

    stored_response = responses_nonstream(
        base_url, model, "Remember the code word ORCHID. Reply briefly.", store=True
    )
    stored_id = stored_response.get("id")
    if not isinstance(stored_id, str) or not stored_id.startswith("resp_"):
        raise ContractError("stored Response has an invalid id")
    retrieved = json_response(base_url, "GET", f"/v1/responses/{stored_id}")
    if retrieved != stored_response:
        raise ContractError("retrieved Response differs from the created Response")
    input_items = json_response(
        base_url, "GET", f"/v1/responses/{stored_id}/input_items?order=asc"
    )
    if input_items.get("object") != "list" or len(input_items.get("data", [])) != 1:
        raise ContractError("Responses input_items list has the wrong shape")
    continuation_input = "What code word was given? Reply with only that word."
    continuation = responses_nonstream(
        base_url,
        model,
        continuation_input,
        store=True,
        previous_response_id=stored_id,
    )
    standalone_continuation_count = json_response(
        base_url,
        "POST",
        "/v1/responses/input_tokens",
        {"model": model, "input": continuation_input},
    )["input_tokens"]
    continuation_prompt_tokens, _ = require_responses_usage(continuation.get("usage"))
    if continuation.get("previous_response_id") != stored_id or (
        continuation_prompt_tokens <= standalone_continuation_count
    ):
        raise ContractError("previous_response_id did not reconstruct stored context")
    continuation_id = continuation.get("id")
    for response_id in (continuation_id, stored_id):
        deleted = json_response(base_url, "DELETE", f"/v1/responses/{response_id}")
        if deleted != {
            "id": response_id,
            "object": "response.deleted",
            "deleted": True,
        }:
            raise ContractError("Responses delete returned the wrong object")
        expect_unavailable(base_url, "GET", f"/v1/responses/{response_id}")
        expect_unavailable(
            base_url, "POST", "/v1/responses",
            {"model": model, "input": "Continue.", "max_output_tokens": 4, "store": False,
             "previous_response_id": response_id},
        )

    image_messages = [
        {
            "role": "user",
            "content": [
                {"type": "image_url", "image_url": {"url": _IMAGE_DATA_URI}},
                {"type": "text", "text": "What is visible? Answer briefly."},
            ],
        }
    ]
    image_response = openai_nonstream(base_url, model, image_messages, max_tokens=2)
    image_prompt_tokens, _ = require_usage(
        image_response.get("usage"), "prompt_tokens", "completion_tokens"
    )
    # The same adapter, model and text with the image left out: only the image can account for the difference.
    text_only = openai_nonstream(
        base_url, model, [{"role": "user", "content": image_messages[0]["content"][1]["text"]}], max_tokens=2
    )
    text_prompt_tokens, _ = require_usage(
        text_only.get("usage"), "prompt_tokens", "completion_tokens"
    )
    if image_prompt_tokens <= text_prompt_tokens:
        raise ContractError(
            "image request did not expand the prompt through the Vision frontend"
        )

    anthropic = json_response(base_url, "POST", "/v1/messages", anthropic_prompt)
    if anthropic.get("type") != "message" or anthropic.get("role") != "assistant":
        raise ContractError("Anthropic response has the wrong envelope")
    if anthropic.get("stop_reason") not in {"end_turn", "max_tokens", "tool_use"}:
        raise ContractError(
            f"invalid Anthropic stop_reason: {anthropic.get('stop_reason')!r}"
        )
    blocks = anthropic.get("content")
    if not isinstance(blocks, list) or not blocks:
        raise ContractError("Anthropic response content is empty")
    anthropic_prompt_tokens = anthropic_usage_prompt_tokens(anthropic.get("usage"))
    if anthropic_prompt_tokens != input_tokens:
        raise ContractError("Anthropic usage prompt tokens differ from count_tokens")

    return {
        "format": "infernix_serve_contract_v2",
        "model": model,
        "count_tokens": input_tokens,
        "openai_finish_reason": stream_finish,
        "openai_completion_tokens": stream_usage["completion_tokens"],
        "responses_input_tokens": response_prompt_tokens,
        "responses_output_tokens": response_output_tokens,
        "image_prompt_tokens": image_prompt_tokens,
        "anthropic_stop_reason": anthropic["stop_reason"],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-url", default="http://127.0.0.1:18080")
    parser.add_argument("--model", required=True)
    parser.add_argument("--health-timeout", type=float, default=300.0)
    args = parser.parse_args()

    base_url = args.base_url.rstrip("/")
    wait_for_health(base_url, args.health_timeout)
    print(json.dumps(exercise(base_url, args.model), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
