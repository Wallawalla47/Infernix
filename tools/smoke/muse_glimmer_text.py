"""Section 8 wire smoke for pinned Muse Glimmer NVFP4 experimental text Serve.

Run from the checkout: python -m tools.smoke.muse_glimmer_text --port 8080
against the documented target-only, greedy, no-prefix-reuse loopback server.
This client does not start a server, enable media, or qualify model quality.
"""

from __future__ import annotations

import argparse
import http.client
import json
import math
import sys
import time
from dataclasses import dataclass
from typing import Any, Protocol

from . import serve_contract as contract

REVISION = "10be8b0abc62ea899ac715f7d9ad29517b203604"
TEMPLATE = {"current_date": "2026-12-19", "reasoning_effort": "low"}
CHAT = "/v1/chat/completions"
MESSAGES = "/v1/messages"
MESSAGE_COUNT = MESSAGES + "/count_tokens"
RESPONSES = "/v1/responses"
RESPONSE_COUNT = RESPONSES + "/input_tokens"
BUDGET = 32
# Generated with the same pinned-resource digest checks and independent Jinja/
# tokenizers setup as tests/models/muse_glimmer/generate_frontend_golden.py:
# one user message, no tools, add_generation_prompt=True (ids include BOS).
PROBES = (
    ("Finish this list: 1, 2, 3,", 165),
    ("Finish this list: 1, 2, 3,\nUse one short sentence. Caf\u00e9 \u6771\u4eac \U0001f998 are examples of UTF-8.", 182),
)
# A one-pixel PNG; parsing should reject image input before media acquisition.
PIXEL = ("data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0l"
         "EQVR42mNk+A8AAQUBAScY42YAAAAASUVORK5CYII=")


@dataclass(frozen=True)
class WireReply:
    response: contract.Response
    reads: int


class Post(Protocol):
    def __call__(self, path: str, payload: dict[str, Any], *, stream: bool = False) -> WireReply: ...


class Loopback:
    def __init__(self, port: int, timeout: float):
        self.port = port
        self.timeout = timeout

    def post(self, path: str, payload: dict[str, Any], *, stream: bool = False) -> WireReply:
        connection = http.client.HTTPConnection("127.0.0.1", self.port, timeout=self.timeout)
        headers = {"Content-Type": "application/json",
                   "Accept": "text/event-stream" if stream else "application/json"}
        if path in (MESSAGES, MESSAGE_COUNT):
            headers["anthropic-version"] = "2023-06-01"
        deadline = time.monotonic() + self.timeout
        try:
            connection.request("POST", path, json.dumps(payload, ensure_ascii=False).encode("utf-8"), headers)
            with connection.getresponse() as response:
                chunks: list[bytes] = []
                size = 0
                # read1 decodes HTTP chunking and exposes short byte reads. A
                # network read can bisect CRLF, a JSON field or a UTF-8 scalar.
                # The reused SSE validator only parses complete received bytes.
                width = 31 if stream else 16384
                while True:
                    if time.monotonic() >= deadline:
                        raise contract.ContractError(f"POST {path}: timed out reading body")
                    chunk = response.read1(width)
                    if not chunk:
                        break
                    size += len(chunk)
                    if size > 1 << 20:
                        raise contract.ContractError(f"POST {path}: response exceeds 1 MiB")
                    chunks.append(chunk)
                if response.length not in (None, 0):
                    raise contract.ContractError(f"POST {path}: incomplete HTTP body ({response.length} bytes missing)")
                return WireReply(contract.Response(response.status, response.headers.get_content_type(),
                                                   b"".join(chunks)), len(chunks))
        except (OSError, http.client.HTTPException) as error:
            raise contract.ContractError(f"POST {path}: {error}") from error
        finally:
            connection.close()


def expect(have: bool, path: str, detail: str) -> None:
    if not have:
        raise contract.ContractError(f"POST {path}: {detail}")


def document(reply: WireReply, path: str, status: int = 200) -> dict[str, Any]:
    response = reply.response
    if response.status != status:
        detail = response.body[:600].decode("utf-8", errors="replace")
        raise contract.ContractError(f"POST {path} expected HTTP {status}, got HTTP {response.status}: {detail}")
    expect(response.content_type == "application/json", path, f"expected JSON, got {response.content_type}")
    try:
        data = json.loads(response.body)
    except (UnicodeError, ValueError) as error:
        raise contract.ContractError(f"POST {path}: invalid JSON") from error
    expect(isinstance(data, dict), path, "expected a JSON object")
    return data


def expected_count(actual: Any, expected: int, path: str) -> None:
    expect(type(actual) is int and actual == expected, path,
           f"expected {expected} prompt tokens from pinned Muse tokenizer, got {actual!r}")


def output_count(actual: Any, path: str) -> int:
    expect(type(actual) is int and 0 < actual <= BUDGET, path,
           f"expected 1..{BUDGET} output tokens, got {actual!r}")
    return actual


def usage(data: Any, expected: int, path: str, prompt: str, completion: str) -> tuple[int, int]:
    expect(isinstance(data, dict), path, "missing usage object")
    expected_count(data.get(prompt), expected, path)
    count = output_count(data.get(completion), path)
    total = data.get("total_tokens")
    expect(type(total) is int and total == expected + count, path, "total_tokens does not equal input + output")
    return expected, count


def counted_messages(post: Post, model: str) -> int:
    for value, expected in PROBES:
        prompt = {"model": model, "messages": [{"role": "user", "content": value}],
                  "chat_template_kwargs": TEMPLATE}
        data = document(post(MESSAGE_COUNT, prompt), MESSAGE_COUNT)
        expected_count(data.get("input_tokens"), expected, MESSAGE_COUNT)
        if value != PROBES[0][0]:
            continue
        data = document(post(MESSAGES, {**prompt, "max_tokens": BUDGET, "temperature": 0}), MESSAGES)
        expect(data.get("type") == "message" and data.get("model") == model
               and data.get("role") == "assistant", MESSAGES, "wrong Messages envelope")
        expect(data.get("stop_reason") in ("end_turn", "max_tokens"), MESSAGES, "unexpected stop_reason")
        blocks = data.get("content")
        expect(isinstance(blocks, list) and any(
            isinstance(block, dict) and (
                block.get("type") == "text" and isinstance(block.get("text"), str) and block["text"]
                or block.get("type") == "thinking" and isinstance(block.get("thinking"), str) and block["thinking"]
            ) for block in blocks), MESSAGES, "no assistant output bytes")
        usage_data = data.get("usage")
        try:
            prompt_tokens = contract.anthropic_usage_prompt_tokens(usage_data)
        except contract.ContractError as error:
            raise contract.ContractError(f"POST {MESSAGES}: {error}") from error
        expected_count(prompt_tokens, expected, MESSAGES)
        completion = output_count(usage_data["output_tokens"], MESSAGES)
    return completion


def counted_responses(post: Post, model: str) -> int:
    for value, expected in PROBES:
        prompt = {"model": model, "input": value, "chat_template_kwargs": TEMPLATE}
        data = document(post(RESPONSE_COUNT, prompt), RESPONSE_COUNT)
        expect(data.get("object") == "response.input_tokens", RESPONSE_COUNT, "wrong count response object")
        expected_count(data.get("input_tokens"), expected, RESPONSE_COUNT)
        if value != PROBES[0][0]:
            continue
        payload = {**prompt, "max_output_tokens": BUDGET, "temperature": 0, "store": False}
        data = document(post(RESPONSES, payload), RESPONSES)
        expect(data.get("object") == "response" and data.get("model") == model
               and data.get("store") is False, RESPONSES, "wrong Responses envelope")
        expect(data.get("status") in ("completed", "incomplete"), RESPONSES, "unexpected status")
        _, completion = usage(data.get("usage"), expected, RESPONSES, "input_tokens", "output_tokens")
        try:
            contract.require_responses_usage(data["usage"])
            content, reasoning = contract.response_text(data)
        except contract.ContractError as error:
            raise contract.ContractError(f"POST {RESPONSES}: {error}") from error
        expect(bool(content or reasoning), RESPONSES, "no assistant output bytes")
    return completion


def chat(post: Post, model: str) -> dict[str, Any]:
    prompt, expected = PROBES[0]
    payload = {"model": model, "messages": [{"role": "user", "content": prompt}],
               "chat_template_kwargs": TEMPLATE, "max_completion_tokens": BUDGET, "temperature": 0}
    data = document(post(CHAT, payload), CHAT)
    expect(data.get("object") == "chat.completion" and data.get("model") == model,
           CHAT, "wrong aggregate Chat Completions envelope")
    choices = data.get("choices")
    expect(isinstance(choices, list) and len(choices) == 1 and isinstance(choices[0], dict),
           CHAT, "expected one assistant choice")
    choice = choices[0]
    message = choice.get("message")
    expect(isinstance(message, dict) and message.get("role") == "assistant", CHAT, "missing assistant message")
    finish = choice.get("finish_reason")
    expect(finish in ("stop", "length"), CHAT, "unexpected aggregate finish_reason")
    content = message.get("content", "")
    reasoning = message.get("reasoning_content", "")
    expect(isinstance(content, str) and isinstance(reasoning, str) and bool(content or reasoning),
           CHAT, "no aggregate assistant output bytes")
    aggregate_count = usage(data.get("usage"), expected, CHAT, "prompt_tokens", "completion_tokens")

    reply = post(CHAT, {**payload, "stream": True, "stream_options": {"include_usage": True}}, stream=True)
    if reply.response.status != 200:
        document(reply, CHAT)  # report the original non-200 status and server body, not a generic SSE error
    expect(reply.reads > 1, CHAT, "no fragmented body reads")
    try:
        observed_text, observed_reasoning, observed_finish, observed_usage = contract.parse_openai_stream(reply.response)
        for frame in contract.sse_frames(reply.response.body):
            event, = contract.sse_field(frame, "data")
            if event != "[DONE]":
                chunk = json.loads(event)
                expect(chunk.get("object") == "chat.completion.chunk" and chunk.get("model") == model,
                       CHAT, "wrong streaming Chat Completions envelope")
    except (contract.ContractError, UnicodeError, ValueError, AttributeError) as error:
        raise contract.ContractError(f"POST {CHAT} streaming: {error}") from error
    observed_count = usage(observed_usage, expected, CHAT, "prompt_tokens", "completion_tokens")
    expect((observed_text, observed_reasoning, observed_finish, observed_count)
           == (content, reasoning, finish, aggregate_count), CHAT,
           "greedy streamed text, reasoning, finish or usage differs from aggregate")
    return {"prompt_tokens": expected, "output_tokens": aggregate_count[1],
            "finish": finish, "fragmented_read_count": reply.reads}


def refuse_image(post: Post, model: str) -> None:
    data = document(post(CHAT, {"model": model, "messages": [{"role": "user", "content": [
        {"type": "text", "text": "Describe this."},
        {"type": "image_url", "image_url": {"url": PIXEL}},
    ]}], "max_completion_tokens": 1}), CHAT, 400)
    error = data.get("error")
    expect(isinstance(error, dict) and error.get("code") == "vision_disabled", CHAT,
           f"expected vision_disabled, got {error!r}")


def exercise(port: int, model: str, timeout: float) -> dict[str, Any]:
    post = Loopback(port, timeout).post
    messages = counted_messages(post, model)
    responses = counted_responses(post, model)
    streamed = chat(post, model)
    refuse_image(post, model)
    return {"status": "pass", "model": model, "tokenizer_reference_revision": REVISION,
            "count_probe_tokens": [count for _, count in PROBES], "output_budget": BUDGET,
            "messages_output_tokens": messages, "responses_output_tokens": responses,
            "chat": streamed, "image_refusal": "vision_disabled"}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8080, help="Port of a running Serve on 127.0.0.1")
    parser.add_argument("--model", default="muse-smoke", help="Configured --model-id")
    parser.add_argument("--timeout", type=float, default=120, help="Per-request timeout in seconds")
    args = parser.parse_args(argv)
    if not (0 < args.port <= 65535 and math.isfinite(args.timeout) and args.timeout > 0 and args.model):
        parser.error("require 1..65535 port, positive finite timeout, and a nonempty model ID")
    try:
        print(json.dumps(exercise(args.port, args.model, args.timeout), indent=2))
    except contract.ContractError as error:
        print(f"Muse text wire smoke failed: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
