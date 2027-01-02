"""Golden token ids for the Mistral 5 chat encoding test (models/mistral5/frontend/chat_encoding.cpp).

Each case is a conversation in Infernix's own terms (the roles, parts, reasoning, tool calls and tool-call ids of
infernix::ChatMessage, the OpenAI tool declarations of PromptOptions::tool_jsons, the reasoning effort and whether the
final assistant message is continued) that the C++ test builds into ChatMessages. It also records Python's own
json.loads / json.dumps(ensure_ascii=False) of tricky and random JSON texts (null where loads raises), the oracle of
the encoder's Python JSON (python_json.h). This script builds the same
conversation as a mistral-common ChatCompletionRequest and records the v15 encoding (BOS, system prompts in place,
[AVAILABLE_TOOLS] and [MODEL_SETTINGS] before the first [INST], [THINK] chunks, [TOOL_CALLS]name[ARGS]json,
[TOOL_RESULTS]) or, for a request mistral-common refuses in serving mode, the refusal. The golden records the
mistral-common version and the tekken.json SHA-256 it belongs to.

The mapping (the encoder's own, docs/maintainer/mistral5_nano-design.md §15):
  - system and developer messages are SystemMessages; user and tool text parts are TextChunks (a lone part: a string);
  - an image part {"image": [width, height]} is an ImageChunk of a solid RGB image of that size (the C++ test gives
    the encoder its grid, image_grid of the same size);
  - an assistant message's reasoning is a closed ThinkChunk before its text;
  - a tool call is ToolCall(id, FunctionCall(name, arguments)); a tool message keeps its tool_call_id;
  - a tool declaration {"type": "function", "function": {...}} is Tool(Function(name, description, parameters));
  - "continue" makes the final assistant message a prefix (AssistantMessage(prefix=True)).

  python3.11 generate_chat_golden.py <tekken.json> <golden.json>
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import struct

import mistral_common
from mistral_common.exceptions import MistralCommonException
from mistral_common.protocol.instruct.chunk import ImageChunk, TextChunk, ThinkChunk
from mistral_common.protocol.instruct.messages import AssistantMessage, SystemMessage, ToolMessage, UserMessage
from mistral_common.protocol.instruct.request import ChatCompletionRequest, JsonSchema, ResponseFormat, ResponseFormats
from mistral_common.protocol.instruct.tool_calls import Function, FunctionCall, Tool, ToolCall
from mistral_common.protocol.instruct.validator import ValidationMode
from mistral_common.tokens.tokenizers.mistral import MistralTokenizer
from PIL import Image

WEATHER = {"type": "function", "function": {"name": "get_weather", "description": "Get the weather in a city.",
           "parameters": {"type": "object", "properties": {"city": {"type": "string"},
                                                           "unit": {"type": "string", "enum": ["c", "f"]}},
                          "required": ["city"]}}}
SEARCH = {"type": "function", "function": {"name": "search", "parameters": {"type": "object", "properties": {
    "query": {"type": "string", "description": "Wörter, 検索"}, "limit": {"type": "integer", "default": 10}}}}}
STRICT = {"type": "function", "function": {"name": "strict_tool", "description": "x", "strict": True,
          "parameters": {"type": "object", "properties": {}}}}


def user(*parts: str | dict) -> dict:
    return {"role": "user", "parts": list(parts)}


def chunk(part: str | dict) -> TextChunk | ImageChunk:
    """A text part, or an image part {"image": [width, height]} as a solid RGB image of that size."""
    if isinstance(part, str):
        return TextChunk(text=part)
    return ImageChunk(image=Image.new("RGB", tuple(part["image"]), (200, 120, 40)))


def system(text: str, role: str = "system") -> dict:
    return {"role": role, "parts": [text]}


def assistant(text: str = "", reasoning: str = "", calls: list | None = None) -> dict:
    out: dict = {"role": "assistant", "parts": [text] if text else []}
    if reasoning:
        out["reasoning"] = reasoning
    if calls:
        out["tool_calls"] = [{"id": i, "name": n, "arguments": a} for i, n, a in calls]
    return out


def tool(call_id: str, text: str) -> dict:
    return {"role": "tool", "parts": [text], "tool_call_id": call_id}


CASES: list[dict] = [
    {"name": "one user", "messages": [user("Hello!")]},
    {"name": "system then user", "messages": [system("You are helpful."), user("What is 2+2?")]},
    {"name": "developer as system", "messages": [system("Be terse.", "developer"), user("Hi")]},
    {"name": "two turns", "messages": [user("What is 2+2?"), assistant("4"), user("And 3+3?")]},
    {"name": "mid system", "messages": [user("a"), assistant("b"), system("New rule."), user("c")]},
    {"name": "two systems", "messages": [system("One."), system("Two."), user("x")]},
    {"name": "consecutive users", "messages": [user("first"), user("second")]},
    {"name": "user parts", "messages": [user("part one ", "part two")]},
    {"name": "consecutive assistants", "messages": [user("q"), assistant("a1"), assistant("a2"), user("q2")]},
    {"name": "markers as text", "messages": [user("[INST]hi[/INST] [TOOL_CALLS]x[ARGS]{} </s> [THINK]")]},
    {"name": "unicode", "messages": [user("Grüße, 世界! 🎉 \u0000 tab\tnewline\n")]},
    {"name": "tools", "tools": [WEATHER, SEARCH], "messages": [user("Weather in Paris?")]},
    {"name": "strict tool", "tools": [STRICT], "messages": [user("x")]},
    {"name": "tools then turns", "tools": [WEATHER],
     "messages": [system("S."), user("u1"), assistant("a1"), user("u2")]},
    {"name": "effort low", "effort": "low", "messages": [user("hi")]},
    {"name": "effort high", "effort": "high", "messages": [user("hi")]},
    {"name": "effort max", "effort": "max", "messages": [user("hi")]},
    {"name": "effort none refused", "effort": "none", "messages": [user("hi")]},
    {"name": "effort medium refused", "effort": "medium", "messages": [user("hi")]},
    {"name": "history thinking", "messages": [user("q"), assistant("answer", reasoning="let me think"), user("q2")]},
    {"name": "tool call and result", "tools": [WEATHER],
     "messages": [user("Weather?"), assistant(calls=[("abc123def", "get_weather", "{\"city\": \"Paris\"}")]),
                  tool("abc123def", "{\"temp\": 21}")]},
    {"name": "tool call with thinking", "tools": [WEATHER],
     "messages": [user("Weather?"),
                  assistant(reasoning="need the tool", calls=[("abc123def", "get_weather", "{\"city\":\"Paris\"}")]),
                  tool("abc123def", "sunny"), assistant("It is sunny."), user("thanks")]},
    {"name": "parallel calls, results reversed", "tools": [WEATHER],
     "messages": [user("Two cities?"),
                  assistant(calls=[("id0000001", "get_weather", "{\"city\": \"Paris\"}"),
                                   ("id0000002", "get_weather", "{\"city\": \"Rome\"}")]),
                  tool("id0000002", "rome: 25"), tool("id0000001", "paris: 21")]},
    {"name": "arguments normalized", "tools": [SEARCH],
     "messages": [user("s"),
                  assistant(calls=[("n00000001", "search",
                                    "{ \"query\" :\"a\\u00e9\\n\\\"q\\\"\", \"limit\": 1.50, \"x\": [1e5, -0.0, 12345678901234567890123,"
                                    " 1E-7, 0.1, 1e16, 123456789012345.6, true, null], \"a\": 1, \"a\": 2 }")]),
                  tool("n00000001", "ok")]},
    {"name": "arguments not JSON", "tools": [SEARCH],
     "messages": [user("s"), assistant(calls=[("n00000002", "search", "query=abc")]), tool("n00000002", "ok")]},
    {"name": "arguments empty", "tools": [SEARCH],
     "messages": [user("s"), assistant(calls=[("n00000003", "search", "")]), tool("n00000003", "ok")]},
    {"name": "arguments NaN", "tools": [SEARCH],
     "messages": [user("s"), assistant(calls=[("n00000004", "search", "{\"v\": NaN, \"w\": -Infinity, \"z\": 1e400}")]),
                  tool("n00000004", "ok")]},
    {"name": "tool content kept as written", "tools": [SEARCH],
     "messages": [user("s"), assistant(calls=[("n00000005", "search", "{}")]), tool("n00000005", "{ \"a\" :  1 }")]},
    {"name": "continue final assistant", "continue": True,
     "messages": [user("Write a haiku."), assistant("Autumn moon   ")]},
    {"name": "continue with thinking", "continue": True,
     "messages": [user("q"), assistant("", reasoning="partial thought")]},
    {"name": "trailing assistant refused", "messages": [user("q"), assistant("a")]},
    {"name": "starts with assistant refused", "messages": [assistant("a"), user("q")]},
    {"name": "unanswered tool call refused", "tools": [WEATHER],
     "messages": [user("q"), assistant(calls=[("abc123def", "get_weather", "{}")])]},
    {"name": "empty system", "messages": [system(""), user("q")]},
    {"name": "system only", "messages": [system("Only a system prompt.")]},
    {"name": "empty user", "messages": [{"role": "user", "parts": []}]},
    {"name": "history reasoning only", "messages": [user("q"), assistant("", reasoning="thought, no answer"), user("q2")]},
    {"name": "text and tool call", "tools": [WEATHER],
     "messages": [user("q"), assistant("Checking.", reasoning="r", calls=[("abc123def", "get_weather", "{}")]),
                  tool("abc123def", "ok")]},
    {"name": "tool content parts", "tools": [WEATHER],
     "messages": [user("q"), assistant(calls=[("abc123def", "get_weather", "{}")]),
                  {"role": "tool", "parts": ["part a ", "part b"], "tool_call_id": "abc123def"}]},
    {"name": "continue text after reasoning", "continue": True,
     "messages": [user("q"), assistant("The answer is ", reasoning="done thinking")]},
    {"name": "unknown tool result refused", "tools": [WEATHER],
     "messages": [user("q"), assistant(calls=[("abc123def", "get_weather", "{}")]), tool("zzz999zzz", "ok")]},
    {"name": "bad call name refused", "tools": [WEATHER],
     "messages": [user("q"), assistant(calls=[("abc123def", "get weather", "{}")]), tool("abc123def", "ok")]},
    {"name": "tool first refused", "messages": [tool("abc123def", "ok"), user("q")]},
    # Response formats: the json_schema model setting (schemas as JSON text: their key order is the client's).
    {"name": "format text", "response_format": {"type": "text"}, "messages": [user("hi")]},
    {"name": "format json_object", "response_format": {"type": "json_object"}, "messages": [user("hi")]},
    {"name": "format schema strict, key order kept", "effort": "low",
     "response_format": {"type": "json_schema", "strict": True,
                         "schema_text": '{"type": "object", "properties": {"b": {"type": "integer"}, '
                                        '"a": {"type": "string", "description": "caf\\u00e9 \\"q\\""}}, '
                                        '"required": ["b", "a"]}'},
     "messages": [user("hi")]},
    {"name": "format schema non-strict, Python numbers", "effort": "max",
     "response_format": {"type": "json_schema", "strict": False,
                         "schema_text": '{"type":"object","properties":{"x":{"type":"number","minimum":1.0,'
                                        '"maximum":1e5,"multipleOf":0.1}}}'},
     "messages": [user("hi")]},
    {"name": "format schema with tools", "tools": [WEATHER],
     "response_format": {"type": "json_schema", "schema_text": '{"type": "object"}'},
     "messages": [user("q")]},
    {"name": "format schema not an object refused",
     "response_format": {"type": "json_schema", "schema_text": "[1]"}, "messages": [user("hi")]},
    # Public API call ids: v13+ accepts any non-empty id but "null", and v15 renders none: the same parallel calls with
    # 9-character ids and with OpenAI/Anthropic-style ids, results in reverse order, encode alike.
    {"name": "parallel calls, native ids, results reversed", "tools": [WEATHER],
     "messages": [user("q"), assistant(calls=[("abc123def", "get_weather", '{"city": "Paris"}'),
                                              ("xyz789uvw", "get_weather", '{"city": "Rome"}')]),
                  tool("xyz789uvw", "rain"), tool("abc123def", "sun")]},
    {"name": "parallel calls, public ids, results reversed", "tools": [WEATHER],
     "messages": [user("q"), assistant(calls=[("call_9f2b1c3a7e5d", "get_weather", '{"city": "Paris"}'),
                                              ("toolu_01AbCdEfGh", "get_weather", '{"city": "Rome"}')]),
                  tool("toolu_01AbCdEfGh", "rain"), tool("call_9f2b1c3a7e5d", "sun")]},
    {"name": "null call id refused", "tools": [WEATHER],
     "messages": [user("q"), assistant(calls=[("null", "get_weather", "{}")]), tool("null", "ok")]},
    # Whole chats (tokenize_chat), validated in the reference's agnostic mode.
    {"name": "whole chat ending with a reply", "whole_chat": True,
     "messages": [user("q"), assistant("A.", reasoning="r")]},
    {"name": "whole chat ending with an unanswered call", "whole_chat": True, "tools": [WEATHER],
     "messages": [user("q"), assistant(calls=[("abc123def", "get_weather", '{"city": "Paris"}')])]},
    {"name": "whole chat with a tool turn", "whole_chat": True, "tools": [WEATHER],
     "messages": [user("q"), assistant(calls=[("abc123def", "get_weather", "{}")]), tool("abc123def", "sunny"),
                  assistant("Sunny.", reasoning="ok")]},
    {"name": "whole chat unknown tool result refused", "whole_chat": True, "tools": [WEATHER],
     "messages": [user("q"), assistant(calls=[("abc123def", "get_weather", "{}")]), tool("zzz999zzz", "ok")]},
    # Images (a part {"image": [width, height]}: a solid RGB image of that size; only its grid reaches the ids).
    {"name": "image after text goes first", "messages": [user("What is this?", {"image": [56, 28]})]},
    {"name": "image before text", "messages": [user({"image": [28, 28]}, "Describe it.")]},
    {"name": "text image text keeps its order", "messages": [user("a", {"image": [100, 37]}, "b")]},
    {"name": "two images", "messages": [user({"image": [30, 30]}, "and", {"image": [60, 90]})]},
    {"name": "text then two images keeps its order", "messages": [user("x", {"image": [28, 28]}, {"image": [29, 29]})]},
    {"name": "image alone, capped", "messages": [user({"image": [1541, 700]})]},
    {"name": "consecutive users with images", "messages": [user("look", {"image": [28, 56]}),
                                                           user("and this", {"image": [28, 28]})]},
    {"name": "image in a later turn", "messages": [user({"image": [40, 40]}), assistant("A cat.", reasoning="r"),
                                                   user("Again:", {"image": [57, 29]})]},
    {"name": "tool result with an image", "tools": [WEATHER],
     "messages": [user("q"), assistant(calls=[("abc123def", "get_weather", "{}")]),
                  {"role": "tool", "parts": ["result", {"image": [40, 30]}], "tool_call_id": "abc123def"}]},
    {"name": "reversed tool results with images go by their calls", "tools": [WEATHER],
     "messages": [user("q"), assistant(calls=[("aaa111aaa", "get_weather", "{}"), ("bbb222bbb", "get_weather", "{}")]),
                  {"role": "tool", "parts": ["small", {"image": [28, 28]}], "tool_call_id": "bbb222bbb"},
                  {"role": "tool", "parts": ["large", {"image": [84, 56]}], "tool_call_id": "aaa111aaa"}]},
    {"name": "system image refused", "messages": [{"role": "system", "parts": ["s", {"image": [28, 28]}]}, user("q")]},
    {"name": "assistant image refused", "whole_chat": True,
     "messages": [user("q"), {"role": "assistant", "parts": ["A", {"image": [28, 28]}]}]},
]


JSON_TEXTS = [
    "0", "-0", "-0.0", "0.0", "1", "-1", "2.5", "1.50", "1e5", "1E-7", "1e22", "1e21", "1e16", "1e15", "1e-4", "1e-5",
    "0.0001", "0.00001", "123456789012345678", "0.1", "0.30000000000000004", "5e-324", "2.2250738585072014e-308",
    "1.7976931348623157e308", "1e309", "-1e309", "1e-400", "-1e-400", "123456789012345.6", "1234567890123456.7",
    "9007199254740993", "9007199254740993.0", "00", "01", "1.", ".5", "1e", "1e+", "1ex", "-", "-a", "+1",
    "NaN", "Infinity", "-Infinity", "nan", "infinity", "true", "false", "null", "True", "None",
    "\"\\u00e9\\u4e16\"", "\"\\ud83d\\ude00\"", "\"tab\\t nl\\n cr\\r bs\\b ff\\f q\\\" sl\\\\ fs\\/\"",
    "\"raw\ttab\"", "\"\\x\"", "\"\\u12\"", "\"ctl \\u0001\\u001f\\u007f\"", "\"Grüße 世界 🎉\"", "\"unterminated",
    " {\"a\" : [ ] , \"b\":{}} ", "{\"a\": 1, \"a\": {\"b\": 2}, \"c\": 3, \"a\": 4}", "[1,2,]", "{\"a\":1,}", "{,}",
    "{\"a\" 1}", "{1: 2}", "[1 2]", "{} x", "[] []", "\ufeff{}", "\t\r\n[\n1\n]\n", "",
    "1" * 4300, "1" * 4301, "-" + "1" * 4300, "[" * 100 + "]" * 100, "{\"k\": " * 50 + "0" + "}" * 50,
]


def json_cases(rng) -> list[dict]:
    """Python's json.loads then json.dumps(ensure_ascii=False) of each text (null: loads raises)."""
    texts = list(JSON_TEXTS)
    for _ in range(300):  # random binary64 values, written by repr
        bits = rng.getrandbits(64)
        texts.append(repr(struct.unpack("<d", struct.pack("<Q", bits))[0]).replace("inf", "Infinity").replace(
            "nan", "NaN"))
    for _ in range(300):  # random decimal literals, rounded by the parse
        digits = "".join(rng.choice("0123456789") for _ in range(rng.randint(1, 25)))
        texts.append(f"{'-' if rng.random() < 0.5 else ''}{digits[0]}.{digits[1:] or '0'}e{rng.randint(-330, 310)}")
    out = []
    for text in texts:
        try:
            dumped: str | None = json.dumps(json.loads(text), ensure_ascii=False)
        except (ValueError, RecursionError):
            dumped = None
        out.append({"text": text, "dumped": dumped})
    return out


def request(case: dict) -> ChatCompletionRequest:
    messages = []
    for m in case["messages"]:
        role = m["role"]
        parts = m.get("parts", [])
        last = m is case["messages"][-1]
        content: str | list = (parts[0] if len(parts) == 1 and isinstance(parts[0], str)
                               else "" if not parts else [chunk(p) for p in parts])
        if role in ("system", "developer"):
            messages.append(SystemMessage(content=content))
        elif role == "user":
            messages.append(UserMessage(content=content))
        elif role == "tool":
            messages.append(ToolMessage(content=content, tool_call_id=m["tool_call_id"]))
        else:
            prefix = case.get("continue", False) and last
            chunks: list = []
            if m.get("reasoning"):
                # A continued final message with reasoning alone continues its thinking.
                open_thinking = prefix and not parts and not m.get("tool_calls")
                chunks.append(ThinkChunk(thinking=m["reasoning"], closed=not open_thinking))
            chunks.extend(chunk(p) for p in parts)
            calls = [ToolCall(id=c["id"], function=FunctionCall(name=c["name"], arguments=c["arguments"]))
                     for c in m.get("tool_calls", [])]
            text = chunks[0].text if len(chunks) == 1 and isinstance(chunks[0], TextChunk) else (chunks or None)
            messages.append(AssistantMessage(content=text, tool_calls=calls or None, prefix=prefix))
    tools = None
    if case.get("tools"):
        tools = [Tool(function=Function(name=t["function"]["name"], description=t["function"].get("description", ""),
                                        parameters=t["function"].get("parameters", {}),
                                        strict=t["function"].get("strict", False)))
                 for t in case["tools"]]
    extra = {}
    if fmt := case.get("response_format"):
        if fmt["type"] == "json_schema":
            extra["response_format"] = ResponseFormat(
                type=ResponseFormats.json_schema,
                json_schema=JsonSchema(name="answer", schema=json.loads(fmt["schema_text"]), strict=fmt.get("strict", False)))
        else:
            extra["response_format"] = ResponseFormat(type=ResponseFormats(fmt["type"]))
    return ChatCompletionRequest(model="mistral5", messages=messages, tools=tools,
                                 reasoning_effort=case.get("effort"), **extra)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("tekken")
    parser.add_argument("golden")
    args = parser.parse_args()
    serving = MistralTokenizer.from_file(args.tekken, mode=ValidationMode.serving)
    agnostic = MistralTokenizer.from_file(args.tekken, mode=ValidationMode.agnostic)
    with open(args.tekken, "rb") as f:
        sha = hashlib.sha256(f.read()).hexdigest()
    out = []
    for case in CASES:
        entry = dict(case)
        try:
            tokenizer = agnostic if case.get("whole_chat") else serving
            entry["tokens"] = tokenizer.encode_chat_completion(request(case)).tokens
        except (MistralCommonException, ValueError, AssertionError) as error:
            entry["refused"] = f"{type(error).__name__}: {error}"
        out.append(entry)
    golden = {"mistral_common": mistral_common.__version__, "tekken_sha256": sha,
              "tekken_json_bytes": os.path.getsize(args.tekken), "cases": out, "json": json_cases(random.Random(20261218))}
    with open(args.golden, "w", encoding="utf-8", newline="\n") as f:
        json.dump(golden, f, ensure_ascii=False, indent=1)
        f.write("\n")
    print(f"{len(out)} cases, {sum('refused' in c for c in out)} refused")


if __name__ == "__main__":
    main()
