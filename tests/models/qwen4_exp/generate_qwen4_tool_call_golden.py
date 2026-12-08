"""Golden tool-call parses for Qwen4-35B-A3B (qwen4_35b_a3b-design.md §15, row 18): the release's reference parser,
qwen4_detector.py (SGLang's `--tool-call-parser qwen4`), over generated outputs that cover its rules, which
tests/models/qwen4_exp/test_qwen4_tool_calls.cpp compares with Infernix's parser (strict and tolerant), listing where it
differs by design. The detector is loaded from the checkpoint as it ships, with
SGLang's two base types stubbed (it needs nothing else of SGLang). Python's json reads NaN and Infinity, which the
arguments' JSON cannot carry; no case uses them (the C++ parser keeps them as text).
  python -I -B generate_qwen4_tool_call_golden.py <qwen4_detector.py> <golden.json>
"""
from __future__ import annotations

import hashlib
import importlib.util
import json
import sys
import types
from pathlib import Path


def load_detector(path: Path):
    class BaseFormatDetector:
        def __init__(self):
            self._buffer = ""
            self.current_tool_id = -1
            self.prev_tool_call_arr = []
            self.streamed_args_for_tool = []

    class StreamingParseResult:
        def __init__(self, normal_text="", calls=None):
            self.normal_text = normal_text
            self.calls = calls or []

    class ToolCallItem:
        def __init__(self, tool_index, name, parameters):
            self.tool_index = tool_index
            self.name = name
            self.parameters = parameters

    modules = {name: types.ModuleType(name) for name in (
        "sglang", "sglang.srt", "sglang.srt.function_call", "sglang.srt.function_call.base_format_detector",
        "sglang.srt.function_call.core_types")}
    modules["sglang.srt.function_call.base_format_detector"].BaseFormatDetector = BaseFormatDetector
    modules["sglang.srt.function_call.core_types"].StreamingParseResult = StreamingParseResult
    modules["sglang.srt.function_call.core_types"].ToolCallItem = ToolCallItem
    sys.modules.update(modules)
    spec = importlib.util.spec_from_file_location("qwen4_detector", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.Qwen4Detector


def tool(name, properties):
    return {"type": "function", "function": {"name": name, "description": name,
                                             "parameters": {"type": "object", "properties": properties}}}


TYPED = tool("typed", {
    "s": {"type": "string"}, "i": {"type": "integer"}, "n": {"type": "number"}, "b": {"type": "boolean"},
    "o": {"type": "object"}, "a": {"type": "array"}, "z": {"type": "null"},
    "u": {"anyOf": [{"type": "null"}, {"type": "integer"}]}, "l": {"type": ["null", "integer"]},
    "sl": {"type": ["string", "null"]}, "ei": {"enum": [1, 2, 3]}, "es": {"enum": ["x", "y"]},
    "em": {"enum": [1, "x"]}, "p": {"properties": {"k": {"type": "string"}}}, "it": {"items": {"type": "integer"}},
    "T": {"type": "INTEGER"}})
WEATHER = tool("get_weather", {"city": {"type": "string"}, "days": {"type": "integer"}})
TOOLS = [TYPED, WEATHER]


def call(name, params, crlf=False):
    nl = "\r\n" if crlf else "\n"
    body = "".join(f"<parameter={k}>{nl}{v}{nl}</parameter>{nl}" for k, v in params)
    return f"<tool_call>{nl}<function={name}>{nl}{body}</function>{nl}</tool_call>"


CASES = [
    ("plain text", "The answer is 42.\nNo tools needed."),
    ("partial opener at the end", "Let me check <tool_"),
    ("one call", "I'll check.\n\n" + call("get_weather", [("city", "Paris"), ("days", "3")])),
    ("typed values", call("typed", [("s", "123"), ("i", "7"), ("n", "1.50"), ("b", "true"), ("o", '{"k": [1, 2]}'),
                                    ("a", "[1, \"two\"]"), ("z", "null")])),
    ("values not of their type", call("typed", [("i", "seven"), ("n", "true"), ("b", "True"), ("o", "[1]"),
                                                ("a", "{}"), ("z", "0")])),
    ("integral floats", call("typed", [("i", "5.0"), ("ei", "1e3"), ("T", "-2.0"), ("u", "4.5")])),
    ("unions, lists and enums", call("typed", [("u", "12"), ("l", "null"), ("sl", "null"), ("ei", "2"),
                                               ("es", "x"), ("em", "[1]")])),
    ("properties and items", call("typed", [("p", '{"k": "v"}'), ("it", "[3, 4]"), ("p", "not json")])),
    ("untyped parameters", call("get_weather", [("unit", "42"), ("note", "hello"), ("flag", "null"),
                                                ("obj", ' {"a": 1} ')])),
    ("undeclared tool", call("search", [("q", "cats"), ("limit", "10")])),
    ("two calls with text between and after",
     "Two lookups.\n" + call("get_weather", [("city", "Oslo")]) + "\nand then\n" +
     call("get_weather", [("city", "Rome"), ("days", "2")]) + "\nDone."),
    # Qwen4's template joins a turn's calls directly; Qwen3.5's puts a line break between them.
    ("two calls joined directly", call("get_weather", [("city", "Oslo")]) + call("get_weather", [("city", "Rome")])),
    ("two calls on separate lines",
     call("get_weather", [("city", "Oslo")]) + "\n" + call("get_weather", [("city", "Rome")])),
    ("crlf framing", call("get_weather", [("city", "New\r\nYork"), ("days", "1")], crlf=True)),
    ("missing line break after the opener", "x <tool_call><function=get_weather>\n<parameter=city>\nA\n</parameter>\n"
                                            "</function>\n</tool_call>"),
    ("unclosed call", "Checking.\n<tool_call>\n<function=get_weather>\n<parameter=city>\nLima\n</parameter>\n"),
    ("empty name skipped", call("  ", [("city", "x")]) + "\n" + call("get_weather", [("city", "Kyiv")])),
    ("name stripped", call(" get_weather\t", [("city", "Baku")])),
    ("key kept as written", call("get_weather", [(" city", "Doha"), ("days ", "4")])),
    ("duplicate key", call("get_weather", [("city", "A"), ("days", "1"), ("city", "B")])),
    ("closer text inside a value", call("get_weather", [("city", "a</parameter>b"), ("days", "2")])),
    ("line-start closer inside a value",
     "<tool_call>\n<function=get_weather>\n<parameter=city>\nfirst\n</parameter>\nleftover\n</parameter>\n"
     "<parameter=days>\n5\n</parameter>\n</function>\n</tool_call>"),
    ("opener spelled in prose", "Use the `<tool_call>` tag like this. " + call("get_weather", [("city", "Riga")])),
    ("first call malformed, second complete",
     "<tool_call>\n<function=get_weather>\n<parameter=city>\nX\n</function>\n</tool_call>oops\n" +
     call("get_weather", [("city", "Turin")])),
    ("parameter without a leading line break",
     "<tool_call>\n<function=get_weather>\nnoise<parameter=city>\nA\n</parameter>\n<parameter=days>\n6\n"
     "</parameter>\n</function>\n</tool_call>"),
    ("empty value", call("typed", [("s", ""), ("i", "")])),
    ("multi-line string value", call("typed", [("s", "line one\n  line two\n\nline four")])),
    ("unicode", call("get_weather", [("city", "Zürich ✓"), ("days", "3")])),
    ("nested opener in a value", call("typed", [("s", "<tool_call>\n<function=x>")])),
    ("call with no parameters", "<tool_call>\n<function=get_weather>\n</function>\n</tool_call>"),
]


def main() -> int:
    if len(sys.argv) != 3:
        print(__doc__)
        return 2
    source = Path(sys.argv[1])
    detector_class = load_detector(source)
    cases = []
    for name, text in CASES:
        result = detector_class().detect_and_parse(text, TOOLS)
        calls = [{"name": c.name, "arguments": json.loads(c.parameters)} for c in result.calls]
        # The streaming form ends at the same turn (each byte fed in turn).
        streaming = detector_class()
        content, streamed = "", []
        for ch in text:
            out = streaming.parse_streaming_increment(ch, TOOLS)
            content += out.normal_text
            streamed += [{"name": c.name, "arguments": json.loads(c.parameters)} for c in out.calls]
        if streamed != calls:
            raise SystemExit(f"{name}: the detector's streaming calls differ from its whole parse")
        cases.append({"name": name, "text": text, "content": result.normal_text, "streamed_content": content,
                      "calls": calls})
    golden = {"reference": source.name, "reference_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
              "tools": TOOLS, "cases": cases}
    Path(sys.argv[2]).write_text(json.dumps(golden, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(f"{len(cases)} cases")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
