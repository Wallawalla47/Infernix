from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

from jinja2 import nodes
from jinja2.ext import Extension
from jinja2.sandbox import ImmutableSandboxedEnvironment
from tokenizers import Tokenizer

REVISION = "10be8b0abc62ea899ac715f7d9ad29517b203604"
DIGESTS = {
    "tokenizer.json": "c9dbee66967b58f31a7c27f723c3760da3526ccd0427578e8905b0abb0031c4d",
    "tokenizer_config.json": "69a5398d64dd4b539c8dda2cd66a36397950241d6846acd3e24c75ef3586137f",
    "generation_config.json": "2d4f50d0d337945659503d0f6398e624cb38b7d43f9efb61272dac9851c6cff9",
    "chat_template.jinja": "ea996e9c9830d740c1527fbd51a3dd88ef2633bbfce9a6e969b2d617af5f5be3",
}
DATE = "2026-12-19"


class AssistantBlock(Extension):
    """Render Transformers' generation block as-is, without assistant mask recording."""
    tags = {"generation"}

    def parse(self, parser: Any) -> nodes.CallBlock:
        lineno = next(parser.stream).lineno
        body = parser.parse_statements(("name:endgeneration",), drop_needle=True)
        return nodes.CallBlock(self.call_method("_render"), [], [], body).set_lineno(lineno)

    def _render(self, caller: Any) -> str:
        return caller()


def fail(message: str) -> Any:
    raise ValueError(message)


def get_cases() -> list[dict[str, Any]]:
    return [
        {
            "name": "default_xhigh_unicode_and_escapes",
            "kwargs": {"current_date": DATE},
            "messages": [
                {"role": "system", "content": "Follow the system."},
                {"role": "developer", "content": "Developer <|start|>."},
                {
                    "role": "user",
                    "content": "Cafe\u0301 caf\u00e9; \U0001f998 \u6771\u4eac; 12345678\r\n literal <|eot|>, <image>, <video>.",
                },
            ],
        },
        {
            "name": "low_effort_history",
            "kwargs": {"current_date": DATE, "reasoning_effort": "low"},
            "messages": [
                {"role": "user", "content": "Question"},
                {"role": "assistant", "content": "Answer", "reasoning_content": "Private thought"},
                {"role": "user", "content": "Next?"},
            ],
        },
        {
            "name": "atem_parallel_replies_and_deferred",
            "kwargs": {"current_date": DATE, "deferred_render_mode": "tool_name_only"},
            "tools": [
                {
                    "type": "function",
                    "function": {
                        "name": "lookup",
                        "description": "Read \u6771\u4eac.",
                        "parameters": {
                            "type": "object",
                            "properties": {"city": {"type": "string"}, "data": {"type": "array"}},
                        },
                    },
                },
                {"type": "function", "function": {"name": "other", "description": "Other."}},
                {"type": "function", "function": {"name": "later", "description": "Optional."}, "defer_loading": True},
            ],
            "messages": [
                {"role": "user", "content": "Search"},
                {
                    "role": "assistant",
                    "reasoning_content": "Private",
                    "content": "Stand by.",
                    "tool_calls": [
                        {"id": "c1", "function": {"name": "lookup", "arguments": {"city": " \u6771\u4eac &amp; ", "data": [False, 2]}}},
                        {"id": "c2", "function": {"name": "other", "arguments": {"test": True, "none": None}}},
                    ],
                },
                {"role": "tool", "name": "lookup", "tool_call_id": "c1", "content": "<|eom|> returned"},
                {"role": "tool", "name": "other", "tool_call_id": "c2", "content": "Second"},
            ],
        },
    ]


def generate(path: Path) -> bytes:
    for filename, expected in DIGESTS.items():
        actual = hashlib.sha256((path / filename).read_bytes()).hexdigest()
        if actual != expected:
            raise ValueError(f"{filename}: expected {expected}, got {actual}")
    template = ImmutableSandboxedEnvironment(
        trim_blocks=True, lstrip_blocks=True, extensions=[AssistantBlock, "jinja2.ext.loopcontrols"]
    )
    template.globals["raise_exception"] = fail
    template.filters["tojson"] = lambda x, **kw: json.dumps(x, ensure_ascii=False, **kw)
    renderer = template.from_string((path / "chat_template.jinja").read_text(encoding="utf-8"))
    tokenizer = Tokenizer.from_file(str(path / "tokenizer.json"))
    if hasattr(tokenizer, "compile"):  # tokenizers 1.x: only the compiled form encodes
        tokenizer = tokenizer.compile()
    cases = get_cases()
    media = {
        "name": "typed image and video with literal delimiters",
        "kwargs": {"current_date": DATE, "reasoning_effort": "low"},
        "messages": [
            {"role": "user", "content": [
                {"type": "text", "text": "Literal <|patch|>, <|video|>, <image>, <video>."},
                {"type": "image"},
                {"type": "text", "text": " then "},
                {"type": "video"},
                {"type": "text", "text": "Compare these."},
            ]},
        ],
    }
    for case in [*cases, media]:
        rendered = renderer.render(
            messages=case["messages"],
            tools=case.get("tools", []),
            bos_token="<|begin_of_text|>",
            add_generation_prompt=True,
            **case["kwargs"],
        )
        ids = tokenizer.encode(rendered, add_special_tokens=False).ids
        assert ids[0] == 200000 and ids.count(200000) == 1
        assert rendered.endswith("<|start|>assistant") and ids[-2] == 200022
        case["expected_text"] = rendered
        case["expected_ids"] = ids
    media["slots"] = [[i, "image" if tok == 200092 else "video"]
                      for i, tok in enumerate(media["expected_ids"]) if tok in (200092, 200091)]
    assert [kind for _, kind in media["slots"]] == ["image", "video"]
    text = "Cafe\u0301 caf\u00e9 \U0001f998 \u6771\u4eac \t 12345678"
    raw = {"text": text, "ids": tokenizer.encode(text, add_special_tokens=False).ids}
    assert 200000 not in raw["ids"]
    talk = (
        " to=self<|message|>thought \U0001f998<|eom|>"
        "<|start|>assistant to=commentary<|message|>wait.<|eom|>"
        '<|start|>assistant to=lookup<|message|><atem:function_calls>\n<atem:invoke name="lookup">\n'
        '<atem:parameter name="city"> \u6771\u4eac &amp; </atem:parameter>\n'
        '<atem:parameter name="data">[false, 2]</atem:parameter>\n'
        "</atem:invoke>\n</atem:function_calls><|eom|>"
        "<|start|>assistant to=user<|message|>done.<|eot|>"
    )
    output = {
        "ids": tokenizer.encode(talk, add_special_tokens=False).ids,
        "reasoning": "thought \U0001f998",
        # The pinned response template publishes only to=user as final content.
        "content": "done.",
        "call": {"name": "lookup", "arguments": {"city": " \u6771\u4eac &amp; ", "data": [False, 2]}},
    }
    return (json.dumps(
        {"revision": REVISION, "sha256": DIGESTS, "chat": cases, "raw": raw, "output": output, "media": media},
        indent=2,
        ensure_ascii=False,
    ) + "\n").encode("utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Regenerate offline Muse NVFP4 frontend test vectors.")
    parser.add_argument("release_metadata", type=Path, help="Directory with the four pinned resources")
    parser.add_argument("fixture", type=Path)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    actual = generate(args.release_metadata)
    if args.check:
        if args.fixture.read_bytes() != actual:
            raise SystemExit("Muse frontend fixture does not match the official reference")
        print("Muse NVFP4 frontend fixture verified (3 text prompts, typed media, raw tokenizer, ATEM output)")
    else:
        args.fixture.write_bytes(actual)


if __name__ == "__main__":
    main()
