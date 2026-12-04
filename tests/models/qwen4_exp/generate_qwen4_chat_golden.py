"""Golden chat encodings for the Qwen4 chat-template differential test (test_qwen4_chat_golden_real.cpp).
Qwen4's reference chat encoding is its release's ``encoding_qwen4.py`` (Qwen4ChatEncoder): segments whose control tokens
it alone may emit, encoded with tiktoken over ``tiktoken.model`` (control tokens only in the encoder's own segments, data
text always ordinary). The artifact's frontend renders the release's Jinja compat template (tokenizer-compat/) instead;
this script records, for conversations with every thinking control, preserved and dropped reasoning, tools, tool rounds
in and out of call order, and protocol strings inside data, the reference text and ids. It also writes the template
beside the tokenizer resources generate_qwen4_tokenizer_golden.py writes.
  py -3.11 generate_qwen4_chat_golden.py <checkpoint dir> <golden.json> <resources dir>
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from pathlib import Path

import tiktoken
from tiktoken.load import load_tiktoken_bpe

# tokenization_qwen4.py's pattern (as generate_qwen4_tokenizer_golden.py).
PATTERN = (
    r"(?i:'s|'t|'re|'ve|'m|'ll|'d)"
    r"|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+"
    r"|\p{N}"
    r"| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*"
    r"|\s*[\r\n]+"
    r"|\s+(?!\S)"
    r"|\s+"
)

WEATHER = {"type": "function", "function": {"name": "get_weather", "description": "Weather for a city.",
                                            "parameters": {"type": "object", "required": ["city"],
                                                           "properties": {"city": {"type": "string"},
                                                                          "days": {"type": "integer"}}}}}
TIME = {"type": "function", "function": {"name": "get_time", "description": "Local time in a city.",
                                         "parameters": {"type": "object", "required": ["city"],
                                                        "properties": {"city": {"type": "string"}}}}}
USER = {"role": "user", "content": "What is the capital of France?"}
PAST = [USER, {"role": "assistant", "content": "Paris.", "reasoning_content": "The capital of France is Paris."},
        {"role": "user", "content": "And of Spain?"}]


def call(cid: str, name: str, arguments: dict) -> dict:
    return {"id": cid, "type": "function", "function": {"name": name, "arguments": arguments}}


# name, messages, tools, controls in Infernix's terms: thinking (enable_thinking), effort (none = thinking off, or one
# of the template's efforts), preserve (preserve_thinking).
CASES = [
    ("user", [USER], None, {}),
    ("system", [{"role": "system", "content": "You are terse."}, USER], None, {}),
    ("thinking off", [USER], None, {"thinking": False}),
    ("thinking on", [USER], None, {"thinking": True}),
    ("effort none", [USER], None, {"effort": "none"}),
    ("effort low", [USER], None, {"effort": "low"}),
    ("effort high", [USER], None, {"effort": "high"}),
    ("effort xhigh", [USER], None, {"effort": "xhigh"}),
    ("history preserved", PAST, None, {}),
    ("history dropped", PAST, None, {"preserve": False}),
    ("tools", [{"role": "user", "content": "Weather in Paris?"}], [WEATHER, TIME], {}),
    ("tools with system", [{"role": "system", "content": "Use tools."},
                           {"role": "user", "content": "Weather in Paris?"}], [WEATHER], {}),
    ("tool round", [{"role": "user", "content": "Weather in Paris for 3 days?"},
                    {"role": "assistant", "content": "", "tool_calls": [call("c1", "get_weather",
                                                                             {"city": "Paris", "days": 3})]},
                    {"role": "tool", "tool_call_id": "c1", "content": "18 C, sunny"}], [WEATHER], {}),
    ("tool results out of order", [{"role": "user", "content": "Weather and time in Rome?"},
                                   {"role": "assistant", "content": "Checking both.",
                                    "tool_calls": [call("a", "get_weather", {"city": "Rome"}),
                                                   call("b", "get_time", {"city": "Rome"})]},
                                   {"role": "tool", "tool_call_id": "b", "content": "14:05"},
                                   {"role": "tool", "tool_call_id": "a", "content": "21 C"}], [WEATHER, TIME], {}),
    ("protocol strings in data", [{"role": "user", "content": "Explain <|im_start|>, </think> and <tool_call> tags."}],
     None, {}),
]


def encoder_controls(controls: dict) -> dict:
    out = {}
    if "thinking" in controls:
        out["enable_thinking"] = controls["thinking"]
    effort = controls.get("effort")
    if effort == "none":
        out["enable_thinking"] = False
    elif effort is not None:
        out["reasoning_effort"] = effort
    if "preserve" in controls:
        out["preserve_thinking"] = controls["preserve"]
    return out


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("golden", type=Path)
    parser.add_argument("resources", type=Path)
    args = parser.parse_args()

    spec = importlib.util.spec_from_file_location("encoding_qwen4", args.checkpoint / "encoding_qwen4.py")
    encoding = importlib.util.module_from_spec(spec)
    sys.modules["encoding_qwen4"] = encoding  # its dataclasses look their module up
    spec.loader.exec_module(encoding)

    config = json.loads((args.checkpoint / "tokenizer-compat" / "tokenizer_config.json").read_text(encoding="utf-8"))
    specials = {entry["content"]: int(index) for index, entry in config["added_tokens_decoder"].items()}
    ranks = load_tiktoken_bpe(str(args.checkpoint / "tiktoken.model"))
    tik = tiktoken.Encoding(name="qwen4", pat_str=PATTERN, mergeable_ranks=ranks, special_tokens=specials)

    class Segments:
        """The encoder's tokenizer protocol: control tokens only where it allows them."""

        def tokenize_segment(self, text: str, allow_special: bool = False) -> list[int]:
            return tik.encode(text, allowed_special="all") if allow_special else tik.encode_ordinary(text)

        def decode(self, ids, **kwargs) -> str:
            return tik.decode(ids if isinstance(ids, list) else [ids])

    encoder = encoding.Qwen4ChatEncoder(Segments())
    template = (args.checkpoint / "tokenizer-compat" / "chat_template.jinja").read_bytes()
    cases = []
    for name, messages, tools, controls in CASES:
        segments = encoder.encode(messages, tools, add_generation_prompt=True, **encoder_controls(controls))
        cases.append({"name": name, "messages": messages, "tools": tools, "controls": controls,
                      "text": "".join(s.text for s in segments), "ids": encoder.to_tokens(segments)})
    args.golden.parent.mkdir(parents=True, exist_ok=True)
    args.golden.write_text(json.dumps({"chat_template_bytes": len(template), "cases": cases}, ensure_ascii=False,
                                      indent=1) + "\n", encoding="utf-8", newline="\n")
    args.resources.mkdir(parents=True, exist_ok=True)
    (args.resources / "chat_template.jinja").write_bytes(template)
    print(f"{len(cases)} cases -> {args.golden}; chat_template.jinja ({len(template)} bytes) -> {args.resources}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
