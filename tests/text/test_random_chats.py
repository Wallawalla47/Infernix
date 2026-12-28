"""Random conversations through the C++ chat-template renderer and through Jinja2 with Transformers' settings: the same text, or both refuse.

The conversations hold what clients send and nobody writes into a fixture: control characters, white space of every kind, template syntax and
special-token spellings in the text, numbers at the ends of their range, empty and missing fields, tool results without their calls.

  python tests/text/test_random_chats.py PATH/infernix_jinja_test [SEED [COUNT]]
"""

from __future__ import annotations

import json
from pathlib import Path
import random
import subprocess
import sys

from jinja2 import nodes
from jinja2.ext import Extension
from jinja2.sandbox import ImmutableSandboxedEnvironment

ROOT = Path(__file__).resolve().parents[2]
TEMPLATES = ("qwen3_6", "qwen3_8", "inkling2", "reasoning_effort_froggeric_v225_chat_template")
PIECES = ["a", "B", " ", "  ", "\n", "\t", "\r\n", "\u00a0", "\u3000", "\u200b", "\u2028", "\u0085", "\x1c", "\x7f", "\x00", "\x1b", "\u00e9", "e\u0301", "\u00df",
          "\u0130", "\u5317\u4eac", "\U0001f30f", "\\", "\"", "'", "</tool_response>", "<tool_response>", "<think>", "</think>", "<tool_call>", "<|im_end|>",
          "{{ x }}", "{% if %}", "0", "1.5", "true", "None", "null", "/", "~", "&", "<b>", "%", "\ufeff", "\ufffd"]
NUMBERS = [0, -0.0, 1, -1, 1.0, 0.1, 1e-5, 1e-4, 0.0001234, 123456789.125, 1e17, 1e21, 1e22, 1e100, 5e-324, 1.7976931348623157e308, 2**31, 2**53, 2**53 + 1,
           2**63 - 1, -(2**63), 100000.0, 3.0e10, 0.30000000000000004]


class Generation(Extension):
    """{% generation %}: Transformers' mark around an assistant's text, which renders what it holds."""

    tags = {"generation"}

    def parse(self, parser):
        line = next(parser.stream).lineno
        body = parser.parse_statements(["name:endgeneration"], drop_needle=True)
        return nodes.CallBlock(self.call_method("_render"), [], [], body).set_lineno(line)

    def _render(self, caller):
        return caller()


def environment():
    def fail(message):
        raise ValueError(message)

    env = ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True, extensions=["jinja2.ext.loopcontrols", Generation])
    env.filters["tojson"] = lambda value, **kwargs: json.dumps(value, **{"ensure_ascii": False, **kwargs})
    env.globals["raise_exception"] = fail
    return env


class Chats:
    def __init__(self, seed):
        self.random = random.Random(seed)

    def text(self, most=6):
        return "".join(self.random.choice(PIECES) for _ in range(self.random.randint(0, most)))

    def value(self, depth=0):
        r = self.random
        kind = r.randint(0, 9 if depth < 3 else 6)
        if kind <= 2:
            return self.text()
        if kind == 3:
            return r.choice(NUMBERS)
        if kind == 4:
            return r.choice([True, False, None])
        if kind == 5:
            return r.randint(-10**6, 10**6)
        if kind == 6:
            return round(r.uniform(-1, 1), 6)
        if kind == 7:
            return [self.value(depth + 1) for _ in range(r.randint(0, 3))]
        return {self.text(3): self.value(depth + 1) for _ in range(r.randint(0, 3))}

    def content(self, role):
        r = self.random
        if r.randint(0, 5) <= 3:
            return self.text(8)
        written = lambda: {"type": "text", "text": self.text()}
        if role not in ("user", "tool"):
            return [written() for _ in range(r.randint(0, 3))]
        return [r.choice([written(), {"type": "image"}, {"type": "image_url", "image_url": {"url": "x"}}]) for _ in range(r.randint(0, 3))]

    def conversation(self):
        r = self.random
        messages = [{"role": "system", "content": self.content("system")}] if r.random() < 0.5 else []
        for _ in range(r.randint(1, 5)):
            role = r.choice(["user", "user", "assistant", "assistant", "tool", "system"])
            message = {"role": role, "content": self.content(role)}
            if role == "assistant":
                if r.random() < 0.5:
                    message["reasoning_content"] = r.choice([self.text(), None, "", self.text(10)])
                if r.random() < 0.6:
                    message["tool_calls"] = [{"id": f"c{i}", "type": "function",
                                              "function": {"name": r.choice(["get", "a_b", "x-y"]),
                                                           "arguments": {self.text(3): self.value() for _ in range(r.randint(0, 4))}}}
                                             for i in range(r.randint(0, 3))]
                    if r.random() < 0.3:
                        message["content"] = None
            if role == "tool" and r.random() < 0.7:
                message["tool_call_id"] = f"c{r.randint(0, 3)}"
            messages.append(message)
        context = {"messages": messages, "add_generation_prompt": r.random() < 0.7}
        if r.random() < 0.5:
            context["tools"] = [{"type": "function", "function": {"name": f"f{i}", "description": self.text(), "parameters": self.value()}} for i in range(r.randint(0, 3))]
        for name, chance, values in (("enable_thinking", 0.5, [True, False]), ("preserve_thinking", 0.4, [True, False]),
                                     ("reasoning_effort", 0.4, ["low", "medium", "xhigh", "high", 0.35, 0.0, 0.99, 1, "none"]), ("add_vision_id", 0.3, [True]),
                                     ("continue_final_message", 0.2, [True])):
            if r.random() < chance:
                context[name] = r.choice(values)
        return context


def main():
    renderer = sys.argv[1]
    seed, count = int(sys.argv[2]) if len(sys.argv) > 2 else 20261228, int(sys.argv[3]) if len(sys.argv) > 3 else 4000
    sources = {name: (ROOT / "tools" / "chat_templates" / f"{name}.jinja").read_text(encoding="utf-8") for name in TEMPLATES}
    env = environment()
    compiled = {name: env.from_string(source) for name, source in sources.items()}
    chats = Chats(seed)
    cases = [(chats.random.choice(TEMPLATES), chats.conversation()) for _ in range(count)]
    lines = "".join(json.dumps({"source": sources[name], "context": context}, ensure_ascii=False) + "\n" for name, context in cases)
    done = subprocess.run([renderer, "--render"], input=lines.encode("utf-8"), capture_output=True, timeout=600)
    answers = [json.loads(line) for line in done.stdout.decode("utf-8").split("\n") if line.strip()]
    if len(answers) != len(cases):
        sys.exit(f"the renderer ended after {len(answers)} of {len(cases)} chats (exit {done.returncode}): {done.stderr[-300:]!r}")
    same = refused = 0
    wrong = []
    for (name, context), answer in zip(cases, answers):
        try:
            expected = compiled[name].render(**json.loads(json.dumps(context)))
        except Exception as error:  # a template's own refusal, or Jinja2's: the renderer has to refuse too
            expected, said = None, f"{type(error).__name__}: {error}"
        if expected is None and not answer["ok"]:
            refused += 1
        elif answer["ok"] and answer["text"] == expected:
            same += 1
        else:
            wrong.append((name, context, said if expected is None else expected, answer.get("text", answer.get("error"))))
    print(f"seed {seed}: {same} chats the same, {refused} refused by both, {len(wrong)} differ")
    for name, context, expected, got in sorted(wrong, key=lambda case: len(json.dumps(case[1])))[:5]:
        at = next((i for i, (a, b) in enumerate(zip(expected, got)) if a != b), min(len(expected), len(got)))
        print(f"{name}: {ascii(json.dumps(context, ensure_ascii=False))[:600]}\n   Jinja2 {ascii(expected[max(0, at - 40):at + 60])}\n   here   {ascii(got[max(0, at - 40):at + 60])}")
    if same < count // 2:
        sys.exit("most chats were refused: the test compares too little")
    if wrong:
        sys.exit(1)


main()
