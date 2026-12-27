"""Regenerate the small planning fixture from the pinned Python Jinja/tokenizer oracle."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

from jinja2.sandbox import ImmutableSandboxedEnvironment
from tokenizers import Tokenizer

from generate_frontend_golden import DIGESTS, REVISION, AssistantBlock, fail


TEMPLATE = {"current_date": "2026-12-19", "reasoning_effort": "low"}
PARTS = {
    "image": ["In this image:", {"type": "image"}, " describe what you see."],
    "video": ["In this video:", {"type": "video"}, " describe what you see."],
    "mixed": ["In this image:", {"type": "image"}, " and in this video:",
              {"type": "video"}, " describe what you see."],
}
# Processor output for these two encoded fixture geometries, not an inference
# receipt. The actual native and external processors must observe it independently.
EXPANSION = {
    200092: ("image", "<|image_start|><|patch|><|image_end|>"),
    200091: ("video", "<|vid_start|>Time: 0.0s<|video|><|vid_frame_separator|>Time: 1.5s<|video|><|vid_end|>"),
}
TEACHER = " to=self<|message|>I see distinct colors."
OFFSETS = [0, 4]


def generate(metadata: Path) -> dict[str, Any]:
    for filename, expected in DIGESTS.items():
        actual = hashlib.sha256((metadata / filename).read_bytes()).hexdigest()
        if actual != expected:
            raise ValueError(f"{filename}: expected {expected}, got {actual}")
    env = ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True,
                extensions=[AssistantBlock, "jinja2.ext.loopcontrols"])
    env.globals["raise_exception"] = fail
    env.filters["tojson"] = lambda x, **kw: json.dumps(x, ensure_ascii=False, **kw)
    jinja = env.from_string((metadata / "chat_template.jinja").read_text(encoding="utf-8"))
    tokenizer = Tokenizer.from_file(str(metadata / "tokenizer.json"))
    if hasattr(tokenizer, "compile"):  # tokenizers 1.x: only the compiled form encodes
        tokenizer = tokenizer.compile()

    def ids(text: str) -> list[int]:
        return tokenizer.encode(text, add_special_tokens=False).ids

    cases = []
    for label, prompt in PARTS.items():
        parts = [{"type": "text", "text": part} if isinstance(part,str) else part for part in prompt]
        messages = [{"role": "user", "content": parts}]
        rendered = jinja.render(messages=messages, tools=[], add_generation_prompt=True,
                                bos_token="<|begin_of_text|>", **TEMPLATE)
        unexpanded = ids(rendered)
        assert unexpanded.count(200000) == 1 and unexpanded[0] == 200000
        assert rendered.endswith("<|start|>assistant")
        expected_kinds = [p["type"] for p in parts if p["type"] != "text"]
        expanded, projections = [], []
        for token in unexpanded:
            if token not in EXPANSION:
                expanded.append(token)
                continue
            kind, text = EXPANSION[token]
            item = len(projections)
            assert kind == expected_kinds[item]
            words = ids(text)
            projections.append([[len(expanded) + i, item, j] for j, i in
                                enumerate(p for p, tid in enumerate(words) if tid == token)])
            expanded.extend(words)
        assert len(projections) == len(expected_kinds)
        teacher_ids = ids(TEACHER)
        assert ids(rendered + TEACHER) == unexpanded + teacher_ids
        assert len(teacher_ids) > max(OFFSETS)
        cases.append({"case": label, "messages": messages, "fixture_order": expected_kinds,
                      "unexpanded_ids": unexpanded, "expanded_ids": expanded, "projected_rows":
                          [row for item in projections for row in item],
                      "teacher_ids": teacher_ids, "teacher_offsets": OFFSETS})
    return {"schema": "muse-private-media-planning-golden.v1", "revision": REVISION,
            "tokenizer_sha256": DIGESTS["tokenizer.json"], "template_sha256": DIGESTS["chat_template.jinja"],
            "chat_template_kwargs": TEMPLATE, "cases": cases}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("release_metadata", type=Path)
    parser.add_argument("fixture", type=Path)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    value = generate(args.release_metadata)
    if args.check:
        if json.loads(args.fixture.read_bytes()) != value:
            raise SystemExit("mismatch from pinned Jinja/tokenizer media planning oracle")
        print("Muse media planning oracle verified")
    else:
        # Compact to keep the generated token arrays reviewable without hundreds of lines per prompt.
        rows = [json.dumps(case, ensure_ascii=False, separators=(",", ":")) for case in value.pop("cases")]
        config = json.dumps(value, indent=2, ensure_ascii=False)
        args.fixture.write_bytes((config[:-2] + ',\n  "cases": [\n    ' + ",\n    ".join(rows) + '\n  ]\n}\n').encode("utf-8"))


if __name__ == "__main__":
    main()
