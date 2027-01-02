"""Golden token ids for the Qwen4 tokenizer differential test (text/tokenizer.cpp's Qwen4 pipeline).

Qwen4's reference tokenizer is tiktoken over the release's `tiktoken.model` with the pattern of its
`tokenization_qwen4.py` (no normalizer; a word that is itself a token is emitted whole). Data text never becomes a
control token there (`encode(..., disallowed_special=())`), so the ids here are `encode_ordinary`'s. The script writes
  <golden>      the corpus and its ids, with the byte count of the tokenizer.json the C++ test loads
  <resources>/  the artifact's (or tokenizer-compat/'s) tokenizer.json, tokenizer_config.json and generation_config.json

The corpus is the shared one (tests/text/tokenizer_corpus.py) plus what separates Qwen4 from Qwen3.5: text that NFC
would recompose (Qwen3.5 normalizes, Qwen4 does not), words that are vocabulary tokens BPE merges would split
differently, and protocol strings inside data (`<think>`, `<|im_start|>`), which must stay ordinary text.

  python3.11 generate_qwen4_tokenizer_golden.py <checkpoint dir> <artifact or tokenizer dir> <golden.json> <resources dir>
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

REPOSITORY = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPOSITORY))
sys.path.insert(0, str(REPOSITORY / "tests" / "text"))

import tiktoken  # noqa: E402
from tiktoken.load import load_tiktoken_bpe  # noqa: E402

from tokenizer_corpus import corpus  # noqa: E402

RESOURCES = ("tokenizer.json", "tokenizer_config.json", "generation_config.json")

# tokenization_qwen4.py's pattern (Qwen3.5's Split pattern).
PATTERN = (
    r"(?i:'s|'t|'re|'ve|'m|'ll|'d)"
    r"|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+"
    r"|\p{N}"
    r"| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*"
    r"|\s*[\r\n]+"
    r"|\s+(?!\S)"
    r"|\s+"
)

QWEN4 = [
    # NFC would recompose these (Qwen3.5 normalizes, Qwen4 keeps the bytes)
    "é", "café", "Café au lait", "Å", "Å", "Ω", "ö ü", "ñ",
    "ẛ̣", "가", "가", "각", "क़", "क़", "Ångström",
    # protocol strings inside data stay text
    "<think>", "</think>", " <think>", "Write a Python function. <think>", "<|im_start|>", "<|im_end|>",
    "<|im_start|>user\nhi<|im_end|>", "<tool_call>", "<function=f>", "<|endoftext|>", "<|MASK|>",
    "Reasoning effort is set to high.",
    # words that are themselves tokens
    " effort", "Reasoning", " assistant", "assistant", "system", " lists", " linked", "pneumonoultramicroscopic",
    "internationalization", " Internationalization", "_____", "------", "!!!!!!!!", "中文分词",
]


def read_resources(source: Path) -> dict[str, bytes]:
    if source.is_dir():
        root = source / "tokenizer-compat" if (source / "tokenizer-compat" / "tokenizer.json").exists() else source
        out = {name: (root / name).read_bytes() for name in RESOURCES if name != "generation_config.json"}
        out["generation_config.json"] = (source / "generation_config.json").read_bytes()
        return out
    from tools.artifact.reader import Artifact

    with Artifact.open(source) as artifact:
        return {name: artifact.read_object(f"resource/text/{name}") for name in RESOURCES}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n", 1)[0])
    parser.add_argument("checkpoint", type=Path, help="the release folder holding tiktoken.model")
    parser.add_argument("source", type=Path, help="an artifact, or a folder of tokenizer resources")
    parser.add_argument("golden", type=Path)
    parser.add_argument("resources", type=Path)
    args = parser.parse_args()
    resources = read_resources(args.source)

    ranks = load_tiktoken_bpe(str(args.checkpoint / "tiktoken.model"))
    encoding = tiktoken.Encoding(name="qwen4", pat_str=PATTERN, mergeable_ranks=ranks, special_tokens={})
    texts = corpus(QWEN4, size=2600)
    cases = [{"text": text, "ids": encoding.encode_ordinary(text)} for text in texts]
    golden = {
        "tokenizer_json_bytes": len(resources["tokenizer.json"]),
        "tokenizer_json_sha256": hashlib.sha256(resources["tokenizer.json"]).hexdigest(),
        "tiktoken_model_sha256": hashlib.sha256((args.checkpoint / "tiktoken.model").read_bytes()).hexdigest(),
        "tiktoken_version": tiktoken.__version__,
        "cases": cases,
    }
    # One case per line, so a regenerated file diffs by case.
    head = json.dumps({key: value for key, value in golden.items() if key != "cases"}, ensure_ascii=False, indent=0)
    lines = [json.dumps(case, ensure_ascii=False, separators=(",", ":")) for case in cases]
    # Nothing is written before the oracle has produced every case: a failure leaves the old inputs beside the old
    # golden. The resources and the golden are then published together.
    args.resources.mkdir(parents=True, exist_ok=True)
    for name, payload in resources.items():
        (args.resources / name).write_bytes(payload)
    args.golden.write_text(head[:-2] + ',\n"cases": [\n' + ",\n".join(lines) + "\n]\n}\n", encoding="utf-8")
    print(f"{len(cases)} cases, tokenizer {golden['tokenizer_json_sha256'][:16]}, tiktoken {tiktoken.__version__}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
