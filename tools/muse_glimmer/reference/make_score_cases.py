"""Generate public, synthetic prompts with the exact official Muse tokenizer."""
import argparse
import hashlib
import json
from pathlib import Path

from .score_parity import normalize_case

TOKENIZER_SHA = "c9dbee66967b58f31a7c27f723c3760da3526ccd0427578e8905b0abb0031c4d"


def make_cases(tokenizer_json):
    import tokenizers
    path = Path(tokenizer_json)
    with path.open("rb") as f:
        raw = f.read((32 << 20) + 1)
    if len(raw) > 32 << 20 or hashlib.sha256(raw).hexdigest() != TOKENIZER_SHA:
        raise ValueError("expected the pinned official Muse tokenizer bytes")
    tok = tokenizers.Tokenizer.from_str(raw.decode("utf8"))
    if not hasattr(tok, "encode"):
        tok = tok.compile()
    def ids(text):
        return tok.encode(text, add_special_tokens=False).ids
    probes = [" Canberra", " Sydney", " Melbourne", ".", " Canada", " blue", " cycle"]
    candidates = sorted({200001, 200008, *(i for word in probes for i in ids(word))})
    short = [200000, *ids("The capital of Australia is Canberra. It is not Sydney.")]
    words = ("amber", "cedar", "violet", "river", "lantern", "coral", "orchid", "maple", "lemon", "dust")
    text = "".join(f"Ledger {i:03}: {words[i % 10]} holds parcel {i * 17 % 101:02}.\n" for i in range(300))
    long = [200000, *ids(text)][:2054]
    if len(long) != 2054:
        raise RuntimeError("test prompt did not reach the required window boundary")
    return {name: normalize_case({"token_ids": tokens, "query_positions": rows,
                                  "candidates": candidates, "top_k": 8})
            for name, tokens, rows in (
                ("muse_score_short", short, list(range(len(short) - 1))),
                ("muse_score_window_2048", long, [0, 63, 64, 2046, 2047, 2048, 2049, 2051]),
            )}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tokenizer_json", type=Path)
    parser.add_argument("output_directory", type=Path)
    args = parser.parse_args()
    for name, case in make_cases(args.tokenizer_json).items():
        path = args.output_directory / (name + ".json")
        with path.open("x", encoding="utf8", newline="\n") as f:
            f.write(json.dumps(case, separators=(",", ":")) + "\n")
        print(f"{name}: {len(case['token_ids'])} tokens, {len(case['query_positions'])} probe positions")


if __name__ == "__main__":
    main()
