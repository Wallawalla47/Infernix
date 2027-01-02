"""Golden token ids for the Mistral 5 tokenizer differential test (text/tokenizer.cpp's Tekken pipeline).

Encodes a corpus with mistral-common's Tekkenizer (no BOS or EOS, as the chat encoder's text runs are encoded) from
the checkpoint's tekken.json and writes the corpus, its ids, the vocabulary fingerprint of mistral-common's spelling
of every id and the tekken.json SHA-256 they belong to. The C++ test (test_tokenizer_golden_real.cpp) loads the same
tekken.json.

The corpus is the shared one (tests/text/tokenizer_corpus.py) plus what tekken's Split pattern distinguishes: number
runs grouped in threes from the right (every length to 13, other number classes, separators), the letter-run case
classes it shares with Inkling, contractions (which tekken does not split off), special-token markers as literal
text (never recognised: control tokens come only from the chat encoder), and the pieces whose bytes are not valid
UTF-8 on their own, joined into valid text.

With --sweep the corpus is instead the qualification run, too large to commit:
  - every ordinary token's bytes that are valid UTF-8, re-encoded;
  - every codepoint (surrogates excepted) in blocks of 64, joined bare, by spaces, by letters of both cases and by
    digits.

  python3.11 generate_tokenizer_golden.py [--sweep] <tekken.json> <golden.json>
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import json
import sys
from pathlib import Path

REPOSITORY = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPOSITORY / "tests" / "text"))

import mistral_common  # noqa: E402
from mistral_common.tokens.tokenizers.base import SpecialTokenPolicy  # noqa: E402
from mistral_common.tokens.tokenizers.tekken import Tekkenizer  # noqa: E402

from tokenizer_corpus import corpus  # noqa: E402

NUMBERS = ["1234567890123"[:n] for n in range(1, 14)]
TEKKEN = [
    *NUMBERS,
    *(" " + n for n in NUMBERS), *("a" + n for n in NUMBERS), *(n + "b" for n in NUMBERS),
    "1,234,567", "1 234 567", "12.345", "3.14159265", "0.0001", "100000000", "2026-12-17", "v1.2.3", "1e10",
    "١٢٣٤٥", "１２３４５", "²³⁴⁵⁶", "½¼¾", "Ⅻ123", "1½2", "12٣٤", "①②③④", "٠١٢٣٤٥٦٧", "۱۲۳۴",
    "x²³", "0x1F2E3D4C", "+44 20 7946 0958", "$1,000,000.00", "99.9%", "#123456", "1234abcd5678",
    # case classes and their backtracking (shared with Inkling's pattern)
    "McDonald", "iPhone", "HTMLParser", "XMLHttpRequest", "ǅungla", "ǄUNGLA", "ʰello", "Σίσυφος", "ΣΊΣΥΦΟΣ",
    "aあB", "क्ष", "İstanbulİ", "ẞß",
    # contractions are ordinary pieces here
    "don't", "DON'T", "it's", "we'll", "it'ſ", "IT'S", "o'clock", "rock'n'roll",
    # special-token markers as literal text
    "[INST]", "[/INST]", "[TOOL_CALLS]", "[ARGS]", "[CALL_ID]", "[THINK]", "[/THINK]", "[SYSTEM_PROMPT]",
    "[/SYSTEM_PROMPT]", "[AVAILABLE_TOOLS]", "[TOOL_RESULTS]", "[MODEL_SETTINGS]", "[IMG]", "[IMG_BREAK]", "<s>",
    "</s>", "<unk>", "<pad>", "<SPECIAL_999>", "[INST]hello[/INST]", "x[TOOL_CALLS]get[ARGS]{\"a\":1}",
    # punctuation runs, slashes and newlines
    "...//", "a.b/c", "!/\n", " ///", "-->\r\n", "?/\r\n/", "</div>\n", "]]>\r\n\r\n", "https://a.b/c/",
    "\tword", "　word", "#word", "@user", "​word", "\u0085word", "-Word", "_word",
]


def ordinary_bytes(tekken: dict) -> list[bytes]:
    config = tekken["config"]
    inner = config["default_vocab_size"] - config["default_num_special_tokens"]
    return [base64.b64decode(item["token_bytes"]) for item in tekken["vocab"][:inner]]


PREFIXES = (b"", b"\xc3", b"\xe4", b"\xe4\xb8", b"\xf0", b"\xf0\x9f", b"\xf0\x9f\x98")
SUFFIXES = (b"", b"\x80", b"\x80\x80", b"\x80\x80\x80")


def split_byte_texts(pieces: list[bytes], limit: int = 400) -> list[str]:
    """Text around the pieces that are not valid UTF-8 alone (tekken.json's null token_str): each such piece completed
    to valid UTF-8 by a lead-byte prefix and continuation-byte suffix, so the piece's bytes occur in the text."""

    out: list[str] = []
    for piece in pieces:
        try:
            piece.decode("utf-8")
            continue
        except UnicodeDecodeError:
            pass
        for prefix in PREFIXES:
            text = next((t for t in (_decoded(prefix + piece + suffix) for suffix in SUFFIXES) if t), None)
            if text:
                out.append(text)
                break
        if len(out) >= limit:
            break
    return out


def _decoded(data: bytes) -> str | None:
    try:
        return data.decode("utf-8")
    except UnicodeDecodeError:
        return None


def sweep(pieces: list[bytes]) -> list[str]:
    out: list[str] = []
    for piece in pieces:
        try:
            out.append(piece.decode("utf-8"))
        except UnicodeDecodeError:
            pass
    points = [c for c in range(0x110000) if not 0xD800 <= c <= 0xDFFF]
    for first in range(0, len(points), 64):
        chars = [chr(c) for c in points[first:first + 64]]
        out.append("".join(chars))
        for joiner in (" ", "a", "A", "1"):
            out.append(joiner.join(chars) + joiner)
    return list(dict.fromkeys(text for text in out if text))


def vocabulary_fingerprint(tokenizer: Tekkenizer) -> str:
    """apps/perplexity vocabulary_fingerprint over mistral-common's spelling of every id (a special token by its name):
    FNV-1a 64 over each id's bytes, each preceded by its length (u32 little-endian), as 16 hex digits. A token ranking
    binds to the vocabulary by it (tools/freq_corpus/bind_ranking.py)."""
    value = 14695981039346656037
    for token_id in range(tokenizer.n_words):
        data = tokenizer.id_to_byte_piece(token_id, SpecialTokenPolicy.KEEP)
        for byte in len(data).to_bytes(4, "little") + data:
            value = ((value ^ byte) * 1099511628211) & 0xFFFFFFFFFFFFFFFF
    return f"{value:016x}"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n", 1)[0])
    parser.add_argument("--sweep", action="store_true")
    parser.add_argument("tekken", type=Path)
    parser.add_argument("golden", type=Path)
    args = parser.parse_args()
    payload = args.tekken.read_bytes()
    tekken = json.loads(payload)
    pieces = ordinary_bytes(tekken)
    tokenizer = Tekkenizer.from_file(str(args.tekken))
    texts = sweep(pieces) if args.sweep else corpus(TEKKEN + split_byte_texts(pieces), size=2800)
    cases = [{"text": text, "ids": tokenizer.encode(text, bos=False, eos=False)} for text in texts]
    golden = {
        "tekken_json_bytes": len(payload),
        "tekken_json_sha256": hashlib.sha256(payload).hexdigest(),
        "mistral_common_version": mistral_common.__version__,
        "vocabulary_fingerprint": vocabulary_fingerprint(tokenizer),
        "cases": cases,
    }
    # One case per line, so a regenerated file diffs by case; nothing is written before every case is encoded.
    head = json.dumps({key: value for key, value in golden.items() if key != "cases"}, ensure_ascii=False, indent=0)
    lines = [json.dumps(case, ensure_ascii=False, separators=(",", ":")) for case in cases]
    args.golden.parent.mkdir(parents=True, exist_ok=True)
    args.golden.write_text(head[:-2] + ',\n"cases": [\n' + ",\n".join(lines) + "\n]\n}\n", encoding="utf-8")
    print(f"{len(cases)} cases, tekken.json {golden['tekken_json_sha256'][:16]}, mistral-common "
          f"{mistral_common.__version__}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
