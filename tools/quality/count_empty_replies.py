"""Count replies that end empty in `--request-log-jsonl` files (candidates LE-04).

Qwen3.8 reports (Qwen3.8 issue #216, Flash-Next HF discussion #50) describe turns that stop with no
visible content: `finish_reason: stop` after an empty answer, or a stop inside the reasoning block that
never closed. The request log keeps each request's generated token ids and whether its published content held
anything but whitespace (`published_content`), so this script classifies every `request_done` record without the
text:

  tool_call           the reply holds at least one structured tool call
  empty_content       a stop (stop_token or stop_string), no tool call, and nothing but whitespace (or
                      end-of-turn tokens) after the last reasoning close
  unclosed_reasoning  thinking was on, a stop, no tool call, and no reasoning close at all
  content             any other stop with visible content
  uncertain           a stop_string reply from a log without published_content whose ids hold text: the excluded
                      stop string is among those ids but was never shown, so the reply may have been empty
  undecodable         with a tokenizer: the reply after the close has ids the tokenizer does not hold and no
                      other visible text, so it is neither shown to be empty nor to have content
  output_limit        the output budget ended the reply
  other               every other finish reason (context_capacity, cancelled)

Rates are grouped by model, sampling temperature, requested reasoning effort and request label, with
the counts, so a group of one request is not mistaken for a rate. Rotated files (FILE.1 ..) are read in
the order given.

  python3.11 -I tools/quality/count_empty_replies.py LOG [LOG ...]
      [--tokenizer-json [MODEL=]tokenizer.json ...] [--json]

`--tokenizer-json` (an artifact's resource/text/tokenizer.json) decodes the tokens after the close, so a
reply of only newlines counts as empty; without it only an end-of-turn token or nothing counts. A log of
several models needs one `MODEL=PATH` per model (MODEL as the log names it): one vocabulary cannot decode
another model's ids.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

STOP_REASONS = ("stop_token", "stop_string")
THINK_CLOSE = "</think>"
END_OF_TURN = ("<|im_end|>", "<|endoftext|>")
TOOL_CALL_OPEN = "<tool_call>"
DEFAULT_IDS = {"</think>": 248069, "<|im_end|>": 248046, "<|endoftext|>": 248044, "<tool_call>": 248058}


def byte_decoder() -> dict[str, int]:
    """The inverse of the byte-level BPE alphabet (GPT-2's bytes_to_unicode)."""
    printable = list(range(33, 127)) + list(range(161, 173)) + list(range(174, 256))
    code = printable[:]
    extra = 0
    for byte in range(256):
        if byte not in printable:
            printable.append(byte)
            code.append(256 + extra)
            extra += 1
    return {chr(c): b for c, b in zip(code, printable)}


class Vocabulary:
    def __init__(self, path: Path | None) -> None:
        self.ids = dict(DEFAULT_IDS)
        self.tokens: dict[int, bytes] = {}
        decoder = byte_decoder()
        if path is None:
            return
        document = json.loads(path.read_text(encoding="utf-8"))
        for added in document.get("added_tokens", ()):
            if added["content"] in self.ids:
                self.ids[added["content"]] = added["id"]
        for token, identifier in document["model"]["vocab"].items():
            self.tokens[identifier] = bytes(decoder.get(char, ord("?")) for char in token)
        # an added token's content is its literal text, not a byte-level BPE spelling
        for added in document.get("added_tokens", ()):
            self.tokens[added["id"]] = added["content"].encode("utf-8")

    def text(self, ids: list[int]) -> tuple[str, bool]:
        """The decoded text of the ids the vocabulary knows, and whether every id was known."""
        data = bytearray()
        known = True
        for identifier in ids:
            token = self.tokens.get(identifier)
            if token is None:
                known = False
                continue
            data.extend(token)
        return data.decode("utf-8", errors="replace"), known


def classify(record: dict, vocabulary: Vocabulary) -> str:
    result = record.get("result") or {}
    finish = result.get("finish_reason")
    if result.get("tool_call_count", 0) > 0:
        return "tool_call"
    if finish == "output_limit":
        return "output_limit"
    if finish not in STOP_REASONS:
        return "other"
    kind = _classify_ids(record, result, vocabulary)
    published = result.get("published_content")
    if type(published) is bool:
        # What the reply showed decides (RX-703): the committed ids end with an excluded stop string it never showed.
        if published:
            return "content"
        return kind if kind in ("empty_content", "unclosed_reasoning") else "empty_content"
    if finish == "stop_string" and kind in ("content", "undecodable"):
        return "uncertain"  # an older log: the ids' text may be only the hidden stop string
    return kind


def _classify_ids(record: dict, result: dict, vocabulary: Vocabulary) -> str:
    """The reply's kind from its committed ids alone."""
    tokens = result.get("generated_token_ids") or []
    close = vocabulary.ids[THINK_CLOSE]
    ends = {vocabulary.ids[name] for name in END_OF_TURN}
    thinking = bool((record.get("request") or {}).get("enable_thinking"))
    if close in tokens:
        tail = tokens[len(tokens) - tokens[::-1].index(close):]
    elif thinking:
        return "unclosed_reasoning"
    else:
        tail = tokens
    tail = [identifier for identifier in tail if identifier not in ends]
    if not tail:
        return "empty_content"
    if vocabulary.tokens:
        text, known = vocabulary.text(tail)
        if text.strip():
            return "content"
        # ids the vocabulary does not hold are not visible text: neither content nor an established empty reply
        return "empty_content" if known else "undecodable"
    return "content"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("logs", nargs="+", type=Path)
    parser.add_argument("--tokenizer-json", action="append", default=[], metavar="[MODEL=]PATH",
                        help="a tokenizer.json; MODEL=PATH binds it to the requests of that model (repeat per model), "
                             "a bare PATH is for a log of one model")
    parser.add_argument("--json", action="store_true", help="print the groups as JSON")
    args = parser.parse_args(argv)

    by_model: dict[str, Vocabulary] = {}
    unbound = None
    for value in args.tokenizer_json:
        model, _, path = value.partition("=")
        if path and model:
            by_model[model] = Vocabulary(Path(path))
        else:
            unbound = Vocabulary(Path(value))
    plain = Vocabulary(None)
    models: set = set()
    used_unbound = False
    groups: dict[tuple, Counter] = defaultdict(Counter)
    total = Counter()
    for path in args.logs:
        with path.open(encoding="utf-8") as handle:
            for number, line in enumerate(handle, 1):
                line = line.strip()
                if not line:
                    continue
                try:
                    record = json.loads(line)
                except json.JSONDecodeError as error:
                    # A live log's last line may be half written: skip it, and say where.
                    print(f"{path}:{number}: skipped, not a JSON record ({error.msg})", file=sys.stderr)
                    continue
                if not isinstance(record, dict) or record.get("event") != "request_done":
                    continue
                request = record.get("request") or {}
                key = (
                    request.get("model"),
                    (request.get("sampling") or {}).get("temperature"),
                    request.get("requested_reasoning_effort"),
                    request.get("label"),
                )
                models.add(key[0])
                if key[0] in by_model:
                    vocabulary = by_model[key[0]]
                elif unbound is not None:
                    vocabulary, used_unbound = unbound, True
                else:
                    vocabulary = plain
                category = classify(record, vocabulary)
                groups[key][category] += 1
                total[category] += 1
    if used_unbound and len(models) > 1:
        # one vocabulary would decode every model's ids as its own: the foreign model's empty rate is invented
        raise SystemExit(f"the log holds {len(models)} models ({sorted(map(str, models))}) but --tokenizer-json "
                         "gives one tokenizer without a MODEL=; bind each model's tokenizer as MODEL=PATH")

    rows = []
    for key in sorted(groups, key=str):
        counts = groups[key]
        requests = sum(counts.values())
        rows.append(
            {
                "model": key[0],
                "temperature": key[1],
                "reasoning_effort": key[2],
                "label": key[3],
                "requests": requests,
                "tokenizer": key[0] in by_model or unbound is not None,
                "counts": dict(counts),
                "empty": counts["empty_content"] + counts["unclosed_reasoning"],
            }
        )
    if args.json:
        json.dump({"groups": rows, "total": dict(total)}, sys.stdout, indent=1)
        print()
        return 0
    print(f"{'model':44} {'temp':>5} {'effort':>8} {'label':>18} {'requests':>9} {'empty':>6}  counts")
    for row in rows:
        temperature = "-" if row["temperature"] is None else str(row["temperature"])  # absent in the log
        print(
            f"{str(row['model'])[:44]:44} {temperature:>5} {str(row['reasoning_effort']):>8} "
            f"{str(row['label'])[:18]:>18} {row['requests']:>9} {row['empty']:>6}  {row['counts']}"
        )
    if models and by_model and any(not row["tokenizer"] for row in rows):
        print("note: groups of a model without a tokenizer (MODEL=PATH) are classified with the default "
              "special-token ids and without decoding the text after the reasoning close", file=sys.stderr)
    requests = sum(total.values())
    empty = total["empty_content"] + total["unclosed_reasoning"]
    print(f"\n{requests} requests, {empty} ended empty ({100.0 * empty / requests:.1f} %)" if requests else "no request_done records")
    return 0


if __name__ == "__main__":
    sys.exit(main())
