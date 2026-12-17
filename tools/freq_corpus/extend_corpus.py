"""The conversations of a larger prepared corpus that a measured one lacks, for one stratum, in two parts of a given size, so
a ranking can be extended (the tool's counts add up) and its convergence read at the first part.

    python tools/freq_corpus/extend_corpus.py --measured train.jsonl --larger larger/train.jsonl --stratum code \
        --tokenizer tokenizer.json --first-tokens 810000 --out-a part_a.jsonl --out-b part_b.jsonl
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from tokenizers import Tokenizer

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from tools.file_set import FileSet  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--measured", type=Path, required=True)
    parser.add_argument("--larger", type=Path, required=True)
    parser.add_argument("--stratum", required=True)
    parser.add_argument("--tokenizer", type=Path, required=True)
    parser.add_argument("--first-tokens", type=int, required=True, help="assistant tokens of part a")
    parser.add_argument("--out-a", type=Path, required=True)
    parser.add_argument("--out-b", type=Path, required=True)
    args = parser.parse_args()

    # No output may be an input or the other output (opening an output for writing would empty it).
    paths = {"--measured": args.measured, "--larger": args.larger, "--out-a": args.out_a, "--out-b": args.out_b}
    for i, (first_name, first) in enumerate(paths.items()):
        for second_name, second in list(paths.items())[i + 1 :]:
            if first.exists() and second.exists() and first.samefile(second) or first.absolute() == second.absolute():
                raise ValueError(f"{first_name} and {second_name} are the same file ({first})")
    tokenizer = Tokenizer.from_file(str(args.tokenizer))
    with open(args.measured, encoding="utf-8") as measured:
        seen = {json.loads(line)["id"] for line in measured}
    tokens = {"a": 0, "b": 0}
    records = {"a": 0, "b": 0}
    # Both parts are written to files of their own beside their names (never an existing file, such as an input:
    # RX-711) and replace them together, or neither does (RX-709), once the whole larger corpus has been read.
    with FileSet() as files:
        stage = {"a": files.stage(args.out_a), "b": files.stage(args.out_b)}
        with open(args.larger, encoding="utf-8") as larger, open(stage["a"], "w", encoding="utf-8", newline="\n") as a, \
                open(stage["b"], "w", encoding="utf-8", newline="\n") as b:
            for line in larger:
                record = json.loads(line)
                if record["stratum"] != args.stratum or record["id"] in seen:
                    continue
                seen.add(record["id"])  # a conversation repeated in the larger corpus joins one part, once
                part = "a" if tokens["a"] < args.first_tokens else "b"
                for message in record["messages"]:
                    if message["role"] == "assistant":
                        tokens[part] += len(tokenizer.encode(message["content"], add_special_tokens=False).ids)
                records[part] += 1
                (a if part == "a" else b).write(line)
        files.publish()
    print(json.dumps({"conversations": records, "assistant_tokens": tokens}))


if __name__ == "__main__":
    main()
