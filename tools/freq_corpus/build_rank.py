"""The rank order of a model's vocabulary from its measured counts, and how well it covers held-out text.

    python tools/freq_corpus/build_rank.py --train ranking.train.counts.i64 [more.counts.i64 ...] \
        --heldout ranking.heldout.counts.i64 --groundtruth groundtruth.counts.i64 --tokenizer tokenizer.json --out OUT_DIR

Each stratum's argmax counts are normalised to frequencies and mixed by WEIGHTS (English text and code first). Tokens are
ordered by that mix, ties and never-predicted tokens by their count in the corpus text, then by id; the tokenizer's special
tokens come first, so a shortlist of any length can stop a turn or open a tool call. Several --train files are added
(a measurement extended later). Writes rank.order.i32 (int32 LE [vocab]) and coverage.report.json: the share of the held-out
split's argmax positions each shortlist length holds, per stratum and under the same mix.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path

import numpy as np

STRATA = ("en_chat", "zh_chat", "other_chat", "code", "math")
WEIGHTS = {"en_chat": 0.50, "zh_chat": 0.20, "other_chat": 0.12, "code": 0.15, "math": 0.03}
GRID = (1024, 2048, 4096, 8192, 16384, 32768, 49152, 65536, 98304, 131072, 163840)


def read_counts(path: Path) -> np.ndarray:
    """A file of int64 LE counts, none negative; a trailing partial count is refused by byte length."""
    size = path.stat().st_size
    if size % 8:
        raise ValueError(f"{path}: {size} bytes is not a whole number of int64 counts")
    data = np.fromfile(path, dtype="<i8")
    if data.size * 8 != size:
        raise ValueError(f"{path}: read {data.size * 8} of {size} bytes")
    if data.size and int(data.min()) < 0:
        raise ValueError(f"{path}: negative counts")
    return data


def rows_of(path: Path, vocab: int, rows: int) -> np.ndarray:
    data = read_counts(path)
    if data.size != vocab * rows:
        raise ValueError(f"{path}: {data.size * 8} bytes, expected {rows} rows of {vocab} int64 counts ({vocab * rows * 8} bytes)")
    counts = data.reshape(rows, vocab)
    if not np.array_equal(counts[1:].sum(axis=0), counts[0]):
        raise ValueError(f"{path}: the total row is not the sum of the strata rows")
    return counts


def special_ids(tokenizer: Path) -> np.ndarray:
    added = json.loads(tokenizer.read_text(encoding="utf-8"))["added_tokens"]
    ids = np.asarray(sorted(int(token["id"]) for token in added if token.get("special")), dtype=np.int64)
    if ids.size and int(ids[0]) < 0:
        raise ValueError(f"{tokenizer}: a special token has a negative id ({int(ids[0])})")
    return ids


def mixed(counts: np.ndarray) -> np.ndarray:
    """WEIGHTS' mix of the strata rows' frequencies ([1 + strata, vocab] counts)."""
    out = np.zeros(counts.shape[1], dtype=np.float64)
    for i, name in enumerate(STRATA):
        total = int(counts[i + 1].sum())
        if total > 0:
            out += WEIGHTS[name] * counts[i + 1] / total
    return out


def order_of(primary: np.ndarray, secondary: np.ndarray, first: np.ndarray) -> np.ndarray:
    """Descending (primary, secondary), then ascending id; `first` ahead of everything in that same order."""
    order = np.lexsort((np.arange(primary.size), -secondary, -primary))
    forced = np.zeros(primary.size, dtype=bool)
    forced[first] = True
    return np.concatenate((order[forced[order]], order[~forced[order]]))


def held(order: np.ndarray, counts: np.ndarray, rows: int) -> float:
    return float(counts[order[:rows]].sum()) / max(int(counts.sum()), 1)


def mixed_coverage(order: np.ndarray, counts: np.ndarray, rows: int) -> float:
    """The held-out share of a shortlist under WEIGHTS ([1 + strata, vocab] counts)."""
    return sum(WEIGHTS[name] * held(order, counts[i + 1], rows) for i, name in enumerate(STRATA))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--train", type=Path, nargs="+", required=True)
    parser.add_argument("--heldout", type=Path, required=True)
    parser.add_argument("--groundtruth", type=Path, required=True)
    parser.add_argument("--tokenizer", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    # Each measurement is counted once, and the held-out split is not also a training input.
    for i, first in enumerate(args.train):
        for second in args.train[i + 1 :]:
            if first.exists() and second.exists() and first.samefile(second):
                raise ValueError(f"{first}: the same --train file is given twice ({second})")
        if first.exists() and args.heldout.exists() and first.samefile(args.heldout):
            raise ValueError(f"{first}: the --heldout file is also a --train input")

    corpus = read_counts(args.groundtruth)
    vocab = corpus.size
    train = sum(rows_of(path, vocab, 1 + len(STRATA)) for path in args.train)
    heldout = rows_of(args.heldout, vocab, 1 + len(STRATA))
    for split, counts in (("train", train), ("held-out", heldout)):
        empty = [name for i, name in enumerate(STRATA) if WEIGHTS[name] > 0 and int(counts[i + 1].sum()) == 0]
        if empty:
            raise ValueError(f"the {split} counts hold no positions for the weighted strata {empty}")
    special = special_ids(args.tokenizer)
    if special.size == 0 or special[-1] >= vocab:
        raise ValueError("the tokenizer's special tokens must lie in the vocabulary")

    order = order_of(mixed(train), corpus, special)
    if not np.array_equal(np.sort(order), np.arange(vocab)):
        raise ValueError("the rank order is not a permutation of the vocabulary")

    args.out.mkdir(parents=True, exist_ok=True)
    path = args.out / "rank.order.i32"
    rank_bytes = order.astype("<i4").tobytes()
    report = {
        "artifact_type": "token_rank_coverage",
        "schema_version": 2,
        "vocab": vocab,
        "rank_by": "the strata's argmax frequencies under stratum_weights, then corpus-text counts, then id; special tokens first",
        "stratum_weights": WEIGHTS,
        "special_tokens": int(special.size),
        "rank_sha256": hashlib.sha256(rank_bytes).hexdigest(),
        "train_positions": {name: int(train[i + 1].sum()) for i, name in enumerate(STRATA)},
        "heldout_positions": {name: int(heldout[i + 1].sum()) for i, name in enumerate(STRATA)},
        "tokens_the_model_predicted_in_train": int(np.count_nonzero(train[0])),
        "heldout_coverage": {
            "weighted": {str(rows): mixed_coverage(order, heldout, rows) for rows in GRID},
            **{name: {str(rows): held(order, heldout[i + 1], rows) for rows in GRID} for i, name in enumerate(STRATA)},
        },
    }
    # Both files are staged beside their names before either replaces an existing one.
    report_path = args.out / "coverage.report.json"
    staged = [(path, rank_bytes), (report_path, json.dumps(report, indent=1).encode("utf-8"))]
    stages = [target.with_name(target.name + ".tmp") for target, _ in staged]
    replaced: list[tuple[Path, bytes | None]] = []
    try:
        for stage, (_, data) in zip(stages, staged):
            stage.write_bytes(data)
        for stage, (target, _) in zip(stages, staged):
            old = target.read_bytes() if target.is_file() else None
            os.replace(stage, target)
            replaced.append((target, old))
    except BaseException:
        for target, old in reversed(replaced):  # a rank is never left without its matching report
            if old is None:
                target.unlink(missing_ok=True)
            else:
                target.write_bytes(old)
        raise
    finally:
        for stage in stages:
            stage.unlink(missing_ok=True)
    print(json.dumps({key: report[key] for key in ("train_positions", "heldout_positions", "tokens_the_model_predicted_in_train")}))
    for rows in GRID:
        key = str(rows)
        print(f"{rows:7d}: weighted {report['heldout_coverage']['weighted'][key] * 100:6.2f} %  " +
              "  ".join(f"{name} {report['heldout_coverage'][name][key] * 100:.2f}" for name in STRATA))


if __name__ == "__main__":
    main()
