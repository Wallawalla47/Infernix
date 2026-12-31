"""Count assistant text in a prepared frequency corpus with the model's Tekken encoder.

These are observed text frequencies, separate from teacher-forced model winners.
Only the train counts are inputs to proposal selection. The held-out split is for
coverage measurements. The manifests record the tokenizer's vocabulary, which the
converter checks when the training counts are passed to --ranking.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from tools.convert.vocabulary import fingerprint, tekken_vocabulary_spellings
from tools.file_set import FileSet

STRATA = ("en_chat", "zh_chat", "other_chat", "code", "math")


def count(path: Path, tokenizer, train_prompts: set[bytes], *, heldout: bool):
    counts = np.zeros((1 + len(STRATA), tokenizer.n_words), dtype="<i8")
    digest = hashlib.sha256()
    records = 0
    with path.open("rb") as stream:
        for records, line in enumerate(stream, 1):
            digest.update(line)
            record = json.loads(line)
            stratum = STRATA.index(record["stratum"]) + 1
            messages = record["messages"]
            prompt = next((m["content"] for m in messages if m["role"] == "user"), None)
            if not isinstance(prompt, str) or not prompt:
                raise ValueError(f"{path}:{records}: missing user prompt")
            key = hashlib.sha256(prompt.encode()).digest()
            if not heldout:
                train_prompts.add(key)
            elif key in train_prompts:
                raise ValueError(f"{path}:{records}: held-out prompt in training corpus")
            for message in messages:
                if message["role"] != "assistant":
                    continue
                text = message["content"]
                if not isinstance(text, str):
                    raise ValueError(f"{path}:{records}: assistant text required")
                ids = tokenizer.encode(text, bos=False, eos=False)
                if ids:
                    if min(ids) < 0 or max(ids) >= tokenizer.n_words:
                        raise ValueError(f"{path}:{records}: token outside vocabulary")
                    np.add.at(counts[stratum], ids, 1)
    counts[0] = counts[1:].sum(axis=0)
    if not counts[0].any():
        raise ValueError(f"{path}: no assistant tokens")
    return counts, {"corpus": str(path), "sha256": digest.hexdigest(), "conversations": records,
                    "split": "heldout" if heldout else "train", "mode": "tekken_assistant_text",
                    "vocab": tokenizer.n_words, "strata": list(STRATA),
                    "tokens": counts.sum(axis=1).tolist(), "distinct": int(np.count_nonzero(counts[0]))}


def write_counts(corpus: Path, out: Path, tokenizer, spelling, version: str, vocabulary: str):
    """`vocabulary`: the fingerprint of the tokenizer that counts (tools/convert/vocabulary.py), recorded with the counts
    because it cannot be told from them afterwards (RX-746)."""
    prompts: set[bytes] = set()
    with FileSet() as files:
        for split in ("train", "heldout"):
            counts, info = count(corpus / f"{split}.jsonl", tokenizer, prompts, heldout=split == "heldout")
            info["mistral_common"] = version
            info["vocabulary_fingerprint"], info["vocabulary_evidence"] = vocabulary, "measured"
            top = np.argsort(-counts[0], kind="stable")[:128]
            info["top_tokens"] = [{"id": int(i), "token": spelling(int(i)).decode("utf-8", errors="replace"),
                                   "count": int(counts[0, i])} for i in top if counts[0, i]]
            data = counts.astype("<i8", copy=False).tobytes()
            info.update(counts_version=1, counts_rows=counts.shape[0], counts_sha256=hashlib.sha256(data).hexdigest())
            files.stage(out / f"ranking.{split}.counts.i64").write_bytes(data)
            files.stage(out / f"ranking.{split}.manifest.json").write_text(
                json.dumps(info, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
            print(split, info["conversations"], info["tokens"], info["distinct"], flush=True)
        files.publish()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpus", type=Path, required=True)
    parser.add_argument("--tokenizer", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    import mistral_common
    from mistral_common.tokens.tokenizers.base import SpecialTokenPolicy
    from mistral_common.tokens.tokenizers.tekken import Tekkenizer

    vocabulary = fingerprint(tekken_vocabulary_spellings(json.loads(args.tokenizer.read_text(encoding="utf-8"))))
    encoder = Tekkenizer.from_file(str(args.tokenizer))
    write_counts(args.corpus, args.out, encoder, lambda i: encoder.id_to_byte_piece(i, SpecialTokenPolicy.KEEP),
                 mistral_common.__version__, vocabulary)


if __name__ == "__main__":
    main()
