"""The rank consumes only the train split's assistant tokens."""
import json

import numpy as np
import pytest

from tools.freq_corpus.tekken_counts import write_counts


class Encoder:
    n_words = 4

    def encode(self, text, *, bos, eos):
        assert not bos and not eos
        return [{"a": 1, "ß": 2, "中": 3, "!": -1}[c] for c in text]


def test_assistant_counts_and_heldout(tmp_path):
    def write(split, prompt, answer):
        record = {"stratum": "code", "messages": [
            {"role": "system", "content": "not counted"},
            {"role": "user", "content": prompt},
            {"role": "assistant", "content": answer},
            {"role": "user", "content": "other"},
            {"role": "assistant", "content": "ß"},
        ]}
        (tmp_path / f"{split}.jsonl").write_text(json.dumps(record) + "\n", encoding="utf-8")

    def run():
        write_counts(tmp_path, tmp_path, Encoder(), lambda i: " aß中"[i].encode(), "test", "0123456789abcdef")

    write("train", "u", "aaßa")
    write("heldout", "v", "中中中中")
    run()
    path = tmp_path / "ranking.train.counts.i64"
    expected = np.zeros((6, 4), dtype="<i8")
    expected[0] = expected[4] = [0, 3, 2, 0]
    assert path.read_bytes() == expected.tobytes()
    assert np.fromfile(tmp_path / "ranking.heldout.counts.i64", dtype="<i8")[:4].tolist() == [0, 0, 1, 4]
    info = json.loads((tmp_path / "ranking.train.manifest.json").read_text(encoding="utf-8"))
    assert (info["vocabulary_fingerprint"], info["vocabulary_evidence"]) == ("0123456789abcdef", "measured")
    assert info["top_tokens"] == [{"id": 1, "token": "a", "count": 3}, {"id": 2, "token": "ß", "count": 2}]
    write("train", "u", "中")
    write("heldout", "u", "a")
    with pytest.raises(ValueError, match="held-out prompt"):
        run()
    assert path.read_bytes() == expected.tobytes()
    write("heldout", "v", "!")
    with pytest.raises(ValueError, match="outside vocabulary"):
        run()
    assert path.read_bytes() == expected.tobytes()
