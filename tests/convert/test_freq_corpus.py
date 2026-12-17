"""The frequency-corpus tools (tools/freq_corpus): input validation and all-or-nothing outputs."""

from __future__ import annotations

import importlib.util
import json
import sys
import types
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
VOCAB = 6
STRATA = 5


def load_script(name: str, monkeypatch):
    """Loads tools/freq_corpus/<name>.py with stand-ins for the optional tokenizers and pyarrow packages."""

    class FakeEncoding:
        def __init__(self, ids):
            self.ids = ids

    class FakeTokenizer:
        @staticmethod
        def from_file(path):
            return FakeTokenizer()

        def get_vocab_size(self, with_added_tokens=True):
            return VOCAB

        def encode(self, text, add_special_tokens=False):
            return FakeEncoding([ord(c) % VOCAB for c in text])

        def encode_batch(self, texts, add_special_tokens=False):
            return [self.encode(text) for text in texts]

    tokenizers = types.ModuleType("tokenizers")
    tokenizers.Tokenizer = FakeTokenizer
    pyarrow = types.ModuleType("pyarrow")
    parquet = types.ModuleType("pyarrow.parquet")
    pyarrow.parquet = parquet
    monkeypatch.setitem(sys.modules, "tokenizers", tokenizers)
    monkeypatch.setitem(sys.modules, "pyarrow", pyarrow)
    monkeypatch.setitem(sys.modules, "pyarrow.parquet", parquet)
    spec = importlib.util.spec_from_file_location(f"freq_corpus_{name}", ROOT / "tools" / "freq_corpus" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def write_counts(path: Path, rows: np.ndarray) -> Path:
    np.asarray(rows, dtype="<i8").tofile(path)
    return path


def matrix(strata_rows) -> np.ndarray:
    """[1 + strata, VOCAB] counts whose first row is the total of the strata rows."""
    strata = np.asarray(strata_rows, dtype=np.int64)
    return np.vstack([strata.sum(axis=0), strata])


def populated(seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return matrix(rng.integers(1, 20, size=(STRATA, VOCAB)))


def tokenizer_file(path: Path, special) -> Path:
    path.write_text(json.dumps({"added_tokens": [{"id": i, "special": True} for i in special]}), encoding="utf-8")
    return path


def run_rank(module, monkeypatch, tmp_path, train, heldout, groundtruth=None, special=(0,)):
    paths = []
    for i, matrix_ in enumerate(train):
        paths.append(write_counts(tmp_path / f"train{i}.i64", matrix_))
    held = write_counts(tmp_path / "held.i64", heldout)
    truth = write_counts(tmp_path / "truth.i64", np.arange(VOCAB) if groundtruth is None else groundtruth)
    out = tmp_path / "out"
    argv = ["build_rank", "--train", *map(str, paths), "--heldout", str(held), "--groundtruth", str(truth),
            "--tokenizer", str(tokenizer_file(tmp_path / "tokenizer.json", special)), "--out", str(out)]
    monkeypatch.setattr(sys, "argv", argv)
    module.main()
    return out


def test_rank_builder_accepts_a_valid_measurement(tmp_path, monkeypatch):
    module = load_script("build_rank", monkeypatch)
    out = run_rank(module, monkeypatch, tmp_path, [populated(1)], populated(2))
    order = np.fromfile(out / "rank.order.i32", dtype="<i4")
    assert sorted(order.tolist()) == list(range(VOCAB))
    assert order[0] == 0
    assert not list(out.glob("*.tmp"))


@pytest.mark.parametrize("extra", [b"\x00", b"\x00" * 7])
def test_rank_builder_refuses_a_trailing_partial_count(tmp_path, monkeypatch, extra):
    module = load_script("build_rank", monkeypatch)
    train = write_counts(tmp_path / "train.i64", populated(1))
    train.write_bytes(train.read_bytes() + extra)
    with pytest.raises(ValueError, match="whole number"):
        module.rows_of(train, VOCAB, STRATA + 1)


def test_rank_builder_refuses_a_missing_final_byte(tmp_path, monkeypatch):
    module = load_script("build_rank", monkeypatch)
    train = write_counts(tmp_path / "train.i64", populated(1))
    train.write_bytes(train.read_bytes()[:-1])
    with pytest.raises(ValueError, match="whole number"):
        module.rows_of(train, VOCAB, STRATA + 1)
    truth = tmp_path / "truth.i64"
    truth.write_bytes(b"\x00" * 9)
    with pytest.raises(ValueError, match="whole number"):
        module.read_counts(truth)


@pytest.mark.parametrize("special", [[-1], [-1, 0], [1, 2, 6]])
def test_rank_builder_refuses_special_ids_outside_the_vocabulary(tmp_path, monkeypatch, special):
    module = load_script("build_rank", monkeypatch)
    with pytest.raises(ValueError, match="special"):
        run_rank(module, monkeypatch, tmp_path, [populated(1)], populated(2), special=special)


@pytest.mark.parametrize("special", [[0], [VOCAB - 1], [0, VOCAB - 1]])
def test_rank_builder_accepts_special_ids_at_both_ends(tmp_path, monkeypatch, special):
    module = load_script("build_rank", monkeypatch)
    out = run_rank(module, monkeypatch, tmp_path, [populated(1)], populated(2), special=special)
    order = np.fromfile(out / "rank.order.i32", dtype="<i4")
    assert set(order[: len(special)].tolist()) == set(special)


def test_rank_builder_refuses_negative_counts(tmp_path, monkeypatch):
    module = load_script("build_rank", monkeypatch)
    bad = populated(1)
    bad[0, 0] = -1
    bad[1, 0] = -1
    with pytest.raises(ValueError, match="negative"):
        run_rank(module, monkeypatch, tmp_path, [bad], populated(2))
    with pytest.raises(ValueError, match="negative"):
        run_rank(module, monkeypatch, tmp_path, [populated(1)], bad)


def test_rank_builder_refuses_a_total_row_that_contradicts_the_strata(tmp_path, monkeypatch):
    module = load_script("build_rank", monkeypatch)
    bad = populated(1)
    bad[0] = 0
    with pytest.raises(ValueError, match="sum of the strata"):
        run_rank(module, monkeypatch, tmp_path, [bad], populated(2))


def test_rank_builder_refuses_a_missing_weighted_stratum(tmp_path, monkeypatch):
    module = load_script("build_rank", monkeypatch)
    rows = np.random.default_rng(3).integers(1, 20, size=(STRATA, VOCAB))
    rows[4] = 0
    with pytest.raises(ValueError, match="weighted strata"):
        run_rank(module, monkeypatch, tmp_path, [populated(1)], matrix(rows))


def test_rank_builder_refuses_overlapping_inputs(tmp_path, monkeypatch):
    module = load_script("build_rank", monkeypatch)
    shared = write_counts(tmp_path / "shared.i64", populated(1))
    truth = write_counts(tmp_path / "truth.i64", np.arange(VOCAB))
    tokenizer = tokenizer_file(tmp_path / "tokenizer.json", [0])
    for train, heldout, text in (([shared], shared, "--heldout"), ([shared, shared], write_counts(tmp_path / "h.i64", populated(2)), "twice")):
        argv = ["build_rank", "--train", *map(str, train), "--heldout", str(heldout), "--groundtruth", str(truth),
                "--tokenizer", str(tokenizer), "--out", str(tmp_path / "out")]
        monkeypatch.setattr(sys, "argv", argv)
        with pytest.raises(ValueError, match=text):
            module.main()


def test_rank_builder_keeps_the_existing_pair_when_the_report_cannot_be_written(tmp_path, monkeypatch):
    module = load_script("build_rank", monkeypatch)
    out = tmp_path / "out"
    out.mkdir()
    (out / "rank.order.i32").write_bytes(b"old rank")
    (out / "coverage.report.json").mkdir()  # the report path is unusable
    with pytest.raises(OSError):
        run_rank(module, monkeypatch, tmp_path, [populated(1)], populated(2))
    assert (out / "rank.order.i32").read_bytes() == b"old rank"
    assert not list(out.glob("*.tmp"))


def test_extension_counts_each_new_conversation_once_and_refuses_aliased_files(tmp_path, monkeypatch):
    module = load_script("extend_corpus", monkeypatch)

    def record(identifier, stratum="code"):
        return json.dumps({"id": identifier, "stratum": stratum, "messages": [
            {"role": "user", "content": "q"}, {"role": "assistant", "content": "answer"}]})

    measured = tmp_path / "measured.jsonl"
    measured.write_text(record("old") + "\n", encoding="utf-8")
    larger = tmp_path / "larger.jsonl"
    larger.write_text("\n".join([record("old"), record("new"), record("new"), record("other", "math"), record("last")]) + "\n",
                      encoding="utf-8")
    a, b = tmp_path / "a.jsonl", tmp_path / "b.jsonl"

    def run(out_a, out_b, first=6):
        argv = ["extend_corpus", "--measured", str(measured), "--larger", str(larger), "--stratum", "code", "--tokenizer",
                "t.json", "--first-tokens", str(first), "--out-a", str(out_a), "--out-b", str(out_b)]
        monkeypatch.setattr(sys, "argv", argv)
        module.main()

    # The repeated "new" row crosses the part boundary; it must appear once, and "last" starts part b.
    run(a, b)
    ids = [json.loads(line)["id"] for path in (a, b) for line in path.read_text(encoding="utf-8").splitlines()]
    assert ids == ["new", "last"]

    before = larger.read_bytes()
    for out_a, out_b in ((larger, b), (a, a)):
        with pytest.raises(ValueError, match="same file"):
            run(out_a, out_b)
    assert larger.read_bytes() == before


def make_corpus_inputs(monkeypatch, module, raw: Path, records):
    monkeypatch.setattr(module, "conversations", lambda folder: iter(records))
    argv = ["prepare_corpus", "--raw", str(raw), "--tokenizer", "t.json", "--out", str(raw / "out")]
    return argv


def conversation(identifier, stratum="en_chat", reply="hello"):
    return identifier, stratum, "test", [{"role": "user", "content": "hi"}, {"role": "assistant", "content": reply}]


def test_corpus_preparation_validates_before_it_replaces_outputs(tmp_path, monkeypatch):
    module = load_script("prepare_corpus", monkeypatch)
    raw = tmp_path / "raw"
    raw.mkdir()
    out = raw / "out"
    out.mkdir()
    old = {name: b"old " + name.encode() for name in ("train.jsonl", "heldout.jsonl", "groundtruth.counts.i64", "corpus.manifest.json")}
    for name, data in old.items():
        (out / name).write_bytes(data)

    def run(extra, records=(conversation("a"), conversation("b"))):
        argv = make_corpus_inputs(monkeypatch, module, raw, list(records)) + extra
        monkeypatch.setattr(sys, "argv", argv)
        module.main()

    for fraction in ("0", "1"):
        with pytest.raises(SystemExit):
            run(["--heldout-fraction", fraction])
    with pytest.raises(FileNotFoundError):  # the source manifest is required, and checked first
        run([])
    (raw / "MANIFEST.json").write_text("{}", encoding="utf-8")
    with pytest.raises(ValueError, match="no usable conversation"):
        run([], records=[])
    for name, data in old.items():
        assert (out / name).read_bytes() == data
    assert not list(out.glob("*.tmp"))


def test_corpus_preparation_counts_a_repeated_conversation_once(tmp_path, monkeypatch):
    module = load_script("prepare_corpus", monkeypatch)
    raw = tmp_path / "raw"
    raw.mkdir()
    (raw / "MANIFEST.json").write_text("{}", encoding="utf-8")
    records = [conversation("a"), conversation("a"), conversation("b")]
    monkeypatch.setattr(sys, "argv", make_corpus_inputs(monkeypatch, module, raw, records))
    module.main()
    out = raw / "out"
    rows = [json.loads(line) for name in ("train.jsonl", "heldout.jsonl") for line in (out / name).read_text(encoding="utf-8").splitlines()]
    assert sorted(row["id"] for row in rows) == ["a", "b"]
    # "hello" is five tokens a conversation; the repeated "a" adds none.
    assert int(np.fromfile(out / "groundtruth.counts.i64", dtype="<i8").sum()) == 10
    assert json.loads((out / "corpus.manifest.json").read_text(encoding="utf-8"))["duplicate_ids_dropped"] == 1


def test_corpus_preparation_keeps_the_first_of_an_id_reused_for_other_messages(tmp_path, monkeypatch, capsys):
    """Real sets reuse an id for different messages (WildChat's conversation_hash): the first is kept, not fatal."""
    module = load_script("prepare_corpus", monkeypatch)
    raw = tmp_path / "raw"
    raw.mkdir()
    (raw / "MANIFEST.json").write_text("{}", encoding="utf-8")
    records = [conversation("a"), conversation("a", reply="other"), conversation("b")]
    monkeypatch.setattr(sys, "argv", make_corpus_inputs(monkeypatch, module, raw, records))
    module.main()
    out = raw / "out"
    rows = [json.loads(line) for name in ("train.jsonl", "heldout.jsonl") for line in (out / name).read_text(encoding="utf-8").splitlines()]
    assert sorted(row["id"] for row in rows) == ["a", "b"]
    assert "1 of them with different messages" in capsys.readouterr().out

def test_corpus_preparation_keeps_one_prompt_in_one_split(tmp_path, monkeypatch):
    """DR-342: conversations that open with the same prompt under different ids land in the same split."""
    module = load_script("prepare_corpus", monkeypatch)
    raw = tmp_path / "raw"
    raw.mkdir()
    (raw / "MANIFEST.json").write_text("{}", encoding="utf-8")
    records = [conversation(f"same-{i}", reply=f"reply {i}") for i in range(40)]
    argv = make_corpus_inputs(monkeypatch, module, raw, records) + ["--heldout-fraction", "2"]
    monkeypatch.setattr(sys, "argv", argv)
    module.main()
    out = raw / "out"
    found = {name: [json.loads(line)["id"] for line in (out / name).read_text(encoding="utf-8").splitlines()]
             for name in ("train.jsonl", "heldout.jsonl")}
    assert sum(bool(ids) for ids in found.values()) == 1, found
