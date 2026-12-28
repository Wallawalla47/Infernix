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


def load_script(name: str, monkeypatch, real_tokenizers: bool = False, older_tokenizers: bool = False):
    """Loads tools/freq_corpus/<name>.py with stand-ins for the optional tokenizers and pyarrow packages
    (real_tokenizers: the installed tokenizers package; older_tokenizers: one from before 1.0)."""

    class FakeEncoding:
        def __init__(self, ids):
            self.ids = ids

    class FakeTokenizer:
        """As tokenizers 1.x: what from_file returns only compiles; the compiled form encodes. Before 1.0 it encoded itself."""

        @staticmethod
        def from_file(path):
            return FakeCompiled() if older_tokenizers else types.SimpleNamespace(compile=FakeCompiled)

    class FakeCompiled:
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
    if not real_tokenizers:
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


def tokenizer_file(path: Path, special, config_special=()) -> Path:
    """A tokenizer.json of VOCAB tokens whose `special` ids are special added tokens, and beside it a
    tokenizer_config.json whose added_tokens_decoder marks `config_special` special."""
    vocabulary = {f"t{i}": i for i in range(VOCAB) if i not in special}
    added = [{"id": i, "content": f"<s{i}>", "special": True} for i in special]
    path.write_text(json.dumps({"model": {"vocab": vocabulary}, "added_tokens": added}), encoding="utf-8")
    decoder = {str(i): {"content": f"t{i}", "special": True} for i in config_special}
    (path.parent / "tokenizer_config.json").write_text(json.dumps({"added_tokens_decoder": decoder}), encoding="utf-8")
    return path


def run_rank(module, monkeypatch, tmp_path, train, heldout, groundtruth=None, special=(0,), config_special=()):
    paths = []
    for i, matrix_ in enumerate(train):
        paths.append(write_counts(tmp_path / f"train{i}.i64", matrix_))
    held = write_counts(tmp_path / "held.i64", heldout)
    truth = write_counts(tmp_path / "truth.i64", np.arange(VOCAB) if groundtruth is None else groundtruth)
    out = tmp_path / "out"
    argv = ["build_rank", "--train", *map(str, paths), "--heldout", str(held), "--groundtruth", str(truth),
            "--tokenizer", str(tokenizer_file(tmp_path / "tokenizer.json", special, config_special)), "--out", str(out)]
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
    with pytest.raises(ValueError, match="special|invalid tokenizer entry"):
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


def extension_inputs(tmp_path: Path, larger_name: str = "larger.jsonl") -> tuple[Path, Path]:
    def record(identifier):
        return json.dumps({"id": identifier, "stratum": "code", "messages": [
            {"role": "user", "content": "q"}, {"role": "assistant", "content": "answer"}]})

    measured = tmp_path / "measured.jsonl"
    measured.write_text(record("old") + "\n", encoding="utf-8")
    larger = tmp_path / larger_name
    larger.write_text("\n".join(record(i) for i in ("old", "new", "last")) + "\n", encoding="utf-8")
    return measured, larger


def run_extension(module, monkeypatch, measured, larger, out_a, out_b, tokenizer="t.json"):
    monkeypatch.setattr(sys, "argv", ["extend_corpus", "--measured", str(measured), "--larger", str(larger), "--stratum",
                                      "code", "--tokenizer", str(tokenizer), "--first-tokens", "6", "--out-a", str(out_a),
                                      "--out-b", str(out_b)])
    module.main()


def test_extension_replaces_both_parts_or_neither(tmp_path, monkeypatch):
    # RX-709: part b cannot be replaced (a reader holds it), so part a keeps its earlier content too.
    module = load_script("extend_corpus", monkeypatch)
    measured, larger = extension_inputs(tmp_path)
    a, b = tmp_path / "a.jsonl", tmp_path / "b.jsonl"
    a.write_text("earlier a\n", encoding="utf-8")
    b.write_text("earlier b\n", encoding="utf-8")
    with open(b, "rb"), pytest.raises(OSError):
        run_extension(module, monkeypatch, measured, larger, a, b)
    assert a.read_text(encoding="utf-8") == "earlier a\n" and b.read_text(encoding="utf-8") == "earlier b\n"
    assert sorted(p.name for p in tmp_path.iterdir()) == ["a.jsonl", "b.jsonl", "larger.jsonl", "measured.jsonl"]


def test_extension_staging_never_overwrites_an_input(tmp_path, monkeypatch):
    # RX-711: an input named like the old staging file of part a (a.jsonl.tmp) stays as it was.
    module = load_script("extend_corpus", monkeypatch)
    measured, larger = extension_inputs(tmp_path, "a.jsonl.tmp")
    before = larger.read_bytes()
    run_extension(module, monkeypatch, measured, larger, tmp_path / "a.jsonl", tmp_path / "b.jsonl")
    assert larger.read_bytes() == before
    assert [json.loads(line)["id"] for line in (tmp_path / "a.jsonl").read_text(encoding="utf-8").splitlines()] == ["new"]


def test_corpus_text_counts_come_from_the_train_split_only(tmp_path, monkeypatch):
    # RX-772: the counts break the rank's ties and the rank is judged on the held-out split.
    module = load_script("prepare_corpus", monkeypatch)
    raw = tmp_path / "raw"
    raw.mkdir()
    (raw / "MANIFEST.json").write_text("{}", encoding="utf-8")
    records = [(f"c{i}", "en_chat", "test", [{"role": "user", "content": f"question {i}"},
                                              {"role": "assistant", "content": "x" * (i + 1)}]) for i in range(40)]
    monkeypatch.setattr(sys, "argv", make_corpus_inputs(monkeypatch, module, raw, records) + ["--heldout-fraction", "2"])
    module.main()
    out = raw / "out"
    manifest = json.loads((out / "corpus.manifest.json").read_text(encoding="utf-8"))
    assert manifest["assistant_tokens"]["en_chat/heldout"] > 0
    assert int(np.fromfile(out / "groundtruth.counts.i64", dtype="<i8").sum()) == manifest["assistant_tokens"]["en_chat/train"]


def test_corpus_preparation_replaces_all_four_files_or_none(tmp_path, monkeypatch):
    # RX-773: the manifest cannot be replaced (a reader holds it), so the splits and counts stay as they were.
    module = load_script("prepare_corpus", monkeypatch)
    raw = tmp_path / "raw"
    raw.mkdir()
    (raw / "MANIFEST.json").write_text("{}", encoding="utf-8")
    out = raw / "out"
    out.mkdir()
    names = ("train.jsonl", "heldout.jsonl", "groundtruth.counts.i64", "corpus.manifest.json")
    for name in names:
        (out / name).write_bytes(b"old " + name.encode())
    monkeypatch.setattr(sys, "argv", make_corpus_inputs(monkeypatch, module, raw, [conversation("a"), conversation("b")]))
    with open(out / "corpus.manifest.json", "rb"), pytest.raises(OSError):
        module.main()
    for name in names:
        assert (out / name).read_bytes() == b"old " + name.encode()
    assert sorted(p.name for p in out.iterdir()) == sorted(names)


def test_rank_puts_a_special_token_named_only_by_the_config_first(tmp_path, monkeypatch):
    # RX-774: token 3 is special only in tokenizer_config.json's added_tokens_decoder, as the converter reads it.
    module = load_script("build_rank", monkeypatch)
    train = populated(1)
    train[:, 3] = 0  # never predicted and never in the text: without its special flag it would rank last
    truth = np.arange(VOCAB) + 1
    truth[3] = 0
    out = run_rank(module, monkeypatch, tmp_path, [train], populated(2), groundtruth=truth, special=(0,),
                   config_special=(3,))
    order = np.fromfile(out / "rank.order.i32", dtype="<i4")
    assert set(order[:2].tolist()) == {0, 3}


@pytest.mark.parametrize("names", [("part", "sub/../part"), ("sub/../part", "part")])
def test_extension_refuses_two_spellings_of_one_new_part(tmp_path, monkeypatch, names):
    # IC-D428: neither part exists yet, so identity cannot say they are one; both reported records and one survived.
    module = load_script("extend_corpus", monkeypatch)
    measured, larger = extension_inputs(tmp_path)
    (tmp_path / "sub").mkdir()
    with pytest.raises(ValueError, match="same file"):
        run_extension(module, monkeypatch, measured, larger, f"{tmp_path}/{names[0]}", f"{tmp_path}/{names[1]}")
    assert not (tmp_path / "part").exists()


def test_extension_keeps_the_tokenizer_an_output_names(tmp_path, monkeypatch):
    # IC-D428: a split could replace the tokenizer after it was loaded.
    module = load_script("extend_corpus", monkeypatch)
    measured, larger = extension_inputs(tmp_path)
    tokenizer = tmp_path / "tokenizer.json"
    tokenizer.write_bytes(b"tokenizer")
    with pytest.raises(ValueError, match="same file"):
        run_extension(module, monkeypatch, measured, larger, tokenizer, tmp_path / "b", tokenizer=tokenizer)
    assert tokenizer.read_bytes() == b"tokenizer" and not (tmp_path / "b").exists()
    # Two separate parts still publish, each with its own record.
    run_extension(module, monkeypatch, measured, larger, tmp_path / "a", tmp_path / "b", tokenizer=tokenizer)
    assert [json.loads((tmp_path / name).read_text(encoding="utf-8"))["id"] for name in ("a", "b")] == ["new", "last"]


def test_a_file_set_refuses_one_destination_under_two_spellings(tmp_path):
    from tools.file_set import FileSet

    (tmp_path / "sub").mkdir()
    with FileSet() as files:
        files.stage(tmp_path / "part")
        with pytest.raises(ValueError, match="staged twice"):
            files.stage(tmp_path / "sub" / ".." / "part")
    assert [p.name for p in tmp_path.iterdir()] == ["sub"]


def test_the_corpus_tools_encode_with_an_older_tokenizers(tmp_path, monkeypatch):
    module = load_script("extend_corpus", monkeypatch, older_tokenizers=True)
    measured, larger = extension_inputs(tmp_path)
    run_extension(module, monkeypatch, measured, larger, tmp_path / "a", tmp_path / "b")
    assert [json.loads((tmp_path / name).read_text(encoding="utf-8"))["id"] for name in ("a", "b")] == ["new", "last"]


def test_the_corpus_tools_encode_with_the_installed_tokenizers(tmp_path, monkeypatch):
    # IC-D437: the real package (1.x), which the stand-in above had not followed.
    pytest.importorskip("tokenizers", minversion="1.0")
    tokenizer = tmp_path / "tokenizer.json"
    added = {"id": 3, "content": "<s>", "special": True, "single_word": False, "lstrip": False, "rstrip": False,
             "normalized": False}
    tokenizer.write_text(json.dumps({
        "version": "1.0", "truncation": None, "padding": None, "added_tokens": [added], "normalizer": None,
        "pre_tokenizer": {"type": "Whitespace"}, "post_processor": None, "decoder": None,
        "model": {"type": "WordLevel", "vocab": {"[UNK]": 0, "hello": 1, "world": 2}, "unk_token": "[UNK]"}}),
        encoding="utf-8")

    raw = tmp_path / "raw"
    raw.mkdir()
    (raw / "MANIFEST.json").write_text("{}", encoding="utf-8")
    prepare = load_script("prepare_corpus", monkeypatch, real_tokenizers=True)
    records = [conversation("a", reply="hello world"), conversation("b", reply="world world world")]
    argv = make_corpus_inputs(monkeypatch, prepare, raw, records)
    argv[argv.index("--tokenizer") + 1] = str(tokenizer)
    monkeypatch.setattr(sys, "argv", argv)
    prepare.main()
    out = raw / "out"
    manifest = json.loads((out / "corpus.manifest.json").read_text(encoding="utf-8"))
    counts = np.fromfile(out / "groundtruth.counts.i64", dtype="<i8")
    assert manifest["vocab"] == 4 and len(counts) == 4  # the added token included
    assert sum(manifest["assistant_tokens"].values()) == 5

    extend = load_script("extend_corpus", monkeypatch, real_tokenizers=True)
    measured, larger = extension_inputs(tmp_path)
    run_extension(extend, monkeypatch, measured, larger, tmp_path / "a", tmp_path / "b", tokenizer=tokenizer)
    # "answer" is one unknown word: one assistant token a conversation, so --first-tokens 6 takes both into part a.
    assert len((tmp_path / "a").read_text(encoding="utf-8").splitlines()) == 2
