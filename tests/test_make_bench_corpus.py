"""tools/bench/make_bench_corpus.py: output publication, the token-id grammar infernix_bench reads, provenance."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools" / "bench"))

import make_bench_corpus as corpus  # noqa: E402

PROBE = {"text": "hello", "ids": [1]}


def test_separate_fresh_directories_are_prepared_and_a_failure_leaves_the_old_pair(tmp_path: Path) -> None:
    """RX-542: the IDs used to be written and the manifest then failed in a directory that did not exist."""
    ids, manifest = tmp_path / "ids" / "bench.ids", tmp_path / "metadata" / "bench.manifest.json"
    corpus.write_outputs(ids, manifest, [1, 2, 3], 3, [], PROBE)
    assert ids.read_text(encoding="utf-8") == "1 2 3\n"
    assert json.loads(manifest.read_text(encoding="utf-8"))["token_count"] == 3

    blocked = tmp_path / "blocker"
    blocked.write_text("a file, so nothing can be created below it", encoding="utf-8")
    with pytest.raises(OSError):
        corpus.write_outputs(ids, blocked / "bench.manifest.json", [9, 9], 2, [], PROBE)
    assert ids.read_text(encoding="utf-8") == "1 2 3\n"  # the matching IDs were not replaced
    assert not list(ids.parent.glob("*.tmp"))


def test_aliased_outputs_are_refused_before_any_write(tmp_path: Path) -> None:
    """DR-426."""
    target = tmp_path / "bench.ids"
    target.write_text("1 2 3\n", encoding="utf-8")
    with pytest.raises(SystemExit, match="same file"):
        corpus.write_outputs(target, tmp_path / "." / "bench.ids", [4, 5], 2, [], PROBE)
    assert target.read_text(encoding="utf-8") == "1 2 3\n"


def test_the_ids_grammar_is_the_benchs_ascii_decimal_int(tmp_path: Path) -> None:
    """RX-551: 2147483648 and Arabic-Indic digits pass a Unicode isdigit check but not the C++ reader."""
    assert corpus.parse_ids_text("0 2147483647\n") == [0, 2147483647]
    with pytest.raises(SystemExit, match="above 2147483647"):
        corpus.parse_ids_text("1 2147483648")
    with pytest.raises(SystemExit, match="ASCII decimal"):
        corpus.parse_ids_text("1 ٣٤")
    with pytest.raises(SystemExit, match="ASCII decimal"):
        corpus.parse_ids_text("1 2")  # a non-breaking space does not separate words for `operator>>`

    ids, manifest = tmp_path / "bench.ids", tmp_path / "bench.manifest.json"
    corpus.write_outputs(ids, manifest, [1, 2147483648], 2, [], PROBE)  # the matching manifest is supplied
    with pytest.raises(SystemExit, match="cannot read"):
        corpus.check_outputs(ids, manifest)


def test_the_manifest_names_the_tokenizer_bundle_that_baked_the_ids(tmp_path: Path) -> None:
    """DR-427."""
    bundle = tmp_path / "tok"
    bundle.mkdir()
    (bundle / "tokenizer.json").write_bytes(b"{}")
    files = corpus.tokenizer_bundle(bundle)
    assert set(files) == {"tokenizer.json"} and len(files["tokenizer.json"]) == 64
    manifest = corpus.build_manifest([1], "1\n", 1, [], PROBE, files, "Other/Tokenizer")
    assert manifest["tokenizer_model_id"] == "Other/Tokenizer"
    assert manifest["tokenizer_files_sha256"] == files
    with pytest.raises(SystemExit, match="no tokenizer file"):
        corpus.tokenizer_bundle(tmp_path)
