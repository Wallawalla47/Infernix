"""A GGUF store of several shards is one complete split set (tools/convert/sources/gguf_raw.GgufStore): the
files' split.no / split.count / split.tensors.count agree, in any order, and an unsharded file has none (RX-323)."""

from __future__ import annotations

import numpy as np
import pytest

gguf = pytest.importorskip("gguf")

from tools.convert.sources.gguf_raw import GgufStore


def _shard(path, tensors: list[str], *, no=None, count=None, total=None) -> None:
    """A GGUF holding the named float tensors; split fields are written as llama.cpp does (UINT16, UINT16, INT32)."""
    writer = gguf.GGUFWriter(str(path), "qwen35")
    if no is not None:
        writer.add_uint16("split.no", no)
    if count is not None:
        writer.add_uint16("split.count", count)
    if total is not None:
        writer.add_int32("split.tensors.count", total)
    for name in tensors:
        writer.add_tensor(name, np.full((2, 32), len(name), dtype=np.float32))
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()


def _set(tmp_path, specs: list[tuple[int | None, int | None, int | None]]) -> list:
    """Shard i holds tensor t<i>; `specs` gives each shard's (split.no, split.count, split.tensors.count)."""
    paths = []
    for i, (no, count, total) in enumerate(specs):
        paths.append(tmp_path / f"shard{i}.gguf")
        _shard(paths[-1], [f"t{i}"], no=no, count=count, total=total)
    return paths


def test_an_unsharded_file_and_a_complete_split_are_accepted(tmp_path):
    (single,) = _set(tmp_path, [(None, None, None)])
    with GgufStore([single]) as store:
        assert "t0" in store
    other = tmp_path / "one"
    other.mkdir()
    (declared,) = _set(other, [(0, 1, 1)])
    with GgufStore([declared]) as store:
        assert "t0" in store


def test_a_complete_split_is_accepted_in_any_order(tmp_path):
    paths = _set(tmp_path, [(0, 3, 3), (1, 3, 3), (2, 3, 3)])
    for order in ([0, 1, 2], [2, 0, 1], [1, 2, 0]):
        with GgufStore([paths[i] for i in order]) as store:
            assert sorted(store.tensors) == ["t0", "t1", "t2"]


@pytest.mark.parametrize("specs, message", [
    ([(0, 2, 2), (0, 2, 2)], r"duplicate GGUF shard index 0: .*shard0.gguf and .*shard1.gguf"),
    ([(0, 2, 2), (0, 3, 2)], r"duplicate GGUF shard index 0"),
    ([(0, 2, 2), (1, 3, 2)], r"disagree on split.count: 2 in .*shard0.gguf; 3 in .*shard1.gguf"),
    ([(0, 2, 2), (1, 2, 3)], r"disagree on split.tensors.count: 2 in .*shard0.gguf; 3 in .*shard1.gguf"),
    ([(0, 2, 2), (2, 2, 2)], r"shard index outside the split: .*shard1.gguf is 2 of 2"),
    ([(0, 2, 5), (1, 2, 5)], r"declares 5 tensors, its 2 shards hold 2"),
    ([(0, 2, 2), (None, None, None)], r"shard1.gguf: a GGUF of a split set lacks split.no"),
    ([(None, None, None), (None, None, None)], r"several GGUF files without split metadata"),
])
def test_inconsistent_shard_numbering_is_refused(tmp_path, specs, message):
    with pytest.raises(ValueError, match=message):
        GgufStore(_set(tmp_path, specs))


def test_an_incomplete_split_is_refused(tmp_path):
    paths = _set(tmp_path, [(0, 2, 2), (1, 2, 2)])
    with pytest.raises(ValueError, match=r"split has 2 shards, 1 files were given: .*shard0.gguf"):
        GgufStore(paths[:1])
