"""The raw GGUF reader refuses ambiguous containers: a repeated metadata key, tensors whose spans overlap, start off
the alignment or run past the file."""

from __future__ import annotations

import os
import struct

import pytest

from tools.convert.sources.gguf_raw import GgufStore


def _string(text: str) -> bytes:
    data = text.encode("utf-8")
    return struct.pack("<Q", len(data)) + data


def _gguf(path, *, metadata=(("general.alignment", 32),), tensors=(("a", 0), ("b", 32)), data_bytes=128):
    """A GGUF v3 of F32 [8] tensors at the given data-section offsets (each 32 bytes)."""
    head = b"GGUF" + struct.pack("<I", 3) + struct.pack("<QQ", len(tensors), len(metadata))
    for key, value in metadata:
        head += _string(key) + struct.pack("<I", 4) + struct.pack("<I", value)  # UINT32
    for name, offset in tensors:
        head += _string(name) + struct.pack("<I", 1) + struct.pack("<Q", 8) + struct.pack("<I", 0) + struct.pack("<Q", offset)
    alignment = dict(metadata).get("general.alignment", 32)
    head += bytes(-len(head) % alignment)
    path.write_bytes(head + bytes(data_bytes))
    return path


@pytest.mark.parametrize("length", [0, 7, 23, 35, 66])
def test_short_gguf_directory(tmp_path, length):
    path = _gguf(tmp_path / "short.gguf")
    path.write_bytes(path.read_bytes()[:length])
    with pytest.raises(ValueError, match="truncated GGUF"):
        GgufStore([path])


def test_nested_metadata_arrays(tmp_path):
    path = tmp_path / "nested.gguf"
    header = b"GGUF" + struct.pack("<IQQ", 3, 0, 1) + _string("array") + struct.pack("<I", 9)
    path.write_bytes(header + struct.pack("<IQ", 9, 1) * 1000 + struct.pack("<IQ", 4, 0))
    with pytest.raises(ValueError, match="array nesting"):
        GgufStore([path])


def test_a_well_formed_file_is_read(tmp_path):
    with GgufStore([_gguf(tmp_path / "ok.gguf")]) as store:
        assert sorted(store.tensors) == ["a", "b"]


def test_a_repeated_metadata_key_is_refused(tmp_path):
    path = _gguf(tmp_path / "dup.gguf", metadata=(("general.alignment", 32), ("general.alignment", 128)))
    with pytest.raises(ValueError, match="duplicate GGUF metadata key 'general.alignment'"):
        GgufStore([path])


@pytest.mark.parametrize("tensors, message", [
    ((("a", 0), ("b", 0)), "overlap"),
    ((("a", 0), ("b", 16)), "not a multiple of the alignment"),
    ((("a", 0), ("b", 96)), "overlap|extends past"),
])
def test_tensor_spans_must_be_aligned_disjoint_and_inside_the_file(tmp_path, tensors, message):
    path = _gguf(tmp_path / "bad.gguf", tensors=tensors, data_bytes=64)
    with pytest.raises(ValueError, match=message):
        GgufStore([path])
    assert "b" in GgufStore([_gguf(tmp_path / "fine.gguf", tensors=(("a", 0), ("b", 64)), data_bytes=96)]).tensors


def test_a_file_replaced_after_its_header_was_read_is_refused_when_it_is_mapped(tmp_path):
    path = _gguf(tmp_path / "model.gguf")
    with GgufStore([path]) as store:
        assert store.raw("a").shape[0] == 1
        store.close()
        # Another file of the same shape and size now sits under the name: its bytes are not those the offsets describe.
        other = _gguf(tmp_path / "other.gguf", tensors=(("a", 0), ("b", 32)), data_bytes=128)
        other.replace(path)
        with pytest.raises(ValueError, match="changed after its header was read"):
            store.raw("a")


def test_a_file_edited_in_place_between_chunks_is_refused_under_a_warm_map(tmp_path):
    """RX-733: the identity is checked on every chunk, not only when the map is made."""
    path = _gguf(tmp_path / "model.gguf")
    with GgufStore([path]) as store:
        assert store.raw("a").shape[0] == 1  # the map is now cached
        before = path.stat()
        os.utime(path, ns=(before.st_atime_ns, before.st_mtime_ns + 5_000_000_000))
        with pytest.raises(ValueError, match="changed after its header was read"):
            store.raw("b")
