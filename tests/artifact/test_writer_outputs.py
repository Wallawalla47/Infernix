"""Writer ranges, dense NVFP4 streamed rows, directory numbers, and the reader's anchoring and advisory I/O."""

from __future__ import annotations

import os
import shutil
import struct
import time
from pathlib import Path

import pytest
import torch

from tools.artifact import file_io
from tools.artifact.reader import Artifact
from tools.artifact.schema import ArtifactError, ResourceSpec, TensorSpec, decode_directory, encode_directory
from tools.artifact.tensor_output import TensorOutput
from tools.artifact.writer import ArtifactWriter


def _resource_writer(path: Path, size: int) -> ArtifactWriter:
    return ArtifactWriter(
        path, [ResourceSpec("data", size)], components={"text": {"config": {}, "resources": {"data": "data"}}}, bindings={}
    )


def test_typed_buffers_advance_by_bytes(tmp_path):
    path = tmp_path / "m.infernix"
    values = [memoryview(struct.pack("<2i", 1, 2)).cast("i"), memoryview(struct.pack("<2i", 3, 4)).cast("i")]
    with _resource_writer(path, 16) as writer:
        writer.write_object("data", values)
    with Artifact(path) as artifact:
        assert artifact.read_object("data") == struct.pack("<4i", 1, 2, 3, 4)


def test_a_rejected_zero_fill_covers_nothing(tmp_path):
    path = tmp_path / "m.infernix"
    writer = _resource_writer(path, 1 << 20)
    with pytest.raises(ArtifactError, match="exceeds"):
        writer.write_zeros("data", 0, (1 << 20) + 1)
    with pytest.raises(ArtifactError, match="incomplete"):
        writer.finish()
    assert not path.exists()


def test_a_valid_zero_fill_still_completes_the_object(tmp_path):
    path = tmp_path / "m.infernix"
    with _resource_writer(path, 3 << 20) as writer:
        writer.write_zeros("data", 0, 3 << 20)
    with Artifact(path) as artifact:
        assert artifact.read_object("data") == bytes(3 << 20)


def test_a_file_is_reserved_without_writing_it(tmp_path):
    size = 40 << 30  # far more than could be written in the time; a sparse file on Linux, its end alone on Windows
    path = tmp_path / "reserved"
    fd = os.open(path, os.O_RDWR | os.O_CREAT | file_io.O_BINARY)
    try:
        started = time.perf_counter()
        file_io.reserve(fd, 1 << 20)
        assert os.fstat(fd).st_size == 1 << 20
        os.pwrite(fd, b"end", (1 << 20) - 3)
        assert os.pread(fd, 1 << 20, 0) == bytes((1 << 20) - 3) + b"end"
        if shutil.disk_usage(tmp_path).free > 2 * size:
            file_io.reserve(fd, size)
            assert os.fstat(fd).st_size == size
        assert time.perf_counter() - started < 5
    finally:
        file_io.reserve(fd, 0)  # pytest keeps the directory
        os.close(fd)


def _dense(path: Path, rows: int = 16, k: int = 32) -> tuple[ArtifactWriter, TensorOutput]:
    writer = ArtifactWriter(
        path,
        [TensorSpec("w", (rows, k), "nvfp4_mul", "nvfp4_rg16_v1")],
        components={"text": {"config": {}}},
        bindings={},
    )
    return writer, TensorOutput(writer, "w")


def _words(rows: int, k: int, value: float = 2.0) -> tuple[torch.Tensor, torch.Tensor, bytes]:
    return (
        torch.zeros(rows, k // 2, dtype=torch.uint8),
        torch.full((rows, k // 16), 0x38, dtype=torch.uint8),
        struct.pack("<f", value),
    )


def test_streamed_dense_nvfp4_rows_publish_with_a_valid_multiplier(tmp_path):
    writer, output = _dense(tmp_path / "m.infernix")
    codes, scales, multiplier = _words(16, 32)
    output.write_codes(0, codes, scales, weight_multiplier=multiplier)
    writer.finish()


@pytest.mark.parametrize(
    "word",
    [struct.pack("<I", 0x7FC00000), struct.pack("<I", 0x7F800000), struct.pack("<f", -1.0), struct.pack("<f", 0.0), b"\x00\x00\x80"],
)
def test_streamed_dense_nvfp4_refuses_an_invalid_multiplier(tmp_path, word):
    writer, output = _dense(tmp_path / "m.infernix")
    codes, scales, _ = _words(16, 32)
    with pytest.raises(ValueError, match="multiplier"):
        output.write_codes(0, codes, scales, weight_multiplier=word)
    writer.abort()


@pytest.mark.parametrize("shape", [(16, 16, 2), (16, 48, 3)])
def test_streamed_dense_nvfp4_rows_must_have_the_declared_width(tmp_path, shape):
    writer, output = _dense(tmp_path / "m.infernix")
    rows, width, _ = shape
    codes, scales, multiplier = _words(rows, width)
    with pytest.raises(TypeError, match="shapes"):
        output.write_codes(0, codes, scales, weight_multiplier=multiplier)
    writer.abort()


def test_directory_numbers_that_overflow_to_infinity_are_refused(tmp_path):
    with ArtifactWriter(
        tmp_path / "m.infernix",
        [ResourceSpec("data", 1)],
        components={"text": {"config": {"x": 1.25}, "resources": {"data": "data"}}},
        bindings={},
    ) as writer:
        writer.write_object("data", b"1")
        encoded = encode_directory(writer.directory)
    assert b"1.25" in encoded
    decode_directory(encoded.replace(b"1.25", b"1.5e300"), entry_name="m.infernix")
    for number in (b"1e999", b"-1e999"):
        with pytest.raises(ArtifactError, match="nonfinite"):
            decode_directory(encoded.replace(b"1.25", number), entry_name="m.infernix")


def test_continuation_files_resolve_against_the_directory_the_entry_was_opened_from(tmp_path, monkeypatch):
    first, other = tmp_path / "first", tmp_path / "other"
    first.mkdir()
    other.mkdir()
    payload = bytes(range(251)) * 100
    with ArtifactWriter(
        first / "m.infernix",
        [ResourceSpec("data", len(payload))],
        components={"text": {"config": {}, "resources": {"data": "data"}}},
        bindings={},
        max_file_bytes=12288,
    ) as writer:
        writer.write_object("data", payload)
    monkeypatch.chdir(first)
    with Artifact("m.infernix") as artifact:
        assert artifact.read_range(0, 4) == payload[:4]
        monkeypatch.chdir(other)
        assert artifact.read_range(len(payload) - 4, 4) == payload[-4:]


def test_an_unsupported_cache_hint_does_not_fail_io(tmp_path, monkeypatch):
    path = tmp_path / "m.infernix"
    with _resource_writer(path, 8) as writer:
        writer.write_object("data", b"12345678")

    def advise(*args):
        raise OSError(95, "Operation not supported")

    monkeypatch.setattr(os, "posix_fadvise", advise, raising=False)
    monkeypatch.setattr(os, "POSIX_FADV_DONTNEED", 4, raising=False)
    file_io.discard_cached_pages(0)
    file_io.discard_cached_pages(0, 0, 4096)
    with Artifact(path) as artifact:
        assert artifact.read_object("data") == b"12345678"


@pytest.mark.parametrize("name, bad", [("q4_g64_fp16", 8), ("q4_g64_fp16", -9), ("q2_g64_fp16", 2), ("q6_g64_fp16", 32)])
def test_row_split_refuses_codes_the_format_cannot_hold(name, bad):
    from tools.artifact.codecs.row_split import encode_row_split
    from tools.artifact.formats import get_format

    spec = get_format(name)
    codes = torch.zeros(1, 128 // spec.group_size, spec.group_size, dtype=torch.int8)
    scales = torch.ones(1, 128 // spec.group_size, dtype=torch.float16)
    encode_row_split(codes, scales, name, (1, 128))
    codes[0, 0, 0] = bad
    with pytest.raises(ValueError, match="codes must lie in"):
        encode_row_split(codes, scales, name, (1, 128))


def test_direct_decoding_accepts_a_slice_at_an_unaligned_storage_offset():
    from tools.artifact.codecs.direct import decode_direct

    backing = torch.zeros(9, dtype=torch.uint8)
    backing[1:5] = torch.tensor([1.0], dtype=torch.float32).view(torch.uint8)
    assert decode_direct(backing[1:5], "fp32", ()).item() == 1.0
