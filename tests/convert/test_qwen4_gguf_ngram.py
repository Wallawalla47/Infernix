"""A GGUF's PLE n-gram table as an Infernix volume (tools/convert/qwen4_gguf.GgufNgramTable): IQ4_NL and Q8_0
rows stored verbatim, never straddling a 4 KiB block, the row format recorded in the header."""

from __future__ import annotations

import gguf
import numpy as np
import pytest

from tools.convert.qwen4 import (
    NGRAM_FORMAT, NGRAM_FORMAT_CODES, NGRAM_FORMAT_OFFSET, read_ngram_volume_format, read_ngram_volume_id,
    write_ngram_volume)
from tools.convert.qwen4_gguf import NGRAM_TABLE, GgufNgramTable
from tools.convert.sources.gguf_raw import GgufStore

WIDTH = 160  # Qwen3.8-Flash-Next's n-gram head width


def _table_gguf(path, kind: gguf.GGMLQuantizationType, rows: int, seed: int) -> np.ndarray:
    """A table of random block bytes (a volume copies rows without reading them)."""
    elems, size = gguf.GGML_QUANT_SIZES[kind]
    blocks = np.random.default_rng(seed).integers(0, 256, (rows, WIDTH // elems * size), dtype=np.uint8)
    if kind != gguf.GGMLQuantizationType.F16:
        # Every block starts with its binary16 scale: keep it finite (the volume refuses a nonfinite one).
        blocks.reshape(rows, -1, size)[:, :, 1] &= 0x7B
    writer = gguf.GGUFWriter(str(path), "qwen4exp")
    if kind == gguf.GGMLQuantizationType.F16:
        writer.add_tensor(NGRAM_TABLE, np.zeros((rows, WIDTH), dtype=np.float16))
    else:
        writer.add_tensor(NGRAM_TABLE, blocks, raw_dtype=kind)
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()
    return blocks


@pytest.mark.parametrize("kind, name, tag, row_bytes, per_block", [
    (gguf.GGMLQuantizationType.Q8_0, "q8_0", 5, 170, 24),
    (gguf.GGMLQuantizationType.IQ4_NL, "iq4_nl", 2, 90, 45),
])
def test_a_gguf_table_is_stored_verbatim(tmp_path, kind, name, tag, row_bytes, per_block):
    rows = 2 * per_block + 7
    stored = _table_gguf(tmp_path / f"{name}.gguf", kind, rows, seed=tag)
    with GgufStore([tmp_path / f"{name}.gguf"]) as store:
        table = GgufNgramTable(store, rows)
        assert (table.volume_format, table.row_bytes) == (name, row_bytes)
        volume = tmp_path / f"{name}.ngram"
        geometry = write_ngram_volume(table, volume, bytes(range(16)))
    assert geometry["rows_per_block"] == per_block and geometry["blocks"] == 3
    data = volume.read_bytes()
    assert NGRAM_FORMAT.unpack_from(data, NGRAM_FORMAT_OFFSET)[0] == tag
    assert read_ngram_volume_format(volume, WIDTH) == name
    for r in (0, per_block - 1, per_block, rows - 1):
        at = 4096 + (r // per_block) * 4096 + (r % per_block) * row_bytes
        assert data[at:at + row_bytes] == stored[r].tobytes()
    # Each block's tail past its last whole row is zero.
    assert data[4096 + per_block * row_bytes:8192] == bytes(4096 - per_block * row_bytes)


def _retag(volume, tag: int) -> None:
    data = bytearray(volume.read_bytes())
    data[NGRAM_FORMAT_OFFSET : NGRAM_FORMAT_OFFSET + NGRAM_FORMAT.size] = NGRAM_FORMAT.pack(tag)
    volume.write_bytes(bytes(data))


def test_reuse_compares_the_volumes_format_tag_with_the_tables_format(tmp_path):
    # IQ4_NL and NVFP4 rows are both 90 bytes at width 160: geometry and sampled bytes cannot tell them apart (RX-325).
    _table_gguf(tmp_path / "iq4_nl.gguf", gguf.GGMLQuantizationType.IQ4_NL, 16, seed=2)
    with GgufStore([tmp_path / "iq4_nl.gguf"]) as store:
        table = GgufNgramTable(store, 16)
        volume = tmp_path / "iq4_nl.ngram"
        write_ngram_volume(table, volume, bytes(range(16)))
        assert read_ngram_volume_id(table, volume) == bytes(range(16))  # its own tag
        _retag(volume, 0)  # written before the tag: the row size says IQ4_NL
        assert read_ngram_volume_id(table, volume) == bytes(range(16))
        _retag(volume, NGRAM_FORMAT_CODES["nvfp4"])
        with pytest.raises(ValueError, match="rows are nvfp4 but this checkpoint's table is iq4_nl"):
            read_ngram_volume_id(table, volume)
        _retag(volume, NGRAM_FORMAT_CODES["q8_0"])
        with pytest.raises(ValueError, match="rows are q8_0 but this checkpoint's table is iq4_nl"):
            read_ngram_volume_id(table, volume)


def test_reuse_refuses_an_untagged_volume_for_a_format_that_never_lacked_the_tag(tmp_path):
    _table_gguf(tmp_path / "q8_0.gguf", gguf.GGMLQuantizationType.Q8_0, 30, seed=3)
    with GgufStore([tmp_path / "q8_0.gguf"]) as store:
        table = GgufNgramTable(store, 30)
        volume = tmp_path / "q8_0.ngram"
        write_ngram_volume(table, volume, bytes(16))
        assert read_ngram_volume_id(table, volume) == bytes(16)
        _retag(volume, 0)
        with pytest.raises(ValueError, match="no row format tag.*q8_0 table"):
            read_ngram_volume_id(table, volume)


def test_reuse_refuses_a_tagged_iq4_nl_volume_for_an_nvfp4_table(tmp_path):
    from .test_qwen4_ngram_volume import _nvfp4_table

    nvfp4 = _nvfp4_table(tmp_path, "nvfp4", 12, (50, 13))
    volume = tmp_path / "nvfp4.ngram"
    write_ngram_volume(nvfp4, volume, bytes(16))
    assert read_ngram_volume_id(nvfp4, volume) == bytes(16)
    _retag(volume, NGRAM_FORMAT_CODES["iq4_nl"])
    with pytest.raises(ValueError, match="rows are iq4_nl but this checkpoint's table is nvfp4"):
        read_ngram_volume_id(nvfp4, volume)
    _retag(volume, 0)
    with pytest.raises(ValueError, match="no row format tag.*nvfp4 table"):
        read_ngram_volume_id(nvfp4, volume)


@pytest.mark.parametrize("kind", [gguf.GGMLQuantizationType.Q8_0, gguf.GGMLQuantizationType.IQ4_NL])
def test_a_nonfinite_block_scale_in_the_table_is_refused(tmp_path, kind):
    """RX-785: the verbatim rows would reach the model as nonfinite input."""
    rows = 50
    path = tmp_path / "table.gguf"
    _table_gguf(path, kind, rows, seed=3)
    with GgufStore([path]) as store:
        table = GgufNgramTable(store, rows)
        assert table.codes(NGRAM_TABLE, 0, rows).shape[0] == rows
        data_start, row_bytes = store.tensor(NGRAM_TABLE).offset, table.row_bytes
    raw = bytearray(path.read_bytes())
    raw[data_start + 7 * row_bytes + 1] |= 0x7C  # row 7, first block: scale 0x7Cxx is infinite or NaN
    path.write_bytes(bytes(raw))
    with GgufStore([path]) as store:
        table = GgufNgramTable(store, rows)
        assert table.codes(NGRAM_TABLE, 0, 7).shape[0] == 7
        with pytest.raises(ValueError, match="non-finite"):
            table.codes(NGRAM_TABLE, 0, rows)


def test_another_table_type_is_refused(tmp_path):
    _table_gguf(tmp_path / "f16.gguf", gguf.GGMLQuantizationType.F16, 32, seed=9)
    with GgufStore([tmp_path / "f16.gguf"]) as store, pytest.raises(ValueError, match="not IQ4_NL or Q8_0"):
        GgufNgramTable(store, 32)
