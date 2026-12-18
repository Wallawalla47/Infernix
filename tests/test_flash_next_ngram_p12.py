"""tools/flash_next/ngram_p12.py: the BF16 P12 packer against the BF16 words it packs (the oracle: the
format is lossless), its escape budget, and the volume container the engine reads."""

from __future__ import annotations

import os
import struct

import numpy as np
import pytest

from tools.flash_next import ngram_p12 as p12

# Qwen3.8-Flash-Next's row: 160 values, 320 BF16 bytes, 256 P12 bytes (16 a block, no tail);
# Qwen4-35B-A3B's: 128 values, 256 BF16 bytes, 208 P12 bytes (19 a block and a 144-byte zero tail).
WIDTHS = [160, 128]


def _bf16(sign: int, exponent: int, mantissa: int) -> int:
    return (sign << 15) | (exponent << 7) | mantissa


def _words(rows: int, seed: int, width: int) -> np.ndarray:
    """Rows of BF16 words: random rows in a window, zeros, -0, subnormals, and rows with escapes."""
    rng = np.random.default_rng(seed)
    base = rng.integers(0, 241, size=(rows, 1))
    exponent = base + rng.integers(0, 15, size=(rows, width))
    words = (rng.integers(0, 2, size=(rows, width)) << 15) | (exponent << 7) | rng.integers(0, 128, size=(rows, width))
    words = words.astype(np.uint16)
    words[0] = 0  # all zeros
    words[1] = 0x8000  # negative zero
    words[2] = [_bf16(j & 1, 0, 1 + j % 127) for j in range(width)]  # subnormals, in window at base 0
    words[3] = [_bf16(0, 120 + j % 4, j % 128) for j in range(width)]  # a narrow window
    words[3, [0, 7, width // 2, width - 1]] = [_bf16(1, 0, 0), _bf16(0, 255, 64), _bf16(0, 1, 5),
                                               _bf16(1, 250, 1)]  # 4 escapes, the last column included
    words[4] = [_bf16(0, 60, 3) for _ in range(width)]
    words[4, 100] = _bf16(0, 255, 0)  # +inf, an escape
    return words


def _write_bf16_volume(path, words: np.ndarray, *, tag: int, volume_id: bytes) -> None:
    rows, width = words.shape
    row_bytes = 2 * width
    per_block = p12.BLOCK_BYTES // row_bytes
    blocks = -(-rows // per_block)
    header = bytearray(p12.BLOCK_BYTES)
    p12.NGRAM_HEADER.pack_into(header, 0, p12.NGRAM_MAGIC, p12.NGRAM_VERSION, p12.BLOCK_BYTES, rows, row_bytes,
                               per_block, p12.BLOCK_BYTES, blocks, volume_id)
    struct.pack_into("<H", header, p12.NGRAM_FORMAT_OFFSET, tag)
    body = np.zeros((blocks, p12.BLOCK_BYTES), np.uint8)
    padded = np.zeros((blocks * per_block, row_bytes), np.uint8)
    padded[:rows] = words.astype("<u2").view(np.uint8).reshape(rows, row_bytes)
    body[:, : per_block * row_bytes] = padded.reshape(blocks, per_block * row_bytes)
    path.write_bytes(bytes(header) + body.tobytes())


@pytest.mark.parametrize("width", WIDTHS)
def test_rows_decode_to_the_packed_words(width):
    words = _words(500, 1, width)
    packed = p12.pack_rows(words, width)
    assert packed.shape == (500, width + width // 2 + 16)
    assert np.array_equal(p12.decode_rows(packed, width), words)
    assert packed[3, width + width // 2 + 1] == 4  # the fourth row uses the whole escape budget


def test_a_row_past_the_escape_budget_is_refused():
    width = WIDTHS[0]
    words = _words(5, 2, width)
    words[3, [0, 7, 80, 159, 33]] = [_bf16(0, 0, 1), _bf16(0, 255, 64), _bf16(0, 1, 5), _bf16(1, 250, 1),
                                     _bf16(0, 200, 0)]
    with pytest.raises(ValueError, match="needs 5 escapes"):
        p12.pack_rows(words, width, row_offset=10)


@pytest.mark.parametrize("width,per_block,blocks", [(160, 16, 7), (128, 19, 6)])
@pytest.mark.parametrize("tag", [3, 0])  # tagged, and untagged like the published BF16 volume
def test_volume_container_verify_and_id(tmp_path, tag, width, per_block, blocks):
    words = _words(101, 3, width)  # 101 rows: a partial last block in both layouts
    source_path = tmp_path / "bf16.ngram"
    source_id = bytes(range(16))
    _write_bf16_volume(source_path, words, tag=tag, volume_id=source_id)
    source = p12.Volume(source_path)
    out = tmp_path / "p12.ngram"
    volume_id = p12.packed_volume_id(source.volume_id)
    geometry = p12.write_volume(source, width, out, volume_id)
    row_bytes = width + width // 2 + 16
    assert geometry == {"rows": 101, "row_bytes": row_bytes, "rows_per_block": per_block, "block_bytes": 4096,
                        "header_bytes": 4096, "blocks": blocks, "file_bytes": 4096 * (blocks + 1)}
    volume = p12.Volume(out)
    assert volume.tag == p12.TAG_BF16_P12 and volume.volume_id == volume_id and volume.rows == 101
    assert p12.verify(source, volume, "all", source_width=width) == {"source": str(source_path), "volume": str(out),
                                                 "rows_checked": 101, "row_mismatches": 0}
    assert np.array_equal(p12.decode_rows(volume.read_rows(0, 101), width), words)
    # Each block holds whole rows: the bytes after its last row are zero.
    body = np.frombuffer(out.read_bytes()[4096:], np.uint8).reshape(blocks, 4096)
    assert not body[:, per_block * row_bytes:].any()
    # The id follows from the source's: a second pack of the same source is the same file.
    assert volume_id == p12.packed_volume_id(source_id) and volume_id != source_id
    again = tmp_path / "again.ngram"
    p12.write_volume(source, width, again, p12.packed_volume_id(p12.Volume(source_path).volume_id))
    assert again.read_bytes() == out.read_bytes()
    with pytest.raises(FileExistsError):
        p12.write_volume(source, width, out, volume_id)

def test_an_empty_volume_is_refused(tmp_path):
    # RX-839: zero rows would "verify" with no comparison at all.
    path = tmp_path / "empty.ngram"
    _write_bf16_volume(path, np.zeros((0, 8), np.uint16), tag=3, volume_id=bytes(16))
    with pytest.raises(ValueError, match="no rows"):
        p12.Volume(path)


def test_reads_refuse_a_volume_replaced_after_its_header_was_read(tmp_path):
    # RX-840: a same-size replacement (another volume id, or the same id rewritten) must not be read with the
    # first generation's identity.
    words = _words(20, 5, 128)
    path = tmp_path / "bf16.ngram"
    _write_bf16_volume(path, words, tag=3, volume_id=bytes(range(16)))
    source = p12.Volume(path)
    assert np.array_equal(source.words(0, 20), words)
    replacement = tmp_path / "other.ngram"
    _write_bf16_volume(replacement, _words(20, 6, 128), tag=3, volume_id=bytes(range(1, 17)))
    replacement.replace(path)
    for read in (lambda: source.read_rows(0, 20), lambda: source.read_many(np.array([0, 3]))):
        with pytest.raises(ValueError, match="changed while"):
            read()
    # The same id with other rows is a different generation too (its modification time moved).
    _write_bf16_volume(path, words, tag=3, volume_id=bytes(range(16)))
    source = p12.Volume(path)
    stat = path.stat()
    _write_bf16_volume(path, _words(20, 7, 128), tag=3, volume_id=bytes(range(16)))
    os.utime(path, ns=(stat.st_atime_ns, stat.st_mtime_ns + 2_000_000_000))
    with pytest.raises(ValueError, match="changed while"):
        source.read_rows(0, 20)


def test_an_untagged_source_needs_its_stated_width(tmp_path):
    # DR-134: an untagged legacy FP8 volume's even 16-byte rows read as eight BF16 words; without its width stated the
    # source is refused, and a width it does not hold is refused too.
    path = tmp_path / "fp8.ngram"
    _write_bf16_volume(path, np.zeros((5, 8), np.uint16), tag=0, volume_id=bytes(16))
    source = p12.Volume(path)
    with pytest.raises(ValueError, match="--source-width"):
        p12.require_bf16_source(source, "--out")
    with pytest.raises(ValueError, match="not 160 BF16 values"):
        p12.require_bf16_source(source, "--out", 160)
    p12.require_bf16_source(source, "--out", 8)  # the width the rows do hold
    tagged = tmp_path / "bf16.ngram"
    _write_bf16_volume(tagged, np.zeros((5, 8), np.uint16), tag=3, volume_id=bytes(16))
    p12.require_bf16_source(p12.Volume(tagged), "--out")
    with pytest.raises(ValueError, match="hold 8 values"):
        p12.require_bf16_source(p12.Volume(tagged), "--out", 160)
