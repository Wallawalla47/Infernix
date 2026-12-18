"""Map typed values or exact codes/scales to complete parent objects and writer ranges.

This layer owns codec selection, plane offsets, and padding within an object.
ArtifactWriter owns file placement, sharding, write coverage, and publication.
"""

from __future__ import annotations

import struct

import torch

from .codecs.direct import encode_direct
from .codecs.fp8_g32 import rows16_scale_plane, validate_fp8_group_words
from .codecs.fp8_row import encode_fp8_row_scaled
from .codecs.nvfp4 import encode_nvfp4
from .codecs.nvfp4_expert import encode_nvfp4_rg16_rows
from .codecs.row_split import encode_row_split, split_row_planes
from .formats import (
    DirectFormat,
    Fp8GroupFormat,
    Fp8RowFormat,
    Nvfp4Format,
    Nvfp4MulFormat,
    QuantFormat,
    get_format,
    valid_positive_fp32_word,
)
from .layouts import (
    block_scale_geometry,
    group_scale_geometry,
    rg16_matrix_geometry,
    row_scale_geometry,
    row_split_geometry,
)
from .schema import TensorObject
from .writer import ArtifactWriter


class TensorOutput:
    def __init__(self, writer: ArtifactWriter, object_id: str):
        obj = writer.by_id[object_id]
        if not isinstance(obj, TensorObject):
            raise TypeError(f"{object_id}: expected tensor output")
        self.writer = writer
        self.object = obj
        self.format = get_format(obj.format)
        self._padding_initialized = False
        self._divisor: bytes | None = None

    def write_bytes(self, offset: int, data: bytes | memoryview) -> None:
        self.writer.write_region(self.object.id, offset, data)

    def write_values(self, element_begin: int, values: torch.Tensor) -> None:
        if not isinstance(self.format, DirectFormat):
            raise TypeError(
                "choose the numerical encoder before writing quantized output"
            )
        self.write_bytes(
            element_begin * self.format.word_bytes, encode_direct(values, self.format)
        )

    def _padding(self) -> None:
        if self._padding_initialized:
            return
        obj = self.object
        if isinstance(self.format, QuantFormat):
            g = row_split_geometry(self.format, obj.shape)
            gaps = (
                (g.base_bytes, g.high_offset),
                (g.high_offset + g.high_bytes, g.scale_offset),
            )
        elif isinstance(self.format, Fp8RowFormat):
            g = row_scale_geometry(self.format, obj.shape)
            gaps = ((g.code_plane_bytes, g.scale_plane_offset),)
        elif isinstance(self.format, Fp8GroupFormat):
            g = group_scale_geometry(self.format, obj.shape)
            gaps = ((g.code_plane_bytes, g.scale_plane_offset),)
        elif isinstance(self.format, Nvfp4Format) or (
            isinstance(self.format, Nvfp4MulFormat) and obj.layout == "block_scale_k16_m128x4_v1"
        ):
            g = block_scale_geometry(self.format, obj.shape)
            gaps = ((g.code_plane_bytes, g.scale_plane_offset),)
        elif isinstance(self.format, Nvfp4MulFormat) and obj.layout == "nvfp4_rg16_v1":
            g = rg16_matrix_geometry(self.format, obj.shape)
            gaps = ((g.unit_plane_bytes, g.multiplier_offset),)
        else:
            gaps = ()
        for begin, end in gaps:
            if begin < end:
                self.writer.write_zeros(obj.id, begin, end - begin)
        self._padding_initialized = True

    def write_codes(
        self,
        row_begin: int,
        codes: torch.Tensor,
        scales: torch.Tensor,
        weight_divisor: bytes | None = None,
        *,
        weight_multiplier: bytes | None = None,
    ) -> None:
        obj = self.object
        if len(obj.shape) != 2 or not 0 <= row_begin < obj.shape[0]:
            raise ValueError(f"{obj.id}: invalid encoded row origin {row_begin}")
        rows, k = codes.shape[0], obj.shape[1]
        if rows <= 0 or row_begin + rows > obj.shape[0]:
            raise ValueError(f"{obj.id}: encoded rows exceed parent")
        self._padding()
        if isinstance(self.format, QuantFormat):
            g = row_split_geometry(self.format, obj.shape)
            block = encode_row_split(codes, scales, self.format, (rows, k))
            planes = split_row_planes(block, row_split_geometry(self.format, (rows, k)))
            self.write_bytes(g.base_offset + row_begin * g.base_row_bytes, planes.base)
            self.write_bytes(g.high_offset + row_begin * g.high_row_bytes, planes.high)
            self.write_bytes(
                g.scale_offset + row_begin * g.scale_row_bytes, planes.scale
            )
        elif isinstance(self.format, Fp8RowFormat):
            g = row_scale_geometry(self.format, obj.shape)
            local = row_scale_geometry(self.format, (rows, k))
            block = memoryview(encode_fp8_row_scaled(codes, scales, (rows, k), self.format.name))
            self.write_bytes(row_begin * k, block[: local.code_plane_bytes])
            self.write_bytes(
                g.scale_plane_offset + row_begin * self.format.scale_bytes,
                block[local.scale_plane_offset :],
            )
        elif isinstance(self.format, Nvfp4MulFormat) and obj.layout == "nvfp4_rg16_v1":
            # Whole 16-row groups: a block of groups is one contiguous unit run.
            if row_begin % 16 or rows % 16 or weight_multiplier is None:
                raise ValueError(f"{obj.id}: dense nvfp4_mul output needs whole 16-row groups and its multiplier")
            g = rg16_matrix_geometry(self.format, obj.shape)
            if tuple(codes.shape) != (rows, k // 2) or tuple(scales.shape) != (rows, k // 16):
                raise TypeError(
                    f"{obj.id}: dense nvfp4_mul codes and scales must have shapes ({rows}, {k // 2}) and ({rows}, {k // 16})"
                )
            word = bytes(weight_multiplier)
            if len(word) != 4 or not valid_positive_fp32_word(struct.unpack("<I", word)[0]):
                raise ValueError(f"{obj.id}: the weight multiplier must be one finite positive FP32 word")
            # Refused before any byte or coverage is written: a caller that handles it can retry the block.
            if self._divisor is not None and self._divisor != weight_multiplier:
                raise ValueError(f"{obj.id}: weight multiplier changed between row blocks")
            self.write_bytes(row_begin // 16 * g.blocks * 144, encode_nvfp4_rg16_rows(codes, scales))
            if self._divisor is None:
                self.write_bytes(g.multiplier_offset, weight_multiplier)
                self._divisor = bytes(weight_multiplier)
        elif isinstance(self.format, Fp8GroupFormat):
            # Whole 16-row tiles: a tile's scale run is contiguous, so a block of tiles is one run.
            if row_begin % 16 or rows % 16:
                raise ValueError(f"{obj.id}: group-scaled FP8 output needs whole 16-row tiles")
            g = group_scale_geometry(self.format, obj.shape)
            if tuple(codes.shape) != (rows, k) or codes.dtype != torch.uint8:
                raise TypeError(f"{obj.id}: group-scaled FP8 codes must be uint8 [{rows}, {k}]")
            if tuple(scales.shape) != (rows, g.groups) or scales.dtype != torch.uint8:
                raise TypeError(f"{obj.id}: group-scaled FP8 scales must be uint8 [{rows}, {g.groups}]")
            codes, scales = codes.contiguous().cpu(), scales.contiguous().cpu()
            validate_fp8_group_words(codes, scales)
            self.write_bytes(row_begin * k, codes.numpy().tobytes())
            self.write_bytes(
                g.scale_plane_offset + row_begin * g.groups, rows16_scale_plane(scales).numpy().tobytes()
            )
        elif isinstance(self.format, Nvfp4Format) or (
            isinstance(self.format, Nvfp4MulFormat) and obj.layout == "block_scale_k16_m128x4_v1"
        ):
            # The trailing word: nvfp4's divisor, or nvfp4_mul's multiplier (ModelOpt weight_scale_2), as stored.
            coefficient = weight_divisor if isinstance(self.format, Nvfp4Format) else weight_multiplier
            if row_begin % 128 or rows % 128 or coefficient is None:
                raise ValueError(
                    f"{obj.id}: NVFP4 output needs whole 128-row tiles and its divisor or multiplier"
                )
            if self._divisor is not None and self._divisor != coefficient:
                raise ValueError(f"{obj.id}: weight divisor or multiplier changed between row blocks")
            g = block_scale_geometry(self.format, obj.shape)
            local = block_scale_geometry(self.format, (rows, k))
            block = memoryview(encode_nvfp4(codes, scales, coefficient, (rows, k)))
            self.write_bytes(row_begin * (k // 2), block[: local.code_plane_bytes])
            self.write_bytes(
                g.scale_plane_offset + row_begin * (k // 16),
                block[local.scale_plane_offset : local.weight_divisor_offset],
            )
            if self._divisor is None:
                self.write_bytes(g.weight_divisor_offset, coefficient)
                self._divisor = bytes(coefficient)
        else:
            raise TypeError(f"{obj.id}: direct format does not accept quantized codes")
