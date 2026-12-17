"""Exact MXFP4 routed experts (Mistral 5): the source words' decoder and validator, and their banks in the
``mxfp4_expert_rg16_v1`` layout.

``mxfp4_e2m1_g32_e8m0`` stores E2M1 codes, two a byte with the even element in the low nibble, and one UE8M0
power-of-two scale per 32 K-axis elements of a row: ``W[n, k] = e2m1(c[n, k]) * 2^(e[n, k // 32] - 127)``. Every
nibble is a value (E2M1 has no NaN or infinity; 0x8 is negative zero). Scale words must lie in ``[3, 246]``, the range
the format shares with ``fp8_e4m3fn_g32_e8m0``, so every weight and every weight times a BF16 activation is a finite
FP32 value.

A bank ``[experts, hidden, intermediate]`` holds ungated experts (Mistral 5's latent experts: hidden 768, intermediate
4096, ReLU² between). Each expert's record is the up matrix ``[intermediate, hidden]``, then the down matrix
``[hidden, intermediate]``, padded to 4 KiB. Both are 16-row groups of 272-byte units, one per 32-element K block,
ordered row group major and block ascending (design docs/maintainer/mistral5_nano-design.md §6.2):

- 256 code bytes as eight 32-byte quads, NVFP4's quad order on 32-element blocks: in quad ``q`` byte ``j`` holds row
  ``j // 4`` in its low nibble and row ``8 + j // 4`` in its high nibble, at ``k = 32 b + 4 q + j % 4``;
- 16 UE8M0 scale bytes, row ``i`` of the group at byte ``i``.

No value is converted: a record re-pairs the source nibbles and copies the scale words.
"""

from __future__ import annotations

from typing import Sequence

import torch

from ..layouts import MXFP4_EXPERT_UNIT_BYTES, mxfp4_expert_geometry
from ._tensor_bytes import Payload, _payload_length, _payload_tensor

GROUP = 32
UNIT = MXFP4_EXPERT_UNIT_BYTES
SCALE_MIN, SCALE_MAX = 3, 246
# Per-row spreads of live scale words the exact A16 expert route's row sums hold (design §9.8), provisional until WS3
# fixes the kernel's limb form: with the shared x limbs of a16_limbs.cuh (X = 2^14 H1 + 2^11 H0 + 8 L1 + L0, H1 a
# signed byte, so |X| <= 2^21) and doubled codes |c| <= 12, a 32-element block's int32 partial is at most
# 32 * 12 * 2^21 = 3 * 2^28, and a row of 128 blocks shifted by up to S stays below 2^63 for S <= 26 (int64) and below
# 2^127 for S <= 90 (int128). The published checkpoint reaches 32 (layer 5, expert 74's w2), so the route needs int128
# sums for such rows; the converter refuses only rows no accumulator of the route holds.
MXFP4_INT64_ROW_SPREAD = 26
MXFP4_MAX_ROW_SPREAD = 90

# E2M1 magnitudes of the codes 0-7; bit 3 is the sign.
_E2M1 = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0], dtype=torch.float64)


def unpack_nibbles(packed: torch.Tensor) -> torch.Tensor:
    """``[..., K/2]`` packed bytes (even element in the low nibble) -> ``[..., K]`` codes 0-15."""

    return torch.stack((packed & 0xF, packed >> 4), dim=-1).reshape(*packed.shape[:-1], packed.shape[-1] * 2)


def pack_nibbles(codes: torch.Tensor) -> torch.Tensor:
    pairs = codes.reshape(*codes.shape[:-1], codes.shape[-1] // 2, 2)
    return pairs[..., 0] | (pairs[..., 1] << 4)


def validate_mxfp4_words(packed: torch.Tensor, scales: torch.Tensor, label: str = "mxfp4") -> None:
    """Refuse words outside the format: a scale word outside [3, 246], or shapes that do not pair."""

    if packed.dtype != torch.uint8 or scales.dtype != torch.uint8:
        raise TypeError(f"{label}: MXFP4 codes and scales must be uint8")
    if packed.shape[:-1] != scales.shape[:-1] or packed.shape[-1] * 2 != scales.shape[-1] * GROUP:
        raise ValueError(f"{label}: codes {list(packed.shape)} and scales {list(scales.shape)} do not pair")
    if bool(((scales < SCALE_MIN) | (scales > SCALE_MAX)).any()):
        low, high = int(scales.min()), int(scales.max())
        raise ValueError(f"{label}: MXFP4 scale words must lie in [{SCALE_MIN}, {SCALE_MAX}] (found {low}..{high})")


def decode_mxfp4(packed: torch.Tensor, scales: torch.Tensor) -> torch.Tensor:
    """The exact weights as float64 ``[..., K]`` (the independent oracle every MXFP4 route is checked against)."""

    codes = unpack_nibbles(packed).long()
    magnitude = _E2M1[codes & 7]
    value = torch.where((codes & 8) != 0, -magnitude, magnitude)
    exponent = scales.long().repeat_interleave(GROUP, dim=-1) - 127
    return torch.ldexp(value, exponent.to(torch.float64))


def row_exponent_spread(packed: torch.Tensor, scales: torch.Tensor) -> int:
    """The largest spread, in binades, between a row's largest and smallest scale among its blocks with a nonzero
    code: the conversion report records it (the exact A16 accumulators of §9.8 depend on it)."""

    codes = unpack_nibbles(packed)
    live = (codes & 7).reshape(*codes.shape[:-1], -1, GROUP).amax(dim=-1) != 0
    big = torch.where(live, scales.int(), torch.full_like(scales, 0, dtype=torch.int32)).amax(dim=-1)
    small = torch.where(live, scales.int(), torch.full_like(scales, 255, dtype=torch.int32)).amin(dim=-1)
    rows = live.any(dim=-1)
    return int((big - small)[rows].max()) if bool(rows.any()) else 0


def require_row_spread(packed: torch.Tensor, scales: torch.Tensor, label: str = "mxfp4") -> int:
    """The matrix's :func:`row_exponent_spread`, refused above ``MXFP4_MAX_ROW_SPREAD``."""

    spread = row_exponent_spread(packed, scales)
    if spread > MXFP4_MAX_ROW_SPREAD:
        raise ValueError(f"{label}: a row's live MXFP4 scales span {spread} binades; the exact A16 expert route's int128 "
                         f"sums hold at most {MXFP4_MAX_ROW_SPREAD} (design §9.8)")
    return spread


def _matrix(tensor: torch.Tensor, shape: tuple[int, ...], label: str) -> torch.Tensor:
    if tensor.dtype != torch.uint8 or tuple(tensor.shape) != shape:
        raise TypeError(f"{label} must be uint8 with shape {shape}")
    return tensor.detach().contiguous().cpu()


def _units(codes: torch.Tensor, scales: torch.Tensor) -> torch.Tensor:
    """``[E, R, K]`` codes 0-15 and ``[E, R, K/32]`` scales -> ``[E, R/16 * K/32 * 272]`` bytes."""

    e, r, k = codes.shape
    g, b = r // 16, k // GROUP
    c = codes.reshape(e, g, 2, 8, b, 8, 4)  # half, row in half, block, quad, k in quad
    quad_bytes = (c[:, :, 0] | (c[:, :, 1] << 4)).permute(0, 1, 3, 4, 2, 5)  # e, g, b, q, row, kk
    code_part = quad_bytes.reshape(e, g, b, 256)
    scale_part = scales.reshape(e, g, 16, b).permute(0, 1, 3, 2)
    return torch.cat((code_part, scale_part), dim=-1).reshape(e, -1)


def _from_units(raw: torch.Tensor, rows: int, k: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Inverse of :func:`_units`: ``[E, bytes]`` -> codes ``[E, R, K]``, scales ``[E, R, K/32]``."""

    e = raw.shape[0]
    g, b = rows // 16, k // GROUP
    units = raw.reshape(e, g, b, UNIT)
    quad_bytes = units[..., :256].reshape(e, g, b, 8, 8, 4).permute(0, 1, 4, 2, 3, 5)  # e, g, row, b, q, kk
    codes = torch.stack((quad_bytes & 0xF, quad_bytes >> 4), dim=2).reshape(e, rows, k)
    scales = units[..., 256:].permute(0, 1, 3, 2).reshape(e, rows, b)
    return codes, scales


def encode_mxfp4_expert_records(
    up_codes: torch.Tensor,
    up_scales: torch.Tensor,
    down_codes: torch.Tensor,
    down_scales: torch.Tensor,
    shape: Sequence[int],
) -> bytes:
    """The records of ``shape[0]`` experts (the whole payload when that is the bank's expert count).

    ``*_codes`` are the source's packed bytes (even element in the low nibble): up ``[E, I, H/2]``, down
    ``[E, H, I/2]``; ``*_scales`` UE8M0 words ``[E, I, H/32]`` and ``[E, H, I/32]``."""

    geometry = mxfp4_expert_geometry("mxfp4_e2m1_g32_e8m0", shape)
    e, h, i = geometry.experts, geometry.hidden, geometry.intermediate
    uc = _matrix(up_codes, (e, i, h // 2), "up codes")
    dc = _matrix(down_codes, (e, h, i // 2), "down codes")
    us = _matrix(up_scales, (e, i, h // GROUP), "up scales")
    ds = _matrix(down_scales, (e, h, i // GROUP), "down scales")
    validate_mxfp4_words(uc, us, "up")
    validate_mxfp4_words(dc, ds, "down")
    records = torch.cat((_units(unpack_nibbles(uc), us), _units(unpack_nibbles(dc), ds)), dim=1)
    payload = torch.zeros(e, geometry.record_stride, dtype=torch.uint8)
    payload[:, : geometry.record_bytes] = records
    return payload.numpy().tobytes()


def decode_mxfp4_expert_bank_words(payload: Payload, shape: Sequence[int]) -> dict[str, torch.Tensor]:
    """Recover the exact source words (packed as the source packs them): the inverse of
    :func:`encode_mxfp4_expert_records`."""

    geometry = mxfp4_expert_geometry("mxfp4_e2m1_g32_e8m0", shape)
    if _payload_length(payload) != geometry.payload_bytes:
        raise ValueError(
            f"expert bank payload has {_payload_length(payload)} bytes, expected {geometry.payload_bytes}"
        )
    raw = _payload_tensor(payload, torch.device("cpu"))
    e, h, i = geometry.experts, geometry.hidden, geometry.intermediate
    records = raw.reshape(e, geometry.record_stride)
    up, up_scales = _from_units(records[:, : geometry.up_bytes], i, h)
    down, down_scales = _from_units(records[:, geometry.up_bytes : geometry.record_bytes], h, i)
    return {
        "up_codes": pack_nibbles(up).contiguous(),
        "up_scales": up_scales.contiguous(),
        "down_codes": pack_nibbles(down).contiguous(),
        "down_scales": down_scales.contiguous(),
    }
