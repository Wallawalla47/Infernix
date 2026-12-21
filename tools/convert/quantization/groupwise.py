"""Grouped symmetric quantization used by Infernix artifact converters.

The persistent numeric format fixes the code range, group size, and binary16
scale.  Model-specific recipes decide which tensors use those formats; this
module only performs the registered numeric transform.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch

from tools.artifact.layouts import (
    row_split_geometry,
)
from tools.artifact.formats import QuantFormat, get_format

_FP16_MIN_SUBNORMAL = 2.0**-24
# The 2-bit formats' extra MSE candidates: |scale| = max_abs * f (quantize_matrix_mse).
_Q2_SWEEP = np.arange(0.300, 1.0001, 0.025)


@dataclass(frozen=True, slots=True)
class QuantizedMatrix:
    """Physical code groups and binary16 scales for one logical matrix."""

    codes: torch.Tensor
    scales: torch.Tensor


def _canonical_scale_words(
    max_abs: torch.Tensor,
    qmax: int,
    saturate: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return canonical binary16 scales and binary32 reciprocals on the host.

    CUDA division is not correctly rounded at every binary16 scale boundary.
    The host oracle performs the specified division in binary64, explicitly
    rounds through binary32 and binary16, then computes the reciprocal in the
    same way.  A binary32 input divided by these small integer denominators has
    enough binary64 precision for the final binary32 rounding to be exact.
    """

    host_max = max_abs.detach().cpu().numpy().astype(np.float32, copy=False)
    if not np.isfinite(host_max).all():
        raise ValueError("grouped quantization source contains NaN or infinity")
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        raw_scale = (host_max.astype(np.float64) / float(qmax)).astype(np.float32)
        scale = raw_scale.astype(np.float16)
    underflow = (scale == 0) & (host_max > 0)
    if underflow.any():
        scale = scale.copy()
        scale[underflow] = np.array(_FP16_MIN_SUBNORMAL, dtype=np.float16)
    if saturate:
        # Q2's sweep also tries signed scales of half the maximum: a maximum above twice binary16's range has no
        # canonical (positive, qmax = 1) scale, so the group starts from the largest one and the sweep decides.
        scale = np.where(np.isposinf(scale), np.float16(65504), scale).astype(np.float16)
    if np.any((host_max > 0) & (~np.isfinite(scale) | (scale <= 0))):
        raise ValueError("grouped quantization scale is not finite and positive")

    reciprocal = np.zeros(host_max.shape, dtype=np.float32)
    positive = scale > 0
    reciprocal[positive] = (1.0 / scale[positive].astype(np.float64)).astype(np.float32)
    return torch.from_numpy(scale), torch.from_numpy(reciprocal)


def pick_device(preferred: str | torch.device = "cuda") -> torch.device:
    device = torch.device(preferred)
    if device.type == "cuda" and not torch.cuda.is_available():
        return torch.device("cpu")
    return device


def _mse_scale_candidates(
    s_hi: np.ndarray,
    s_ls: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Per-group candidate binary16 scales for the MSE-optimal scale search.

    ``s_hi`` is the canonical max-abs scale (index 0 of the result, so ties keep
    the ``grouped_absmax`` outcome) and ``s_ls`` the least-squares estimate from
    the max-abs codes.  Candidates are exact binary16 values: the two scales,
    power-of-two multiples around them, and ±2-ulp neighbourhoods in word space.
    Words outside the positive finite binary16 range (zero, NaN, negative) are
    marked invalid; a zero group therefore keeps only its zero candidate.
    """
    def words_of(values: np.ndarray) -> np.ndarray:
        return values.astype(np.float16).view(np.uint16)

    def scaled(words: np.ndarray, exponent: int) -> np.ndarray:
        # Bit-cast the binary16 words to their values, scale by the exact
        # power of two, and round back to binary16.  Multiples beyond the
        # binary16 range become infinity; those words are masked out below.
        values = words.view(np.float16).astype(np.float64) * (2.0**exponent)
        with np.errstate(over="ignore", invalid="ignore"):
            return words_of(values)

    def shifted(words: np.ndarray, offset: int) -> np.ndarray:
        return (words.astype(np.int32) + offset).astype(np.uint16)

    w_hi = words_of(s_hi)
    w_ls = words_of(s_ls)
    raw = np.stack(
        (
            w_hi,
            scaled(w_hi, -2),
            scaled(w_hi, -1),
            scaled(w_hi, 1),
            scaled(w_hi, 2),
            w_ls,
            scaled(w_ls, -1),
            scaled(w_ls, 1),
            shifted(w_hi, -2),
            shifted(w_hi, -1),
            shifted(w_hi, 1),
            shifted(w_hi, 2),
            shifted(w_ls, -2),
            shifted(w_ls, 2),
        ),
        axis=1,
    )
    # Word 0 (scale 0) stays a candidate: for an all-zero group it is the
    # index-0 tie-break keeping the grouped_absmax result, and for a nonzero
    # group its error is the full sum of squares, so it never wins.  Infinity
    # (0x7C00), NaN (0x7C01 and up) and negative words are excluded.
    valid = raw <= 0x7BFF
    raw = raw.view(np.float16).astype(np.float64)
    return raw, valid


def _g64_cuda_minima(grouped: torch.Tensor, candidates: np.ndarray, valid: np.ndarray,
                     spec: QuantFormat) -> np.ndarray:
    """Score candidate binary16 scales in bounded batches, preserving the CPU tie break."""
    values = grouped.reshape(-1, 64)
    device = values.device
    groups, count = candidates.shape
    # At most 2^23 candidate elements. Float32 codes and float64
    # errors coexist during widening (32 + 64 MiB before reductions).
    batch = (1 << 17) // count
    best = torch.empty(groups, dtype=torch.int64, device=device)
    for first in range(0, groups, batch):
        last = min(first + batch, groups)
        keep = valid[first:last]
        scale = np.where(keep, candidates[first:last], 0.)
        reciprocal = np.zeros_like(scale)
        np.divide(1., scale, out=reciprocal, where=scale != 0.)
        inv = torch.from_numpy(reciprocal.astype(np.float32)).to(device)
        weight = values[first:last, None, :]
        codes = (weight * inv[..., None]).round_().clamp_(spec.qmin, spec.qmax)
        errors = codes.double()
        del codes
        errors.mul_(torch.from_numpy(scale).to(device)[..., None])
        errors.sub_(weight).square_()
        # NumPy's contiguous sum of 64 doubles accumulates eight
        # independent lanes, then combines them in a balanced tree.
        # Avoid a device-dependent reduction and fused operations.
        lanes = errors.unflatten(-1, (8, 8))
        sums = lanes[..., 0, :].clone()
        for i in range(1, 8):
            sums.add_(lanes[..., i, :])
        del lanes, errors
        pairs = sums[..., ::2] + sums[..., 1::2]
        halves = pairs[..., ::2] + pairs[..., 1::2]
        sse = halves[..., 0] + halves[..., 1]
        sse.masked_fill_(~torch.from_numpy(keep).to(device), torch.inf)
        best[first:last] = sse.argmin(dim=1)
    return best.cpu().numpy()


def quantize_matrix_mse(
    weight: torch.Tensor,
    format: str | QuantFormat,
    *,
    device: str | torch.device | None = None,
) -> QuantizedMatrix:
    """Grouped quantisation choosing the per-group scale that minimises the
    encoded squared error.

    Each group's scale is the best binary16 candidate (see
    ``_mse_scale_candidates``) under the exact engine encoding -- codes are
    ``round(w * binary32(1 / scale))`` clamped to the code range -- with the
    canonical max-abs scale breaking ties. G64 Q2/Q4 CUDA jobs score
    candidates in the same order as the CPU. Scale and reciprocal
    rounding stay on the host. The stored codes and scales are what the row-split codec
    and the runtime dequantisation consume.
    """
    spec = get_format(format) if isinstance(format, str) else format
    if not isinstance(spec, QuantFormat):
        raise ValueError("grouped quantization requires a quantized numeric format")
    if weight.dim() != 2:
        raise ValueError(
            f"grouped quantization requires rank 2, got {tuple(weight.shape)}"
        )
    if not weight.dtype.is_floating_point:
        raise TypeError("grouped quantization requires floating-point values")

    geometry = row_split_geometry(spec, weight.shape)
    target = pick_device() if device is None else pick_device(device)
    logical = weight.detach().to(device=target, dtype=torch.float32)
    if geometry.k_pad != geometry.k:
        physical = torch.zeros(
            (geometry.n, geometry.k_pad), dtype=torch.float32, device=target
        )
        physical[:, : geometry.k].copy_(logical)
        logical = physical

    grouped = logical.reshape(geometry.n, geometry.groups_per_row, spec.group_size)
    max_abs = grouped.abs().amax(dim=2)
    base_scales, base_reciprocal = _canonical_scale_words(max_abs, spec.qmax, saturate=spec.bits == 2)
    base_codes = torch.clamp(
        torch.round(grouped * base_reciprocal.to(target).unsqueeze(-1)),
        spec.qmin,
        spec.qmax,
    )

    host_values = grouped.detach().cpu().numpy().astype(np.float64)
    host_max = max_abs.detach().cpu().numpy().astype(np.float64)
    if not np.isfinite(host_max).all():
        raise ValueError("grouped quantization source contains NaN or infinity")
    host_base_codes = base_codes.detach().cpu().numpy().astype(np.float64)

    flat_w = host_values.reshape(-1, spec.group_size)
    flat_base_scales = base_scales.detach().cpu().numpy().astype(np.float64).reshape(-1)
    flat_base_codes = host_base_codes.reshape(-1, spec.group_size)

    # Least-squares scale estimate: the scale fitting the max-abs code pattern.
    code_norm = (flat_base_codes**2).sum(axis=1)
    s_ls = np.where(
        code_norm > 0,
        (flat_w * flat_base_codes).sum(axis=1) / np.maximum(code_norm, 1e-300),
        flat_base_scales,
    )
    candidates, candidate_valid = _mse_scale_candidates(flat_base_scales, s_ls)
    if spec.bits == 2:
        # Four levels {-2, -1, 0, 1}: the candidates above barely reach -2. A dense sweep of
        # max_abs * f in both signs (a negative scale gives the group's positive side -2) lets
        # each group put its larger-magnitude side on the wider half of the code range.
        sweep = np.concatenate([_Q2_SWEEP, -_Q2_SWEEP])
        dense = (host_max.reshape(-1, 1) * sweep[None, :]).astype(np.float16)
        dense_words = dense.view(np.uint16)
        dense_valid = (dense_words & 0x7FFF) <= 0x7BFF
        dense_valid &= (dense_words & 0x7FFF) != 0
        candidates = np.concatenate([candidates, dense.astype(np.float64)], axis=1)
        candidate_valid = np.concatenate([candidate_valid, dense_valid], axis=1)

    # True encoded error per candidate, using the exact engine code formula.
    # A valid zero scale encodes every value to code 0 (reciprocal 0), and an
    # invalid word never competes, so no NaN can enter the search.
    values32 = flat_w.astype(np.float32)
    if target.type == "cuda" and spec.group_size == 64 and spec.bits in (2, 4):
        best = _g64_cuda_minima(grouped, candidates, candidate_valid, spec)
    else:
        best_error = np.full(candidates.shape, np.inf)
        for index in range(candidates.shape[1]):
            scale_c = candidates[:, index]
            valid_c = candidate_valid[:, index]
            nonzero = valid_c & (scale_c != 0.0)
            reciprocal = np.zeros(candidates.shape[0], dtype=np.float32)
            reciprocal[nonzero] = (1.0 / scale_c[nonzero]).astype(np.float32)
            codes_c = np.clip(
                np.rint(values32 * reciprocal[:, None]), spec.qmin, spec.qmax
            ).astype(np.float64)
            # Invalid rows keep a zero scale so the error product stays finite;
            # their SSE is discarded below.
            error = flat_w - codes_c * np.where(valid_c, scale_c, 0.0)[:, None]
            sse = (error**2).sum(axis=1)
            best_error[:, index] = np.where(valid_c, sse, np.inf)
        best = best_error.argmin(axis=1)  # first minimum wins ties: index 0 = max-abs
    chosen = candidates[np.arange(candidates.shape[0]), best]

    # Emit codes through the same formula the runtime dequantisation assumes.
    scales = chosen.astype(np.float16)
    reciprocal = np.zeros(candidates.shape[0], dtype=np.float32)
    nonzero = scales != 0
    reciprocal[nonzero] = (1.0 / scales[nonzero].astype(np.float64)).astype(
        np.float32
    )
    codes = np.clip(
        np.rint(values32 * reciprocal[:, None]), spec.qmin, spec.qmax
    ).astype(np.int8)

    return QuantizedMatrix(
        codes=torch.from_numpy(codes)
        .reshape(geometry.n, geometry.groups_per_row, spec.group_size)
        .to(target),
        scales=torch.from_numpy(scales)
        .reshape(geometry.n, geometry.groups_per_row)
        .to(target),
    )


def quantize_matrix_mse_norm(
    weight: torch.Tensor,
    format: str | QuantFormat,
    *,
    device: str | torch.device | None = None,
) -> QuantizedMatrix:
    """``quantize_matrix_mse``'s codes with each group's scale stretched:
    ``scale * sqrt(|w|^2 / <w, w_hat>)`` with ``w_hat = codes * scale``, rounded once to binary16 (a
    group without a positive overlap keeps its scale).

    A least-squares copy is shrunk toward zero (``<w, w_hat> = |w_hat|^2 <= |w|^2``) by a factor of its
    own in every group, so a screen built from it would score rows by their shrinkage as well as their
    logits; at the least-squares scale this factor restores the group's norm exactly, and near it
    (the MSE search's scale) approximately (Basalt's screened head). This is for 2-bit screens of a
    vocabulary head (include/infernix/ops/screened_head.h), never for weights a model computes with.
    """
    spec = get_format(format) if isinstance(format, str) else format
    encoded = quantize_matrix_mse(weight, spec, device=device)
    geometry = row_split_geometry(spec, weight.shape)
    values = weight.detach().to(device="cpu", dtype=torch.float64).numpy()
    if geometry.k_pad != geometry.k:
        padded = np.zeros((geometry.n, geometry.k_pad), dtype=np.float64)
        padded[:, : geometry.k] = values
        values = padded
    grouped = values.reshape(geometry.n, geometry.groups_per_row, spec.group_size)
    codes = encoded.codes.detach().cpu().numpy().astype(np.float64)
    scales = encoded.scales.detach().cpu().numpy().astype(np.float64)
    overlap = (grouped * codes).sum(axis=2) * scales  # <w, w_hat>
    energy = (grouped * grouped).sum(axis=2)  # |w|^2
    positive = overlap > 0
    factor = np.ones_like(scales)
    factor[positive] = np.sqrt(energy[positive] / overlap[positive])
    stretched = (scales * factor).astype(np.float16)
    if not np.isfinite(stretched).all():
        raise ValueError("a stretched screen scale is not a finite binary16 value")
    return QuantizedMatrix(
        codes=encoded.codes,
        scales=torch.from_numpy(stretched).to(encoded.scales.device),
    )


def quantize_matrix(
    weight: torch.Tensor,
    format: str | QuantFormat,
    *,
    device: str | torch.device | None = None,
) -> QuantizedMatrix:
    """Quantize logical ``[N,K]`` values, including registered K padding.

    Scales are rounded to binary16 before codes are selected because those are
    the exact scales consumed after loading.  Padding values are zero and do
    not affect a partially populated final group.
    """

    spec = get_format(format) if isinstance(format, str) else format
    if not isinstance(spec, QuantFormat):
        raise ValueError("grouped quantization requires a quantized numeric format")
    if weight.dim() != 2:
        raise ValueError(
            f"grouped quantization requires rank 2, got {tuple(weight.shape)}"
        )
    if not weight.dtype.is_floating_point:
        raise TypeError(f"weight must be floating point, got {weight.dtype}")

    geometry = row_split_geometry(spec, weight.shape)
    target = pick_device() if device is None else pick_device(device)
    logical = weight.detach().to(device=target, dtype=torch.float32)
    if geometry.k_pad != geometry.k:
        physical = torch.zeros(
            (geometry.n, geometry.k_pad), dtype=torch.float32, device=target
        )
        physical[:, : geometry.k].copy_(logical)
        logical = physical

    grouped = logical.reshape(geometry.n, geometry.groups_per_row, spec.group_size)
    max_abs = grouped.abs().amax(dim=2)
    host_scales, host_reciprocal = _canonical_scale_words(max_abs, spec.qmax)
    scales = host_scales.to(target)
    reciprocal = host_reciprocal.to(target)
    codes = torch.clamp(
        torch.round(grouped * reciprocal.unsqueeze(-1)), spec.qmin, spec.qmax
    ).to(torch.int8)
    return QuantizedMatrix(codes=codes, scales=scales)
