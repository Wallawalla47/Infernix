"""BF16 expert weights to NVFP4 or block FP8.

Unlike the divisor-based dense format, the engine directly multiplies the
E2M1 code by its block scale and the matrix's FP32 multiplier. Minimize squared
error against *that* product, with the same headroom as the dense MSE recipe
(matrix maximum mapped to 4 at block scale 448). A tie takes the smaller
positive scale, an all-zero group scale zero, and a code tie rounds to even.
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import numpy as np
import torch

from tools.artifact.codecs.fp8_b128 import TILE, check_scales


def quantize_fp8_b128_mse(values: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """E4M3FN codes and BF16 scale words for [matrices, rows, K].

    Starting at rounded max/448, search one octave of representable scales.
    Multiplying a normal E4M3FN code by two just shifts its exponent, so
    this visits all 128 BF16 significands without sacrificing peak range.
    Compare reconstructions using the stored scale, preferring the first tie.
    """
    if (values.ndim != 3 or min(values.shape) <= 0 or values.dtype != torch.bfloat16
            or values.shape[1] % TILE or values.shape[2] % TILE):
        raise ValueError("FP8 expert MSE requires BF16 matrices tiled by 128 x 128")
    n, r, k = values.shape
    tiles = values.view(n, r // TILE, TILE, k // TILE, TILE).transpose(2, 3).reshape(-1, TILE * TILE)
    peak = tiles.abs().amax(1).float()
    if not bool(torch.isfinite(peak).all()):
        raise ValueError("BF16 expert weights contain NaN or infinity")
    base = (peak / 448).clamp_min(torch.finfo(torch.bfloat16).tiny)
    base = torch.where(peak == 0, 1.0, base).bfloat16().view(torch.int16)
    # Work in units of the base scale's power of two. Even the largest
    # BF16 weights then have finite squares and small tiles retain their range.
    unit = (base & ~127).view(torch.bfloat16).float()
    x = tiles.float() / unit[:, None]
    words = base[:, None] + torch.arange(128, device=base.device, dtype=torch.int16)
    steps = words.view(torch.bfloat16).float() / unit[:, None]
    errors = torch.empty_like(steps, dtype=torch.float64)
    if x.is_cuda:
        with torch.cuda.device(x.device):
            kernel = _cuda_kernel(x.device.index, "fp8_b128_errors")
            kernel(grid=(errors.numel(), 1, 1), block=(256, 1, 1), args=[x, steps, errors])
    else:
        for offset in range(128):
            scale = steps[:, offset, None]
            q = (x / scale).clamp_(-448, 448).to(torch.float8_e4m3fn)
            errors[:, offset] = (x - q.float().mul_(scale)).square_().sum(1, dtype=torch.float64)
    chosen = base + errors.argmin(1).short()
    scales = chosen.view(n, r // TILE, k // TILE)
    check_scales(scales.cpu().numpy().view(np.uint16).reshape(-1, k // TILE), "FP8 expert")
    step = (chosen.view(torch.bfloat16).float() / unit)[:, None]
    codes = (x / step).clamp_(-448, 448).to(torch.float8_e4m3fn).view(torch.uint8)
    return codes.view(n, r // TILE, k // TILE, TILE, TILE).transpose(2, 3).reshape(n, r, k), scales


@lru_cache(maxsize=2)
def _cuda_kernel(device_index: int, name: str):
    # torch's NVRTC loader compiles once per conversion, with no host compiler or extension build.
    with torch.cuda.device(device_index):
        source = Path(__file__).with_name(name + ".cu").read_text(encoding="utf-8")
        return torch.cuda._compile_kernel(source, name)


def _nvfp4_cpu(values: torch.Tensor, multipliers: torch.Tensor, codes: torch.Tensor, scales: torch.Tensor) -> None:
    levels = np.array([0, 0.5, 1, 1.5, 2, 3, 4, 6], dtype=np.float64)
    thresholds = (levels[:-1] + levels[1:]) / 2
    words = torch.arange(127, dtype=torch.uint8).view(torch.float8_e4m3fn).double().numpy()
    for matrix, multiplier, code, scale in zip(values, multipliers.tolist(), codes.numpy(), scales.numpy()):
        # Exhaustive scalar-scale search, with bounded temporaries. Remove the common
        # input square and one factor of the multiplier for exact double comparisons.
        for start in range(0, matrix.numel(), 16 * 8192):
            weights = matrix.flatten()[start:start + 16 * 8192].double().numpy().reshape(-1, 16)
            x = np.abs(weights)
            best = np.full(len(x), np.inf)
            chosen = np.zeros(len(x), dtype=np.uint8)
            for word, s in enumerate(words[1:], 1):
                step = s * multiplier
                q = levels[np.searchsorted(thresholds * step, x)]
                cost = s * (step * (q * q).sum(1) - 2 * (x * q).sum(1))
                improve = cost < best
                chosen[improve] = word
                best = np.minimum(best, cost)
            chosen[~x.any(1)] = 0
            step = words[chosen, None] * multiplier
            result = np.zeros_like(x, dtype=np.uint8)
            for j, threshold in enumerate(thresholds):
                result += x >= step * threshold if j % 2 else x > step * threshold
            result[chosen == 0] = 0
            result[(weights < 0) & (result > 0)] |= 8
            scale.flat[start // 16:start // 16 + len(x)] = chosen
            code.flat[start:start + x.size] = result.ravel()


def quantize_nvfp4_mul_mse(values: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return unpacked E2M1 codes, E4M3FN scale words and FP32 multipliers for [matrices, rows, K]."""
    if values.ndim != 3 or min(values.shape) <= 0 or values.shape[-1] % 16 or values.dtype != torch.bfloat16:
        raise ValueError("NVFP4 expert MSE requires BF16 [matrices, rows, K] with K divisible by 16")
    values = values.contiguous()
    amax = values.abs().amax((1, 2)).double()
    if not bool(torch.isfinite(amax).all()):
        raise ValueError("BF16 expert weights contain NaN or infinity")
    # Even the smallest nonzero BF16 value (2^-133) divided by 1792 fits a positive FP32.
    multipliers = torch.where(amax == 0, 1.0, amax / (448 * 4)).float()
    codes = torch.empty_like(values, dtype=torch.uint8)
    n, r, k = values.shape
    scales = codes.new_empty((n, r, k // 16))
    if values.is_cuda:
        with torch.cuda.device(values.device):
            kernel = _cuda_kernel(values.device.index, "nvfp4_mul_mse")
            kernel(grid=((scales.numel() + 3) // 4, 1, 1), block=(128, 1, 1),
                   args=[values, multipliers, codes, scales, r * k // 16, scales.numel()])
    else:
        _nvfp4_cpu(values, multipliers, codes, scales)
    return codes, scales, multipliers
