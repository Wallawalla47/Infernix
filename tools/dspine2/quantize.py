"""Fake quantizers of the DSpine2 drafter's weights for acceptance screens (tools/dspine2/accept.py --quant).

SPEC is one of:
  bf16                 no quantization;
  q8                   every matrix q8_g32 (int8 codes, one scale per 32 values of a row, the scale FP16);
  fp8row               every matrix E4M3 with one FP32 scale per row (Tencent's reference serving format);
  nvfp4                every matrix NVFP4 (E2M1 codes, one E4M3 scale per 16 values, one FP32 scale per matrix);
  q8+nvfp4mlp          q8, but the layers' MLP and the tail's gate/up/down NVFP4;
  q8+nvfp4big          q8, but every matrix of at least 8M values NVFP4.
"""

from __future__ import annotations

from typing import Callable, Optional

import torch

FP8_MAX = 448.0
FP4_VALUES = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0])


def q8_g32(w: torch.Tensor) -> torch.Tensor:
    n, k = w.shape
    g = w.view(n, k // 32, 32)
    scale = (g.abs().amax(-1, keepdim=True) / 127.0).half().float()
    scale = torch.where(scale == 0, torch.ones_like(scale), scale)
    q = torch.clamp(torch.round(g / scale), -127, 127)
    return (q * scale).view(n, k)


def fp8_row(w: torch.Tensor) -> torch.Tensor:
    scale = (w.abs().amax(1, keepdim=True) / FP8_MAX).clamp_min(1e-12)
    q = (w / scale).clamp(-FP8_MAX, FP8_MAX).to(torch.float8_e4m3fn).float()
    return q * scale


def nvfp4(w: torch.Tensor) -> torch.Tensor:
    n, k = w.shape
    gmax = w.abs().max().clamp_min(1e-12)
    global_scale = gmax / (6.0 * FP8_MAX)
    g = w.view(n, k // 16, 16)
    block = (g.abs().amax(-1, keepdim=True) / 6.0 / global_scale).clamp(0, FP8_MAX)
    block = block.to(torch.float8_e4m3fn).float()
    scale = block * global_scale
    x = torch.where(scale > 0, g / torch.where(scale > 0, scale, torch.ones_like(scale)), torch.zeros_like(g))
    values = FP4_VALUES.to(w.device)
    idx = torch.argmin((x.abs()[..., None] - values).abs(), -1)
    q = values[idx] * torch.sign(x)
    return (q * scale).view(n, k)


def fake_quantizer(spec: str) -> Optional[Callable[[str, torch.Tensor], torch.Tensor]]:
    if spec == "bf16":
        return None

    def mlp(name: str) -> bool:
        return (".mlp." in name) or name.startswith("tail_corrector.gate_proj") or \
            name.startswith("tail_corrector.up_proj") or name.startswith("tail_corrector.down_proj")

    def quantize(name: str, w: torch.Tensor) -> torch.Tensor:
        n, k = w.shape
        if k % 32 != 0 or n < 16:
            return w  # small or odd tables stay BF16 (norms, kernels)
        if spec == "q8":
            return q8_g32(w)
        if spec == "fp8row":
            return fp8_row(w)
        if spec == "nvfp4":
            return nvfp4(w)
        if spec == "q8+nvfp4mlp":
            return nvfp4(w) if mlp(name) else q8_g32(w)
        if spec == "q8+nvfp4big":
            return nvfp4(w) if w.numel() >= 8 * 1024 * 1024 else q8_g32(w)
        raise ValueError(f"unknown --quant {spec}")

    return quantize
