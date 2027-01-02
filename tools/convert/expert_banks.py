"""NVFP4 routed-expert banks shared by the Qwen3.5 and Qwen4 adapters.

A bank ``[experts, hidden, intermediate]`` imports each expert's gate, up and down NVFP4 matrices
bit-exactly into ``nvfp4_expert_rg16_v1`` records (design docs/maintainer/qwen3_8-flash-next-design.md
§6.2). The sources are ModelOpt exports (``weight``, ``weight_scale``, ``weight_scale_2`` and, for a
W4A4 bank, ``input_scale``) or compressed-tensors exports (``weight_packed``, ``weight_global_scale``
and, for a W4A4 bank, ``input_global_scale``). A *single* bank is one gated expert stored as a one-record bank: a
Qwen3.5 shared expert, which the routed-expert kernels run as a resident job. Fused BF16
sources are converted separately to NVFP4 or block FP8.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch

from tools.artifact.codecs.nvfp4_expert import encode_nvfp4_expert_bank, nvfp4_expert_records
from tools.artifact.layouts import expert_bank_geometry, fp8_expert_geometry

from .methods import PrepareRequest, PreparedMethod
from .quantization.bf16_experts import quantize_fp8_b128_mse, quantize_nvfp4_mul_mse
from .sources.modelopt import nvfp4_matrix_words, nvfp4_packed_matrix_words
from .sources.safetensors import SafetensorsSource


@dataclass(frozen=True, slots=True)
class ExpertBankSource:
    """One layer's NVFP4 experts; only ``import_expert_bank`` can read it. ``packed`` selects a
    compressed-tensors export (``weight_packed`` / ``weight_global_scale``) instead of ModelOpt's. A bank is
    W4A4 when its matrices carry an activation scale (``activation_scale``) and W4A16 when they do not
    (``weight_only``)."""

    shape: tuple[int, int, int]
    label: str
    store: SafetensorsSource
    prefix: str  # "...mlp.experts." (expert e's gate is f"{prefix}{e}.gate_proj"), or a single leaf base
    packed: bool = False
    single: bool = False  # "...mlp.shared_expert.": the one expert's gate is f"{prefix}gate_proj"
    read_encoded: object = None
    weight_divisor: object = None
    input_divisor: object = None
    input_scale: object = None

    def leaf(self, expert: int, role: str) -> str:
        if self.single:
            if expert != 0:
                raise IndexError(f"{self.label}: a single bank has one expert")
            return f"{self.prefix}{role}_proj"
        return f"{self.prefix}{expert}.{role}_proj"

    @property
    def activation_scale(self) -> str:
        """The name of a matrix's activation scale: ModelOpt's multiplier or compressed-tensors' divisor."""
        return "input_global_scale" if self.packed else "input_scale"

    @property
    def weight_only(self) -> bool:
        """Whether the bank has no activation scales (a W4A16 bank). Every expert's three matrices must agree: a
        bank where some carry one and others do not is refused."""
        experts = 1 if self.single else self.shape[0]
        name = self.activation_scale
        scaled = {
            self.store.has(f"{self.leaf(e, role)}.{name}") for e in range(experts) for role in ("gate", "up", "down")
        }
        if len(scaled) != 1:
            raise ValueError(f"{self.label}: some experts' matrices carry an {name} and others do not")
        return not scaled.pop()

    def values(self, begin: int = 0, end: int | None = None) -> torch.Tensor:
        raise ValueError(f"{self.label}: an expert bank is imported exactly, never as values")


def weight_only_bank(source) -> bool:
    """Whether a routed-expert parameter's source is a weight-only compressed-tensors (W4A16) bank."""

    return isinstance(source, ExpertBankSource) and source.packed and source.weight_only


_BANK_CHUNK = 32  # experts encoded per step; bounds conversion memory at ~0.4 GB (Qwen4 records)


@dataclass(frozen=True, slots=True)
class FusedBf16Bank:
    """Gate/up and down matrices stored across all experts. Each role gets its own multiplier."""

    shape: tuple[int, int, int]
    label: str
    store: SafetensorsSource
    prefix: str
    read_encoded: object = None
    weight_divisor: object = None
    input_divisor: object = None
    input_scale: object = None

    def validate(self):
        e, h, i = self.shape
        for name, shape in (("gate_up_proj", (e, 2 * i, h)), ("down_proj", (e, h, i))):
            info = self.store.describe(self.prefix + name)
            if info.shape != shape or info.dtype != "BF16":
                raise ValueError(f"{self.prefix}{name}: expected BF16 {shape}, got {info.dtype} {info.shape}")

    def values(self, begin=0, end=None):
        raise ValueError(f"{self.label}: a fused expert bank requires an expert-bank quantizer")


def calibrated_nvfp4_mse_expert_bank(request: PrepareRequest) -> PreparedMethod:
    """The recipe binds a separate per-expert activation calibration in gate/up/down order."""
    if request.target.format != "nvfp4_mul" or request.target.layout != "nvfp4_expert_rg16_v1":
        raise ValueError("calibrated NVFP4 requires nvfp4_mul in nvfp4_expert_rg16_v1")
    return _quantize_bank(request, calibrated=True)


def fp8_mse_expert_bank(request: PrepareRequest) -> PreparedMethod:
    """Stream BF16 fused experts into block-scaled E4M3FN records."""
    if request.target.format != "fp8_e4m3fn_b128" or request.target.layout != "fp8_expert_b128_v1":
        raise ValueError("FP8 expert MSE requires fp8_e4m3fn_b128 in fp8_expert_b128_v1")
    return _quantize_bank(request)


def _quantize_bank(request: PrepareRequest, *, calibrated: bool = False) -> PreparedMethod:
    if request.parameters or len(request.inputs) != 1 or not isinstance(request.inputs[0].source, FusedBf16Bank):
        raise ValueError("expert quantization requires one fused BF16 bank and no numerical parameters")
    policy = "AllowA4" if calibrated else "A16Only"
    if any(request.policies[key] != policy for key in request.inputs[0].uses):
        raise ValueError(f"this fused BF16 bank needs {policy}")
    source = request.inputs[0].source
    request.require_input_shape(request.target.shape)
    source.validate()
    experts, h, i = source.shape
    nvfp4 = request.target.format == "nvfp4_mul"
    geometry = (expert_bank_geometry(request.target.format, source.shape) if nvfp4 else
                fp8_expert_geometry(request.target.format, source.shape))
    chunk = max(1, (128 << 20) // (6 * h * i))  # at most 128 MiB BF16 input, not the whole 5 GB layer

    def produce(output):
        plane = torch.empty((experts, 3), dtype=torch.float32) if nvfp4 else None
        for first in range(0, experts, chunk):
            end = min(first + chunk, experts)
            count = end - first
            gu = source.store.read_flat(source.prefix + "gate_up_proj", first * 2 * h * i, end * 2 * h * i)
            gu = gu.view(2 * count, i, h).to(request.device)
            down = source.store.read_flat(source.prefix + "down_proj", first * h * i, end * h * i)
            down = down.view(count, h, i).to(request.device)
            if nvfp4:
                gc, gs, gm = quantize_nvfp4_mul_mse(gu)
                dc, ds, dm = quantize_nvfp4_mul_mse(down)
                part = expert_bank_geometry("nvfp4_mul", (count, h, i))
                records = nvfp4_expert_records(gc[::2], gs[::2], gc[1::2], gs[1::2], dc, ds, part)
                plane[first:end] = torch.cat((gm.view(count, 2), dm[:, None]), dim=1).cpu()
            else:
                gc, gs = quantize_fp8_b128_mse(gu)
                dc, ds = quantize_fp8_b128_mse(down)
                records = torch.cat((gc.view(count, -1), dc.view(count, -1),
                                     gs.view(torch.uint8).view(count, -1), ds.view(torch.uint8).view(count, -1)), dim=1)
                if geometry.record_bytes != geometry.record_stride:
                    records = torch.nn.functional.pad(records, (0, geometry.record_stride - geometry.record_bytes))
            output.write_bytes(first * geometry.record_stride, memoryview(records.cpu().numpy()).cast("B"))
        if plane is not None:
            output.write_bytes(geometry.multiplier_offset, plane.numpy().tobytes())

    return request.job(produce=produce)


def import_expert_bank(request: PrepareRequest) -> PreparedMethod:
    """Write one layer's experts bit-exactly in ``nvfp4_expert_rg16_v1`` (design §6.2)."""

    if request.target.format != "nvfp4_mul" or request.target.layout != "nvfp4_expert_rg16_v1":
        raise ValueError("import_expert_bank requires nvfp4_mul in nvfp4_expert_rg16_v1")
    if request.parameters:
        raise ValueError("import_expert_bank accepts no numerical parameters")
    if len(request.inputs) != 1 or not isinstance(request.inputs[0].source, ExpertBankSource):
        raise ValueError("import_expert_bank requires exactly one expert-bank source")
    source = request.inputs[0].source
    if tuple(request.target.shape) != source.shape:
        raise ValueError("expert bank target shape differs from its source")
    experts, hidden, intermediate = source.shape
    geometry = expert_bank_geometry("nvfp4_mul", source.shape)
    words = nvfp4_packed_matrix_words if source.packed else nvfp4_matrix_words
    # Bound the in-flight codes at ~0.4 GB whatever the record size.
    chunk = max(1, _BANK_CHUNK * 2_764_800 // geometry.record_bytes)

    def produce(output):
        multipliers = []
        for first in range(0, experts, chunk):
            count = min(chunk, experts - first)
            gc, gs, uc, us, dc, ds, mult = [], [], [], [], [], [], []
            for e in range(first, first + count):
                gate = words(source.store, source.leaf(e, "gate"), (intermediate, hidden))
                up = words(source.store, source.leaf(e, "up"), (intermediate, hidden))
                down = words(source.store, source.leaf(e, "down"), (hidden, intermediate))
                gc.append(gate.codes)
                gs.append(gate.scales)
                uc.append(up.codes)
                us.append(up.scales)
                dc.append(down.codes)
                ds.append(down.scales)
                mult.append(torch.stack((gate.weight_scale_2, up.weight_scale_2, down.weight_scale_2)))
            part = encode_nvfp4_expert_bank(
                torch.stack(gc), torch.stack(gs), torch.stack(uc), torch.stack(us),
                torch.stack(dc), torch.stack(ds), torch.stack(mult), (count, hidden, intermediate),
            )
            output.write_bytes(first * geometry.record_stride, memoryview(part)[: count * geometry.record_stride])
            multipliers.append(torch.stack(mult))
        plane = torch.cat(multipliers).contiguous()
        output.write_bytes(geometry.multiplier_offset, plane.numpy().tobytes())

    return request.job(produce=produce)
