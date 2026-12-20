"""Word-equality qualification of a Mistral 5 Nano artifact (recipe ``mistral5_nano``; design
docs/maintainer/mistral5_nano-design.md §6), independent of the converter: its own safetensors reader, its own reading
of ``hybrid_layer_pattern`` and its own inverse of every name.

    python -m tools.convert.verify_mistral5 --model CHECKPOINT --artifact OUT.infernix [--drafter DIR] [--report FILE]

- Every bound BF16 or FP32 parameter equals its checkpoint tensor bit for bit, with its type and shape.
- Every MoE's ``mxfp4_expert_rg16_v1`` bank decodes to the checkpoint's per-expert ``w1``/``w2`` codes and UE8M0 scale
  words.
- Each projection's Use declares the forms the design gives it: a matrix stored with a ``qscale_weight`` permits A8
  and both ``q8_g32_canonical_v1`` and ``mxfp8_stored_v1``, with a ``weight_scale`` plane equal to that scale's exact
  BF16 words; the head, the GDP
  projections and the latent projections ``q8_g32_canonical_v1``; every other Use nothing.
- The text component's config carries ``params.json`` and its tokenizer resource is ``tekken.json`` byte for byte;
  the components carry the reference's own names (owner decision O1).
- The MTP drafter (``mtp``): its BF16 tensors bit for bit; its drafting forms (those the artifact records as
  ``mtp_forms``, else Q8 projections and Q2 experts) by format, shape and decoded values within the format's error
  of each matrix's own values (so a swapped or misplaced expert fails); A16-only Uses, and its Use on the trunk's
  head. A scaled projection's values are its BF16 words: its ``qscale_weight`` is the step MXFP8 would quantize
  them with (2^ceil(log2(amax/448)) of each block's words), which the drafting forms do not use. The report gives
  the largest error per format.
- The DFlash2 drafter (``dflash2``, checked against ``--drafter``, its own checkpoint): its BF16 tensors bit for bit,
  its NVFP4 and Q8 matrices by format, shape and decoded values within the format's error, the context's K/V the
  query block's own words, and its Use on the trunk's head.
- The Pixtral tower (``vision``): every tensor bit for bit, the patch convolution as its [hidden, 3 x 14 x 14]
  matrix, and a config carrying ``params.json``'s ``vision_encoder``.

Every checkpoint tensor must be consumed, except those of components the artifact does not hold, which the report
lists.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from math import prod
from pathlib import Path
import re
import struct
import time

import numpy as np
import torch

from tools.artifact.codecs.mxfp4_expert import decode_mxfp4, decode_mxfp4_expert_bank_words
from tools.artifact.codecs.nvfp4 import decode_nvfp4_words
from tools.artifact.codecs.row_split import dequantize_row_split, split_row_planes
from tools.artifact.layouts import mxfp4_expert_geometry, row_split_geometry
from tools.artifact.reader import Artifact

_DTYPES = {"BF16": torch.bfloat16, "F32": torch.float32, "U8": torch.uint8}
_FORMAT = {"BF16": "bf16", "F32": "fp32"}
_WIDTH = {"bf16": 2, "fp32": 4}
# Checkpoint tensors of components a text-only artifact does not hold.
_LATER_COMPONENTS = {"mtp": ("mtp_",), "vision": ("vision_encoder.", "vision_language_adapter.", "patch_merger.",
                                                  "pre_mm_projector_norm.")}

_TOP = {"text/token_embedding": "tok_embeddings.weight", "text/output_head": "output.weight",
        "text/final_norm": "norm.weight", "text/readout": "wide_residual_readout.read_logit"}
# A block's parameters below text/blocks/{b}/: (which layer holds it, its name there).
_MIXER, _FFN = "mixer", "ffn"
_BLOCK = {
    "attention_norm": (_MIXER, "attention_norm.weight"),
    "attention_connection/read": (_MIXER, "attention_connection.reader.read_logit"),
    "attention_connection/retention": (_MIXER, "attention_connection.writer.discount.retention_logit"),
    "attention_connection/write": (_MIXER, "attention_connection.writer.write_logit"),
    "gdp/query": (_MIXER, "attention.wq.weight"), "gdp/key": (_MIXER, "attention.wk.weight"),
    "gdp/value": (_MIXER, "attention.wv.weight"), "gdp/gate": (_MIXER, "attention.wo_gate.weight"),
    "gdp/decay": (_MIXER, "attention.w_decay.weight"), "gdp/beta": (_MIXER, "attention.w_beta.weight"),
    "gdp/output": (_MIXER, "attention.wo.weight"),
    "gdp/query_conv": (_MIXER, "attention.q_conv1d.weight"), "gdp/key_conv": (_MIXER, "attention.k_conv1d.weight"),
    "gdp/value_conv": (_MIXER, "attention.v_conv1d.weight"),
    "gdp/a_log": (_MIXER, "attention.decay.A_log"), "gdp/dt_bias": (_MIXER, "attention.decay.dt_bias"),
    "gdp/output_norm": (_MIXER, "attention.o_norm.weight"),
    "attention/query": (_MIXER, "attention.wq.weight"), "attention/key": (_MIXER, "attention.wk.weight"),
    "attention/value": (_MIXER, "attention.wv.weight"), "attention/output": (_MIXER, "attention.wo.weight"),
    "attention/indexer/query_norm": (_MIXER, "attention.indexer.q_input_norm.weight"),
    "attention/indexer/query_norm_bias": (_MIXER, "attention.indexer.q_input_norm.bias"),
    "attention/indexer/query": (_MIXER, "attention.indexer.wq_b.weight"),
    "attention/indexer/key": (_MIXER, "attention.indexer.wk.weight"),
    "attention/indexer/weights": (_MIXER, "attention.indexer.weights_proj.weight"),
    "attention/indexer/key_norm": (_MIXER, "attention.indexer.k_norm.weight"),
    "attention/indexer/key_norm_bias": (_MIXER, "attention.indexer.k_norm.bias"),
    "ffn_norm": (_FFN, "ffn_norm.weight"),
    "ffn_connection/read": (_FFN, "ffn_connection.reader.read_logit"),
    "ffn_connection/retention": (_FFN, "ffn_connection.writer.discount.retention_logit"),
    "ffn_connection/write": (_FFN, "ffn_connection.writer.write_logit"),
    "ffn/up": (_FFN, "ffn.ffn.w1.weight"), "ffn/down": (_FFN, "ffn.ffn.w2.weight"),
    "moe/pre_norm": (_FFN, "shortcut_moe_pre_norm.weight"), "moe/reader": (_FFN, "shortcut_moe_reader.read_logit"),
    "moe/router": (_FFN, "gate.weight"), "moe/router_bias": (_FFN, "router_biases"),
    "moe/latent_down": (_FFN, "routed_expert_down_proj.weight"),
    "moe/latent_norm": (_FFN, "routed_expert_norm.weight"),
    "moe/latent_up": (_FFN, "routed_expert_up_proj.weight"),
    "moe/shared/up": (_FFN, "shared_experts.w1.weight"), "moe/shared/down": (_FFN, "shared_experts.w2.weight"),
}
_Q8_AT_LOAD = re.compile(r"text/output_head|text/blocks/\d+/(gdp/(query|key|value|gate|output)|moe/latent_(down|up))")
# The MTP drafter: its own stem and norms, and one layer stored as mtp_layers.0 with a trunk block's names.
_MTP_TOP = {"mtp/embedding_norm": "mtp_norm_e.weight", "mtp/hidden_norm": "mtp_norm_h.weight",
            "mtp/stem": "mtp_linear.weight", "mtp/final_norm": "mtp_norm.weight"}
_MTP_LAYER = {name for name in _BLOCK if name.startswith(("attention/", "moe/")) and name != "moe/reader"} | {
    "attention_norm", "ffn_norm"}
# Drafting forms (design §6.1): the router and the indexer's head weights stay BF16; the other projections Q8; the
# routed experts Q2.
_MTP_BF16 = {"mtp/moe/router", "mtp/attention/indexer/weights"}
# The Pixtral tower, stored bit for bit.
_VISION_TOP = {"vision/patch_embedding": "vision_encoder.patch_conv.weight",
               "vision/pre_norm": "vision_encoder.ln_pre.weight", "vision/merger/norm": "pre_mm_projector_norm.weight",
               "vision/merger/projection": "patch_merger.merging_layer.weight",
               "vision/adapter/in": "vision_language_adapter.w_in.weight",
               "vision/adapter/out": "vision_language_adapter.w_out.weight"}
_VISION_LAYER = {"attention_norm": "attention_norm.weight", "attention/query": "attention.wq.weight",
                 "attention/key": "attention.wk.weight", "attention/value": "attention.wv.weight",
                 "attention/output": "attention.wo.weight", "ffn_norm": "ffn_norm.weight",
                 "ffn/gate": "feed_forward.w1.weight", "ffn/up": "feed_forward.w3.weight",
                 "ffn/down": "feed_forward.w2.weight"}
_MTP_PROJECTIONS, _MTP_EXPERTS = "q8_g32_fp16", "q2_g64_fp16"
# The DFlash2 drafter: (its tensor, the stored form).
_NV, _Q8, _BF = "nvfp4", "q8_g32_fp16", "bf16"
_DFLASH2_TOP = {"feature_projection": ("fc.weight", _NV), "context_norm": ("hidden_norm.weight", _BF),
                "final_norm": ("norm.weight", _BF),
                "candidate_selector/hidden_projection": ("candidate_selector.hidden_projection.weight", _BF),
                "candidate_selector/predecessor_codebook": ("candidate_selector.predecessor_codebook", _BF),
                "candidate_selector/successor_codebook": ("candidate_selector.successor_codebook", _BF)}
_DFLASH2_LAYER = {"input_norm": ("input_layernorm.weight", _BF), "post_attention_norm": ("post_attention_layernorm.weight", _BF),
                  "attention/query_norm": ("self_attn.q_norm.weight", _BF), "attention/key_norm": ("self_attn.k_norm.weight", _BF),
                  "attention/query": ("self_attn.q_proj.weight", _Q8), "attention/key": ("self_attn.k_proj.weight", _Q8),
                  "attention/value": ("self_attn.v_proj.weight", _Q8),
                  "attention/context_key": ("self_attn.k_proj.weight", _Q8),
                  "attention/context_value": ("self_attn.v_proj.weight", _Q8),
                  "attention/output": ("self_attn.o_proj.weight", _NV), "mlp/gate": ("mlp.gate_proj.weight", _NV),
                  "mlp/up": ("mlp.up_proj.weight", _NV), "mlp/down": ("mlp.down_proj.weight", _NV),
                  "attention_conv/base_kernel": ("attention_conv.base_kernel", _BF),
                  "attention_conv/kernel_projection": ("attention_conv.kernel_projection.weight", _BF),
                  "mlp_conv/base_kernel": ("mlp_conv.base_kernel", _BF),
                  "mlp_conv/kernel_projection": ("mlp_conv.kernel_projection.weight", _BF)}


class _Checkpoint:
    """The consolidated shards, read through memory mapping; ``get`` returns a tensor's stored words."""

    def __init__(self, root: Path):
        index = json.loads((root / "consolidated.safetensors.index.json").read_text(encoding="utf-8"))
        self.files: dict[str, tuple[dict, int, np.memmap]] = {}
        self.header: dict[str, tuple[str, dict]] = {}
        for file in sorted(set(index["weight_map"].values())):
            with open(root / file, "rb") as handle:
                length = struct.unpack("<Q", handle.read(8))[0]
                header = json.loads(handle.read(length))
            header.pop("__metadata__", None)
            self.files[file] = (header, 8 + length, np.memmap(root / file, dtype=np.uint8, mode="r"))
            self.header.update({name: (file, info) for name, info in header.items()})
        self.used: set[str] = set()
        self.mtp_sources: dict[str, str] = {}

    def info(self, name: str) -> dict:
        return self.header[name][1]

    def get(self, name: str) -> torch.Tensor:
        file, info = self.header[name]
        _, base, data = self.files[file]
        begin, end = info["data_offsets"]
        self.used.add(name)
        raw = torch.from_numpy(np.array(data[base + begin:base + end]))
        if name.startswith("mtp_"):
            digest = hashlib.sha256(json.dumps([info["dtype"], info["shape"]]).encode())
            digest.update(raw.numpy())
            self.mtp_sources[name] = digest.hexdigest()
        return raw.view(_DTYPES[info["dtype"]]).reshape(info["shape"])


def _layers(pattern: str) -> list[tuple[int, int | None, str | None]]:
    """Each block's (mixer position, FFN position, FFN kind): a mixer (M or *) opens a block; E puts a shortcut MoE in
    it, stored at the mixer's position; - a dense FFN stored at its own position."""
    blocks: list[list] = []
    for position, symbol in enumerate(pattern):
        if symbol in "M*":
            blocks.append([position, None, None])
        elif symbol in "E-":
            if not blocks or blocks[-1][2] is not None:
                raise AssertionError(f"pattern {pattern!r}: an FFN at {position} has no mixer")
            blocks[-1][1:] = [blocks[-1][0] if symbol == "E" else position, "moe" if symbol == "E" else "dense"]
        else:
            raise AssertionError(f"pattern {pattern!r}: unknown symbol {symbol!r} at {position}")
    return [tuple(b) for b in blocks]


def _source(name: str, layers) -> str:
    if name in _TOP:
        return _TOP[name]
    if name in _MTP_TOP:
        return _MTP_TOP[name]
    if name in _VISION_TOP:
        return _VISION_TOP[name]
    match = re.fullmatch(r"vision/layers/(\d+)/(.+)", name)
    if match:
        if match.group(2) not in _VISION_LAYER:
            raise AssertionError(f"{name}: no checkpoint source is known")
        return f"vision_encoder.transformer.layers.{match.group(1)}.{_VISION_LAYER[match.group(2)]}"
    if name.startswith("mtp/"):
        match = re.fullmatch(r"mtp/moe/experts/(\d+)/(up|down)", name)
        if match:
            return f"mtp_layers.0.experts.{match.group(1)}.{'w1' if match.group(2) == 'up' else 'w2'}."
        if name.removeprefix("mtp/") not in _MTP_LAYER:
            raise AssertionError(f"{name}: no checkpoint source is known")
        return "mtp_layers.0." + _BLOCK[name.removeprefix("mtp/")][1]
    match = re.fullmatch(r"text/blocks/(\d+)/(.+)", name)
    if not match or match.group(2) not in _BLOCK:
        raise AssertionError(f"{name}: no checkpoint source is known")
    mixer, ffn, _ = layers[int(match.group(1))]
    where, leaf = _BLOCK[match.group(2)]
    position = mixer if where == _MIXER else ffn
    if position is None:
        raise AssertionError(f"{name}: block {match.group(1)} has no FFN")
    return f"layers.{position}.{leaf}"


def _bound(artifact: Artifact, binding: dict) -> bytes:
    if "object" in binding:
        return artifact.read_object(binding["object"])
    chunks = []
    for part in binding["parts"]:
        obj = artifact.object(part["object"])
        width = _WIDTH[obj.format]
        first, last = part["range"]
        chunks.append(artifact.read_range(obj.offset + first * width, (last - first) * width))
    return b"".join(chunks)


def _bytes(tensor: torch.Tensor) -> bytes:
    return tensor.contiguous().view(torch.uint8).numpy().tobytes()


def _check_geometry(artifact: Artifact, name: str, binding: dict, info: dict) -> None:
    formats = {artifact.object(p["object"]).format for p in binding.get("parts", [binding])}
    if formats != {_FORMAT[info["dtype"]]}:
        raise AssertionError(f"{name}: stored as {sorted(formats)}, the checkpoint's tensor is {info['dtype']}")
    shape = list(info["shape"])
    if name == "vision/patch_embedding":  # the convolution [hidden, channels, patch, patch] as its matrix
        shape = [shape[0], prod(shape[1:])]
    if "object" in binding and list(artifact.object(binding["object"]).shape) != shape:
        raise AssertionError(f"{name}: shape {artifact.object(binding['object']).shape} differs from {shape}")


def _verify_bank(artifact: Artifact, name: str, binding: dict, ck: _Checkpoint, position: int, params: dict,
                 draft=None) -> None:
    obj = artifact.object(binding["object"])
    if (obj.format, obj.layout) != ("mxfp4_e2m1_g32_e8m0", "mxfp4_expert_rg16_v1"):
        raise AssertionError(f"{name}: stored as {obj.format}/{obj.layout}")
    moe = params["moe"]
    shape = (moe["num_experts"], moe["expert_latent_dim"], moe["expert_hidden_dim"])
    geometry = mxfp4_expert_geometry(obj.format, shape)
    if tuple(obj.shape) != shape or obj.bytes != geometry.payload_bytes:
        raise AssertionError(f"{name}: bank geometry differs from {shape}")
    # One complete record, including its alignment tail. read_range follows the
    # artifact's file segments even when a record straddles a part boundary.
    for e in range(shape[0]):
        record = artifact.read_range(obj.offset + e * geometry.record_stride, geometry.record_stride)
        if draft is not None:
            draft.record(f"{name}/{e}", obj.format, shape[1:], record)
        words = decode_mxfp4_expert_bank_words(record, (1, *shape[1:]))
        for key, matrix, leaf in (("up_codes", "w1", "weight"), ("up_scales", "w1", "weight_scale"),
                                  ("down_codes", "w2", "weight"), ("down_scales", "w2", "weight_scale")):
            prefix = "mtp_layers" if draft is not None else "layers"
            source = f"{prefix}.{position}.experts.{e}.{matrix}.{leaf}"
            if not torch.equal(words[key][0], ck.get(source)):
                raise AssertionError(f"{name}: {key} differs from the checkpoint's {source}")
        del words, record


# A drafting form's decoded values against its own source, as ||decoded - source||_F / ||source||_F: a Q8 g32 absmax
# matrix is far inside 2 %, a Q2 g64 MSE matrix inside 75 % (about 0.4 on Gaussian or MXFP4 values); another matrix's
# rows (a swapped, misplaced or transposed source) give about 1.4.
# A Q4 g64 matrix lands near 0.1 on Gaussian values; BF16 holds every drafter value exactly (an MXFP4 value, or a
# BF16 word), so its bound is equality.
_DRAFT_ERROR = {"bf16": 0.0, "nvfp4": 0.25, "q8_g32_fp16": 0.02, "q4_g64_fp16": 0.4, "q2_g64_fp16": 0.75}
# The forms the pre-upload trial may store each part in (design §9.12); the artifact records its own (provenance
# ``mtp_forms``), and an artifact without that record holds the starting forms.
_DRAFT_FORMS = {"projections": ("bf16", "nvfp4", "q8_g32_fp16", "q4_g64_fp16", "q2_g64_fp16"),
                "experts": ("bf16", "mxfp4_e2m1_g32_e8m0", "q4_g64_fp16", "q2_g64_fp16")}


def _declared_forms(directory) -> dict[str, str]:
    forms = directory.provenance.get("mtp_forms", {"projections": _MTP_PROJECTIONS, "experts": _MTP_EXPERTS})
    if set(forms) != set(_DRAFT_FORMS) or any(forms[part] not in _DRAFT_FORMS[part] for part in _DRAFT_FORMS):
        raise AssertionError(f"the artifact records MTP forms {forms}; a drafter's are one of {_DRAFT_FORMS}")
    return forms
_NEAR_DEAD = 2.0 ** -40  # RMS below which a matrix's error is not judged (its groups take the 2^-24 rescue scale)


class _Payloads:
    """Grouped parents read once; a part's rows decode from their own planes (row_split_k128_v1)."""

    def __init__(self, artifact: Artifact):
        self.artifact, self.words = artifact, {}
        self.digests = {}

    def record(self, name: str, form: str, shape, *planes) -> None:
        # Sorted logical names, including their row shape and the byte count
        # of each plane. Object IDs, file offsets and alignment gaps are immaterial.
        if form not in self.digests:
            self.digests[form] = hashlib.sha256()
        digest = self.digests[form]
        digest.update(json.dumps([name, form, list(shape), [len(p) for p in planes]]).encode())
        for plane in planes:
            digest.update(plane)

    def rows(self, name: str, part: dict, k: int) -> torch.Tensor:
        obj = self.artifact.object(part["object"])
        if obj.id not in self.words:  # the MTP's grouped objects, ~1 GB in all, each read once
            self.words[obj.id] = memoryview(self.artifact.read_object(obj.id))
        first, last = part.get("range", (0, prod(obj.shape)))
        if first % k or last % k or obj.shape[-1] != k:
            raise AssertionError(f"{obj.id}: a drafting part is not whole rows of K {k}")
        if obj.format == "nvfp4":
            if obj.layout != "block_scale_k16_m128x4_v1" or first % (128 * k) or last % (128 * k):
                raise AssertionError(f"{name}: incomplete NVFP4 scale tile")
            codes, scales, divisor = decode_nvfp4_words(self.words[obj.id], obj.shape)
            span = slice(first // k, last // k)
            codes, scales = codes[span], scales[span]
            self.record(name, obj.format, ((last - first) // k, k), codes.numpy().tobytes(),
                        scales.numpy().tobytes(), divisor.numpy().tobytes())
            levels = torch.tensor([0., .5, 1., 1.5, 2., 3., 4., 6., 0., -.5, -1., -1.5, -2., -3., -4., -6.],
                                  dtype=torch.float64)
            indices = torch.stack((codes & 15, codes >> 4), dim=-1).reshape(-1, k).long()
            factors = scales.view(torch.float8_e4m3fn).to(torch.float64) / divisor.double()
            return levels[indices] * factors.repeat_interleave(16, dim=1)
        if obj.format == "bf16":
            self.record(name, obj.format, ((last - first) // k, k), self.words[obj.id][2 * first:2 * last])
            words = np.frombuffer(self.words[obj.id], dtype=np.int16, count=last - first, offset=2 * first).copy()
            return torch.from_numpy(words).view(torch.bfloat16).reshape(-1, k).to(torch.float32)
        geometry = row_split_geometry(obj.format, obj.shape)
        planes = split_row_planes(self.words[obj.id], geometry, first // k, (last - first) // k)
        self.record(name, obj.format, (planes.rows, k), planes.base, planes.high, planes.scale)
        return dequantize_row_split(planes, obj.format, ((last - first) // k, k), dtype=torch.float32)


def _verify_drafting_form(artifact: Artifact, name: str, binding: dict, ck: _Checkpoint, source: str,
                          payloads: _Payloads, errors: dict, forms: dict[str, str]) -> None:
    """An MTP matrix stored in its drafting form: the form the artifact declares for its part, the matrix's logical
    shape, and its decoded values within the format's error of its own values (the checkpoint's BF16 words, or an
    expert's exact MXFP4 values), so a same-shape swap or a wrong source object fails."""
    expected = forms["experts" if name.startswith("mtp/moe/experts/") else "projections"]
    formats = {artifact.object(p["object"]).format for p in binding.get("parts", [binding])}
    if formats != {expected}:
        raise AssertionError(f"{name}: stored as {sorted(formats)}; its drafting form is {expected}")
    if source.endswith("."):  # an expert matrix: [N, K/2] codes
        rows, half = ck.info(source + "weight")["shape"]
        shape, words = [rows, 2 * half], (source + "weight", source + "weight_scale")
        values = decode_mxfp4(ck.get(source + "weight"), ck.get(source + "weight_scale")).to(torch.float32)
    else:
        shape, words = ck.info(source)["shape"], (source, source.removesuffix(".weight") + ".qscale_weight")
        values = ck.get(source).to(torch.float32)
    if "object" in binding and list(artifact.object(binding["object"]).shape) != list(shape):
        raise AssertionError(f"{name}: shape {artifact.object(binding['object']).shape} differs from {shape}")
    decoded = torch.cat([payloads.rows(name, part, shape[1]) for part in binding.get("parts", [binding])])
    if list(decoded.shape) != list(shape):
        raise AssertionError(f"{name}: its parts hold {list(decoded.shape)}, the matrix is {shape}")
    scale = float(values.square().mean().sqrt())
    if scale < _NEAR_DEAD:
        errors["near_dead"] = errors.get("near_dead", 0) + 1
    else:
        error = float((decoded - values).square().mean().sqrt()) / scale
        if error > _DRAFT_ERROR[expected]:
            raise AssertionError(f"{name}: decoded values differ from {source} by {error:.3f} (bound "
                                 f"{_DRAFT_ERROR[expected]})")
        errors[expected] = max(errors.get(expected, 0.0), round(error, 4))
    for word in words:
        if word in ck.header and word not in ck.used:
            ck.get(word)  # include optional source scales, even when the drafting form uses only BF16 words


def _verify_heads(artifact: Artifact, ck: _Checkpoint, params: dict, tekken: dict) -> dict:
    """Validate mapped proposal rows against the checkpoint head, independent of the converter's gathers."""
    directory = artifact.directory
    spec = directory.components["text"].get("proposal")
    vocab, k = params["vocab_size"], params["dim"]
    expected = set()
    if spec is not None:
        expected.update(("proposal/head", "proposal/token_ids"))
    if "screen/output_head" in directory.bindings:
        expected.add("screen/output_head")
        if spec is not None:
            expected.add("screen/proposal_head")
    actual = {n for n in directory.bindings if n.startswith(("proposal/", "screen/"))}
    if actual != expected:
        raise AssertionError(f"inconsistent proposal or screen objects: {sorted(actual ^ expected)}")
    if not expected:
        return {}
    head = ck.get("output.weight")
    ids = None
    result = {}

    def tensor(name, fmt, layout, shape):
        binding = directory.bindings[name]
        if set(binding) != {"object"}:
            raise AssertionError(f"{name}: expected a complete object")
        obj = artifact.object(binding["object"])
        if (obj.format, obj.layout, tuple(obj.shape)) != (fmt, layout, shape):
            raise AssertionError(f"{name}: invalid format, layout or shape")
        return memoryview(artifact.read_object(obj.id))

    if spec is not None:
        rows = spec["rows"]
        if spec["domain"] != "indexed" or not 0 < rows <= vocab or not {"mtp", "dflash2"} & set(directory.components):
            raise AssertionError("invalid proposal domain or missing drafter")
        raw_ids = tensor("proposal/token_ids", "int32", "contiguous_le_v1", (rows,))
        ids = np.frombuffer(raw_ids, dtype="<i4").astype(np.int64)
        specials = tekken["config"]["default_num_special_tokens"]
        if (ids.min() < 0 or ids.max() >= vocab or np.unique(ids).size != rows or
                np.count_nonzero(ids < specials) != specials):
            raise AssertionError("proposal token map must be unique, in range and include all specials")
        if [u["input"] for u in directory.uses if u["parameter"] == "proposal/head"] != [
                f"{c}/final_hidden" for c in ("mtp", "dflash2") if c in directory.components]:
            raise AssertionError("proposal head needs exactly one use a drafter")
        fmt = "q4_g64_fp16"
        g = row_split_geometry(fmt, (rows, k))
        raw = tensor("proposal/head", fmt, "row_split_k128_v1", (rows, k))
        for first in range(0, rows, 1024):
            indices = ids[first:first + 1024]
            planes = split_row_planes(raw, g, first, len(indices))
            # Canonical absmax: binary32 division rounded to half, rescue nonzero
            # underflows, choose nearest-even codes with the reciprocal of the stored scale.
            matrix = np.zeros((len(indices), g.k_pad), dtype=np.float32)
            matrix[:, :k] = head[torch.from_numpy(indices)].float().numpy()
            groups = matrix.reshape(-1, 64)
            peak = np.max(np.abs(groups), axis=1)
            scales = (peak.astype(np.float64) / 7).astype(np.float32).astype("<f2")
            scales[(peak > 0) & (scales == 0)] = 2.0 ** -24
            inv = np.divide(1.0, scales.astype(np.float64), out=np.zeros(len(scales)), where=scales != 0)
            codes = np.rint(groups * inv.astype(np.float32)[:, None]).clip(-8, 7).astype(np.int8).view(np.uint8)
            packed = (codes[:, 0::2] & 15) | (codes[:, 1::2] << 4)
            if scales.tobytes() != planes.scale or packed.tobytes() != planes.base:
                raise AssertionError(f"proposal/head: Q4 codes or scales differ from mapped rows at {first}")
        result["proposal_rows"] = rows
        result["proposal_ids_sha256"] = hashlib.sha256(raw_ids).hexdigest()
    if "screen/output_head" in expected:
        fmt = "q2_g64_fp16"
        g = row_split_geometry(fmt, (vocab, k))
        raw = tensor("screen/output_head", fmt, "row_split_k128_v1", (vocab, k))
        worst = 0.0
        for first in range(0, vocab, 1024):
            n = min(1024, vocab - first)
            planes = split_row_planes(raw, g, first, n)
            got = dequantize_row_split(planes, fmt, (n, k), dtype=torch.float32)
            want = head[first:first + n].float()
            error = torch.linalg.vector_norm(got - want, dim=1)
            norm = torch.linalg.vector_norm(want, dim=1)
            if not torch.isfinite(error).all() or (error > _DRAFT_ERROR[fmt] * norm).any():
                raise AssertionError(f"screen/output_head: excessive row error from {first}")
            worst = max(worst, float((error / norm.clamp_min(1e-30)).max()))
        result["screen_max_relative_l2"] = worst
        if ids is not None:
            shape = (len(ids), k)
            sub = tensor("screen/proposal_head", fmt, "row_split_k128_v1", shape)
            src = split_row_planes(raw, g)
            dst = split_row_planes(sub, row_split_geometry(fmt, shape))
            for part in ("base", "scale"):
                a = np.frombuffer(getattr(src, part), dtype=np.uint8).reshape(vocab, -1)
                b = np.frombuffer(getattr(dst, part), dtype=np.uint8).reshape(len(ids), -1)
                if not np.array_equal(a[ids], b):
                    raise AssertionError(f"screen/proposal_head: mapped {part} words differ")
    return result


def _verify_dflash2(artifact: Artifact, root: Path, payloads: _Payloads) -> dict:
    """The bundled DFlash2 drafter against its own checkpoint."""
    from safetensors import safe_open

    directory = artifact.directory
    raw = json.loads((root / "config.json").read_text(encoding="utf-8"))
    config = directory.components["dflash2"]["config"]
    block = config["dflash_config"]
    for key in ("target_layer_ids", "mask_token_id", "conv_kernel_size", "conv_group_size", "selector_rank", "selector_top_k"):
        if block[key] != raw["dflash_config"][key]:
            raise AssertionError(f"dflash2 config: {key} differs from the drafter's")
    if config["block_size"] != raw["dflash_config"]["block_size"] or config["no_rope_layers"] != raw["no_rope_layers"]:
        raise AssertionError("dflash2 config: block size or unrotated layers differ from the drafter's")
    if not any(u["parameter"] == "text/output_head" and u["input"] == "dflash2/final_hidden" for u in directory.uses):
        raise AssertionError("the DFlash2 drafter has no Use on text/output_head")
    wanted = {f"dflash2/{n}": v for n, v in _DFLASH2_TOP.items()}
    for i in range(raw["num_hidden_layers"]):
        wanted |= {f"dflash2/layers/{i}/{n}": (f"layers.{i}.{tensor}", form) for n, (tensor, form) in _DFLASH2_LAYER.items()}
    held = {n for n in directory.bindings if n.startswith("dflash2/")}
    if held != set(wanted):
        raise AssertionError(f"dflash2 parameters differ: {sorted(held ^ set(wanted))[:6]}")
    worst: dict[str, float] = {}
    with safe_open(str(root / "model.safetensors"), "pt") as source:
        tensors = {tensor for tensor, _ in wanted.values()}
        if set(source.keys()) != tensors:
            raise AssertionError(f"drafter tensors not in the artifact: {sorted(set(source.keys()) ^ tensors)[:6]}")
        for name, (tensor, form) in sorted(wanted.items()):
            binding, stored = directory.bindings[name], source.get_tensor(tensor)
            parts = binding.get("parts", [binding])
            if {artifact.object(p["object"]).format for p in parts} != {form}:
                raise AssertionError(f"{name}: not stored as {form}")
            if form == _BF:
                if _bound(artifact, binding) != _bytes(stored):
                    raise AssertionError(f"{name}: the artifact's words differ from {tensor}")
                continue
            decoded = torch.cat([payloads.rows(name, part, stored.shape[1]) for part in parts])
            if decoded.shape != stored.shape:
                raise AssertionError(f"{name}: its parts hold {list(decoded.shape)}, the matrix is {list(stored.shape)}")
            values = stored.to(torch.float32)
            error = float((decoded - values).norm() / values.norm())
            if error > _DRAFT_ERROR[form]:
                raise AssertionError(f"{name}: decoded values differ from {tensor} by {error:.3f}")
            worst[form] = max(worst.get(form, 0.0), round(error, 4))
    for i in range(raw["num_hidden_layers"]):
        for role in ("key", "value"):
            p = f"dflash2/layers/{i}/attention/"
            if directory.bindings[p + "context_" + role] != directory.bindings[p + role]:
                raise AssertionError(f"{p}context_{role}: not the query block's own words")
    return {"parameters": len(wanted), "largest_error": worst}


def _verify_uses(artifact: Artifact, ck: _Checkpoint, layers) -> dict:
    counts = {"mxfp8_stored": 0, "q8_canonical": 0, "as_stored": 0, "mtp_a16": 0, "dflash2_a16": 0}
    for use in artifact.directory.uses:
        name = use["parameter"]
        if name.startswith(("mtp/", "dflash2/")) or name == "proposal/head":  # drafter uses 16-bit activations
            if use.get("activation_policy", "A16Only") != "A16Only" or "load_forms" in use or "auxiliaries" in use:
                raise AssertionError(f"{name}: a drafter's Use is A16Only with no load form")
            counts["dflash2_a16" if name.startswith("dflash2/") else "mtp_a16"] += 1
            continue
        if name.endswith("/moe/experts"):
            if use.get("activation_policy") not in ("AllowA4", "AllowA8") or "load_forms" in use:
                raise AssertionError(f"{name}: the expert Use must permit reference A8 and declare no load form")
            if use["activation_policy"] == "AllowA4":
                counts["mx4_permitted"] = counts.get("mx4_permitted", 0) + 1
            continue
        source = _source(name, layers)
        scale = source.removesuffix(".weight") + ".qscale_weight"
        forms = use.get("load_forms")
        if scale in ck.header:
            if forms != ["q8_g32_canonical_v1", "mxfp8_stored_v1"] or use.get("activation_policy") != "AllowA8":
                raise AssertionError(f"{name}: a scaled matrix declares {forms}, {use.get('activation_policy')}")
            stored = ck.get(scale)
            words = stored.to(torch.bfloat16)
            if not torch.equal(words.to(torch.float32), stored):
                raise AssertionError(f"{scale}: a scale is not exact in BF16")
            if _bound(artifact, use["auxiliaries"]["weight_scale"]) != _bytes(words):
                raise AssertionError(f"{name}: its weight_scale plane differs from {scale}")
            counts["mxfp8_stored"] += 1
        elif _Q8_AT_LOAD.fullmatch(name):
            if forms != ["q8_g32_canonical_v1"] or "auxiliaries" in use:
                raise AssertionError(f"{name}: declares {forms}; the design gives it q8_g32_canonical_v1")
            counts["q8_canonical"] += 1
        elif forms is not None:
            raise AssertionError(f"{name}: declares {forms}; the design gives it none")
        else:
            counts["as_stored"] += 1
    return counts


def verify(model: Path, artifact_path: Path, drafter: Path | None = None) -> dict:
    began = time.time()
    ck = _Checkpoint(model)
    params = json.loads((model / "params.json").read_text(encoding="utf-8"))
    layers = _layers(params["hybrid_layer_pattern"])
    counts = {"direct": 0, "mxfp4_banks": 0}
    draft_errors: dict = {}  # the largest relative error per drafting format, and near-dead matrices not judged
    with Artifact(artifact_path) as artifact:
        payloads = _Payloads(artifact)
        counts["artifact_id"] = artifact.artifact_id.hex()
        directory = artifact.directory
        text = directory.components["text"]
        if text["config"].get("params") != params:
            raise AssertionError("the text config does not carry params.json")
        # The reference's own names (owner decision O1).
        if (text["config"].get("architectures"), text["config"].get("model_type")) != (
                ["MistralLarge5ForCausalLM"], "mistral_large5"):
            raise AssertionError("the text config does not name MistralLarge5ForCausalLM / mistral_large5")
        if "mtp" in directory.components:
            packed = _declared_forms(directory)["experts"] == "mxfp4_e2m1_g32_e8m0"
            if packed != ("mtp/moe/experts" in directory.bindings) or (
                    packed and any(n.startswith("mtp/moe/experts/") for n in directory.bindings)):
                raise AssertionError("MTP bank and declared expert form disagree")
            if directory.components["mtp"]["config"].get("architectures") != ["MistralLarge5MTP"]:
                raise AssertionError("the mtp config does not name MistralLarge5MTP")
            # The drafter's logits come from the trunk's head: it needs its own Use there.
            if not any(u["parameter"] == "text/output_head" and u["input"] == "mtp/final_hidden"
                       for u in directory.uses):
                raise AssertionError("the MTP has no Use on text/output_head")
        if "vision" in directory.components and directory.components["vision"]["config"] != {
                "model_type": "pixtral", "vision_encoder": params["vision_encoder"]}:
            raise AssertionError("the vision config is not pixtral with params.json's vision_encoder")
        if artifact.read_object(text["resources"]["tekken.json"]) != (model / "tekken.json").read_bytes():
            raise AssertionError("tekken.json differs from the checkpoint's")
        if "proposal" in text or any(n.startswith(("proposal/", "screen/")) for n in directory.bindings):
            counts["heads"] = _verify_heads(artifact, ck, params, json.loads((model / "tekken.json").read_bytes()))
        if ("dflash2" in directory.components) != (drafter is not None):
            raise AssertionError("a dflash2 component is checked against its own checkpoint (--drafter), and only it")
        if drafter is not None:
            counts["dflash2"] = _verify_dflash2(artifact, drafter, _Payloads(artifact))
        for name in sorted(directory.bindings):
            if name.startswith(("proposal/", "screen/", "dflash2/")):
                continue
            binding = directory.bindings[name]
            match = re.fullmatch(r"text/blocks/(\d+)/moe/experts", name)
            if match:
                mixer, ffn, kind = layers[int(match.group(1))]
                if kind != "moe":
                    raise AssertionError(f"{name}: block {match.group(1)} has no MoE")
                _verify_bank(artifact, name, binding, ck, ffn, params)
                counts["mxfp4_banks"] += 1
                continue
            if name == "mtp/moe/experts":
                _verify_bank(artifact, name, binding, ck, 0, params, draft=payloads)
                counts["mtp_mxfp4_records"] = params["moe"]["num_experts"]
                continue
            source = _source(name, layers)
            # Every MTP matrix (rank 2: the projections, all but the BF16 two) and expert is stored in a drafting form.
            if name.startswith("mtp/") and name not in _MTP_BF16 and (
                    name.startswith("mtp/moe/experts/") or len(ck.info(source)["shape"]) == 2):
                _verify_drafting_form(artifact, name, binding, ck, source, payloads, draft_errors,
                                      _declared_forms(directory))
                counts["mtp_drafting"] = counts.get("mtp_drafting", 0) + 1
                continue
            info = ck.info(source)
            _check_geometry(artifact, name, binding, info)
            stored = _bound(artifact, binding)
            if stored != _bytes(ck.get(source)):
                raise AssertionError(f"{name}: the artifact's words differ from {source}")
            if name.startswith("mtp/"):
                payloads.record(name, _FORMAT[info["dtype"]], info["shape"], stored)
            del stored
            counts["direct"] += 1
        counts.update(_verify_uses(artifact, ck, layers))
        held = set(directory.components)
    unconverted = {}
    unused = sorted(n for n in ck.header if n not in ck.used)
    for component, prefixes in _LATER_COMPONENTS.items():
        if component not in held:
            later = [n for n in unused if n.startswith(prefixes)]
            if later:
                unconverted[component] = len(later)
                unused = [n for n in unused if not n.startswith(prefixes)]
    if unused:
        raise AssertionError(f"checkpoint tensors not in the artifact: {unused[:8]} ({len(unused)})")
    if draft_errors:
        counts["mtp_draft_error"] = draft_errors
    if "mtp" in held:
        counts["mtp_trial"] = {
            "forms": _declared_forms(directory),
            "encoding": directory.provenance.get("mtp_encoding"),
            "source_sha256": hashlib.sha256(json.dumps(ck.mtp_sources, sort_keys=True).encode()).hexdigest(),
            "payload_sha256": {form: digest.hexdigest() for form, digest in sorted(payloads.digests.items())},
        }
    return {**counts, "unconverted": unconverted, "seconds": round(time.time() - began, 1)}


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n", 1)[0])
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--artifact", type=Path, required=True)
    parser.add_argument("--drafter", type=Path, help="the DFlash2 drafter's own checkpoint")
    parser.add_argument("--report", type=Path)
    args = parser.parse_args(argv)
    result = verify(args.model, args.artifact, args.drafter)
    print(json.dumps(result, indent=1))
    if args.report:
        args.report.write_text(json.dumps(result, indent=1) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
