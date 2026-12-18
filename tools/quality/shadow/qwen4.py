"""Qwen3.8-Flash-Next (qwen4_exp_text) and Qwen4-35B-A3B (qwen4_moe_text) in exact arithmetic on the publisher's code.

The authority (docs/maintainer/lossless-route.md §2a) for Flash-Next is modeling_qwen4_exp.py at transformers main
3bb8b727 (installed as 5.21.0.dev0); for the 35B it is modeling_qwen4_moe.py at main e5f7ee3 (PR #51678, installed
as 5.26.0.dev0), the file transformers generates from modular_qwen4_moe.py, which inherits every text module from
qwen4_exp as it stood at that commit (one difference from 3bb8b727 that reaches the shadow: the gated delta rule
receives the key heads unrepeated, overrides.fla_gated_delta_rule). Each model's modules run unchanged on Shadow
tensors, layer by layer, with three
substitutions that change no arithmetic: the routed experts read each hit expert's weights from the artifact
when its turn comes (the same operations as the eager experts loop; holding all 512 experts in binary64
would take tens of gigabytes per layer), the n-gram table's rows come from the artifact's .ngram volume (the
rows the hashed ids name), and the masks are built directly (causal for QSA attention, none for the
recurrent mixers). The fused kernels are evaluated as single operations as for Qwen3.5 (overrides.py):
attention over QSA's selected keys, the GatedDeltaNet causal convolution and the gated delta rule (this code
calls them as module functions, so the module's names are rebound). PLE's dilated convolution is F.conv1d
followed by F.silu, two operations, as the code writes it.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
from pathlib import Path
import time
import types

import numpy as np
import torch
import torch.nn.functional as F

from . import exact
from .overrides import exact_attention, exact_causal_conv, fla_gated_delta_rule, set_parameter
from .tensor import F64, Shadow, shadow, value
from .weights import Weights, qwen4_layer

@dataclass(frozen=True)
class Authority:
    """A Qwen4 model's pinned publisher code: transformers at `commit` (installed as `version`), the `package`
    under transformers.models whose generated modeling file is the authority, and its class-name `prefix`."""
    model: str
    version: str
    commit: str
    package: str
    prefix: str


AUTHORITY = "5.21.0.dev0"  # Flash-Next: transformers main 3bb8b727
# Each stored text model type's authority (candidates QV-01). The 35B's is its own generated modeling_qwen4_moe.py:
# modular_qwen4_moe.py inherits every text module from qwen4_exp, but the generated file holds copies, generated from
# qwen4_exp as it stood at e5f7ee3, not at Flash-Next's 3bb8b727.
AUTHORITIES = {
    "qwen4_exp_text": Authority("Qwen3.8-Flash-Next", AUTHORITY, "main 3bb8b727", "qwen4_exp", "Qwen4ExpText"),
    "qwen4_moe_text": Authority("Qwen4-35B-A3B", "5.26.0.dev0", "main e5f7ee3 (PR #51678)", "qwen4_moe",
                                "Qwen4MoeText"),
}
REBOUND = ("causal_conv1d_fn", "torch_chunk_gated_delta_rule")  # module functions the shadow evaluates exactly
ORIGINALS: dict = {}  # each modeling module's REBOUND functions as transformers defines them, by module name


def authority(model_type: str) -> Authority:
    """The authority of a stored model type (Flash-Next's stored type carries a suffix: the qwen4_exp prefix)."""
    if model_type.startswith("qwen4_exp"):
        return AUTHORITIES["qwen4_exp_text"]
    if model_type in AUTHORITIES:
        return AUTHORITIES[model_type]
    raise SystemExit(f"no Qwen4 shadow for {model_type!r}")


def _transformers(model_type: str = "qwen4_exp_text"):
    """(the text configuration class, the modeling module, the authority) with the module's REBOUND functions
    replaced by their exact evaluations."""
    import importlib
    import transformers
    a = authority(model_type)
    if transformers.__version__ != a.version:
        raise SystemExit(f"{a.model}'s authority is transformers {a.commit} ({a.version}); this "
                         f"interpreter has {transformers.__version__}")
    from transformers import AttentionInterface
    configuration = importlib.import_module(f"transformers.models.{a.package}.configuration_{a.package}")
    modeling = importlib.import_module(f"transformers.models.{a.package}.modeling_{a.package}")
    AttentionInterface.register("iqs_exact", exact_attention)
    originals = ORIGINALS.setdefault(modeling.__name__, {})
    for name in REBOUND:
        originals.setdefault(name, getattr(modeling, name))
    modeling.causal_conv1d_fn = exact_causal_conv
    modeling.torch_chunk_gated_delta_rule = fla_gated_delta_rule
    return getattr(configuration, a.prefix + "Config"), modeling, a


def source_digest(model_type: str = "qwen4_exp_text") -> str:
    import importlib
    a = authority(model_type)
    modeling = importlib.import_module(f"transformers.models.{a.package}.modeling_{a.package}")
    return hashlib.sha256(Path(modeling.__file__).read_bytes()).hexdigest()


class VolumeEmbedding(torch.nn.Module):
    """The n-gram table's rows, read from the .ngram volume: BF16 rows are their exact values; an FP8 E4M3FN row
    (Qwen4-35B-A3B's table) is its BF16 weights, bf16(e4m3(code) x scale) with the layer's per-tensor BF16 scale,
    as the route's ple_embed decodes it (include/infernix/ops/ple.h)."""

    def __init__(self, stream, table: dict, dim: int, scale: float | None = None):
        """`stream`: the volume opened once for the whole audit and shared by every layer, so a sidecar refreshed
        (replaced under its name) while the audit runs is not read from halfway through (RX-895)."""
        super().__init__()
        path = stream.name
        if table["format"] not in ("bf16", "fp8_e4m3fn"):
            raise NotImplementedError(f"shadow n-gram rows: a {table['format']} volume")
        if (table["format"] == "fp8_e4m3fn") != (scale is not None):
            raise ValueError("an FP8 n-gram volume needs its layer's ngram_scale, and only it takes one")
        itemsize = 1 if table["format"] == "fp8_e4m3fn" else 2
        if (table["row_bytes"] < dim * itemsize or table["rows_per_block"] < 1 or table["header_bytes"] < 0
                or table["block_bytes"] < table["rows_per_block"] * table["row_bytes"]):
            raise ValueError(f"{path}: n-gram geometry {table} cannot hold rows of {dim} {table['format']} values")
        self.path, self.stream, self.table, self.dim, self.scale = path, stream, table, dim, scale
        self.weight = torch.empty(0)  # the module reads weight.device

    def forward(self, ids: torch.Tensor) -> Shadow:
        t = self.table
        flat = ids.reshape(-1)
        rows, inverse = torch.unique(flat, return_inverse=True)
        fp8 = t["format"] == "fp8_e4m3fn"
        values = np.empty((len(rows), self.dim), dtype=np.uint8 if fp8 else np.uint16)
        stream = self.stream
        for n, r in enumerate(rows.tolist()):
            stream.seek(t["header_bytes"] + (r // t["rows_per_block"]) * t["block_bytes"]
                        + (r % t["rows_per_block"]) * t["row_bytes"])
            raw = stream.read(self.dim * values.itemsize)
            if len(raw) != self.dim * values.itemsize:
                raise ValueError(f"{self.path}: row {r} holds {len(raw)} of its {self.dim * values.itemsize} bytes")
            values[n] = np.frombuffer(raw, dtype=values.dtype.newbyteorder("<"))
        if fp8:
            codes = torch.from_numpy(values).view(torch.float8_e4m3fn).to(F64)
            words = exact.round_to(codes * self.scale, torch.bfloat16)  # the product is exact in binary64
        else:
            words = torch.from_numpy(values.astype(np.int32) << 16).view(torch.float32).to(F64)
        return Shadow(words[inverse].reshape(*ids.shape, self.dim), torch.bfloat16)


def _experts_forward(w: Weights, bank: str):
    """Qwen4ExpTextExperts.forward (eager) with each hit expert's weights read from the artifact."""

    def forward(self, hidden_states, top_k_index, top_k_weights):
        final_hidden_states = torch.zeros_like(hidden_states)
        with torch.no_grad():
            expert_mask = torch.nn.functional.one_hot(top_k_index, num_classes=self.num_experts + 1)
            expert_mask = expert_mask.permute(2, 1, 0)
            expert_hit = torch.greater(expert_mask.sum(dim=(-1, -2)), 0).nonzero()
        for expert_idx in expert_hit:
            expert_idx = expert_idx[0]
            if expert_idx == self.num_experts:
                continue
            gate_w, up_w, down_w = w.expert_bank(bank, int(expert_idx))
            gate_up_proj = Shadow(torch.cat([gate_w, up_w]), torch.bfloat16)
            down_proj = Shadow(down_w, torch.bfloat16)
            top_k_pos, token_idx = torch.where(expert_mask[expert_idx])
            current_state = hidden_states[token_idx]
            gate, up = torch.nn.functional.linear(current_state, gate_up_proj).chunk(2, dim=-1)
            current_hidden_states = self.act_fn(gate) * up
            current_hidden_states = torch.nn.functional.linear(current_hidden_states, down_proj)
            current_hidden_states = current_hidden_states * top_k_weights[token_idx, top_k_pos, None]
            final_hidden_states.index_add_(0, token_idx, current_hidden_states.to(final_hidden_states.dtype))
        return final_hidden_states

    return forward


def run(weights: Weights | str, sequences: list[list[int]], positions: list[list[int]], log=print,
        ngram_volume: str | None = None) -> list[torch.Tensor]:
    """FP32 logits rows ([len(positions[i]), vocab] binary64 tensors) of each sequence at its positions. The n-gram
    volume is opened once here: every layer reads the one file this audit started with."""
    if not ngram_volume:
        return _run(weights, sequences, positions, log, None)
    with open(ngram_volume, "rb") as stream:
        return _run(weights, sequences, positions, log, stream)


def _run(weights: Weights | str, sequences: list[list[int]], positions: list[list[int]], log, ngram_volume):
    w = Weights(weights) if isinstance(weights, str) else weights
    c = dict(w.config)
    model_type = c.get("model_type", "qwen4_exp_text")
    config_class, model, a = _transformers(model_type)
    table = c.pop("ngram_table", None)
    if c.get("ple_layer_ids") and ngram_volume is None:
        raise SystemExit(f"{a.model}'s PLE needs the artifact's n-gram volume (--ngram-volume)")
    c["rope_parameters"] = {"rope_type": "default", **c["rope_parameters"]}
    config = config_class(**{k: v for k, v in c.items() if k not in ("architectures", "model_type")})
    config._attn_implementation = "iqs_exact"
    config._experts_implementation = "eager"
    h, vocab, hc = c["hidden_size"], c["vocab_size"], c["hc_count"]
    tokens = torch.tensor(sequences)
    batch, length = tokens.shape

    distinct = sorted(set(tokens.reshape(-1).tolist()))
    rows = w.rows("text/token_embedding", distinct)
    index = {t: i for i, t in enumerate(distinct)}
    hidden = shadow(rows[torch.tensor([[index[t] for t in row] for row in sequences])], torch.bfloat16)
    del rows
    rotary = getattr(model, a.prefix + "RotaryEmbedding")(config)
    dim = int(c["head_dim"] * c["rope_parameters"].get("partial_rotary_factor", 1.0))
    steps = shadow(torch.arange(0, dim, 2, dtype=torch.int64).to(F64), torch.float32)
    rotary._buffers["inv_freq"] = 1.0 / (c["rope_parameters"]["rope_theta"] ** (steps / dim))
    position_ids = torch.arange(length)[None].expand(batch, length)
    cos, sin = rotary(hidden, position_ids)
    hidden = hidden.repeat(1, 1, hc)
    visible = ~torch.triu(torch.ones(length, length, dtype=torch.bool), diagonal=1)
    mask = visible[None, None].expand(batch, 1, length, length)

    for i in range(c["num_hidden_layers"]):
        started = time.time()
        with torch.device("meta"):
            layer = getattr(model, a.prefix + "DecoderLayer")(config, i)
        for name, (values, dtype) in qwen4_layer(w, i).items():
            set_parameter(layer, name, Shadow(values, dtype))
        experts = layer.mlp.experts
        experts.forward = types.MethodType(_experts_forward(w, f"text/layers/{i}/moe/experts"), experts)
        if layer.ple is not None:
            emb = layer.ple.ple_embedding
            emb._buffers["layer_multipliers"] = model._build_layer_multipliers(
                emb.unigram_vocab_size, emb.ngram_size, emb.ple_layer_index, emb.seed)
            emb._buffers["ngram_heads_vocab_sizes"] = torch.tensor(emb.head_vocab_sizes, dtype=torch.long)
            emb._buffers["ngram_heads_offsets"] = torch.tensor(emb.head_offsets, dtype=torch.long)
            scale = (float(w.logical(f"text/layers/{i}/ple/ngram_scale", (1,))[0])
                     if table["format"] == "fp8_e4m3fn" else None)
            emb.ngram_embedding = VolumeEmbedding(ngram_volume, table, c["ple_embed_dim"] // emb.ngram_heads, scale)
        left = [n for n, p in layer.named_parameters()
                if not isinstance(p, Shadow) and not n.startswith("mlp.experts.")]
        if left:
            raise RuntimeError(f"layer {i}: no artifact value for {left}")
        with torch.no_grad():
            hidden = layer(hidden, position_embeddings=(cos, sin), attention_mask=mask, conv_mask=None,
                           ple_input_ids=tokens)
        w.release()
        log(f"layer {i + 1}/{c['num_hidden_layers']} ({c['layer_types'][i]}) {time.time() - started:.0f} s")
        del layer

    with torch.device("meta"):
        mixer = getattr(model, a.prefix + "GatedResidual")(config, use_combine=False)
    width, rank = hc * h, c["hc_lowrank"]
    for hf, logical, shape in (("hc_norm.weight", "norm", (width,)), ("input_mix_weight_down.weight", "down", (rank, width)),
                               ("input_mix_weight_up.weight", "up", (width, rank))):
        set_parameter(mixer, hf, Shadow(w.logical("text/final_mixer/" + logical, shape),
                                        w.nominal("text/final_mixer/" + logical)))
    with torch.no_grad():
        final = value(mixer(hidden))
    outputs = [torch.empty(len(rows), vocab, dtype=F64) for rows in positions]
    block = 16384
    for first in range(0, vocab, block):
        head = w.rows("text/output_head", slice(first, min(vocab, first + block)))
        for b, rows in enumerate(positions):
            outputs[b][:, first:first + head.shape[0]] = exact.matmul(final[b, rows], head.t(), torch.float32)
    return outputs
