"""Mistral 5 (mistralai/NemoChonk-Nano-95B-A7B-Preview) architecture adapter: the checkpoint's ``params.json`` and
its block structure (docs/maintainer/mistral5_nano-design.md §3, §6.2).

The consolidated Mistral format names tensors by **pattern position** (``layers.P``, P < len(hybrid_layer_pattern)).
A block is a mixer (``M`` Gated DeltaProduct, ``*`` sparse MQA) and the FFN characters up to the next mixer: ``E``
a shortcut MoE, whose tensors sit at the mixer's own position; ``-`` a dense ReLU² FFN, whose tensors sit at its own
position; or nothing. The text config carries ``params.json`` verbatim, the one authority the C++ family reads
(design §5.1); this module refuses values whose semantics differ from the implemented mathematics.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
import json
from pathlib import Path
import struct
from typing import Mapping

import torch

from tools.artifact.codecs.mxfp4_expert import (
    GROUP,
    decode_mxfp4,
    encode_mxfp4_expert_records,
    require_row_spread,
    validate_mxfp4_words,
)
from tools.artifact.layouts import mxfp4_expert_geometry

from .methods import AuxiliaryValue, PrepareRequest, PreparedMethod, cast_direct, grouped_absmax, grouped_mse, nvfp4_mse
from .model import Model, Parameter
from .sources.logical import LogicalSource
from .sources.safetensors import SafetensorsSource, tensor_source

ARCHITECTURE = "MistralLarge5ForCausalLM"
MTP_ARCHITECTURE = "MistralLarge5MTP"
COMPONENTS = ("text", "mtp", "vision", "dflash2")
PARAMS = "params.json"
TOKENIZER = "tekken.json"
MIXERS = {"M": "gdp", "*": "sparse_mqa"}
FFNS = {"E": "moe", "-": "dense"}


@dataclass(frozen=True, slots=True)
class Block:
    index: int            # 0 .. blocks - 1
    position: int         # the mixer's pattern position (its tensors: layers.{position})
    mixer: str            # "gdp" or "sparse_mqa"
    ffn: str | None       # "moe", "dense" or None
    ffn_position: int | None  # where the FFN's tensors sit: the mixer's position for "moe", its own for "dense"


def read_params(root: str | Path) -> dict:
    path = Path(root) / PARAMS
    with path.open(encoding="utf-8") as stream:
        return json.load(stream)


def is_mistral5(root: str | Path) -> bool:
    """A consolidated Mistral checkpoint of this mathematics: params.json with a hybrid pattern, GDP and DSA."""
    path = Path(root) / PARAMS
    if not path.is_file():
        return False
    params = read_params(root)
    return isinstance(params, dict) and {"hybrid_layer_pattern", "gdp", "dsa", "moe"} <= params.keys()


def blocks(pattern: str) -> list[Block]:
    """The blocks of ``hybrid_layer_pattern`` in order."""
    if not pattern or pattern[0] not in MIXERS or set(pattern) - set(MIXERS) - set(FFNS):
        raise ValueError(f"hybrid_layer_pattern {pattern!r}: expected mixers M/* each followed by at most one E or -")
    result = []
    position = 0
    while position < len(pattern):
        mixer = pattern[position]
        if mixer not in MIXERS:
            raise ValueError(f"hybrid_layer_pattern: position {position} ({mixer!r}) is an FFN without a mixer")
        follow = pattern[position + 1] if position + 1 < len(pattern) else ""
        if follow in FFNS:
            if position + 2 < len(pattern) and pattern[position + 2] in FFNS:
                raise ValueError(f"hybrid_layer_pattern: two FFNs after the mixer at position {position}")
            ffn = FFNS[follow]
            ffn_position = position if ffn == "moe" else position + 1
            result.append(Block(len(result), position, MIXERS[mixer], ffn, ffn_position))
            position += 2
        else:
            result.append(Block(len(result), position, MIXERS[mixer], None, None))
            position += 1
    return result


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(f"Mistral 5 params.json: {message}")


def _equal(params: Mapping, path: str, expected) -> None:
    value = params
    for key in path.split("."):
        _require(isinstance(value, Mapping) and key in value, f"{path} is missing")
        value = value[key]
    _require(value == expected, f"{path} is {value!r}; the implemented mathematics needs {expected!r}")


def validate_params(params: Mapping) -> list[Block]:
    """Refuse a checkpoint whose declared mathematics differs from the implementation (design §3.1); return its
    blocks. Sizes are read, not fixed, where the kernels take them as parameters; every other choice is checked."""
    for path, expected in (
        ("ffn_type", "squared_relu"),
        ("squared_relu_tanh_clamp_scale", 16.0),
        ("nope", "nope"),
        ("tied_embeddings", False),
        ("unemb_logits_in_fp32", True),
        ("layer_naming_convention", "megatron"),
        ("ragged_attention", None),
        ("softmax_tanh_gating", None),
        ("llama_4_scaling", None),
        ("q_lora_rank", None),
        ("kv_lora_rank", None),
        ("ssmax_scaling", False),
        ("lerope", False),
        ("yarn", None),
        ("kv_sharing", None),
        ("dsa.rope_head_dim", 0),
        ("dsa.match_nope", True),
        ("dsa.ssmax_scaling", False),
        ("dsa.fp8_indexer", True),
        ("dsa.fp8_kv_cache", True),
        ("moe.route_every_n", 1),
        ("moe.first_k_dense_replace", 0),
        ("moe.num_expert_groups", 1),
        ("moe.num_expert_groups_per_tok", 1),
        ("moe.num_shared_experts", 1),
        ("moe.expert_latent_rms_norm", True),
        ("moe.shortcut_moe_pos1", True),
        ("moe.experts_fake_quant", "mxfp4"),
        ("moe.renorm_strategy", "NORMALIZED_SIGMOID"),
        ("moe.use_load_balancing_bias", True),
        ("moe.router_bias_space", "score"),
        ("gdp.output_gate", "mamba2"),
        ("gdp.decay.activation", "softplus"),
        ("gdp.decay.lower_bound", None),
        ("residual.residual_discount", None),
        ("residual.wide_residual.wide_embedding", False),
        ("quantization.qformat_weight", "fp8_e4m3"),
        ("quantization.qscheme_weight", "BLOCK"),
        ("quantization.qformat_act", "fp8_e4m3"),
        ("quantization.qscheme_act", "BLOCK"),
        ("quantization.qdynamic_act", True),
        ("quantization.use_ue8m0_for_qscales", True),
        ("quantization.block_size_out", 1),
        ("quantization.block_size_in", 32),
        ("converted.PackMxfp4RoutedExperts", True),
        ("mtp.n_layers", 1),
        ("mtp.is_moe", True),
        ("mtp.shortcut_moe", True),
        ("mtp.nope", "nope"),
        ("mtp.target_activation_layers", "-1"),
        ("mtp.norm_strategy", "megatron"),
        ("mtp.dspark", None),
        ("mtp.ragged_attention", None),
        ("mtp.dsa.rope_head_dim", 0),
        ("mtp.dsa.match_nope", True),
        ("mtp.dsa.ssmax_scaling", False),
        ("mtp.dsa.sharing", None),
        ("mtp.dsa.fp8_indexer", True),
    ):
        _equal(params, path, expected)
    pattern = params.get("hybrid_layer_pattern")
    _require(isinstance(pattern, str), "hybrid_layer_pattern must be a string")
    _require(params.get("n_layers") == len(pattern), "n_layers must equal the pattern's length")
    result = blocks(pattern)
    sharing = params["dsa"].get("sharing")
    _require(isinstance(sharing, str) and len(sharing.split(",")) == len(pattern),
             "dsa.sharing must name every pattern position")
    for position, (mark, share) in enumerate(zip(pattern, sharing.split(","))):
        _require(share == ("full" if mark == "*" else "off"),
                 f"dsa.sharing at position {position} is {share!r}; full exactly at the sparse-MQA mixers")
    _require(params.get("n_kv_heads") == 1, "sparse MQA has one KV head")
    _require(params["moe"].get("expert_parallel") == 1 and params["moe"].get("expert_model_parallel") == 1,
             "expert parallelism is a training setting the checkpoint must not carry")
    gdp = params["gdp"]
    _require(gdp.get("n_qk_heads") == gdp.get("n_v_heads"), "GDP query/key and value head counts differ")
    _require(gdp.get("num_householder", 0) >= 1, "gdp.num_householder must be positive")
    _require(params["residual"]["wide_residual"].get("num_residuals", 0) >= 1, "wide_residual.num_residuals")
    _require(params.get("vocab_size", 0) > 0 and params.get("dim", 0) % 32 == 0, "vocab_size and dim")
    return result


def text_config(params: Mapping) -> dict:
    """The text component's config: params.json verbatim, read by the C++ family (design §5.1)."""
    validate_params(params)
    return {"architectures": [ARCHITECTURE], "model_type": "mistral_large5", "params": dict(params)}


# ---------------------------------------------------------------------------- logical parameters


@dataclass(frozen=True, slots=True)
class Entry:
    """One logical parameter: its checkpoint tensor, its shape, the dtype stored, its inputs (a projection's), the
    F32 power-of-two scale tensor of a checkpoint-scaled matrix (``qscale_weight``, one a 32 of a row), and the
    tensor's own shape where the parameter views the same bytes otherwise (the patch convolution as a matrix)."""

    name: str
    tensor: str
    shape: tuple[int, ...]
    dtype: str = "BF16"
    inputs: tuple[str, ...] = ()
    qscale: str | None = None
    stored: tuple[int, ...] | None = None


class _Entries:
    """Collects entries and packing groups. A group is best effort: members the recipe gives different formats are
    stored apart (recipe.py)."""

    def __init__(self):
        self.entries: list[Entry] = []
        self.groups: list[tuple[str, ...]] = []

    def add(self, name, tensor, shape, *, dtype="BF16", inputs=(), scaled=False, stored=None) -> str:
        self.entries.append(Entry(name, tensor, tuple(shape), dtype, tuple(inputs),
                                  tensor.replace(".weight", ".qscale_weight") if scaled else None,
                                  None if stored is None else tuple(stored)))
        return name

    def sparse_mqa(self, a: str, sa: str, x: str, params: Mapping, dsa: Mapping) -> None:
        """A sparse-MQA mixer ``a`` (``attention/`` with ``indexer/``) stored under ``sa``, reading input ``x``."""
        add, h, heads, head_dim = self.add, params["dim"], params["n_heads"], params["head_dim"]
        self.groups.append((add(a + "query", sa + "wq.weight", (heads * head_dim, h), inputs=(x,), scaled=True),
                            add(a + "key", sa + "wk.weight", (head_dim, h), inputs=(x,), scaled=True),
                            add(a + "value", sa + "wv.weight", (head_dim, h), inputs=(x,), scaled=True)))
        add(a + "output", sa + "wo.weight", (h, heads * head_dim), inputs=(a + "attended",), scaled=True)
        i, si = a + "indexer/", sa + "indexer."
        add(i + "query_norm", si + "q_input_norm.weight", (h,))
        add(i + "query_norm_bias", si + "q_input_norm.bias", (h,))
        add(i + "query", si + "wq_b.weight", (dsa["n_heads"] * dsa["head_dim"], h), inputs=(i + "query_input",),
            scaled=True)
        self.groups.append((add(i + "key", si + "wk.weight", (dsa["head_dim"], h), inputs=(x,)),
                            add(i + "weights", si + "weights_proj.weight", (dsa["n_heads"], h), inputs=(x,))))
        add(i + "key_norm", si + "k_norm.weight", (dsa["head_dim"],))
        add(i + "key_norm_bias", si + "k_norm.bias", (dsa["head_dim"],))

    def moe(self, p: str, f: str, params: Mapping, *, streams: int | None) -> None:
        """A shortcut MoE ``p + "moe/"`` stored under ``f`` (its routed experts excepted); ``streams`` gives the trunk's
        shortcut reader logits (the MTP layer has none)."""
        add, h, moe = self.add, params["dim"], params["moe"]
        m, xs, latent = p + "moe/", p + "moe/input", moe["expert_latent_dim"]
        add(m + "pre_norm", f + "shortcut_moe_pre_norm.weight", (h,))
        if streams is not None:
            add(m + "reader", f + "shortcut_moe_reader.read_logit", (streams,))
        self.groups.append((add(m + "router", f + "gate.weight", (moe["num_experts"], h), inputs=(xs,)),
                            add(m + "latent_down", f + "routed_expert_down_proj.weight", (latent, h), inputs=(xs,))))
        add(m + "router_bias", f + "router_biases", (moe["num_experts"],), dtype="F32")
        add(m + "latent_norm", f + "routed_expert_norm.weight", (latent,))
        add(m + "latent_up", f + "routed_expert_up_proj.weight", (h, latent), inputs=(m + "combined",))
        sh = m + "shared/"
        add(sh + "up", f + "shared_experts.w1.weight", (moe["expert_hidden_dim"], h), inputs=(p + "ffn_input",),
            scaled=True)
        add(sh + "down", f + "shared_experts.w2.weight", (h, moe["expert_hidden_dim"]), inputs=(sh + "activated",),
            scaled=True)


def text_entries(params: Mapping) -> tuple[list[Entry], list[tuple[str, ...]]]:
    """The text component's logical parameters and packing groups (design §3.1, §5.2, §9.3-§9.7): per block b,
    ``text/blocks/{b}/`` then the mixer (``gdp/`` or ``attention/`` with ``indexer/``) and the FFN (``moe/`` with
    ``shared/``, or ``ffn/``); each half's residual connection logits (``*_connection/read|retention|write``).
    The routed experts are not entries: build_model adds their bank."""

    h, vocab = params["dim"], params["vocab_size"]
    gdp = params["gdp"]
    streams = params["residual"]["wide_residual"]["num_residuals"]
    collected = _Entries()
    add, groups = collected.add, collected.groups

    def connection(prefix, source, write: bool):
        add(prefix + "read", source + "reader.read_logit", (streams,))
        if write:
            add(prefix + "retention", source + "writer.discount.retention_logit", (streams,))
            add(prefix + "write", source + "writer.write_logit", (streams,))

    add("text/token_embedding", "tok_embeddings.weight", (vocab, h))
    add("text/output_head", "output.weight", (vocab, h), inputs=("text/final_hidden",))
    add("text/final_norm", "norm.weight", (h,))
    add("text/readout", "wide_residual_readout.read_logit", (streams,))
    for block in validate_params(params):
        p, s = f"text/blocks/{block.index}/", f"layers.{block.position}."
        add(p + "attention_norm", s + "attention_norm.weight", (h,))
        connection(p + "attention_connection/", s + "attention_connection.", True)
        x = p + "mixer_input"
        if block.mixer == "gdp":
            g, sa = p + "gdp/", s + "attention."
            qk, v = gdp["n_qk_heads"] * gdp["qk_head_dim"], gdp["n_v_heads"] * gdp["v_head_dim"]
            steps, gate_rows = gdp["num_householder"], gdp["n_v_heads"] * gdp["v_head_dim"]
            parent = [add(g + "query", sa + "wq.weight", (qk, h), inputs=(x,)),
                      add(g + "key", sa + "wk.weight", (qk * steps, h), inputs=(x,)),
                      add(g + "value", sa + "wv.weight", (v * steps, h), inputs=(x,)),
                      add(g + "gate", sa + "wo_gate.weight", (gate_rows, h), inputs=(x,))]
            groups.append(tuple(parent))
            # The reference's w_decay_beta order: decay rows, then beta rows (gdp.py, both on the mixer input).
            groups.append((add(g + "decay", sa + "w_decay.weight", (gdp["n_v_heads"], h), inputs=(x,)),
                           add(g + "beta", sa + "w_beta.weight", (gdp["n_v_heads"] * steps, h), inputs=(x,))))
            add(g + "output", sa + "wo.weight", (h, gate_rows), inputs=(g + "gated",))
            for role, leaf, rows in (("query_conv", "q_conv1d", qk), ("key_conv", "k_conv1d", qk * steps),
                                     ("value_conv", "v_conv1d", v * steps)):
                add(g + role, f"{sa}{leaf}.weight", (rows, gdp["conv_kernel_size"]))
            add(g + "a_log", sa + "decay.A_log", (gdp["n_v_heads"],))
            add(g + "dt_bias", sa + "decay.dt_bias", (gdp["n_v_heads"],))
            add(g + "output_norm", sa + "o_norm.weight", (gate_rows,))
        else:
            collected.sparse_mqa(p + "attention/", s + "attention.", x, params, params["dsa"])
        if block.ffn is None:
            continue
        f = f"layers.{block.ffn_position}."
        add(p + "ffn_norm", f + "ffn_norm.weight", (h,))
        connection(p + "ffn_connection/", f + "ffn_connection.", True)
        if block.ffn == "dense":
            d, y = p + "ffn/", p + "ffn_input"
            add(d + "up", f + "ffn.ffn.w1.weight", (params["hidden_dim"], h), inputs=(y,), scaled=True)
            add(d + "down", f + "ffn.ffn.w2.weight", (h, params["hidden_dim"]), inputs=(d + "activated",), scaled=True)
            continue
        collected.moe(p, f, params, streams=streams)
    return collected.entries, collected.groups


VISION_MODEL_TYPE = "pixtral"


def validate_vision(params: Mapping) -> Mapping:
    """Refuse a vision tower other than the Pixtral tower the design implements (§3.1, §9.10); return its block."""
    for path, expected in (
        ("vision_encoder.mm_projector_id", "patch_merge"),
        ("vision_encoder.add_pre_mm_projector_layer_norm", True),
        ("vision_encoder.adapter_bias", False),
        ("vision_encoder.projector_gelu_tanh_approximate", True),
        ("vision_encoder.num_channels", 3),
        ("vision_encoder.spatial_merge_size", 2),
    ):
        _equal(params, path, expected)
    vision = params["vision_encoder"]
    _require(vision.get("hidden_size", 0) % vision.get("num_attention_heads", 1) == 0, "vision head width")
    return vision


def vision_entries(params: Mapping) -> tuple[list[Entry], list[tuple[str, ...]]]:
    """The Pixtral tower's logical parameters, stored bit for bit (design §6.1, §9.10): the patch embedding as the
    [hidden, channels x patch x patch] matrix of the 14 x 14 patches (the convolution's own bytes), ``pre_norm``, per
    layer ``vision/layers/{l}/`` attention (q|k|v grouped) and SwiGLU (``gate`` = w1, ``up`` = w3, ``down`` = w2), the
    pre-projector norm and 2 x 2 merger (``merger/``), and the GELU-tanh adapter into the text width."""

    vision = validate_vision(params)
    h, ffn, patch = vision["hidden_size"], vision["intermediate_size"], vision["patch_size"]
    merge, text = vision["spatial_merge_size"], params["dim"]
    collected = _Entries()
    add, groups, e = collected.add, collected.groups, "vision_encoder."
    channels = vision["num_channels"]
    add("vision/patch_embedding", e + "patch_conv.weight", (h, channels * patch * patch), inputs=("vision/patches",),
        stored=(h, channels, patch, patch))
    add("vision/pre_norm", e + "ln_pre.weight", (h,))
    for layer in range(vision["num_hidden_layers"]):
        p, s = f"vision/layers/{layer}/", f"{e}transformer.layers.{layer}."
        add(p + "attention_norm", s + "attention_norm.weight", (h,))
        x = p + "attention_input"
        groups.append(tuple(add(p + f"attention/{role}", f"{s}attention.{leaf}.weight", (h, h), inputs=(x,))
                            for role, leaf in (("query", "wq"), ("key", "wk"), ("value", "wv"))))
        add(p + "attention/output", s + "attention.wo.weight", (h, h), inputs=(p + "attended",))
        add(p + "ffn_norm", s + "ffn_norm.weight", (h,))
        y = p + "ffn_input"
        groups.append((add(p + "ffn/gate", s + "feed_forward.w1.weight", (ffn, h), inputs=(y,)),
                       add(p + "ffn/up", s + "feed_forward.w3.weight", (ffn, h), inputs=(y,))))
        add(p + "ffn/down", s + "feed_forward.w2.weight", (h, ffn), inputs=(p + "activated",))
    add("vision/merger/norm", "pre_mm_projector_norm.weight", (h,))
    add("vision/merger/projection", "patch_merger.merging_layer.weight", (h, h * merge * merge),
        inputs=("vision/merged",))
    add("vision/adapter/in", "vision_language_adapter.w_in.weight", (text, h), inputs=("vision/merger_output",))
    add("vision/adapter/out", "vision_language_adapter.w_out.weight", (text, text), inputs=("vision/adapter/activated",))
    return collected.entries, collected.groups


def mtp_entries(params: Mapping) -> tuple[list[Entry], list[tuple[str, ...]]]:
    """The MTP drafter's logical parameters (design §9.12): the stem ``mtp/stem`` [dim, 2 dim] reads the normed
    embedding then the normed hidden state (``embedding_norm``, ``hidden_norm``), one sparse-MQA layer with its own
    indexer and a shortcut MoE (as a trunk block, without residual connections), and ``final_norm``. Its routed
    experts are per-expert entries added by build_model; the head is the trunk's."""

    h = params["dim"]
    collected = _Entries()
    add, p, s = collected.add, "mtp/", "mtp_layers.0."
    add(p + "embedding_norm", "mtp_norm_e.weight", (h,))
    add(p + "hidden_norm", "mtp_norm_h.weight", (h,))
    add(p + "stem", "mtp_linear.weight", (h, 2 * h), inputs=(p + "stem_input",), scaled=True)
    add(p + "attention_norm", s + "attention_norm.weight", (h,))
    collected.sparse_mqa(p + "attention/", s + "attention.", p + "mixer_input", params, params["mtp"]["dsa"])
    add(p + "ffn_norm", s + "ffn_norm.weight", (h,))
    collected.moe(p, s, params, streams=None)
    add(p + "final_norm", "mtp_norm.weight", (h,))
    return collected.entries, collected.groups


# ---------------------------------------------------------------------------- routed expert banks

_EXPERT_CHUNK = 32  # experts encoded per step (~0.1 GB of MXFP4 words)


@dataclass(frozen=True, slots=True)
class Mxfp4ExpertBank:
    """One MoE's routed experts as the checkpoint stores them: per expert ``{prefix}{e}.w1.weight`` U8 [I, H/2] (the
    up projection from the latent, even element in the low nibble), ``w1.weight_scale`` U8 [I, H/32], ``w2.weight``
    U8 [H, I/2] and ``w2.weight_scale`` U8 [H, I/32]; only ``import_mxfp4_bank`` can read it."""

    shape: tuple[int, int, int]  # [experts, hidden (the latent), intermediate]
    label: str
    store: SafetensorsSource
    prefix: str  # "layers.5.experts." or "mtp_layers.0.experts."
    read_encoded: object = None
    weight_divisor: object = None
    input_divisor: object = None
    input_scale: object = None

    def values(self, begin: int = 0, end: int | None = None) -> torch.Tensor:
        raise ValueError(f"{self.label}: an MXFP4 expert bank is imported exactly, never as values")

    def words(self, expert: int, matrix: str) -> tuple[torch.Tensor, torch.Tensor]:
        """Expert ``expert``'s ``w1`` or ``w2`` packed codes and scale words."""
        _, h, i = self.shape
        rows, k = (i, h) if matrix == "w1" else (h, i)
        out = []
        for leaf, columns in (("weight", k // 2), ("weight_scale", k // 32)):
            name = f"{self.prefix}{expert}.{matrix}.{leaf}"
            info = self.store.describe(name)
            if info.dtype != "U8" or tuple(info.shape) != (rows, columns):
                raise ValueError(f"{name}: expected U8 [{rows}, {columns}], got {info.dtype} {list(info.shape)}")
            out.append(self.store.read_flat(name).view(torch.uint8).reshape(rows, columns))
        return out[0], out[1]


def import_mxfp4_bank(request: PrepareRequest) -> PreparedMethod:
    """Write one MoE's MXFP4 experts bit-exactly in ``mxfp4_expert_rg16_v1``, refusing scale words outside
    [3, 246] and a row spread the exact A16 route cannot hold (design §6.2, §9.8). Its report records each matrix's
    spread (``row_exponent_spread``: the widest row's binades between its live blocks' scales), expert by expert, as
    ``{"row_exponent_spread": {"up": [...], "down": [...]}}``."""

    if request.target.format != "mxfp4_e2m1_g32_e8m0" or request.target.layout != "mxfp4_expert_rg16_v1":
        raise ValueError("import_mxfp4_bank requires mxfp4_e2m1_g32_e8m0 in mxfp4_expert_rg16_v1")
    if request.parameters:
        raise ValueError("import_mxfp4_bank accepts no numerical parameters")
    if len(request.inputs) != 1 or not isinstance(request.inputs[0].source, Mxfp4ExpertBank):
        raise ValueError("import_mxfp4_bank requires exactly one MXFP4 expert bank")
    source = request.inputs[0].source
    if tuple(request.target.shape) != source.shape:
        raise ValueError("expert bank target shape differs from its source")
    e, h, i = source.shape
    geometry = mxfp4_expert_geometry("mxfp4_e2m1_g32_e8m0", source.shape)
    report = {}

    def produce(output):
        spreads = {"w1": [], "w2": []}
        for first in range(0, e, _EXPERT_CHUNK):
            count = min(_EXPERT_CHUNK, e - first)
            words = {"w1": [], "w2": []}
            for expert in range(first, first + count):
                for matrix in ("w1", "w2"):
                    codes, scales = source.words(expert, matrix)
                    label = f"{source.prefix}{expert}.{matrix}"
                    validate_mxfp4_words(codes, scales, label)
                    spreads[matrix].append(require_row_spread(codes, scales, label))
                    words[matrix].append((codes, scales))
            part = encode_mxfp4_expert_records(
                torch.stack([c for c, _ in words["w1"]]), torch.stack([s for _, s in words["w1"]]),
                torch.stack([c for c, _ in words["w2"]]), torch.stack([s for _, s in words["w2"]]),
                (count, h, i))
            output.write_bytes(first * geometry.record_stride, part)
        report["row_exponent_spread"] = {"up": spreads["w1"], "down": spreads["w2"]}

    return request.job(produce=produce, report=report)


# ---------------------------------------------------------------------------- the logical model


def tekken_domain(tekken: bytes, params: Mapping) -> tuple[int, int]:
    """(public token count, special token count) of tekken.json, which must give the model's vocabulary."""
    config = json.loads(tekken).get("config", {})
    vocab, specials = config.get("default_vocab_size"), config.get("default_num_special_tokens")
    if vocab != params["vocab_size"] or type(specials) is not int or not 0 < specials < vocab:
        raise ValueError(f"{TOKENIZER}: {vocab} tokens with {specials} specials; the model has {params['vocab_size']} rows")
    return vocab, specials


def expert_shape(params: Mapping) -> tuple[int, int, int]:
    moe = params["moe"]
    return moe["num_experts"], moe["expert_latent_dim"], moe["expert_hidden_dim"]


def build_model(base: SafetensorsSource, *, components: tuple[str, ...] = ("text",), packed_mtp=False,
                drafter: SafetensorsSource | None = None) -> Model:
    """The logical model of a consolidated Mistral 5 checkpoint (``params.json``, ``tekken.json``, shards): the text
    component and, as ``components`` asks, the MTP drafter (``mtp``), the Pixtral tower (``vision``, §6.1) and a
    DFlash2 drafter trained for it (``dflash2``, from its own checkpoint ``drafter``)."""

    if "text" not in components or not set(components) <= set(COMPONENTS) or len(set(components)) != len(components):
        raise ValueError(f"Mistral 5 converts the text component with any of {COMPONENTS[1:]}")
    if ("dflash2" in components) != (drafter is not None):
        raise ValueError("the dflash2 component takes its drafter checkpoint (--source dflash2=PATH), and only it")
    root = Path(base.root)
    params = read_params(root)
    config = text_config(params)
    tekken = (root / TOKENIZER).read_bytes()
    vocab, specials = tekken_domain(tekken, params)
    resource = f"resource/text/{TOKENIZER}"
    records = {"text": {"config": config, "resources": {TOKENIZER: resource}}}
    model = Model(records, resources={resource: tekken}, token_count=vocab, special_token_ids=tuple(range(specials)))
    entries, groups = text_entries(params)
    # A drafter's logits come from the trunk's head (as Qwen4's MTP reads it).
    readers = tuple(f"{c}/final_hidden" for c in ("mtp", "dflash2") if c in components)
    entries = [replace(e, inputs=e.inputs + readers) if e.name == "text/output_head" else e for e in entries]
    _add_entries(model, base, entries, "text")
    shape = expert_shape(params)
    for block in validate_params(params):
        if block.ffn != "moe":
            continue
        prefix = f"layers.{block.ffn_position}.experts."
        name = f"text/blocks/{block.index}/moe/experts"
        bank = Mxfp4ExpertBank(shape, f"{base.path}:{prefix}*", base, prefix)
        model.add(Parameter(name, shape, bank, None, (f"text/blocks/{block.index}/moe/latent_input",),
                            "mxfp4_e2m1_g32_e8m0", residency="text"))
    model.packing_groups = groups
    if "mtp" in components:
        _add_mtp(model, base, params, packed_mtp)
    if "vision" in components:
        model.components["vision"] = {"config": {"model_type": VISION_MODEL_TYPE,
                                                 "vision_encoder": dict(validate_vision(params))}, "target": "text"}
        entries, groups = vision_entries(params)
        _add_entries(model, base, entries, "vision")
        model.packing_groups.extend(groups)
    if drafter is not None:
        from .qwen3_5 import _Builder

        target = dflash2_target(params)
        record = dflash2_config(drafter.config, target)
        model.components["dflash2"] = {"config": record, "target": "text"}
        _Builder(model).draft(drafter, record, target, "dflash2")
    return model


def dflash2_target(params: Mapping) -> dict:
    """The fields of the trunk a DFlash2 drafter's config is checked against."""
    return {"hidden_size": params["dim"], "vocab_size": params["vocab_size"],
            "num_hidden_layers": len(validate_params(params))}


# What src/models/dflash2 and its Ops implement for Mistral 5 (TensorFold's NemoChonk-Nano DFlash2), refused here before
# anything is written. The last layer attends to the whole context its reference keeps, its newest 16,384 tokens.
DFLASH2_FULL_WINDOW, DFLASH2_TAPS = 16384, 5
DFLASH2_GEOMETRY = {"intermediate_size": 12288, "num_attention_heads": 24, "num_key_value_heads": 8, "head_dim": 128,
                    "num_hidden_layers": 5, "sliding_window": 4096, "max_position_embeddings": 1048576}
DFLASH2_BLOCK = {"conv_kernel_size": 4, "conv_group_size": 16, "selector_rank": 256, "selector_top_k": 32}


def dflash2_config(raw: Mapping, target: Mapping) -> dict:
    """The normalized config of a DFlash2 drafter of this trunk: ``qwen3_5.draft_config``'s fields, its block size, the
    layers it leaves unrotated (``no_rope_layers``) and the window of its full-attention ones. A target layer id names
    the block whose readout it reads: the next mixer's normalized input, or after the last block the final one."""
    from .qwen3_5 import draft_config

    config = draft_config(raw, target, "dflash2")
    block = raw.get("dflash_config") or {}
    if block.get("tap_mode") != "block_readout":
        raise ValueError(f"dflash2.tap_mode: expected 'block_readout', got {block.get('tap_mode')!r}")
    if block.get("block_size") != 16:
        raise ValueError(f"dflash2.block_size: expected 16, got {block.get('block_size')!r}")
    taps = config["dflash_config"]["target_layer_ids"]
    if taps != sorted(taps) or len(taps) != DFLASH2_TAPS:
        raise ValueError(f"dflash2.target_layer_ids: expected {DFLASH2_TAPS} ascending blocks, got {taps}")
    for scope, wanted in ((config, DFLASH2_GEOMETRY), (config["dflash_config"], DFLASH2_BLOCK)):
        for key, value in wanted.items():
            if scope.get(key) != value:
                raise ValueError(f"dflash2.{key}: expected {value}, got {scope.get(key)!r}")
    unrotated = raw.get("no_rope_layers", [])
    full = [i for i, kind in enumerate(config["layer_types"]) if kind == "full_attention"]
    if unrotated != [4] or full != [4]:
        raise ValueError(f"dflash2: expected layer 4 alone unrotated and full, got {unrotated} and {full}")
    if config["rms_norm_eps"] != struct.unpack("<f", struct.pack("<f", 1e-6))[0] or \
            config["rope_parameters"]["rope_theta"] != 10000.0:
        raise ValueError("dflash2: expected rms_norm_eps 1e-6 and rope_theta 10000")
    config.update(block_size=16, no_rope_layers=[4], full_attention_window=DFLASH2_FULL_WINDOW)
    return config


def _add_entries(model: Model, base: SafetensorsSource, entries: list[Entry], residency: str) -> None:
    """Each entry as a parameter read from its checkpoint tensor, whose dtype and shape (its own where the entry views
    it otherwise) must be the declared ones."""
    for entry in entries:
        info = base.describe(entry.tensor)
        stored = entry.stored or entry.shape
        if tuple(info.shape) != stored or info.dtype != entry.dtype:
            raise ValueError(f"{entry.tensor}: expected {entry.dtype} {list(stored)}, got {info.dtype} "
                             f"{list(info.shape)}")
        model.add(Parameter(entry.name, entry.shape, tensor_source(base, entry.tensor, entry.shape, source_shape=stored),
                            None, entry.inputs, "fp32" if entry.dtype == "F32" else "bf16", residency=residency))


def mxfp4_matrix_values(store: SafetensorsSource, prefix: str, shape: tuple[int, int]) -> LogicalSource:
    """The exact values (binary64) of one MXFP4 matrix, ``{prefix}weight`` U8 [N, K/2] with ``{prefix}weight_scale``
    U8 [N, K/32]: the MTP experts, which the drafter recipe re-quantizes from them. A read decodes only its rows."""

    n, k = shape
    for leaf, columns in (("weight", k // 2), ("weight_scale", k // GROUP)):
        info = store.describe(prefix + leaf)
        if info.dtype != "U8" or tuple(info.shape) != (n, columns):
            raise ValueError(f"{prefix}{leaf}: expected U8 [{n}, {columns}], got {info.dtype} {list(info.shape)}")

    def read(begin: int, end: int) -> torch.Tensor:
        if begin == end:
            return torch.empty(0, dtype=torch.float64)
        first, last = begin // k, -(-end // k)
        codes = store.read_flat(prefix + "weight", first * (k // 2), last * (k // 2)).reshape(last - first, k // 2)
        scales = store.read_flat(prefix + "weight_scale", first * (k // GROUP), last * (k // GROUP)).reshape(
            last - first, k // GROUP)
        validate_mxfp4_words(codes, scales, prefix)
        flat = decode_mxfp4(codes, scales).reshape(-1)
        start = begin - first * k
        return flat[start:start + end - begin]

    return LogicalSource((n, k), f"{store.path}:{prefix}*", read)


def _add_mtp(model: Model, base: SafetensorsSource, params: Mapping, packed: bool) -> None:
    """The MTP drafter (design §6.1, §9.12): its dense parameters as stored, and its routed experts per expert as the
    row ranges of two parents (every up, then every down), read through their exact values."""

    model.components["mtp"] = {"config": {"architectures": [MTP_ARCHITECTURE]}, "target": "text"}
    entries, groups = mtp_entries(params)
    _add_entries(model, base, entries, "mtp")
    e, h, i = expert_shape(params)
    if packed:
        prefix = "mtp_layers.0.experts."
        bank = Mxfp4ExpertBank((e, h, i), f"{base.path}:{prefix}*", base, prefix)
        model.add(Parameter("mtp/moe/experts", bank.shape, bank, None, ("mtp/moe/latent_input",),
                            MTP_MXFP4, residency="mtp"))
        model.packing_groups.extend(groups)
        return
    ups, downs = [], []
    for expert in range(e):
        ep, leaf = f"mtp/moe/experts/{expert}/", f"mtp_layers.0.experts.{expert}."
        for role, matrix, shape, source_input in (("up", "w1", (i, h), "mtp/moe/latent_input"),
                                                  ("down", "w2", (h, i), f"mtp/moe/experts/{expert}/activated")):
            model.add(Parameter(ep + role, shape, mxfp4_matrix_values(base, f"{leaf}{matrix}.", shape), None,
                                (source_input,), "bf16", residency="mtp"))
            (ups if role == "up" else downs).append(ep + role)
    model.packing_groups.extend(groups + [tuple(ups), tuple(downs)])


# ---------------------------------------------------------------------------- recipe helpers

# The D4(b) set: unscaled dense matrices the default weight set takes to Q8 at load (design §6.1).
_Q8_AT_LOAD = ("/gdp/query", "/gdp/key", "/gdp/value", "/gdp/gate", "/gdp/output", "/moe/latent_down",
               "/moe/latent_up")


def scale_plane(store: SafetensorsSource, name: str, shape: tuple[int, int]) -> AuxiliaryValue:
    """A checkpoint-scaled matrix's ``qscale_weight`` (F32 powers of two, one a 32 of a row) as its exact BF16
    ``weight_scale`` plane, refusing a scale that is not a positive power of two whose UE8M0 word lies in [3, 246]."""
    info = store.describe(name)
    if info.dtype != "F32" or tuple(info.shape) != shape:
        raise ValueError(f"{name}: expected F32 {list(shape)}, got {info.dtype} {list(info.shape)}")
    bits = store.read_flat(name).contiguous().view(torch.int32)
    exponent = (bits >> 23) & 0xFF
    if bool(((bits & 0x807FFFFF) != 0).any()) or bool(((exponent < 3) | (exponent > 246)).any()):
        raise ValueError(f"{name}: every scale must be a positive power of two 2^(e-127) with e in [3, 246]")
    words = (bits >> 16).to(torch.int16)  # exact: the low 16 bits of a power of two are zero
    return AuxiliaryValue("bf16", shape, words.numpy().tobytes())


def assign_text(model: Model, recipe, base: SafetensorsSource) -> None:
    """The text component of recipe mistral5_nano: every tensor stored as the checkpoint holds it, the routed
    experts exact in mxfp4_expert_rg16_v1, and each projection's Use declaring what the weight sets may do at load
    (design §6.1-6.3): scaled matrices Q8, or MXFP8 with their own scales (A8 permitted, as the reference serves them), the
    D4(b) matrices and the head Q8, the rest BF16 as stored."""
    entries, _ = text_entries(model.config["params"])
    for entry in entries:
        name = entry.name
        # The model's inputs, not the entry's: the head also has the MTP's Use when the drafter is converted, and a
        # parameter's Uses declare the same load forms (artifact container §8).
        for source_input in model.parameters[name].inputs:
            if entry.qscale:
                plane = scale_plane(base, entry.qscale, (entry.shape[0], entry.shape[1] // 32))
                recipe.use(name, source_input, activation_policy="AllowA8", load_forms=["q8_g32_canonical_v1", "mxfp8_stored_v1"],
                           auxiliaries={"weight_scale": plane})
            elif name == "text/output_head" or name.endswith(_Q8_AT_LOAD):
                recipe.use(name, source_input, activation_policy="A16Only", load_forms=["q8_g32_canonical_v1"])
            else:
                recipe.use(name, source_input, activation_policy="A16Only")


def assign_banks(model: Model, recipe) -> None:
    """Assign each imported RG16 bank once, independent of projection overrides."""
    for name, parameter in model.parameters.items():
        if isinstance(parameter.source, Mxfp4ExpertBank):
            recipe.assign(name, format="mxfp4_e2m1_g32_e8m0", layout="mxfp4_expert_rg16_v1",
                          method=import_mxfp4_bank, activation_policy="AllowA4" if name.startswith("text/") else "A16Only")
            recipe.group(name, shape=parameter.shape)


# The DFlash2 drafter's projections kept BF16, as every Infernix DFlash2 drafter keeps them.
_DFLASH2_BF16 = ("_conv/kernel_projection", "/candidate_selector/hidden_projection")


def assign_dflash2(model: Model, recipe) -> None:
    """The bundled DFlash2 drafter's forms: NVFP4 with 16-bit activations (``nvfp4_mse``) for the feature projection,
    each attention output and each MLP; Q8 for Q/K/V, whose K/V words the context roles share; the convolutions' kernel
    projections and the selector's stay BF16. Drafts are verified, so these change acceptance and never output."""
    layers = model.components["dflash2"]["config"]["num_hidden_layers"]
    for name, parameter in model.parameters.items():
        if not name.startswith("dflash2/") or not parameter.projection or name.endswith(_DFLASH2_BF16):
            continue
        if name.rsplit("/", 1)[1] in ("query", "key", "value", "context_key", "context_value"):
            recipe.assign(name, format="q8_g32_fp16", method=grouped_absmax)
        else:
            recipe.assign(name, format="nvfp4", method=nvfp4_mse, activation_policy="A16Only")
    for layer in range(layers):
        prefix = f"dflash2/layers/{layer}/attention/"
        for role in ("key", "value"):
            recipe.share(prefix + "context_" + role, prefix + role)


# The MTP projections kept BF16 for drafting: the router (as every Infernix drafter keeps it) and the indexer's 4-row
# head weights (design §6.1).
_MTP_BF16 = ("mtp/moe/router", "mtp/attention/indexer/weights")
MTP_PROJECTIONS, MTP_EXPERTS = "q8_g32_fp16", "q2_g64_fp16"
# The forms the pre-upload trial (§9.12) may store, each with its method: BF16 is the projections' acceptance ceiling
# and the experts' exact control (an MXFP4 value is a BF16 value); re-quantized experts take MSE-chosen group scales.
# The published MXFP4 form uses the original codes and scales in a single RG16 bank.
MTP_MXFP4 = "mxfp4_e2m1_g32_e8m0"
MTP_PROJECTION_FORMS = {"bf16": cast_direct, "nvfp4": nvfp4_mse,
                        "q8_g32_fp16": grouped_absmax, "q4_g64_fp16": grouped_absmax,
                        "q2_g64_fp16": grouped_absmax}
MTP_EXPERT_FORMS = {"bf16": cast_direct, MTP_MXFP4: import_mxfp4_bank,
                    "q4_g64_fp16": grouped_mse, "q2_g64_fp16": grouped_mse}


def mtp_encoding(forms: dict[str, str]) -> dict:
    """Bump the recipe version when source reconstruction changes, and a method's
    version when its encoded rows change. The trial compares both to the payload digests."""
    versions = {cast_direct: 1, grouped_absmax: 1, grouped_mse: 1, import_mxfp4_bank: 1, nvfp4_mse: 1}
    methods = {"projections": MTP_PROJECTION_FORMS[forms["projections"]],
               "experts": MTP_EXPERT_FORMS[forms["experts"]]}
    return {"recipe_version": 1, **{part: {"method": method.__name__, "version": versions[method]}
                                    for part, method in methods.items()}}


def parse_mtp_forms(text: str) -> dict[str, str]:
    """``--mtp-forms projections=FORMAT,experts=FORMAT`` (a part it omits keeps its starting form) as assign_mtp's
    keywords."""
    allowed = {"projections": MTP_PROJECTION_FORMS, "experts": MTP_EXPERT_FORMS}
    forms = {"projections": MTP_PROJECTIONS, "experts": MTP_EXPERTS}
    named = set()
    for item in text.split(","):
        part, separator, form = item.partition("=")
        if not separator or part not in allowed or form not in allowed[part] or part in named:
            raise ValueError(f"--mtp-forms takes projections=FORMAT and experts=FORMAT once each (projections "
                             f"{', '.join(MTP_PROJECTION_FORMS)}; experts {', '.join(MTP_EXPERT_FORMS)}), not {item!r}")
        named.add(part)
        forms[part] = form
    return forms


def assign_mtp(model: Model, recipe, *, projections: str = MTP_PROJECTIONS, experts: str = MTP_EXPERTS) -> None:
    """The MTP drafter's drafting forms (design §6.1, §9.12; the owner's starting forms of 2026-12-17): its projections
    ``projections`` (``grouped_absmax`` for the Q forms) and its routed experts ``experts`` from their exact MXFP4
    values (``grouped_mse`` for the Q forms), so the block is stored only in these forms. The drafter only proposes
    tokens the main model verifies, so these forms change acceptance, never output; the pre-upload trial (§9.12)
    chooses the published ones (``--mtp-forms``, ``--rebuild-component mtp=``)."""
    if projections not in MTP_PROJECTION_FORMS or experts not in MTP_EXPERT_FORMS:
        raise ValueError(f"no MTP drafting form {projections!r} for projections or {experts!r} for experts")
    for name, parameter in model.parameters.items():
        if not name.startswith("mtp/") or not parameter.inputs or name in _MTP_BF16 or name == "mtp/moe/experts":
            continue
        if name.startswith("mtp/moe/experts/"):
            recipe.assign(name, format=experts, method=MTP_EXPERT_FORMS[experts])
        else:
            recipe.assign(name, format=projections, method=MTP_PROJECTION_FORMS[projections])
