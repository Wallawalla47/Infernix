"""Tencent's Qwen4-35B-A3B DSpine2 drafter (``Qwen4DSpine2DraftModel``, tencent/Qwen4-35B-A3B-DSpine2-b8) as a
standalone drafter artifact.

The artifact's only component is ``dspine2`` (docs/maintainer/dspine2.md, "The artifact"), named with
``--draft-model`` beside a Qwen4-35B-A3B artifact (``--spec dspine``): it binds the target's token embedding and head
at load and stores neither. Every projection the engine runs is one stored matrix, so each runs as one linear; the
reference's load-time folds are done here, once, from the checkpoint's own tensors, each product formed in FP64 and
rounded to BF16 once (a product of two BF16 values is exact in FP32, so the reference's FP32 product rounds to the
same BF16):

- ``entry/mtp_eh`` = ``mtp_slot0.eh_proj`` rows scaled by ``mtp_slot0.gate``; ``layers/i/ctx_inject`` =
  ``ctx_inject_proj`` rows scaled by ``ctx_inject_gate``; ``bridge/h/read_up`` = ``read_up`` x ``read_res_scales[h]``;
  ``bridge/h/steer_out`` = ``steer_out_projs`` x ``steer_scales[h]``;
- ``entry/slot_up/s`` = ``slot_init.up[s]`` transposed ([H, rank], a linear's [N, K]);
- concatenations of the projections that read one input: the QSA query with the GDN reader's query (``query``), the
  QSA key and value (``key_value``), the GDN reader's key/value, z, a and b with the CLSM gate's h_down
  (``conv_input``), the MLP's gate and up (``mlp/gate_up``), the bridge's read gate and down, its prefix-attention key,
  value, adjustment, gate and steering inputs (``emb_proj``) and query, gate and context modulation (``state_proj``),
  and the tail corrector's gate/up and q/k/v.

The checkpoint's cluster centroids are not read by Tencent's reference at inference (its router
projects and cluster_is_novel masks) and are not stored. The checkpoint must ask for the mathematics the engine
implements (``_check_mathematics``); another form is refused, not converted into an artifact that drafts wrongly.
"""

from __future__ import annotations

import torch

from .methods import bf16_from_float64
from .model import Model, Parameter
from .sources.logical import array_source

COMPONENT = "dspine2"
ARCHITECTURE = "Qwen4DSpine2DraftModel"

# Tencent's reference (github.com/Tencent/DSpine at eeca6fc78f8f, sglang_dspine/qwen4/config.py and
# sglang_dspine/models/qwen4_dspine2.py) fixes these; the engine implements exactly them.
_FIXED = {
    "version": 2,
    "block_size": 8,
    "num_proposals": 7,
    "target_layer_ids": [19, 23, 27, 31, 35],
    "qsa_target_layers": [23, 27, 31, 35, 39],
    "qsa_head_dim": 256,
    "qsa_rotary_dim": 64,
    "qsa_num_heads": 16,
    "qsa_num_kv_heads": 2,
    "qsa_use_qo_adapter": True,
    "lexval_layers": [],
    "use_sublayer_conv": True,
    "conv_kernel_size": 2,
    "conv_group_size": 16,
    "aux_fusion_rank": 512,
    "ctx_slot_rank": 512,
    "enable_clsm_gdn": True,
    "gdn_layer_map": [None, None, 34, 34, 38],
    "gdn_modes": ["none", "none", "readonly", "inblock_wy", "inblock_wy"],
    "gdn_use_conv_silu": True,
    "clsm_use_sink_gate": True,
    "enable_qsp_bridge": True,
    "qsp_core_k": 8192,
    "qsp_num_clusters": 1024,
    "qsp_cluster_cap": 256,
    "qsp_top_clusters": 2,
    "qsp_translator_rank": 384,
    "qsp_spine_dim": 512,
    "qsp_num_heads": 8,
    "qsp_enable_dynamic_clusters": True,
    "qsp_enable_query_steer": True,
    "qsp_enable_tail_innovation": True,
    "tail_mode": "causal_dual",
    "tail_intermediate_size": 2048,
    "tail_num_heads": 16,
    "k_sel": 2048,
    "w_loc": 512,
}
_MODEL_FIXED = {
    "hidden_size": 2048,
    "vocab_size": 248320,
    "num_hidden_layers": 5,
    "intermediate_size": 6144,
    "num_attention_heads": 16,
    "num_key_value_heads": 2,
    "head_dim": 256,
    "rms_norm_eps": 1e-06,
    "partial_rotary_factor": 0.25,
}
_GDN_LAYERS = (2, 3, 4)
_WY_LAYERS = (3, 4)
_HOPS = 4
_UNREAD = {"bridge.centroids_raw", "bridge.centroids_unit"}


def is_dspine2(config: dict) -> bool:
    return config.get("architectures") == [ARCHITECTURE]


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(f"DSpine2 drafter: {message}")


def _check_mathematics(raw: dict) -> dict:
    d = raw.get("dspine2_config")
    _require(isinstance(d, dict), "the checkpoint has no dspine2_config")
    for key, value in _FIXED.items():
        _require(d.get(key) == value, f"dspine2_config.{key} must be {value!r}, not {d.get(key)!r}")
    for key, value in _MODEL_FIXED.items():
        _require(raw.get(key) == value, f"{key} must be {value!r}, not {raw.get(key)!r}")
    _require(raw.get("hidden_act") in (None, "silu"), f"unsupported hidden_act {raw.get('hidden_act')!r}")
    rope = raw.get("rope_parameters") or raw.get("rope_scaling") or {}
    _require(rope.get("rope_type", "default") == "default", "only default RoPE is implemented")
    theta = float(rope.get("rope_theta", raw.get("rope_theta")))
    _require(theta == 1.0e7, f"rope_theta must be 1e7, not {theta}")
    return d


def component_config(raw: dict) -> dict:
    """The stored config the engine's DSpine2 config reads (models/qwen4/config.cpp parse_dspine2_config)."""
    d = _check_mathematics(raw)
    return {
        "architectures": [ARCHITECTURE],
        "hidden_size": raw["hidden_size"],
        "vocab_size": raw["vocab_size"],
        "num_hidden_layers": raw["num_hidden_layers"],
        "intermediate_size": raw["intermediate_size"],
        "num_attention_heads": raw["num_attention_heads"],
        "num_key_value_heads": raw["num_key_value_heads"],
        "head_dim": raw["head_dim"],
        "rms_norm_eps": raw["rms_norm_eps"],
        "rope_theta": 1.0e7,
        "dspine2_config": {key: d[key] for key in _FIXED} | {"pass1_topk_cand": int(d.get("pass1_topk_cand", 1024))},
    }


def _fold_rows(weight: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    """bf16(weight[n, :] * scale[n]) formed in FP64 and rounded once."""
    return bf16_from_float64(weight.double() * scale.double()[:, None])


def _scaled(weight: torch.Tensor, scale: float) -> torch.Tensor:
    return bf16_from_float64(weight.double() * float(scale))


class _Writer:
    def __init__(self, model: Model, store):
        self.model, self.store = model, store

    def put(self, name: str, values: torch.Tensor, *, projection: bool = False, direct: str | None = None) -> None:
        if direct is None:
            direct = {torch.bfloat16: "bf16", torch.float32: "fp32", torch.int32: "int32"}[values.dtype]
        values = values.contiguous()
        if not torch.isfinite(values.float()).all():
            raise ValueError(f"DSpine2 drafter: {name} holds a non-finite value")
        full = f"{COMPONENT}/{name}"
        source = array_source(values, f"DSpine2 {name}")
        store = self.store

        def factory(selected, format=None):
            if format is not None:
                raise ValueError(f"{full}: a DSpine2 table takes no encoded source")
            if selected is not store:
                raise ValueError(f"{full}: computed from its own checkpoint, not from another source")
            return source

        inputs = (full + "_input",) if projection else ()
        self.model.add(Parameter(full, tuple(values.shape), source, factory, inputs, direct, residency=COMPONENT))


def build_model(store) -> Model:
    """A standalone DSpine2 drafter artifact's model from its checkpoint (``store``: its safetensors)."""
    raw = store.config
    _require(is_dspine2(raw), f"not a {ARCHITECTURE} checkpoint")
    config = component_config(raw)
    names = set(store.weight_map)
    h, v = config["hidden_size"], config["vocab_size"]
    model = Model({COMPONENT: {"config": config}}, target={"hidden_size": h, "vocab_size": v})
    out = _Writer(model, store)
    read: set[str] = set()

    def t(name: str) -> torch.Tensor:
        _require(name in names, f"the checkpoint has no {name}")
        read.add(name)
        return store.read_flat(name).reshape(store.describe(name).shape)

    def bf(name: str, shape=None) -> torch.Tensor:
        x = t(name)
        _require(x.dtype == torch.bfloat16, f"{name} must be BF16")
        _require(shape is None or tuple(x.shape) == tuple(shape), f"{name} is {tuple(x.shape)}, not {tuple(shape)}")
        return x

    def f32(name: str, shape) -> torch.Tensor:
        x = t(name)
        _require(x.dtype == torch.float32 and tuple(x.shape) == tuple(shape), f"{name} must be FP32 {tuple(shape)}")
        return x

    def cat(*parts: torch.Tensor) -> torch.Tensor:
        return torch.cat(parts, 0)

    # Entry.
    for i in range(5):
        out.put(f"aux/norm/{i}", bf(f"aux_fusion.norms.{i}.weight", (h,)))
    out.put("aux/down", bf("aux_fusion.down.weight", (512, 5 * h)), projection=True)
    out.put("aux/up", bf("aux_fusion.up.weight", (h, 512)), projection=True)
    out.put("entry/mtp_enorm", bf("mtp_slot0.enorm.weight", (h,)))
    out.put("entry/mtp_hnorm", bf("mtp_slot0.hnorm.weight", (h,)))
    out.put("entry/mtp_eh", _fold_rows(bf("mtp_slot0.eh_proj.weight", (h, 2 * h)), bf("mtp_slot0.gate", (h,))),
            projection=True)
    out.put("entry/slot_enorm", bf("slot_init.enorm.weight", (h,)))
    out.put("entry/slot_hnorm", bf("slot_init.hnorm.weight", (h,)))
    out.put("entry/slot_down", bf("slot_init.down.weight", (6 * 512, 2 * h)), projection=True)
    up = bf("slot_init.up", (6, 512, h))
    for s in range(6):
        out.put(f"entry/slot_up/{s}", up[s].T.contiguous(), projection=True)
    out.put("entry/slot_embed", bf("slot_init.slot_embed", (6, h)))
    out.put("context/proj", bf("context_proj.weight", (h, 6 * h)), projection=True)
    out.put("context/norm", bf("context_norm.weight", (h,)))
    out.put("context/fusion", f32("layer_fusion_weights", (5, 6)))
    out.put("norm", bf("norm.weight", (h,)))

    # Layers.
    for i in range(5):
        p, s = f"layers.{i}.", f"layers/{i}/"
        out.put(s + "input_norm", bf(p + "input_layernorm.weight", (h,)))
        out.put(s + "post_norm", bf(p + "post_attention_layernorm.weight", (h,)))
        out.put(s + "ctx_inject", _fold_rows(bf(p + "ctx_inject_proj.weight", (h, h)), bf(p + "ctx_inject_gate", (h,))),
                projection=True)
        for conv in ("attn_conv", "mlp_conv"):
            out.put(s + conv + "/kernel", bf(p + conv + ".kernel_projection.weight", (512, h)), projection=True)
            out.put(s + conv + "/base", bf(p + conv + ".base_kernel", (2, 2, h)))
        q = p + "qsa_reader."
        query = bf(q + "q_proj.weight", (16 * 512, h))
        g = p + "gdn_reader."
        if i in _GDN_LAYERS:
            query = cat(query, bf(g + "q_proj.weight", (h, h)))
        out.put(s + "query", query, projection=True)
        out.put(s + "key_value", cat(bf(q + "k_proj.weight", (512, h)), bf(q + "v_proj.weight", (512, h))),
                projection=True)
        out.put(s + "qsa/q_norm", bf(q + "q_norm.weight", (256,)))
        out.put(s + "qsa/k_norm", bf(q + "k_norm.weight", (256,)))
        out.put(s + "qsa/q_scale", bf(q + "q_scale", (16, 256)))
        out.put(s + "qsa/sink", f32(q + "sink_logits", (16,)))
        out.put(s + "qsa/output", bf(q + "o_proj.weight", (h, 16 * 256)), projection=True)
        out.put(s + "qsa/adapt_down", bf(q + "o_adapt_down.weight", (256, h)), projection=True)
        out.put(s + "qsa/adapt_up", bf(q + "o_adapt_up.weight", (h, 256)), projection=True)
        if i in _GDN_LAYERS:
            c = p + "clsm_gate."
            parts = []
            if i in _WY_LAYERS:
                parts.append(bf(g + "kv_proj.weight", (3 * h, h)))
            parts.append(bf(g + "in_proj_z.weight", (2 * h, h)))
            if i in _WY_LAYERS:
                parts += [bf(g + "in_proj_a.weight", (32, h)), bf(g + "in_proj_b.weight", (32, h))]
            parts.append(bf(c + "h_down.weight", (128, h)))
            if i in _WY_LAYERS:
                # 64 zero rows to 10,496 (a multiple of 128 rows, as the NVFP4 linear's geometries take); the engine
                # reads rows [0, 10432) only.
                parts.append(torch.zeros(64, h, dtype=torch.bfloat16))
            out.put(s + "conv_input", cat(*parts), projection=True)
            out.put(s + "gdn/conv_q", bf(g + "conv_q_weight", (h, 4)))
            if i in _WY_LAYERS:
                out.put(s + "gdn/conv_kv", bf(g + "conv_kv_weight", (3 * h, 4)))
                out.put(s + "gdn/a_log", f32(g + "A_log", (32,)))
                out.put(s + "gdn/dt_bias", f32(g + "dt_bias", (32,)))
            out.put(s + "gdn/norm", bf(g + "norm.weight", (128,)))
            out.put(s + "gdn/output", bf(g + "out_proj.weight", (h, 2 * h)), projection=True)
            out.put(s + "clsm/base_scale", f32(c + "base_scale", (h,)))
            out.put(s + "clsm/gate_up", bf(c + "gate_up.weight", (h, 128)), projection=True)
            out.put(s + "clsm/s_down", f32(c + "s_down.weight", (128, 32)))
            out.put(s + "clsm/s_down_bias", f32(c + "s_down.bias", (128,)))
        m = p + "mlp."
        out.put(s + "mlp/gate_up", cat(bf(m + "gate_proj.weight", (6144, h)), bf(m + "up_proj.weight", (6144, h))),
                projection=True)
        out.put(s + "mlp/down", bf(m + "down_proj.weight", (h, 6144)), projection=True)

    # The QSP bridge.
    b = "bridge."
    res_scales = f32(b + "read_res_scales", (_HOPS,))
    steer_scales = f32(b + "steer_scales", (_HOPS,))
    for hop in range(_HOPS):
        s = f"bridge/{hop}/"
        out.put(s + "read_norm", bf(b + f"read_norms.{hop}.weight", (h,)))
        out.put(s + "read_gate_down", cat(bf(b + f"read_gate.{hop}.weight", (384, h)),
                                          bf(b + f"read_down.{hop}.weight", (384, h))), projection=True)
        out.put(s + "read_up", _scaled(bf(b + f"read_up.{hop}.weight", (h, 384)), res_scales[hop]), projection=True)
        out.put(s + "router", bf(b + f"cluster_routers.{hop}.weight", (1024, h)), projection=True)
        out.put(s + "emb_norm", bf(b + f"emb_norms.{hop}.weight", (h,)))
        out.put(s + "emb_proj", cat(bf(b + "pfx_k.weight", (512, h)), bf(b + "pfx_v.weight", (512, h)),
                                    bf(b + "adj_v.weight", (512, h)), bf(b + "gate_e.weight", (512, h)),
                                    bf(b + f"steer_e_projs.{hop}.weight", (512, h))), projection=True)
        out.put(s + "state_norm", bf(b + f"state_norms.{hop}.weight", (h,)))
        out.put(s + "state_proj", cat(bf(b + "pfx_q.weight", (512, h)), bf(b + "gate_q.weight", (512, h)),
                                      bf(b + f"ctx_mods.{hop}.weight", (512, h))), projection=True)
        out.put(s + "write", bf(b + f"write_projs.{hop}.weight", (h, 512)), projection=True)
        out.put(s + "steer_out", _scaled(bf(b + f"steer_out_projs.{hop}.weight", (h, 1024)), steer_scales[hop]),
                projection=True)
    core = t(b + "core_ids")
    _require(tuple(core.shape) == (8192,) and not core.dtype.is_floating_point, "bridge.core_ids must be integer [8192]")
    _require(bool(((core >= 0) & (core < v)).all()) and core.unique().numel() == 8192,
             "bridge.core_ids must be 8192 distinct token ids")
    out.put("bridge/core_ids", core.to(torch.int32))
    ids = t(b + "cluster_token_ids")
    _require(tuple(ids.shape) == (1024, 256), "bridge.cluster_token_ids must be [1024, 256]")
    valid = t(b + "cluster_valid_mask").bool()
    _require(tuple(valid.shape) == (1024, 256), "bridge.cluster_valid_mask must be [1024, 256]")
    # A cluster's unused slots hold -1 (exactly the invalid ones); the dynamic candidates are the novel slots, all
    # valid, so a -1 is never read.
    _require(bool(torch.where(valid, (ids >= 0) & (ids < v), ids == -1).all()),
             "bridge.cluster_token_ids must be token ids in valid slots and -1 elsewhere")
    out.put("bridge/cluster_ids", ids.to(torch.int32))
    novel = t(b + "cluster_is_novel")
    _require(tuple(novel.shape) == (1024, 256), "bridge.cluster_is_novel must be [1024, 256]")
    _require(not bool((novel.bool() & ~valid).any()), "bridge.cluster_is_novel marks an invalid slot")
    out.put("bridge/cluster_novel", novel.to(torch.int32))
    out.put("bridge/gate_biases", f32(b + "gate_biases", (_HOPS, 512)))
    out.put("bridge/rec_gate_biases", f32(b + "rec_gate_biases", (_HOPS - 1, 512)))
    out.put("bridge/raw_inv_temp", f32(b + "raw_inv_temp", (_HOPS,)))
    out.put("bridge/write_scales", f32(b + "write_scales", (_HOPS,)))
    out.put("bridge/innov_norm", bf(b + "innov_norm.weight", (h,)))
    out.put("bridge/spine_norm", bf(b + "spine_norm.weight", (512,)))
    out.put("bridge/innov_down", bf(b + "innov_down.weight", (384, h + 512)), projection=True)
    out.put("bridge/innov_up", bf(b + "innov_up.weight", (h, 384)), projection=True)

    # The causal tail corrector.
    c = "tail_corrector."
    for norm in ("embed_norm", "lm_norm", "h_norm", "pfx_norm"):
        out.put(f"tail/{norm}", bf(c + norm + ".weight", (h,)))
    out.put("tail/gate_up", cat(bf(c + "gate_proj.weight", (h, 3 * h)), bf(c + "up_proj.weight", (h, 3 * h))),
            projection=True)
    out.put("tail/down", bf(c + "down_proj.weight", (h, h)), projection=True)
    out.put("tail/qkv", cat(bf(c + "pfx_q.weight", (h, h)), bf(c + "pfx_k.weight", (h, h)),
                            bf(c + "pfx_v.weight", (h, h))), projection=True)
    out.put("tail/output", bf(c + "pfx_o.weight", (h, h)), projection=True)

    # Folded scales and gates were read above; everything else must have been stored or be known unread.
    read |= {b + "read_res_scales", b + "steer_scales"}
    left = sorted(n for n in names - read - _UNREAD)
    _require(not left, f"checkpoint tensors the artifact would drop: {left}")
    return model
