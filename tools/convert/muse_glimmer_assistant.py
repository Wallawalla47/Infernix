"""Pinned official Muse Glimmer 1.5 NVFP4 DFlash2 drafter: a component of the model's artifact, or a companion.

Uses the v3 DFlash2 parameter and external-head vocabulary, but is not a Qwen
companion. The model's target identity and tap convention are explicit.
"""

from __future__ import annotations

from dataclasses import replace
import hashlib
import json
from math import prod
from pathlib import Path
from typing import Iterator

from . import muse_glimmer as int8_release, muse_glimmer_nvfp4 as target_release
from .methods import import_encoded
from .model import Model, Parameter
from .muse_glimmer import _checked_small_file, _load_resources, _verify_shards
from .resources import strict_json
from .sources.safetensors import SafetensorsSource, tensor_source

RECIPE = "muse_glimmer_1_5_nvfp4_assistant"
ARCHITECTURE = "DFlash2DraftModel"
MODEL_TYPE = "muse_glimmer_dflash2"
PRECISION = "nvfp4_modelopt"
SOURCE_REPO = "meta-models/Muse-Glimmer-1.5-30B-NVFP4-assistant"
SOURCE_REVISION = "29586efd3008f8df8f0c6fd573ec283e3cd85e43"
TARGET_FIELDS = ("architectures", "model_type", "schema_version", "source_revision", "weight_precision",
                 "hidden_size", "num_hidden_layers", "vocab_size")
EXTERNAL_SOURCES = {"text/token_embedding": "model.language_model.embed_tokens", "text/output_head": "lm_head"}
EXTERNAL_WEIGHTS = tuple(EXTERNAL_SOURCES)
_EXTERNAL_SHARD = "model-00001-of-00005.safetensors"
_SHARD = "model.safetensors"
_SHARDS = {_SHARD: (1870223840, "afc273ea55477d3a64e32082ad3b06f4b55004146d4f7e96e4f990eef0a07cfe")}
_SMALL_FILES = {
    "config.json": "f9fc7c8777e92da5c9802b34b0940f57500080cb78f413ac59a867b2c6e45b53",
    "hf_quant_config.json": "fcb7a7553b54ad019a26b22b97ec0adac44c7144d0504f1f1ff124e17acfb397",
    "model.safetensors.index.json": "0d7703c703be551e4c570f26189fc97e44ab3d14f13a5d4ec10f80feb0c37bc2",
}
_GEOMETRY = {
    "hidden_size": 6656, "intermediate_size": 19968, "num_hidden_layers": 5, "num_attention_heads": 32,
    "num_key_value_heads": 8, "head_dim": 128, "rms_norm_eps": 1e-5,
    "rope_parameters": {"rope_theta": 500000.0, "rope_type": "default"}, "vocab_size": 202048,
    "max_position_embeddings": 1048576, "sliding_window": 2048,
    "layer_types": ["sliding_attention"] * 5,
}
_DRAFT = {
    "block_size": 16, "mask_token_id": 201818, "target_layer_ids": [1, 13, 25, 37, 49],
    "conv_kernel_size": 2, "conv_group_size": 16, "selector_rank": 256, "selector_top_k": 16,
}
_STATIC = {
    "architectures": [ARCHITECTURE], "model_type": "qwen3", "hidden_act": "silu", "attention_bias": False,
    "tie_word_embeddings": False, "is_causal": False, "dtype": "bfloat16", "use_sliding_window": True,
    "max_window_layers": 5, "num_target_layers": 52, "use_cache": False, "bos_token_id": 200000,
    "eos_token_id": [200001, 200008], "pad_token_id": 200018,
}
_POLICY = {
    "quant_algo": "W4A16_NVFP4", "group_size": 16, "kv_cache_quant_algo": None,
    "exclude_modules": ["candidate_selector*", "*attention_conv*", "*mlp_conv*", "*embed_tokens*", "*lm_head*"],
}


def _check_record(raw, expected, label):
    if not isinstance(raw, dict):
        raise ValueError(f"Muse Glimmer assistant: {label} must be an object")
    for key, value in expected.items():
        if type(raw.get(key)) is not type(value) or raw[key] != value:
            raise ValueError(f"Muse Glimmer assistant: {label}.{key} differs from the pinned release")


def _external_weight_lineage(target):
    """Fingerprint of exact target source lineage, not a hash of converted bytes."""
    source_size, source_sha = target_release._SHARDS[_EXTERNAL_SHARD]
    lineage = {
        "scheme": "infernix.muse-glimmer.external-weights.v1",
        "architectures": target["architectures"],
        "model_type": target["model_type"],
        "repository": target_release.SOURCE_REPO,
        "source_revision": target["source_revision"],
        "weight_precision": target["weight_precision"],
        "source_shard": {"name": _EXTERNAL_SHARD, "size": source_size, "sha256": source_sha},
        "bindings": {name: {"source": [leaf + suffix for suffix in (".weight", ".weight_scale", ".weight_scale_2")],
                            "format": target_release.NVFP4_MUL_FORMAT, "layout": target_release._RG16,
                            "shape": [target["vocab_size"], target["hidden_size"]]}
                     for name, leaf in EXTERNAL_SOURCES.items()},
    }
    canonical = json.dumps(lineage, sort_keys=True, separators=(",", ":")).encode("ascii")
    return {"descriptor": lineage, "sha256": hashlib.sha256(canonical).hexdigest()}


def companion_config(raw, target):
    """The drafter's config for a text of either release. Only the NVFP4 text's, whose drafter may be a file of its own, names
    the source of the embedding and head it borrows; beside the 8-bit text it is always the same file's."""
    release = int8_release if target.get("weight_precision") == int8_release.PRECISION else target_release
    _check_record(raw, _STATIC | _GEOMETRY, "config")
    _check_record(raw.get("dflash_config"), _DRAFT, "dflash_config")
    _check_record(raw.get("quantization_config"), _POLICY | {"quant_method": "modelopt"}, "quantization_config")
    _check_record(target, {"architectures": [target_release.ARCHITECTURE], "model_type": "muse_glimmer_text",
                           "schema_version": 1, "weight_precision": release.PRECISION,
                           "source_revision": release.SOURCE_REVISION,
                           "hidden_size": raw["hidden_size"], "num_hidden_layers": raw["num_target_layers"],
                           "vocab_size": raw["vocab_size"]}, "target_config")
    return {
        **{name: raw[name] for name in _GEOMETRY},
        "architectures": [ARCHITECTURE], "model_type": MODEL_TYPE, "weight_precision": PRECISION,
        "schema_version": 1, "source_revision": SOURCE_REVISION, "causal": False,
        "feature_tap": "layer_output",
        "dflash_config": {**raw["dflash_config"], "final_logit_softcapping": 0.0,
                          "selector_softcap_mode": "before_correction"},
        "target_config": {name: target[name] for name in TARGET_FIELDS},
        **({"external_weight_lineage": _external_weight_lineage(target)} if release is target_release else {}),
    }


def _parameter_rows(config) -> Iterator[tuple[str, str, tuple[int, ...], str | None, bool]]:
    h, vocab = config["hidden_size"], config["vocab_size"]
    dim = config["head_dim"]
    nq, nk = config["num_attention_heads"] * dim, config["num_key_value_heads"] * dim
    draft, inter = config["dflash_config"], config["intermediate_size"]
    taps, groups = draft["conv_kernel_size"], h // draft["conv_group_size"]
    yield "dflash2/feature_projection", "fc.weight", (h, len(draft["target_layer_ids"]) * h), "dflash2/target_features", True
    yield "dflash2/context_norm", "hidden_norm.weight", (h,), None, False
    yield "dflash2/final_norm", "norm.weight", (h,), None, False
    for i in range(config["num_hidden_layers"]):
        p, sp = f"dflash2/layers/{i}/", f"layers.{i}."
        a, sa = p + "attention/", sp + "self_attn."
        yield p + "input_norm", sp + "input_layernorm.weight", (h,), None, False
        yield p + "post_attention_norm", sp + "post_attention_layernorm.weight", (h,), None, False
        for role, leaf, rows in (("query", "q_proj", nq), ("key", "k_proj", nk), ("value", "v_proj", nk)):
            yield a + role, sa + leaf + ".weight", (rows, h), p + "query_projection_input", True
            if role != "query":
                yield a + "context_" + role, sa + leaf + ".weight", (rows, h), "dflash2/context_input", True
        for role, leaf in (("query_norm", "q_norm"), ("key_norm", "k_norm")):
            yield a + role, sa + leaf + ".weight", (dim,), None, False
        yield a + "output", sa + "o_proj.weight", (h, nq), p + "attention_output", True
        for role in ("gate", "up", "down"):
            rows, width = (h, inter) if role == "down" else (inter, h)
            yield (p + "mlp/" + role, sp + "mlp." + role + "_proj.weight", (rows, width),
                   p + ("mlp_product" if role == "down" else "mlp_input"), True)
        for branch in ("attention_conv", "mlp_conv"):
            yield p + branch + "/base_kernel", sp + branch + ".base_kernel", (2, taps, h), None, False
            yield (p + branch + "/kernel_projection", sp + branch + ".kernel_projection.weight",
                   (2 * taps * groups, h), p + branch + "_input", False)
    rank = draft["selector_rank"]
    yield ("dflash2/candidate_selector/hidden_projection", "candidate_selector.hidden_projection.weight",
           (rank, h), "dflash2/final_hidden", False)
    for role in ("predecessor_codebook", "successor_codebook"):
        yield "dflash2/candidate_selector/" + role, "candidate_selector." + role, (vocab, rank), None, False


def _stored_signatures(config):
    signatures = {}
    for _logical, key, shape, _input, quantized in _parameter_rows(config):
        if quantized:
            n, k = shape
            leaf = key.removesuffix(".weight")
            signatures.update({key: ("U8", (n, k // 2), 1),
                               leaf + ".weight_scale": ("F8_E4M3", (n, k // 16), 1),
                               leaf + ".weight_scale_2": ("F32", (), 4)})
        else:
            signatures[key] = ("BF16", shape, 2)
    return signatures


def _pinned_json(root, name):
    raw = _checked_small_file(root, name, files=_SMALL_FILES, revision=SOURCE_REVISION)
    return strict_json(raw, f"Muse Glimmer assistant {name}", unique=True)


def _checked_release(base: SafetensorsSource, draft: SafetensorsSource):
    """Checks both releases' metadata and the drafter's shard; returns the target's and drafter's configs and the files."""
    target = target_release.text_config(base.config)
    target_root = Path(base.root)
    if base.config != target_release._pinned_json(target_root, "config.json"):
        raise ValueError("Muse Glimmer assistant: target config changed after opening")
    # The companion requires the target's pinned frontend identity, but never
    # reads target tensor data; actual target object layouts are checked at bind.
    target_index = target_release._pinned_json(target_root, "model.safetensors.index.json")
    if base.weight_map != {name: target_root / leaf for name, leaf in target_index["weight_map"].items()}:
        raise ValueError("Muse Glimmer assistant: target must use the exact pinned index")
    for binding in _external_weight_lineage(target)["descriptor"]["bindings"].values():
        for key in binding["source"]:
            if target_index["weight_map"].get(key) != _EXTERNAL_SHARD:
                raise ValueError(f"Muse Glimmer assistant: mismatched external target tensor identity for {key}")
    return target, *_checked_draft(target, draft)


def _checked_draft(target, draft: SafetensorsSource):
    """Checks the drafter's metadata and shard; returns its config for the text config ``target``, and the files."""
    root = Path(draft.root)
    raw = _pinned_json(root, "config.json")
    if raw != draft.config:
        raise ValueError("Muse Glimmer assistant: draft config changed after opening")
    config = companion_config(raw, target)
    policy = _pinned_json(root, "hf_quant_config.json")
    if policy != {"producer": {"name": "modelopt", "version": "0.39.0"}, "quantization": _POLICY}:
        raise ValueError("Muse Glimmer assistant: ModelOpt serving metadata differs")
    index = _pinned_json(root, "model.safetensors.index.json")
    signatures = _stored_signatures(config)
    nominal = sum(prod(shape) * size for _, shape, size in signatures.values())
    if index.get("metadata", {}).get("total_size") != nominal:
        raise ValueError("Muse Glimmer assistant: index payload size differs from exact tensor census")
    weight_map = index["weight_map"]
    if weight_map != dict.fromkeys(signatures, _SHARD) or draft.weight_map != dict.fromkeys(signatures, root / _SHARD):
        raise ValueError("Muse Glimmer assistant: incorrect pinned index tensor membership or shard paths")
    verified = _verify_shards(root, _SHARDS, SOURCE_REVISION)
    for name, (dtype, shape, width) in signatures.items():
        info = draft.describe(name)
        if (info.dtype, info.shape, info.bytes) != (dtype, shape, width * prod(shape)):
            raise ValueError(f"Muse Glimmer assistant: {name}: expected {dtype} {shape}, got {info.dtype} {info.shape}")
    return config, verified


def _add_weights(model: Model, draft: SafetensorsSource, config) -> None:
    encoded = {}
    for name, key, shape, use, quantized in _parameter_rows(config):
        if quantized:
            if key not in encoded:
                encoded[key] = target_release._source_matrix(draft, key.removesuffix(".weight"), shape, calibrated=False)
            source = encoded[key]
            fmt = target_release.NVFP4_MUL_FORMAT
        else:
            source = tensor_source(draft, key, shape)
            fmt = "bf16"
        model.add(Parameter(name, shape, source, inputs=(use,) if use else (), direct_format=fmt, residency="dflash2"))
        model.required_formats[name] = fmt
    for i in range(config["num_hidden_layers"]):
        p = f"dflash2/layers/{i}/"
        model.required_groups.extend((tuple(p + "attention/" + role for role in ("query", "key", "value")),
                                       tuple(p + "mlp/" + role for role in ("gate", "up"))))


def _provenance(verified) -> dict:
    return {"repository": SOURCE_REPO, "revision": SOURCE_REVISION,
            "files": {**{name: {"sha256": sha} for name, sha in _SMALL_FILES.items()}, **verified},
            "weight_scale_2": "fp32_multiplier", "source_kv_quant_algo": None,
            "transforms": ["bf16_identity", "nvfp4_encoded_words", "qkv_row_pack", "ffn_gate_up_row_pack",
                           "share_context_kv_bindings"]}


def add_drafter(model: Model, base: SafetensorsSource, draft: SafetensorsSource) -> dict:
    """Adds the drafter to the text model made from ``base``; returns its provenance."""
    if model.config["weight_precision"] == int8_release.PRECISION:
        config, verified = _checked_draft(model.config, draft)
    else:
        _, config, verified = _checked_release(base, draft)
    model.components["dflash2"] = {"config": config, "target": "text"}
    head = model.parameters["text/output_head"]
    model.parameters["text/output_head"] = replace(head, inputs=(*head.inputs, "dflash2/final_hidden"))
    _add_weights(model, draft, config)
    return _provenance(verified)


def build_companion(base: SafetensorsSource, draft: SafetensorsSource):
    target, config, verified = _checked_release(base, draft)
    _, _, count, special = _load_resources(Path(base.root), target)
    model = Model({"dflash2": {"config": config, "target": "text"}}, token_count=count,
                  special_token_ids=special, target=target, external_uses=(("text/output_head", "dflash2/final_hidden"),))
    _add_weights(model, draft, config)
    provenance = {
        "base": {"repository": target_release.SOURCE_REPO, "revision": target_release.SOURCE_REVISION,
                 "components": ["text"], "verified_weight_files": [],
                 "external_weight_parameters": list(EXTERNAL_WEIGHTS),
                 "external_weight_lineage_sha256": config["external_weight_lineage"]["sha256"]},
        "dflash2": _provenance(verified),
    }
    return model, provenance


def configure_recipe(model, recipe, sources):
    if set(model.components) != {"dflash2"} or model.components["dflash2"]["config"].get("model_type") != MODEL_TYPE:
        raise ValueError(f"{RECIPE} requires the pinned official Muse Glimmer NVFP4 companion")
    for group in model.required_groups:
        recipe.group(group)
    configure_drafter(model, recipe)


def configure_drafter(model, recipe):
    """The drafter's stored formats and shared rows; its groups are packed with the model's."""
    config = model.components["dflash2"]["config"]
    for name, parameter in model.parameters.items():
        if name.startswith("dflash2/") and parameter.direct_format == target_release.NVFP4_MUL_FORMAT:
            recipe.assign(name, format=target_release.NVFP4_MUL_FORMAT, layout=target_release._BLOCK_SCALE,
                          method=import_encoded, activation_policy="A16Only")
    for i in range(config["num_hidden_layers"]):
        p = f"dflash2/layers/{i}/attention/"
        for role in ("key", "value"):
            recipe.share(p + "context_" + role, p + role)
