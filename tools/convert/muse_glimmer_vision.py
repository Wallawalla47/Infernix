"""The vision component of a Muse Glimmer 1.5 artifact, from the NVFP4 release's fifth shard."""

from __future__ import annotations

from math import prod
from pathlib import Path

from . import muse_glimmer_nvfp4 as text_release
from .methods import import_encoded
from .model import Parameter
from .muse_glimmer import _checked_small_file, _verify_shards
from .resources import strict_json
from .sources.modelopt import MXFP8_FORMAT, mxfp8_matrix_source
from .sources.safetensors import SafetensorsSource, tensor_source

MODEL_TYPE = "muse_glimmer_vision"
PRECISION = "modelopt_mixed_nvfp4_mxfp8"
PROCESSOR = "processor_config.json"
PROCESSOR_ID = "resource/vision/processor_config.json"
_PROCESSOR_PINS = {PROCESSOR: "784f0c92dc2a04ba1656d5b7f76be180d3d53a28eb20be83d1b11f8bee6849f8"}
_SHARD = "model-00005-of-00005.safetensors"
_TOWER = "model.vision_tower."
_WEIGHT_KEYS = ("architectures", "model_type", "schema_version", "source_revision", "weight_precision",
                "hidden_size")
_MXFP8_LAYOUT = "g32_scale_rows16_v1"
_GEOMETRY = {
    "hidden_act": "gelu", "hidden_size": 1536, "intermediate_size": 8960, "layer_norm_eps": 1e-5,
    "layer_types": (["window_attention"] * 3 + ["full_attention"]) * 12 + ["window_attention", "full_attention"],
    "max_position_embeddings": 1024, "merge_size": 2, "model_type": MODEL_TYPE,
    "num_attention_heads": 16, "num_hidden_layers": 50, "patch_size": 14, "patch_temporal": 2,
    "pos_emb_height": 32, "pos_emb_width": 32,
    "rope_parameters": {"rope_theta": 10000.0, "rope_type": "default"},
    "use_ij_pos_encoding": True, "video_compression_ratio": 4,
}
_PROJECTOR = {"projector_hidden_act": "gelu", "projector_hidden_size": 4096,
              "out_hidden_size": 6144, "image_token_id": 200092, "video_token_id": 200091}


def _vision_name(name):
    return name.startswith((_TOWER, "model.vision_adapter.", "model.vision_projection."))


def vision_config(raw, target):
    record = raw.get("vision_config")
    if not isinstance(record, dict) or record != _GEOMETRY:
        raise ValueError("Muse Glimmer vision: tower geometry differs from the pinned release")
    if any(type(raw.get(k)) is not type(v) or raw[k] != v for k, v in _PROJECTOR.items()):
        raise ValueError("Muse Glimmer vision: projector or modality tokens differ from the pinned release")
    if raw["out_hidden_size"] != record["hidden_size"] * record["merge_size"] ** 2:
        raise ValueError("Muse Glimmer vision: visual merge width disagrees with adapter input")
    result = {**record, **{k: raw[k] for k in _PROJECTOR}, "architectures": [text_release.ARCHITECTURE],
              "schema_version": 1, "source_revision": text_release.SOURCE_REVISION, "weight_precision": PRECISION,
              "target_config": {k: target[k] for k in _WEIGHT_KEYS}}
    policy = raw["quantization_config"]["quantized_layers"]
    expected = {source.removesuffix(".weight"): {"quant_algo": "MXFP8", "group_size": 32}
                if fmt == MXFP8_FORMAT else {"quant_algo": "W4A16_NVFP4", "group_size": 16}
                for _, source, _, _, fmt in _parameter_rows(result) if fmt != "bf16"}
    if {k: v for k, v in policy.items() if _vision_name(k)} != expected:
        raise ValueError("Muse Glimmer vision: ModelOpt W4A16/MXFP8 mix differs from the pinned release")
    return result


def _parameter_rows(cfg):
    h, f = cfg["hidden_size"], cfg["intermediate_size"]
    p, t, m = cfg["patch_size"], cfg["patch_temporal"], cfg["merge_size"]
    proj = cfg["projector_hidden_size"]
    yield ("vision/patch_embedding/weight", _TOWER + "patch_embedder.patch_embedding.weight", (h, 3*t*p*p),
           "vision/media_patches", "bf16")
    yield ("vision/position_embedding/weight", _TOWER + "patch_embedder.position_embedding_table.weight",
           (cfg["max_position_embeddings"], h), None, "bf16")
    for role, leaf in (("pre_norm", "ln_pre"), ("post_norm", "ln_post")):
        for word in ("weight", "bias"):
            yield f"vision/{role}/{word}", f"{_TOWER}{leaf}.{word}", (h,), None, "bf16"
    for i in range(cfg["num_hidden_layers"]):
        dst, src = f"vision/layers/{i}/", f"{_TOWER}layers.{i}."
        for norm in ("norm1", "norm2"):
            for word in ("weight", "bias"):
                yield dst + norm + "/" + word, src + norm + "." + word, (h,), None, "bf16"
        for role, leaf in (("query", "q_proj"), ("key", "k_proj"), ("value", "v_proj"), ("output", "proj")):
            use = "attention_input" if role != "output" else "attention_context"
            yield (dst + f"attention/{role}/weight", src + f"attn.{leaf}.weight", (h, h),
                   dst + use, MXFP8_FORMAT)
            yield dst + f"attention/{role}/bias", src + f"attn.{leaf}.bias", (h,), None, "bf16"
        for role, rows, width, fmt in (("fc1", f, h, text_release.NVFP4_MUL_FORMAT),
                                       ("fc2", h, f, MXFP8_FORMAT)):
            yield (dst + f"mlp/{role}/weight", src + f"mlp.{role}.weight", (rows, width),
                   dst + ("mlp_input" if role == "fc1" else "mlp_activated"), fmt)
            yield dst + f"mlp/{role}/bias", src + f"mlp.{role}.bias", (rows,), None, "bf16"
    yield "vision/adapter/fc1/weight", "model.vision_adapter.fc1.weight", (proj, m*m*h), "vision/adapter_input", "bf16"
    yield "vision/adapter/fc2/weight", "model.vision_adapter.fc2.weight", (proj, proj), "vision/adapter_activation", "bf16"
    yield "vision/projection/weight", "model.vision_projection.weight", (cfg["target_config"]["hidden_size"], proj), "vision/features", "bf16"


def _stored_signatures(cfg):
    signatures = {}
    for _, name, shape, _, fmt in _parameter_rows(cfg):
        leaf = name.removesuffix(".weight")
        if fmt == "bf16":
            signatures[name] = ("BF16", shape, 2)
        elif fmt == MXFP8_FORMAT:
            n, k = shape
            signatures[name] = ("F8_E4M3", shape, 1)
            signatures[leaf + ".weight_scale_inv"] = ("U8", (n, k // 32), 1)
        else:
            n, k = shape
            signatures[name] = ("U8", (n, k // 2), 1)
            signatures[leaf + ".weight_scale"] = ("F8_E4M3", (n, k // 16), 1)
            signatures[leaf + ".weight_scale_2"] = ("F32", (1,), 4)
    return signatures


def add_vision(model, provenance, base: SafetensorsSource) -> None:
    """Adds the tower of the NVFP4 release ``base`` to a text model; ``provenance``: that release's record."""
    root = Path(base.root)
    if text_release._pinned_json(root, "config.json") != base.config:
        raise ValueError("Muse Glimmer vision: config changed after opening the source")
    cfg = vision_config(base.config, model.config)
    index = text_release._pinned_json(root, "model.safetensors.index.json")
    weight_map = index["weight_map"]
    signatures = _stored_signatures(cfg)
    if ({k: v for k, v in weight_map.items() if _vision_name(k) or v == _SHARD} != dict.fromkeys(signatures, _SHARD)
            or base.weight_map != {k: root / v for k, v in weight_map.items()}):
        raise ValueError("Muse Glimmer vision: pinned fifth shard does not match exact vision tensor membership")
    processor = _checked_small_file(root, PROCESSOR, files=_PROCESSOR_PINS, revision=text_release.SOURCE_REVISION)
    processing = strict_json(processor, "Muse Glimmer vision processor", unique=True)
    if processing.get("processor_class") != "MuseGlimmerProcessor":
        raise ValueError("Muse Glimmer vision: processor identity differs from the pinned release")

    verified = _verify_shards(root, {_SHARD: text_release._SHARDS[_SHARD]}, text_release.SOURCE_REVISION)
    for name, (dtype, shape, width) in signatures.items():
        info = base.describe(name)
        if (info.dtype, info.shape, info.bytes) != (dtype, shape, width * prod(shape)):
            raise ValueError(f"Muse Glimmer vision: {name}: expected {dtype} {shape}, got {info.dtype} {info.shape}")
    model.components["vision"] = {"config": cfg, "target": "text", "resources": {PROCESSOR: PROCESSOR_ID}}
    model.resources[PROCESSOR_ID] = processor
    for name, key, shape, use, fmt in _parameter_rows(cfg):
        leaf = key.removesuffix(".weight")
        if fmt == MXFP8_FORMAT:
            # The pinned vLLM Muse loader maps this source suffix directly to
            # weight_scale. The field is UE8M0, not a reciprocal FP32 scale.
            source = mxfp8_matrix_source(base, leaf, shape, scale_suffix=".weight_scale_inv")
        elif fmt == text_release.NVFP4_MUL_FORMAT:
            source = text_release._source_matrix(base, leaf, shape, calibrated=False)
        else:
            source = tensor_source(base, key, shape)
        model.add(Parameter(name, shape, source, inputs=(use,) if use else (), direct_format=fmt, residency="vision"))
        model.required_formats[name] = fmt
    for i in range(cfg["num_hidden_layers"]):
        prefix = f"vision/layers/{i}/attention/"
        for word in ("weight", "bias"):
            model.required_groups.append(tuple(f"{prefix}{role}/{word}" for role in ("query", "key", "value")))
    provenance["files"].update({PROCESSOR: {"sha256": _PROCESSOR_PINS[PROCESSOR]}, **verified})
    provenance.pop("excluded_unverified_shards", None)
    provenance["transforms"] += ["mxfp8_encoded_words", "qkv_row_pack", "qkv_bias_pack"]
    provenance["mxfp8_weight_scale_inv"] = "ue8m0_group32_scale"


def release_record() -> dict:
    """The NVFP4 release's provenance where only its tower is used (a text model of another release)."""
    return {"repository": text_release.SOURCE_REPO, "revision": text_release.SOURCE_REVISION,
            "files": {name: {"sha256": text_release._SMALL_FILES[name]} for name in ("config.json", "model.safetensors.index.json")},
            "transforms": ["bf16_identity", "nvfp4_encoded_words"]}


def configure_recipe(model, recipe, sources):
    """The tower's stored formats; the text recipe packs its groups with its own."""
    for name, parameter in model.parameters.items():
        fmt = parameter.direct_format
        if name.startswith("vision/") and fmt != "bf16":
            layout = _MXFP8_LAYOUT if fmt == MXFP8_FORMAT else text_release._BLOCK_SCALE
            recipe.assign(name, format=fmt, layout=layout, method=import_encoded, activation_policy="A16Only")
