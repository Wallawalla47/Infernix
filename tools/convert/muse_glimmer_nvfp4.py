"""Pinned ModelOpt NVFP4 Muse Glimmer 1.5 30B text conversion.

The release has no quantized KV in its serving configuration. Do not confuse
the training QAT metadata with the serving W4A4 static calibration. The artifact
preserves that calibration, but native execution is a separate, qualified route.
"""

from __future__ import annotations

from collections.abc import Mapping
from math import prod
from pathlib import Path
import struct

import torch

from tools.artifact.formats import valid_positive_fp32_word
from .methods import import_encoded
from .model import Model, Parameter
from .muse_glimmer import (
    ARCHITECTURE, _SMALL_FILES as _BF16_FILES, _RESOURCES, _architecture_text_config, _checked_small_file,
    _load_resources, _set_text_groups, _text_specs, _verify_shards,
)
from .resources import strict_json
from .sources.logical import EncodedRows, LogicalSource
from .sources.modelopt import NVFP4_MUL_FORMAT, Nvfp4MatrixWords, nvfp4_values
from .sources.safetensors import SafetensorsSource, tensor_source

RECIPE = "muse_glimmer_1_5_nvfp4"
PRECISION = "nvfp4_modelopt"
SOURCE_REPO = "meta-models/Muse-Glimmer-1.5-30B-NVFP4"
SOURCE_REVISION = "10be8b0abc62ea899ac715f7d9ad29517b203604"

_SMALL_FILES = {
    **{name: _BF16_FILES[name] for name in _RESOURCES},
    "config.json": "9d3946613433099a0ef754071e75d04ffec69cc844d839bd2c91602bc9fa869e",
    "model.safetensors.index.json": "a2fa2095e1b2ee844f0f03075c9672191a03893433689fe7b1b77197707e309a",
    "hf_quant_config.json": "40ee23b2b9371dd31100261f0e070316a8b95f3e7675224fc7716bebe1fc87d8",
    "qat_quantization_spec.json": "aac15dad631f6ffce224498f9621789baa22209c10be31049cac835bb39d32bf",
}
_SHARDS = {
    "model-00001-of-00005.safetensors": (4453729620, "577b775ce43d7b3d25bc5e4ee0e7d816ec7ad5c0c9228e1381c6c8bb4c426ebc"),
    "model-00002-of-00005.safetensors": (4486716256, "902df414111bb503977d1f9b37543d4bd4e97790344dfe4729e61f0952cb383d"),
    "model-00003-of-00005.safetensors": (4486716240, "e7f1b594a42bf44e5777fd34736b5825ce87b7625dbc70d1577d95623d8dfddd"),
    "model-00004-of-00005.safetensors": (2243357852, "8d18a0b35eaf0d2d4a0cb6d1bc4a5b5642e4659ae7e1e5b275006110d1aa8b4b"),
    "model-00005-of-00005.safetensors": (1730909928, "331a47e37b049a1bc10e1c37bcc30ae8558046618ec048a491d5fac7f3fad32b"),
}
_MLP_ALGO = "NVFP4"
_A16_ALGO = "W4A16_NVFP4"
_RG16 = "nvfp4_rg16_v1"
_BLOCK_SCALE = "block_scale_k16_m128x4_v1"


def _is_mlp(logical: str) -> bool:
    return "/mlp/" in logical


def _is_text_source(name: str) -> bool:
    return name == "lm_head" or name.startswith(("model.language_model.", "lm_head."))


def _text_matrix_leaves(config: Mapping) -> dict[str, str]:
    return {source.removesuffix(".weight"): _MLP_ALGO if _is_mlp(logical) else _A16_ALGO
            for logical, source, shape, _ in _text_specs(config) if len(shape) == 2}


def text_config(config: Mapping) -> dict:
    result = _architecture_text_config(config, precision=PRECISION, revision=SOURCE_REVISION)
    policy = config.get("quantization_config")
    if (not isinstance(policy, dict) or policy.get("quant_method") != "modelopt"
            or policy.get("quant_algo") != "MIXED_PRECISION" or "kv_cache_quant_algo" not in policy
            or policy["kv_cache_quant_algo"] is not None):
        raise ValueError("Muse Glimmer NVFP4: expected the pinned ModelOpt serving config with unquantized KV")
    layers = policy.get("quantized_layers")
    if not isinstance(layers, dict):
        raise ValueError("Muse Glimmer NVFP4: quantized_layers is missing")
    expected = _text_matrix_leaves(result)
    text_layers = {name: fields for name, fields in layers.items() if _is_text_source(name)}
    if set(text_layers) != set(expected):
        raise ValueError("Muse Glimmer NVFP4: quantized text layer membership differs from the release")
    for name, wanted in expected.items():
        record = text_layers[name]
        if (not isinstance(record, dict) or record.keys() != {"quant_algo", "group_size"}
                or record["quant_algo"] != wanted or type(record["group_size"]) is not int or record["group_size"] != 16):
            raise ValueError(f"{name}: expected ModelOpt {wanted}, group size 16")
    return result


def _stored_signatures(config: Mapping):
    """Each required source tensor's exact shape and dtype (rank-0 versus [1] matters)."""
    result = {}
    for logical, name, shape, _ in _text_specs(config):
        if len(shape) == 1:
            result[name] = ("BF16", shape, 2)
            continue
        rows, k = shape
        leaf = name.removesuffix(".weight")
        scalar_shape = () if _is_mlp(logical) else (1,)
        result[name] = ("U8", (rows, k // 2), 1)
        result[leaf + ".weight_scale"] = ("F8_E4M3", (rows, k // 16), 1)
        result[leaf + ".weight_scale_2"] = ("F32", scalar_shape, 4)
        if _is_mlp(logical):
            result[leaf + ".input_scale"] = ("F32", (), 4)
    return result


def _fp32_scalar_word(base: SafetensorsSource, name: str) -> bytes:
    value = base.read_flat(name).reshape(1).view(torch.int32).item()
    word = int(value) & 0xFFFFFFFF
    if not valid_positive_fp32_word(word):
        raise ValueError(f"{name}: expected a positive finite FP32 scale")
    return struct.pack("<I", word)


def _source_matrix(base: SafetensorsSource, leaf: str, shape: tuple[int, int], *, calibrated: bool) -> LogicalSource:
    """Read bounded row spans, rather than re-reading the complete matrix for every tile."""
    n, k = shape
    if k % 16:
        raise ValueError(f"{leaf}: ModelOpt NVFP4 requires input width divisible by 16")
    multiplier = _fp32_scalar_word(base, leaf + ".weight_scale_2")
    activation_scale = _fp32_scalar_word(base, leaf + ".input_scale") if calibrated else None
    groups = k // 16

    def encoded(begin: int, end: int) -> EncodedRows:
        if not 0 <= begin < end <= n:
            raise ValueError(f"{leaf}: invalid encoded rows [{begin},{end})")
        codes = base.read_flat(leaf + ".weight", begin * (k // 2), end * (k // 2)).reshape(end - begin, k // 2)
        scales = base.read_flat(leaf + ".weight_scale", begin * groups, end * groups).view(torch.uint8)
        if bool((((scales & 0x80) != 0) | (scales == 0x7F)).any()):
            raise ValueError(f"{leaf}.weight_scale: expected nonnegative finite E4M3FN words")
        return EncodedRows(NVFP4_MUL_FORMAT, codes, scales.reshape(end - begin, groups), weight_multiplier=multiplier)

    def read(begin: int, end: int) -> torch.Tensor:
        if begin == end:
            return torch.empty(0, dtype=torch.float64)
        first, last = begin // k, -(-end // k)
        rows = encoded(first, last)
        factor = torch.tensor(struct.unpack("<f", multiplier)[0], dtype=torch.float32)
        values = nvfp4_values(Nvfp4MatrixWords(rows.codes, rows.scales, factor, None))
        return values.reshape(-1)[begin - first * k : end - first * k]

    return LogicalSource(
        shape, f"{base.path}:{leaf} ({NVFP4_MUL_FORMAT})", read, encoded,
        input_scale=(lambda: activation_scale) if activation_scale is not None else None,
    )


def _add_weights(model: Model, base: SafetensorsSource) -> None:
    config = model.config
    signatures = _stored_signatures(config)
    found = {name for name in base.weight_map if _is_text_source(name)}
    if signatures.keys() != found:
        raise ValueError(f"Muse Glimmer NVFP4 text tensor membership: missing {sorted(signatures.keys() - found)[:6]}, "
                         f"unexpected {sorted(found - signatures.keys())[:6]}")
    for name, (dtype, shape, word_bytes) in signatures.items():
        info = base.describe(name)
        if info.dtype != dtype or info.shape != shape or info.bytes != word_bytes * prod(shape):
            raise ValueError(f"{name}: expected {dtype} {shape}, got {info.dtype} {info.shape} ({info.bytes} B)")
    for logical, name, shape, use in _text_specs(config):
        if len(shape) == 2:
            source = _source_matrix(base, name.removesuffix(".weight"), shape, calibrated=_is_mlp(logical))
            format = NVFP4_MUL_FORMAT
        else:
            source = tensor_source(base, name, shape)
            format = "bf16"
        model.add(Parameter(logical, shape, source, inputs=(use,) if use else (), direct_format=format))
        model.required_formats[logical] = format
    _set_text_groups(model)


def _pinned_json(root: Path, name: str) -> dict:
    raw = _checked_small_file(root, name, files=_SMALL_FILES, revision=SOURCE_REVISION)
    return strict_json(raw, f"Muse Glimmer NVFP4 {name}", unique=True)


def build_model(base: SafetensorsSource) -> tuple[Model, dict]:
    config = text_config(base.config)
    root = Path(base.root)
    pinned_config = _pinned_json(root, "config.json")
    if pinned_config != base.config:
        raise ValueError("Muse Glimmer NVFP4: config changed after opening the source")
    hf = _pinned_json(root, "hf_quant_config.json")
    source_policy = {name: value for name, value in pinned_config["quantization_config"].items() if name != "quant_method"}
    if hf.get("producer") != {"name": "modelopt", "version": "0.39.0"} or hf.get("quantization") != source_policy:
        raise ValueError("Muse Glimmer NVFP4: ModelOpt serving policy metadata is inconsistent")
    # Preserve its identity only: the training quantization recipe is not a serving configuration.
    _pinned_json(root, "qat_quantization_spec.json")
    index = _pinned_json(root, "model.safetensors.index.json")
    if index.get("metadata", {}).get("total_size") != sum(length for length, _ in _SHARDS.values()):
        raise ValueError("Muse Glimmer NVFP4: index total must include SafeTensors framing")
    weight_map = index["weight_map"]
    if base.weight_map != {name: root / shard for name, shard in weight_map.items()}:
        raise ValueError("Muse Glimmer NVFP4: use the directory containing the pinned index")
    if set(weight_map.values()) != set(_SHARDS):
        raise ValueError("Muse Glimmer NVFP4: checkpoint shard names differ from the pinned release")
    text_shards = {shard for name, shard in weight_map.items() if _is_text_source(name)}
    # The official fifth shard owns only vision. Its LFS identity is attested by the
    # release manifest, but text-only import does not read it or claim verification.
    unused = _SHARDS.keys() - text_shards
    if unused != {"model-00005-of-00005.safetensors"}:
        raise ValueError("Muse Glimmer NVFP4: expected the final release shard to be vision-only")
    files = {name: {"sha256": digest} for name, digest in _SMALL_FILES.items()}
    files.update(_verify_shards(root, {name: pin for name, pin in _SHARDS.items() if name in text_shards}, SOURCE_REVISION))
    refs, contents, count, special = _load_resources(root, config)
    model = Model({"text": {"config": config, "resources": refs}}, resources=contents,
                  token_count=count, special_token_ids=special)
    _add_weights(model, base)
    provenance = {
        "repository": SOURCE_REPO, "revision": SOURCE_REVISION, "files": files,
        "excluded_unverified_shards": {
            name: {"size": _SHARDS[name][0], "sha256": _SHARDS[name][1], "reason": "vision-only"}
            for name in sorted(unused)
        },
        "transforms": ["bf16_norm_identity", "nvfp4_encoded_words", "qkvg_row_pack", "ffn_gate_up_row_pack"],
        "weight_scale_2": "fp32_multiplier",
        "mlp_input_scale": "fp32_static_modelopt",
        "source_kv_quant_algo": None,
    }
    return model, provenance


def configure_recipe(model, recipe, sources):
    if model.config.get("architectures") != [ARCHITECTURE] or model.config.get("weight_precision") != PRECISION:
        raise ValueError(f"{RECIPE} requires the pinned Muse Glimmer ModelOpt NVFP4 text release")
    # Do not silently split fused parents when the raw upstream coefficients disagree.
    for group in model.required_groups:
        recipe.group(group)
    for name, parameter in model.parameters.items():
        if parameter.direct_format != NVFP4_MUL_FORMAT or not name.startswith("text/"):
            continue
        is_head_or_embedding = name in ("text/token_embedding", "text/output_head")
        recipe.assign(
            name, format=NVFP4_MUL_FORMAT, layout=_RG16 if is_head_or_embedding else _BLOCK_SCALE,
            method=import_encoded, activation_policy="AllowA4" if _is_mlp(name) else "A16Only",
        )
