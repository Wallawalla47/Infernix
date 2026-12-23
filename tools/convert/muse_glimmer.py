"""Muse Glimmer 1.5 30B with 8-bit text weights, quantized from Meta's pinned BF16 release.

Every text matrix is stored as signed bytes with one FP16 scale per 128 inputs (q8_g128_fp16, absmax scales); the token
embedding and the norms keep their BF16 words. The vision tower and the DFlash2 drafter come from Meta's NVFP4 releases
(muse_glimmer_vision.py, muse_glimmer_assistant.py). Other modules use this one's checks of the shared release files.
"""

from __future__ import annotations

from collections.abc import Mapping
import hashlib
from math import prod
import os
import struct
from pathlib import Path

from .methods import grouped_absmax
from .model import Model, Parameter
from .resources import strict_json, token_domain
from .sources.safetensors import SafetensorsSource, tensor_source


ARCHITECTURE = "MuseGlimmerForConditionalGeneration"
MODEL_TYPE = "muse_glimmer"
TEXT_TYPE = "muse_glimmer_text"
RECIPE = "muse_glimmer_1_5_int8"
PRECISION = "q8_g128_fp16"  # weight_precision: the text matrices' format
SOURCE_REPO = "meta-models/Muse-Glimmer-1.5-30B"
SOURCE_REVISION = "4bc2b4050e6e7ea0d989131dbe55d7eb5b1a72aa"
SCHEMA_VERSION = 1

# SHA-256 of the release's original files, not of a rewritten local snapshot.
_SMALL_FILES = {
    "config.json": "31b40c168a3f00c9ad4c4c480733b3329a11223fdd50b95d286350b3098cb30e",
    "model.safetensors.index.json": "4f2dfe74a36e18dc6ce8f2a45e9c44eb4bd513d689a37c0c17c0385add651780",
    "tokenizer.json": "c9dbee66967b58f31a7c27f723c3760da3526ccd0427578e8905b0abb0031c4d",
    "tokenizer_config.json": "69a5398d64dd4b539c8dda2cd66a36397950241d6846acd3e24c75ef3586137f",
    "chat_template.jinja": "ea996e9c9830d740c1527fbd51a3dd88ef2633bbfce9a6e969b2d617af5f5be3",
    "generation_config.json": "2d4f50d0d337945659503d0f6398e624cb38b7d43f9efb61272dac9851c6cff9",
}
_RESOURCES = ("tokenizer.json", "tokenizer_config.json", "chat_template.jinja", "generation_config.json")
# Hugging Face LFS lengths and content digests at SOURCE_REVISION (including SafeTensors framing).
_SHARDS = (
    (2689663104, "92cbecd24438599fc8600ded73eb185ed89abc1dc4fb92d8613cbc9ae98bdcb9"),
    (5157085800, "ad167f48c44a5a82a9e4202f9ec31aa5f6f8a98c8a786f660bfc99e717a2b044"),
    (5275714584, "5adc0fc5668e126c84e222d1b317d7a1a4000bc1c25a2b5d70a96d51574a5cdf"),
    (5105266576, "eacf17a529b17c5ebfd9b5c7b9811970406bb9b7aace5cc0527de08dbca06223"),
    (5105266600, "d8b455f4ab64a11e553226bdfd093a595c17c7c882a02e2de98601aa6d152e39"),
    (5275714656, "c3e1a6c1c05831d0a19ecf19bac071d87937295b3c6cd0cdb46a283ca809d5e8"),
    (5105266600, "cb1b66d828c1e299b1726532997c6b18efcb9aeeb449c58ad6e1560559a48ee8"),
    (5105266600, "6439f7f1a08e990aeecea3b52ae5e90d6ee3e3d55a97d46f0a10272dfa904fdf"),
    (5275714656, "33a78917ab1bc81f583bf663fb4f2c70f05b0159f75134b27c43bf3dd75bbdd7"),
    (5105266600, "e894e20ca66d8c5af47f05e52884ce558fae2b165b73d3b7734a72794e78af34"),
    (5105266600, "97d7399778057b6d313c45b1603c43e6ca27cdc3259c0496c136d56f56557105"),
    (5247940376, "afabe749552c201b438c6a9a8d2fddfb5a7cddee03195f4907df1b6ed2eeb43a"),
)
_FIELDS = {
    "attention_bias": False,
    "attention_dropout": 0.0,
    "bos_token_id": 200000,
    "eos_token_id": 200001,
    "final_logit_softcapping": 20.0,
    "head_dim": 128,
    "hidden_activation": "silu",
    "hidden_size": 6656,
    "intermediate_size": 19968,
    "layer_rope_theta": [500000.0, 500000.0, 500000.0, 0] * 13,
    "layer_types": ["sliding_attention", "sliding_attention", "sliding_attention", "full_attention"] * 13,
    "max_position_embeddings": 1048576,
    "model_type": TEXT_TYPE,
    "num_attention_heads": 32,
    "num_hidden_layers": 52,
    "num_key_value_heads": 2,
    "output_multiplier": 0.19611613513818404,
    "pad_token_id": 200018,
    "post_norm_eps": 1e-8,
    "qk_scale_factor": 3.87,
    "rms_norm_eps": 1e-5,
    "rope_parameters": {"rope_theta": 500000.0, "rope_type": "default"},
    "sliding_window": 2048,
    "tie_word_embeddings": False,
    "use_cache": True,
    "vocab_size": 202048,
}


def is_muse_glimmer(config: Mapping) -> bool:
    """Claim Muse-family inputs, including wrong versions, so none fall through to Qwen."""
    architectures = config.get("architectures", ())
    text = config.get("text_config")
    return (
        config.get("model_type") in (MODEL_TYPE, TEXT_TYPE)
        or (isinstance(architectures, (list, tuple)) and ARCHITECTURE in architectures)
        or (isinstance(text, Mapping) and text.get("model_type") == TEXT_TYPE)
    )


def _same_type_value(value, wanted) -> bool:
    if type(wanted) is float:
        return type(value) in (float, int) and value == wanted
    if type(wanted) is list:
        return type(value) is list and len(value) == len(wanted) and all(
            _same_type_value(v, w) for v, w in zip(value, wanted)
        )
    if type(wanted) is dict:
        return type(value) is dict and value.keys() == wanted.keys() and all(
            _same_type_value(value[k], w) for k, w in wanted.items()
        )
    return type(value) is type(wanted) and value == wanted


def text_config(config: Mapping) -> dict:
    if "quantization_config" in config:
        raise ValueError("Muse Glimmer: expected BF16, not a quantized release")
    return _architecture_text_config(config, precision=PRECISION, revision=SOURCE_REVISION)


def _architecture_text_config(config: Mapping, *, precision: str, revision: str) -> dict:
    if (
        config.get("architectures") != [ARCHITECTURE]
        or config.get("model_type") != MODEL_TYPE
        or config.get("dtype") != "bfloat16"
    ):
        raise ValueError("Muse Glimmer: expected the pinned 1.5 30B conditional-generation architecture")
    for key, wanted in (("image_token_id", 200092), ("video_token_id", 200091),
                        ("out_hidden_size", 6144), ("projector_hidden_act", "gelu"), ("projector_hidden_size", 4096)):
        if not _same_type_value(config.get(key), wanted):
            raise ValueError(f"Muse Glimmer: incompatible release field {key}")
    vision = config.get("vision_config")
    if not isinstance(vision, Mapping) or not all(
        _same_type_value(vision.get(key), value)
        for key, value in (("model_type", "muse_glimmer_vision"), ("use_ij_pos_encoding", True),
                           ("video_compression_ratio", 4), ("patch_temporal", 2))
    ):
        raise ValueError("Muse Glimmer: incompatible 1.5 media release signature")
    raw = config.get("text_config")
    if not isinstance(raw, Mapping):
        raise ValueError("Muse Glimmer: text_config is missing")
    if set(raw) != {*_FIELDS, "initializer_range"}:
        raise ValueError("Muse Glimmer: unexpected text_config fields")
    for key, wanted in _FIELDS.items():
        if not _same_type_value(raw.get(key), wanted):
            raise ValueError(f"Muse Glimmer: expected 1.5 text_config.{key} = {wanted!r}")
    return {
        **{key: raw[key] for key in _FIELDS},
        "architectures": [ARCHITECTURE],
        "schema_version": SCHEMA_VERSION,
        "weight_precision": precision,
        "source_revision": revision,
    }


def _checked_small_file(root: Path, name: str, *,
                        files: Mapping | None = None, revision: str = SOURCE_REVISION) -> bytes:
    path = root / name
    # More than the 28 MB pinned tokenizer is never needed. Read one extra byte to reject grossly
    # oversized stand-ins without allocating their stated size.
    limit = 32 * 1024 * 1024 if name == "tokenizer.json" else 512 * 1024
    with path.open("rb") as source:
        value = source.read(limit + 1)
    pins = _SMALL_FILES if files is None else files
    if len(value) > limit or hashlib.sha256(value).hexdigest() != pins[name]:
        raise ValueError(f"{path}: does not match pinned Muse Glimmer {revision}; "
                         "download the original file (not a Git LFS pointer)")
    return value


def _load_resources(root: Path, config: Mapping):
    refs = {role: f"resource/text/{role}" for role in _RESOURCES}
    contents = {refs[role]: _checked_small_file(root, role) for role in refs}
    tokenizer = strict_json(contents[refs["tokenizer.json"]], "Muse tokenizer.json", unique=True)
    tokenizer_cfg = strict_json(contents[refs["tokenizer_config.json"]], "Muse tokenizer_config.json", unique=True)
    generation = strict_json(contents[refs["generation_config.json"]], "Muse generation_config.json", unique=True)
    # The pinned tokenizer has TemplateProcessing for BOS and ignore_merges=true, and its
    # sidecar lacks added_tokens_decoder. The Qwen resource path would either reject that
    # TemplateProcessing or rewrite these frontend semantics. Preserve every byte instead.
    count, special = token_domain(tokenizer, tokenizer_cfg, config["vocab_size"])
    if count != config["vocab_size"] or special != tuple(range(200000, count)):
        raise ValueError("Muse Glimmer: the native BPE and reserved token domains differ from the release")
    if (
        generation.get("bos_token_id") != config["bos_token_id"]
        or generation.get("eos_token_id") != [200001, 200008]
        or generation.get("pad_token_id") != config["pad_token_id"]
    ):
        raise ValueError("Muse Glimmer: generation resource has incompatible token IDs")
    return refs, contents, count, special


def _text_specs(config: Mapping):
    """Exact logical names and [output,input] shapes. Each tuple ends with its one Use or None."""
    h, vocab, intermediate = (config[k] for k in ("hidden_size", "vocab_size", "intermediate_size"))
    q = config["num_attention_heads"] * config["head_dim"]
    kv = config["num_key_value_heads"] * config["head_dim"]
    prefix = "model.language_model."
    yield "text/token_embedding", prefix + "embed_tokens.weight", (vocab, h), None
    yield "text/output_head", "lm_head.weight", (vocab, h), "text/final_hidden"
    yield "text/final_norm", prefix + "norm.weight", (h,), None
    for i in range(config["num_hidden_layers"]):
        p, source = f"text/layers/{i}/", f"{prefix}layers.{i}."
        for logical, leaf in (("attention_norm", "input_layernorm"), ("post_attention_norm", "post_attention_layernorm"),
                              ("mlp_norm", "pre_feedforward_layernorm"), ("post_mlp_norm", "post_feedforward_layernorm")):
            yield p + logical, source + leaf + ".weight", (h,), None
        for role, leaf, shape, use in (
            ("query", "q_proj", (q, h), "attention_input"),
            ("key", "k_proj", (kv, h), "attention_input"),
            ("value", "v_proj", (kv, h), "attention_input"),
            ("gate", "gate_proj", (q, h), "attention_input"),
            ("output", "o_proj", (h, q), "attention_context"),
        ):
            yield p + "attention/" + role, source + "self_attn." + leaf + ".weight", shape, p + use
        for role, shape, use in (
            ("gate", (intermediate, h), "mlp_input"), ("up", (intermediate, h), "mlp_input"),
            ("down", (h, intermediate), "mlp_activated"),
        ):
            yield p + "mlp/" + role, f"{source}mlp.{role}_proj.weight", shape, p + use


def _quantized(logical: str, shape: tuple[int, ...]) -> bool:
    """The embedding stays BF16: a token reads one row of it, from RAM, so its precision costs neither time nor VRAM."""
    return len(shape) == 2 and logical != "text/token_embedding"


def _add_weights(model: Model, base: SafetensorsSource) -> None:
    config = model.config
    specs = tuple(_text_specs(config))
    expected = {name for _, name, _, _ in specs}
    found = {name for name in base.weight_map if name.startswith(("model.language_model.", "lm_head."))}
    if expected != found:
        raise ValueError(f"Muse Glimmer text tensor membership: missing {sorted(expected - found)[:6]}, "
                         f"unexpected {sorted(found - expected)[:6]}")
    for logical, name, shape, use in specs:
        info = base.describe(name)
        if info.dtype != "BF16" or info.shape != shape or info.bytes != 2 * prod(shape):
            raise ValueError(f"{name}: expected BF16 {shape}, got {info.dtype} {info.shape} ({info.bytes} B)")
        model.add(Parameter(logical, shape, tensor_source(base, name, shape), inputs=(use,) if use else ()))
        model.required_formats[logical] = PRECISION if _quantized(logical, shape) else "bf16"
    _set_text_groups(model)


def _set_text_groups(model: Model) -> None:
    for i in range(model.config["num_hidden_layers"]):
        p = f"text/layers/{i}/"
        groups = (
            tuple(p + "attention/" + role for role in ("query", "key", "value", "gate")),
            tuple(p + "mlp/" + role for role in ("gate", "up")),
        )
        model.packing_groups.extend(groups)
        model.required_groups.extend(groups)


def build_model(base: SafetensorsSource) -> tuple[Model, dict]:
    """Validate the pinned release, then bind its text component and return its provenance."""
    config = text_config(base.config)
    root = Path(base.root)
    pinned_cfg = strict_json(_checked_small_file(root, "config.json"), "Muse config.json", unique=True)
    if pinned_cfg != base.config:
        raise ValueError("Muse Glimmer: config changed after opening the source")
    pinned_index = strict_json(_checked_small_file(root, "model.safetensors.index.json"), "Muse index", unique=True)
    if base.weight_map != {name: root / shard for name, shard in pinned_index["weight_map"].items()}:
        raise ValueError("Muse Glimmer: use the directory for the intact pinned checkpoint")
    refs, contents, count, special = _load_resources(root, config)
    model = Model({"text": {"config": config, "resources": refs}}, resources=contents,
                  token_count=count, special_token_ids=special)
    # Never hand an unverified header to the general SafeTensors reader, which accepts larger
    # headers for other model families. Every selected text tensor is read from a pinned shard.
    provenance = verify_shards_and_provenance(root)
    _add_weights(model, base)
    return model, provenance


def _shard_name(index: int) -> str:
    return f"model-{index:05d}-of-00012.safetensors"


def _identity(info: os.stat_result) -> tuple[int, int, int, int]:
    return (info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns)


def verify_shards_and_provenance(root: Path) -> dict:
    """Check pinned LFS content with bounded memory before conversion publishes any output."""
    files = {name: {"sha256": digest} for name, digest in _SMALL_FILES.items()}
    pinned_shards = {_shard_name(index): pin for index, pin in enumerate(_SHARDS, 1)}
    files.update(_verify_shards(root, pinned_shards, SOURCE_REVISION))
    return {"repository": SOURCE_REPO, "revision": SOURCE_REVISION, "files": files,
            "transforms": ["bf16_embedding_and_norm_identity", "q8_g128_absmax", "qkvg_row_pack", "ffn_gate_up_row_pack"]}


def _verify_shards(root: Path, pins: Mapping[str, tuple[int, str]], revision: str) -> dict:
    files = {}
    for name, (size, wanted) in pins.items():
        path = root / name
        with path.open("rb") as stream:
            before = os.fstat(stream.fileno())
            if before.st_size != size:
                raise ValueError(f"{path}: expected the complete {size}-byte release shard, found {before.st_size}")
            prefix = stream.read(8)
            if len(prefix) != 8 or not 0 < struct.unpack("<Q", prefix)[0] <= min(size - 8, 1024 * 1024):
                raise ValueError(f"{path}: invalid bounded SafeTensors header for the pinned Muse release")
            stream.seek(0)
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
            if _identity(os.fstat(stream.fileno())) != _identity(before) or _identity(path.stat()) != _identity(before):
                raise ValueError(f"{path}: source shard changed during digest verification")
        if digest != wanted:
            raise ValueError(f"{path}: source shard SHA-256 does not match Muse Glimmer {revision}")
        files[name] = {"sha256": digest, "size": size}
    return files


def configure_recipe(model, recipe, sources):
    """The text's formats. Its Uses permit 8-bit activations, which only --a8-activations runs, in prompts."""
    if model.config.get("architectures") != [ARCHITECTURE] or model.config.get("weight_precision") != PRECISION:
        raise ValueError(f"{RECIPE} requires the pinned Muse Glimmer 1.5 30B BF16 release")
    for group in model.required_groups:
        recipe.group(group)
    for name, parameter in model.parameters.items():
        if name.startswith("text/") and _quantized(name, parameter.shape):
            recipe.assign(name, format=PRECISION, layout="row_split_k128_v1", method=grouped_absmax, activation_policy="AllowA8")
