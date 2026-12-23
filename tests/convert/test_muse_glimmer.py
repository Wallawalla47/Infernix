"""Muse Glimmer's 8-bit recipe: converter dispatch, the stored codes and scales, kept BF16 words, grouped binding offsets."""

import hashlib
import json
from math import prod
import os
from pathlib import Path
import struct

import numpy as np
import pytest

from tools.artifact.codecs.row_split import decode_row_split_codes
from tools.artifact.reader import Artifact
from tools.artifact.schema import binding_parts
from tools.convert import muse_glimmer as m
from tools.convert.__main__ import main
from tools.convert.pipeline import convert
from tools.convert.recipe import Recipe
from tools.convert.sources.safetensors import SafetensorsSource


def _raw():
    return {
        "architectures": ["MuseGlimmerForConditionalGeneration"], "dtype": "bfloat16",
        "model_type": "muse_glimmer", "image_token_id": 200092, "video_token_id": 200091,
        "out_hidden_size": 6144, "projector_hidden_size": 4096, "projector_hidden_act": "gelu",
        "vision_config": {"model_type": "muse_glimmer_vision", "use_ij_pos_encoding": True,
                          "video_compression_ratio": 4, "patch_temporal": 2},
        "text_config": {
            "model_type": "muse_glimmer_text", "hidden_size": 6656, "intermediate_size": 19968, "vocab_size": 202048,
            "num_hidden_layers": 52, "num_attention_heads": 32, "num_key_value_heads": 2, "head_dim": 128,
            "layer_rope_theta": [500000.0, 500000.0, 500000.0, 0] * 13,
            "layer_types": ["sliding_attention", "sliding_attention", "sliding_attention", "full_attention"] * 13,
            "max_position_embeddings": 1048576, "sliding_window": 2048,
            "rms_norm_eps": 1e-5, "post_norm_eps": 1e-8, "qk_scale_factor": 3.87,
            "output_multiplier": 0.19611613513818404, "final_logit_softcapping": 20.0,
            "bos_token_id": 200000, "eos_token_id": 200001, "pad_token_id": 200018,
            "rope_parameters": {"rope_theta": 500000.0, "rope_type": "default"},
            "tie_word_embeddings": False, "use_cache": True, "attention_dropout": 0.0, "attention_bias": False,
            "hidden_activation": "silu", "initializer_range": 0.02,
        },
    }


def test_full_geometry_census_and_release_config():
    conf = m.text_config(_raw())
    assert conf["architectures"] == ["MuseGlimmerForConditionalGeneration"]
    assert conf["schema_version"] == 1
    assert conf["weight_precision"] == "q8_g128_fp16"
    assert m.SOURCE_REVISION == conf["source_revision"]
    assert "initializer_range" not in conf
    specs = tuple(m._text_specs(conf))
    assert len(specs) == 627
    assert len({logical for logical, _, _, _ in specs}) == 627
    assert len({source for _, source, _, _ in specs}) == 627
    # Independent release metadata totals and selected tensor shapes.
    assert sum(2 * prod(shape) for _, _, shape, _ in specs) == 55_709_561_856
    params = {n: (shape, use) for n, _, shape, use in specs}
    assert params["text/layers/51/attention/query"] == ((4096, 6656), "text/layers/51/attention_input")
    assert params["text/layers/51/attention/key"][0] == (256, 6656)
    assert params["text/layers/51/mlp/down"] == ((6656, 19968), "text/layers/51/mlp_activated")
    assert params["text/output_head"] == ((202048, 6656), "text/final_hidden")
    assert params["text/token_embedding"] == ((202048, 6656), None)


@pytest.mark.parametrize("mutate", [
    lambda c: c["text_config"]["layer_types"].__setitem__(3, "sliding_attention"),
    lambda c: c["text_config"]["layer_rope_theta"].__setitem__(3, False),
    lambda c: c["text_config"].update(num_key_value_heads=True),
    lambda c: c["text_config"].update(sliding_window=2049),
    lambda c: c["text_config"].update(post_norm_eps=1e-5),
    lambda c: c["vision_config"].update(video_compression_ratio=1),
    lambda c: c.update(quantization_config={}),
    lambda c: c.update(dtype="float16"),
])
def test_release_refuses_shape_precision_and_policy_drift(mutate):
    source = _raw()
    mutate(source)
    assert m.is_muse_glimmer(source)
    with pytest.raises(ValueError, match="Muse Glimmer"):
        m.text_config(source)


def test_public_converter_rejects_wrong_recipe_components_and_version(tmp_path):
    source = tmp_path / "source"
    source.mkdir()
    raw = _raw()
    config_path = source / "config.json"
    config_path.write_text(json.dumps(raw), encoding="utf-8")
    output = tmp_path / "nonexistent.infernix"
    args = ["--model", str(source), "--out", str(output), "--device", "cpu"]
    refusal = "Muse Glimmer converts its pinned ModelOpt NVFP4 release .* BF16 release to 8 bits"
    with pytest.raises(ValueError, match=refusal):
        main([*args, "--recipe", "inkling2_mini"])
    with pytest.raises(ValueError, match="pinned index"):
        main([*args, "--recipe", m.RECIPE])
    (source / "model.safetensors.index.json").write_text('{"weight_map":{}}', encoding="utf-8")
    with pytest.raises(ValueError, match=refusal):
        main([*args, "--recipe", m.RECIPE, "--components", "text,vision"])  # the tower's own source is missing
    with pytest.raises(ValueError, match=refusal):
        main([*args, "--recipe", m.RECIPE, "--override", "untrusted-config.py"])
    raw["text_config"]["num_hidden_layers"] = 51
    config_path.write_text(json.dumps(raw), encoding="utf-8")
    with pytest.raises(ValueError, match="text_config.num_hidden_layers"):
        main([*args, "--recipe", m.RECIPE])
    assert not output.exists()


def _weights(root: Path, config: dict, *, mutant: str | None = None):
    """Write a tiny synthetic BF16 shard with independent emitter and known signed zero words."""
    expected = {}
    header = {}
    payload = bytearray()
    for i, (logical, stored, shape, _) in enumerate(m._text_specs(config)):
        if mutant == "missing" and i == 5:
            continue
        if mutant == "unexpected" and i == 5:
            stored += ".unexpected_scale"
        count = prod(shape)
        words = [0x8000] + [0x3D00 + ((i * 17 + j) % 383) for j in range(count - 1)]
        data = struct.pack("<" + "H" * count, *words)
        expected[logical] = data
        header[stored] = {"shape": list(shape), "dtype": "F16" if mutant == "dtype" and i == 5 else "BF16",
                          "data_offsets": [len(payload), len(payload) + len(data)]}
        payload.extend(data)
    header_bytes = json.dumps(header, separators=(",", ":")).encode()
    header_bytes += b" " * (-len(header_bytes) % 8)
    (root / "model.safetensors").write_bytes(struct.pack("<Q", len(header_bytes)) + header_bytes + payload)
    return expected


def _tiny_config():
    return {
        **m.text_config(_raw()), "hidden_size": 8, "intermediate_size": 12, "vocab_size": 6,
        "num_hidden_layers": 1, "num_attention_heads": 4, "num_key_value_heads": 2, "head_dim": 2,
    }


def _reference_codes(words: bytes, rows: int, k: int):
    """The absmax codes and FP16 scales of BF16 rows, a group of 128 (here one padded group a row), in FP64."""
    values = np.frombuffer(np.frombuffer(words, "<u2").astype("<u4").__lshift__(16).tobytes(), "<f4").astype(np.float64).reshape(rows, k)
    scales = (np.abs(values).max(axis=1) / 127).astype(np.float16)
    return np.rint(values / scales.astype(np.float64)[:, None]).astype(np.int8), scales


def test_writer_quantizes_the_matrices_and_keeps_the_embedding_and_norms(tmp_path):
    config = _tiny_config()
    words = _weights(tmp_path, config)
    path = tmp_path / "muse.infernix"
    with SafetensorsSource(tmp_path) as source:
        model = m.Model({"text": {"config": config}})
        m._add_weights(model, source)
        recipe = Recipe(model)
        m.configure_recipe(model, recipe, {"base": source})
        convert(model, recipe, path, device="cpu", rows_per_chunk=3)
    with Artifact(path) as artifact:
        assert set(artifact.directory.components) == {"text"}
        assert artifact.directory.components["text"]["config"]["weight_precision"] == "q8_g128_fp16"
        shapes = {logical: shape for logical, _, shape, _ in m._text_specs(config)}
        assert words.keys() == artifact.directory.bindings.keys()
        decoded = {}
        for logical, binding in artifact.directory.bindings.items():
            parts = binding_parts(binding, artifact.by_id)
            assert len(parts) == 1
            parent, begin, end = parts[0]
            spec = artifact.by_id[parent]
            shape = shapes[logical]
            if len(shape) == 1 or logical == "text/token_embedding":
                assert (spec.format, spec.layout) == ("bf16", "contiguous_le_v1")
                assert artifact.read_object(parent)[2 * begin : 2 * end] == words[logical]
            else:
                assert (spec.format, spec.layout) == ("q8_g128_fp16", "row_split_k128_v1")
                n, k = shape
                stored_scales, stored = decode_row_split_codes(artifact.read_object(parent), spec.format, tuple(spec.shape))
                first = begin // k
                codes, scales = _reference_codes(words[logical], n, k)
                assert np.array_equal(stored[first : first + n, 0, :k].numpy(), codes) and not stored[:, 0, k:].any()
                assert np.array_equal(stored_scales[first : first + n, 0].numpy(), scales)
            decoded[logical] = parent, begin, end
        prefix = "text/layers/0/"
        qkv = [decoded[prefix + "attention/" + role] for role in ("query", "key", "value", "gate")]
        assert len({parent for parent, _, _ in qkv}) == 1
        assert tuple(artifact.by_id[qkv[0][0]].shape) == (24, 8)
        assert [(begin, end) for _, begin, end in qkv] == [(0, 64), (64, 96), (96, 128), (128, 192)]
        gate, up = [decoded[prefix + "mlp/" + role] for role in ("gate", "up")]
        assert gate[0] == up[0] and tuple(artifact.by_id[gate[0]].shape) == (24, 8)
        assert gate[1:] == (0, 96) and up[1:] == (96, 192)
        assert all(u["activation_policy"] == "AllowA8" for u in artifact.directory.uses)
        assert "object" in artifact.directory.bindings["text/token_embedding"]
        assert "object" in artifact.directory.bindings["text/output_head"]


def test_public_cli_converts_synthetic_pinned_release_and_reopens(tmp_path, monkeypatch):
    # Exercise the actual dispatch, source verifier, conversion and report paths with small bytes.
    # The independent release-census and resource tests above use the real geometry and tokenizer.
    raw = _raw()
    reduced = {key: _tiny_config()[key] for key in (
        "hidden_size", "intermediate_size", "vocab_size", "num_hidden_layers",
        "num_attention_heads", "num_key_value_heads", "head_dim",
    )}
    raw["text_config"].update(reduced)
    monkeypatch.setattr(m, "_FIELDS", {**m._FIELDS, **reduced})
    root = tmp_path / "pinned"
    root.mkdir()
    config = m.text_config(raw)
    words = _weights(root, config)
    name = "model-00001-of-00012.safetensors"
    shard = root / name
    (root / "model.safetensors").rename(shard)
    source_names = [stored for _, stored, _, _ in m._text_specs(config)]
    config_bytes = json.dumps(raw).encode()
    index_bytes = json.dumps({"weight_map": dict.fromkeys(source_names, name)}).encode()
    (root / "config.json").write_bytes(config_bytes)
    (root / "model.safetensors.index.json").write_bytes(index_bytes)
    metadata = {"config.json": config_bytes, "model.safetensors.index.json": index_bytes}
    monkeypatch.setattr(m, "_SMALL_FILES", {key: hashlib.sha256(value).hexdigest() for key, value in metadata.items()})
    monkeypatch.setattr(m, "_SHARDS", ((shard.stat().st_size, hashlib.sha256(shard.read_bytes()).hexdigest()),))
    monkeypatch.setattr(m, "_load_resources", lambda root, config: ({}, {}, config["vocab_size"], ()))
    out = tmp_path / "muse.infernix"
    main(["--model", str(root), "--out", str(out), "--recipe", m.RECIPE, "--rows-per-chunk", "3"])
    with Artifact(out) as artifact:
        embedding, begin, end = binding_parts(artifact.directory.bindings["text/token_embedding"], artifact.by_id)[0]
        assert artifact.read_object(embedding)[2 * begin : 2 * end] == words["text/token_embedding"]
    report = json.loads((tmp_path / "muse.infernix.conversion.json").read_bytes())
    assert report["device"] == "cpu"
    assert report["provenance"]["sources"]["base"]["files"][name]["size"] == shard.stat().st_size
    assert report["provenance"]["sources"]["base"]["revision"] == m.SOURCE_REVISION


@pytest.mark.parametrize("mutation,pattern", [("missing", "membership"), ("unexpected", "membership"),
                                               ("dtype", "expected BF16")])
def test_source_header_contract(mutation, pattern, tmp_path):
    config = _tiny_config()
    _weights(tmp_path, config, mutant=mutation)
    with SafetensorsSource(tmp_path) as source, pytest.raises(ValueError, match=pattern):
        m._add_weights(m.Model({"text": {"config": config}}), source)


def test_integrity_check_rejects_same_size_changed_payload(tmp_path, monkeypatch):
    value = struct.pack("<Q", 8) + b"{}      " + b"small pinned test identity"
    path = tmp_path / "model-00001-of-00012.safetensors"
    path.write_bytes(value)
    monkeypatch.setattr(m, "_SHARDS", ((len(value), hashlib.sha256(value).hexdigest()),))
    result = m.verify_shards_and_provenance(tmp_path)
    assert result["revision"] == m.SOURCE_REVISION
    assert result["files"][path.name]["size"] == len(value)
    path.write_bytes(value[:-1] + bytes([value[-1] ^ 1]))
    with pytest.raises(ValueError, match="SHA-256"):
        m.verify_shards_and_provenance(tmp_path)


def test_pinned_frontend_resources_if_available():
    override = os.environ.get("INFERNIX_TEST_MUSE_RELEASE_METADATA")
    if not override:
        pytest.skip("set INFERNIX_TEST_MUSE_RELEASE_METADATA to the unmodified pinned metadata directory")
    root = Path(override)
    raw = json.loads((root / "config.json").read_bytes())
    config = m.text_config(raw)
    refs, payload, count, special = m._load_resources(root, config)
    assert count == 202048 and len(special) == 2048
    assert all(payload[ref] == (root / role).read_bytes() for role, ref in refs.items())
