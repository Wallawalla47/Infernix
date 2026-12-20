"""Pinned ModelOpt serving payloads, scale policies and production CLI dispatch."""

import hashlib
import json
from math import prod
import os
from pathlib import Path
import struct

import pytest

from tests.convert.test_muse_glimmer import _raw
from tools.artifact.codecs.nvfp4 import decode_nvfp4_words
from tools.artifact.codecs.nvfp4_expert import decode_nvfp4_rg16_words
from tools.artifact.reader import Artifact
from tools.artifact.schema import binding_parts
from tools.convert import muse_glimmer as m, muse_glimmer_nvfp4 as n
from tools.convert.__main__ import main
from tools.convert.recipe import Recipe
from tools.convert.sources.safetensors import SafetensorsSource


_TEXT_SHARD = "model-00001-of-00005.safetensors"
_VISION_SHARD = "model-00005-of-00005.safetensors"
_GATE_SCALE = struct.pack("<I", 0x3D99999B)
_DOWN_SCALE = struct.pack("<I", 0x3B777773)
_FUSED_W = struct.pack("<I", 0x3F8C3337)
_DOWN_W = struct.pack("<I", 0x3E977775)


def _config(monkeypatch=None):
    raw = _raw()
    if monkeypatch is not None:
        reduced = {"hidden_size": 128, "intermediate_size": 128, "vocab_size": 48,
                   "num_hidden_layers": 1, "num_attention_heads": 4, "num_key_value_heads": 2,
                   "head_dim": 32, "layer_types": ["full_attention"], "layer_rope_theta": [0]}
        raw["text_config"].update(reduced)
        monkeypatch.setattr(m, "_FIELDS", {**m._FIELDS, **reduced})
    layers = {stored.removesuffix(".weight"): {"quant_algo": "NVFP4" if "/mlp/" in logical else "W4A16_NVFP4",
                                             "group_size": 16}
              for logical, stored, shape, _ in m._text_specs(raw["text_config"]) if len(shape) == 2}
    raw["quantization_config"] = {
        "quant_method": "modelopt", "quant_algo": "MIXED_PRECISION", "kv_cache_quant_algo": None,
        "exclude_modules": ["model.vision_tower.patch_embedder.patch_embedding"], "quantized_layers": layers,
    }
    return raw


def _fixture(root, monkeypatch, *, mutation=None):
    raw = _config(monkeypatch)
    config = n.text_config(raw)
    signatures = n._stored_signatures(config)
    header, words = {}, {}
    payload = bytearray()
    for i, (stored, (dtype, shape, word_bytes)) in enumerate(signatures.items()):
        count = prod(shape)
        if stored.endswith(".input_scale"):
            data = _DOWN_SCALE if ".down_proj." in stored else _GATE_SCALE
            if mutation == "separate_gate_calibration" and ".up_proj." in stored:
                data = _DOWN_SCALE
            if mutation == "wrong_scalar_rank" and ".up_proj." in stored:
                shape = (1,)
        elif stored.endswith(".weight_scale_2"):
            data = _DOWN_W if ".down_proj." in stored else _FUSED_W
            if mutation == "negative_multiplier" and ".q_proj." in stored:
                data = struct.pack("<f", -1.0)
            if mutation == "different_qkv_multiplier" and ".v_proj." in stored:
                data = _DOWN_W
        elif dtype == "BF16":
            data = struct.pack("<" + "H" * count, 0x8000, *[0x3F81] * (count - 1))
        else:
            upper = 0x7F if dtype == "F8_E4M3" else 256
            data = bytes((i * 31 + j * 7) % upper for j in range(count))
            if mutation == "block_nan" and stored.endswith("o_proj.weight_scale"):
                # Mutate the end, which the initial first-row probe won't see.
                data = data[:-1] + b"\x7f"
        assert len(data) == word_bytes * count
        header[stored] = {"shape": list(shape), "dtype": dtype, "data_offsets": [len(payload), len(payload) + len(data)]}
        words[stored] = data
        payload.extend(data)
    h = json.dumps(header, separators=(",", ":")).encode()
    h += b" " * (-len(h) % 8)
    shard = struct.pack("<Q", len(h)) + h + payload
    (root / _TEXT_SHARD).write_bytes(shard)
    text_map = dict.fromkeys(header, _TEXT_SHARD)
    hf = {"producer": {"name": "modelopt", "version": "0.39.0"},
          "quantization": {k: v for k, v in raw["quantization_config"].items() if k != "quant_method"}}
    small = {
        "config.json": raw,
        "model.safetensors.index.json": {
            "metadata": {"total_size": len(shard) + 123},
            "weight_map": {**text_map, "model.vision_tower.test.weight": _VISION_SHARD},
        },
        "hf_quant_config.json": hf,
        "qat_quantization_spec.json": {},
    }
    small_pins = {}
    for name, value in small.items():
        data = json.dumps(value).encode()
        (root / name).write_bytes(data)
        small_pins[name] = hashlib.sha256(data).hexdigest()
    monkeypatch.setattr(n, "_SMALL_FILES", small_pins)
    monkeypatch.setattr(n, "_SHARDS", {_TEXT_SHARD: (len(shard), hashlib.sha256(shard).hexdigest()),
                                      _VISION_SHARD: (123, "0" * 64)})
    monkeypatch.setattr(n, "_load_resources", lambda root, config: ({}, {}, config["vocab_size"], ()))
    return config, words


def _stored_matrix_data(artifact, parameter):
    parent, begin, end = binding_parts(artifact.directory.bindings[parameter], artifact.by_id)[0]
    spec = artifact.by_id[parent]
    payload = artifact.read_object(parent)
    if spec.layout == "block_scale_k16_m128x4_v1":
        codes, scales, factor = decode_nvfp4_words(payload, spec.shape)
    else:
        assert spec.layout == "nvfp4_rg16_v1"
        data = decode_nvfp4_rg16_words(payload, spec.shape)
        codes, scales, factor = data["codes"], data["scales"], data["multiplier"]
    k = spec.shape[1]
    assert begin % k == end % k == 0
    return (
        parent, tuple(spec.shape), codes[begin // k : end // k].numpy().tobytes(),
        scales[begin // k : end // k].numpy().tobytes(), factor.reshape(1).numpy().tobytes(), spec.format,
    )


def test_nvfp4_cli_preserves_words_and_exports_calibration_per_use(tmp_path, monkeypatch):
    source = tmp_path / "release"
    source.mkdir()
    config, words = _fixture(source, monkeypatch)
    out = tmp_path / "muse-native.infernix"
    cli = ["--model", str(source), "--out", str(out), "--rows-per-chunk", "129", "--recipe"]
    # The BF16 recipe must not silently derive a different precision.
    with pytest.raises(ValueError, match="expected BF16"):
        main([*cli, m.RECIPE])
    main([*cli, n.RECIPE])
    assert not (source / _VISION_SHARD).exists()
    report = json.loads((tmp_path / "muse-native.infernix.conversion.json").read_bytes())
    assert report["device"] == "cpu"
    provenance = report["provenance"]["sources"]["base"]
    assert provenance["revision"] == n.SOURCE_REVISION and provenance["source_kv_quant_algo"] is None
    assert provenance["weight_scale_2"] == "fp32_multiplier"
    assert provenance["excluded_unverified_shards"][_VISION_SHARD]["reason"] == "vision-only"
    assert _VISION_SHARD not in provenance["files"]
    with Artifact(out) as artifact:
        config_record = artifact.directory.components["text"]["config"]
        assert config_record["weight_precision"] == "nvfp4_modelopt"
        assert config_record["source_revision"] == n.SOURCE_REVISION
        uses = {u["parameter"]: u for u in artifact.directory.uses}
        packed_parents = {}
        for logical, stored, shape, use in m._text_specs(config):
            if len(shape) == 1:
                parent, _, _ = binding_parts(artifact.directory.bindings[logical], artifact.by_id)[0]
                assert artifact.by_id[parent].format == "bf16"
                assert artifact.read_object(parent) == words[stored]
                continue
            parent, shape, codes, scales, multiplier, fmt = _stored_matrix_data(artifact, logical)
            packed_parents[logical] = (parent, shape)
            leaf = stored.removesuffix(".weight")
            assert fmt == "nvfp4_mul"
            # Compare every byte, including distinct odd/even nibbles and both ends of every tile.
            assert codes == words[stored]
            assert scales == words[leaf + ".weight_scale"]
            assert multiplier == words[leaf + ".weight_scale_2"]
            if use is None:
                assert logical not in uses
                continue
            u = uses[logical]
            assert u["input"] == use
            if "/mlp/" in logical:
                assert u["activation_policy"] == "AllowA4"
                scale_id = u["auxiliaries"]["activation_input_scale"]["object"]
                assert artifact.read_object(scale_id) == words[leaf + ".input_scale"]
            else:
                assert u["activation_policy"] == "A16Only"
                assert "activation_input_scale" not in u.get("auxiliaries", {})
        p = "text/layers/0/"
        a = [packed_parents[p + "attention/" + role] for role in ("query", "key", "value", "gate")]
        b = [packed_parents[p + "mlp/" + role] for role in ("gate", "up")]
        assert len(set(a)) == len(set(b)) == 1
        assert a[0][1] == (384, 128) and b[0][1] == (256, 128)


@pytest.mark.parametrize("mutate,match", [
    ("wrong_scalar_rank", "expected F32"),
    ("negative_multiplier", "positive finite FP32"),
    ("different_qkv_multiplier", "multipliers differ"),
    ("separate_gate_calibration", "fused NVFP4 inputs need one activation scale"),
    ("block_nan", "nonnegative finite E4M3FN"),
])
def test_nvfp4_rejects_bad_words_and_incompatible_groups(tmp_path, monkeypatch, mutate, match):
    src = tmp_path / "release"
    src.mkdir()
    _fixture(src, monkeypatch, mutation=mutate)
    out = tmp_path / "broken.infernix"
    with pytest.raises(ValueError, match=match):
        main(["--model", str(src), "--recipe", n.RECIPE, "--out", str(out), "--rows-per-chunk", "129"])
    assert not out.exists()


def test_nvfp4_encoded_reader_reads_only_requested_rows(tmp_path, monkeypatch):
    _fixture(tmp_path, monkeypatch)
    with SafetensorsSource(tmp_path) as base:
        leaf = "model.language_model.layers.0.mlp.gate_proj"
        source = n._source_matrix(base, leaf, (128, 128), calibrated=True)
        start = base.bytes_read
        result = source.read_encoded(5, 7)
        assert base.bytes_read - start == 2 * (64 + 8)
        assert result.codes.shape == (2, 64) and result.scales.shape == (2, 8)
        assert result.weight_multiplier == _FUSED_W
        assert source.input_scale() == _GATE_SCALE


def test_nvfp4_release_recipe_and_tensor_budget():
    config = n.text_config(_config())
    sig = n._stored_signatures(config)
    assert config["source_revision"] == n.SOURCE_REVISION
    assert config["weight_precision"] == n.PRECISION
    assert len(sig) == 1619 and sum(prod(shape) * word for _, shape, word in sig.values()) == 15_670_316_280
    assert sum(name.endswith(".input_scale") for name in sig) == 156
    assert sum(name.endswith(".weight_scale_2") and shape == (1,) for name, (_, shape, _) in sig.items()) == 262
    raw = _config()
    raw["quantization_config"]["kv_cache_quant_algo"] = "NVFP4"
    with pytest.raises(ValueError, match="unquantized KV"):
        n.text_config(raw)


def test_pinned_nvfp4_official_metadata_and_headers_if_available():
    directory = os.environ.get("INFERNIX_TEST_MUSE_NVFP4_METADATA")
    if not directory:
        pytest.skip("set INFERNIX_TEST_MUSE_NVFP4_METADATA to the pinned metadata and four bounded shard headers")
    root = Path(directory)
    cfg = n._pinned_json(root, "config.json")
    index = n._pinned_json(root, "model.safetensors.index.json")
    hf = n._pinned_json(root, "hf_quant_config.json")
    n._pinned_json(root, "qat_quantization_spec.json")
    assert hf["quantization"] == {k: v for k, v in cfg["quantization_config"].items() if k != "quant_method"}
    config = n.text_config(cfg)
    signatures = n._stored_signatures(config)
    assert set(signatures) == {name for name in index["weight_map"] if n._is_text_source(name)}
    observed = {}
    scalar_words = {}
    for i in range(1, 5):
        name = f"model-{i:05d}-of-00005.safetensors"
        payload = (root / f"header-{i}.bin").read_bytes()
        length = struct.unpack_from("<Q", payload)[0]
        head = json.loads(payload[8 : 8 + length])
        for key, item in head.items():
            if key in signatures:
                assert index["weight_map"][key] == name and key not in observed
                begin, end = item["data_offsets"]
                observed[key] = item["dtype"], tuple(item["shape"]), end - begin
                if key.endswith((".input_scale", ".weight_scale_2")):
                    assert end - begin == 4 and 8 + length + end <= len(payload)
                    scalar_words[key] = payload[8 + length + begin : 8 + length + end]
    assert observed == {k: (dtype, shape, prod(shape) * word) for k, (dtype, shape, word) in signatures.items()}
    assert len(scalar_words) == 574
    for word in scalar_words.values():
        assert n.valid_positive_fp32_word(int.from_bytes(word, "little"))
    for i in range(config["num_hidden_layers"]):
        layer = f"model.language_model.layers.{i}."
        assert len({scalar_words[layer + "self_attn." + p + "_proj.weight_scale_2"]
                    for p in ("q", "k", "v", "gate")}) == 1
        for suffix in ("weight_scale_2", "input_scale"):
            assert len({scalar_words[layer + "mlp." + p + "_proj." + suffix] for p in ("gate", "up")}) == 1
    tree = json.loads((root / "tree.json").read_bytes())
    assert n._SHARDS == {entry["path"]: (entry["size"], entry["lfs"]["oid"]) for entry in tree
                         if entry["path"].endswith(".safetensors")}
    refs, resources, count, special = n._load_resources(root, config)
    assert all(resources[ref] == (root / role).read_bytes() for role, ref in refs.items())
    assert count == 202048 and len(special) == 2048
