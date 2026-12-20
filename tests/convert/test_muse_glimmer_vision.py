"""The vision component beside the text one: the release's census and its exact MXFP8 and NVFP4 words."""

import hashlib
import json
from math import prod
import os
from pathlib import Path
import struct

import pytest

from tests.convert.test_muse_glimmer_nvfp4 import _fixture as _text_fixture
from tools.artifact.codecs.fp8_g32 import decode_fp8_group_scaled_words
from tools.artifact.codecs.nvfp4 import decode_nvfp4_words
from tools.artifact.reader import Artifact
from tools.artifact.schema import binding_parts
from tools.convert import muse_glimmer_nvfp4 as t, muse_glimmer_vision as v
from tools.convert.__main__ import main


def _fixture(tmp, monkeypatch, *, corrupt=None):
    _text_fixture(tmp, monkeypatch)
    raw = json.loads((tmp / "config.json").read_bytes())
    geom = {**v._GEOMETRY, "hidden_size": 128, "intermediate_size": 128,
            "num_attention_heads": 4, "num_hidden_layers": 1, "layer_types": ["full_attention"],
            "patch_size": 2, "patch_temporal": 2, "pos_emb_height": 2, "pos_emb_width": 2,
            "max_position_embeddings": 4}
    original_projector = v._PROJECTOR
    proj = {**original_projector, "out_hidden_size": 512, "projector_hidden_size": 64}
    monkeypatch.setattr(v, "_GEOMETRY", geom)
    monkeypatch.setattr(v, "_PROJECTOR", proj)
    original_text_config = t.text_config
    monkeypatch.setattr(t, "text_config", lambda x: original_text_config({**x, **original_projector}))
    raw.update(proj)
    raw["vision_config"] = geom
    policy = raw["quantization_config"]
    for _, leaf, _, _, fmt in v._parameter_rows({**geom, **proj, "target_config": {"hidden_size": 128}}):
        if fmt != "bf16":
            policy["quantized_layers"][leaf.removesuffix(".weight")] = (
                {"quant_algo": "MXFP8", "group_size": 32} if fmt == v.MXFP8_FORMAT
                else {"quant_algo": "W4A16_NVFP4", "group_size": 16}
            )
    _target = t.text_config(raw)
    cfg = v.vision_config(raw, _target)
    payload = bytearray()
    header, words = {}, {}
    for i, (key, (dtype, shape, width)) in enumerate(v._stored_signatures(cfg).items()):
        count = prod(shape)
        if dtype == "BF16":
            data = struct.pack("<H", 0x3F81 + i) * count
        elif dtype == "F32":
            data = struct.pack("<I", 0x3A014587)
        elif key.endswith(".weight_scale_inv"):
            data = bytes(101 + ((i + j) % 19) for j in range(count))
            if corrupt and "q_proj" in key:
                data = data[:-1] + b"\xff"
        else:
            top = 127 if dtype == "F8_E4M3" else 256
            data = bytes((i + j * 13) % top for j in range(count))
        end = len(payload) + len(data)
        assert len(data) == count * width
        header[key] = {"shape": list(shape), "dtype": dtype, "data_offsets": [len(payload), end]}
        payload.extend(data)
        words[key] = data
    hdr = json.dumps(header).encode()
    hdr += b" " * (-len(hdr) % 8)
    blob = struct.pack("<Q", len(hdr)) + hdr + payload
    (tmp / v._SHARD).write_bytes(blob)
    index = json.loads((tmp / "model.safetensors.index.json").read_bytes())
    text_map = {k: shard for k, shard in index["weight_map"].items() if shard != v._SHARD}
    shards = {**t._SHARDS, v._SHARD: (len(blob), hashlib.sha256(blob).hexdigest())}
    files = {
        "config.json": raw, "qat_quantization_spec.json": {},
        "hf_quant_config.json": {"producer": {"name": "modelopt", "version": "0.39.0"},
                                 "quantization": {k: v for k, v in policy.items() if k != "quant_method"}},
        "model.safetensors.index.json": {"metadata": {"total_size": sum(size for size, _ in shards.values())},
                                         "weight_map": {**text_map, **dict.fromkeys(header, v._SHARD)}},
        v.PROCESSOR: {"processor_class": "MuseGlimmerProcessor"},
    }
    pins = {}
    for key, value in files.items():
        data = json.dumps(value).encode()
        (tmp / key).write_bytes(data)
        pins[key] = hashlib.sha256(data).hexdigest()
    monkeypatch.setattr(v, "_PROCESSOR_PINS", {v.PROCESSOR: pins.pop(v.PROCESSOR)})
    monkeypatch.setattr(t, "_SMALL_FILES", pins)
    monkeypatch.setattr(t, "_SHARDS", shards)
    return cfg, words


def _args(source, out):
    return ["--model", str(source), "--out", str(out), "--components", "text,vision", "--recipe", t.RECIPE,
            "--rows-per-chunk", "17"]


def test_text_and_vision_cli_byte_exact_mx_and_nv(tmp_path, monkeypatch):
    source = tmp_path / "release"
    source.mkdir()
    cfg, words = _fixture(source, monkeypatch)
    out = tmp_path / "muse.infernix"
    main(_args(source, out))
    with Artifact(out) as artifact:
        assert set(artifact.directory.components) == {"text", "vision"}
        comp = artifact.directory.components["vision"]
        assert comp["target"] == "text" and comp["config"]["model_type"] == v.MODEL_TYPE
        assert comp["config"]["target_config"]["source_revision"] == t.SOURCE_REVISION
        assert artifact.read_object(comp["resources"][v.PROCESSOR]) == (source / v.PROCESSOR).read_bytes()
        uses = {(u["parameter"], u["input"]): u for u in artifact.directory.uses}
        parents = {}
        for param, key, shape, use, fmt in v._parameter_rows(cfg):
            oid, begin, end = binding_parts(artifact.directory.bindings[param], artifact.by_id)[0]
            spec = artifact.by_id[oid]
            payload = artifact.read_object(oid)
            parents[param] = oid, spec.shape
            assert spec.format == fmt
            if use:
                u = uses[(param, use)]
                assert u["activation_policy"] == "A16Only" and not u.get("auxiliaries")
            if fmt == v.MXFP8_FORMAT:
                assert spec.layout == "g32_scale_rows16_v1"
                codes, scales = decode_fp8_group_scaled_words(payload, spec.shape)
                first, last = begin // shape[1], end // shape[1]
                assert codes[first:last].numpy().tobytes() == words[key]
                assert scales[first:last].numpy().tobytes() == words[key.removesuffix(".weight") + ".weight_scale_inv"]
            elif fmt == t.NVFP4_MUL_FORMAT:
                assert spec.layout == "block_scale_k16_m128x4_v1"
                codes, scales, factor = decode_nvfp4_words(payload, shape)
                assert codes.numpy().tobytes() == words[key]
                assert scales.numpy().tobytes() == words[key.removesuffix(".weight") + ".weight_scale"]
                assert factor.reshape(1).numpy().tobytes() == words[key.removesuffix(".weight") + ".weight_scale_2"]
            else:
                assert payload[begin * 2:end * 2] == words[key]
        # The text MLP keeps its calibrated 4-bit activations; nothing of the tower takes them.
        assert {u["activation_policy"] for (p, _), u in uses.items() if p.startswith("text/") and "/mlp/" in p} == {"AllowA4"}
        for word in ("weight", "bias"):
            assert len({parents[f"vision/layers/0/attention/{role}/{word}"] for role in ("query", "key", "value")}) == 1
    report = json.loads((tmp_path / "muse.infernix.conversion.json").read_bytes())
    ps = report["provenance"]["sources"]["base"]
    assert ps["files"][v._SHARD]["sha256"] == t._SHARDS[v._SHARD][1]
    assert "excluded_unverified_shards" not in ps and set(t._SHARDS) <= set(ps["files"])


def test_vision_bad_e8m0_rejected_and_never_falls_back(tmp_path, monkeypatch):
    source = tmp_path / "release"
    source.mkdir()
    _fixture(source, monkeypatch, corrupt=True)
    out = tmp_path / "muse.infernix"
    with pytest.raises(ValueError, match="UE8M0 words"):
        main(_args(source, out))
    assert not out.exists()
    with pytest.raises(ValueError, match="with or without its vision tower"):
        main([x if x != "text,vision" else "vision" for x in _args(source, out)])


def test_vision_official_bounded_inventory_if_available():
    p = os.environ.get("INFERNIX_TEST_MUSE_NVFP4_METADATA")
    if not p:
        pytest.skip("set INFERNIX_TEST_MUSE_NVFP4_METADATA for the bounded official source")
    root = Path(p)
    if not (root / "header-5.bin").is_file():
        pytest.skip("bounded official vision header is not available")
    raw = t._pinned_json(root, "config.json")
    config = v.vision_config(raw, t.text_config(raw))
    sig = v._stored_signatures(config)
    data = (root / "header-5.bin").read_bytes()
    length = struct.unpack_from("<Q", data)[0]
    head = json.loads(data[8:8 + length])
    head.pop("__metadata__", None)
    assert len(head) == 1159 and len({k for k in head if k.endswith(".weight_scale_inv")}) == 250
    assert head.keys() == sig.keys()
    index = t._pinned_json(root, "model.safetensors.index.json")["weight_map"]
    assert {k for k in index if index[k] == v._SHARD} == head.keys()
    for k, (dtype, shape, word) in sig.items():
        item = head[k]
        begin, end = item["data_offsets"]
        assert (item["dtype"], tuple(item["shape"]), end - begin) == (dtype, shape, prod(shape)*word)
        if k.endswith(".weight_scale_2"):
            raw_word = struct.unpack_from("<I", data, 8 + length + begin)[0]
            assert t.valid_positive_fp32_word(raw_word)
    assert 8 + length + sum(prod(shape) * word for _, shape, word in sig.values()) == t._SHARDS[v._SHARD][0]
    assert hashlib.sha256((root / v.PROCESSOR).read_bytes()).hexdigest() == v._PROCESSOR_PINS[v.PROCESSOR]
