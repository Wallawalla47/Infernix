"""Exact companion source census, packed payload and public CLI dispatch."""

import hashlib
import json
from math import prod
import os
from pathlib import Path
import struct

import pytest

from tests.convert.test_muse_glimmer_nvfp4 import _config as _target_fixture_config, _fixture as _text_fixture
from tools.artifact.reader import Artifact
from tools.artifact.schema import binding_parts
from tools.convert import muse_glimmer_assistant as a, muse_glimmer_nvfp4 as target
from tools.convert.__main__ import main
from tools.muse_glimmer.reference import artifact_audit as audit


def _pin(root, files):
    pins = {}
    for name, obj in files.items():
        data = json.dumps(obj, separators=(",", ":")).encode()
        (root / name).write_bytes(data)
        pins[name] = hashlib.sha256(data).hexdigest()
    return pins


def _fixture(tmp, patch, *, wrong_join=False, whole=False):
    """`whole`: the base is a complete text release, not its metadata alone."""
    base, draft = tmp / "base", tmp / "draft"
    base.mkdir()
    draft.mkdir()
    if whole:
        _text_fixture(base, patch)
        raw_target = json.loads((base / "config.json").read_bytes())
    else:
        raw_target = _target_fixture_config(patch)
        index = {leaf + suffix: a._EXTERNAL_SHARD for leaf in a.EXTERNAL_SOURCES.values()
                 for suffix in (".weight", ".weight_scale", ".weight_scale_2")}
        patch.setattr(target, "_SMALL_FILES", _pin(base, {"config.json": raw_target,
                                                          "model.safetensors.index.json": {"weight_map": index}}))
    patch.setattr(a, "_load_resources", lambda _p, config: ({}, {}, config["vocab_size"], ()))
    geometry = {**a._GEOMETRY, "hidden_size": 128, "intermediate_size": 128, "num_hidden_layers": 1,
                "num_attention_heads": 4, "num_key_value_heads": 2, "head_dim": 32, "vocab_size": 48,
                "layer_types": ["sliding_attention"]}
    dflash = {**a._DRAFT, "target_layer_ids": [0], "mask_token_id": 7}
    static = {**a._STATIC, "num_target_layers": 1, "max_window_layers": 1}
    patch.setattr(a, "_GEOMETRY", geometry)
    patch.setattr(a, "_DRAFT", dflash)
    patch.setattr(a, "_STATIC", static)
    raw = {**static, **geometry, "dflash_config": dflash,
           "quantization_config": {**a._POLICY, "quant_method": "modelopt"}}
    cfg = a.companion_config(raw, target.text_config(raw_target))
    payload = bytearray()
    header = {}
    words = {}
    for i, (name, (dtype, shape, word_bytes)) in enumerate(a._stored_signatures(cfg).items()):
        length = prod(shape)
        if dtype == "F32":
            data = struct.pack("<I", 0x3F822233 if wrong_join and ".k_proj." in name else 0x38945253)
        elif dtype == "BF16":
            data = struct.pack("<H", 0x3F84) * length
        else:
            data = bytes((i + j * 7) % (127 if dtype == "F8_E4M3" else 256) for j in range(length))
        header[name] = {"dtype": dtype, "shape": list(shape), "data_offsets": [len(payload), len(payload)+len(data)]}
        assert length * word_bytes == len(data)
        words[name] = data
        payload.extend(data)
    hdr = json.dumps(header).encode()
    hdr += b" " * (-len(hdr) % 8)
    shard = struct.pack("<Q", len(hdr)) + hdr + payload
    (draft / a._SHARD).write_bytes(shard)
    patch.setattr(a, "_SHARDS", {a._SHARD: (len(shard), hashlib.sha256(shard).hexdigest())})
    patch.setattr(a, "_SMALL_FILES", _pin(draft, {
        "config.json": raw,
        "hf_quant_config.json": {"producer": {"name": "modelopt", "version": "0.39.0"}, "quantization": a._POLICY},
        "model.safetensors.index.json": {"metadata": {"total_size": len(payload)},
                                         "weight_map": dict.fromkeys(header, a._SHARD)},
    }))
    return base, draft, words


def _cli(base, draft, out):
    return ["--model", str(base), "--source", f"dflash2={draft}", "--out", str(out), "--components", "dflash2",
            "--recipe", a.RECIPE, "--rows-per-chunk", "128"]


def test_companion_cli_and_exact_bindings(tmp_path, monkeypatch):
    from tests.convert.test_muse_glimmer_nvfp4 import _stored_matrix_data
    base, draft, words = _fixture(tmp_path, monkeypatch)
    out = tmp_path / "muse-draft.infernix"
    main(_cli(base, draft, out))
    assert not (base / a._EXTERNAL_SHARD).exists()
    with Artifact(out) as artifact:
        assert set(artifact.directory.components) == {"dflash2"}
        comp = artifact.directory.components["dflash2"]
        assert comp["target"] == "text" and comp["config"]["model_type"] == a.MODEL_TYPE
        assert comp["config"]["feature_tap"] == "layer_output"
        cfg = comp["config"]
        assert cfg["target_config"]["source_revision"] == target.SOURCE_REVISION
        assert cfg["source_revision"] == a.SOURCE_REVISION
        lineage = cfg["external_weight_lineage"]
        contract = lineage["descriptor"]
        canonical = json.dumps(contract, sort_keys=True, separators=(",", ":")).encode("ascii")
        assert hashlib.sha256(canonical).hexdigest() == lineage["sha256"]
        assert contract["source_revision"] == target.SOURCE_REVISION
        assert contract["weight_precision"] == target.PRECISION
        assert contract["architectures"] == [target.ARCHITECTURE] and contract["model_type"] == "muse_glimmer_text"
        assert contract["source_shard"]["sha256"] == target._SHARDS[a._EXTERNAL_SHARD][1]
        assert set(contract["bindings"]) == set(a.EXTERNAL_WEIGHTS)
        assert all(b["layout"] == "nvfp4_rg16_v1" for b in contract["bindings"].values())
        uses = {(o["parameter"], o["input"]): o for o in artifact.directory.uses}
        assert uses[("text/output_head", "dflash2/final_hidden")]["activation_policy"] == "A16Only"
        bindings = artifact.directory.bindings
        assert "text/token_embedding" not in bindings and "text/output_head" not in bindings
        for name, key, _shape, use, quantized in a._parameter_rows(cfg):
            if use:
                assert uses[(name, use)]["activation_policy"] == "A16Only"
                assert not uses[(name, use)].get("auxiliaries")
            if quantized:
                parent, shape, codes, scales, multiplier, fmt = _stored_matrix_data(artifact, name)
                assert fmt == "nvfp4_mul"
                leaf = key.removesuffix(".weight")
                assert codes == words[key] and scales == words[leaf + ".weight_scale"]
                assert multiplier == words[leaf + ".weight_scale_2"]
            else:
                obj = bindings[name]["object"]
                assert artifact.by_id[obj].format == "bf16" and artifact.read_object(obj) == words[key]
        a0 = "dflash2/layers/0/attention/"
        for role in ("key", "value"):
            assert bindings[a0 + "context_" + role] == bindings[a0 + role]
    report = json.loads((tmp_path / "muse-draft.infernix.conversion.json").read_bytes())
    src = report["provenance"]["sources"]
    assert src["dflash2"]["revision"] == a.SOURCE_REVISION and src["base"]["verified_weight_files"] == []
    assert src["base"]["external_weight_parameters"] == list(a.EXTERNAL_WEIGHTS)
    assert src["base"]["external_weight_lineage_sha256"] == lineage["sha256"]


def test_drafter_beside_the_text_holds_the_companions_bytes(tmp_path, monkeypatch):
    base, draft, words = _fixture(tmp_path, monkeypatch, whole=True)
    alone, whole = tmp_path / "drafter.infernix", tmp_path / "muse.infernix"
    main(_cli(base, draft, alone))
    args = _cli(base, draft, whole)
    args[args.index("--components") + 1], args[args.index("--recipe") + 1] = "text,dflash2", target.RECIPE
    main(args)
    with Artifact(alone) as companion, Artifact(whole) as model:
        assert set(model.directory.components) == {"text", "dflash2"}
        assert model.directory.components["dflash2"] == companion.directory.components["dflash2"]
        ours = {name: b for name, b in model.directory.bindings.items() if name.startswith("dflash2/")}
        assert ours.keys() == companion.directory.bindings.keys()
        for name, binding in ours.items():
            (mine, *rows), = binding_parts(binding, model.by_id)
            (other, *other_rows), = binding_parts(companion.directory.bindings[name], companion.by_id)
            assert rows == other_rows and model.read_object(mine) == companion.read_object(other)
            assert (model.by_id[mine].format, model.by_id[mine].layout) == (companion.by_id[other].format, companion.by_id[other].layout)

        def uses(artifact):
            return {(u["parameter"], u["input"]): (u["activation_policy"], u.get("auxiliaries") or {}) for u in artifact.directory.uses}

        assert {k: v for k, v in uses(model).items() if k[1].startswith("dflash2/")} == uses(companion)
        assert ("text/output_head", "text/final_hidden") in uses(model)
    sources = json.loads(Path(str(whole) + ".conversion.json").read_bytes())["provenance"]["sources"]
    assert sources["dflash2"]["revision"] == a.SOURCE_REVISION and sources["base"]["revision"] == target.SOURCE_REVISION
    assert str(tmp_path.name) not in json.dumps(sources)
    reports = audit.audit_artifact("target", whole, base, draft)
    assert reports.keys() == {"text", "dflash2"} and reports["dflash2"]["exact_aliases"] == 2
    with pytest.raises(ValueError, match="requires --assistant-source"):
        audit.audit_artifact("target", whole, base)


def test_companion_refuses_unmatched_fusion_and_target(tmp_path, monkeypatch):
    base, draft, _ = _fixture(tmp_path, monkeypatch, wrong_join=True)
    out = tmp_path / "muse-draft.infernix"
    with pytest.raises(ValueError, match="multipliers differ"):
        main(_cli(base, draft, out))
    assert not out.exists()
    with pytest.raises(ValueError, match="assistant: select"):
        main([x if x != "dflash2" else "text" for x in _cli(base, draft, out)])
    raw = json.loads((draft / "config.json").read_bytes())
    cfg = target.text_config(json.loads((base / "config.json").read_bytes()))
    for key, bad in (("weight_precision", "bf16"), ("source_revision", "wrong-pin"),
                     ("model_type", "qwen3"), ("architectures", ["QwenVLLM"])):
        with pytest.raises(ValueError, match=key):
            a.companion_config(raw, {**cfg, key: bad})
    altered = dict.fromkeys(("lm_head.weight",), "wrong-shard.safetensors")
    monkeypatch.setattr(target, "_SMALL_FILES", _pin(base, {
        "config.json": json.loads((base / "config.json").read_bytes()),
        "model.safetensors.index.json": {"weight_map": altered},
    }))
    with pytest.raises(ValueError, match="external target tensor identity"):
        main(_cli(base, draft, out))


def test_official_companion_inventory_if_available():
    directory = os.environ.get("INFERNIX_TEST_MUSE_ASSISTANT_METADATA")
    target_dir = os.environ.get("INFERNIX_TEST_MUSE_NVFP4_METADATA")
    if not directory or not target_dir:
        pytest.skip("set INFERNIX_TEST_MUSE_{ASSISTANT,NVFP4}_METADATA to the bounded pinned metadata snapshots")
    root = Path(directory)
    raw = a._pinned_json(root, "config.json")
    cfg = a.companion_config(raw, target.text_config(target._pinned_json(Path(target_dir), "config.json")))
    assert a._pinned_json(root, "hf_quant_config.json")["quantization"] == a._POLICY
    observed = {}
    words = {}
    shard = (root / "header.bin").read_bytes()
    length = struct.unpack_from("<Q", shard)[0]
    for key, item in json.loads(shard[8 : 8 + length]).items():
        begin, end = item["data_offsets"]
        observed[key] = item["dtype"], tuple(item["shape"]), end - begin
        if key.endswith(".weight_scale_2"):
            words[key] = struct.unpack_from("<I", shard, 8 + length + begin)[0]
    signatures = a._stored_signatures(cfg)
    assert observed == {k: (dtype, shape, word * prod(shape)) for k, (dtype, shape, word) in signatures.items()}
    assert a._pinned_json(root, "model.safetensors.index.json")["weight_map"] == dict.fromkeys(signatures, a._SHARD)
    assert len(observed) == 153 and len(words) == 36
    for word in words.values():
        assert target.valid_positive_fp32_word(word)
    for i in range(cfg["num_hidden_layers"]):
        p = f"layers.{i}."
        assert len({words[p + f"self_attn.{q}_proj.weight_scale_2"] for q in ("q", "k", "v")}) == 1
        assert len({words[p + f"mlp.{q}_proj.weight_scale_2"] for q in ("gate", "up")}) == 1
    assert length + 8 + sum(size for _, _, size in observed.values()) == a._SHARDS[a._SHARD][0]
    official = next(x for x in json.loads((root / "tree.json").read_bytes()) if x["path"] == a._SHARD)
    assert (official["size"], official["lfs"]["oid"]) == a._SHARDS[a._SHARD]
