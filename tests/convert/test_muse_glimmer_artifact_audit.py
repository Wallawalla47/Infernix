"""Tiny real v3 imports qualify independent bounded byte probes and their failure modes."""

import json

import pytest

from tests.convert.test_muse_glimmer_assistant import _cli as assistant_cli, _fixture as assistant_fixture
from tests.convert.test_muse_glimmer_nvfp4 import _fixture as text_fixture
from tests.convert.test_muse_glimmer_vision import _args as vision_cli, _fixture as vision_fixture
from tools.artifact.reader import Artifact
from tools.artifact.schema import binding_parts
from tools.convert import muse_glimmer_nvfp4
from tools.convert.__main__ import main
from tools.muse_glimmer.reference import artifact_audit as audit


def _artifact(tmp, patch):
    root = tmp / "target"
    root.mkdir()
    text_fixture(root, patch)
    path = tmp / "target.infernix"
    main(["--model", str(root), "--out", str(path), "--recipe", muse_glimmer_nvfp4.RECIPE])
    return root, path


def _flip(path, parameter, relative):
    with Artifact(path) as built:
        parent, _, _ = binding_parts(built.directory.bindings[parameter], built.by_id)[0]
        position = built.payload_offset + built.object(parent).offset + relative
    with path.open("r+b") as f:
        f.seek(position)
        data = f.read(1)
        f.seek(position)
        f.write(bytes([data[0] ^ 1]))


def test_real_text_audit_detects_rg16_nibble_damage(tmp_path, monkeypatch, capsys):
    root, path = _artifact(tmp_path, monkeypatch)
    capsys.readouterr()
    assert audit.main(["--target-source", str(root), "--target-artifact", str(path)]) == 0
    result = json.loads(capsys.readouterr().out)["results"]["text"]
    assert result["checked_static_uses"] == 3 and result["validated_bindings"] == 15
    assert result["artifact_payload_bytes_read"] < 30_000
    # First RG16 word combines a row-0 and row-8 lexical nibble.
    _flip(path, "text/token_embedding", 0)
    with pytest.raises(ValueError, match=r"token_embedding: codes row 0 group 0 differs"):
        audit.audit_artifact("target", path, root)


def test_real_text_audit_detects_block_scale_tile_damage(tmp_path, monkeypatch):
    root, path = _artifact(tmp_path, monkeypatch)
    param = "text/layers/0/attention/query"
    with Artifact(path) as built:
        pid, _, _ = binding_parts(built.directory.bindings[param], built.by_id)[0]
        n, k = built.object(pid).shape
    scale_offset = n * k // 2
    # In 128x4 scale tiles, row 32 has lane 0, quadrant 1 and K group 0 -> byte +4.
    _flip(path, param, scale_offset + 4)
    with pytest.raises(ValueError, match=r"attention/query: scale row 32 group 0 differs"):
        audit.audit_artifact("target", path, root)


def test_audit_detects_separate_activation_multiplier_damage(tmp_path, monkeypatch):
    root, path = _artifact(tmp_path, monkeypatch)
    parameter = "text/layers/0/mlp/gate"
    with Artifact(path) as built:
        use = next(u for u in built.directory.uses if u["parameter"] == parameter)
        oid = use["auxiliaries"]["activation_input_scale"]["object"]
        position = built.payload_offset + built.object(oid).offset
    with path.open("r+b") as f:
        f.seek(position)
        before = f.read(1)
        f.seek(position)
        f.write(bytes([before[0] ^ 1]))
    with pytest.raises(ValueError, match=r"mlp/gate: FP32 static activation multiplier differs"):
        audit.audit_artifact("target", path, root)


def test_audit_requires_conversion_sha_receipts(tmp_path, monkeypatch):
    root, path = _artifact(tmp_path, monkeypatch)
    receipt = path.with_suffix(".infernix.conversion.json")
    raw = json.loads(receipt.read_bytes())
    for key, entry in raw["provenance"]["sources"]["base"]["files"].items():
        if key.endswith(".safetensors"):
            entry["sha256"] = "0" * 64
    receipt.write_text(json.dumps(raw), encoding="utf-8")
    with pytest.raises(ValueError, match="did not verify pinned release bytes"):
        audit.audit_artifact("target", path, root)


def test_real_assistant_audit_checks_context_aliases(tmp_path, monkeypatch):
    target, source, _ = assistant_fixture(tmp_path, monkeypatch)
    path = tmp_path / "assistant.infernix"
    main(assistant_cli(target, source, path))
    got = audit.audit_artifact("assistant", path, target, source)["dflash2"]
    assert got["exact_aliases"] == 2 and got["checked_static_uses"] == 0
    assert got["artifact_payload_bytes_read"] < 30_000


def test_real_vision_audit_checks_mxfp8_codes_scales_and_biases(tmp_path, monkeypatch):
    source = tmp_path / "vision"
    source.mkdir()
    vision_fixture(source, monkeypatch)
    path = tmp_path / "vision.infernix"
    main(vision_cli(source, path))
    reports = audit.audit_artifact("target", path, source)
    assert reports.keys() == {"text", "vision"} and reports["text"]["checked_static_uses"] == 3
    got = reports["vision"]
    assert got["validated_bindings"] == 25 and got["checked_static_uses"] == 0
    param = "vision/layers/0/attention/query/weight"
    with Artifact(path) as built:
        pid, _, _ = binding_parts(built.directory.bindings[param], built.by_id)[0]
        n, k = built.object(pid).shape
    # MXFP8 rows16 layout: row 16 starts the second tile at first K group.
    _flip(path, param, n * k + (k // 32) * 16)
    with pytest.raises(ValueError, match=r"query/weight: scale row 16 group 0 differs"):
        audit.audit_artifact("target", path, source)
