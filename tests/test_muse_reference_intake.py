"""Reference input planning uses only the official manifest and never overwrites a receipt."""
from pathlib import Path

import pytest

from tools.muse_glimmer.reference import fetch_reference_assets as fetch


def test_exact_bf16_and_nvfp4_shard_counts():
    for precision, count in (("bf16", 12), ("nvfp4", 5)):
        snapshot = fetch.source_pin(precision)
        pins = fetch.reference_source_plan(precision)
        assert len({p.name for p in pins}) == len(snapshot["files"])
        assert len([p for p in pins if p.name.endswith(".safetensors")]) == count
        assert all(p.revision == snapshot["revision"] and p.repo == snapshot["repo"] for p in pins)
        assert all(p.sha256 == snapshot["files"][p.name]["sha256"] for p in pins)
        assert all(p.path(Path("cache")).parent.name == f"muse-reference-{precision}-{p.revision}" for p in pins)
    with pytest.raises(ValueError):
        fetch.reference_source_plan("replacement")


def test_missing_offline_input_cannot_publish_a_receipt(tmp_path):
    root = tmp_path / "inputs"
    receipt = tmp_path / "new-receipt.json"
    with pytest.raises(FileNotFoundError):
        fetch.prepare_reference(root, receipt, "bf16", offline=True)
    assert not receipt.exists()
    assert not (root / ".muse-glimmer-prepare.lock").exists()


def test_staged_files_and_existing_receipt_are_never_replaced(tmp_path, monkeypatch):
    calls = []

    def take(pin, root, *, offline):
        assert offline
        calls.append(pin.name)
        return pin.path(root)

    def verify(model, precision, receipt):
        assert precision == "bf16"
        assert model.name.startswith("muse-reference-bf16-")
        receipt.write_text("verified local input", encoding="utf-8")

    monkeypatch.setattr(fetch, "ensure_source", take)
    monkeypatch.setattr(fetch, "verify_source", verify)
    receipt = tmp_path / "new.json"
    fetch.prepare_reference(tmp_path / "inputs", receipt, "bf16", offline=True, workers=1)
    assert calls == sorted(fetch.source_pin("bf16")["files"])
    with pytest.raises(FileExistsError):
        fetch.prepare_reference(tmp_path / "inputs", receipt, "bf16", offline=False)
    assert receipt.read_text(encoding="utf-8") == "verified local input"
