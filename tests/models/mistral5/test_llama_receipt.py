"""No external model or llama library is required for these binding checks."""
import json
import struct

import pytest

from tools.mistral5.reference import llama_check, llama_receipt as receipt


@pytest.fixture
def capture(tmp_path, monkeypatch):
    monkeypatch.setattr(receipt, "VOCAB", 3)
    model = tmp_path / "trunk-00001-of-00002.gguf"
    second = tmp_path / "trunk-00002-of-00002.gguf"
    model.write_bytes(b"head")
    second.write_bytes(b"tail")
    probe = tmp_path / "probe"
    probe.write_bytes(b"build")
    monkeypatch.setattr(receipt.shutil, "which", lambda name: str(probe))
    ids = tmp_path / "history.txt"
    ids.write_text("0 2")
    folder = tmp_path / "s"

    def run(command, *, check):
        assert command == [str(probe), str(model), ids, folder] and check
        folder.mkdir()
        (folder / "profile.txt").write_text("80ca635 1.2.0-dev ggml1\n256 128 128 8 8 3\n0 bf16 bf16 1\n")
        (folder / "ids.i32").write_bytes(struct.pack("<ii", 0, 2))
        (folder / "pieces.bin").write_bytes(b"abc")
        for side in ("prefill", "decode"):
            (folder / f"{side}.f32").write_bytes(bytes(24))

    monkeypatch.setattr(receipt.subprocess, "run", run)
    receipt.capture(model, ids, folder)
    (tmp_path / "exact.json").write_text(json.dumps(dict(sequences=[dict(id="s", tokens=[0, 2], positions=[0])])))
    (tmp_path / "exact.f32").write_bytes(bytes(12))
    snapshot = receipt.Snapshot()
    audit = llama_check.verified_histories(tmp_path, model, snapshot)
    snapshot.finish()
    (tmp_path / "llama-audit.json").write_text(json.dumps(audit))
    return tmp_path


def test_matching_inputs(capture):
    snapshot = llama_check.audited_histories(capture)
    snapshot.finish()
    (capture / "s" / "pieces.bin").write_bytes(b"xyz")
    with pytest.raises(ValueError, match="changed during"):
        snapshot.finish()


@pytest.mark.parametrize("name", ["trunk-00001-of-00002.gguf", "trunk-00002-of-00002.gguf", "probe",
                                  "s/pieces.bin", "s/decode.f32", "s/prefill.f32", "s/ids.i32", "exact.f32"])
def test_changed_bytes_same_geometry(capture, name):
    path = capture / name
    data = path.read_bytes()
    path.write_bytes(bytes([data[0] ^ 1]) + data[1:])
    with pytest.raises(ValueError):
        llama_check.audited_histories(capture)


@pytest.mark.parametrize("old,new", [("80ca635", "80ca636"), ("8 8", "8 7"), ("bf16", "fp16"), ("256", "512")])
def test_different_profile(capture, old, new):
    path = capture / "s" / "profile.txt"
    path.write_text(path.read_text().replace(old, new))
    with pytest.raises(ValueError):
        llama_check.audited_histories(capture)


def test_incomplete_capture(capture):
    (capture / "s" / "receipt.json").unlink()
    with pytest.raises(ValueError, match="missing completed"):
        llama_check.audited_histories(capture)
