"""No network or real checkpoint needed to qualify workflow resume and no-clobber guards."""

import hashlib
import io
import json
from pathlib import Path

import pytest

from tools.artifact.reader import Artifact
from tools.artifact.schema import ResourceSpec
from tools.artifact.writer import ArtifactWriter
from tools.muse_glimmer import prepare as prep


def test_artifacts_fetch_only_their_own_required_shards():
    def shards(*kinds):
        return {(pin.family, pin.name) for pin in prep.source_plan(kinds) if pin.name.endswith(".safetensors")}

    target = {("target", f"model-{i:05d}-of-00005.safetensors") for i in range(1, 6)}
    drafter = {("assistant", "model.safetensors")}
    assert shards("target") == target | drafter
    assert shards("assistant") == drafter
    assert shards("target", "assistant") == target | drafter
    args = prep._conversion_args("target", Path("t"), Path("a"), Path("o"), 1, 1)
    assert args[args.index("--components") + 1] == "text,vision,dflash2" and "dflash2=a" in args
    names = [pin.name for pin in prep.source_plan(("target",))]
    assert "processor_config.json" in names and "tokenizer.json" in names


def test_download_resumes_raw_bytes_and_refuses_unpinned_existing_file(tmp_path, monkeypatch):
    expected = b"abcdefghijklmno0123456789"
    pin = prep.Pin("target", "meta-models/test", "test-revision", "weights.safetensors",
                   hashlib.sha256(expected).hexdigest(), len(expected))
    dst = pin.path(tmp_path)
    dst.parent.mkdir()
    partial = dst.with_name(dst.name + ".download.part")
    partial.write_bytes(expected[:3])
    calls = []

    class Reply(io.BytesIO):
        status = 206

    def mock_hf(req, *, timeout):
        header = req.get_header("Range")
        begin, end = map(int, header.removeprefix("bytes=").split("-"))
        assert req.full_url.startswith(pin.url + "?download=true&")
        calls.append((begin, end))
        reply = Reply(expected[begin:end + 1])
        reply.headers = {"Content-Range": f"bytes {begin}-{end}/{len(expected)}"}
        return reply

    monkeypatch.setattr(prep, "_RANGE_BYTES", 8)
    monkeypatch.setattr(prep, "_READ_BYTES", 3)
    monkeypatch.setattr(prep, "urlopen", mock_hf)
    assert prep.ensure_source(pin, tmp_path, offline=False) == dst
    assert calls[0] == (3, 10) and dst.read_bytes() == expected and not partial.exists()

    def network_forbidden(*_a, **_k):
        raise AssertionError("offline requested")

    monkeypatch.setattr(prep, "urlopen", network_forbidden)
    prep.ensure_source(pin, tmp_path, offline=True)
    dst.write_bytes(b"X" + dst.read_bytes()[1:])
    with pytest.raises(ValueError, match="SHA-256 differs"):
        prep.ensure_source(pin, tmp_path, offline=False)
    assert dst.read_bytes().startswith(b"X")


def test_rejected_range_leaves_resumable_partial_unpublished(tmp_path, monkeypatch):
    source = b"abcd"
    pin = prep.Pin("assistant", "meta-models/test", "test-revision", "weights.safetensors",
                   hashlib.sha256(source).hexdigest(), len(source))

    class BadReply(io.BytesIO):
        status = 200
        headers = {}

    monkeypatch.setattr(prep, "urlopen", lambda *_a, **_k: BadReply(source))
    with pytest.raises(ValueError, match="exact HTTP 206"):
        prep.ensure_source(pin, tmp_path, offline=False)
    path = pin.path(tmp_path)
    assert not path.exists()
    assert path.with_name(path.name + ".download.part").stat().st_size == 0


def test_existing_artifact_is_reopened_and_continuation_hash_change_is_refused(tmp_path, monkeypatch, capsys):
    source = tmp_path / "models"
    out = tmp_path / "out"
    seen = []
    sha = hashlib.sha256(b"source fixture").hexdigest()
    pin = prep.Pin("target", "meta-models/test", prep.target.SOURCE_REVISION, "config.json", sha)
    pin.path(source).parent.mkdir(parents=True)
    pin.path(source).write_bytes(b"source fixture")
    monkeypatch.setattr(prep, "source_plan", lambda _selected: (pin,))

    def fake_subprocess(args):
        path = Path(args[args.index("--out") + 1])
        assert args[args.index("--recipe") + 1] == prep.draft.RECIPE
        assert args[args.index("--source") + 1].startswith("dflash2=")
        seen.append("convert")
        # A real multipart v3 writer supplies framing and continuation behavior to the workflow.
        payload = bytes(range(256)) * 65
        with ArtifactWriter(
            path, [ResourceSpec("r", len(payload))],
            components={"test": {"config": {}, "resources": {"fixture": "r"}}},
            bindings={}, max_file_bytes=12288,
        ) as w:
            w.write_object("r", payload)
        Path(str(path) + ".conversion.json").write_bytes(b'{"fixture":true}')

    def mock_audit(kind, path, target_dir, assistant_dir):
        assert kind == "assistant" and target_dir == pin.path(source).parent
        assert assistant_dir.name.startswith("assistant-")
        seen.append("audit")
        with Artifact(path) as a:
            assert len(a.directory.files) > 1
            assert a.read_range(0, 4) == b"\0\1\2\3"
        return {"probes": 1}

    monkeypatch.setattr(prep, "_convert", fake_subprocess)
    monkeypatch.setattr(prep, "audit_artifact", mock_audit)
    args = ["--source-root", str(source), "--out-dir", str(out), "--artifact", "assistant", "--offline"]
    assert prep.main(args) == 0
    result = json.loads(capsys.readouterr().out)["results"][0]
    assert result["state"] == "converted" and result["audit"]["probes"] == 1
    verified = Path(result["verification_receipt"])
    receipt = verified.read_bytes()
    identity = json.loads(receipt)
    assert len(identity["files"]) >= 2
    assert prep.main(args) == 0
    assert json.loads(capsys.readouterr().out)["results"][0]["state"] == "reopened"
    assert seen == ["convert", "audit", "audit"] and verified.read_bytes() == receipt

    part = out / identity["files"][-1]["name"]
    with part.open("r+b") as stream:
        stream.seek(-1, 2)
        original = stream.read(1)
        stream.seek(-1, 2)
        stream.write(bytes([original[0] ^ 1]))
    with pytest.raises(ValueError, match="previously recorded artifact/receipt hashes"):
        prep.main(args)
    assert seen == ["convert", "audit", "audit"] and verified.read_bytes() == receipt
    assert not (out / ".muse-glimmer-prepare.lock").exists()


def test_leftover_report_does_not_start_conversion_or_download(tmp_path, monkeypatch):
    out_dir = tmp_path / "out"
    out_dir.mkdir()
    _, conversion, _ = prep._paths("target", out_dir)
    conversion.write_text("do not overwrite", encoding="utf-8")
    monkeypatch.setattr(prep, "source_plan", lambda _: pytest.fail("preflight should fail before fetching"))
    with pytest.raises(ValueError, match="artifact/receipt pair is incomplete"):
        prep.run(tmp_path / "cache", out_dir, ("target",))
    assert conversion.read_text() == "do not overwrite"
