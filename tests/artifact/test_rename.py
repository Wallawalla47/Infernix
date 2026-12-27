from __future__ import annotations

import json
import os
from pathlib import Path

import pytest

from tools.artifact.framing import HEADER, PART_MAGIC
from tools.artifact.reader import Artifact
from tools.artifact.rename import rename
from tools.artifact.schema import ArtifactError, ResourceSpec
from tools.artifact.writer import ArtifactWriter
from tools.flash_next.outputs import check_report_path

PAYLOAD = bytes(range(251)) * 110


def _sharded(path: Path) -> bytes:
    with ArtifactWriter(
        path,
        [ResourceSpec("data", len(PAYLOAD))],
        components={"text": {"config": {}, "resources": {"data": "data"}}},
        bindings={},
        max_file_bytes=12288,
    ) as writer:
        writer.write_object("data", PAYLOAD)
        identity = writer.artifact_id
    report = {
        "output": str(path),
        "artifact_id": identity.hex(),
        "files": [path.name] + [f"{path.name}.part-{i:04d}" for i in (1, 2, 3)],
    }
    path.with_name(path.name + ".conversion.json").write_text(json.dumps(report))
    return identity


def _loads(entry: Path) -> bool:
    try:
        with Artifact(entry) as artifact:
            offset = 0
            for file in artifact.directory.files[:-1]:
                offset += file.payload_bytes
                artifact.read_range(offset, 1)
        return True
    except (ArtifactError, OSError):
        return False


def test_an_interrupted_rename_leaves_a_loadable_name(tmp_path, monkeypatch):
    # RX-1395: the riskiest point, the entry rewritten to name the new parts but not yet moved, keeps the model
    # loadable at its old name (the old parts were moved away before, so it was not).
    from tools.artifact import rename as module

    old = tmp_path / "model.ninfer"
    _sharded(old)
    seen = []
    publish = module._publish

    def watched(source: Path, target: Path) -> bool:
        if source == old:
            seen.append(_loads(old))
        return publish(source, target)

    monkeypatch.setattr(module, "_publish", watched)
    rename(old, "model.infernix")
    assert seen == [True] and _loads(tmp_path / "model.infernix") and not old.exists()


def test_a_name_taken_by_another_publisher_mid_rename_is_not_replaced(tmp_path, monkeypatch):
    # RX-1390: the plan checked the names, then another publisher wrote the new entry name: the rename fails,
    # leaves that file alone and restores the model at its old name.
    from tools.artifact import rename as module

    old = tmp_path / "model.ninfer"
    _sharded(old)
    publish = module._publish
    taken = tmp_path / "model.infernix"

    def racing(source: Path, target: Path) -> bool:
        if target == taken:
            taken.write_bytes(b"another model")
        return publish(source, target)

    monkeypatch.setattr(module, "_publish", racing)
    with pytest.raises(ArtifactError, match="already exists"):
        rename(old, "model.infernix")
    assert taken.read_bytes() == b"another model"
    assert _loads(old) and not (tmp_path / "model.infernix.part-0001").exists()


def test_posix_rename_without_hard_links_never_replaces(tmp_path):
    # RX-1390: where hard links fail on POSIX, the rename is the kernel's no-replace one: a name taken in between
    # is reported, not replaced, and a system without one refuses rather than check-then-rename.
    import errno

    from tools.artifact import rename as module

    old, new = tmp_path / "a", tmp_path / "b"
    old.write_bytes(b"model")
    new.write_bytes(b"another model")
    calls = []

    def taken(source: bytes, target: bytes) -> int:
        calls.append((source, target))
        return errno.EEXIST

    with pytest.raises(ArtifactError, match="already exists"):
        module._posix_rename_noreplace(old, new, call=taken)
    with pytest.raises(ArtifactError, match="neither hard links nor a no-replace rename"):
        module._posix_rename_noreplace(old, new, call=lambda source, target: errno.EINVAL)
    assert calls == [(os.fsencode(old), os.fsencode(new))]
    assert new.read_bytes() == b"another model" and old.read_bytes() == b"model"


def test_rename_moves_volumes_and_keeps_payload_in_place(tmp_path):
    old = tmp_path / "model.ninfer"
    identity = _sharded(old)
    old_header = HEADER.unpack(old.read_bytes()[: HEADER.size])
    (tmp_path / "model.ninfer.ngram").write_bytes(b"volume")

    result = rename(old, "model.infernix")

    new = tmp_path / "model.infernix"
    assert sorted(p.name for p in tmp_path.iterdir()) == [
        "model.infernix",
        "model.infernix.conversion.json",
        "model.infernix.part-0001",
        "model.infernix.part-0002",
        "model.infernix.part-0003",
        "model.ninfer.ngram",
    ]
    assert result["not_renamed"] == [str(tmp_path / "model.ninfer.ngram")]
    # Same directory length and identity: the payload did not move.
    assert HEADER.unpack(new.read_bytes()[: HEADER.size]) == old_header
    for index in (1, 2, 3):
        part = tmp_path / f"model.infernix.part-{index:04d}"
        assert HEADER.unpack(part.read_bytes()[: HEADER.size]) == (PART_MAGIC, index, identity)
    with Artifact(new) as artifact:
        assert [f.path for f in artifact.directory.files] == [
            None,
            "model.infernix.part-0001",
            "model.infernix.part-0002",
            "model.infernix.part-0003",
        ]
        assert artifact.read_object("data") == PAYLOAD
    report = json.loads((tmp_path / "model.infernix.conversion.json").read_text())
    assert report["output"] == str(new)
    assert report["files"] == [
        "model.infernix",
        "model.infernix.part-0001",
        "model.infernix.part-0002",
        "model.infernix.part-0003",
    ]


def test_numbered_names_every_file_as_a_shard(tmp_path):
    old = tmp_path / "model.ninfer"
    identity = _sharded(old)

    result = rename(old, "model.infernix", numbered=True)

    names = [f"model-{i:05d}-of-00004.infernix" for i in (1, 2, 3, 4)]
    assert result["entry"] == str(tmp_path / names[0])
    assert sorted(p.name for p in tmp_path.iterdir()) == sorted(
        names + [names[0] + ".conversion.json"]
    )
    for index in (1, 2, 3):
        part = tmp_path / names[index]
        assert HEADER.unpack(part.read_bytes()[: HEADER.size]) == (PART_MAGIC, index, identity)
    with Artifact(tmp_path / names[0]) as artifact:
        assert [f.path for f in artifact.directory.files] == [None] + names[1:]
        assert artifact.read_object("data") == PAYLOAD
    report = json.loads((tmp_path / (names[0] + ".conversion.json")).read_text())
    assert report["files"] == names


@pytest.mark.parametrize(
    "blocker", ["model.infernix", "model.infernix.part-0002", "model.infernix.conversion.json"]
)
def test_existing_target_leaves_the_set_unchanged(tmp_path, blocker):
    old = tmp_path / "model.ninfer"
    _sharded(old)
    before = {p.name: p.read_bytes() for p in tmp_path.iterdir()}
    (tmp_path / blocker).write_bytes(b"keep")

    with pytest.raises(ArtifactError, match="already exists"):
        rename(old, "model.infernix")

    after = {p.name: p.read_bytes() for p in tmp_path.iterdir() if p.name != blocker}
    assert after == before
    assert (tmp_path / blocker).read_bytes() == b"keep"


def test_unreadable_report_refuses_before_anything_moves(tmp_path):
    old = tmp_path / "model.ninfer"
    _sharded(old)
    (tmp_path / "model.ninfer.conversion.json").write_text('{"output": ')
    before = {p.name: p.read_bytes() for p in tmp_path.iterdir()}

    with pytest.raises(ArtifactError, match="conversion report"):
        rename(old, "model.infernix")

    assert {p.name: p.read_bytes() for p in tmp_path.iterdir()} == before


def test_report_changes_only_the_moved_output_files(tmp_path):
    old = tmp_path / "model.ninfer"
    _sharded(old)
    report_path = tmp_path / "model.ninfer.conversion.json"
    parts = [str(old)] + [str(tmp_path / f"model.ninfer.part-{i:04d}") for i in (1, 2, 3)]
    report_path.write_text(
        json.dumps(
            {
                "output": str(old),
                "artifact_id": _identity(old),
                "files": [{"path": p, "payload_bytes": 1} for p in parts],
                "provenance": {"draft": str(tmp_path / "draft-model.ninfer"), "note": "model.ninfer"},
            }
        )
    )

    rename(old, "model.infernix")

    report = json.loads((tmp_path / "model.infernix.conversion.json").read_text())
    new_parts = [str(tmp_path / "model.infernix")] + [
        str(tmp_path / f"model.infernix.part-{i:04d}") for i in (1, 2, 3)
    ]
    assert report["output"] == new_parts[0]
    assert [f["path"] for f in report["files"]] == new_parts
    assert report["provenance"] == {"draft": str(tmp_path / "draft-model.ninfer"), "note": "model.ninfer"}


@pytest.mark.parametrize("prefix", ["out/", "./out/", "out\\"])
@pytest.mark.parametrize("numbered", [False, True])
def test_relative_report_paths_follow_from_another_folder(tmp_path, monkeypatch, prefix, numbered):
    # A conversion records paths from its own working directory; the rename runs from another.
    folder = tmp_path / "out"
    folder.mkdir()
    _sharded(folder / "model.ninfer")
    names = ["model.ninfer"] + [f"model.ninfer.part-{i:04d}" for i in (1, 2, 3)]
    (folder / "model.ninfer.conversion.json").write_text(json.dumps({
        "output": prefix + names[0],
        "artifact_id": _identity(folder / "model.ninfer"),
        "files": [{"path": prefix + name, "payload_bytes": 1} for name in names],
        "provenance": {"note": prefix + names[0]},
    }))
    monkeypatch.chdir(folder)

    result = rename("model.ninfer", "model.infernix", numbered=numbered)

    new = list(result["renamed"].values())
    report = json.loads(Path(result["report"]).read_text())
    assert report["output"] == prefix + new[0]
    assert [f["path"] for f in report["files"]] == [prefix + name for name in new]
    assert report["provenance"] == {"note": prefix + names[0]}
    # And again from the numbered or part names.
    result = rename(result["entry"], "again.infernix")
    report = json.loads(Path(result["report"]).read_text())
    assert [f["path"] for f in report["files"]] == [prefix + name for name in result["renamed"].values()]


def test_a_relative_report_path_without_the_whole_set_refuses_before_anything_moves(tmp_path):
    old = tmp_path / "model.ninfer"
    _sharded(old)
    _set_report(tmp_path, {"output": "out/model.ninfer", "files": ["out/model.ninfer"]})
    before = {p.name: p.read_bytes() for p in tmp_path.iterdir()}

    with pytest.raises(ArtifactError, match="cannot tell.*nothing was renamed"):
        rename(old, "model.infernix")

    assert {p.name: p.read_bytes() for p in tmp_path.iterdir()} == before


@pytest.mark.parametrize(("old_name", "new_name"), [
    ("model[1].ninfer", "model.infernix"),  # brackets are a glob pattern
    ("base.ninfer", "base.ninfer.backup"),  # the new files begin with the old name
])
def test_only_the_sidecars_left_behind_are_listed(tmp_path, old_name, new_name):
    old = tmp_path / old_name
    _sharded(old)
    sidecar = tmp_path / (old_name + ".ngram")
    sidecar.write_bytes(b"volume")
    (tmp_path / "model1.ninfer.unrelated").write_bytes(b"another model's")

    result = rename(old, new_name)

    assert result["not_renamed"] == [str(sidecar)]


@pytest.mark.parametrize("extension", ["infernix", "ninfer"])
def test_a_report_may_not_name_any_file_of_a_set(tmp_path, extension):
    _sharded(tmp_path / "m.ninfer")
    entry = Path(rename(tmp_path / "m.ninfer", f"test.{extension}", numbered=True)["entry"])
    for path in sorted(tmp_path.glob(f"test-*.{extension}")):
        with pytest.raises(SystemExit, match="would overwrite an input"):
            check_report_path(path, [entry])
    check_report_path(tmp_path / "report.json", [entry])
    # A continuation of any name: the directory table says which files belong.
    _sharded(tmp_path / "n.ninfer")
    other = tmp_path / "n.ninfer"
    other.write_bytes(other.read_bytes().replace(b"n.ninfer.part-0001", b"n.ninfer.blob-0001"))
    (tmp_path / "n.ninfer.part-0001").rename(tmp_path / "n.ninfer.blob-0001")
    with pytest.raises(SystemExit, match="would overwrite an input"):
        check_report_path(tmp_path / "n.ninfer.blob-0001", [other])
    check_report_path(tmp_path / f"neighbour.{extension}.json", [other])


def test_rejects_a_path_as_the_new_name(tmp_path):
    old = tmp_path / "model.ninfer"
    _sharded(old)
    with pytest.raises(ArtifactError, match="file name"):
        rename(old, "sub/model.infernix")


def _identity(entry: Path) -> str:
    with Artifact(entry) as artifact:
        return artifact.artifact_id.hex()


def _set_report(tmp_path: Path, report) -> None:
    report = {**report, "artifact_id": _identity(tmp_path / "model.ninfer")}
    (tmp_path / "model.ninfer.conversion.json").write_text(json.dumps(report))


def test_a_report_of_another_artifact_stays_behind(tmp_path):
    # RX-753: a report an earlier conversion left at the entry's name names another artifact: it neither follows the
    # model to its new name nor loses its own, and the result says why.
    old = tmp_path / "model.ninfer"
    _sharded(old)
    stale = {"output": str(old), "artifact_id": "00" * 16, "files": ["model.ninfer"]}
    (tmp_path / "model.ninfer.conversion.json").write_text(json.dumps(stale))

    result = rename(old, "model.infernix")

    assert result["report"] is None
    assert "left in place" in result["report_left"] and "00" * 16 in result["report_left"]
    assert json.loads((tmp_path / "model.ninfer.conversion.json").read_text()) == stale
    assert not (tmp_path / "model.infernix.conversion.json").exists()
    assert _loads(tmp_path / "model.infernix")


def test_a_report_without_an_artifact_id_stays_behind(tmp_path):
    old = tmp_path / "model.ninfer"
    _sharded(old)
    (tmp_path / "model.ninfer.conversion.json").write_text(json.dumps({"output": str(old), "files": []}))

    result = rename(old, "model.infernix")

    assert result["report"] is None and "no artifact id" in result["report_left"]
    assert (tmp_path / "model.ninfer.conversion.json").exists()


def test_a_failed_report_staging_write_leaves_no_file(tmp_path, monkeypatch):
    # RX-754: the staging file exists once mkstemp returns; a write or close failure removes it and raises the
    # original error, with nothing moved.

    from tools.artifact import rename as module

    old = tmp_path / "model.ninfer"
    _sharded(old)
    before = {p.name: p.read_bytes() for p in tmp_path.iterdir()}
    real_fdopen = module.os.fdopen

    class Failing:
        def __init__(self, stream):
            self.stream = stream

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            self.stream.close()
            return False

        def write(self, text):
            raise OSError(28, "No space left on device (injected)")

    monkeypatch.setattr(module.os, "fdopen", lambda fd, *a, **k: Failing(real_fdopen(fd, *a, **k)))
    with pytest.raises(OSError, match="injected"):
        rename(old, "model.infernix")
    monkeypatch.setattr(module.os, "fdopen", real_fdopen)

    assert {p.name: p.read_bytes() for p in tmp_path.iterdir()} == before


def test_report_paths_match_by_file_identity_and_keep_their_form(tmp_path, monkeypatch):
    old = tmp_path / "model.ninfer"
    _sharded(old)
    parts = [f"model.ninfer.part-{i:04d}" for i in (1, 2, 3)]
    # An absolute report named by a relative invocation, and the reverse.
    for invocation, output, files in (
        ("model.ninfer", str(old), [str(tmp_path / p) for p in parts]),
        (str(old), "./model.ninfer", ["./" + p for p in parts]),
    ):
        _set_report(tmp_path, {"output": output, "files": [output] + files})
        monkeypatch.chdir(tmp_path)
        rename(invocation, "model.infernix")
        report = json.loads((tmp_path / "model.infernix.conversion.json").read_text())
        stem = output[: len(output) - len("model.ninfer")]
        assert report["output"] == stem + "model.infernix"
        assert report["files"][1:] == [file[: len(file) - len(part)] + part.replace("ninfer", "infernix") for file, part in zip(files, parts)]
        rename(tmp_path / "model.infernix", "model.ninfer")
        (tmp_path / "model.ninfer.conversion.json").unlink()


def test_a_foreign_report_at_the_new_name_refuses_a_rename_without_its_own_report(tmp_path):
    old = tmp_path / "model.ninfer"
    _sharded(old)
    (tmp_path / "model.ninfer.conversion.json").unlink()
    (tmp_path / "model.infernix.conversion.json").write_text('{"other": true}')
    before = {p.name: p.read_bytes() for p in tmp_path.iterdir()}

    with pytest.raises(ArtifactError, match="already exists"):
        rename(old, "model.infernix")

    assert {p.name: p.read_bytes() for p in tmp_path.iterdir()} == before


@pytest.mark.parametrize("report", [{"output": 7, "files": []}, {"output": "x", "files": "model.ninfer"}, {"files": [3]}, {"files": [{"payload_bytes": 1}]}])
def test_a_malformed_report_refuses_before_anything_moves(tmp_path, report):
    old = tmp_path / "model.ninfer"
    _sharded(old)
    _set_report(tmp_path, report)
    before = {p.name: p.read_bytes() for p in tmp_path.iterdir()}

    with pytest.raises(ArtifactError, match="report"):
        rename(old, "model.infernix")

    assert {p.name: p.read_bytes() for p in tmp_path.iterdir()} == before


def test_a_failed_removal_of_an_old_name_keeps_the_old_report(tmp_path, monkeypatch):
    # RX-1427: the new report is published, then an old part's name cannot be removed (a Windows sharing refusal):
    # the rollback restores the old names, and the report naming them must survive with them.
    old = tmp_path / "model.ninfer"
    _sharded(old)
    before = {p.name: p.read_bytes() for p in tmp_path.iterdir()}
    real_unlink = Path.unlink

    def refusing(self, missing_ok=False):
        if self.name == "model.ninfer.part-0002":
            raise PermissionError("injected sharing refusal")
        return real_unlink(self, missing_ok=missing_ok)

    monkeypatch.setattr(Path, "unlink", refusing)
    with pytest.raises(PermissionError, match="injected"):
        rename(old, "model.infernix")
    monkeypatch.setattr(Path, "unlink", real_unlink)
    assert {p.name: p.read_bytes() for p in tmp_path.iterdir()} == before


def test_a_failed_check_of_the_renamed_set_undoes_the_rename(tmp_path, monkeypatch):
    import tools.artifact.rename as module

    old = tmp_path / "model.ninfer"
    _sharded(old)
    before = {p.name: p.read_bytes() for p in tmp_path.iterdir()}
    real = module.Artifact

    def reopen(path):
        if Path(path).name == "model.infernix":
            raise ArtifactError("injected failure of the final check")
        return real(path)

    monkeypatch.setattr(module, "Artifact", reopen)
    with pytest.raises(ArtifactError, match="injected"):
        rename(old, "model.infernix")

    assert {p.name: p.read_bytes() for p in tmp_path.iterdir()} == before
