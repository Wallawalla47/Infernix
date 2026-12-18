"""tools/deps/fetch_pdfium.py installs a complete, pinned PDFium tree or nothing (RX-199)."""

from __future__ import annotations

import hashlib
import importlib.util
import io
import sys
import tarfile
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location("fetch_pdfium", ROOT / "tools" / "deps" / "fetch_pdfium.py")
fetch_pdfium = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(fetch_pdfium)

TREE = {
    "PDFiumConfig.cmake": b"# config\n",
    "LICENSE": b"licence\n",
    "licenses/freetype.txt": b"ft\n",
    "include/fpdfview.h": b"// header\n",
    "include/fpdf_text.h": b"// text header\n",
    "bin/pdfium.dll": b"MZ dll\n",
    "lib/pdfium.dll.lib": b"import lib\n",
}


def make_archive(path: Path, files: dict[str, bytes]) -> str:
    with tarfile.open(path, "w:gz") as tar:
        for name, data in files.items():
            info = tarfile.TarInfo(name)
            info.size = len(data)
            tar.addfile(info, io.BytesIO(data))
    return hashlib.sha256(path.read_bytes()).hexdigest()


def run(monkeypatch: pytest.MonkeyPatch, pinned: str, *args: str) -> int:
    monkeypatch.setitem(fetch_pdfium.ARCHIVES, "win-x64", ("pdfium-win-x64.tgz", pinned))
    monkeypatch.setattr(sys, "argv", ["fetch_pdfium.py", "--platform", "win-x64", *args])
    monkeypatch.setattr(fetch_pdfium.urllib.request, "urlopen",
                        lambda *a, **k: pytest.fail("the test must not download"))
    return fetch_pdfium.main()


def test_installs_the_whole_tree(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    archive = tmp_path / "pdfium.tgz"
    pinned = make_archive(archive, TREE)
    dest = tmp_path / "tree"
    assert run(monkeypatch, pinned, "--dest", str(dest), "--archive", str(archive)) == 0
    assert (dest / "bin" / "pdfium.dll").read_bytes() == TREE["bin/pdfium.dll"]
    # A complete install needs no archive on the next run.
    assert run(monkeypatch, pinned, "--dest", str(dest)) == 0


def test_a_lone_config_is_not_a_complete_install(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    archive = tmp_path / "pdfium.tgz"
    pinned = make_archive(archive, TREE)
    dest = tmp_path / "tree"
    dest.mkdir()
    (dest / "PDFiumConfig.cmake").write_bytes(b"# left by an interrupted copy\n")
    assert run(monkeypatch, pinned, "--dest", str(dest), "--archive", str(archive)) == 0
    assert (dest / "bin" / "pdfium.dll").exists()


def test_a_lone_config_without_an_archive_is_not_reported_as_installed(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    dest = tmp_path / "tree"
    dest.mkdir()
    (dest / "PDFiumConfig.cmake").write_bytes(b"# left by an interrupted copy\n")
    monkeypatch.setitem(fetch_pdfium.ARCHIVES, "win-x64", ("pdfium-win-x64.tgz", "0" * 64))
    monkeypatch.setattr(sys, "argv", ["fetch_pdfium.py", "--platform", "win-x64", "--dest", str(dest)])

    def refuse(*args, **kwargs):
        raise OSError("offline")

    monkeypatch.setattr(fetch_pdfium.urllib.request, "urlopen", refuse)
    with pytest.raises(OSError):
        fetch_pdfium.main()  # it tried to download instead of printing the path


def test_a_missing_explicit_archive_is_an_error_even_when_installed(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    archive = tmp_path / "pdfium.tgz"
    pinned = make_archive(archive, TREE)
    dest = tmp_path / "tree"
    assert run(monkeypatch, pinned, "--dest", str(dest), "--archive", str(archive)) == 0
    with pytest.raises(SystemExit):
        run(monkeypatch, pinned, "--dest", str(dest), "--archive", str(tmp_path / "missing.tgz"))


def test_an_archive_without_the_library_installs_nothing(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    archive = tmp_path / "pdfium.tgz"
    pinned = make_archive(archive, {k: v for k, v in TREE.items() if k != "bin/pdfium.dll"})
    dest = tmp_path / "tree"
    with pytest.raises(SystemExit):
        run(monkeypatch, pinned, "--dest", str(dest), "--archive", str(archive))
    assert not dest.exists()
    assert not [p for p in tmp_path.iterdir() if p.name not in ("pdfium.tgz",)]  # no staging left behind


def test_a_corrupt_pin_record_is_replaced_not_a_crash(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # DR-119
    archive = tmp_path / "pdfium.tgz"
    pinned = make_archive(archive, TREE)
    dest = tmp_path / "tree"
    assert run(monkeypatch, pinned, "--dest", str(dest), "--archive", str(archive)) == 0
    (dest / fetch_pdfium.PIN_FILE).write_bytes(b"\xff\xfe\x00 not utf-8")
    assert run(monkeypatch, pinned, "--dest", str(dest), "--archive", str(archive)) == 0
    assert (dest / fetch_pdfium.PIN_FILE).read_text(encoding="utf-8") == fetch_pdfium.pin_text("win-x64", pinned, fetch_pdfium.manifest_of(dest))


def test_a_complete_tree_installed_meanwhile_is_kept_and_a_failed_swap_restores_the_old_tree(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # DR-198
    archive = tmp_path / "pdfium.tgz"
    pinned = make_archive(archive, TREE)
    dest = tmp_path / "tree"
    real_install = fetch_pdfium.install

    def install_then_peer(archive_path, staging, target, name, pin):
        real_install(archive_path, staging, target, name, pin)
        for item, data in TREE.items():  # the peer finishes first
            (dest / item).parent.mkdir(parents=True, exist_ok=True)
            (dest / item).write_bytes(data)
        (dest / "peer.marker").write_bytes(b"first")
        (dest / fetch_pdfium.PIN_FILE).write_text(fetch_pdfium.pin_text(target, pin, fetch_pdfium.manifest_of(dest)), encoding="utf-8")

    monkeypatch.setattr(fetch_pdfium, "install", install_then_peer)
    assert run(monkeypatch, pinned, "--dest", str(dest), "--archive", str(archive)) == 0
    assert (dest / "peer.marker").read_bytes() == b"first"  # not deleted and replaced
    assert [p.name for p in tmp_path.iterdir()] == ["pdfium.tgz", "tree"]
    # An incomplete tree is moved aside, and put back when the new tree cannot take its place.
    monkeypatch.setattr(fetch_pdfium, "install", real_install)
    (dest / fetch_pdfium.PIN_FILE).unlink()
    real_replace = fetch_pdfium.os.replace

    def fail_staging(src, dst):
        if ".staging-" in str(src):
            raise PermissionError("denied")
        return real_replace(src, dst)

    monkeypatch.setattr(fetch_pdfium.os, "replace", fail_staging)
    with pytest.raises(PermissionError):
        run(monkeypatch, pinned, "--dest", str(dest), "--archive", str(archive))
    assert (dest / "peer.marker").read_bytes() == b"first"


def test_an_unreadable_installed_file_is_repaired_not_a_crash(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # RX-742
    archive = tmp_path / "pdfium.tgz"
    pinned = make_archive(archive, TREE)
    dest = tmp_path / "tree"
    assert run(monkeypatch, pinned, "--dest", str(dest), "--archive", str(archive)) == 0
    real_sha256 = fetch_pdfium.sha256
    locked = {"on": True}

    def sha256_locked(path: Path) -> str:
        if locked["on"] and path.name == "pdfium.dll" and dest in path.parents:
            raise PermissionError("locked")
        return real_sha256(path)

    monkeypatch.setattr(fetch_pdfium, "sha256", sha256_locked)
    assert not fetch_pdfium.installed(dest, "win-x64", pinned)  # unverifiable, not an exception
    locked["on"] = False
    assert run(monkeypatch, pinned, "--dest", str(dest), "--archive", str(archive)) == 0


def test_a_peer_moving_the_stale_destination_aside_first_does_not_fail_the_repair(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # RX-806
    archive = tmp_path / "pdfium.tgz"
    pinned = make_archive(archive, TREE)
    dest = tmp_path / "tree"
    dest.mkdir()
    (dest / "PDFiumConfig.cmake").write_bytes(b"# stale\n")
    real_replace = fetch_pdfium.os.replace
    raced = []

    def peer_moves_first(src, dst):
        if Path(src) == dest and not raced:
            raced.append(True)
            fetch_pdfium.shutil.rmtree(dest)  # the peer's move won: nothing left here to move
            raise FileNotFoundError(str(src))
        return real_replace(src, dst)

    monkeypatch.setattr(fetch_pdfium.os, "replace", peer_moves_first)
    assert run(monkeypatch, pinned, "--dest", str(dest), "--archive", str(archive)) == 0
    assert raced
    assert fetch_pdfium.installed(dest, "win-x64", pinned)


def test_a_corrupted_library_or_lost_header_is_not_an_install_and_a_supplied_archive_must_match(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # DR-717, DR-743
    archive = tmp_path / "pdfium.tgz"
    pinned = make_archive(archive, TREE)
    dest = tmp_path / "tree"
    assert run(monkeypatch, pinned, "--dest", str(dest), "--archive", str(archive)) == 0
    (dest / "bin" / "pdfium.dll").write_bytes(b"corrupt")  # the pin record still matches
    assert not fetch_pdfium.installed(dest, "win-x64", pinned)
    assert run(monkeypatch, pinned, "--dest", str(dest), "--archive", str(archive)) == 0  # repaired from the archive
    assert (dest / "bin" / "pdfium.dll").read_bytes() == TREE["bin/pdfium.dll"]
    (dest / "include" / "fpdf_text.h").unlink()  # pdf.cpp includes it
    assert not fetch_pdfium.installed(dest, "win-x64", pinned)
    assert run(monkeypatch, pinned, "--dest", str(dest), "--archive", str(archive)) == 0
    assert fetch_pdfium.installed(dest, "win-x64", pinned)
    other = tmp_path / "other.tgz"
    make_archive(other, TREE | {"extra.txt": b"x"})
    with pytest.raises(SystemExit, match="not the pinned"):  # installed, but the archive handed in is not the pin
        run(monkeypatch, pinned, "--dest", str(dest), "--archive", str(other))
