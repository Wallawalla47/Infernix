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
