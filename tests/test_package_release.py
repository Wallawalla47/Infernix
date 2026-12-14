"""packaging/windows/package_release.ps1 publishes a release only from a verified build (RX-195..198, 201, 206).

The script runs against a fixture build tree, PDFium tree and vcpkg tree in a temporary directory (and this
repository's own licence files); no compiler, vcpkg or network is involved."""

from __future__ import annotations

import hashlib
import json
import shutil
import subprocess
import zipfile
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "packaging" / "windows" / "package_release.ps1"
POWERSHELL = shutil.which("powershell")
BUILD_ID = "windows-2026.12.11"

pytestmark = pytest.mark.skipif(POWERSHELL is None, reason="needs Windows PowerShell")


def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def executable(build_id: str) -> bytes:
    # The id is a standalone string literal of the executable, between NULs.
    return b"MZ\x00\x00build {}\x00\x00" + build_id.encode() + b"\x00rest of image\x00"


class Fixture:
    def __init__(self, base: Path, stamped: str = BUILD_ID, linked: str | None = None) -> None:
        self.base = base
        self.build = base / "build-windows"
        self.apps = self.build / "apps" / "Release"
        self.pdfium = base / "pdfium"
        self.vcpkg = base / "vcpkg"
        self.out = base / "dist"
        installed = self.vcpkg / "installed" / "x64-windows"
        self.apps.mkdir(parents=True)
        (self.build / "generated").mkdir()
        (self.build / "generated" / "infernix_build_id.h").write_text(
            f'#define INFERNIX_BUILD_ID "{stamped}"\n', encoding="utf-8")
        for exe in ("infernix-serve.exe", "infernix-launcher.exe"):
            (self.apps / exe).write_bytes(executable(linked or stamped))
        (self.build / "CMakeCache.txt").write_text(f"PDFIUM_ROOT:PATH={self.pdfium}\n", encoding="utf-8")
        (self.pdfium / "bin").mkdir(parents=True)
        (self.pdfium / "licenses").mkdir()
        (self.pdfium / "LICENSE").write_text("pdfium-binaries\n", encoding="utf-8")
        (self.pdfium / "licenses" / "freetype.txt").write_text("freetype\n", encoding="utf-8")
        (self.pdfium / "bin" / "pdfium.dll").write_bytes(b"pdfium dll 1")
        (self.apps / "pdfium.dll").write_bytes(b"pdfium dll 1")
        (installed / "bin").mkdir(parents=True)
        (installed / "bin" / "avcodec-62.dll").write_bytes(b"avcodec dll")
        (self.apps / "avcodec-62.dll").write_bytes(b"avcodec dll")
        (installed / "share" / "ffmpeg").mkdir(parents=True)
        (installed / "share" / "ffmpeg" / "copyright").write_text("LGPL\n", encoding="utf-8")
        (self.vcpkg / "installed" / "vcpkg" / "info").mkdir(parents=True)
        (self.vcpkg / "installed" / "vcpkg" / "info" / "ffmpeg_8.1.1_x64-windows.list").write_text(
            "x64-windows/\nx64-windows/bin/\nx64-windows/bin/avcodec-62.dll\n", encoding="utf-8")
        (self.vcpkg / "downloads").mkdir()
        (self.vcpkg / "downloads" / "ffmpeg-ffmpeg-n8.1.1.tar.xz").write_bytes(b"ffmpeg source")
        port = self.vcpkg / "ports" / "ffmpeg"
        port.mkdir(parents=True)
        files = {"vcpkg.json": json.dumps({"name": "ffmpeg", "version": "8.1.1"}).encode(),
                 "portfile.cmake": b"# build\n", "0001-fix.patch": b"--- a\n+++ b\n"}
        for name, data in files.items():
            (port / name).write_bytes(data)
        # What vcpkg recorded when it built the package: the hash of each port file, among other inputs.
        (installed / "share" / "ffmpeg" / "vcpkg_abi_info.txt").write_text(
            "".join(f"{name} {sha(data)}\n" for name, data in files.items()) + "triplet x64-windows\n",
            encoding="utf-8")

    def run(self) -> subprocess.CompletedProcess:
        return subprocess.run(
            [POWERSHELL, "-NoProfile", "-NonInteractive", "-ExecutionPolicy", "Bypass", "-File", str(SCRIPT),
             "-BuildDir", str(self.apps), "-OutDir", str(self.out), "-VcpkgRoot", str(self.vcpkg)],
            capture_output=True, text=True)

    def published(self) -> list[str]:
        return sorted(p.name for p in self.out.glob("*.zip")) if self.out.exists() else []


def names(archive: Path) -> set[str]:
    return {n.replace("\\", "/") for n in zipfile.ZipFile(archive).namelist()}


def test_a_verified_build_publishes_both_archives_with_every_licence(tmp_path: Path) -> None:
    fixture = Fixture(tmp_path)
    result = fixture.run()
    assert result.returncode == 0, result.stderr
    assert fixture.published() == ["ffmpeg-8.1.1-source.zip", "infernix-2026.12.11-windows-x64.zip"]
    listing = names(fixture.out / "infernix-2026.12.11-windows-x64.zip")
    prefix = "infernix-2026.12.11-windows-x64/"
    assert prefix + "licenses/tomlplusplus-LICENSE.txt" in listing  # compiled into the config reader
    assert prefix + "licenses/pdfium/pdfium-binaries-LICENSE.txt" in listing
    assert prefix + "pdfium.dll" in listing and prefix + "avcodec-62.dll" in listing


def test_an_unknown_build_identity_is_not_shippable(tmp_path: Path) -> None:
    fixture = Fixture(tmp_path, stamped="unknown")
    result = fixture.run()
    assert result.returncode != 0
    assert fixture.published() == []


def test_a_binary_that_only_starts_with_the_identity_is_rejected(tmp_path: Path) -> None:
    fixture = Fixture(tmp_path, stamped=BUILD_ID, linked=BUILD_ID + "-178-g58a41f36e")
    result = fixture.run()
    assert result.returncode != 0
    assert "does not carry build" in result.stderr + result.stdout
    assert fixture.published() == []


def test_a_missing_ffmpeg_record_publishes_nothing_and_keeps_the_earlier_release(tmp_path: Path) -> None:
    fixture = Fixture(tmp_path)
    (fixture.vcpkg / "installed" / "vcpkg" / "info" / "ffmpeg_8.1.1_x64-windows.list").unlink()
    fixture.out.mkdir()
    earlier = fixture.out / "infernix-2026.12.11-windows-x64.zip"
    earlier.write_bytes(b"earlier release")
    assert fixture.run().returncode != 0
    assert fixture.published() == ["infernix-2026.12.11-windows-x64.zip"]
    assert earlier.read_bytes() == b"earlier release"


def test_a_pdfium_dll_from_another_tree_than_the_notices_is_rejected(tmp_path: Path) -> None:
    fixture = Fixture(tmp_path)
    (fixture.apps / "pdfium.dll").write_bytes(b"pdfium dll 0, linked before the tree was updated")
    assert fixture.run().returncode != 0
    assert fixture.published() == []


def test_an_ffmpeg_dll_that_the_installed_package_did_not_build_is_rejected(tmp_path: Path) -> None:
    fixture = Fixture(tmp_path)
    (fixture.apps / "avcodec-62.dll").write_bytes(b"another build of avcodec")
    assert fixture.run().returncode != 0
    assert fixture.published() == []


def test_a_port_that_differs_from_the_one_that_built_the_dlls_is_rejected(tmp_path: Path) -> None:
    fixture = Fixture(tmp_path)
    (fixture.vcpkg / "ports" / "ffmpeg" / "0001-fix.patch").write_bytes(b"--- changed since the build\n")
    assert fixture.run().returncode != 0
    assert fixture.published() == []
