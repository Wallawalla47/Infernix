"""packaging/windows/package_release.ps1 publishes a release only from a verified build (RX-195..198, 201, 206).

The script runs against a fixture build tree, PDFium tree and vcpkg tree in a temporary directory (and this
repository's own licence files); no compiler, vcpkg or network is involved."""

from __future__ import annotations

import hashlib
import json
import shutil
import struct
import subprocess
import zipfile
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "packaging" / "windows" / "package_release.ps1"
POWERSHELL = shutil.which("powershell")
BUILD_ID = "windows-2026.12.11"

pytestmark = pytest.mark.skipif(POWERSHELL is None, reason="needs Windows PowerShell")

# The files a release takes from the checkout (package_release.ps1's $shippedInputs and its licences).
SHIPPED = ["/LICENSE", "/packaging/", "/tools/chat_templates/", "/tools/ablate/", "/apps/launcher/assets/",
           "/third_party/**/LICENSE*", "/third_party/**/NOTICE", "/third_party/**/UNICODE-LICENSE",
           "/third_party/**/fmt.license.rst"]


@pytest.fixture(scope="module")
def checkout(tmp_path_factory) -> Path:
    """A sparse clone of this repository at HEAD, with BUILD_ID tagging HEAD and this working tree's script: the script
    packages only from the checkout of the commit the build id names (DR-718), which this repository's own HEAD is
    not."""
    repo = tmp_path_factory.mktemp("checkout") / "repo"

    def git(*args: str) -> None:
        subprocess.run(["git", *args], check=True, capture_output=True, text=True)

    git("clone", "--quiet", "--shared", "--no-checkout", str(ROOT), str(repo))
    git("-C", str(repo), "sparse-checkout", "set", "--no-cone", *SHIPPED)
    git("-C", str(repo), "checkout", "--quiet", "HEAD")
    git("-C", str(repo), "tag", "--force", BUILD_ID, "HEAD")
    shutil.copyfile(SCRIPT, repo / "packaging" / "windows" / "package_release.ps1")
    return repo


@pytest.fixture(autouse=True)
def _cloned_script(checkout: Path, monkeypatch) -> None:
    monkeypatch.setattr(Fixture, "script", checkout / "packaging" / "windows" / "package_release.ps1")


def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def pe_image(imports: list[str], tail: bytes = b"", machine: int = 0x8664) -> bytes:
    """A minimal 64-bit PE image whose import table names `imports`, followed by `tail`."""
    section_rva, section_raw = 0x1000, 0x200
    names = b"".join(name.encode() + b"\x00" for name in imports)
    descriptors = (len(imports) + 1) * 20
    table = bytearray(descriptors)
    at = descriptors
    for index, name in enumerate(imports):
        struct.pack_into("<IIIII", table, index * 20, 0, 0, 0, section_rva + at, 0)
        at += len(name.encode()) + 1
    data = bytes(table) + names
    optional = bytearray(240)
    struct.pack_into("<H", optional, 0, 0x20B)
    struct.pack_into("<I", optional, 108, 16)
    struct.pack_into("<II", optional, 112 + 8, section_rva, descriptors)  # data directory 1: imports
    coff = struct.pack("<HHIIIHH", machine, 1, 0, 0, 0, 240, 0x22)
    section = struct.pack("<8sIIIIIIHHI", b".idata", len(data), section_rva, len(data), section_raw, 0, 0, 0, 0, 0)
    header = bytearray(b"MZ" + bytes(62)) + b"PE\x00\x00" + coff + bytes(optional) + section
    struct.pack_into("<I", header, 0x3C, 0x40)
    return bytes(header).ljust(section_raw, b"\x00") + data + tail


def executable(build_id: str, imports: tuple[str, ...] = ("pdfium.dll", "avcodec-62.dll")) -> bytes:
    # The id is a standalone string literal of the executable, between NULs.
    return pe_image(["KERNEL32.dll", *imports], b"\x00build " + build_id.encode() + b"\x00rest of image\x00")


FFMPEG_SOURCE = b"ffmpeg source"


class Fixture:
    def __init__(self, base: Path, stamped: str = BUILD_ID, linked: str | None = None,
                 imports: tuple[str, ...] = ("pdfium.dll", "avcodec-62.dll")) -> None:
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
            (self.apps / exe).write_bytes(executable(linked or stamped, imports))
        (self.build / "CMakeCache.txt").write_text(f"PDFIUM_ROOT:PATH={self.pdfium}\n", encoding="utf-8")
        (self.pdfium / "bin").mkdir(parents=True)
        (self.pdfium / "licenses").mkdir()
        (self.pdfium / "LICENSE").write_text("pdfium-binaries\n", encoding="utf-8")
        (self.pdfium / "licenses" / "freetype.txt").write_text("freetype\n", encoding="utf-8")
        (self.pdfium / "bin" / "pdfium.dll").write_bytes(pe_image(["KERNEL32.dll"], b"pdfium dll 1"))
        (self.apps / "pdfium.dll").write_bytes(pe_image(["KERNEL32.dll"], b"pdfium dll 1"))
        (installed / "bin").mkdir(parents=True)
        (installed / "bin" / "avcodec-62.dll").write_bytes(pe_image(["KERNEL32.dll"], b"avcodec dll"))
        (self.apps / "avcodec-62.dll").write_bytes(pe_image(["KERNEL32.dll"], b"avcodec dll"))
        (installed / "share" / "ffmpeg").mkdir(parents=True)
        (installed / "share" / "ffmpeg" / "copyright").write_text("LGPL\n", encoding="utf-8")
        (self.vcpkg / "installed" / "vcpkg" / "info").mkdir(parents=True)
        (self.vcpkg / "installed" / "vcpkg" / "info" / "ffmpeg_8.1.1_x64-windows.list").write_text(
            "x64-windows/\nx64-windows/bin/\nx64-windows/bin/avcodec-62.dll\n", encoding="utf-8")
        (self.vcpkg / "downloads").mkdir()
        (self.vcpkg / "downloads" / "ffmpeg-ffmpeg-n8.1.1.tar.xz").write_bytes(FFMPEG_SOURCE)
        port = self.vcpkg / "ports" / "ffmpeg"
        port.mkdir(parents=True)
        files = {"vcpkg.json": json.dumps({"name": "ffmpeg", "version": "8.1.1"}).encode(),
                 "portfile.cmake": ("vcpkg_from_github(\n    SHA512 " + hashlib.sha512(FFMPEG_SOURCE).hexdigest() + "\n)\n").encode(), "0001-fix.patch": b"--- a\n+++ b\n"}
        for name, data in files.items():
            (port / name).write_bytes(data)
        # What vcpkg recorded when it built the package: the hash of each port file, among other inputs.
        (installed / "share" / "ffmpeg" / "vcpkg_abi_info.txt").write_text(
            "".join(f"{name} {sha(data)}\n" for name, data in files.items()) + "triplet x64-windows\n",
            encoding="utf-8")

    script = SCRIPT

    def run(self, *extra: str) -> subprocess.CompletedProcess:
        return subprocess.run(
            [POWERSHELL, "-NoProfile", "-NonInteractive", "-ExecutionPolicy", "Bypass", "-File", str(self.script),
             "-BuildDir", str(self.apps), "-OutDir", str(self.out), "-VcpkgRoot", str(self.vcpkg), *extra],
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


def test_a_directory_named_with_wildcard_brackets_is_an_ordinary_directory(tmp_path: Path) -> None:
    fixture = Fixture(tmp_path / "bracket[set]")
    result = fixture.run()
    assert result.returncode == 0, result.stderr + result.stdout
    assert fixture.published() == ["ffmpeg-8.1.1-source.zip", "infernix-2026.12.11-windows-x64.zip"]


def test_a_port_without_its_portfile_is_not_published(tmp_path: Path) -> None:
    fixture = Fixture(tmp_path)
    (fixture.vcpkg / "ports" / "ffmpeg" / "portfile.cmake").unlink()
    result = fixture.run()
    assert result.returncode != 0
    assert "portfile.cmake" in result.stderr + result.stdout
    assert fixture.published() == []


def test_a_cached_source_archive_that_is_not_the_one_the_port_names_is_rejected(tmp_path: Path) -> None:
    fixture = Fixture(tmp_path)
    (fixture.vcpkg / "downloads" / "ffmpeg-ffmpeg-n8.1.1.tar.xz").write_bytes(FFMPEG_SOURCE[:-3])  # a torn download
    result = fixture.run()
    assert result.returncode != 0
    assert "SHA512" in result.stderr + result.stdout
    assert fixture.published() == []


def test_a_library_the_executables_import_but_the_build_did_not_stage_is_rejected(tmp_path: Path) -> None:
    fixture = Fixture(tmp_path, imports=("pdfium.dll", "avcodec-62.dll", "libcurl.dll"))
    result = fixture.run()
    assert result.returncode != 0
    assert "libcurl.dll" in result.stderr + result.stdout
    assert fixture.published() == []


def visual_studio(fixture: Fixture, base: Path, *redists: str) -> Path:
    """A Visual Studio of toolset 14.52.1 that built the fixture, with these redistributable runtimes."""
    vc = base / "Visual Studio" / "VC"
    record = fixture.build / "CMakeFiles" / "4.4.2"
    record.mkdir(parents=True)
    compiler = (vc / "Tools" / "MSVC" / "14.52.1" / "bin" / "Hostx64" / "x64" / "cl.exe").as_posix()
    (record / "CMakeCXXCompiler.cmake").write_text(f'set(CMAKE_CXX_COMPILER "{compiler}")\n', encoding="utf-8")
    for version in redists:
        crt = vc / "Redist" / "MSVC" / version / "x64" / "Microsoft.VC145.CRT"
        crt.mkdir(parents=True)
        (crt / "msvcp140.dll").write_bytes(pe_image(["VCRUNTIME140_1.dll"], b"msvcp " + version.encode()))
        (crt / "vcruntime140_1.dll").write_bytes(pe_image(["KERNEL32.dll"], b"vcruntime " + version.encode()))
    return vc


def test_the_release_brings_the_runtime_of_the_toolset_that_built_it(tmp_path: Path) -> None:
    # IC-D341: with an older runtime than its toolset's a program ends at its first lock.
    fixture = Fixture(tmp_path, imports=("pdfium.dll", "avcodec-62.dll", "MSVCP140.dll"))
    visual_studio(fixture, tmp_path, "14.44.9", "14.52.1")
    result = fixture.run()
    assert result.returncode == 0, result.stderr + result.stdout
    archive = next(fixture.out.glob("infernix-*-windows-x64.zip"))
    with zipfile.ZipFile(archive) as packed:
        files = {Path(name).name.lower(): packed.read(name) for name in packed.namelist()}
    # The runtime that the programs import, and the one that it imports.
    assert files["msvcp140.dll"].endswith(b"msvcp 14.52.1") and files["vcruntime140_1.dll"].endswith(b"vcruntime 14.52.1")


def test_a_release_without_its_runtime_is_not_published(tmp_path: Path) -> None:
    fixture = Fixture(tmp_path, imports=("pdfium.dll", "avcodec-62.dll", "MSVCP140.dll"))
    visual_studio(fixture, tmp_path, "14.44.9")
    result = fixture.run()
    assert result.returncode != 0 and "redistributable runtime" in " ".join((result.stderr + result.stdout).split())
    assert fixture.published() == []


def test_a_new_port_revision_gets_its_own_source_archive_name(tmp_path: Path) -> None:
    fixture = Fixture(tmp_path)
    info = fixture.vcpkg / "installed" / "vcpkg" / "info"
    (info / "ffmpeg_8.1.1_x64-windows.list").rename(info / "ffmpeg_8.1.1#2_x64-windows.list")
    result = fixture.run()
    assert result.returncode == 0, result.stderr + result.stdout
    assert fixture.published() == ["ffmpeg-8.1.1-r2-source.zip", "infernix-2026.12.11-windows-x64.zip"]


def test_a_publication_that_cannot_replace_both_archives_restores_the_earlier_release(tmp_path: Path) -> None:
    fixture = Fixture(tmp_path)
    fixture.out.mkdir()
    binary, source = fixture.out / "infernix-2026.12.11-windows-x64.zip", fixture.out / "ffmpeg-8.1.1-source.zip"
    binary.write_bytes(b"earlier binaries")
    source.write_bytes(b"earlier source")
    with open(source, "rb"):  # a reader holding the earlier source archive: Windows refuses to move it away
        result = fixture.run()
    assert result.returncode != 0
    assert binary.read_bytes() == b"earlier binaries"  # not the new binaries beside the old source
    assert source.read_bytes() == b"earlier source"
    assert not list(fixture.out.glob(".publishing-*"))


def test_an_empty_executable_list_publishes_nothing(tmp_path: Path) -> None:
    # RX-887: a release of DLLs alone is not a release.
    fixture = Fixture(tmp_path)
    result = fixture.run("-Executables", "")
    assert result.returncode != 0 and "-Executables must name" in result.stderr + result.stdout
    assert fixture.published() == []


@pytest.mark.parametrize("given, missing", [
    (["-Executables", "missing.exe"], "missing.exe"),
    (["-Executables", "infernix-serve.exe,missing.exe"], "missing.exe"),
    (["-Executables", "infernix-serve.exe, missing.exe"], "missing.exe"),
    # An unquoted list typed at a PowerShell prompt arrives as two arguments: the second binds to nothing.
    (["-Executables", "infernix-serve.exe", "missing.exe"], None),
])
def test_executable_names_bind_through_powershell_file(tmp_path: Path, given: list[str], missing: str | None) -> None:
    # IC-D453: `-File` hands the array parameter one string. The missing program stops the script before it stages.
    fixture = Fixture(tmp_path / "with spaces")
    result = fixture.run(*given)
    report = "".join((result.stderr + result.stdout).split())  # PowerShell wraps its error text
    assert result.returncode != 0
    if missing is None:
        assert "positionalparameter" in report, report
    else:
        assert f"\\{missing}notfound".replace(" ", "") in report and ",missing.exe" not in report, report
    assert not fixture.out.exists()


def test_an_unbacked_import_directory_cannot_pass_as_an_empty_list(tmp_path):
    fixture = Fixture(tmp_path)
    path = fixture.apps / "infernix-serve.exe"
    image = bytearray(path.read_bytes())
    struct.pack_into("<I", image, 64 + 24 + 112 + 8, 0x70000000)
    path.write_bytes(image)
    result = fixture.run()
    assert result.returncode != 0 and "file-backed" in result.stderr + result.stdout
    assert fixture.published() == []


def test_a_dll_built_for_another_machine_is_not_shipped_as_x64(tmp_path: Path) -> None:
    # RX-885
    fixture = Fixture(tmp_path)
    x86 = pe_image(["KERNEL32.dll"], b"pdfium dll 1", machine=0x14C)
    (fixture.pdfium / "bin" / "pdfium.dll").write_bytes(x86)
    (fixture.apps / "pdfium.dll").write_bytes(x86)
    result = fixture.run()
    assert result.returncode != 0 and "not x64" in result.stderr + result.stdout
    assert fixture.published() == []


def test_a_directory_in_an_archives_place_is_left_alone(tmp_path: Path) -> None:
    # RX-886: only an earlier archive is set aside; a directory of its name is refused before anything moves.
    fixture = Fixture(tmp_path)
    occupied = fixture.out / "infernix-2026.12.11-windows-x64.zip"
    occupied.mkdir(parents=True)
    (occupied / "keep.txt").write_text("mine", encoding="utf-8")
    result = fixture.run()
    assert result.returncode != 0 and "is not a file" in result.stderr + result.stdout
    assert (occupied / "keep.txt").read_text(encoding="utf-8") == "mine"
    assert not (fixture.out / "ffmpeg-8.1.1-source.zip").exists()


def test_a_second_packager_does_not_publish_while_one_is(tmp_path: Path) -> None:
    # RX-763: the publication lock is held, so this run changes nothing.
    fixture = Fixture(tmp_path)
    fixture.out.mkdir()
    binary = fixture.out / "infernix-2026.12.11-windows-x64.zip"
    binary.write_bytes(b"earlier binaries")
    lock = fixture.out / ".publishing.lock"
    with open(lock, "w"):  # Python's open shares the file, but the script's exclusive open is then refused
        result = fixture.run()
    assert result.returncode != 0 and "another packager" in result.stderr + result.stdout
    assert binary.read_bytes() == b"earlier binaries" and fixture.published() == [binary.name]
    assert not list(fixture.out.glob(".publishing-*"))
