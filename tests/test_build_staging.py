"""cmake/InfernixTargets.cmake: inputs an incremental build must follow (RX-204, RX-205).

The production rules run in throwaway Ninja projects: the launcher's embedded UI tracks a bundle added or removed
after configure (no compiler needed), and an app build stages its runtime DLLs again when one went missing or
changed upstream, without relinking (Windows, with the MSVC tools Visual Studio installs)."""

from __future__ import annotations

import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
TARGETS = (ROOT / "cmake" / "InfernixTargets.cmake").as_posix()

needs_ninja = pytest.mark.skipif(shutil.which("cmake") is None or shutil.which("ninja") is None,
                                 reason="needs cmake and ninja")


def run(cmd: list[str], cwd: Path) -> str:
    result = subprocess.run(cmd, cwd=cwd, capture_output=True, text=True)
    assert result.returncode == 0, result.stdout + result.stderr
    return result.stdout


def ui_size(source: Path) -> int:
    match = re.search(r"kUiGzipSize = (\d+);", source.read_text(encoding="utf-8"))
    assert match, source.read_text(encoding="utf-8")
    return int(match.group(1))


@needs_ninja
def test_launcher_ui_added_or_removed_after_configure_is_followed(tmp_path: Path) -> None:
    project, build = tmp_path / "project", tmp_path / "build"
    project.mkdir()
    ui, catalog = project / "index.html.gz", project / "catalog.json"
    catalog.write_text("{}", encoding="utf-8")
    out = build / "launcher_assets.cpp"
    (project / "CMakeLists.txt").write_text(
        "cmake_minimum_required(VERSION 3.28)\nproject(fixture NONE)\n"
        f'include("{TARGETS}")\n'
        f'infernix_embed_launcher_assets("{out.as_posix()}" "{ui.as_posix()}" "{catalog.as_posix()}")\n'
        f'add_custom_target(assets ALL DEPENDS "{out.as_posix()}")\n', encoding="utf-8")
    run(["cmake", "-S", str(project), "-B", str(build), "-G", "Ninja"], tmp_path)
    run(["cmake", "--build", str(build)], tmp_path)
    assert ui_size(out) == 0

    # A bundle added later, older than the generated source (a checkout or copy keeps its time).
    ui.write_bytes(b"abc")
    os.utime(ui, (946684800, 946684800))
    run(["cmake", "--build", str(build)], tmp_path)
    assert ui_size(out) == 3, "a bundle added after configure is embedded"

    ui.unlink()
    run(["cmake", "--build", str(build)], tmp_path)
    assert ui_size(out) == 0, "a removed bundle builds the no-UI launcher"


def vcvars() -> Path | None:
    if sys.platform != "win32":
        return None
    vswhere = Path(os.environ.get("ProgramFiles(x86)", r"C:\Program Files (x86)")) / \
        "Microsoft Visual Studio" / "Installer" / "vswhere.exe"
    if not vswhere.exists():
        return None
    found = subprocess.run([str(vswhere), "-latest", "-products", "*", "-requires",
                            "Microsoft.VisualStudio.Component.VC.Tools.x86.x64", "-property", "installationPath"],
                           capture_output=True, text=True).stdout.strip()
    script = Path(found) / "VC" / "Auxiliary" / "Build" / "vcvars64.bat" if found else None
    return script if script and script.exists() else None


VCVARS = vcvars()


def msvc(command: str, cwd: Path) -> str:
    result = subprocess.run(f'call "{VCVARS}" >nul && {command}', cwd=cwd, shell=True, capture_output=True,
                            text=True)
    assert result.returncode == 0, result.stdout + result.stderr
    return result.stdout


@pytest.mark.skipif(VCVARS is None, reason="needs Windows and Visual Studio's MSVC tools")
def test_app_build_restages_missing_and_changed_dlls_without_relinking(tmp_path: Path) -> None:
    project, build, tree = tmp_path / "project", tmp_path / "build", tmp_path / "vcpkg"
    project.mkdir()
    (tree / "bin").mkdir(parents=True)
    upstream = tree / "bin" / "avutil-1.dll"
    upstream.write_bytes(b"first")
    (project / "main.c").write_text("int main(void) { return 0; }\n", encoding="utf-8")
    (project / "CMakeLists.txt").write_text(
        "cmake_minimum_required(VERSION 3.28)\nproject(fixture C)\n"
        f'set(FFMPEG_VCPKG_TREE "{tree.as_posix()}")\n'
        f'include("{TARGETS}")\n'
        "add_executable(app main.c)\ninfernix_stage_runtime_dlls(app)\n", encoding="utf-8")
    msvc(f'cmake -S "{project}" -B "{build}" -G "Ninja Multi-Config" -DCMAKE_CONFIGURATION_TYPES=Release', tmp_path)
    msvc(f'cmake --build "{build}" --config Release --target app', tmp_path)
    staged, exe = build / "Release" / "avutil-1.dll", build / "Release" / "app.exe"
    assert staged.read_bytes() == b"first"
    linked = exe.stat().st_mtime_ns

    upstream.write_bytes(b"second")
    msvc(f'cmake --build "{build}" --config Release --target app', tmp_path)
    assert staged.read_bytes() == b"second", "a DLL changed upstream is staged again"

    staged.unlink()
    msvc(f'cmake --build "{build}" --config Release --target app', tmp_path)
    assert staged.read_bytes() == b"second", "a missing staged DLL is staged again"
    assert exe.stat().st_mtime_ns == linked, "staging relinks nothing"


@pytest.mark.skipif(VCVARS is None, reason="needs Windows and Visual Studio's MSVC tools")
def test_app_build_follows_a_dll_replaced_under_a_different_name(tmp_path: Path) -> None:
    project, build, tree = tmp_path / "project", tmp_path / "build", tmp_path / "vcpkg"
    project.mkdir()
    (tree / "bin").mkdir(parents=True)
    (tree / "bin" / "avutil-1.dll").write_bytes(b"first")
    (project / "main.c").write_text("int main(void) { return 0; }\n", encoding="utf-8")
    (project / "CMakeLists.txt").write_text(
        "cmake_minimum_required(VERSION 3.28)\nproject(fixture C)\n"
        f'set(FFMPEG_VCPKG_TREE "{tree.as_posix()}")\n'
        f'include("{TARGETS}")\n'
        "add_executable(app main.c)\ninfernix_stage_runtime_dlls(app)\n", encoding="utf-8")
    msvc(f'cmake -S "{project}" -B "{build}" -G "Ninja Multi-Config" -DCMAKE_CONFIGURATION_TYPES=Release', tmp_path)
    msvc(f'cmake --build "{build}" --config Release --target app', tmp_path)
    assert (build / "Release" / "avutil-1.dll").read_bytes() == b"first"

    (tree / "bin" / "avutil-1.dll").unlink()  # a new major version: the library has another file name
    (tree / "bin" / "avutil-2.dll").write_bytes(b"second")
    msvc(f'cmake --build "{build}" --config Release --target app', tmp_path)
    assert (build / "Release" / "avutil-2.dll").read_bytes() == b"second"


@pytest.mark.skipif(VCVARS is None, reason="needs Windows and Visual Studio's MSVC tools")
def test_building_one_test_target_stages_the_runtime_dlls(tmp_path: Path) -> None:
    project, build, tree = tmp_path / "project", tmp_path / "build", tmp_path / "vcpkg"
    project.mkdir()
    (tree / "bin").mkdir(parents=True)
    (tree / "bin" / "avutil-1.dll").write_bytes(b"dll")
    (project / "main.c").write_text("int main(void) { return 0; }\n", encoding="utf-8")
    (project / "CMakeLists.txt").write_text(
        "cmake_minimum_required(VERSION 3.28)\nproject(fixture C)\n"
        f'set(FFMPEG_VCPKG_TREE "{tree.as_posix()}")\n'
        f'include("{TARGETS}")\n'
        "add_executable(first_test main.c)\nadd_executable(second_test main.c)\n"
        "infernix_stage_test_runtime_dlls(first_test)\n", encoding="utf-8")
    msvc(f'cmake -S "{project}" -B "{build}" -G "Ninja Multi-Config" -DCMAKE_CONFIGURATION_TYPES=Release', tmp_path)
    msvc(f'cmake --build "{build}" --config Release --target second_test', tmp_path)  # a clean tree, one target
    assert (build / "Release" / "second_test.exe").exists()
    assert (build / "Release" / "avutil-1.dll").read_bytes() == b"dll"


def test_a_zero_length_launcher_asset_is_embedded_as_an_absent_one(tmp_path: Path) -> None:
    ui, catalog, out = tmp_path / "index.html.gz", tmp_path / "catalog.json", tmp_path / "assets.cpp"
    ui.write_bytes(b"")
    catalog.write_text("{}", encoding="utf-8")
    run(["cmake", f"-DUI={ui.as_posix()}", f"-DCATALOG={catalog.as_posix()}", f"-DOUT={out.as_posix()}", "-P",
         str(ROOT / "cmake" / "EmbedLauncherAssets.cmake")], tmp_path)
    source = out.read_text(encoding="utf-8")
    assert re.search(r"kUiGzip\[\] = \{\s*0x00,\s*\};", source), source  # an empty initializer is not C++
    assert "kUiGzipSize = 0;" in source and "kCatalogJsonSize = 2;" in source


FFMPEG_HEADERS = ("libavformat/avformat.h", "libavcodec/avcodec.h", "libswscale/swscale.h", "libavutil/display.h",
                  "libavutil/error.h", "libavutil/imgutils.h", "libavutil/log.h", "libavutil/pixdesc.h")


def ffmpeg_tree(root: Path, headers=FFMPEG_HEADERS, dlls: bool = True) -> None:
    """A vcpkg triplet tree: `<root>/installed/t`."""
    tree = root / "installed" / "t"
    (tree / "lib").mkdir(parents=True)
    (tree / "bin").mkdir()
    for lib in ("avformat", "avcodec", "avutil", "swscale"):
        (tree / "lib" / f"{lib}.lib").write_bytes(b"")
    if dlls:
        for dll in ("avformat-1", "avcodec-1", "avutil-1", "swscale-1", "swresample-1"):
            (tree / "bin" / f"{dll}.dll").write_bytes(b"")
    for header in headers:
        (tree / "include" / header).parent.mkdir(parents=True, exist_ok=True)
        (tree / "include" / header).write_bytes(b"")


def finds_ffmpeg(tmp_path: Path, root: Path) -> bool:
    project = tmp_path / "project"
    project.mkdir()
    (project / "CMakeLists.txt").write_text(
        "cmake_minimum_required(VERSION 3.28)\nproject(fixture NONE)\n"
        f'list(APPEND CMAKE_MODULE_PATH "{(ROOT / "cmake").as_posix()}")\n'
        "find_package(FFMPEG REQUIRED)\n", encoding="utf-8")
    env = {**os.environ, "VCPKG_ROOT": str(root), "VCPKG_TARGET_TRIPLET": "t"}
    result = subprocess.run(["cmake", "-S", str(project), "-B", str(tmp_path / "build")], capture_output=True,
                            text=True, env=env)
    return result.returncode == 0  # the top-level CMakeLists.txt asks for it REQUIRED


def test_ffmpeg_tree_with_every_header_and_dll_is_found(tmp_path: Path) -> None:
    ffmpeg_tree(tmp_path / "vcpkg")
    assert finds_ffmpeg(tmp_path, tmp_path / "vcpkg")


def test_ffmpeg_tree_missing_a_header_the_sources_include_is_not_found(tmp_path: Path) -> None:
    ffmpeg_tree(tmp_path / "vcpkg", headers=FFMPEG_HEADERS[:1])  # avformat.h alone
    assert not finds_ffmpeg(tmp_path, tmp_path / "vcpkg")


def test_ffmpeg_tree_without_its_runtime_dlls_is_not_found(tmp_path: Path) -> None:
    ffmpeg_tree(tmp_path / "vcpkg", dlls=False)
    assert not finds_ffmpeg(tmp_path, tmp_path / "vcpkg")
