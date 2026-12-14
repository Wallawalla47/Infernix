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
