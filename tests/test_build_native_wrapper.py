"""build_native.bat keeps build-windows on Ninja Multi-Config (RX-202).

The wrapper runs in a temporary copy whose build-windows holds only a cache; it must act on the generator the
cache records, not on the presence of build.ninja (which plain Ninja writes as well). Neither run reaches a real
build: the fixture has no sources, so the configure that follows the deletion fails."""

from __future__ import annotations

import os
import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
VCVARS = Path(r"C:\Program Files\Microsoft Visual Studio\18\Community\VC\Auxiliary\Build\vcvars64.bat")

pytestmark = pytest.mark.skipif(not VCVARS.exists() or shutil.which("cmd") is None,
                                reason="needs the Visual Studio tools build_native.bat calls")


def wrapper(tmp_path: Path, generator: str, action: str, cached_pdfium: str | None = None,
            pdfium: str | None = None, unc: bool = False) -> tuple[subprocess.CompletedProcess, Path]:
    shutil.copy(ROOT / "build_native.bat", tmp_path / "build_native.bat")
    build = tmp_path / "build-windows"
    build.mkdir()
    cache = f"CMAKE_GENERATOR:INTERNAL={generator}\n"
    if cached_pdfium is not None:
        cache += f"PDFIUM_ROOT:PATH={cached_pdfium}\n"
    (build / "CMakeCache.txt").write_text(cache, encoding="utf-8")
    (build / "build.ninja").write_text("# stand-in\n", encoding="utf-8")
    env = {key: value for key, value in os.environ.items() if key != "PDFIUM_ROOT"}
    if pdfium is not None:
        env["PDFIUM_ROOT"] = pdfium
    script = str(tmp_path / "build_native.bat")
    caller = tmp_path
    if unc:  # the same file through the machine's administrative share: a UNC path, which `cd` cannot enter
        caller = tmp_path / "caller"  # an empty directory: where a wrapper that failed to enter its own would work
        caller.mkdir()
        script = "\\\\localhost\\" + script[0] + "$" + script[2:]
    result = subprocess.run(["cmd", "/c", script, action], capture_output=True, text=True, cwd=caller,
                            timeout=300, env=env)
    return result, build


@pytest.mark.parametrize("action", ["configure", "build"])
def test_a_single_config_ninja_tree_is_not_taken_for_multi_config(tmp_path: Path, action: str) -> None:
    result, build = wrapper(tmp_path, "Ninja", action)
    assert "another generator" in result.stdout
    assert not (build / "CMakeCache.txt").exists()  # deleted for the Multi-Config configure


@pytest.mark.parametrize("action", ["configure", "build"])
def test_a_multi_config_tree_is_kept(tmp_path: Path, action: str) -> None:
    result, build = wrapper(tmp_path, "Ninja Multi-Config", action)
    assert "another generator" not in result.stdout
    assert (build / "CMakeCache.txt").exists()


def test_a_tree_configured_without_pdfium_is_configured_again_once_one_is_named(tmp_path: Path) -> None:
    result, _ = wrapper(tmp_path, "Ninja Multi-Config", "build", pdfium=r"C:\pdfium\new")
    assert "configuring again" in result.stdout


def test_a_tree_configured_with_another_pdfium_is_configured_again(tmp_path: Path) -> None:
    result, _ = wrapper(tmp_path, "Ninja Multi-Config", "build", cached_pdfium="C:/pdfium/old", pdfium=r"C:\pdfium\new")
    assert "configuring again" in result.stdout


def test_a_tree_configured_with_the_named_pdfium_is_built_as_is(tmp_path: Path) -> None:
    result, _ = wrapper(tmp_path, "Ninja Multi-Config", "build", cached_pdfium="C:/pdfium/new", pdfium=r"C:\pdfium\new")
    assert "configuring again" not in result.stdout


@pytest.mark.skipif(not Path("//localhost/c$/Windows").exists(), reason="needs the administrative share")
def test_a_wrapper_started_through_a_unc_path_works_on_its_own_tree(tmp_path: Path) -> None:
    if tmp_path.drive.upper() != "C:":
        pytest.skip("the administrative share used is C$")
    result, build = wrapper(tmp_path, "Ninja", "build", unc=True)
    assert "another generator" in result.stdout  # it found the fixture's cache, not the caller's directory
    assert not (build / "CMakeCache.txt").exists()
