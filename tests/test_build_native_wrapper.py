"""build_native.bat keeps build-windows on Ninja Multi-Config (RX-202).

The wrapper runs in a temporary copy whose build-windows holds only a cache; it must act on the generator the
cache records, not on the presence of build.ninja (which plain Ninja writes as well). Neither run reaches a real
build: the fixture has no sources, so the configure that follows the deletion fails."""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
VCVARS = Path(r"C:\Program Files\Microsoft Visual Studio\18\Community\VC\Auxiliary\Build\vcvars64.bat")

pytestmark = pytest.mark.skipif(not VCVARS.exists() or shutil.which("cmd") is None,
                                reason="needs the Visual Studio tools build_native.bat calls")


def wrapper(tmp_path: Path, generator: str, action: str) -> tuple[subprocess.CompletedProcess, Path]:
    shutil.copy(ROOT / "build_native.bat", tmp_path / "build_native.bat")
    build = tmp_path / "build-windows"
    build.mkdir()
    (build / "CMakeCache.txt").write_text(f"CMAKE_GENERATOR:INTERNAL={generator}\n", encoding="utf-8")
    (build / "build.ninja").write_text("# stand-in\n", encoding="utf-8")
    result = subprocess.run(["cmd", "/c", str(tmp_path / "build_native.bat"), action],
                            capture_output=True, text=True, cwd=tmp_path, timeout=300)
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
