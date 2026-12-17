"""cmake/GenerateBuildId.cmake: the id the binaries record (RX-194, RX-200).

The script is run as the build runs it (`cmake -DSRC_DIR= -DOUT= -P`), against a throwaway Git repository or
an exported source tree, with INFERNIX_BUILD_ID unset, empty and supplied."""

from __future__ import annotations

import os
import re
import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "cmake" / "GenerateBuildId.cmake"

pytestmark = pytest.mark.skipif(shutil.which("cmake") is None or shutil.which("git") is None,
                                reason="needs cmake and git")


def git(cwd: Path, *args: str) -> str:
    result = subprocess.run(["git", "-c", "user.name=t", "-c", "user.email=t@example.invalid", *args],
                            cwd=cwd, check=True, capture_output=True, text=True)
    return result.stdout.strip()


def make_repo(path: Path, tag: str = "windows-2026.12.11") -> None:
    path.mkdir(parents=True)
    git(path, "init", "-q")
    (path / "CMakeLists.txt").write_text("project(x)\n", encoding="utf-8")
    git(path, "add", "CMakeLists.txt")
    git(path, "commit", "-q", "-m", "init")
    git(path, "tag", tag)


def stamp(src: Path, out: Path, override: str | None) -> tuple[str, str]:
    """Runs the script; returns the id it wrote and its stderr."""
    env = {key: value for key, value in os.environ.items() if key != "INFERNIX_BUILD_ID"}
    if override is not None:
        env["INFERNIX_BUILD_ID"] = override
    header = out / "generated" / "infernix_build_id.h"
    result = subprocess.run(["cmake", f"-DSRC_DIR={src.as_posix()}", f"-DOUT={header.as_posix()}",
                             "-P", str(SCRIPT)], env=env, capture_output=True, text=True, check=True)
    match = re.search(r'#define INFERNIX_BUILD_ID "([^"]*)"', header.read_text(encoding="utf-8"))
    assert match, header.read_text(encoding="utf-8")
    return match.group(1), result.stderr


def test_supplied_id_overrides_git_in_a_checkout(tmp_path: Path) -> None:
    make_repo(tmp_path / "repo")
    assert stamp(tmp_path / "repo", tmp_path / "out", "windows-confirmed-override")[0] == "windows-confirmed-override"


def test_a_supplied_id_naming_another_commit_is_marked(tmp_path: Path) -> None:
    # RX-810: the checkout is one commit past the tag the override names.
    repo = tmp_path / "repo"
    make_repo(repo)
    (repo / "notes.txt").write_text("later\n", encoding="utf-8")
    git(repo, "add", "notes.txt")
    git(repo, "commit", "-q", "-m", "later")
    identity, stderr = stamp(repo, tmp_path / "out", "windows-2026.12.11")
    assert identity == "windows-2026.12.11-not-head" and "names commit" in stderr
    git(repo, "tag", "windows-2026.12.12")
    assert stamp(repo, tmp_path / "head", "windows-2026.12.12")[0] == "windows-2026.12.12"  # names HEAD: kept


def test_unset_and_empty_override_use_git(tmp_path: Path) -> None:
    make_repo(tmp_path / "repo")
    assert stamp(tmp_path / "repo", tmp_path / "unset", None)[0] == "windows-2026.12.11"
    assert stamp(tmp_path / "repo", tmp_path / "empty", "")[0] == "windows-2026.12.11"


def test_supplied_id_names_an_exported_source_tree(tmp_path: Path) -> None:
    (tmp_path / "export").mkdir()
    assert stamp(tmp_path / "export", tmp_path / "out", "windows-2026.12.12")[0] == "windows-2026.12.12"


def test_exported_source_tree_without_an_id_is_unknown(tmp_path: Path) -> None:
    (tmp_path / "export").mkdir()
    identity, stderr = stamp(tmp_path / "export", tmp_path / "out", None)
    assert identity == "unknown"
    assert "unavailable" in stderr


def test_source_tree_below_another_repository_is_not_attributed_to_it(tmp_path: Path) -> None:
    make_repo(tmp_path / "repo")
    child = tmp_path / "repo" / "extracted"
    child.mkdir()
    identity, _ = stamp(child, tmp_path / "out", None)
    assert identity == "unknown"  # not the enclosing repository's tag
    assert stamp(child, tmp_path / "supplied", "windows-2026.12.12")[0] == "windows-2026.12.12"


@pytest.mark.parametrize("tag", ["OFF", "0", "NO", "FALSE"])
def test_false_like_tag_is_still_the_id(tmp_path: Path, tag: str) -> None:
    make_repo(tmp_path / "repo", tag=tag)  # CMake would call these strings false in an `if(<variable>)`
    assert stamp(tmp_path / "repo", tmp_path / "out", None)[0] == tag
    assert stamp(tmp_path / "repo", tmp_path / "supplied", tag)[0] == tag


def test_backslash_in_a_supplied_id_is_a_valid_c_literal(tmp_path: Path) -> None:
    (tmp_path / "export").mkdir()
    stamp(tmp_path / "export", tmp_path / "out", "C:\\build\\x\"y")
    text = (tmp_path / "out" / "generated" / "infernix_build_id.h").read_text(encoding="utf-8")
    assert '#define INFERNIX_BUILD_ID "C:\\\\build\\\\x\\"y"' in text  # the C literal reads back as C:\build\x"y


def test_supplied_id_does_not_hide_a_dirty_product_tree(tmp_path: Path) -> None:
    make_repo(tmp_path / "repo")
    (tmp_path / "repo" / "CMakeLists.txt").write_text("project(y)\n", encoding="utf-8")
    assert stamp(tmp_path / "repo", tmp_path / "out", "windows-2026.12.12")[0] == "windows-2026.12.12-dirty"
    assert stamp(tmp_path / "repo", tmp_path / "git", None)[0] == "windows-2026.12.11-dirty"
    # An id that already says so (`git describe --dirty`, the Dockerfile's build argument) is not marked twice.
    assert stamp(tmp_path / "repo", tmp_path / "twice", "windows-2026.12.11-dirty")[0] == "windows-2026.12.11-dirty"
