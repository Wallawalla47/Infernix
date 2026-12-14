"""The Docker build context and revision (RX-203, RX-207).

Docker is not run. `.dockerignore` is evaluated with Docker's rules (last matching pattern wins; a pattern that
matches a parent directory applies to what is inside it) against the tracked files and against local workspace
paths the image build must not receive; the Dockerfile must carry the source revision into the binaries."""

from __future__ import annotations

import re
import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
# What the Dockerfile's build needs: CMakeLists.txt reads these top-level inputs with BUILD_TESTING and
# benchmarks off (`add_subdirectory(tests)` and `bench` are not reached).
BUILD_INPUTS = ("CMakeLists.txt", "apps/", "cmake/", "include/", "src/", "third_party/")


def pattern_regex(pattern: str) -> re.Pattern:
    out, i = "", 0
    while i < len(pattern):
        if pattern.startswith("**/", i):
            out += "(?:.*/)?"
            i += 3
        elif pattern.startswith("**", i):
            out += ".*"
            i += 2
        elif pattern[i] == "*":
            out += "[^/]*"
            i += 1
        elif pattern[i] == "?":
            out += "[^/]"
            i += 1
        else:
            out += re.escape(pattern[i])
            i += 1
    return re.compile(out + r"\Z")


def in_context(path: str) -> bool:
    rules = []
    for line in (ROOT / ".dockerignore").read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line and not line.startswith("#"):
            negated = line.startswith("!")
            rules.append((negated, pattern_regex(line.lstrip("!"))))
    parts = path.split("/")
    parents = ["/".join(parts[:n]) for n in range(1, len(parts) + 1)]
    included = True
    for negated, regex in rules:
        if any(regex.match(p) for p in parents):
            included = negated
    return included


@pytest.mark.parametrize("path", [
    ".local/review-2026-12-13/notes.md", ".qwen/settings.json", "apps/launcher/web/node_modules/react/index.js",
    "node_modules/x.js", "scratch/huge.dat", "notes.txt", "tests/test_arena.cpp", "docs/serving.md",
    "build-windows/CMakeCache.txt", ".git/config", "src/core/__pycache__/x.pyc",
])
def test_workspace_data_is_not_sent_to_the_builder(path: str) -> None:
    assert not in_context(path)


@pytest.mark.skipif(shutil.which("git") is None, reason="needs git")
def test_every_tracked_build_input_is_in_the_context() -> None:
    tracked = subprocess.run(["git", "ls-files", "-z", "--", *BUILD_INPUTS], cwd=ROOT, check=True,
                             capture_output=True, text=True).stdout.split("\0")
    tracked = [p for p in tracked if p]
    assert len(tracked) > 100
    assert [p for p in tracked if not in_context(p)] == []


def test_the_dockerfile_builds_with_a_supplied_revision() -> None:
    text = (ROOT / "Dockerfile").read_text(encoding="utf-8")
    build_stage = text.split("AS build", 1)[1].split("\nFROM ", 1)[0]
    assert re.search(r"^ARG INFERNIX_BUILD_ID\s*$", build_stage, re.MULTILINE)  # no default: it must be supplied
    configure = build_stage[build_stage.index("cmake -S"):]
    assert 'test -n "$INFERNIX_BUILD_ID"' in build_stage  # an image without a revision is not built
    assert build_stage.index('test -n "$INFERNIX_BUILD_ID"') < build_stage.index("cmake -S")
    assert "grep" in configure and "INFERNIX_BUILD_ID" in configure  # the built binaries are checked for it
    assert "org.opencontainers.image.revision" in text.split("AS build", 1)[1].split("\nFROM ", 1)[1]
