"""Codex PostToolUse hook: clang-format the C++/CUDA lines that an edit added.

Most source files differ from a clean clang-format of the whole file, so only the edit's own lines are
formatted (AGENTS.md). Without clang-format the hook does nothing. CLANG_FORMAT names another executable.
"""

import glob
import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

SOURCE_SUFFIXES = {".c", ".cc", ".cpp", ".cxx", ".h", ".hh", ".hpp", ".hxx", ".cu", ".cuh", ".inl"}
EXCLUDED_ROOTS = {"third_party"}
VISUAL_STUDIO = "C:/Program Files/Microsoft Visual Studio/*/*/VC/Tools/Llvm/x64/bin/clang-format.exe"


def find_clang_format() -> str | None:
    found = os.environ.get("CLANG_FORMAT") or shutil.which("clang-format")
    return found or max(glob.glob(VISUAL_STUDIO), default=None)


def edited_files(tool_input: dict) -> tuple[set[str], set[str] | None]:
    """The files an edit names, and the lines its patch adds (None when the input holds no patch)."""
    paths = {tool_input[key] for key in ("file_path", "path") if isinstance(tool_input.get(key), str)}
    patch = tool_input.get("command")
    if not isinstance(patch, str):
        return paths, None
    paths.update(re.findall(r"(?m)^\*\*\* (?:Add File|Update File|Move to): (.+?)\s*$", patch))
    return paths, {line[1:] for line in patch.splitlines() if line.startswith("+")}


def changed_lines(root: Path, file: Path) -> list[int]:
    """The 1-based lines that differ from HEAD; every line of a file that HEAD lacks."""
    name = file.relative_to(root).as_posix()
    git = ["git", "-C", str(root)]
    if subprocess.run([*git, "cat-file", "-e", f"HEAD:{name}"], capture_output=True).returncode != 0:
        return list(range(1, len(file.read_bytes().splitlines()) + 1))
    diff = subprocess.run(
        [*git, "diff", "-U0", "--no-color", "--no-ext-diff", "HEAD", "--", name],
        capture_output=True, check=True,
    ).stdout
    lines: list[int] = []
    for start, count in re.findall(rb"(?m)^@@ -\S+ \+(\d+)(?:,(\d+))? @@", diff):
        lines.extend(range(int(start), int(start) + int(count or 1)))
    return lines


def main() -> None:
    clang_format = find_clang_format()
    if clang_format is None:
        return
    # Git sets these for the alias that starts this hook on Windows; they would redirect the calls below.
    for name in ("GIT_DIR", "GIT_WORK_TREE", "GIT_PREFIX"):
        os.environ.pop(name, None)

    event = json.loads(sys.stdin.buffer.read())
    cwd = Path(event["cwd"]).resolve()
    top = subprocess.check_output(["git", "-C", str(cwd), "rev-parse", "--show-toplevel"])
    root = Path(top.decode().strip()).resolve()

    paths, added = edited_files(event.get("tool_input") or {})
    for path in sorted(paths):
        file = (cwd / path).resolve()
        if not file.is_relative_to(root) or not file.is_file() or file.suffix.lower() not in SOURCE_SUFFIXES:
            continue
        if file.relative_to(root).parts[0] in EXCLUDED_ROOTS:
            continue
        text = file.read_bytes().decode("utf-8", "replace").splitlines()
        lines = [n for n in changed_lines(root, file) if added is None or text[n - 1] in added]
        if lines:
            subprocess.run(
                [clang_format, "-i", "--style=file", "--fallback-style=none",
                 *(f"--lines={n}:{n}" for n in lines), str(file)],
                cwd=root, check=True,
            )


if __name__ == "__main__":
    main()
