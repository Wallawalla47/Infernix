"""The list of this machine's artifacts, shared by options.py, real_tests.py and tools/quality/certify.py (LOCAL.json).

One JSON object, one entry a key: {"q27": {"path": "E:/.../qwen3_8_27b_nvfp4-official.ninfer"}, ...}. "path" names a
file or a directory (an artifact, a tokenizer folder, a golden file, a test slice). The other fields are an artifact's
companions. A key that is absent means "not on this machine". A field this module does not know, or a file that does
not exist, is an error."""

from __future__ import annotations

import json
from pathlib import Path

FILE_FIELDS = ("path", "ngram_volume", "draft_model", "dspine_drafter", "loop_adapter", "lora")
FLAG_FIELDS = ("screened_heads",)
# The draft_model of an artifact that holds its drafter itself (tests/models/qwen4/dflash2_drafter.h).
BUNDLED = "bundled"


class ListError(Exception):
    """The list cannot be used as written."""


def load(file: str | Path) -> dict[str, dict]:
    try:
        entries = json.loads(Path(file).read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise ListError(f"{file}: cannot read the artifact list: {exc}") from exc
    if not isinstance(entries, dict):
        raise ListError(f"{file}: the artifact list must be a JSON object")
    problems = []
    for key, entry in entries.items():
        if not isinstance(entry, dict) or "path" not in entry:
            problems.append(f"{key}: an entry is an object with a \"path\"")
            continue
        for field, value in entry.items():
            if field in FLAG_FIELDS:
                if not isinstance(value, bool):
                    problems.append(f"{key}.{field}: expected true or false")
            elif field not in FILE_FIELDS:
                problems.append(f"{key}: unknown field \"{field}\" (known: {', '.join(FILE_FIELDS + FLAG_FIELDS)})")
            elif not isinstance(value, str) or not value:
                problems.append(f"{key}.{field}: expected a path")
            elif not (field == "draft_model" and value == BUNDLED) and not Path(value).exists():
                problems.append(f"{key}.{field}: no such file: {value}")
    if problems:
        raise ListError(f"{file}:\n  " + "\n  ".join(problems))
    return entries
