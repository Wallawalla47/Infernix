"""The files an Infernix v3 artifact entry declares: itself and its recorded continuation parts.

A sharded artifact is its entry plus the `files[1:]` parts its directory names beside it; the engine fails to
load when one is missing, so a benchmark tool that copies, stages or fingerprints an artifact must take the
whole declared set, not just the entry."""

from __future__ import annotations

import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


def declared_parts(entry: Path) -> list[Path] | None:
    """The continuation parts the entry's directory declares, beside it (empty for a single-file artifact), or None
    when the file is not a readable v3 entry (the engine will refuse it itself)."""
    from tools.artifact.reader import Artifact
    from tools.artifact.schema import ArtifactError

    try:
        with Artifact(entry) as artifact:
            return [entry.parent / file.path for file in artifact.directory.files[1:]]
    except (ArtifactError, OSError):
        return None
