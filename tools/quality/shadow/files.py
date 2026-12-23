"""File handling shared by the shadow's commands: capture reading and report publication."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

import numpy as np

from tools.file_set import FileSet


def model_inputs(artifact: str, ngram_volume: str | None = None) -> list[Path]:
    """The weight files a shadow run reads: the artifact's entry, every continuation part it declares and the n-gram
    volume."""
    from tools.quality.engine_compare import _artifact_files

    return [*_artifact_files(artifact), *([Path(ngram_volume)] if ngram_volume else [])]


def refuse_inputs_as_output(out: Path, inputs: list[Path], option: str = "--out") -> None:
    """A report is never written over a file the run reads (the same file by resolved name or by identity): the
    capture it just verified, or the model's weights, would be destroyed by its own report (RX-892, RX-1428)."""
    for source in inputs:
        same = out.resolve() == source.resolve()
        if not same and out.exists() and source.exists():
            same = os.path.samefile(out, source)
        if same:
            raise SystemExit(f"{option} {out} is also an input of this run ({source}): choose another output file")


def publish_json(path: Path, payload: dict) -> None:
    """The report in one step: written into a new file beside its destination (never an existing one, which could be
    an input), then moved over it."""
    with FileSet() as files:
        files.stage(path).write_text(json.dumps(payload, indent=1) + "\n", encoding="utf-8")
        files.publish()


def read_capture_rows(path: Path, vocab: int, rows: int) -> np.ndarray:
    """A capture's logits as `rows` rows of `vocab` little-endian binary32 values, read through one handle whose size
    is checked against the metadata's: a partly written file (even a few bytes of one value) is refused (RX-891)."""
    expected = 4 * vocab * rows
    with path.open("rb") as handle:
        size = os.fstat(handle.fileno()).st_size
        if size != expected:
            raise SystemExit(f"{path} holds {size} bytes, its metadata names {rows} rows of {vocab} binary32 "
                             f"values ({expected} bytes): an interrupted or foreign capture")
        data = handle.read(expected)
    if len(data) != expected:
        raise SystemExit(f"{path}: read {len(data)} of {expected} bytes")
    return np.frombuffer(data, dtype="<f4")


def capture_digest(prefix: Path) -> str | None:
    """The SHA-256 of a capture (PREFIX.json, then PREFIX.f32), by which a result says what it compared; None when a
    file of it is missing."""
    digest = hashlib.sha256()
    try:
        for suffix in (".json", ".f32"):
            with Path(str(prefix) + suffix).open("rb") as handle:
                while block := handle.read(1 << 20):
                    digest.update(block)
    except OSError:
        return None
    return digest.hexdigest()


def check_capture_artifact(meta: dict, artifact: str) -> None:
    """The artifact given is the one the capture was made from (the capture records the path it ran on): another
    checkpoint of the same vocabulary would otherwise prove or disprove the wrong model (RX-894)."""
    recorded = meta.get("artifact")
    if not recorded:
        raise SystemExit("the capture's metadata names no artifact: its model cannot be checked")
    given, named = Path(artifact), Path(recorded)
    if given.exists() and named.exists():
        same = os.path.samefile(given, named)
    else:
        same = given.resolve() == named.resolve()
    if not same:
        raise SystemExit(f"the capture was made from {recorded}, not {artifact}: compare it with the artifact it "
                         "was captured from")
