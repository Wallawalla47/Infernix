"""Output-path rules shared by the Flash-Next tools that read a checkpoint or artifact and write a report: the report
may not be one of the inputs (it would replace what was just read or verified), and it is published by staged
replacement, so a failed write leaves no partial file."""

from __future__ import annotations

import os
from pathlib import Path


def _is_part_of(name: str, entry: str) -> bool:
    prefix = f"{entry}.part-"
    digits = name[len(prefix):]
    return name.startswith(prefix) and len(digits) == 4 and digits.isdigit()


def check_report_path(report: Path | None, inputs: list[Path | None]) -> None:
    """Refuses an output that names an input: the model's files, the artifact and its continuation files, the n-gram
    volume, ... A directory input stands for the files directly in it."""
    if report is None:
        return
    report = Path(report)
    candidates: list[Path] = []
    for item in inputs:
        if item is None:
            continue
        item = Path(item)
        if item.is_dir():
            candidates += [p for p in item.iterdir() if p.is_file()]
        elif item.suffix == ".infernix" and item.parent.is_dir():  # an entry and its continuation files
            candidates += [p for p in item.parent.iterdir() if p.suffix == ".infernix"]
        if item.parent.is_dir():  # the writer's continuation files: <entry name>.part-NNNN (tools/artifact/writer.py)
            candidates += [p for p in item.parent.iterdir() if _is_part_of(p.name, item.name)]
        candidates.append(item)
    target = os.path.normcase(os.path.abspath(report))
    for candidate in candidates:
        same = os.path.normcase(os.path.abspath(candidate)) == target or (
            report.exists() and candidate.exists() and os.path.samefile(report, candidate))
        if same:
            raise SystemExit(f"output {report} would overwrite an input: {candidate}")


def write_report_bytes(report: Path, data: bytes) -> None:
    """Publishes `data` at `report` by staged replacement."""
    report = Path(report)
    staged = report.with_name(f"{report.name}.{os.getpid()}.tmp")
    try:
        staged.write_bytes(data)
        os.replace(staged, report)
    finally:
        staged.unlink(missing_ok=True)


def write_report(report: Path, text: str) -> None:
    write_report_bytes(report, text.encode("utf-8"))
