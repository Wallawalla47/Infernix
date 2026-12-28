from __future__ import annotations

import json
import logging
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

RESULT_SCHEMA_VERSION = 1


@dataclass
class ResultCounts:
    planned: int | None = None
    completed: int = 0
    scored: int = 0
    failed: int = 0
    skipped: int = 0


@dataclass
class DatasetResult:
    job_id: str
    backend: str
    dataset: str
    status: str
    primary_metric: str | None
    metrics: dict[str, Any]
    counts: ResultCounts
    duration_seconds: float
    artifacts: list[str] = field(default_factory=list)
    error: str | None = None
    # Live model identity captured when the job started; None when the backend cannot report one.
    identity: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "DatasetResult":
        """ValueError or TypeError for a record whose values are not of the fields' types."""
        value = dict(data)
        counts = value["counts"] = ResultCounts(**value["counts"])
        result = cls(**value)
        whole = [counts.completed, counts.scored, counts.failed, counts.skipped]
        if counts.planned is not None:
            whole.append(counts.planned)
        if any(isinstance(n, bool) or not isinstance(n, int) or n < 0 for n in whole):
            raise ValueError("the counts are not whole non-negative numbers")
        if not isinstance(result.metrics, dict):
            raise ValueError("metrics is not an object")
        if result.primary_metric is not None and not isinstance(result.primary_metric, str):
            raise ValueError("primary_metric is not a string")
        if result.identity is not None and (not isinstance(result.identity, str) or not result.identity):
            raise ValueError("identity is not a non-empty string")
        if isinstance(result.duration_seconds, bool) or not isinstance(result.duration_seconds, (int, float)):
            raise ValueError("duration_seconds is not a number")
        if not isinstance(result.artifacts, list):
            raise ValueError("artifacts is not a list")
        return result


def write_summary(
    run_dir: Path, run_id: str, status: str, results: list[DatasetResult]
) -> dict[str, Any]:
    payload = {
        "schema_version": RESULT_SCHEMA_VERSION,
        "run_id": run_id,
        "status": status,
        "provenance": run_provenance(results),
        "results": [result.to_dict() for result in results],
    }
    # summary.json is the authoritative terminal record; summary.md is a view of it, written after it and
    # replaced atomically. A view that cannot be written is reported, never allowed to fail the run whose
    # result is already published.
    _atomic_json(run_dir / "summary.json", payload)
    try:
        _write_markdown(run_dir, run_id, status, payload, results)
    except OSError as exc:
        logging.getLogger("infernix_eval").warning("summary.md was not updated: %s", exc)
    return payload


def _write_markdown(
    run_dir: Path, run_id: str, status: str, payload: dict[str, Any], results: list[DatasetResult]
) -> None:
    lines = [
        f"# Evaluation Summary: {run_id}",
        "",
        f"Status: `{status}`",
        f"Provenance: `{payload['provenance']['status']}`",
        "",
    ]
    lines.extend(
        [
            "| Job | Backend | Dataset | Status | Primary metric | Score | Completed | Failed | Duration |",
            "|---|---|---|---|---|---:|---:|---:|---:|",
        ]
    )
    for result in results:
        score = (
            result.metrics.get(result.primary_metric) if result.primary_metric else None
        )
        score_text = f"{score:.6f}" if isinstance(score, (int, float)) else "-"
        lines.append(
            f"| {_cell(result.job_id)} | {_cell(result.backend)} | {_cell(result.dataset)} | "
            f"{_cell(result.status)} | "
            f"{_cell(result.primary_metric) if result.primary_metric else '-'} | {score_text} | "
            f"{result.counts.completed} | "
            f"{result.counts.failed} | {result.duration_seconds:.1f}s |"
        )
    lines.append("")
    path = run_dir / "summary.md"
    tmp = path.with_suffix(".md.tmp")
    tmp.write_text("\n".join(lines), encoding="utf-8")
    tmp.replace(path)


def _cell(value: Any) -> str:
    """A label as one Markdown table cell: its separators and line breaks cannot end or split the cell."""
    text = str(value).replace("|", "\\|")
    return " ".join(text.splitlines()) if text.splitlines() else text


def run_provenance(results: list[DatasetResult]) -> dict[str, Any]:
    """Say whether the completed results came from one verified model identity.

    verified: every completed job recorded the same live identity.
    mixed: completed jobs recorded different identities (for example a resume after the
    model behind the alias changed).
    unverified: some completed job has no identity because its backend cannot report one.
    """
    completed = [result for result in results if result.status == "completed"]
    identities = sorted({result.identity for result in completed if result.identity})
    if len(identities) > 1:
        status = "mixed"
    elif not completed or not all(result.identity for result in completed):
        status = "unverified"
    else:
        status = "verified"
    return {"status": status, "identities": identities}


def load_summary(run_dir: Path) -> dict[str, Any]:
    path = run_dir / "summary.json"
    if not path.exists():
        raise FileNotFoundError(f"summary does not exist: {path}")
    return json.loads(path.read_text(encoding="utf-8"))


def _atomic_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    tmp.replace(path)
