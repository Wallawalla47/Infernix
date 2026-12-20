"""Fetch public, pinned Muse quality reference inputs. No CUDA or inference."""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import shutil

from tools.muse_glimmer.prepare import Pin, _SMALL_BYTES, _locked, ensure_source
from tools.muse_glimmer.reference.capture_dense_reference import source_pin, verify_source


def reference_source_plan(precision: str) -> tuple[Pin, ...]:
    if precision not in ("bf16", "nvfp4"):
        raise ValueError("choose bf16 or nvfp4")
    upstream = source_pin(precision)
    return tuple(
        Pin(
            "muse-reference-" + precision,
            upstream["repo"],
            upstream["revision"],
            name,
            info["sha256"],
            info["bytes"] if name.endswith(".safetensors") or info["bytes"] > _SMALL_BYTES else None,
        )
        for name, info in sorted(upstream["files"].items())
    )


def prepare_reference(
    source_root: Path, receipt: Path, precision: str, *, offline: bool, workers: int = 2
) -> Path:
    if not 1 <= workers <= 3:
        raise ValueError("use between 1 and 3 simultaneous reference downloads")
    if receipt.exists() or receipt.is_symlink():
        raise FileExistsError(f"refusing to overwrite a source receipt: {receipt}")
    pins = reference_source_plan(precision)
    known = source_pin(precision)["files"]
    root = source_root.resolve()
    model = pins[0].path(root).parent
    with _locked(root):
        if not offline:
            missing = sum(
                known[p.name]["bytes"]
                for p in pins
                if not p.path(root).exists()
            )
            # Conservative: allow for restarts and do not count unknown partial
            # bytes as meeting this requirement.
            if missing > shutil.disk_usage(root).free:
                raise OSError(f"need {missing:,} free bytes for the remaining pinned snapshot")
        with ThreadPoolExecutor(max_workers=workers) as workers_pool:
            def take(pin: Pin) -> Path:
                return ensure_source(pin, root, offline=offline)

            tuple(workers_pool.map(take, pins))
        # The capture runner consumes its own format, with complete on-disk
        # SHA-256 verification and no extra shard or receipt overwrite.
        verify_source(model, precision, receipt)
    return model


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--precision", choices=("bf16", "nvfp4"), required=True)
    parser.add_argument("--source-root", type=Path, required=True)
    parser.add_argument("--receipt", type=Path)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--offline", action="store_true")
    parser.add_argument("--plan", action="store_true", help="list pinned items without touching disk or network")
    args = parser.parse_args()
    snapshot = source_pin(args.precision)
    pins = reference_source_plan(args.precision)
    model = pins[0].path(args.source_root).parent
    if args.plan:
        print(json.dumps({
            "model": str(model),
            "repo": snapshot["repo"],
            "revision": snapshot["revision"],
            "total_bytes": sum(value["bytes"] for value in snapshot["files"].values()),
            "files": sorted(snapshot["files"]),
        }, indent=2))
        return 0
    if args.receipt is None:
        parser.error("--receipt is required for preparation")
    model = prepare_reference(
        args.source_root, args.receipt, args.precision,
        offline=args.offline, workers=args.workers,
    )
    print(json.dumps({"model": str(model), "receipt": str(args.receipt)}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
