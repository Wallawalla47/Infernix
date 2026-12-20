"""Verify a pinned Windows private Muse runner and package its native media receipt."""

from __future__ import annotations

import argparse
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from typing import Any

if __package__:
    from . import media_qualification as contract
else:
    import media_qualification as contract

OBSERVATION_SCHEMA = "muse-native-private-media-observation.v1"
ARM_ENV = "INFERNIX_TEST_MUSE_PRIVATE_MEDIA_ARM"
PERMIT_ENV = "INFERNIX_RUN_MUSE_PRIVATE_MEDIA"
TARGET_ENV = "INFERNIX_TEST_MUSE_TARGET_ARTIFACT"
VISION_ENV = "INFERNIX_TEST_MUSE_VISION_ARTIFACT"
EXPORT_ENV = "INFERNIX_MUSE_PRIVATE_MEDIA_EXPORT_DIR"
PLAN_ENV = "INFERNIX_MUSE_PRIVATE_MEDIA_PLAN_SHA256"
FILE_KEYS = ("runner_sha256", "target_artifact_sha256", "vision_artifact_sha256")


def stamp(path: Path) -> tuple[int, ...]:
    stat = path.stat()
    return stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns


def verify_files(paths: tuple[Path, Path, Path], native: dict[str, Any]) -> dict[Path, tuple[int, ...]]:
    contract.require(len(set(paths)) == len(FILE_KEYS), "native runner, target and vision must be distinct files")
    stamps = {}
    for path, key in zip(paths, FILE_KEYS):
        contract.require(path.is_file(), f"{key} is not a regular file")
        before = stamp(path)
        contract.require(contract.file_sha(path) == native[key], f"{key} does not match frozen plan")
        contract.require(stamp(path) == before, f"{key} changed while hashing")
        stamps[path] = before
    return stamps


def verify_checkout(source: Path, expected_git: str) -> None:
    def git(*args: str) -> str:
        return subprocess.check_output(["git", "-C", str(source), *args], encoding="utf-8", timeout=30).strip()

    contract.require(git("rev-parse", "HEAD") == expected_git, "source revision does not match native plan pin")
    contract.require(not git("status", "--porcelain", "--untracked-files=normal"),
                     "source checkout must be clean when capturing the pinned native runner")


def package_observation(folder: Path, out_dir: Path, plan_sha: str, plan: dict[str, Any]) -> Path:
    observation = contract.json_file(folder / "observations.json")
    contract.require(set(observation) == {"schema", "plan_sha256", "rows", "logits_sha256"} and
                     observation["schema"] == OBSERVATION_SCHEMA and observation["plan_sha256"] == plan_sha,
                     "native raw receipt lacks the expected schema or run/plan binding")
    stage = {"schema": contract.RECEIPT_SCHEMA, "role": "native", "plan_sha256": plan_sha,
             "stage": contract.STAGE, "provenance": plan["roles"]["native"], "rows": observation["rows"],
             "logits_sha256": observation["logits_sha256"]}
    scratch_json = folder / "native.json"
    scratch_words = folder / "native.f32"
    contract.require(not scratch_words.exists(), "native runner unexpectedly wrote a final raw filename")
    (folder / "raw.f32").rename(scratch_words)
    contract.write_json(scratch_json, stage)
    rows = contract.planned_rows(plan)
    _, _, checked = contract.check_capture(scratch_json, "native", plan_sha, plan, rows)
    # Validate finite post-softcap values and the full binary width before publishing.
    contract.dense_words(scratch_words, len(rows), checked["logits_sha256"], "native")
    raw = contract.read_bytes(scratch_words, len(rows) * contract.VOCAB * 4)
    contract.require(contract.digest(raw) == checked["logits_sha256"], "native raw bytes changed during packaging")
    with (out_dir / "native.f32").open("xb") as f:
        f.write(raw)
    final = out_dir / "native.json"
    contract.write_json(final, checked)
    return final


def capture(source: Path, plan_path: Path, plan_sha: str, runner: Path, target: Path,
            vision: Path, out_dir: Path, timeout: int, *, run: bool) -> Path | None:
    if run:
        contract.require(os.name == "nt" and os.environ.get(PERMIT_ENV) == "1",
                         f"real native capture is Windows-only and requires {PERMIT_ENV}=1 under the GPU lease")
    source = source.resolve(strict=True)
    out_dir = out_dir.resolve()
    paths = (runner.resolve(strict=True), target.resolve(strict=True), vision.resolve(strict=True))
    plan = contract.read_plan(plan_path, plan_sha)
    native = plan["roles"]["native"]
    verify_checkout(source, native["git_revision"])
    # The artifact files are large. Stream-hash once per attempt, prior to
    # CUDA; recheck filesystem identity/stamps after the child exits.
    stamps = verify_files(paths, native)
    if not run:
        return None
    contract.require(contract.file_sha(plan_path) == plan_sha, "media plan changed before native capture")
    out_dir.mkdir(exist_ok=False)
    runner, target, vision = paths
    with tempfile.TemporaryDirectory(prefix="private-muse-native-", dir=out_dir) as temporary:
        requested_env = dict(os.environ)
        requested_env.update({ARM_ENV: "scalar", TARGET_ENV: str(target), VISION_ENV: str(vision),
                              EXPORT_ENV: temporary, PLAN_ENV: plan_sha})
        with (out_dir / "native.stdout.log").open("xb") as stdout, (out_dir / "native.stderr.log").open("xb") as stderr:
            result = subprocess.run([str(runner)], cwd=runner.parent, env=requested_env, stdout=stdout, stderr=stderr,
                                    timeout=timeout, creationflags=subprocess.CREATE_NO_WINDOW)
        contract.require(result.returncode == 0,
                         f"native runner exited {result.returncode}; see native.stdout.log and native.stderr.log")
        contract.require(all(stamp(path) == saved for path, saved in stamps.items()),
                         "runner or artifact changed during capture")
        verify_checkout(source, native["git_revision"])
        contract.require(contract.file_sha(plan_path) == plan_sha, "media plan changed during native capture")
        return package_observation(Path(temporary), out_dir, plan_sha, plan)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("source", "plan", "runner", "target", "vision", "out-dir"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--expected-plan-sha256", required=True)
    parser.add_argument("--timeout", type=int, default=3600)
    parser.add_argument("--run", action="store_true", help="run the private GPU executable (default: CPU preflight only)")
    args = parser.parse_args(argv)
    if args.timeout < 1:
        parser.error("--timeout must be positive")
    try:
        result = capture(args.source, args.plan, args.expected_plan_sha256, args.runner, args.target,
                         args.vision, args.out_dir, args.timeout, run=args.run)
        print(f"Native media diagnostic receipt: {result}" if result else
              "Native pins verified; CPU preflight only, no inference")
        return 0
    except (OSError, ValueError, KeyError, TypeError, subprocess.SubprocessError) as error:
        print(f"BLOCKED: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
