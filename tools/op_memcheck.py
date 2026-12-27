#!/usr/bin/env python3
"""NVIDIA's memcheck over the GPU operator tests: every kernel access outside its allocation, of a build tree as it is.

    py -3.11 tools/op_memcheck.py BUILD [--config Release] [--match REGEX] [--skip REGEX] [--out DIR] [--list]

Runs each CTest entry labelled `gpu` and not `real` under `compute-sanitizer --tool memcheck`, one after the other, and writes each
report to DIR (default: BUILD/op_memcheck). An entry passes when its program does what it does without the checker (its exit code, or
its skip code) and the checker names no error. Exit code 1 when one does not. The guards that the tests lay around their buffers find a
write next to one; memcheck finds reads as well, and accesses far outside.

It cannot see an access inside another live allocation (a view into one arena), nor a race."""
import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

# Not an error of a kernel: the linear operators register some template kernels twice, and the runtime uses the first.
NOTICES = ("Duplicate entry kernels named",)


def entries(build: Path, config: str, match: str, skip: str) -> list[dict]:
    """The CTest entries to run: name, command, folder, variables, limit and skip code."""
    listed = subprocess.run(["ctest", "--test-dir", str(build), "-C", config, "-L", "gpu", "-LE", "real", "--show-only=json-v1"],
                            capture_output=True, text=True, encoding="utf-8", check=True)
    found = []
    for test in json.loads(listed.stdout)["tests"]:
        if "command" not in test or not re.search(match, test["name"]) or (skip and re.search(skip, test["name"])):
            continue
        properties = {p["name"]: p["value"] for p in test.get("properties", [])}
        found.append({"name": test["name"], "command": test["command"], "cwd": properties.get("WORKING_DIRECTORY", str(build)),
                      "env": dict(v.split("=", 1) for v in properties.get("ENVIRONMENT", [])),
                      "seconds": float(properties.get("TIMEOUT", 900)), "skip": properties.get("SKIP_RETURN_CODE")})
    return found


def errors(report: str) -> list[str]:
    """The titles of the errors in a report: `========= Invalid __global__ read of size 4`, whose details stand indented below."""
    titles = re.findall(r"^========= (\S.*)$", report, re.M)
    return [t for t in titles if not t.startswith(("COMPUTE-SANITIZER", "ERROR SUMMARY", "LEAK SUMMARY", "Target application", *NOTICES))]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("build", type=Path)
    parser.add_argument("--config", default="Release")
    parser.add_argument("--match", default="", help="only the entries whose name matches")
    parser.add_argument("--skip", default="^infernix_device_test$",
                        help="entries to leave out (default: %(default)s, which spun for ever under the checker, 27 December 2026)")
    parser.add_argument("--out", type=Path)
    parser.add_argument("--list", action="store_true", help="name the entries and run nothing")
    args = parser.parse_args()
    tests = entries(args.build, args.config, args.match, args.skip)
    if args.list:
        print("\n".join(t["name"] for t in tests))
        return 0
    sanitizer = shutil.which("compute-sanitizer") or shutil.which("compute-sanitizer", path=str(Path(os.environ.get("CUDA_PATH", "")) / "bin"))
    if not sanitizer:
        parser.error("compute-sanitizer is not on PATH (it comes with the CUDA toolkit)")
    out = args.out or args.build / "op_memcheck"
    out.mkdir(parents=True, exist_ok=True)
    bad = []
    for test in tests:
        report = out / f"{test['name']}.txt"
        report.unlink(missing_ok=True)
        start = time.time()
        command = [sanitizer, "--tool", "memcheck", "--log-file", str(report), *test["command"]]
        try:
            code = subprocess.run(command, cwd=test["cwd"], env={**os.environ, **test["env"]}, capture_output=True, timeout=10 * test["seconds"]).returncode
        except subprocess.TimeoutExpired:
            code = None
        text = report.read_text(encoding="utf-8", errors="replace") if report.exists() else ""
        found = errors(text)
        ended = "ERROR SUMMARY" in text
        good = ended and not found and code is not None and (code == 0 or code == test["skip"])
        verdict = "ok" if good else "TIMEOUT" if code is None else "NO REPORT" if not ended else f"{len(found)} errors, exit {code}"
        print(f"{time.time() - start:7.1f} s  {test['name']}: {verdict}", flush=True)
        for title in dict.fromkeys(found):
            print(f"             {found.count(title)} x {title}", flush=True)
        if not good:
            bad.append(test["name"])
    print(f"{len(tests) - len(bad)} of {len(tests)} clean" + (f"; look at {', '.join(bad)} in {out}" if bad else ""))
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
