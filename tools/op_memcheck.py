#!/usr/bin/env python3
"""NVIDIA's memcheck over the GPU operator tests: every kernel access outside its allocation, of a build tree as it is.

    python3.11 tools/op_memcheck.py BUILD [--config Release] [--match REGEX] [--skip REGEX] [--out DIR] [--list]

Runs each CTest entry labelled `gpu` and not `real` under `compute-sanitizer --tool memcheck`, one after the other, and writes each
report to DIR (default: BUILD/op_memcheck) as NAME.txt, the program's own output beside it as NAME.log. An entry passes when its program
does what it does without the checker (its exit code, or its skip code) and the checker names no error; a program that uses no GPU
passes as "no kernel". CUDA calls that fail are the program's to judge: some tests ask for more memory than there is. Exit code 1 when
an entry does not pass, when one that was asked for has not been built, and when there is none to run. The guards that the tests lay around their buffers find a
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

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tools import gpu_session  # noqa: E402

# Entries that do not work under the checker, tried on 27 December 2026 (none of them named an access outside a buffer):
UNSUITED = {
    "infernix_device_test": "spins for ever",
    "infernix_gpu_steps_test": "judges the times of its steps",
    "infernix_paged_prefix_cache_test": "one check needs a copy to be still under way, and the checker's calls are slower than the copy",
    "infernix_decode_graph_gated_test": "a copy behind a graph with conditional nodes fails with an unknown error",
    "infernix_decode_graph_gated_traced_test": "the same",
    "infernix_artifact_writer_interop_test": "a Python script; the program it runs is an entry of its own",
}

# Not an error of a kernel: the linear operators register some template kernels twice, and the runtime uses the first.
NOTICES = ("Duplicate entry kernels named",)


def entries(build: Path, config: str, match: str, skip: str) -> tuple[list[dict], list[str]]:
    """The CTest entries to run (name, command, folder, variables, limit and skip code), and the names of those asked for that have no
    program: CTest names a test that was registered and never built, without a command."""
    listed = subprocess.run(["ctest", "--test-dir", str(build), "-C", config, "-L", "gpu", "-LE", "real", "--show-only=json-v1"],
                            capture_output=True, text=True, encoding="utf-8", check=True)
    found, unbuilt = [], []
    for test in json.loads(listed.stdout)["tests"]:
        if test["name"] == "infernix_gpu_session":  # the runner owns the whole pass
            continue
        if not re.search(match, test["name"]) or (skip and re.search(skip, test["name"])):
            continue
        if "command" not in test:
            unbuilt.append(test["name"])
            continue
        properties = {p["name"]: p["value"] for p in test.get("properties", [])}
        found.append({"name": test["name"], "command": test["command"], "cwd": properties.get("WORKING_DIRECTORY", str(build)),
                      "env": dict(v.split("=", 1) for v in properties.get("ENVIRONMENT", [])),
                      "seconds": float(properties.get("TIMEOUT", 900)), "skip": properties.get("SKIP_RETURN_CODE")})
    return found, unbuilt


def errors(report: str) -> list[str]:
    """The titles of the errors in a report: `========= Invalid __global__ read of size 4`, whose details stand indented below."""
    titles = re.findall(r"^========= (\S.*)$", report, re.M)
    return [t for t in titles if not t.startswith(("COMPUTE-SANITIZER", "ERROR SUMMARY", "LEAK SUMMARY", "Target application", *NOTICES))]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("build", type=Path)
    parser.add_argument("--config", default="Release")
    parser.add_argument("--match", default="", help="only the entries whose name matches")
    parser.add_argument("--skip", default=f"^({'|'.join(UNSUITED)})$", help="entries to leave out (default: those that do not work under the checker)")
    parser.add_argument("--out", type=Path)
    parser.add_argument("--list", action="store_true", help="name the entries and run nothing")
    args = parser.parse_args()
    tests, unbuilt = entries(args.build, args.config, args.match, args.skip)
    if args.list:
        print("\n".join(t["name"] for t in tests))
        print("\n".join(f"# not built: {name}" for name in unbuilt))
        print("\n".join(f"# left out: {name}, {why}" for name, why in UNSUITED.items() if re.search(args.skip or "$^", name)))
        return 0
    if unbuilt:
        print(f"{len(unbuilt)} not built, so not checked: {', '.join(unbuilt[:8])}{' ...' if len(unbuilt) > 8 else ''}", flush=True)
    if not tests:
        print("nothing to run: no entry that was built matches")
        return 1
    sanitizer = shutil.which("compute-sanitizer") or shutil.which("compute-sanitizer", path=str(Path(os.environ.get("CUDA_PATH", "")) / "bin"))
    if not sanitizer:
        parser.error("compute-sanitizer is not on PATH (it comes with the CUDA toolkit)")
    out = (args.out or args.build / "op_memcheck").resolve() # each program runs in a folder of its own
    out.mkdir(parents=True, exist_ok=True)
    with gpu_session.session():
        return run_tests(tests, sanitizer, out, unbuilt)


def run_tests(tests, sanitizer, out, unbuilt):
    bad = []
    for test in tests:
        report = out / f"{test['name']}.txt"
        report.unlink(missing_ok=True)
        start = time.time()
        command = [sanitizer, "--tool", "memcheck", "--report-api-errors", "no", "--require-cuda-init", "no", "--log-file", str(report), *test["command"]]
        with open(report.with_suffix(".log"), "wb") as said:
            try:
                with gpu_session.child_options() as lease:
                    code = subprocess.run(command, cwd=test["cwd"], env={**os.environ, **test["env"]}, stdout=said, stderr=subprocess.STDOUT,
                                          timeout=10 * test["seconds"], **lease).returncode
            except subprocess.TimeoutExpired:
                code = None
        text = report.read_text(encoding="utf-8", errors="replace") if report.exists() else ""
        found = errors(text)
        ended = "ERROR SUMMARY" in text
        idle = not ended and text.strip("= \n") == "COMPUTE-SANITIZER" and (code == 0 or code == test["skip"])
        ended = ended or idle
        good = ended and not found and code is not None and (code == 0 or code == test["skip"])
        verdict = "ok (no kernel)" if good and idle else "ok" if good else "TIMEOUT" if code is None else "NO REPORT" if not ended else f"{len(found)} errors, exit {code}"
        print(f"{time.time() - start:7.1f} s  {test['name']}: {verdict}", flush=True)
        for title in dict.fromkeys(found):
            print(f"             {found.count(title)} x {title}", flush=True)
        if not good:
            bad.append(test["name"])
    print(f"{len(tests) - len(bad)} of {len(tests)} clean" + (f"; look at {', '.join(bad)} in {out}" if bad else "") +
          (f"; {len(unbuilt)} not built" if unbuilt else ""))
    return 1 if bad or unbuilt else 0


if __name__ == "__main__":
    sys.exit(main())
