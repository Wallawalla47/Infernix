"""infernix-certify capture's arguments (candidates RX-140): a capture that would score no position is refused before
anything loads or any output exists. Position r predicts token r + 1, so at --every 16 the first scored position is 15
and needs at least 17 tokens. No model is needed: the artifact named does not exist.

  python test_certify_capture_args.py PATH/TO/infernix-certify
"""
import subprocess
import sys
import tempfile
from pathlib import Path

certify = sys.argv[1]
failures = 0


def capture(directory: Path, tokens: int, every: int) -> subprocess.CompletedProcess:
    return subprocess.run([certify, "capture", str(directory / "missing.infernix"), "--tokens", str(tokens), "--every",
                           str(every), "--out", str(directory / "cap")], capture_output=True, text=True, timeout=60)


def check(condition: bool, label: str) -> None:
    global failures
    if not condition:
        failures += 1
        print(f"FAIL: {label}", file=sys.stderr)


with tempfile.TemporaryDirectory() as name:
    directory = Path(name)
    refused = capture(directory, 16, 16)
    check(refused.returncode != 0 and "--tokens must exceed --every" in refused.stderr,
          f"16 tokens at --every 16 are refused for scoring no position ({refused.returncode}: {refused.stderr.strip()})")
    check(not any(directory.glob("cap*")), "the refused capture leaves no output")
    zero = capture(directory, 16, 0)
    check(zero.returncode != 0 and "--every must be positive" in zero.stderr, "--every 0 is refused")
    boundary = capture(directory, 17, 16)
    check(boundary.returncode != 0 and "--tokens must exceed" not in boundary.stderr,
          "17 tokens at --every 16 pass the check (and fail later, on the missing artifact)")
    check(not any(directory.glob("cap*")), "no output is left without a model either")
if failures == 0:
    print("certify capture arguments: all checks passed")
sys.exit(1 if failures else 0)
