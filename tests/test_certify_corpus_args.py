"""infernix-certify's checks of its corpus, outputs and window selection before any model loads (candidates DR-138,
DR-158, DR-939): an output may not be a document of the corpus, a window selection past the set is refused by every
command that has one, and a decode start whose 32-bit sum with the forced length would wrap is refused. No model is
needed: the artifact named does not exist, so a check that is not made fails later, on loading.

  python test_certify_corpus_args.py PATH/TO/infernix-certify
"""
import json
import subprocess
import sys
import tempfile
from pathlib import Path

certify = sys.argv[1]
failures = 0


def check(condition: bool, label: str) -> None:
    global failures
    if not condition:
        failures += 1
        print(f"FAIL: {label}", file=sys.stderr)


def manifest(directory: Path, name: str = "manifest.json", starts=(8,), forced: int = 8, window: int = 64) -> Path:
    for index in range(2):
        (directory / f"doc{index}.txt").write_text(f"document {index}", encoding="utf-8")
    path = directory / name
    path.write_text(json.dumps({"corpus_id": "tiny", "sets": {"main": {
        "window_tokens": window, "decode_tokens": forced, "decode_starts": list(starts),
        "documents": [{"id": f"doc{i}", "domain": "prose", "path": f"doc{i}.txt"} for i in range(2)]}}}),
        encoding="utf-8")
    return path


def run(directory: Path, command: str, corpus: Path, *extra: str) -> subprocess.CompletedProcess:
    argv = [certify, command, str(directory / "missing.infernix"), "--corpus", str(corpus)]
    return subprocess.run(argv + list(extra), capture_output=True, text=True, timeout=60)


with tempfile.TemporaryDirectory() as name:
    directory = Path(name)
    corpus = manifest(directory)
    before = (directory / "doc0.txt").read_bytes()

    # DR-138: an output naming a document of the corpus, by the command's own derived names.
    for command, extra in (("reference", []), ("mask", [])):
        result = run(directory, command, corpus, "--out", str(directory / "doc0.txt"), *extra)
        check(result.returncode == 2 and "the corpus document doc0" in result.stderr,
              f"{command} --out over a document was not refused ({result.returncode}: {result.stderr.strip()})")
    for command in ("prefill", "decode"):
        result = run(directory, command, corpus, "--reference", str(directory / "ref"),
                     "--out", str(directory / "doc1"))  # not a document: passes this check
        check("the corpus document" not in result.stderr, f"{command} refused an output that is no document")
    result = run(directory, "prefill", corpus, "--reference", str(directory / "ref"), "--out", str(directory / "doc0"))
    check("the corpus document" not in result.stderr, "an output beside the documents was refused")
    check((directory / "doc0.txt").read_bytes() == before, "a document changed")

    # IC-D427: a staging file is truncated on opening like the output itself. A document named as the reference's
    # (OUT.tmp), the rows of llama-rows named as its positions' (OUT.positions.csv.partial), and the artifact's n-gram
    # sidecar, which no argument names.
    staged = directory / "staged.json"
    (directory / "run.tmp").write_text("a document", encoding="utf-8")
    staged.write_text(json.dumps({"corpus_id": "tiny", "sets": {"main": {
        "window_tokens": 64, "decode_tokens": 8, "decode_starts": [8],
        "documents": [{"id": "doc0", "domain": "prose", "path": "run.tmp"}]}}}), encoding="utf-8")
    for command in ("reference", "mask"):
        result = run(directory, command, staged, "--out", str(directory / "run"))
        check(result.returncode == 2 and "the staging file of --out" in result.stderr,
              f"{command} staging over a document was not refused ({result.returncode}: {result.stderr.strip()})")
    check((directory / "run.tmp").read_text(encoding="utf-8") == "a document", "the staged document changed")
    rows = directory / "x.positions.csv.partial"
    rows.write_bytes(b"rows")
    result = subprocess.run([certify, "llama-rows", "--llama-base", str(directory / "base"), "--rows", str(rows),
                             "--out", str(directory / "x")], capture_output=True, text=True, timeout=60)
    check(result.returncode == 2 and "is the same file as --rows" in result.stderr,
          f"llama-rows staging over its rows was not refused ({result.returncode}: {result.stderr.strip()})")
    check(rows.read_bytes() == b"rows", "the rows changed")
    sidecar = directory / "missing.infernix.ngram"
    sidecar.write_bytes(b"volume")
    result = run(directory, "mask", corpus, "--out", str(sidecar))
    check(result.returncode == 2 and "the artifact's n-gram sidecar" in result.stderr,
          f"an output over the n-gram sidecar was not refused ({result.returncode}: {result.stderr.strip()})")
    check(sidecar.read_bytes() == b"volume", "the sidecar changed")
    sidecar.unlink()

    # DR-158: a selection past the set, in every command that takes one.
    for command, extra in (("reference", ["--out", str(directory / "r")]),
                           ("prefill", ["--reference", str(directory / "ref"), "--out", str(directory / "p")]),
                           ("decode", ["--reference", str(directory / "ref"), "--out", str(directory / "d")]),
                           ("capture", ["--out", str(directory / "c")])):
        result = run(directory, command, corpus, *extra, "--windows", "5")
        check(result.returncode == 2 and "is not a window of set main" in result.stderr,
              f"{command} --windows 5 on a two-window set was not refused ({result.returncode}: {result.stderr.strip()})")
        result = run(directory, command, corpus, *extra, "--windows", "1")
        check("is not a window" not in result.stderr, f"{command} refused a window of the set")

    # DR-939: a decode start whose sum with the forced length wraps 32 bits.
    wrapping = manifest(directory, "wrapping.json", starts=(4294967290,), forced=16, window=512)
    result = run(directory, "mask", wrapping, "--out", str(directory / "m"))
    check(result.returncode == 2 and "leaves no room in the window" in result.stderr,
          f"a wrapping decode start was accepted ({result.returncode}: {result.stderr.strip()})")
    fits = manifest(directory, "fits.json", starts=(496,), forced=16, window=512)
    result = run(directory, "mask", fits, "--out", str(directory / "m"))
    check("leaves no room" not in result.stderr, "a decode start that fits was refused")

    # RX-1358: a start listed twice would be decoded twice under two segment numbers; overlapping starts are fine.
    twice = manifest(directory, "twice.json", starts=(100, 200, 100), forced=16, window=512)
    result = run(directory, "mask", twice, "--out", str(directory / "m"))
    check(result.returncode == 2 and "is listed twice" in result.stderr,
          f"a repeated decode start was accepted ({result.returncode}: {result.stderr.strip()})")
    overlapping = manifest(directory, "overlap.json", starts=(100, 108), forced=16, window=512)
    result = run(directory, "mask", overlapping, "--out", str(directory / "m"))
    check("is listed twice" not in result.stderr, "overlapping distinct decode starts were refused")
if failures == 0:
    print("certify corpus checks: all checks passed")
sys.exit(1 if failures else 0)
