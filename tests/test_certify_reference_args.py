"""infernix-certify verify's checks before any model loads (candidates RX-174, RX-175, RX-177): a reference's parts
written from different artifacts or settings are refused, a noisy reference that does not record its noise units and
scale needs them named, and a requested window outside the corpus set is refused instead of passing with nothing
compared. No model is needed: the artifact named does not exist, so a check that is not made fails later, on loading.

  python test_certify_reference_args.py PATH/TO/infernix-certify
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


def reference(directory: Path, name: str, manifest: Path, **fields) -> Path:
    """A reference part's metadata (verify reads the settings there before anything loads)."""
    meta = {"tool": "infernix-certify", "command": "reference", "artifact": str(directory / "missing.infernix"),
            "corpus": {"id": "tiny", "manifest": str(manifest), "content_hash": "0", "set": "main",
                       "window_tokens": 64},
            "route": "lossless", "kv_dtype": "bf16", "logits_dtype": "fp32", "noise_seed": 0,
            "expert_a4_activations": False, "load": {"prefill_signature": "sig"}}
    meta.update(fields)
    path = directory / name
    (directory / f"{name}.json").write_text(json.dumps(meta), encoding="utf-8")
    return path


def verify(directory: Path, parts: list[Path], *extra: str) -> subprocess.CompletedProcess:
    argv = [certify, "verify", str(directory / "missing.infernix")]
    for part in parts:
        argv += ["--reference", str(part)]
    return subprocess.run(argv + list(extra), capture_output=True, text=True, timeout=60)


with tempfile.TemporaryDirectory() as name:
    directory = Path(name)
    (directory / "doc0.txt").write_text("one window of text", encoding="utf-8")
    manifest = directory / "manifest.json"
    manifest.write_text(json.dumps({"corpus_id": "tiny", "sets": {"main": {
        "window_tokens": 64, "decode_tokens": 8, "decode_starts": [8],
        "documents": [{"id": "doc0", "domain": "prose", "path": "doc0.txt"}]}}}), encoding="utf-8")

    # RX-177: window 1 of a one-window set, alone or beside a valid one.
    plain = reference(directory, "plain", manifest)
    for windows in ("1", "0,1"):
        result = verify(directory, [plain], "--windows", windows)
        check(result.returncode != 0 and "is not a window of set main" in result.stderr,
              f"--windows {windows} on a one-window set was not refused ({result.returncode}: {result.stderr.strip()})")
    loads = verify(directory, [plain], "--windows", "0")
    check(loads.returncode != 0 and "is not a window" not in loads.stderr,
          "a valid window was refused before loading")

    # RX-175: parts from another artifact or another route.
    other_artifact = reference(directory, "other_artifact", manifest, artifact=str(directory / "other.infernix"))
    other_route = reference(directory, "other_route", manifest, route="design", kv_dtype="fp8")
    for part in (other_artifact, other_route):
        result = verify(directory, [plain, part])
        check(result.returncode != 0 and "different artifacts or settings" in result.stderr,
              f"parts {plain.name} and {part.name} were joined ({result.returncode}: {result.stderr.strip()})")
    moved = reference(directory, "moved", manifest, artifact=str(directory / "elsewhere" / "missing.infernix"))
    result = verify(directory, [plain, moved])
    check(result.returncode != 0 and "different artifacts" not in result.stderr,
          f"parts of one artifact file in another folder were refused ({result.stderr.strip()})")
    identity = {"artifact": [{"name": "a", "bytes": 1, "modified": 1}], "noise_units": 511, "noise_scale": 1.0}
    first = reference(directory, "first", manifest, identity=identity)
    changed = reference(directory, "changed", manifest, identity={**identity, "artifact": [{"name": "a", "bytes": 2,
                                                                                         "modified": 1}]})
    result = verify(directory, [first, changed])
    check(result.returncode != 0 and "different artifact files or settings" in result.stderr,
          f"parts of one path but different files were joined ({result.returncode}: {result.stderr.strip()})")

    # A single Nano file contains several weight sets. Its reference
    # arithmetic is independent of its choice of stored matrices.
    def nano(name, weights="served", experts="bf16", stored=None):
        settings = {"weights": weights, "reference_experts": experts}
        return reference(directory, name, manifest, route="design", kv_dtype="fp8-blocked",
                         load={"prefill_signature": "sig", "mistral5": settings},
                         identity={**identity, "route": "design", "kv_dtype": "fp8-blocked",
                                   "mistral5": stored or settings})

    served = nano("nano")
    for part in (nano("exact", weights="exact"), nano("mxfp8", experts="mxfp8")):
        result = verify(directory, [served, part])
        check(result.returncode != 0 and "different artifacts or settings" in result.stderr,
              f"joined incompatible Mistral 5 settings: {result.stderr}")
    result = verify(directory, [nano("bad", stored={"weights": "default", "reference_experts": "bf16"})])
    check(result.returncode != 0 and "disagree with the recorded identity" in result.stderr,
          f"ignored Mistral 5 weight identity: {result.stderr}")
    result = verify(directory, [served], "--weights", "default")
    check(result.returncode != 0 and "--weights" in result.stderr, "verify accepted a weight override")

    # RX-174: a noisy reference without its noise units and scale.
    noisy = reference(directory, "noisy", manifest, noise_seed=5)
    result = verify(directory, [noisy])
    check(result.returncode != 0 and "provenance incomplete" in result.stderr,
          f"a noisy reference without its noise units was verified with the defaults ({result.stderr.strip()})")
    named = verify(directory, [noisy], "--noise-units", "all", "--noise-scale", "0.5")
    check(named.returncode != 0 and "provenance incomplete" not in named.stderr,
          "named noise units and scale were not accepted for an old noisy reference")
    # DR-783: naming one of the two settings a reference lacks does not stand for the other.
    only_units = verify(directory, [noisy], "--noise-units", "all")
    check(only_units.returncode != 0 and "noise scale (provenance incomplete)" in only_units.stderr,
          f"--noise-units alone was taken for the noise scale too ({only_units.stderr.strip()})")
    only_scale = verify(directory, [noisy], "--noise-scale", "0.5")
    check(only_scale.returncode != 0 and "noise units (provenance incomplete)" in only_scale.stderr,
          f"--noise-scale alone was taken for the noise units too ({only_scale.stderr.strip()})")

    # DR-787: a part written before identities were recorded does not exempt the others from the comparison.
    legacy = reference(directory, "legacy", manifest)
    result = verify(directory, [first, legacy, changed])
    check(result.returncode != 0 and "different artifact files or settings" in result.stderr,
          f"two conflicting identities passed beside a legacy part ({result.returncode}: {result.stderr.strip()})")
    result = verify(directory, [first, legacy])
    check("different artifact files" not in result.stderr, "a legacy part beside one identified part was refused")

    # DR-788: the n-gram volume a reference was scored with must be named again, and be the same file.
    volume = directory / "tables.ngram"
    volume.write_bytes(b"abc")
    volume_identity = {"name": "tables.ngram", "bytes": 3, "modified": volume.stat().st_mtime_ns}
    with_volume = reference(directory, "with_volume", manifest, identity={**identity, "ngram_volume": volume_identity})
    without_volume = reference(directory, "without_volume", manifest, identity={**identity, "ngram_volume": None})
    result = verify(directory, [with_volume])
    check(result.returncode != 0 and "tables.ngram: pass that file as --ngram-volume" in result.stderr,
          f"a reference scored with a volume was verified without one ({result.stderr.strip()})")
    other = directory / "other.ngram"
    other.write_bytes(b"abcdef")
    result = verify(directory, [with_volume], "--ngram-volume", str(other))
    check(result.returncode != 0 and "is not the file the reference was written with" in result.stderr,
          f"another volume was accepted ({result.stderr.strip()})")
    result = verify(directory, [without_volume], "--ngram-volume", str(volume))
    check(result.returncode != 0 and "written without an n-gram volume" in result.stderr,
          f"a volume was accepted for a reference scored without one ({result.stderr.strip()})")
    result = verify(directory, [without_volume])
    check("n-gram volume" not in result.stderr, "a reference without a volume was refused for one")
    # ...and the artifact's own sidecar (<artifact>.ngram), which the Engine reads without --ngram-volume, counts as the
    # volume the run reads.
    sidecar = directory / "missing.infernix.ngram"
    sidecar.write_bytes(b"sidecar")
    result = verify(directory, [without_volume])
    check(result.returncode != 0 and "but the Engine would read" in result.stderr,
          f"a reference scored without a volume was verified beside the artifact's sidecar ({result.stderr.strip()})")
    result = verify(directory, [with_volume])
    check(result.returncode != 0 and "missing.infernix.ngram is not the file the reference was written with" in
          result.stderr, f"the artifact's sidecar was not compared with the recorded volume ({result.stderr.strip()})")
    sidecar.unlink()

    recorded = reference(directory, "recorded", manifest, noise_seed=5, noise_units=3, noise_scale=0.25)
    result = verify(directory, [recorded])
    check(result.returncode != 0 and "provenance incomplete" not in result.stderr,
          "a reference that records its noise settings was refused")
if failures == 0:
    print("certify reference checks: all checks passed")
sys.exit(1 if failures else 0)
