"""The EngineHost model shelf's reuse key against rewritten artifacts (candidates RX-294, RX-295).

Writes split artifacts with the production writer and asks infernix_model_shelf_test for the key a start would reuse
weights under. A key that does not change when the weights do lets an EngineHost serve the old ones:
- the primary artifact rewritten in place with another ID and payload, every file keeping its size and time;
- a --draft-model companion's continuation volume rewritten (its bytes and time), its entry file untouched.
"""

from pathlib import Path
import os
import shutil
import subprocess
import sys
import tempfile

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from tools.artifact.schema import TensorSpec
from tools.artifact.writer import ArtifactWriter


def write(path: Path, seed: int) -> list[Path]:
    """A split artifact (several files) at `path`; returns its files, entry first."""
    data = bytes((index * 37 + seed) % 251 for index in range(130 * 130 * 2))
    with ArtifactWriter(
        path,
        [TensorSpec("matrix", (130, 130), "bf16", "contiguous_le_v1")],
        components={"text": {"config": {}}},
        bindings={"whole": {"object": "matrix"}},
        max_file_bytes=12288,
    ) as writer:
        writer.write_object("matrix", data)
    stem = path.name.split(".")[0]
    files = sorted(p for p in path.parent.iterdir() if p.name.startswith(stem))
    files.remove(path)
    return [path, *files]


def key(executable: str, *paths: Path) -> list[str]:
    result = subprocess.run([executable, "--key", *map(str, paths)], capture_output=True, text=True)
    if result.returncode:
        raise SystemExit(f"model key failed: {result.stderr.strip()}")
    return result.stdout.splitlines()


def main() -> int:
    executable = sys.argv[1]
    failures = 0
    with tempfile.TemporaryDirectory(prefix="infernix-model-shelf-") as temporary:
        root = Path(temporary)
        for name in ("live", "replacement", "companion", "refresh"):
            (root / name).mkdir()
        primary = write(root / "live" / "model.infernix", 11)
        replacement = write(root / "replacement" / "model.infernix", 99)
        companion = write(root / "companion" / "draft.infernix", 23)
        if len(primary) < 2 or len(companion) < 2 or len(replacement) != len(primary):
            raise SystemExit("the fixture did not write split artifacts")
        if any(a.stat().st_size != b.stat().st_size for a, b in zip(primary, replacement)):
            raise SystemExit("the replacement's files differ in size")

        before = key(executable, primary[0], companion[0])
        if key(executable, primary[0], companion[0]) != before:
            print("FAIL the key of unchanged artifacts changed")
            failures += 1

        # RX-294: another artifact at the same path, every file's size and time kept.
        times = [(p.stat().st_atime_ns, p.stat().st_mtime_ns) for p in primary]
        for live, new, (atime, mtime) in zip(primary, replacement, times):
            shutil.copyfile(new, live)
            os.utime(live, ns=(atime, mtime))
        replaced = key(executable, primary[0], companion[0])
        if replaced == before:
            print("FAIL a primary rewritten with another ID, sizes and times kept, has the same key")
            failures += 1

        # RX-295: the companion's continuation volume rewritten (bytes and time), its entry untouched.
        volume = companion[1]
        data = bytearray(volume.read_bytes())
        data[-1] ^= 0xFF
        volume.write_bytes(bytes(data))
        stat = volume.stat()
        os.utime(volume, ns=(stat.st_atime_ns, stat.st_mtime_ns + 5_000_000_000))
        if key(executable, primary[0], companion[0]) == replaced:
            print("FAIL a companion whose continuation volume was rewritten has the same key")
            failures += 1
    if failures == 0:
        print("model shelf key: a rewritten primary and a refreshed companion volume each change it")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
