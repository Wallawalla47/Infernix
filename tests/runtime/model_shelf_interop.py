"""The EngineHost model shelf's reuse key against rewritten artifacts (candidates RX-294, RX-295).

Writes split artifacts with the production writer and asks infernix_model_shelf_test for the key a start would reuse
weights under. A key that does not change when the weights do lets an EngineHost serve the old ones:
- the primary artifact rewritten in place with another ID and payload, every file keeping its size and time;
- a --draft-model companion's continuation volume rewritten (its bytes and time), its entry file untouched;
- a --lora adapter's adapter_config.json edited (alpha), for the folder and the weights-file form, while another file
  beside the adapter's own leaves the key alone (RX-314).
It also runs the executable's --self checks of the shelf's lease and give-back contracts (RX-319, RX-320).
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


def key(executable: str, *paths: Path | str, cwd: Path | None = None) -> list[str]:
    result = subprocess.run([executable, "--key", *map(str, paths)], capture_output=True, text=True, cwd=cwd)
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

        # RX-1158: the same companion named by a relative spelling is the same model as its absolute one.
        if key(executable, primary[0], companion[0].name, cwd=companion[0].parent) != key(executable, primary[0], companion[0]):
            print("FAIL a companion named relatively has another key than its absolute spelling")
            failures += 1

        # RX-935: a reader opened by a relative path still opens the continuation parts after the working directory changed.
        result = subprocess.run([executable, "--cwd-read", primary[0].name, str(root)], capture_output=True, text=True,
                                cwd=primary[0].parent)
        if result.returncode:
            print(f"FAIL a continuation read after a working directory change: {result.stderr.strip()}")
            failures += 1

        # RX-1160: a companion whose continuation part is missing or cut short (a download in progress) is not offered
        # beside the model; the complete one is.
        beside = root / "beside"
        beside.mkdir()
        main_model = write(beside / "model.infernix", 5)
        draft = write(beside / "draft.infernix", 6)

        def offered() -> list[str]:
            run = subprocess.run([executable, "--beside", str(main_model[0])], capture_output=True, text=True)
            if run.returncode:
                raise SystemExit(f"companion search failed: {run.stderr.strip()}")
            return run.stdout.split()

        if offered() != ["draft.infernix"]:
            print(f"FAIL a complete companion was not offered: {offered()}")
            failures += 1
        part = draft[-1]
        cut = part.read_bytes()
        part.write_bytes(cut[:-1])
        if offered():
            print(f"FAIL a companion with a cut continuation part was offered: {offered()}")
            failures += 1
        part.unlink()
        if offered():
            print(f"FAIL a companion with a missing continuation part was offered: {offered()}")
            failures += 1

        # RX-314: a --lora adapter's configuration (alpha scales every module), whichever form --lora took.
        adapter = root / "adapter"
        adapter.mkdir()
        weights = adapter / "adapter_model.safetensors"
        config = adapter / "adapter_config.json"
        weights.write_bytes(bytes(range(64)))
        original = '{"r": 8, "lora_alpha": 8}'
        for form in (adapter, weights):
            config.write_text(original)
            stat = config.stat()
            base = lora_key(executable, primary[0], form, weights, config)
            if lora_key(executable, primary[0], form, weights, config) != base:
                print(f"FAIL the key of an unchanged adapter ({form.name}) changed")
                failures += 1
            (adapter / "notes.txt").write_text("unrelated")
            if lora_key(executable, primary[0], form, weights, config) != base:
                print(f"FAIL a file beside the adapter's own changed the key ({form.name})")
                failures += 1
            (adapter / "notes.txt").unlink()
            # Alpha 8 -> 9: the same size, the timestamp restored (only the content tells).
            config.write_text(original.replace("8}", "9}"))
            os.utime(config, ns=(stat.st_atime_ns, stat.st_mtime_ns))
            if lora_key(executable, primary[0], form, weights, config) == base:
                print(f"FAIL an equal-size edit of lora_alpha, timestamp kept, has the same key ({form.name})")
                failures += 1
            # Alpha 8 -> 16: another size.
            config.write_text(original.replace("8}", "16}"))
            if lora_key(executable, primary[0], form, weights, config) == base:
                print(f"FAIL a changed lora_alpha has the same key ({form.name})")
                failures += 1

        # RX-319 and RX-320: the give-back and lease contracts (no Model needed).
        result = subprocess.run([executable, "--self"], capture_output=True, text=True)
        if result.returncode:
            print(f"FAIL shelf self-test (exit {result.returncode}): {result.stderr.strip()}")
            failures += 1
    if failures == 0:
        print("model shelf key: a rewritten primary, a refreshed companion volume and an edited adapter "
              "configuration each change it; the lease and give-back contracts hold")
    return 1 if failures else 0


def lora_key(executable: str, primary: Path, form: Path, weights: Path, config: Path) -> list[str]:
    """The key of a start with --lora `form`, whose files the loader resolved to `weights` and `config`."""
    return key(executable, primary, "--lora", form, "--lora-weights", weights, "--lora-config", config)


if __name__ == "__main__":
    raise SystemExit(main())
