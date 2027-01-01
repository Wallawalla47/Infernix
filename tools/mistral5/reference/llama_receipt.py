"""Run the pinned CPU probe and bind completed captures to the bytes used by the audit."""

import argparse
import hashlib
import json
from pathlib import Path
import re
import shutil
import struct
import subprocess
import time

COMMIT = "80ca635e13fe0baadbb82861e5937b0400ce7ba2"
VOCAB = 262144
OUTPUTS = ("profile.txt", "ids.i32", "pieces.bin", "prefill.f32", "decode.f32")


def parts(path):
    path = path.resolve(strict=True)
    match = re.fullmatch(r"(.+)-(\d{5})-of-(\d{5})\.gguf", path.name)
    if not match:
        return [path]
    prefix, first, count = match.groups()
    if first != "00001" or int(count) < 1:
        raise ValueError("expected the first GGUF part")
    return [path.with_name(f"{prefix}-{i:05}-of-{count}.gguf") for i in range(1, int(count) + 1)]


def signature(path):
    s = path.stat()
    return s.st_dev, s.st_ino, s.st_size, s.st_mtime_ns, s.st_ctime_ns


class Snapshot:
    """Hash each physical input once per audit, including multi-history comparisons."""

    def __init__(self):
        self.files = {}
        self.seconds = 0.0

    def digest(self, path):
        path = path.absolute()
        if path not in self.files:
            start = time.perf_counter()
            stat = signature(path)
            with path.open("rb") as stream:
                digest = hashlib.file_digest(stream, "sha256").hexdigest()
            self.files[path] = stat, digest
            self.seconds += time.perf_counter() - start
        return self.files[path][1]

    def finish(self):
        for path, (before, _) in self.files.items():
            if signature(path) != before:
                raise ValueError(f"file changed during capture or comparison: {path}")
        print(f"receipt digests: {len(self.files)} files, {self.seconds:.3f} s", flush=True)


def inputs(snapshot, gguf):
    probe = shutil.which("nano-llama-capture")
    if not probe:
        raise ValueError("nano-llama-capture must be on PATH")
    probe = Path(probe).resolve()
    return dict(probe=str(probe), executable_sha256=snapshot.digest(probe),
                gguf=[dict(path=str(p), sha256=snapshot.digest(p)) for p in parts(gguf)])


def receipt(snapshot, model, directory, tokens):
    outputs = {name: snapshot.digest(directory / name) for name in OUTPUTS}
    if not 2 <= len(tokens) <= 4096 or not all(0 <= t < VOCAB for t in tokens):
        raise ValueError("invalid forced history")
    if (directory / "ids.i32").read_bytes() != struct.pack(f"<{len(tokens)}i", *tokens):
        raise ValueError("different forced history")
    if any((directory / name).stat().st_size != 4 * len(tokens) * VOCAB for name in ("prefill.f32", "decode.f32")):
        raise ValueError("incomplete logits")
    build, context, arithmetic = (directory / "profile.txt").read_text(encoding="ascii").splitlines()
    commit, llama, ggml = build.split()
    if len(commit) < 7 or not COMMIT.startswith(commit) or llama not in ("1.2.0", "1.2.0-dev"):
        raise ValueError("wrong llama.cpp build")
    width = max(128, len(tokens))
    if (list(map(int, context.split())) != [((width + 255) // 256) * 256, width, width, 8, 8, VOCAB]
            or arithmetic.lower().split() != ["0", "bf16", "bf16", "1"]):
        raise ValueError("unexpected llama.cpp reference profile")
    return dict(model=model, outputs=outputs, profile=dict(fork=COMMIT, llama=llama, ggml=ggml,
                context=int(context.split()[0]), batch=width, ubatch=width, threads=8, threads_batch=8,
                vocab=VOCAB, gpu_layers=0, flash_attention=False, kv="bf16"),
                tokens=tokens, positions=list(range(len(tokens))))


def verify(snapshot, model, directory, tokens):
    path = directory / "receipt.json"
    if not path.is_file():
        raise ValueError("missing completed llama.cpp capture receipt")
    digest = snapshot.digest(path)
    if json.loads(path.read_text(encoding="utf-8")) != receipt(snapshot, model, directory, tokens):
        raise ValueError("llama.cpp capture receipt mismatch")
    return digest


def capture(gguf, history, directory):
    if directory.exists():
        raise ValueError("need a fresh output directory")
    snapshot = Snapshot()
    model = inputs(snapshot, gguf)
    snapshot.digest(history)
    tokens = list(map(int, history.read_text(encoding="ascii").split()))
    subprocess.run([model["probe"], model["gguf"][0]["path"], history, directory], check=True)
    result = receipt(snapshot, model, directory, tokens)
    snapshot.finish()
    temporary = directory / "receipt.tmp"
    temporary.write_text(json.dumps(result, indent=2), encoding="utf-8")
    temporary.rename(directory / "receipt.json")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("gguf", "history", "directory"):
        parser.add_argument(arg, type=Path)
    args = parser.parse_args()
    capture(args.gguf, args.history, args.directory)
