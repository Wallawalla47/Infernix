"""Fetch, convert and audit the pinned Muse Glimmer 1.5 ModelOpt NVFP4 releases."""

from __future__ import annotations

import argparse
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from urllib.parse import quote
from urllib.request import Request, urlopen

from tools.artifact.reader import Artifact
from tools.convert import muse_glimmer as bf16, muse_glimmer_assistant as draft
from tools.convert import muse_glimmer_nvfp4 as target, muse_glimmer_vision as media
from tools.muse_glimmer.reference.artifact_audit import audit_artifact, unique_json

_KINDS = ("target", "assistant")  # the model (text, vision and DFlash2 drafter), and the drafter alone as a companion
_STEMS = {"target": "muse-glimmer-1.5-30b-nvfp4.infernix", "assistant": "muse-glimmer-1.5-30b-nvfp4-dflash2.infernix"}
_SMALL_BYTES = 512 * 1024
_RANGE_BYTES = 32 * 1024 * 1024
_READ_BYTES = 1024 * 1024
_JSON_LIMIT = 8 * 1024 * 1024
# This single small-file exception is LFS, so it uses the same resumable path as weight shards.
_TOKENIZER_BYTES = 28_129_897


@dataclass(frozen=True)
class Pin:
    family: str
    repo: str
    revision: str
    name: str
    sha256: str
    size: int | None = None

    def path(self, root: Path) -> Path:
        return root / f"{self.family}-{self.revision}" / self.name

    @property
    def url(self) -> str:
        return f"https://huggingface.co/{self.repo}/resolve/{self.revision}/{quote(self.name)}"


def source_plan(selected: tuple[str, ...]) -> tuple[Pin, ...]:
    """The pinned files the selected artifacts need: both hold the drafter, and the assistant's takes the target's metadata."""
    selected = set(selected)
    target_names = {"config.json", "model.safetensors.index.json", *bf16._RESOURCES}
    if "target" in selected:
        target_names.update(("hf_quant_config.json", "qat_quantization_spec.json"))
    pins = [
        Pin("target", target.SOURCE_REPO, target.SOURCE_REVISION, name, target._SMALL_FILES[name],
            _TOKENIZER_BYTES if name == "tokenizer.json" else None)
        for name in sorted(target_names)
    ]
    if "target" in selected:
        pins.append(Pin("target", target.SOURCE_REPO, target.SOURCE_REVISION,
                        media.PROCESSOR, media._PROCESSOR_PINS[media.PROCESSOR]))
        pins.extend(Pin("target", target.SOURCE_REPO, target.SOURCE_REVISION, name, sha, size)
                    for name, (size, sha) in target._SHARDS.items())
    pins.extend(Pin("assistant", draft.SOURCE_REPO, draft.SOURCE_REVISION, name, sha)
                for name, sha in sorted(draft._SMALL_FILES.items()))
    pins.extend(Pin("assistant", draft.SOURCE_REPO, draft.SOURCE_REVISION, name, sha, size)
                for name, (size, sha) in sorted(draft._SHARDS.items()))
    return tuple(pins)


def _present(path: Path) -> bool:
    return os.path.lexists(path)


def _regular(path: Path) -> None:
    if path.is_symlink() or not path.is_file():
        raise ValueError(f"{path}: expected a regular file (not a symlink)")


def _stat_id(stat, *, windows: bool = os.name == "nt"):
    # On Python 3.12+ for Windows, Path.stat() and descriptor fstat()
    # can expose different st_ctime values (creation vs inode change).
    # Compare explicit creation time, device, file index, size and last
    # write on both handles; payload verification still requires the pin.
    metadata_ns = getattr(stat, "st_birthtime_ns", stat.st_ctime_ns) if windows else stat.st_ctime_ns
    return stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, metadata_ns


def _fingerprint(path: Path, *, expected_id=None) -> dict:
    _regular(path)
    with path.open("rb") as f:
        before = _stat_id(os.fstat(f.fileno()))
        if expected_id is not None and before != expected_id:
            raise ValueError(f"{path}: changed after the artifact header was opened")
        sha = hashlib.sha256()
        remaining = before[2]
        while remaining:
            chunk = f.read(min(_READ_BYTES, remaining))
            if not chunk:
                raise ValueError(f"{path}: truncated during verification")
            sha.update(chunk)
            remaining -= len(chunk)
        if _stat_id(os.fstat(f.fileno())) != before or _stat_id(path.stat()) != before:
            raise ValueError(f"{path}: changed during verification")
    return {"bytes": before[2], "sha256": sha.hexdigest()}


def _verify(pin: Pin, path: Path) -> dict:
    _regular(path)
    status = _stat_id(path.stat())
    size = status[2]
    if (pin.size is not None and size != pin.size) or (pin.size is None and size > _SMALL_BYTES):
        raise ValueError(f"{path}: not the pinned {pin.name} size; refusing to replace it")
    got = _fingerprint(path, expected_id=status)
    if got["sha256"] != pin.sha256:
        raise ValueError(f"{path}: SHA-256 differs from pinned {pin.revision}; refusing to replace it")
    return got


def _identity_encoding(reply):
    if reply.headers.get("Content-Encoding") not in (None, "identity"):
        raise ValueError("pinned Hugging Face file unexpectedly used content encoding")


def _fetch_small(pin: Pin, part: Path) -> None:
    req = Request(pin.url, headers={"Accept-Encoding": "identity"})
    with urlopen(req, timeout=45) as response:
        _identity_encoding(response)
        if response.status != 200:
            raise ValueError(f"{pin.name}: expected HTTP 200 for bounded metadata")
        data = response.read(_SMALL_BYTES + 1)
    if len(data) > _SMALL_BYTES or hashlib.sha256(data).hexdigest() != pin.sha256:
        raise ValueError(f"{pin.name}: invalid metadata size or SHA-256 (possibly a Git LFS pointer)")
    # Bounded metadata is fetched again after an interruption rather than appending
    # a second representation to an incomplete or stale temporary file.
    with part.open("xb") as f:
        f.write(data)
        f.flush()
        os.fsync(f.fileno())


def _append_ranges(pin: Pin, part: Path) -> None:
    assert pin.size is not None
    if not _present(part):
        with part.open("xb"):
            pass
    _regular(part)
    offset = part.stat().st_size
    if offset > pin.size:
        raise ValueError(f"{part}: partial file is larger than the pinned source")
    with part.open("ab", buffering=0) as f:
        while offset < pin.size:
            end = min(offset + _RANGE_BYTES, pin.size)
            # The range is part of the URL key as well as the header so a cache
            # cannot satisfy one byte interval with a different interval.
            url = f"{pin.url}?download=true&infernix_range={offset}-{end - 1}"
            req = Request(url, headers={"Range": f"bytes={offset}-{end - 1}",
                                        "Accept-Encoding": "identity"})
            with urlopen(req, timeout=60) as response:
                _identity_encoding(response)
                expected = f"bytes {offset}-{end - 1}/{pin.size}"
                if response.status != 206 or response.headers.get("Content-Range") != expected:
                    raise ValueError(f"{pin.name}: server did not return exact HTTP 206 range {expected}")
                while offset < end:
                    chunk = response.read(min(_READ_BYTES, end - offset))
                    if not chunk:
                        raise OSError(f"{pin.name}: interrupted transfer at byte {offset}; rerun to resume")
                    if f.write(chunk) != len(chunk):
                        raise OSError(f"{part}: short file write; rerun to resume")
                    offset += len(chunk)
            if offset == pin.size or offset % (512 * 1024 * 1024) == 0:
                print(f"{pin.name}: {offset:,}/{pin.size:,} bytes", flush=True)
        f.flush()
        os.fsync(f.fileno())


def ensure_source(pin: Pin, source_root: Path, *, offline: bool) -> Path:
    final = pin.path(source_root)
    if _present(final):
        _verify(pin, final)
        return final
    if offline:
        raise FileNotFoundError(f"offline: missing pinned source {final}")
    final.parent.mkdir(parents=True, exist_ok=True)
    part = final.with_name(final.name + ".download.part")
    if pin.size is None:
        if _present(part):  # An interrupted write is never used without its full pin.
            _verify(pin, part)
        else:
            _fetch_small(pin, part)
    else:
        _append_ranges(pin, part)
    _verify(pin, part)
    # Publish atomically, never replacing a file an independent process supplied.
    os.link(part, final)
    part.unlink()
    return final


@contextmanager
def _locked(directory: Path):
    directory.mkdir(parents=True, exist_ok=True)
    lock = directory / ".muse-glimmer-prepare.lock"
    try:
        f = lock.open("x", encoding="utf-8")
    except FileExistsError as e:
        raise RuntimeError(f"{lock}: another workflow may be active; see operator guide for stale locks") from e
    try:
        with f:
            f.write(f"pid={os.getpid()}\n")
        yield
    finally:
        lock.unlink()


def _conversion_args(kind: str, target_dir: Path, assistant_dir: Path, out: Path,
                     workers: int, max_buffered_bytes: int) -> list[str]:
    component, recipe = {"target": ("text,vision,dflash2", target.RECIPE), "assistant": ("dflash2", draft.RECIPE)}[kind]
    args = ["--model", str(target_dir), "--components", component, "--recipe", recipe,
            "--device", "cpu", "--workers", str(workers), "--max-buffered-bytes", str(max_buffered_bytes),
            "--out", str(out)]
    args[2:2] = ["--source", f"dflash2={assistant_dir}"]
    return args


def _convert(args: list[str]) -> None:
    subprocess.run([sys.executable, "-m", "tools.convert", *args], check=True)


def _description(path: Path, conversion: Path, kind: str) -> dict:
    _regular(path)
    with Artifact(path) as opened:
        files = []
        for i, entry in enumerate(opened.directory.files):
            # Validate the continuation magic, artifact identity and size before hashing
            # all bytes. Doing so also covers parts untouched by bounded byte probes.
            identity = _stat_id(os.fstat(opened._file(i)))
            f = path if i == 0 else path.parent / entry.path
            files.append({"name": f.name, **_fingerprint(f, expected_id=identity)})
        return {"schema": 1, "component": kind, "artifact_id": opened.artifact_id.hex(),
                "files": files, "conversion": _fingerprint(conversion)}


def _read_json(path: Path) -> dict:
    _regular(path)
    with path.open("rb") as f:
        data = f.read(_JSON_LIMIT + 1)
    if len(data) > _JSON_LIMIT:
        raise ValueError(f"{path}: receipt exceeds size limit")
    value = unique_json(data)
    if not isinstance(value, dict):
        raise ValueError(f"{path}: expected a receipt object")
    return value


def _publish_receipt(path: Path, result: dict) -> None:
    with tempfile.NamedTemporaryFile(dir=path.parent, prefix=path.name + ".", suffix=".part",
                                     delete=False, mode="w", encoding="utf-8") as f:
        tmp = Path(f.name)
        try:
            f.write(json.dumps(result, sort_keys=True, indent=2) + "\n")
            f.flush()
            os.fsync(f.fileno())
        except BaseException:
            f.close()
            tmp.unlink()
            raise
    try:
        os.link(tmp, path)
    finally:
        tmp.unlink()


def _paths(kind: str, out_dir: Path) -> tuple[Path, Path, Path]:
    out = out_dir / _STEMS[kind]
    return out, Path(str(out) + ".conversion.json"), Path(str(out) + ".verification.json")


def _preflight(kind: str, out_dir: Path) -> bool:
    out, conversion, verification = _paths(kind, out_dir)
    existing = _present(out)
    if existing != _present(conversion):
        raise ValueError(f"{out}: artifact/receipt pair is incomplete; neither file will be replaced")
    if not existing and (_present(verification) or next(out_dir.glob(out.name + ".part-*"), None) is not None):
        raise ValueError(f"{out}: leftover receipt or continuation; refusing to replace it")
    for path in (out, conversion, verification):
        if _present(path):
            _regular(path)
    return existing


def _one(kind: str, target_dir: Path, assistant_dir: Path, out_dir: Path,
         workers: int, max_buffered_bytes: int) -> dict:
    out, conversion, verification = _paths(kind, out_dir)
    resumed = _preflight(kind, out_dir)
    if not resumed:
        _convert(_conversion_args(kind, target_dir, assistant_dir, out, workers, max_buffered_bytes))
    info = _description(out, conversion, kind)
    if _present(verification):
        receipt = _read_json(verification)
        if any(receipt.get(key) != value for key, value in info.items()):
            raise ValueError(f"{out}: differs from the previously recorded artifact/receipt hashes")
    audited = audit_artifact(kind, out, target_dir, assistant_dir)
    if not _present(verification):
        _publish_receipt(verification, {**info, "audit": audited})
    return {"component": kind, "state": "reopened" if resumed else "converted",
            "output": str(out), "verification_receipt": str(verification), "audit": audited}


def run(source_root: Path, out_dir: Path | None, selected: tuple[str, ...], *,
        offline: bool = False, download_only: bool = False, workers: int = 1,
        max_buffered_bytes: int = 512 * 1024 * 1024) -> list[dict]:
    if set(selected) - set(_KINDS):
        raise ValueError("unknown Muse Glimmer artifact")
    selected = tuple(kind for kind in _KINDS if kind in selected)
    if not selected or workers < 1 or max_buffered_bytes < 1:
        raise ValueError("select an artifact and positive worker/buffer limits")
    if not download_only and out_dir is None:
        raise ValueError("conversion requires an output directory")
    source_root = source_root.resolve()
    out_dir = out_dir.resolve() if out_dir is not None and not download_only else None
    with ExitStack() as stack:
        for directory in sorted({d for d in (source_root, out_dir) if d is not None}):
            stack.enter_context(_locked(directory))
        if out_dir is not None:
            for kind in selected:
                _preflight(kind, out_dir)
        pins = source_plan(selected)
        for pin in pins:
            ensure_source(pin, source_root, offline=offline)
        if download_only:
            files = [{"file": str(pin.path(source_root)), "repository": pin.repo, "revision": pin.revision,
                      "sha256": pin.sha256, "bytes": pin.path(source_root).stat().st_size} for pin in pins]
            return [{"state": "verified-sources", "files": files, "source_root": str(source_root)}]
        assert out_dir is not None
        target_dir = source_root / f"target-{target.SOURCE_REVISION}"
        assistant_dir = source_root / f"assistant-{draft.SOURCE_REVISION}"
        return [_one(kind, target_dir, assistant_dir, out_dir, workers, max_buffered_bytes) for kind in selected]


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source-root", type=Path, required=True, help="local pinned snapshot cache")
    p.add_argument("--out-dir", type=Path, help="artifact directory (required unless --download-only)")
    p.add_argument("--artifact", choices=_KINDS, action="append",
                   help="target (text, vision and the DFlash2 drafter; the default) or assistant (the drafter alone, a companion "
                        "for an artifact converted without it); repeat for both")
    p.add_argument("--offline", action="store_true", help="verify local sources; never contact Hugging Face")
    p.add_argument("--download-only", action="store_true", help="fetch/verify sources without converting")
    p.add_argument("--workers", type=int, default=1)
    p.add_argument("--max-buffered-bytes", type=int, default=512 * 1024 * 1024)
    args = p.parse_args(argv)
    results = run(args.source_root, args.out_dir, tuple(args.artifact or _KINDS[:1]),
                  offline=args.offline, download_only=args.download_only, workers=args.workers,
                  max_buffered_bytes=args.max_buffered_bytes)
    print(json.dumps({"scope": "pinned conversion and bounded artifact audit, not native inference",
                      "results": results}, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
