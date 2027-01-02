"""Downloads PDFium for PDF documents (src/media/pdf): bblanchon/pdfium-binaries at the pinned release, the build
without V8 and XFA. Checks the archive against its pinned SHA-256, unpacks it and prints the tree to configure with
(PDFIUM_ROOT, cmake/Dependencies.cmake).

    python3.11 -I tools/deps/fetch_pdfium.py [--platform win-x64|linux-x64] [--dest DIR] [--archive FILE]

--dest defaults to build-deps/pdfium/<release>/<platform> in the repository (which build_native.bat uses);
--archive unpacks an archive already downloaded instead of downloading it (it must exist and still match the pin).
The tree is unpacked and checked beside --dest and renamed into place, so an interrupted run installs nothing.
"""

from __future__ import annotations

import argparse
import hashlib
import os
import platform
import shutil
import sys
import tarfile
import tempfile
import urllib.request
from pathlib import Path

RELEASE = "chromium/8152"  # PDFium 159.0.8152.0, released 2026-11-10
ARCHIVES = {
    "win-x64": ("pdfium-win-x64.tgz", "cee2b0e9990bc67c0721774932961b9dbf2766046c10eec925acd4cfba6fdfe3"),
    "linux-x64": ("pdfium-linux-x64.tgz", "384ab5c51882408a143a21f9c14dcd2caf1f75280ae41c554d0489b46c3dba9f"),
}
URL = "https://github.com/bblanchon/pdfium-binaries/releases/download/{release}/{name}"
# What a whole tree holds: the config, the headers, the library (and its import library on Windows) and the
# licences the release packaging copies. PIN_FILE is written last, once the archive checked out.
REQUIRED = {
    "win-x64": ("PDFiumConfig.cmake", "include/fpdfview.h", "include/fpdf_text.h", "bin/pdfium.dll",
                "lib/pdfium.dll.lib", "LICENSE", "licenses"),
    "linux-x64": ("PDFiumConfig.cmake", "include/fpdfview.h", "include/fpdf_text.h", "lib/libpdfium.so", "LICENSE",
                  "licenses"),
}
PIN_FILE = ".infernix-pdfium-pin"
REPOSITORY = Path(__file__).resolve().parents[2]


def default_platform() -> str:
    if sys.platform == "win32":
        return "win-x64"
    if sys.platform.startswith("linux") and platform.machine() in ("x86_64", "AMD64"):
        return "linux-x64"
    raise SystemExit(f"no pinned PDFium build for {sys.platform} {platform.machine()}")


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for block in iter(lambda: file.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def unpack(archive: Path, dest: Path) -> None:
    with tarfile.open(archive, "r:gz") as tar:
        for member in tar.getmembers():
            target = (dest / member.name).resolve()
            if not (member.isfile() or member.isdir()) or not target.is_relative_to(dest.resolve()):
                raise SystemExit(f"refusing archive member {member.name!r}")
        if hasattr(tarfile, "data_filter"):  # Python 3.11.4 and later
            tar.extractall(dest, filter="data")
        else:
            tar.extractall(dest)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--platform", choices=sorted(ARCHIVES), default=None)
    parser.add_argument("--dest", type=Path, default=None)
    parser.add_argument("--archive", type=Path, default=None)
    args = parser.parse_args()
    target = args.platform or default_platform()
    name, pinned = ARCHIVES[target]
    dest = args.dest or REPOSITORY / "build-deps" / "pdfium" / RELEASE.replace("/", "-") / target
    if args.archive is not None and not args.archive.is_file():
        raise SystemExit(f"{args.archive}: no such archive")
    if args.archive is not None and sha256(args.archive) != pinned:  # a supplied archive must match the pin, installed or not
        raise SystemExit(f"{args.archive}: SHA-256 {sha256(args.archive)} is not the pinned {pinned}")
    if installed(dest, target, pinned):
        print(dest)
        return 0
    dest.parent.mkdir(parents=True, exist_ok=True)
    # The tree is unpacked and checked beside its destination, then renamed into place: an interrupted run
    # leaves no destination for the next run to mistake for an install.
    staging = Path(tempfile.mkdtemp(prefix=dest.name + ".staging-", dir=dest.parent))
    try:
        install(args.archive, staging, target, name, pinned)
        publish(staging, dest, target, pinned)
    finally:
        shutil.rmtree(staging, ignore_errors=True)
    print(dest)
    return 0


def publish(staging: Path, dest: Path, target: str, pinned: str) -> None:
    """Renames the checked tree into place. A complete tree of the pin that another run installed meanwhile is kept
    (it wins); an incomplete or foreign one is moved aside first and removed only once the new tree is in place, so
    an interruption never leaves a successful install deleted and nothing in its place."""
    aside = None
    if dest.exists():
        if installed(dest, target, pinned):
            return
        aside = dest.with_name(f"{dest.name}.old-{os.getpid()}")
        shutil.rmtree(aside, ignore_errors=True)
        try:
            os.replace(dest, aside)
        except OSError:
            # A peer repairing the same destination may have moved it aside (nothing left to move) or published a
            # complete tree since the check above: the latter wins, the former needs no move.
            if installed(dest, target, pinned):
                return
            if dest.exists():
                raise
            aside = None
    try:
        os.replace(staging, dest)
    except OSError:
        if not installed(dest, target, pinned):  # (else a peer installed it between the check and the rename: it wins)
            if aside is not None and not dest.exists():
                os.replace(aside, dest)  # put the earlier tree back
            raise
    if aside is not None:
        shutil.rmtree(aside, ignore_errors=True)


def manifest_of(tree: Path) -> list[str]:
    """`sha256  relative/path` for every file of the tree but the pin record, sorted: what the install holds."""
    lines = []
    for path in sorted(p for p in tree.rglob("*") if p.is_file() and p.name != PIN_FILE):
        lines.append(f"{sha256(path)}  {path.relative_to(tree).as_posix()}")
    return lines


def pin_text(target: str, pinned: str, manifest: list[str] | tuple[str, ...] = ()) -> str:
    return "".join(f"{line}\n" for line in (f"{RELEASE} {target} {pinned}", *manifest))


def installed(dest: Path, target: str, pinned: str) -> bool:
    """True when `dest` is a whole tree of the pinned archive: the pin record written after the checks below."""
    record = dest / PIN_FILE
    try:
        text = record.read_text(encoding="utf-8") if record.is_file() else None
    except (OSError, UnicodeDecodeError):  # an unreadable or corrupt record is no record: the tree gets replaced
        return False
    # The record holds the digest of every file the install had when it was checked: a library or header that
    # changed since (or a file added or removed) no longer matches, whatever the pin line says.
    if text is None or missing(dest, target):
        return False
    try:
        return text == pin_text(target, pinned, manifest_of(dest))
    except OSError:  # a file that cannot be read (locked, no permission) cannot be shown intact: the tree gets replaced
        return False


def missing(tree: Path, target: str) -> list[str]:
    return [item for item in REQUIRED[target] if not (tree / item).exists()]


def install(archive: Path | None, staging: Path, target: str, name: str, pinned: str) -> None:
    """Unpacks the archive (downloading it unless given) into the empty `staging`, checks it, and records the pin."""
    with tempfile.TemporaryDirectory() as scratch:
        if archive is None:
            archive = Path(scratch) / name
            url = URL.format(release=RELEASE.replace("/", "%2F"), name=name)
            print(f"downloading {url}", file=sys.stderr)
            with urllib.request.urlopen(url, timeout=120) as response, archive.open("wb") as file:
                shutil.copyfileobj(response, file)
        actual = sha256(archive)
        if actual != pinned:
            raise SystemExit(f"{archive}: SHA-256 {actual} is not the pinned {pinned}")
        unpack(archive, staging)
        absent = missing(staging, target)
        if absent:
            raise SystemExit(f"{archive} lacks {', '.join(absent)}")
        (staging / PIN_FILE).write_text(pin_text(target, pinned, manifest_of(staging)), encoding="utf-8")


if __name__ == "__main__":
    sys.exit(main())
