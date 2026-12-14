"""Downloads PDFium for PDF documents (src/media/pdf): bblanchon/pdfium-binaries at the pinned release, the build
without V8 and XFA. Checks the archive against its pinned SHA-256, unpacks it and prints the tree to configure with
(PDFIUM_ROOT, cmake/Dependencies.cmake).

    py -3.11 -I tools/deps/fetch_pdfium.py [--platform win-x64|linux-x64] [--dest DIR] [--archive FILE]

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
    "win-x64": ("PDFiumConfig.cmake", "include/fpdfview.h", "bin/pdfium.dll", "lib/pdfium.dll.lib", "LICENSE",
                "licenses"),
    "linux-x64": ("PDFiumConfig.cmake", "include/fpdfview.h", "lib/libpdfium.so", "LICENSE", "licenses"),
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
    if installed(dest, target, pinned):
        print(dest)
        return 0
    dest.parent.mkdir(parents=True, exist_ok=True)
    # The tree is unpacked and checked beside its destination, then renamed into place: an interrupted run
    # leaves no destination for the next run to mistake for an install.
    staging = Path(tempfile.mkdtemp(prefix=dest.name + ".staging-", dir=dest.parent))
    try:
        install(args.archive, staging, target, name, pinned)
        if dest.exists():
            shutil.rmtree(dest)  # an incomplete or foreign tree
        os.replace(staging, dest)
    finally:
        shutil.rmtree(staging, ignore_errors=True)
    print(dest)
    return 0


def pin_text(target: str, pinned: str) -> str:
    return f"{RELEASE} {target} {pinned}\n"


def installed(dest: Path, target: str, pinned: str) -> bool:
    """True when `dest` is a whole tree of the pinned archive: the pin record written after the checks below."""
    record = dest / PIN_FILE
    return record.is_file() and record.read_text(encoding="utf-8") == pin_text(target, pinned) \
        and not missing(dest, target)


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
        (staging / PIN_FILE).write_text(pin_text(target, pinned), encoding="utf-8")


if __name__ == "__main__":
    sys.exit(main())
