"""Rename an Infernix v3 file set in place, for example a `.ninfer` download to `.infernix`.

    python -m tools.artifact.rename DIR/model.ninfer model.infernix
    python -m tools.artifact.rename DIR/model.infernix model.infernix --numbered

By default the continuation volumes take the writer's names for the new entry
(`<entry>.part-NNNN`). `--numbered` names every file of the set as a numbered shard instead,
`model-00001-of-00003.infernix` (the entry, which is the file to open) to
`model-00003-of-00003.infernix`. Either way the entry's `files` table is rewritten inside the entry's
existing directory space (the JSON's trailing reserve and the alignment area before the payload), so
no payload byte moves and the artifact_id is kept. The converter's `<entry>.conversion.json` report
follows, with the file names in it updated. Other `<entry>.*` sidecars (an n-gram volume, a saved
expert state) are listed, not renamed.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import tempfile

from .framing import HEADER, PAYLOAD_ALIGNMENT
from .layouts import align_up
from .reader import Artifact
from .schema import ArtifactError, encode_directory, parse_directory

REPORT_SUFFIX = ".conversion.json"


def part_name(entry_name: str, index: int) -> str:
    return f"{entry_name}.part-{index:04d}"


def file_names(new_name: str, count: int, numbered: bool) -> list[str]:
    """The set's new file names, the entry first."""
    if not numbered:
        return [new_name] + [part_name(new_name, index) for index in range(1, count)]
    stem, dot, extension = new_name.rpartition(".")
    if not dot or not stem:
        raise ArtifactError(f"{new_name!r}: a numbered name needs an extension, e.g. model.infernix")
    return [f"{stem}-{index:05d}-of-{count:05d}.{extension}" for index in range(1, count + 1)]


def _plan(
    entry: Path, new_name: str, numbered: bool
) -> tuple[Path, list[tuple[Path, Path]], bytes, bytes]:
    """Validate the set; return the new entry, the volume renames and the old and new directory region."""
    if not new_name or Path(new_name).name != new_name or new_name in (".", ".."):
        raise ArtifactError(f"{new_name!r}: give a file name, not a path")
    with Artifact(entry) as artifact:
        files = artifact.directory.files
        offset = 0
        for file in files[:-1]:
            offset += file.payload_bytes
            artifact.read_range(offset, 1)  # opens and checks the next continuation volume
        payload_offset = artifact.payload_offset
    names = file_names(new_name, len(files), numbered)
    if names[0] == entry.name:
        raise ArtifactError("the new name is the current name")
    with entry.open("rb") as stream:
        old_region = stream.read(payload_offset)
    _, json_bytes, _ = HEADER.unpack(old_region[: HEADER.size])
    value = json.loads(old_region[HEADER.size : HEADER.size + json_bytes].decode("utf-8"))
    renames = []
    for index in range(1, len(value["files"])):
        old = entry.parent / value["files"][index]["path"]
        new = entry.parent / names[index]
        value["files"][index]["path"] = new.name
        if old != new:
            renames.append((old, new))
    data = encode_directory(value)
    capacity = payload_offset - HEADER.size
    if len(data) > capacity:
        raise ArtifactError(
            f"the new file names need {len(data) - capacity} more bytes of directory space than the "
            "entry has; convert again with the new --out name instead"
        )
    new_json_bytes = max(json_bytes, len(data))
    assert align_up(HEADER.size + new_json_bytes, PAYLOAD_ALIGNMENT) == payload_offset
    parse_directory(json.loads(data.decode("utf-8")), entry_name=names[0])
    new_region = (
        old_region[:8]
        + new_json_bytes.to_bytes(8, "little")
        + old_region[16 : HEADER.size]
        + data
        + b" " * (new_json_bytes - len(data))
        + bytes(payload_offset - HEADER.size - new_json_bytes)
    )
    new_entry = entry.parent / names[0]
    # The report follows the files (_renamed_report_text). A report already at the new name must refuse the
    # rename before anything moves, whether or not the entry has one of its own: it would otherwise be
    # adopted as this artifact's provenance.
    targets = [new for _, new in renames] + [new_entry, new_entry.with_name(new_entry.name + REPORT_SUFFIX)]
    for target in targets:
        if target.exists():
            raise ArtifactError(f"{target} already exists")
    return new_entry, renames, old_region, new_region


def _renamed_report_text(entry: Path, moves: dict[Path, Path], artifact_id: str) -> tuple[str | None, str | None]:
    """The entry's conversion report with the moved output files updated, and None; or (None, why) where the
    report beside the entry is not this artifact's (RX-753: an old conversion's report left at the name must not
    follow the new model), which leaves it where it is; or (None, None) without a report.

    Only the fields that name the moved output set change, and only where the whole value is one of
    the old files: `output`, and each `files` item (a path string or an object's `path`). A value names an
    old file by its bare name or by a path to it, relative or absolute whatever the spelling of the
    invocation; it keeps its own form. A relative path may start from any folder (the conversion's working
    directory, which the report does not record): it is one of the old files when the report, which records
    this artifact's id, lists the whole set (`moves`, the entry first) in order, and else the rename is
    refused. An absolute path to another folder names another copy and stays. Provenance and every other
    field are copied as they are, so a source or companion whose name merely contains an old file name is
    left alone. A report that does not parse or lacks that shape refuses the rename before anything moves."""
    bare = {old.name: new.name for old, new in moves.items()}
    identity = {os.path.normcase(os.path.abspath(old)): new.name for old, new in moves.items()}
    report = entry.with_name(entry.name + REPORT_SUFFIX)
    if not report.exists():
        return None, None
    try:
        value = json.loads(report.read_text(encoding="utf-8"))
    except (OSError, ValueError) as error:
        raise ArtifactError(f"{report}: the conversion report cannot be read as JSON ({error})") from error
    if not isinstance(value, dict):
        raise ArtifactError(f"{report}: the conversion report is not a JSON object")
    if value.get("artifact_id") != artifact_id:
        recorded = value.get("artifact_id")
        return None, (
            f"{report} was left in place: it records "
            + (f"artifact {recorded}" if isinstance(recorded, str) else "no artifact id")
            + f", not this artifact's {artifact_id}"
        )

    def last_name(item: str) -> str:
        return item.replace("\\", "/").rsplit("/", 1)[-1]  # either system may have written the report

    def moved(item: str) -> str:
        if item in bare:
            return bare[item]
        base = last_name(item)
        try:
            new_name = identity.get(os.path.normcase(os.path.abspath(item))) if base else None
        except ValueError:
            new_name = None
        if new_name is None:
            if base not in bare or os.path.isabs(item):
                return item
            if not whole_set:
                raise ArtifactError(
                    f"{report}: cannot tell whether {item!r} is one of the files being renamed, because the report "
                    "does not list the whole set; nothing was renamed. Move the report away, rename, then correct "
                    "its paths and name it after the new entry"
                )
            new_name = bare[base]
        return item[: len(item) - len(base)] + new_name

    files = value.get("files", [])
    if "output" in value and not isinstance(value["output"], str):
        raise ArtifactError(f"{report}: the report's output is not a path string")
    if not isinstance(files, list) or not all(
        isinstance(item, str) or (isinstance(item, dict) and isinstance(item.get("path"), str)) for item in files
    ):
        raise ArtifactError(f"{report}: the report's files are not a list of path strings or objects with a path")
    listed = [last_name(item["path"] if isinstance(item, dict) else item) for item in files]
    whole_set = not listed or listed == list(bare)
    if "output" in value:
        value["output"] = moved(value["output"])
    for index, item in enumerate(files):
        if isinstance(item, dict):
            item["path"] = moved(item["path"])
        else:
            files[index] = moved(item)
    return json.dumps(value, ensure_ascii=False, indent=2) + "\n", None


def _libc_rename_noreplace():
    """The C library's atomic no-replace rename as a call (old, new) -> errno (0 on success), or None: Linux's
    renameat2 with RENAME_NOREPLACE, macOS's renamex_np with RENAME_EXCL."""
    import ctypes

    try:
        libc = ctypes.CDLL(None, use_errno=True)
    except OSError:
        return None
    if hasattr(libc, "renameat2"):
        at_fdcwd, noreplace = -100, 1

        def call(old: bytes, new: bytes) -> int:
            return 0 if libc.renameat2(at_fdcwd, old, at_fdcwd, new, noreplace) == 0 else ctypes.get_errno()

        return call
    if hasattr(libc, "renamex_np"):
        def call(old: bytes, new: bytes) -> int:
            return 0 if libc.renamex_np(old, new, 4) == 0 else ctypes.get_errno()  # RENAME_EXCL

        return call
    return None


def _posix_rename_noreplace(old: Path, new: Path, call=None) -> None:
    """Rename atomically without replacing a file at `new` (RX-1390), or refuse: a check followed by rename(2)
    would replace a file another publisher put there in between."""
    import errno

    call = call if call is not None else _libc_rename_noreplace()
    if call is None:
        raise ArtifactError(f"cannot publish {new}: the file system has no hard links and this system has no "
                            "no-replace rename")
    failure = call(os.fsencode(old), os.fsencode(new))
    if failure == 0:
        return
    if failure == errno.EEXIST:
        raise ArtifactError(f"{new} already exists")
    if failure in (errno.EINVAL, errno.ENOSYS, getattr(errno, "ENOTSUP", errno.EINVAL),
                   getattr(errno, "EOPNOTSUPP", errno.EINVAL)):
        raise ArtifactError(f"cannot publish {new}: its file system supports neither hard links nor a no-replace "
                            "rename")
    raise OSError(failure, os.strerror(failure), str(old), None, str(new))


def _publish(old: Path, new: Path) -> bool:
    """Give `old`'s file the name `new` without replacing a file another publisher put there since the plan
    checked it (RX-1390): a hard link, which fails on an existing name, keeping `old` (True), or where the file
    system has no hard links, an atomic no-replace rename (False: `old` is gone): Windows' rename refuses an
    existing destination itself; on POSIX the kernel's no-replace rename, or a refusal where there is none."""
    try:
        os.link(old, new)
        return True
    except FileExistsError:
        raise ArtifactError(f"{new} already exists") from None
    except OSError:
        pass  # no hard links here (FAT, exFAT, some network shares): rename instead
    if os.name == "nt":
        try:
            os.rename(old, new)  # MoveFileEx without MOVEFILE_REPLACE_EXISTING: refuses an existing name
        except FileExistsError:
            raise ArtifactError(f"{new} already exists") from None
    else:
        _posix_rename_noreplace(old, new)
    return False


def rename(entry: str | Path, new_name: str, *, numbered: bool = False) -> dict:
    entry = Path(entry)
    new_entry, renames, old_region, new_region = _plan(entry, new_name, numbered)
    names = {entry.name: new_entry.name}
    names.update({old.name: new.name for old, new in renames})
    with Artifact(entry) as current:
        entry_id = current.artifact_id.hex()
        parts = [entry.parent / file.path for file in current.directory.files[1:]]
    moves = {entry: new_entry, **{part: part for part in parts}, **dict(renames)}  # the whole set, the entry first
    report_text, report_note = _renamed_report_text(entry, moves, entry_id)
    # Listed by name before anything moves: a glob would read brackets in the entry's name as a pattern, and would
    # list the new files where the new name begins with the old one.
    prefix = os.path.normcase(entry.name + ".")
    sidecars = [path for path in entry.parent.iterdir() if os.path.normcase(path.name).startswith(prefix)]
    old_report = entry.with_name(entry.name + REPORT_SUFFIX)
    new_report = new_entry.with_name(new_entry.name + REPORT_SUFFIX)
    staged = None
    if report_text is not None:
        # Staged before anything moves, so a failure to write it leaves the set untouched; the staging file is ours
        # from its creation, so a failed write or close removes it and raises the original error (RX-754).
        descriptor, staged_name = tempfile.mkstemp(
            prefix=new_report.name + ".", suffix=".tmp", dir=entry.parent
        )
        staged = Path(staged_name)
        try:
            with os.fdopen(descriptor, "w", encoding="utf-8") as stream:
                stream.write(report_text)
        except BaseException:
            staged.unlink(missing_ok=True)
            raise
    # Every step leaves a loadable set if the process or host stops there (RX-1395): the continuations gain their
    # new names beside the old ones (hard links), the entry is rewritten to name them (loadable at its old name),
    # the entry gains its new name, and only once the set verifies at its new names are the old names removed.
    # A file system without hard links (Windows only) moves the files instead, as before.
    done: list[tuple[Path, Path, bool]] = []  # (old, new, linked: old still names the file)
    written = False
    entry_published = False
    entry_linked = False
    report_published = False
    try:
        for old, new in renames:
            done.append((old, new, _publish(old, new)))
        with entry.open("r+b") as stream:
            written = True
            stream.write(new_region)
            stream.flush()
            os.fsync(stream.fileno())
        entry_linked = _publish(entry, new_entry)
        entry_published = True
        # The set is checked at its new names inside the transaction: a failure here undoes the rename.
        with Artifact(new_entry) as artifact:
            offset = 0
            for file in artifact.directory.files[:-1]:
                offset += file.payload_bytes
                artifact.read_range(offset, 1)
            artifact_id = artifact.artifact_id.hex()
        if staged is not None:
            _publish(staged, new_report)
            report_published = True
        if entry_linked:
            entry.unlink()
        for old, _, linked in done:
            if linked:
                old.unlink()
        # Last: until every old artifact name is gone, a failure rolls the set back to its old names, and their
        # report must still be there (RX-1427).
        if staged is not None:
            old_report.unlink()
    except BaseException:
        if report_published:
            new_report.unlink(missing_ok=True)
        if entry_published:
            if entry_linked and entry.exists():
                new_entry.unlink()
            else:
                os.rename(new_entry, entry)
        if written:
            with entry.open("r+b") as stream:
                stream.write(old_region)
        for old, new, linked in reversed(done):
            if linked and old.exists():
                new.unlink()
            else:
                os.rename(new, old)
        raise
    finally:
        if staged is not None:
            staged.unlink(missing_ok=True)
    report = new_report if staged is not None else None
    # The old names are gone by now; a file of the set that kept its name is not left behind.
    others = sorted(str(path) for path in sidecars if path.is_file() and path not in moves.values())
    return {
        "entry": str(new_entry),
        "artifact_id": artifact_id,
        "renamed": {old: new for old, new in names.items()},
        "report": str(report) if report else None,
        "report_left": report_note,
        "not_renamed": others,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("entry", help="the entry file of the set")
    parser.add_argument("new_name", help="the new entry file name, in the same directory")
    parser.add_argument(
        "--numbered",
        action="store_true",
        help="name every file NAME-0000i-of-0000n.EXT (the first is the entry) instead of "
        "NAME.EXT plus NAME.EXT.part-NNNN",
    )
    args = parser.parse_args()
    result = rename(args.entry, args.new_name, numbered=args.numbered)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
