"""Writing a set of related files as one change.

A tool that writes several files a reader uses together (a corpus split and its manifest, a rank and its report)
stages each in a file of its own beside its destination, then publishes the set: every staged file replaces its
destination, or, when one cannot, the destinations already replaced are put back as they were. A staging name is
created exclusively, so it can never be an existing file, such as one of the tool's own inputs.

    with FileSet() as files:
        with open(files.stage(out_a), "w") as a: ...
        with open(files.stage(out_b), "w") as b: ...
        files.publish()
"""

from __future__ import annotations

import os
import tempfile
from pathlib import Path
from typing import Sequence


def same_file(a: Path, b: Path) -> bool:
    """Whether two paths name one file: by identity when both exist (a link or a hard link counts), else by the parent
    each resolves to and its name, so two spellings of a file not yet written are one (case ignored where the file
    system ignores it)."""
    a, b = Path(a), Path(b)
    if a.exists() and b.exists() and a.samefile(b):
        return True
    return os.path.normcase(os.path.realpath(a)) == os.path.normcase(os.path.realpath(b))


def refuse_collisions(outputs: Sequence[tuple[str, Path]], inputs: Sequence[tuple[str, Path]]) -> None:
    """Refuses, naming both, an output that is an input or another output. Each entry is (what names it, path)."""
    for i, (role, path) in enumerate(outputs):
        for other_role, other in [*inputs, *outputs[i + 1 :]]:
            if same_file(path, other):
                raise ValueError(f"{role} ({path}) and {other_role} ({other}) are the same file")


def exclusive_sibling(path: Path, suffix: str = ".tmp") -> Path:
    """A new, empty file beside `path` that no other writer holds: created here, never an existing file."""
    path = Path(path)
    fd, name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=suffix, dir=path.parent)
    os.close(fd)
    return Path(name)


class FileSet:
    def __init__(self) -> None:
        self._staged: list[tuple[Path, Path]] = []
        self._published = False

    def stage(self, destination: Path) -> Path:
        """The file to write `destination`'s new content into."""
        destination = Path(destination)
        destination.parent.mkdir(parents=True, exist_ok=True)
        if any(same_file(d, destination) for _, d in self._staged):
            raise ValueError(f"{destination} is staged twice")
        stage = exclusive_sibling(destination)
        self._staged.append((stage, destination))
        return stage

    def publish(self) -> None:
        """Replace every destination with its staged file, or none of them. A destination that cannot be put back
        after a failure is reported with where its earlier content was kept."""
        # Only files are replaced: a directory in a destination's place is not earlier content (Windows would move it
        # aside like a file), so nothing changes.
        for _, destination in self._staged:
            if destination.exists() and not destination.is_file():
                raise IsADirectoryError(f"{destination} exists and is not a file")
        replaced: list[tuple[Path, Path | None]] = []
        try:
            for stage, destination in self._staged:
                backup = None
                if destination.exists():
                    backup = exclusive_sibling(destination, ".previous")
                    try:
                        os.replace(destination, backup)
                    except BaseException:
                        backup.unlink(missing_ok=True)  # the destination stayed: no earlier content to keep
                        raise
                replaced.append((destination, backup))
                os.replace(stage, destination)
        except BaseException as error:
            unrecovered = []
            for destination, backup in reversed(replaced):
                try:
                    if backup is None:
                        destination.unlink(missing_ok=True)
                    else:
                        os.replace(backup, destination)
                except OSError:
                    unrecovered.append(f"{destination} (earlier content kept in {backup})" if backup
                                       else f"{destination} (holds the new content)")
            if unrecovered:
                raise OSError(f"publishing failed ({error}), and the earlier files could not all be restored: "
                              + "; ".join(unrecovered)) from error
            raise
        self._published = True
        for _, backup in replaced:
            if backup is not None:
                try:
                    backup.unlink(missing_ok=True)
                except OSError:
                    pass  # a reader holds the earlier content: the set is published, the leftover is harmless

    def __enter__(self) -> FileSet:
        return self

    def __exit__(self, *exc) -> None:
        for stage, _ in self._staged:
            stage.unlink(missing_ok=True)
