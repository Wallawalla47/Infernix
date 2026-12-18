"""tools/upgrade_ninfer_v2_to_v3.py runs where the POSIX cache hints and fdatasync do not exist (Windows)."""

from __future__ import annotations

import importlib.util
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def _load():
    spec = importlib.util.spec_from_file_location("upgrade_ninfer_v2_to_v3", ROOT / "tools" / "upgrade_ninfer_v2_to_v3.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_sync_and_cache_hints_work_without_posix_calls(tmp_path, monkeypatch):
    module = _load()
    monkeypatch.delattr(os, "posix_fadvise", raising=False)
    monkeypatch.delattr(os, "fdatasync", raising=False)
    synced = []
    monkeypatch.setattr(os, "fsync", synced.append)
    with (tmp_path / "f").open("wb") as stream:
        stream.write(b"data")
        stream.flush()
        module.discard_pages(stream.fileno())
        module.discard_pages(stream.fileno(), 0, 4)
        module.sync_data(stream.fileno())
        assert synced == [stream.fileno()]


def test_an_unsupported_cache_hint_is_ignored(tmp_path, monkeypatch):
    module = _load()

    def refuse(*args):
        raise OSError(95, "Operation not supported")

    monkeypatch.setattr(os, "posix_fadvise", refuse, raising=False)
    monkeypatch.setattr(os, "POSIX_FADV_DONTNEED", 4, raising=False)
    with (tmp_path / "f").open("wb") as stream:
        module.discard_pages(stream.fileno())


def _v2(path, payload=b"x" * 64):
    import json
    import struct

    directory = json.dumps({"identity": {}, "objects": [{"name": "w", "offset": 0, "bytes": len(payload)}]}).encode()
    path.write_bytes(b"NINFER\0\2" + struct.pack("<Q", len(directory)) + directory + bytes(-(16 + len(directory)) % 4096)
                     + payload)


def test_the_input_that_was_validated_must_be_the_input_that_is_copied(tmp_path):
    """RX-789: a same-size replacement (or a write) between validation and copy is refused."""
    import pytest

    module = _load()
    path = tmp_path / "in.ninfer"
    _v2(path)
    _, _, _, state = module.read_v2(path)
    with path.open("rb") as stream:
        module.check_source_unchanged(stream, state)
    other = tmp_path / "other.ninfer"
    _v2(other, b"y" * 64)  # the same size, other bytes
    other.replace(path)
    with path.open("rb") as stream, pytest.raises(ValueError, match="changed while"):
        module.check_source_unchanged(stream, state)


def test_a_cleanup_failure_after_publication_is_reported_not_raised(tmp_path, monkeypatch, capsys):
    """RX-790."""
    module = _load()
    path = tmp_path / "stage.tmp"
    path.write_bytes(b"x")
    real = Path.unlink

    def refuse(self, *args, **kwargs):
        raise PermissionError("locked")

    monkeypatch.setattr(Path, "unlink", refuse)
    module.remove_quietly(path, "staging file")  # does not raise
    monkeypatch.setattr(Path, "unlink", real)
    assert "was not removed" in capsys.readouterr().err
