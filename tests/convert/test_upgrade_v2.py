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
