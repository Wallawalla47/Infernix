"""Local Safetensors headers, indexes, bounded reads, and direct tensor views."""

from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass
import io
import json
from math import prod
import os
from pathlib import Path
import struct
import threading

import torch

from tools.artifact.file_io import O_BINARY, discard_cached_pages
from .logical import LogicalSource

_DTYPES = {
    "BF16": (torch.bfloat16, 2),
    "F16": (torch.float16, 2),
    "F32": (torch.float32, 4),
    "F64": (torch.float64, 8),
    "I32": (torch.int32, 4),
    "I64": (torch.int64, 8),
    "I8": (torch.int8, 1),
    "U8": (torch.uint8, 1),
    "BOOL": (torch.bool, 1),  # DSpine2 cluster masks (convert/dspine2.py)
    "U32": (torch.uint32, 4),  # NVFP4-CSF exception records (sources/modelopt.py)
    "F8_E4M3": (torch.float8_e4m3fn, 1),
}


@dataclass(frozen=True, slots=True)
class TensorInfo:
    file: Path
    shape: tuple[int, ...]
    dtype: str
    offset: int
    bytes: int


def _identity(status: os.stat_result) -> tuple[int, int, int, int]:
    return status.st_dev, status.st_ino, status.st_size, status.st_mtime_ns


def _unique_members(pairs: list[tuple[str, object]]) -> dict:
    """JSON object pairs, refusing a repeated member (the last one would silently decide which tensor is meant)."""
    result: dict[str, object] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate member {key!r}")
        result[key] = value
    return result


def _load_json(text: str | bytes, where: Path) -> object:
    try:
        return json.loads(text, object_pairs_hook=_unique_members)
    except ValueError as error:
        if "duplicate member" in str(error):
            raise ValueError(f"{where}: {error}") from error
        raise


class SafetensorsSource:
    """Read bounded flat regions; retain only a small set of file descriptors."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self.root = self.path if self.path.is_dir() else self.path.parent
        config_path = self.root / "config.json"
        self.config = (
            json.loads(config_path.read_text(encoding="utf-8")) if config_path.is_file() else {}
        )
        self._headers: dict[Path, dict[str, TensorInfo]] = {}
        self._identities: dict[Path, tuple[int, int, int, int]] = {}
        self._fds: OrderedDict[Path, int] = OrderedDict()
        self._snapshots: dict[Path, tuple[int, int, int, int] | None] = {}
        self.bytes_read = 0
        # The shards of a relative path are opened later, lazily: anchor them where the index was read.
        self._anchor = Path.cwd()
        # Parallel conversion workers share this source. Protect the
        # mutable header/FD caches and keep an FD alive across pread().
        self._read_lock = threading.RLock()
        if self.path.is_file() and self.path.suffix == ".safetensors":
            file = self.path
            self.weight_map = {name: file for name in self._header(file)}
        else:
            index = (
                self.path
                if self.path.is_file()
                else self.root / "model.safetensors.index.json"
            )
            if index.is_file():
                data = _load_json(index.read_text(encoding="utf-8"), index)
                mapping = data.get("weight_map") if isinstance(data, dict) else None
                if not isinstance(mapping, dict) or not all(isinstance(file, str) for file in mapping.values()):
                    raise ValueError(f"{index}: expected a weight_map of tensor names to shard names")
                self.weight_map = {
                    name: index.parent / file
                    for name, file in mapping.items()
                }
                # Shards are first read lazily, possibly hours later: note which file every shard that exists now
                # is, so a refresh of the model directory cannot mix generations. Size and time alone do not tell: a
                # download that keeps the publisher's timestamps replaces a shard by one of the same size and time.
                # Read through a handle, as the header's identity is.
                for shard in set(self.weight_map.values()):
                    try:
                        with self._open_path(shard).open("rb") as stream:
                            self._snapshots[shard] = _identity(os.fstat(stream.fileno()))
                    except OSError:
                        self._snapshots[shard] = None
            else:
                file = self.root / "model.safetensors"
                if file.is_file():
                    self.weight_map = {name: file for name in self._header(file)}
                elif self.path.is_dir():
                    # Shards without their index: every top-level *.safetensors file, in name
                    # order. None leaves the map empty, as a custom recipe may supply every
                    # logical value from another source.
                    self.weight_map = {}
                    for shard in sorted(self.root.glob("*.safetensors")):
                        if not shard.is_file():
                            continue
                        for name in self._header(shard):
                            other = self.weight_map.setdefault(name, shard)
                            if other != shard:
                                raise ValueError(
                                    f"{self.root}: source tensor {name!r} is in both "
                                    f"{other.name} and {shard.name}, and no "
                                    "model.safetensors.index.json selects one"
                                )
                else:
                    raise FileNotFoundError(self.path)

    def _open_path(self, file: Path) -> Path:
        """The shard's path anchored at construction (an absolute path is unchanged)."""
        return self._anchor / file

    def _header(self, file: Path) -> dict[str, TensorInfo]:
        if file in self._headers:
            return self._headers[file]
        with self._open_path(file).open("rb") as stream:
            prefix = stream.read(8)
            if len(prefix) != 8:
                raise ValueError(f"{file}: truncated safetensors header")
            length = struct.unpack("<Q", prefix)[0]
            status = os.fstat(stream.fileno())
            file_bytes = status.st_size
            if length > file_bytes - 8:
                raise ValueError(f"{file}: safetensors header exceeds file")
            data = _load_json(stream.read(length), file)
        if not isinstance(data, dict):
            raise ValueError(f"{file}: expected a safetensors header object")
        result = {}
        spans: list[tuple[int, int, str]] = []
        for name, item in data.items():
            if name == "__metadata__":
                continue
            if not isinstance(item, dict) or not isinstance(item.get("dtype"), str):
                raise ValueError(f"{file}/{name}: invalid or missing dtype")
            offsets, shape = item.get("data_offsets"), item.get("shape")
            if not isinstance(offsets, list) or len(offsets) != 2 or not all(type(i) is int for i in offsets):
                raise ValueError(f"{file}/{name}: invalid or missing data_offsets")
            if not isinstance(shape, list) or not all(type(i) is int and i >= 0 for i in shape):
                raise ValueError(f"{file}/{name}: invalid or missing shape")
            begin, end = offsets
            dims = tuple(shape)
            if not 0 <= begin <= end <= file_bytes - length - 8:
                raise ValueError(f"{file}/{name}: invalid source range")
            if begin < end:
                spans.append((begin, end, name))
            result[name] = TensorInfo(
                file, dims, item["dtype"], 8 + length + begin, end - begin
            )
        # The format gives every tensor its own bytes: two overlapping spans would become different weights
        # sharing source data.
        spans.sort()
        for (_, previous_end, previous), (begin, _, name) in zip(spans, spans[1:]):
            if begin < previous_end:
                raise ValueError(f"{file}: tensors {previous!r} and {name!r} overlap in the data region")
        snapshot = self._snapshots.get(file)
        if file in self._snapshots and snapshot != _identity(status):
            raise ValueError(f"{file}: shard changed after the source index was read")
        self._headers[file] = result
        self._identities[file] = _identity(status)
        return result

    def has(self, name: str) -> bool:
        return name in self.weight_map

    def describe(self, name: str) -> TensorInfo:
        with self._read_lock:
            try:
                file = self.weight_map[name]
                return self._header(file)[name]
            except KeyError as error:
                raise ValueError(f"{self.path}: missing source tensor {name!r}") from error

    def _file(self, path: Path) -> int:
        if path in self._fds:
            self._fds.move_to_end(path)
            return self._fds[path]
        if len(self._fds) == 4:
            _, fd = self._fds.popitem(last=False)
            discard_cached_pages(fd)
            os.close(fd)
        fd = os.open(self._open_path(path), os.O_RDONLY | O_BINARY)
        # Offsets come from the header parsed on one shard; refuse a replaced file.
        if _identity(os.fstat(fd)) != self._identities[path]:
            os.close(fd)
            raise ValueError(f"{path}: shard changed after its header was read")
        self._fds[path] = fd
        return fd

    def read_flat(
        self, name: str, begin: int = 0, end: int | None = None
    ) -> torch.Tensor:
        info = self.describe(name)
        elements = prod(info.shape)
        end = elements if end is None else end
        if not 0 <= begin <= end <= elements:
            raise ValueError(
                f"{name}: source element range [{begin},{end}) exceeds {info.shape}"
            )
        try:
            dtype, word_bytes = _DTYPES[info.dtype]
        except KeyError as error:
            raise ValueError(
                f"{name}: unsupported source dtype {info.dtype}"
            ) from error
        if info.bytes != elements * word_bytes:
            raise ValueError(f"{name}: source byte count disagrees with shape/dtype")
        if begin == end:
            return torch.empty(0, dtype=dtype)
        count = (end - begin) * word_bytes
        offset = info.offset + begin * word_bytes
        with self._read_lock:
            # _file() may evict/close the LRU descriptor. Keep the lock held
            # until pread() and cache-discard complete so another worker cannot
            # invalidate this descriptor underneath us.
            fd = self._file(info.file)
            # Straight into the tensor's own memory, in as many reads as the system makes of it.
            values = torch.empty(end - begin, dtype=dtype)
            target = memoryview(values.view(torch.uint8).numpy())
            read = 0
            with io.FileIO(fd, "r", closefd=False) as stream:
                stream.seek(offset)
                while read < count and (got := stream.readinto(target[read:])):
                    read += got
            # The identity is checked when a descriptor is opened, but a cached descriptor stays valid for
            # a shard edited in place. One fstat after every read (a metadata call, no I/O) refuses a shard
            # that changed since its header was read, whether between reads or during this one.
            if _identity(os.fstat(fd)) != self._identities[info.file]:
                raise ValueError(f"{info.file}: shard changed after its header was read")
            if read != count:
                raise ValueError(f"{name}: short source read")
            self.bytes_read += count
            discard_cached_pages(fd, offset, count)
        return values

    def close(self) -> None:
        with self._read_lock:
            while self._fds:
                _, fd = self._fds.popitem()
                discard_cached_pages(fd)
                os.close(fd)

    def __enter__(self) -> SafetensorsSource:
        return self

    def __exit__(self, exc_type, exc_value, traceback) -> None:
        self.close()


def tensor_source(
    store: SafetensorsSource,
    name: str,
    shape: tuple[int, ...],
    *,
    offset: int = 0,
    source_shape: tuple[int, ...] | None = None,
) -> LogicalSource:
    expected = shape if source_shape is None else source_shape

    def read(begin: int, end: int) -> torch.Tensor:
        info = store.describe(name)
        if info.shape != expected:
            raise ValueError(
                f"{name}: expected source shape {expected}, got {info.shape}"
            )
        return store.read_flat(name, offset + begin, offset + end)

    return LogicalSource(
        shape, f"{store.path}:{name}[{offset}:{offset+prod(shape)}]", read
    )
