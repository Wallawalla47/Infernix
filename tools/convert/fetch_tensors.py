"""Fetch named tensors and the frontend files of a Hugging Face checkpoint without its shards.

A GGUF import (tools.convert --gguf) takes its config, tokenizer and, for the MTP drafter, the MTP
head from the original checkpoint, but needs only a few GB of a 180 GB repository. This tool reads
the index, then each needed shard's safetensors header, and HTTP range-reads exactly the selected
tensors into one local ``model.safetensors`` (bytes unchanged, SHA256 per tensor recorded), plus
the small frontend files. The revision is pinned: every request names the commit.

``--out`` must not exist (or be an empty directory): the whole set is staged in a fresh directory
beside it and moved to ``--out`` only after every file is complete, so the result never mixes two
revisions or a failed run's leftovers. Memory stays bounded whatever a tensor's size: a range is
requested in pieces of at most REQUEST_BYTES and its body is read in blocks of BLOCK_BYTES, each
written to its place in the file and hashed as it arrives. Every ranged response must be a 206 whose
Content-Range is exactly the range asked for and whose body has exactly the requested length.

    python -m tools.convert.fetch_tensors --repo Qwen/Qwen3.8-Flash-Next-FP8 --revision SHA \
        --out DIR --pattern "mtp.*"
"""

from __future__ import annotations

import argparse
from fnmatch import fnmatchcase
import hashlib
import json
from pathlib import Path
import re
import shutil
import struct
import tempfile
import time
from typing import Iterator
import http.client
import urllib.error
import urllib.request

FRONTEND_FILES = (
    "config.json", "generation_config.json", "tokenizer.json", "tokenizer_config.json", "chat_template.jinja",
    "vocab.json", "merges.txt", "preprocessor_config.json", "video_preprocessor_config.json",
)

REQUIRED_FILES = ("config.json",)  # the others are optional: a checkpoint may lack them

REQUEST_BYTES = 256 << 20  # the most one ranged request asks for
BLOCK_BYTES = 1 << 20  # the most one read of a response body takes
GAP_BYTES = 1 << 20  # tensors closer than this share a request
RETRIES = 8  # tries in a row that bring nothing before a range fails: a dropped connection loses no hours of a fetch
RETRY_SECONDS = 2.0  # before the first of them; each waits twice as long, a minute at most
PASSING = {408, 425, 429, 500, 502, 503, 504}  # answers of a server that may do better later


class Refused(IOError):
    """An answer that another try would not change."""


def _passes(error: BaseException) -> bool:
    if isinstance(error, urllib.error.HTTPError):
        return error.code in PASSING
    return isinstance(error, (OSError, http.client.HTTPException)) and not isinstance(error, Refused)


def _pause(failures: int) -> None:
    time.sleep(min(60.0, RETRY_SECONDS * 2 ** (failures - 1)))


def _url(repo: str, revision: str, name: str) -> str:
    return f"https://huggingface.co/{repo}/resolve/{revision}/{name}"


def _ranged(url: str, first: int, last: int) -> Iterator[bytes]:
    """The bytes ``first``..``last`` (inclusive) of ``url`` in blocks of at most BLOCK_BYTES. A connection that drops goes on from the last
    byte received: the revision is a full commit, so the bytes are the same."""
    failures = 0
    while first <= last:
        try:
            for block in _request(url, first, last):
                first += len(block)
                failures = 0
                yield block
            return
        except Exception as error:
            failures += 1
            if failures > RETRIES or not _passes(error):
                raise
        _pause(failures)


def _request(url: str, first: int, last: int) -> Iterator[bytes]:
    """One request for the bytes ``first``..``last``.

    Refuses a response that is not the 206 for exactly this range, or whose body is shorter or longer."""
    request = urllib.request.Request(url, headers={"User-Agent": "infernix-fetch", "Range": f"bytes={first}-{last}"})
    with urllib.request.urlopen(request, timeout=120) as response:
        status = getattr(response, "status", None)
        if status != 206:
            raise Refused(f"{url}: range {first}-{last} was answered with status {status}, not 206")
        header = (response.headers.get("Content-Range") or "").strip()
        match = re.fullmatch(r"bytes (\d+)-(\d+)/(?:\d+|\*)", header)
        if match is None or (int(match.group(1)), int(match.group(2))) != (first, last):
            raise Refused(f"{url}: range {first}-{last} was answered with Content-Range {header!r}")
        remaining = last - first + 1
        while remaining:
            block = response.read(min(BLOCK_BYTES, remaining))
            if not block:
                raise IOError(f"{url}: range {first}-{last} ended {remaining} bytes short")
            remaining -= len(block)
            yield block
        if response.read(1):
            raise Refused(f"{url}: range {first}-{last} returned more bytes than requested")


def _get(url: str, first: int | None = None, last: int | None = None) -> bytes:
    """A whole small file, or (``first``, ``last``) a small range held in memory."""
    if first is not None:
        return b"".join(_ranged(url, first, last))
    request = urllib.request.Request(url, headers={"User-Agent": "infernix-fetch"})
    for failures in range(1, RETRIES + 2):
        try:
            with urllib.request.urlopen(request, timeout=120) as response:
                return response.read()
        except Exception as error:
            if failures > RETRIES or not _passes(error):
                raise
        _pause(failures)


def fetch(repo: str, revision: str, out: Path, patterns: list[str], files: tuple[str, ...] = FRONTEND_FILES) -> dict:
    out = Path(out)
    if not re.fullmatch(r"[0-9a-f]{40}", revision):
        # A branch or tag can advance between the many requests of one run; only a full commit pins every file.
        raise ValueError(f"--revision must be a full 40-hex commit SHA, not {revision!r}")
    if out.exists() and (not out.is_dir() or any(out.iterdir())):
        raise FileExistsError(f"{out} already exists and is not empty: fetch into a fresh directory")
    out.parent.mkdir(parents=True, exist_ok=True)
    stage = Path(tempfile.mkdtemp(prefix=out.name + ".fetch-", dir=out.parent))
    try:
        manifest = _fetch_into(stage, repo, revision, patterns, files)
        if out.exists():
            out.rmdir()  # empty, checked above
        stage.rename(out)
    except BaseException:
        shutil.rmtree(stage, ignore_errors=True)
        raise
    return manifest


def _fetch_into(stage: Path, repo: str, revision: str, patterns: list[str], files: tuple[str, ...]) -> dict:
    for name in files:
        try:
            data = _get(_url(repo, revision, name))
        except urllib.error.HTTPError as error:
            if error.code == 404 and name not in REQUIRED_FILES:
                continue
            if error.code == 404:
                raise ValueError(f"{repo}@{revision} has no {name}: a tensors-only fetch is unusable by the GGUF "
                                 "import and the n-gram tools, which read the checkpoint config") from error
            raise
        (stage / name).write_bytes(data)
    index = json.loads(_get(_url(repo, revision, "model.safetensors.index.json")))
    wanted = sorted(name for name in index["weight_map"] if any(fnmatchcase(name, p) for p in patterns))
    if not wanted:
        raise ValueError(f"no tensor of {repo} matches {patterns}")
    unmatched = [p for p in patterns if not any(fnmatchcase(name, p) for name in index["weight_map"])]
    if unmatched:
        # One pattern matching is not enough: a requested family (the vision tower, say) silently skipped would
        # leave the fetched set incomplete.
        raise ValueError(f"no tensor of {repo} matches {unmatched}")
    by_shard: dict[str, list[str]] = {}
    for name in wanted:
        by_shard.setdefault(index["weight_map"][name], []).append(name)
    # Every tensor's place in the local file follows from the shards' headers, so the header is written
    # first and each tensor's bytes stream into place in order.
    header: dict = {}
    plan: list[tuple[str, int, list[list[tuple[int, int, str]]]]] = []  # shard, data base, groups
    offset = 0
    for shard, names in sorted(by_shard.items()):
        url = _url(repo, revision, shard)
        length = struct.unpack("<Q", _get(url, 0, 7))[0]
        info = json.loads(_get(url, 8, 8 + length - 1))
        for name in names:
            _check_descriptor(shard, name, info.get(name))
        # Nearby ranges share a request group.
        spans = sorted((info[n]["data_offsets"][0], info[n]["data_offsets"][1], n) for n in names)
        # Each tensor owns its bytes: overlapping spans would be written in source-block order into regions the
        # header reserves per tensor, interleaving them.
        occupied = [span for span in spans if span[0] < span[1]]
        for (_, previous_end, previous), (begin, _, name) in zip(occupied, occupied[1:]):
            if begin < previous_end:
                raise ValueError(f"{shard}: tensors {previous!r} and {name!r} overlap in the data region")
        groups: list[list[tuple[int, int, str]]] = []
        for span in spans:
            if groups and span[0] - groups[-1][-1][1] <= GAP_BYTES and span[1] - groups[-1][0][0] <= REQUEST_BYTES:
                groups[-1].append(span)
            else:
                groups.append([span])
        for begin, finish, name in spans:
            header[name] = {"dtype": info[name]["dtype"], "shape": info[name]["shape"],
                            "data_offsets": [offset, offset + finish - begin]}
            offset += finish - begin
        plan.append((shard, 8 + length, groups))
    header["__metadata__"] = {"format": "pt", "source": f"{repo}@{revision}"}
    encoded = json.dumps(header, separators=(",", ":")).encode()
    encoded += b" " * (-len(encoded) % 8)
    manifest = {"repo": repo, "revision": revision, "tensors": {}}
    with (stage / "model.safetensors").open("wb") as stream:
        stream.write(struct.pack("<Q", len(encoded)))
        stream.write(encoded)
        for shard, base, groups in plan:
            url = _url(repo, revision, shard)
            for group in groups:
                hashers = {name: hashlib.sha256() for _, _, name in group}
                _stream_group(url, base, group, stream, hashers)
                for name, hasher in hashers.items():
                    manifest["tensors"][name] = {"shard": shard, "sha256": hasher.hexdigest()}
            print(f"{shard}: {sum(len(g) for g in groups)} tensors", flush=True)
        if stream.tell() != 8 + len(encoded) + offset:
            raise IOError(f"model.safetensors is {stream.tell()} bytes, its header says {8 + len(encoded) + offset}")
    (stage / "fetch_manifest.json").write_text(json.dumps(manifest, indent=1), encoding="utf-8")
    return manifest


def _check_descriptor(shard: str, name: str, item) -> None:
    """A tensor the converter can read: a known dtype whose byte span is exactly its shape's (a U8 [3] with two bytes
    would be published as fetched and refused only when converted)."""
    from math import prod

    from .sources.safetensors import _DTYPES

    if not isinstance(item, dict) or "data_offsets" not in item:
        raise ValueError(f"{shard}: tensor {name!r} is not in the shard's header")
    begin, end = item["data_offsets"]
    shape = item.get("shape")
    if item.get("dtype") not in _DTYPES:
        raise ValueError(f"{shard}/{name}: unsupported dtype {item.get('dtype')!r}")
    if (not isinstance(shape, list) or any(type(d) is not int or d < 0 for d in shape)
            or type(begin) is not int or type(end) is not int or not 0 <= begin <= end):
        raise ValueError(f"{shard}/{name}: invalid shape or byte range")
    if end - begin != prod(shape) * _DTYPES[item["dtype"]][1]:
        raise ValueError(f"{shard}/{name}: {end - begin} bytes do not hold {item['dtype']} {shape}")


def _stream_group(url: str, base: int, group: list[tuple[int, int, str]], stream, hashers: dict) -> None:
    """Write each tensor of ``group`` (sorted spans of one shard's data) to ``stream`` in order, hashing it.

    The covered range is requested in pieces of at most REQUEST_BYTES; bytes between tensors are dropped."""
    start, end = group[0][0], max(span[1] for span in group)
    first_open = 0  # tensors before it ended before the current block
    for piece in range(start, end, REQUEST_BYTES):
        piece_end = min(piece + REQUEST_BYTES, end)
        position = piece
        for block in _ranged(url, base + piece, base + piece_end - 1):
            block_start, position = position, position + len(block)
            while first_open < len(group) and group[first_open][1] <= block_start:
                first_open += 1
            for begin, finish, name in group[first_open:]:
                if begin >= position:
                    break
                low, high = max(begin, block_start), min(finish, position)
                if low < high:
                    part = block[low - block_start : high - block_start]
                    hashers[name].update(part)
                    stream.write(part)


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--repo", required=True)
    parser.add_argument("--revision", required=True, help="a commit SHA (pinned)")
    parser.add_argument("--out", type=Path, required=True, help="a directory that does not exist yet")
    parser.add_argument("--pattern", action="append", default=[], help="fnmatch pattern of tensor names")
    args = parser.parse_args(argv)
    manifest = fetch(args.repo, args.revision, args.out, args.pattern or ["mtp.*"])
    print(f"wrote {args.out / 'model.safetensors'}: {len(manifest['tensors'])} tensors", flush=True)


if __name__ == "__main__":
    main()
