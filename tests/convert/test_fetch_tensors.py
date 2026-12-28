"""tools.convert.fetch_tensors against a fake Hugging Face (no network)."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import re
import struct
import urllib.error

import pytest

from tools.convert import fetch_tensors

REPO, REVISION = "org/model", "0123456789abcdef0123456789abcdef01234567"
TENSORS = {
    "mtp.a": bytes(range(100)),
    "mtp.b": bytes(range(50, 100)),  # adjacent to mtp.a: shares its request group
    "mtp.big": bytes((7 * i) % 251 for i in range(300)),  # larger than the request limit below
    "other.x": b"x" * 40,
}


def _shard() -> tuple[bytes, int]:
    header, offset = {}, 0
    for name, data in TENSORS.items():
        header[name] = {"dtype": "U8", "shape": [len(data)], "data_offsets": [offset, offset + len(data)]}
        offset += len(data)
    encoded = json.dumps(header).encode()
    return struct.pack("<Q", len(encoded)) + encoded + b"".join(TENSORS.values()), 8 + len(encoded)


class Response:
    def __init__(self, status, headers, body):
        self.status, self.headers, self._body, self._at = status, headers, body, 0

    def read(self, count=-1):
        count = len(self._body) - self._at if count is None or count < 0 else count
        data = self._body[self._at : self._at + count]
        self._at += len(data)
        return data

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


class Hub:
    """Serves one repository; `fault(first, last, data)` may replace the answer to a tensor-data range."""

    def __init__(self, frontend, fault=None):
        shard, self.base = _shard()
        self.files = {
            "model.safetensors.index.json": json.dumps({"weight_map": {n: "s.safetensors" for n in TENSORS}}).encode(),
            "s.safetensors": shard,
            **frontend,
        }
        self.fault = fault
        self.ranges: list[tuple[int, int]] = []
        self.requests = 0

    def urlopen(self, request, timeout=None):
        self.requests += 1
        name = request.full_url.rsplit("/", 1)[1]
        if name not in self.files:
            raise urllib.error.HTTPError(request.full_url, 404, "not found", {}, None)
        data = self.files[name]
        spec = request.get_header("Range")
        if spec is None:
            return Response(200, {}, data)
        first, last = map(int, re.fullmatch(r"bytes=(\d+)-(\d+)", spec).groups())
        self.ranges.append((first, last))
        answer = Response(206, {"Content-Range": f"bytes {first}-{last}/{len(data)}"}, data[first : last + 1])
        if self.fault is not None and first >= self.base:
            answer = self.fault(first, last, data, answer)
        return answer


@pytest.fixture
def small_limits(monkeypatch):
    monkeypatch.setattr(fetch_tensors, "REQUEST_BYTES", 64, raising=False)
    monkeypatch.setattr(fetch_tensors, "BLOCK_BYTES", 16, raising=False)
    monkeypatch.setattr(fetch_tensors, "RETRY_SECONDS", 0.0, raising=False)


def _hub(monkeypatch, frontend=None, fault=None) -> Hub:
    hub = Hub({"config.json": b"{}"} if frontend is None else frontend, fault)
    monkeypatch.setattr(fetch_tensors.urllib.request, "urlopen", hub.urlopen)
    return hub


def _tensors(path: Path) -> dict[str, bytes]:
    raw = path.read_bytes()
    length = struct.unpack_from("<Q", raw)[0]
    header = json.loads(raw[8 : 8 + length])
    header.pop("__metadata__")
    return {n: raw[8 + length + h["data_offsets"][0] : 8 + length + h["data_offsets"][1]] for n, h in header.items()}


def test_fetch_bounds_every_request_and_hashes_each_tensor(tmp_path, monkeypatch, small_limits):
    hub = _hub(monkeypatch)
    out = tmp_path / "ckpt"

    manifest = fetch_tensors.fetch(REPO, REVISION, out, ["mtp.*"], files=("config.json",))

    wanted = {n: d for n, d in TENSORS.items() if n.startswith("mtp.")}
    assert _tensors(out / "model.safetensors") == wanted
    assert {n: t["sha256"] for n, t in manifest["tensors"].items()} == {
        n: hashlib.sha256(d).hexdigest() for n, d in wanted.items()
    }
    assert json.loads((out / "fetch_manifest.json").read_text()) == manifest
    data_requests = [(a, b) for a, b in hub.ranges if a >= hub.base]
    assert max(b - a + 1 for a, b in data_requests) <= 64
    # The 300-byte tensor needed several requests, not one.
    assert len(data_requests) >= 5
    assert (out / "config.json").read_bytes() == b"{}"
    assert [p.name for p in tmp_path.iterdir()] == ["ckpt"]


def _wrong_offset(first, last, data, answer):
    shifted = data[first - 16 : last - 16 + 1]
    return Response(206, {"Content-Range": f"bytes {first - 16}-{last - 16}/{len(data)}"}, shifted)


def _ignores_range(first, last, data, answer):
    return Response(200, {}, data)


@pytest.mark.parametrize("fault", [_wrong_offset, _ignores_range])
def test_a_response_for_another_range_is_refused_and_nothing_is_left(tmp_path, monkeypatch, small_limits, fault):
    _hub(monkeypatch, fault=fault)
    out = tmp_path / "ckpt"

    with pytest.raises(IOError, match="range"):
        fetch_tensors.fetch(REPO, REVISION, out, ["mtp.*"], files=("config.json",))

    assert list(tmp_path.iterdir()) == []


def test_a_dropped_connection_goes_on_where_it_ended(tmp_path, monkeypatch, small_limits):
    calls = []

    def drops(first, last, data, answer):
        calls.append(first)
        if len(calls) % 3 == 0:
            raise ConnectionResetError("dropped")
        if len(calls) % 3 == 1 and last - first >= 20:
            return Response(206, answer.headers, data[first : first + 20])  # 20 bytes, then nothing
        return answer

    whole, dropped = tmp_path / "whole", tmp_path / "dropped"
    _hub(monkeypatch)
    fetch_tensors.fetch(REPO, REVISION, whole, ["mtp.*"], files=("config.json",))
    _hub(monkeypatch, fault=drops)
    fetch_tensors.fetch(REPO, REVISION, dropped, ["mtp.*"], files=("config.json",))
    names = sorted(path.name for path in whole.iterdir())
    assert names == sorted(path.name for path in dropped.iterdir()) and len(calls) > 3
    for name in names:
        if name.endswith(".safetensors"):
            assert (dropped / name).read_bytes() == (whole / name).read_bytes()


def test_a_body_of_the_wrong_length_is_refused(tmp_path, monkeypatch, small_limits):
    def short(first, last, data, answer):
        return Response(206, answer.headers, data[first : last])

    _hub(monkeypatch, fault=short)
    with pytest.raises(IOError, match="short"):
        fetch_tensors.fetch(REPO, REVISION, tmp_path / "ckpt", ["mtp.*"], files=("config.json",))


def test_a_pinned_fetch_does_not_mix_in_files_of_another_revision(tmp_path, monkeypatch, small_limits):
    out = tmp_path / "ckpt"
    out.mkdir()
    (out / "chat_template.jinja").write_text("old revision's template")
    hub = _hub(monkeypatch, frontend={"config.json": b"{}"})  # the new revision has no chat template

    with pytest.raises(FileExistsError, match="fresh"):
        fetch_tensors.fetch(REPO, REVISION, out, ["mtp.*"], files=("config.json", "chat_template.jinja"))

    assert hub.requests == 0
    assert [p.name for p in out.iterdir()] == ["chat_template.jinja"]

    # A fresh destination gets exactly the new revision's files; an empty existing directory counts as fresh.
    fresh = tmp_path / "fresh"
    fresh.mkdir()
    fetch_tensors.fetch(REPO, REVISION, fresh, ["mtp.*"], files=("config.json", "chat_template.jinja"))
    assert sorted(p.name for p in fresh.iterdir()) == ["config.json", "fetch_manifest.json", "model.safetensors"]


def test_only_a_full_commit_pins_a_fetch(tmp_path, monkeypatch, small_limits):
    hub = _hub(monkeypatch)
    for revision in ("main", "abc123", "0123456789ABCDEF0123456789ABCDEF01234567"):
        with pytest.raises(ValueError, match="40-hex"):
            fetch_tensors.fetch(REPO, revision, tmp_path / "ckpt", ["mtp.*"], files=("config.json",))
    assert hub.requests == 0 and not (tmp_path / "ckpt").exists()


def test_every_requested_pattern_must_match_something(tmp_path, monkeypatch, small_limits):
    _hub(monkeypatch)
    with pytest.raises(ValueError, match=r"matches \['vision\.\*'\]"):
        fetch_tensors.fetch(REPO, REVISION, tmp_path / "ckpt", ["mtp.*", "vision.*"], files=("config.json",))
    assert not (tmp_path / "ckpt").exists()


def test_a_descriptor_whose_bytes_do_not_hold_its_shape_is_refused_before_publishing(tmp_path, monkeypatch, small_limits):
    monkeypatch.setitem(TENSORS, "mtp.short", b"ab")
    hub = _hub(monkeypatch)
    header = json.loads(hub.files["s.safetensors"][8 : hub.base])
    header["mtp.short"]["shape"] = [3]  # U8 [3] with two bytes
    encoded = json.dumps(header).encode()
    hub.files["s.safetensors"] = struct.pack("<Q", len(encoded)) + encoded + hub.files["s.safetensors"][hub.base :]
    hub.files["model.safetensors.index.json"] = json.dumps(
        {"weight_map": {n: "s.safetensors" for n in TENSORS}}).encode()
    with pytest.raises(ValueError, match="do not hold U8"):
        fetch_tensors.fetch(REPO, REVISION, tmp_path / "ckpt", ["mtp.*"], files=("config.json",))
    assert not (tmp_path / "ckpt").exists()


def test_overlapping_tensor_spans_are_refused_before_anything_is_written(tmp_path, monkeypatch, small_limits):
    """RX-787."""
    hub = _hub(monkeypatch)
    header = json.loads(hub.files["s.safetensors"][8 : hub.base])
    header["mtp.b"]["data_offsets"] = [header["mtp.a"]["data_offsets"][1] - 10, header["mtp.a"]["data_offsets"][1] + 40]
    encoded = json.dumps(header).encode()
    hub.files["s.safetensors"] = struct.pack("<Q", len(encoded)) + encoded + hub.files["s.safetensors"][hub.base :]
    with pytest.raises(ValueError, match="overlap"):
        fetch_tensors.fetch(REPO, REVISION, tmp_path / "ckpt", ["mtp.*"], files=("config.json",))
    assert list(tmp_path.iterdir()) == []


def test_a_missing_checkpoint_config_is_an_error_but_other_frontend_files_are_optional(tmp_path, monkeypatch, small_limits):
    """RX-788."""
    _hub(monkeypatch, frontend={})
    with pytest.raises(ValueError, match="no config.json"):
        fetch_tensors.fetch(REPO, REVISION, tmp_path / "ckpt", ["mtp.*"])
    assert list(tmp_path.iterdir()) == []
    _hub(monkeypatch)  # config.json only: the tokenizer files and the rest are absent and skipped
    fetch_tensors.fetch(REPO, REVISION, tmp_path / "ok", ["mtp.*"])
    assert (tmp_path / "ok" / "config.json").is_file()
