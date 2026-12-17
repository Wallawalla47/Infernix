"""tools/quality/gdn_decay_count.py against a fake Hugging Face repository: ranged reads, revision pinning,
tensor pairing and its refusals."""

from __future__ import annotations

import json
import math
import struct

import pytest

from tools.quality import gdn_decay_count as gdn

COMMIT = "a" * 40


class Response:
    def __init__(self, body: bytes, status: int = 200, headers: dict | None = None) -> None:
        self._body, self.status, self.headers = body, status, headers or {}
        self.read_sizes: list = []

    def read(self, size: int = -1) -> bytes:
        self.read_sizes.append(size)
        return self._body if size < 0 else self._body[:size]

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


def test_a_range_request_needs_a_partial_response_of_exactly_the_bytes(monkeypatch) -> None:
    whole = bytes(range(256)) * 4
    monkeypatch.setattr(gdn.urllib.request, "urlopen", lambda request, timeout: Response(whole))
    with pytest.raises(RuntimeError, match="status 200"):
        gdn.fetch("http://x/shard", 0, 8)                       # the server ignored Range
    good = Response(whole[8:16], 206, {"Content-Range": "bytes 8-15/1024"})
    monkeypatch.setattr(gdn.urllib.request, "urlopen", lambda request, timeout: good)
    assert gdn.fetch("http://x/shard", 8, 8) == whole[8:16] and good.read_sizes == [9]
    short = Response(whole[8:12], 206, {"Content-Range": "bytes 8-15/1024"})
    monkeypatch.setattr(gdn.urllib.request, "urlopen", lambda request, timeout: short)
    with pytest.raises(RuntimeError, match="got 4"):
        gdn.fetch("http://x/shard", 8, 8)
    wrong = Response(whole[0:8], 206, {"Content-Range": "bytes 0-7/1024"})
    monkeypatch.setattr(gdn.urllib.request, "urlopen", lambda request, timeout: wrong)
    with pytest.raises(RuntimeError, match="Content-Range"):
        gdn.fetch("http://x/shard", 8, 8)


def shard_of(tensors: dict[str, list[float]]) -> bytes:
    header, body = {}, b""
    for name, values in tensors.items():
        raw = struct.pack(f"<{len(values)}f", *values)
        header[name] = {"dtype": "F32", "shape": [len(values)], "data_offsets": [len(body), len(body) + len(raw)]}
        body += raw
    text = json.dumps(header).encode()
    return struct.pack("<Q", len(text)) + text + body


class Hub:
    """Serves the index, the shard and the commit lookup; records every URL it was asked for."""

    def __init__(self, tensors: dict[str, list[float]], head: str = COMMIT) -> None:
        self.shard = shard_of(tensors)
        self.index = {"weight_map": {name: "s.safetensors" for name in tensors}}
        self.head, self.urls = head, []

    def __call__(self, url: str, start: int | None = None, length: int | None = None) -> bytes:
        self.urls.append(url)
        if url.endswith("/revision/main"):
            return json.dumps({"sha": self.head}).encode()
        if url.endswith("index.json"):
            return json.dumps(self.index).encode()
        return self.shard[start:start + length]


L = "model.language_model.layers.{}.linear_attn."


def test_one_commit_serves_every_read_and_a_report_names_it(monkeypatch, capsys) -> None:
    hub = Hub({L.format(0) + "A_log": [0.0, -9.0], L.format(0) + "dt_bias": [0.0, 0.0]})
    monkeypatch.setattr(gdn, "fetch", hub)
    assert gdn.main(["--repo", "o/m"]) == 0
    reads = [u for u in hub.urls if "/resolve/" in u]
    assert reads and all(f"/resolve/{COMMIT}/" in u for u in reads)
    out = capsys.readouterr().out
    assert COMMIT in out and "2 heads" in out and "layer 0 head 1" in out


def test_mismatched_head_counts_and_nonfinite_values_are_refused(monkeypatch) -> None:
    monkeypatch.setattr(gdn, "fetch", Hub({L.format(0) + "A_log": [0.0, 1.0], L.format(0) + "dt_bias": [0.0]}))
    with pytest.raises(SystemExit, match="2 heads, dt_bias 1"):
        gdn.main([f"--revision={COMMIT}"])
    monkeypatch.setattr(gdn, "fetch", Hub({L.format(0) + "A_log": [math.nan], L.format(0) + "dt_bias": [0.0]}))
    with pytest.raises(SystemExit, match="nonfinite"):
        gdn.main([f"--revision={COMMIT}"])
    monkeypatch.setattr(gdn, "fetch", Hub({L.format(0) + "A_log": [0.0]}))
    with pytest.raises(SystemExit, match="lists only"):
        gdn.main([f"--revision={COMMIT}"])


def test_the_same_layer_number_in_two_namespaces_is_two_reports(monkeypatch, capsys) -> None:
    tensors = {L.format(0) + "A_log": [0.0], L.format(0) + "dt_bias": [0.0],
               "mtp.layers.0.linear_attn.A_log": [-9.0], "mtp.layers.0.linear_attn.dt_bias": [-9.0]}
    monkeypatch.setattr(gdn, "fetch", Hub(tensors))
    gdn.main([f"--revision={COMMIT}"])
    out = capsys.readouterr().out
    assert out.count("total: 1 heads") == 2 and "mtp." in out and "model.language_model." in out
