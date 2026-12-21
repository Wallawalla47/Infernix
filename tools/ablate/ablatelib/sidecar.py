"""v3 sidecars: the base direction, one trial's cut, and the export a user shares.

A sidecar is one safetensors file (docs/ablate.md#the-sidecar-file): its metadata holds "format" (FORMAT) and
"config" (one JSON object as text: the alpha tables, the provenance, the gate's parameters and its fit record), its
tensors are "direction" (F32 [rows, hidden]) and, with a gate, "gate" (F32 [gate layers, hidden]). This module writes
and reads the container itself (it is an 8-byte little-endian header length, the JSON header, then the tensors'
bytes), so the tool needs no package beyond numpy for it. Inside a run folder the file is FILE; an export is
<name>.safetensors.

Band shape (heretic's, per lane): a peak position, a peak weight, a reach and an edge weight; the per-layer alpha
falls linearly from the peak to the edge weight at `reach` layers away, and is 0 beyond. Two of heretic's rules are
load-bearing: every parameter is sampled every trial, and the edge weight is sampled as a fraction of the peak
(multivariate TPE refuses conditional or variable-range parameters). Layers outside a band are absent from the
table, which the engine reads as alpha 0.

heretic's direction scope is sampled every trial too: 'global' applies one direction, interpolated between two
neighbouring layers' rows at direction_index (0.4-0.9 of the depth), at every layer; 'per layer' cuts each layer
along its own row.

A model with a looped core (Inkling 2 runs layers 6-17 three times a token) adds one weight for each pass but the
last, in [0, 1], shared by both lanes: a core layer's alpha on pass p is its band alpha times that pass's weight, and
the last pass, where a core layer's direction row is read, takes the band alpha itself. Weights of 1 are the uniform
cut of every pass; weights of 0 cut the core once. Core layers are then written as lists of one alpha a pass.
"""

from __future__ import annotations

import json
import math
import os
import struct
from dataclasses import dataclass
from pathlib import Path

import numpy as np

FORMAT = "ablate-direction-v3"
FILE = "sidecar.safetensors"   # a sidecar's file inside a run folder (direction/, fit/.../tN/, candidates/NAME/)
TABLES = ("alpha_attn_per_layer", "alpha_mlp_per_layer", "alpha_per_layer")
LANES = ("attn", "mlp")
ALPHA_MAX = 4.0      # the engine's kAlphaMax


@dataclass(frozen=True)
class Band:
    max_weight: float
    max_weight_position: float
    min_weight: float
    min_weight_distance: float

    def alpha_at(self, layer: int) -> float:
        distance = abs(layer - self.max_weight_position)
        if distance > self.min_weight_distance:
            return 0.0
        if self.min_weight_distance == 0.0:
            return self.max_weight
        return self.max_weight + (distance / self.min_weight_distance) * (self.min_weight - self.max_weight)


@dataclass(frozen=True)
class Loop:
    """A looped core: layers start..end-1 run `passes` times a token (the artifact's text config "loop")."""
    start: int
    end: int
    passes: int

    def __contains__(self, layer: int) -> bool:
        return self.start <= layer < self.end


def pass_weight_names(loop: Loop | None) -> list[str]:
    """The sampled pass weights: one for each pass but the last (none without a loop)."""
    return [f"core.pass_weight_{p}" for p in range(1, loop.passes)] if loop else []


MAX_WEIGHT = (0.8, 1.5)          # heretic's peak range
MAX_WEIGHT_LOOPED = (0.8, 3.0)   # a looped core cut on fewer passes needs a stronger peak (see search_space)


def search_space(n_layers: int, loop: Loop | None = None) -> dict[str, tuple[float, float]]:
    """heretic's ranges for every sampled parameter: the direction index and each lane's band; with a looped core, the
    weight of each pass but the last, and a peak up to 3.0. On Inkling 2 Mini (2026-11-26) a kept cut's band cut on the
    core's last pass alone left 35 of 40 held-out refusals that the same band on all three passes removed (2 of 40):
    within heretic's 1.5, the passes' weights could not trade the repeats for strength."""
    last = n_layers - 1
    space = {"direction_index": (0.4 * last, 0.9 * last)}
    peak = MAX_WEIGHT_LOOPED if loop else MAX_WEIGHT
    for lane in LANES:
        space.update({f"{lane}.max_weight": peak, f"{lane}.max_weight_position": (0.6 * last, 1.0 * last),
                      f"{lane}.min_weight": (0.0, 1.0), f"{lane}.min_weight_distance": (1.0, 0.6 * last)})
    space.update({name: (0.0, 1.0) for name in pass_weight_names(loop)})
    return space


def sample_band(trial, n_layers: int, lane: str, loop: Loop | None = None) -> Band:
    space = search_space(n_layers, loop)
    max_weight = trial.suggest_float(f"{lane}.max_weight", *space[f"{lane}.max_weight"])
    position = trial.suggest_float(f"{lane}.max_weight_position", *space[f"{lane}.max_weight_position"])
    min_weight = trial.suggest_float(f"{lane}.min_weight", *space[f"{lane}.min_weight"]) * max_weight   # a fraction
    reach = trial.suggest_float(f"{lane}.min_weight_distance", *space[f"{lane}.min_weight_distance"])
    return Band(max_weight, position, min_weight, reach)


def sample_pass_weights(trial, loop: Loop | None) -> tuple[float, ...] | None:
    """Each core pass's weight, the last 1.0 (None without a loop)."""
    if loop is None:
        return None
    return tuple(trial.suggest_float(name, 0.0, 1.0) for name in pass_weight_names(loop)) + (1.0,)


def lane_tables(bands: dict[str, Band], n_layers: int, loop: Loop | None = None,
                pass_weights: tuple[float, ...] | None = None) -> dict[str, dict[str, float | list[float]]]:
    """Each lane's table: layer -> alpha; with pass weights, a core layer -> one alpha a pass (its band alpha times
    each pass's weight)."""
    if (loop is None) != (pass_weights is None) or (loop is not None and len(pass_weights) != loop.passes):
        raise ValueError("pass weights need a loop, one a pass")
    out = {}
    for lane, band in bands.items():
        table = {}
        for layer in range(n_layers):
            alpha = band.alpha_at(layer)
            if alpha <= 0.0:
                continue
            table[str(layer)] = [alpha * w for w in pass_weights] if loop is not None and layer in loop else alpha
        out[f"alpha_{lane}_per_layer"] = table
    return out


def band_summary(bands: dict[str, Band], pass_weights: tuple[float, ...] | None = None) -> str:
    text = " | ".join(f"{lane} L{b.max_weight_position:.0f} x{b.max_weight:.2f} edge {b.min_weight:.2f} "
                      f"reach {b.min_weight_distance:.0f}" for lane, b in bands.items())
    if pass_weights is not None:
        text += " | passes " + "/".join(f"{w:.2f}" for w in pass_weights)
    return text


def global_direction(rows: np.ndarray, direction_index: float) -> np.ndarray:
    """heretic's global direction: normalize(lerp(rows[i], rows[i+1], frac(direction_index)))."""
    weight, index = math.modf(direction_index)
    i = int(index)
    if not 0 <= i < len(rows) - 1:
        raise ValueError(f"direction_index {direction_index} outside 0..{len(rows) - 1}")
    v = rows[i] + (rows[i + 1] - rows[i]) * weight
    return (v / np.linalg.norm(v)).astype(np.float32)


@dataclass
class Sidecar:
    """A sidecar's contents: its config (the JSON object), its direction rows and, with a gate, the gate's rows."""
    config: dict
    direction: np.ndarray            # float32 [rows, hidden]
    gate: np.ndarray | None = None   # float32 [gate layers, hidden]


MAX_HEADER = 100 << 20   # the safetensors format's cap


def _f32_rows(name: str, rows: np.ndarray) -> np.ndarray:
    rows = np.asarray(rows)
    if rows.ndim != 2 or rows.shape[0] < 1 or rows.shape[1] < 1:
        raise ValueError(f"{name}: rows must be a [rows, hidden] array, not shape {rows.shape}")
    if rows.dtype != np.float32:
        raise ValueError(f"{name}: rows must be float32, not {rows.dtype}")
    return np.ascontiguousarray(rows, dtype="<f4")


def encode(sc: Sidecar) -> bytes:
    """The safetensors bytes of a sidecar: the direction's data first, then the gate's."""
    if (sc.gate is None) != ("gate" not in sc.config):
        raise ValueError("a gate's rows go with a gate in the config, and only then")
    tensors = [("direction", _f32_rows("direction", sc.direction))]
    if sc.gate is not None:
        tensors.append(("gate", _f32_rows("gate", sc.gate)))
    return _encode(FORMAT, sc.config, tensors)


def encode_gate(config: dict, rows: np.ndarray) -> bytes:
    """A detector with no direction or per-layer cut tables."""
    return _encode("ablate-gate-v1", config, [("gate", _f32_rows("gate", rows))])


def _encode(format_name: str, config: dict, tensors: list[tuple[str, np.ndarray]]) -> bytes:
    metadata = {"format": format_name, "config": json.dumps(config, separators=(",", ":"), allow_nan=False)}
    header: dict = {"__metadata__": metadata}
    offset = 0
    for name, rows in tensors:
        header[name] = {"dtype": "F32", "shape": list(rows.shape), "data_offsets": [offset, offset + rows.nbytes]}
        offset += rows.nbytes
    text = json.dumps(header, separators=(",", ":")).encode("utf-8")
    text += b" " * (-len(text) % 8)   # the format's recommended alignment of the data section
    return struct.pack("<Q", len(text)) + text + b"".join(rows.tobytes() for _, rows in tensors)


def decode(data: bytes, where: str = "sidecar") -> Sidecar:
    """A sidecar from its file's bytes; SystemExit naming `where` when it is not a v3 sidecar."""
    def bad(why: str):
        raise SystemExit(f"{where}: {why}")
    if len(data) < 8:
        bad("not a safetensors file (shorter than its header length)")
    (n,) = struct.unpack("<Q", data[:8])
    if n == 0 or n > MAX_HEADER or 8 + n > len(data):
        bad(f"not a safetensors file (header length {n} of a {len(data)}-byte file)")
    try:
        header = json.loads(data[8:8 + n].decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as e:
        bad(f"its safetensors header is not JSON ({e})")
    meta = header.pop("__metadata__", None) or {}
    if meta.get("format") != FORMAT:
        bad(f"format {meta.get('format')!r}; this tool writes and reads {FORMAT} (a .safetensors sidecar)")
    try:
        config = json.loads(meta["config"])
    except (KeyError, TypeError, json.JSONDecodeError):
        bad("its metadata has no JSON config")
    body = data[8 + n:]
    arrays: dict[str, np.ndarray] = {}
    for name, entry in header.items():
        if name not in ("direction", "gate"):
            bad(f"unknown tensor {name!r}")
        begin, end = entry["data_offsets"]
        shape = [int(x) for x in entry["shape"]]
        if entry["dtype"] != "F32" or len(shape) != 2 or not 0 <= begin <= end <= len(body) or \
                end - begin != shape[0] * shape[1] * 4:
            bad(f"tensor {name!r} is not F32 [rows, hidden] inside the file")
        arrays[name] = np.frombuffer(body[begin:end], dtype="<f4").reshape(shape).astype(np.float32)
    if "direction" not in arrays:
        bad("no tensor 'direction'")
    return Sidecar(config, arrays["direction"], arrays.get("gate"))


def load(path: Path) -> Sidecar:
    return decode(Path(path).read_bytes(), str(path))


def save(path: Path, sc: Sidecar) -> Path:
    """Writes `sc` to `path` whole or not at all (a temporary file, then a replace)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_bytes(encode(sc))
    os.replace(tmp, path)
    return path


def read(path: Path) -> dict:
    """A sidecar's config."""
    return load(path).config


def rows_of(path: Path) -> np.ndarray:
    """A sidecar's direction rows, [rows, hidden]."""
    return load(path).direction


def direction_sha256(path: Path) -> str:
    """The SHA-256 of a sidecar's direction rows (their float32 bytes): which direction it cuts along."""
    import hashlib
    return hashlib.sha256(rows_of(path).astype("<f4").tobytes()).hexdigest()


def write_base(out_dir: Path, rows: np.ndarray, source: str, notes: str) -> Path:
    """The direction step's output: per-layer unit rows and no cut (empty tables)."""
    cfg = {"alpha_attn_per_layer": {}, "alpha_mlp_per_layer": {}, "generation": {"source": source, "notes": notes}}
    return save(Path(out_dir) / FILE, Sidecar(cfg, np.asarray(rows, dtype=np.float32)))


def write_trial(base: Path, out_dir: Path, tables: dict[str, dict[str, float | list[float]]],
                direction: np.ndarray | None, notes: str) -> Path:
    """One candidate: the base's direction (or one global row), the trial's per-lane tables (a value is one alpha, or
    a looped layer's list of one alpha a pass)."""
    sc = load(base)
    cfg = sc.config
    for field_name, table in tables.items():
        if field_name not in ("alpha_attn_per_layer", "alpha_mlp_per_layer"):
            raise ValueError(field_name)
        values = [a for v in table.values() for a in (v if isinstance(v, list) else [v])]
        if any(not 0.0 <= a <= ALPHA_MAX for a in values):
            raise ValueError(f"{field_name}: alpha outside [0, {ALPHA_MAX}]")
        cfg[field_name] = {k: [float(a) for a in v] if isinstance(v, list) else float(v) for k, v in table.items()}
    cfg.pop("alpha_per_layer", None)
    rows = sc.direction
    if direction is not None:
        row = np.asarray(direction, dtype=np.float32).reshape(1, -1)
        if row.shape[1] != rows.shape[1] or abs(float(np.linalg.norm(row)) - 1.0) > 1e-3:
            raise ValueError("a global direction must be one unit row of the hidden size")
        rows = row
    cfg["generation"] = dict(cfg.get("generation") or {}, notes=notes)
    return save(Path(out_dir) / FILE, Sidecar(cfg, rows, sc.gate))


def copy(src: Path, dest: Path) -> Path:
    """Copies the sidecar file `src` to `dest` (a file path)."""
    return save(dest, load(src))
