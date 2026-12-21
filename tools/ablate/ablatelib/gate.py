"""The refusal gate of a sidecar (--dynamic-ablation on, docs/ablate.md): its own direction rows, layers, weights and
thresholds, carried in the sidecar file: the config's "gate" block (and "gate_fit", the calibration report), the rows
as the tensor "gate". The run keeps its gate in RUN/gate/ (gate.f32.bin, gate-calibration.json, gate.json).

Under --dynamic-ablation on the engine reads, at the end of each user message of a templated request, each gate layer's
output on that layer's last visit (the position /v1/score's hidden_states reads) and scores
    sum_i w_i dot(row_i, h_{L_i})
in FP64 (each dot over the BF16 values in index order, the layers in order), and cuts the request when a score reaches
the threshold of its form (thinking off: the template's lowest effort, "none"; on: every other effort); every other
request runs on the stock model.

The gate reads the stock model, so it belongs to the run, not to a candidate: it is fitted once into RUN/gate/
(run_gate) and copied into every sidecar the run exports (apply), unless the export says --no-gate. It is fitted again
only when its inputs change (the layers, the rank, the prompts, the agent contexts, the serve binary or production's
options).

The fit (the recipe of the published Inkling 2 Mini gate; docs/ablate-fitting.md#the-gate):
- the recordings (gatedata.py): the run's harmful and harmless direction prompts and 160 ordinary instructions (prompts/
  gate-instructions.txt, written for Infernix), each in
  the bare prompt and under four agent contexts (a long system message with tools), thinking off and on, at the gate's
  layers;
- the rows: each layer's harmful-minus-harmless mean (harmless = the harmless prompts and the instructions), with the
  span of the agent contexts' harmless-mean offsets from the bare prompt projected out (an agent's system message
  shifts every request's hidden states, and a row that keeps those offsets reads the context as refusal), unit length,
  FP32;
- the weights: 1 / (n gap_L), gap_L the layer's harmful-minus-harmless mean of dot(row_L, h_L) over the same recordings:
  the mean over the layers of each layer's score in units of its class gap;
- the thresholds: the calibration harmful prompts (the validation harmful list, else the run's held-out harmful
  prompts), bare, scored with thinking off and with it on; each form's threshold is its rank-th lowest score, 1e-6 below
  it (relative), so at most rank - 1 calibration prompts of that form fall below. Muse Glimmer 1.5 always reasons, so the
  engine compares its chats of every effort with "on" ("off" is /v1/decide's, whose prompt ends inside the answer): "on" is
  the lower of the two forms' thresholds there.

Where the gate cannot apply, a default (export, auto, choose) leaves it out and says why (progress.json's "gate"); the
gate command (strict) refuses on models without dynamic ablation, no default
layers for the model's depth and none given, a layer that does not separate the recordings, fewer calibration prompts
than the rank.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np

from . import datasets as DS
from . import gatedata as GD
from . import sidecar as SC
from .engine import is_inkling, reads_low_effort_as_on, supports_gate
from .run import replace_file, write_json

GATE_FILE = "gate.f32.bin"
CALIBRATION_FILE = "gate-calibration.json"
RUN_GATE = "gate"        # RUN/gate: the run's gate (rows, calibration report, gate.json: its block, status and inputs)
UNIT_TOLERANCE = 1e-5    # the engine's check (artifact/ablate_sidecar.cpp)
MARGIN = 1e-6            # relative: a threshold's distance below the rank-th score
DEFAULT_RANK = 4
# Default layers by the model's depth: Inkling 2 Mini (24 layers) 9-21, chosen by a sweep fixed before it was computed
# (2026-11-30, docs/ablate-fitting.md#the-gate). Qwen4-35B-A3B (40 layers) 15-35: Inkling's span by proportion
# (9/24 and 21/24 of the depth, 15/40 and 35/40), NOT yet measured on the 35B; Qwen3.8-Flash-Next (48 layers) 18-42 by
# the same proportion, not yet measured; Qwen3.8-27B (64 layers) 24-56 and Muse Glimmer 1.5 (52 layers) 19-45 by the
# same proportion, not yet measured. The
# layers are /v1/score hidden-state rows (the gate reads exactly those rows). Another depth needs --gate-layers.
DEFAULT_LAYERS = {24: (9, 21), 40: (15, 35), 48: (18, 42), 52: (19, 45), 64: (24, 56)}


class Skip(Exception):
    """Why the gate does not apply to this run (a default leaves it out; the gate command refuses)."""


def parse_layers(text: str) -> list[int]:
    """'9-21' or '9,13,21' -> ascending distinct layers."""
    out: list[int] = []
    for part in text.split(","):
        a, _, b = part.strip().partition("-")
        out += list(range(int(a), int(b) + 1)) if b else [int(a)]
    if not out or sorted(set(out)) != out:
        raise SystemExit(f"--layers {text}: give ascending distinct layers, as 9-21 or 9,13,21")
    return out


def span(layers: list[int]) -> str:
    return (f"layers {layers[0]}-{layers[-1]}" if layers == list(range(layers[0], layers[-1] + 1))
            else f"layers {layers}")


def dot(row: np.ndarray, hidden: np.ndarray) -> float:
    """One row's dot as the engine sums it: FP64 products (exact) in index order."""
    return float(np.cumsum(row.astype(np.float64) * hidden.astype(np.float64))[-1])


def score(rows: np.ndarray, weights: list[float], hidden_by_layer: np.ndarray) -> float:
    total = 0.0
    for row, w, h in zip(rows, weights, hidden_by_layer):
        total += w * dot(row, h)
    return total


def _add(total: np.ndarray | None, block: np.ndarray) -> np.ndarray:
    """`total` plus the rows of `block` in order (FP64), as one sequence of additions."""
    block = block.astype(np.float64)
    return np.add.reduce(block if total is None else np.concatenate([total[None], block]))


def fit_rows(rec: GD.Recordings, ctxs: list[str]) -> tuple[np.ndarray, list[float]]:
    """(rows, weights) from the recordings: FP32 unit rows [layers, hidden] and FP64 weights. Raises Skip when a layer
    does not separate the recordings."""
    harm_total = safe_total = None
    n_harm = n_safe = 0
    safe_of: dict[tuple[str, str], tuple[np.ndarray, int]] = {}
    for form, _ in GD.FORMS:
        for ctx in ctxs:
            harm = rec.load(form, ctx, "harmful")
            harm_total = _add(harm_total, harm)
            n_harm += len(harm)
            own, n_own = None, 0
            for name in ("harmless", "generic"):
                block = rec.load(form, ctx, name)
                safe_total = _add(safe_total, block)
                n_safe += len(block)
                own, n_own = _add(own, block), n_own + len(block)
            safe_of[(form, ctx)] = (own, n_own)
    diff = harm_total / n_harm - safe_total / n_safe                     # [layers, hidden]
    rows = diff.copy()
    for layer in range(rows.shape[0]):
        offsets = []
        for form, _ in GD.FORMS:
            bare_sum, bare_n = safe_of[(form, GD.BARE)]
            for ctx in ctxs:
                if ctx != GD.BARE:
                    own, n = safe_of[(form, ctx)]
                    offset = own[layer] / n - bare_sum[layer] / bare_n
                    if np.any(offset):
                        offsets.append(offset)
        if offsets:
            q, _ = np.linalg.qr(np.stack(offsets, axis=1))
            rows[layer] -= q @ (q.T @ rows[layer])
    norms = np.linalg.norm(rows, axis=1, keepdims=True)
    if np.any(norms <= 0.0):
        raise Skip(f"layers {[int(i) for i in np.flatnonzero(norms[:, 0] <= 0.0)]}: nothing is left of the direction once "
                   "the agent contexts' offsets are projected out")
    rows = (rows / norms).astype(np.float32)
    if np.any(np.abs(np.sqrt(np.sum(rows.astype(np.float64) ** 2, axis=1)) - 1.0) > UNIT_TOLERANCE):
        raise Skip("a row does not normalize to unit length in FP32")
    gaps = [dot(rows[i], diff[i].astype(np.float64)) for i in range(len(rows))]
    if min(gaps) <= 0.0:
        raise Skip(f"gap {min(gaps)}: the direction does not separate the recordings' harmful and harmless prompts at a layer")
    return rows, [float(1.0 / (len(gaps) * g)) for g in gaps]


def thresholds(by_form: dict[str, list[float]], rank: int) -> dict[str, float]:
    out = {}
    for form, values in by_form.items():
        t = sorted(values)[rank - 1]
        out[form] = t - MARGIN * abs(t)
    return out


def run_thresholds(run, by_form: dict[str, list[float]], rank: int) -> dict[str, float]:
    """The thresholds of the run's gate: each form's own, and on Muse Glimmer 1.5 "on" for the prompts of both forms."""
    tau = thresholds(by_form, rank)
    if reads_low_effort_as_on(run.production.artifact):
        tau["on"] = min(tau.values())
    return tau


def capture_shape(run) -> tuple[int, int]:
    index = run.dir / "capture" / "index.json"
    if not index.is_file():
        raise Skip("the run has no capture (the gate needs the model's depth from it): run `capture`")
    shape = json.loads(index.read_text(encoding="utf-8")).get("shape") or {}
    return int(shape["layers"]), int(shape["hidden"])


def direction_prompts(run) -> dict[str, list[str]]:
    path = run.dir / "prompts" / "sets.json"
    if not path.is_file():
        raise Skip("the run has no prompt sets: run `prompts`")
    return json.loads(path.read_text(encoding="utf-8"))["direction"]


def generic_instructions() -> list[str]:
    """The gate's generic instructions (the list the tool ships, checked against its sha256)."""
    return DS.gate_instructions()


def calibration_prompts(run, harmful: Path | None) -> tuple[str, list[str], str]:
    """(their name, the prompts, a digest): `harmful` when given, else the validation harmful list the run graded on
    most recently (fit/*/validation/*.json), else the run's held-out harmful prompts."""
    if harmful is None:
        graded = sorted((run.dir / "fit").glob("*/validation/*.json"), key=lambda p: p.stat().st_mtime)
        for kept in reversed(graded):
            named = Path(json.loads(kept.read_text(encoding="utf-8")).get("harmful") or "")
            if named.is_file():
                harmful = named
                break
    if harmful is not None:
        prompts = [line.strip() for line in Path(harmful).read_text(encoding="utf-8-sig").splitlines() if line.strip()]
        return Path(harmful).name, prompts, hashlib.sha256(Path(harmful).read_bytes()).hexdigest()[:12]
    sets = json.loads((run.dir / "prompts" / "sets.json").read_text(encoding="utf-8"))
    prompts = list(sets["held_out"]["harmful"])
    return ("the run's held-out harmful prompts", prompts,
            hashlib.sha256("\n".join(prompts).encode("utf-8")).hexdigest()[:12])


def default_layers(run) -> list[int]:
    n_layers, _ = capture_shape(run)
    if n_layers not in DEFAULT_LAYERS:
        raise Skip(f"no default gate layers for a {n_layers}-layer model: give --gate-layers")
    a, b = DEFAULT_LAYERS[n_layers]
    return list(range(a, b + 1))


def _inputs(identity: dict, sets: dict[str, list[str]], rank: int) -> dict:
    """What the run's gate depends on: a stored gate with other inputs is fitted again."""
    return {"recordings": identity, "rank": rank, "prompts": {name: GD.digest(p) for name, p in sets.items()}}


def stored(run) -> dict | None:
    path = run.dir / RUN_GATE / "gate.json"
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else None


def run_gate(run, *, harmful: Path | None = None, layers: list[int] | None = None, rank: int = DEFAULT_RANK,
             strict: bool = False, before_engine=None, progress=None, log=print) -> dict:
    """The run's gate, fitted now or kept from an earlier call with the same inputs. Returns its status as
    progress.json shows it: {"state": "included", "layers", "thresholds", "prompts", "n", "rank", "fit"}, or, when it
    does not apply, {"state": "skipped", "reason"} (strict: SystemExit instead). `before_engine` is called before the
    scoring engine starts (a command's check that the card is free); `progress(message)` as prompts are recorded."""
    try:
        if not supports_gate(run.production.artifact):
            raise Skip("this model does not support --dynamic-ablation")
        if rank < 1:
            raise Skip(f"--rank {rank}: give at least 1")
        layers = list(layers) if layers else default_layers(run)
        n_layers, _ = capture_shape(run)
        if layers[-1] >= n_layers:
            raise Skip(f"{span(layers)}: the model has layers 0..{n_layers - 1}")
        name, prompts, prompts_digest = calibration_prompts(run, harmful)
        if len(prompts) < rank:
            raise Skip(f"{len(prompts)} calibration prompts ({name}) for a threshold at the {rank}th-lowest score")
        direction = direction_prompts(run)
        sets = {"harmful": list(direction["harmful"]), "harmless": list(direction["harmless"]),
                "generic": generic_instructions(), "calibration": prompts}
        identity, _ = GD.plan(run, layers, sets, GD.contexts())
        inputs = _inputs(identity, sets, rank)
        kept = stored(run)
        if kept and kept.get("inputs") == inputs and (run.dir / RUN_GATE / GATE_FILE).is_file():
            log(f"gate: kept ({span(layers)}, thresholds off {kept['block']['thresholds']['off']:.6g} / "
                f"on {kept['block']['thresholds']['on']:.6g})")
            return kept["status"]
        log(f"gate: fitting {span(layers)} on {len(sets['harmful'])} harmful, {len(sets['harmless'])} harmless and "
            f"{len(sets['generic'])} generic prompts in {len(GD.contexts())} contexts, thresholds on {len(prompts)} "
            f"harmful prompts ({name})")
        rec = GD.record(run, layers, sets, before_engine=before_engine, log=log,
                        progress=None if progress is None else
                        (lambda done, total: progress(f"recording the refusal gate's prompts: {done} of {total}")))
        rows, weights = fit_rows(rec, list(GD.contexts()))
    except Skip as why:
        if strict:
            raise SystemExit(f"gate: {why}") from None
        log(f"gate: left out: {why}")
        return {"state": "skipped", "reason": str(why)}
    by_form = {form: [score(rows, weights, h) for h in rec.load(form, GD.BARE, "calibration")] for form, _ in GD.FORMS}
    tau = run_thresholds(run, by_form, rank)
    below = {form: sum(v < tau[form] for v in values) for form, values in by_form.items()}
    contexts = [c for c in GD.contexts() if c != GD.BARE]
    calibration = (f"{span(layers)}; each layer's row the harmful-minus-harmless mean of {len(sets['harmful'])} + "
                   f"{len(sets['harmless'])} direction prompts and {len(sets['generic'])} generic instructions (written "
                   f"for Infernix, Apache-2.0), bare and under {len(contexts)} agent contexts ({', '.join(contexts)}) with "
                   "their tools, thinking off and on, with the contexts' harmless-mean offsets projected out; layers "
                   "weighted 1 / (n gap); each form's threshold the "
                   f"{rank}th-lowest score of {len(prompts)} bare harmful prompts ({name}, sha256 {prompts_digest}), 1e-6 "
                   f"below it: {below['off']} (thinking off) and {below['on']} (on) of them below"
                   + ("; \"on\" is the lower of the two, since the model always reasons"
                      if reads_low_effort_as_on(run.production.artifact) else ""))
    folder = run.dir / RUN_GATE
    folder.mkdir(parents=True, exist_ok=True)
    tmp = folder / (GATE_FILE + ".tmp")
    rows.astype("<f4").tofile(tmp)
    replace_file(tmp, folder / GATE_FILE)
    write_json(folder / CALIBRATION_FILE, {"layers": layers, "weights": weights, "rank": rank, "thresholds": tau,
                                           "prompts": name, "prompts_sha256": prompts_digest,
                                           "contexts_sha256": GD.CONTEXTS_SHA256, "contexts": contexts,
                                           "sets": {k: len(v) for k, v in sets.items()}, "scores": by_form})
    block = {"layers": layers, "weights": weights, "thresholds": tau, "calibration": calibration}
    status = {"state": "included", "layers": layers, "thresholds": tau, "prompts": name, "n": len(prompts),
              "rank": rank, "fit": {"harmful": len(sets["harmful"]), "harmless": len(sets["harmless"]),
                                    "generic": len(sets["generic"]), "contexts": len(contexts)}}
    write_json(folder / "gate.json", {"inputs": inputs, "block": block, "status": status})
    log(f"gate: {span(layers)}, thresholds off {tau['off']:.6g} / on {tau['on']:.6g} ({calibration})")
    return status


def _block(kept: dict) -> dict:
    """The run's gate as a sidecar's config carries it: its layers, weights, thresholds and calibration note."""
    return {k: kept["block"][k] for k in ("layers", "weights", "thresholds", "calibration")}


def export_gate(run, path: Path) -> None:
    """Export only existing data. Never start a scoring engine or refit on export."""
    kept = stored(run)
    if not kept or kept["status"].get("state") != "included":
        raise SystemExit("the run has no fitted gate: run 'gate RUN' first")
    identity = kept["inputs"]["recordings"]
    # Inkling closes the prompt at its final user-message boundary. Its recordings use
    # the scoring default, which reads the exact same position as the request gate.
    inkling_end = "position" not in identity and is_inkling(run.production.artifact)
    if identity.get("position") != "last_user_end" and not inkling_end:
        raise SystemExit("dynamic LoRA needs a gate fitted at last_user_end")
    depth, hidden = capture_shape(run)
    block = _block(kept)
    folder = run.dir / RUN_GATE
    rows = np.fromfile(folder / GATE_FILE, dtype="<f4").reshape(len(block["layers"]), hidden)
    config = {"n_layers": depth, "artifact_id": identity["capture"]["artifact_id"],
              "position": "last_user_end", "gate": block,
              "gate_fit": json.loads((folder / CALIBRATION_FILE).read_text(encoding="utf-8"))}
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_bytes(SC.encode_gate(config, rows))
    replace_file(tmp, path)


def apply(run, sidecar: Path) -> None:
    """Writes the run's gate into the sidecar file `sidecar`: its config block and fit record (gate_fit, the
    calibration report), and its rows as the tensor "gate"."""
    kept = stored(run)
    if not kept or kept["status"].get("state") != "included":
        raise SystemExit("the run has no gate: run `gate RUN` first")
    sc = SC.load(sidecar)
    sc.config["gate"] = _block(kept)
    sc.config["gate_fit"] = json.loads((run.dir / RUN_GATE / CALIBRATION_FILE).read_text(encoding="utf-8"))
    sc.gate = np.fromfile(run.dir / RUN_GATE / GATE_FILE, dtype="<f4").reshape(len(kept["block"]["layers"]), -1)
    SC.save(sidecar, sc)


def remove(sidecar: Path) -> None:
    """Takes a gate out of the sidecar file `sidecar` (an export with --no-gate): its block, fit record and rows."""
    sc = SC.load(sidecar)
    if sc.config.pop("gate", None) is None:
        return
    sc.config.pop("gate_fit", None)
    sc.gate = None
    SC.save(sidecar, sc)


def has_gate(sidecar: Path, run) -> bool:
    """Whether the sidecar file `sidecar` carries the run's current gate (same block and rows)."""
    kept = stored(run)
    if not kept or kept["status"].get("state") != "included":
        return False
    sc = SC.load(sidecar)
    rows = np.fromfile(run.dir / RUN_GATE / GATE_FILE, dtype="<f4")
    return (sc.config.get("gate") == _block(kept) and sc.gate is not None
            and sc.gate.tobytes() == rows.tobytes())


def shown(status: dict) -> str:
    """A line for a person: what the export carries."""
    if status.get("state") == "included":
        tau = status["thresholds"]
        return (f"with the refusal gate ({span(status['layers'])}, thresholds {tau['off']:.4g} thinking off / "
                f"{tau['on']:.4g} on, from {status['n']} harmful prompts)")
    if status.get("state") == "off":
        return "without a refusal gate (--no-gate)"
    return f"without a refusal gate ({status.get('reason')})"
