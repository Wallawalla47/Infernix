"""IQS-2 decisions: the Infernix Quality Standard (docs/maintainer/model-quality.md, section 6).

Every shipped path is compared with its reference R(A, K): the artifact's declared design computed exactly
(the lossless route; the design reference where the artifact declares activation quantization or the KV
format is coded). infernix-certify writes one row per teacher-forced position (KL over the reference's top
256 tokens plus one bucket for the rest, top-1 flip, NLL change); this tool turns an arm's rows into
estimates, one-sided upper confidence bounds and verdicts.

Certification of an arm against R(A, K):
  C0              no non-finite value
  C1 mean KL      <= max(1.36e-3 nats, kappa N)   llama.cpp's Q8_0 (LLaMA-3-8B: 1.355e-3)
  C2 flip rate    <= max(2.33 %, kappa N)         the same Q8_0 run (top-1 agreement 97.674 %)
  C3 p99.9 KL     <= max(0.05 nats, kappa N)
  C4 clipped KL   <= kappa N                      the mean of min(KL, 0.1 nats): the typical position's error,
                                                  which the few near-tie positions that decide the mean cannot swing
N is the same statistic between R(A, K) and its noise twin (the exact route with stochastic rounding,
infernix-certify prefill --lossless --noise-seed): an ideal BF16 implementation's own deviation, a property of
the model; kappa = 2. Disclosed, not gated: perplexity (dNLL), the mean change in the written token's negative
log-likelihood (its exponential is the perplexity ratio), and every value per domain. Every arm is the shipped
default route; the reproducible route is no baseline (its bit-exactness and request invariance are tested bitwise).

Scored positions: a position counts when the model writes the token it predicts. A text window scores every
position; a chat window only its assistant turns (infernix-certify mask writes the artifact's list, the
`scored` field of a plan item). The system prompt, tool schemas, user turns and tool responses are text the
model is never trained to predict: its predictions there are arbitrary, extremely sharp and numerically
fragile, and (measured, first calibration run) held 99 % of every arm's KL while having no bearing on any
token the model emits. The estimate over every position is still reported beside the scored one.

Statistics: the unit is the window (a document); bounds are percentile bootstraps resampling windows
(paired: both runs saw the same positions), one-sided at 97.5 %. A set with fewer windows than min_units (the
32K long set: 4) resamples blocks of 4,096 positions of its windows instead. A criterion passes when its
bound is within budget. A sample with no flip at all bounds C2 at 0 whatever its size, so it proves C2 only with
enough units that a clean sample is unlikely when the rate is at the budget (157 at 2.33 % and 97.5 %): fewer leave C2
unproven, which does not pass (RX-1411). Budgets, kappa and the confidence are parameters (--set NAME=VALUE), so stored runs
are decided again under other thresholds without measuring.

Subcommands:
  decide ARM [--twin TWIN]          one arm (infernix-certify prefill/decode output prefix)
  disclose ARM --kv K               a KV format's (or a declared design's) design error against its class ceiling
  certificate PLAN --out DIR        every decision a run plan lists, plus its invariance and functional
                                    results: certificate.json and certificate.html

Exit status: 0 everything passes, 1 a criterion fails, 2 a measurement is unusable.
"""

from __future__ import annotations

import argparse
import html
import json
import math
import sys
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Sequence

import numpy as np


@dataclass(frozen=True)
class Policy:
    mean_kl: float = 1.36e-3
    flip_rate: float = 0.0233
    p999_kl: float = 0.05
    clip_kl: float = 0.1            # the clipped KL caps each position here (nats)
    kappa: float = 2.0
    confidence: float = 0.975
    resamples: int = 10000
    seed: int = 20261022
    min_units: int = 8
    block: int = 4096  # positions per resampling unit when a set has fewer windows than min_units


POLICY = Policy()
METRICS = ("mean_kl", "flip_rate", "p999_kl", "clipped_kl", "mean_dnll")  # every reported statistic
CERTIFIED = ("mean_kl", "flip_rate", "p999_kl", "clipped_kl")              # the gated ones
LABELS = {"mean_kl": "C1 mean KL", "flip_rate": "C2 flip rate", "p999_kl": "C3 p99.9 KL",
          "clipped_kl": "C4 clipped KL", "mean_dnll": "perplexity (dNLL)"}

# A KV format's design error ceiling (mean KL, flip rate): its class, from llama.cpp's LLaMA-3-8B weight
# quantizations (8-bit: Q8_0; mixed: Q6_K; 4-bit and VQ: between Q5_K_M and Q4_K_M).
KV_CLASSES = {
    "int8": ("8-bit", 1.36e-3, 0.0233),
    "fp8": ("8-bit", 1.36e-3, 0.0233),
    "fp8-blocked": ("8-bit", 1.36e-3, 0.0233),
    "k8v4": ("mixed", 5.45e-3, 0.0397),
    "nvfp4": ("4-bit and VQ", 1.5e-2, 0.04),
    "k4v2": ("4-bit and VQ", 1.5e-2, 0.04),
}


class Unusable(RuntimeError):
    """The measurement cannot support a decision."""


def policy_with(overrides: list[str] | None) -> Policy:
    if not overrides:
        return POLICY
    changes = {}
    names = {f for f in Policy.__dataclass_fields__}
    for item in overrides:
        name, _, value = item.partition("=")
        if name not in names or not value:
            raise Unusable(f"--set {item}: expected NAME=VALUE with NAME one of {sorted(names)}")
        current = getattr(POLICY, name)
        if isinstance(current, (int, float)):
            try:
                number = float(value)
            except ValueError:
                raise Unusable(f"--set {item}: {value!r} is not a number") from None
            if not math.isfinite(number):
                raise Unusable(f"--set {item}: the value must be finite")
            if isinstance(current, int):
                if number != int(number):
                    raise Unusable(f"--set {item}: {name} counts whole units, got {value}")
                number = int(number)
            changes[name] = number
        else:
            changes[name] = value
    policy = replace(POLICY, **changes)
    if not 0.0 < policy.confidence < 1.0:
        raise Unusable(f"--set confidence={policy.confidence}: a one-sided confidence lies strictly between 0 and 1")
    for name in ("resamples", "min_units", "block"):
        if getattr(policy, name) < 1:
            raise Unusable(f"--set {name}={getattr(policy, name)}: needs at least 1")
    for name in ("mean_kl", "flip_rate", "p999_kl", "kappa"):
        if getattr(policy, name) < 0:
            raise Unusable(f"--set {name}={getattr(policy, name)}: a budget or factor cannot be negative")
    if policy.clip_kl <= 0:
        raise Unusable(f"--set clip_kl={policy.clip_kl}: the clip must be positive")
    return policy


@dataclass
class Arm:
    prefix: Path
    meta: dict
    window: np.ndarray
    kl: np.ndarray
    top_mass: np.ndarray
    flip: np.ndarray
    dnll: np.ndarray
    position: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=np.int64))
    unit: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=np.int64))  # the bootstrap's resampling unit
    domains: dict[int, str] = field(default_factory=dict)
    unscored: dict[str, float] | None = None  # the estimate over the positions the model does not write
    unscored_positions: int = 0
    nano_reference: dict | None = None  # complete identity across every reference used by this arm

    @property
    def name(self) -> str:
        return self.prefix.name


def load_scored(path: Path) -> dict[int, np.ndarray]:
    """Per window index, a boolean array over positions (target token indices): true where the model writes the
    token (infernix-certify mask)."""
    if not path.is_file():
        raise Unusable(f"missing scored-position list {path}")
    out = {}
    for entry in json.loads(path.read_text(encoding="utf-8"))["windows"]:
        flags = np.zeros(int(entry["positions"]) + 1, dtype=bool)
        for first, last in entry["runs"]:
            flags[first:last + 1] = True
        out[int(entry["index"])] = flags
    return out


def resampling_units(window: np.ndarray, position: np.ndarray, policy: Policy) -> np.ndarray:
    """Windows are the resampling units; a set with too few of them resamples blocks of its windows."""
    if np.unique(window).size >= policy.min_units:
        return window
    return window * ((int(position.max()) - 1) // policy.block + 2) + (position - 1) // policy.block


ROW_HEADER = "window,segment,position,kl,top_mass,flip,dnll"


def check_rows(rows_path: Path, meta: dict, data: np.ndarray) -> None:
    """A part's rows are the run its metadata describes, complete (candidates RX-75: a missing final row, or a copy of
    the row before it in its place, turned a synthetic failure into a pass). The metadata is written only after the
    rows (infernix-certify), so its row count is the run's; every row's (window, segment, position) is an integer
    key, no key repeats, and each window's segment holds consecutive positions (a prefill window from position 1)."""
    declared = meta.get("rows")
    if not isinstance(declared, int) or declared != data.shape[0]:
        raise Unusable(f"{rows_path} holds {data.shape[0]} rows, its metadata declares {declared}")
    keys = data[:, :3]
    if not np.all(np.isfinite(keys)) or not np.array_equal(keys, np.round(keys)):
        raise Unusable(f"{rows_path}: a window, segment or position is not an integer")
    if (not len(keys) or np.any(keys[:, 0] < 0) or np.any(keys[:, 1] < -1)
            or np.any(keys[:, 2] < 1) or np.any(keys > 2**31 - 1)):
        raise Unusable(f"{rows_path}: window, segment or position is outside the scorer domain")
    # a flip is a 0/1 label and the reference's top mass a probability; a nonfinite KL or NLL row is C0's to count
    flip, top_mass = data[:, 5], data[:, 4]
    if not np.all((flip == 0) | (flip == 1)):
        raise Unusable(f"{rows_path}: a flip is not 0 or 1")
    measured = np.isfinite(data[:, 3]) & np.isfinite(data[:, 6])
    mass = top_mass[measured]
    if not np.all(np.isfinite(mass) & (mass >= 0.0) & (mass <= 1.0 + 1e-3)):
        raise Unusable(f"{rows_path}: a reference top mass is not a probability")
    keys = keys.astype(np.int64)
    order = np.lexsort((keys[:, 2], keys[:, 1], keys[:, 0]))
    ordered = keys[order]
    same_group = np.all(ordered[1:, :2] == ordered[:-1, :2], axis=1)
    step = ordered[1:, 2] - ordered[:-1, 2]
    repeated = same_group & (step == 0)
    if repeated.any():
        w, s, p = ordered[1:][repeated][0]
        raise Unusable(f"{rows_path}: window {w} segment {s} position {p} appears twice")
    gap = same_group & (step != 1)
    if gap.any():
        w, s, p = ordered[1:][gap][0]
        raise Unusable(f"{rows_path}: window {w} segment {s} lacks the positions before {p}")
    starts = ordered[np.concatenate(([True], ~same_group))]
    prefill_late = starts[(starts[:, 1] < 0) & (starts[:, 2] != 1)]
    if prefill_late.size:
        raise Unusable(f"{rows_path}: prefill window {prefill_late[0][0]} starts at position {prefill_late[0][2]}, not 1")
    tokens = meta.get("decode_tokens")
    if isinstance(tokens, int):
        counts = np.diff(np.concatenate((np.nonzero(np.concatenate(([True], ~same_group)))[0], [len(ordered)])))
        short = (starts[:, 1] >= 0) & (counts != tokens)
        if short.any():
            at = np.nonzero(short)[0][0]
            raise Unusable(f"{rows_path}: window {starts[at][0]} segment {starts[at][1]} holds {counts[at]} positions, "
                           f"not the run's {tokens}")


def load_part(prefix: Path) -> tuple[dict, np.ndarray]:
    meta_path = Path(str(prefix) + ".json")
    rows_path = Path(str(prefix) + ".positions.csv")
    if not meta_path.is_file() or not rows_path.is_file():
        raise Unusable(f"missing arm {prefix} (.json and .positions.csv)")
    try:
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as error:
        raise Unusable(f"{meta_path} is not whole: {error}") from error
    with rows_path.open(encoding="utf-8") as rows:
        header = rows.readline().strip()
    if header != ROW_HEADER:
        raise Unusable(f"{rows_path}: header {header!r}, expected {ROW_HEADER!r}")
    try:
        data = np.loadtxt(rows_path, delimiter=",", skiprows=1, ndmin=2)
    except ValueError as error:
        raise Unusable(f"{rows_path}: {error}") from error
    if data.size == 0:
        raise Unusable(f"{rows_path} holds no positions")
    if data.shape[1] != len(ROW_HEADER.split(",")):
        raise Unusable(f"{rows_path}: {data.shape[1]} columns, expected {len(ROW_HEADER.split(','))}")
    check_rows(rows_path, meta, data)
    return meta, data


def _corpus_field(name: str):
    return lambda meta: (meta.get("corpus") or {}).get(name)


# What the parts of one arm must share (DR-338); a field a part's metadata lacks is None in both.
PART_IDENTITY = {"artifact": lambda m: m.get("artifact"), "arm": lambda m: m.get("arm"),
                 "corpus": _corpus_field("id"), "corpus set": _corpus_field("set"),
                 "window tokens": _corpus_field("window_tokens"), "logits dtype": lambda m: m.get("logits_dtype"),
                 "noise": lambda m: (m.get("noise_seed"), m.get("noise_units"), m.get("noise_scale")),
                 # What the Engine actually ran (RX-1409): the fast paths in effect, the prefill chunking and
                 # signature, the speculation it resolved to and the decode configuration. Parts that ran another
                 # path are other arms, whatever route and KV format they are named for.
                 "execution": lambda m: json.dumps(
                     {"fast_paths": (m.get("load") or {}).get("fast_paths"),
                      "mistral5": (m.get("load") or {}).get("mistral5"),
                      "fast_path_configuration": (m.get("load") or {}).get("fast_path_configuration"),
                      "prefill_signature": (m.get("load") or {}).get("prefill_signature"),
                      "request_invariant": (m.get("load") or {}).get("request_invariant"),
                      "prefill_chunk": m.get("prefill_chunk"), "expert_a4_activations": m.get("expert_a4_activations"),
                      "effective_spec": m.get("effective_spec"), "spec": m.get("spec"),
                      "effective_draft_head": m.get("effective_draft_head"), "draft_head_screen": m.get("draft_head_screen"),
                      "draft_tokens": m.get("draft_tokens"), "ngram_draft_tokens": m.get("ngram_draft_tokens"),
                      "draft_tree": m.get("draft_tree"), "concurrency": m.get("concurrency"),
                      "prefix_reuse": m.get("prefix_reuse"), "kv_tokens": m.get("kv_tokens")}, sort_keys=True)}


def check_mask(scored: Path, ids: dict[int, str], meta: dict) -> None:
    """The mask is the artifact's list for one corpus set: refuse one written for another corpus, set or window
    (DR-339). The content hash is not compared: a layer added later changes it for the same windows."""
    mask = json.loads(scored.read_text(encoding="utf-8"))
    corpus, wanted = mask.get("corpus") or {}, meta.get("corpus") or {}
    for key in ("id", "set", "window_tokens"):
        if key in corpus and key in wanted and corpus[key] != wanted[key]:
            raise Unusable(f"{scored} was written for corpus {key} {corpus[key]!r}, the arm ran {wanted[key]!r}")
    for entry in mask["windows"]:
        index = int(entry["index"])
        if index in ids and "id" in entry and entry["id"] != ids[index]:
            raise Unusable(f"{scored}: window {index} is {entry['id']!r}, the arm's reference has {ids[index]!r}")


def load_arm(prefix: Path | Sequence[Path], scored: Path | None = None, policy: Policy = POLICY) -> Arm:
    """One arm, from one prefix or from parts (prefixes holding disjoint windows of the same run: a corpus layer
    scored later). The parts must agree on route and KV format."""
    parts = [Path(prefix)] if isinstance(prefix, (str, Path)) else [Path(p) for p in prefix]
    loaded = [load_part(p) for p in parts]
    meta = dict(loaded[0][0])
    for p, (m, _) in zip(parts[1:], loaded[1:]):
        if (m.get("route"), m.get("kv_dtype")) != (meta.get("route"), meta.get("kv_dtype")):
            raise Unusable(f"{p}: route {m.get('route')}/{m.get('kv_dtype')} differs from {parts[0]}")
        # One run's parts: the same artifact, arm, corpus set and numeric regime. The corpus content hash and the
        # build may differ: a corpus layer scored later extends the manifest, so its hash is not the first part's.
        for label, identity in PART_IDENTITY.items():
            if identity(m) != identity(meta):
                raise Unusable(f"{p}: {label} {identity(m)!r} differs from {parts[0]}'s {identity(meta)!r}")
    meta["nonfinite"] = sum(int(m.get("nonfinite", 0)) for m, _ in loaded)
    seen: set[int] = set()
    for p, (_, d) in zip(parts, loaded):
        windows = set(np.unique(d[:, 0]).astype(int).tolist())
        if seen & windows:
            raise Unusable(f"{p} repeats window(s) {sorted(seen & windows)} of an earlier part")
        seen |= windows
    data = np.concatenate([d for _, d in loaded])
    domains: dict[int, str] = {}
    ids: dict[int, str] = {}
    # The windows' identities as the arm recorded them (RX-1333); a reference file still at its path must agree
    # (one rebuilt since holds other windows). An arm written before the record reads them from its reference, and
    # one whose reference has gone says so (window_source "missing") rather than losing its domain checks unseen.
    source = "arm"
    nano_reference = None
    nano = bool((meta.get("load") or {}).get("mistral5"))
    check_reference = len(parts) > 1 and nano
    complete_reference = nano
    for p, (m, _) in zip(parts, loaded):
        recorded = {int(e["index"]): e for e in m.get("window_identity", [])}
        captured = m.get("reference_identity")
        if not captured:
            complete_reference = False
        references = m.get("reference", [])
        if not references:
            complete_reference = False
        if check_reference and not references:
            raise Unusable(f"{p}: no Mistral 5 reference for a multi-part arm")
        found = False
        for reference in [references] if isinstance(references, str) else references:
            ref_meta = Path(str(reference) + ".json")
            if not ref_meta.is_file():
                complete_reference = False
                if check_reference:
                    raise Unusable(f"{p}: missing Mistral 5 reference metadata {ref_meta}")
                continue
            found = True
            baseline = json.loads(ref_meta.read_text(encoding="utf-8"))
            if nano:
                # Each invocation has validated its own reference
                # parts. Different invocations might still have used
                # different operands from the same .infernix file.
                identity = baseline.get("identity") or {}
                if (check_reference and not identity.get("mistral5") or
                        captured and identity != captured or
                        nano_reference is not None and identity != nano_reference):
                    raise Unusable(f"{p}: incompatible Mistral 5 reference identity in {ref_meta}")
                nano_reference = identity
            for entry in baseline.get("windows", []):
                index = int(entry["index"])
                if index in recorded and (recorded[index].get("id"), recorded[index].get("domain")) != (
                        entry.get("id", recorded[index].get("id")), entry["domain"]):
                    raise Unusable(f"{p}: window {index} of its reference {reference} is now {entry.get('id')!r} "
                                   f"({entry['domain']}), the arm scored {recorded[index].get('id')!r}")
                if not recorded:
                    domains[index] = entry["domain"]
                    if "id" in entry:
                        ids[index] = entry["id"]
        for index, entry in recorded.items():
            domains[index] = entry["domain"]
            if "id" in entry:
                ids[index] = entry["id"]
        if not recorded:
            source = "reference" if found and source != "missing" else "missing"
    meta["window_source"] = source
    prefix = parts[0]
    window, position = data[:, 0].astype(np.int64), data[:, 2].astype(np.int64)
    arm = Arm(prefix=prefix, meta=meta, window=window, kl=data[:, 3], top_mass=data[:, 4], flip=data[:, 5],
              dnll=data[:, 6], position=position, domains=domains,
              nano_reference=nano_reference if complete_reference else None)
    if scored is not None:
        flags = load_scored(scored)
        check_mask(scored, ids, meta)
        keep = np.zeros(len(window), dtype=bool)
        for w in np.unique(window):
            if int(w) not in flags:
                raise Unusable(f"{scored} lists no window {int(w)}")
            at = window == w
            table = flags[int(w)]
            if position[at].max() >= len(table):
                # A position past the window's scored list is a run of other windows, not unscored text.
                raise Unusable(f"{prefix}: window {int(w)} has position {int(position[at].max())}, past the "
                               f"{len(table) - 1} positions {scored} lists for it")
            keep[np.nonzero(at)[0]] = table[position[at]]
        if not keep.any():
            raise Unusable(f"{prefix}: no scored position")
        arm.unscored = point(arm.kl[~keep], arm.flip[~keep], arm.dnll[~keep]) if (~keep).any() else None
        arm.unscored_positions = int((~keep).sum())
        arm = replace(arm, window=window[keep], kl=arm.kl[keep], top_mass=arm.top_mass[keep], flip=arm.flip[keep],
                      dnll=arm.dnll[keep], position=position[keep])
    return replace(arm, unit=resampling_units(arm.window, arm.position, policy))


def point(kl: np.ndarray, flip: np.ndarray, dnll: np.ndarray, clip: float = POLICY.clip_kl) -> dict[str, float]:
    return {"mean_kl": float(np.mean(kl)), "flip_rate": float(np.mean(flip)),
            "p999_kl": float(np.quantile(kl, 0.999, method="higher")),
            "clipped_kl": float(np.mean(np.minimum(kl, clip))), "mean_dnll": float(np.mean(dnll))}


def resample(unit: np.ndarray, name: str, policy: Policy) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The bootstrap's draws: per resample, how often each unit (window) is drawn; and per position its unit."""
    units, inverse = np.unique(unit, return_inverse=True)
    n = len(units)
    if n < policy.min_units:
        raise Unusable(f"{name}: {n} resampling units; bounds need at least {policy.min_units}")
    rng = np.random.default_rng(policy.seed)
    weights = rng.multinomial(n, np.full(n, 1.0 / n), size=policy.resamples).astype(np.float64)
    return inverse, weights, weights @ np.bincount(inverse, minlength=n).astype(np.float64)


def mean_bounds(values: dict[str, np.ndarray], inverse: np.ndarray, weights: np.ndarray, total: np.ndarray,
                policy: Policy) -> dict[str, float]:
    """One-sided upper bounds of position means: each resample weighs a unit's positions together."""
    n = weights.shape[1]
    return {m: float(np.quantile((weights @ np.bincount(inverse, weights=v, minlength=n)) / total, policy.confidence))
            for m, v in values.items()}


def zero_flip_units(budget: float, confidence: float) -> int:
    """The resampling units with no flip that bound the flip rate under `budget` at `confidence` when flips may come
    in whole units: a unit that flips with probability p leaves all W clean with probability (1 - p)^W, so a clean
    sample of W units shows p <= budget only when (1 - budget)^W <= 1 - confidence (157 at 2.33 % and 97.5 %)."""
    if not 0.0 < budget < 1.0:
        return 0
    return math.ceil(math.log(1.0 - confidence) / math.log(1.0 - budget))


def zero_flip_shortfall(arm: Arm, budget: float, policy: Policy) -> str | None:
    """Why a clean sample does not prove the flip budget (RX-1411): with no flip at all, every bootstrap draw is zero
    and the percentile bound is 0 whatever the sample's size, though eight clean windows occur 43 % of the time when
    each window flips wholesale with probability 0.10. Such a sample proves C2 only with zero_flip_units of them."""
    if np.any(arm.flip):
        return None
    units = int(np.unique(arm.unit).size)
    needed = zero_flip_units(budget, policy.confidence)
    if units >= needed:
        return None
    return (f"unproven: no flip in {units} resampling units; a clean sample bounds the flip rate under "
            f"{budget:.4g} at {policy.confidence:.3g} only with {needed}")


def bootstrap_bounds(arm: Arm, policy: Policy) -> dict[str, float]:
    """One-sided upper bounds: percentile bootstrap over windows (each resample draws windows with
    replacement; a window's positions keep their weight together)."""
    inverse, weights, total = resample(arm.unit, arm.name, policy)
    bounds = mean_bounds({"mean_kl": arm.kl, "flip_rate": arm.flip, "clipped_kl": np.minimum(arm.kl, policy.clip_kl),
                          "mean_dnll": arm.dnll}, inverse, weights, total, policy)
    bounds["p999_kl"] = float(np.quantile(weighted_upper_quantile(arm.kl, inverse, weights, total, 0.999),
                                          policy.confidence))
    return {m: bounds[m] for m in METRICS}


def weighted_upper_quantile(values: np.ndarray, window: np.ndarray, weights: np.ndarray, total: np.ndarray,
                            q: float, chunk: int = 1000) -> np.ndarray:
    """Per resample (a row of window weights), the q-quantile the point estimate takes (np.quantile's "higher"
    method) of the sample in which each position appears as often as its window is drawn: the value at the
    zero-based ascending rank ceil(q (N - 1)) of the N values, which counted from the top is the entry
    N - 1 - ceil(q (N - 1)), held by the deepest descending position j whose top-j weight is at most that entry
    (candidates RX-76: the draws took the first value reaching q of the weight, so eight identical windows of 1,000
    positions bounded a p99.9 of 0.1 at 0). The top 1 % of values is enough unless a resample weights them nearly
    out; those resamples take the whole column."""
    order = np.argsort(-values, kind="stable")
    descending, owner = values[order], window[order]
    n_windows = weights.shape[1]
    m = min(len(values), max(64, math.ceil(0.01 * len(values))))
    head = np.zeros((m + 1, n_windows))
    head[np.arange(1, m + 1), owner[:m]] = 1.0
    head = np.cumsum(head, axis=0)  # head[j, w]: positions of window w among the top j
    out = np.empty(len(weights))
    limit = (total - 1) - np.ceil((total - 1) * q)
    for start in range(0, len(weights), chunk):
        block = slice(start, start + chunk)
        tails = weights[block] @ head.T
        rank = (tails <= limit[block, None]).sum(axis=1) - 1
        out[block] = descending[np.minimum(rank, len(descending) - 1)]
        for b in np.nonzero(rank >= m)[0]:
            row = start + b
            full = np.concatenate(([0.0], np.cumsum(weights[row][owner])))
            deepest = np.searchsorted(full, limit[row], side="right") - 1
            out[row] = descending[min(deepest, len(descending) - 1)]
    return out


def budgets(policy: Policy, floor: dict[str, float] | None) -> dict[str, float]:
    """C1-C3: max(fixed, kappa N); C4 has no fixed budget, so without a floor it is not decided."""
    fixed = {m: getattr(policy, m) for m in ("mean_kl", "flip_rate", "p999_kl")}
    if floor is None:
        return fixed
    out = {m: max(fixed[m], policy.kappa * max(floor[m], 0.0)) for m in fixed}
    out["clipped_kl"] = policy.kappa * max(floor["clipped_kl"], 0.0)
    if not all(math.isfinite(v) for v in out.values()):
        raise Unusable(f"a budget that is not finite: {out}")
    return out


def nonfinite_positions(arm: Arm) -> int:
    """C0's count: the positions an arm scored with a nonfinite KL or NLL difference, or the count its run declares,
    whichever is larger."""
    counted = int(np.sum(~(np.isfinite(arm.kl) & np.isfinite(arm.dnll))))
    return max(int(arm.meta.get("nonfinite", 0)), counted)


def decide(arm: Arm, policy: Policy = POLICY, floor: dict[str, float] | None = None) -> dict:
    """Every criterion of one arm: estimate, bound, budget, verdict."""
    criteria = []
    nonfinite = nonfinite_positions(arm)
    criteria.append({"name": "C0 finite", "estimate": nonfinite, "bound": nonfinite, "budget": 0, "passed": nonfinite == 0})
    finite = np.isfinite(arm.kl) & np.isfinite(arm.dnll)
    budget = budgets(policy, floor)
    if not finite.any():
        # Nothing finite to estimate (candidates RX-185): the failed C0 is the whole decision.
        return {"arm": str(arm.prefix), "route": arm.meta.get("route"), "kv_dtype": arm.meta.get("kv_dtype"),
                "fast_paths": arm.meta.get("load", {}).get("fast_paths", []), "positions": 0, "windows": 0,
                "reference_top_mass": None, "noise_floor": floor, "estimate": {}, "bound": {}, "budget": budget,
                "perplexity": None, "domains": {}, "criteria": criteria, "passed": False,
                "unscored": {"positions": arm.unscored_positions, "estimate": arm.unscored}}
    arm_f = replace(arm, window=arm.window[finite], kl=arm.kl[finite], top_mass=arm.top_mass[finite],
                    flip=arm.flip[finite], dnll=arm.dnll[finite], position=arm.position[finite],
                    unit=arm.unit[finite])
    estimate = point(arm_f.kl, arm_f.flip, arm_f.dnll, policy.clip_kl)
    bound = bootstrap_bounds(arm_f, policy)
    for m in CERTIFIED:
        if m in budget:
            criteria.append({"name": LABELS[m], "estimate": estimate[m], "bound": bound[m], "budget": budget[m],
                             "passed": bound[m] <= budget[m]})
            if m == "flip_rate":
                unproven = zero_flip_shortfall(arm_f, budget[m], policy)
                if unproven:
                    criteria[-1].update(passed=False, unproven=unproven)
    # Disclosed: perplexity and the per-domain values.
    perplexity = {"mean_dnll": estimate["mean_dnll"], "bound": bound["mean_dnll"],
                  "ratio": math.exp(estimate["mean_dnll"]), "ratio_bound": math.exp(bound["mean_dnll"])}
    by_domain = {}
    if arm_f.domains:
        domain_of = np.array([arm_f.domains.get(int(w), "?") for w in arm_f.window])
        for domain in sorted(set(domain_of)):
            mask = domain_of == domain
            by_domain[domain] = point(arm_f.kl[mask], arm_f.flip[mask], arm_f.dnll[mask], policy.clip_kl)
    return {"arm": str(arm.prefix), "route": arm.meta.get("route"), "kv_dtype": arm.meta.get("kv_dtype"),
            "fast_paths": arm.meta.get("load", {}).get("fast_paths", []), "positions": int(arm_f.kl.size),
            "windows": int(np.unique(arm_f.window).size), "reference_top_mass": float(np.mean(arm_f.top_mass)),
            "noise_floor": floor, "estimate": estimate, "bound": bound, "budget": budget, "perplexity": perplexity,
            "domains": by_domain, "criteria": criteria, "passed": all(c["passed"] for c in criteria),
            "unscored": {"positions": arm.unscored_positions, "estimate": arm.unscored},
            "window_source": arm.meta.get("window_source", "arm")}


def disclose(arm: Arm, kv: str | None, policy: Policy = POLICY) -> dict:
    """A design error against the lossless route: a KV format's exact codec against its class ceiling, or (kv None)
    an artifact's declared activation quantization, which has no ceiling and is reported only."""
    nonfinite = nonfinite_positions(arm)
    if nonfinite:
        # the same C0 as a decision: a design error measured over nonfinite positions certifies nothing
        return {"arm": str(arm.prefix), "kv_dtype": kv, "class": "not measured: nonfinite positions",
                "estimate": {}, "bound": {"mean_kl": math.nan, "flip_rate": math.nan},
                "criteria": [{"name": "C0 finite", "estimate": nonfinite, "bound": nonfinite, "budget": 0,
                              "passed": False}],
                "passed": False, "unscored": {"positions": arm.unscored_positions, "estimate": arm.unscored}}
    # The class is the arm's own KV format, as it recorded it (RX-1348): an INT8 arm read as NVFP4 would be held to
    # the 4-bit ceiling, and one disclosed without a format would be reported with no ceiling at all.
    recorded = arm.meta.get("kv_dtype")
    if recorded is None:
        raise Unusable(f"{arm.prefix}: the arm records no kv_dtype, so its design class cannot be checked")
    if kv is not None and recorded != kv:
        raise Unusable(f"{arm.prefix}: the arm ran KV {recorded}; the plan discloses it as {kv}")
    if kv is None and recorded in KV_CLASSES:
        raise Unusable(f"{arm.prefix}: the arm ran KV {recorded}, whose class has a ceiling: disclose it as kv "
                       f"{recorded}")
    estimate = point(arm.kl, arm.flip, arm.dnll)
    bound = bootstrap_bounds(arm, policy)
    if kv is None:
        return {"arm": str(arm.prefix), "kv_dtype": None, "class": "declared activation quantization (reported)",
                "estimate": estimate, "bound": bound, "criteria": [], "passed": True,
                "unscored": {"positions": arm.unscored_positions, "estimate": arm.unscored}}
    if kv not in KV_CLASSES:
        raise Unusable(f"no KV class for {kv}")
    name, kl_ceiling, flip_ceiling = KV_CLASSES[kv]
    criteria = [{"name": "class mean KL", "estimate": estimate["mean_kl"], "bound": bound["mean_kl"],
                 "budget": kl_ceiling, "passed": bound["mean_kl"] <= kl_ceiling},
                {"name": "class flip rate", "estimate": estimate["flip_rate"], "bound": bound["flip_rate"],
                 "budget": flip_ceiling, "passed": bound["flip_rate"] <= flip_ceiling}]
    return {"arm": str(arm.prefix), "kv_dtype": kv, "class": name, "estimate": estimate, "bound": bound,
            "criteria": criteria, "passed": all(c["passed"] for c in criteria),
            "unscored": {"positions": arm.unscored_positions, "estimate": arm.unscored}}


def check_nano_twin(twin: Arm, candidate: Arm | None) -> None:
    """The twin perturbs the reference. The evaluated route may use other weights and KV."""
    load = twin.meta.get("load") or {}
    actual = load.get("mistral5")
    target = candidate and (candidate.meta.get("load") or {}).get("mistral5")
    if not actual and not target:
        return
    ref = twin.nano_reference
    if not ref or not ref.get("artifact") or ref.get("noise_seed") != 0 or (
            candidate is not None and (not target or candidate.nano_reference != ref or
                                       not candidate.meta.get("artifact"))):
        raise Unusable(f"{twin.prefix}: missing or incompatible Mistral 5 reference for the noise twin")
    if (not actual or actual != ref.get("mistral5") or
            ref.get("route") != ("design" if "reference_experts" in actual else "lossless") or
            not load.get("prefill_signature") or load["prefill_signature"] != ref.get("prefill_signature") or
            any(not twin.meta.get(k) or twin.meta[k] != ref.get(k) for k in ("kv_dtype", "logits_dtype"))):
        raise Unusable(f"{twin.prefix}: Mistral 5 noise twin did not run its reference configuration")
    # A per-unit or thinned run diagnoses sensitivity. Only the full twin sets budgets.
    if (twin.meta.get("arm") != "prefill" or not twin.meta.get("artifact") or
            not twin.meta.get("noise_seed") or twin.meta.get("noise_units") != 0x1ff or
            twin.meta.get("noise_scale") != 1):
        raise Unusable(f"{twin.prefix}: expected a full-strength Mistral 5 prefill noise twin")


def floor_of(twin: Path | Sequence[Path] | None, scored: Path | None = None,
             policy: Policy = POLICY, *, candidate: Arm | None = None) -> dict[str, float] | None:
    """The noise floor a twin sets. The decided arm's artifact must be the twin's own: another
    model's twin sets another floor (RX-1335). The set and the KV format may differ by design (a long-set arm takes
    the main-set BF16 twin)."""
    if twin is None:
        return None
    arm = load_arm(twin, scored)
    if arm.meta.get("route") != "noise_twin":
        raise Unusable(f"{twin} is not a noise-twin run")
    measured = arm.meta.get("artifact")
    artifact = candidate.meta.get("artifact") if candidate is not None else None
    check_nano_twin(arm, candidate)
    if artifact is not None and measured is not None and measured != artifact:
        raise Unusable(f"{twin}: the noise twin was measured on {measured}, not on the arm's artifact {artifact}")
    # The twin's measurement must be valid as an arm's (C0): an infinite KL in it would raise every budget it sets
    # without bound and clip C4's to a permissive floor (candidates RX-184).
    nonfinite = nonfinite_positions(arm)
    if nonfinite:
        raise Unusable(f"{twin}: the noise twin has {nonfinite} nonfinite positions, so it sets no floor")
    floor = point(arm.kl, arm.flip, arm.dnll, policy.clip_kl)
    if not all(math.isfinite(v) for v in floor.values()):
        raise Unusable(f"{twin}: the noise twin's floor is not finite: {floor}")
    return floor


def print_decision(decision: dict) -> None:
    print(f"{decision['arm']}  route={decision.get('route')}  kv={decision.get('kv_dtype')}  "
          f"positions={decision.get('positions', '-')}  windows={decision.get('windows', '-')}")
    print(f"  {'criterion':<34}{'estimate':>12}{'bound':>12}{'budget':>12}  result")
    for c in decision["criteria"]:
        print(f"  {c['name']:<34}{c['estimate']:>12.4g}{c['bound']:>12.4g}{c['budget']:>12.4g}  "
              f"{'PASS' if c['passed'] else 'FAIL'}")
    print(f"  => {'PASS' if decision['passed'] else 'FAIL'}")


def render_html(certificate: dict) -> str:
    rows = []
    for d in certificate["decisions"]:
        worst = max((c for c in d["criteria"] if c["budget"]), key=lambda c: c["bound"] / c["budget"], default=None)
        rows.append(
            f"<tr><td>{html.escape(d.get('label', d['arm']))}</td><td>{html.escape(str(d.get('route')))}</td>"
            f"<td>{html.escape(str(d.get('kv_dtype')))}</td>"
            + "".join(f"<td class=n>{d['bound'][m]:.3g} / {d['budget'][m]:.3g}</td>"
                      if m in d["budget"] and m in d["bound"] else "<td class=n>-</td>" for m in CERTIFIED)
            + (f"<td class=n>{d['perplexity']['ratio']:.5f} (&le; {d['perplexity']['ratio_bound']:.5f})</td>"
               if d["perplexity"] else "<td class=n>-</td>")
            + f"<td>{html.escape(worst['name']) if worst else ''}</td>"
            f"<td class={'p' if d['passed'] else 'f'}>{'PASS' if d['passed'] else 'FAIL'}</td></tr>")
    disclosures = "".join(
        f"<tr><td>{html.escape(d.get('label', d['arm']))}</td><td>{html.escape(d['class'])}</td>"
        f"<td class=n>{d['bound']['mean_kl']:.3g}</td><td class=n>{d['bound']['flip_rate']:.3%}</td>"
        f"<td class={'p' if d['passed'] else 'f'}>{'PASS' if d['passed'] else 'FAIL'}</td></tr>"
        for d in certificate.get("disclosures", []))
    checks = "".join(
        f"<tr><td>{html.escape(c['name'])}</td><td>{html.escape(c.get('detail', ''))}</td>"
        f"<td class={'p' if c['passed'] else 'f'}>{'PASS' if c['passed'] else 'FAIL'}</td></tr>"
        for c in certificate.get("checks", []))
    head = "".join(f"<th>{LABELS[m]} bound / budget</th>" for m in CERTIFIED) + "<th>Perplexity ratio</th>"
    verdict = "PASS" if certificate["passed"] else "FAIL"
    return f"""<!doctype html><meta charset=utf-8><title>IQS-2 certificate</title>
<style>body{{font:14px system-ui;margin:24px;max-width:1200px}}table{{border-collapse:collapse;margin:12px 0}}
td,th{{border:1px solid #ccc;padding:4px 8px;text-align:left}}.n{{text-align:right;font-family:monospace}}
.p{{color:#1e6b3a;font-weight:600}}.f{{color:#a3271f;font-weight:600}}</style>
<h1>IQS-2 certificate: {verdict}</h1>
<pre>{html.escape(json.dumps(certificate.get('provenance', {}), indent=2))}</pre>
<h2>Path fidelity</h2><table><tr><th>Path</th><th>Route</th><th>KV</th>{head}<th>Nearest budget</th><th>Verdict</th></tr>
{''.join(rows)}</table>
<h2>Design error disclosures</h2><table><tr><th>Format or design</th><th>Class</th><th>Mean KL bound</th><th>Flip bound</th><th>Verdict</th></tr>{disclosures}</table>
<h2>Exactness, invariance and end-to-end checks</h2><table><tr><th>Check</th><th>Detail</th><th>Verdict</th></tr>{checks}</table>
"""


def parts(base: Path, value: str | list[str]) -> list[Path]:
    """A plan entry's arm or twin: one prefix, or a list of parts (relative to the plan)."""
    return [base / v for v in ([value] if isinstance(value, str) else value)]


def run_certificate(plan_path: Path, out: Path, policy: Policy, unusable: Sequence[dict] = ()) -> int:
    """A run plan: {"provenance": {...}, "decisions": [{"label", "arm", "twin" (optional)}],
    "disclosures": [{"label", "arm", "kv" (absent: a declared activation quantization)}],
    "checks": [{"name", "result": path to a JSON with "passed" and optionally "detail", "require" (optional: fields
    the result must hold, as G1's {"complete": true}), "capture" (optional: the prefix of the capture the result must
    record having compared)}]}; paths relative to the plan. An arm or twin is one prefix or
    a list of parts holding disjoint windows. `unusable` ({"label", "error"}) are results the caller found not to be
    this plan's: the certificate lists them and cannot pass."""
    plan = json.loads(plan_path.read_text(encoding="utf-8"))
    base = plan_path.parent
    certificate = {"provenance": plan.get("provenance", {}), "policy": policy.__dict__, "decisions": [],
                   "disclosures": [], "checks": [], "unusable": list(unusable)}
    for item in plan.get("decisions", []):
        try:
            scored = base / item["scored"] if item.get("scored") else None
            # the noise twin always ran on the main set, whatever set the arm ran on
            twin_scored = base / item["twin_scored"] if item.get("twin_scored") else scored
            arm = load_arm(parts(base, item["arm"]), scored, policy)
            floor = (floor_of(parts(base, item["twin"]), twin_scored, policy, candidate=arm)
                     if item.get("twin") else None)
            decision = decide(arm, policy, floor)
            decision["label"] = item.get("label", item["arm"])
            certificate["decisions"].append(decision)
        except Unusable as error:
            certificate["unusable"].append({"label": item.get("label", item["arm"]), "error": str(error)})
    for item in plan.get("disclosures", []):
        try:
            scored = base / item["scored"] if item.get("scored") else None
            disclosure = disclose(load_arm(parts(base, item["arm"]), scored, policy), item.get("kv"), policy)
            disclosure["label"] = item.get("label", item["arm"])
            certificate["disclosures"].append(disclosure)
        except Unusable as error:
            certificate["unusable"].append({"label": item.get("label", item["arm"]), "error": str(error)})
    for item in plan.get("checks", []):
        path = base / item["result"]
        if not path.is_file():
            certificate["checks"].append({"name": item["name"], "detail": f"missing {path}", "passed": False})
            continue
        result = json.loads(path.read_text(encoding="utf-8"))
        # literal values only: the string "false" or the number 1 is not a Boolean true (1 == True in Python)
        unmet = [f"{key}={json.dumps(value)}" for key, value in item.get("require", {}).items()
                 if type(result.get(key)) is not type(value) or result.get(key) != value]
        if "specdist_samples" in item:
            from tools.quality.iqs_e2e import sufficient_exposure
            if not sufficient_exposure(result, item["specdist_samples"]):
                unmet.append("valid per-prompt speculative exposure")
        detail = str(result.get("detail", "")) + (f"; does not record {', '.join(unmet)}" if unmet else "")
        # A conformance result speaks for the capture it compared, not for one made since by another build.
        foreign = False
        if item.get("capture"):
            from tools.quality.shadow.files import capture_digest

            digest = capture_digest(base / item["capture"])
            foreign = digest is None or result.get("capture_sha256") != digest
            if foreign:
                detail += (f"; not a comparison of the capture {base / item['capture']} as it is now: run the shadow on "
                           "it again")
        certificate["checks"].append({"name": item["name"], "detail": detail,
                                      "passed": result.get("passed") is True and not unmet and not foreign})
    if not (plan.get("decisions") or plan.get("disclosures") or plan.get("checks")):
        certificate["unusable"].append({"label": str(plan_path), "error": "the plan lists no decision, disclosure or "
                                                                          "check: nothing was certified"})
    certificate["passed"] = (not certificate["unusable"] and all(d["passed"] for d in certificate["decisions"])
                             and all(d["passed"] for d in certificate["disclosures"])
                             and all(c["passed"] for c in certificate["checks"]))
    out.mkdir(parents=True, exist_ok=True)
    (out / "certificate.json").write_text(json.dumps(certificate, indent=2) + "\n", encoding="utf-8")
    (out / "certificate.html").write_text(render_html(certificate), encoding="utf-8")
    for decision in certificate["decisions"]:
        print_decision(decision)
    for item in certificate["unusable"]:
        print(f"UNUSABLE {item['label']}: {item['error']}")
    print(f"certificate: {'PASS' if certificate['passed'] else 'FAIL'} ({out / 'certificate.html'})")
    if certificate["unusable"]:
        return 2
    return 0 if certificate["passed"] else 1


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    one = commands.add_parser("decide", help="decide one arm")
    one.add_argument("arm", type=Path)
    one.add_argument("--twin", type=Path, help="the artifact's noise-twin arm (its noise floor)")
    disc = commands.add_parser("disclose", help="a KV format's design error against its class")
    disc.add_argument("arm", type=Path)
    disc.add_argument("--kv", help="the KV format (absent: a declared activation quantization, reported only)")
    cert = commands.add_parser("certificate", help="every decision of a run plan")
    cert.add_argument("plan", type=Path)
    cert.add_argument("--out", type=Path, required=True)
    for sub in (one, disc):
        sub.add_argument("--scored", type=Path, help="the artifact's scored-position list (infernix-certify mask)")
    for sub in (one, disc, cert):
        sub.add_argument("--set", action="append", metavar="NAME=VALUE", help="a Policy value (budgets, kappa, ...)")
        sub.add_argument("--json", type=Path)
    args = parser.parse_args(argv)
    try:
        policy = policy_with(args.set)
        if args.command == "certificate":
            return run_certificate(args.plan, args.out, policy)
        if args.command == "decide":
            arm = load_arm(args.arm, args.scored, policy)
            result = decide(arm, policy, floor_of(args.twin, args.scored, policy, candidate=arm))
            print_decision(result)
        else:
            result = disclose(load_arm(args.arm, args.scored, policy), args.kv, policy)
            print_decision(result)
        if args.json:
            args.json.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
        return 0 if result["passed"] else 1
    except Unusable as error:
        print(f"UNUSABLE: {error}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
