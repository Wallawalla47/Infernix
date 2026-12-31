"""Statistics over llama.cpp-format arms (infernix-certify --llama-base, llama-rows, llama-compare).

An arm's rows (PREFIX.positions.csv: chunk, position, kld, p_diff, same_top, nll, nll_base, kld_top) hold
llama.cpp's per-position values against one base file. This tool reports, per arm, the statistics people
publish from llama-perplexity --kl-divergence: perplexity (and the ln ratio to the base's), mean KLD, KLD at
the 99.9th percentile and the top-1 agreement ("Same top p"), each with a 95 % percentile bootstrap interval
over chunks (the resampling unit: 10,000 resamples, seed fixed), and paired differences of arms scored on the
same positions. kld_top, the decode arms' form of the KL (the observed tokens plus one bucket), is reported
as mean_kld_top where an arm has it. It also reads llama-perplexity's final summary, so its printout can be
set beside ours line by line (the statistics port's check) or stand for an engine that only prints one.

  table ARM... [--json OUT]           one row per arm
  paired A B                          A - B per statistic, resampling both on the same chunks; mean KLD and
                                      KLD 99.9% only between arms whose KL has one definition (kld_definition)
  printout-diff OURS THEIRS           llama-perplexity summaries (text files) side by side, value by value; an inf
                                      or nan is INVALID, never the same
  head BASE N OUT                     a base file of BASE's first N chunks
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np

RESAMPLES = 10_000
SEED = 20261025
# The published statistics, in the order a report shows them.
METRICS = ("ppl", "ln_ppl_ratio", "mean_kld", "p999_kld", "same_top")
EXTRA = ("mean_kld_top",)
COLUMNS = ("chunk", "position", "kld", "p_diff", "same_top", "nll", "nll_base", "kld_top")


@dataclass
class Arm:
    prefix: Path
    meta: dict
    chunk: np.ndarray
    position: np.ndarray
    kld: np.ndarray
    p_diff: np.ndarray
    same_top: np.ndarray
    nll: np.ndarray
    nll_base: np.ndarray
    kld_top: np.ndarray  # NaN where the source has no observed form (a full-vocabulary engine tool)
    # Per chunk in chunk order, a digest of the chunk's outputs as produced (infernix-certify's chunk_digests; what
    # they digest is the metadata's digest_of), or None where the arm records none.
    digests: tuple[str, ...] | None = None

    @property
    def name(self) -> str:
        return self.prefix.name


def load(prefix: Path) -> Arm:
    prefix = Path(prefix)
    meta = json.loads(Path(str(prefix) + ".json").read_text(encoding="utf-8"))
    path = Path(str(prefix) + ".positions.csv")
    with path.open(encoding="utf-8") as f:
        header = f.readline().strip().split(",")
    if tuple(header) != COLUMNS:
        raise ValueError(f"{path}: columns {header}, expected {list(COLUMNS)}")
    data = np.loadtxt(path, delimiter=",", skiprows=1, ndmin=2)
    if data.size == 0:
        raise ValueError(f"{prefix}: no positions")
    # The rows infernix-certify declares (RX-131): a CSV cut on a row boundary can keep every chunk's id, so chunk
    # coverage alone does not show that it is whole.
    declared = meta.get("rows")
    if declared is not None and int(declared) != data.shape[0]:
        raise ValueError(f"{path}: {data.shape[0]} position rows, the metadata declares {declared}")
    # Coordinates and agreement as infernix-certify writes them (RX-181): finite nonnegative integers, one row per
    # (chunk, position), same_top 0 or 1. The casts below would otherwise collapse fractional coordinates into one
    # position and read NaN or 2 as an agreement.
    for column, label in ((0, "chunk"), (1, "position")):
        values = data[:, column]
        if not (np.all(np.isfinite(values)) and np.all(values >= 0) and np.all(values == np.floor(values))
                and np.all(values < 2.0 ** 31)):
            raise ValueError(f"{path}: a {label} that is not a nonnegative integer")
    if not np.all((data[:, 4] == 0) | (data[:, 4] == 1)):
        raise ValueError(f"{path}: a same_top value other than 0 or 1")
    chunk = data[:, 0].astype(np.int64)
    keys = chunk * (1 << 32) + data[:, 1].astype(np.int64)
    if np.unique(keys).size != keys.size:
        raise ValueError(f"{path}: a (chunk, position) pair appears in more than one row")
    digests = meta.get("chunk_digests")
    if digests is not None:
        chunks = np.unique(chunk)
        if len(digests) != chunks.size or not np.array_equal(chunks, np.arange(chunks.size)):
            raise ValueError(f"{prefix}: {len(digests)} chunk digests for chunks {chunks.min()}..{chunks.max()} "
                             f"({chunks.size} of them)")
        # a digest is a nonempty string (infernix-certify writes 16 hex digits): a JSON false or 0 is not a digest,
        # and its str() must not stand as proof that two arms produced the same outputs
        if not isinstance(digests, list) or not all(isinstance(d, str) and d for d in digests):
            raise ValueError(f"{prefix}: the chunk digests are not a list of nonempty strings")
        digests = tuple(digests)
    return Arm(prefix, meta, chunk, data[:, 1].astype(np.int64), data[:, 2], data[:, 3],
               data[:, 4].astype(bool), data[:, 5], data[:, 6], data[:, 7], digests)


def write_positions(prefix: Path, chunk, position, kld, p_diff, same_top, nll, nll_base, kld_top=None) -> None:
    """An arm's rows from another tool's per-position values (an adapter's), in the certify format."""
    n = len(kld)
    kld_top = np.full(n, np.nan) if kld_top is None else kld_top
    # The text format holds integers: a fractional coordinate or label would be rounded into another position's.
    for label, values in (("chunk", chunk), ("position", position)):
        values = np.asarray(values, dtype=np.float64)
        if not (np.all(np.isfinite(values)) and np.all(values >= 0) and np.all(values == np.floor(values))):
            raise ValueError(f"write_positions: a {label} that is not a nonnegative integer")
    flags = np.asarray(same_top, dtype=np.float64)
    if not np.all((flags == 0) | (flags == 1)):
        raise ValueError("write_positions: a same_top value other than 0 or 1")
    rows = np.column_stack([chunk, position, kld, p_diff, np.asarray(same_top, dtype=int), nll, nll_base, kld_top])
    np.savetxt(str(prefix) + ".positions.csv", rows, delimiter=",", header=",".join(COLUMNS), comments="",
               fmt=["%d", "%d", "%.9g", "%.9g", "%d", "%.9g", "%.9g", "%.9g"])


def point(arm: Arm) -> dict[str, float]:
    """The statistics as llama-perplexity prints them (its 99.9 % interpolates between order statistics)."""
    out = {"ppl": float(np.exp(arm.nll.mean())), "ln_ppl_ratio": float((arm.nll - arm.nll_base).mean()),
           "mean_kld": float(arm.kld.mean()), "p999_kld": _quantile(arm.kld, 0.999),
           "same_top": float(arm.same_top.mean())}
    if not np.isnan(arm.kld_top).any():
        out["mean_kld_top"] = float(arm.kld_top.mean())
    return out


def _weights(chunk: np.ndarray, resamples: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """Per resample, how often each chunk is drawn (rows), and each position's chunk index."""
    units, inverse = np.unique(chunk, return_inverse=True)
    rng = np.random.default_rng(seed)
    return rng.multinomial(len(units), np.full(len(units), 1.0 / len(units)), size=resamples).astype(np.float64), inverse


def _lerp(a: np.ndarray, b: np.ndarray, t: np.ndarray) -> np.ndarray:
    """NumPy's linear interpolation (numpy.lib._function_base_impl._lerp), so a draw's value is the point estimate's
    arithmetic on the same neighbours; on finite neighbours the same bits. On the extended reals (an infinite KL, from a
    masked token the reference gives mass: candidates RX-182) equal neighbours are their value, a neighbour of weight 0
    does not take part, and an infinite neighbour of positive weight is the result (NumPy's arithmetic gives NaN for
    inf - inf and inf * 0)."""
    a, b, t = np.broadcast_arrays(np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64),
                                  np.asarray(t, dtype=np.float64))
    with np.errstate(invalid="ignore"):
        diff = b - a
        out = np.where(t >= 0.5, b - diff * (1 - t), a + diff * t)
    out = np.where(t == 0, a, np.where(t == 1, b, out))
    out = np.where(np.isinf(b) & np.isfinite(a) & (t > 0), b, out)
    out = np.where(np.isinf(a) & np.isfinite(b) & (t < 1), a, out)
    return np.where(a == b, a, out)


def _quantile(values: np.ndarray, q: float) -> float:
    """np.quantile's linear method (rank q (N - 1) between its two neighbours) through _lerp, so a point estimate,
    its draws and their interval share one arithmetic; NaN when any value is NaN, as np.quantile."""
    values = np.asarray(values, dtype=np.float64)
    if np.isnan(values).any():
        return float("nan")
    ordered = np.sort(values)
    rank = (ordered.size - 1) * q
    low = np.floor(rank)
    return float(_lerp(ordered[int(low)], ordered[int(np.ceil(rank))], rank - low))


def _weighted_quantiles(values: np.ndarray, inverse: np.ndarray, weights: np.ndarray, q: float,
                        block: int = 256) -> np.ndarray:
    """Per resample, the q-quantile the point estimate takes (np.quantile's linear method), of the sample in which
    each position appears as often as its chunk is drawn: the zero-based rank q (N - 1) of the N values interpolated
    between its two neighbours (candidates RX-76: the draws took the first value reaching q of the weight, so eight
    identical chunks gave an interval [0.1, 0.1] around a point of 0.0009)."""
    order = np.argsort(values, kind="stable")
    ordered, owner = values[order], inverse[order]
    out = np.empty(len(weights))
    for start in range(0, len(weights), block):
        w = weights[start:start + block][:, owner]  # resamples x positions, in ascending value order
        cumulative = np.cumsum(w, axis=1)
        rank = (cumulative[:, -1] - 1) * q
        low = np.floor(rank)

        def at(k: np.ndarray) -> np.ndarray:  # the k-th (zero-based) value of the expanded sample
            return ordered[np.minimum((cumulative <= k[:, None]).sum(axis=1), len(ordered) - 1)]

        out[start:start + block] = _lerp(at(low), at(np.ceil(rank)), rank - low)
    return out


def resampled(arm: Arm, weights: np.ndarray, inverse: np.ndarray) -> dict[str, np.ndarray]:
    """Every statistic per resample."""
    n = weights.shape[1]
    counts = weights @ np.bincount(inverse, minlength=n).astype(np.float64)

    def mean(x):
        # Per chunk sums, weighted by each draw: a chunk a draw did not take contributes nothing, even when its sum is
        # not finite (0 * inf is NaN in the product: candidates RX-182); one it took contributes its whole sum.
        sums = np.bincount(inverse, weights=x, minlength=n)
        finite = np.isfinite(sums)
        total = weights @ np.where(finite, sums, 0.0)
        for unit in np.flatnonzero(~finite):
            drawn = weights[:, unit] > 0
            total[drawn] = total[drawn] + sums[unit]
        return total / counts

    out = {"ppl": np.exp(mean(arm.nll)), "ln_ppl_ratio": mean(arm.nll - arm.nll_base), "mean_kld": mean(arm.kld),
           "p999_kld": _weighted_quantiles(arm.kld, inverse, weights, 0.999),
           "same_top": mean(arm.same_top.astype(np.float64))}
    if not np.isnan(arm.kld_top).any():
        out["mean_kld_top"] = mean(arm.kld_top)
    return out


def _interval(estimate: float, draws: np.ndarray) -> dict[str, float]:
    return {"value": estimate, "low": _quantile(draws, 0.025), "high": _quantile(draws, 0.975)}


def table(arm: Arm, resamples: int = RESAMPLES, seed: int = SEED) -> dict[str, dict[str, float]]:
    weights, inverse = _weights(arm.chunk, resamples, seed)
    draws = resampled(arm, weights, inverse)
    return {m: _interval(v, draws[m]) for m, v in point(arm).items()}


def same_positions(a: Arm, b: Arm) -> bool:
    return np.array_equal(a.chunk, b.chunk) and np.array_equal(a.position, b.position)


def reference_identity(arm: Arm) -> tuple[str | None, str | None]:
    """The reference an arm was scored against: its base path and that file's identity (size and modification time,
    as infernix-certify records them), None where the arm records none (an arm written before RX-1405)."""
    return arm.meta.get("llama_base"), arm.meta.get("llama_base_identity")


def same_reference(a: Arm, b: Arm) -> bool | None:
    """Whether both arms name the same reference file: True or False when both record its identity, None (unverified)
    when either does not."""
    (path_a, id_a), (path_b, id_b) = reference_identity(a), reference_identity(b)
    if path_a is not None and path_b is not None and os.path.normcase(path_a) != os.path.normcase(path_b):
        return False
    if id_a is None or id_b is None:
        return None
    return id_a == id_b


def observed_kl(arm: Arm) -> bool:
    """Whether the arm's kld is the observed tokens plus one bucket (infernix-certify decode --observed-only), not the
    full KL. An arm that records no definition (an engine's own tool, an adapter) holds the full one."""
    return arm.meta.get("kld_definition") == "observed_bucket"


def paired(a: Arm, b: Arm, resamples: int = RESAMPLES, seed: int = SEED) -> dict[str, dict[str, float]]:
    """A - B on the same positions: both resampled with the same chunk draws. Between a full KL and an observed one
    there is no mean_kld or p999_kld: mean_kld_top, the observed form of both, is what compares them."""
    if not same_positions(a, b):
        raise ValueError(f"{a.name} and {b.name} hold different positions")
    if not np.array_equal(a.nll_base, b.nll_base, equal_nan=True):
        raise ValueError(f"{a.name} and {b.name} were scored against different references (their nll_base differ)")
    # Equal target NLLs do not make equal references (P = (.5, .4, .1) and Q = (.5, .1, .4) agree on the target and
    # differ by KL 0.416): the reference file itself must be the same (RX-1405).
    if same_reference(a, b) is False:
        raise ValueError(f"{a.name} and {b.name} were scored against different reference files")
    weights, inverse = _weights(a.chunk, resamples, seed)
    da, db = resampled(a, weights, inverse), resampled(b, weights, inverse)
    pa, pb = point(a), point(b)
    withheld = ("mean_kld", "p999_kld") if observed_kl(a) != observed_kl(b) else ()
    return {m: _interval(pa[m] - pb[m], da[m] - db[m]) for m in pa if m in pb and m not in withheld}


def restrict(arm: Arm, to: Arm) -> Arm:
    """ARM's rows at the positions TO holds (TO's (chunk, position) pairs must all be in ARM; both are chunk-major
    in ascending position, as every arm writes them), so an arm that scores a subset compares on its own positions."""
    # The loader allows coordinates below 2^31, so the key is lexicographic over (chunk, position) in 32-bit fields;
    # an imported arm may be unsorted, so the search runs over its sorted keys.
    keys = arm.chunk * (1 << 32) + arm.position
    wanted = to.chunk * (1 << 32) + to.position
    order = np.argsort(keys, kind="stable")
    found = np.searchsorted(keys[order], wanted)
    if np.any(found >= keys.size) or not np.array_equal(keys[order][np.minimum(found, keys.size - 1)], wanted):
        raise ValueError(f"{arm.name} does not hold every position of {to.name}")
    index = order[found]
    return Arm(arm.prefix, arm.meta, arm.chunk[index], arm.position[index], arm.kld[index], arm.p_diff[index],
               arm.same_top[index], arm.nll[index], arm.nll_base[index], arm.kld_top[index], None)


def same_statistics(a: Arm, b: Arm) -> bool:
    """Whether two arms scored every position to the same values. Equal statistics are not the same outputs: two rows
    that pick different winners the reference weighs alike give one row of values (candidates RX-77)."""
    return same_positions(a, b) and all(np.array_equal(x, y, equal_nan=True) for x, y in
                                        ((a.kld, b.kld), (a.nll, b.nll), (a.nll_base, b.nll_base),
                                         (a.same_top, b.same_top), (a.kld_top, b.kld_top)))


def same_outputs(a: Arm, b: Arm, prefix: bool = False) -> bool | None:
    """Whether two arms produced the same outputs, by their chunk digests: every chunk's (with prefix, A's chunks
    against B's first ones, as a run of fewer chunks is compared with a longer one). None where either arm records no
    digests or the two digest different outputs (a full row against an observed list)."""
    domain = a.meta.get("digest_of")
    if (not isinstance(domain, str) or not domain.strip() or domain != b.meta.get("digest_of")
            or not a.digests or not b.digests):
        return None
    if prefix:
        end = len(a.digests)
        rows = b.chunk < end
        return (end <= len(b.digests) and a.digests == b.digests[:end]
                and np.array_equal(a.chunk, b.chunk[rows]) and np.array_equal(a.position, b.position[rows]))
    if not same_positions(a, b):
        return False
    return a.digests == b.digests


# ------------------------------------------------------------------------- llama-perplexity's printout

# inf and nan as C's printf writes them ("-nan(ind)" is MSVC's): a number that is skipped looks absent.
_NUMBER = re.compile(r"[-+]?(?:\d+(?:\.\d+)?(?:[eE][+-]?\d+)?|\b(?:inf|nan)\b(?:\(ind\))?)")


def parse_printout(text: str) -> dict[str, tuple[float, float | None]]:
    """The final summary's lines ("Mean    KLD:   0.001234 ±   0.000012") as label -> (value, uncertainty),
    values as printed (percent lines in percent); everything before "====== Perplexity statistics" (the
    per-chunk table, the log) is skipped."""
    out: dict[str, tuple[float, float | None]] = {}
    started = False
    for line in text.splitlines():
        if line.startswith("====== Perplexity statistics"):
            started = True
            continue
        if not started or ":" not in line or line.startswith("======"):
            continue
        label, rest = line.split(":", 1)
        # the value is the number before the ± and the uncertainty the one after it
        value_text, _, error_text = rest.partition("±")
        values, errors = _NUMBER.findall(value_text), _NUMBER.findall(error_text)
        if not values:
            continue
        out[" ".join(label.split())] = (float(values[0].removesuffix("(ind)")),
                                        float(errors[0].removesuffix("(ind)")) if errors else None)
    return out


def _finite(entry: tuple[float, float | None] | None) -> bool:
    """A printed line's numbers are all finite (one that is absent is not a number at all)."""
    return entry is None or all(v is None or math.isfinite(v) for v in entry)


def printout_point(text: str) -> dict[str, dict[str, float]]:
    """An engine that only prints llama-perplexity's summary: its statistics with llama.cpp's own ± (one
    standard error, shown as value +- 1.96 se), the 99.9 % without an interval. A statistic printed with an inf or nan
    is NaN, with "invalid" holding what was printed."""
    parsed = parse_printout(text)
    if "Mean KLD" not in parsed:
        raise ValueError("no KL-divergence summary in the printout")

    def row(value: float, se: float | None) -> dict[str, float]:
        if not _finite((value, se)):
            printed = f"{value:g}" + ("" if se is None else f" ± {se:g}")
            return {"value": float("nan"), "low": float("nan"), "high": float("nan"), "invalid": printed}
        if se is None:
            return {"value": value, "low": float("nan"), "high": float("nan")}
        return {"value": value, "low": value - 1.96 * se, "high": value + 1.96 * se}

    ppl, ppl_se = parsed["Mean PPL(Q)"]
    ratio, ratio_se = parsed["Mean ln(PPL(Q)/PPL(base))"]
    kld, kld_se = parsed["Mean KLD"]
    top, top_se = parsed["Same top p"]
    return {"ppl": row(ppl, ppl_se), "ln_ppl_ratio": row(ratio, ratio_se), "mean_kld": row(kld, kld_se),
            "p999_kld": row(parsed["99.9% KLD"][0], None), "same_top": row(top / 100, None if top_se is None else top_se / 100)}


def printout_diff(ours: str, theirs: str) -> list[tuple[str, tuple | None, tuple | None, bool]]:
    a, b = parse_printout(ours), parse_printout(theirs)
    for side, parsed in (("ours", a), ("theirs", b)):
        if "Mean KLD" not in parsed:
            raise ValueError(f"no KL-divergence summary in the {side} printout: nothing to compare")
    rows = []
    for label in list(dict.fromkeys(list(b) + list(a))):
        # inf equals inf: two results that are both broken are not two that agree
        rows.append((label, a.get(label), b.get(label), a.get(label) == b.get(label) and _finite(a.get(label))))
    return rows


def head(base: Path, chunks: int, out: Path) -> None:
    """A base file of the first `chunks` chunks (llama-perplexity's KL mode scores every chunk its base holds). OUT
    must not be BASE under any name (candidates RX-183: opening it for writing truncated the input); it is written
    beside itself and replaces OUT only once every requested row has been copied."""
    base, out = Path(base), Path(out)
    if out.exists() and os.path.samefile(base, out):
        raise ValueError(f"{out} is the input {base}: write the head to another file")
    partial = out.with_name(f"{out.name}.partial-{os.getpid()}")
    try:
        _write_head(base, chunks, partial)
        os.replace(partial, out)
    finally:
        partial.unlink(missing_ok=True)


def _write_head(base: Path, chunks: int, out: Path) -> None:
    with base.open("rb") as f:
        magic = f.read(8)
        if magic != b"_logits_":
            raise ValueError(f"{base} is not a llama.cpp _logits_ file")
        context, vocab, total = np.frombuffer(f.read(12), dtype="<i4")
        if not 0 < chunks <= total:
            raise ValueError(f"{base} holds {total} chunks")
        tokens = f.read(4 * int(context) * int(total))
        row_bytes = 2 * (2 * ((int(vocab) + 1) // 2) + 4)
        rows = int(context) - 1 - int(context) // 2
        with out.open("wb") as g:
            g.write(magic + np.array([context, vocab, chunks], dtype="<i4").tobytes())
            g.write(tokens[: 4 * int(context) * chunks])
            remaining = rows * row_bytes * chunks
            while remaining:
                block = f.read(min(remaining, 1 << 26))
                if not block:
                    raise ValueError(f"{base} is truncated")
                g.write(block)
                remaining -= len(block)


def _format(row: dict[str, float]) -> str:
    return f"{row['value']:.6g} [{row['low']:.6g}, {row['high']:.6g}]"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    t = sub.add_parser("table")
    t.add_argument("arms", nargs="+", type=Path)
    t.add_argument("--json", type=Path)
    p = sub.add_parser("paired")
    p.add_argument("a", type=Path)
    p.add_argument("b", type=Path)
    d = sub.add_parser("printout-diff")
    d.add_argument("ours", type=Path)
    d.add_argument("theirs", type=Path)
    h = sub.add_parser("head")
    h.add_argument("base", type=Path)
    h.add_argument("chunks", type=int)
    h.add_argument("out", type=Path)
    args = parser.parse_args(argv)
    if args.command == "head":
        head(args.base, args.chunks, args.out)
        return 0
    if args.command == "table":
        if args.json:
            # the report is not one of the arms' own files (the saved metadata and rows it was computed from)
            inputs = {os.path.normcase(os.path.abspath(str(p) + suffix)) for p in args.arms
                      for suffix in (".json", ".positions.csv")}
            if os.path.normcase(os.path.abspath(args.json)) in inputs:
                raise SystemExit(f"--json {args.json} is an arm's own metadata or rows: choose another file")
        names = [Path(p).name for p in args.arms]
        results = {}
        for prefix in args.arms:
            arm = load(prefix)
            # arms of the same basename from different folders keep their whole prefix as the id
            key = arm.name if names.count(arm.name) == 1 else str(prefix)
            results[key] = {"positions": int(len(arm.kld)), "chunks": int(np.unique(arm.chunk).size),
                            "route": arm.meta.get("route"), "arm": arm.meta.get("arm"), **table(arm)}
            row = results[key]
            print(f"{key} ({row['positions']} positions, {row['chunks']} chunks)")
            for m in METRICS + EXTRA:
                if m in row:
                    print(f"  {m:13s} {_format(row[m])}")
        if args.json:
            partial = args.json.with_name(f"{args.json.name}.partial-{os.getpid()}")
            try:
                partial.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
                os.replace(partial, args.json)
            finally:
                partial.unlink(missing_ok=True)
        return 0
    if args.command == "paired":
        a, b = load(args.a), load(args.b)
        print(f"{a.name} - {b.name}")
        if same_reference(a, b) is None:
            print("  reference: unverified (an arm records no reference identity; it predates RX-1405)")
        if observed_kl(a) != observed_kl(b):
            print("  mean_kld, p999_kld: withheld (one arm's KL is over the observed tokens plus one bucket, the "
                  "other's is not); mean_kld_top compares them where both have it")
        elif observed_kl(a):
            print("  mean_kld, p999_kld: the KL over the observed tokens plus one bucket, in both arms")
        if "kld_definition" not in a.meta or "kld_definition" not in b.meta:
            print("  KL definition: unverified: an arm records no kld_definition (taken as the full KL)")
        for m, row in paired(a, b).items():
            print(f"  {m:13s} {_format(row)}")
        return 0
    try:
        rows = printout_diff(args.ours.read_text(encoding="utf-8"), args.theirs.read_text(encoding="utf-8"))
    except ValueError as error:
        print(error, file=sys.stderr)
        return 2
    for label, ours, theirs, same in rows:
        verdict = "same" if same else "DIFF" if _finite(ours) and _finite(theirs) else "INVALID"
        print(f"{verdict}  {label:32s} ours {ours}  llama.cpp {theirs}")
    return 0 if all(same for *_, same in rows) else 1


if __name__ == "__main__":
    sys.exit(main())
