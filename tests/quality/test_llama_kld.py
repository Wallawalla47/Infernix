"""llama.cpp-format KLD statistics (tools/quality/llama_kld.py): the published statistics, bootstrap intervals over
chunks, the weighted quantile, paired differences, and llama-perplexity's printout."""

from __future__ import annotations

import json
import os

import numpy as np
import pytest

from tools.quality import llama_kld

PRINTOUT = """llama_perplexity: some log line
chunk             PPL               ln(PPL(Q)/PPL(base))          KL Divergence              Δp RMS            Same top p
   1       6.1234 ±    0.3000       0.00123 ±    0.00045       0.00100 ±    0.00010    0.900 ±  0.100 %    99.000 ±  0.500 %

====== Perplexity statistics ======
Mean PPL(Q)                   :   6.123400 ±   0.300000
Mean PPL(base)                :   6.115900 ±   0.299000
Cor(ln(PPL(Q)), ln(PPL(base))):  99.95%
Mean ln(PPL(Q)/PPL(base))     :   0.001230 ±   0.000450

====== KL divergence statistics ======
Mean    KLD:   0.001000 ±   0.000100
Maximum KLD:   1.250000
99.9%   KLD:   0.300000
Median  KLD:   0.000210
 0.1%   KLD:  -0.000001

====== Token probability statistics ======
Mean    Δp: -0.012 ± 0.004 %
99.0%   Δp:  1.234%
RMS Δp    :  0.900 ± 0.100 %
Same top p: 99.000 ± 0.500 %
"""


def _arm(tmp_path, name, kld, same_top, chunks, dnll=0.0, kld_top=None):
    prefix = tmp_path / name
    n = len(kld)
    chunk = np.repeat(np.arange(chunks), n // chunks)
    llama_kld.write_positions(prefix, chunk, np.arange(n), kld, np.zeros(n), same_top, np.full(n, 2.0 + dnll),
                              np.full(n, 2.0), kld if kld_top is None else kld_top)
    (tmp_path / f"{name}.json").write_text(json.dumps({"arm": "llama_prefill", "route": "default"}), encoding="utf-8")
    return llama_kld.load(prefix)


def _positions_arm(tmp_path, name, chunks, positions, kld):
    """An arm at the given positions of every chunk (each chunk's rows in ascending position)."""
    prefix = tmp_path / name
    chunk = np.repeat(np.arange(chunks), len(positions))
    position = np.tile(np.asarray(positions), chunks)
    n = chunk.size
    llama_kld.write_positions(prefix, chunk, position, kld, np.zeros(n), np.ones(n, dtype=bool), np.full(n, 2.0),
                              np.full(n, 2.0))
    (tmp_path / f"{name}.json").write_text("{}", encoding="utf-8")
    return llama_kld.load(prefix)


def test_restrict_takes_another_arms_positions(tmp_path):
    full = _positions_arm(tmp_path, "full", 4, range(256, 266), np.arange(40, dtype=float))
    sub = _positions_arm(tmp_path, "sub", 4, range(256, 266, 3), np.zeros(16))  # an adapter's --stride 3
    r = llama_kld.restrict(full, sub)
    assert llama_kld.same_positions(r, sub)
    # chunk c's position 256 + k is row 10 c + k of the full arm
    assert np.array_equal(r.kld, np.array([10.0 * c + k for c in range(4) for k in range(0, 10, 3)]))
    other = _positions_arm(tmp_path, "other", 4, range(300, 302), np.zeros(8))
    with pytest.raises(ValueError):
        llama_kld.restrict(full, other)


def test_point_statistics_follow_their_definitions(tmp_path):
    rng = np.random.default_rng(1)
    kld = rng.exponential(1e-3, 2000)
    same = rng.random(2000) > 0.02
    arm = _arm(tmp_path, "a", kld, same, 20, dnll=1e-3, kld_top=kld * 0.9)
    p = llama_kld.point(arm)
    assert p["mean_kld"] == pytest.approx(kld.mean())
    assert p["p999_kld"] == pytest.approx(np.quantile(kld, 0.999))
    assert p["same_top"] == pytest.approx(same.mean())
    assert p["ln_ppl_ratio"] == pytest.approx(1e-3)
    assert p["ppl"] == pytest.approx(np.exp(2.001))
    assert p["mean_kld_top"] == pytest.approx(0.9 * kld.mean())


def test_an_arm_without_the_observed_form_reports_none(tmp_path):
    kld = np.full(400, 1e-3)
    arm = _arm(tmp_path, "full", kld, np.ones(400, bool), 4, kld_top=np.full(400, np.nan))
    assert "mean_kld_top" not in llama_kld.point(arm)
    assert "mean_kld_top" not in llama_kld.table(arm, resamples=50)


def test_a_csv_short_of_its_declared_rows_is_refused(tmp_path):
    # RX-131: two chunks with their digests, four declared rows and three on disk; the cut keeps both chunk ids.
    prefix = tmp_path / "cut"
    llama_kld.write_positions(prefix, np.array([0, 0, 1, 1]), np.arange(4), np.full(4, 1e-3), np.zeros(4),
                              np.ones(4, dtype=bool), np.full(4, 2.0), np.full(4, 2.0))
    (tmp_path / "cut.json").write_text(json.dumps({"rows": 4, "chunk_digests": ["a", "b"]}), encoding="utf-8")
    assert llama_kld.load(prefix).kld.size == 4
    path = tmp_path / "cut.positions.csv"
    path.write_text("".join(path.read_text(encoding="utf-8").splitlines(keepends=True)[:-1]), encoding="utf-8")
    with pytest.raises(ValueError, match="declares 4"):
        llama_kld.load(prefix)


def test_columns_are_checked(tmp_path):
    prefix = tmp_path / "old"
    (tmp_path / "old.positions.csv").write_text("chunk,position,kld,p_diff,same_top,nll,nll_base\n0,1,0,0,1,1,1\n")
    (tmp_path / "old.json").write_text("{}")
    with pytest.raises(ValueError):
        llama_kld.load(prefix)


def test_weighted_quantile_matches_the_resampled_sample():
    # Every draw equals np.quantile (linear, the point estimate's method) of its explicitly expanded sample, bit for
    # bit: ties, chunks drawn zero times, chunks of different lengths, the median and p99.9 (candidates RX-76).
    rng = np.random.default_rng(2)
    lengths = [10, 3, 17, 10, 1, 25]
    inverse = np.concatenate([np.full(n, u) for u, n in enumerate(lengths)])
    values = np.round(rng.random(inverse.size), 1)  # many ties
    weights = rng.multinomial(6, np.full(6, 1 / 6), size=200).astype(float)
    weights[:10, 2] = 0.0
    for q in (0.5, 0.999):
        got = llama_kld._weighted_quantiles(values, inverse, weights, q, block=64)
        for row, w in zip(got, weights):
            sample = np.concatenate([np.repeat(values[inverse == u], int(c)) for u, c in enumerate(w)])
            assert row == np.quantile(sample, q)


def test_identical_chunks_bound_their_own_p999():
    # Candidates RX-76: eight identical chunks, one KL of 0.1 in each, every draw the same multiset. The interval is
    # the point (0.0009, 0.0001 and 0 for 999, 1,000 and 1,001 rows a chunk), where the draws took 0.1, 0 and 0.
    for rows, expected in ((999, 0.0009), (1000, 0.0001), (1001, 0.0)):
        one = np.zeros(rows)
        one[0] = 0.1
        kld = np.tile(one, 8)
        inverse = np.repeat(np.arange(8), rows)
        estimate = float(np.quantile(kld, 0.999))
        assert estimate == pytest.approx(expected, abs=1e-12)
        weights = np.random.default_rng(rows).multinomial(8, np.full(8, 1 / 8), size=128).astype(float)
        draws = llama_kld._weighted_quantiles(kld, inverse, weights, 0.999)
        assert np.all(draws == estimate)


def test_intervals_cover_and_paired_differences_cancel(tmp_path):
    rng = np.random.default_rng(3)
    kld = rng.exponential(1e-3, 4000)
    same = rng.random(4000) > 0.02
    a = _arm(tmp_path, "a", kld, same, 40)
    t = llama_kld.table(a, resamples=2000)
    for m in llama_kld.METRICS:
        assert t[m]["low"] <= t[m]["value"] <= t[m]["high"]
    b = _arm(tmp_path, "b", kld * 1.5, same, 40)
    d = llama_kld.paired(b, a, resamples=2000)
    assert d["mean_kld"]["low"] > 0 and d["same_top"]["value"] == 0
    same_arm = llama_kld.paired(a, a, resamples=500)
    assert all(v["low"] == v["high"] == 0 for v in same_arm.values())
    assert llama_kld.same_statistics(a, _arm(tmp_path, "a2", kld, same, 40)) and not llama_kld.same_statistics(a, b)
    with pytest.raises(ValueError):
        llama_kld.paired(a, _arm(tmp_path, "c", kld[:2000], same[:2000], 20))


def _digested(tmp_path, name, digests, digest_of="each scored row's FP32 logits", chunks=4):
    """An arm of the same statistics as every other this makes, with the given chunk digests."""
    prefix = tmp_path / name
    n = 8 * chunks
    llama_kld.write_positions(prefix, np.repeat(np.arange(chunks), 8), np.arange(n), np.full(n, 1e-3), np.zeros(n),
                              np.ones(n, dtype=bool), np.full(n, 2.0), np.full(n, 2.0), np.full(n, 1e-3))
    meta = {"arm": "llama_prefill", "route": "default", "digest_of": digest_of}
    if digests is not None:
        meta["chunk_digests"] = digests
    (tmp_path / f"{name}.json").write_text(json.dumps(meta), encoding="utf-8")
    return llama_kld.load(prefix)


def test_outputs_are_compared_by_their_digests_not_their_statistics(tmp_path):
    # Candidates RX-77: swapped winners give one row of statistics; only the outputs' digests tell them apart.
    base = _digested(tmp_path, "base", ["a", "b", "c", "d"])
    replay = _digested(tmp_path, "replay", ["a", "b", "c", "d"])
    swapped = _digested(tmp_path, "swapped", ["a", "b", "x", "d"])  # one chunk's winners swapped (or one bit changed)
    assert llama_kld.same_statistics(base, swapped)
    assert llama_kld.same_outputs(base, replay) is True
    assert llama_kld.same_outputs(base, swapped) is False
    # A run of fewer chunks against a longer one: its chunks against the first ones.
    first = _digested(tmp_path, "first", ["a", "b"], chunks=2)
    assert llama_kld.same_outputs(first, base, prefix=True) is True
    assert llama_kld.same_outputs(_digested(tmp_path, "first-x", ["a", "x"], chunks=2), base, prefix=True) is False
    assert llama_kld.same_outputs(base, first, prefix=True) is False  # the longer one is not a prefix of the shorter
    # A missing final chunk is not the same outputs.
    assert llama_kld.same_outputs(_digested(tmp_path, "short", ["a", "b", "c"], chunks=3), base) is False
    # No digests, or digests of other outputs (a full row against an observed list): not compared.
    assert llama_kld.same_outputs(_digested(tmp_path, "none", None), base) is None
    observed = _digested(tmp_path, "observed", ["a", "b", "c", "d"], digest_of="each step's observed ids")
    assert llama_kld.same_outputs(observed, base) is None
    replay.position[0] += 1000
    assert llama_kld.same_outputs(base, replay) is False
    assert llama_kld.same_outputs(first, replay, prefix=True) is False
    base.meta.pop("digest_of")
    assert llama_kld.same_outputs(base, base) is None
    # Digests must cover the arm's chunks.
    with pytest.raises(ValueError, match="chunk digests"):
        _digested(tmp_path, "bad", ["a", "b", "c"])


def test_printout_is_read_line_by_line():
    parsed = llama_kld.parse_printout(PRINTOUT)
    assert parsed["Mean KLD"] == (0.001, 0.0001)
    assert parsed["Median KLD"] == (0.00021, None)
    assert parsed["99.9% KLD"] == (0.3, None)
    assert parsed["0.1% KLD"] == (-0.000001, None)
    assert parsed["Cor(ln(PPL(Q)), ln(PPL(base)))"] == (99.95, None)
    assert parsed["Mean ln(PPL(Q)/PPL(base))"] == (0.00123, 0.00045)
    assert parsed["Same top p"] == (99.0, 0.5)
    assert parsed["RMS Δp"] == (0.9, 0.1)
    assert "chunk" not in " ".join(parsed)  # the per-chunk table is not the summary
    rows = llama_kld.printout_diff(PRINTOUT, PRINTOUT.replace("0.000210", "0.000211"))
    assert [label for label, *_, same in rows if not same] == ["Median KLD"]


def test_head_keeps_the_first_chunks(tmp_path):
    context, vocab, chunks = 8, 5, 3
    words = 2 * ((vocab + 1) // 2) + 4
    rows = context - 1 - context // 2
    tokens = np.arange(context * chunks, dtype="<i4")
    body = np.arange(chunks * rows * words, dtype="<u2")
    base = tmp_path / "base.kld"
    base.write_bytes(b"_logits_" + np.array([context, vocab, chunks], "<i4").tobytes() + tokens.tobytes() + body.tobytes())
    out = tmp_path / "head.kld"
    llama_kld.head(base, 2, out)
    data = out.read_bytes()
    assert data[:8] == b"_logits_" and np.frombuffer(data[8:20], "<i4").tolist() == [context, vocab, 2]
    assert np.array_equal(np.frombuffer(data[20:20 + 4 * 2 * context], "<i4"), tokens[: 2 * context])
    assert np.array_equal(np.frombuffer(data[20 + 4 * 2 * context:], "<u2"), body[: 2 * rows * words])
    with pytest.raises(ValueError):
        llama_kld.head(base, 4, tmp_path / "too-many.kld")


def test_a_printout_stands_for_an_engine_without_positions():
    p = llama_kld.printout_point(PRINTOUT)
    assert p["mean_kld"]["value"] == 0.001 and p["mean_kld"]["high"] == pytest.approx(0.001 + 1.96e-4)
    assert p["same_top"]["value"] == pytest.approx(0.99) and np.isnan(p["p999_kld"]["low"])
    assert p["ln_ppl_ratio"]["value"] == pytest.approx(0.00123)


def _hand_csv(tmp_path, name, rows, meta):
    prefix = tmp_path / name
    lines = [",".join(llama_kld.COLUMNS)] + [",".join(str(v) for v in row) for row in rows]
    (tmp_path / f"{name}.positions.csv").write_text("\n".join(lines) + "\n", encoding="utf-8")
    (tmp_path / f"{name}.json").write_text(json.dumps(meta), encoding="utf-8")
    return prefix


@pytest.mark.parametrize("rows, match", [
    # RX-181: a row count and a digest count that match, with coordinates or agreement the casts would mend.
    ([(0, 0.2, 0.01, 0, 1, 2, 2, 0.01), (0, 0.7, 0.01, 0, 1, 2, 2, 0.01)], "position"),
    ([(0, 0, 0.01, 0, 1, 2, 2, 0.01), (0, 0, 0.02, 0, 1, 2, 2, 0.02)], "more than one row"),
    ([(0, 0, 0.01, 0, "nan", 2, 2, 0.01), (0, 1, 0.01, 0, 1, 2, 2, 0.01)], "same_top"),
    ([(0, 0, 0.01, 0, 2, 2, 2, 0.01), (0, 1, 0.01, 0, 1, 2, 2, 0.01)], "same_top"),
    ([(-1, 0, 0.01, 0, 1, 2, 2, 0.01), (-1, 1, 0.01, 0, 1, 2, 2, 0.01)], "chunk"),
    ([(0, "nan", 0.01, 0, 1, 2, 2, 0.01), (0, 1, 0.01, 0, 1, 2, 2, 0.01)], "position"),
])
def test_malformed_coordinates_and_agreement_are_refused(tmp_path, rows, match):
    prefix = _hand_csv(tmp_path, "bad", rows, {"rows": 2, "chunk_digests": ["a"]})
    with pytest.raises(ValueError, match=match):
        llama_kld.load(prefix)
    good = [(0, 0, 0.01, 0, 1, 2, 2, 0.01), (0, 1, 0.01, 0, 0, 2, 2, 0.01)]
    assert llama_kld.point(llama_kld.load(_hand_csv(tmp_path, "good", good, {"rows": 2, "chunk_digests": ["a"]})))[
        "same_top"] == 0.5


def test_quantile_is_numpys_on_finite_values():
    # The one quantile the points, draws and intervals share gives np.quantile's bits on finite values.
    rng = np.random.default_rng(7)
    for n in (1, 2, 7, 1000):
        values = rng.standard_normal(n) * 10.0 ** rng.integers(-6, 6, n)
        for q in (0.0, 0.025, 0.5, 0.975, 0.999, 1.0):
            assert llama_kld._quantile(values, q) == np.quantile(values, q)


def test_an_infinite_kl_reaches_only_the_draws_that_take_it(tmp_path):
    # RX-182: a masked token the reference gives mass has an infinite KL; a draw without its chunk stays finite, one
    # with it is infinite, and no statistic becomes NaN.
    arm = _arm(tmp_path, "masked", np.array([0.1, 0.3, 0.2, np.inf]), np.ones(4, dtype=bool), chunks=2)
    weights = np.array([[2.0, 0.0], [0.0, 2.0], [1.0, 1.0]])
    draws = llama_kld.resampled(arm, weights, arm.chunk)
    assert draws["mean_kld"][0] == pytest.approx(0.2) and np.isinf(draws["mean_kld"][1:]).all()
    assert np.isfinite(draws["p999_kld"][0]) and np.isinf(draws["p999_kld"][1:]).all()
    assert np.isfinite(draws["ppl"]).all() and np.isfinite(draws["same_top"]).all()
    assert np.isinf(llama_kld.point(arm)["p999_kld"]) and np.isinf(llama_kld.point(arm)["mean_kld"])
    table = llama_kld.table(arm, resamples=64)
    for metric in ("mean_kld", "p999_kld"):
        assert not any(np.isnan(v) for v in table[metric].values()), (metric, table[metric])
        assert np.isinf(table[metric]["value"]) and np.isinf(table[metric]["high"])


def _base_file(path, context=8, vocab=5, chunks=3):
    words = 2 * ((vocab + 1) // 2) + 4
    rows = context - 1 - context // 2
    path.write_bytes(b"_logits_" + np.array([context, vocab, chunks], "<i4").tobytes()
                     + np.arange(context * chunks, dtype="<i4").tobytes()
                     + np.arange(chunks * rows * words, dtype="<u2").tobytes())
    return path.read_bytes()


def test_head_never_truncates_its_input(tmp_path):
    # RX-183: the input under its own name, a relative alias and a hard link are all refused before anything is
    # written, and a head that cannot be completed publishes nothing.
    base = tmp_path / "base.kld"
    original = _base_file(base)
    aliases = [base, tmp_path / "sub" / ".." / "base.kld"]
    (tmp_path / "sub").mkdir()
    link = tmp_path / "link.kld"
    try:
        os.link(base, link)
        aliases.append(link)
    except OSError:
        pass
    for alias in aliases:
        with pytest.raises(ValueError, match="input"):
            llama_kld.head(base, 2, alias)
        assert base.read_bytes() == original
    cut = tmp_path / "cut.kld"
    cut.write_bytes(original[:-10])
    with pytest.raises(ValueError, match="truncated"):
        llama_kld.head(cut, 3, tmp_path / "out.kld")
    assert not (tmp_path / "out.kld").exists() and sorted(p.name for p in tmp_path.iterdir() if "partial" in p.name) == []


def _coords_arm(tmp_path, name, chunk, position, nll_base=2.0):
    n = len(chunk)
    prefix = tmp_path / name
    llama_kld.write_positions(prefix, chunk, position, np.arange(n) * 1e-3, np.zeros(n), np.ones(n, dtype=bool),
                              np.full(n, 2.0), np.full(n, nll_base), np.full(n, 1e-3))
    (tmp_path / f"{name}.json").write_text("{}", encoding="utf-8")
    return llama_kld.load(prefix)


def test_restrict_distinguishes_wide_coordinates_and_accepts_unsorted_rows(tmp_path):
    # DR-289: (1, 0) is not (0, 2^20); DR-933: rows in any order.
    wide = _coords_arm(tmp_path, "wide", np.array([0, 1]), np.array([1 << 20, 0]))
    wanted = _coords_arm(tmp_path, "wanted", np.array([1]), np.array([0]))
    assert llama_kld.restrict(wide, wanted).kld.tolist() == [1e-3]
    unsorted = _coords_arm(tmp_path, "unsorted", np.array([0, 0]), np.array([1, 0]))
    zero = _coords_arm(tmp_path, "zero", np.array([0]), np.array([0]))
    assert llama_kld.restrict(unsorted, zero).kld.tolist() == [1e-3]
    with pytest.raises(ValueError):
        llama_kld.restrict(wide, _coords_arm(tmp_path, "absent", np.array([0]), np.array([0])))


def test_equal_target_nll_against_another_reference_file_is_not_a_pair(tmp_path):
    # RX-1405: equal nll_base rows do not make one reference (another file can agree on every target): arms that name
    # different reference files, or the same path holding another file, do not pair; legacy arms are unverified.
    from dataclasses import replace

    a = _coords_arm(tmp_path, "a", np.zeros(4, dtype=int), np.arange(4))
    b = _coords_arm(tmp_path, "b", np.zeros(4, dtype=int), np.arange(4))
    same = {"llama_base": "E:/refs/base.kld", "llama_base_identity": "100;1"}
    a, b = replace(a, meta={**a.meta, **same}), replace(b, meta={**b.meta, **same})
    llama_kld.paired(a, b, resamples=50)
    for other in ({"llama_base": "E:/refs/other.kld"}, {"llama_base_identity": "100;2"}):
        with pytest.raises(ValueError, match="different reference files"):
            llama_kld.paired(a, replace(b, meta={**b.meta, **other}), resamples=50)
    legacy = replace(b, meta={k: v for k, v in b.meta.items() if k != "llama_base_identity"})
    assert llama_kld.same_reference(a, legacy) is None
    llama_kld.paired(a, legacy, resamples=50)


def test_pairing_needs_one_reference_and_real_digests(tmp_path):
    # DR-288: equal arm values against different references are not a pair; DR-290: a JSON false is no digest.
    a = _coords_arm(tmp_path, "a", np.zeros(4, dtype=int), np.arange(4))
    b = _coords_arm(tmp_path, "b", np.zeros(4, dtype=int), np.arange(4), nll_base=4.0)
    with pytest.raises(ValueError, match="different references"):
        llama_kld.paired(a, b)
    assert not llama_kld.same_statistics(a, b)
    for bad in ([False] * 4, [0] * 4, [""] * 4, "abcd"):
        with pytest.raises(ValueError, match="digests"):
            _digested(tmp_path, "bad", bad)


def test_printout_numbers_with_exponents_and_missing_errors(tmp_path):
    # DR-291, DR-691, DR-657
    text = PRINTOUT.replace("Mean    KLD:   0.001000 ±   0.000100", "Mean    KLD:   1.2e-08 ±   3.4e-09")
    assert llama_kld.parse_printout(text)["Mean KLD"] == (1.2e-8, 3.4e-9)
    no_error = PRINTOUT.replace("Same top p: 99.000 ± 0.500 %", "Same top p: 50.000 %")
    top = llama_kld.printout_point(no_error)["same_top"]
    assert top["value"] == 0.5 and np.isnan(top["low"]) and np.isnan(top["high"])
    explicit = llama_kld.printout_point(PRINTOUT.replace("Same top p: 99.000 ± 0.500 %", "Same top p: 50.000 ± 0.000 %"))
    assert explicit["same_top"]["low"] == explicit["same_top"]["high"] == 0.5
    empty = tmp_path / "empty.txt"
    empty.write_text("", encoding="utf-8")
    assert llama_kld.main(["printout-diff", str(empty), str(empty)]) == 2


def test_table_json_keeps_every_arm_and_never_overwrites_an_input(tmp_path):
    # DR-658, DR-659
    first, second = tmp_path / "one", tmp_path / "two"
    first.mkdir(), second.mkdir()
    for folder in (first, second):
        _arm(folder, "same", np.full(8, 1e-3), np.ones(8, dtype=bool), 2)
    out = tmp_path / "table.json"
    assert llama_kld.main(["table", str(first / "same"), str(second / "same"), "--json", str(out)]) == 0
    assert len(json.loads(out.read_text(encoding="utf-8"))) == 2
    meta = (first / "same.json").read_text(encoding="utf-8")
    with pytest.raises(SystemExit, match="own metadata"):
        llama_kld.main(["table", str(first / "same"), "--json", str(first / "same.json")])
    assert (first / "same.json").read_text(encoding="utf-8") == meta


def test_positions_are_written_only_as_whole_coordinates(tmp_path):
    # DR-690
    for chunk, position, same in ((np.array([0.9]), np.array([1]), [1]), (np.array([0]), np.array([1.8]), [1]),
                                  (np.array([0]), np.array([1]), [0.5]), (np.array([np.nan]), np.array([1]), [1])):
        with pytest.raises(ValueError, match="write_positions"):
            llama_kld.write_positions(tmp_path / "x", chunk, position, np.zeros(1), np.zeros(1), same, np.zeros(1),
                                      np.zeros(1))


def _defined(tmp_path, name, definition, kld, kld_top):
    _arm(tmp_path, name, np.full(8, kld), np.ones(8, dtype=bool), 2, kld_top=np.full(8, kld_top))
    meta = {} if definition is None else {"kld_definition": definition}
    (tmp_path / f"{name}.json").write_text(json.dumps(meta), encoding="utf-8")
    return llama_kld.load(tmp_path / name)


@pytest.mark.parametrize("a, b, same_form", [
    ("full", "full", True), ("observed_bucket", "observed_bucket", True), ("full", "observed_bucket", False),
    ("observed_bucket", None, False), ("full", None, True), (None, None, True),
])
def test_a_paired_kl_difference_is_of_one_definition(tmp_path, capsys, a, b, same_form):
    # IC-D433: the same observed KL .10 both; a full arm's own KL is .20, which is no difference of .10.
    arms = [_defined(tmp_path, name, d, 0.2 if d != "observed_bucket" else 0.1, 0.1) for name, d in (("a", a), ("b", b))]
    difference = llama_kld.paired(*arms, resamples=50)
    assert ("mean_kld" in difference) == same_form and ("p999_kld" in difference) == same_form
    assert difference["mean_kld_top"]["value"] == 0 and difference["same_top"]["value"] == 0
    assert llama_kld.main(["paired", str(tmp_path / "a"), str(tmp_path / "b")]) == 0
    printed = capsys.readouterr().out
    assert ("withheld" in printed) == (not same_form)
    assert ("plus one bucket, in both arms" in printed) == (a == b == "observed_bucket")
    assert ("unverified: an arm records no kld_definition" in printed) == (a is None or b is None)


@pytest.mark.parametrize("value", ["inf", "-inf", "+inf", "nan", "-nan", "-nan(ind)"])
def test_a_printout_statistic_that_is_not_finite_is_never_the_same(tmp_path, capsys, value):
    # IC-D434: a skipped line left two printouts "the same".
    for text in (PRINTOUT.replace("6.123400 ±   0.300000", f"{value} ±   0.300000"),
                 PRINTOUT.replace("0.001000 ±   0.000100", f"0.001000 ±   {value}")):
        path = tmp_path / "out.txt"
        path.write_text(text, encoding="utf-8")
        assert llama_kld.main(["printout-diff", str(path), str(path)]) == 1
        assert "INVALID" in capsys.readouterr().out
        rows = llama_kld.printout_diff(text, text)
        assert len(rows) == len(llama_kld.parse_printout(PRINTOUT)) and sum(not same for *_, same in rows) == 1


def test_a_printout_point_says_that_a_statistic_is_not_finite():
    point = llama_kld.printout_point(PRINTOUT.replace("0.001000 ±   0.000100", "0.001000 ±   nan"))
    assert point["mean_kld"]["invalid"] == "0.001 ± nan" and np.isnan(point["mean_kld"]["value"])
    assert "invalid" not in point["p999_kld"] and "invalid" not in point["same_top"]  # no interval is not invalid
    exponents = PRINTOUT.replace("0.001000 ±   0.000100", "1e-3 ±   1.0e-4")
    assert "invalid" not in llama_kld.printout_point(exponents)["mean_kld"]
    missing = llama_kld.printout_diff(PRINTOUT, PRINTOUT.replace("Median  KLD:   0.000210\n", ""))
    assert [label for label, *_, same in missing if not same] == ["Median KLD"]
