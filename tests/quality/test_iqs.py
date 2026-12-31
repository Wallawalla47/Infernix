"""IQS-2 decisions (tools/quality/iqs.py) on synthetic arms: what passes, what fails, how the noise floor
moves a budget, and how a run plan becomes a certificate."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from tools.quality import iqs

DOMAINS = ("prose", "code", "math", "chat")


def write_arm(directory: Path, name: str, kl: np.ndarray, flip: np.ndarray, dnll: np.ndarray, windows: int,
              route: str = "default", nonfinite: int = 0, first: int = 0, kv: str | None = "bf16") -> Path:
    """An infernix-certify arm (prefix.json, prefix.positions.csv) of windows first .. first+windows-1, and its
    reference's window list."""
    directory.mkdir(parents=True, exist_ok=True)
    reference = directory / f"ref{first}.bin"
    meta_windows = [{"index": w, "id": f"doc{w}", "domain": DOMAINS[w % len(DOMAINS)]}
                    for w in range(first, first + windows)]
    Path(str(reference) + ".json").write_text(json.dumps({"windows": meta_windows}), encoding="utf-8")
    prefix = directory / name
    per = kl.size // windows
    lines = ["window,segment,position,kl,top_mass,flip,dnll"]
    for i in range(kl.size):
        lines.append(f"{first + i // per},-1,{i % per + 1},{float(kl[i]):.9g},0.95,{int(flip[i])},{float(dnll[i]):.9g}")
    Path(str(prefix) + ".positions.csv").write_text("\n".join(lines) + "\n", encoding="utf-8")
    meta = {"route": route, "kv_dtype": kv, "reference": str(reference), "nonfinite": nonfinite,
            "load": {"fast_paths": ["prompt-pv8"]}, "rows": int(kl.size)}
    Path(str(prefix) + ".json").write_text(json.dumps(meta), encoding="utf-8")
    return prefix


def synthetic(rng: np.random.Generator, windows: int, per: int, kl_mean: float, flip_rate: float,
              dnll_mean: float = 0.0):
    n = windows * per
    kl = rng.exponential(kl_mean, n)
    flip = (rng.random(n) < flip_rate).astype(float)
    dnll = rng.normal(dnll_mean, 0.01, n)
    return kl, flip, dnll


FAST = iqs.replace(iqs.POLICY, resamples=400)


def test_a_faithful_path_passes(tmp_path: Path) -> None:
    rng = np.random.default_rng(1)
    arm = write_arm(tmp_path, "good", *synthetic(rng, 32, 200, 2e-4, 0.002), windows=32)
    decision = iqs.decide(iqs.load_arm(arm), FAST)
    assert decision["passed"], decision["criteria"]
    assert decision["bound"]["mean_kl"] >= decision["estimate"]["mean_kl"]
    assert set(decision["domains"]) == set(DOMAINS)


def test_mean_kl_above_q8_fails(tmp_path: Path) -> None:
    rng = np.random.default_rng(2)
    arm = write_arm(tmp_path, "bad", *synthetic(rng, 32, 200, 3e-3, 0.002), windows=32)
    decision = iqs.decide(iqs.load_arm(arm), FAST)
    failing = {c["name"] for c in decision["criteria"] if not c["passed"]}
    assert "C1 mean KL" in failing and not decision["passed"]


def test_per_domain_values_and_perplexity_are_disclosed_not_gated(tmp_path: Path) -> None:
    rng = np.random.default_rng(3)
    kl, flip, dnll = synthetic(rng, 32, 200, 1e-4, 0.001, dnll_mean=0.004)
    # Every code window (w % 4 == 1) far worse; the overall mean stays below C1.
    for w in range(1, 32, 4):
        kl[w * 200:(w + 1) * 200] *= 10
    arm = write_arm(tmp_path, "domain", kl, flip, dnll, windows=32)
    decision = iqs.decide(iqs.load_arm(arm), FAST)
    assert decision["passed"], decision["criteria"]
    assert {c["name"] for c in decision["criteria"]} == {"C0 finite", "C1 mean KL", "C2 flip rate", "C3 p99.9 KL"}
    assert decision["domains"]["code"]["mean_kl"] > 5 * decision["domains"]["prose"]["mean_kl"]
    assert decision["perplexity"]["ratio"] == pytest.approx(np.exp(decision["estimate"]["mean_dnll"]))
    assert decision["perplexity"]["ratio_bound"] >= decision["perplexity"]["ratio"] > 1.0


def test_an_arm_keeps_the_windows_it_scored(tmp_path: Path) -> None:
    # RX-1333: the arm's own record of its windows stands when the reference moves, a rebuilt reference holding other
    # windows is refused, and an older arm whose reference has gone says so
    rng = np.random.default_rng(7)
    arm = write_arm(tmp_path, "arm", *synthetic(rng, 8, 50, 1e-3, 0.002), windows=8)
    meta_path = Path(str(arm) + ".json")
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    reference_meta = Path(meta["reference"] + ".json")
    recorded = json.loads(reference_meta.read_text(encoding="utf-8"))["windows"]
    meta["window_identity"] = recorded
    meta_path.write_text(json.dumps(meta), encoding="utf-8")
    assert iqs.load_arm(arm).meta["window_source"] == "arm"
    rebuilt = [dict(w, id=f"other{w['index']}") for w in recorded]
    reference_meta.write_text(json.dumps({"windows": rebuilt}), encoding="utf-8")
    with pytest.raises(iqs.Unusable, match="the arm scored"):
        iqs.load_arm(arm)
    reference_meta.unlink()  # moved away: the arm's record still gives every window's domain
    moved = iqs.load_arm(arm)
    assert moved.meta["window_source"] == "arm" and sorted(moved.domains) == list(range(8))
    del meta["window_identity"]
    meta_path.write_text(json.dumps(meta), encoding="utf-8")
    legacy = iqs.load_arm(arm)
    assert legacy.meta["window_source"] == "missing" and not legacy.domains
    assert iqs.decide(legacy, FAST)["window_source"] == "missing"


def test_a_twin_of_another_artifact_sets_no_floor(tmp_path: Path) -> None:
    # RX-1335: the decided arm's artifact must be the twin's own (its noise floor is that model's)
    rng = np.random.default_rng(6)
    twin = write_arm(tmp_path, "twin", *synthetic(rng, 8, 200, 2.5e-3, 0.004), windows=8, route="noise_twin")
    meta_path = Path(str(twin) + ".json")
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    meta["artifact"] = "D:/models/a.infernix"
    meta_path.write_text(json.dumps(meta), encoding="utf-8")
    path = write_arm(tmp_path, "native", *synthetic(rng, 8, 200, 2.5e-3, 0.004), windows=8)
    edit_meta(path, artifact="D:/models/a.infernix")
    assert iqs.floor_of(twin, candidate=iqs.load_arm(path)) is not None
    assert iqs.floor_of(twin) is not None  # a single arm decided by hand names no artifact to hold it to
    edit_meta(path, artifact="D:/models/b.infernix")
    with pytest.raises(iqs.Unusable, match="not on the arm's artifact"):
        iqs.floor_of(twin, candidate=iqs.load_arm(path))


def test_noise_floor_raises_a_budget_by_kappa(tmp_path: Path) -> None:
    rng = np.random.default_rng(4)
    path = write_arm(tmp_path, "moe", *synthetic(rng, 32, 200, 3e-3, 0.004), windows=32)
    twin = write_arm(tmp_path, "twin", *synthetic(rng, 8, 200, 2.5e-3, 0.004), windows=8, route="noise_twin")
    assert not iqs.decide(iqs.load_arm(path), FAST)["passed"]
    floor = iqs.floor_of(twin)
    decision = iqs.decide(iqs.load_arm(path), FAST, floor)
    assert decision["budget"]["mean_kl"] == pytest.approx(2.0 * floor["mean_kl"])
    assert decision["passed"], decision["criteria"]


def test_a_floor_below_the_fixed_budget_changes_nothing() -> None:
    floor = {"mean_kl": 1e-5, "flip_rate": 1e-4, "p999_kl": 1e-3, "clipped_kl": 1e-5, "mean_dnll": 0.0}
    with_floor = iqs.budgets(iqs.POLICY, floor)
    assert {m: with_floor[m] for m in ("mean_kl", "flip_rate", "p999_kl")} == iqs.budgets(iqs.POLICY, None)
    assert with_floor["clipped_kl"] == pytest.approx(2e-5)  # C4 has no fixed budget


def test_nonfinite_fails_outright(tmp_path: Path) -> None:
    rng = np.random.default_rng(5)
    arm = write_arm(tmp_path, "nan", *synthetic(rng, 32, 50, 1e-4, 0.001), windows=32, nonfinite=1)
    decision = iqs.decide(iqs.load_arm(arm), FAST)
    assert not decision["criteria"][0]["passed"] and not decision["passed"]


def test_too_few_windows_is_unusable(tmp_path: Path) -> None:
    rng = np.random.default_rng(6)
    arm = write_arm(tmp_path, "small", *synthetic(rng, 4, 50, 1e-4, 0.001), windows=4)
    with pytest.raises(iqs.Unusable):
        iqs.decide(iqs.load_arm(arm), FAST)


def test_policy_overrides_decide_again_without_measuring(tmp_path: Path) -> None:
    rng = np.random.default_rng(7)
    arm = iqs.load_arm(write_arm(tmp_path, "edge", *synthetic(rng, 32, 200, 1.0e-3, 0.002), windows=32))
    strict = iqs.policy_with(["mean_kl=5e-4", "resamples=400"])
    assert not iqs.decide(arm, strict)["passed"]
    loose = iqs.policy_with(["mean_kl=1e-2", "resamples=400"])
    assert iqs.decide(arm, loose)["passed"]


def test_kv_disclosure_uses_its_class(tmp_path: Path) -> None:
    rng = np.random.default_rng(8)
    data = synthetic(rng, 16, 200, 6e-3, 0.02)
    arm = iqs.load_arm(write_arm(tmp_path, "k4v2", *data, windows=16, route="design", kv="k4v2"))
    assert iqs.disclose(arm, "k4v2", FAST)["passed"]
    int8 = iqs.load_arm(write_arm(tmp_path, "int8", *data, windows=16, route="design", kv="int8"))
    assert not iqs.disclose(int8, "int8", FAST)["passed"]
    blocked = iqs.load_arm(write_arm(tmp_path, "blocked", *data, windows=16, route="design", kv="fp8-blocked"))
    assert not iqs.disclose(blocked, "fp8-blocked", FAST)["passed"]
    with pytest.raises(iqs.Unusable, match="ran KV fp8-blocked"):
        iqs.disclose(blocked, None, FAST)


def test_a_disclosure_is_held_to_the_class_the_arm_ran(tmp_path: Path) -> None:
    # RX-1348: an INT8 arm read as NVFP4 would pass the looser 4-bit ceiling; disclosed without a class it would be
    # reported with none; an arm that records no format cannot be classed.
    rng = np.random.default_rng(9)
    data = synthetic(rng, 16, 200, 3e-3, 0.01)
    int8 = iqs.load_arm(write_arm(tmp_path, "int8", *data, windows=16, route="design", kv="int8"))
    for wrong in ("nvfp4", None):
        with pytest.raises(iqs.Unusable, match="ran KV int8"):
            iqs.disclose(int8, wrong, FAST)
    unknown = iqs.load_arm(write_arm(tmp_path, "unknown", *data, windows=16, route="design", kv=None))
    with pytest.raises(iqs.Unusable, match="records no kv_dtype"):
        iqs.disclose(unknown, "int8", FAST)


def test_weighted_quantile_matches_the_point_estimate_s_definition() -> None:
    """The batched p99.9 equals np.quantile(..., method="higher") of each resample's explicitly expanded sample,
    including resamples that weight the top values nearly out (the whole-column fallback; candidates RX-76)."""
    rng = np.random.default_rng(3)
    windows, per = 16, 400
    values = rng.exponential(1e-3, windows * per)
    values[:per] *= 50.0  # window 0 holds the tail
    window = np.repeat(np.arange(windows), per)
    weights = rng.multinomial(windows, np.full(windows, 1.0 / windows), size=300).astype(np.float64)
    weights[:20, 0] = 0.0
    total = weights @ np.bincount(window, minlength=windows).astype(np.float64)
    got = iqs.weighted_upper_quantile(values, window, weights, total, 0.999, chunk=64)
    for b in range(len(weights)):
        sample = np.repeat(values, weights[b][window].astype(np.int64))
        assert got[b] == np.quantile(sample, 0.999, method="higher")


def test_identical_windows_bound_their_own_p999(tmp_path: Path) -> None:
    # Candidates RX-76: eight identical windows, one KL of 0.1 in each, every draw the same multiset: the C3 bound is
    # the estimate (0.1, 0.1 and 0 for 999, 1,000 and 1,001 positions a window; the draws gave 0 at 1,000, a pass).
    for per, expected in ((999, 0.1), (1000, 0.1), (1001, 0.0)):
        one = np.zeros(per)
        one[0] = 0.1
        arm = write_arm(tmp_path / str(per), "arm", np.tile(one, 8), np.zeros(8 * per), np.zeros(8 * per), windows=8)
        decision = iqs.decide(iqs.load_arm(arm), iqs.POLICY, {m: 0.0 for m in iqs.METRICS})
        assert decision["estimate"]["p999_kl"] == expected
        assert decision["bound"]["p999_kl"] == expected
        c3 = next(c for c in decision["criteria"] if c["name"] == "C3 p99.9 KL")
        assert c3["passed"] == (expected <= iqs.POLICY.p999_kl)


def test_certificate_collects_decisions_disclosures_and_checks(tmp_path: Path) -> None:
    rng = np.random.default_rng(9)
    write_arm(tmp_path, "good", *synthetic(rng, 16, 100, 2e-4, 0.005), windows=16)
    (tmp_path / "invariance.json").write_text(json.dumps({"passed": True, "detail": "4 arms identical"}), encoding="utf-8")
    plan = {"provenance": {"build": "test"},
            "decisions": [{"label": "q27gw bf16 default prefill", "arm": "good"}],
            "checks": [{"name": "invariance", "result": "invariance.json"},
                       {"name": "missing check", "result": "absent.json"}]}
    (tmp_path / "plan.json").write_text(json.dumps(plan), encoding="utf-8")
    status = iqs.run_certificate(tmp_path / "plan.json", tmp_path / "cert", FAST)
    certificate = json.loads((tmp_path / "cert" / "certificate.json").read_text(encoding="utf-8"))
    assert status == 1 and not certificate["passed"]
    assert certificate["decisions"][0]["passed"]
    assert [c["passed"] for c in certificate["checks"]] == [True, False]
    assert "IQS-2 certificate" in (tmp_path / "cert" / "certificate.html").read_text(encoding="utf-8")


def test_a_check_fails_without_the_fields_it_requires(tmp_path: Path) -> None:
    """RX-137's residue: a G1 result written before the shadow recorded its coverage (or a partial run) passes only
    when it records a comparison of every captured sequence."""
    (tmp_path / "old.json").write_text(json.dumps({"passed": True, "detail": "1 of 4 sequences"}), encoding="utf-8")
    (tmp_path / "partial.json").write_text(json.dumps({"passed": True, "complete": False}), encoding="utf-8")
    (tmp_path / "whole.json").write_text(json.dumps({"passed": True, "complete": True}), encoding="utf-8")
    plan = {"provenance": {}, "decisions": [],
            "checks": [{"name": n, "result": f"{n}.json", "require": {"complete": True}} for n in ("old", "partial", "whole")]}
    (tmp_path / "plan.json").write_text(json.dumps(plan), encoding="utf-8")
    assert iqs.run_certificate(tmp_path / "plan.json", tmp_path / "cert", FAST) == 1
    checks = json.loads((tmp_path / "cert" / "certificate.json").read_text(encoding="utf-8"))["checks"]
    assert [c["passed"] for c in checks] == [False, False, True]
    assert "does not record complete=true" in checks[0]["detail"]


def write_scored(path: Path, windows: dict[int, tuple[int, list[list[int]]]]) -> Path:
    """infernix-certify mask's output: per window its position count and the inclusive runs it scores."""
    entries = [{"index": w, "id": f"doc{w}", "domain": "d", "positions": n, "scored": sum(b - a + 1 for a, b in runs),
                "runs": runs} for w, (n, runs) in windows.items()]
    path.write_text(json.dumps({"windows": entries}), encoding="utf-8")
    return path


def test_only_the_positions_the_model_writes_are_scored(tmp_path: Path) -> None:
    # 16 windows of 100 positions; the first half of each is prompt text with a huge KL, the second half is
    # assistant output with a small one
    n, per = 16, 100
    kl = np.where(np.tile(np.arange(per), n) < 50, 5.0, 1e-4)
    flip = np.zeros(kl.size)
    flip[per - 1] = 1.0  # one flip in window 0's assistant output: a clean sample of 16 windows would prove no C2
    arm = write_arm(tmp_path, "chat", kl, flip, np.zeros(kl.size), windows=n)
    scored = write_scored(tmp_path / "scored.json", {w: (per, [[51, per]]) for w in range(n)})
    everything = iqs.decide(iqs.load_arm(arm), FAST)
    only = iqs.decide(iqs.load_arm(arm, scored), FAST)
    assert not everything["passed"] and only["passed"]
    assert only["positions"] == n * 50 and only["unscored"]["positions"] == n * 50
    assert only["unscored"]["estimate"]["mean_kl"] > 4.0  # the prompt text's KL stays reported
    assert only["estimate"]["mean_kl"] < 2e-4


def test_a_clean_flip_sample_proves_c2_only_when_large_enough(tmp_path: Path) -> None:
    # RX-1411: with no flip every bootstrap draw is 0, so eight clean windows "bound" the flip rate at 0, though they
    # occur 43 % of the time when each window flips wholesale with probability 0.10. C2 is unproven below 157 units.
    assert iqs.zero_flip_units(0.0233, 0.975) == 157
    few = write_arm(tmp_path, "few", np.full(8 * 50, 1e-5), np.zeros(8 * 50), np.zeros(8 * 50), windows=8)
    c2 = next(c for c in iqs.decide(iqs.load_arm(few), FAST)["criteria"] if c["name"] == "C2 flip rate")
    assert c2["bound"] == 0.0 and not c2["passed"] and "unproven" in c2["unproven"]
    many = write_arm(tmp_path, "many", np.full(160 * 4, 1e-5), np.zeros(160 * 4), np.zeros(160 * 4), windows=160)
    c2 = next(c for c in iqs.decide(iqs.load_arm(many), FAST)["criteria"] if c["name"] == "C2 flip rate")
    assert c2["passed"] and "unproven" not in c2


def test_a_scored_list_must_cover_the_arm(tmp_path: Path) -> None:
    rng = np.random.default_rng(11)
    arm = write_arm(tmp_path, "cover", *synthetic(rng, 8, 40, 1e-4, 0.0), windows=8)
    with pytest.raises(iqs.Unusable):  # window 7 is missing
        iqs.load_arm(arm, write_scored(tmp_path / "missing.json", {w: (40, [[1, 40]]) for w in range(7)}))
    with pytest.raises(iqs.Unusable):  # nothing is scored
        iqs.load_arm(arm, write_scored(tmp_path / "none.json", {w: (40, []) for w in range(8)}))


def test_a_set_of_few_long_windows_resamples_blocks(tmp_path: Path) -> None:
    # 4 windows of 16,384 positions: too few windows to bootstrap, 16 blocks of 4,096 enough
    rng = np.random.default_rng(12)
    arm = write_arm(tmp_path, "long", *synthetic(rng, 4, 16384, 2e-4, 0.002), windows=4)
    loaded = iqs.load_arm(arm)
    assert np.unique(loaded.unit).size == 16
    assert iqs.decide(loaded, FAST)["bound"]["mean_kl"] > 0
    # four short windows have nothing to resample
    small = write_arm(tmp_path / "s", "small", *synthetic(rng, 4, 500, 2e-4, 0.002), windows=4)
    with pytest.raises(iqs.Unusable):
        iqs.decide(iqs.load_arm(small), FAST)

def test_a_long_set_arm_reads_its_main_set_twin_with_the_main_scored_list(tmp_path: Path) -> None:
    rng = np.random.default_rng(13)
    long_arm = write_arm(tmp_path / "long", "arm", *synthetic(rng, 4, 16384, 2e-4, 0.002), windows=4)
    twin = write_arm(tmp_path / "main", "twin", *synthetic(rng, 8, 100, 2e-4, 0.002), windows=8, route="noise_twin")
    long_scored = write_scored(tmp_path / "long-scored.json", {w: (16384, [[1, 16384]]) for w in range(4)})
    main_scored = write_scored(tmp_path / "main-scored.json", {w: (100, [[1, 100]]) for w in range(8)})
    # the twin's windows (0..7) are not the long set's (0..3): its own list must be the one that reads it
    plan = {"decisions": [{"label": "long", "arm": "long/arm", "twin": "main/twin", "scored": "long-scored.json",
                           "twin_scored": "main-scored.json"}]}
    (tmp_path / "plan.json").write_text(json.dumps(plan), encoding="utf-8")
    assert iqs.run_certificate(tmp_path / "plan.json", tmp_path / "cert", FAST) in (0, 1)
    certificate = json.loads((tmp_path / "cert" / "certificate.json").read_text(encoding="utf-8"))
    assert not certificate["unusable"] and len(certificate["decisions"]) == 1
    assert long_scored.exists() and main_scored.exists()


def test_an_arm_in_parts_is_the_arm_whole(tmp_path: Path) -> None:
    # A corpus layer scored later: windows 0-31 in one part, 32-63 in another, decided as one arm.
    rng = np.random.default_rng(14)
    kl, flip, dnll = synthetic(rng, 64, 100, 2e-4, 0.002)
    whole = write_arm(tmp_path / "whole", "arm", kl, flip, dnll, windows=64)
    low = write_arm(tmp_path / "parts", "low", kl[:3200], flip[:3200], dnll[:3200], windows=32)
    high = write_arm(tmp_path / "parts", "high", kl[3200:], flip[3200:], dnll[3200:], windows=32, first=32)
    one, two = iqs.decide(iqs.load_arm(whole), FAST), iqs.decide(iqs.load_arm([low, high]), FAST)
    assert two["windows"] == 64 and two["positions"] == one["positions"]
    assert two["estimate"] == one["estimate"] and two["bound"] == one["bound"]
    assert two["domains"] == one["domains"]


def test_parts_must_hold_disjoint_windows_of_one_route(tmp_path: Path) -> None:
    rng = np.random.default_rng(15)
    a = write_arm(tmp_path, "a", *synthetic(rng, 32, 50, 2e-4, 0.002), windows=32)
    b = write_arm(tmp_path, "b", *synthetic(rng, 32, 50, 2e-4, 0.002), windows=32, first=16)
    with pytest.raises(iqs.Unusable, match="repeats window"):
        iqs.load_arm([a, b])
    c = write_arm(tmp_path, "c", *synthetic(rng, 32, 50, 2e-4, 0.002), windows=32, first=32, route="reproducible")
    with pytest.raises(iqs.Unusable, match="differs"):
        iqs.load_arm([a, c])


def test_clipped_kl_catches_a_typical_position_error_a_heavy_tailed_floor_hides(tmp_path: Path) -> None:
    # A floor whose mean a few near-tie positions decide: 2 x its mean is generous, 2 x its clipped mean is not.
    rng = np.random.default_rng(16)
    kl, flip, dnll = synthetic(rng, 32, 200, 1e-4, 0.002)
    kl[rng.choice(kl.size, 10, replace=False)] = 5.0
    twin = write_arm(tmp_path, "twin", kl, flip, dnll, windows=32, route="noise_twin")
    arm = write_arm(tmp_path, "arm", *synthetic(rng, 32, 200, 1e-3, 0.002), windows=32)
    decision = iqs.decide(iqs.load_arm(arm), FAST, iqs.floor_of(twin))
    failing = {c["name"] for c in decision["criteria"] if not c["passed"]}
    assert failing == {"C4 clipped KL"}, decision["criteria"]


# Candidates RX-75: an incomplete or repeated run is unusable, never a smaller one. Eight prefill windows of ten
# positions with a KL of 1 at the final position only (no flips, no NLL change), against a zero noise floor: the whole
# run fails; without its final row, or with the row before it repeated in its place, it passed before.
ZERO_FLOOR = {m: 0.0 for m in iqs.METRICS}


def rows_of(prefix: Path) -> list[str]:
    return Path(str(prefix) + ".positions.csv").read_text(encoding="utf-8").splitlines()


def write_rows(prefix: Path, lines: list[str]) -> None:
    Path(str(prefix) + ".positions.csv").write_text("\n".join(lines) + "\n", encoding="utf-8")


def final_row_arm(directory: Path) -> Path:
    kl = np.zeros(80)
    kl[-1] = 1.0
    return write_arm(directory, "arm", kl, np.zeros(80), np.zeros(80), windows=8)


def test_the_whole_run_fails(tmp_path: Path) -> None:
    decision = iqs.decide(iqs.load_arm(final_row_arm(tmp_path)), iqs.POLICY, ZERO_FLOOR)
    assert not decision["passed"] and decision["positions"] == 80


def test_a_missing_final_row_is_unusable(tmp_path: Path) -> None:
    arm = final_row_arm(tmp_path)
    write_rows(arm, rows_of(arm)[:-1])
    with pytest.raises(iqs.Unusable, match="holds 79 rows, its metadata declares 80"):
        iqs.load_arm(arm)


def test_a_repeated_row_is_unusable(tmp_path: Path) -> None:
    arm = final_row_arm(tmp_path)
    lines = rows_of(arm)
    write_rows(arm, lines[:-1] + [lines[-2]])
    with pytest.raises(iqs.Unusable, match="window 7 segment -1 position 9 appears twice"):
        iqs.load_arm(arm)


def test_an_interrupted_rerun_is_unusable(tmp_path: Path) -> None:
    # A rerun cut short: half its rows beside the earlier run's metadata (infernix-certify now removes that metadata
    # when it starts writing rows, so the arm is missing instead).
    arm = final_row_arm(tmp_path)
    write_rows(arm, rows_of(arm)[:41])
    with pytest.raises(iqs.Unusable, match="holds 40 rows"):
        iqs.load_arm(arm)
    Path(str(arm) + ".json").unlink()
    with pytest.raises(iqs.Unusable, match="missing arm"):
        iqs.load_arm(arm)


def test_a_gap_a_late_start_and_a_bad_header_are_unusable(tmp_path: Path) -> None:
    arm = final_row_arm(tmp_path)
    lines = rows_of(arm)
    meta_path = Path(str(arm) + ".json")
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    meta["rows"] = 79
    meta_path.write_text(json.dumps(meta), encoding="utf-8")
    write_rows(arm, lines[:5] + lines[6:])  # window 0 position 5 missing
    with pytest.raises(iqs.Unusable, match="window 0 segment -1 lacks the positions before 6"):
        iqs.load_arm(arm)
    write_rows(arm, [lines[0]] + lines[2:])  # window 0 starts at position 2
    with pytest.raises(iqs.Unusable, match="prefill window 0 starts at position 2"):
        iqs.load_arm(arm)
    meta["rows"] = 80
    meta_path.write_text(json.dumps(meta), encoding="utf-8")
    write_rows(arm, ["window,position,segment,kl,top_mass,flip,dnll"] + lines[1:])
    with pytest.raises(iqs.Unusable, match="header"):
        iqs.load_arm(arm)
    write_rows(arm, [lines[0]] + [line.replace("0,-1,1,", "0,-1,1.5,", 1) for line in lines[1:]])
    with pytest.raises(iqs.Unusable, match="not an integer"):
        iqs.load_arm(arm)


def test_decode_segments_hold_the_run_s_tokens(tmp_path: Path) -> None:
    # A decode arm: windows of two segments (starts 20 and 60) of eight forced tokens each.
    prefix = write_arm(tmp_path, "decode", np.zeros(16 * 8), np.zeros(16 * 8), np.zeros(16 * 8), windows=8)
    lines = ["window,segment,position,kl,top_mass,flip,dnll"]
    for w in range(8):
        for segment, start in enumerate((20, 60)):
            lines += [f"{w},{segment},{start + k},0.001,0.95,0,0" for k in range(8)]
    write_rows(prefix, lines)
    meta_path = Path(str(prefix) + ".json")
    meta = json.loads(meta_path.read_text(encoding="utf-8")) | {"arm": "decode", "decode_tokens": 8, "rows": 128}
    meta_path.write_text(json.dumps(meta), encoding="utf-8")
    assert iqs.load_arm(prefix).kl.size == 128
    meta["decode_tokens"] = 9  # the run forced nine tokens a segment: every segment here is short
    meta_path.write_text(json.dumps(meta), encoding="utf-8")
    with pytest.raises(iqs.Unusable, match="window 0 segment 0 holds 8 positions, not the run's 9"):
        iqs.load_arm(prefix)


def test_a_position_past_the_scored_list_is_unusable(tmp_path: Path) -> None:
    # Each window holds ten positions; a list that knows only eight of them is for other windows, not a mask.
    arm = final_row_arm(tmp_path)
    assert iqs.load_arm(arm, write_scored(tmp_path / "ok.json", {w: (10, [[1, 10]]) for w in range(8)})).kl.size == 80
    with pytest.raises(iqs.Unusable, match="past the 8 positions"):
        iqs.load_arm(arm, write_scored(tmp_path / "short.json", {w: (8, [[1, 8]]) for w in range(8)}))

def test_a_nonfinite_noise_twin_sets_no_floor(tmp_path: Path) -> None:
    # RX-184: a finite fast path that fails against a finite twin must not pass against a twin whose KL is infinite
    # or which declares nonfinite rows.
    rng = np.random.default_rng(21)
    path = write_arm(tmp_path, "fast", *synthetic(rng, 32, 200, 5e-2, 0.002), windows=32)
    finite_twin = write_arm(tmp_path / "t1", "twin", *synthetic(rng, 8, 200, 1e-4, 0.002), windows=8,
                            route="noise_twin")
    assert not iqs.decide(iqs.load_arm(path), FAST, iqs.floor_of(finite_twin))["passed"]
    kl, flip, dnll = synthetic(rng, 8, 200, 1e-4, 0.002)
    kl[[3, 900]] = np.inf
    for twin in (write_arm(tmp_path / "t2", "twin", kl, flip, dnll, windows=8, route="noise_twin", nonfinite=2),
                 write_arm(tmp_path / "t3", "twin", kl, flip, dnll, windows=8, route="noise_twin")):
        with pytest.raises(iqs.Unusable, match="nonfinite"):
            iqs.floor_of(twin)
    declared = write_arm(tmp_path / "t4", "twin", *synthetic(rng, 8, 200, 1e-4, 0.002), windows=8,
                         route="noise_twin", nonfinite=1)
    with pytest.raises(iqs.Unusable, match="nonfinite"):
        iqs.floor_of(declared)
    with pytest.raises(iqs.Unusable, match="not finite"):
        iqs.budgets(iqs.POLICY, {"mean_kl": np.inf, "flip_rate": 0.0, "p999_kl": 0.0, "clipped_kl": 0.0,
                                 "mean_dnll": 0.0})


def test_an_arm_with_nothing_finite_fails_c0_and_reports(tmp_path: Path) -> None:
    # RX-185: every position nonfinite gives the failed C0 decision, not an IndexError; a partly nonfinite arm still
    # fails C0 with its statistics; both render in a certificate.
    rng = np.random.default_rng(22)
    kl, flip, dnll = synthetic(rng, 16, 20, 1e-4, 0.001)
    write_arm(tmp_path, "none", np.full(kl.size, np.inf), flip, dnll, windows=16, nonfinite=int(kl.size))
    part = kl.copy()
    part[:5] = np.nan
    write_arm(tmp_path, "part", part, flip, dnll, windows=16, nonfinite=5)
    none = iqs.decide(iqs.load_arm(tmp_path / "none"), FAST)
    assert not none["passed"] and none["criteria"][0]["name"] == "C0 finite"
    assert none["criteria"][0]["estimate"] == kl.size and len(none["criteria"]) == 1 and none["positions"] == 0
    partly = iqs.decide(iqs.load_arm(tmp_path / "part"), FAST)
    assert not partly["passed"] and partly["criteria"][0]["estimate"] == 5 and len(partly["criteria"]) > 1
    plan = {"decisions": [{"label": "none", "arm": "none"}, {"label": "part", "arm": "part"}]}
    (tmp_path / "plan.json").write_text(json.dumps(plan), encoding="utf-8")
    assert iqs.run_certificate(tmp_path / "plan.json", tmp_path / "cert", FAST) == 1
    certificate = json.loads((tmp_path / "cert" / "certificate.json").read_text(encoding="utf-8"))
    assert [d["label"] for d in certificate["decisions"]] == ["none", "part"] and not certificate["unusable"]


def edit_meta(prefix: Path, **changes) -> None:
    path = Path(str(prefix) + ".json")
    meta = json.loads(path.read_text(encoding="utf-8"))
    meta.update(changes)
    path.write_text(json.dumps(meta), encoding="utf-8")


def test_parts_of_one_arm_share_artifact_corpus_and_regime(tmp_path: Path) -> None:
    # DR-338: windows scored against another corpus set or another artifact are not one run; a different corpus
    # content hash (a layer added later) and build are allowed.
    rng = np.random.default_rng(31)
    corpus = {"id": "iqs-1", "set": "main", "window_tokens": 100, "content_hash": "aa"}
    a = write_arm(tmp_path, "a", *synthetic(rng, 8, 50, 2e-4, 0.002), windows=8)
    edit_meta(a, artifact="m.infernix", corpus=corpus, build="1")
    b = write_arm(tmp_path, "b", *synthetic(rng, 8, 50, 2e-4, 0.002), windows=8, first=8)
    edit_meta(b, artifact="m.infernix", corpus={**corpus, "content_hash": "bb"}, build="2")
    assert iqs.load_arm([a, b]).window.size == 16 * 50
    other_set = write_arm(tmp_path, "c", *synthetic(rng, 8, 50, 2e-4, 0.002), windows=8, first=16)
    edit_meta(other_set, artifact="m.infernix", corpus={**corpus, "set": "long"})
    with pytest.raises(iqs.Unusable, match="corpus set"):
        iqs.load_arm([a, other_set])
    other_model = write_arm(tmp_path, "d", *synthetic(rng, 8, 50, 2e-4, 0.002), windows=8, first=24)
    edit_meta(other_model, artifact="other.infernix", corpus=corpus)
    with pytest.raises(iqs.Unusable, match="artifact"):
        iqs.load_arm([a, other_model])


def test_parts_that_ran_another_execution_path_are_not_one_arm(tmp_path: Path) -> None:
    # RX-1409: the same nominal route and KV format, a different effective fast-path set or chunking
    rng = np.random.default_rng(33)
    a = write_arm(tmp_path, "a", *synthetic(rng, 8, 50, 2e-4, 0.002), windows=8)
    edit_meta(a, prefill_chunk=4096)
    same = write_arm(tmp_path, "same", *synthetic(rng, 8, 50, 2e-4, 0.002), windows=8, first=8)
    edit_meta(same, prefill_chunk=4096)
    assert iqs.load_arm([a, same]).window.size == 16 * 50                           # a control of the same mode pools
    for label, change in (("fast paths", {"load": {"fast_paths": ["prompt-pv8", "other-path"]}}),
                          ("chunk", {"prefill_chunk": 2048}),
                          ("draft head", {"effective_draft_head": "optimized"}),
                          ("draft screen", {"draft_head_screen": True}),
                          ("speculation", {"effective_spec": "dflash2"})):
        other = write_arm(tmp_path, "other", *synthetic(rng, 8, 50, 2e-4, 0.002), windows=8, first=16)
        edit_meta(other, **{"prefill_chunk": 4096, **change})
        with pytest.raises(iqs.Unusable, match="execution"):
            iqs.load_arm([a, other])


def test_nano_parts_require_matching_weights_and_expert_inputs(tmp_path: Path) -> None:
    rng = np.random.default_rng(32)
    a = write_arm(tmp_path, "first", *synthetic(rng, 8, 50, 2e-4, 0.002), windows=8)
    b = write_arm(tmp_path, "last", *synthetic(rng, 8, 50, 2e-4, 0.002), windows=8, first=8)
    route = {"weights": "mixed8", "reference_experts": "mxfp8"}
    for name in ("ref0.bin", "ref8.bin"):
        edit_meta(tmp_path / name, identity={"mistral5": route, "kv_dtype": "fp8-blocked"})
    for part in (a, b):
        edit_meta(part, load={"mistral5": route})
    assert iqs.load_arm([a, b]).window.size == 16 * 50
    for change in ({"weights": "exact"}, {"reference_experts": "bf16"}):
        edit_meta(b, load={"mistral5": {**route, **change}})
        with pytest.raises(iqs.Unusable, match="execution"):
            iqs.load_arm([a, b])
    edit_meta(b, load={"mistral5": route})
    edit_meta(tmp_path / "ref8.bin", identity={"mistral5": route, "kv_dtype": "bf16"})
    with pytest.raises(iqs.Unusable, match="incompatible Mistral 5 reference identity"):
        iqs.load_arm([a, b])
    (tmp_path / "ref8.bin.json").unlink()
    with pytest.raises(iqs.Unusable, match="missing Mistral 5 reference"):
        iqs.load_arm([a, b])


def test_nano_noise_twin_perturbs_the_reference_not_the_candidate(tmp_path: Path) -> None:
    rng = np.random.default_rng(325)
    route = {"weights": "mixed8", "reference_experts": "mxfp8"}
    ref = {"artifact": [{"name": "nano", "modified": 23}], "route": "design", "noise_seed": 0,
           "mistral5": route, "kv_dtype": "fp8-blocked", "logits_dtype": "fp32",
           "prefill_signature": "mistral5-reference-mxfp8-fp8-blocked"}
    a = write_arm(tmp_path, "candidate", *synthetic(rng, 8, 50, 2e-4, 0.002), windows=8)
    t = write_arm(tmp_path / "t", "twin", *synthetic(rng, 8, 50, 2e-4, 0.002), windows=8, route="noise_twin")
    edit_meta(tmp_path / "ref0.bin", identity=ref)
    edit_meta(t.parent / "ref0.bin", identity=ref)
    edit_meta(a, artifact="nano", reference_identity=ref, kv_dtype="int8", load={"mistral5": {"weights": "dense8"}})
    load = {"mistral5": route, "prefill_signature": ref["prefill_signature"]}
    settings = dict(artifact="nano", arm="prefill", reference_identity=ref, kv_dtype="fp8-blocked", logits_dtype="fp32", load=load,
                    noise_seed=20261022, noise_scale=1., noise_units=511)
    edit_meta(t, **settings)
    candidate = iqs.load_arm(a)
    assert iqs.floor_of(t, candidate=candidate)
    for change in ({"reference_identity": None}, {"kv_dtype": "bf16"}, {"logits_dtype": "bf16"},
                   {"noise_scale": 0.5}, {"noise_seed": 0},
                   {"noise_units": 7}, {"arm": "decode"}, {"load": {}}, {"load": {**load, "prefill_signature": "x"}},
                   {"load": {**load, "mistral5": {**route, "weights": "exact"}}},
                   {"load": {**load, "mistral5": {**route, "reference_experts": "bf16"}}}):
        edit_meta(t, **(settings | change))
        with pytest.raises(iqs.Unusable, match="Mistral 5"):
            iqs.floor_of(t, candidate=candidate)
    edit_meta(t, **settings)
    for change in ({"noise_seed": 42}, {"artifact": [{"name": "nano", "modified": 24}]}, {"route": "lossless"}):
        edit_meta(t.parent / "ref0.bin", identity=ref | change)
        with pytest.raises(iqs.Unusable, match="Mistral 5"):
            iqs.floor_of(t, candidate=candidate)
        edit_meta(t, reference_identity=ref | change)
        with pytest.raises(iqs.Unusable, match="Mistral 5"):
            iqs.floor_of(t, candidate=candidate)
        edit_meta(t, **settings)
    (t.parent / "ref0.bin.json").unlink()
    with pytest.raises(iqs.Unusable, match="Mistral 5"):
        iqs.floor_of(t, candidate=candidate)


def test_a_mask_of_another_corpus_or_window_is_refused(tmp_path: Path) -> None:
    # DR-339: the mask keeps the corpus identity and each window's id certify wrote.
    rng = np.random.default_rng(32)
    arm = write_arm(tmp_path, "arm", *synthetic(rng, 8, 40, 1e-4, 0.0), windows=8)
    edit_meta(arm, corpus={"id": "iqs-1", "set": "main", "window_tokens": 40})
    good = write_scored(tmp_path / "good.json", {w: (40, [[1, 40]]) for w in range(8)})
    assert iqs.load_arm(arm, good).window.size == 8 * 40
    for name, change in (("other_corpus", {"corpus": {"id": "other", "set": "main", "window_tokens": 40}}),
                         ("other_window", None)):
        path = tmp_path / f"{name}.json"
        path.write_text(good.read_text(encoding="utf-8"), encoding="utf-8")
        mask = json.loads(path.read_text(encoding="utf-8"))
        if change:
            mask.update(change)
        else:
            mask["windows"][3]["id"] = "someone-else"
        path.write_text(json.dumps(mask), encoding="utf-8")
        with pytest.raises(iqs.Unusable, match="written for corpus|reference has"):
            iqs.load_arm(arm, path)


def test_rows_with_impossible_flip_or_top_mass_are_unusable(tmp_path: Path) -> None:
    # DR-340: each field checked on its own.
    rng = np.random.default_rng(33)
    for name, flip_value, mass in (("neg", -1, "0.95"), ("mass_nan", 0, "nan"), ("mass_big", 0, "1.5"), ("half", 0.5, "0.9")):
        arm = write_arm(tmp_path, name, *synthetic(rng, 8, 20, 1e-4, 0.0), windows=8)
        lines = rows_of(arm)
        head, first = lines[0], lines[1].split(",")
        first[4], first[5] = mass, str(flip_value)
        write_rows(arm, [head, ",".join(first)] + lines[2:])
        with pytest.raises(iqs.Unusable, match="flip|top mass"):
            iqs.load_arm(arm)


def test_a_plan_that_certifies_nothing_and_loose_booleans_do_not_pass(tmp_path: Path) -> None:
    # DR-737, DR-738
    (tmp_path / "plan.json").write_text(json.dumps({"provenance": {}}), encoding="utf-8")
    assert iqs.run_certificate(tmp_path / "plan.json", tmp_path / "empty", FAST) == 2
    assert not json.loads((tmp_path / "empty" / "certificate.json").read_text(encoding="utf-8"))["passed"]
    (tmp_path / "loose.json").write_text(json.dumps({"passed": "false", "complete": 1}), encoding="utf-8")
    (tmp_path / "numeric.json").write_text(json.dumps({"passed": 1, "complete": True}), encoding="utf-8")
    (tmp_path / "strict.json").write_text(json.dumps({"passed": True, "complete": True}), encoding="utf-8")
    plan = {"checks": [{"name": n, "result": f"{n}.json", "require": {"complete": True}}
                       for n in ("loose", "numeric", "strict")]}
    (tmp_path / "plan.json").write_text(json.dumps(plan), encoding="utf-8")
    iqs.run_certificate(tmp_path / "plan.json", tmp_path / "cert", FAST)
    checks = json.loads((tmp_path / "cert" / "certificate.json").read_text(encoding="utf-8"))["checks"]
    assert [c["passed"] for c in checks] == [False, False, True]


def test_a_design_disclosure_over_nonfinite_positions_fails_c0(tmp_path: Path) -> None:
    # DR-749
    rng = np.random.default_rng(34)
    kl, flip, dnll = synthetic(rng, 8, 40, 1e-4, 0.0)
    dnll[3] = np.inf
    arm = write_arm(tmp_path, "inf", kl, flip, dnll, windows=8, nonfinite=1)
    result = iqs.disclose(iqs.load_arm(arm), "int8", FAST)
    assert not result["passed"] and result["criteria"][0]["name"] == "C0 finite"
    assert not iqs.disclose(iqs.load_arm(arm), None, FAST)["passed"]


def test_policy_overrides_keep_their_units_and_domains() -> None:
    # DR-750
    assert iqs.policy_with(["resamples=500"]).resamples == 500
    for bad in ("confidence=0", "confidence=1", "block=0", "resamples=1.5", "resamples=0", "min_units=0",
                "mean_kl=nan", "kappa=-1", "clip_kl=0", "mean_kl=abc"):
        with pytest.raises(iqs.Unusable):
            iqs.policy_with([bad])


@pytest.mark.parametrize("key", [(-1, 0, 1), (0, -2, 1), (0, 1, -1), (0, 0, 0), (2**63, 0, 1)])
def test_row_coordinate_domain(key):
    with pytest.raises(iqs.Unusable, match="domain"):
        iqs.check_rows(Path("test"), {"rows": 1}, np.array([[*key, 0., 1., 0., 0.]]))
