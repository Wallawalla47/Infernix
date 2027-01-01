"""The two-level expert-tier replay (tools/expert_cache_replay/host_tier.py, memory track R0):
trace format, the decayed-LFU key and prefill clock, and the tier semantics on synthetic traces."""

from __future__ import annotations

import math
import struct

import numpy as np
import pytest

from tools.expert_cache_replay import host_tier as ht


def _record(kind, rows, width, tokens, budget, position, lanes, live, routes, frames=0):
    columns = rows * width
    out = struct.pack('<8I', kind, columns, rows, width, tokens, budget, position, frames)
    out += struct.pack(f'<{rows}i', *lanes)
    out += bytes(live) + bytes((-columns) % 4)
    out += np.asarray(routes, np.int32).tobytes()
    return out


def _small_trace(path, expert):
    rounds = [ht.Round(ht.DECODE, 1, 1, 1, 1, ht.UNKNOWN_POSITION, np.zeros(1, np.int32), np.ones(1, bool),
                       np.full((1, 1, 1), expert, np.int32))]
    ht.write_trace(path, {'layers': 1, 'experts': 3, 'top_k': 1}, rounds)


def test_use_counts_mask_unrouted_entries_and_a_replaced_trace_is_read_again(tmp_path):
    # DR-369: layer 1's -1 (no expert routed) must not become layer 0's last expert once the offset is added.
    live = np.ones(1, bool)
    routes = np.array([[[1]], [[-1]]], np.int32)  # [layers=2, columns=1, top_k=1]
    r = ht.Round(ht.DECODE, 1, 1, 1, 1, ht.UNKNOWN_POSITION, np.zeros(1, np.int32), live, routes)
    counts = ht.use_counts([ht.Trace({}, [r])], 6, 3)
    assert counts.tolist() == [0, 1, 0, 0, 0, 0]
    r.routes[0, 0, 0] = 3
    with pytest.raises(ValueError, match='outside'):
        ht.use_counts([ht.Trace({}, [r])], 6, 3)
    # DR-381: the same path with other contents is parsed again by the sweep's cached loader.
    path = tmp_path / 't.bin'
    _small_trace(path, 1)
    assert ht._load((str(path),))[0].rounds[0].routes[0, 0, 0] == 1
    _small_trace(path, 2)
    assert ht._load((str(path),))[0].rounds[0].routes[0, 0, 0] == 2


def test_parser_reads_the_engine_record_layout(tmp_path):
    # route_trace.h: 64-byte header (version 3), rounds with lanes, a padded live mask,
    # [layers][top_k * columns] routes and the round's pool frame count, payload-free graphs, and (DR-855)
    # payload-free Phase records that mark the rounds after them.
    header = struct.pack('<8s14I', b'NRTRACE1', 3, 2, 8, 2, 5, 4, 2, 2, 1, 0, 3, 0, 0, 0)
    prefill = [[[0, 1], [2, 3], [4, 5]], [[6, 7], [0, 2], [1, 3]]]
    verify = [[[7, 6], [5, 4], [3, 2], [1, 0]], [[0, 7], [1, 6], [2, 5], [3, 4]]]
    data = header
    data += struct.pack('<8I', ht.PHASE, ht.WARMUP, 4, 0, 0, 0, 0, 0)  # test 4's warm-ups
    data += _record(0, 1, 3, 3, 16, 0, [1], [1, 1, 1], prefill, frames=8340)
    data += struct.pack('<8I', 4, 1, 2, 2, 0, 5, 0x40000000, 4)  # graph: verify, batch 2, width 2
    data += struct.pack('<8I', ht.PHASE, ht.MEASURED, 4, 0, 0, 0, 0, 0)
    data += _record(3, 2, 2, 2, 1, ht.UNKNOWN_POSITION, [1, 0], [1, 1, 1, 0], verify, frames=8321)
    path = tmp_path / 'trace.bin'
    path.write_bytes(data)

    trace = ht.read_trace(path)
    assert trace.header['frames'] == 5 and trace.header['lanes'] == 2 and trace.header['prefill_chunk'] == 3
    assert len(trace.rounds) == 2 and len(trace.graphs) == 1
    first, second = trace.rounds
    assert first.kind == ht.PREFILL and first.position == 0 and list(first.lanes) == [1]
    assert first.routes.shape == (2, 3, 2) and first.routes[1, 2].tolist() == [1, 3]
    assert second.kind == ht.VERIFY and second.rows == 2 and second.width == 2 and second.tokens == 2
    assert second.live.tolist() == [True, True, True, False]
    assert second.routes[0, 3].tolist() == [1, 0]
    assert first.frames == 8340 and second.frames == 8321
    assert not trace.header['graph_slots_complete']
    g = trace.graphs[0]
    assert (g['family'], g['batch'], g['width']) == (1, 2, 2)
    assert g['free_before'] == 5 << 32 and g['free_after'] == 0x40000000 | 4 << 32
    assert trace.phases == [(0, ht.WARMUP, 4), (1, ht.MEASURED, 4)]
    assert (first.phase, first.test, second.phase, second.test) == (ht.WARMUP, 4, ht.MEASURED, 4)


def test_marked_phases_decide_the_scored_rounds(tmp_path):
    # DR-855: a benchmark's trace scores its measured rounds only, whatever --warmup-tokens says; the writer emits the
    # Phase records the reader assigns back.
    from tools.expert_cache_replay import replay as rp
    rounds = []
    for phase in (ht.PRIME, ht.WARMUP, ht.MEASURED):
        r = ht.Round(ht.DECODE, 1, 1, 1, 1, ht.UNKNOWN_POSITION, np.zeros(1, np.int32), np.ones(1, bool),
                     np.zeros((1, 1, 1), np.int32), phase=phase, test=0)
        rounds.append(r)
    path = tmp_path / 'phased.bin'
    ht.write_trace(path, {'layers': 1, 'experts': 3, 'top_k': 1}, rounds)
    trace = ht.read_trace(path)
    assert [r.phase for r in trace.rounds] == [ht.PRIME, ht.WARMUP, ht.MEASURED]
    assert [rp.round_scored(trace, r, 0, 0) for r in trace.rounds] == [False, False, True]
    unmarked = ht.Trace(trace.header, [ht.Round(**{**r.__dict__, 'phase': -1, 'test': -1}) for r in trace.rounds])
    assert [rp.round_scored(unmarked, r, seen, 1) for seen, r in enumerate(unmarked.rounds)] == [False, True, True]


def test_writer_round_trips(tmp_path):
    trace = ht.synthetic_trace(layers=3, experts=16, top_k=2, requests=2, prompt=20, decode=6, chunk=8,
                               verify_width=3, seed=4)
    path = tmp_path / 'synthetic.bin'
    ht.write_trace(path, trace.header, trace.rounds)
    again = ht.read_trace(path)
    assert len(again.rounds) == len(trace.rounds)
    for a, b in zip(trace.rounds, again.rounds):
        assert (a.kind, a.rows, a.width, a.tokens, a.budget, a.position) == \
               (b.kind, b.rows, b.width, b.tokens, b.budget, b.position)
        assert np.array_equal(a.live, b.live) and np.array_equal(a.routes, b.routes)


def test_decayed_lfu_key_ranks_like_the_naive_score():
    rng = np.random.default_rng(7)
    header = {'layers': 1, 'experts': 12, 'top_k': 2}
    h = 16.0
    sim = ht.TierSim(header, vram=0, ram_slots=400, policy='lfu:16', prior='none')
    uses = []  # (time, key, weight)
    for _ in range(300):
        sim.t += float(rng.integers(0, 4))
        keys = np.unique(rng.integers(0, 12, size=3))
        weights = rng.choice([1.0, 0.25, 16 / 1024], size=keys.size)
        sim._ram_use(keys, weights)
        uses.extend((sim.t, int(k), float(w)) for k, w in zip(keys, weights))
        naive = np.zeros(12)
        for t_use, k, w in uses:
            naive[k] += w * 2.0 ** (-(sim.t - t_use) / h)
        used = naive > 0
        assert np.allclose(np.exp2(sim.rank[used] - sim.t / h), naive[used], rtol=1e-9)
        order_key = np.lexsort((np.arange(12)[used], sim.rank[used]))
        order_naive = np.lexsort((np.arange(12)[used], naive[used]))
        assert np.array_equal(order_key, order_naive)


def test_a_prefill_chunk_advances_the_clock_by_at_most_sixteen_tokens():
    header = {'layers': 1, 'experts': 8, 'top_k': 1}
    sim = ht.TierSim(header, vram=0, ram_slots=400, policy='lfu:64', prior='none', reserve=False)
    routes = np.zeros((1, 1024, 1), np.int32)  # expert 0 in every column of a 1,024-token chunk
    sim.step(ht.Round(ht.PREFILL, 1, 1024, 1024, 16, 0, np.zeros(1, np.int32), np.ones(1024, bool), routes))
    assert sim.t == 16.0
    # The chunk weighs as 16 decode uses at the chunk's time.
    assert math.isclose(2.0 ** (sim.rank[0] - sim.t / 64.0), 16.0, rel_tol=1e-12)


def test_full_mode_never_reads_the_ssd():
    trace = ht.synthetic_trace(seed=1)
    sim = ht.TierSim(trace.header, vram=100, ram_slots=None, prior='none')
    sim.run(trace.rounds)
    total = sim.summary()['total']
    assert total['ssd_reads'] == 0 and total['promotions'] > 0 and total['vram_hit_live'] > 0.2


def test_link_charged_speed_pays_for_promotions_and_misses():
    # Review 2026-10-24 §7.2: a policy's promotion copies are charged to the x8 link and its decode misses
    # to their service, so more hits bought with more copies are not free.
    trace = ht.synthetic_trace(seed=3)
    sim = ht.TierSim(trace.header, vram=100, ram_slots=None, prior='none')
    sim.run(trace.rounds)
    s = sim.summary()['total']
    assert s['promotions_per_token'] == pytest.approx(s['promotions'] / s['generated_tokens'])
    assert 0.0 <= s['decode_vram_misses_per_token']
    base = ht.link_charged_speed(s, t0_ms=10.0, cost_ms=0.65, miss_ms=0.0, link_gbs=1e12)
    assert base == pytest.approx(1000.0 / (10.0 + s['reads_per_token'] * 0.65))
    copies = dict(s, promotions_per_token=s['promotions_per_token'] + 10.0)
    slower = ht.link_charged_speed(copies, t0_ms=10.0, cost_ms=0.65, miss_ms=0.0, link_gbs=27.5)
    expected_ms = 1000.0 / base + 10.0 * ht.RECORD_BYTES / 27.5e9 * 1e3 + s['promotions_per_token'] * ht.RECORD_BYTES / 27.5e9 * 1e3
    assert slower == pytest.approx(1000.0 / expected_ms)


def test_adaptive_vram_policy_parses_basalts_rules():
    assert ht.parse_vram_policy('lfru') is None
    assert ht.parse_vram_policy('adaptive') == (0.85, 1.0, 1.0, 96)
    assert ht.parse_vram_policy('adaptive:0.9,3') == (0.9, 3.0, 1.0, 96)
    for bad in ('adaptive:1.5', 'adaptive:0.8,1,1,0', 'adaptive:1,2,3,4,5', 'belady'):
        with pytest.raises(ValueError):
            ht.parse_vram_policy(bad)


def test_adaptive_vram_policy_stays_within_its_frames_and_swap_cap():
    # Basalt's adaptive tier (candidates D12) on a topic-switching trace: the frames hold at most V
    # experts, a round admits at most its cap (4 x SWAPS after a backlog), full mode reads no SSD, and
    # the decayed counts still find the live experts.
    trace = ht.synthetic_trace(layers=4, experts=64, top_k=4, requests=6, prompt=96, decode=128, chunk=32,
                               topics=3, seed=7)
    swaps = 3
    sim = ht.TierSim(trace.header, vram=48, ram_slots=None, prior='none', vram_policy=f'adaptive:0.85,2,1.5,{swaps}')

    def event(name):
        return sum(m.events[name] for m in sim.metrics)

    starts = sum(1 for r in trace.rounds if r.kind == ht.PREFILL and r.position == 0)
    sim.half_of_request = lambda q: 0 if q < (starts + 1) // 2 else 1
    for r in trace.rounds:
        before = event('promotions')
        sim.step(r)
        assert sim.v_n <= 48
        assert event('promotions') - before <= 4 * swaps
    total = sim.summary()['total']
    assert total['ssd_reads'] == 0 and total['promotions'] > 0 and total['vram_hit_live'] > 0.2
    assert event('adaptive_swaps') > 0
    assert event('adaptive_swaps') + event('adaptive_admissions') == event('promotions')


def test_prompt_seeding_credits_the_prompt_and_promotes_within_its_budget():
    # The engine's seed_prompt (design §17 H8): at a prompt's end its routed experts gain credit in
    # proportion to their uses; with a budget the best credited misses are promoted, which on prompts
    # that predict their answers' topic raises the first decode tokens' VRAM hit rate.
    trace = ht.synthetic_trace(layers=4, experts=64, top_k=4, requests=6, prompt=192, decode=128, chunk=64,
                               topics=3, seed=5)
    for r in trace.rounds:
        if r.kind == ht.PREFILL:
            r.budget = 0  # the engine's wide prefill calls promote nothing

    def run(seed):
        sim = ht.TierSim(trace.header, vram=48, ram_slots=None, prior='none', vram_budget='recorded',
                         prompt_seed=seed)
        sim.run(trace.rounds)
        return sim.summary()['total']

    plain, credit, promoted = run(None), run((64.0, 0, 0)), run((64.0, 8, 0))
    assert plain['prompt_seeds'] == 0 and credit['prompt_seeds'] == 6 and promoted['prompt_seeds'] == 6
    assert credit['prompt_seed_promotions'] == 0 and 0 < promoted['prompt_seed_promotions'] <= 6 * 4 * 8
    assert promoted['early_vram_hit_live'] > plain['early_vram_hit_live']
    assert promoted['early_live_keys'] == plain['early_live_keys'] > 0


def test_prompt_seeding_counts_only_the_window():
    header = {'layers': 1, 'experts': 8, 'top_k': 1}
    routes = np.array([[[0], [0], [1], [2]]], np.int32)  # positions 0-3 route to experts 0, 0, 1, 2
    prompt = ht.Round(ht.PREFILL, 1, 4, 4, 16, 0, np.zeros(1, np.int32), np.ones(4, bool), routes)
    decode = ht.Round(ht.DECODE, 1, 1, 1, 1, ht.UNKNOWN_POSITION, np.zeros(1, np.int32), np.ones(1, bool),
                      np.array([[[3]]], np.int32))
    sim = ht.TierSim(header, vram=4, ram_slots=None, prior='none', prompt_seed=(8.0, 0, 2))
    sim.run([prompt, decode])
    # The prefill chunk adds one use per distinct expert; the window of the last two positions credits
    # experts 1 and 2 with 8 x 1/2 each and expert 0 with nothing.
    assert sim.v_count[0] == 1.0 and sim.v_count[1] == 5.0 and sim.v_count[2] == 5.0


def _covering(header, rounds, allowance):
    n = header['layers'] * header['experts']
    vram = 120
    sim = ht.TierSim(header, vram=vram, ram_slots=n - vram + ht.RAM_EXTRA_SLOTS, policy='lfu:32',
                     prior='spread', demotion_allowance=allowance)
    sim.run(rounds)
    return sim.summary()['total']


def test_decode_in_tiers_that_hold_every_expert_never_reads_the_ssd():
    # V + H_res = N (plan section 4.1, "tier, no steady-state SSD"): each decode promotion swaps an
    # expert between RAM and VRAM through the demotion list, so none leaves both tiers; without
    # demotion allowance the admissions wait instead of dropping a victim (plan section 4.8, T6).
    trace = ht.synthetic_trace(requests=4, decode=160, seed=2)
    decode = [r for r in trace.rounds if r.kind == ht.DECODE]
    with_demotions = _covering(trace.header, decode, ht.DECODE_DEMOTION_ALLOWANCE)
    assert with_demotions['ssd_reads'] == 0 and with_demotions['vram_drops'] == 0
    assert with_demotions['demotions'] > 0 and with_demotions['promotions'] > 0
    without = _covering(trace.header, decode, 0)
    assert without['ssd_reads'] == 0 and without['vram_drops'] == 0 and without['demotions'] == 0
    assert without['deferred_admissions'] > 0


def test_exclusive_tiers_beat_an_inclusive_ram_tier_when_ram_is_short():
    trace = ht.synthetic_trace(layers=6, experts=96, top_k=4, requests=6, prompt=96, decode=160, chunk=48,
                               topics=3, seed=3)
    n = 6 * 96
    reads = {}
    for mode in ('exclusive', 'inclusive'):
        sim = ht.TierSim(trace.header, vram=150, ram_slots=150 + ht.RAM_EXTRA_SLOTS, policy='lfu:32', mode=mode,
                         prior='spread')
        sim.run(trace.rounds)
        reads[mode] = sim.summary()['total']['ssd_reads']
    assert n > 300 and reads['exclusive'] < reads['inclusive']


def test_the_prompt_landing_reserve_keeps_a_chunks_cold_experts_for_the_next():
    # Two chunks of one prompt route the same cold experts. Without the reserve only the last 128
    # ring landings survive to the boundary; the reserve keeps min(1024, H_res / 8) more.
    layers, experts = 4, 512
    rng = np.random.default_rng(5)
    routes = np.stack([np.stack([rng.permutation(experts)[:8] for _ in range(256)]) for _ in range(layers)])
    rounds = [ht.Round(ht.PREFILL, 1, 256, 256, 16, pos, np.zeros(1, np.int32), np.ones(256, bool),
                       routes.astype(np.int32)) for pos in (0, 256)]
    header = {'layers': layers, 'experts': experts, 'top_k': 8}
    second = {}
    for reserve in (False, True):
        sim = ht.TierSim(header, vram=64, ram_slots=1600 + ht.RAM_EXTRA_SLOTS, policy='lfu:64', prior='none',
                         reserve=reserve)
        sim.step(rounds[0])
        before = sim.metrics[0].by_kind[ht.PREFILL]['ssd_reads']
        sim.step(rounds[1])
        second[reserve] = sim.metrics[0].by_kind[ht.PREFILL]['ssd_reads'] - before
    assert second[True] + 150 < second[False]


def test_ram_slots_follow_the_record_size():
    assert ht.ram_slots_for_mib(43000) == 16308
    assert ht.ram_slots_for_mib(29000) == 10998
    assert ht.ram_slots_for_mib(13000) == 4930


def test_policy_choice_keeps_decayed_lfu_unless_another_reads_five_percent_less():
    keep = ht.policy_verdict({'lfu:64': 100, 'lfu:8': 98, 'lru': 94, 'clock': 99})
    assert keep['policy'] == 'lfu:8' and not keep['deviation']
    switch = ht.policy_verdict({'lfu:64': 100, 'lru': 95, 'clock': 97})
    assert switch['policy'] == 'lru' and switch['deviation']
    assert not ht.policy_verdict({'lfu:64': 0, 'lru': 0})['deviation']


def test_profile_priors_keep_their_identity_geometry_and_the_decode_denominator(tmp_path, capsys):
    # DR-761, DR-762, DR-763
    import json
    measured = ht.synthetic_trace(layers=2, experts=8, top_k=2, requests=2, prompt=16, decode=12, chunk=8, seed=1)
    measured.header['frames'] = 6
    profile_a = ht.synthetic_trace(layers=2, experts=8, top_k=2, requests=1, prompt=8, decode=8, chunk=8, seed=2)
    profile_b = ht.synthetic_trace(layers=2, experts=8, top_k=2, requests=1, prompt=8, decode=8, chunk=8, seed=3)
    wrong = ht.synthetic_trace(layers=2, experts=4, top_k=2, requests=1, prompt=8, decode=8, chunk=8, seed=4)
    paths = {}
    for name, trace in (("m", measured), ("a", profile_a), ("b", profile_b), ("w", wrong)):
        paths[name] = tmp_path / f"{name}.bin"
        ht.write_trace(paths[name], trace.header, trace.rounds)
    out = tmp_path / "out.json"
    base = [str(paths["m"]), "--vram", "6", "--ram-slots", "4", "--policies", "lfu:8,lru", "--json", str(out)]
    assert ht.main([*base, "--priors", f"profile:{paths['a']},profile:{paths['b']}"]) == 0
    report = json.loads(out.read_text())
    assert {r["config"]["prior_id"] for r in report["results"]} == {f"profile:{paths['a']}", f"profile:{paths['b']}"}
    assert {o["prior"] for o in report["overall"]} == {f"profile:{paths['a']}", f"profile:{paths['b']}"}
    assert all(o["vram_policy"] == "lfru" for o in report["overall"] + report["verdicts"])
    with pytest.raises(SystemExit, match="layers"):
        ht.main([*base, "--priors", f"profile:{paths['w']}"])
    # A forced token's own misses are not in the decode misses, so its token is not in their denominator.
    metrics = ht.Metrics()
    metrics.by_kind[ht.DECODE].update(tokens=10, live_keys=20, live_vram_hits=10)
    metrics.by_kind[ht.FORCED].update(tokens=30)
    summary = metrics.summary()
    assert summary["decode_tokens"] == 10 and summary["decode_vram_misses_per_token"] == pytest.approx(1.0)


def test_complete_graph_slots(tmp_path):
    path = tmp_path / "trace.bin"
    slots = [1, 6, 12, 7, 4, 5, 22, 23]
    records = b"".join(struct.pack("<8I", 4, family, 2, 4, 40, 0, 30, 0) for family in slots)
    path.write_bytes(struct.pack("<8s14I", b"NRTRACE1", 4, 2, 8, 2, 5, 4, 2, 2, 1, 0, 3, 0, 0, 0) + records)
    trace = ht.read_trace(path)
    assert trace.header["graph_slots_complete"]
    assert [g["name"] for g in trace.graphs] == [
        "verify", "commit", "packed verify", "packed commit", "DFlash2 proposal",
        "DFlash2 context", "cut packed verify", "cut screened packed verify"]
