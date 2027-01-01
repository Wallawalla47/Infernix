"""The calibrated expert order generator (tools/expert_cache_replay/calibrated_order.py, candidates §23 NU-43) on
synthetic route traces: requests split per lane and normalized per request, only rounds of at most --max-columns
columns counted, the arms mixed by weight, ties to the lower expert id; the C++ table it writes reads back, its
saved state follows expert_cache::calibrated_order_state, and the committed 122B table is empty or a valid one. The
collection driver's task set loads from the repository's fixtures."""

from __future__ import annotations

import numpy as np
import pytest

from tools.expert_cache_replay import calibrated_order as co
from tools.expert_cache_replay import collect_traces as ct
from tools.expert_cache_replay import host_tier as ht

LAYERS, EXPERTS, TOP_K = 2, 6, 2
HEADER = {'layers': LAYERS, 'experts': EXPERTS, 'top_k': TOP_K, 'frames': 0, 'lanes': 1, 'max_columns': 128,
          'max_width': 1, 'prefill_chunk': 128}


def _round(kind, width, experts, position=ht.UNKNOWN_POSITION, lane=0):
    """One row of `width` columns, every column routing `experts` (TOP_K ids) in every layer."""
    routes = np.tile(np.asarray(experts, np.int32), (LAYERS, width, 1))
    return ht.Round(kind, 1, width, width, 0, position, np.array([lane], np.int32), np.ones(width, bool), routes)


def _request(prompt, prompt_experts, decode, decode_experts, lane=0):
    rounds = [_round(ht.PREFILL, prompt, prompt_experts, position=0, lane=lane)]
    rounds += [_round(ht.DECODE, 1, decode_experts, lane=lane) for _ in range(decode)]
    return rounds


SOURCE = {'artifact': 'model.infernix', 'size': 1, 'head_sha256': '0' * 64}


def _trace(tmp_path, name, rounds, source=SOURCE):
    """A trace and, unless `source` is None, the checkpoint record collect_traces writes beside it."""
    path = tmp_path / name
    ht.write_trace(path, HEADER, rounds)
    if source is not None:
        co.source_path(path).write_text(__import__('json').dumps(source), encoding='utf-8')
    return path


def test_requests_weigh_equally_and_wide_rounds_are_not_counted(tmp_path):
    # A long request decodes on experts 4, 5; a short one on 1, 2. Their 100-column prompts route 0, 3, which the
    # 64-column limit leaves out. Normalized per request, the four decode experts tie and rank by id.
    path = _trace(tmp_path, 'plain.bin', _request(100, [0, 3], 200, [4, 5]) + _request(100, [0, 3], 2, [1, 2]))
    counts, rounds, columns = co.request_counts(path, 64)
    assert len(counts) == 2 and rounds == 202 and columns == 202
    order, score, shape, counted, used = co.calibrated_order({'plain': [path], 'mtp': [], 'dflash': []},
                                                             dict(zip(co.ARMS, co.DEFAULT_WEIGHTS)))
    assert shape == (LAYERS, EXPERTS, TOP_K) and used == {'plain': 1.0} and counted['plain'].requests == 2
    assert order.tolist() == [[1, 2, 4, 5, 0, 3]] * LAYERS
    np.testing.assert_allclose(score[0], [0, 0.25, 0.25, 0, 0.25, 0.25])
    # Without the limit the prompts count too: 0 and 3 lead (each request routes them in 100 of its columns).
    wide, _, _, _, _ = co.calibrated_order({'plain': [path], 'mtp': [], 'dflash': []},
                                           dict(zip(co.ARMS, co.DEFAULT_WEIGHTS)), max_columns=1000)
    assert wide[0][:2].tolist() == [0, 3]


def test_a_prefill_after_decoding_starts_the_next_request_on_its_lane(tmp_path):
    # Two requests whose second prompt does not start at position 0 (a reused prefix): still two requests.
    rounds = _request(8, [0, 1], 3, [2, 3])
    rounds += [_round(ht.PREFILL, 8, [0, 1], position=64)] + [_round(ht.DECODE, 1, [4, 5])]
    counts, _, _ = co.request_counts(_trace(tmp_path, 't.bin', rounds), 64)
    assert len(counts) == 2
    assert counts[1][0].tolist() == [8, 8, 0, 0, 1, 1]


def test_columns_a_layer_routed_no_expert_for_are_not_counted(tmp_path):
    # A prefill chunk's last layer routes only the column whose output is read: the others carry -1.
    prompt = _round(ht.PREFILL, 4, [0, 1], position=0)
    prompt.routes[LAYERS - 1, :3, :] = -1
    counts, _, columns = co.request_counts(_trace(tmp_path, 't.bin', [prompt, _round(ht.DECODE, 1, [2, 3])]), 64)
    assert columns == 5
    assert counts[0][0].tolist() == [4, 4, 1, 1, 0, 0] and counts[0][LAYERS - 1].tolist() == [1, 1, 1, 1, 0, 0]
    damaged = _round(ht.DECODE, 1, [2, 3])
    damaged.routes[0, 0, 0] = EXPERTS
    with pytest.raises(ValueError, match='outside'):
        co.request_counts(_trace(tmp_path, 'bad.bin', [prompt, damaged]), 64)


def test_the_servers_warm_up_requests_before_the_listed_ones_are_not_counted(tmp_path):
    # infernix-serve's warm-up (one request, then one a lane: two at one lane) routes 4, 5; the two requests
    # collect_traces sent route 0, 1 and 2, 3. Its requests.jsonl beside the trace lists those two.
    warm = _request(4, [4, 5], 3, [4, 5]) + _request(4, [4, 5], 31, [4, 5])
    path = _trace(tmp_path, 'plain.bin', warm + _request(4, [0, 1], 6, [0, 1]) + _request(4, [2, 3], 2, [2, 3]))
    (tmp_path / 'plain.requests.jsonl').write_text('{"index": 0}\n{"index": 1}\n', encoding='utf-8')
    order, score, _, counted, _ = co.calibrated_order({'plain': [path], 'mtp': [], 'dflash': []},
                                                      dict(zip(co.ARMS, co.DEFAULT_WEIGHTS)))
    assert counted['plain'].requests == 2 and counted['plain'].warmup == 2 and counted['plain'].rounds == 10
    np.testing.assert_allclose(score[0], [0.25, 0.25, 0.25, 0.25, 0, 0])
    assert 'requests (0 without a counted round, 2 warm-up not counted)' in co.format_table(
        order, (LAYERS, EXPERTS, TOP_K), counted, {'plain': 1.0}, 64, generated='test')
    # A list that does not match the requests after the warm-up is refused.
    (tmp_path / 'plain.requests.jsonl').write_text('{"index": 0}\n', encoding='utf-8')
    with pytest.raises(ValueError, match='requests.jsonl lists 1'):
        co.calibrated_order({'plain': [path], 'mtp': [], 'dflash': []}, dict(zip(co.ARMS, co.DEFAULT_WEIGHTS)))


def test_arms_mix_by_weight_renormalized_over_the_arms_given(tmp_path):
    plain = _trace(tmp_path, 'plain.bin', _request(4, [0, 1], 4, [0, 1]))
    mtp = _trace(tmp_path, 'mtp.bin', _request(4, [2, 3], 4, [2, 3]))
    order, score, _, _, used = co.calibrated_order({'plain': [plain], 'mtp': [mtp], 'dflash': []},
                                                   dict(zip(co.ARMS, co.DEFAULT_WEIGHTS)))
    assert used == pytest.approx({'plain': 2 / 3, 'mtp': 1 / 3})
    assert order[0].tolist() == [0, 1, 2, 3, 4, 5]
    swapped, _, _, _, _ = co.calibrated_order({'plain': [plain], 'mtp': [mtp], 'dflash': []},
                                              {'plain': 0.25, 'mtp': 0.5, 'dflash': 0.25})
    assert swapped[0].tolist() == [2, 3, 0, 1, 4, 5]


def test_traces_of_another_shape_are_refused(tmp_path):
    plain = _trace(tmp_path, 'plain.bin', _request(4, [0, 1], 4, [0, 1]))
    other = tmp_path / 'other.bin'
    ht.write_trace(other, dict(HEADER, experts=8), _request(4, [0, 1], 4, [0, 1]))
    with pytest.raises(ValueError, match='other traces'):
        co.calibrated_order({'plain': [plain], 'mtp': [other], 'dflash': []}, dict(zip(co.ARMS, co.DEFAULT_WEIGHTS)))
    with pytest.raises(ValueError, match='other traces'):
        co.calibrated_order({'plain': [plain], 'mtp': [], 'dflash': []}, dict(zip(co.ARMS, co.DEFAULT_WEIGHTS)),
                            expect=(48, 256, 8))


def test_the_table_reads_back_and_its_state_is_the_engines(tmp_path):
    plain = _trace(tmp_path, 'plain.bin', _request(4, [0, 1], 6, [5, 2]) + _request(4, [0, 1], 6, [5, 3]))
    order, _, shape, counted, used = co.calibrated_order({'plain': [plain], 'mtp': [], 'dflash': []},
                                                         dict(zip(co.ARMS, co.DEFAULT_WEIGHTS)))
    table = tmp_path / 'calibrated_order.inc'
    table.write_text(co.format_table(order, shape, counted, used, 64, generated='test'), encoding='utf-8')
    text = table.read_text(encoding='utf-8')
    assert 'constexpr std::uint32_t kTableLayers  = 2;' in text and 'kTable{{' in text and text.rstrip().endswith('}};')
    read_shape, read_order = co.read_table(table)
    assert read_shape == shape and (read_order == order).all()
    # expert_cache::calibrated_order_state: counts are the ranks reversed, the ranking interleaves the layers (the
    # C++ test's small order: layer 0 ranks 2, 0, 3, 1; layer 1 ranks 1, 3, 0, 2).
    counts, ranked = co.order_state(np.array([[2, 0, 3, 1], [1, 3, 0, 2]]))
    assert counts.tolist() == [3, 1, 4, 2, 2, 4, 1, 3]
    assert ranked.tolist() == [2, 5, 0, 7, 3, 4, 1, 6]


def test_the_committed_122b_table_is_empty_or_valid():
    table = co.read_table()
    if table is not None:
        shape, order = table
        assert shape == (48, 256, 8) and order.shape == (48, 256)


def test_the_committed_35b_table_is_valid_and_names_its_reader():
    # read_table refuses a row that is not a permutation of the layer's experts.
    table = co.REPOSITORY / 'src' / 'models' / 'qwen4' / 'program' / 'calibrated_order_35b.inc'
    shape, order = co.read_table(table)
    assert shape == (40, 256, 8) and order.shape == (40, 256)
    assert '// models/qwen4/program/calibrated_order.h (do not edit' in table.read_text(encoding='utf-8')
    assert co.reader_of(table) == 'models/qwen4/program/calibrated_order.h'
    assert co.reader_of(co.TABLE_122B) == 'models/qwen3_5/program/calibrated_order.h'


def test_a_table_whose_row_repeats_an_expert_is_refused(tmp_path):
    path = tmp_path / 'bad.inc'
    path.write_text('constexpr std::uint32_t kTableLayers  = 1;\nconstexpr std::uint32_t kTableExperts = 3;\n'
                    'constexpr std::uint32_t kTableTopK    = 1;\nconstexpr std::array<std::uint16_t, 3> kTable{{\n'
                    '    0, 0, 2,\n}};\n', encoding='utf-8')
    with pytest.raises(ValueError, match='permutation'):
        co.read_table(path)


def test_a_truncated_tail_is_refused_whether_or_not_its_round_is_counted(tmp_path):
    # RX-496: the routes of a round wider than --max-columns are seeked over; the missing bytes must still be caught.
    path = _trace(tmp_path, 't.bin', [_round(ht.PREFILL, 2, [0, 1], position=0)])
    path.write_bytes(path.read_bytes()[:-4])
    for limit in (1, 2):
        with pytest.raises(ValueError, match='truncated'):
            list(co.iter_rounds(path, limit))


def test_nonfinite_weights_and_overflowing_weight_sums(tmp_path):
    # RX-508: an infinite weight is refused, and finite weights whose sum overflows still normalize.
    plain = _trace(tmp_path, 'plain.bin', _request(4, [0, 1], 4, [0, 1]))
    mtp = _trace(tmp_path, 'mtp.bin', _request(4, [2, 3], 4, [2, 3]))
    arms = {'plain': [plain], 'mtp': [mtp], 'dflash': []}
    for bad in (float('inf'), float('nan'), -1.0):
        with pytest.raises(ValueError, match='finite and nonnegative'):
            co.calibrated_order(arms, {'plain': bad, 'mtp': 0.5, 'dflash': 0.0})
    _, score, _, _, used = co.calibrated_order(arms, {'plain': 1e308, 'mtp': 1e308, 'dflash': 0.0})
    assert used == pytest.approx({'plain': 0.5, 'mtp': 0.5}) and np.isfinite(score).all()
    with pytest.raises(SystemExit, match='finite|nonnegative'):
        co.main(['--plain', str(plain), '--weights', 'inf,0.25,0.25', '--out', str(tmp_path / 'o.inc')])


def test_a_negative_expert_id_in_a_saved_table_is_refused(tmp_path):
    # RX-509: [0, -1] must not read as [0, 1].
    path = tmp_path / 'neg.inc'
    path.write_text('constexpr std::uint32_t kTableLayers  = 1;\nconstexpr std::uint32_t kTableExperts = 2;\n'
                    'constexpr std::uint32_t kTableTopK    = 1;\nconstexpr std::array<std::uint16_t, 2> kTable{{\n'
                    '    0, -1,\n}};\n', encoding='utf-8')
    with pytest.raises(ValueError, match='permutation'):
        co.read_table(path)


def test_one_trace_is_not_two_arms_and_outputs_do_not_alias(tmp_path):
    # DR-392: the same trace as plain and MTP; DR-391: the table and the JSON report at one path.
    plain = _trace(tmp_path, 'plain.bin', _request(4, [0, 1], 4, [0, 1]))
    with pytest.raises(ValueError, match='each trace is one arm'):
        co.calibrated_order({'plain': [plain], 'mtp': [plain], 'dflash': []}, dict(zip(co.ARMS, co.DEFAULT_WEIGHTS)))
    out = tmp_path / 'order.inc'
    with pytest.raises(SystemExit, match='same file'):
        co.main(['--plain', str(plain), '--out', str(out), '--json', str(out)])
    with pytest.raises(SystemExit, match='same file'):
        co.main(['--plain', str(plain), '--out', str(plain)])
    assert not out.exists()


class _FakeServe:
    """A stand-in child: writes `trace_rounds` (None: nothing) when started, exits when stopped."""
    def __init__(self, trace, rounds):
        self.returncode = None
        if rounds is not None:
            ht.write_trace(trace, HEADER, rounds)

    def poll(self):
        return None


def _run_arm(monkeypatch, tmp_path, rounds, port=8090):
    import argparse
    trace = tmp_path / 'plain.bin'
    monkeypatch.setattr(ct.subprocess, 'Popen', lambda command, **kw: _FakeServe(trace, rounds))
    monkeypatch.setattr(ct, 'wait_ready', lambda process, port: None)
    monkeypatch.setattr(ct, 'stop', lambda process: None)
    monkeypatch.setattr(ct, 'send', lambda port, body, seed: {'usage': {}, 'choices': [{}]})
    artifact = tmp_path / 'model.infernix'
    artifact.write_bytes(b'checkpoint')
    args = argparse.Namespace(out=tmp_path, serve='serve', artifact=artifact, port=port, serve_flags='', seed=1)
    ct.run_arm(args, 'plain', [], [('t', 'code', {})])


def test_collection_refuses_stale_graph_only_and_truncated_traces(monkeypatch, tmp_path):
    # RX-639: an old trace on disk is not this run's; DR-389: graph records alone are no execution rounds.
    stale = _trace(tmp_path, 'plain.bin', _request(4, [0, 1], 2, [0, 1]))
    with pytest.raises(RuntimeError, match='no trace was written'):
        _run_arm(monkeypatch, tmp_path, None)
    assert not stale.exists()
    graph_only = _round(ht.DECODE, 1, [0, 1])
    graph_only.kind = ht.GRAPH
    import struct
    path = tmp_path / 'plain.bin'
    monkeypatch.setattr(ct.subprocess, 'Popen', lambda command, **kw: _write_graph_only(path))
    monkeypatch.setattr(ct, 'wait_ready', lambda process, port: None)
    monkeypatch.setattr(ct, 'stop', lambda process: None)
    monkeypatch.setattr(ct, 'send', lambda port, body, seed: {'usage': {}, 'choices': [{}]})
    import argparse
    args = argparse.Namespace(out=tmp_path, serve='serve', artifact=tmp_path / 'model.infernix', port=8090, serve_flags='',
                              seed=1)
    with pytest.raises(RuntimeError, match='no rounds were traced'):
        ct.run_arm(args, 'plain', [], [('t', 'code', {})])
    _run_arm(monkeypatch, tmp_path, _request(4, [0, 1], 2, [0, 1]))  # a real trace passes
    # RX-710: with the checkpoint it was traced on recorded beside it
    assert co.trace_source(path) == co.checkpoint_identity(tmp_path / 'model.infernix')


def test_traces_of_different_or_unrecorded_checkpoints_are_not_combined(tmp_path):
    # RX-710: two checkpoints of one shape route the same ids to different experts.
    weights = dict(zip(co.ARMS, co.DEFAULT_WEIGHTS))
    plain = _trace(tmp_path, 'plain.bin', _request(4, [0, 1], 2, [0, 1]))
    other = _trace(tmp_path, 'mtp.bin', _request(4, [0, 1], 2, [2, 3]), source={**SOURCE, 'head_sha256': '1' * 64})
    with pytest.raises(ValueError, match='2 different checkpoints'):
        co.calibrated_order({'plain': [plain], 'mtp': [other], 'dflash': []}, weights)
    assert co.calibrated_order({'plain': [plain], 'mtp': [other], 'dflash': []}, weights, allow_mixed=True)[0] is not None
    legacy = _trace(tmp_path, 'dflash.bin', _request(4, [0, 1], 2, [4, 5]), source=None)
    with pytest.raises(ValueError, match='no checkpoint record'):
        co.calibrated_order({'plain': [plain], 'mtp': [], 'dflash': [legacy]}, weights)
    assert co.calibrated_order({'plain': [plain], 'mtp': [], 'dflash': [legacy]}, weights, allow_unverified=True)[0] is not None


def _write_graph_only(path):
    import struct
    ht.write_trace(path, HEADER, [])
    with open(path, 'ab') as f:
        f.write(struct.pack('<8I', ht.GRAPH, 1, 2, 2, 0, 5, 0, 0))
    return _FakeServe(path, None)


def test_collection_refuses_a_port_something_else_serves(monkeypatch, tmp_path):
    # DR-656: a healthy mock on the port must not be mistaken for the child.
    import socket
    with socket.socket() as listener:
        listener.bind(('127.0.0.1', 0))
        listener.listen(1)
        with pytest.raises(RuntimeError, match='already in use'):
            _run_arm(monkeypatch, tmp_path, None, port=listener.getsockname()[1])


def test_windows_command_line_splitting_round_trips_list2cmdline():
    # RX-640: paths with spaces and embedded quotes survive the platform's own quoting.
    import subprocess
    for argv in (['--a', 'C:\\Program Files\\x y\\', 'say "hi"', 'back\\\\slash', '', 'plain'],
                 ['C:\\dir with space\\file.bin', '--x=1 2']):
        assert ct.split_windows_command_line(subprocess.list2cmdline(argv)) == argv


def test_nano_collection_preserves_tasks_and_respects_mandatory_reasoning(monkeypatch, tmp_path):
    monkeypatch.setenv("INFERNIX_GPU_LOCK", str(tmp_path / "mock-gpu.lock"))
    calls = []
    monkeypatch.setattr(ct, 'run_arm', lambda args, arm, flags, tasks: calls.append((arm, flags, tasks)))
    argv = ['--mistral5', '--artifact', 'nano', '--serve', 'server', '--max-new', '256', '--out', str(tmp_path)]
    assert ct.main(argv) == 0
    assert [(arm, flags) for arm, flags, _ in calls] == [
        ('plain', ['--spec', 'off']), ('mtp', ['--spec', 'mtp', '--draft-tokens', '1'])]
    assert calls[0][2] == calls[1][2]
    for (name, domain, body), (key, kind, native) in zip(ct.fixture_tasks(256), calls[0][2], strict=True):
        assert (name, domain) == (key, kind)
        assert native == {'messages': body['messages'], 'top_k': 20, 'max_completion_tokens': body['max_completion_tokens'],
                          'reasoning_effort': 'high' if body['enable_thinking'] else 'low'}
    with pytest.raises(SystemExit):
        ct.main(argv + ['--arms', 'dflash2'])


def test_the_collection_task_set_loads_from_the_repository():
    tasks = ct.fixture_tasks(512)
    domains = {domain for _, domain, _ in tasks}
    assert domains == set(ct.FIXTURES) and len(tasks) == sum(len(v) for v in ct.FIXTURES.values())
    assert all(body['max_completion_tokens'] <= 512 and body['messages'] for _, _, body in tasks)
