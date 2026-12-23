"""The shadow's exact arithmetic (tools/quality/shadow): roundings, certified reductions and functions, and
operations on Shadow tensors, against rational and 160-bit references."""

from __future__ import annotations

from fractions import Fraction

import mpmath
import pytest
import torch

import numpy as np

from tools.quality.shadow import exact
from tools.quality.shadow.__main__ import compare_capture
from tools.quality.shadow.tensor import Shadow, shadow

F64 = torch.float64


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
def test_round_to_is_nearest_even(dtype):
    g = torch.Generator().manual_seed(1)
    x = torch.randn(4000, generator=g, dtype=F64) * torch.exp2(torch.randint(-140, 130, (4000,), generator=g).to(F64))
    got = exact.round_to(x, dtype)
    want = [exact.round_fraction(Fraction(v), dtype) for v in x.tolist()]
    assert got.tolist() == want


def test_round_to_bf16_avoids_double_rounding():
    # 1 + 2^-8 + 2^-30: binary32 rounds it to the BF16 midpoint 1 + 2^-8, which ties to even (1.0);
    # its correct BF16 rounding is up.
    x = torch.tensor([1 + 2.0 ** -8 + 2.0 ** -30], dtype=F64)
    assert exact.round_to(x, torch.bfloat16).item() == 1 + 2.0 ** -7


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
def test_matmul_is_the_rounded_exact_sum(dtype):
    g = torch.Generator().manual_seed(2)
    a = exact.round_to(torch.randn(7, 300, generator=g, dtype=F64), torch.bfloat16)
    b = exact.round_to(torch.randn(300, 5, generator=g, dtype=F64) * 3, torch.bfloat16)
    got = exact.matmul(a, b, dtype)
    for i in range(7):
        for j in range(5):
            want = exact.round_fraction(exact.exact_dot(a[i].tolist(), b[:, j].tolist()), dtype)
            assert got[i, j].item() == want


def test_matmul_falls_back_where_binary64_cannot_decide():
    # 1 + 2^-8 (a BF16 midpoint) plus terms far below binary64's last bit decide the rounding.
    a = torch.tensor([[1.0, 2.0 ** -8, 2.0 ** -80, -(2.0 ** -81)]], dtype=F64)
    b = torch.ones(4, 1, dtype=F64)
    assert exact.matmul(a, b, torch.bfloat16).item() == 1 + 2.0 ** -7  # exact sum 1 + 2^-8 + 2^-81: up


def test_mean_and_sum_round_once():
    x = torch.tensor([[1.0, 2.0 ** -8, 2.0 ** -60]], dtype=F64)
    assert exact.reduce_sum(x, (1,), False, torch.bfloat16).item() == 1.0 + 2.0 ** -7  # just above the midpoint
    assert exact.reduce_sum(x, (1,), False, torch.bfloat16, divisor=3).item() == exact.round_fraction(
        (Fraction(1) + Fraction(2) ** -8 + Fraction(2) ** -60) / 3, torch.bfloat16)


@pytest.mark.parametrize("name,ref", [("exp", mpmath.exp), ("sigmoid", lambda v: 1 / (1 + mpmath.exp(-v))),
                                      ("silu", lambda v: v / (1 + mpmath.exp(-v))),
                                      ("rsqrt", lambda v: 1 / mpmath.sqrt(v)), ("cos", mpmath.cos)])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
def test_functions_are_correctly_rounded(name, ref, dtype):
    g = torch.Generator().manual_seed(3)
    x = exact.round_to(torch.rand(500, generator=g, dtype=F64) * 12 - (0 if name == "rsqrt" else 6), torch.float32)
    if name == "rsqrt":
        x = x + 0.01
    got = exact.transcendental(name, x, dtype)
    want = [exact.round_mpf(ref(mpmath.mpf(v)), dtype) for v in x.tolist()]
    assert got.tolist() == want


def test_softmax_is_correctly_rounded():
    g = torch.Generator().manual_seed(4)
    x = exact.round_to(torch.randn(3, 40, generator=g, dtype=F64) * 4, torch.bfloat16)
    got = exact.softmax(x, -1, torch.float32)
    for row in range(3):
        values = [mpmath.mpf(v) for v in x[row].tolist()]
        total = mpmath.fsum(mpmath.exp(v) for v in values)
        assert got[row].tolist() == [exact.round_mpf(mpmath.exp(v) / total, torch.float32) for v in values]


def test_shadow_ops_follow_pytorch_dtypes_and_round_once():
    g = torch.Generator().manual_seed(5)
    x = shadow(torch.randn(4, 64, generator=g), torch.bfloat16)
    w = shadow(torch.randn(64, generator=g), torch.bfloat16)
    # Qwen3.5's RMSNorm, operation by operation.
    h = x.float()
    assert isinstance(h, Shadow) and h.dtype == torch.float32
    r = h * torch.rsqrt(h.pow(2).mean(-1, keepdim=True) + 1e-6)
    out = (r * (1.0 + w.float())).type_as(x)
    assert out.dtype == torch.bfloat16
    xs = x.inner
    for row in range(4):
        m = exact.round_fraction(sum(Fraction(v) ** 2 for v in xs[row].tolist()) / 64, torch.float32)
        eps = float(torch.tensor(1e-6, dtype=torch.float32))
        s = exact.round_fraction(Fraction(m) + Fraction(eps), torch.float32)
        rs = exact.round_mpf(1 / mpmath.sqrt(mpmath.mpf(s)), torch.float32)
        for k in range(64):
            y = exact.round_fraction(Fraction(xs[row, k].item()) * Fraction(rs), torch.float32)
            one = exact.round_fraction(1 + Fraction(w.inner[k].item()), torch.float32)
            z = exact.round_fraction(Fraction(y) * Fraction(one), torch.float32)
            assert out.inner[row, k].item() == exact.round_fraction(Fraction(z), torch.bfloat16)


def test_shadow_views_alias_and_inplace_rounds():
    s = shadow(torch.zeros(2, 3), torch.bfloat16)
    s[:, 1] = shadow(torch.tensor([1.0 + 2 ** -9, 3.0]), torch.float32)
    assert s.inner[:, 1].tolist() == [1.0, 3.0]  # 1 + 2^-9 is a BF16 tie: to even
    s.index_add_(0, torch.tensor([1]), shadow(torch.full((1, 3), 2.0 ** -8), torch.bfloat16))
    assert s.inner[1].tolist() == [2.0 ** -8, 3.0 + 0.0, 2.0 ** -8]


def test_the_gate_refuses_a_capture_that_compares_nothing():
    vocab = 4
    rows = np.arange(2 * vocab, dtype="<f4")
    one = {"index": 0, "id": "a", "positions": [3, 4]}
    shadow_rows = [torch.tensor(rows.reshape(2, vocab), dtype=torch.float64)]
    [result] = compare_capture([one], shadow_rows, rows, vocab, whole=True)
    assert result["rows"] == 2 and result["mismatched_elements"] == 0
    for sequences, logits, capture in (([], [], rows),  # no sequence
                                       ([dict(one, positions=[])], [torch.zeros(0, vocab)], rows),  # no positions
                                       ([one], shadow_rows, rows[:vocab]),  # fewer rows than positions
                                       ([one], shadow_rows, np.concatenate([rows, rows]))):  # rows left over
        with pytest.raises(SystemExit):
            compare_capture(sequences, logits, capture, vocab, whole=True)
    # A partial comparison (--sequences) leaves the later sequences' rows unread.
    assert compare_capture([one], shadow_rows, np.concatenate([rows, rows]), vocab, whole=False)[0]["rows"] == 2


@pytest.mark.parametrize("model_type", ["qwen4_exp_text", "qwen4_moe_text"])
def test_both_qwen4_models_reach_the_qwen4_shadow(tmp_path, monkeypatch, model_type):
    """Qwen4-35B-A3B stores qwen4_moe_text; its capture reaches the qwen4 shadow like Flash-Next's (candidates
    QV-01: the dispatch took only the qwen4_exp prefix and exited "no shadow" on the 35B)."""
    import json
    import sys
    import types

    from tools.quality.shadow import __main__ as main_module
    from tools.quality.shadow import qwen4

    vocab = 4
    rows = np.arange(2 * vocab, dtype="<f4")
    capture = tmp_path / "capture"
    (tmp_path / "capture.json").write_text(json.dumps(
        {"vocab": vocab, "artifact": "x.infernix", "sequences": [{"index": 0, "id": "a", "tokens": [1, 2, 3], "positions": [1, 2]}]}),
        encoding="utf-8")
    rows.tofile(tmp_path / "capture.f32")
    reached = []

    class FakeWeights:
        def __init__(self, path):
            self.config = {"model_type": model_type}

    def run(weights, tokens, positions, log, ngram_volume=None):
        reached.append((weights.config["model_type"], ngram_volume))
        return [torch.tensor(rows.reshape(2, vocab), dtype=torch.float64)]

    monkeypatch.setattr(main_module, "Weights", FakeWeights)
    monkeypatch.setattr(qwen4, "run", run)
    monkeypatch.setattr(qwen4, "source_digest", lambda model_type: "ab" * 32)
    monkeypatch.setitem(sys.modules, "transformers", types.SimpleNamespace(__version__="test"))
    out = tmp_path / "result.json"
    assert main_module.main([str(capture), "--artifact", "x.infernix", "--out", str(out),
                             "--ngram-volume", "x.ngram"]) == 0
    assert reached == [(model_type, "x.ngram")]
    result = json.loads(out.read_text(encoding="utf-8"))
    assert result["passed"] and result["oracle_source_sha256"] == "ab" * 32  # DR-452: the loaded modeling file


def test_a_partial_comparison_does_not_pass(tmp_path, monkeypatch):
    """RX-137: with --sequences 1 the first sequence matches and the second, which differs, is not compared. The run
    reports the match (exit 0) but its JSON does not pass, so G1 cannot take it; the whole comparison fails."""
    import json
    import sys
    import types

    from tools.quality.shadow import __main__ as main_module
    from tools.quality.shadow import qwen4

    vocab = 4
    rows = np.arange(4 * vocab, dtype="<f4")
    capture = tmp_path / "capture"
    (tmp_path / "capture.json").write_text(json.dumps(
        {"vocab": vocab, "artifact": "x.infernix", "sequences": [{"index": 0, "id": "a", "tokens": [1, 2, 3], "positions": [1, 2]},
                                       {"index": 1, "id": "b", "tokens": [1, 2, 3], "positions": [1, 2]}]}),
        encoding="utf-8")
    rows.tofile(tmp_path / "capture.f32")

    class FakeWeights:
        def __init__(self, path):
            self.config = {"model_type": "qwen4_moe_text"}

    def run(weights, tokens, positions, log, ngram_volume=None):
        out = [torch.tensor(rows[8 * i:8 * i + 8].reshape(2, vocab), dtype=torch.float64) for i in range(len(tokens))]
        if len(out) > 1:
            out[1][0, 0] += 1.0  # the second sequence's shadow differs
        return out

    monkeypatch.setattr(main_module, "Weights", FakeWeights)
    monkeypatch.setattr(qwen4, "run", run)
    monkeypatch.setattr(qwen4, "source_digest", lambda model_type: "ab" * 32)
    monkeypatch.setitem(sys.modules, "transformers", types.SimpleNamespace(__version__="test"))
    out = tmp_path / "result.json"
    assert main_module.main([str(capture), "--artifact", "x.infernix", "--out", str(out), "--sequences", "1"]) == 0
    partial = json.loads(out.read_text(encoding="utf-8"))
    assert partial["matched"] and not partial["complete"] and not partial["passed"]
    assert main_module.main([str(capture), "--artifact", "x.infernix", "--out", str(out)]) == 1
    assert not json.loads(out.read_text(encoding="utf-8"))["passed"]


def test_an_fp8_ngram_volume_reads_as_the_route_decodes_it(tmp_path):
    """Qwen4-35B-A3B's n-gram table is FP8 E4M3FN with a per-tensor BF16 scale; the shadow's row is the route's
    bf16(e4m3(code) x scale) (ple_embed). Oracle: each code decoded from its bits, the product in Fractions, then
    rounded to BF16 (nearest-even on the binary32 bits, exact here). Every code but the two NaNs is read."""
    from tools.quality.shadow import qwen4
    from tools.quality.shadow.tensor import value

    def e4m3(code: int) -> Fraction:
        sign = -1 if code & 0x80 else 1
        e, m = (code >> 3) & 0xF, code & 7
        return sign * (Fraction(m, 8) * Fraction(1, 64) if e == 0 else (1 + Fraction(m, 8)) * Fraction(2) ** (e - 7))

    def bf16(x: Fraction) -> float:
        bits = int(np.array([float(x)], dtype=np.float32).view(np.uint32)[0])  # exact: at most 12 significant bits
        bits = (bits + 0x7FFF + ((bits >> 16) & 1)) >> 16 << 16
        return float(np.array([bits], dtype=np.uint32).view(np.float32)[0])

    codes = [c for c in range(256) if c not in (0x7F, 0xFF)]
    dim, rows_per_block, header = 8, 3, 64
    codes += [0] * (-len(codes) % dim)
    rows = [codes[i:i + dim] for i in range(0, len(codes), dim)]
    block = rows_per_block * dim + 5  # padded blocks: rows never straddle one
    data = bytearray(header + block * -(-len(rows) // rows_per_block))
    for r, row in enumerate(rows):
        at = header + (r // rows_per_block) * block + (r % rows_per_block) * dim
        data[at:at + dim] = bytes(row)
    path = tmp_path / "table.ngram"
    path.write_bytes(bytes(data))
    table = {"format": "fp8_e4m3fn", "rows": len(rows), "row_bytes": dim, "rows_per_block": rows_per_block,
             "block_bytes": block, "header_bytes": header}
    scale = Fraction(0.005126953125)  # a BF16 value
    with open(path, "rb") as stream:
        embedding = qwen4.VolumeEmbedding(stream, table, dim, float(scale))
        ids = torch.tensor([[len(rows) - 1 - r for r in range(len(rows))]])  # reversed, so unique() reorders them
        out = value(embedding(ids))
        for k, r in enumerate(ids[0].tolist()):
            assert out[0, k].tolist() == [bf16(e4m3(c) * scale) for c in rows[r]]
        with pytest.raises(ValueError):
            qwen4.VolumeEmbedding(stream, table, dim)  # an FP8 volume without its scale


def test_each_qwen4_model_names_its_own_authority():
    """The 35B is checked against its own generated modeling file at the commit that adds it (e5f7ee3), Flash-Next
    against qwen4_exp at 3bb8b727."""
    from tools.quality.shadow import qwen4

    fn, moe = qwen4.authority("qwen4_exp_text"), qwen4.authority("qwen4_moe_text")
    assert (fn.version, fn.package, fn.prefix) == (qwen4.AUTHORITY, "qwen4_exp", "Qwen4ExpText") \
        and qwen4.AUTHORITY == "5.21.0.dev0"
    assert (moe.version, moe.commit, moe.package, moe.prefix) == ("5.26.0.dev0", "main e5f7ee3 (PR #51678)",
                                                                  "qwen4_moe", "Qwen4MoeText")
    with pytest.raises(SystemExit):
        qwen4.authority("qwen3_5_text")


def test_topk_breaks_ties_toward_the_lower_index():
    x = shadow(torch.tensor([[0.25, 0.5, 0.5, 0.125]]), torch.float32)
    values, indices = torch.topk(x, 2, dim=-1)
    assert indices.tolist() == [[1, 2]] and values.inner.tolist() == [[0.5, 0.5]]

def test_the_causal_convolution_rounds_its_sum_to_binary32_before_silu():
    # The 27B's layer 28, token 4, channel 5230 (first divergence of the lossless route from the shadow, found by
    # tools.quality.shadow.bisect): the exact sum is -0.0626295320689678, silu of it -0.03033447187 lies 7.8e-10
    # above the BF16 midpoint -0.03033447265625 (correct single rounding: -0.0302734375), but the kernel rounds the
    # sum to binary32 first (-0.06262953579) and silu of that is below the midpoint: -0.0303955078125, which is
    # what the engine's causal_conv kernel returns.
    from tools.quality.shadow.overrides import exact_causal_conv
    weights = [0.0020904541015625, -0.006317138671875, -0.07275390625, -0.007354736328125]
    inputs = [0.016845703125, 0.515625, 0.73046875, 0.8515625]
    out = exact_causal_conv(shadow(torch.tensor([[inputs]]), torch.bfloat16),
                            shadow(torch.tensor([weights]), torch.bfloat16), activation="silu")
    assert float(out.inner[0, 0, 3]) == -0.0303955078125


# Defect-fix round 2026-12-16 -------------------------------------------------------------------------------------

def test_the_rounding_oracle_keeps_nonfinite_values_and_empty_reductions_follow_aten():
    # DR-446, DR-447
    for value, dtype in ((float("nan"), torch.bfloat16), (float("inf"), torch.float32), (float("-inf"), torch.bfloat16)):
        got = exact.round_mpf(mpmath.mpf(value), dtype)
        assert (got != got) if value != value else got == value
    nan_power = exact.power_scalar_base(2.0, torch.tensor([float("nan"), 3.0], dtype=F64), torch.float32)
    assert nan_power[0].isnan() and nan_power[1].item() == 8.0
    empty = torch.empty(0, 3, dtype=F64)
    assert exact.reduce_sum(empty, (0,), False, torch.float32, divisor=0).isnan().all()     # mean over nothing
    assert exact.reduce_sum(empty, (0,), False, torch.float32).tolist() == [0.0, 0.0, 0.0]
    assert exact.softmax(torch.empty(0, 5, dtype=F64), 1, torch.float32).shape == (0, 5)
    assert exact.softmax(torch.empty(2, 0, dtype=F64), 1, torch.float32).shape == (2, 0)


def test_a_query_that_sees_no_key_is_nan_and_the_convolution_respects_packed_examples():
    # DR-519, DR-520, DR-521
    from tools.quality.shadow.overrides import exact_attention, exact_causal_conv, fla_gated_delta_rule
    from tools.quality.shadow.tensor import value
    q = shadow(torch.tensor([[[[0.5, 0.25], [1.0, 0.5]]]]), torch.bfloat16)               # [1 batch, 1 head, 2 queries, 2]
    mask = torch.tensor([[[[False, False], [True, True]]]])                              # query 0 sees nothing
    out, _ = exact_attention(None, q, q, q, mask, 0.5)
    result = value(out)
    assert torch.isnan(result[0, 0]).all() and torch.isfinite(result[0, 1]).all()

    weights = shadow(torch.tensor([[0.5, 1.0, 2.0]]), torch.bfloat16)                     # one channel, three taps
    x = shadow(torch.tensor([[[1.0, 2.0, 4.0, 8.0]]]), torch.bfloat16)
    joined = value(exact_causal_conv(x, weights, activation="silu", seq_idx=torch.tensor([[0, 0, 0, 0]])))
    split = value(exact_causal_conv(x, weights, activation="silu", seq_idx=torch.tensor([[0, 0, 1, 1]])))
    assert joined[0, 0, 2] != split[0, 0, 2] and joined[0, 0, 0] == split[0, 0, 0]
    alone = value(exact_causal_conv(shadow(torch.tensor([[[4.0, 8.0]]]), torch.bfloat16), weights, activation="silu"))
    assert split[0, 0, 2:].tolist() == alone[0, 0].tolist()      # the second example is its own sequence

    g = shadow(torch.zeros(1, 2, 1, dtype=F64), torch.float32)
    k = shadow(torch.tensor([[[[0.5, 0.5]], [[0.25, 0.5]]]], dtype=F64), torch.float32)
    kw = dict(g=g, beta=shadow(torch.full((1, 2, 1), 0.5, dtype=F64), torch.float32))
    _, state = fla_gated_delta_rule(k, k, k, output_final_state=True, **kw)
    assert state is not None and fla_gated_delta_rule(k, k, k, **kw)[1] is None


def _bisect_fixture(tmp_path, monkeypatch, chunk_files, detail=None):
    """A one-layer shadow whose checkpoints are known, and the engine dumps it is compared with."""
    import json
    from types import SimpleNamespace
    from tools.quality.shadow import bisect, qwen3_5

    hidden, tokens = 4, 2
    shadow_rows = torch.tensor([[1.0, 2.0, 3.0, 4.0], [0.5, 0.25, 8.0, 16.0]])

    class FakeWeights:
        config = {"hidden_size": hidden, "num_hidden_layers": 1, "model_type": "qwen3_5_text"}

        def __init__(self, path):
            pass

    def run(weights, tokens_, positions, log, record, stop_after_layers, detail):
        for key in ("embed", (0, "mixer"), (0, "layer")):
            record[key] = (shadow_rows,)
        if detail:
            record[(0, "gdn", "mixed")] = (shadow_rows,)

    monkeypatch.setattr(bisect, "Weights", FakeWeights)
    monkeypatch.setattr(qwen3_5, "run", run)
    capture = tmp_path / "capture"
    (tmp_path / "capture.json").write_text(json.dumps({"sequences": [{"index": 0, "tokens": [1, 2, 3]}]}), encoding="utf-8")
    dump = tmp_path / "dump"
    dump.mkdir()

    def write(name, rows):
        bits = (rows.numpy().astype(np.float32).view(np.uint32) >> 16).astype("<u2")
        bits.tofile(dump / f"chunk0_{name}.bin")

    for name, rows in chunk_files.items():
        write(name, rows)
    base = ["--artifact", "x", "--capture", str(capture), "--dump", str(dump), "--tokens", "2",
            "--out", str(tmp_path / "out.json")]
    return bisect, base, shadow_rows, write, dump


def test_bisect_reports_what_it_could_not_compare_and_what_differs(tmp_path, monkeypatch):
    # DR-448, DR-449, DR-450, DR-451
    import json
    everything = {"embed": None, "layer00_mixer": None, "layer00_layer": None}
    bisect, base, rows, write, dump = _bisect_fixture(tmp_path, monkeypatch, {})
    assert bisect.main(base) == 2                                           # an empty dump shows no identity
    assert json.loads((tmp_path / "out.json").read_text(encoding="utf-8"))["verdict"] == "inconclusive"
    for name in everything:
        write(name, rows)
    assert bisect.main(base) == 0 and json.loads((tmp_path / "out.json").read_text(encoding="utf-8"))["verdict"] == "identical"
    write("layer00_mixer", rows[:1])                                        # one row where two are expected
    assert bisect.main(base) == 2
    checkpoints = json.loads((tmp_path / "out.json").read_text(encoding="utf-8"))["checkpoints"]
    assert "invalid" in checkpoints[1] and "first" not in checkpoints[1]
    write("layer00_mixer", rows)
    wrong = rows.clone()
    wrong[1, 3] = 32.0
    write("layer00_gdn_mixed", wrong)
    assert bisect.main([*base, "--detail-layers", "0"]) == 1                  # a requested detail differs
    result = json.loads((tmp_path / "out.json").read_text(encoding="utf-8"))
    assert result["first_detail_difference"]["different"] == 1 and result["first_difference"] is None
    with pytest.raises(SystemExit, match="first prefill call"):
        bisect.main([*base, "--chunk", "1"])


def test_a_short_ngram_row_is_refused_not_broadcast(tmp_path):
    # DR-453
    from tools.quality.shadow import qwen4
    table = {"format": "bf16", "rows": 2, "row_bytes": 8, "rows_per_block": 2, "block_bytes": 16, "header_bytes": 4}
    path = tmp_path / "t.ngram"
    path.write_bytes(b"\0" * 4 + b"\x80\x3f" * 4 + b"\x80\x3f")                  # row 1 holds one word of its four
    with open(path, "rb") as stream:
        embedding = qwen4.VolumeEmbedding(stream, table, 4)
        assert embedding(torch.tensor([[0]])).inner.tolist() == [[[1.0] * 4]]
        with pytest.raises(ValueError, match="row 1 holds 2 of its 8 bytes"):
            embedding(torch.tensor([[1]]))
        with pytest.raises(ValueError, match="cannot hold rows"):
            qwen4.VolumeEmbedding(stream, dict(table, row_bytes=4), 4)


def test_the_ngram_volume_read_is_the_one_the_audit_opened(tmp_path):
    # RX-895: a sidecar replaced under its name after the audit began is not read from halfway through
    import os
    from tools.quality.shadow import qwen4
    table = {"format": "bf16", "rows": 1, "row_bytes": 8, "rows_per_block": 1, "block_bytes": 8, "header_bytes": 0}
    path = tmp_path / "t.ngram"
    path.write_bytes(b"\x80\x3f" * 4)                                             # 1.0
    with open(path, "rb") as stream:
        embedding = qwen4.VolumeEmbedding(stream, table, 4)
        first = embedding(torch.tensor([[0]])).inner.tolist()
        try:
            replacement = tmp_path / "new.ngram"
            replacement.write_bytes(b"\x00\x40" * 4)                                 # 2.0
            os.replace(replacement, path)
        except OSError:
            pass                                                                    # Windows: the open volume is held
        assert embedding(torch.tensor([[0]])).inner.tolist() == first == [[[1.0] * 4]]


def test_a_capture_is_compared_whole_and_by_its_own_model_and_never_overwritten(tmp_path, monkeypatch):
    # RX-890, RX-891, RX-892, RX-894
    import json

    from tools.quality.shadow import __main__ as main_module
    from tools.quality.shadow import files

    engine = np.arange(8, dtype="<f4").reshape(2, 4)
    with pytest.raises(SystemExit, match="same non-empty"):
        main_module.compare(engine, torch.tensor(engine[:1], dtype=torch.float64))   # one oracle row for two rows
    assert main_module.compare(engine, torch.tensor(engine, dtype=torch.float64))["mismatched_elements"] == 0

    path = tmp_path / "c.f32"
    engine.tofile(path)
    assert files.read_capture_rows(path, 4, 2).tolist() == engine.ravel().tolist()
    with open(path, "ab") as handle:
        handle.write(b"\0" * 5)                                           # a partly written next value
    with pytest.raises(SystemExit, match="interrupted or foreign"):
        files.read_capture_rows(path, 4, 2)

    meta = tmp_path / "c.json"
    meta.write_text("{}", encoding="utf-8")
    for alias in (meta, tmp_path / "." / "c.json"):
        with pytest.raises(SystemExit, match="also an input"):
            files.refuse_inputs_as_output(alias, [meta, path])
    files.refuse_inputs_as_output(tmp_path / "result.json", [meta, path])
    files.publish_json(tmp_path / "result.json", {"passed": True})
    assert json.loads((tmp_path / "result.json").read_text(encoding="utf-8")) == {"passed": True}
    assert not (tmp_path / "result.json.tmp").exists()

    other = tmp_path / "a.infernix"
    other.write_bytes(b"x")
    files.check_capture_artifact({"artifact": str(other)}, str(tmp_path / "." / "a.infernix"))
    (tmp_path / "b.infernix").write_bytes(b"x")
    with pytest.raises(SystemExit, match="not .*b.infernix"):
        files.check_capture_artifact({"artifact": str(other)}, str(tmp_path / "b.infernix"))
    with pytest.raises(SystemExit, match="names no artifact"):
        files.check_capture_artifact({}, str(other))


def sharded_artifact(tmp_path):
    """A v3 artifact of an entry and continuation parts: the shadow reads all of them."""
    from tools.artifact.schema import TensorSpec
    from tools.artifact.writer import ArtifactWriter

    names = [f"w{i}" for i in range(3)]
    entry = tmp_path / "m.infernix"
    with ArtifactWriter(entry, [TensorSpec(n, (64, 64), "bf16", "contiguous_le_v1") for n in names],
                        components={"text": {"config": {"model_type": "qwen4_moe_text"}}},
                        bindings={f"text/{n}": {"object": n} for n in names}, uses=[], max_file_bytes=16384) as writer:
        for n in names:
            writer.write_object(n, bytes(2 * 64 * 64))
    return entry


@pytest.mark.parametrize("command", ["shadow", "bisect"])
def test_a_report_never_replaces_the_model_or_a_file_beside_it(tmp_path, monkeypatch, command):
    """RX-1428: only the capture was guarded, so --out could replace the weights or the n-gram volume with JSON, and the
    fixed staging name RESULT.tmp overwrote whatever had it."""
    import json

    from tools.quality.shadow import __main__ as main_module
    from tools.quality.shadow import bisect, files

    entry = sharded_artifact(tmp_path)
    parts = files.model_inputs(str(entry))
    assert len(parts) > 1 and parts[0] == entry
    volume = tmp_path / "m.ngram"
    volume.write_bytes(b"rows")
    capture = tmp_path / "c"
    (tmp_path / "c.json").write_text(json.dumps({"vocab": 4, "artifact": str(entry), "sequences": []}), encoding="utf-8")
    (tmp_path / "c.f32").write_bytes(b"")
    (tmp_path / "dump").mkdir()

    def run(out):
        if command == "shadow":
            main_module.main([str(capture), "--artifact", str(entry), "--ngram-volume", str(volume), "--out", str(out)])
        else:
            bisect.main(["--artifact", str(entry), "--capture", str(capture), "--dump", str(tmp_path / "dump"), "--out",
                         str(out)])

    before = {p: p.read_bytes() for p in tmp_path.iterdir() if p.is_file()}
    for target in [*parts, tmp_path / "." / entry.name, *([volume] if command == "shadow" else [])]:
        with pytest.raises(SystemExit, match="also an input"):
            run(target)
    assert {p: p.read_bytes() for p in tmp_path.iterdir() if p.is_file()} == before

    # A capture kept under the old staging name survives the report's publication.
    foreign = tmp_path / "result.json.tmp"
    foreign.write_bytes(b"a capture's logits")
    files.publish_json(tmp_path / "result.json", {"passed": True})
    assert foreign.read_bytes() == b"a capture's logits"
    assert json.loads((tmp_path / "result.json").read_text(encoding="utf-8")) == {"passed": True}
    assert sorted(p.name for p in tmp_path.iterdir() if "result.json" in p.name) == ["result.json", "result.json.tmp"]


def test_bisect_pairs_the_dump_only_with_the_captures_first_sequence(tmp_path, monkeypatch):
    # RX-902
    import json
    bisect, base, rows, write, dump = _bisect_fixture(tmp_path, monkeypatch, {})
    (tmp_path / "capture.json").write_text(json.dumps({"sequences": [
        {"index": 0, "tokens": [1, 2, 3]}, {"index": 5, "tokens": [4, 5, 6]}]}), encoding="utf-8")
    with pytest.raises(SystemExit, match="not paired"):
        bisect.main([*base, "--sequence", "5"])
    with pytest.raises(SystemExit, match="also an input"):
        bisect.main([*base[:-2], "--out", str(tmp_path / "capture.json")])
