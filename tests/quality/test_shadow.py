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
        {"vocab": vocab, "sequences": [{"index": 0, "id": "a", "tokens": [1, 2, 3], "positions": [1, 2]}]}),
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
    monkeypatch.setitem(sys.modules, "transformers", types.SimpleNamespace(__version__="test"))
    out = tmp_path / "result.json"
    assert main_module.main([str(capture), "--artifact", "x.infernix", "--out", str(out),
                             "--ngram-volume", "x.ngram"]) == 0
    assert reached == [(model_type, "x.ngram")]
    assert json.loads(out.read_text(encoding="utf-8"))["passed"]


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
        {"vocab": vocab, "sequences": [{"index": 0, "id": "a", "tokens": [1, 2, 3], "positions": [1, 2]},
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
    embedding = qwen4.VolumeEmbedding(str(path), table, dim, float(scale))
    ids = torch.tensor([[len(rows) - 1 - r for r in range(len(rows))]])  # reversed, so unique() reorders them
    out = value(embedding(ids))
    for k, r in enumerate(ids[0].tolist()):
        assert out[0, k].tolist() == [bf16(e4m3(c) * scale) for c in rows[r]]
    with pytest.raises(ValueError):
        qwen4.VolumeEmbedding(str(path), table, dim)  # an FP8 volume without its scale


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
