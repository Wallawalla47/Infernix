"""Nano CPU shadow tests use tiny synthetic operators and optionally the pinned publisher checkout."""

import os
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from tools.quality.shadow import mistral5 as nano


def test_mxfp4_sign_exponent_and_row_pair():
    # 2x2 tiles. Four distinct powers per tile, low and high rows
    # deliberately asymmetric, with negative zero in the high half.
    tiles = np.zeros((2, 2, 272), np.uint8)
    tiles[..., 256:] = 127
    tiles[0, 0, 0] = 0x8F
    tiles[1, 1, 7 * 32 + 3 * 4 + 2] = 0xD1
    tiles[1, 1, 256 + 3] = 119
    tiles[1, 1, 256 + 11] = 132
    result = nano.unpack(tiles.tobytes(), 32, 64)
    assert result.count_nonzero() == 3 and result[0, 0] == -6 and result[8, 0].signbit()
    assert result[19, 62] == 2.**-9 and result[27, 62] == -96


def test_routing_bias_changes_membership_but_not_weights():
    x = torch.tensor([[0., 0., 0., -1.]], dtype=torch.float64)
    ids, weights = nano.route(x, torch.tensor([0., 0., 0., 2.]), 3.16, 2)
    assert ids.tolist() == [[3, 0]]
    selected = torch.tensor([[1. / (1. + np.exp(1.)), 0.5]], dtype=torch.float32)
    assert torch.equal(weights, (selected / selected.sum() * 3.16).double())


def test_residual_write_keeps_bf16_before_scaled_update():
    fields = {"retention": [0., 0., 0.], "write": [0., 0., 0.], "read": [0., 0., 0.]}
    w = SimpleNamespace(logical=lambda name, shape: torch.tensor(fields[name], dtype=torch.float64))
    op = nano.Connection(w, "", 0.1)
    x = torch.tensor([[1., 3., -1.]], dtype=torch.float64)
    delta = torch.tensor([[-1.]], dtype=torch.float64)
    # bf16(.95) is .94921875. Keeping the product in fp32 until
    # the end gives a different value for the middle stream.
    expected = (x * .94921875).bfloat16().double() - 1
    assert torch.equal(op.write(x, delta), expected.bfloat16().double())
    assert torch.equal(op.read_normed(x, lambda a: a), torch.tensor([[1.5]], dtype=torch.float64))


def test_publisher_refuses_modified_file(tmp_path):
    path = tmp_path / "vllm/models/mistral/mistral_large5/nvidia/model.py"
    path.parent.mkdir(parents=True)
    path.write_text("raise RuntimeError()", encoding="utf-8")
    with pytest.raises(ValueError, match="differs from pinned"):
        nano.publisher(tmp_path)


@pytest.fixture()
def ref():
    source = os.environ.get("INFERNIX_MISTRAL5_FORK")
    if not source:
        pytest.skip("set INFERNIX_MISTRAL5_FORK to the pinned Mistral vLLM checkout")
    return nano.publisher(Path(source))


def test_publisher_delta_and_convolution(ref):
    # Three orthogonal Householder keys, only the first aligns
    # with the query. Zeroing it switches off the readout entirely.
    params = {"dim": 4, "norm_eps": 1e-5, "gdp": dict(n_qk_heads=1, qk_head_dim=4, v_head_dim=4,
                                                       num_householder=3, conv_kernel_size=2)}
    x = torch.eye(4, dtype=torch.float64)[:2]
    matrices = {}
    for name, width in (("query", 4), ("key", 12), ("value", 12), ("gate", 4), ("decay", 1), ("beta", 3)):
        matrices[name] = torch.zeros(width, 4, dtype=torch.float64)
        matrices[name + "_conv"] = torch.tensor([[0., 1.]], dtype=torch.float64).repeat(width, 1)
    matrices["key"][0, 0] = matrices["key"][5, 0] = matrices["key"][10, 0] = 1
    matrices["query"][0, :2] = matrices["value"][0, 0] = matrices["value"][5, 0] = 1
    matrices["gate"].fill_(1)
    matrices.update(a_log=torch.zeros(1), dt_bias=torch.zeros(1), output_norm=torch.ones(1, 4),
                    output=torch.eye(4, dtype=torch.float64))
    w = SimpleNamespace(logical=lambda name, shape: matrices[name].double().reshape(shape))
    op = nano.GDP(w, "", params, ref)
    y = op(torch.arange(2), x, qkv_gate_input=x)
    assert y[:, 0].min() > 1.9 and not y[:, 1:].any()
    joined = x.repeat(2, 1)
    op.batch = 2
    assert torch.equal(op(torch.arange(4), joined, qkv_gate_input=joined), y.repeat(2, 1))
    op.batch = 1
    matrices["key"][0, 0] = 0
    assert not op(torch.arange(2), x, qkv_gate_input=x).any()


def test_expanded_gdp_matches_integer_state_and_readout(ref):
    from tests.ops import lossless_ops_oracle as oracle

    rng = torch.Generator().manual_seed(7871)
    q, k, v = [torch.randn(shape, generator=rng).bfloat16() for shape in
               ((2, 1, 128), (2, 1, 3, 128), (2, 1, 3, 64))]
    g = torch.tensor([[-0.75], [-1.25]])
    beta = torch.rand((2, 1, 3), generator=rng)
    expanded = ref.expand(q, k, v, g, beta)
    operands = [nano.Shadow(t.double(), t.dtype) for t in expanded]
    output, state = nano.fla_gated_delta_rule(*operands, use_qk_l2norm_in_kernel=True, output_final_state=True)
    expected = [[0] * 64 for _ in range(128)]

    def words(x):
        return (x.view(torch.int16).int() & 65535).tolist()

    for t in range(2):
        result = oracle.gdp_token(expected, words(q[t, 0]), words(k[t, 0]), words(v[t, 0]),
                                  oracle.f32_bits(float(g[t, 0])), [oracle.f32_bits(float(b)) for b in beta[t, 0]])
        assert words(nano.value(output)[0, 3 * t + 2, 0].bfloat16()) == result
    actual = nano.value(state)[0, 0].float().view(torch.int32).tolist()
    assert [[oracle.f32_int(x & 0xffffffff) for x in row] for row in actual] == expected


def test_fork_consumes_shortcut_before_mixer_update(ref):
    class Pass:
        def read_normed(self, streams, norm):
            return norm(streams)

        def write_and_read(self, streams, update, extra, reads, *, reduce_update):
            y = streams + update
            return y, nano.read_all(y, reads)

        def write(self, streams, update):
            return streams + update

    class Sparse:
        indexer = True

        def __call__(self, x, *, normed_hidden_states):
            return x * 2

    layer = SimpleNamespace(fuse_wide_ar=False, routed_moe_overlap=None, next_wide_reads=None,
                            input_layernorm=lambda x: x, post_attention_layernorm=lambda x: x,
                            self_attn=Sparse(), attention_wide_residual=Pass(), ffn_wide_residual=Pass())
    shared = nano.Bound(SimpleNamespace(w1=lambda x: (x, None), w2=lambda x: (x, None), clamp_scale=16.), ref.feed)
    layer.mlp = object.__new__(nano.Latent)
    nano.Bound.__init__(layer.mlp, SimpleNamespace(
        shortcut_wide_residual=Pass(), shortcut_norm=lambda x: x, gate=lambda x: (x, None),
        routed_expert_down_proj=lambda x: (x, None), experts=lambda x, logits: x + logits,
        routed_expert_norm=lambda x: x, routed_expert_up_proj=lambda x: (x, None),
        shared_experts=shared), ref.latent)
    layer.input_reads = lambda: ref.inputs(layer)
    x = torch.tensor([[1., -2.]], dtype=torch.float64)
    result, _ = ref.block(layer, torch.arange(1), x)
    assert torch.equal(result, 5 * x + nano.clamped(3 * x, 16.))


def test_causal_mqa_and_publisher_embedding(ref):
    p = {"dim": 8, "n_heads": 2, "head_dim": 4}
    x = torch.tensor([[1., 0., 4., 0.], [0., 1., 0., 4.]], dtype=torch.float64)
    x = x.repeat(1, 2)
    # Both query heads have zero scores. The first query has
    # one visible value, the second sees the average of two.
    weights = {"query": torch.zeros(8, 8), "key": torch.eye(8)[:4],
               "value": torch.eye(8)[4:], "output": torch.eye(8)}
    w = SimpleNamespace(logical=lambda name, shape: weights[name].double().reshape(shape))
    y = nano.MQA(w, "", p)(x, normed_hidden_states=x)
    assert torch.equal(y, torch.stack([x[0], x.mean(0)]))
    both = torch.cat((x, x.flip(0)))
    packed = nano.MQA(w, "", p, 2)(both, normed_hidden_states=both)
    assert torch.equal(packed, torch.stack((x[0], x.mean(0), x[1], x.mean(0))))
    model = SimpleNamespace(embed_input_ids=lambda ids: y[ids], residual_in_fp32=False, num_residual_streams=3,
                            sp_residual=None, start_layer=0, end_layer=1, norm=None,
                            layers=[lambda positions, streams, block_input: (streams, None)],
                            wide_residual_readout=SimpleNamespace(read_normed=lambda streams, norm: streams))
    assert torch.equal(ref.model(model, torch.arange(2), torch.arange(2)), y.repeat(1, 3))


def test_pipeline_snapshot_restarts_at_next_layer(ref, tmp_path):
    class Layers:
        blocks = range(3)
        visited = []

        def __getitem__(self, i):
            self.visited.append(i)
            return lambda p, s, b: (s * 2 + i, None)

    ids = torch.arange(4)
    layers = Layers()
    model = SimpleNamespace(embed_input_ids=lambda x: x.double()[:, None].expand(-1, 3072),
                            residual_in_fp32=False, num_residual_streams=3, sp_residual=None,
                            start_layer=0, end_layer=3, norm=None, layers=layers,
                            wide_residual_readout=SimpleNamespace(read_normed=lambda streams, norm: streams))
    expected = nano.trunk(model, ref, ids)
    progress = nano.Progress(tmp_path / "prefix.npz", "first")
    assert nano.trunk(model, ref, ids, progress, 1) is None
    layers.visited.clear()
    with pytest.raises(ValueError, match="incompatible"):
        nano.Progress(progress.path, "different").restore(4, 3)
    assert torch.equal(expected, nano.trunk(model, ref, ids, progress))
    assert layers.visited == [1, 2]
    with np.load(progress.path) as f:
        broken = dict(f)
    broken["streams"][1, 3] ^= 1
    np.savez(progress.path, **broken)
    with pytest.raises(ValueError, match="corrupt"):
        progress.restore(4, 3)
