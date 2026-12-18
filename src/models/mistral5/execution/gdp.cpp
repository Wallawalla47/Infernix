#include "models/mistral5/execution/gdp.h"

#include "core/layout.h"
#include "infernix/ops/causal_conv1d_silu.h"
#include "infernix/ops/gated_delta_product.h"
#include "infernix/ops/gated_rmsnorm.h"
#include "infernix/ops/gdn_input_proj.h"
#include "infernix/ops/rows.h"

#include <stdexcept>
#include <type_traits>

namespace infernix::models::mistral5 {
namespace {

constexpr float kScale = 0.08838834764831844F; // 1/sqrt(128)

template <class Arena>
void mixer(const GdpOperands& p, int n, const Tensor& x, const GdpState& initial, GdpState& final_state,
           const Tensor& sources, const Tensor& destinations, Tensor& out, Arena& work, DeviceExecutionView device,
           GdnReplayRecordLayer* records = nullptr) {
    constexpr bool run = std::is_same_v<Arena, WorkspaceArena>;
    const bool batch = sources.data != nullptr;
    const auto stream = device.stream;
    if (n < 1 || p.input.n != 18432 || p.input.k != 3072 || p.gates.n != 96 || p.gates.k != 3072 ||
        p.output.n != 3072 || p.output.k != 1536 || p.gates.qtype != QType::BF16 ||
        (p.input.qtype != QType::BF16 && p.input.qtype != QType::Q8_G32_FP16)) {
        throw std::invalid_argument("Mistral 5 GDP projection shape or format");
    }
    const auto project = [&](const Tensor& in, const Weight& weight, Tensor& result) {
        auto scope = work.scope();
        if constexpr (run) {
            ops::linear(in, weight, result, p.policy, work, stream);
        } else {
            const auto bytes = ops::linear_workspace_capacity_bytes(weight.qtype, weight.n, weight.k, p.policy, 1, n);
            if (bytes) { (void)work.alloc_bytes(bytes); }
        }
    };
    auto frame = work.scope();
    Tensor y = work.alloc(DType::BF16, {64, 24, n});
    {
        auto norm = work.scope();
        Tensor z = work.alloc(DType::BF16, {1536, n});
        Tensor readout = work.alloc(DType::BF16, {1536, n});
        {
            auto recurrence = work.scope();
            Tensor q = work.alloc(DType::BF16, {3072, n});
            Tensor k = work.alloc(DType::BF16, {9216, n});
            Tensor v = work.alloc(DType::BF16, {4608, n});
            {
                auto convolution = work.scope();
                Tensor qkv = records ? records->conv.view({16896, n}) : work.alloc(DType::BF16, {16896, n});
                if (p.input.qtype == QType::Q8_G32_FP16) {
                    if constexpr (run) {
                        ops::gdn_input_proj(x, p.input, qkv, z, p.policy, work, stream);
                    } else {
                        const auto bytes = ops::gdn_input_proj_workspace_capacity_bytes(
                            p.input.qtype, 18432, 3072, p.policy, 1, n);
                        if (bytes) { (void)work.alloc_bytes(bytes); }
                    }
                } else {
                    Tensor parent = work.alloc(DType::BF16, {18432, n});
                    project(x, p.input, parent);
                    if constexpr (run) {
                        Tensor* split[] = {&qkv, &z};
                        ops::split_rows(parent, split, stream);
                    }
                }
                if constexpr (run) {
                    if (records) {
                        ops::causal_conv1d_silu_from_states_split(records->conv, p.taps, initial.history,
                                                                  sources, q, k, v, stream);
                    } else if (batch) {
                        ops::causal_conv1d_silu_snapshot_split(qkv.view({16896, 1, n}), p.taps,
                            final_state.history, {}, sources, destinations, q, k, v, stream);
                    } else {
                        ops::causal_conv1d_silu_split(qkv, p.taps, initial.history, final_state.history,
                                                      q, k, v, stream);
                    }
                }
            }
            Tensor logits = work.alloc(DType::BF16, {96, n});
            project(x, p.gates, logits);
            Tensor g, beta;
            if (!batch) {
                g = work.alloc(DType::FP32, {24, n});
                beta = work.alloc(DType::FP32, {3, 24, n});
            }
            if constexpr (run) {
                const ops::GdpGating gates{logits.slice(0, 0, 24), logits.slice(0, 24, 72), p.a_log, p.dt_bias};
                if (records) {
                    const int width = records->conv.ne[1], rows = records->conv.ne[2];
                    auto o = readout.view({64, 24, width, rows});
                    ops::gated_delta_product_replay_record(q.view({128, 24, width, rows}),
                        k.view({384, 24, width, rows}), v.view({192, 24, width, rows}), gates, kScale,
                        initial.recurrent, {}, sources, records->key, records->value, records->gate, o, stream);
                } else if (batch) {
                    auto o = readout.view({64, 24, 1, n});
                    ops::gated_delta_product_batch_update(q.view({128, 24, 1, n}), k.view({384, 24, 1, n}),
                        v.view({192, 24, 1, n}), gates, kScale, final_state.recurrent, sources, destinations, o, stream);
                } else {
                    ops::gdp_gating(gates, g, beta, stream);
                    auto o = readout.view({64, 24, n});
                    ops::gated_delta_product(q.view({128, 24, n}), k.view({384, 24, n}), v.view({192, 24, n}),
                        g, beta, kScale, initial.recurrent, final_state.recurrent, o, stream);
                }
            }
        }
        if constexpr (run) {
            ops::gated_rmsnorm_gate_first(readout.view({64, 24, n}), p.norm, z.view({64, 24, n}), p.eps, y, device);
        }
    }
    project(y.view({1536, n}), p.output, out);
}

} // namespace

std::size_t gdp_workspace_bytes(const GdpOperands& p, int columns) {
    WorkspaceLayoutBuilder plan;
    GdpState state;
    Tensor out;
    mixer(p, columns, {}, state, state, {}, {}, out, plan, {});
    return plan.peak_bytes();
}

void gdp_sequence(const GdpOperands& p, const Tensor& x, const GdpState& initial, GdpState& final_state,
                  Tensor& out, WorkspaceArena& work, DeviceExecutionView device) {
    mixer(p, x.ne[1], x, initial, final_state, {}, {}, out, work, device);
}

void gdp_decode(const GdpOperands& p, const Tensor& x, GdpState& pool, const Tensor& sources,
                const Tensor& destinations, Tensor& out, WorkspaceArena& work, DeviceExecutionView device) {
    if (!sources.data || !destinations.data || x.ne[1] > 8) {
        throw std::invalid_argument("Mistral 5 GDP decode slots");
    }
    mixer(p, x.ne[1], x, pool, pool, sources, destinations, out, work, device);
}

void gdp_verify(const GdpOperands& p, const Tensor& x, const GdpState& pool, const Tensor& sources,
                GdnReplayRecordLayer records, Tensor& out, WorkspaceArena& work, DeviceExecutionView device) {
    const int width = records.conv.ne[1], rows = records.conv.ne[2];
    if (!sources.data || rows < 1 || rows > 8 || width < 2 || width > (rows == 1 ? 64 : 16) ||
        rows * width != x.ne[1]) {
        throw std::invalid_argument("Mistral 5 GDP replay dimensions");
    }
    GdpState unused;
    mixer(p, x.ne[1], x, pool, unused, sources, {}, out, work, device, &records);
}

} // namespace infernix::models::mistral5
