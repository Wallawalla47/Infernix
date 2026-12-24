#include "models/mistral5/execution/gdp.h"

#include "core/layout.h"
#include "infernix/ops/causal_conv1d_silu.h"
#include "infernix/ops/gated_delta_product.h"
#include "infernix/ops/gated_rmsnorm.h"
#include "infernix/ops/gdn_input_proj.h"
#include "infernix/ops/lossless_ops.h"
#include "infernix/ops/rows.h"
#include "models/mistral5/execution/projection.h"
#include "models/mistral5/execution/trunk.h"

#include <stdexcept>
#include <type_traits>

namespace infernix::models::mistral5 {
namespace {

constexpr float kScale = 0.08838834764831844F; // 1/sqrt(128)

template <class Arena>
void mixer(const GdpOperands& p, int n, const Tensor& x, const GdpState& initial, GdpState& final_state,
           const Tensor& sources, const Tensor& destinations, Tensor& out, Arena& work, DeviceExecutionView device,
           GdnReplayRecordLayer* records = nullptr, Tensor trace = {}) {
    constexpr bool run = std::is_same_v<Arena, WorkspaceArena>;
    const bool batch = sources.data != nullptr;
    const auto stream = device.stream;
    if (n < 1 || p.input.n != 18432 || p.input.k != 3072 || p.gates.n != 96 || p.gates.k != 3072 ||
        p.output.n != 3072 || p.output.k != 1536 || p.gates.qtype != QType::BF16 ||
        (p.input.qtype != QType::BF16 && p.input.qtype != QType::Q8_G32_FP16 &&
         (p.lossless || p.input.qtype != QType::BF16_P12))) {
        throw std::invalid_argument("Mistral 5 GDP projection shape or format");
    }
    if (p.lossless && records) { throw std::invalid_argument("lossless GDP requires direct state updates"); }
    auto* cursor = static_cast<std::byte*>(trace.data);
    std::size_t remaining = cursor ? trace.bytes() : 0;
    const auto capture = [&](const Tensor& value) {
        if (!cursor) { return; }
        const auto bytes = value.bytes();
        if (value.dtype != DType::BF16 || !value.is_contiguous() || bytes > remaining) {
            throw std::invalid_argument("invalid GDP capture source");
        }
        CUDA_CHECK(cudaMemcpyAsync(cursor, value.data, bytes, cudaMemcpyDeviceToDevice, stream));
        cursor += bytes;
        remaining -= bytes;
    };
    if (cursor) {
        if (!p.lossless || batch || trace.dtype != DType::BF16 || !trace.is_contiguous() ||
            trace.bytes() != 2ULL * kGdpTraceWidth * n) {
            throw std::invalid_argument("GDP probe needs a contiguous lossless prefill capture");
        }
        capture(x);
    }
    // The Q8 input has wide tiles whose bits do not depend on the width on the int8 route alone.
    const auto input_policy = p.input.qtype == QType::Q8_G32_FP16 && p.routes == ops::LinearRoutes::Exact
                                  ? ops::LinearPolicy::A16ColumnInvariant : p.policy;
    const auto project = [&](const Tensor& in, const Weight& weight, Tensor& result, LoraGroup LoraLayer::* site) {
        project_columns(in, weight, result, n, p.policy, p.lossless, work, stream);
        adapt_projection(p.lora, site, in, result, n, p.lossless, work, stream);
    };
    auto frame = work.scope();
    Tensor y = work.alloc(DType::BF16, {64, 24, n});
    {
        auto norm = work.scope();
        Tensor z = work.alloc(DType::BF16, {1536, n});
        Tensor readout = work.alloc(DType::BF16, {1536, n});
        {
            auto recurrence = work.scope();
            Tensor q, k, v, convolved, zero;
            if (p.lossless) {
                convolved = work.alloc(DType::BF16, {16896, n});
                if (!batch) {
                    zero = work.alloc(DType::I32, {1});
                    if constexpr (run) {
                        CUDA_CHECK(cudaMemsetAsync(zero.data, 0, sizeof(int), stream));
                        const auto copy = [stream](const Tensor& src, Tensor& dst) {
                            if (src.bytes() != dst.bytes()) { throw std::invalid_argument("GDP state extent"); }
                            if (src.data != dst.data) {
                                CUDA_CHECK(cudaMemcpyAsync(dst.data, src.data, src.bytes(), cudaMemcpyDeviceToDevice,
                                                           stream));
                            }
                        };
                        copy(initial.history, final_state.history);
                        copy(initial.recurrent, final_state.recurrent);
                    }
                }
            } else {
                q = work.alloc(DType::BF16, {3072, n});
                k = work.alloc(DType::BF16, {9216, n});
                v = work.alloc(DType::BF16, {4608, n});
            }
            // Allocated before the input projection's scratch, beside which it may be written.
            Tensor logits = work.alloc(DType::BF16, {96, n});
            const bool beside = p.beside && batch && !p.lossless && !(p.lora && p.lora->gates.count) && !projection_scratch(p.gates, n, p.policy, false);
            if constexpr (run) {
                if (beside) {
                    p.beside->ready.record(stream);
                    p.beside->ready.wait(p.beside->stream);
                    project_columns(x, p.gates, logits, n, p.policy, false, work, p.beside->stream);
                    p.beside->done.record(p.beside->stream);
                }
            }
            {
                auto convolution = work.scope();
                Tensor qkv = records ? records->conv.view({16896, n}) : work.alloc(DType::BF16, {16896, n});
                if (!p.lossless && p.input.qtype == QType::Q8_G32_FP16) {
                    if constexpr (run) {
                        ops::gdn_input_proj(x, p.input, qkv, z, input_policy, work, stream, p.routes);
                    } else {
                        auto scratch = work.scope();
                        const auto bytes = ops::gdn_input_proj_workspace_capacity_bytes(
                            p.input.qtype, 18432, 3072, input_policy, 1, n, p.routes);
                        if (bytes) { (void)work.alloc_bytes(bytes); }
                    }
                    adapt_projection(p.lora, &LoraLayer::input, x, qkv, n, false, work, stream, &z);
                } else if (!p.lossless && !column_invariant(p.policy) && decodes_rows(p.input, n, p.policy)) {
                    // The unpacked matrix writes both parts itself.
                    auto scratch = work.scope();
                    auto rows = work.alloc(DType::BF16, {p.input.k, p.input.n});
                    if constexpr (run) {
                        ops::bf16_p12_decode(p.input, rows, stream);
                        ops::gdn_input_proj(x, decoded_weight(p.input, rows), qkv, z, p.policy, work, stream);
                    }
                    adapt_projection(p.lora, &LoraLayer::input, x, qkv, n, false, work, stream, &z);
                } else {
                    Tensor parent = work.alloc(DType::BF16, {18432, n});
                    project(x, p.input, parent, &LoraLayer::input);
                    if constexpr (run) {
                        capture(parent);
                        Tensor* split[] = {&qkv, &z};
                        ops::split_rows(parent, split, stream);
                    }
                }
                if constexpr (run) {
                    if (p.lossless) {
                        ops::lossless_causal_conv_slots(qkv, p.taps, batch ? n : 1, final_state.history,
                                                        batch ? sources : zero, batch ? destinations : zero,
                                                        convolved, stream);
                        q = convolved.slice(0, 0, 3072);
                        k = convolved.slice(0, 3072, 9216);
                        v = convolved.slice(0, 12288, 4608);
                    } else if (records) {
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
            if (!beside) { project(x, p.gates, logits, &LoraLayer::gates); }
            else if constexpr (run) { p.beside->done.wait(stream); }
            Tensor g, beta;
            if (p.lossless || !batch) {
                g = work.alloc(DType::FP32, {24, n});
                beta = work.alloc(DType::FP32, {3, 24, n});
            }
            if constexpr (run) {
                capture(logits);
                const ops::GdpGating gates{logits.slice(0, 0, 24), logits.slice(0, 24, 72), p.a_log, p.dt_bias};
                if (p.lossless) {
                    ops::lossless_gdp_gates(logits.slice(0, 0, 24), logits.slice(0, 24, 72), p.a_log, p.dt_bias,
                                            g, beta, stream);
                    ops::lossless_gated_delta_product(q, k, v, g, beta, batch ? n : 1, final_state.recurrent,
                                                      batch ? sources : zero, batch ? destinations : zero,
                                                      readout, stream);
                } else if (records) {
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
                        g, beta, kScale, initial.recurrent, final_state.recurrent, o, stream, p.arithmetic);
                }
            }
        }
        if constexpr (run) {
            capture(readout);
            if (p.lossless) {
                ops::lossless_rmsnorm_gate_first(readout.view({64, 24, n}), z.view({64, 24, n}), p.norm,
                                                p.eps, y, stream);
            } else {
                ops::gated_rmsnorm_gate_first(readout.view({64, 24, n}), p.norm, z.view({64, 24, n}), p.eps, y, device);
            }
        }
    }
    capture(y);
    project(y.view({1536, n}), p.output, out, &LoraLayer::output);
    capture(out);
    if (remaining) { throw std::runtime_error("incomplete GDP capture"); }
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
                  Tensor& out, WorkspaceArena& work, DeviceExecutionView device, Tensor trace) {
    mixer(p, x.ne[1], x, initial, final_state, {}, {}, out, work, device, nullptr, trace);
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
