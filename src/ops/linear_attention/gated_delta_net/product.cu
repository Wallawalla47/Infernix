#include "infernix/ops/gated_delta_product.h"

#include "core/device.h"
#include "core/pdl.cuh"
#include "ops/linear_attention/gated_delta_net/chunked/launch.h"
#include "ops/linear_attention/gated_delta_net/product.cuh"

#include <cuda_bf16.h>

#include <cmath>
#include <cstdint>
#include <iterator>
#include <stdexcept>
#include <string>

namespace infernix::ops {
namespace detail::gated_delta_net {

// The kernels wait before their first read: the state slots' writers (a previous call, a restore or a fold) are not
// known to be far enough back in the stream for a read ahead of the wait.
__global__ void __launch_bounds__(kWarpSize* kNumWarps, 2)
    gdp_recurrent_direct_kernel(GdpDirectAccess access, std::int32_t width) {
    const RecurrentCoordinates coord = access.coordinates();
    pdl::enter_streaming();
    __align__(16) float state[kDvPerWarp][kQkPerLane];
    load_state_tile(state, access.state_read_base(coord), coord);
    run_gdp_sequence<GdpOutputEffects>(state, access, coord, width);
    store_state_tile(state, access.state_write_base(coord), coord);
}

// Give each warp two state rows and fetch eight independent inputs.
// State updates remain serial. Each lane owns four consecutive keys.
inline constexpr int kPromptRows = 2, kPromptColumns = 8;
// Packets of four tokens: the next one's loads are issued before the current one is computed, so the serial updates
// cover their latency (240 registers, as many blocks an SM as one packet of eight at 172).
inline constexpr int kPromptPacket = 4;
template <int Warps>
__global__ void __launch_bounds__(kWarpSize * Warps, 8 / Warps)
    gdp_recurrent_prompt_kernel(GdpDirectAccess access, std::int32_t width) {
    constexpr int Rows = kPromptRows, Columns = kPromptPacket;
    auto coord = access.coordinates();
    coord.dv_base = (blockIdx.z * Warps + threadIdx.y) * Rows;
    pdl::enter_streaming();
    __align__(16) float state[Rows][kQkPerLane];
#pragma unroll
    for (int r = 0; r < Rows; ++r) {
        load_qk_lane(state[r], access.state_read_base(coord) + (coord.dv_base + r) * kStateDim, coord.dqk_base);
    }
    struct Packet {
        RawQkLane key[kGdpSteps], q;
        float v[kGdpSteps], beta[kGdpSteps], g;
    };
    const auto fetch = [&](Packet (&input)[Columns], int start) {
#pragma unroll
        for (int col = 0; col < Columns; ++col) {
            const int t = min(start + col, width - 1);
            auto& in = input[col];
            access.gates(coord, t, in.g, in.beta);
#pragma unroll
            for (int j = 0; j < kGdpSteps; ++j) {
                in.key[j] = load_raw_qk_lane(access.key_ptr(coord, t, j), coord.dqk_base);
                in.v[j] = coord.lane < Rows
                    ? __bfloat162float(access.value_ptr(coord, t, j)[coord.dv_base + coord.lane]) : 0.0f;
            }
            in.q = load_raw_qk_lane(access.query_ptr(coord, t), coord.dqk_base);
        }
    };
    const auto compute = [&](Packet (&input)[Columns], int start) {
#pragma unroll
        for (int col = 0; col < Columns; ++col) {
            const int t = start + col;
            if (t >= width) { continue; }
            auto& in = input[col];
            normalize_gdp_token<true>(in.key, in.q, coord.lane);
#pragma unroll
            for (int j = 0; j < kGdpSteps; ++j) {
                if (j == 0) { apply_gdp_step<true>(state, in.key[j].value, coord.lane, in.v[j], expf(in.g), in.beta[j]); }
                else { apply_gdp_step<false>(state, in.key[j].value, coord.lane, in.v[j], 1.0f, in.beta[j]); }
            }
            float partial[Rows];
#pragma unroll
            for (int r = 0; r < Rows; ++r) {
                float sum = 0.0f;
#pragma unroll
                for (int c = 0; c < kQkPerLane; ++c) { sum += state[r][c] * in.q.value[c]; }
                partial[r] = sum;
            }
            constexpr int kShare = kWarpSize / Rows;
            const float sum      = scatter_sums(partial, coord.lane);
            if (coord.lane % kShare == 0) {
                access.output_ptr(coord, t)[coord.dv_base + coord.lane / kShare] = __float2bfloat16(sum * access.scale);
            }
        }
    };
    Packet packets[2][Columns];
    fetch(packets[0], 0);
    for (int start = 0; start < width; start += 2 * Columns) {
        if (start + Columns < width) { fetch(packets[1], start + Columns); }
        compute(packets[0], start);
        if (start + 2 * Columns < width) { fetch(packets[0], start + 2 * Columns); }
        if (start + Columns < width) { compute(packets[1], start + Columns); }
    }
#pragma unroll
    for (int r = 0; r < Rows; ++r) {
        store_qk_lane(state[r], access.state_write_base(coord) + (coord.dv_base + r) * kStateDim, coord.dqk_base);
    }
}

__global__ void __launch_bounds__(kWarpSize* kNumWarps, 2)
    gdp_recurrent_batch_update_kernel(GdpBatchUpdateAccess access) {
    const RecurrentCoordinates coord = access.coordinates();
    pdl::enter_streaming();
    __align__(16) float state[kDvPerWarp][kQkPerLane];
    load_state_tile(state, access.state_read_base(coord), coord);
    run_gdp_sequence<GdpOutputEffects>(state, access, coord, 1);
    store_state_tile(state, access.state_write_base(coord), coord);
}

// The verification record: the row's gates staged first, then the direct form's sequence over its valid columns.
__global__ void __launch_bounds__(kWarpSize* kNumWarps, 2)
    gdp_record_kernel(const __grid_constant__ GdpRecordAccess access) {
    __shared__ GdpStagedGates staged;
    const RecurrentCoordinates coord = access.coordinates();
    pdl::enter_streaming();
    const std::int32_t valid = access.active_columns(coord);
    access.stage_gates(coord, valid, staged);
    __align__(16) float state[kDvPerWarp][kQkPerLane];
    load_state_tile(state, access.state_read_base(coord), coord);
    __syncthreads();
    const GdpRecordView view{access, staged, access.scale};
    run_gdp_sequence<GdpRecordEffects>(state, view, coord, valid);
    zero_output_suffix(view, coord, valid, access.width);
}

// The verification-tree record: recurrent_tree_walk_kernel's walk (build_tree_walk; branch states in Slots shared
// slots, deeper nestings rebuilt from the initial state) with GDP tokens.
template <int Slots>
__global__ void __launch_bounds__(kWarpSize* kNumWarps, 2)
    gdp_tree_walk_kernel(const __grid_constant__ GdpRecordAccess access, const SpeculativeTreeRow* __restrict__ trees) {
    __shared__ TreeWalkShared<Slots> walk;
    __shared__ GdpStagedGates staged;
    const RecurrentCoordinates coord = access.coordinates();
    const SpeculativeTreeRow& row    = trees[coord.batch];
    const int thread                 = coord.warp * kWarpSize + coord.lane;
    pdl::enter_streaming();
    const std::int32_t valid = access.active_columns(coord);
    const std::int32_t live  = row.tree != 0 ? min(max(row.nodes, 0), access.width) : valid;
    if (thread == 0) {
        if (row.tree != 0) {
            walk.count = build_tree_walk<Slots>(row, walk.steps);
        } else {
            for (int c = 0; c < valid; ++c) {
                walk.steps[c] = {static_cast<std::int8_t>(c), kTreeWalkContinue, kTreeWalkNoSlot, 0};
            }
            walk.count = valid;
        }
    }
    access.stage_gates(coord, live, staged);
    __align__(16) float state[kDvPerWarp][kQkPerLane];
    load_state_tile(state, access.state_read_base(coord), coord);
    __syncthreads();
    const GdpRecordView view{access, staged, access.scale};
    const int count = walk.count;
    if (count > 0) {
        TreeWalkStep step = walk.steps[0];
        GdpTokenInputs in = load_gdp_token<true>(view, coord, step.column);
        normalize_gdp_token<true>(in.key, in.query, coord.lane);
        for (int i = 0; i < count; ++i) {
            const int column = step.column;
            if (step.restore >= 0) {
                restore_state_tile(state, walk.saved[step.restore], thread);
            } else if (step.restore == kTreeWalkReplay) {
                gdp_replay_root_path(state, view, coord, row, row.parent[column]);
            }
            access.store_token(coord, column, in);
            apply_gdp_token(state, in, coord.lane);
            if (step.save >= 0) { save_state_tile(state, walk.saved[step.save], thread); }
            const RawQkLane query = in.query;
            if (i + 1 < count) {
                step = walk.steps[i + 1];
                in   = load_gdp_token<true>(view, coord, step.column);
                normalize_gdp_token<true>(in.key, in.query, coord.lane);
            }
            store_readout(state, query.value, view.scale, coord, view.output_ptr(coord, column));
        }
    }
    zero_output_suffix(view, coord, live, access.width);
}

// gdn_replay_fold's GDP geometry: a row's committed columns replayed from its source slot into its destination, then
// the convolution history.
__global__ void __launch_bounds__(kWarpSize* kNumWarps, 2)
    gdp_fold_kernel(const __grid_constant__ GdpFoldAccess access) {
    const RecurrentCoordinates coord = access.coordinates();
    const GdnReplayFoldKernelRow row = access.row_of(coord.batch);
    if (row.commit_columns == 0) { return; }
    __align__(16) float state[kDvPerWarp][kQkPerLane];
    load_state_tile(state, access.state_base(coord, row.source_state_slot), coord);
    run_gdp_sequence<GdpFoldEffects>(state, access, coord, row.commit_columns);
    store_state_tile(state, access.state_base(coord, row.destination_state_slot), coord);
    access.publish_final_conv_history(coord, row.commit_columns);
}

void launch_gdp_replay_fold(const GdnReplayRecords& records, LinearAttentionStateAllLayersView states,
                            const GdnReplayFoldKernelRows& rows, const GdnReplayFoldDeviceRows* device_rows,
                            std::int32_t active_rows, cudaStream_t stream) {
    GdpFoldAccess access{static_cast<const __nv_bfloat16*>(records.key.data),
                         static_cast<const __nv_bfloat16*>(records.value.data),
                         static_cast<const float*>(records.gate.data),
                         static_cast<const __nv_bfloat16*>(records.conv.data),
                         static_cast<float*>(states.recurrent_layer0.data),
                         static_cast<__nv_bfloat16*>(states.conv_layer0.data),
                         states.recurrent_layer_stride_bytes / static_cast<std::int64_t>(sizeof(float)),
                         states.conv_layer_stride_bytes / static_cast<std::int64_t>(sizeof(__nv_bfloat16)),
                         records.spec.record_capacity,
                         records.spec.width,
                         rows};
    if (device_rows != nullptr) {
        access.device_slots  = device_rows->slots;
        access.device_commit = device_rows->commit_columns;
        access.slot_count    = states.spec.slot_count;
    }
    const dim3 grid(static_cast<unsigned>(kGdpHeads), static_cast<unsigned>(active_rows),
                    static_cast<unsigned>(kGdpFoldLayers * kGdpStateTiles));
    gdp_fold_kernel<<<grid, dim3(kWarpSize, kNumWarps, 1), 0, stream>>>(access);
    CUDA_CHECK(cudaGetLastError());
}

// gdp_gating: one (head, column) an item, the batch update's in-place arithmetic (gdp_gate_values).
__global__ void gdp_gating_kernel(GdpRawGates raw, float* g, float* beta, std::int64_t items) {
    pdl::enter(); // a programmatic dependent of the gating projection
    const std::int64_t start  = blockIdx.x * static_cast<std::int64_t>(blockDim.x) + threadIdx.x;
    const std::int64_t stride = static_cast<std::int64_t>(gridDim.x) * blockDim.x;
    for (std::int64_t i = start; i < items; i += stride) {
        const std::int64_t column = i / kGdpHeads;
        const int h               = static_cast<int>(i % kGdpHeads);
        const __nv_bfloat16* logits = raw.beta_logits + column * raw.beta_ld + h * kGdpSteps;
        float values[kGdpSteps];
        gdp_gate_values<kGdpSteps>(raw.decay[column * raw.decay_ld + h], logits, raw.a_log[h], raw.dt_bias[h], g[i],
                                   values);
#pragma unroll
        for (int j = 0; j < kGdpSteps; ++j) { beta[i * kGdpSteps + j] = values[j]; }
    }
}

// A gating row's column stride in elements: a single column has none of its own (its rows are contiguous either way).
inline std::int64_t column_stride(const Tensor& t) {
    return t.ne[1] == 1 ? std::int64_t{t.ne[0]} : t.nb[1] / static_cast<std::int64_t>(sizeof(__nv_bfloat16));
}

inline GdpRawGates raw_gates(const GdpGating& gating) {
    return {static_cast<const __nv_bfloat16*>(gating.decay.data),
            static_cast<const __nv_bfloat16*>(gating.beta_logits.data),
            column_stride(gating.decay),
            column_stride(gating.beta_logits),
            static_cast<const float*>(gating.A_log.data),
            static_cast<const float*>(gating.dt_bias.data)};
}

inline GdpColumnAccess column_access(const Tensor& q, const Tensor& k, const Tensor& v, Tensor& out) {
    return {static_cast<const __nv_bfloat16*>(q.data),
            static_cast<const __nv_bfloat16*>(k.data),
            static_cast<const __nv_bfloat16*>(v.data),
            static_cast<__nv_bfloat16*>(out.data),
            head_map::of(q.ne[1], v.ne[1])};
}

} // namespace detail::gated_delta_net

namespace {

namespace gdp = detail::gated_delta_net;

[[noreturn]] void refuse(const std::string& message) {
    throw std::invalid_argument("gated_delta_product: " + message);
}

void require(const Tensor& t, DType dtype, std::int32_t n0, std::int32_t n1, std::int32_t n2, std::int32_t n3,
             const char* name) {
    if (t.dtype != dtype) { refuse(std::string(name) + " has the wrong dtype"); }
    if (t.ne[0] != n0 || t.ne[1] != n1 || t.ne[2] != n2 || t.ne[3] != n3) {
        refuse(std::string("invalid shape for ") + name);
    }
    if (!t.is_contiguous() || t.data == nullptr) { refuse(std::string(name) + " must be contiguous and non-null"); }
}

// A gating projection's rows over `columns` columns: BF16 [rows, columns], each column's rows contiguous, columns at an
// element stride of at least `rows`.
void require_gating_rows(const Tensor& t, std::int32_t rows, std::int32_t columns, const char* name) {
    if (t.dtype != DType::BF16 || t.data == nullptr) { refuse(std::string(name) + " must be non-null BF16"); }
    if (t.ne[0] != rows || t.ne[1] != columns || t.ne[2] != 1 || t.ne[3] != 1) {
        refuse(std::string("invalid shape for ") + name);
    }
    constexpr std::int64_t kElement = sizeof(__nv_bfloat16);
    if (t.nb[0] != kElement ||
        (columns > 1 && (t.nb[1] % kElement != 0 || t.nb[1] < static_cast<std::int64_t>(rows) * kElement))) {
        refuse(std::string(name) + "'s rows must be contiguous, its columns at a stride of at least its rows");
    }
}

// The gating rows of `heads` heads over `columns` columns, and their decay parameters.
void require_gating(const GdpGating& gating, std::int32_t heads, std::int32_t columns) {
    require_gating_rows(gating.decay, heads, columns, "decay");
    require_gating_rows(gating.beta_logits, kGdpSteps * heads, columns, "beta_logits");
    require(gating.A_log, DType::FP32, heads, 1, 1, 1, "A_log");
    require(gating.dt_bias, DType::FP32, heads, 1, 1, 1, "dt_bias");
}

// The bytes a gating-row tensor spans, from its first row to its last column's last row.
std::int64_t spanned_bytes(const Tensor& t) {
    return (static_cast<std::int64_t>(t.ne[1]) - 1) * t.nb[1] + static_cast<std::int64_t>(t.ne[0]) * t.nb[0];
}

bool overlaps(const void* a, std::int64_t a_bytes, const void* b, std::int64_t b_bytes) {
    const auto* x = static_cast<const char*>(a);
    const auto* y = static_cast<const char*>(b);
    return x < y + b_bytes && y < x + a_bytes;
}

// The operands of both forms over T tokens and B rows: H from q, which must have the GDP's heads.
std::int32_t require_operands(const Tensor& q, const Tensor& k, const Tensor& v, float scale, const Tensor& out,
                              std::int32_t tokens, std::int32_t rows) {
    const std::int32_t heads = q.ne[1];
    if (heads <= 0 || tokens <= 0) { refuse("heads and T must be positive"); }
    require(q, DType::BF16, kGdpKeyDim, heads, tokens, rows, "q");
    require(k, DType::BF16, kGdpSteps * kGdpKeyDim, heads, tokens, rows, "k");
    require(v, DType::BF16, kGdpSteps * kGdpValueDim, heads, tokens, rows, "v");
    require(out, DType::BF16, kGdpValueDim, heads, tokens, rows, "out");
    const float expected = 1.0f / std::sqrt(static_cast<float>(kGdpKeyDim));
    if (!(std::abs(scale - expected) <= 1.0e-6f)) { refuse("scale must be 1/sqrt(128)"); }
    return heads;
}

bool aligned(const Tensor& t, std::uintptr_t bytes) {
    return reinterpret_cast<std::uintptr_t>(t.data) % bytes == 0;
}

// The bytes an argument occupies (a strided gating tensor: its first row to its last column's last row).
std::int64_t occupied_bytes(const Tensor& t) {
    return t.ne[1] > 1 && !t.is_contiguous() ? spanned_bytes(t) : static_cast<std::int64_t>(t.bytes());
}

// The record forms' arguments: returns H. The outputs (records and out) overlap neither each other nor an input.
std::int32_t require_record(const Tensor& q, const Tensor& k, const Tensor& v, const GdpGating& gating, float scale,
                            const Tensor& states, const Tensor& valid_columns, const Tensor& initial_state_slots,
                            const Tensor* tree_rows, const Tensor& key_record, const Tensor& value_record,
                            const Tensor& gate_record, const Tensor& out, std::int32_t max_width) {
    const std::int32_t width = q.ne[2], rows = q.ne[3];
    if (width < 2 || width > max_width || rows < 1 || rows > 8) {
        refuse("a record takes W = 2.." + std::to_string(max_width) + " columns and B = 1..8 rows");
    }
    const std::int32_t heads = require_operands(q, k, v, scale, out, width, rows);
    require_gating(gating, heads, width * rows);
    if (states.ne[3] <= 0) { refuse("states must hold a slot"); }
    require(states, DType::FP32, kGdpKeyDim, kGdpValueDim, heads, states.ne[3], "states");
    if (!aligned(states, 16) || !aligned(q, 8) || !aligned(k, 8)) { refuse("states, q and k must be aligned"); }
    if (valid_columns.data != nullptr || tree_rows != nullptr) {
        require(valid_columns, DType::I32, rows, 1, 1, 1, "valid_columns");
    }
    require(initial_state_slots, DType::I32, rows, 1, 1, 1, "initial_state_slots");
    require(key_record, DType::BF16, kGdpSteps * kGdpKeyDim, heads, width, rows, "key_record");
    require(value_record, DType::BF16, kGdpSteps * kGdpValueDim, heads, width, rows, "value_record");
    require(gate_record, DType::FP32, 1 + kGdpSteps, heads, width, rows, "gate_record");
    if (!aligned(key_record, 8)) { refuse("key_record must be 8-byte aligned"); }
    const Tensor* const outputs[] = {&key_record, &value_record, &gate_record, &out};
    const Tensor* const inputs[]  = {&q, &k, &v, &gating.decay, &gating.beta_logits, &gating.A_log, &gating.dt_bias,
                                     &states, &valid_columns, &initial_state_slots, tree_rows};
    for (std::size_t i = 0; i < std::size(outputs); ++i) {
        const Tensor& output = *outputs[i];
        const auto bytes     = static_cast<std::int64_t>(output.bytes());
        for (std::size_t j = 0; j < i; ++j) {
            if (overlaps(output.data, bytes, outputs[j]->data, static_cast<std::int64_t>(outputs[j]->bytes()))) {
                refuse("the records and out must not overlap");
            }
        }
        for (const Tensor* input : inputs) {
            if (input != nullptr && input->data != nullptr &&
                overlaps(output.data, bytes, input->data, occupied_bytes(*input))) {
                refuse("the records and out must not overlap an input");
            }
        }
    }
    return heads;
}

gdp::GdpRecordAccess record_access(const Tensor& q, const Tensor& k, const Tensor& v, const GdpGating& gating,
                                   float scale, const Tensor& states, const Tensor& valid_columns,
                                   const Tensor& initial_state_slots, Tensor& key_record, Tensor& value_record,
                                   Tensor& gate_record, Tensor& out) {
    return {gdp::column_access(q, k, v, out),
            gdp::raw_gates(gating),
            static_cast<const float*>(states.data),
            static_cast<const std::int32_t*>(valid_columns.data),
            static_cast<const std::int32_t*>(initial_state_slots.data),
            static_cast<__nv_bfloat16*>(key_record.data),
            static_cast<__nv_bfloat16*>(value_record.data),
            static_cast<float*>(gate_record.data),
            q.ne[2],
            static_cast<std::int64_t>(q.ne[1]) * gdp::kGdpHeadState,
            scale};
}

} // namespace

void gdp_gating(const GdpGating& gating, Tensor& g, Tensor& beta, cudaStream_t stream) {
    const std::int32_t columns = g.ne[1];
    if (columns <= 0) { refuse("gdp_gating needs a positive column count"); }
    require_gating(gating, kGdpHeads, columns);
    require(g, DType::FP32, kGdpHeads, columns, 1, 1, "g");
    require(beta, DType::FP32, kGdpSteps, kGdpHeads, columns, 1, "beta");
    const Tensor* const inputs[] = {&gating.decay, &gating.beta_logits, &gating.A_log, &gating.dt_bias};
    for (const Tensor* input : inputs) {
        const std::int64_t bytes = input->ne[1] > 1 ? spanned_bytes(*input) : static_cast<std::int64_t>(input->bytes());
        if (overlaps(input->data, bytes, g.data, static_cast<std::int64_t>(g.bytes())) ||
            overlaps(input->data, bytes, beta.data, static_cast<std::int64_t>(beta.bytes()))) {
            refuse("gdp_gating's outputs must not overlap its inputs");
        }
    }
    if (overlaps(g.data, static_cast<std::int64_t>(g.bytes()), beta.data, static_cast<std::int64_t>(beta.bytes()))) {
        refuse("g and beta must not overlap");
    }
    const std::int64_t items = static_cast<std::int64_t>(kGdpHeads) * columns;
    constexpr int kBlock     = 256;
    const auto grid          = static_cast<unsigned>((items + kBlock - 1) / kBlock);
    CUDA_CHECK(pdl::launch_consumer({dim3(grid), dim3(kBlock), 0, stream}, gdp::gdp_gating_kernel,
                                    gdp::raw_gates(gating), static_cast<float*>(g.data),
                                    static_cast<float*>(beta.data), items));
}

void gated_delta_product(const Tensor& q, const Tensor& k, const Tensor& v, const Tensor& g, const Tensor& beta,
                         float scale, const Tensor& state_in, Tensor& state_out, Tensor& out, cudaStream_t stream,
                         GdpArithmetic arithmetic) {
    const std::int32_t tokens = q.ne[2];
    const std::int32_t heads  = require_operands(q, k, v, scale, out, tokens, 1);
    require(g, DType::FP32, heads, tokens, 1, 1, "g");
    require(beta, DType::FP32, kGdpSteps, heads, tokens, 1, "beta");
    require(state_in, DType::FP32, kGdpKeyDim, kGdpValueDim, heads, 1, "state_in");
    require(state_out, DType::FP32, kGdpKeyDim, kGdpValueDim, heads, 1, "state_out");
    if (arithmetic == GdpArithmetic::Chunked && heads == kGdpHeads && tokens >= kGdpChunkedMinTokens) {
        const auto rows = [](const Tensor& t) { return static_cast<const __nv_bfloat16*>(t.data); };
        gdp::chunked::launch_product({rows(q), rows(k), rows(v), static_cast<const float*>(g.data),
                                      static_cast<const float*>(beta.data), state_in.data, state_out.data,
                                      static_cast<__nv_bfloat16*>(out.data), heads, heads, tokens, scale},
                                     stream);
        return;
    }
    const gdp::GdpDirectAccess access{gdp::column_access(q, k, v, out),
                                      {static_cast<const float*>(g.data), static_cast<const float*>(beta.data)},
                                      static_cast<const float*>(state_in.data), static_cast<float*>(state_out.data),
                                      scale};
    const dim3 block(kWarpSize, gdp::kNumWarps, 1);
    if (heads == kGdpHeads && tokens >= gdp::kPromptColumns) {
        const auto prompt = [&]<int Warps>() {
            constexpr int tiles = kGdpValueDim / (Warps * gdp::kPromptRows);
            const dim3 grid(static_cast<unsigned>(heads), 1, tiles);
            CUDA_CHECK(pdl::launch_consumer({grid, dim3(kWarpSize, Warps), 0, stream},
                                           gdp::gdp_recurrent_prompt_kernel<Warps>, access, tokens));
        };
        // At 4K and 16K, 96 blocks leave room for concurrent expert
        // kernels. Faster overall despite the slower standalone Op.
        if (tokens >= 4096) { prompt.template operator()<8>(); }
        else { prompt.template operator()<4>(); }
        return;
    }
    const dim3 grid(static_cast<unsigned>(heads), 1, static_cast<unsigned>(gdp::kGdpStateTiles));
    CUDA_CHECK(pdl::launch_consumer({grid, block, 0, stream}, gdp::gdp_recurrent_direct_kernel, access, tokens));
}

void gated_delta_product_batch_update(const Tensor& q, const Tensor& k, const Tensor& v, const GdpGating& gating,
                                      float scale, Tensor& states, const Tensor& source_state_slots,
                                      const Tensor& destination_state_slots, Tensor& out, cudaStream_t stream) {
    constexpr std::int32_t kMaximumBatch = 8;
    const std::int32_t batch             = q.ne[3];
    if (batch <= 0 || batch > kMaximumBatch || q.ne[2] != 1) { refuse("a batch update takes B = 1..8 and T = 1"); }
    const std::int32_t heads = require_operands(q, k, v, scale, out, 1, batch);
    require_gating(gating, heads, batch);
    if (states.ne[3] <= 0) { refuse("states must hold a slot"); }
    require(states, DType::FP32, kGdpKeyDim, kGdpValueDim, heads, states.ne[3], "states");
    require(source_state_slots, DType::I32, batch, 1, 1, 1, "source_state_slots");
    require(destination_state_slots, DType::I32, batch, 1, 1, 1, "destination_state_slots");
    const gdp::GdpBatchUpdateAccess access{gdp::column_access(q, k, v, out),
                                           gdp::raw_gates(gating),
                                           static_cast<const float*>(states.data),
                                           static_cast<float*>(states.data),
                                           static_cast<const std::int32_t*>(source_state_slots.data),
                                           static_cast<const std::int32_t*>(destination_state_slots.data),
                                           static_cast<std::int64_t>(heads) * gdp::kGdpHeadState,
                                           scale};
    const dim3 grid(static_cast<unsigned>(heads), static_cast<unsigned>(batch),
                    static_cast<unsigned>(gdp::kGdpStateTiles));
    const dim3 block(kWarpSize, gdp::kNumWarps, 1);
    CUDA_CHECK(pdl::launch_consumer({grid, block, 0, stream}, gdp::gdp_recurrent_batch_update_kernel, access));
}

void gated_delta_product_replay_record(const Tensor& q, const Tensor& k, const Tensor& v, const GdpGating& gating,
                                       float scale, const Tensor& states, const Tensor& valid_columns,
                                       const Tensor& initial_state_slots, Tensor& key_record, Tensor& value_record,
                                       Tensor& gate_record, Tensor& out, cudaStream_t stream) {
    const std::int32_t heads = require_record(q, k, v, gating, scale, states, valid_columns, initial_state_slots,
                                              nullptr, key_record, value_record, gate_record, out,
                                              kGdpRecordMaxWidth);
    const gdp::GdpRecordAccess access = record_access(q, k, v, gating, scale, states, valid_columns,
                                                      initial_state_slots, key_record, value_record, gate_record, out);
    const dim3 grid(static_cast<unsigned>(heads), static_cast<unsigned>(q.ne[3]),
                    static_cast<unsigned>(gdp::kGdpStateTiles));
    CUDA_CHECK(pdl::launch_consumer({grid, dim3(kWarpSize, gdp::kNumWarps, 1), 0, stream}, gdp::gdp_record_kernel,
                                    access));
}

void gated_delta_product_replay_record(const Tensor& q, const Tensor& k, const Tensor& v, const GdpGating& gating,
                                       float scale, const Tensor& states, const Tensor& valid_columns,
                                       const Tensor& initial_state_slots, const Tensor& tree_rows,
                                       Tensor& key_record, Tensor& value_record, Tensor& gate_record, Tensor& out,
                                       cudaStream_t stream) {
    const std::int32_t heads = require_record(q, k, v, gating, scale, states, valid_columns, initial_state_slots,
                                              &tree_rows, key_record, value_record, gate_record, out,
                                              kSpeculativeTreeMaxNodes);
    validate_speculative_tree_rows(tree_rows, q.ne[3], "gated_delta_product_replay_record");
    const gdp::GdpRecordAccess access = record_access(q, k, v, gating, scale, states, valid_columns,
                                                      initial_state_slots, key_record, value_record, gate_record, out);
    const dim3 grid(static_cast<unsigned>(heads), static_cast<unsigned>(q.ne[3]),
                    static_cast<unsigned>(gdp::kGdpStateTiles));
    // Two slots hold every branch nesting of a tree with at most four side columns; deeper nestings rebuild their
    // branch state (recurrent_tree_walk_kernel's choice).
    CUDA_CHECK(pdl::launch_consumer({grid, dim3(kWarpSize, gdp::kNumWarps, 1), 0, stream},
                                    gdp::gdp_tree_walk_kernel<2>, access,
                                    static_cast<const SpeculativeTreeRow*>(tree_rows.data)));
}

} // namespace infernix::ops
