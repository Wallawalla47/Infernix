#pragma once

#include "ops/common/bf16_vector.cuh"
#include "ops/common/packed_rows.cuh"
#include "core/pdl.cuh"
#include "ops/linear_attention/gated_delta_net/common.cuh"
#include "ops/linear_attention/gated_delta_net/launch.h"
#include "ops/kernel/gdn_gate_values.cuh"
#include "ops/kernel/rmsnorm.cuh"
#include "infernix/ops/speculative_tree.h"

#include <cuda_bf16.h>
#include <cuda_fp16.h>

#include <cstdint>
#include <stdexcept>

namespace infernix::ops::detail::gated_delta_net {

inline constexpr int kDvPerWarp = 4;
inline constexpr int kNumWarps  = 4;
inline constexpr int kBlockDv   = kNumWarps * kDvPerWarp;
inline constexpr int kQkPerLane = kStateDim / kWarpSize;

static_assert(kStateDim % kWarpSize == 0);
static_assert(kQkPerLane == 4);
static_assert(kStateDim % kBlockDv == 0);

// A lane's four state values. The pool stores FP32, or FP16 under fp16-gdn-state: then the values widen
// exactly on load and round to nearest even on store, saturating at FP16's largest finite value
// (saturate_fp16_state), and every transition between runs in FP32.
__device__ __forceinline__ void load_qk_lane(float (&reg)[kQkPerLane], const float* base,
                                             std::uint32_t dqk_base) {
    store_vec(reg, load_vec<float4>(base + dqk_base));
}

struct Fp16x4Pack {
    __half2 pair[2];
};

__device__ __forceinline__ void load_qk_lane(float (&reg)[kQkPerLane], const __half* base,
                                             std::uint32_t dqk_base) {
    const Fp16x4Pack packed = load_vec<Fp16x4Pack>(base + dqk_base);
    const float2 lo         = __half22float2(packed.pair[0]);
    const float2 hi         = __half22float2(packed.pair[1]);
    reg[0]                  = lo.x;
    reg[1]                  = lo.y;
    reg[2]                  = hi.x;
    reg[3]                  = hi.y;
}

__device__ __forceinline__ void store_qk_lane(const float (&reg)[kQkPerLane], float* base,
                                              std::uint32_t dqk_base) {
    store_vec(base + dqk_base, load_vec<float4>(reg));
}

__device__ __forceinline__ void store_qk_lane(const float (&reg)[kQkPerLane], __half* base,
                                              std::uint32_t dqk_base) {
    Fp16x4Pack packed;
    packed.pair[0] = __floats2half2_rn(saturate_fp16_state(reg[0]), saturate_fp16_state(reg[1]));
    packed.pair[1] = __floats2half2_rn(saturate_fp16_state(reg[2]), saturate_fp16_state(reg[3]));
    store_vec(base + dqk_base, packed);
}

inline constexpr float kQkL2NormEps = 1.0e-6f;

// Four sums over a warp, each warp_sum's value (the xor tree 16, 8, 4, 2, 1; x + y = y + x, so every lane of a pair holds the same bits),
// by a reduce-scatter in that order: at 16 a lane keeps two of the sums and trades the other two with its partner, at 8 one of the two;
// 4, 2 and 1 then fold within the quarter. The eight lanes of quarter i, 8 i to 8 i + 7, end with sum i: 6 shuffles instead of 20.
__device__ __forceinline__ float scatter_sums(const float (&partial)[4], int lane) {
    const bool upper16 = (lane & 16) != 0, upper8 = (lane & 8) != 0;
    const float h0 = (upper16 ? partial[2] : partial[0]) +
                     __shfl_xor_sync(kFullWarpMask, upper16 ? partial[0] : partial[2], 16);
    const float h1 = (upper16 ? partial[3] : partial[1]) +
                     __shfl_xor_sync(kFullWarpMask, upper16 ? partial[1] : partial[3], 16);
    float s = (upper8 ? h1 : h0) + __shfl_xor_sync(kFullWarpMask, upper8 ? h0 : h1, 8);
    s += __shfl_xor_sync(kFullWarpMask, s, 4);
    s += __shfl_xor_sync(kFullWarpMask, s, 2);
    s += __shfl_xor_sync(kFullWarpMask, s, 1);
    return s;
}

// Two such sums, one for each half of the warp: 5 shuffles instead of 10.
__device__ __forceinline__ float scatter_sums(const float (&partial)[2], int lane) {
    const bool upper = (lane & 16) != 0;
    float s          = (upper ? partial[1] : partial[0]) + __shfl_xor_sync(kFullWarpMask, upper ? partial[0] : partial[1], 16);
    s += __shfl_xor_sync(kFullWarpMask, s, 8);
    s += __shfl_xor_sync(kFullWarpMask, s, 4);
    s += __shfl_xor_sync(kFullWarpMask, s, 2);
    s += __shfl_xor_sync(kFullWarpMask, s, 1);
    return s;
}

struct RawQkLane {
    Bf16x4Pack bits;
    float value[kQkPerLane];
};

struct RawValueLane {
    __nv_bfloat16 bits;
    float value;
};

struct RawGatePair {
    uint2 bits;
    float g;
    float beta;
};

__device__ __forceinline__ RawQkLane load_raw_qk_lane(const __nv_bfloat16* base,
                                                      std::uint32_t dqk_base) {
    RawQkLane out;
    out.bits        = load_vec<Bf16x4Pack>(base + dqk_base);
    const float2 lo = bf16x2_to_float2(out.bits.pair[0]);
    const float2 hi = bf16x2_to_float2(out.bits.pair[1]);
    out.value[0]    = lo.x;
    out.value[1]    = lo.y;
    out.value[2]    = hi.x;
    out.value[3]    = hi.y;
    return out;
}

// A lane's part of the sum of squares of a warp's 128 values.
__device__ __forceinline__ float qk_lane_squares(const float (&value)[kQkPerLane]) {
    float sum = 0.0f;
#pragma unroll
    for (int i = 0; i < kQkPerLane; ++i) { sum += value[i] * value[i]; }
    return sum;
}

// The sum of squares of a warp's 128 values, reduced to lane 0 (warp_reduce_sum's shfl_down order).
__device__ __forceinline__ float qk_squared_norm(const float (&value)[kQkPerLane]) {
    return warp_reduce_sum(qk_lane_squares(value));
}

// The L2 normalization's scale of a warp's 128 values, 1 / sqrt(sum of squares + eps), in every lane.
__device__ __forceinline__ float qk_inverse_norm(const float (&value)[kQkPerLane], int lane) {
    const float sum = qk_squared_norm(value);
    float inv       = lane == 0 ? rsqrtf(sum + kQkL2NormEps) : 0.0f;
    return __shfl_sync(kFullWarpMask, inv, 0);
}

// The scale of a column whose 128 values a warp holds as bf16 bits, four to a lane: written by lane 0.
__device__ __forceinline__ void publish_qk_inverse_norm(uint2 bits, int lane, float* destination) {
    const float2 lo = bf16x2_bits_to_float2(bits.x);
    const float2 hi = bf16x2_bits_to_float2(bits.y);
    const float value[kQkPerLane] = {lo.x, lo.y, hi.x, hi.y};
    const float sum               = qk_squared_norm(value);
    if (lane == 0) { *destination = rsqrtf(sum + kQkL2NormEps); }
}

// The scales of up to four such columns at once, row(i) and destination(i) of the first `count`, by one fold (scatter_sums): lane 8 i holds
// what publish_qk_inverse_norm's lane 0 does, the same tree with its pairs swapped.
template <class Row, class Destination>
__device__ __forceinline__ void publish_qk_inverse_norms(int count, int lane, const Row& row, const Destination& destination) {
    float squares[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        squares[i] = 0.0f;
        if (i >= count) { continue; }
        const uint2 bits = load_vec<uint2>(row(i) + lane * kQkPerLane);
        const float2 lo = bf16x2_bits_to_float2(bits.x), hi = bf16x2_bits_to_float2(bits.y);
        squares[i] = qk_lane_squares({lo.x, lo.y, hi.x, hi.y});
    }
    const float sum = scatter_sums(squares, lane);
    if ((lane & 7) == 0 && (lane >> 3) < count) { *destination(lane >> 3) = rsqrtf(sum + kQkL2NormEps); }
}

template <bool Normalize>
__device__ __forceinline__ void normalize_qk_lane(float (&value)[kQkPerLane], int lane) {
    if constexpr (Normalize) {
        const float inv = qk_inverse_norm(value, lane);
#pragma unroll
        for (int i = 0; i < kQkPerLane; ++i) { value[i] *= inv; }
    }
}

// The input's L2 normalization: from the access's shared scales when the access holds them
// (the column's scale was computed as qk_inverse_norm computes it), else by the warp's own reduction.
template <bool Normalize, bool Query, class Access>
__device__ __forceinline__ void normalize_input(float (&value)[kQkPerLane], const Access& access, int lane,
                                                std::int32_t token) {
    if constexpr (Normalize) {
        if constexpr (requires { Access::kSharedNorms; }) {
            const float inv = Query ? access.query_scale(token) : access.key_scale(token);
#pragma unroll
            for (int i = 0; i < kQkPerLane; ++i) { value[i] *= inv; }
        } else {
            normalize_qk_lane<true>(value, lane);
        }
    }
}

__device__ __forceinline__ RawValueLane load_value_lane(const __nv_bfloat16* base, int lane,
                                                        std::uint32_t dv_base) {
    RawValueLane out{__float2bfloat16(0.0f), 0.0f};
    if (lane < kDvPerWarp) {
        out.bits  = base[dv_base + lane];
        out.value = __bfloat162float(out.bits);
    }
    return out;
}

__device__ __forceinline__ RawGatePair load_source_gate(const float* g, const float* beta,
                                                        std::int64_t offset) {
    const float g_value    = g[offset];
    const float beta_value = beta[offset];
    return {make_uint2(__float_as_uint(g_value), __float_as_uint(beta_value)), g_value, beta_value};
}

__device__ __forceinline__ RawGatePair load_record_gate(const uint2* gate, std::int64_t offset) {
    const uint2 bits = load_vec<uint2>(gate + offset);
    return {bits, __uint_as_float(bits.x), __uint_as_float(bits.y)};
}

// A lane's part of the products of the warp's four rows with a key or a query.
__device__ __forceinline__ void row_products(const float (&state)[kDvPerWarp][kQkPerLane], const float (&x)[kQkPerLane],
                                             float (&partial)[kDvPerWarp]) {
#pragma unroll
    for (int r = 0; r < kDvPerWarp; ++r) {
        float sum = 0.0f;
#pragma unroll
        for (int c = 0; c < kQkPerLane; ++c) { sum += state[r][c] * x[c]; }
        partial[r] = sum;
    }
}

// S = alpha S + delta k^T with delta_r = beta (v_r - alpha S_r k), from the rows' products with the key: the quarter of the warp that ends
// with a row's sum works out its delta and hands it to every lane.
__device__ __forceinline__ void apply_gdn_update(float (&state)[kDvPerWarp][kQkPerLane], const float (&key)[kQkPerLane],
                                                 const float (&partial)[kDvPerWarp], int lane, float v_local, float g, float beta) {
    static_assert(kDvPerWarp == 4 && kWarpSize == 32);
    const float alpha = expf(g);
    const float sum   = scatter_sums(partial, lane);
    const float v_row = __shfl_sync(kFullWarpMask, v_local, lane >> 3);
    const float own   = beta * (v_row - alpha * sum);
#pragma unroll
    for (int r = 0; r < kDvPerWarp; ++r) {
        const float delta = __shfl_sync(kFullWarpMask, own, 8 * r);
#pragma unroll
        for (int c = 0; c < kQkPerLane; ++c) { state[r][c] = alpha * state[r][c] + delta * key[c]; }
    }
}

__device__ __forceinline__ void apply_gdn_transition(float (&state)[kDvPerWarp][kQkPerLane], const float (&key)[kQkPerLane], int lane,
                                                     float v_local, float g, float beta) {
    float partial[kDvPerWarp];
    row_products(state, key, partial);
    apply_gdn_update(state, key, partial, lane, v_local, g, beta);
}

struct RecurrentCoordinates {
    int lane;
    int warp;
    std::int32_t batch;
    std::int32_t layer;
    std::int32_t state_tile;
    std::uint32_t value_head;
    std::uint32_t qk_head;
    std::uint32_t dv_base;
    std::uint32_t dqk_base;
    std::int32_t first_column = 0; // the row's first column in the call's tensors (the record and fold forms)
};

// The warp's four rows read out with a normalised query; the first lane of each quarter stores its row.
__device__ __forceinline__ void store_readout(const float (&state)[kDvPerWarp][kQkPerLane], const float (&query)[kQkPerLane], float scale,
                                              const RecurrentCoordinates& coord, __nv_bfloat16* output) {
    float partial[kDvPerWarp];
    row_products(state, query, partial);
    const float sum = scatter_sums(partial, coord.lane);
    if ((coord.lane & 7) == 0) { output[coord.dv_base + (coord.lane >> 3)] = __float2bfloat16(sum * scale); }
}

template <bool Normalize, class Access>
__device__ __forceinline__ void readout_and_store(float (&state)[kDvPerWarp][kQkPerLane], const Access& access,
                                                  const RecurrentCoordinates& coord, std::int32_t token) {
    RawQkLane q = load_raw_qk_lane(access.query_ptr(coord, token), coord.dqk_base);
    normalize_input<Normalize, true>(q.value, access, coord.lane, token);
    store_readout(state, q.value, access.scale, coord, access.output_ptr(coord, token));
}

__device__ __forceinline__ RecurrentCoordinates make_coordinates(std::int32_t batch,
                                                                 std::int32_t layer,
                                                                 std::int32_t state_tile,
                                                                 head_map heads) {
    const int lane                 = threadIdx.x;
    const int warp                 = threadIdx.y;
    const std::uint32_t value_head = static_cast<std::uint32_t>(blockIdx.x);
    const std::uint32_t qk_head =
        static_cast<std::uint32_t>(heads.qk_head(static_cast<int>(value_head)));
    const std::uint32_t dv_base =
        static_cast<std::uint32_t>(state_tile * kBlockDv + warp * kDvPerWarp);
    return {lane,    warp,       batch,
            layer,   state_tile, value_head,
            qk_head, dv_base,    static_cast<std::uint32_t>(lane * kQkPerLane)};
}

struct OutputEffects {
    template <class Access>
    __device__ __forceinline__ static void observe_key(const Access&, const RecurrentCoordinates&,
                                                       std::int32_t, const RawQkLane&) {}

    template <class Access>
    __device__ __forceinline__ static void
    observe_value_gate(const Access&, const RecurrentCoordinates&, std::int32_t,
                       const RawValueLane&, const RawGatePair&) {}

    template <bool NormalizeInputs, class Access>
    __device__ __forceinline__ static void
    publish_output(float (&state)[kDvPerWarp][kQkPerLane], const Access& access,
                   const RecurrentCoordinates& coord, std::int32_t token) {
        readout_and_store<NormalizeInputs>(state, access, coord, token);
    }
};

struct RecordEffects {
    template <class Access>
    __device__ __forceinline__ static void observe_key(const Access& access,
                                                       const RecurrentCoordinates& coord,
                                                       std::int32_t token, const RawQkLane& key) {
        access.store_key(coord, token, key);
    }

    template <class Access>
    __device__ __forceinline__ static void
    observe_value_gate(const Access& access, const RecurrentCoordinates& coord, std::int32_t token,
                       const RawValueLane& value, const RawGatePair& gate) {
        access.store_value(coord, token, value);
        access.store_gate(coord, token, gate);
    }

    template <bool NormalizeInputs, class Access>
    __device__ __forceinline__ static void
    publish_output(float (&state)[kDvPerWarp][kQkPerLane], const Access& access,
                   const RecurrentCoordinates& coord, std::int32_t token) {
        OutputEffects::publish_output<NormalizeInputs>(state, access, coord, token);
    }
};

struct FoldEffects {
    template <class Access>
    __device__ __forceinline__ static void observe_key(const Access&, const RecurrentCoordinates&,
                                                       std::int32_t, const RawQkLane&) {}

    template <class Access>
    __device__ __forceinline__ static void
    observe_value_gate(const Access&, const RecurrentCoordinates&, std::int32_t,
                       const RawValueLane&, const RawGatePair&) {}

    template <bool NormalizeInputs, class Access>
    __device__ __forceinline__ static void
    publish_output(float (&)[kDvPerWarp][kQkPerLane], const Access&, const RecurrentCoordinates&,
                   std::int32_t) {}
};

template <class State>
struct DirectAccess {
    const __nv_bfloat16* q;
    const __nv_bfloat16* k;
    const __nv_bfloat16* v;
    const float* g;
    const float* beta;
    const State* state_read;
    State* state_write;
    __nv_bfloat16* out;
    head_map heads;
    std::int32_t width;
    float scale;

    __device__ __forceinline__ RecurrentCoordinates coordinates() const {
        return make_coordinates(0, 0, static_cast<std::int32_t>(blockIdx.z), heads);
    }

    __device__ __forceinline__ std::int64_t column(const RecurrentCoordinates& coord,
                                                   std::int32_t token) const {
        (void)coord;
        return token;
    }

    __device__ __forceinline__ const State*
    state_read_base(const RecurrentCoordinates& coord) const {
        return state_read + static_cast<std::int64_t>(coord.value_head) * kStateDim * kStateDim;
    }

    __device__ __forceinline__ State* state_write_base(const RecurrentCoordinates& coord) const {
        return state_write + static_cast<std::int64_t>(coord.value_head) * kStateDim * kStateDim;
    }

    __device__ __forceinline__ const __nv_bfloat16* key_ptr(const RecurrentCoordinates& coord,
                                                            std::int32_t token) const {
        return k + (column(coord, token) * heads.H_qk + coord.qk_head) * kStateDim;
    }

    __device__ __forceinline__ const __nv_bfloat16* value_ptr(const RecurrentCoordinates& coord,
                                                              std::int32_t token) const {
        return v + (column(coord, token) * heads.H_v + coord.value_head) * kStateDim;
    }

    __device__ __forceinline__ RawGatePair load_gate(const RecurrentCoordinates& coord,
                                                     std::int32_t token) const {
        return load_source_gate(g, beta, column(coord, token) * heads.H_v + coord.value_head);
    }

    __device__ __forceinline__ const __nv_bfloat16* query_ptr(const RecurrentCoordinates& coord,
                                                              std::int32_t token) const {
        return q + (column(coord, token) * heads.H_qk + coord.qk_head) * kStateDim;
    }

    __device__ __forceinline__ __nv_bfloat16* output_ptr(const RecurrentCoordinates& coord,
                                                         std::int32_t token) const {
        return out + (column(coord, token) * heads.H_v + coord.value_head) * kStateDim;
    }
};

// GdnHeadNorm's operands; no weight: none.
struct HeadNormAccess {
    const __nv_bfloat162* weight = nullptr;
    const __nv_bfloat162* gate   = nullptr;
    __nv_bfloat162* normed       = nullptr;
    std::int32_t* arrivals       = nullptr;
    float eps                    = 0.0f;
    bool sigmoid                 = false;

    // `sequences`: the call's rows, each of which counts its heads in.
    static HeadNormAccess of(const GdnHeadNorm* norm, const Tensor& out, std::int32_t sequences) {
        if (norm == nullptr) { return {}; }
        const auto rows = [&](const Tensor& t) {
            return t.data != nullptr && t.dtype == DType::BF16 && t.is_contiguous() && t.numel() == out.numel() &&
                   reinterpret_cast<std::uintptr_t>(t.data) % 4 == 0 && t.data != out.data;
        };
        const auto& [weight, gate, normed, arrivals, kind, eps] = *norm;
        if (!rows(gate) || !rows(normed) || gate.data == normed.data || !out.is_contiguous() || weight.data == nullptr ||
            weight.dtype != DType::BF16 || weight.numel() != kStateDim || reinterpret_cast<std::uintptr_t>(weight.data) % 4 != 0 ||
            arrivals.data == nullptr || arrivals.dtype != DType::I32 || arrivals.numel() < static_cast<std::int64_t>(out.ne[1]) * sequences ||
            !(eps > 0.0f)) {
            throw std::invalid_argument("gated_delta_net: the head norm needs BF16 [128] weights, a gate and an output of the recurrence's "
                                        "output shape, I32 [Hv, B] arrivals and a positive eps");
        }
        return {static_cast<const __nv_bfloat162*>(norm->weight.data), static_cast<const __nv_bfloat162*>(norm->gate.data),
                static_cast<__nv_bfloat162*>(norm->normed.data), static_cast<std::int32_t*>(norm->arrivals.data), norm->eps,
                norm->kind == RmsGate::Sigmoid};
    }
};

// Behind a block's last output store. A head's rows come from kStateDim / kBlockDv blocks, each of which counts itself in; the one that
// comes last reads the head's columns back, a warp a column, and normalises them with rmsnorm_warp_bf16x2_kernel's arithmetic in its order.
// `last` is shared memory of the block; the row's columns are the `width` from `first`.
__device__ __forceinline__ void normalise_head(const HeadNormAccess& norm, const __nv_bfloat16* out, const RecurrentCoordinates& coord,
                                               const head_map& heads, std::int32_t first, std::int32_t width, std::int32_t& last) {
    if (norm.weight == nullptr) { return; }
    constexpr int kPairs = kStateDim / 2, kLanePairs = kPairs / kWarpSize;
    __syncthreads(); // every warp has stored its rows
    if (coord.warp == 0 && coord.lane == 0) {
        std::int32_t* count = norm.arrivals + static_cast<std::int64_t>(coord.batch) * heads.H_v + coord.value_head;
        std::int32_t before;
        asm volatile("atom.acq_rel.gpu.global.add.s32 %0, [%1], 1;" : "=r"(before) : "l"(count) : "memory");
        last = before == kStateDim / kBlockDv - 1 ? 1 : 0;
        if (last != 0) { asm volatile("st.relaxed.gpu.global.s32 [%0], 0;" ::"l"(count) : "memory"); }
    }
    __syncthreads();
    if (last == 0) { return; }
    for (std::int32_t token = coord.warp; token < width; token += kNumWarps) {
        const std::int64_t row  = (static_cast<std::int64_t>(first) + token) * heads.H_v + coord.value_head;
        const std::int64_t base = row * kPairs + coord.lane;
        __nv_bfloat162 values[kLanePairs], weights[kLanePairs], gates[kLanePairs];
#pragma unroll
        for (int k = 0; k < kLanePairs; ++k) {
            const unsigned int word = __ldcg(reinterpret_cast<const unsigned int*>(out) + base + k * kWarpSize); // other blocks wrote it: through L2
            values[k]       = *reinterpret_cast<const __nv_bfloat162*>(&word);
            weights[k]      = norm.weight[coord.lane + k * kWarpSize];
            gates[k]        = norm.gate[base + k * kWarpSize];
        }
        float sum = 0.0f;
#pragma unroll
        for (int k = 0; k < kLanePairs; ++k) {
            const float2 xf = __bfloat1622float2(values[k]);
            sum += xf.x * xf.x + xf.y * xf.y;
        }
        sum       = warp_reduce_sum(sum);
        float inv = coord.lane == 0 ? rsqrtf(sum / static_cast<float>(kStateDim) + norm.eps) : 0.0f;
        inv       = __shfl_sync(kFullWarpMask, inv, 0);
#pragma unroll
        for (int k = 0; k < kLanePairs; ++k) {
            const float2 xf = __bfloat1622float2(values[k]), wf = __bfloat1622float2(weights[k]), zf = __bfloat1622float2(gates[k]);
            norm.normed[base + k * kWarpSize] =
                norm.sigmoid ? __floats2bfloat162_rn(rmsnorm_epilogue<RmsEpilogue::SigmoidGated>(xf.x, inv, wf.x, zf.x),
                                                     rmsnorm_epilogue<RmsEpilogue::SigmoidGated>(xf.y, inv, wf.y, zf.y))
                             : __floats2bfloat162_rn(rmsnorm_epilogue<RmsEpilogue::Gated>(xf.x, inv, wf.x, zf.x),
                                                     rmsnorm_epilogue<RmsEpilogue::Gated>(xf.y, inv, wf.y, zf.y));
        }
    }
}

template <class State>
struct BatchUpdateAccess {
    const __nv_bfloat16* q;
    const __nv_bfloat16* k;
    const __nv_bfloat16* v;
    const float* g;
    const float* beta;
    const State* states_read;
    State* states_write;
    const std::int32_t* source_state_slots;
    const std::int32_t* destination_state_slots;
    __nv_bfloat16* out;
    head_map heads;
    std::int64_t state_slot_stride;
    float scale;
    // gated_delta_net_batch_update_gating: g and beta are evaluated from these instead of read.
    const __nv_bfloat16* gate_a = nullptr;
    const __nv_bfloat16* gate_b = nullptr;
    std::int64_t gate_a_ld      = 0;
    std::int64_t gate_b_ld      = 0;
    const float* a_log          = nullptr;
    const float* dt_bias        = nullptr;
    HeadNormAccess head_norm{};

    __device__ __forceinline__ RecurrentCoordinates coordinates() const {
        return make_coordinates(static_cast<std::int32_t>(blockIdx.y), 0,
                                static_cast<std::int32_t>(blockIdx.z), heads);
    }

    __device__ __forceinline__ std::int64_t column(const RecurrentCoordinates& coord,
                                                   std::int32_t token) const {
        (void)token;
        return coord.batch;
    }

    __device__ __forceinline__ const State*
    state_read_base(const RecurrentCoordinates& coord) const {
        return states_read +
               static_cast<std::int64_t>(source_state_slots[coord.batch]) * state_slot_stride +
               static_cast<std::int64_t>(coord.value_head) * kStateDim * kStateDim;
    }

    __device__ __forceinline__ State* state_write_base(const RecurrentCoordinates& coord) const {
        return states_write +
               static_cast<std::int64_t>(destination_state_slots[coord.batch]) * state_slot_stride +
               static_cast<std::int64_t>(coord.value_head) * kStateDim * kStateDim;
    }

    __device__ __forceinline__ const __nv_bfloat16* key_ptr(const RecurrentCoordinates& coord,
                                                            std::int32_t token) const {
        return k + (column(coord, token) * heads.H_qk + coord.qk_head) * kStateDim;
    }

    __device__ __forceinline__ const __nv_bfloat16* value_ptr(const RecurrentCoordinates& coord,
                                                              std::int32_t token) const {
        return v + (column(coord, token) * heads.H_v + coord.value_head) * kStateDim;
    }

    __device__ __forceinline__ RawGatePair load_gate(const RecurrentCoordinates& coord,
                                                     std::int32_t token) const {
        if (gate_a != nullptr) {
            const std::int64_t c = column(coord, token);
            const int h          = coord.value_head;
            float g_value = 0.0f, beta_value = 0.0f;
            gdn_gate_values(gate_a[c * gate_a_ld + h], gate_b[c * gate_b_ld + h], a_log[h], dt_bias[h], g_value,
                            beta_value);
            return {make_uint2(__float_as_uint(g_value), __float_as_uint(beta_value)), g_value, beta_value};
        }
        return load_source_gate(g, beta, column(coord, token) * heads.H_v + coord.value_head);
    }

    __device__ __forceinline__ const __nv_bfloat16* query_ptr(const RecurrentCoordinates& coord,
                                                              std::int32_t token) const {
        return q + (column(coord, token) * heads.H_qk + coord.qk_head) * kStateDim;
    }

    __device__ __forceinline__ __nv_bfloat16* output_ptr(const RecurrentCoordinates& coord,
                                                         std::int32_t token) const {
        return out + (column(coord, token) * heads.H_v + coord.value_head) * kStateDim;
    }
};

template <bool Masked, class State>
struct RecordAccess {
    const __nv_bfloat16* q;
    const __nv_bfloat16* k;
    const __nv_bfloat16* v;
    const float* g;
    const float* beta;
    const State* states;
    const std::int32_t* valid_columns;
    const std::int32_t* initial_slots;
    __nv_bfloat16* key_record;
    __nv_bfloat16* value_record;
    uint2* gate_record;
    __nv_bfloat16* out;
    head_map heads;
    std::int32_t width;
    std::int64_t state_slot_stride;
    float scale;
    PackedColumns packed{}; // gated_delta_net_replay_record_conv's packed rows

    __device__ __forceinline__ RecurrentCoordinates coordinates() const {
        RecurrentCoordinates coord = make_coordinates(static_cast<std::int32_t>(blockIdx.y), 0,
                                                      static_cast<std::int32_t>(blockIdx.z), heads);
        coord.first_column         = packed.begin(coord.batch, width);
        return coord;
    }

    __device__ __forceinline__ std::int32_t
    active_columns(const RecurrentCoordinates& coord) const {
        if constexpr (Masked) { return valid_columns[coord.batch]; }
        return packed.end(coord.batch, width) - coord.first_column;
    }

    __device__ __forceinline__ std::int64_t column(const RecurrentCoordinates& coord,
                                                   std::int32_t token) const {
        return static_cast<std::int64_t>(coord.first_column) + token;
    }

    __device__ __forceinline__ const State*
    state_read_base(const RecurrentCoordinates& coord) const {
        return states + static_cast<std::int64_t>(initial_slots[coord.batch]) * state_slot_stride +
               static_cast<std::int64_t>(coord.value_head) * kStateDim * kStateDim;
    }

    __device__ __forceinline__ const __nv_bfloat16* key_ptr(const RecurrentCoordinates& coord,
                                                            std::int32_t token) const {
        return k + (column(coord, token) * heads.H_qk + coord.qk_head) * kStateDim;
    }

    __device__ __forceinline__ const __nv_bfloat16* value_ptr(const RecurrentCoordinates& coord,
                                                              std::int32_t token) const {
        return v + (column(coord, token) * heads.H_v + coord.value_head) * kStateDim;
    }

    __device__ __forceinline__ RawGatePair load_gate(const RecurrentCoordinates& coord,
                                                     std::int32_t token) const {
        return load_source_gate(g, beta, column(coord, token) * heads.H_v + coord.value_head);
    }

    __device__ __forceinline__ const __nv_bfloat16* query_ptr(const RecurrentCoordinates& coord,
                                                              std::int32_t token) const {
        return q + (column(coord, token) * heads.H_qk + coord.qk_head) * kStateDim;
    }

    __device__ __forceinline__ __nv_bfloat16* output_ptr(const RecurrentCoordinates& coord,
                                                         std::int32_t token) const {
        return out + (column(coord, token) * heads.H_v + coord.value_head) * kStateDim;
    }

    __device__ __forceinline__ void store_key(const RecurrentCoordinates& coord, std::int32_t token,
                                              const RawQkLane& raw) const {
        if (coord.state_tile == 0 && coord.warp == 0 && heads.leads(static_cast<int>(coord.value_head))) {
            __nv_bfloat16* destination =
                key_record + (column(coord, token) * heads.H_qk + coord.qk_head) * kStateDim;
            store_vec(destination + coord.dqk_base, raw.bits);
        }
    }

    __device__ __forceinline__ void store_value(const RecurrentCoordinates& coord,
                                                std::int32_t token, const RawValueLane& raw) const {
        if (coord.lane < kDvPerWarp) {
            __nv_bfloat16* destination =
                value_record + (column(coord, token) * heads.H_v + coord.value_head) * kStateDim;
            destination[coord.dv_base + coord.lane] = raw.bits;
        }
    }

    __device__ __forceinline__ void store_gate(const RecurrentCoordinates& coord,
                                               std::int32_t token, const RawGatePair& raw) const {
        if (coord.state_tile == 0 && coord.warp == 0 && coord.lane == 0) {
            gate_record[column(coord, token) * heads.H_v + coord.value_head] = raw.bits;
        }
    }
};

// gated_delta_net_replay_record_conv: the record kernel with its q, k, v and gates evaluated by each CTA into
// shared memory from the convolution input and the control projection, with the arithmetic of
// causal_conv1d_from_states_kernel and gdn_gate_values (the same bits as those kernels write).
template <class State>
struct RecordConvAccess {
    RecordAccess<false, State> record; // states, initial slots, records, out (q, k, v, g and beta unused)
    const __nv_bfloat16* qkv;           // [C, columns]: q's channels, then k's, then v's
    const __nv_bfloat16* conv_weight;   // [C, 4]
    const __nv_bfloat16* conv_states;   // [C, 3, slots]
    const __nv_bfloat16* gate_a;
    const __nv_bfloat16* gate_b;
    std::int64_t gate_a_ld;
    std::int64_t gate_b_ld;
    const float* a_log;
    const float* dt_bias;
    std::int32_t conv_channels;
    HeadNormAccess head_norm;
};

struct RecordConvShared {
    __nv_bfloat16 query[kRecordConvMaxWidth][kStateDim];
    __nv_bfloat16 key[kRecordConvMaxWidth][kStateDim];
    // Only the CTA's state tile's rows are evaluated; the full head width keeps RecordAccess's indexing.
    __nv_bfloat16 value[kRecordConvMaxWidth][kStateDim];
    float g[kRecordConvMaxWidth];
    float beta[kRecordConvMaxWidth];
    // Each column's inverse L2 norms of its q and k, as qk_inverse_norm computes them.
    float query_scale[kRecordConvMaxWidth];
    float key_scale[kRecordConvMaxWidth];
    std::int32_t last; // normalise_head
};

// run_recurrent_sequence's view of the CTA's inputs in shared memory (evaluated by the record_conv kernel, or
// staged by the record kernel); outputs and records go where the Record access puts them.
template <class Record>
struct RecordConvSharedAccess {
    static constexpr bool kSharedNorms = true;

    const Record& record;
    const RecordConvShared& shared;
    float scale;

    __device__ __forceinline__ float query_scale(std::int32_t token) const { return shared.query_scale[token]; }
    __device__ __forceinline__ float key_scale(std::int32_t token) const { return shared.key_scale[token]; }

    __device__ __forceinline__ const __nv_bfloat16* key_ptr(const RecurrentCoordinates&, std::int32_t token) const {
        return shared.key[token];
    }

    __device__ __forceinline__ const __nv_bfloat16* value_ptr(const RecurrentCoordinates&,
                                                              std::int32_t token) const {
        return shared.value[token];
    }

    __device__ __forceinline__ RawGatePair load_gate(const RecurrentCoordinates&, std::int32_t token) const {
        const float g_value = shared.g[token], beta_value = shared.beta[token];
        return {make_uint2(__float_as_uint(g_value), __float_as_uint(beta_value)), g_value, beta_value};
    }

    __device__ __forceinline__ const __nv_bfloat16* query_ptr(const RecurrentCoordinates&,
                                                              std::int32_t token) const {
        return shared.query[token];
    }

    __device__ __forceinline__ __nv_bfloat16* output_ptr(const RecurrentCoordinates& coord, std::int32_t token) const {
        return record.output_ptr(coord, token);
    }

    __device__ __forceinline__ void store_key(const RecurrentCoordinates& coord, std::int32_t token,
                                              const RawQkLane& raw) const {
        record.store_key(coord, token, raw);
    }

    __device__ __forceinline__ void store_value(const RecurrentCoordinates& coord, std::int32_t token,
                                                const RawValueLane& raw) const {
        record.store_value(coord, token, raw);
    }

    __device__ __forceinline__ void store_gate(const RecurrentCoordinates& coord, std::int32_t token,
                                               const RawGatePair& raw) const {
        record.store_gate(coord, token, raw);
    }
};

// One channel's taps and history: what causal_conv1d_from_states_kernel holds before its column loop.
struct ConvChannel {
    float w0, w1, w2, w3;
    __nv_bfloat16 s0, s1, s2;
};

__device__ __forceinline__ ConvChannel load_conv_channel(const __nv_bfloat16* weight, const __nv_bfloat16* history,
                                                         std::int64_t channels, std::int64_t c) {
    return {__bfloat162float(weight[c]),           __bfloat162float(weight[channels + c]),
            __bfloat162float(weight[2 * channels + c]), __bfloat162float(weight[3 * channels + c]),
            history[c],                            history[channels + c],
            history[2 * channels + c]};
}

// causal_conv1d_from_states_kernel's sum for one column from its four inputs, oldest first; its output is the BF16 of silu(sum).
__device__ __forceinline__ float conv_sum(const ConvChannel& ch, __nv_bfloat16 s0, __nv_bfloat16 s1, __nv_bfloat16 s2,
                                          __nv_bfloat16 x0) {
    float acc = 0.0f;
    acc += ch.w0 * __bfloat162float(s0);
    acc += ch.w1 * __bfloat162float(s1);
    acc += ch.w2 * __bfloat162float(s2);
    acc += ch.w3 * __bfloat162float(x0);
    return acc;
}

// Column `column`'s inputs of channel c, oldest first: x where the call has the column, the history before it.
__device__ __forceinline__ void conv_inputs(const ConvChannel& ch, const __nv_bfloat16* x, std::int64_t channels, std::int64_t c,
                                            std::int32_t column, __nv_bfloat16 (&in)[4]) {
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const std::int32_t source = column - 3 + j;
        in[j] = source >= 0 ? x[source * channels + c] : source == -3 ? ch.s0 : source == -2 ? ch.s1 : ch.s2;
    }
}

template <int Layers, int QkHeads, int ValueHeads, int ConvChannels>
struct FoldGeometry {
    static constexpr int kLayers       = Layers;
    static constexpr int kQkHeads      = QkHeads;
    static constexpr int kValueHeads   = ValueHeads;
    static constexpr int kConvChannels = ConvChannels;
    static_assert(ValueHeads % QkHeads == 0);
    static_assert(ConvChannels % 128 == 0);
};

using FoldGeometry48x48 = FoldGeometry<48, 16, 48, 10240>;
using FoldGeometry30x32 = FoldGeometry<30, 16, 32, 8192>;
// Qwen3.8-Flash-Next: 36 GDN layers with the 48x48 head and channel geometry.
using FoldGeometry36x48 = FoldGeometry<36, 16, 48, 10240>;
// Qwen3.5-122B-A10B: 36 GDN layers, 64 value heads (group 4), 12,288 conv channels.
using FoldGeometry36x64 = FoldGeometry<36, 16, 64, 12288>;
// Qwen3.8-27B with a loop adapter (docs/looped-qwen.md): 48 + 12 (T - 1) GDN layer visits for T = 2 .. 8 passes.
template <int Passes>
using FoldGeometryLooped27B = FoldGeometry<48 + 12 * (Passes - 1), 16, 48, 10240>;
// Qwen4-35B-A3B with a loop adapter: 30 + 12 (T - 1) GDN layer visits for T = 2 .. 8 (Qwen3.8-Flash-Next's looped
// counts, 36 + 12 (T - 1), are FoldGeometry48x48's and FoldGeometryLooped27B's).
template <int Passes>
using FoldGeometryLooped35B = FoldGeometry<30 + 12 * (Passes - 1), 16, 32, 8192>;

template <class Geometry, class State>
struct FoldAccess {
    const __nv_bfloat16* key_record;
    const __nv_bfloat16* value_record;
    const uint2* gate_record;
    const __nv_bfloat16* conv_record;
    State* recurrent_layer0;
    __nv_bfloat16* conv_layer0;
    std::int64_t recurrent_layer_stride;
    std::int64_t conv_layer_stride;
    std::int32_t record_capacity;
    std::int32_t width;
    GdnReplayFoldKernelRows rows;
    // Device rows (GdnReplayFoldPlan::execute_device): row b folds in place at state slot device_slots[b] for
    // device_commit[b] columns, read when the kernel runs, so a captured graph serves every commit; null: `rows`
    // (by value). A row whose slot or count is out of range folds nothing.
    const std::int32_t* device_slots  = nullptr;
    const std::int32_t* device_commit = nullptr;
    std::int32_t slot_count           = 0;
    PackedColumns packed{}; // device rows that share the layer's one record row

    __device__ __forceinline__ GdnReplayFoldKernelRow row_of(std::int32_t batch) const {
        if (device_commit == nullptr) { return rows.row[batch]; }
        const std::int32_t slot = __ldg(device_slots + batch);
        std::int32_t commit     = __ldg(device_commit + batch);
        const std::int32_t most = packed.end(batch, width) - packed.begin(batch, width);
        if (commit < 0 || commit > most || slot < 0 || slot >= slot_count) { commit = 0; }
        return {slot, slot, commit, 0};
    }

    __device__ __forceinline__ RecurrentCoordinates coordinates() const {
        const std::int32_t batch       = static_cast<std::int32_t>(blockIdx.y);
        const std::int32_t layer_tile  = static_cast<std::int32_t>(blockIdx.z);
        const int lane                 = threadIdx.x;
        const int warp                 = threadIdx.y;
        const std::int32_t state_tile  = layer_tile & 7;
        const std::uint32_t value_head = static_cast<std::uint32_t>(blockIdx.x);
        constexpr std::uint32_t kGroup = Geometry::kValueHeads / Geometry::kQkHeads;
        const std::uint32_t qk_head    = value_head / kGroup;
        const std::uint32_t dv_base =
            static_cast<std::uint32_t>(state_tile * kBlockDv + warp * kDvPerWarp);
        return {lane,
                warp,
                batch,
                layer_tile >> 3,
                state_tile,
                value_head,
                qk_head,
                dv_base,
                static_cast<std::uint32_t>(lane * kQkPerLane),
                packed.begin(batch, width)};
    }

    __device__ __forceinline__ std::int32_t
    active_columns(const RecurrentCoordinates& coord) const {
        return row_of(coord.batch).commit_columns;
    }

    // Column `token` of the row in the record planes: a layer holds record_capacity rows of `width` columns.
    __device__ __forceinline__ std::int64_t record_column(const RecurrentCoordinates& coord, std::int32_t token) const {
        return static_cast<std::int64_t>(coord.layer) * record_capacity * width + coord.first_column + token;
    }

    __device__ __forceinline__ const State*
    state_read_base(const RecurrentCoordinates& coord) const {
        const std::int64_t slot_stride =
            static_cast<std::int64_t>(Geometry::kValueHeads) * kStateDim * kStateDim;
        return recurrent_layer0 + static_cast<std::int64_t>(coord.layer) * recurrent_layer_stride +
               static_cast<std::int64_t>(row_of(coord.batch).source_state_slot) * slot_stride +
               static_cast<std::int64_t>(coord.value_head) * kStateDim * kStateDim;
    }

    __device__ __forceinline__ State* state_write_base(const RecurrentCoordinates& coord) const {
        const std::int64_t slot_stride =
            static_cast<std::int64_t>(Geometry::kValueHeads) * kStateDim * kStateDim;
        return recurrent_layer0 + static_cast<std::int64_t>(coord.layer) * recurrent_layer_stride +
               static_cast<std::int64_t>(row_of(coord.batch).destination_state_slot) *
                   slot_stride +
               static_cast<std::int64_t>(coord.value_head) * kStateDim * kStateDim;
    }

    __device__ __forceinline__ const __nv_bfloat16* key_ptr(const RecurrentCoordinates& coord,
                                                            std::int32_t token) const {
        return key_record + (record_column(coord, token) * Geometry::kQkHeads + coord.qk_head) * kStateDim;
    }

    __device__ __forceinline__ const __nv_bfloat16* value_ptr(const RecurrentCoordinates& coord,
                                                              std::int32_t token) const {
        return value_record + (record_column(coord, token) * Geometry::kValueHeads + coord.value_head) * kStateDim;
    }

    __device__ __forceinline__ RawGatePair load_gate(const RecurrentCoordinates& coord,
                                                     std::int32_t token) const {
        return load_record_gate(gate_record, record_column(coord, token) * Geometry::kValueHeads + coord.value_head);
    }

    __device__ __forceinline__ void
    store_final_state(const RecurrentCoordinates& coord,
                      const float (&state)[kDvPerWarp][kQkPerLane]) const {
        State* destination = state_write_base(coord);
#pragma unroll
        for (int r = 0; r < kDvPerWarp; ++r) {
            store_qk_lane(state[r],
                          destination + static_cast<std::int64_t>(coord.dv_base + r) * kStateDim,
                          coord.dqk_base);
        }
    }

    __device__ __forceinline__ void publish_final_conv_history(const RecurrentCoordinates& coord,
                                                               std::int32_t commit) const {
        const std::int32_t tile_block =
            static_cast<std::int32_t>(coord.value_head) * 8 + coord.state_tile;
        if (tile_block >= Geometry::kConvChannels / 128) { return; }

        const std::int32_t tid     = coord.warp * kWarpSize + coord.lane;
        const std::int32_t channel = tile_block * 128 + tid;
        const GdnReplayFoldKernelRow row = row_of(coord.batch);
        const __nv_bfloat16* source_history =
            conv_layer0 + static_cast<std::int64_t>(coord.layer) * conv_layer_stride +
            static_cast<std::int64_t>(row.source_state_slot) * (3LL * Geometry::kConvChannels) + channel;
        __nv_bfloat16* destination_history =
            conv_layer0 + static_cast<std::int64_t>(coord.layer) * conv_layer_stride +
            static_cast<std::int64_t>(row.destination_state_slot) * (3LL * Geometry::kConvChannels) + channel;
        const __nv_bfloat16* record =
            conv_record + record_column(coord, 0) * Geometry::kConvChannels + channel;

        __nv_bfloat16 h0;
        __nv_bfloat16 h1;
        __nv_bfloat16 h2;
        if (commit == 1) {
            h0 = source_history[Geometry::kConvChannels];
            h1 = source_history[2LL * Geometry::kConvChannels];
            h2 = record[0];
        } else if (commit == 2) {
            h0 = source_history[2LL * Geometry::kConvChannels];
            h1 = record[0];
            h2 = record[Geometry::kConvChannels];
        } else {
            h0 = record[static_cast<std::int64_t>(commit - 3) * Geometry::kConvChannels];
            h1 = record[static_cast<std::int64_t>(commit - 2) * Geometry::kConvChannels];
            h2 = record[static_cast<std::int64_t>(commit - 1) * Geometry::kConvChannels];
        }
        destination_history[0]                             = h0;
        destination_history[Geometry::kConvChannels]       = h1;
        destination_history[2LL * Geometry::kConvChannels] = h2;
    }
};

template <class State>
__device__ __forceinline__ void load_state_tile(float (&state)[kDvPerWarp][kQkPerLane],
                                                const State* base,
                                                const RecurrentCoordinates& coord) {
#pragma unroll
    for (int r = 0; r < kDvPerWarp; ++r) {
        load_qk_lane(state[r], base + static_cast<std::int64_t>(coord.dv_base + r) * kStateDim,
                     coord.dqk_base);
    }
}

template <class State>
__device__ __forceinline__ void store_state_tile(const float (&state)[kDvPerWarp][kQkPerLane],
                                                 State* base, const RecurrentCoordinates& coord) {
#pragma unroll
    for (int r = 0; r < kDvPerWarp; ++r) {
        store_qk_lane(state[r], base + static_cast<std::int64_t>(coord.dv_base + r) * kStateDim,
                      coord.dqk_base);
    }
}

// What a column's transition reads: its key, normalised as asked, its value row and its gates.
struct TransitionInputs {
    RawQkLane key;
    RawValueLane value;
    RawGatePair gate;
};

template <bool NormalizeInputs, class Effects, class Access>
__device__ __forceinline__ TransitionInputs load_transition(const Access& access, const RecurrentCoordinates& coord, std::int32_t token) {
    TransitionInputs in;
    in.key = load_raw_qk_lane(access.key_ptr(coord, token), coord.dqk_base);
    Effects::observe_key(access, coord, token, in.key);
    normalize_input<NormalizeInputs, false>(in.key.value, access, coord.lane, token);
    in.gate  = access.load_gate(coord, token);
    in.value = load_value_lane(access.value_ptr(coord, token), coord.lane, coord.dv_base);
    Effects::observe_value_gate(access, coord, token, in.value, in.gate);
    return in;
}

// Columns 0 to valid - 1 from the state tile in registers; none leaves everything as it is. A column's read-out and the next column's
// transition both start from the state the column leaves, so the shuffles of one do not wait for the other's.
template <bool NormalizeInputs, class Effects, class Access>
__device__ __forceinline__ void
run_recurrent_sequence(float (&state)[kDvPerWarp][kQkPerLane], const Access& access,
                       const RecurrentCoordinates& coord, std::int32_t valid) {
    if (valid <= 0) { return; }
    TransitionInputs in = load_transition<NormalizeInputs, Effects>(access, coord, 0);
    apply_gdn_transition(state, in.key.value, coord.lane, in.value.value, in.gate.g, in.gate.beta);
    for (std::int32_t token = 1; token < valid; ++token) {
        in = load_transition<NormalizeInputs, Effects>(access, coord, token);
        float partial[kDvPerWarp];
        row_products(state, in.key.value, partial);
        Effects::template publish_output<NormalizeInputs>(state, access, coord, token - 1);
        apply_gdn_update(state, in.key.value, partial, coord.lane, in.value.value, in.gate.g, in.gate.beta);
    }
    Effects::template publish_output<NormalizeInputs>(state, access, coord, valid - 1);
}

template <class Access>
__device__ __forceinline__ void zero_output_suffix(const Access& access,
                                                   const RecurrentCoordinates& coord,
                                                   std::int32_t valid, std::int32_t width) {
    if (coord.lane < kDvPerWarp) {
        for (std::int32_t token = valid; token < width; ++token) {
            access.output_ptr(coord, token)[coord.dv_base + coord.lane] = __float2bfloat16(0.0f);
        }
    }
}

template <bool NormalizeInputs, class State>
__global__ void __launch_bounds__(kWarpSize* kNumWarps, 2)
    recurrent_bf16_direct_kernel(const __nv_bfloat16* __restrict__ q,
                                 const __nv_bfloat16* __restrict__ k,
                                 const __nv_bfloat16* __restrict__ v, const float* __restrict__ g,
                                 const float* __restrict__ beta,
                                 const State* __restrict__ state_read,
                                 State* __restrict__ state_write, __nv_bfloat16* __restrict__ out,
                                 std::int32_t width, head_map heads, float scale) {
    const DirectAccess<State> access{q, k, v, g, beta, state_read, state_write, out, heads, width, scale};
    const RecurrentCoordinates coord = access.coordinates();
    __align__(16) float state[kDvPerWarp][kQkPerLane];
    load_state_tile(state, access.state_read_base(coord), coord);
    run_recurrent_sequence<NormalizeInputs, OutputEffects>(state, access, coord, width);
    store_state_tile(state, access.state_write_base(coord), coord);
}

template <bool NormalizeInputs, class State>
__global__ void __launch_bounds__(kWarpSize* kNumWarps, 2)
    recurrent_batch_update_kernel(BatchUpdateAccess<State> access) {
    const RecurrentCoordinates coord = access.coordinates();
    __align__(16) float state[kDvPerWarp][kQkPerLane];
    // As in the record kernel: the state tile was last written by an earlier round and its slot comes
    // from the round's ingress, so it loads before waiting on the kernels that feed q/k/v and the gates.
    load_state_tile(state, access.state_read_base(coord), coord);
    pdl::enter_streaming();
    // The reader of the normalized rows may take its places and load its weights now.
    if (access.head_norm.weight != nullptr) { pdl::trigger_dependents(); }
    run_recurrent_sequence<NormalizeInputs, OutputEffects>(state, access, coord, 1);
    store_state_tile(state, access.state_write_base(coord), coord);
    __shared__ std::int32_t last;
    normalise_head(access.head_norm, access.out, coord, access.heads, coord.batch, 1, last);
}

// The record kernel's inputs for its CTA in shared memory (candidates QJ-01): q and k of its qk head, its state
// tile's value rows and its value head's gates, over the row's `valid` columns (at most kRecordConvMaxWidth). Every
// load is issued before the first store, so the recurrence that follows meets no global latency per column.
template <bool Masked, class State>
__device__ __forceinline__ void stage_record_inputs(const RecordAccess<Masked, State>& access,
                                                    const RecurrentCoordinates& coord, std::int32_t valid,
                                                    RecordConvShared& shared) {
    constexpr int kThreads     = kWarpSize * kNumWarps;
    constexpr int kPieces      = kStateDim / 4; // 8-byte pieces of a q or k row (8-byte aligned)
    constexpr int kQkPasses    = kRecordConvMaxWidth * kPieces / kThreads;
    constexpr int kValuePasses = kRecordConvMaxWidth * kBlockDv / kThreads;
    static_assert(kQkPasses * kThreads == kRecordConvMaxWidth * kPieces);
    static_assert(kValuePasses * kThreads == kRecordConvMaxWidth * kBlockDv && kRecordConvMaxWidth <= kThreads);
    const int thread = coord.warp * kWarpSize + coord.lane;
    const int row0   = static_cast<int>(coord.state_tile) * kBlockDv;
    uint2 query[kQkPasses], key[kQkPasses];
    __nv_bfloat16 value[kValuePasses];
#pragma unroll
    for (int p = 0; p < kQkPasses; ++p) {
        const int i = thread + p * kThreads, token = i / kPieces, piece = i % kPieces;
        if (token < valid) {
            query[p] = *reinterpret_cast<const uint2*>(access.query_ptr(coord, token) + 4 * piece);
            key[p]   = *reinterpret_cast<const uint2*>(access.key_ptr(coord, token) + 4 * piece);
        }
    }
#pragma unroll
    for (int p = 0; p < kValuePasses; ++p) {
        const int i = thread + p * kThreads, token = i / kBlockDv;
        if (token < valid) { value[p] = access.value_ptr(coord, token)[row0 + i % kBlockDv]; }
    }
    RawGatePair gate{};
    if (thread < valid) { gate = access.load_gate(coord, thread); }
    {
        // A warp holds whole rows here (lane = piece, column = warp + 4 p), exactly the lane grouping of
        // qk_inverse_norm: each column's two scales are computed once for the CTA, before the barrier.
#pragma unroll
        for (int p = 0; p < kQkPasses; ++p) {
            const int token = coord.warp + p * (kThreads / kPieces);
            if (token < valid) {
                publish_qk_inverse_norm(query[p], coord.lane, &shared.query_scale[token]);
                publish_qk_inverse_norm(key[p], coord.lane, &shared.key_scale[token]);
            }
        }
    }
#pragma unroll
    for (int p = 0; p < kQkPasses; ++p) {
        const int i = thread + p * kThreads, token = i / kPieces, piece = i % kPieces;
        if (token < valid) {
            *reinterpret_cast<uint2*>(&shared.query[token][4 * piece]) = query[p];
            *reinterpret_cast<uint2*>(&shared.key[token][4 * piece])   = key[p];
        }
    }
#pragma unroll
    for (int p = 0; p < kValuePasses; ++p) {
        const int i = thread + p * kThreads, token = i / kBlockDv;
        if (token < valid) { shared.value[token][row0 + i % kBlockDv] = value[p]; }
    }
    if (thread < valid) {
        shared.g[thread]    = gate.g;
        shared.beta[thread] = gate.beta;
    }
}

// `Staged` (widths up to kRecordConvMaxWidth): the inputs are staged in shared memory first; the recurrence then
// reads the same bits from there, so the outputs and records are unchanged.
template <bool Masked, bool Staged, class State>
__global__ void __launch_bounds__(kWarpSize* kNumWarps, 2)
    recurrent_record_kernel(RecordAccess<Masked, State> access) {
    const RecurrentCoordinates coord = access.coordinates();
    __align__(16) float state[kDvPerWarp][kQkPerLane];
    // Verification leaves the persistent state unchanged: it was last written by the preceding
    // round's fold, which completes before this round's graph starts, and its slot comes from the
    // round's ingress. The tile therefore loads before waiting on the projection that feeds q/k/v.
    load_state_tile(state, access.state_read_base(coord), coord);
    pdl::enter_streaming();
    const std::int32_t valid = access.active_columns(coord);
    if constexpr (Staged) {
        __shared__ __align__(16) RecordConvShared shared;
        stage_record_inputs(access, coord, valid, shared);
        __syncthreads();
        const RecordConvSharedAccess<RecordAccess<Masked, State>> inputs{access, shared, access.scale};
        run_recurrent_sequence<true, RecordEffects>(state, inputs, coord, valid);
    } else {
        run_recurrent_sequence<true, RecordEffects>(state, access, coord, valid);
    }
    zero_output_suffix(access, coord, valid, access.width);
}

// gated_delta_net_replay_record_conv. Thread i evaluates channel i of the CTA's q and k heads over the row's
// columns, value channel i mod 16 of its state tile at every eighth column from i / 16, and the last warp one
// column's gates per lane; the recurrence then runs from shared memory as recurrent_record_kernel's.
template <bool ADirect, class State>
__global__ void __launch_bounds__(kWarpSize* kNumWarps, 2)
    recurrent_record_conv_kernel(const __grid_constant__ RecordConvAccess<State> access) {
    __shared__ __align__(16) RecordConvShared shared;
    const RecordAccess<false, State>& record = access.record;
    const RecurrentCoordinates coord         = record.coordinates();
    const std::int32_t width                 = record.active_columns(coord); // the row's own in a packed call
    const int thread                         = coord.warp * kWarpSize + coord.lane;
    const std::int64_t C                     = access.conv_channels;
    const std::int64_t key_channels          = static_cast<std::int64_t>(record.heads.H_qk) * kStateDim;
    const std::int64_t qc = static_cast<std::int64_t>(coord.qk_head) * kStateDim + thread;
    const std::int64_t kc = key_channels + qc;
    const int value_row   = coord.state_tile * kBlockDv + thread % kBlockDv;
    const std::int64_t vc = 2 * key_channels + static_cast<std::int64_t>(coord.value_head) * kStateDim + value_row;
    __align__(16) float state[kDvPerWarp][kQkPerLane];
    // As in recurrent_record_kernel; the convolution history likewise was last written by the preceding fold.
    load_state_tile(state, record.state_read_base(coord), coord);
    const __nv_bfloat16* history =
        access.conv_states + static_cast<std::int64_t>(record.initial_slots[coord.batch]) * 3 * C;
    const ConvChannel qch = load_conv_channel(access.conv_weight, history, C, qc);
    const ConvChannel kch = load_conv_channel(access.conv_weight, history, C, kc);
    const ConvChannel vch = load_conv_channel(access.conv_weight, history, C, vc);
    pdl::enter_streaming();
    if (access.head_norm.weight != nullptr) { pdl::trigger_dependents(); } // as in recurrent_batch_update_kernel

    // Every global read comes before the first sum, so that no two wait for each other.
    constexpr int kValuePasses = kRecordConvMaxWidth * kBlockDv / (kWarpSize * kNumWarps);
    const __nv_bfloat16* x     = access.qkv + coord.first_column * C;
    __nv_bfloat16 xq[kRecordConvMaxWidth], xk[kRecordConvMaxWidth], xv[kValuePasses][4];
#pragma unroll
    for (int t = 0; t < kRecordConvMaxWidth; ++t) {
        if (t < width) {
            xq[t] = x[t * C + qc];
            xk[t] = x[t * C + kc];
        }
    }
    const int value_column = thread / kBlockDv; // and every eighth from there
#pragma unroll
    for (int p = 0; p < kValuePasses; ++p) {
        if (value_column + p * (kStateDim / kBlockDv) < width) { conv_inputs(vch, x, C, vc, value_column + p * (kStateDim / kBlockDv), xv[p]); }
    }
    const int gate_column = thread - (kNumWarps - 1) * kWarpSize;
    const bool gates      = gate_column >= 0 && gate_column < width;
    __nv_bfloat16 a = __float2bfloat16(0.0f), b = a;
    float a_log = 0.0f, dt_bias = 0.0f;
    if (gates) {
        const std::int64_t column = record.column(coord, gate_column);
        const int h               = static_cast<int>(coord.value_head);
        a                         = access.gate_a[column * access.gate_a_ld + h];
        b                         = access.gate_b[column * access.gate_b_ld + h];
        a_log                     = access.a_log[h];
        dt_bias                   = access.dt_bias[h];
    }

    bool special     = false; // a sum whose quotient silu_in_range leaves to silu
    __nv_bfloat16 q0 = qch.s0, q1 = qch.s1, q2 = qch.s2, k0 = kch.s0, k1 = kch.s1, k2 = kch.s2;
#pragma unroll
    for (int t = 0; t < kRecordConvMaxWidth; ++t) {
        if (t < width) {
            shared.query[t][thread] = __float2bfloat16_rn(silu_in_range(conv_sum(qch, q0, q1, q2, xq[t]), special));
            shared.key[t][thread]   = __float2bfloat16_rn(silu_in_range(conv_sum(kch, k0, k1, k2, xk[t]), special));
            q0 = q1;
            q1 = q2;
            q2 = xq[t];
            k0 = k1;
            k1 = k2;
            k2 = xk[t];
        }
    }
#pragma unroll
    for (int p = 0; p < kValuePasses; ++p) {
        const int column = value_column + p * (kStateDim / kBlockDv);
        if (column < width) {
            shared.value[column][value_row] =
                __float2bfloat16_rn(silu_in_range(conv_sum(vch, xv[p][0], xv[p][1], xv[p][2], xv[p][3]), special));
        }
    }
    if (special) {
        const auto again = [&](const ConvChannel& ch, std::int64_t c, std::int32_t column) {
            __nv_bfloat16 in[4];
            conv_inputs(ch, x, C, c, column, in);
            return __float2bfloat16_rn(silu(conv_sum(ch, in[0], in[1], in[2], in[3])));
        };
#pragma unroll 1
        for (std::int32_t t = 0; t < width; ++t) {
            shared.query[t][thread] = again(qch, qc, t);
            shared.key[t][thread]   = again(kch, kc, t);
            if (t % (kStateDim / kBlockDv) == value_column) { shared.value[t][value_row] = again(vch, vc, t); }
        }
    }
    if (gates) { gdn_gate_values<ADirect>(a, b, a_log, dt_bias, shared.g[gate_column], shared.beta[gate_column]); }
    __syncthreads();
    // The 2 * width scales, four to a warp's pass, published with a second barrier.
    for (int first = 4 * coord.warp; first < 2 * width; first += 4 * kNumWarps) {
        const auto query  = [&](int i) { return first + i >= width; };
        const auto column = [&](int i) { return first + i - (query(i) ? width : 0); };
        publish_qk_inverse_norms(
            min(4, 2 * width - first), coord.lane, [&](int i) { return query(i) ? shared.query[column(i)] : shared.key[column(i)]; },
            [&](int i) { return query(i) ? &shared.query_scale[column(i)] : &shared.key_scale[column(i)]; });
    }
    __syncthreads();
    const RecordConvSharedAccess<RecordAccess<false, State>> inputs{record, shared, record.scale};
    run_recurrent_sequence<true, RecordEffects>(state, inputs, coord, width);
    normalise_head(access.head_norm, record.out, coord, record.heads, coord.first_column, width, shared.last);
}

// One step of a verification-tree walk: the column it computes, where its starting state comes
// from (the state the previous step left, a shared-memory slot, or the state after its parent
// rebuilt from the initial state) and the slot that keeps its state for later children.
struct TreeWalkStep {
    std::int8_t column;
    std::int8_t restore;
    std::int8_t save;
    std::int8_t unused;
};

inline constexpr std::int8_t kTreeWalkContinue = -1;
inline constexpr std::int8_t kTreeWalkReplay   = -2;
inline constexpr std::int8_t kTreeWalkNoSlot   = -1;

// Orders a tree row's columns depth first, every node's later-drawn children before its first
// child (a main column's main-chain child), so a branch node holds a slot only while its side
// subtrees run: a main column's slot is released when the walk returns to the main chain, and a
// row with s side columns nests at most (s+1)/2 slots. A branch node beyond the Slots free slots
// is rebuilt from the initial state when the walk returns to it. Returns the step count (nodes).
template <int Slots>
__device__ int build_tree_walk(const SpeculativeTreeRow& row, TreeWalkStep* steps) {
    struct Pending {
        int node;
        int next;
        int slot;
    };

    // A pending node has an unvisited child, so it is an inner node with at least two children:
    // a row has at most leaves-1 <= kSpeculativeTreeMaxPaths-1 of them.
    Pending stack[kSpeculativeTreeMaxPaths];
    int depth           = 0;
    int count           = 0;
    unsigned free_slots = (1U << Slots) - 1U;
    int node            = 0;
    std::int8_t restore = kTreeWalkContinue;
    while (true) {
        const int first  = row.first_child[node];
        const int second = first >= 0 ? row.next_sibling[first] : -1;
        TreeWalkStep step{static_cast<std::int8_t>(node), restore, kTreeWalkNoSlot, 0};
        restore = kTreeWalkContinue;
        if (second >= 0) {
            int slot = kTreeWalkNoSlot;
            if (free_slots != 0U) {
                slot = __ffs(static_cast<int>(free_slots)) - 1;
                free_slots &= free_slots - 1U;
            }
            step.save       = static_cast<std::int8_t>(slot);
            steps[count++]  = step;
            const int after = row.next_sibling[second];
            stack[depth++]  = {node, after >= 0 ? after : first, slot};
            node            = second;
            continue;
        }
        steps[count++] = step;
        if (first >= 0) {
            node = first;
            continue;
        }
        if (depth == 0) { return count; }
        Pending& top = stack[depth - 1];
        node         = top.next;
        restore      = top.slot >= 0 ? static_cast<std::int8_t>(top.slot) : kTreeWalkReplay;
        if (node == row.first_child[top.node]) {
            // The last child: the slot is read by this step before any later step saves into it.
            if (top.slot >= 0) { free_slots |= 1U << top.slot; }
            --depth;
        } else {
            const int after = row.next_sibling[node];
            top.next        = after >= 0 ? after : row.first_child[top.node];
        }
    }
}

template <int Slots>
struct TreeWalkShared {
    TreeWalkStep steps[kSpeculativeTreeMaxNodes];
    int count;
    // Slot s holds every thread's state tile, [s][r][thread] for row r of its tile.
    float4 saved[Slots][kDvPerWarp][kWarpSize * kNumWarps];
};

__device__ __forceinline__ void save_state_tile(const float (&state)[kDvPerWarp][kQkPerLane],
                                                float4 (&slot)[kDvPerWarp][kWarpSize * kNumWarps],
                                                int thread) {
#pragma unroll
    for (int r = 0; r < kDvPerWarp; ++r) {
        slot[r][thread] = make_float4(state[r][0], state[r][1], state[r][2], state[r][3]);
    }
}

__device__ __forceinline__ void
restore_state_tile(float (&state)[kDvPerWarp][kQkPerLane],
                   const float4 (&slot)[kDvPerWarp][kWarpSize * kNumWarps], int thread) {
#pragma unroll
    for (int r = 0; r < kDvPerWarp; ++r) {
        const float4 value = slot[r][thread];
        state[r][0]        = value.x;
        state[r][1]        = value.y;
        state[r][2]        = value.z;
        state[r][3]        = value.w;
    }
}

// Rebuilds the state after `node` from the initial state along its root path: the same
// transitions the walk applied there, without effects.
template <class State>
__device__ void replay_root_path(float (&state)[kDvPerWarp][kQkPerLane],
                                 const RecordAccess<true, State>& access,
                                 const RecurrentCoordinates& coord, const SpeculativeTreeRow& row,
                                 int node) {
    int path[kSpeculativeTreeMaxPathLength];
    int length = 0;
    for (int at = node; at >= 0; at = row.parent[at]) { path[length++] = at; }
    load_state_tile(state, access.state_read_base(coord), coord);
    for (int i = length - 1; i >= 0; --i) {
        RawQkLane key = load_raw_qk_lane(access.key_ptr(coord, path[i]), coord.dqk_base);
        normalize_qk_lane<true>(key.value, coord.lane);
        const RawGatePair gate = access.load_gate(coord, path[i]);
        const RawValueLane value =
            load_value_lane(access.value_ptr(coord, path[i]), coord.lane, coord.dv_base);
        apply_gdn_transition(state, key.value, coord.lane, value.value, gate.g, gate.beta);
    }
}

// Verification-tree record: one CTA per (request row, value head, state tile) walks its row's tree
// once (build_tree_walk), so every live column is computed exactly once, by the chain recurrence
// of its root path from the row's initial state, and publishes its output and records. A chain
// row of a tree round walks its valid prefix.
template <int Slots, class State>
__global__ void __launch_bounds__(kWarpSize* kNumWarps, 4)
    recurrent_tree_walk_kernel(const __grid_constant__ RecordAccess<true, State> access,
                               const SpeculativeTreeRow* __restrict__ trees) {
    __shared__ TreeWalkShared<Slots> shared;
    const RecurrentCoordinates coord = access.coordinates();
    const SpeculativeTreeRow& row    = trees[coord.batch];
    const int thread                 = coord.warp * kWarpSize + coord.lane;
    // Tree rows and valid columns come from the round's ingress and tree build, which precede the
    // verification forward, so the walk is ordered before waiting on the projection.
    if (thread == 0) {
        if (row.tree != 0) {
            shared.count = build_tree_walk<Slots>(row, shared.steps);
        } else {
            const std::int32_t valid = access.valid_columns[coord.batch];
            for (int c = 0; c < valid; ++c) {
                shared.steps[c] = {static_cast<std::int8_t>(c), kTreeWalkContinue, kTreeWalkNoSlot,
                                   0};
            }
            shared.count = valid < 0 ? 0 : valid;
        }
    }
    __align__(16) float state[kDvPerWarp][kQkPerLane];
    load_state_tile(state, access.state_read_base(coord), coord);
    __syncthreads();
    pdl::enter_streaming();
    const int count = shared.count;
    if (count > 0) {
        TreeWalkStep step = shared.steps[0];
        RawQkLane key     = load_raw_qk_lane(access.key_ptr(coord, step.column), coord.dqk_base);
        RecordEffects::observe_key(access, coord, step.column, key);
        normalize_qk_lane<true>(key.value, coord.lane);
        for (int i = 0; i < count; ++i) {
            const int column = step.column;
            if (step.restore >= 0) {
                restore_state_tile(state, shared.saved[step.restore], thread);
            } else if (step.restore == kTreeWalkReplay) {
                replay_root_path(state, access, coord, row, row.parent[column]);
            }
            const RawGatePair gate = access.load_gate(coord, column);
            const RawValueLane value =
                load_value_lane(access.value_ptr(coord, column), coord.lane, coord.dv_base);
            RecordEffects::observe_value_gate(access, coord, column, value, gate);
            apply_gdn_transition(state, key.value, coord.lane, value.value, gate.g, gate.beta);
            if (step.save >= 0) { save_state_tile(state, shared.saved[step.save], thread); }
            if (i + 1 < count) {
                step = shared.steps[i + 1];
                key  = load_raw_qk_lane(access.key_ptr(coord, step.column), coord.dqk_base);
                RecordEffects::observe_key(access, coord, step.column, key);
                normalize_qk_lane<true>(key.value, coord.lane);
            }
            RecordEffects::publish_output<true>(state, access, coord, column);
        }
    }
    const std::int32_t live = row.tree != 0 ? row.nodes : count;
    zero_output_suffix(access, coord, live, access.width);
}

template <class Geometry, class State>
__global__ void __launch_bounds__(kWarpSize* kNumWarps, 2)
    recurrent_fold_kernel(const __grid_constant__ FoldAccess<Geometry, State> access) {
    const RecurrentCoordinates coord = access.coordinates();
    const std::int32_t valid         = access.active_columns(coord);
    if (valid == 0) { return; }
    __align__(16) float state[kDvPerWarp][kQkPerLane];
    load_state_tile(state, access.state_read_base(coord), coord);
    run_recurrent_sequence<true, FoldEffects>(state, access, coord, valid);
    access.store_final_state(coord, state);
    access.publish_final_conv_history(coord, valid);
}

} // namespace infernix::ops::detail::gated_delta_net
