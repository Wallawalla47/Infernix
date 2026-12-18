#pragma once

// Mistral 5's Gated DeltaProduct (GDP; docs/maintainer/mistral5_nano-design.md §9.1-9.2) on the gated delta rule's
// SIMT recurrence (recurrent.cuh): a warp holds kDvPerWarp value rows of all 128 keys, a CTA kBlockDv rows, so a
// head's 64 value rows are kGdpStateTiles CTAs. A token takes kGdpSteps delta steps, the decay on the first only, and
// is read out after the last. Every GDP form runs run_gdp_sequence and apply_gdp_step, so a replay of recorded inputs
// reproduces the verify block's bits.

#include "infernix/ops/gated_delta_product.h"
#include "ops/kernel/gdn_gate_values.cuh"
#include "ops/linear_attention/gated_delta_net/recurrent.cuh"

#include <cstdint>

namespace infernix::ops::detail::gated_delta_net {

inline constexpr int kGdpStateTiles          = kGdpValueDim / kBlockDv;
inline constexpr std::int64_t kGdpHeadState  = std::int64_t{kGdpValueDim} * kGdpKeyDim;
static_assert(kGdpKeyDim == kStateDim && kGdpValueDim % kBlockDv == 0);

// One delta step: with Decay, S = alpha S + beta (v - alpha S k) k^T; without, S = S + beta (v - S k) k^T. Every
// product and sum is an explicit FMA (no contraction left to the compiler), so Decay with alpha = 1 gives the step
// without it bit for bit.
template <bool Decay>
__device__ __forceinline__ void apply_gdp_step(float (&state)[kDvPerWarp][kQkPerLane], const float (&key)[kQkPerLane],
                                               float v_local, float alpha, float beta) {
#pragma unroll
    for (int r = 0; r < kDvPerWarp; ++r) {
        float partial = 0.0f;
#pragma unroll
        for (int c = 0; c < kQkPerLane; ++c) { partial = fmaf(state[r][c], key[c], partial); }
        partial = warp_sum<kWarpSize>(partial);

        const float v_r   = __shfl_sync(kFullWarpMask, v_local, r, kWarpSize);
        const float delta = beta * (Decay ? fmaf(-alpha, partial, v_r) : v_r - partial);
#pragma unroll
        for (int c = 0; c < kQkPerLane; ++c) {
            state[r][c] = fmaf(delta, key[c], Decay ? alpha * state[r][c] : state[r][c]);
        }
    }
}

// A token's raw inputs for this lane: its three keys (four elements a lane), its value rows (lanes below kDvPerWarp)
// and its gates.
struct GdpTokenInputs {
    RawQkLane key[kGdpSteps];
    RawValueLane value[kGdpSteps];
    float beta[kGdpSteps];
    float g;
};

template <class Access>
__device__ __forceinline__ GdpTokenInputs load_gdp_token(const Access& access, const RecurrentCoordinates& coord,
                                                         std::int32_t token) {
    GdpTokenInputs in;
    access.gates(coord, token, in.g, in.beta);
#pragma unroll
    for (int j = 0; j < kGdpSteps; ++j) {
        in.key[j]   = load_raw_qk_lane(access.key_ptr(coord, token, j), coord.dqk_base);
        in.value[j] = load_value_lane(access.value_ptr(coord, token, j), coord.lane, coord.dv_base);
    }
    return in;
}

// The forms' side effects: observe_token sees a token's raw inputs before its steps (what a record stores), and
// publish_output runs after its last step.
struct GdpOutputEffects {
    template <class Access>
    __device__ __forceinline__ static void observe_token(const Access&, const RecurrentCoordinates&, std::int32_t,
                                                         const GdpTokenInputs&) {}

    template <class Access>
    __device__ __forceinline__ static void publish_output(float (&state)[kDvPerWarp][kQkPerLane], const Access& access,
                                                          const RecurrentCoordinates& coord, std::int32_t token) {
        readout_and_store<true>(state, access, coord, token);
    }
};

// Tokens 0 .. valid - 1 from the state tile in registers. The next token's inputs are loaded before this token's
// readout, so their latency overlaps it.
template <class Effects, class Access>
__device__ __forceinline__ void run_gdp_sequence(float (&state)[kDvPerWarp][kQkPerLane], const Access& access,
                                                 const RecurrentCoordinates& coord, std::int32_t valid) {
    GdpTokenInputs in = load_gdp_token(access, coord, 0);
    for (std::int32_t token = 0; token < valid; ++token) {
        Effects::observe_token(access, coord, token, in);
        // Each key is normalized just before its step. (All three reductions ahead of the steps gives the same bits but
        // was measured 17 % slower on the direct form at T = 64 and 1,024, 2026-12-18.)
        normalize_input<true, false>(in.key[0].value, access, coord.lane, token);
        apply_gdp_step<true>(state, in.key[0].value, in.value[0].value, expf(in.g), in.beta[0]);
#pragma unroll
        for (int j = 1; j < kGdpSteps; ++j) {
            normalize_input<true, false>(in.key[j].value, access, coord.lane, token);
            apply_gdp_step<false>(state, in.key[j].value, in.value[j].value, 1.0f, in.beta[j]);
        }
        if (token + 1 < valid) { in = load_gdp_token(access, coord, token + 1); }
        Effects::publish_output(state, access, coord, token);
    }
}

// Where a form's CTA finds its column `column(coord, token)`'s inputs; the state bases are the forms' own.
struct GdpColumnAccess {
    const __nv_bfloat16* q;
    const __nv_bfloat16* k;
    const __nv_bfloat16* v;
    __nv_bfloat16* out;
    head_map heads;

    __device__ __forceinline__ std::int64_t qk_row(std::int64_t column, const RecurrentCoordinates& coord) const {
        return column * heads.H_qk + coord.qk_head;
    }
    __device__ __forceinline__ std::int64_t value_row(std::int64_t column, const RecurrentCoordinates& coord) const {
        return column * heads.H_v + coord.value_head;
    }
    __device__ __forceinline__ const __nv_bfloat16* key_at(std::int64_t column, const RecurrentCoordinates& coord,
                                                           int step) const {
        return k + (qk_row(column, coord) * kGdpSteps + step) * kGdpKeyDim;
    }
    __device__ __forceinline__ const __nv_bfloat16* value_at(std::int64_t column, const RecurrentCoordinates& coord,
                                                             int step) const {
        return v + (value_row(column, coord) * kGdpSteps + step) * kGdpValueDim;
    }
    __device__ __forceinline__ const __nv_bfloat16* query_at(std::int64_t column,
                                                             const RecurrentCoordinates& coord) const {
        return q + qk_row(column, coord) * kGdpKeyDim;
    }
    __device__ __forceinline__ __nv_bfloat16* output_at(std::int64_t column, const RecurrentCoordinates& coord) const {
        return out + value_row(column, coord) * kGdpValueDim;
    }
};

// gdp_gating's gates (the direct form): g FP32 [H,C], beta FP32 [3,H,C].
struct GdpStoredGates {
    const float* g;
    const float* beta_values;

    __device__ __forceinline__ void at(std::int64_t column, const RecurrentCoordinates& coord, std::int32_t heads,
                                       float& decay, float (&beta)[kGdpSteps]) const {
        const std::int64_t row = column * heads + coord.value_head;
        decay                  = g[row];
#pragma unroll
        for (int j = 0; j < kGdpSteps; ++j) { beta[j] = beta_values[row * kGdpSteps + j]; }
    }
};

// The gating projection's rows (GdpGating), evaluated in place with gdp_gating's arithmetic (the batch update).
struct GdpRawGates {
    const __nv_bfloat16* decay;
    const __nv_bfloat16* beta_logits;
    std::int64_t decay_ld;
    std::int64_t beta_ld;
    const float* a_log;
    const float* dt_bias;

    __device__ __forceinline__ void at(std::int64_t column, const RecurrentCoordinates& coord, float& g,
                                       float (&beta)[kGdpSteps]) const {
        const std::uint32_t h = coord.value_head;
        gdp_gate_values<kGdpSteps>(decay[column * decay_ld + h], beta_logits + column * beta_ld + h * kGdpSteps,
                                   a_log[h], dt_bias[h], g, beta);
    }
};

// The direct form: one sequence, column t is token t; grid (H, 1, kGdpStateTiles).
struct GdpDirectAccess {
    GdpColumnAccess columns;
    GdpStoredGates stored;
    const float* state_read;
    float* state_write;
    float scale;

    __device__ __forceinline__ RecurrentCoordinates coordinates() const {
        return make_coordinates(0, 0, static_cast<std::int32_t>(blockIdx.z), columns.heads);
    }
    __device__ __forceinline__ const float* state_read_base(const RecurrentCoordinates& coord) const {
        return state_read + coord.value_head * kGdpHeadState;
    }
    __device__ __forceinline__ float* state_write_base(const RecurrentCoordinates& coord) const {
        return state_write + coord.value_head * kGdpHeadState;
    }
    __device__ __forceinline__ const __nv_bfloat16* key_ptr(const RecurrentCoordinates& coord, std::int32_t token,
                                                            int step) const {
        return columns.key_at(token, coord, step);
    }
    __device__ __forceinline__ const __nv_bfloat16* value_ptr(const RecurrentCoordinates& coord, std::int32_t token,
                                                              int step) const {
        return columns.value_at(token, coord, step);
    }
    __device__ __forceinline__ void gates(const RecurrentCoordinates& coord, std::int32_t token, float& g,
                                          float (&beta)[kGdpSteps]) const {
        stored.at(token, coord, columns.heads.H_v, g, beta);
    }
    __device__ __forceinline__ const __nv_bfloat16* query_ptr(const RecurrentCoordinates& coord,
                                                              std::int32_t token) const {
        return columns.query_at(token, coord);
    }
    __device__ __forceinline__ __nv_bfloat16* output_ptr(const RecurrentCoordinates& coord, std::int32_t token) const {
        return columns.output_at(token, coord);
    }
};

// The batch-update form: row b is column b, from slot source_state_slots[b] to destination_state_slots[b]; grid
// (H, B, kGdpStateTiles).
struct GdpBatchUpdateAccess {
    GdpColumnAccess columns;
    GdpRawGates raw;
    const float* states_read;
    float* states_write;
    const std::int32_t* source_state_slots;
    const std::int32_t* destination_state_slots;
    std::int64_t state_slot_stride;
    float scale;

    __device__ __forceinline__ RecurrentCoordinates coordinates() const {
        return make_coordinates(static_cast<std::int32_t>(blockIdx.y), 0, static_cast<std::int32_t>(blockIdx.z),
                                columns.heads);
    }
    __device__ __forceinline__ const float* state_read_base(const RecurrentCoordinates& coord) const {
        return states_read + source_state_slots[coord.batch] * state_slot_stride + coord.value_head * kGdpHeadState;
    }
    __device__ __forceinline__ float* state_write_base(const RecurrentCoordinates& coord) const {
        return states_write + destination_state_slots[coord.batch] * state_slot_stride +
               coord.value_head * kGdpHeadState;
    }
    __device__ __forceinline__ const __nv_bfloat16* key_ptr(const RecurrentCoordinates& coord, std::int32_t,
                                                            int step) const {
        return columns.key_at(coord.batch, coord, step);
    }
    __device__ __forceinline__ const __nv_bfloat16* value_ptr(const RecurrentCoordinates& coord, std::int32_t,
                                                              int step) const {
        return columns.value_at(coord.batch, coord, step);
    }
    __device__ __forceinline__ void gates(const RecurrentCoordinates& coord, std::int32_t, float& g,
                                          float (&beta)[kGdpSteps]) const {
        raw.at(coord.batch, coord, g, beta);
    }
    __device__ __forceinline__ const __nv_bfloat16* query_ptr(const RecurrentCoordinates& coord, std::int32_t) const {
        return columns.query_at(coord.batch, coord);
    }
    __device__ __forceinline__ __nv_bfloat16* output_ptr(const RecurrentCoordinates& coord, std::int32_t) const {
        return columns.output_at(coord.batch, coord);
    }
};

} // namespace infernix::ops::detail::gated_delta_net
