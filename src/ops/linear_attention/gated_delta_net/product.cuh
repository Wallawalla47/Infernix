#pragma once

// Mistral 5's Gated DeltaProduct (GDP; docs/maintainer/mistral5_nano-design.md §9.1-9.2) on the gated delta rule's
// SIMT recurrence (recurrent.cuh). A warp holds four value rows of all 128 keys, or two in the wide prompt
// kernel. Each token takes kGdpSteps steps with decay on the first and readout after the last. All forms share
// apply_gdp_step and the same readout reduction order, so replay reproduces the verification bits.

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
//
// The lanes that end with a row's sum (scatter_sums) work out its delta and hand it to every lane.
template <bool Decay, int Rows>
__device__ __forceinline__ void apply_gdp_step(float (&state)[Rows][kQkPerLane], const float (&key)[kQkPerLane], int lane,
                                               float v_local, float alpha, float beta) {
    constexpr int kShare = kWarpSize / Rows;
    float partial[Rows];
#pragma unroll
    for (int r = 0; r < Rows; ++r) {
        partial[r] = 0.0f;
#pragma unroll
        for (int c = 0; c < kQkPerLane; ++c) { partial[r] = fmaf(state[r][c], key[c], partial[r]); }
    }
    const float sum   = scatter_sums(partial, lane);
    const float v_row = __shfl_sync(kFullWarpMask, v_local, lane / kShare);
    const float own   = beta * (Decay ? fmaf(-alpha, sum, v_row) : v_row - sum);
#pragma unroll
    for (int r = 0; r < Rows; ++r) {
        const float delta = __shfl_sync(kFullWarpMask, own, kShare * r);
#pragma unroll
        for (int c = 0; c < kQkPerLane; ++c) {
            state[r][c] = fmaf(delta, key[c], Decay ? alpha * state[r][c] : state[r][c]);
        }
    }
}

// A token's inputs for this lane: its three keys and, where it is read out, its query (four elements a lane, their stored bits beside the
// values, which normalize_gdp_token scales), its value rows (lanes below kDvPerWarp) and its gates.
struct GdpTokenInputs {
    RawQkLane key[kGdpSteps];
    RawQkLane query;
    RawValueLane value[kGdpSteps];
    float beta[kGdpSteps];
    float g;
};

template <bool Query, class Access>
__device__ __forceinline__ GdpTokenInputs load_gdp_token(const Access& access, const RecurrentCoordinates& coord,
                                                         std::int32_t token) {
    GdpTokenInputs in{};
    access.gates(coord, token, in.g, in.beta);
#pragma unroll
    for (int j = 0; j < kGdpSteps; ++j) {
        in.key[j]   = load_raw_qk_lane(access.key_ptr(coord, token, j), coord.dqk_base);
        in.value[j] = load_value_lane(access.value_ptr(coord, token, j), coord.lane, coord.dv_base);
    }
    if constexpr (Query) { in.query = load_raw_qk_lane(access.query_ptr(coord, token), coord.dqk_base); }
    return in;
}

// A token's keys and, with Query, its query normalised in place, their four sums of squares in one fold: lane 8 i holds what
// qk_inverse_norm's lane 0 does.
template <bool Query>
__device__ __forceinline__ void normalize_gdp_token(RawQkLane (&key)[kGdpSteps], RawQkLane& query, int lane) {
    static_assert(kGdpSteps == 3);
    const float squares[4] = {qk_lane_squares(key[0].value), qk_lane_squares(key[1].value), qk_lane_squares(key[2].value),
                              Query ? qk_lane_squares(query.value) : 0.0f};
    const float inverse    = rsqrtf(scatter_sums(squares, lane) + kQkL2NormEps);
#pragma unroll
    for (int i = 0; i < (Query ? 4 : 3); ++i) {
        const float scale = __shfl_sync(kFullWarpMask, inverse, 8 * i);
        float(&value)[kQkPerLane] = i < kGdpSteps ? key[i].value : query.value;
#pragma unroll
        for (int c = 0; c < kQkPerLane; ++c) { value[c] *= scale; }
    }
}

// The forms' side effects: whether they read the state out, and observe_token, which sees a token's stored inputs (what a record keeps).
struct GdpOutputEffects {
    static constexpr bool kReadsOut = true;

    template <class Access>
    __device__ __forceinline__ static void observe_token(const Access&, const RecurrentCoordinates&, std::int32_t,
                                                         const GdpTokenInputs&) {}
};

// One token's transition by its normalised keys: three steps, the decay on the first.
__device__ __forceinline__ void apply_gdp_token(float (&state)[kDvPerWarp][kQkPerLane], const GdpTokenInputs& in, int lane) {
    apply_gdp_step<true>(state, in.key[0].value, lane, in.value[0].value, expf(in.g), in.beta[0]);
#pragma unroll
    for (int j = 1; j < kGdpSteps; ++j) {
        apply_gdp_step<false>(state, in.key[j].value, lane, in.value[j].value, 1.0f, in.beta[j]);
    }
}

// Tokens 0 to valid - 1 from the state tile in registers; none leaves everything as it is. A token's read-out runs beside the next one's
// loads and norms, which do not wait for the state.
template <class Effects, class Access>
__device__ __forceinline__ void run_gdp_sequence(float (&state)[kDvPerWarp][kQkPerLane], const Access& access,
                                                 const RecurrentCoordinates& coord, std::int32_t valid) {
    constexpr bool kQuery = Effects::kReadsOut;
    if (valid <= 0) { return; }
    GdpTokenInputs in = load_gdp_token<kQuery>(access, coord, 0);
    normalize_gdp_token<kQuery>(in.key, in.query, coord.lane);
    Effects::observe_token(access, coord, 0, in);
    apply_gdp_token(state, in, coord.lane);
    for (std::int32_t token = 1; token < valid; ++token) {
        const RawQkLane query = in.query;
        in                    = load_gdp_token<kQuery>(access, coord, token);
        if constexpr (kQuery) { store_readout(state, query.value, access.scale, coord, access.output_ptr(coord, token - 1)); }
        normalize_gdp_token<kQuery>(in.key, in.query, coord.lane);
        Effects::observe_token(access, coord, token, in);
        apply_gdp_token(state, in, coord.lane);
    }
    if constexpr (kQuery) { store_readout(state, in.query.value, access.scale, coord, access.output_ptr(coord, valid - 1)); }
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

// ------------------------------------------------------------------------------------------- replay records
// (gated_delta_product_replay_record: the verification block; gdn_replay_fold's GDP geometry: the commit)

// A record row's gates for its CTA's head, evaluated before the sequence (thread t: column t, gdp_gate_values), so no
// token waits on its gates' transcendentals (evaluating them in the chain measured 19-26 % slower on the direct form).
struct GdpStagedGates {
    float g[kGdpRecordMaxWidth];
    float beta[kGdpRecordMaxWidth][kGdpSteps];
};

// The record forms' inputs and outputs: row b's column t is column b W + t; the state is read from slot
// initial_slots[b] and never written.
struct GdpRecordAccess {
    GdpColumnAccess columns;
    GdpRawGates raw;
    const float* states;
    const std::int32_t* valid_columns; // null: every row's W columns
    const std::int32_t* initial_slots;
    __nv_bfloat16* key_record;         // [384,H,W,B]
    __nv_bfloat16* value_record;       // [192,H,W,B]
    float* gate_record;                // [4,H,W,B]
    std::int32_t width;
    std::int64_t state_slot_stride;
    float scale;

    __device__ __forceinline__ RecurrentCoordinates coordinates() const {
        return make_coordinates(static_cast<std::int32_t>(blockIdx.y), 0, static_cast<std::int32_t>(blockIdx.z),
                                columns.heads);
    }
    // The row's valid count, clamped to [0, W].
    __device__ __forceinline__ std::int32_t active_columns(const RecurrentCoordinates& coord) const {
        if (valid_columns == nullptr) { return width; }
        return min(max(valid_columns[coord.batch], 0), width);
    }
    __device__ __forceinline__ std::int64_t column(const RecurrentCoordinates& coord, std::int32_t token) const {
        return static_cast<std::int64_t>(coord.batch) * width + token;
    }
    __device__ __forceinline__ const float* state_read_base(const RecurrentCoordinates& coord) const {
        return states + initial_slots[coord.batch] * state_slot_stride + coord.value_head * kGdpHeadState;
    }

    // Thread t < count evaluates column t's gates for the CTA's head.
    __device__ __forceinline__ void stage_gates(const RecurrentCoordinates& coord, std::int32_t count,
                                                GdpStagedGates& staged) const {
        const int thread = coord.warp * kWarpSize + coord.lane;
        for (int t = thread; t < count; t += kWarpSize * kNumWarps) {
            raw.at(column(coord, t), coord, staged.g[t], staged.beta[t]);
        }
    }

    // A column's raw inputs, as observed before its steps: its keys by the state tile 0's first warp, its gates by
    // that warp's lane 0, and each warp's value rows by its lanes below kDvPerWarp.
    __device__ __forceinline__ void store_token(const RecurrentCoordinates& coord, std::int32_t token,
                                                const GdpTokenInputs& in) const {
        const std::int64_t c = column(coord, token);
        if (coord.state_tile == 0 && coord.warp == 0) {
            __nv_bfloat16* keys = key_record + columns.qk_row(c, coord) * (kGdpSteps * kGdpKeyDim);
#pragma unroll
            for (int j = 0; j < kGdpSteps; ++j) { store_vec(keys + j * kGdpKeyDim + coord.dqk_base, in.key[j].bits); }
            if (coord.lane == 0) {
                float* gates = gate_record + columns.value_row(c, coord) * (1 + kGdpSteps);
                gates[0]     = in.g;
#pragma unroll
                for (int j = 0; j < kGdpSteps; ++j) { gates[1 + j] = in.beta[j]; }
            }
        }
        if (coord.lane < kDvPerWarp) {
            __nv_bfloat16* values = value_record + columns.value_row(c, coord) * (kGdpSteps * kGdpValueDim);
#pragma unroll
            for (int j = 0; j < kGdpSteps; ++j) {
                values[j * kGdpValueDim + coord.dv_base + coord.lane] = in.value[j].bits;
            }
        }
    }
};

// run_gdp_sequence's view of a record row: the access's columns with the staged gates.
struct GdpRecordView {
    const GdpRecordAccess& record;
    const GdpStagedGates& staged;
    float scale;

    __device__ __forceinline__ const __nv_bfloat16* key_ptr(const RecurrentCoordinates& coord, std::int32_t token,
                                                            int step) const {
        return record.columns.key_at(record.column(coord, token), coord, step);
    }
    __device__ __forceinline__ const __nv_bfloat16* value_ptr(const RecurrentCoordinates& coord, std::int32_t token,
                                                              int step) const {
        return record.columns.value_at(record.column(coord, token), coord, step);
    }
    __device__ __forceinline__ void gates(const RecurrentCoordinates&, std::int32_t token, float& g,
                                          float (&beta)[kGdpSteps]) const {
        g = staged.g[token];
#pragma unroll
        for (int j = 0; j < kGdpSteps; ++j) { beta[j] = staged.beta[token][j]; }
    }
    __device__ __forceinline__ const __nv_bfloat16* query_ptr(const RecurrentCoordinates& coord,
                                                              std::int32_t token) const {
        return record.columns.query_at(record.column(coord, token), coord);
    }
    __device__ __forceinline__ __nv_bfloat16* output_ptr(const RecurrentCoordinates& coord, std::int32_t token) const {
        return record.columns.output_at(record.column(coord, token), coord);
    }
};

struct GdpRecordEffects {
    static constexpr bool kReadsOut = true;

    __device__ __forceinline__ static void observe_token(const GdpRecordView& view, const RecurrentCoordinates& coord,
                                                         std::int32_t token, const GdpTokenInputs& in) {
        view.record.store_token(coord, token, in);
    }
};

// Rebuilds the state after `node` from the row's initial state along its root path, with the walk's transitions.
__device__ __forceinline__ void gdp_replay_root_path(float (&state)[kDvPerWarp][kQkPerLane], const GdpRecordView& view,
                                                     const RecurrentCoordinates& coord, const SpeculativeTreeRow& row,
                                                     int node) {
    int path[kSpeculativeTreeMaxPathLength];
    int length = 0;
    for (int at = node; at >= 0; at = row.parent[at]) { path[length++] = at; }
    load_state_tile(state, view.record.state_read_base(coord), coord);
    for (int i = length - 1; i >= 0; --i) {
        GdpTokenInputs in = load_gdp_token<false>(view, coord, path[i]);
        normalize_gdp_token<false>(in.key, in.query, coord.lane);
        apply_gdp_token(state, in, coord.lane);
    }
}

// Mistral 5's fold geometry: 32 GDP layers of 24 heads, the convolution over [q | k | v] = 3,072 + 9,216 + 4,608
// channels.
inline constexpr std::int32_t kGdpFoldLayers   = 32;
inline constexpr std::int32_t kGdpConvChannels = kGdpHeads * (kGdpKeyDim + kGdpSteps * (kGdpKeyDim + kGdpValueDim));
static_assert(kGdpConvChannels == 16896);

// gdn_replay_fold over GDP records: CTA (head, row, layer * kGdpStateTiles + tile) replays the row's committed columns
// into its destination slot and publishes the convolution history.
struct GdpFoldAccess {
    const __nv_bfloat16* key_record;
    const __nv_bfloat16* value_record;
    const float* gate_record;
    const __nv_bfloat16* conv_record;
    float* recurrent_layer0;
    __nv_bfloat16* conv_layer0;
    std::int64_t recurrent_layer_stride;
    std::int64_t conv_layer_stride;
    std::int32_t record_capacity;
    std::int32_t width;
    GdnReplayFoldKernelRows rows;
    // As FoldAccess's device rows (GdnReplayFoldPlan::execute_device).
    const std::int32_t* device_slots  = nullptr;
    const std::int32_t* device_commit = nullptr;
    std::int32_t slot_count           = 0;

    __device__ __forceinline__ GdnReplayFoldKernelRow row_of(std::int32_t batch) const {
        if (device_commit == nullptr) { return rows.row[batch]; }
        const std::int32_t slot = __ldg(device_slots + batch);
        std::int32_t commit     = __ldg(device_commit + batch);
        if (commit < 0 || commit > width || slot < 0 || slot >= slot_count) { commit = 0; }
        return {slot, slot, commit, 0};
    }
    __device__ __forceinline__ RecurrentCoordinates coordinates() const {
        const std::int32_t layer_tile  = static_cast<std::int32_t>(blockIdx.z);
        const std::int32_t state_tile  = layer_tile % kGdpStateTiles;
        const int lane                 = threadIdx.x;
        const int warp                 = threadIdx.y;
        const std::uint32_t value_head = blockIdx.x;
        return {lane,
                warp,
                static_cast<std::int32_t>(blockIdx.y),
                layer_tile / kGdpStateTiles,
                state_tile,
                value_head,
                value_head,
                static_cast<std::uint32_t>(state_tile * kBlockDv + warp * kDvPerWarp),
                static_cast<std::uint32_t>(lane * kQkPerLane)};
    }
    __device__ __forceinline__ std::int32_t active_columns(const RecurrentCoordinates& coord) const {
        return row_of(coord.batch).commit_columns;
    }
    __device__ __forceinline__ std::int64_t record_row(const RecurrentCoordinates& coord, std::int32_t token) const {
        const std::int64_t outer = static_cast<std::int64_t>(coord.layer) * record_capacity + coord.batch;
        return (outer * width + token) * kGdpHeads + coord.value_head;
    }
    __device__ __forceinline__ float* state_base(const RecurrentCoordinates& coord, std::int32_t slot) const {
        return recurrent_layer0 + coord.layer * recurrent_layer_stride + slot * (kGdpHeads * kGdpHeadState) +
               coord.value_head * kGdpHeadState;
    }
    __device__ __forceinline__ const __nv_bfloat16* key_ptr(const RecurrentCoordinates& coord, std::int32_t token,
                                                            int step) const {
        return key_record + (record_row(coord, token) * kGdpSteps + step) * kGdpKeyDim;
    }
    __device__ __forceinline__ const __nv_bfloat16* value_ptr(const RecurrentCoordinates& coord, std::int32_t token,
                                                              int step) const {
        return value_record + (record_row(coord, token) * kGdpSteps + step) * kGdpValueDim;
    }
    __device__ __forceinline__ void gates(const RecurrentCoordinates& coord, std::int32_t token, float& g,
                                          float (&beta)[kGdpSteps]) const {
        const float* p = gate_record + record_row(coord, token) * (1 + kGdpSteps);
        g              = p[0];
#pragma unroll
        for (int j = 0; j < kGdpSteps; ++j) { beta[j] = p[1 + j]; }
    }

    // tail_3(history || conv_record[0:commit]) for every channel of the layer: the layer's kGdpHeads * kGdpStateTiles
    // CTAs of a row cover kGdpConvChannels in strides of their thread count.
    __device__ __forceinline__ void publish_final_conv_history(const RecurrentCoordinates& coord,
                                                               std::int32_t commit) const {
        constexpr std::int32_t kStride = kGdpHeads * kGdpStateTiles * kWarpSize * kNumWarps;
        const GdnReplayFoldKernelRow row = row_of(coord.batch);
        const std::int64_t layer         = coord.layer;
        const __nv_bfloat16* source =
            conv_layer0 + layer * conv_layer_stride + row.source_state_slot * (3LL * kGdpConvChannels);
        __nv_bfloat16* destination =
            conv_layer0 + layer * conv_layer_stride + row.destination_state_slot * (3LL * kGdpConvChannels);
        const __nv_bfloat16* record =
            conv_record + (layer * record_capacity + coord.batch) * static_cast<std::int64_t>(width) * kGdpConvChannels;
        const std::int32_t cta   = static_cast<std::int32_t>(coord.value_head) * kGdpStateTiles + coord.state_tile;
        const std::int32_t first = cta * (kWarpSize * kNumWarps) + coord.warp * kWarpSize + coord.lane;
        for (std::int32_t channel = first; channel < kGdpConvChannels; channel += kStride) {
            __nv_bfloat16 h0, h1, h2;
            if (commit == 1) {
                h0 = source[kGdpConvChannels + channel];
                h1 = source[2 * kGdpConvChannels + channel];
                h2 = record[channel];
            } else if (commit == 2) {
                h0 = source[2 * kGdpConvChannels + channel];
                h1 = record[channel];
                h2 = record[kGdpConvChannels + channel];
            } else {
                h0 = record[static_cast<std::int64_t>(commit - 3) * kGdpConvChannels + channel];
                h1 = record[static_cast<std::int64_t>(commit - 2) * kGdpConvChannels + channel];
                h2 = record[static_cast<std::int64_t>(commit - 1) * kGdpConvChannels + channel];
            }
            destination[channel]                        = h0;
            destination[kGdpConvChannels + channel]     = h1;
            destination[2 * kGdpConvChannels + channel] = h2;
        }
    }
};

struct GdpFoldEffects {
    static constexpr bool kReadsOut = false;

    template <class Access>
    __device__ __forceinline__ static void observe_token(const Access&, const RecurrentCoordinates&, std::int32_t,
                                                         const GdpTokenInputs&) {}
};

} // namespace infernix::ops::detail::gated_delta_net
