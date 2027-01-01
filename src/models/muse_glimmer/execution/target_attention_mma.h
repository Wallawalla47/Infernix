#pragma once

// Muse Glimmer 1.5's target attention on tensor cores, at every width: 32 query heads of 128 over 2
// KV heads (group 16), causal, over a sliding window of 2,048 positions (the local layers) or every
// position (the global ones).
//
// A query of head h at position p reads the keys j of KV head floor(h / 16) with max(0, p + 1 -
// window) <= j <= p:
//   s_j = q.k_j / sqrt(128),   out = bf16(sum_j exp(s_j - m) v_j / sum_j exp(s_j - m)),   m = max_j
//   s_j
// with q and k BF16 and v FP16 (FP16_RNE of the BF16 projection, the cache's represented value).
// With `gate`, the model's output gate follows: out = bf16(out * bf16(1 / (1 + exp(-g)))).
//
// A history may hold its rows as a codec's codes and side records instead
// (ops/inkling2/kv_codec.cuh). INT8-G64's, codes c and an FP16 scale s a 64 values of a head,
// represent c s exactly. Another codec's values are rounded, to BF16 for a key and to FP16 for a
// value; those of k4v2 are of rotated rows, 2^-3 H128 k and 2^-3 H128 v: q is then bf16(2^-4 H128
// q), which gives the same scores, and the output 2^-4 H128 of the reduction, in FP32.
//
// Arithmetic. Keys are read in absolute 64-key units; a row folds its units in position order
// inside absolute segments of `segment_units` units, and its segments in position order. A
// segment's scores come from BF16 MMAs, its probabilities are FP16 against the segment's running
// maximum, and the products with V accumulate in FP32. Over INT8-G64 both products run on INT8 MMAs
// over the codes themselves, exact in INT32: with the query in two signed bytes, of 64 values
// against their largest / 32,639, and with a 64-key unit's probabilities times the value scales in
// two bytes, against the unit's largest scale / 65,535; each unit's sums join the row's in FP32.
// The segment length is 2 units for a window and, for a global row, a power of two that depends on
// the row's position alone (at most kMaxSegments segments), so a row's bits depend only on its
// position, its query and its keys: the same for one column, a verification round, any prompt
// chunk, and one or several CTAs a row.

#include "infernix/ops/inkling2_attention.h"
#include "infernix/ops/q8_g128.h"
#include "ops/linear/nvfp4/nvfp4_column_terms.h"

#include <cuda_runtime_api.h>

#include <cstddef>
#include <cstdint>

namespace infernix::models::muse_glimmer {

// Prepare the bound device before capture. The result belongs to that device's
// trunk and is discarded when the model is closed. A failed setup publishes nothing.
[[nodiscard]] int prepare_target_attention();

struct TargetAttentionCall {
    const std::uint16_t* q;       // BF16 [128, 32, rows]
    std::uint16_t* out;           // BF16 [128, 32, rows]
    const std::uint16_t* gate;    // BF16 [128, 32] a row, rows gate_stride elements apart; null without a gate
    std::uint32_t gate_stride;
    // Committed keys and values by slot, BF16 / FP16 [128, 2, slots]: slot p of position p, or p mod 2048 under `ring`.
    const std::uint16_t* history_k;
    const std::uint16_t* history_v;
    // The own rows [128, 2, rows] of a call of one lane, or null when history_k/v already hold them in their slots (a ring holds one
    // such row: the slot it overwrote has just left the window).
    const std::uint16_t* trial_k;
    const std::uint16_t* trial_v;
    const int* position;          // device I32 [batch] the kernel reads: the position of each lane's first row
    std::uint32_t first;          // the largest of them now, or, when `replayed`, ever (the launch is sized by it)
    std::uint32_t rows;           // a lane's
    bool window;                  // the 2,048-position sliding window
    bool ring;                    // history slots are positions mod ring_slots
    bool replayed = false;        // captured into a graph: the launch serves every position up to `first`
    // Rows batch * rows, lane by lane: rows [r * rows, (r + 1) * rows) are consecutive positions of lane lanes[r] (device
    // I32 [batch]; null: lane 0). history_k/v hold every lane: a ring's ring_slots rows from row lane * lane_rows, or, with
    // `tables` (device I32 [pages_per_lane, lanes]), pages of 64 rows, unit u of a lane in page
    // tables[lane * pages_per_lane + u].
    std::uint32_t batch          = 1;
    const int* lanes             = nullptr;
    const int* tables            = nullptr;
    std::uint32_t pages_per_lane = 0;
    std::uint32_t ring_slots     = 2048; // whole 64-key units, at least the window
    std::uint32_t lane_rows      = 2048;
    bool whole                   = false; // no row's segments across CTAs: no scratch
    bool aligned                 = false; // every lane's first position is a multiple of four: no row starts within a block
    // Another codec than Bf16: history_k and history_v are a head's codes [2, slots] (kv_row_bytes), these its side records [2, slots].
    // No trial rows. The records of a whole 64-key unit are read at once, those of positions behind the last row too (and not used):
    // `slots` is a multiple of 64.
    ops::inkling2::KvCodec codec    = ops::inkling2::KvCodec::Bf16;
    const std::uint16_t* history_ks = nullptr;
    const std::uint16_t* history_vs = nullptr;
    // Over an INT8-G64 history, one byte where the arithmetic above has two (prompt calls): of the
    // query, against its largest / 127; and of a unit's probabilities, against the row's largest /
    // 255. A row's bits still depend only on its position, its query and its keys. All of these sum
    // in absolute units: no score may pass 2^+-100, which the model's normalized queries and keys
    // keep far from (63 binades).
    bool int8_scores = false;
    bool pv8         = false;
    // A node call: `batch` blocks of rows = 4 columns, each column a node of its block's lane. `position` then holds each block's
    // frontier F, the position of the lane's first uncommitted token; nodes[c] is column c's own position, F + its depth, and
    // lasts[b] the largest of block b's lane's. The lane's column i keeps its key and value in slot F + i, and column c reads position
    // F + j from slot F + ancestors[c][j], for j up to its depth. Every position of a lane lies before target_segment_end(F). Device
    // I32 [4 batch], I32 [batch] and U8 [4 batch][kTargetNodeDepth]; no trial rows.
    const int* nodes              = nullptr;
    const int* lasts              = nullptr;
    const std::uint8_t* ancestors = nullptr;
    // `out` as 4-bit terms too, two or three (terms.terms), for the projection that reads it: the bits ops::detail::encode_nvfp4_column_terms gives it under
    // the fixed scale `terms_scale`. Only a call whose rows' segments are combined by a launch of their own writes them
    // (target_attention says whether); in the tiled layout the last tile's padding is left as it was, which no stored output reads.
    ops::detail::Nvfp4ColumnTerms terms;
    bool terms_tiled  = false;
    float terms_scale = 0.F; // 0: none
    // Or `out` in fixed point, where an 8-bit projection reads it: the bits ops::q8_g128_encode gives it. Null: none.
    ops::Q8G128Planes fixed;
    ops::Q8G128Input fixed_input = ops::Q8G128Input::Bits16;
};

// A node call's greatest depth and one; also the most columns of a lane.
inline constexpr std::uint32_t kTargetNodeDepth = 128;
// The first position past `position` whose global rows fold longer segments: a node call's positions of one lane share their length.
[[nodiscard]] std::uint32_t target_segment_end(std::uint32_t position) noexcept;

// Slots of a lane's ring: the window and one spare unit, so a call of up to kRingSpareRows rows writes its keys and values
// straight into the ring. It overwrites only slots that left the window, whether or not its rows are later kept.
inline constexpr std::uint32_t kRingSpareRows   = 128;
inline constexpr std::uint32_t kTargetRingSlots = 2048 + kRingSpareRows;

// A call of more than 16 rows needs no scratch, and is faster with some: that of up to 128 rows for a narrow one over a long
// history, of this many for a full prompt call.
inline constexpr std::uint32_t kTargetTailRows = 8;

// Scratch for calls of up to `rows` rows over all lanes, 256-byte aligned.
[[nodiscard]] std::size_t target_attention_scratch_bytes(std::uint32_t rows) noexcept;

// Whether call.terms, or call.fixed, were written.
bool target_attention(int sms, const TargetAttentionCall& call, void* scratch, std::size_t scratch_bytes, cudaStream_t stream);

} // namespace infernix::models::muse_glimmer
