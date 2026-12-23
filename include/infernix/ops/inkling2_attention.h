#pragma once

// Inkling 2's attention on the decode and verify route (docs/maintainer/inkling2_mini-design.md §9): 24 query heads
// over 8 KV heads of 128, a learned relative bias over 1024 distances, a per-head sink, an output gate, sliding
// (window 1024) or full visits. Two launches:
//
//   prologue  per (column, KV head): the K and V short convs over their input rings (static taps; on full visits plus
//             the column's per-head dynamic taps, (sum + x) / 3), then k = bf16(clip(bf16(conv k), 22.627)) and
//             v = bf16(rms(bf16(conv v))) appended to the visit's KV at the column's position (K as BF16, V as
//             FP16_RNE: the cache's represented values); q = bf16(clip(bf16(q_raw) * s_q, 22.627)) and
//             r = bf16(clip(r_raw * s_r, 8)), each times tau(position) and rounded again on full visits
//   attention per (lane, KV head, split): every query row (a column's 3 heads) against the represented keys of fixed
//             absolute 64-key units, the last CTA of a (lane, KV head) combining each row's splits in split order
//             with the sink, then a = bf16(bf16(acc / l) * sigmoid(gate))
//
// Pinned arithmetic (the reproducible route's bits; .local NUMERICS "Decode attention"): for a row and a key j of a
// unit, dot = q.k_j by m16n8k16 BF16 MMAs from +0.0 over the head dimension's 16-dim steps in order (FP32, the tensor
// cores' accumulation; an output reads only its own row and key); s_j = dot * fl32(1/sqrt 128) + bias_j,
// bias_j = bf16(the fma fold of r[i] P[i][d] over i in order) for distance d = p - j < 1024 (else 0);
// t_j = s_j * fl32(log2 e); per unit m_u = max over visible keys, p_j = ex2.approx(t_j - m_u), l_u = the warp tree
// (bfly32) of p_lane + p_{lane+32}; p_j as two FP16 terms h_j = fp16(p_j), g_j = fp16(p_j - h_j), and acc_u[d] = the
// sum over the unit's 16-key steps in order, from +0.0, rounded to nearest in FP32, of each step's partial: m16n8k16
// FP16 MMAs from +0.0, the g terms' and then the h terms' (FP32, the tensor cores' accumulation within the step).
// (2026-11-29: these replaced FP32 fma folds of the dot and of p v, other bits within the same FP64 criterion; one FP16
// term alone missed it, and chaining every step through the tensor cores' accumulator left 295 of the op test's
// outputs off the FP64 path rounded at the pinned boundaries against these 290.)
// A split folds its units in order (m = max, c = ex2(m_old - m), c_u = ex2(m_u - m), l = l_u c_u + l c,
// acc = acc_u c_u + acc c by fma); the combine takes m over the row's splits, l and acc as fma folds of the splits'
// l and acc times ex2(m_s - m) in split order, then l += ex2(sink * log2 e - m), a = bf16(acc / l).
//
// Units are the absolute KV pages [64u, 64u + 64). A sliding row's splits are its window's units (at most 17), a full
// row's are kFullRuns runs of ceil(units / kFullRuns) units of its own key count, so a row's arithmetic depends only
// on its position and lane: a column gives the same bits alone or in any call. Keys below the lane's first position are
// masked; a lane may have at most kMaxAttentionLaneColumns columns a call (and the conv rings' kMaxLaneColumns).

#include "infernix/ops/inkling2_visit.h"

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

namespace infernix::ops::inkling2 {

inline constexpr std::int32_t kHeads                  = 24;
inline constexpr std::int32_t kKvHeads                = 8;
inline constexpr std::int32_t kGroupHeads             = kHeads / kKvHeads;
inline constexpr std::int32_t kRelativeExtent         = 1024;
inline constexpr std::int32_t kWindow                 = 1024;
// The attention's scalars as Inkling 2 Mini's config states them, which the kernels are built for (Parameters refuses
// a config with others): the q / k and relative L2 clips' thresholds, and the full layers' log scaling
// 1 + alpha ln(max(1, (pos + 1) / floor)).
inline constexpr float kQkClipThreshold       = static_cast<float>(22.627416997969522);
inline constexpr float kRelativeClipThreshold = 8.0F;
inline constexpr float kLogScalingAlpha       = 0.1F;
inline constexpr float kLogScalingFloor       = 8192.0F;
inline constexpr std::int32_t kKeyUnit                = 64;  // a unit of keys: one KV page
inline constexpr std::int32_t kWindowRingPages        = 17;  // a sliding visit's ring: 17 pages, 1088 positions
inline constexpr std::int32_t kSlidingSplits          = 18;  // the units a group's columns can touch
inline constexpr std::int32_t kFullRuns               = 21;  // with the eight KV heads 168 blocks a lane: one wave of 170 SMs
inline constexpr std::int32_t kFullSplits             = 32;  // the statistics' records a row
// The prompt route's full rows fold their keys in fixed absolute segments of this many units (8,192 keys), merged in
// order (attention_prompt.cu): a row's bits depend on its position alone, and a narrow call's segments run side by side.
inline constexpr std::int32_t kPromptSegmentUnits     = 128;
inline constexpr std::int32_t kMaxAttentionLaneColumns = 16; // a group's columns
inline constexpr std::int32_t kMaxAttentionColumns     = w4a4_moe::kMaxColumns;
inline constexpr std::int32_t kMaxAttentionLanes       = 8;
// A call's groups: each lane's columns in runs of at most kMaxAttentionLaneColumns.
inline constexpr std::int32_t kMaxAttentionGroups =
    kMaxAttentionLanes + kMaxAttentionColumns / kMaxAttentionLaneColumns;
// The pages of a staging ring that holds a lane's call of up to `columns` positions and the window before it: the
// first query's 1023 earlier keys and the call's own, whole pages.
[[nodiscard]] constexpr std::int32_t staging_ring_pages(std::int32_t columns) noexcept {
    return (kWindow - 1 + columns + 2 * (kKeyUnit - 1)) / kKeyUnit + 1;
}

// One visit's keys and values: K as BF16 words, V as FP16 words, 64 positions a page of [64][128] per KV head.
//   sliding (table null): each lane's ring [kKvHeads][ring_pages][64][128] at k (v) + lane * lane_stride (elements),
//            position p in page (p / 64) % ring_pages (the state's ring has kWindowRingPages; a call writing more
//            than kKeyUnit positions a lane runs over a staging ring of staging_ring_pages(its width), window_copy filling it
//            from the state's ring before and returning its last positions after);
//   full: a page-major page pool [pool_pages][kKvHeads][64][128] (a page contiguous in each plane) and each lane's
//            block table row table[lane * table_stride + p / 64].
//
// A full visit's pool may hold a quantized form instead (`codec`, the K and V planes each in one of the forms below);
// a sliding visit's ring may hold bf16p or int8 (`codec`; design §7.6). A row is one position's 128 values of one
// KV head, row r the one at element offset 128 r of the BF16 layout; its codes at byte offset r * code bytes of k (v)
// and its side record at byte offset r * side bytes of k_side (v_side). A quantized ring's lane_stride is in those
// elements too, so its codes and side records are dense per plane: [lanes][...][the ring's rows][bytes], each plane's
// k (v, k_side, v_side) the start of lane 0's rows. x is the value the BF16 storage holds (the BF16 key, the FP16 value);
// every division is IEEE (a host encoder forms the same bytes).
//
//   form   code  side  encoding
//   int8   128   4     two 64-value groups (ops/kv_cache/int8_g64_codec.cuh's at 128): FP16 scale fp16_rn(max|x| / 127),
//                      code = clamp(rn(x * rn(1 / scale)), -127, 127); a zero scale codes zeros
//   fp8    128   2     the row (ops/kv_cache/fp8_e4m3_row_codec.cuh's at 128): FP16 scale
//                      fp16_rn(clamp(max|x| / 448, 2^-24, 65504)), code = E4M3_rn_satfinite(x * rn(1 / scale)); a zero
//                      row scale 0 and zero codes
//   nvfp4  64    8     16-value groups (ops/kv_cache/nvfp4_group16_codec.cuh's): an E4M3 scale byte a group, E2M1 codes
//                      (value 2i the low nibble of byte i of the group's 8), the scale of the five targets with the least
//                      squared error
//   bf16p  192   16    lossless (ops/kv_cache/bf16p_codec.cuh's form at 128: sign and fraction bytes [0, 128), exponent
//                      nibbles [128, 192); a 16-byte record: the base, min(escapes, 14) | 0x80 when some exponent is 0,
//                      the escapes' exponents in column order) of the BF16 values: K's own, V's BF16 source (its FP16
//                      storage the rounding of it); 14 escapes, not the D256 form's 6 (Inkling's position-0 key rows
//                      reach 7); a row with more has no packed form (the record keeps the first 14): its position
//                      lowers its lane's `unpackable` word
//
//   vq2    32    2     the rotated row y = 2^-3 H128 x (H128 the Sylvester Hadamard matrix, value d = 4 l + j applied as H4
//                      over j then H32 over l, ops/kv_cache/hadamard_d256.cuh's butterflies, FP32), 16 words of 8
//                      coordinates, each a 16-bit code of ops/kv_cache/vq2_codec.cuh's 512 patterns (its encoding
//                      at 128: sigma = sqrt(sum(y^2) / 128), the first nearest pattern, the parity sign), one FP16
//                      scale S = fp16_rn(sum(y^2) / sum(y c)) a row
//   q4     64    2     the rotated row's coordinates as q4_lloyd_codec.cuh's 4-bit Lloyd-Max levels (sigma at 128),
//                      coordinate 2i the low nibble of byte i, the same scale
// A lane's sums (sum(y^2), sum(y c)) fold its 4 values by fma, then the warp's xor tree. A rotated pool's attention runs
// in the rotated domain: its represented values are the rotated ones (below: c S), each query row is q' = bf16_rn(2^-4
// H128 q) in the same butterfly order (q' . y = q . k: H128 H128 = 128 I), and the output o = 2^-4 H128 o' (FP32, the
// route's own butterfly order) of the rotated output o', before the division by the softmax sum. Neither form carries
// the D256 forms' exact recent-key window. Inkling's 40 sliding visits keep the last 1,024 positions in their own
// window format (--kv-window-dtype): BF16 under --kv-dtype bf16, and by default int8 (or bf16p) under the quantized
// formats since c0e69d556, so no exact recent window then.
//
// The represented values every route reads: K = bf16_rn(code value * scale), V = fp16_rn(code value * scale) (each
// product exact in FP32; nvfp4's exact in BF16 and FP16 too); bf16p: the BF16 storage's words.
enum class KvCodec : std::uint8_t {
    Bf16,          // BF16 K, FP16 V words
    Int8G64,       // int8 K and V
    Fp8Row,        // fp8 K and V
    Nvfp4G16,      // nvfp4 K and V
    Fp8KeyNvfp4V,  // fp8 K, nvfp4 V
    Bf16Packed,    // bf16p K and V
    Q4KeyVq2V,     // q4 K, vq2 V
};

struct KvView {
    std::uint16_t* k             = nullptr;
    std::uint16_t* v             = nullptr;
    std::int64_t lane_stride     = 0;
    std::int32_t ring_pages      = kWindowRingPages;
    const std::int32_t* table    = nullptr;
    std::int32_t table_stride    = 0;
    std::int64_t pool_pages      = 0;
    KvCodec codec                = KvCodec::Bf16; // the pool's or the window ring's storage
    std::uint8_t* k_side         = nullptr;       // a quantized pool's side records [pool_pages][heads][64][side bytes]
    std::uint8_t* v_side         = nullptr;
    // bf16p: [lanes] device words, each lowered (atomicMin) to the position of a row its lane appends with no packed
    // form; the caller sets them to 0xFFFFFFFF (none) and reads them.
    std::uint32_t* unpackable    = nullptr;
    // A BF16 view standing in for a quantized window ring (a prompt call's staging ring, design §7.6): each new row is
    // stored as the represented words of `encode` (a window codec; Bf16: none), the words a ring of that codec decodes
    // to, and its codes and side records at encode_codes / encode_side ([K, V]; laid out as that codec's ring of this
    // view's rows and lane_stride), encoded once from the row's own values.
    KvCodec encode                  = KvCodec::Bf16;
    std::uint8_t* encode_codes[2]   = {nullptr, nullptr};
    std::uint8_t* encode_side[2]    = {nullptr, nullptr};
};

// A quantized row's code and side bytes in each plane (0, 0: BF16 words).
struct KvRowBytes {
    std::int32_t key_code = 0, key_side = 0, value_code = 0, value_side = 0;
};
[[nodiscard]] constexpr KvRowBytes kv_row_bytes(KvCodec codec) noexcept {
    switch (codec) {
    case KvCodec::Bf16: return {};
    case KvCodec::Int8G64: return {128, 4, 128, 4};
    case KvCodec::Fp8Row: return {128, 2, 128, 2};
    case KvCodec::Nvfp4G16: return {64, 8, 64, 8};
    case KvCodec::Fp8KeyNvfp4V: return {128, 2, 64, 8};
    case KvCodec::Bf16Packed: return {192, 16, 192, 16};
    case KvCodec::Q4KeyVq2V: return {64, 2, 32, 2};
    }
    return {};
}

// The codecs a sliding visit's window ring may hold.
[[nodiscard]] constexpr bool window_codec_supported(KvCodec c) noexcept {
    return c == KvCodec::Bf16 || c == KvCodec::Bf16Packed || c == KvCodec::Int8G64;
}

// Copies positions [from, to) of a lane's sliding K and V from one ring view to another (by position: the views'
// page counts may differ), byte for byte: BF16 / FP16 words, or a quantized ring's codes and side records (both views
// of one codec); or a quantized ring into a BF16 view as its represented words (dst.codec Bf16).
struct WindowCopyArgs {
    KvView src, dst;
    std::int32_t src_lane = 0, dst_lane = 0;
    std::int32_t from = 0, to = 0;
};
void window_copy(const WindowCopyArgs& args, cudaStream_t stream);

// K2's outputs for the call's columns (BF16 [T][width]).
struct AttentionInputs {
    const std::uint16_t* q          = nullptr; // [T][24 * 128]
    const std::uint16_t* r          = nullptr; // [T][24 * 16]
    const std::uint16_t* k          = nullptr; // [T][8 * 128]
    const std::uint16_t* v          = nullptr; // [T][8 * 128]
    const std::uint16_t* sink       = nullptr; // [T][24]
    const std::uint16_t* gate       = nullptr; // [T][24 * 128]
    const std::uint16_t* key_taps   = nullptr; // full: [T][8 * 4], head-major, lag-minor
    const std::uint16_t* value_taps = nullptr; // full
};

// A layer's attention parameters (BF16).
struct AttentionLayer {
    bool full                           = false;
    const std::uint16_t* query_scale    = nullptr; // [24][128]
    const std::uint16_t* relative_scale = nullptr; // [24][16]
    const std::uint16_t* relative_table = nullptr; // [16][1024]
    const std::uint16_t* key_conv       = nullptr; // [4][1024], lag-major (row 0 the current position)
    const std::uint16_t* value_conv     = nullptr;
};

// Call scratch for calls of up to `capacity` columns: the final q and r, the splits' statistics of one launch of
// attention rows (a call's groups run in launches spanning at most kMaxAttentionColumns columns each) and the
// per-(group, KV head) counters (each last CTA resets its own). attention_prompt keeps its full rows' segment merges
// there too: a narrow call's partials in the statistics and a counter per (tile, KV head), a wide call's running totals
// in slots of the statistics taken from a bitmask in the counters (each CTA clears its bit). Zero the memory once
// before the first call.
struct AttentionWorkspace {
    std::int32_t capacity    = 0;
    std::uint16_t* q         = nullptr; // [capacity][24][128]
    std::uint16_t* r         = nullptr; // [capacity][24][16]
    float* stats             = nullptr; // [kMaxAttentionColumns][24][kFullSplits][132]: m, l, -, -, acc[128]
    std::uint32_t* counters  = nullptr; // [kMaxAttentionGroups][kKvHeads]
};
[[nodiscard]] std::size_t attention_workspace_bytes(std::int32_t capacity = kMaxAttentionColumns);
[[nodiscard]] AttentionWorkspace carve_attention_workspace(void* base, std::int32_t capacity = kMaxAttentionColumns);

// A group is a run of one lane's columns: its rows' arithmetic is the same in any group (it depends only on each row's
// position and lane), so a lane's columns may split into groups anywhere.
struct AttentionArgs {
    std::int32_t columns = 0;               // at most the workspace's capacity
    std::int32_t groups  = 0;               // the call's groups; 0: all padding
    std::int32_t max_group_columns = 0;     // the most columns any group has (sizes the CTA)
    ColumnMap map;
    const std::int32_t* groups_columns = nullptr; // [groups][3]: the group's first column, column count and lane
    // The same groups in host memory, which the call's launches of rows split by: needed when the groups span more
    // than kMaxAttentionColumns columns or number more than kMaxAttentionGroups.
    const std::int32_t* host_groups = nullptr;
    std::int32_t stats_base = 0;            // set by attention() for each launch: its first column
    AttentionInputs in;
    AttentionLayer layer;
    Ring key_ring, value_ring;              // the K and V conv input rings (width 1024)
    KvView kv;
    AttentionWorkspace ws;
    std::uint16_t* out = nullptr;           // a [T][24 * 128] (padding columns: zero)
    // attention() under --a8-activations: out's A8 rows too (W_o's 8-bit inputs, ops/ggml/ggml_a8.h's codec of the BF16
    // out: a column's 3,072 codes then 96 FP32 scales, out8_stride words apart; padding columns all zero), so W_o's call
    // encodes nothing. attention_prompt ignores them.
    std::int32_t* out8      = nullptr;
    std::int32_t out8_stride = 0;
    // attention(): the prologue inside the attention launch (a call without padding columns whose every lane is one
    // group: a lane's second group would read keys its first group's CTAs store): each CTA computes its
    // rows' q and r, and the CTA(s) reading a unit the call's new keys and values in it (stored as the prologue
    // stores them), the same bits (the first split's CTAs also write ws.q and ws.r). attention_prompt ignores it.
    bool fused = false;
    // attention(): the kernel triggers its programmatic dependents at entry, so the next kernel's CTAs launch beside it
    // (its grid, the splits x KV heads x groups, exceeds half the SMs, where pdl::enter would leave the trigger to its
    // exit). For a dependent that loads its weights before its own wait (the decode route's W_o in Q8 storage).
    // attention_prompt ignores it.
    bool trigger_at_entry = false;
    // attention_prompt: P x V accumulated in FP16 over each 64-key unit (BF16 and int8 G64 pools and windows), and int8 scores over an
    // int8 G64 pool's key codes (attention_prompt.cu; other pools take the BF16 scores). attention() ignores them.
    bool pv16        = false;
    bool int8_scores = false;
};
void attention(const AttentionArgs& args, cudaStream_t stream);

// The prompt route (a prefill or scoring call: each lane's consecutive columns, any width, no padding; its groups on the
// host; several lanes' columns, a prefill group's, are tiled lane by lane, at most 160 tiles of 64): the same prologue,
// then a row's scores, softmax and P x V on tensor cores over its fixed absolute 64-key units in
// ascending order (attention_prompt.cu): S = q k^T by BF16 MMA (FP32, from zero over the head dimension), the decode
// route's bias, s and t; per unit m_u over visible keys (a unit with none leaves the row unchanged), m = max, c =
// ex2(m_old - m), p = ex2(t - m) rounded to FP16 for P x V by FP16 MMA (FP32), l = l c + the row sum of p (the four
// lanes' partial sums in xor order), acc = acc c + P V; then l += ex2(sink log2 e - m) and a = bf16(bf16(acc / l) *
// sigmoid(gate)). Other bits than attention()'s; a column's bits depend only on its position and lane. With pv16 each
// unit's P x V accumulates in FP16 before it joins acc; with int8_scores the score sums of a 64-dim group are exact int32 dots of the
// row's q codes (ggml_a8.h's codec over the group's 64 values) and the key's stored codes, t = fma(u_1, w_1, fl32(u_0 w_0)), u_g =
// fl32(I_g sk_g) and w_g = fl32(fl32(d_g / sqrt 128) log2 e), then the bias by one fma. A full row's keys fold in
// fixed absolute segments of kPromptSegmentUnits units, merged in order (attention_prompt.cu). `last_position`, the
// call's largest position, lets a narrow call run its segments side by side; -1 (unknown): every CTA walks its units
// (the same bits).
void attention_prompt(const AttentionArgs& args, cudaStream_t stream, std::int32_t last_position = -1);

} // namespace infernix::ops::inkling2
