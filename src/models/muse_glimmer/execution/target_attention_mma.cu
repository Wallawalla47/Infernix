// Muse Glimmer 1.5's target attention (target_attention_mma.h).
//
// A CTA serves the 64 query rows of an absolute block of four positions and one KV head: warp w the 16 heads of position
// 4 block + w, the m16 rows of its MMAs. All four warps read the same 64-key K and V tiles, staged by all 128 threads
// whether or not their own position is in the call, so a one-column call keeps the load width. A narrow call cuts its
// blocks' segments across CTAs, which publish each segment's partial sums; a second launch folds them in position order
// (combine_kernel). Over a global layer a CTA takes as few segments as its start pays for (split_segments), so that no CTA of a long history
// ends long after the others. A wide call's CTAs run every segment of their block and fold them in registers, with
// the same arithmetic. Two CTAs fit an SM: where a wide call's blocks leave much of their last round empty, as 4 CTAs of the
// 1,024 of 2,048 rows on 170 SMs or the 32 of a 64-row one do, those blocks run cut like a narrow call's (cut_blocks).
//
// A node call's block is four nodes of one lane at any positions. Its CTAs share the segments that end before the frontier's unit
// as a chain's do; from that unit's segment on, every node has a CTA of its own, whose tiles take the keys after the frontier from
// the node's ancestors, each at its position. So a node folds the terms a chain through it would, in the same order.

#include "models/muse_glimmer/execution/target_attention_mma.h"

#include "core/device.h"
#include "core/pdl.cuh"
#include "models/muse_glimmer/geometry.h"
#include "ops/common/bytes.cuh"
#include "ops/common/math.cuh"
#include "ops/common/memory.cuh"
#include "ops/common/mma.cuh"
#include "ops/common/warp.cuh"
#include "ops/inkling2/kv_codec.cuh"
#include "ops/linear/nvfp4/nvfp4_column_encode.cuh"
#include "ops/linear/q8_g128/q8_g128_encode.cuh"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <math_constants.h>

#include <algorithm>
#include <stdexcept>
#include <type_traits>

namespace infernix::models::muse_glimmer {
namespace {

using namespace infernix::ops;
using ops::inkling2::KvCodec;
using ops::inkling2::detail::KvForm;

constexpr int kD            = static_cast<int>(kTargetHeadDim);
constexpr int kHeads        = static_cast<int>(kTargetQueryHeads);
constexpr int kKvHeads      = static_cast<int>(kTargetKvHeads);
constexpr int kGroup        = kHeads / kKvHeads;
constexpr int kWindow       = static_cast<int>(kTargetWindow);
constexpr int kBlockTokens  = 4;
constexpr int kRows         = kBlockTokens * kGroup; // query rows of a CTA
constexpr int kUnit         = 64;                    // keys of a tile
constexpr int kWarps        = kBlockTokens;
constexpr int kThreads      = kWarps * 32;
constexpr int kVecs         = kD / 8;                // 16-byte vectors of a 128-value row
constexpr int kScaleGroup   = 64;                    // values of an INT8-G64 scale
constexpr int kWindowSegmentUnits = 2;
constexpr int kMaxSegments  = 64;
constexpr int kSplitRows    = 16;                    // the widest call whose segments may run across CTAs
constexpr int kMaxBatch     = 64;
constexpr int kMaxSplitCall = 128;                   // the most rows over the batch of a call whose segments do
constexpr int kStatFloats   = 8;                     // maximum, sum, six unused: each part starts on a 32-byte sector
constexpr int kRecordFloats = kStatFloats + kD;
constexpr int kSharedBytes  = (kRows + 2 * kUnit) * kD * 2;
constexpr int kNodeSharedBytes = kSharedBytes + kTargetNodeDepth; // and a node's ancestors
constexpr float kScaleLog2  = 0.08838834764831845F * 1.4426950408889634F; // log2(e) / sqrt(128)
static_assert(kGroup == 16 && kD == 128 && kWindow % kUnit == 0 && kWindow == 2048);

// The units of a row's segments: a power of two, from the count of units the row's position reaches.
__host__ __device__ constexpr int segment_units(bool window, int position) {
    int units = kWindowSegmentUnits;
    if (!window) {
        while ((position / kUnit + units) / units > 64) { units *= 2; }
    }
    return units;
}

struct Segments {
    int units; // a segment's
    int first; // absolute segment index
    int count;
};

// The segments read by a block's positions [p_min, p_max]. Both lie in one unit, so they share the segment length.
__host__ __device__ constexpr Segments block_segments(bool window, int p_min, int p_max) {
    const int units = segment_units(window, p_max);
    const int low   = window ? (p_min + 1 > kWindow ? p_min + 1 - kWindow : 0) : 0;
    const int first = low / kUnit / units;
    return {units, first, p_max / kUnit / units - first + 1};
}

struct Args {
    const __nv_bfloat16* q;
    __nv_bfloat16* out;
    const __nv_bfloat16* history_k; // or a codec's codes, with its side records as the scales
    const __half* history_v;
    const __half* history_ks;
    const __half* history_vs;
    const __nv_bfloat16* trial_k;
    const __half* trial_v;
    const __nv_bfloat16* gate;
    int gate_stride;
    const int* position; // [batch]
    const int* lanes;    // [batch], or null
    const int* tables;   // [lane][pages_per_lane], or null
    float* partials;     // [batch * rows][kHeads][kMaxSegments][kRecordFloats]
    int pages_per_lane;
    int ring_slots;
    int lane_rows;
    int blocks;          // a lane's
    int rows;            // a lane's
    int splits;
    int record_row;      // the call's row of the first record of `partials`
    bool window;
    bool ring;
    // A node call's: [4 batch] each column's position, [batch] the lane's last one, [4 batch][kTargetNodeDepth] its ancestors' columns.
    const int* nodes              = nullptr;
    const int* lasts              = nullptr;
    const std::uint8_t* ancestors = nullptr;
    int slots = 0; // the card's places for CTAs, where a split's segments follow from their number (split_segments); 0: an even share of them
};

// The segments [low, high) of a call's CTA `split`, of `count` that its rows share. CTAs of several segments end one long segment apart, and lanes of
// different lengths further: over a global layer each takes one, and the card gives a place that comes free the next. Only segments shorter
// than a CTA's start pays for (kStartUnits) go several to a CTA, as many as leave one round of CTAs. The launch counts the last block's
// segments: a block before a change of their length, or of a lane further back, may have more, and shares them among the same CTAs.
constexpr int kStartUnits = 8;
__device__ __forceinline__ int2 split_segments(const Args& a, int split, int count, int units, int blocks) {
    if (a.slots == 0) { return make_int2(split * count / a.splits, (split + 1) * count / a.splits); }
    const int each = max((count + a.splits - 1) / a.splits, min((count * blocks * kKvHeads + a.slots - 1) / a.slots, kStartUnits / units));
    return make_int2(min(split * each, count), min((split + 1) * each, count));
}

// Row-major [.][128] shared tiles with the banks swizzled by row, for conflict-free ldmatrix.
__device__ __forceinline__ int swizzle(int row, int col) { return (((col >> 3) ^ (row & 7)) << 3) | (col & 7); }
__device__ __forceinline__ unsigned swizzle_address(unsigned base, unsigned column, unsigned matrix, unsigned row) {
    return base + ((column | matrix) ^ row);
}

__device__ __forceinline__ __half half_of(unsigned word, int which) {
    const auto bits = static_cast<unsigned short>(which == 0 ? word & 0xFFFFU : word >> 16);
    return load_vec<__half>(&bits);
}

// The first history row of a lane's 64-key unit.
__device__ __forceinline__ std::int64_t unit_row(const Args& a, int lane, int unit) {
    if (a.tables != nullptr) { return static_cast<std::int64_t>(a.tables[lane * a.pages_per_lane + unit]) * kUnit; }
    return a.ring ? static_cast<std::int64_t>(lane) * a.lane_rows + unit * kUnit % a.ring_slots
                  : static_cast<std::int64_t>(unit) * kUnit;
}

// The history rows of the keys k0 + key of a unit: consecutive ones from `first`; in a node call only those before the frontier
// are, and position frontier + i is the row of the node's ancestor i.
constexpr int kOwnUnits = (kUnit - 1 + static_cast<int>(kTargetNodeDepth) - 1) / kUnit + 1; // the units a lane's columns can lie in
template <bool Nodes>
struct KeyRows {
    std::int64_t first;
    __device__ __forceinline__ std::int64_t operator()(int key) const { return first + key; }
};
template <>
struct KeyRows<true> {
    std::int64_t first;
    int k0, frontier;
    std::int64_t own[kOwnUnits];   // the first rows of the frontier's unit and of those after it
    const std::uint8_t* ancestors; // [kTargetNodeDepth], shared
    __device__ __forceinline__ std::int64_t operator()(int key) const {
        const int past = k0 + key - frontier;
        if (past < 0) { return first + key; }
        const int slot = frontier % kUnit + ancestors[past];
        std::int64_t rows = own[0]; // selected, not indexed: an index would put the array in local memory
#pragma unroll
        for (int u = 1; u < kOwnUnits; ++u) { rows = slot >= u * kUnit ? own[u] : rows; }
        return rows + slot % kUnit;
    }
};

// Keys [k0, k0 + 64) of one KV head: committed rows from the history, key k0 + i in row rows(i), the call's own
// from the trial, zero outside [low, high], which no row of the CTA reads.
template <class Element, class Rows>
__device__ __forceinline__ void stage_unit(Element* tile, const Element* history, const Rows& rows,
                                           const Element* trial, int call_first, int kv, int k0, int low, int high,
                                           int tid) {
#pragma unroll
    for (int chunk = tid; chunk < kUnit * kVecs; chunk += kThreads) {
        const int key = chunk / kVecs, d = (chunk % kVecs) * 8;
        const int position = k0 + key;
        Element* target    = tile + key * kD + swizzle(key, d);
        if (position < low || position > high) {
            store_vec(target, make_int4(0, 0, 0, 0));
            continue;
        }
        const bool own         = trial != nullptr && position >= call_first;
        const std::int64_t row = own ? position - call_first : rows(key);
        const Element* plane   = own ? trial : history;
        cp_async<16, Cache::cg>(target, plane + row * (kKvHeads * kD) + kv * kD + d);
    }
}

// The same from an INT8-G64 history, as the integer MMAs read it: [.][128] code bytes with the 16-byte banks swizzled by row, the scales behind them; zero
// outside [low, high].
__device__ __forceinline__ const __half* code_scales(const void* tile) {
    return reinterpret_cast<const __half*>(static_cast<const std::int8_t*>(tile) + kUnit * kD);
}
template <bool Nodes>
__device__ __forceinline__ void stage_integers(void* tile, const void* history, const __half* scales, const KeyRows<Nodes>& rows, int kv,
                                               int k0, int low, int high, int tid) {
    constexpr int kGroups = kD / kScaleGroup, kBanks = kD / 16;
    auto* codes           = static_cast<std::int8_t*>(tile);
    bool whole            = k0 >= low && k0 + kUnit - 1 <= high;
    if constexpr (Nodes) { whole = whole && k0 + kUnit <= rows.frontier; }
    if (whole) { // a thread's copies are kApart keys apart, which leaves their banks alone: constants from one to the next
        constexpr int kApart = kThreads / kBanks;
        static_assert(kApart % 8 == 0);
        const int key           = tid / kBanks, bank = tid % kBanks;
        std::int8_t* target     = codes + key * kD + (bank ^ (key & 7)) * 16;
        const std::int8_t* from = static_cast<const std::int8_t*>(history) + (rows.first + key) * (kKvHeads * kD) + kv * kD + bank * 16;
#pragma unroll
        for (int i = 0; i < kUnit / kApart; ++i) { cp_async<16, Cache::cg>(target + i * (kApart * kD), from + i * (kApart * kKvHeads * kD)); }
    } else {
#pragma unroll
        for (int chunk = tid; chunk < kUnit * kBanks; chunk += kThreads) {
            const int key = chunk / kBanks, bank = chunk % kBanks;
            std::int8_t* target = codes + key * kD + (bank ^ (key & 7)) * 16;
            if (k0 + key < low || k0 + key > high) {
                store_vec(target, make_int4(0, 0, 0, 0));
            } else {
                cp_async<16, Cache::cg>(target, static_cast<const std::int8_t*>(history) + rows(key) * (kKvHeads * kD) + kv * kD + bank * 16);
            }
        }
    }
    if (tid < kUnit) {
        __half* target = reinterpret_cast<__half*>(codes + kUnit * kD) + tid * kGroups;
        if (!whole && (k0 + tid < low || k0 + tid > high)) {
            *reinterpret_cast<std::uint32_t*>(target) = 0;
        } else {
            cp_async<4, Cache::ca>(target, scales + rows(tid) * (kKvHeads * kGroups) + kv * kGroups);
        }
    }
}

// The same of any other codec, in two steps: a row's codes and side records wait in the tile's own memory, every byte
// of the unit's records with them (both heads'); expand_coded puts their values in its place, with a barrier before its first store.
// Afterwards the tile needs another.
template <KvForm Form, bool Nodes>
__device__ __forceinline__ void stage_coded(void* tile, const void* codes, const void* side, const KeyRows<Nodes>& rows, int kv, int k0, int low,
                                            int high, int tid) {
    constexpr int kCode = ops::inkling2::detail::code_bytes(Form), kSide = ops::inkling2::detail::side_bytes(Form);
    static_assert(kCode % 16 == 0 && kUnit * kKvHeads * kSide % 16 == 0 && kCode + kKvHeads * kSide <= 2 * kD);
    auto* to = static_cast<std::uint8_t*>(tile);
#pragma unroll
    for (int chunk = tid; chunk < kUnit * kCode / 16; chunk += kThreads) {
        const int key = chunk / (kCode / 16), at = chunk % (kCode / 16) * 16;
        if (k0 + key < low || k0 + key > high) { continue; }
        cp_async<16, Cache::cg>(to + key * kCode + at, static_cast<const std::uint8_t*>(codes) + (rows(key) * kKvHeads + kv) * kCode + at);
    }
    if constexpr (Nodes) { // the records of rows that need not follow one another
        static_assert(kKvHeads * kSide % 4 == 0);
#pragma unroll
        for (int chunk = tid; chunk < kUnit * kKvHeads * kSide / 4; chunk += kThreads) {
            const int key = chunk / (kKvHeads * kSide / 4), at = chunk % (kKvHeads * kSide / 4) * 4;
            if (k0 + key < low || k0 + key > high) { continue; }
            cp_async<4, Cache::ca>(to + kUnit * kCode + chunk * 4, static_cast<const std::uint8_t*>(side) + rows(key) * kKvHeads * kSide + at);
        }
    } else {
#pragma unroll
        for (int chunk = tid; chunk < kUnit * kKvHeads * kSide / 16; chunk += kThreads) {
            cp_async<16, Cache::ca>(to + kUnit * kCode + chunk * 16, static_cast<const std::uint8_t*>(side) + rows.first * kKvHeads * kSide + chunk * 16);
        }
    }
}
template <KvForm Form, class Element>
__device__ __forceinline__ void expand_coded(Element* tile, int kv, int k0, int low, int high, int tid) {
    namespace codec        = ops::inkling2::detail;
    constexpr int kShare   = kUnit * kVecs / kThreads; // of 8 values
    constexpr bool kValue  = std::is_same_v<Element, __half>;
    const auto* const raw  = reinterpret_cast<const std::uint8_t*>(tile);
    const auto codes_of    = [&](int key) { return raw + key * codec::code_bytes(Form); };
    const auto side_of     = [&](int key) { return raw + kUnit * codec::code_bytes(Form) + (key * kKvHeads + kv) * codec::side_bytes(Form); };
    uint4 words[kShare];
    static_assert(kShare % 2 == 0);
    const auto place = [&](int i, int& key, int& piece) { // a thread has pairs of pieces: values 16 c and on
        const int chunk = tid + i / 2 * kThreads;
        key             = chunk / (kVecs / 2);
        piece           = chunk % (kVecs / 2) * 2 + (i & 1);
    };
#pragma unroll
    for (int i = 0; i < kShare; i += 2) {
        int key, piece;
        place(i, key, piece);
        words[i] = words[i + 1] = make_uint4(0, 0, 0, 0);
        if (k0 + key < low || k0 + key > high) { continue; }
        if constexpr (Form == KvForm::Bf16p) {
            words[i]     = codec::kv_decode8_bf16p<kValue>(codes_of(key), side_of(key), piece);
            words[i + 1] = codec::kv_decode8_bf16p<kValue>(codes_of(key), side_of(key), piece + 1);
        } else {
            codec::kv_decode16<codec::rotated(Form)>(Form, codes_of(key), side_of(key), piece / 2, kValue, words[i], words[i + 1]);
        }
    }
    __syncthreads();
#pragma unroll
    for (int i = 0; i < kShare; ++i) {
        int key, piece;
        place(i, key, piece);
        store_vec(tile + key * kD + swizzle(key, 8 * piece), make_int4(static_cast<int>(words[i].x), static_cast<int>(words[i].y),
                                                                       static_cast<int>(words[i].z), static_cast<int>(words[i].w)));
    }
}

// 2^-4 H128 of a row's reduction over a rotated history, the lane's values 8 n + 2 lid + b of it as v[n][b]: kv_hadamard128's sums in its
// order, so a row has the same bits here and in combine_kernel.
__device__ __forceinline__ void unrotate(float (&v)[kD / 8][2], int lid) {
#pragma unroll
    for (int n = 0; n < kD / 8; ++n) {
        const float a = v[n][0], b = v[n][1];
        v[n][0] = __fadd_rn(a, b), v[n][1] = __fsub_rn(a, b);
    }
#pragma unroll
    for (int stride = 1; stride <= 2; stride *= 2) {
#pragma unroll
        for (int n = 0; n < kD / 8; ++n) {
#pragma unroll
            for (int b = 0; b < 2; ++b) {
                const float peer = __shfl_xor_sync(0xFFFFFFFFU, v[n][b], stride);
                v[n][b]          = (lid & stride) == 0 ? __fadd_rn(v[n][b], peer) : __fsub_rn(peer, v[n][b]);
            }
        }
    }
#pragma unroll
    for (int span = 1; span < kD / 8; span *= 2) {
#pragma unroll
        for (int n = 0; n < kD / 8; ++n) {
            if ((n & span) != 0) { continue; }
#pragma unroll
            for (int b = 0; b < 2; ++b) {
                const float low = v[n][b], high = v[n + span][b];
                v[n][b] = __fadd_rn(low, high), v[n + span][b] = __fsub_rn(low, high);
            }
        }
    }
#pragma unroll
    for (int n = 0; n < kD / 8; ++n) { v[n][0] *= 0x1p-4F, v[n][1] *= 0x1p-4F; }
}

// A row's running state: the maximum in log2 units, the sum of its probabilities against it.
struct State {
    float maximum;
    float sum;
};

// Folds a later segment (or a row's first) into a row's state and returns the factors of the two sums.
__device__ __forceinline__ float2 fold_state(State& into, const State& next) {
    const float maximum = fmaxf(into.maximum, next.maximum);
    const float2 factor = make_float2(into.sum > 0.F ? exp2_approx_ftz(into.maximum - maximum) : 0.F,
                                      next.sum > 0.F ? exp2_approx_ftz(next.maximum - maximum) : 0.F);
    into.sum     = __fmaf_rn(next.sum, factor.y, into.sum * factor.x);
    into.maximum = maximum;
    return factor;
}
__device__ __forceinline__ float fold_value(float into, float next, float2 factor) {
    return __fmaf_rn(next, factor.y, into * factor.x);
}

__device__ __forceinline__ float* record(const Args& a, int row, int head, int segment) {
    return a.partials + ((static_cast<std::size_t>(row - a.record_row) * kHeads + head) * kMaxSegments + segment) * kRecordFloats;
}

__device__ __forceinline__ float bf16_round(float x) { return __bfloat162float(__float2bfloat16_rn(x)); }

// Two adjacent outputs: the attention's BF16 values, then the gate.
__device__ __forceinline__ std::uint32_t gated_pair(float low, float high, __nv_bfloat16 gate_low, __nv_bfloat16 gate_high) {
    const auto open = [](__nv_bfloat16 g) { return bf16_round(1.F / (1.F + expf(-__bfloat162float(g)))); };
    return pack_bf16x2(bf16_round(low) * open(gate_low), bf16_round(high) * open(gate_high));
}
__device__ __forceinline__ __nv_bfloat16 output_value(const Args& a, int row, int at, float value) {
    const float gate = a.gate == nullptr ? 0.F : __bfloat162float(a.gate[static_cast<std::size_t>(row) * a.gate_stride + at]);
    return __float2bfloat16_rn(a.gate == nullptr ? value : bf16_round(value) * bf16_round(1.F / (1.F + expf(-gate))));
}
__device__ __forceinline__ std::uint32_t output_pair(const Args& a, int row, int at, float low, float high) {
    if (a.gate == nullptr) { return pack_bf16x2(low, high); }
    const auto* gate = a.gate + static_cast<std::size_t>(row) * a.gate_stride + at;
    return gated_pair(low, high, gate[0], gate[1]);
}

// A split call's second launch: every row from its segments' published sums. Grid [kHeads / kCombineHeads][rows from record_row]: a
// warp has one head, a lane four of its values. A value's time is its loads' latency, so kAhead segments' and the gate's are
// issued together, and the call's words (which no kernel of it writes) are read before the wait. The folds are the ones an unsplit
// CTA does in registers, in the same order.
constexpr int kCombineHeads = 4, kAhead = 16;
struct OutputTerms { // TargetAttentionCall::terms, or its `fixed`
    ops::detail::Nvfp4ColumnTerms to;
    float scale;
    bool tiled;
    ops::Q8G128Planes fixed;
    bool eight_bits; // of `fixed`
    [[nodiscard]] bool any() const { return scale != 0.F || fixed.high != nullptr; }
};
template <bool Rotated, bool Nodes, bool Fine>
__global__ void __launch_bounds__(kCombineHeads * 32, 4) combine_kernel(Args a, OutputTerms terms) {
    static_assert(kD == 4 * 32 && kMaxSegments <= 2 * 32);
    __shared__ float2 stats[kCombineHeads][kMaxSegments]; // each segment's maximum and sum; sum 0: it lies before the row's window
    const int warp = static_cast<int>(threadIdx.x) >> 5, lane = static_cast<int>(threadIdx.x) & 31;
    const int row = a.record_row + static_cast<int>(blockIdx.y), head = static_cast<int>(blockIdx.x) * kCombineHeads + warp;
    const int first = a.position[row / a.rows];
    int segments, before = 0; // those wholly before a node's window, which its CTAs, unlike the frontier's, may not reach
    if constexpr (Nodes) {
        const Segments range = block_segments(a.window, first, a.lasts[row / a.rows]);
        segments             = a.nodes[row] / kUnit / range.units - range.first + 1;
        if (a.window) { before = max(0, a.nodes[row] + 1 - kWindow) / kUnit / range.units - range.first; }
    } else {
        const int position = first + row % a.rows, block = position / kBlockTokens;
        const int p_low    = max(block * kBlockTokens, first);
        const int p_high   = min(block * kBlockTokens + kBlockTokens - 1, first + a.rows - 1);
        segments           = block_segments(a.window, p_low, p_high).count;
    }
    pdl::enter();
    const int column = head * kD + 4 * lane;
    __nv_bfloat16 gate[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        gate[i] = a.gate != nullptr ? a.gate[static_cast<std::size_t>(row) * a.gate_stride + column + i] : __float2bfloat16(0.F);
    }

    float4 value[kAhead];
    const auto load = [&](int from) {
#pragma unroll
        for (int i = 0; i < kAhead; ++i) {
            value[i] = from + i < segments
                           ? __ldcv(reinterpret_cast<const float4*>(record(a, row, head, from + i) + kStatFloats) + lane)
                           : make_float4(0.F, 0.F, 0.F, 0.F);
        }
    };
    load(0);
    for (int s = lane; s < segments; s += 32) {
        stats[warp][s] = s < before ? make_float2(0.F, 0.F) : __ldcv(reinterpret_cast<const float2*>(record(a, row, head, s)));
    }
    __syncwarp();
    State state{-CUDART_INF_F, 0.F};
    float4 sum = make_float4(0.F, 0.F, 0.F, 0.F);
    for (int s0 = 0; s0 < segments; s0 += kAhead) {
        if (s0 != 0) { load(s0); }
#pragma unroll
        for (int i = 0; i < kAhead; ++i) {
            if (s0 + i >= segments) { break; }
            const float2 stat = stats[warp][s0 + i];
            if (!(stat.y > 0.F)) { continue; }
            const float2 factor = fold_state(state, State{stat.x, stat.y});
            sum = make_float4(fold_value(sum.x, value[i].x, factor), fold_value(sum.y, value[i].y, factor),
                              fold_value(sum.z, value[i].z, factor), fold_value(sum.w, value[i].w, factor));
        }
    }
    const float inverse = 1.F / state.sum;
    float y[4]          = {sum.x * inverse, sum.y * inverse, sum.z * inverse, sum.w * inverse};
    if constexpr (Rotated) { ops::inkling2::detail::kv_hadamard128(y, lane, 0x1p-4F); }
    auto* target = reinterpret_cast<uint2*>(a.out + (static_cast<std::size_t>(row) * kHeads + head) * kD) + lane;
    const uint2 values = a.gate == nullptr ? make_uint2(pack_bf16x2(y[0], y[1]), pack_bf16x2(y[2], y[3]))
                                           : make_uint2(gated_pair(y[0], y[1], gate[0], gate[1]), gated_pair(y[2], y[3], gate[2], gate[3]));
    *target            = values;
    if (terms.fixed.high != nullptr) { // a head's values are one group, a warp's
        static_assert(kD == ops::detail::kQ8G128Group);
        terms.eight_bits ? ops::detail::q8_g128_encode_group<1>(values, row, head, kHeads * kD, terms.fixed)
                         : ops::detail::q8_g128_encode_group<2>(values, row, head, kHeads * kD, terms.fixed);
        return;
    }
    if (terms.scale == 0.F) { return; }
    ops::detail::store_nvfp4_column_quad<kHeads * kD, Fine ? ops::detail::kNvfp4FineTerms : ops::detail::kNvfp4ColumnTerms>(terms.to, terms.tiled, row, column, values, terms.scale);
    if (column == 0) { terms.to.inverse[row] = ops::detail::inverse_power_of_two(terms.scale); }
}

// C: the history's codec. An INT8-G64 history runs on integer tensor cores, its products with the codes exact in INT32. QueryTerms: the
// query in fixed point against the largest of its 64 values, one int8 term (s = m / 127) or two (m / 32,639, m = 256 high + low).
// ValueTerms: a unit's probabilities times a 64-value group's value scales in fixed point, one uint8 term against the row's largest
// or two (n / 65,535) against the unit's largest scale. 0 and 0: another codec, in BF16 and FP16.
// Split: the grid is [splits][kKvHeads][batch * blocks] and a CTA runs its share of the block's segments, publishing
// each; otherwise [1][kKvHeads][batch * blocks], every segment folded in registers. Nodes: [splits + kBlockTokens][kKvHeads][batch],
// the first `splits` CTAs over the segments the block's nodes share and one a node over the rest.
constexpr int kFineQuery = 127 * 256 + 127, kFineWeight = 65535;
template <bool Split, KvCodec C, int QueryTerms, int ValueTerms, bool Nodes = false>
__global__ void __launch_bounds__(kThreads, 2) attention_kernel(Args a) {
    constexpr bool Int8 = C == KvCodec::Int8G64, kCoded = !Int8 && C != KvCodec::Bf16, kRotated = ops::inkling2::detail::rotated(C);
    constexpr KvForm kKeyForm = ops::inkling2::detail::key_form(C), kValueForm = ops::inkling2::detail::value_form(C);
    static_assert(Int8 ? QueryTerms >= 1 && QueryTerms <= 2 && ValueTerms >= 1 && ValueTerms <= 2 : QueryTerms == 0 && ValueTerms == 0);
    static_assert(!Nodes || Split);
    extern __shared__ __align__(16) unsigned char smem[];
    auto* q_tile = reinterpret_cast<__nv_bfloat16*>(smem);
    auto* k_tile = q_tile + kRows * kD;
    auto* v_tile = reinterpret_cast<__half*>(k_tile + kUnit * kD);

    // Before the wait (pdl::enter below, on every path): the call's words and page tables, and history rows of positions before
    // `first`. No kernel of the call writes any of them.
    const int tid = static_cast<int>(threadIdx.x), warp = tid >> 5, lane = tid & 31;
    const int batch_row = Nodes ? static_cast<int>(blockIdx.z) : static_cast<int>(blockIdx.z) / a.blocks;
    const int first     = a.position[batch_row]; // of a node call: the lane's frontier
    const int slot      = a.lanes != nullptr ? a.lanes[batch_row] : 0;
    const int row_base  = batch_row * a.rows - first; // position p of the lane is row row_base + p of the call
    const int kv = static_cast<int>(blockIdx.y);
    int p_low, p_high, position, query_row; // the last two the warp's: its position and its row of the call
    int only = -1;                          // the one node of a CTA that serves one
    int seg_low = 0, seg_high;
    bool live;
    Segments range;
    if constexpr (Nodes) {
        const int* const at = a.nodes + batch_row * kBlockTokens;
        const int split = static_cast<int>(blockIdx.x), frontier_unit = first / kUnit;
        position         = at[warp];
        query_row        = batch_row * kBlockTokens + warp;
        range            = block_segments(a.window, first, a.lasts[batch_row]);
        const int shared = frontier_unit / range.units - range.first; // the segments that end before the frontier's unit's begins
        if (split < a.splits) {
            p_low    = min(min(at[0], at[1]), min(at[2], at[3]));
            p_high   = frontier_unit * kUnit - 1; // the last key any of those segments can hold
            const int2 own = split_segments(a, split, shared, range.units, static_cast<int>(gridDim.z));
            seg_low  = own.x;
            seg_high = own.y;
            live     = true;
        } else {
            only  = split - a.splits;
            p_low = p_high = at[only];
            seg_low        = shared;
            seg_high       = p_high / kUnit / range.units - range.first + 1;
            live           = warp == only;
        }
    } else {
        // Longest-first: the last positions' blocks read the most keys.
        const int block_at = a.blocks - 1 - static_cast<int>(blockIdx.z) % a.blocks;
        const int block    = first / kBlockTokens + block_at;
        p_low  = max(block * kBlockTokens, first);
        p_high = min(block * kBlockTokens + kBlockTokens - 1, first + a.rows - 1);
        if (p_low > p_high) { // a replayed launch's spare block
            pdl::enter();
            return;
        }
        range    = block_segments(a.window, p_low, p_high);
        seg_high = range.count;
        if constexpr (Split) {
            const int2 own = split_segments(a, static_cast<int>(blockIdx.x), range.count, range.units, static_cast<int>(gridDim.z));
            seg_low        = own.x;
            seg_high       = own.y;
        }
        position  = block * kBlockTokens + warp;
        query_row = row_base + position;
        live      = position >= p_low && position <= p_high;
    }
    const int key_low = a.window ? max(0, p_low + 1 - kWindow) : 0;
    const int row_low = a.window ? max(0, position + 1 - kWindow) : 0;

    const int gid = lane >> 2, lid = lane & 3; // rows gid and gid + 8; columns 8 n + 2 lid, + 1
    const int a_mat = lane >> 3, rin = lane & 7;
    const unsigned q_base = smem_addr(q_tile) + static_cast<unsigned>((warp * 16 + rin + ((a_mat & 1) << 3)) * (kD * 2));
    const unsigned q_as   = static_cast<unsigned>((a_mat >> 1) << 4);
    const unsigned r_x    = static_cast<unsigned>(rin << 4);
    // K: an x4 load brings two 8-key tiles, lanes 16-31 the second's rows; bit 3 of the lane the step's second half.
    const unsigned k_base = smem_addr(k_tile) + static_cast<unsigned>((rin + (lane >> 4) * 8) * (kD * 2));
    const unsigned k_as   = static_cast<unsigned>(((lane >> 3) & 1) << 4);
    // V, transposed: an x4 load brings two 8-dim tiles of a 16-key step.
    const unsigned v_base = smem_addr(v_tile) + static_cast<unsigned>((((lane >> 3) & 1) * 8 + rin) * (kD * 2));
    const unsigned v_as   = static_cast<unsigned>((lane >> 4) << 4);

    const int first_unit = max((range.first + seg_low) * range.units, key_low / kUnit);
    const int last_unit  = min((range.first + seg_high) * range.units - 1, p_high / kUnit);
    const bool work      = seg_low < seg_high;
    if (Split && !work) { // a history shorter than its CTAs
        pdl::enter();
        return;
    }
    [[maybe_unused]] std::int64_t own_rows_at[kOwnUnits] = {};
    [[maybe_unused]] auto* const ancestors       = reinterpret_cast<std::uint8_t*>(smem) + kSharedBytes;
    if constexpr (Nodes) {
        if (only >= 0) {
            const int unit = first / kUnit;
#pragma unroll
            for (int u = 0; u < kOwnUnits; ++u) { own_rows_at[u] = unit_row(a, slot, a.tables != nullptr ? min(unit + u, a.pages_per_lane - 1) : unit + u); }
            if (tid < kTargetNodeDepth / 16) {
                store_vec(ancestors + 16 * tid, load_vec<int4>(a.ancestors + static_cast<std::size_t>(batch_row * kBlockTokens + only) * kTargetNodeDepth + 16 * tid));
            }
            __syncthreads();
        }
    }
    const auto rows_of = [&](int k0, std::int64_t from) {
        if constexpr (Nodes) {
            KeyRows<true> rows{from, k0, only >= 0 ? first : k0 + kUnit, {}, ancestors};
#pragma unroll
            for (int u = 0; u < kOwnUnits; ++u) { rows.own[u] = own_rows_at[u]; }
            return rows;
        } else {
            return KeyRows<false>{from};
        }
    };
    const auto stage_keys = [&](int k0, std::int64_t from) {
        if constexpr (Int8) {
            stage_integers<Nodes>(k_tile, a.history_k, a.history_ks, rows_of(k0, from), kv, k0, key_low, p_high, tid);
        } else if constexpr (kCoded) {
            stage_coded<kKeyForm, Nodes>(k_tile, a.history_k, a.history_ks, rows_of(k0, from), kv, k0, key_low, p_high, tid);
        } else {
            stage_unit(k_tile, a.history_k, rows_of(k0, from), a.trial_k, first, kv, k0, key_low, p_high, tid);
        }
        cp_commit();
    };
    // The history rows of the unit in hand and of the next, whose table entry is read a unit ahead of its use.
    std::int64_t history_row = 0, next_row = 0;
    const bool committed = work && (first_unit + 1) * kUnit <= first; // earlier calls wrote every key of the first unit
    if (work) {
        history_row = unit_row(a, slot, first_unit);
        if (first_unit < last_unit) { next_row = unit_row(a, slot, first_unit + 1); }
        if (committed) { stage_keys(first_unit * kUnit, history_row); }
    }
    pdl::enter();
    if (work) {
#pragma unroll
        for (int chunk = tid; chunk < kRows * kVecs; chunk += kThreads) {
            const int r = chunk / kVecs, d = (chunk % kVecs) * 8;
            const int row = query_row - warp + r / kGroup;
            if (Nodes ? only >= 0 && r / kGroup != only : row - row_base < p_low || row - row_base > p_high) { continue; }
            cp_async<16, Cache::cg>(q_tile + r * kD + swizzle(r, d),
                         a.q + (static_cast<std::size_t>(row) * kHeads + kv * kGroup + r % kGroup) * kD + d);
        }
        cp_commit();
        if (!committed) { stage_keys(first_unit * kUnit, history_row); }
    }
    constexpr int kGroups = kD / kScaleGroup;
    float q_scale[2][kGroups]; // of rows gid and gid + 8
    if constexpr (Int8) {
        cp_wait<0>();
        __syncthreads();
        if (live) { // the warp's rows in their own place, the codes (the high term's) in its first half, the low term's in its second
            const auto* from = q_tile + warp * 16 * kD;
            auto* to         = reinterpret_cast<std::int8_t*>(q_tile + warp * 16 * kD);
            float value[16][kD / 32];
#pragma unroll
            for (int r = 0; r < 16; ++r) {
#pragma unroll
                for (int k = 0; k < kD / 32; ++k) { value[r][k] = __bfloat162float(from[r * kD + swizzle(r, lane + 32 * k)]); }
            }
            __syncwarp();
#pragma unroll
            for (int r = 0; r < 16; ++r) {
#pragma unroll
                for (int g = 0; g < kGroups; ++g) {
                    const float low = value[r][2 * g], high = value[r][2 * g + 1];
                    const float top     = warp_max(fmaxf(fabsf(low), fabsf(high)), 0xFFFFFFFFU);
                    constexpr float kTop = QueryTerms == 2 ? static_cast<float>(kFineQuery) : 127.F;
                    const float inverse  = top > 0.F ? kTop / top : 0.F;
                    if (gid == (r & 7)) { q_scale[r >> 3][g] = top * (kScaleLog2 / kTop); } // so the scores are in log2 units
                    const auto put = [&](int d, float x) {
                        const int at = r * kD + ((((d >> 4) ^ (r & 7)) << 4) | (d & 15)), m = __float2int_rn(x * inverse);
                        if constexpr (QueryTerms == 2) {
                            to[at]           = static_cast<std::int8_t>((m + 128) >> 8);
                            to[16 * kD + at] = static_cast<std::int8_t>(m); // m - 256 high, in [-128, 127]
                        } else {
                            to[at] = static_cast<std::int8_t>(m);
                        }
                    };
                    put(64 * g + lane, low);
                    put(64 * g + 32 + lane, high);
                }
            }
            __syncwarp();
        }
    }

    // An INT8 history's sums are absolute, against a maximum of 0. A normalized query and key score at most 3.87 sqrt(128) log2(e) = 63.2 binades either
    // way, which FP32 holds, so no later unit rescales what is there. Their accumulators have the values as the product's rows: acc[2 b + h]
    // are columns 16 b + gid and + 8 of rows 8 h + 2 lid and the next.
    constexpr int kScoreTiles = kUnit / 8, kValueTiles = kD / 8;
    const float fresh = Int8 ? 0.F : -CUDART_INF_F;
    State state[2] = {{fresh, 0.F}, {fresh, 0.F}}; // the segment's; sum is this lane's share
    State total[2] = {{fresh, 0.F}, {fresh, 0.F}};
    float acc[kValueTiles][4], all[Split ? 1 : kValueTiles][4];
    // V as an MMA's k-by-column bytes: k slot 4 i + {0 .. 3} of a 16-key half step is key 2 i + {0, 1, 8, 9}, as a lane has its scores.
    const int v_slot      = lane & 15, v_key = 2 * (v_slot >> 2) + (v_slot & 1) + 8 * ((v_slot >> 1) & 1);
    const unsigned pv_base = smem_addr(v_tile) + static_cast<unsigned>((16 * (lane >> 4) + v_key) * kD);
    const unsigned pv_x    = static_cast<unsigned>((v_key & 7) << 4);
    // The lane's n-th pair of adjacent values of row gid + 8 half: their column and where the tiles keep them.
    const auto pair_column = [&](int n) { return 8 * n + 2 * lid; };
    const auto pair_of     = [&](const auto& tiles, int n, int half) { return make_float2(tiles[n][2 * half], tiles[n][2 * half + 1]); };
#pragma unroll
    for (int n = 0; n < kValueTiles; ++n) {
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            acc[n][i] = 0.F;
            if constexpr (!Split) { all[n][i] = 0.F; }
        }
    }

    for (int unit = first_unit; work && unit <= last_unit; ++unit) {
        const int k0 = unit * kUnit;
        cp_wait<0>();
        __syncthreads();
        if constexpr (Int8) {
            stage_integers<Nodes>(v_tile, a.history_v, a.history_vs, rows_of(k0, history_row), kv, k0, key_low, p_high, tid);
        } else if constexpr (kCoded) {
            stage_coded<kValueForm, Nodes>(v_tile, a.history_v, a.history_vs, rows_of(k0, history_row), kv, k0, key_low, p_high, tid);
        } else {
            stage_unit(v_tile, a.history_v, rows_of(k0, history_row), a.trial_v, first, kv, k0, key_low, p_high, tid);
        }
        cp_commit();
        if constexpr (kCoded) {
            expand_coded<kKeyForm>(k_tile, kv, k0, key_low, p_high, tid);
            __syncthreads();
        }
        history_row = next_row;
        if (unit + 2 <= last_unit) { next_row = unit_row(a, slot, unit + 2); }

        const bool reads = live && k0 <= position && k0 + kUnit > row_low;
        float score[kScoreTiles][4];
        if (reads) {
#pragma unroll
            for (int n = 0; n < kScoreTiles; ++n) { score[n][0] = score[n][1] = score[n][2] = score[n][3] = 0.F; }
            constexpr int kValueBytes = Int8 ? 1 : 2, kSteps = kD * kValueBytes / 32; // a step's rows are 32 bytes
            const unsigned a_base = Int8 ? smem_addr(q_tile) + static_cast<unsigned>(warp * 16 * (kD * 2) + (rin + ((a_mat & 1) << 3)) * kD) : q_base;
            const unsigned b_base = Int8 ? smem_addr(k_tile) + static_cast<unsigned>((rin + (lane >> 4) * 8) * kD) : k_base;
            // Two terms' sums and the next step's fragments of all tiles do not fit the registers beside the accumulators: a half at a time.
            constexpr int kParts = QueryTerms == 2 ? 2 : 1, kTiles = kScoreTiles / kParts;
#pragma unroll
            for (int part = 0; part < kParts; ++part) {
                float(&sums)[kTiles][4] = *reinterpret_cast<float(*)[kTiles][4]>(&score[part * kTiles]);
                unsigned af[2][4], bf[2][kTiles][2];
                [[maybe_unused]] unsigned low[2][4]; // the query's low term
                const auto load = [&](int slot, int step) {
                    const unsigned c = static_cast<unsigned>(step << 5);
                    ldmatrix_x4(af[slot][0], af[slot][1], af[slot][2], af[slot][3], swizzle_address(a_base, c, q_as, r_x));
                    if constexpr (QueryTerms == 2) {
                        ldmatrix_x4(low[slot][0], low[slot][1], low[slot][2], low[slot][3],
                                    swizzle_address(a_base + static_cast<unsigned>(16 * kD), c, q_as, r_x));
                    }
#pragma unroll
                    for (int n = 0; n < kTiles; n += 2) {
                        ldmatrix_x4(bf[slot][n][0], bf[slot][n][1], bf[slot][n + 1][0], bf[slot][n + 1][1],
                                    swizzle_address(b_base + static_cast<unsigned>((part * kTiles + n) * (8 * kD * kValueBytes)), c, k_as, r_x));
                    }
                };
                load(0, 0);
                int dots[Int8 ? kTiles : 1][QueryTerms == 2 ? 2 : 1][4];
                uint2 key_scales[Int8 ? kTiles : 1]; // of keys 8 n + 2 lid and the next, a word each of both groups' scales
                if constexpr (Int8) {
                    static_assert(kGroups == 2);
#pragma unroll
                    for (int n = 0; n < kTiles; ++n) {
                        key_scales[n] = load_vec<uint2>(code_scales(k_tile) + (8 * (part * kTiles + n) + 2 * lid) * kGroups);
                    }
                }
#pragma unroll
                for (int step = 0; step < kSteps; ++step) {
                    const int slot = step & 1;
                    if (step + 1 < kSteps) { load(slot ^ 1, step + 1); }
                    constexpr int kGroupSteps = kSteps / kGroups;
#pragma unroll
                    for (int n = 0; n < kTiles; ++n) {
                        if constexpr (Int8) {
#pragma unroll
                            for (int t = 0; t < QueryTerms; ++t) {
                                int(&to)[4]            = dots[n][t];
                                const unsigned(&of)[4] = t == 0 ? af[slot] : low[slot];
                                if (step % kGroupSteps == 0) {
                                    mma_s8s8_k32_zero(to[0], to[1], to[2], to[3], of[0], of[1], of[2], of[3], bf[slot][n][0], bf[slot][n][1]);
                                } else {
                                    mma_s8(to[0], to[1], to[2], to[3], of[0], of[1], of[2], of[3], bf[slot][n][0], bf[slot][n][1]);
                                }
                            }
                        } else {
                            mma_bf16(sums[n][0], sums[n][1], sums[n][2], sums[n][3], af[slot][0], af[slot][1], af[slot][2],
                                     af[slot][3], bf[slot][n][0], bf[slot][n][1]);
                        }
                    }
                    if constexpr (Int8) {
                        if ((step + 1) % kGroupSteps != 0) { continue; }
                        const int g = step / kGroupSteps;
#pragma unroll
                        for (int n = 0; n < kTiles; ++n) {
                            // Two terms' sum stays below 64 x 32,639 x 127 in magnitude: exact in INT32.
                            const auto dot = [&](int i) {
                                return static_cast<float>(QueryTerms == 2 ? dots[n][0][i] * 256 + dots[n][QueryTerms - 1][i] : dots[n][0][i]);
                            };
                            const float one = __half2float(half_of(key_scales[n].x, g)), next = __half2float(half_of(key_scales[n].y, g));
                            sums[n][0] = __fmaf_rn(q_scale[0][g] * one, dot(0), sums[n][0]);
                            sums[n][1] = __fmaf_rn(q_scale[0][g] * next, dot(1), sums[n][1]);
                            sums[n][2] = __fmaf_rn(q_scale[1][g] * one, dot(2), sums[n][2]);
                            sums[n][3] = __fmaf_rn(q_scale[1][g] * next, dot(3), sums[n][3]);
                        }
                    }
                }
            }
        }
        cp_wait<0>();
        __syncthreads();
        if (unit < last_unit) { stage_keys(k0 + kUnit, history_row); }
        if constexpr (kCoded) {
            expand_coded<kValueForm>(v_tile, kv, k0, key_low, p_high, tid);
            __syncthreads();
        }

        if (reads) {
            if (k0 < row_low || k0 + kUnit - 1 > position) {
#pragma unroll
                for (int n = 0; n < kScoreTiles; ++n) {
                    const int key = k0 + 8 * n + 2 * lid;
                    if (key < row_low || key > position) { score[n][0] = score[n][2] = -CUDART_INF_F; }
                    if (key + 1 < row_low || key + 1 > position) { score[n][1] = score[n][3] = -CUDART_INF_F; }
                }
            }
            float top0 = -CUDART_INF_F, top1 = -CUDART_INF_F;
#pragma unroll
            for (int n = 0; n < kScoreTiles; ++n) {
                top0 = fmaxf(top0, fmaxf(score[n][0], score[n][1]));
                top1 = fmaxf(top1, fmaxf(score[n][2], score[n][3]));
            }
            // A unit a row reads holds at least one of its keys, so both maxima are finite.
            constexpr float kLog2 = Int8 ? 1.F : kScaleLog2;
            float max0 = warp_max<4>(top0) * kLog2, max1 = warp_max<4>(top1) * kLog2;
            if constexpr (!Int8) { max0 = fmaxf(state[0].maximum, max0), max1 = fmaxf(state[1].maximum, max1); }
            const auto weight = [](float s, float maximum) { return exp2_approx_ftz(Int8 ? s - maximum : __fmaf_rn(s, kScaleLog2, -maximum)); };
            float sum0 = 0.F, sum1 = 0.F;
            [[maybe_unused]] unsigned pf[kUnit / 16][4];
            [[maybe_unused]] float share[ValueTerms == 2 ? kScoreTiles : 1][4]; // the probabilities themselves, as `score` has them
#pragma unroll
            for (int n = 0; n < kScoreTiles; ++n) {
                const float p00 = weight(score[n][0], max0), p01 = weight(score[n][1], max0);
                const float p10 = weight(score[n][2], max1), p11 = weight(score[n][3], max1);
                sum0 += p00 + p01;
                sum1 += p10 + p11;
                if constexpr (ValueTerms == 2) {
                    share[n][0] = p00, share[n][1] = p01, share[n][2] = p10, share[n][3] = p11;
                } else {
                    pf[n >> 1][2 * (n & 1)]     = pack_f16x2(p00, p01);
                    pf[n >> 1][2 * (n & 1) + 1] = pack_f16x2(p10, p11);
                }
            }
            [[maybe_unused]] const float scale[2] = {exp2_approx_ftz(max0), exp2_approx_ftz(max1)}; // Int8: of the unit's weights
            if constexpr (Int8) {
                state[0].sum = __fmaf_rn(sum0, scale[0], state[0].sum);
                state[1].sum = __fmaf_rn(sum1, scale[1], state[1].sum);
            } else {
                const float keep0 = exp2_approx_ftz(state[0].maximum - max0), keep1 = exp2_approx_ftz(state[1].maximum - max1);
                state[0] = {max0, __fmaf_rn(state[0].sum, keep0, sum0)};
                state[1] = {max1, __fmaf_rn(state[1].sum, keep1, sum1)};
#pragma unroll
                for (int n = 0; n < kValueTiles; ++n) {
                    acc[n][0] *= keep0;
                    acc[n][1] *= keep0;
                    acc[n][2] *= keep1;
                    acc[n][3] *= keep1;
                }
            }
            constexpr int kPairs = kValueTiles / 2, kLoads = kUnit / 16 * kPairs;
            if constexpr (ValueTerms == 2) {
                // As with one term below, but a key's fixed-point unit is the same in the warp's rows: 1 / 65,535 of the largest value scale among the
                // keys their position reads (another's would make the bits depend on the call), which no probability of at most one passes.
                // FP32 2^23 + n has n in its low bytes.
                uint2 key_scales[kScoreTiles]; // of keys 8 n + 2 lid and the next, a word each of both groups' scales
                __half2 both = __float2half2_rn(0.F);
#pragma unroll
                for (int n = 0; n < kScoreTiles; ++n) {
                    key_scales[n] = load_vec<uint2>(code_scales(v_tile) + (8 * n + 2 * lid) * kGroups);
                    if (k0 < row_low || k0 + kUnit - 1 > position) {
                        const int key = k0 + 8 * n + 2 * lid;
                        if (key < row_low || key > position) { key_scales[n].x = 0; }
                        if (key + 1 < row_low || key + 1 > position) { key_scales[n].y = 0; }
                    }
                    both = __hmax2(both, __hmax2(load_vec<__half2>(&key_scales[n].x), load_vec<__half2>(&key_scales[n].y)));
                }
#pragma unroll
                for (int g = 0; g < kGroups; ++g) {
                    const float largest  = warp_max<4>(g == 0 ? __low2float(both) : __high2float(both));
                    const float to_codes = largest > 0.F ? static_cast<float>(kFineWeight) * rcp_approx_ftz(largest) : 0.F;
                    const float unit_of  = largest * (1.F / static_cast<float>(kFineWeight));
                    float step[2][2]; // of rows 8 half + 2 lid and the next
#pragma unroll
                    for (int half = 0; half < 2; ++half) {
                        const float decode = unit_of * scale[half];
                        step[half][0]      = __shfl_sync(0xFFFFFFFFU, decode, 8 * lid);
                        step[half][1]      = __shfl_sync(0xFFFFFFFFU, decode, 8 * lid + 4);
                    }
                    unsigned bf[kUnit / 32][2][2][2]; // [step][half][term][word]
#pragma unroll
                    for (int j = 0; j < kUnit / 16; ++j) {
                        const auto unit  = [&](unsigned word) { return __half2float(half_of(word, g)) * to_codes; };
                        const float of[4] = {unit(key_scales[2 * j].x), unit(key_scales[2 * j].y), unit(key_scales[2 * j + 1].x),
                                             unit(key_scales[2 * j + 1].y)};
                        const auto code_of = [](float p, float s) { return __float_as_uint(__fmaf_rn(p, s, 0x1p23F)); };
#pragma unroll
                        for (int half = 0; half < 2; ++half) {
                            const float* p0     = &share[2 * j][2 * half];
                            const float* p1     = &share[2 * j + 1][2 * half];
                            const unsigned near = __byte_perm(code_of(p0[0], of[0]), code_of(p0[1], of[1]), 0x5410);
                            const unsigned far  = __byte_perm(code_of(p1[0], of[2]), code_of(p1[1], of[3]), 0x5410);
                            bf[j >> 1][half][0][j & 1] = __byte_perm(near, far, 0x7531);
                            bf[j >> 1][half][1][j & 1] = __byte_perm(near, far, 0x6420);
                        }
                    }
#pragma unroll
                    for (int b = 0; b < kScaleGroup / 16; ++b) {
                        const int bank = g * (kScaleGroup / 16) + b;
                        int dots[2][2][4];
#pragma unroll
                        for (int s = 0; s < kUnit / 32; ++s) {
                            unsigned af[4];
                            ldmatrix_b8_x2_t(af[0], af[1], af[2], af[3],
                                             swizzle_address(pv_base + static_cast<unsigned>(32 * s * kD), static_cast<unsigned>(bank << 4), 0U, pv_x));
#pragma unroll
                            for (int at = 0; at < 4; ++at) {
                                int(&to)[4]              = dots[at >> 1][at & 1];
                                const unsigned(&with)[2] = bf[s][at >> 1][at & 1];
                                if (s == 0) {
                                    mma_s8u8_k32_zero(to[0], to[1], to[2], to[3], af[0], af[1], af[2], af[3], with[0], with[1]);
                                } else {
                                    mma_s8u8_k32(to[0], to[1], to[2], to[3], af[0], af[1], af[2], af[3], with[0], with[1]);
                                }
                            }
                        }
#pragma unroll
                        for (int half = 0; half < 2; ++half) {
#pragma unroll
                            for (int i = 0; i < 4; ++i) { // below 64 x 65,535 x 127
                                float& to = acc[2 * bank + half][i];
                                to        = __fmaf_rn(step[half][i & 1], static_cast<float>(dots[half][0][i] * 256 + dots[half][1][i]), to);
                            }
                        }
                    }
                }
            } else if constexpr (ValueTerms == 1) {
                // A lane has the probabilities of keys 16 j + {2 lid, + 1, + 8, + 9} for rows gid (words 0, 2) and gid + 8 (1, 3): the
                // bytes of a 32-key step's B fragments.
                uint2 value_scales[kUnit / 16][2]; // of keys 16 j + 8 i + 2 lid and the next, a word each of both groups' scales
#pragma unroll
                for (int j = 0; j < kUnit / 8; ++j) { value_scales[j >> 1][j & 1] = load_vec<uint2>(code_scales(v_tile) + (8 * j + 2 * lid) * kGroups); }
                const auto halves    = [](const unsigned& w) { return load_vec<__half2>(&w); };
                const __half2 origin = __float2half2_rn(1024.F); // FP16 1024 + n has n in its low byte
#pragma unroll
                for (int g = 0; g < kGroups; ++g) {
                    __half2 product[kUnit / 16][4];
                    __half2 top[2] = {__float2half2_rn(0.F), __float2half2_rn(0.F)};
#pragma unroll
                    for (int j = 0; j < kUnit / 16; ++j) {
                        const auto pair = [&](const uint2& of) { return halves(__byte_perm(of.x, of.y, g == 0 ? 0x5410 : 0x7632)); };
                        const __half2 lo = pair(value_scales[j][0]), hi = pair(value_scales[j][1]);
#pragma unroll
                        for (int w = 0; w < 4; ++w) {
                            product[j][w] = __hmul2(halves(pf[j][w]), w < 2 ? lo : hi);
                            top[w & 1]    = __hmax2(top[w & 1], product[j][w]);
                        }
                    }
                    __half2 inverse[2];
                    float step[2][2]; // of rows 8 half + 2 lid and the next
#pragma unroll
                    for (int half = 0; half < 2; ++half) {
                        const float row = warp_max<4>(fmaxf(__low2float(top[half]), __high2float(top[half])));
                        // Rounded down, so no code passes 255; its reciprocal decodes them. A row of zeros has zero codes.
                        const __half represented = __float2half_rd(fminf(255.F * rcp_approx_ftz(row), 65504.F));
                        inverse[half]            = __half2half2(represented);
                        const float decode       = rcp_approx_ftz(__half2float(represented)) * scale[half];
                        step[half][0]            = __shfl_sync(0xFFFFFFFFU, decode, 8 * lid);
                        step[half][1]            = __shfl_sync(0xFFFFFFFFU, decode, 8 * lid + 4);
                    }
                    unsigned code[kUnit / 16][4], bf[kUnit / 32][2][2];
#pragma unroll
                    for (int j = 0; j < kUnit / 16; ++j) {
#pragma unroll
                        for (int w = 0; w < 4; ++w) {
                            const __half2 biased = __hfma2(product[j][w], inverse[w & 1], origin);
                            code[j][w]           = load_vec<unsigned>(&biased);
                        }
                    }
#pragma unroll
                    for (int s = 0; s < kUnit / 32; ++s) {
#pragma unroll
                        for (int half = 0; half < 2; ++half) {
                            bf[s][half][0] = __byte_perm(code[2 * s][half], code[2 * s][half + 2], 0x6420);
                            bf[s][half][1] = __byte_perm(code[2 * s + 1][half], code[2 * s + 1][half + 2], 0x6420);
                        }
                    }
#pragma unroll
                    for (int b = 0; b < kScaleGroup / 16; ++b) {
                        const int bank = g * (kScaleGroup / 16) + b;
                        int dots[2][4];
#pragma unroll
                        for (int s = 0; s < kUnit / 32; ++s) {
                            unsigned af[4];
                            ldmatrix_b8_x2_t(af[0], af[1], af[2], af[3],
                                             swizzle_address(pv_base + static_cast<unsigned>(32 * s * kD), static_cast<unsigned>(bank << 4), 0U, pv_x));
#pragma unroll
                            for (int half = 0; half < 2; ++half) {
                                int(&to)[4] = dots[half];
                                if (s == 0) {
                                    mma_s8u8_k32_zero(to[0], to[1], to[2], to[3], af[0], af[1], af[2], af[3], bf[s][half][0], bf[s][half][1]);
                                } else {
                                    mma_s8u8_k32(to[0], to[1], to[2], to[3], af[0], af[1], af[2], af[3], bf[s][half][0], bf[s][half][1]);
                                }
                            }
                        }
#pragma unroll
                        for (int half = 0; half < 2; ++half) {
#pragma unroll
                            for (int i = 0; i < 4; ++i) {
                                float& to = acc[2 * bank + half][i];
                                to        = __fmaf_rn(step[half][i & 1], static_cast<float>(dots[half][i]), to);
                            }
                        }
                    }
                }
            } else {
                unsigned vf[2][4];
                const auto load = [&](int slot, int at) {
                    ldmatrix_x4_t(vf[slot][0], vf[slot][1], vf[slot][2], vf[slot][3],
                                  swizzle_address(v_base + static_cast<unsigned>(at / kPairs * (16 * kD * 2)),
                                                  static_cast<unsigned>((at % kPairs) << 5), v_as, r_x));
                };
                load(0, 0);
#pragma unroll
                for (int at = 0; at < kLoads; ++at) {
                    const int step = at / kPairs, n = at % kPairs * 2, slot = at & 1;
                    if (at + 1 < kLoads) { load(slot ^ 1, at + 1); }
                    mma_f16(acc[n][0], acc[n][1], acc[n][2], acc[n][3], pf[step][0], pf[step][1], pf[step][2], pf[step][3],
                            vf[slot][0], vf[slot][1]);
                    mma_f16(acc[n + 1][0], acc[n + 1][1], acc[n + 1][2], acc[n + 1][3], pf[step][0], pf[step][1],
                            pf[step][2], pf[step][3], vf[slot][2], vf[slot][3]);
                }
            }
        }

        if ((unit + 1) % range.units != 0 && unit != last_unit) { continue; }
        if (!live) { continue; }
        // The segment ends.
        state[0].sum = warp_sum<4>(state[0].sum);
        state[1].sum = warp_sum<4>(state[1].sum);
        if constexpr (Split) {
            const int segment = unit / range.units - range.first;
#pragma unroll
            for (int half = 0; half < 2; ++half) {
                float* to = record(a, query_row, kv * kGroup + gid + 8 * half, segment);
                if (lid == 0) { *reinterpret_cast<float2*>(to) = make_float2(state[half].maximum, state[half].sum); }
                if constexpr (Int8) {
#pragma unroll
                    for (int b = 0; b < kD / 16; ++b) {
#pragma unroll
                        for (int i = 0; i < 4; ++i) {
                            record(a, query_row, kv * kGroup + 8 * half + 2 * lid + (i & 1), segment)[kStatFloats + 16 * b + gid + 8 * (i >> 1)] = acc[2 * b + half][i];
                        }
                    }
                    continue;
                }
                if (!(state[half].sum > 0.F)) { continue; }
#pragma unroll
                for (int n = 0; n < kValueTiles; ++n) {
                    *reinterpret_cast<float2*>(to + kStatFloats + pair_column(n)) = pair_of(acc, n, half);
                }
            }
        } else if constexpr (Int8) { // fold_state and fold_value of equal maxima
            total[0].sum += state[0].sum;
            total[1].sum += state[1].sum;
#pragma unroll
            for (int n = 0; n < kValueTiles; ++n) {
#pragma unroll
                for (int i = 0; i < 4; ++i) { all[n][i] += acc[n][i]; }
            }
        } else {
#pragma unroll
            for (int half = 0; half < 2; ++half) {
                if (!(state[half].sum > 0.F)) { continue; }
                const float2 factor = fold_state(total[half], state[half]);
#pragma unroll
                for (int n = 0; n < kValueTiles; ++n) {
                    all[n][2 * half]     = fold_value(all[n][2 * half], acc[n][2 * half], factor);
                    all[n][2 * half + 1] = fold_value(all[n][2 * half + 1], acc[n][2 * half + 1], factor);
                }
            }
        }
        state[0] = state[1] = State{fresh, 0.F};
#pragma unroll
        for (int n = 0; n < kValueTiles; ++n) { acc[n][0] = acc[n][1] = acc[n][2] = acc[n][3] = 0.F; }
    }

    if constexpr (!Split && Int8) {
        if (!live) { return; }
        static_assert(!kRotated);
#pragma unroll
        for (int half = 0; half < 2; ++half) {
            const float inverse = 1.F / total[half].sum;
#pragma unroll
            for (int i = 0; i < 2; ++i) {
                const float of = __shfl_sync(0xFFFFFFFFU, inverse, 8 * lid + 4 * i);
                const int head = kv * kGroup + 8 * half + 2 * lid + i;
#pragma unroll
                for (int b = 0; b < kD / 16; ++b) {
#pragma unroll
                    for (int j = 0; j < 2; ++j) {
                        const int column = head * kD + 16 * b + gid + 8 * j;
                        a.out[static_cast<std::size_t>(query_row) * (kHeads * kD) + column] = output_value(a, query_row, column, all[2 * b + half][2 * j + i] * of);
                    }
                }
            }
        }
    } else if constexpr (!Split) {
        if (!live) { return; }
#pragma unroll
        for (int half = 0; half < 2; ++half) {
            const float inverse = 1.F / total[half].sum;
            const int row = query_row, head = kv * kGroup + gid + 8 * half;
            auto* to      = a.out + (static_cast<std::size_t>(row) * kHeads + head) * kD;
            float y[kValueTiles][2];
#pragma unroll
            for (int n = 0; n < kValueTiles; ++n) {
                const float2 sum = pair_of(all, n, half);
                y[n][0] = sum.x * inverse, y[n][1] = sum.y * inverse;
            }
            if constexpr (kRotated) { unrotate(y, lid); }
#pragma unroll
            for (int n = 0; n < kValueTiles; ++n) {
                *reinterpret_cast<std::uint32_t*>(to + pair_column(n)) = output_pair(a, row, head * kD + pair_column(n), y[n][0], y[n][1]);
            }
        }
    }
}

using Kernel = void (*)(Args);
template <KvCodec C>
Kernel plain_kernel(bool split) { return split ? attention_kernel<true, C, 0, 0> : attention_kernel<false, C, 0, 0>; }
Kernel nodes_kernel(KvCodec codec) {
    switch (codec) {
    case KvCodec::Bf16: return attention_kernel<true, KvCodec::Bf16, 0, 0, true>;
    case KvCodec::Int8G64: return attention_kernel<true, KvCodec::Int8G64, 2, 2, true>;
    case KvCodec::Fp8Row: return attention_kernel<true, KvCodec::Fp8Row, 0, 0, true>;
    case KvCodec::Nvfp4G16: return attention_kernel<true, KvCodec::Nvfp4G16, 0, 0, true>;
    case KvCodec::Fp8KeyNvfp4V: return attention_kernel<true, KvCodec::Fp8KeyNvfp4V, 0, 0, true>;
    case KvCodec::Q4KeyVq2V: return attention_kernel<true, KvCodec::Q4KeyVq2V, 0, 0, true>;
    case KvCodec::Bf16Packed: return attention_kernel<true, KvCodec::Bf16Packed, 0, 0, true>;
    }
    throw std::invalid_argument("Muse target attention: no node calls over this KV codec");
}
Kernel kernel_for(bool split, const TargetAttentionCall& call) {
    constexpr KvCodec kI8 = KvCodec::Int8G64;
    static constexpr Kernel kInt8[2][4] = {
        {attention_kernel<false, kI8, 2, 2>, attention_kernel<false, kI8, 1, 2>, attention_kernel<false, kI8, 2, 1>, attention_kernel<false, kI8, 1, 1>},
        {attention_kernel<true, kI8, 2, 2>, attention_kernel<true, kI8, 1, 2>, attention_kernel<true, kI8, 2, 1>, attention_kernel<true, kI8, 1, 1>}};
    switch (call.codec) {
    case KvCodec::Bf16: return plain_kernel<KvCodec::Bf16>(split);
    case KvCodec::Int8G64: return kInt8[split ? 1 : 0][(call.int8_scores ? 1 : 0) + (call.pv8 ? 2 : 0)];
    case KvCodec::Fp8Row: return plain_kernel<KvCodec::Fp8Row>(split);
    case KvCodec::Nvfp4G16: return plain_kernel<KvCodec::Nvfp4G16>(split);
    case KvCodec::Fp8KeyNvfp4V: return plain_kernel<KvCodec::Fp8KeyNvfp4V>(split);
    case KvCodec::Bf16Packed: return plain_kernel<KvCodec::Bf16Packed>(split);
    case KvCodec::Q4KeyVq2V: return plain_kernel<KvCodec::Q4KeyVq2V>(split);
    }
    throw std::invalid_argument("Muse target attention: KV codec");
}

int sm_count() {
    static const int count = [] {
        int device = 0, sms = 0;
        CUDA_CHECK(cudaGetDevice(&device));
        CUDA_CHECK(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, device));
        for (int codec = 0; codec <= static_cast<int>(KvCodec::Q4KeyVq2V); ++codec) {
            for (int kind = 0; kind < (codec == static_cast<int>(KvCodec::Int8G64) ? 8 : 2); ++kind) {
                TargetAttentionCall call{};
                call.codec       = static_cast<KvCodec>(codec);
                call.int8_scores = (kind & 2) != 0;
                call.pv8         = (kind & 4) != 0;
                CUDA_CHECK(cudaFuncSetAttribute(kernel_for((kind & 1) != 0, call), cudaFuncAttributeMaxDynamicSharedMemorySize, kSharedBytes));
            }
            CUDA_CHECK(cudaFuncSetAttribute(nodes_kernel(static_cast<KvCodec>(codec)), cudaFuncAttributeMaxDynamicSharedMemorySize, kNodeSharedBytes));
        }
        return sms;
    }();
    return count;
}

// How a wide call's first `blocks` blocks, those beyond whole rounds of `round` blocks, run: in `groups` launches one after another,
// each of at most `rows` / kBlockTokens of them (the scratch's) with its segments on `splits` CTAs; no groups: as the others do.
struct Cut {
    int blocks = 0, groups = 0;
};
Cut cut_blocks(int blocks, int round, int rows, int units, int segments) {
    // Times in rounds of two CTAs an SM; one CTA an SM takes more than half of that. A unit of a round takes 3 to 4 us, a group's
    // two launches as much as four of them (RTX 5090, 2026-12-20).
    Cut best{blocks, 0};
    const double alone = 2 * blocks <= round ? 0.6 : 1.0;
    double saved       = 0;
    for (int groups = 1; groups <= 8 && blocks > 0; ++groups) {
        const int group = (blocks + groups - 1) / groups, splits = std::min(round / group, segments);
        if (group * kBlockTokens > rows || splits < 2) { continue; }
        const double time = static_cast<double>(groups) * ((segments + splits - 1) / splits) / segments;
        const double gain = (alone - time) * units - 4.0 * groups;
        if (gain > saved) { best.groups = groups, saved = gain; }
    }
    return best;
}

template <bool Nodes>
void launch_combine(const Args& args, const OutputTerms& terms, bool rotated, int rows, cudaStream_t stream) {
    const bool fine = terms.scale != 0.F && terms.to.terms == ops::detail::kNvfp4FineTerms;
    const dim3 heads(kHeads / kCombineHeads, static_cast<unsigned>(rows));
    CUDA_CHECK(pdl::launch_consumer({heads, dim3(kCombineHeads * 32), 0, stream},
                                    fine ? (rotated ? combine_kernel<true, Nodes, true> : combine_kernel<false, Nodes, true>)
                                         : (rotated ? combine_kernel<true, Nodes, false> : combine_kernel<false, Nodes, false>), args, terms));
}

} // namespace

std::uint32_t target_segment_end(std::uint32_t position) noexcept {
    const int units = segment_units(false, static_cast<int>(position));
    return static_cast<std::uint32_t>(64 * units * kUnit); // the first position whose segments are longer
}

std::size_t target_attention_scratch_bytes(std::uint32_t rows) noexcept {
    return std::size_t{std::min<std::uint32_t>(rows, kMaxSplitCall)} * kHeads * kMaxSegments * kRecordFloats * sizeof(float);
}

bool target_attention(const TargetAttentionCall& call, void* scratch, std::size_t scratch_bytes, cudaStream_t stream) {
    const auto aligned = [](const void* p) { return p && reinterpret_cast<std::uintptr_t>(p) % 16 == 0; };
    if (!aligned(call.q) || !aligned(call.out) || !aligned(call.history_k) || !aligned(call.history_v) ||
        (call.codec == KvCodec::Bf16) != (call.history_ks == nullptr) || (call.history_ks == nullptr) != (call.history_vs == nullptr) ||
        (call.history_ks && call.trial_k) || (call.codec != KvCodec::Int8G64 && (call.int8_scores || call.pv8)) ||
        (call.trial_k == nullptr) != (call.trial_v == nullptr) || (call.trial_k && (call.batch != 1 || !aligned(call.trial_k) || !aligned(call.trial_v))) ||
        call.rows == 0 || call.rows > kTargetMaxContext || call.first > kTargetMaxContext + kUnit - call.rows || // a verification may overhang the context
        !call.position || (call.gate && call.gate_stride < kTargetQueryHeads * kTargetHeadDim) ||
        call.batch == 0 || call.batch > kMaxBatch || (call.batch > 1 && !call.lanes) ||
        (call.tables && (call.ring || (call.first + call.rows + kUnit - 1) / kUnit > call.pages_per_lane)) ||
        call.ring_slots % kUnit != 0 || call.ring_slots < kTargetWindow || (call.batch > 1 && call.lane_rows < call.ring_slots) ||
        (call.ring && (!call.window || (!call.trial_k && call.rows > call.ring_slots - kTargetWindow + 1)))) {
        throw std::invalid_argument("Muse target attention: invalid operands or extent");
    }
    const OutputTerms terms{call.terms, call.terms_scale, call.terms_tiled, call.fixed, call.fixed_input == ops::Q8G128Input::Bits8};
    if (call.fixed.high != nullptr && (call.terms_scale != 0.F || !call.fixed.scales || terms.eight_bits == (call.fixed.low != nullptr) ||
                                       static_cast<std::uint32_t>(call.fixed.stride) < call.batch * call.rows)) {
        throw std::invalid_argument("Muse target attention: no planes for the fixed-point output");
    }
    if (call.terms_scale != 0.F && (!(call.terms_scale > 0.F) || !call.terms.codes || !call.terms.scales || !call.terms.inverse ||
                                   (call.terms.terms != ops::detail::kNvfp4ColumnTerms && call.terms.terms != ops::detail::kNvfp4FineTerms))) {
        throw std::invalid_argument("Muse target attention: no planes for the encoded output");
    }
    const int sms    = sm_count();
    if (call.nodes != nullptr) {
        if (call.rows != kBlockTokens || call.batch * call.rows > kMaxSplitCall || call.trial_k || !call.lasts || !call.ancestors || !call.lanes || call.whole || !scratch ||
            scratch_bytes < target_attention_scratch_bytes(call.batch * call.rows) || reinterpret_cast<std::uintptr_t>(scratch) % 256 != 0) {
            throw std::invalid_argument("Muse target attention: invalid node call");
        }
        // Every node's own CTA is short. A window's shared segments take the slots those leave, and at least half of them.
        const int blocks = static_cast<int>(call.batch), slots = 2 * sms, own = blocks * kBlockTokens * kKvHeads;
        const int most   = call.window ? kWindow / kUnit / kWindowSegmentUnits + 1 : kMaxSegments;
        const Args args{reinterpret_cast<const __nv_bfloat16*>(call.q), reinterpret_cast<__nv_bfloat16*>(call.out),
                        reinterpret_cast<const __nv_bfloat16*>(call.history_k), reinterpret_cast<const __half*>(call.history_v),
                        reinterpret_cast<const __half*>(call.history_ks), reinterpret_cast<const __half*>(call.history_vs),
                        nullptr, nullptr, reinterpret_cast<const __nv_bfloat16*>(call.gate), static_cast<int>(call.gate_stride),
                        call.position, call.lanes, call.tables, static_cast<float*>(scratch),
                        static_cast<int>(call.pages_per_lane), static_cast<int>(call.ring_slots), static_cast<int>(call.lane_rows),
                        1, kBlockTokens, call.window ? std::clamp(std::max(slots - own, slots / 2) / (blocks * kKvHeads), 1, most) : kMaxSegments, 0,
                        call.window, call.ring, call.nodes, call.lasts, call.ancestors, call.window ? 0 : slots};
        const dim3 grid(static_cast<unsigned>(args.splits + kBlockTokens), kKvHeads, static_cast<unsigned>(blocks));
        CUDA_CHECK(pdl::launch_consumer({grid, dim3(kThreads), kNodeSharedBytes, stream}, nodes_kernel(call.codec), args));
        launch_combine<true>(args, terms, ops::inkling2::detail::rotated(call.codec), blocks * kBlockTokens, stream);
        return terms.any();
    }
    const int first  = static_cast<int>(call.first), rows = static_cast<int>(call.rows);
    const int batch  = static_cast<int>(call.batch);
    // One lane's blocks now; for several lanes or a replayed launch, those of rows at any offset in their first block.
    const int blocks = call.aligned               ? (rows + kBlockTokens - 1) / kBlockTokens
                       : call.replayed || batch > 1 ? (rows + kBlockTokens - 2) / kBlockTokens + 1
                                                  : (first + rows - 1) / kBlockTokens - first / kBlockTokens + 1;
    int splits      = 1;
    if (rows <= kSplitRows && !call.whole) {
        // The last block reads the most segments; two CTAs fit an SM.
        const int p_high   = first + rows - 1;
        const int segments = call.replayed ? (call.window ? kWindow / kUnit / kWindowSegmentUnits + 2 : 64)
            : block_segments(call.window, std::max(p_high / kBlockTokens * kBlockTokens, first), p_high).count;
        splits             = call.window ? std::clamp(2 * sms / (batch * blocks * kKvHeads), 1, segments) : segments;
    }
    const int round = 2 * sms / kKvHeads;
    Cut tail;
    if (rows > kSplitRows && batch == 1 && !call.replayed && !call.whole && scratch) {
        const int units = (call.window ? std::min(first + 1, kWindow) : first + 1) / kUnit;
        tail = cut_blocks(blocks % round, round, static_cast<int>(scratch_bytes / target_attention_scratch_bytes(1)), units,
                          block_segments(call.window, first, first).count);
    }
    const std::size_t needed = splits > 1 ? target_attention_scratch_bytes(call.batch * call.rows) : 0;
    if ((needed || tail.groups) && (!scratch || scratch_bytes < needed || reinterpret_cast<std::uintptr_t>(scratch) % 256 != 0)) {
        throw std::invalid_argument("Muse target attention: insufficient aligned scratch");
    }
    const auto bf = [](const std::uint16_t* p) { return reinterpret_cast<const __nv_bfloat16*>(p); };
    const auto hf = [](const std::uint16_t* p) { return reinterpret_cast<const __half*>(p); };
    Args args{bf(call.q), reinterpret_cast<__nv_bfloat16*>(call.out), bf(call.history_k), hf(call.history_v),
                    hf(call.history_ks), hf(call.history_vs),
                    bf(call.trial_k), hf(call.trial_v), bf(call.gate), static_cast<int>(call.gate_stride), call.position,
                    call.lanes, call.tables, splits > 1 ? static_cast<float*>(scratch) : nullptr,
                    static_cast<int>(call.pages_per_lane), static_cast<int>(call.ring_slots),
                    static_cast<int>(call.lane_rows), blocks, rows, splits, 0,
                    call.window, call.ring};
    args.slots = splits > 1 && !call.window ? 2 * sms : 0;
    // The last `lane_blocks` of `a`'s blocks and, with their segments on a.splits CTAs, the `combined` rows of them from a.record_row.
    const auto launch = [&](const Args& a, int lane_blocks, int combined) {
        const dim3 grid(static_cast<unsigned>(a.splits), kKvHeads, static_cast<unsigned>(lane_blocks));
        CUDA_CHECK(pdl::launch_consumer({grid, dim3(kThreads), kSharedBytes, stream},
                                        kernel_for(a.splits > 1, call), a));
        if (a.splits > 1) { launch_combine<false>(a, terms, ops::inkling2::detail::rotated(call.codec), combined, stream); }
    };
    const int cut = tail.groups != 0 ? tail.blocks : 0;
    if (batch * blocks > cut) { launch(args, batch * blocks - cut, batch * rows); }
    for (int group = 0; group < tail.groups; ++group) {
        const int from = cut * group / tail.groups, to = cut * (group + 1) / tail.groups; // blocks
        const auto row = [&](int block) { return std::clamp((first / kBlockTokens + block) * kBlockTokens - first, 0, rows); };
        const int p_high   = first + row(to) - 1;
        const int segments = block_segments(call.window, std::max(p_high / kBlockTokens * kBlockTokens, first), p_high).count;
        Args part          = args;
        part.blocks        = to;
        part.splits        = std::clamp(round / (to - from), 2, std::max(segments, 2));
        part.record_row    = row(from);
        part.partials      = static_cast<float*>(scratch);
        launch(part, to - from, row(to) - row(from));
    }
    return terms.any() && splits > 1;
}

} // namespace infernix::models::muse_glimmer
