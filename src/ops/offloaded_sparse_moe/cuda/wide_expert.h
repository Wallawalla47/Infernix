#pragma once

// The wide route of offloaded_sparse_moe (docs/maintainer/qwen3_8-flash-next-design.md §8.5, §13,
// §16.2, §19.3.7): every routed expert with more than kMaxColumns columns in a call (prefill chunks,
// wide verification batches) is computed by a block-scaled tensor-core grouped GEMM
// (mma.kind::mxf4nvf4.block_scale) instead of the exact integer narrow route.
//
// The arithmetic up to the accumulator is that of §16.2: x quantized to A4 with the expert's own
// gate/up input_scale by the canonical rule, the stored E2M1 codes with their per-16 E4M3 scales,
// h = bf16(silu_c(y_gate) * y_up) on BF16 y, A4 of h with the down input_scale, and
// y = bf16_rn(acc * alpha). Only the sum differs: the tensor core accumulates the exact block
// products in its own FP32 order instead of one exact int64 sum, so the route is qualified against
// the FP64 oracle rather than bitwise. The route is chosen from the column count and the expert's
// stored scales alone, never from placement, so outputs stay placement-invariant.
//
// Experts whose gate and up input scales differ keep the narrow route at every width: one MMA
// tile holds gate and up rows, which then need two different A4 activations. NVIDIA's export never
// produces such experts (24,576 of 24,576 share the scale in Qwen3.8-Flash-Next-NVFP4), and the
// narrow route computes them exactly.
//
// W4A16 experts (§16.2.1) take an exact wide route instead (wide_expert_a16.cuh): the canonical X
// of x and h, split into byte limbs, times the doubled E2M1 codes on integer tensor cores, two MMAs
// per 16-element block, folded into the exact int64 sum with the block scale. It gives the
// narrow route's and the CPU engine's bits, so a W4A16 expert's output never depends on how many
// other columns share its call. Their A4 residual fast paths (WideA16::kA4Residual, kA4Residual3)
// run the grouped GEMM of wide_expert.cuh on two or three NVFP4 terms per x and h row instead, at
// either registered geometry (A4Planes); their narrow experts, GPU or CPU-served, stay exact. Under
// WideA16::kA8 (--a8-activations at prefill widths, with NarrowA16::kA8) they run wide_expert_a8.cuh's grouped
// GEMM on int8 tensor cores over x and h as ggml_a8.h's 8-bit slices (calls of more than 128 columns; the
// narrower ones run every job on the 8-bit narrow kernels).
//
// WideA16::kBf16 (a prompt call's 16-bit arithmetic at a b16_shape geometry; wide_expert_b16.cu) is not a width route:
// every job of the call, whatever its column count, takes a grouped GEMM on BF16 tensor cores (Inkling 2's b16.cu
// design at the bank's geometry), so neither the narrow kernels nor the CPU engine take part and a column's bits never
// depend on the other columns of its call.

#include "infernix/ops/offloaded_sparse_moe.h"

#include "ops/common/canonical_math.h"
#include "ops/offloaded_sparse_moe/cpu/w4a4_expert.h"

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

namespace infernix::ops::offloaded_moe {

#if defined(__CUDACC__)
#    define INFERNIX_WIDE_HD __host__ __device__ __forceinline__
#else
#    define INFERNIX_WIDE_HD inline
#endif

// The route of one expert in one call: a function of its column count and its stored scales only.
INFERNIX_WIDE_HD bool wide_route(int columns, const ExpertScales& scales) {
    return columns > kMaxColumns && scales.input_gate == scales.input_up;
}

// The entry count that chooses expert `expert`'s route in this call (wide_route, a GGUF or FP8 job's narrow_max):
// the reference call's (MoeDispatch::route_offsets, a trimmed last layer) or this call's. Every such choice reads
// it; the jobs iterate their own entries.
INFERNIX_WIDE_HD int route_count(const MoeDispatch& dispatch, int expert) {
    const std::int32_t* offsets = dispatch.route_offsets != nullptr ? dispatch.route_offsets : dispatch.offsets;
    return offsets[expert + 1] - offsets[expert];
}

// The column count that chooses this call's width-dependent routes (MoeExpertSource::route_columns): a wide call,
// ggml-bf16-prefill's BF16 tiles, the 8-bit routes. The narrow kernels and the workspace take the call's own.
INFERNIX_WIDE_HD int route_width(const MoeExpertSource& source, int columns) {
    return source.route_columns > 0 ? source.route_columns : columns;
}

namespace wide {

inline constexpr int kTileColumns = 64; // columns (routed entries of one expert) per work tile
// The narrowest Qwen4-35B-A3B W4A4 call whose narrow jobs run in the wide tiles (moe_experts, prepare's all_jobs). The
// expert bench at the 35B geometry (a4, resident, graph; RTX 5090, 2026-12-07): 16 columns, every expert narrow, the
// narrow kernels 123.6 against 128.4-142.7 us; 24 columns (one wide expert) 152.4 -> 149.4; 4,096 columns
// 544.5 -> 533.2.
inline constexpr int kAllJobsMinColumns = 24;
inline constexpr int kXCodeBytes  = kHidden / 2;  // 1,280 code bytes of one entry's A4(x)
inline constexpr int kXScaleBytes = kHidden / 16; //   160 scale bytes
inline constexpr int kXRowBytes   = kXCodeBytes + kXScaleBytes;
inline constexpr int kHCodeBytes  = kIntermediate / 2;  // 320 code bytes of one entry's A4(h)
inline constexpr int kHScaleBytes = kIntermediate / 16; //  40 scale bytes
// The h scale map spans whole 16-byte boxes; bytes 40-47 of a row are never read by an MMA step.
inline constexpr int kHScaleMapBytes = (kHScaleBytes + 15) / 16 * 16;
// The A4(h) row of a wide entry reuses that entry's narrow-route h block row (unused by the
// narrow kernels for wide experts), so the wide route needs no h workspace of its own.
inline constexpr int kHRowStride = kHBlocks * static_cast<int>(sizeof(canon::A4Block));

static_assert(kXRowBytes % 16 == 0 && kXCodeBytes % 16 == 0, "TMA needs 16-byte rows and bases");
static_assert(kHRowStride % 16 == 0 && kHRowStride >= kHCodeBytes + kHScaleMapBytes && kHCodeBytes % 16 == 0);

// W4A16 limb planes. A row (one token's x, one entry's h) holds the canonical X of elements
// 64t .. 64t+63 per 64-element K tile t as 64 H1 bytes, 64 L1 bytes and 64 H0 | L0 << 4 bytes, with
// X = 2^14 H1 + 2^11 H0 + 8 L1 + L0 (wide_expert_a16.cuh).
inline constexpr int kA16KTile        = 64;
inline constexpr int kA16LimbTileBytes = 3 * kA16KTile;                              // 192
inline constexpr int kA16XRowBytes    = kHidden / kA16KTile * kA16LimbTileBytes;       // 7,680
inline constexpr int kA16HRowBytes    = kIntermediate / kA16KTile * kA16LimbTileBytes; // 1,920
// An entry's h row first holds its BF16 h (narrow and wide gate/up write it); the wide route then
// rewrites a wide entry's row in place as limbs.
inline constexpr int kA16HRowElements = kA16HRowBytes / 2;
static_assert(kHidden % kA16KTile == 0 && kIntermediate % kA16KTile == 0);
static_assert(kA16HRowBytes >= kIntermediate * 2 && kA16HRowBytes % 16 == 0 && kA16XRowBytes % 16 == 0);

// The limb planes of an expert geometry (w4a4_expert.h; the constants above are Flash-Next's).
template <class G>
struct A16Planes {
    static constexpr int kXRowBytes    = G::kHidden / kA16KTile * kA16LimbTileBytes;
    static constexpr int kHRowBytes    = G::kIntermediate / kA16KTile * kA16LimbTileBytes;
    static constexpr int kHRowElements = kHRowBytes / 2;
    static_assert(kHRowBytes >= G::kIntermediate * 2 && kHRowBytes % 16 == 0 && kXRowBytes % 16 == 0);
};
static_assert(A16Planes<FlashNextExperts>::kXRowBytes == kA16XRowBytes &&
              A16Planes<FlashNextExperts>::kHRowBytes == kA16HRowBytes);

INFERNIX_WIDE_HD constexpr int a16_x_row_bytes(const ExpertShape& shape) {
    return shape.hidden / kA16KTile * kA16LimbTileBytes;
}
INFERNIX_WIDE_HD constexpr int a16_h_row_bytes(const ExpertShape& shape) {
    return shape.intermediate / kA16KTile * kA16LimbTileBytes;
}

// Bytes of an NVFP4 record of `shape`: 3 H I / 256 units of 144 bytes (ExpertShape::record_bytes,
// readable in device code).
INFERNIX_WIDE_HD constexpr std::uint64_t nvfp4_record_bytes(const ExpertShape& shape) {
    return 3ULL * static_cast<std::uint64_t>(shape.hidden) * static_cast<std::uint64_t>(shape.intermediate) / 256ULL *
           kUnitBytes;
}
static_assert(nvfp4_record_bytes(kFlashNextShape) == kRecordBytes &&
              nvfp4_record_bytes(kQwen3_5_122BShape) == Qwen3_5_122BExperts::kRecordBytes);

// The narrow ring (nvfp4_pass.cu's narrow_ring_a16.cuh; Qwen3.5-122B-A10B design §8.6): calls of at most
// kRingColumns columns of an NVFP4 W4A16 bank at Qwen3.5-122B-A10B's geometry on the exact route run
// their narrow experts as one persistent pass over every job's gate/up and down tasks. Its workspace:
// every column's x and every entry's h in the dp4a layout (kA16ActBytes per 16 elements), two words
// per job and the passes' task counters.
inline constexpr int kRingColumns      = 64;
inline constexpr int kA16ActBytes      = 48;
inline constexpr int kRingCounterSlots = 5; // one per pass phase (moe_pass::PassPhase)
// The A4 residual routes keep the ring: it computes the narrow experts only, which are exact on
// every W4A16 route, and their wide experts take the residual GEMM beside it.
[[nodiscard]] inline bool ring_call(const ExpertShape& shape, ExpertActivation activation, WideA16 wide_a16,
                                    int columns) {
    return shape == kQwen3_5_122BShape && activation == ExpertActivation::kA16 &&
           (wide_a16 == WideA16::kExact || wide_a16 == WideA16::kA4Residual || wide_a16 == WideA16::kA4Residual3 ||
            wide_a16 == WideA16::kA4Residual3H2) &&
           columns <= kRingColumns;
}

// Whether a call of this bank's arithmetic exists at `shape`: every bank at Flash-Next's geometry but on the BF16
// prompt route; another registered geometry for NVFP4 W4A16 banks on the exact, A4 residual, lossless and 8-bit wide
// routes, and Qwen4-35B-A3B's (a4_shape) for NVFP4 W4A4 banks off the lossless route (the design reference's A4 inputs
// are qualified at Flash-Next's geometry only); Qwen4-35B-A3B's (fp8_shape) for block-FP8 banks (`fp8`) on the exact,
// lossless and MXFP8 wide routes (kA8, kFp8Pair, kFp8Pair2H1); the BF16 prompt route for NVFP4 W4A16 banks at its own geometries (b16_shape). `ggml` is a GGUF
// bank, at Flash-Next's geometry only.
INFERNIX_WIDE_HD constexpr bool fp8_pair_route(WideA16 route) { return route == WideA16::kFp8Pair || route == WideA16::kFp8Pair2H1; }
[[nodiscard]] inline bool shape_supported(const ExpertShape& shape, ExpertActivation activation, WideA16 wide_a16,
                                          bool ggml, bool fp8) {
    if (wide_a16 == WideA16::kBf16) { return b16_shape(shape) && activation == ExpertActivation::kA16 && !ggml && !fp8; }
    if (fp8_pair_route(wide_a16) && (!fp8 || activation != ExpertActivation::kA16)) { return false; }
    if (shape == kFlashNextShape) { return true; }
    if (fp8) {
        return fp8_shape(shape) && activation == ExpertActivation::kA16 &&
               (wide_a16 == WideA16::kExact || wide_a16 == WideA16::kLossless || wide_a16 == WideA16::kA8 ||
                fp8_pair_route(wide_a16));
    }
    if (!registered_shape(shape) || ggml) { return false; }
    if (activation == ExpertActivation::kA4) { return a4_shape(shape) && wide_a16 != WideA16::kLossless; }
    return wide_a16 == WideA16::kExact || wide_a16 == WideA16::kA4Residual || wide_a16 == WideA16::kA4Residual3 ||
           wide_a16 == WideA16::kA4Residual3H2 ||
           wide_a16 == WideA16::kLossless || wide_a16 == WideA16::kA8;
}

// Whether a call of an MXFP4 bank (Mistral 5; nvfp4_pass.cu's narrow_mxfp4.cuh) exists: its ungated records at
// kMistral5Shape on the A16, BF16, MXFP8 or MXFP4 activation or lossless tile routes.
[[nodiscard]] inline bool mxfp4_call_supported(const ExpertShape& shape, ExpertActivation activation, WideA16 wide_a16) {
    if (shape != kMistral5Shape) { return false; }
    if (activation == ExpertActivation::kA4) { return wide_a16 == WideA16::kExact; }
    return activation == ExpertActivation::kA16 &&
           (wide_a16 == WideA16::kExact || wide_a16 == WideA16::kBf16 || wide_a16 == WideA16::kBf16Wide || wide_a16 == WideA16::kA8 ||
            wide_a16 == WideA16::kLossless);
}

// A block-FP8 bank's MXFP8 wide routes (tile_pass.cu's fp8_expert_a8.cuh): its wide jobs read every token's x and
// write every wide entry's h as MXFP8 terms per 32 values (fp8_a8_terms(route) for x, fp8_a8_h_terms(route) for h), each term K E4M3 codes then K / 32
// UE8M0 words, padded to 16 bytes: one under WideA16::kA8 (--a8-activations: an E4M3 code per value, the 8-bit
// class), two under WideA16::kFp8Pair (expert-fp8-pair: the second term encodes what the first left). The workspace
// sizes kFp8A8MaxTerms terms: x in the x term plane (a token's terms fp8_a8_x_row_bytes apart; its exact x limbs,
// which the narrow jobs read, stay in x_limbs) and h inside the entry's h row.
inline constexpr int kFp8A8MaxTerms = 2;
INFERNIX_WIDE_HD constexpr bool fp8_a8_route(WideA16 route) { return route == WideA16::kA8 || fp8_pair_route(route); }
INFERNIX_WIDE_HD constexpr int fp8_a8_terms(WideA16 route) { return fp8_pair_route(route) ? 2 : 1; }
INFERNIX_WIDE_HD constexpr int fp8_a8_h_terms(WideA16 route) { return route == WideA16::kFp8Pair ? 2 : 1; }
INFERNIX_WIDE_HD constexpr int fp8_a8_term_bytes(int k) { return (k + k / 32 + 15) / 16 * 16; }
INFERNIX_WIDE_HD constexpr int fp8_a8_x_row_bytes(int hidden) { return kFp8A8MaxTerms * fp8_a8_term_bytes(hidden); }

// The x column of a call's dispatch entry: routed entries are t * top_k + slot, a shared job's
// (MoeDispatch::shared_first) shared_first + t.
INFERNIX_WIDE_HD constexpr int entry_column(int entry, int top_k, int shared_first) {
    return entry >= shared_first ? entry - shared_first : entry / top_k;
}

// The 16-element A4 block b of a plane row is stored at block position plane_block(b): within each
// group of four blocks (one 64-wide MMA K step) the middle two are swapped, so that the record's
// 144-byte units read for one K step fall in distinct shared-memory banks. Its eight code bytes
// pair elements j and j + 4 of each half block (byte i: code[8(i/4) + i%4] | code[8(i/4) + 4 + i%4]
// << 4), the order in which the record's row-group nibbles enter an MMA register.
INFERNIX_WIDE_HD constexpr int plane_block(int b) { return (b & ~3) | ((b & 1) << 1) | ((b & 2) >> 1); }

// A4 residual planes of W4A16 experts (WideA16::kA4Residual: two terms per x and h row; kA4Residual3:
// three): a row holds its first term's A4 row (the W4A4 plane layout above: codes in plane_block
// order, then one E4M3 scale byte per 16-element block), then each further term's, all scaled by one
// FP32 row scale. Two terms per side gave 33-35 % at 32K-64K prefill on recipe C; three, about a
// quarter of their error, 26-27 % (design §19.3.23).
inline constexpr int kMaxResidualTerms = 3;

// The term rows of an expert geometry G (w4a4_expert.h). An x term row is kXCodeBytes code bytes then
// kXScaleBytes scale bytes; an h term row kHCodeBytes code bytes then a scale map of whole 16-byte TMA
// boxes, kHTermStride apart. Flash-Next's h terms keep its narrow h block row stride (kHRowStride), the
// layout its qualified kernels were timed with; another geometry packs them (Qwen3.5-122B-A10B: 576
// bytes, 512 code bytes and 64 scale bytes).
template <class G>
struct A4Planes {
    static constexpr int kXCodeBytes     = G::kHidden / 2;
    static constexpr int kXScaleBytes    = G::kHidden / 16;
    static constexpr int kXRowBytes      = kXCodeBytes + kXScaleBytes;
    static constexpr int kHCodeBytes     = G::kIntermediate / 2;
    static constexpr int kHScaleBytes    = G::kIntermediate / 16;
    static constexpr int kHScaleMapBytes = (kHScaleBytes + 15) / 16 * 16;
    static constexpr int kHTermStride    = G::kHidden == kHidden && G::kIntermediate == kIntermediate
                                               ? kHRowStride
                                               : (kHCodeBytes + kHScaleMapBytes + 15) / 16 * 16;
    static INFERNIX_WIDE_HD constexpr int x_terms_row_bytes(int terms) { return terms * kXRowBytes; }
    static INFERNIX_WIDE_HD constexpr int h_terms_row_bytes(int terms) { return terms * kHTermStride; }
    static_assert(kXRowBytes % 16 == 0 && kXCodeBytes % 16 == 0 && kHCodeBytes % 16 == 0, "TMA needs 16-byte rows");
    static_assert(kHTermStride % 16 == 0 && kHTermStride >= kHCodeBytes + kHScaleMapBytes);
    static_assert(G::kHidden % 128 == 0 && G::kIntermediate % 128 == 0, "whole 128-element K tiles");
};
static_assert(A4Planes<FlashNextExperts>::kXRowBytes == kXRowBytes &&
              A4Planes<FlashNextExperts>::kHTermStride == kHRowStride &&
              A4Planes<FlashNextExperts>::kHScaleMapBytes == kHScaleMapBytes);
static_assert(A4Planes<Qwen3_5_122BExperts>::kXRowBytes == 1728 && A4Planes<Qwen3_5_122BExperts>::kHTermStride == 576);

// The W4A4 route's planes at geometry G (a4_shape: Flash-Next's and Qwen4-35B-A3B's): an entry's A4(x) row in the
// workspace's x plane (A4Planes<G>'s first term row: codes, then one scale byte per block; the tensor-core narrow
// kernels' encoded rows take the same bytes in their own order), and its A4(h) row, which reuses the entry's narrow h
// block row (G::kHBlocks blocks, so narrow and wide entries of one call never overlap). Flash-Next's are the constants
// above.
template <class G>
struct W4A4Planes {
    static constexpr int kXRowBytes  = A4Planes<G>::kXRowBytes;
    static constexpr int kHRowStride = G::kHBlocks * static_cast<int>(sizeof(canon::A4Block));
    static_assert(kHRowStride % 16 == 0 && kHRowStride >= A4Planes<G>::kHCodeBytes + A4Planes<G>::kHScaleMapBytes,
                  "an entry's A4(h) row fits its h block row in whole TMA boxes");
};
static_assert(W4A4Planes<FlashNextExperts>::kXRowBytes == kXRowBytes &&
              W4A4Planes<FlashNextExperts>::kHRowStride == kHRowStride);
static_assert(W4A4Planes<Qwen4_35BExperts>::kXRowBytes == 1152 && W4A4Planes<Qwen4_35BExperts>::kHRowStride == 896);

// The term row bytes of a bank's geometry (registered_shape), for the workspace layout.
[[nodiscard]] inline int x_terms_row_bytes(const ExpertShape& shape, int terms) {
    return with_expert_geometry(shape, [&]<class G>() { return A4Planes<G>::x_terms_row_bytes(terms); });
}
[[nodiscard]] inline int h_terms_row_bytes(const ExpertShape& shape, int terms) {
    return with_expert_geometry(shape, [&]<class G>() { return A4Planes<G>::h_terms_row_bytes(terms); });
}

// The x and h term counts of an A4 residual route (kA4Residual two each, kA4Residual3 three each, kA4Residual3H2
// three x and two h);
// {0, 0} for another route.
struct ResidualTerms {
    int x = 0, h = 0;
};
[[nodiscard]] ResidualTerms residual_terms(WideA16 route);

// GGUF banks' kGgmlBf16 route (ggml_expert.cuh): calls of at least kGgmlStageDecodeMinColumns columns
// run their wide jobs on the BF16 stage-decode tiles (each K stage's GGUF codes decoded into shared
// memory; no workspace of their own), narrower calls on the exact tiles. RTX 5090, IQ3_S prefill
// against the exact tiles below 14,336 columns and the decoded BF16 planes (removed 2026-10-28) from
// there: pp512 +5.6 %, pp2048 +4.8 %, pp4096 1.13x, pp8192 +11.6 %, pp12288 +26.7 %, pp16384 +14.6 %,
// pp32768 and pp65536 +9.1 % (pp1024 +1.8 %, two of three pairs; design §19.3.29). Narrower calls were
// not timed.
inline constexpr int kGgmlStageDecodeMinColumns = 512;

// The words of a call's job lines (pass_common.cuh): a head, and a line a job in two orders.
INFERNIX_WIDE_HD constexpr std::size_t job_line_words(std::size_t max_jobs) { return 4 * (1 + 2 * max_jobs); }

// The layout of moe_experts' workspace, the single place that defines it. The bookkeeping comes
// first, so its offsets depend only on max_jobs and entries; the activation planes follow.
struct ExpertsWorkspace {
    const std::uint8_t** job_records; // [max_jobs]
    std::int32_t* cpu_flags;      // [max_jobs]
    void* cpu_call;               // kCpuCallBytes
    std::int32_t* tiles;          // [max_tiles][2]: (job, first column)
    std::int32_t* pass_tiles;     // [max_jobs + 2]
    // W4A4
    canon::A4Block* h_blocks;     // [entries][shape.h_blocks()]; wide entries hold their A4(h) row here
    std::uint8_t* x_plane;        // [entries][W4A4Planes<G>::kXRowBytes] at the bank's geometry G
    // W4A16
    std::uint8_t* x_limbs;        // [columns][a16_x_row_bytes(shape)]: every token's x limbs (wide calls), or its
                                  // A8 codes on the 8-bit route (a8_x_rows), or its A16Act blocks for the NVFP4
                                  // row-pair narrow kernels (nvfp4_pass.cu's narrow_rows_a16.cuh)
    std::uint8_t* h_rows; // [entries][a16_h_row_bytes(shape)]: BF16 h, rewritten as limbs for wide
                          // entries; kBf16: BF16 [entries][shape.intermediate], at Nano's geometry
                          // in records of two terms (kPairRecordBytes)
    std::uint8_t* narrow_h;       // kBf16Wide: [max_jobs][kMixedExactColumns][a16_h_row_bytes(shape)], h_rows of its exact jobs; h_emax alike
    std::int32_t* x_emax;         // [columns]: column exponent of each token's x
    std::int32_t* h_emax;         // [entries]: column exponent of each wide entry's h (and each narrow entry's on
                                  // a GGUF bank's tensor-core route)
    std::uint32_t* job_ctas;      // [max_jobs]: a GGUF bank's narrow gate/up CTAs finished per job (the last one
                                  // encodes the job's h), or the NVFP4 row-pair kernels' h elements stored per job,
                                  // or a W4A4 call's tensor-core narrow gate/up CTAs per job (calls of at most
                                  // kMaxColumns columns);
                                  // cleared by the call's x encoder
    std::uint32_t* job_lines;     // [job_line_words(max_jobs)]: an MXFP4 bank's job lines (pass_common.cuh)
    // W4A16, A4 residual (h_rows holds the BF16 h; x_emax and h_emax serve a ring call's narrow experts)
    std::uint8_t* x_terms_plane;  // [entries][x_terms_row_bytes(shape, x terms)]; the 8-bit route's A8 codes (a8_x_rows);
                                  // a block-FP8 bank's MXFP8 wide call: [columns][fp8_a8_x_row_bytes(hidden)] MXFP8 x
    float* x_row_scale;           // [columns]
    std::int32_t* x_slot_entries; // [entries]: the entry of each dispatch value (column * top_k + slot, then
                                  // shared_first + column): the x terms' rows a column writes; a Qwen4-35B-A3B W4A4
                                  // call's per-column A4(x) rows likewise
    float* x_slot_scales;         // [entries]: with them, the gate input scale of each dispatch value's expert
    std::uint8_t* h_terms_plane;  // [entries][h_terms_row_bytes(shape, h terms)]
    float* h_row_scale;           // [entries]
    // kLossless: lossless_experts_bytes(shape, max_jobs, entries) (moe_layer.cu's lossless_expert.cuh)
    std::uint8_t* lossless;
    // The narrow ring (ring_call; else null): x_acts [columns][shape.hidden / 16] and h_acts
    // [entries][shape.intermediate / 16] blocks of kA16ActBytes, ring_done and ring_ready [max_jobs]
    // (each job's gate/up tasks finished, 1 once its h is encoded; ring_ready follows ring_done) and
    // ring_counters [kRingCounterSlots][2] (next task, CTAs finished).
    std::uint8_t* x_acts;
    std::uint8_t* h_acts;
    std::uint32_t* ring_done;
    std::uint32_t* ring_ready;
    std::uint32_t* ring_counters;
    // Set by moe_experts (not carved): the wide route's prepare encoded every entry's A4(x) row (Call::x_all_entries).
    bool x_entries_encoded = false;
};

// The 8-bit activation route of NVFP4 W4A16 banks (NarrowA16::kA8; ops/offloaded_sparse_moe/nvfp4_a8.h): its calls
// (at most 128 columns) take neither the wide route nor the narrow ring, so its encoded x reuses their x region:
// every token's ggml::a8 codes then slice scales (column_words(hidden, false) words), a8_x_row_bytes apart, in the
// x limbs (the exact wide route's workspace: a16_x_row_bytes per token) or, under the A4 residual wide routes, in
// the x term plane (two or three term rows per entry and at least one entry per token; two term rows are exactly
// one A8 row). Its h is the BF16 h rows'. A wider call under WideA16::kA8 (whose workspace is kExact's) reads the
// same x rows in both its narrow kernels and its 8-bit wide GEMM, and rewrites a wide entry's h row in place as
// its A8 codes then slice scales (a8_x_row_bytes(I-wide) bytes at most).
INFERNIX_WIDE_HD constexpr int a8_x_row_bytes(const ExpertShape& shape) { return shape.hidden / 32 * 9 * 4; }
[[nodiscard]] inline std::uint8_t* a8_x_rows(const ExpertsWorkspace& workspace) {
    return workspace.x_limbs != nullptr ? workspace.x_limbs : workspace.x_terms_plane;
}
static_assert(a8_x_row_bytes(kFlashNextShape) <= A16Planes<FlashNextExperts>::kXRowBytes &&
                  a8_x_row_bytes(kFlashNextShape) == A4Planes<FlashNextExperts>::x_terms_row_bytes(2) &&
                  a8_x_row_bytes(kQwen3_5_122BShape) <= A16Planes<Qwen3_5_122BExperts>::kXRowBytes &&
                  a8_x_row_bytes(kQwen3_5_122BShape) == A4Planes<Qwen3_5_122BExperts>::x_terms_row_bytes(2),
              "a call's A8 x rows fit the x region of either wide route's workspace");

// kLossless's region: per-job counts, the tile plan, records and column maps of every tile, and one
// column chunk's gate/up and h planes with the projections' workspace, at the bank's geometry.
inline constexpr int kLosslessChunkColumns = 2048;
[[nodiscard]] std::size_t lossless_experts_bytes(const ExpertShape& shape, std::int32_t max_jobs, std::int32_t entries,
                                                 std::int32_t columns);

// Bytes of a call's CPU bookkeeping (pass_common.cuh's CpuCall: two words and kMaxCpuJobs job indices).
inline constexpr std::size_t kCpuCallBytes = 2304; // 2 words + 512 indices, rounded to 256

[[nodiscard]] std::int32_t max_tiles(std::int32_t max_jobs, std::int32_t entries);

// The BF16 prompt route's work tiles (WideA16::kBf16): kB16NarrowTileColumns columns (calls of at most
// kB16NarrowCallColumns columns) or kTileColumns of one job each, two CTAs an SM or one. A column's bits are the same in
// either (one FP32 chain per output over K in order), so the choice is free.
inline constexpr int kB16NarrowTileColumns = 16;
inline constexpr int kB16NarrowCallColumns = 256;
[[nodiscard]] constexpr int b16_tile_columns(int columns) {
    return columns <= kB16NarrowCallColumns ? kB16NarrowTileColumns : kTileColumns;
}
[[nodiscard]] std::int32_t b16_max_tiles(std::int32_t max_jobs, std::int32_t entries);
// Nano's BF16 activations as two MXFP8 terms (mxfp4_b16.cu): records of 64 values, their first
// terms' codes, the second terms' and four UE8M0 words (the two groups' first scales, then their
// second ones), padded to 16 bytes.
inline constexpr int kPairValues = 64, kPairRecordBytes = 2 * kPairValues + 16;
// The narrow W4A16 jobs (at most kMaxColumns columns each) of calls of at most kA16NmmaCallColumns columns at
// Flash-Next's geometry take the tensor-core narrow kernels (moe_layer.cu's a16_nmma_call), so the workspace holds
// the call's x limbs, exponents and per-job gate/up CTA counts under the A4 residual wide routes too (the exact wide
// route's workspace has them already); the wider jobs keep the wide route, a wider call's narrow jobs the dp4a
// kernels. Decode and verification calls (up to 64 columns) and prefill calls up to 4,096 columns take them since
// 2026-11-03 (FP4-Local's default route, op bench with every record in frames, the moe_experts call against the dp4a
// narrow jobs, same hashes: 128 columns 0.52x, 256 0.44x, 512 0.43x, 1,024 0.55x, 2,048 0.95x, 4,096 0.99x; end to
// end level at pp256-pp16384, where prefill waits on the expert stream). Wider calls (the layer walk's MoE groups of
// up to 32,768 columns) have almost no narrow jobs, and encoding all their tokens' x limbs cost pp32768 -0.2 % and
// pp65536 -0.4 %.
inline constexpr int kA16NmmaCallColumns = 4096;
INFERNIX_WIDE_HD constexpr bool a16_nmma_columns(int columns) { return columns <= kA16NmmaCallColumns; }
// W4A4 calls of at most kMaxColumns columns (a4_shape) hold the per-job gate/up CTA counts (job_ctas)
// beside the A4 planes for the tensor-core narrow kernels' per-job waits (candidates ZK-04).
// `columns` is the call's T (entries = top_k * T); the activation and W4A16 wide route select the planes.
// `shape` is the bank's geometry (MoeExpertSource::shape; shape_supported).
[[nodiscard]] std::size_t experts_workspace_bytes(const ExpertShape& shape, std::int32_t max_jobs, std::int32_t entries,
                                                  std::int32_t columns, ExpertActivation activation, WideA16 wide_a16);
[[nodiscard]] ExpertsWorkspace carve_experts_workspace(void* base, const ExpertShape& shape, std::int32_t max_jobs,
                                                       std::int32_t entries, std::int32_t columns,
                                                       ExpertActivation activation, WideA16 wide_a16);

// Calls of at least this many columns per expert on average (Call::mean_job_columns) run the W4A4 and
// A4-residual grouped GEMMs on WarpTile64 schedules (the same bits), narrower ones on the 32-token warp
// tiles. FP4-Local prefill with every call on WarpTile64 measured 1.0001x at pp4096, 0.9985x at pp16384
// (~320 columns per expert) and 1.0127x at pp32768 (~640); Ornith (~256 at pp8192) flat (2026-10-28).
inline constexpr std::int32_t kWarpTile64MinColumns = 512;

// Device and host state of one moe_experts call's wide route; a plain value, valid until the call's
// workspace is released. `descriptors` points to the call's staged TMA descriptors (W4A4 only).
struct Call {
    MoeDispatch dispatch;
    ExpertShape shape; // the bank's geometry (MoeExpertSource::shape)
    const ExpertScales* scales                = nullptr;
    const std::uint8_t* const* job_records    = nullptr;
    const std::int32_t* tiles                 = nullptr;
    // [passes + 1] each pass's first tile; then, for a schedule with kDynamicTiles, [2] the work tiles handed out so far of the call's gate/up
    // and down launches, zeroed before them.
    const std::int32_t* pass_tiles            = nullptr;
    std::uint8_t* h_plane                     = nullptr;
    std::uint16_t* outputs                    = nullptr; // BF16 [H, entries]
    const void* descriptors                   = nullptr;
    std::int32_t passes                       = 0;
    std::int32_t mean_job_columns             = 0; // routed entries / routed jobs (kWarpTile64MinColumns' rule)
    // W4A4: prepare wrote every dispatched entry's A4(x) row (narrow entries' too: the per-column encode), so the FP4
    // narrow kernels need no encode of their own in this call.
    bool x_all_entries                        = false;
    // Every job takes the wide route (prepare's all_jobs): the call's narrow kernels have nothing to compute.
    bool all_jobs                             = false;
    bool a16                                  = false;
    // W4A16 (wide_expert_a16.cuh)
    const std::uint8_t* x_limbs = nullptr; // [T][kA16XRowBytes]
    std::uint8_t* h_rows        = nullptr; // [entries][kA16HRowBytes]
    const std::int32_t* x_emax  = nullptr; // [T]
    std::int32_t* h_emax        = nullptr; // [entries]
    std::int32_t top_k          = 0;
    // W4A16 on 8-bit activations (WideA16::kA8; wide_expert_a8.cuh): x_limbs then holds every token's A8 codes
    // (a8_x_rows, encoded by moe_experts), and h_rows a wide entry's A8 h codes once encode_h_a8 has run.
    bool a8 = false;
    // W4A16 A4 residual (descriptors then name every term's plane)
    bool a4_residual                = false;
    ResidualTerms terms;
    const float* x_row_scale        = nullptr; // [T]
    std::uint8_t* h_terms_plane     = nullptr; // [entries][h_terms_row_bytes(shape, terms.h)]
    float* h_row_scale              = nullptr; // [entries]
    // The BF16 prompt route (WideA16::kBf16; wide_expert_b16.cu): every job's tiles of b16_tile_columns columns, x as
    // given (BF16 [T][H]) and h_rows then BF16 [entries][I].
    bool b16                   = false;
    const std::uint16_t* x_bf16 = nullptr;
    std::int32_t tile_columns  = kTileColumns;
    ExpertLoraHook lora; // MoeExpertSource::lora
};

// Plans the call's wide work tiles in passes of `pass_jobs` jobs (the passes moe_experts stages),
// quantizes x for every wide entry and stages the TMA descriptors (W4A4), or encodes every token's
// x limbs (W4A16; `x_limbs_encoded`: the tensor-core narrow kernels' prepare already did, in the same
// encoding). `all_jobs` (Qwen4-35B-A3B's W4A4 calls with a4_shared_input, whose FP4 narrow kernels compute the wide
// route's bits): every job's tiles, whatever its column count, so the call runs no narrow kernel. Enqueued on `stream`.
[[nodiscard]] Call prepare(const Tensor& x, const MoeDispatch& dispatch, const MoeExpertSource& source,
                           std::int32_t top_k, std::int32_t max_jobs, std::int32_t pass_jobs,
                           const ExpertsWorkspace& workspace, Tensor& outputs, cudaStream_t stream,
                           bool x_limbs_encoded = false, bool all_jobs = false);

// Computes the wide experts among the jobs of `pass`, whose records job_records holds by then:
// the gate/up GEMM with SwiGLU and the encoding of h (A4, or the W4A16 limbs), then the down GEMM
// into `outputs`.
void run_pass(const Call& call, std::int32_t pass, cudaStream_t stream);

// run_pass of the BF16 prompt route (Call::b16): every job of the pass, gate/up with SwiGLU into the BF16 h rows, then
// down into `outputs` (wide_expert_b16.cu).
void run_pass_b16(const Call& call, std::int32_t pass, cudaStream_t stream);

} // namespace wide
} // namespace infernix::ops::offloaded_moe

#undef INFERNIX_WIDE_HD
