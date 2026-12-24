#pragma once

#include "core/arena.h"
#include "core/tensor.h"

#include <cuda_runtime.h>

#include <array>
#include <cstddef>
#include <cstdint>

namespace infernix::ops {

/**
 * LoRA adapters (runtime, exact): a projection W x becomes W x + s * B (A x). Two pieces implement it.
 *
 * 1. lora_shrink computes U = A x for every adapter that reads the same input, stacked: A is BF16 [R, K] (R the sum
 *    of the stacked adapters' padded ranks), x BF16 [K, T], U BF16 [R, T].
 * 2. The adapted projection Op takes a LoraAddend and adds s * B U to each output element in FP32 before its BF16
 *    rounding, so each output keeps the Op's one rounding boundary: to gate and up before the SwiGLU; for a single
 *    value, to the value the kernel hands its epilogue where that value is exactly rounded (an accumulator, an
 *    explicitly rounded product), or to the epilogue's FP32 result (after the residual's add) where the kernel hands it
 *    a product the add may fuse into one FMA. The kernel's own arithmetic is then the no-adapter kernel's: B = 0 gives
 *    its bits. The kernels of one column-invariant route take the term in the same place. Two sites run other routes
 *    when adapted, so B = 0 gives those routes' bits rather than the unadapted model's: a Gated DeltaNet projection's
 *    decode and verification (the materialized projection, then the convolution) and an adapted Gated DeltaNet control
 *    (the input norm alone, then gdn_gating_proj's LoRA form over the BF16 h).
 *
 * Canonical arithmetic (every kernel and route computes exactly this, so the adapted model keeps the request
 * invariance of the routes that promise it):
 *
 * - Shrink: K is cut into chunks of kLoraShrinkChunk values and groups of kLoraShrinkGroup chunks (the last group holds
 *   fewer when K is not a multiple of a group's values). A chunk's partial is a chain of BF16 m16n8k16 MMA k-steps over
 *   its values in ascending k, from +0, accumulating in FP32. A group's sum adds its chunk partials in ascending order
 *   (FP32, round to nearest, starting from the first partial); U's FP32 value adds the group sums likewise; U = bf16_rn
 *   of it.
 * - Addend: for output row n of segment s and column t, c = a chain of BF16 m16n8k16 MMA k-steps over j in ascending
 *   order (rank / 16 steps, from +0) of B[n, j] * U[u_s + j, t]; the value v it is added to (2. above) becomes
 *   fl32(v + fl32(c * scale_s)), each operation rounded separately (never contracted into an FMA).
 *
 * The MMA element arithmetic is assumed independent of the element's position in its fragment and of the operand
 * roles (rows as M or as N); tests/ops/lora_mma_position_test checks it on the device.
 */
inline constexpr std::int32_t kLoraShrinkChunk = 256;
inline constexpr std::int32_t kLoraShrinkGroup = 4; // chunks (1024 values)
inline constexpr std::int32_t kLoraMaxRank     = 128; // padded rank of one adapter (a multiple of 16)
// The widest adapter (padded rank) a projection takes after its BF16 rounding in its own epilogue
// (linear_lora_rounded, gdn_input_proj_lora_rounded, gdn_input_proj_conv_prefill's `lora`); a wider one's caller runs
// the projection and lora_term_add. The epilogue's wide instances were slower than that pass (Qwen4-35B-A3B Dense8,
// every module, infernix_bench -pg 2048,128, C=1, RTX 5090, 2026-12-10, prefill: rank 96 2.0 % and 128 3.5 % slower,
// rank 32 1.9 % and 64 0.6 % faster), so only the narrow ones are built.
inline constexpr std::int32_t kLoraRoundedMaxRank = 64;

// A gated shrink writes positive BF16 zero for inactive columns (but for LoraAlwaysRows). slots[t / width] maps a
// compact verification column to its persistent lane. Both arrays are device-resident.
struct LoraLaneMask {
    const std::uint8_t* enabled = nullptr;
    const std::int32_t* slots = nullptr;
    std::int32_t width = 0;
};

// The rows of a gated shrink that every column takes, active or not: an always-on adapter's, where a site joins it with a gated one. A site's modules stand in
// order, `module_rows` rows each (0: the site is one module), and module i's first always[i] rows are the always-on adapter's.
struct LoraAlwaysRows {
    std::int32_t module_rows = 0;
    std::int32_t always[4]{};
};

// A's rows for one input site: BF16 [rows, k] row-major (k fastest).
struct LoraShrinkWeight {
    const void* a      = nullptr;
    std::int32_t rows  = 0; // a multiple of 16
    std::int32_t k     = 0; // a multiple of kLoraShrinkChunk, at most 24 groups; a partial group takes the split schedule
    LoraLaneMask lanes{};
    LoraAlwaysRows always{}; // with `lanes`
};

/**
 * U = A x under the canonical arithmetic above. x is BF16 [k, T] (any T >= 1), or [w, T] with w a multiple of 16 and k its
 * next multiple of kLoraShrinkChunk, at most 1024: x's values past w then count as zero, and nothing reads them (A's columns
 * there are the caller's padding). u is BF16 [rows, T]; neither may overlap
 * A. The oracle is the represented BF16 A and x in FP64, compared under an FP32-accumulation criterion; equality of the
 * canonical bits across T and column positions is checked separately. No workspace; the Op has no persistent state.
 */
void lora_shrink(const Tensor& x, const LoraShrinkWeight& a, Tensor& u, cudaStream_t stream);

// One row range of an adapted parent: rows [previous segment's end, row_end) take U rows [u_offset, u_offset + rank)
// and `scale`; u_offset < 0 marks rows the adapter does not target (no term is added to them).
struct LoraSegment {
    std::int32_t row_end  = 0;
    std::int32_t u_offset = -1;
    float scale           = 0.0F;
};

/**
 * The low-rank term of one adapted parent weight. B is BF16 [parent rows, rank] row-major (rank fastest), in the
 * parent's physical row order; U is the lora_shrink output of the parent's input (BF16 [u rows, T], the Op's T).
 * Segments cover the parent's rows in order, at most four; every segment boundary is a multiple of 16 (an Op that adds
 * the term a row at a time, projection_fp32, takes any boundary: the router's 256 expert rows and its score row).
 *
 * A two-part B (split > 0, a multiple of 16 below rank) holds B's columns [0, split) in `b` ([parent rows, split]) and
 * [split, rank) in `b2` ([parent rows, rank - split]), so one part can be shared by several terms (a loop adapter's
 * per-visit updates beside a LoRA adapter's columns, the same on every visit). The term is the same chain over the same
 * values: the same bits as B in one array. It runs instances of its own; split 0 runs the others unchanged.
 */
struct LoraAddend {
    const void* b      = nullptr;
    std::int32_t rank  = 0; // padded to a multiple of 16, at most kLoraMaxRank
    const void* u      = nullptr;
    std::int32_t u_rows = 0; // U's rows (its column stride)
    std::int32_t segments = 0;
    std::array<LoraSegment, 4> segment{};
    const void* b2     = nullptr;
    std::int32_t split = 0;

    [[nodiscard]] bool present() const noexcept { return b != nullptr; }
};

// An adapted input of an Op that computes the input itself (the fused-norm projections): its stacked A for the shrink
// and the parent's term, whose `u` the Op sets to the U it computes (u_rows = a.rows).
struct LoraSite {
    LoraShrinkWeight a;
    LoraAddend addend;
};

// Throws std::invalid_argument when `addend` does not describe a term for a parent of `parent_rows` rows over a U of T
// columns (rank, segments, pointers, U shape). `row_step`: the Op's segment boundary granularity (16; 1 for an Op that
// adds the term a row at a time).
void validate_lora_addend(const LoraAddend& addend, std::int32_t parent_rows, std::int32_t tokens,
                          std::int32_t row_step = 16);

// The term for a call over U's columns from `first_column` (a launcher that splits its columns into separate calls).
[[nodiscard]] inline LoraAddend lora_columns_from(const LoraAddend& addend, std::int32_t first_column) {
    LoraAddend out = addend;
    out.u = static_cast<const std::uint16_t*>(addend.u) + static_cast<std::int64_t>(first_column) * addend.u_rows;
    return out;
}

// The term of a parent made of `addend`'s rows [first_row, first_row + rows) (each part of a two-parent projection):
// B (both parts of a two-part B) starts at first_row and the segments are clipped to the range and shifted.
[[nodiscard]] LoraAddend lora_row_range(const LoraAddend& addend, std::int32_t first_row, std::int32_t rows);

} // namespace infernix::ops
