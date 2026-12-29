#pragma once

// CPU narrow route of offloaded_sparse_moe for experts stored without activation scales: one routed
// expert (Qwen3.8-Flash-Next's or Qwen3.5-122B-A10B's geometry, ExpertShape) computed in place from
// its `nvfp4_expert_rg16_v1` host record with
// the canonical W4A16 arithmetic of docs/maintainer/qwen3_8-flash-next-design.md §16.2.1. Every ISA
// variant returns the same bits, and so does the GPU narrow route.
//
// The record layout, ISA selection and per-expert scalars are those of the W4A4 route
// (w4a4_expert.h). An A16 expert's ExpertScales carry no input scales (zero) and its alpha_* words
// are the record's multipliers m = fl32(1 / weight global scale).

#include "ops/common/canonical_math.h"
#include "ops/offloaded_sparse_moe/cpu/w4a4_expert.h"

#include <cstdint>

namespace infernix::ops::offloaded_moe {

// One 16-element block of a column as the CPU kernels read it, in two cache lines, each a form of its X
// (canon::a16_value, |X| < 2^21). Line 1, every block: X's canonical limbs (canon::A16Block's form),
// X = lo + 256 mid + 65536 hi, lo and mid unsigned bytes, hi = X >> 16 a signed byte: three byte dot products
// a weight quad. Line 0, a narrow block's: where the block's X share a power of two 2^shift that leaves every
// Y = X / 2^shift within [-32767, 32767] (an all-zero block: shift 0), Y = nlo + 256 nmid (nlo the unsigned
// low byte, nmid the signed high byte): two dot products a quad, and the block's int32 sum P_Y shifts by
// `shift` (P = P_Y * 2^shift, exact: |P| < 2^29). An element's X has at most 8 significant bits, so a block is
// narrow when its nonzero elements span about 7 binades or fewer. A column carries one narrow flag a block
// beside its blocks (encode_a16): a call takes block b's narrow form when every column's flag is set, and a
// kernel reads only the line of the form it takes. The bias words are 12 x the high limbs' sums (the biased
// codes' correction, design §16.2.1).
struct alignas(64) A16CpuBlock {
    // Line 0: the narrow form (a narrow block's; unwritten otherwise).
    std::uint8_t nlo[16];
    std::int8_t nmid[16];
    std::int32_t narrow_bias; // 12 * sum of nmid
    std::int32_t shift;
    // Line 1: the canonical limbs.
    alignas(64) std::uint8_t lo[16];
    std::uint8_t mid[16];
    std::int8_t hi[16];
    std::int32_t wide_bias; // 12 * sum of hi
};
static_assert(sizeof(A16CpuBlock) == 128);

// The X of element j of an encoded block (from its canonical limbs).
inline std::int32_t a16_cpu_x(const A16CpuBlock& b, int j) {
    return static_cast<std::int32_t>(b.lo[j]) + 256 * static_cast<std::int32_t>(b.mid[j]) +
           65536 * static_cast<std::int32_t>(b.hi[j]);
}

// The block of 16 BF16 elements of a column with exponent emax (canon::a16_value's X, in the form above);
// `narrow` receives its narrow flag (1: line 0 holds the narrow form).
A16CpuBlock a16_cpu_block(const std::uint16_t* v_bf16, int emax, std::uint8_t& narrow);

// Encodes a BF16 column of `n` (a multiple of 16) elements, all of whose blocks are encoded with
// one exponent, into n / 16 blocks and their narrow flags. Both encoders accept
// a null flag pointer when only the canonical limbs and wide bias are read.
// Returns the column exponent
// (canon::a16_column_exponent of the whole column).
int encode_a16(const std::uint16_t* v, int n, A16CpuBlock* out, std::uint8_t* narrow);

// Encodes blocks [block_begin, block_end) of a column whose exponent is already known (out[b], narrow[b]).
void encode_a16_blocks(const std::uint16_t* v, int emax, int block_begin, int block_end, A16CpuBlock* out,
                       std::uint8_t* narrow);

// Exact int64 row sums S[row][col] for row groups [rg_begin, rg_end) of a matrix (expanded or CSF) with
// matrix.blocks 16-element blocks per row; `acts[col]` points to matrix.blocks encoded blocks of column col and
// `narrow[col]` to their narrow flags. `out` has (rg_end - rg_begin) * 16 rows of `ncols` values. Both layouts,
// both forms of a block and every ISA give the same sums.
void rg16_row_sums_a16(CpuIsa isa, const Rg16Matrix& matrix, int rg_begin, int rg_end,
                       const A16CpuBlock* const* acts, const std::uint8_t* const* narrow, int ncols, std::int64_t* out,
                       int prefetch_bytes = kDefaultPrefetchBytes);

// Phase A for 16-intermediate units [unit_begin, unit_end) of an expert of `shape`: gate/up rows and
// SwiGLU. `x[col]` is the encoded x of column col (narrow flags x_narrow[col]) with exponent x_exp[col]; writes
// h[col][16 * unit + i] in BF16.
void gate_up_units_a16(CpuIsa isa, const ExpertShape& shape, const Rg16Record& record,
                       const ExpertScales& scales,
                       const A16CpuBlock* const* x, const std::uint8_t* const* x_narrow, const int* x_exp,
                       int ncols, int unit_begin,
                       int unit_end, std::uint16_t* const* h, int prefetch_bytes = kDefaultPrefetchBytes,
                       const CpuExpertTerms* terms = nullptr);

// Phase B for down row groups [rg_begin, rg_end): `h[col]` is the encoded h of column col (narrow flags
// h_narrow[col]) with exponent h_exp[col]; writes y[col][row] in BF16 for those rows.
void down_rows_a16(CpuIsa isa, const ExpertShape& shape, const Rg16Record& record,
                   const ExpertScales& scales,
                   const A16CpuBlock* const* h, const std::uint8_t* const* h_narrow, const int* h_exp, int ncols,
                   int rg_begin, int rg_end,
                   std::uint16_t* const* y, int prefetch_bytes = kDefaultPrefetchBytes);

// Whole expert on one thread: y[col][0..H) from x[col][0..H), both BF16, H = shape.hidden.
void expert_forward_a16(CpuIsa isa, const ExpertShape& shape, const Rg16Record& record,
                        const ExpertScales& scales, int ncols,
                        const std::uint16_t* const* x, std::uint16_t* const* y,
                        int prefetch_bytes = kDefaultPrefetchBytes);

} // namespace infernix::ops::offloaded_moe
