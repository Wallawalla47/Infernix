#pragma once

// CPU route of offloaded_sparse_moe for MXFP4 expert banks (mxfp4_expert_rg16_v1: Mistral 5's routed experts;
// docs/maintainer/mistral5_nano-design.md §9.8): one ungated expert computed in place from its host record with the
// exact arithmetic of ops/mxfp4/mxfp4_exact.h, so every ISA returns the GPU kernels' bits.
//
// The record of geometry `shape` (H = shape.hidden, the latent; I = shape.intermediate) holds the up matrix [I, H],
// then the down matrix [H, I], each as 16-row groups of K / 32 consecutive 272-byte units, one a 32-element block:
// byte 32 q + 4 i + kk holds element 4 q + kk of rows i (low nibble) and i + 8 (high nibble), byte 256 + r the scale
// word of row r (tools/artifact/codecs/mxfp4_expert.py). Columns arrive in the W4A16 CPU encoding (A16CpuBlock,
// w4a16_expert.h encode_a16): an MXFP4 block is two of its 16-element blocks. A block's flag byte holds its narrow flag
// (bit 0) and, from mxfp4_encode, one bit a zero quad: about half of the four-element groups the clamped ReLU² leaves
// are zero, and the down rows leave them out. Rows whose live scale words span at most 26 binades sum in int64 on the
// vector ISAs, wider ones in int128. Every ISA returns the same bits.

#include "ops/offloaded_sparse_moe/cpu/w4a16_expert.h"

#include <cstddef>
#include <cstdint>

namespace infernix::ops::offloaded_moe {

// The record geometry (kMistral5Shape, kMxfp4UnitBytes, mxfp4_up_bytes, mxfp4_down_bytes, mxfp4_record_bytes) is in
// w4a4_expert.h beside the other expert geometries.

// encode_a16 of a BF16 column (its blocks, exponent and narrow flags), with the blocks' zero quads marked.
int mxfp4_encode(const std::uint16_t* v, int n, A16CpuBlock* out, std::uint8_t* flags);

// Marks the zero quads of `count` encoded blocks: bit 4 + q of flags[b] where elements 4 q..4 q + 3 of block b have X = 0.
void mxfp4_mark_zeros(const A16CpuBlock* blocks, int count, std::uint8_t* flags);

// The routed experts' clamped ReLU² of every BF16 input (table[u] = mxfp4::expert_relu2_bf16(u, clamp); `clamp` the
// checkpoint's activation_tanh_clamp_scale), built once by a bank's owner: 65,536 entries.
void mxfp4_relu2_table(float clamp, std::uint16_t* table);

// BF16 v[0..n) (n a multiple of 32) rounded to its MXFP8 codes' values (out may be v): per 32 elements one power-of-two
// scale, the smallest under which no magnitude exceeds E4M3's 448, then the nearest E4M3 value, ties to
// even (ops::mxfp8_activation with Mxfp8ZeroScale::FlushToZero). Every such value is a BF16 value, so a job on the
// 8-bit activation route is the exact route over x and h rounded here. A group holding Inf or NaN is left as it is.
// The GPU's tensor cores round their FP32 sums, these are exact: the two agree to that rounding, not bit for bit.
void mxfp8_round(const std::uint16_t* v, int n, std::uint16_t* out);

// Up rows [16 rg_begin, 16 rg_end) of a record (rg_end <= I / 16) through the clamped ReLU² (`relu2`, the bank's
// mxfp4_relu2_table): h[col][row] in BF16. `x[col]`: H / 16 encoded blocks, flags x_flags[col], A16 exponent
// x_emax[col].
void mxfp4_up(CpuIsa isa, const ExpertShape& shape, const std::uint8_t* record, const A16CpuBlock* const* x,
              const std::uint8_t* const* x_flags, const int* x_emax, int ncols, int rg_begin, int rg_end,
              const std::uint16_t* relu2, std::uint16_t* const* h, int prefetch_bytes = kDefaultPrefetchBytes);

// Down rows [16 rg_begin, 16 rg_end) of a record (rg_end <= H / 16): y[col][row] in BF16. `h[col]`: I / 16 encoded
// blocks, flags h_flags[col] (either encoder's: without zero-quad bits every quad is summed), A16 exponent h_emax[col].
void mxfp4_down(CpuIsa isa, const ExpertShape& shape, const std::uint8_t* record, const A16CpuBlock* const* h,
                const std::uint8_t* const* h_flags, const int* h_emax, int ncols, int rg_begin, int rg_end,
                std::uint16_t* const* y, int prefetch_bytes = kDefaultPrefetchBytes);

} // namespace infernix::ops::offloaded_moe
