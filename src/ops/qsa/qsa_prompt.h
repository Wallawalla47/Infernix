#pragma once

// QSA attention for prompt calls on Tensor Cores (docs/maintainer/qwen3_8-flash-next-design.md
// §19.3.8 F5), the internal route qsa_attention takes for exactly the calls its FP32 kernel would
// run unsplit (columns x KV heads of at least half the SMs: 43+ columns for Qwen4 on an RTX
// 5090's 170 SMs). Within that class a
// column's FP32 result never depended on the call's width, and the prefix cache relies on it: a
// resumed prompt may compute a position in a call of another width than the run that captured the
// state. This kernel's result is width-independent too, so the class keeps that property; narrower
// calls (decode, verification, short suffixes) keep the FP32 kernel and its split classes.
//
// One CTA per (column, KV head) computes the column's query heads of that KV head (12 for Qwen4,
// padded to the 16 MMA rows) over the column's attended tokens: its selected blocks and its
// incomplete tail block (every token while it is dense), the same list the decode kernel reads.
// Each warp sweeps its own 16-token tiles, gathered by cp.async from the paged planes and
// double-buffered, with its own online softmax; the CTA merges its warps' (max, sum, output) rows
// at the end. Scores are FP32-accumulated m16n8k16 products of FP16 query rows (rotated into the
// keys' Hadamard domain for every storage but BF16) and the stored keys widened exactly: INT8 and
// FP8 E4M3 codes, with their group (INT8, 64 dimensions) or row (FP8) scales applied to the FP32
// partials; NVFP4 codes times their E4M3 group scales, exact in FP16; BF16 keys on BF16 Tensor
// Cores. P x V multiplies FP16 probabilities by FP16 values: 8-bit codes times their represented
// scale, NVFP4 values decoded exactly into a per-warp FP16 tile, or the stored FP16 values, into
// FP32 accumulators; rotated values (NVFP4, K8V4) are rotated back after the merge. The FP64
// oracle of qsa_attention qualifies it (tests/ops/test_qsa.cpp).

#include "infernix/ops/qsa.h"
#include "ops/kv_cache/kv_window.h"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstdint>

namespace infernix::ops::detail {

/// The exact window of a k4v2, nvfp4 or k8v4 layer and a wide call's staged rows, as QSA's
/// kernels read them; null pointers when absent. Window planes as ops/kv_cache/kv_window.cuh:
/// [256, kKVWindowSlots, Hkv, rows] codes, [4, ...] FP16 group scales, [2, ...] tags; `slots` the
/// window row of each sequence. Staging: [256, staged_width, Hkv, batch] codes, [4, ...] scales.
struct QsaVqWindow {
    const std::int8_t* k_codes  = nullptr;
    const std::int8_t* v_codes  = nullptr;
    const __half* k_scales      = nullptr;
    const __half* v_scales      = nullptr;
    const std::int32_t* tags    = nullptr;
    const std::int32_t* slots   = nullptr;
    const std::int8_t* staged_k_codes = nullptr;
    const std::int8_t* staged_v_codes = nullptr;
    const __half* staged_k_scales     = nullptr;
    const __half* staged_v_scales     = nullptr;
    int staged_width                  = 0; // the call's width when its rows are staged, else 0
};

/// Where qsa_prepare puts a windowed nvfp4 or k8v4 call's own window rows when they are not for the window's slots: the
/// held rows of a call over paths (QsaKVLayer::held), or a part of qsa_attention's workspace when the call is too wide
/// to write its slots before attention. Empty for every other call.
[[nodiscard]] KVWindowStage qsa_attention_stage(void* workspace, const QsaKVLayer& layer, const QsaGeometry& geometry,
                                                std::int32_t columns, std::int32_t max_context);

/// Whether the prompt kernel serves this layer and geometry (qsa_attention takes it for the calls it
/// would otherwise run unsplit).
[[nodiscard]] bool qsa_prompt_supported(const QsaKVLayer& layer, const QsaGeometry& geometry);

/// q: BF16 [head_dim, heads, T]; selected/counts: qsa_select's output for the call's columns;
/// `vq`: the vector-quantized storages' window and staging (unused otherwise).
void qsa_prompt_attention(const Tensor& q, const QsaKVLayer& layer, const QsaBatch& batch,
                          const QsaGeometry& geometry, float scale, const std::int32_t* selected,
                          const std::int32_t* counts, Tensor& out, cudaStream_t stream,
                          const QsaVqWindow& vq);

/// Eight query heads a KV head (Qwen4-35B-A3B) over BF16, packed BF16 or INT8-G64 KV: qsa_prompt_attention takes
/// the 8-head kernels for these layers, the MMA mapping of NInfer's qsa_shared_kv (keys on the 16 rows of m16n8k16,
/// the 8 heads on its 8 columns: no padded rows). Columns before position 4,096 take the shared-stage kernel
/// (qsa_prompt_shared.cu: one CTA per 8 consecutive columns stages their blocks' union once; each warp forms its
/// column's tiles, its blocks four a tile restarting at every 16-block span for 8-bit KV and 8-block span for 16-bit
/// KV, through per-lane row addresses); later columns take column8 (qsa_prompt_column8.cu: the per-column kernel's
/// structure with that mapping). Which kernel serves a column, and its arithmetic, depend on the column alone, so
/// the route stays width-invariant.
[[nodiscard]] bool qsa_prompt_shared_supported(const QsaKVLayer& layer, const QsaGeometry& geometry);
void qsa_prompt_shared_attention(const Tensor& q, const QsaKVLayer& layer, const QsaBatch& batch,
                                 const QsaGeometry& geometry, float scale, const std::int32_t* selected,
                                 const std::int32_t* counts, Tensor& out, cudaStream_t stream);
/// column8 over the call's columns at or past position `below`.
void qsa_prompt_column8_attention(const Tensor& q, const QsaKVLayer& layer, const QsaBatch& batch,
                                  const QsaGeometry& geometry, float scale, const std::int32_t* selected,
                                  const std::int32_t* counts, Tensor& out, cudaStream_t stream, int below);
/// Tests and the Op bench: -1 the 8-head kernels where they serve (the default), 0 the per-column kernel, for the
/// calls that follow.
void qsa_prompt_shared_force(int variant);
[[nodiscard]] int qsa_prompt_shared_forced();

/// Whether the one-stage calls (two CTAs per SM, 85+ columns at 2 KV heads) of `storage` run the split stage, in
/// which each warp gathers its next tile's keys right after its scores and the values right after its P x V, and
/// its first tile before the query rows, instead of the combined gather. Same tiles, arithmetic and merge, so the
/// same bits. BF16 and FP8 KV take it (4-8 % faster at the op; adopted 2026-10-28); INT8 was mixed and NVFP4
/// and K8V4 slower, so they keep the combined gather, as k4v2 does.
[[nodiscard]] bool qsa_prompt_split(KvCacheStorage storage);
/// Tests and the Op bench: -1 the choice by storage (the default), 0 the combined gather, 1 the split stage, for the
/// calls that follow (a captured graph keeps the kernel it captured).
void qsa_prompt_force(int variant);
[[nodiscard]] int qsa_prompt_forced();

} // namespace infernix::ops::detail
