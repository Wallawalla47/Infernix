#pragma once

#include "core/cyclic_kv_cache.h"
#include "core/paged_kv_cache.h"
#include "core/tensor.h"

#include <cuda_runtime.h>

#include <cstdint>
#include <span>

namespace infernix::ops {

/**
 * Host launch-resource promise for device-selected prefix append. It bounds every device count
 * during capture/replay but neither selects nor publishes a committed frontier.
 */
struct KVCacheAppendPrefixExecutionEnvelope {
    std::uint32_t min_count = 0;
    std::uint32_t max_count = 0;
};

/**
 * Append every K/V row to single-sequence paged growing-cache storage.
 *
 * k/v are contiguous BF16 [256,4|2|1,T] and positions is contiguous sequential device I32 [T].
 * BF16 cache mode copies K bit-for-bit and stores V as FP16_RNE(BF16 input). INT8-G64 cache rows
 * use one scale for each contiguous 64-value group. For codec input values x, the persistent
 * INT8 group encoding is
 *
 *   a          = max_i abs(FP32(x[i]))
 *   scale_bits = FP16_RNE(a / 127)
 *   s          = FP32(scale_bits)
 *   inv        = s == 0 ? 0 : FP32(1 / s)
 *   code[i]    = s == 0 ? 0 : I8(clamp(RNE_even(FP32(x[i]) * inv), -127, 127))
 *   decode[i]  = FP32(code[i]) * s.
 *
 * FP8_E4M3FN cache rows use one FP16 scale for the complete D256 row:
 *
 *   a          = max_i abs(FP32(x[i]))
 *   a == 0: scale_bits=FP16(+0), code[i]=E4M3FN(+0)
 *   a != 0: raw_scale  = a / 448
 *           scale_bits = FP16_RNE(clamp(raw_scale, 0x1p-24, 65504))
 *           s          = FP32(scale_bits)
 *           inv        = FP32(1 / s)
 *           code[i]    = E4M3FN_RNE_SATFINITE(FP32(x[i]) * inv)
 *   decode[i] = FP32(E4M3FN(code[i])) * s.
 *
 * NVFP4-G16 encodes a D256 row as sixteen independent groups. Each group stores sixteen E2M1
 * codes in eight U8 bytes (lower d in the low nibble) plus one UE4M3 scale byte. Its scale is
 * UE4M3_RNE_SATFINITE(clamp(absmax/6, 2^-9, 448)); an all-zero group stores zero scale and codes.
 * Codes are E2M1_RNE_SATFINITE(x/scale). There is no matrix-level divisor. Thus one represented
 * vector occupies 128 code bytes plus 16 scale bytes. K8V4 uses the existing 256-byte row-scaled
 * FP8 K code plus one FP16 scale, and the 144-byte NVFP4 representation for V.
 *
 * Vq2 stores each rotated row (y = R*x) as 32 eight-value word codes (64 bytes) and one FP16 row
 * scale S; Q4KeyVq2Value stores K as 128 bytes of 4-bit Lloyd-Max level codes with one FP16 scale
 * and V as Vq2. Their exact FP32 encoders (nearest codeword of a fixed 2^16-point codebook, or
 * nearest level, after normalizing the row to unit RMS; S = FP16_RNE(|y|^2 / <y, c>) so the
 * reconstruction is unbiased along y) are specified in ops/kv_cache/vq2_codec.cuh and
 * q4_lloyd_codec.cuh. A view of Q4KeyVq2Value, Nvfp4Group16 or Fp8KeyNvfp4Value may carry an exact recent-key window
 * (PagedKVWindowView): the append also writes, for every position below kKVWindowSinkTokens and
 * every position within the final kKVWindowRingTokens of the call, that position's window slot
 * (the INT8-G64 codes of y and a tag: a hash of the position and the stored codes, for
 * Nvfp4Group16 and Fp8KeyNvfp4Value 2 * position + 1); no other slot changes.
 *
 * Packed BF16 (Bf16Packed) represents exactly the BF16 cache mode's values - K as BF16, V as
 * FP16_RNE(BF16 input) - in 384 bytes a row and an 8-byte side record (the scale plane): per
 * value its sign and seven fraction bits (256 bytes), then a nibble (128 bytes) - 0-13 its
 * exponent minus base, 14 exponent 0 (a zero or subnormal), 15 an escape (an infinity, NaN or a
 * normal value outside the window [base, base + 13]); the side record holds base, the escape
 * count with bit 7 set when a value has exponent 0, and the escapes' exponents in column order,
 * zero-padded. A row whose normal exponents span at most 14 binades takes base =
 * clamp(lowest, 1, 240); a wider row takes the lowest base of the windows holding most of them. A
 * V row keeps the BF16 input, which readers convert to FP16_RNE. A row with more than 6 escapes
 * has no packed form: it is stored with its first 6 and the view's unpackable flag is set to 1
 * (PagedKVLayerView::unpackable; for a batch view the flag of the sequence's table row; none when
 * it is null), and what it appended is not the BF16 mode's values. The codec is
 * ops/kv_cache/bf16p_codec.cuh.
 *
 * INT8 and FP8 apply the fixed normalized D256 Hadamard preparation to K; NVFP4, K8V4 and the
 * vector-quantized formats apply it to both K and V. Every transform is evaluated in FP32 from represented BF16 source values. The
 * paired Q and output interpretation belongs to the causal softmax_attention contract. Transform
 * results and raw code/scale bytes are not standalone mathematical outputs. Standalone and fused
 * append produce byte-identical cache representations. Every addressed code/value and scale is
 * overwritten, and no unrelated cache row is read or written. Inputs and every cache plane/table
 * are pairwise non-overlapping. The Op owns no persistent allocation, frontier, request identity,
 * or commit authority.
 */
void kv_cache_append(const Tensor& k, const Tensor& v, const Tensor& positions,
                     PagedKVLayerView cache, cudaStream_t stream);

/**
 * Append whole columns of B sequences to full-head (D=256) paged storage.
 *
 * k/v are contiguous BF16 [256,Hkv,T,B] with Hkv 1, 2 or 4, positions is contiguous device I32 [T,B]
 * and table_rows contiguous device I32 [B]. Column (t,b) is stored at logical position
 * positions[t,b] through table row table_rows[b] with kv_cache_append's storage conversions, every
 * storage included. With an exact window, each sequence's window slots
 * (row cache.window.slots[b]) are written as kv_cache_append writes them. Every row is chosen on the
 * device, so a captured call serves any assignment of sequences to rows.
 *
 * During BF16 packed verification the caller can supply a disjoint contiguous device I32
 * [T,B] column_failures instead of cache.unpackable. Clear it before the first layer.
 * Any head at (t,b) with an unpackable K or V sets column_failures[t,b] to 1. Successful
 * rows leave it unchanged, so the caller can check just the reached columns across layers.
 */
void kv_cache_append_batch(const Tensor& k, const Tensor& v, const Tensor& positions,
                           const Tensor& table_rows, PagedKVBatchLayerView cache, cudaStream_t stream,
                           const Tensor& column_failures = {});

/**
 * Moves the exact rows of one kept path into its lane's window, over every layer in one launch: columns [0, columns) of
 * path `path` of held[l] (core/kv_window_rows.h, as qsa_attention or qsa_prepare wrote them) go, with their tags, to the
 * slots of positions first_position + column in state slot `slot` of windows[l]. No other slot changes.
 */
void kv_window_commit_rows(std::span<const PagedKVWindowView> windows, std::span<const PagedKVWindowView> held,
                           std::int32_t path, std::int32_t slot, std::int32_t first_position, std::int32_t columns,
                           cudaStream_t stream);

/**
 * Append device-selected BF16 prefixes to batched paged growing-cache storage.
 *
 * k/v are contiguous BF16 [128,8,T,B], positions is contiguous device I32 [T,B], and counts and
 * table_rows are contiguous device I32 [B]. For row b and i in [0,counts[b]), k/v[:, :, i, b]
 * store K bit-for-bit and V as FP16_RNE(BF16 input) at logical position positions[i,b] through
 * table row table_rows[b]. The paged planes use head-major order [128,64,Nphysical,8]. No byte
 * belonging only to the rejected physical tail [counts[b],T) is written. Inputs are unchanged,
 * and the Op neither decides nor publishes a committed frontier.
 *
 * The caller guarantees T>0, B=1..8, envelope.min_count <= counts[b] <= envelope.max_count <= T,
 * sequential nonnegative live positions, materialized table entries for every position allowed by
 * the envelope, and pairwise non-aliasing of inputs and cache storage.
 */
void kv_cache_append_prefix(const Tensor& k, const Tensor& v, const Tensor& positions,
                            const Tensor& counts, const Tensor& table_rows,
                            KVCacheAppendPrefixExecutionEnvelope envelope,
                            PagedKVBatchLayerView cache, cudaStream_t stream);

/**
 * Append device-selected BF16 prefixes to lane-owned cyclic storage.
 *
 * k/v, positions, counts, and their storage-conversion and mutation contracts match the paged
 * overload; lanes[b] selects the destination lane. The registered profiles have fixed geometry
 * D=128, Hkv=8 and capacity 2048 or 4096. Absolute position p maps to slot p mod capacity.
 * For a nonempty prefix, the caller guarantees that the row's existing live interval ends
 * immediately before positions[0,b]. Advancing it by counts[b] makes every overwritten old slot
 * dead, and one row commits at most the ring capacity. A zero count reads no positions or K/V
 * and changes no cache bytes. Physical T is independent of the committed prefix length.
 * Consequently, no two live writes race for one physical slot. The Op does not own or publish the
 * lane frontier.
 */
void kv_cache_append_prefix(const Tensor& k, const Tensor& v, const Tensor& positions,
                            const Tensor& counts, const Tensor& lanes,
                            KVCacheAppendPrefixExecutionEnvelope envelope,
                            CyclicKVCacheLayerView cache, cudaStream_t stream);

} // namespace infernix::ops
