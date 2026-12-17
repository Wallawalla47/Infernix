#pragma once

// Mistral 5 Nano's MXFP8 problems (W8A16; docs/maintainer/mistral5_nano-design.md §9.9): the checkpoint-scaled
// sparse-MQA, indexer-query, shared-expert and dense-FFN projections. Until the Phase 4 sweep
// (bench/ops/mxfp8_flash_next_sweep.cu at these shapes) each problem takes the measured selection of the Flash-Next
// problem nearest in form: wide output (N >= 4096 at K 3072) takes [16384, 2560]'s, narrow output with a long
// reduction (N 3072 at K 4096 or 12288) takes [2560, 6144]'s, and the 512-row indexer query takes [1280, 2560]'s.
// Every schedule accumulates a column in one order, so a column has the same bits at every T
// (mxfp8_a16_tma_mma.cuh), whichever selection a width takes.
//
// Only the exact route is registered: the f16-accumulate and fp8-a8-pair-block32 prompt routes quantize their
// activations with encoders that do not take K 3072, 4096 or 12288 yet (design §10, Phase 1), so those routes stay
// unset and their flags fall back to the exact route.
#include "ops/linear/common/output.cuh"
#include "ops/linear/mxfp8/mxfp8_launch.cuh"
#include "ops/linear/mxfp8/mxfp8_shapes.h"

namespace infernix::ops::detail::mistral5 {

// [16384, 2560]'s selection (n16384_k2560.cu).
template <class Geometry>
void wide_a16(const Tensor& x, const Weight& weight, Tensor& out, cudaStream_t stream) {
    const Mxfp8Operands p = mxfp8_operands(x, weight);
    const LinearBf16Output output{static_cast<__nv_bfloat16*>(out.data), weight.n};
    const int tokens = p.tokens;
    if (tokens <= 16) return mxfp8_tma<Geometry, Mxfp8TmaT16R64>(p, output, stream);
    if (tokens <= 32) return mxfp8_tma<Geometry, Mxfp8P2<Fp8A16RingT32R64S3>>(p, output, stream);
    if (tokens <= 64) return mxfp8_tma<Geometry, Fp8A16RingT64R128>(p, output, stream);
    if (tokens <= 192) return mxfp8_tma<Geometry, Mxfp8P4<Mxfp8TmaT64R256>>(p, output, stream);
    if (tokens <= 256) return mxfp8_tma<Geometry, Mxfp8Tma<Mxfp8TmaT64R64>>(p, output, stream);
    if (tokens <= 512) return mxfp8_tma<Geometry, Mxfp8Tma<Fp8A16RingT64R128>>(p, output, stream);
    if (tokens <= 768) return mxfp8_tma<Geometry, Mxfp8Tma<Mxfp8TmaT128R128>>(p, output, stream);
    if (tokens <= 3072) return mxfp8_tma<Geometry, Mxfp8Tma<Fp8A16RingT64R128>>(p, output, stream);
    mxfp8_tma<Geometry, Mxfp8Tma<Mxfp8TmaT128R128>>(p, output, stream);
}

// [2560, 6144]'s selection (n2560_k6144.cu).
template <class Geometry>
void narrow_a16(const Tensor& x, const Weight& weight, Tensor& out, cudaStream_t stream) {
    const int tokens = x.ne[1];
    if (tokens <= 8) return mxfp8_linear_a16_tma<Geometry, Mxfp8TmaT16R16>(x, weight, out, stream);
    if (tokens <= 32) return mxfp8_linear_a16_tma<Geometry, Mxfp8Tma<Mxfp8TmaT16R32>>(x, weight, out, stream);
    if (tokens <= 64) return mxfp8_linear_a16_tma<Geometry, Mxfp8Tma<Mxfp8TmaT16R64>>(x, weight, out, stream);
    if (tokens <= 128) return mxfp8_linear_a16_tma<Geometry, Mxfp8Tma<Fp8A16RingT32R64S3>>(x, weight, out, stream);
    if (tokens <= 192) return mxfp8_linear_a16_tma<Geometry, Mxfp8Tma<Fp8A16RingT32R128>>(x, weight, out, stream);
    if (tokens <= 256) return mxfp8_linear_a16_tma<Geometry, Mxfp8Tma<Mxfp8TmaT64R64>>(x, weight, out, stream);
    if (tokens <= 384) return mxfp8_linear_a16_tma<Geometry, Mxfp8Tma<Fp8A16RingT32R64S3>>(x, weight, out, stream);
    if (tokens <= 512) return mxfp8_linear_a16_tma<Geometry, Mxfp8Tma<Fp8A16RingT64R128>>(x, weight, out, stream);
    if (tokens <= 768) return mxfp8_linear_a16_tma<Geometry, Mxfp8Tma<Mxfp8TmaT64R64>>(x, weight, out, stream);
    if (tokens <= 1024) return mxfp8_linear_a16_tma<Geometry, Mxfp8Tma<Mxfp8TmaT128R128>>(x, weight, out, stream);
    if (tokens <= 1536) return mxfp8_linear_a16_tma<Geometry, Mxfp8Tma<Fp8A16RingT64R128>>(x, weight, out, stream);
    mxfp8_linear_a16_tma<Geometry, Mxfp8Tma<Mxfp8TmaT128R128>>(x, weight, out, stream);
}

// [1280, 2560]'s selection (n1280_k2560.cu).
template <class Geometry>
void small_a16(const Tensor& x, const Weight& weight, Tensor& out, cudaStream_t stream) {
    const int tokens = x.ne[1];
    if (tokens <= 48) return mxfp8_linear_a16_tma<Geometry, Mxfp8P2<Mxfp8TmaT16R32>>(x, weight, out, stream);
    if (tokens <= 64) return mxfp8_linear_a16_tma<Geometry, Mxfp8Tma<Mxfp8TmaT16R32>>(x, weight, out, stream);
    if (tokens <= 128) return mxfp8_linear_a16_tma<Geometry, Mxfp8P2<Mxfp8TmaT16R64>>(x, weight, out, stream);
    if (tokens <= 256) return mxfp8_linear_a16_tma<Geometry, Mxfp8TmaT32R32>(x, weight, out, stream);
    if (tokens <= 384) return mxfp8_linear_a16_tma<Geometry, Mxfp8P2<Fp8A16RingT32R64S3>>(x, weight, out, stream);
    if (tokens <= 512) return mxfp8_linear_a16_tma<Geometry, Mxfp8Tma<Mxfp8TmaT64R64>>(x, weight, out, stream);
    if (tokens <= 768) return mxfp8_linear_a16_tma<Geometry, Mxfp8Tma<Fp8A16RingT32R64S3>>(x, weight, out, stream);
    if (tokens <= 1024) return mxfp8_linear_a16_tma<Geometry, Mxfp8Tma<Fp8A16RingT64R128>>(x, weight, out, stream);
    if (tokens <= 1536) return mxfp8_linear_a16_tma<Geometry, Mxfp8Tma<Mxfp8TmaT64R64>>(x, weight, out, stream);
    if (tokens <= 2048) return mxfp8_linear_a16_tma<Geometry, Mxfp8Tma<Mxfp8TmaT128R128>>(x, weight, out, stream);
    if (tokens <= 3072) return mxfp8_linear_a16_tma<Geometry, Mxfp8Tma<Fp8A16RingT64R128>>(x, weight, out, stream);
    mxfp8_linear_a16_tma<Geometry, Mxfp8Tma<Mxfp8TmaT64R256>>(x, weight, out, stream);
}

} // namespace infernix::ops::detail::mistral5
