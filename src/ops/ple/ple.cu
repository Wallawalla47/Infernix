#include "infernix/ops/ple.h"

#include "ops/common/fp_codec.cuh"
#include "ops/common/packed_rows.cuh"
#include "core/grid_rows.h"

#include <cuda_bf16.h>
#include <cuda_fp8.h>

#include <cmath>
#include <stdexcept>
#include <string>

namespace infernix::ops {
namespace {

using bf16 = __nv_bfloat16;

constexpr int kThreads = 256;

void require(bool condition, const char* message) {
    if (!condition) { throw std::invalid_argument(std::string("ple: ") + message); }
}

void check_launch(const char* what) {
    const cudaError_t error = cudaGetLastError();
    if (error != cudaSuccess) {
        throw std::runtime_error(std::string("ple ") + what + ": " + cudaGetErrorString(error));
    }
}

bool contiguous(const Tensor& t, DType dtype) {
    return t.data != nullptr && t.dtype == dtype && t.is_contiguous();
}

__device__ __forceinline__ float sigmoidf(float x) { return 1.0F / (1.0F + expf(-x)); }

__device__ __forceinline__ float block_sum(float value, float* scratch) {
    for (int offset = 16; offset > 0; offset >>= 1) { value += __shfl_xor_sync(0xFFFFFFFFU, value, offset); }
    const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    if (lane == 0) { scratch[warp] = value; }
    __syncthreads();
    float total = 0.0F;
    for (int w = 0; w < blockDim.x / 32; ++w) { total += scratch[w]; }
    __syncthreads();
    return total;
}

// Two sums behind one pair of barriers; each takes block_sum's operations in block_sum's order (the same bits).
// scratch holds 2 * (blockDim.x / 32) floats.
__device__ __forceinline__ float2 block_sum2(float a, float b, float* scratch) {
    for (int offset = 16; offset > 0; offset >>= 1) {
        a += __shfl_xor_sync(0xFFFFFFFFU, a, offset);
        b += __shfl_xor_sync(0xFFFFFFFFU, b, offset);
    }
    const int warps = blockDim.x / 32, warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    if (lane == 0) {
        scratch[warp]         = a;
        scratch[warps + warp] = b;
    }
    __syncthreads();
    float2 total{0.0F, 0.0F};
    for (int w = 0; w < warps; ++w) {
        total.x += scratch[w];
        total.y += scratch[warps + w];
    }
    __syncthreads();
    return total;
}

__device__ __forceinline__ double block_sum_double(double value, double* scratch) {
    for (int offset = 16; offset > 0; offset >>= 1) { value += __shfl_xor_sync(0xFFFFFFFFU, value, offset); }
    const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    if (lane == 0) { scratch[warp] = value; }
    __syncthreads();
    double total = 0.0;
    for (int w = 0; w < blockDim.x / 32; ++w) { total += scratch[w]; }
    __syncthreads();
    return total;
}

// Every kernel that gives a column a row of blocks loops over the call's columns (core/grid_rows.h).
__global__ void embed_kernel(const std::uint8_t* __restrict__ rows, const bf16* __restrict__ scale,
                             int elements, int columns, bf16* __restrict__ out) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= elements) { return; }
    for (int t = blockIdx.y; t < columns; t += gridDim.y) {
        const float v = ::infernix::ops::e4m3_to_float(rows[static_cast<std::size_t>(t) * elements + i]) * __bfloat162float(scale[0]);
        out[static_cast<std::size_t>(t) * elements + i] = __float2bfloat16_rn(v);
    }
}

// BF16 P12 rows: each value's BF16 bits are the row's base-plus-offset exponent and its stored sign
// and mantissa, or an inline escape entry when the offset is 15. Every value decodes to its exact bits.
__global__ void embed_bf16_p12_kernel(const std::uint8_t* __restrict__ rows, int row_bytes, int heads, int width,
                                      int columns, std::uint16_t* __restrict__ out) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    const int elements = heads * width;
    if (i >= elements) { return; }
    const int h = i / width, j = i % width;
    for (int t = blockIdx.y; t < columns; t += gridDim.y) {
        const std::uint8_t* row = rows + (static_cast<std::size_t>(t) * heads + h) * row_bytes;
        const std::uint8_t code = row[j];
        const unsigned q        = (row[width + (j >> 1)] >> (4 * (j & 1))) & 15U;
        std::uint16_t bits;
        if (q < 15U) {
            const unsigned base = row[width + width / 2];
            bits = static_cast<std::uint16_t>(((code & 0x80U) << 8U) | ((base + q) << 7U) | (code & 0x7FU));
        } else {
            const unsigned escapes   = row[width + width / 2 + 1];
            const std::uint8_t* list = row + width + width / 2 + 2;
            bits                     = 0;
            for (unsigned e = 0; e < escapes; ++e) {
                if (list[3 * e] == j) {
                    bits = static_cast<std::uint16_t>(static_cast<unsigned>(list[3 * e + 1]) |
                                                      (static_cast<unsigned>(list[3 * e + 2]) << 8U));
                    break;
                }
            }
        }
        out[static_cast<std::size_t>(t) * elements + i] = bits;
    }
}

// bf16_rn(p * m) of the exact product: hi = fl32(p * m) and its error lo (an FMA residual, exact)
// round together, so lo decides only a hi that lies exactly halfway between two BF16 values.
__device__ __forceinline__ std::uint16_t bf16_rn_product(float p, float m) {
    const float hi         = p * m;
    const float lo         = fmaf(p, m, -hi);
    const std::uint32_t b  = __float_as_uint(hi);
    const std::uint32_t lo16 = b & 0xFFFFU;
    std::uint32_t up;
    if (lo16 == 0x8000U && lo != 0.0F) {
        up = (lo > 0.0F) == (hi > 0.0F) ? 1U : 0U; // the exact magnitude lies above or below the tie
    } else {
        up = lo16 > 0x8000U || (lo16 == 0x8000U && (b & 0x10000U) != 0);
    }
    return static_cast<std::uint16_t>((b >> 16) + up);
}

// One CTA per column; each task decodes one 16-element block of one head's row.
__global__ void __launch_bounds__(kThreads)
    embed_nvfp4_kernel(const std::uint8_t* __restrict__ rows, const float* __restrict__ multiplier, int row_bytes,
                       int heads, int width, std::uint16_t* __restrict__ out) {
    constexpr float kE2m1[16] = {0.0F, 0.5F, 1.0F, 1.5F, 2.0F, 3.0F, 4.0F, 6.0F,
                                 -0.0F, -0.5F, -1.0F, -1.5F, -2.0F, -3.0F, -4.0F, -6.0F};
    const int t      = blockIdx.x;
    const int blocks = width / 16;
    const float m    = multiplier[0];
    for (int task = threadIdx.x; task < heads * blocks; task += blockDim.x) {
        const int h = task / blocks, b = task % blocks;
        const std::uint8_t* row = rows + (static_cast<std::size_t>(t) * heads + h) * row_bytes;
        const float s  = ::infernix::ops::e4m3_to_float(row[width / 2 + b]);
        std::uint16_t* o = out + static_cast<std::size_t>(t) * heads * width + static_cast<std::size_t>(h) * width + 16 * b;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const std::uint8_t pair = row[8 * b + i];
            o[2 * i]     = bf16_rn_product(kE2m1[pair & 15U] * s, m); // E2M1 times E4M3: exact in FP32
            o[2 * i + 1] = bf16_rn_product(kE2m1[pair >> 4U] * s, m);
        }
    }
}

__device__ __forceinline__ float norm_value(bf16 w) { return __bfloat162float(w); }
__device__ __forceinline__ float norm_value(float w) { return w; }

// One CTA per (stream, column). The norm weights are BF16, or FP32 (NVIDIA FP4-Local's).
//
// The score g = <k, q> / sqrt(H) enters the gate through sign(g) sqrt(max(|g|, 1e-6)), whose slope 1 / (2 sqrt|g|)
// magnifies an absolute error of the dot near zero (RX-119, 2026-12-14: keys of 1,024 ones then 1,024 minus ones and
// unit-offset norms of 31, an exactly zero dot, left an FP32 remainder that gated 0.5078125 for 0.5). The FP32 dot's
// error is at most 27 roundings (three in each operand, 21 down the reduction) of A = sum |k_d q_d|, within
// e = 2^-19 A, so dg = e / sqrt(H) bounds g's. Where |g| >= max(2 dg, 2^17 dg^2) the root moves at most 2^-9 (the
// gate, relative, as much; the check allows 2^-7) and the FP32 result stands, bits unchanged. A column-stream below it
// recomputes the dot in FP64 from the represented inputs (each product exact, the sum's error ~2^-42 A): a test on its
// own values only, so the route stays request-invariant. sign(0) is 0 (ple.h; lossless_flash.cu): an exactly zero dot
// gates 1/2 (the old copysign gave sqrt(1e-6) of the zero's sign).
template <class Norm>
__global__ void __launch_bounds__(kThreads)
    gate_kernel(const bf16* __restrict__ key, const bf16* __restrict__ value,
                const bf16* __restrict__ residual, const Norm* __restrict__ key_norm,
                const Norm* __restrict__ query_norm, const Norm* __restrict__ conv_norm, int hidden,
                int width, int columns, float eps, bf16* __restrict__ gated, bf16* __restrict__ normalized) {
    __shared__ float scratch[2 * (kThreads / 32)];
    __shared__ double scratch64[kThreads / 32];
    const int s = blockIdx.x;
    for (int t = blockIdx.y; t < columns; t += gridDim.y) {
        const std::size_t base = static_cast<std::size_t>(t) * width + static_cast<std::size_t>(s) * hidden;
        float key_sq = 0.0F, query_sq = 0.0F;
        for (int d = threadIdx.x; d < hidden; d += blockDim.x) {
            const float k = __bfloat162float(key[base + d]);
            const float q = __bfloat162float(residual[base + d]);
            key_sq += k * k;
            query_sq += q * q;
        }
        const float key_inv   = rsqrtf(block_sum(key_sq, scratch) / static_cast<float>(hidden) + eps);
        const float query_inv = rsqrtf(block_sum(query_sq, scratch) / static_cast<float>(hidden) + eps);
        float dot = 0.0F, magnitude = 0.0F;
        for (int d = threadIdx.x; d < hidden; d += blockDim.x) {
            const std::size_t c = static_cast<std::size_t>(s) * hidden + d;
            const float k = __bfloat162float(key[base + d]) * key_inv * (1.0F + norm_value(key_norm[c]));
            const float q = __bfloat162float(residual[base + d]) * query_inv * (1.0F + norm_value(query_norm[c]));
            dot       = __fmaf_rn(k, q, dot);
            magnitude = __fadd_rn(magnitude, fabsf(__fmul_rn(k, q)));
        }
        const float2 sums   = block_sum2(dot, magnitude, scratch);
        const float root_h  = sqrtf(static_cast<float>(hidden));
        float g             = sums.x / root_h;
        const float dg      = sums.y / root_h * 0x1p-19F;
        const float trusted = fmaxf(2.0F * dg, 0x1p17F * dg * dg);
        if (fabsf(g) < trusted) { // the CTA's common sums: every thread takes the same branch
            double exact = 0.0;
            for (int d = threadIdx.x; d < hidden; d += blockDim.x) {
                const std::size_t c = static_cast<std::size_t>(s) * hidden + d;
                const double k = static_cast<double>(__bfloat162float(key[base + d])) *
                                 (1.0 + static_cast<double>(norm_value(key_norm[c])));
                const double q = static_cast<double>(__bfloat162float(residual[base + d])) *
                                 (1.0 + static_cast<double>(norm_value(query_norm[c])));
                exact = fma(k, q, exact);
            }
            exact = block_sum_double(exact, scratch64);
            g     = static_cast<float>(exact * static_cast<double>(key_inv) * static_cast<double>(query_inv) /
                                       sqrt(static_cast<double>(hidden)));
        }
        g = g == 0.0F ? 0.0F : copysignf(sqrtf(fmaxf(fabsf(g), 1.0e-6F)), g);
        const float gate = sigmoidf(g);
        float gated_sq   = 0.0F;
        for (int d = threadIdx.x; d < hidden; d += blockDim.x) {
            const float v = gate * __bfloat162float(value[static_cast<std::size_t>(t) * hidden + d]);
            gated[base + d] = __float2bfloat16_rn(v);
            gated_sq += v * v;
        }
        const float gated_inv = rsqrtf(block_sum(gated_sq, scratch) / static_cast<float>(hidden) + eps);
        for (int d = threadIdx.x; d < hidden; d += blockDim.x) {
            const std::size_t c = static_cast<std::size_t>(s) * hidden + d;
            const float v = gate * __bfloat162float(value[static_cast<std::size_t>(t) * hidden + d]);
            normalized[base + d] = __float2bfloat16_rn(v * gated_inv * (1.0F + norm_value(conv_norm[c])));
        }
    }
}

// Warp-xor sums of two values, published to `scratch` (2 * warps floats) behind the caller's one barrier; each total
// takes block_sum's operations in block_sum's order (the same bits). No trailing barrier: every phase of
// gate_h2048_kernel owns its scratch, and a scratch is rewritten only after a later phase's barrier.
__device__ __forceinline__ void publish2(float a, float b, float* scratch) {
    for (int offset = 16; offset > 0; offset >>= 1) {
        a += __shfl_xor_sync(0xFFFFFFFFU, a, offset);
        b += __shfl_xor_sync(0xFFFFFFFFU, b, offset);
    }
    if (threadIdx.x % 32 == 0) {
        scratch[threadIdx.x / 32]                    = a;
        scratch[kThreads / 32 + threadIdx.x / 32] = b;
    }
}

__device__ __forceinline__ float2 total2(const float* scratch) {
    float2 total{0.0F, 0.0F};
#pragma unroll
    for (int w = 0; w < kThreads / 32; ++w) {
        total.x += scratch[w];
        total.y += scratch[kThreads / 32 + w];
    }
    return total;
}

// gate_kernel for BF16 norms at the 35B's geometry (four streams of 2,048, kThreads threads: eight elements a thread
// at d = threadIdx.x + 256 j). The same operations in the same order and the same bits as gate_kernel; key, residual,
// value and the three norms are loaded once, the key and query sums share their reductions, and each of the three
// reduction barriers has its own scratch (so none is needed to recycle one).
constexpr int kPleHidden = 2048;
constexpr int kPleItems  = kPleHidden / kThreads;

__global__ void __launch_bounds__(kThreads)
    gate_h2048_kernel(const bf16* __restrict__ key, const bf16* __restrict__ value,
                      const bf16* __restrict__ residual, const bf16* __restrict__ key_norm,
                      const bf16* __restrict__ query_norm, const bf16* __restrict__ conv_norm, int width,
                      int columns, float eps, bf16* __restrict__ gated, bf16* __restrict__ normalized) {
    constexpr int hidden = kPleHidden;
    __shared__ float scratch_norms[2 * (kThreads / 32)];
    __shared__ float scratch_dot[2 * (kThreads / 32)];
    __shared__ float scratch_gated[2 * (kThreads / 32)];
    __shared__ double scratch64[kThreads / 32];
    const int s = blockIdx.x;
    float nk[kPleItems], nq[kPleItems], nc[kPleItems];
#pragma unroll
    for (int j = 0; j < kPleItems; ++j) {
        const std::size_t c = static_cast<std::size_t>(s) * hidden + threadIdx.x + kThreads * j;
        nk[j]               = __bfloat162float(key_norm[c]);
        nq[j]               = __bfloat162float(query_norm[c]);
        nc[j]               = __bfloat162float(conv_norm[c]);
    }
    for (int t = blockIdx.y; t < columns; t += gridDim.y) {
        const std::size_t base = static_cast<std::size_t>(t) * width + static_cast<std::size_t>(s) * hidden;
        float kr[kPleItems], qr[kPleItems], vr[kPleItems];
        float key_sq = 0.0F, query_sq = 0.0F;
#pragma unroll
        for (int j = 0; j < kPleItems; ++j) {
            const int d = threadIdx.x + kThreads * j;
            kr[j]       = __bfloat162float(key[base + d]);
            qr[j]       = __bfloat162float(residual[base + d]);
            vr[j]       = __bfloat162float(value[static_cast<std::size_t>(t) * hidden + d]);
            key_sq += kr[j] * kr[j];
            query_sq += qr[j] * qr[j];
        }
        publish2(key_sq, query_sq, scratch_norms);
        __syncthreads();
        const float2 sq       = total2(scratch_norms);
        const float key_inv   = rsqrtf(sq.x / static_cast<float>(hidden) + eps);
        const float query_inv = rsqrtf(sq.y / static_cast<float>(hidden) + eps);
        float dot = 0.0F, magnitude = 0.0F;
#pragma unroll
        for (int j = 0; j < kPleItems; ++j) {
            const float k = kr[j] * key_inv * (1.0F + nk[j]);
            const float q = qr[j] * query_inv * (1.0F + nq[j]);
            dot           = __fmaf_rn(k, q, dot);
            magnitude     = __fadd_rn(magnitude, fabsf(__fmul_rn(k, q)));
        }
        publish2(dot, magnitude, scratch_dot);
        __syncthreads();
        const float2 sums   = total2(scratch_dot);
        const float root_h  = sqrtf(static_cast<float>(hidden));
        float g             = sums.x / root_h;
        const float dg      = sums.y / root_h * 0x1p-19F;
        const float trusted = fmaxf(2.0F * dg, 0x1p17F * dg * dg);
        if (fabsf(g) < trusted) { // the CTA's common sums: every thread takes the same branch
            double exact = 0.0;
#pragma unroll
            for (int j = 0; j < kPleItems; ++j) {
                const double k = static_cast<double>(kr[j]) * (1.0 + static_cast<double>(nk[j]));
                const double q = static_cast<double>(qr[j]) * (1.0 + static_cast<double>(nq[j]));
                exact          = fma(k, q, exact);
            }
            exact = block_sum_double(exact, scratch64);
            g     = static_cast<float>(exact * static_cast<double>(key_inv) * static_cast<double>(query_inv) /
                                       sqrt(static_cast<double>(hidden)));
        }
        g = g == 0.0F ? 0.0F : copysignf(sqrtf(fmaxf(fabsf(g), 1.0e-6F)), g);
        const float gate = sigmoidf(g);
        float gated_sq   = 0.0F;
        float gv[kPleItems];
#pragma unroll
        for (int j = 0; j < kPleItems; ++j) {
            gv[j] = gate * vr[j];
            gated[base + threadIdx.x + kThreads * j] = __float2bfloat16_rn(gv[j]);
            gated_sq += gv[j] * gv[j];
        }
        // block_sum's order: the warp sums, then their sequential total.
        for (int offset = 16; offset > 0; offset >>= 1) { gated_sq += __shfl_xor_sync(0xFFFFFFFFU, gated_sq, offset); }
        if (threadIdx.x % 32 == 0) { scratch_gated[threadIdx.x / 32] = gated_sq; }
        __syncthreads();
        float gated_total = 0.0F;
#pragma unroll
        for (int w = 0; w < kThreads / 32; ++w) { gated_total += scratch_gated[w]; }
        const float gated_inv = rsqrtf(gated_total / static_cast<float>(hidden) + eps);
#pragma unroll
        for (int j = 0; j < kPleItems; ++j) {
            normalized[base + threadIdx.x + kThreads * j] = __float2bfloat16_rn(gv[j] * gated_inv * (1.0F + nc[j]));
        }
    }
}

// One thread per (channel, column): reads the pre-update history.
__global__ void conv_kernel(const bf16* __restrict__ gated, const bf16* __restrict__ normalized,
                            const bf16* __restrict__ weight, int taps, int dilation, int span,
                            int channels, int width, const bf16* __restrict__ states,
                            const std::int32_t* __restrict__ source_slots, int columns,
                            bf16* __restrict__ residual, const detail::PackedColumns packed) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= channels) { return; }
    for (int t = blockIdx.y; t < columns; t += gridDim.y) {
        const int sequence = packed.sequence(t, width), begin = packed.begin(sequence, width), local = t - begin;
        const int slot     = source_slots[sequence];
        float acc          = 0.0F;
        for (int j = 0; j < taps; ++j) {
            const int source = local - (taps - 1 - j) * dilation;
            float x;
            if (source >= 0) {
                x = __bfloat162float(normalized[static_cast<std::size_t>(begin + source) * channels + c]);
            } else {
                x = __bfloat162float(states[(static_cast<std::size_t>(slot) * span + (span + source)) * channels + c]);
            }
            acc += __bfloat162float(weight[static_cast<std::size_t>(j) * channels + c]) * x;
        }
        const std::size_t i = static_cast<std::size_t>(t) * channels + c;
        const float out     = __bfloat162float(gated[i]) + acc * sigmoidf(acc);
        residual[i]         = __float2bfloat16_rn(__bfloat162float(residual[i]) + out);
    }
}

// One thread per (channel, sequence) shifts the history in increasing order, so an in-place
// update (source == destination slot) never reads an element it already overwrote.
__global__ void state_kernel(const bf16* __restrict__ normalized, int span, int channels, int width,
                             int sequences, bf16* __restrict__ states,
                             const std::int32_t* __restrict__ source_slots,
                             const std::int32_t* __restrict__ destination_slots) {
    const int c        = blockIdx.x * blockDim.x + threadIdx.x;
    const int sequence = blockIdx.y;
    if (c >= channels || sequence >= sequences) { return; }
    const int src = source_slots[sequence], dst = destination_slots[sequence];
    for (int k = 0; k < span; ++k) {
        const int index = width - span + k; // column relative to the chunk start
        bf16 v;
        if (index >= 0) {
            v = normalized[static_cast<std::size_t>(sequence * width + index) * channels + c];
        } else {
            v = states[(static_cast<std::size_t>(src) * span + (span + index)) * channels + c];
        }
        states[(static_cast<std::size_t>(dst) * span + k) * channels + c] = v;
    }
}

// ple_conv_commit: the state_kernel shift with a per-row column count, reading row b's columns
// at b * stride.
__global__ void commit_kernel(const bf16* __restrict__ normalized, int span, int channels, int stride,
                              const std::int32_t* __restrict__ commit_columns, bf16* __restrict__ states,
                              const std::int32_t* __restrict__ slots, const detail::PackedColumns packed) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    const int b = blockIdx.y;
    if (c >= channels) { return; }
    const int n = commit_columns[b];
    if (n <= 0) { return; }
    const int slot = slots[b], begin = packed.begin(b, stride);
    for (int k = 0; k < span; ++k) {
        const int index = n - span + k;
        bf16 v;
        if (index >= 0) {
            v = normalized[static_cast<std::size_t>(begin + index) * channels + c];
        } else {
            v = states[(static_cast<std::size_t>(slot) * span + (span + index)) * channels + c];
        }
        states[(static_cast<std::size_t>(slot) * span + k) * channels + c] = v;
    }
}

} // namespace

void ple_embed(const Tensor& rows, const Tensor& scale, Tensor& out, cudaStream_t stream) {
    require(contiguous(rows, DType::U8) && contiguous(scale, DType::BF16) && contiguous(out, DType::BF16),
            "embed requires contiguous U8 rows, BF16 scale and BF16 output");
    const int elements = rows.ne[0] * rows.ne[1];
    const int columns  = rows.ne[2];
    require(scale.numel() == 1 && out.ne[0] == elements && out.ne[1] == columns && columns > 0,
            "embed shapes disagree");
    embed_kernel<<<dim3((elements + kThreads - 1) / kThreads, grid_rows(columns)), kThreads, 0, stream>>>(
        static_cast<const std::uint8_t*>(rows.data), static_cast<const bf16*>(scale.data), elements, columns,
        static_cast<bf16*>(out.data));
    check_launch("embed");
}

void ple_embed_bf16_p12(const Tensor& rows, Tensor& out, cudaStream_t stream) {
    require(contiguous(rows, DType::U8) && contiguous(out, DType::BF16),
            "BF16 P12 embed requires contiguous U8 rows and BF16 output");
    const int row_bytes = rows.ne[0], heads = rows.ne[1], columns = rows.ne[2];
    const int payload   = row_bytes - 16;
    require(row_bytes >= 16 && payload > 0 && payload % 3 == 0 && heads > 0 && columns > 0,
            "BF16 P12 rows must be W + W / 2 + 16 bytes");
    const int width = payload / 3 * 2;
    require(width % 2 == 0 && width <= 255 && width + width / 2 + 16 == row_bytes,
            "BF16 P12 rows must be W + W / 2 + 16 bytes for an even W up to 255");
    require(out.ne[0] == heads * width && out.ne[1] == columns, "BF16 P12 embed shapes disagree");
    const int elements = heads * width;
    embed_bf16_p12_kernel<<<dim3((elements + kThreads - 1) / kThreads, grid_rows(columns)), kThreads, 0, stream>>>(
        static_cast<const std::uint8_t*>(rows.data), row_bytes, heads, width, columns,
        static_cast<std::uint16_t*>(out.data));
    check_launch("embed bf16 p12");
}

void ple_embed_nvfp4(const Tensor& rows, const Tensor& multiplier, Tensor& out, cudaStream_t stream) {
    require(contiguous(rows, DType::U8) && contiguous(multiplier, DType::FP32) && contiguous(out, DType::BF16),
            "NVFP4 embed requires contiguous U8 rows, an FP32 multiplier and BF16 output");
    const int row_bytes = rows.ne[0], heads = rows.ne[1], columns = rows.ne[2];
    require(row_bytes % 9 == 0 && heads > 0 && columns > 0 && multiplier.numel() == 1,
            "NVFP4 rows must be whole 16-element blocks (8 code bytes and a scale each)");
    const int width = row_bytes / 9 * 16;
    require(out.ne[0] == heads * width && out.ne[1] == columns, "NVFP4 embed shapes disagree");
    embed_nvfp4_kernel<<<columns, kThreads, 0, stream>>>(static_cast<const std::uint8_t*>(rows.data),
                                                         static_cast<const float*>(multiplier.data), row_bytes, heads,
                                                         width, static_cast<std::uint16_t*>(out.data));
    check_launch("embed nvfp4");
}

void ple_gate(const Tensor& key, const Tensor& value, const Tensor& residual,
              const Tensor& key_norm, const Tensor& query_norm, const Tensor& conv_norm,
              std::int32_t streams, float eps, Tensor& gated, Tensor& normalized,
              cudaStream_t stream) {
    for (const Tensor* t : {&key, &value, &residual, static_cast<const Tensor*>(&gated),
                            static_cast<const Tensor*>(&normalized)}) {
        require(contiguous(*t, DType::BF16), "gate requires contiguous BF16 tensors");
    }
    const DType norm = key_norm.dtype;
    require((norm == DType::BF16 || norm == DType::FP32) && contiguous(key_norm, norm) &&
                contiguous(query_norm, norm) && contiguous(conv_norm, norm),
            "gate norms must be contiguous, all BF16 or all FP32");
    const int width = key.ne[0], columns = key.ne[1];
    require(streams > 0 && width % streams == 0, "gate width must hold whole streams");
    const int hidden = width / streams;
    // gate_kernel's FP64 trigger bounds the FP32 dot's error by 2^-19 A: 19 + ceil(hidden / 256) roundings, at most
    // 30 for hidden 2,816 (Qwen4's PLE streams are 2,048: 27). A wider stream rounds more than the trigger assumes
    // (RX-128, 2026-12-14).
    require(hidden <= 2816, "gate streams wider than 2,816 exceed the FP64 trigger's error bound");
    require(value.ne[0] == hidden && value.ne[1] == columns && residual.ne[0] == width &&
                residual.ne[1] == columns && key_norm.numel() == width && query_norm.numel() == width &&
                conv_norm.numel() == width && gated.ne[0] == width && gated.ne[1] == columns &&
                normalized.ne[0] == width && normalized.ne[1] == columns && columns > 0 && eps > 0,
            "gate shapes disagree");
    const auto launch = [&]<class Norm>() {
        gate_kernel<Norm><<<dim3(streams, grid_rows(columns)), kThreads, 0, stream>>>(
            static_cast<const bf16*>(key.data), static_cast<const bf16*>(value.data),
            static_cast<const bf16*>(residual.data), static_cast<const Norm*>(key_norm.data),
            static_cast<const Norm*>(query_norm.data), static_cast<const Norm*>(conv_norm.data), hidden, width,
            columns, eps, static_cast<bf16*>(gated.data), static_cast<bf16*>(normalized.data));
    };
    if (norm == DType::BF16 && hidden == kPleHidden && streams == 4) {
        gate_h2048_kernel<<<dim3(streams, grid_rows(columns)), kThreads, 0, stream>>>(
            static_cast<const bf16*>(key.data), static_cast<const bf16*>(value.data),
            static_cast<const bf16*>(residual.data), static_cast<const bf16*>(key_norm.data),
            static_cast<const bf16*>(query_norm.data), static_cast<const bf16*>(conv_norm.data), width, columns, eps,
            static_cast<bf16*>(gated.data), static_cast<bf16*>(normalized.data));
    } else if (norm == DType::FP32) {
        launch.template operator()<float>();
    } else {
        launch.template operator()<bf16>();
    }
    check_launch("gate");
}

void ple_conv_inject(const Tensor& gated, const Tensor& normalized, const Tensor& weight,
                     std::int32_t dilation, Tensor& states, const Tensor& source_slots,
                     const Tensor& destination_slots, Tensor& residual, cudaStream_t stream,
                     const PackedRows* packed) {
    require(contiguous(gated, DType::BF16) && contiguous(normalized, DType::BF16) &&
                contiguous(weight, DType::BF16) && contiguous(states, DType::BF16) &&
                contiguous(residual, DType::BF16) && contiguous(source_slots, DType::I32) &&
                (destination_slots.data == nullptr || contiguous(destination_slots, DType::I32)),
            "conv requires contiguous tensors");
    const int channels = gated.ne[0], columns = gated.ne[1], taps = weight.ne[1];
    const int sequences = source_slots.ne[0];
    const bool update   = destination_slots.data != nullptr;
    require(dilation > 0 && taps > 1 && weight.ne[0] == channels && normalized.ne[0] == channels &&
                normalized.ne[1] == columns && residual.ne[0] == channels && residual.ne[1] == columns &&
                sequences > 0 && (!update || destination_slots.ne[0] == sequences) &&
                (packed != nullptr ? packed->sequences == sequences && !update : columns % sequences == 0),
            "conv shapes disagree");
    if (packed != nullptr) { require_packed_rows(*packed, columns, columns, "ple_conv_inject"); }
    const int span = (taps - 1) * dilation;
    require(states.ne[0] == channels && states.ne[1] == span, "conv state must be [C, span, slots]");
    const int width = columns / sequences;
    conv_kernel<<<dim3((channels + kThreads - 1) / kThreads, grid_rows(columns)), kThreads, 0, stream>>>(
        static_cast<const bf16*>(gated.data), static_cast<const bf16*>(normalized.data),
        static_cast<const bf16*>(weight.data), taps, dilation, span, channels, width,
        static_cast<const bf16*>(states.data), static_cast<const std::int32_t*>(source_slots.data),
        columns, static_cast<bf16*>(residual.data), detail::PackedColumns::of(packed));
    check_launch("conv");
    if (!update) { return; }
    state_kernel<<<dim3((channels + kThreads - 1) / kThreads, sequences), kThreads, 0, stream>>>(
        static_cast<const bf16*>(normalized.data), span, channels, width, sequences,
        static_cast<bf16*>(states.data), static_cast<const std::int32_t*>(source_slots.data),
        static_cast<const std::int32_t*>(destination_slots.data));
    check_launch("state");
}

void ple_conv_commit(const Tensor& normalized, const Tensor& commit_columns, Tensor& states,
                     const Tensor& slots, cudaStream_t stream, const PackedRows* packed) {
    require(contiguous(normalized, DType::BF16) && contiguous(commit_columns, DType::I32) &&
                contiguous(states, DType::BF16) && contiguous(slots, DType::I32),
            "commit requires contiguous tensors");
    const int channels = normalized.ne[0], width = normalized.ne[1];
    const int rows     = packed != nullptr ? packed->sequences : normalized.ne[2];
    if (packed != nullptr) {
        require_packed_rows(*packed, width, width, "ple_conv_commit");
        require(normalized.ne[2] == 1, "a packed commit's columns are one row");
    }
    require(rows > 0 && width > 0 && commit_columns.ne[0] == rows && slots.ne[0] == rows &&
                states.ne[0] == channels && states.ne[1] > 0,
            "commit shapes disagree");
    commit_kernel<<<dim3((channels + kThreads - 1) / kThreads, rows), kThreads, 0, stream>>>(
        static_cast<const bf16*>(normalized.data), states.ne[1], channels, width,
        static_cast<const std::int32_t*>(commit_columns.data), static_cast<bf16*>(states.data),
        static_cast<const std::int32_t*>(slots.data), detail::PackedColumns::of(packed));
    check_launch("commit");
}

} // namespace infernix::ops
