#include "ops/hyper_connection/hyper_connection_prefill.h"

#include "core/tma_descriptor_staging.cuh"
#include "ops/expert_lora/expert_lora.cuh"
#include "ops/common/mbarrier.cuh"
#include "ops/linear/bf16/bf16_a16_tma_mma.cuh"
#include "ops/linear/bf16/bf16_mma_common.cuh"
#include "ops/linear/bf16_p12/bf16_p12_dispatch.h"
#include "ops/linear/q8/q8_dual_int8_encode.cuh"
#include "ops/linear/q8/q8_dual_int8_linear.cuh"

#include <cuda.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <stdexcept>
#include <string>

namespace infernix::ops::detail {
namespace {

using bf16 = __nv_bfloat16;

constexpr int kStreams = 4;
constexpr int kHidden  = 2048;
constexpr int kRank    = 256;
constexpr int kWidth   = kStreams * kHidden;

std::size_t align256(std::size_t bytes) { return (bytes + 255) / 256 * 256; }

__device__ __forceinline__ float hc_sigmoid(float x) { return 1.0F / (1.0F + expf(-x)); }

// ---- Weights --------------------------------------------------------------------------------------------------------

bool q8_rowsplit(const Weight& w) {
    return w.qtype == QType::Q8_G32_FP16 && w.layout == QuantLayout::RowSplit && w.qdata != nullptr &&
           w.scales != nullptr && w.padded_shape[1] % 128 == 0 && w.padded_shape[1] >= w.k;
}

// A Contiguous matrix's rows are dense (weight_geometry: its padded columns are its k), so its row pitch is k * 2 bytes,
// the pitch the in-place reads and the TMA descriptors below assume.
bool bf16_contiguous(const Weight& w) {
    return w.qtype == QType::BF16 && w.layout == QuantLayout::Contiguous && w.qdata != nullptr &&
           reinterpret_cast<std::uintptr_t>(w.qdata) % 16 == 0;
}

bool decodable(const Weight& w) { return q8_rowsplit(w) || bf16_contiguous(w) || w.qtype == QType::BF16_P12; }

// A Q8_G32_FP16 RowSplit matrix's first `rows` rows (codes [n, padded_k], then FP16 scales [n, padded_k / 32]) as BF16
// [rows, k]: each value bf16(code * scale), the expression the Q8 MMA tiles dequantize with.
__global__ void hc_q8_decode_kernel(const std::uint8_t* __restrict__ codes, const std::uint8_t* __restrict__ scales,
                                    int rows, int k, int padded_k, bf16* __restrict__ out) {
    const int chunks = k / 8;
    const long long i = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= static_cast<long long>(rows) * chunks) { return; }
    const int row = static_cast<int>(i / chunks), col = static_cast<int>(i % chunks) * 8;
    const float scale = __half2float(__ushort_as_half(*reinterpret_cast<const std::uint16_t*>(
        scales + (static_cast<std::size_t>(row) * (padded_k / 32) + col / 32) * 2)));
    const uint2 packed = *reinterpret_cast<const uint2*>(codes + static_cast<std::size_t>(row) * padded_k + col);
    union alignas(16) {
        uint4 raw;
        __nv_bfloat162 pair[4];
    } decoded;
#pragma unroll
    for (int pair = 0; pair < 4; ++pair) {
        const unsigned word = (pair < 2 ? packed.x : packed.y) >> ((pair & 1) * 16);
        const int q0        = static_cast<int>(static_cast<std::int8_t>(word & 0xffu));
        const int q1        = static_cast<int>(static_cast<std::int8_t>((word >> 8) & 0xffu));
        decoded.pair[pair]  = __floats2bfloat162_rn(static_cast<float>(q0) * scale, static_cast<float>(q1) * scale);
    }
    *reinterpret_cast<uint4*>(out + static_cast<std::size_t>(row) * k + col) = decoded.raw;
}

std::size_t matrix_bytes(int rows, int k) { return static_cast<std::size_t>(rows) * static_cast<std::size_t>(k) * 2; }

// The rows a decode of `w`'s first `rows` rows writes: a bf16_p12 matrix unpacks whole.
int decoded_rows(const Weight& w, int rows) { return w.qtype == QType::BF16_P12 ? w.n : rows; }

// `w`'s first `rows` rows as BF16 [rows, k] at `dst` (a bf16_p12 matrix all of its rows, decoded_rows).
void decode_into(const Weight& w, int rows, void* dst, cudaStream_t stream) {
    if (w.qtype == QType::BF16_P12) {
        bf16_p12_unpack(w, dst, stream);
    } else {
        const long long chunks = static_cast<long long>(rows) * (w.k / 8);
        hc_q8_decode_kernel<<<static_cast<unsigned>((chunks + 255) / 256), 256, 0, stream>>>(
            static_cast<const std::uint8_t*>(w.qdata), static_cast<const std::uint8_t*>(w.scales), rows, w.k,
            w.padded_shape[1], static_cast<bf16*>(dst));
        CUDA_CHECK(cudaGetLastError());
    }
}

// `w`'s first `rows` rows as a BF16 [rows, k] matrix: in place for a BF16 Contiguous matrix, else decoded.
const bf16* decode(const Weight& w, int rows, WorkspaceArena& workspace, cudaStream_t stream) {
    if (bf16_contiguous(w)) { return static_cast<const bf16*>(w.qdata); }
    const DeviceSpan span = workspace.alloc_bytes(matrix_bytes(decoded_rows(w, rows), w.k));
    decode_into(w, rows, span.data, stream);
    return static_cast<const bf16*>(span.data);
}

std::size_t decoded_bytes(const Weight& w, int rows) {
    return bf16_contiguous(w) ? 0 : align256(matrix_bytes(decoded_rows(w, rows), w.k));
}

// ---- The norm -------------------------------------------------------------------------------------------------------

// The injection rows' values as the norm reads them: Q8 codes and FP16 scales (code * scale, exact in FP32) or BF16.
struct HcInjectRows {
    const std::uint8_t* codes  = nullptr; // [4][padded_k]
    const std::uint8_t* scales = nullptr; // [4][padded_k / 32] FP16
    int padded_k               = 0;
    const bf16* values         = nullptr; // [4][W]
};

struct HcNormOperands {
    bf16* residual;          // [T][W], updated in place under a pending inject
    const bf16* y;           // [T][H]: the pending inject's block output, or null
    const bf16* routed;      // [T][top_k][H]: a pending MoE combine's routed outputs (instead of `y`), or null
    const float* weights;    // [T][top_k]: its routing weights
    const float* gate;       // [T]: its shared expert's gate
    const bf16* shared;      // [T][H]: its shared expert's output
    const float* pending;    // [T][S]: the pending inject's coefficients (may be `inject`)
    const void* weight;      // [W] BF16 or FP32
    float eps;
    HcInjectRows rows;       // when `inject`
    float* inject;           // [T][S] or null
    float* inverses;         // [T][S]
    bf16* normalized;        // [T][W]: the BF16 operand
    Q8DualInt8Planes planes; // the int8 operand
    // [T]: the int8 up GEMM operand's flags, which the down GEMM's epilogue sets (HcMixCodes): zeroed here, so no
    // memset sits between the norm and the down GEMM. Null on the BF16 route (read only by the int8 one).
    std::uint8_t* clear_bad;
    CombineLora lora; // the pending combine's down terms
};

constexpr int kNormThreads = 256; // thread x: features [8x, 8x + 8) of every stream
static_assert(kNormThreads * 8 == kHidden);
// CTAs an SM the norm is compiled for: unbounded, it took 180 registers, so one CTA (8 warps) an SM ran it at 16.7 %
// occupancy and 40 % of DRAM bandwidth, 108 us at 4,096 columns (ncu, Qwen4-35B-A3B --a8 routes, 2026-12-06). Registers
// change no arithmetic (same output bits). hyper_connection_bench at Qwen4-35B-A3B's geometry, 4,096 columns, three
// rotated runs a call (norm, down and up): the int8 operand (Limbs 1) 250.8 -> 224.0 us at three CTAs (227.5 at two);
// the BF16 operand (Limbs 0) 272.9 -> 269.8 us at two (271.9 at three).
template <int Limbs>
inline constexpr int kNormMinBlocks = Limbs == 0 ? 2 : 3;

// Element i of eight packed BF16 values as FP32 (a BF16 is its FP32's top half).
__device__ __forceinline__ float bf16_at(const uint4& v, int i) {
    const unsigned word = i < 2 ? v.x : i < 4 ? v.y : i < 6 ? v.z : v.w;
    return __uint_as_float((i & 1) != 0 ? word & 0xFFFF0000U : word << 16);
}

__device__ __forceinline__ void load8(const bf16* w, float (&out)[8]) {
    const uint4 v = *reinterpret_cast<const uint4*>(w);
#pragma unroll
    for (int i = 0; i < 8; ++i) { out[i] = bf16_at(v, i); }
}

__device__ __forceinline__ void load8(const float* w, float (&out)[8]) {
    const float4 a = reinterpret_cast<const float4*>(w)[0], b = reinterpret_cast<const float4*>(w)[1];
    out[0] = a.x, out[1] = a.y, out[2] = a.z, out[3] = a.w, out[4] = b.x, out[5] = b.y, out[6] = b.z, out[7] = b.w;
}

__device__ __forceinline__ unsigned pack2(float a, float b) {
    const __nv_bfloat162 p = __floats2bfloat162_rn(a, b);
    return *reinterpret_cast<const unsigned*>(&p);
}

// Features [d0, d0 + 8) of column t of a pending MoE combine's value, eight BF16 packed: moe_combine_inject's
// (combine_inject_kernel's) sum over the top-k slots in slot order of weight * output as one FP32 multiply-add each
// from zero, then the shared expert's gate * output, rounded to BF16 once.
// Eight outputs (BF16 values) of an entry with ranks u and their terms: expert_lora_down's expand and add.
__device__ __forceinline__ void hc_adapt(const CombineLora::Part& part, int d0, const float* u, float (&y)[8]) {
    float c[8] = {};
#pragma unroll
    for (int j = 0; j < kCombineLoraMaxRank; ++j) {
        if (j >= part.rank) { continue; }
        const uint4 b = __ldg(reinterpret_cast<const uint4*>(part.b + static_cast<std::size_t>(j) * kHidden + d0));
#pragma unroll
        for (int i = 0; i < 8; ++i) { c[i] = __fmaf_rn(bf16_at(b, i), u[j], c[i]); }
    }
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        if (c[i] != 0.0F) { y[i] = __bfloat162float(__float2bfloat16_rn(__fadd_rn(y[i], c[i]))); }
    }
}

template <bool Adapted>
__device__ __forceinline__ uint4 hc_combined(const HcNormOperands& o, int t, int d0, [[maybe_unused]] const float* u) {
    constexpr int K = kHyperConnectionCombineTopK;
    const bf16* column = o.routed + static_cast<std::size_t>(t) * K * kHidden + d0;
    float sum[8]       = {};
#pragma unroll
    for (int k = 0; k < K; ++k) {
        const float w  = o.weights[static_cast<std::size_t>(t) * K + k];
        const uint4 ov = *reinterpret_cast<const uint4*>(column + static_cast<std::size_t>(k) * kHidden);
        float out[8];
#pragma unroll
        for (int i = 0; i < 8; ++i) { out[i] = bf16_at(ov, i); }
        if constexpr (Adapted) { hc_adapt(o.lora.routed, d0, u + k * kCombineLoraMaxRank, out); }
#pragma unroll
        for (int i = 0; i < 8; ++i) { sum[i] = fmaf(w, out[i], sum[i]); }
    }
    const float gate = o.gate[t];
    const uint4 own  = *reinterpret_cast<const uint4*>(o.shared + static_cast<std::size_t>(t) * kHidden + d0);
    float out[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) { out[i] = bf16_at(own, i); }
    if constexpr (Adapted) { hc_adapt(o.lora.shared, d0, u + K * kCombineLoraMaxRank, out); }
#pragma unroll
    for (int i = 0; i < 8; ++i) { sum[i] = fmaf(gate, out[i], sum[i]); }
    return make_uint4(pack2(sum[0], sum[1]), pack2(sum[2], sum[3]), pack2(sum[4], sum[5]), pack2(sum[6], sum[7]));
}

// One CTA a column: the pending inject, each stream's sum of squares (per thread in feature order, a warp butterfly,
// then the warps in order), r = rsqrt(sum / H + eps), f = (R r)(1 + w) in FP32, the injection rows' dots over f (per
// thread in stream then feature order, reduced likewise; inject = 2 sigmoid(z / 4)) and the operand from f.
// InjectKind: 0 none, 1 Q8 rows, 2 BF16 rows. Limbs: 0 BF16 Rn, else the q8-dual-int8 codec's. Pending: 0 none, 1 the
// block output `y`, 2 a MoE combine's value formed here from its operands (hc_combined), 3 the same with an adapter's down terms.
template <class Norm, int Pending, int InjectKind, int Limbs>
__global__ __launch_bounds__(kNormThreads, kNormMinBlocks<Limbs>) void hc_prefill_norm_kernel(HcNormOperands o) {
    __shared__ float partial[kStreams][kNormThreads / 32];
    __shared__ float dots[kStreams][kNormThreads / 32];
    const int t = static_cast<int>(blockIdx.x), x = static_cast<int>(threadIdx.x), lane = x & 31, warp = x >> 5;
    const int d0 = 8 * x;
    bf16* column = o.residual + static_cast<std::size_t>(t) * kWidth;
    uint4 r[kStreams];
#pragma unroll
    for (int s = 0; s < kStreams; ++s) { r[s] = *reinterpret_cast<const uint4*>(column + s * kHidden + d0); }
    if constexpr (Pending != 0) {
        // hyper_connection_inject's expression: bf16(R + a y).
        uint4 yw;
        if constexpr (Pending == 1) {
            yw = *reinterpret_cast<const uint4*>(o.y + static_cast<std::size_t>(t) * kHidden + d0);
        } else {
            float* u = nullptr;
            if constexpr (Pending == 3) {
                u = expert_lora::combine_store<kHyperConnectionCombineTopK + 1>();
                expert_lora::combine_ranks<kNormThreads / 32>(o.lora, t, kHyperConnectionCombineTopK,
                                                              [&](int slot, int j, float value) { u[slot * kCombineLoraMaxRank + j] = value; });
                __syncthreads();
            }
            yw = hc_combined<Pending == 3>(o, t, d0, u);
        }
#pragma unroll
        for (int s = 0; s < kStreams; ++s) {
            const float a = o.pending[static_cast<std::size_t>(t) * kStreams + s];
            float v[8];
#pragma unroll
            for (int i = 0; i < 8; ++i) { v[i] = bf16_at(r[s], i) + a * bf16_at(yw, i); }
            r[s] = make_uint4(pack2(v[0], v[1]), pack2(v[2], v[3]), pack2(v[4], v[5]), pack2(v[6], v[7]));
            *reinterpret_cast<uint4*>(column + s * kHidden + d0) = r[s];
        }
    }
#pragma unroll
    for (int s = 0; s < kStreams; ++s) {
        float sum = 0.0F;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const float v = bf16_at(r[s], i);
            sum += v * v;
        }
#pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1) { sum += __shfl_xor_sync(0xFFFFFFFFU, sum, offset); }
        if (lane == 0) { partial[s][warp] = sum; }
    }
    __syncthreads();
    float inv[kStreams];
#pragma unroll
    for (int s = 0; s < kStreams; ++s) {
        float total = 0.0F;
#pragma unroll
        for (int w = 0; w < kNormThreads / 32; ++w) { total += partial[s][w]; }
        inv[s] = rsqrtf(total / static_cast<float>(kHidden) + o.eps);
    }
    if (x < kStreams) { o.inverses[static_cast<std::size_t>(t) * kStreams + x] = inv[x]; }
    const Norm* weight = static_cast<const Norm*>(o.weight);
    float f[kStreams][8];
#pragma unroll
    for (int s = 0; s < kStreams; ++s) {
        float w[8];
        load8(weight + s * kHidden + d0, w);
#pragma unroll
        for (int i = 0; i < 8; ++i) { f[s][i] = bf16_at(r[s], i) * inv[s] * (1.0F + w[i]); }
    }
    if constexpr (InjectKind != 0) {
        float dot[kStreams] = {};
#pragma unroll
        for (int j = 0; j < kStreams; ++j) {
#pragma unroll
            for (int s = 0; s < kStreams; ++s) {
                float w[8];
                if constexpr (InjectKind == 1) {
                    const std::size_t k  = static_cast<std::size_t>(s) * kHidden + d0;
                    const uint2 packed   = *reinterpret_cast<const uint2*>(o.rows.codes +
                                                                         static_cast<std::size_t>(j) * o.rows.padded_k + k);
                    const float scale    = __half2float(__ushort_as_half(*reinterpret_cast<const std::uint16_t*>(
                        o.rows.scales + (static_cast<std::size_t>(j) * (o.rows.padded_k / 32) + k / 32) * 2)));
#pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        const unsigned word = i < 4 ? packed.x : packed.y;
                        w[i] = static_cast<float>(static_cast<std::int8_t>((word >> (8 * (i & 3))) & 0xFFU)) * scale;
                    }
                } else {
                    load8(o.rows.values + static_cast<std::size_t>(j) * kWidth + s * kHidden + d0, w);
                }
#pragma unroll
                for (int i = 0; i < 8; ++i) { dot[j] = fmaf(f[s][i], w[i], dot[j]); }
            }
#pragma unroll
            for (int offset = 16; offset > 0; offset >>= 1) { dot[j] += __shfl_xor_sync(0xFFFFFFFFU, dot[j], offset); }
            if (lane == 0) { dots[j][warp] = dot[j]; }
        }
        __syncthreads();
        if (x < kStreams) {
            float z = 0.0F;
#pragma unroll
            for (int w = 0; w < kNormThreads / 32; ++w) { z += dots[x][w]; }
            // The gates' expression (hyper_connection.cu gates_kernel) on the FP32 sum. The pending coefficients this
            // may overwrite were read before the first barrier.
            o.inject[static_cast<std::size_t>(t) * kStreams + x] = 2.0F * hc_sigmoid(z / static_cast<float>(kStreams));
        }
    }
    if constexpr (Limbs == 0) {
#pragma unroll
        for (int s = 0; s < kStreams; ++s) {
            *reinterpret_cast<uint4*>(o.normalized + static_cast<std::size_t>(t) * kWidth + s * kHidden + d0) =
                make_uint4(pack2(f[s][0], f[s][1]), pack2(f[s][2], f[s][3]), pack2(f[s][4], f[s][5]),
                           pack2(f[s][6], f[s][7]));
        }
    } else {
        // q8_dual_int8_encode_kernel's one-limb codec on f: a 32-value group is four threads' eight values.
        bool all_finite = true;
#pragma unroll
        for (int s = 0; s < kStreams; ++s) {
            float amax  = 0.0F;
            bool finite = true;
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                amax   = fmaxf(amax, fabsf(f[s][i]));
                finite = finite && isfinite(f[s][i]);
            }
#pragma unroll
            for (int offset = 1; offset < 4; offset <<= 1) {
                amax              = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFU, amax, offset));
                const int other   = __shfl_xor_sync(0xFFFFFFFFU, finite ? 1 : 0, offset);
                finite            = finite && other != 0;
            }
            all_finite = all_finite && finite;
            int E      = 0;
            if (finite && amax > 0.0F) { E = max(-94, ((__float_as_int(amax) >> 23) & 0xFF) - 126); }
            std::uint32_t hw[2] = {0, 0};
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int q = finite ? max(-128, min(127, __float2int_rn(ldexpf(f[s][i], 7 - E)))) : 0;
                hw[i >> 2] |= static_cast<std::uint32_t>(static_cast<std::uint8_t>(q)) << (8 * (i & 3));
            }
            const std::size_t at = static_cast<std::size_t>(t) * kWidth + s * kHidden + d0;
            *reinterpret_cast<uint2*>(o.planes.hi + at) = make_uint2(hw[0], hw[1]);
            if ((x & 3) == 0) {
                const int g = (s * kHidden + d0) / 32;
                const std::int32_t bias = ((143 - kQ8DualInt8Shift + E) << 23) | 0x400000;
                const std::size_t pair  = static_cast<std::size_t>(g) * o.planes.exp_stride * 2 + (t >> 1) * 4 + (t & 1);
                o.planes.hi_bias[pair]     = bias;
                o.planes.hi_bias[pair + 2] = bias;
            }
        }
        const int any_bad = __syncthreads_or(all_finite ? 0 : 1);
        if (x == 0) {
            o.planes.bad[t] = static_cast<std::uint8_t>(any_bad);
            // Set on every int8 operand (the one-limb route allocates the up operand's codes). Here, with no null test,
            // it spills as without it; at the kernel's start, or tested, one more STL/LDL each variant (SASS, 12-07).
            o.clear_bad[t] = 0;
        }
    }
}

template <class Norm, int Pending, int InjectKind>
void launch_norm_limbs(const HcNormOperands& o, int limbs, int T, cudaStream_t stream) {
    if (limbs == 0) {
        hc_prefill_norm_kernel<Norm, Pending, InjectKind, 0><<<T, kNormThreads, 0, stream>>>(o);
    } else {
        hc_prefill_norm_kernel<Norm, Pending, InjectKind, 1><<<T, kNormThreads, 0, stream>>>(o);
    }
    CUDA_CHECK(cudaGetLastError());
}

template <class Norm>
void launch_norm(const HcNormOperands& o, int inject_kind, int limbs, int T, cudaStream_t stream) {
    const int pending = o.y != nullptr ? 1 : o.routed == nullptr ? 0 : o.lora.present() ? 3 : 2;
    const auto by_inject = [&]<int Pending>() {
        if (inject_kind == 0) {
            launch_norm_limbs<Norm, Pending, 0>(o, limbs, T, stream);
        } else if (inject_kind == 1) {
            launch_norm_limbs<Norm, Pending, 1>(o, limbs, T, stream);
        } else {
            launch_norm_limbs<Norm, Pending, 2>(o, limbs, T, stream);
        }
    };
    if (pending == 0) {
        by_inject.template operator()<0>();
    } else if (pending == 1) {
        by_inject.template operator()<1>();
    } else if (pending == 2) {
        by_inject.template operator()<2>();
    } else {
        by_inject.template operator()<3>();
    }
}

// ---- TMA tensor-core GEMM ------------------------------------------------------------------------------------------

// out[r, t] = sum_k W[r, k] x[t, k] over BlockRows x BlockTokens tiles: one producer warp issues the TMA copies of both
// operands per K stage (128-byte swizzle), the consumer warps run bf16_mma_compute_stage (m16n8k16, ascending k16 steps,
// one FP32 accumulator an output), and the epilogue takes the accumulators. A plain weight map reads rows
// [row_begin, row_begin + BlockRows); a striped one reads the 4 streams' BlockRows / 4 rows from feature row_begin / 4,
// so tile row s * (BlockRows / 4) + j is W row s * H + row_begin / 4 + j. The raster is row-fast: a token tile's row
// tiles run together and share its activations. A persistent grid takes tiles blockIdx.x + i gridDim.x.
template <class S, bool Striped, bool FullTokens, class Epilogue, bool InPlace>
__global__ __launch_bounds__(S::kThreads, S::kMinBlocksPerSm) void hc_tma_mma_kernel(
#ifdef _WIN32
    const __grid_constant__ TmaDescriptorParameter<Bf16TmaDescriptors, InPlace> descriptors_pointer,
#else
    const __grid_constant__ Bf16TmaDescriptors descriptors,
#endif
    Epilogue epilogue, int rows, int k, int tokens) {
#ifdef _WIN32
    const Bf16TmaDescriptors& descriptors = *descriptors_pointer;
#endif
    constexpr int BR = S::kBlockRows, BT = S::kBlockTokens, BK = S::kBlockK, St = S::kStages;
    const int tiles_r = (rows + BR - 1) / BR;
    const int tiles   = tiles_r * ((tokens + BT - 1) / BT);
    extern __shared__ __align__(1024) unsigned char storage[];
    auto* a     = reinterpret_cast<bf16*>(storage);
    auto* b     = a + St * BR * BK;
    auto* full  = reinterpret_cast<std::uint64_t*>(storage + bf16_tma_scratch_bytes<S, Epilogue>);
    auto* empty = full + St;
    if (threadIdx.x == 0) {
#pragma unroll
        for (int stage = 0; stage < St; ++stage) {
            cta_mbarrier_init(full + stage, 1);
            cta_mbarrier_init(empty + stage, S::kConsumerWarps);
        }
        cta_mbarrier_fence_init();
    }
    __syncthreads();
    const int tiles_k = k / BK;
    if (threadIdx.x < S::kProducerThreads) {
        if (threadIdx.x == 0) {
#ifdef _WIN32
            acquire_staged_tensor_map<InPlace>(&descriptors.weight);
            acquire_staged_tensor_map<InPlace>(&descriptors.activation);
#endif
            int step = 0;
            for (int tile = static_cast<int>(blockIdx.x); tile < tiles; tile += static_cast<int>(gridDim.x)) {
                const int row_begin = (tile % tiles_r) * BR, token_begin = (tile / tiles_r) * BT;
                for (int kt = 0; kt < tiles_k; ++kt, ++step) {
                    const int stage = step % St;
                    cta_mbarrier_wait(empty + stage, 1U ^ ((step / St) & 1U));
                    cta_mbarrier_arrive_expect_tx(full + stage, (BR + BT) * BK * 2);
                    if constexpr (Striped) {
                        asm volatile("cp.async.bulk.tensor.4d.shared::cta.global.tile.mbarrier::complete_tx::bytes "
                                     "[%0], [%1, {%2, %3, %4, %5}], [%6];"
                                     :
                                     : "r"(smem_addr(a + stage * BR * BK)), "l"(&descriptors.weight), "r"(0),
                                       "r"(kt * (BK / 64)), "r"(row_begin / kStreams), "r"(0),
                                       "r"(smem_addr(full + stage))
                                     : "memory");
                    } else {
                        asm volatile("cp.async.bulk.tensor.3d.shared::cta.global.tile.mbarrier::complete_tx::bytes "
                                     "[%0], [%1, {%2, %3, %4}], [%5];"
                                     :
                                     : "r"(smem_addr(a + stage * BR * BK)), "l"(&descriptors.weight), "r"(0),
                                       "r"(kt * (BK / 64)), "r"(row_begin), "r"(smem_addr(full + stage))
                                     : "memory");
                    }
                    asm volatile("cp.async.bulk.tensor.3d.shared::cta.global.tile.mbarrier::complete_tx::bytes "
                                 "[%0], [%1, {%2, %3, %4}], [%5];"
                                 :
                                 : "r"(smem_addr(b + stage * BT * BK)), "l"(&descriptors.activation), "r"(0),
                                   "r"(kt * (BK / 64)), "r"(token_begin), "r"(smem_addr(full + stage))
                                 : "memory");
                }
            }
        }
        return;
    }
    const int tid  = static_cast<int>(threadIdx.x) - S::kProducerThreads;
    const int warp = tid / 32, lane = tid & 31;
    int step       = 0;
    for (int tile = static_cast<int>(blockIdx.x); tile < tiles; tile += static_cast<int>(gridDim.x)) {
        const int row_begin = (tile % tiles_r) * BR, token_begin = (tile / tiles_r) * BT;
        float accum[S::kMmaRows][S::kMmaTokens][4] = {};
#pragma unroll 1
        for (int kt = 0; kt < tiles_k; ++kt, ++step) {
            const int stage = step % St;
            cta_mbarrier_wait(full + stage, (step / St) & 1U);
            bf16_mma_compute_stage<S>(a + stage * BR * BK, b + stage * BT * BK, accum, warp, lane);
            fence_reads_before_async_refill();
            __syncwarp();
            if (lane == 0) cta_mbarrier_arrive(empty + stage);
        }
        epilogue.template finish<S, FullTokens>(storage, accum, row_begin, token_begin, rows, tokens, warp, lane);
    }
}

CUtensorMap tensor_map(const bf16* pointer, int rank, const std::uint64_t* dimensions, const std::uint64_t* strides,
                       const std::uint32_t* box) {
    CUtensorMap map{};
    const std::uint32_t steps[]{1, 1, 1, 1};
    const CUresult status = cuTensorMapEncodeTiled(
        &map, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, static_cast<cuuint32_t>(rank), const_cast<bf16*>(pointer), dimensions,
        strides, box, steps, CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_NONE,
        CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
    if (status != CUDA_SUCCESS) {
        const char* name = nullptr;
        (void)cuGetErrorName(status, &name);
        throw std::runtime_error(std::string("hyper_connection prefill TMA descriptor: ") + (name ? name : "CUDA error"));
    }
    return map;
}

// A [rows, k] matrix (row-major BF16) read in 64-element K sectors, BK / 64 sectors and `box_rows` rows a box.
CUtensorMap plain_map(const bf16* pointer, int rows, int k, int box_rows, int block_k) {
    const std::uint64_t dimensions[]{64, static_cast<std::uint64_t>(k / 64), static_cast<std::uint64_t>(rows)};
    const std::uint64_t strides[]{128, static_cast<std::uint64_t>(k) * 2};
    const std::uint32_t box[]{64, static_cast<std::uint32_t>(block_k / 64), static_cast<std::uint32_t>(box_rows)};
    return tensor_map(pointer, 3, dimensions, strides, box);
}

// W_up [S * H, k] as [S][H][k]: a box is the S streams' block_rows / S consecutive features.
CUtensorMap striped_map(const bf16* pointer, int hidden, int k, int block_rows, int block_k) {
    const std::uint64_t dimensions[]{64, static_cast<std::uint64_t>(k / 64), static_cast<std::uint64_t>(hidden),
                                     static_cast<std::uint64_t>(kStreams)};
    const std::uint64_t strides[]{128, static_cast<std::uint64_t>(k) * 2,
                                  static_cast<std::uint64_t>(hidden) * static_cast<std::uint64_t>(k) * 2};
    const std::uint32_t box[]{64, static_cast<std::uint32_t>(block_k / 64),
                              static_cast<std::uint32_t>(block_rows / kStreams), static_cast<std::uint32_t>(kStreams)};
    return tensor_map(pointer, 4, dimensions, strides, box);
}

// The current device's SM count, kept per device ordinal: GPUs of one process may differ (RX-1046).
int sm_count() {
    constexpr int kDevices = 64;
    static std::array<std::atomic<int>, kDevices> counts{};
    int device = 0;
    CUDA_CHECK(cudaGetDevice(&device));
    std::atomic<int>* slot = device >= 0 && device < kDevices ? &counts[static_cast<std::size_t>(device)] : nullptr;
    if (slot != nullptr) {
        if (const int known = slot->load(std::memory_order_relaxed); known > 0) { return known; }
    }
    int value = 0;
    CUDA_CHECK(cudaDeviceGetAttribute(&value, cudaDevAttrMultiProcessorCount, device));
    if (slot != nullptr) { slot->store(value, std::memory_order_relaxed); }
    return value;
}

// `persistent`: at most S::kMinBlocksPerSm CTAs an SM, each taking every gridDim.x-th tile (an epilogue that keeps to
// registers then runs beside the next tile's copies); else one CTA a tile.
template <class S, bool Striped, class Epilogue>
void launch_tma(const Bf16TmaDescriptors& descriptors, const Epilogue& epilogue, int rows, int k, int tokens,
                cudaStream_t stream, bool persistent) {
    const int tiles  = (rows + S::kBlockRows - 1) / S::kBlockRows * ((tokens + S::kBlockTokens - 1) / S::kBlockTokens);
    const int blocks = persistent ? std::min(tiles, sm_count() * S::kMinBlocksPerSm) : tiles;
    const auto run = [&]<bool InPlace>(std::bool_constant<InPlace>, const auto& parameter) {
        const auto launch = [&]<bool Full>() {
            constexpr auto kernel = hc_tma_mma_kernel<S, Striped, Full, Epilogue, InPlace>;
            constexpr int bytes   = bf16_tma_scratch_bytes<S, Epilogue> + S::kBarrierBytes;
            const int dynamic     = prepare_dynamic_shared<bytes, kernel, true>();
            kernel<<<static_cast<unsigned>(blocks), S::kThreads, dynamic, stream>>>(parameter, epilogue, rows, k, tokens);
            CUDA_CHECK(cudaGetLastError());
        };
        if (tokens % S::kBlockTokens == 0) {
            launch.template operator()<true>();
        } else {
            launch.template operator()<false>();
        }
    };
#ifdef _WIN32
    with_tma_descriptor_parameter(bf16_tma_descriptor_staging(), descriptors, stream, run);
#else
    run(std::false_type{}, descriptors);
#endif
}

// ---- Down: m = bf16(SiLU(z / 4)) from the FP32 sums ------------------------------------------------------------------

__device__ __forceinline__ float hc_gate(float z) {
    const float v = z / static_cast<float>(kStreams);
    return v * hc_sigmoid(v);
}

// The BF16 GEMM's epilogue (the rank rows only).
struct HcGatesEpilogue {
    bf16* mix; // [T][rank]

    template <bool FullTokens>
    __device__ __forceinline__ void store(int row, int token, float value, int tokens) const {
        if (!FullTokens && token >= tokens) { return; }
        mix[static_cast<std::size_t>(token) * kRank + row] = __float2bfloat16_rn(hc_gate(value));
    }

    template <class S, bool FullTokens>
    __device__ __forceinline__ void finish(unsigned char*, const float (&accum)[S::kMmaRows][S::kMmaTokens][4],
                                           int row_begin, int token_begin, int, int tokens, int warp, int lane) const {
        const int wm = warp / S::kWarpsTokens, wn = warp % S::kWarpsTokens;
#pragma unroll
        for (int mi = 0; mi < S::kMmaRows; ++mi) {
            const int row = row_begin + wm * S::kWarpRows + mi * 16 + (lane >> 2);
#pragma unroll
            for (int ni = 0; ni < S::kMmaTokens; ++ni) {
                const int token = token_begin + wn * S::kWarpTokens + ni * 8 + 2 * (lane & 3);
                store<FullTokens>(row, token, accum[mi][ni][0], tokens);
                store<FullTokens>(row, token + 1, accum[mi][ni][1], tokens);
                store<FullTokens>(row + 8, token, accum[mi][ni][2], tokens);
                store<FullTokens>(row + 8, token + 1, accum[mi][ni][3], tokens);
            }
        }
    }
};

template <class S>
void launch_down_bf16(const bf16* down, const bf16* normalized, int T, bf16* mix, cudaStream_t stream) {
    const Bf16TmaDescriptors descriptors{plain_map(down, kRank, kWidth, S::kBlockRows, S::kBlockK),
                                         plain_map(normalized, T, kWidth, S::kBlockTokens, S::kBlockK)};
    launch_tma<S, false>(descriptors, HcGatesEpilogue{mix}, kRank, kWidth, T, stream, false);
}

// ---- Up: u = W_up m with the collapse in the epilogue ----------------------------------------------------------------

// sigmoid(u) as the collapse takes it: __expf and an approximate reciprocal (a few ulp of FP32; the accurate expf and
// division cost the up GEMM about 60 us at 4,096 columns, its epilogue sharing issue slots with the MMAs).
__device__ __forceinline__ float hc_collapse_sigmoid(float u) { return __fdividef(1.0F, 1.0F + __expf(-u)); }

// The collapse from the accumulators in place: a 64-row tile is the 4 streams of 16 features and each warp holds all 64
// rows (S::kWarpRows 64), so accumulator block mi is stream mi and a thread holds the 4 streams' u of each (feature,
// token) it owns. x = bf16(mean_s sigmoid(u_s) n_s) without shared memory or a barrier (so a persistent CTA's next tile
// streams in meanwhile), n_s the normalized value: the BF16 operand Rn the down GEMM read (`normalized`), or with
// `normalized` null f = (R r)(1 + w) recomputed from the residual, the inverse RMS and the norm weight (the norm kernel's
// FP32 values; the int8 operands keep no BF16 Rn).
template <class Norm>
struct HcCollapseEpilogue {
    const bf16* normalized; // [T][W], or null
    const bf16* residual;   // [T][W]
    const float* inverses;  // [T][S]
    const Norm* weight;     // [W]
    bf16* x;                // [T][H]

    template <class S, bool FullTokens>
    __device__ __forceinline__ void finish(unsigned char*, const float (&accum)[S::kMmaRows][S::kMmaTokens][4],
                                           int row_begin, int token_begin, int, int tokens, int warp,
                                           int lane) const {
        static_assert(S::kBlockRows == 64 && S::kWarpRows == 64 && S::kMmaRows == kStreams,
                      "a warp holds the 4 streams of 16 features");
        const int wn = warp % S::kWarpsTokens, gid = lane >> 2, lid = lane & 3;
        const int d0 = row_begin / kStreams;
        const bf16* values = normalized != nullptr ? normalized : residual;
        bf16 rv[S::kMmaTokens][4][kStreams];
#pragma unroll
        for (int ni = 0; ni < S::kMmaTokens; ++ni) {
#pragma unroll
            for (int e = 0; e < 4; ++e) {
                const int t = token_begin + wn * S::kWarpTokens + ni * 8 + 2 * lid + (e & 1);
                const int d = d0 + gid + 8 * (e >> 1);
#pragma unroll
                for (int s = 0; s < kStreams; ++s) {
                    rv[ni][e][s] = (FullTokens || t < tokens)
                                       ? values[static_cast<std::size_t>(t) * kWidth + static_cast<std::size_t>(s) * kHidden + d]
                                       : __float2bfloat16_rn(0.0F);
                }
            }
        }
        if (normalized != nullptr) {
#pragma unroll
            for (int ni = 0; ni < S::kMmaTokens; ++ni) {
#pragma unroll
                for (int e = 0; e < 4; ++e) {
                    const int t = token_begin + wn * S::kWarpTokens + ni * 8 + 2 * lid + (e & 1);
                    const int d = d0 + gid + 8 * (e >> 1);
                    if (!FullTokens && t >= tokens) { continue; }
                    float sum = 0.0F;
#pragma unroll
                    for (int s = 0; s < kStreams; ++s) {
                        sum += hc_collapse_sigmoid(accum[s][ni][e]) * __bfloat162float(rv[ni][e][s]);
                    }
                    x[static_cast<std::size_t>(t) * kHidden + d] = __float2bfloat16_rn(sum / static_cast<float>(kStreams));
                }
            }
            return;
        }
        float gain[2][kStreams];
#pragma unroll
        for (int h = 0; h < 2; ++h) {
#pragma unroll
            for (int s = 0; s < kStreams; ++s) {
                gain[h][s] = 1.0F + static_cast<float>(weight[s * kHidden + d0 + gid + 8 * h]);
            }
        }
#pragma unroll
        for (int ni = 0; ni < S::kMmaTokens; ++ni) {
#pragma unroll
            for (int p = 0; p < 2; ++p) {
                const int t = token_begin + wn * S::kWarpTokens + ni * 8 + 2 * lid + p;
                if (!FullTokens && t >= tokens) { continue; }
                const float4 r = *reinterpret_cast<const float4*>(inverses + static_cast<std::size_t>(t) * kStreams);
                const float rs[kStreams] = {r.x, r.y, r.z, r.w};
#pragma unroll
                for (int h = 0; h < 2; ++h) {
                    const int e = p + 2 * h;
                    const int d = d0 + gid + 8 * h;
                    float sum = 0.0F;
#pragma unroll
                    for (int s = 0; s < kStreams; ++s) {
                        const float f = __bfloat162float(rv[ni][e][s]) * rs[s] * gain[h][s];
                        sum += hc_collapse_sigmoid(accum[s][ni][e]) * f;
                    }
                    x[static_cast<std::size_t>(t) * kHidden + d] = __float2bfloat16_rn(sum / static_cast<float>(kStreams));
                }
            }
        }
    }
};

template <class S, class Epilogue>
void launch_up(const bf16* up, const bf16* mix, int T, const Epilogue& epilogue, cudaStream_t stream) {
    const Bf16TmaDescriptors descriptors{striped_map(up, kHidden, kRank, S::kBlockRows, S::kBlockK),
                                         plain_map(mix, T, kRank, S::kBlockTokens, S::kBlockK)};
    launch_tma<S, true>(descriptors, epilogue, kWidth, kRank, T, stream, true);
}

// ---- --a8-activations: m as one int8 code per 32 values, u on int8 tensor cores -------------------------------------

// The int8 down GEMM's tile epilogue under --a8-activations: m = SiLU(z / 4) in FP32, encoded for the int8 up GEMM with
// q8_dual_int8_encode's one-limb codec per token and 32 rank rows (a warp holds a group's 32 rows: kWarpRows a multiple
// of 32): codes [T][rank], biases [rank / 32][exp_stride / 2][4], bad [T] (cleared before the GEMM).
struct HcMixCodes {
    Q8DualInt8Planes planes;
};

struct HcEncodeMixEpilogue {
    template <class S, bool Full>
    __device__ __forceinline__ void finish_tile(const HcMixCodes& out, unsigned char*,
                                                const float (&acc)[S::kMmaRows][S::kMmaTokens][4], int row_begin,
                                                int token_begin, int, int tokens) const {
        static_assert(S::kWarpRows % 32 == 0, "a warp holds whole 32-row groups");
        const int tid = static_cast<int>(threadIdx.x), warp = tid >> 5, lane = tid & 31;
        const int wm = warp / S::kWarpGridTokens, wn = warp % S::kWarpGridTokens, gid = lane >> 2, lid = lane & 3;
#pragma unroll
        for (int j = 0; j < S::kMmaRows / 2; ++j) {
            const int row0  = row_begin + wm * S::kWarpRows + j * 32;
            const int group = row0 / 32;
#pragma unroll
            for (int ni = 0; ni < S::kMmaTokens; ++ni) {
#pragma unroll
                for (int parity = 0; parity < 2; ++parity) {
                    const int t = token_begin + wn * S::kWarpTokens + ni * 8 + 2 * lid + parity;
                    float m[4];
                    float amax  = 0.0F;
                    bool finite = true;
#pragma unroll
                    for (int v = 0; v < 4; ++v) {
                        m[v]   = hc_gate(acc[2 * j + (v >> 1)][ni][parity + 2 * (v & 1)]);
                        amax   = fmaxf(amax, fabsf(m[v]));
                        finite = finite && isfinite(m[v]);
                    }
#pragma unroll
                    for (int offset = 4; offset < 32; offset <<= 1) {
                        amax            = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFU, amax, offset));
                        const int other = __shfl_xor_sync(0xFFFFFFFFU, finite ? 1 : 0, offset);
                        finite          = finite && other != 0;
                    }
                    if (!Full && t >= tokens) { continue; }
                    int E = 0;
                    if (finite && amax > 0.0F) { E = max(-94, ((__float_as_int(amax) >> 23) & 0xFF) - 126); }
#pragma unroll
                    for (int v = 0; v < 4; ++v) {
                        const int row = row0 + (v >> 1) * 16 + gid + 8 * (v & 1);
                        int q         = finite ? max(-128, min(127, __float2int_rn(ldexpf(m[v], 7 - E)))) : 0;
                        out.planes.hi[static_cast<std::size_t>(t) * kRank + row] = static_cast<std::int8_t>(q);
                    }
                    if (gid == 0) {
                        const std::int32_t bias = ((143 - kQ8DualInt8Shift + E) << 23) | 0x400000;
                        const std::size_t pair =
                            static_cast<std::size_t>(group) * out.planes.exp_stride * 2 + (t >> 1) * 4 + (t & 1);
                        out.planes.hi_bias[pair]     = bias;
                        out.planes.hi_bias[pair + 2] = bias;
                        if (!finite) { out.planes.bad[t] = 1; }
                    }
                }
            }
        }
    }

    // The same encode on the tokens-as-A kernel's warp tile (q8_int8_tma.cuh): a warp's 32 rows are one group, and a
    // token's 32 values of it sit in the 4 lanes of its quad (8 each: rows mr * 8 + 2 lid + {0, 1}).
    template <class T, bool Full>
    __device__ __forceinline__ void finish_tma(const HcMixCodes& out, const float (&acc)[T::kMmaTokens][T::kMmaRows][4],
                                               int row0, int token0, int token_end, int gid, int lid) const {
        static_assert(T::kWarpRows == 32 && T::kMmaRows == 4, "a warp holds exactly one 32-row group");
        const int group = row0 / 32;
#pragma unroll
        for (int mt = 0; mt < T::kMmaTokens; ++mt) {
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                const int t = token0 + mt * 16 + gid + 8 * h;
                float m[8];
                float amax  = 0.0F;
                bool finite = true;
#pragma unroll
                for (int v = 0; v < 8; ++v) {
                    m[v]   = hc_gate(acc[mt][v >> 1][2 * h + (v & 1)]);
                    amax   = fmaxf(amax, fabsf(m[v]));
                    finite = finite && isfinite(m[v]);
                }
#pragma unroll
                for (int offset = 1; offset < 4; offset <<= 1) {
                    amax            = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFU, amax, offset));
                    const int other = __shfl_xor_sync(0xFFFFFFFFU, finite ? 1 : 0, offset);
                    finite          = finite && other != 0;
                }
                if (!Full && t >= token_end) { continue; }
                int E = 0;
                if (finite && amax > 0.0F) { E = max(-94, ((__float_as_int(amax) >> 23) & 0xFF) - 126); }
#pragma unroll
                for (int mr = 0; mr < 4; ++mr) {
                    const int q0 = finite ? max(-128, min(127, __float2int_rn(ldexpf(m[2 * mr], 7 - E)))) : 0;
                    const int q1 = finite ? max(-128, min(127, __float2int_rn(ldexpf(m[2 * mr + 1], 7 - E)))) : 0;
                    const auto pair = static_cast<unsigned short>((q0 & 0xFF) | ((q1 & 0xFF) << 8));
                    *reinterpret_cast<unsigned short*>(out.planes.hi + static_cast<std::size_t>(t) * kRank + row0 + mr * 8 +
                                                       2 * lid) = pair;
                }
                if (lid == 0) {
                    const std::int32_t bias = ((143 - kQ8DualInt8Shift + E) << 23) | 0x400000;
                    const std::size_t pair =
                        static_cast<std::size_t>(group) * out.planes.exp_stride * 2 + (t >> 1) * 4 + (t & 1);
                    out.planes.hi_bias[pair]     = bias;
                    out.planes.hi_bias[pair + 2] = bias;
                    if (!finite) { out.planes.bad[t] = 1; }
                }
            }
        }
    }
};

// The int8 up GEMM's schedule names for HcCollapseEpilogue: a 64-row tile of the 4 streams' 16 features, one warp row.
template <class Tile>
struct HcUpInt8Schedule {
    static constexpr int kBlockRows   = Tile::BM;
    static constexpr int kBlockTokens = Tile::BN;
    static constexpr int kWarpRows    = Tile::WM;
    static constexpr int kWarpTokens  = Tile::WN;
    static constexpr int kWarpsTokens = Tile::WARPS_N;
    static constexpr int kMmaRows     = Tile::MT;
    static constexpr int kMmaTokens   = Tile::NT;
};

// u = W_up m on int8 tensor cores (W_up's Q8 codes and FP16 scales as stored, m's one-limb codes), the tile's rows the
// 4 streams of 16 features (the ring's striped rows), then the collapse in registers from the FP32 u.
using HcUpInt8Tile = GemmCfg<64, 128, 64, 64, 16, 2, 1, false, true, false>;
static_assert(HcUpInt8Schedule<HcUpInt8Tile>::kBlockTokens == HcUpInt8Tile::BN);
using HcUpInt8Ring = Q8DualInt8Ring<HcUpInt8Tile, kQ8DualInt8Stages, kQ8DualInt8ProducerWarps, 1>;
static_assert(kQ8DualInt8RegistersFit<HcUpInt8Ring>);

template <bool Full, class Norm>
__global__ __launch_bounds__(HcUpInt8Ring::kThreads, 1) void hc_up_int8_kernel(Q8LinearOperands up, Q8DualInt8X m,
                                                                                HcCollapseEpilogue<Norm> collapse, int T) {
    using Ring = HcUpInt8Ring;
    using Tile = HcUpInt8Tile;
    Ring::init();
    // Persistent: CTA b takes tiles b, b + gridDim.x, ... (row-fast), its ring position running on across them, so a
    // tile's collapse runs beside the next tile's copies.
    constexpr int kRowTiles = kWidth / Tile::BM;
    const int tiles   = kRowTiles * ((T + Tile::BN - 1) / Tile::BN);
    const int k_tiles = up.padded_k / Tile::BK;
    if (Ring::producer()) {
        asm volatile("setmaxnreg.dec.sync.aligned.u32 %0;\n" : : "n"(kQ8DualInt8ProducerRegs) : "memory");
        int step = 0;
        for (int tile = static_cast<int>(blockIdx.x); tile < tiles; tile += static_cast<int>(gridDim.x), step += k_tiles) {
            const int row0 = (tile % kRowTiles) * Tile::BM, col0 = (tile / kRowTiles) * Tile::BN;
            Ring::template produce<kHidden>(up, m, row0, col0, Full ? Tile::BN : min(Tile::BN, T - col0), k_tiles, step);
        }
        return;
    }
    asm volatile("setmaxnreg.inc.sync.aligned.u32 %0;\n" : : "n"(kQ8DualInt8ConsumerRegs) : "memory");
    constexpr float kUnshift = static_cast<float>(1 << kQ8DualInt8Shift);
    const int warp = static_cast<int>(threadIdx.x) >> 5, lane = static_cast<int>(threadIdx.x) & 31;
    const float nan = __int_as_float(0x7FC00000);
    int step = 0;
    for (int tile = static_cast<int>(blockIdx.x); tile < tiles; tile += static_cast<int>(gridDim.x), step += k_tiles) {
        const int row0 = (tile % kRowTiles) * Tile::BM, col0 = (tile / kRowTiles) * Tile::BN;
        float acc[Tile::MT][Tile::NT][4] = {};
        Ring::consume(acc, k_tiles, step);
#pragma unroll
        for (int ni = 0; ni < Tile::NT; ++ni) {
            const int t     = col0 + (warp % Tile::WARPS_N) * Tile::WN + ni * 8 + 2 * (lane & 3);
            const bool bad0 = (Full || t < T) && m.bad[t] != 0, bad1 = (Full || t + 1 < T) && m.bad[t + 1] != 0;
#pragma unroll
            for (int mi = 0; mi < Tile::MT; ++mi) {
#pragma unroll
                for (int e = 0; e < 4; ++e) {
                    acc[mi][ni][e] = ((e & 1) ? bad1 : bad0) ? nan : acc[mi][ni][e] * kUnshift;
                }
            }
        }
        collapse.template finish<HcUpInt8Schedule<Tile>, Full>(nullptr, acc, row0, col0, kWidth, T, warp, lane);
    }
}

template <class Norm>
void launch_up_int8(const Weight& up, const Q8DualInt8Planes& m, int T, const HcCollapseEpilogue<Norm>& collapse,
                    cudaStream_t stream) {
    const Q8LinearOperands operands{nullptr, static_cast<const std::uint8_t*>(up.qdata),
                                    static_cast<const std::uint8_t*>(up.scales), kWidth, kRank, T, up.padded_shape[1]};
    const int tiles = kWidth / HcUpInt8Tile::BM * div_up(T, HcUpInt8Tile::BN);
    const dim3 grid(static_cast<unsigned>(std::min(tiles, sm_count())));
    const auto launch = [&]<bool Full>() {
        constexpr auto kernel = hc_up_int8_kernel<Full, Norm>;
        kernel<<<grid, HcUpInt8Ring::kThreads, reserve_dynamic_shared<kernel, HcUpInt8Ring::kSharedBytes>(), stream>>>(
            operands, m.view(), collapse, T);
        CUDA_CHECK(cudaGetLastError());
    };
    T % HcUpInt8Tile::BN == 0 ? launch.template operator()<true>() : launch.template operator()<false>();
}

// The injection rows' operands: the combined matrix's rows [rank, rank + 4) or a matrix of their own (a bf16_p12 one
// decoded to BF16 first; a combined bf16_p12 matrix's rows read from its decoded copy, `decoded`).
int inject_kind(const Weight& w) { return q8_rowsplit(w) ? 1 : 2; }

HcInjectRows inject_operands(const Weight& w, int first_row, const bf16* decoded, WorkspaceArena& workspace,
                             cudaStream_t stream) {
    HcInjectRows rows;
    if (q8_rowsplit(w)) {
        rows.padded_k = w.padded_shape[1];
        rows.codes    = static_cast<const std::uint8_t*>(w.qdata) + static_cast<std::size_t>(first_row) * rows.padded_k;
        rows.scales   = static_cast<const std::uint8_t*>(w.scales) +
                      static_cast<std::size_t>(first_row) * (rows.padded_k / 32) * 2;
    } else if (bf16_contiguous(w)) {
        rows.values = static_cast<const bf16*>(w.qdata) + static_cast<std::size_t>(first_row) * kWidth;
    } else {
        rows.values = (decoded != nullptr ? decoded : decode(w, w.n, workspace, stream)) +
                      static_cast<std::size_t>(first_row) * kWidth;
    }
    return rows;
}

} // namespace

bool hc_prefill_supported(const Weight& down, const Weight* inject_rows, const Weight& up, std::int32_t hidden,
                          std::int32_t streams, std::int32_t rank, std::int32_t columns, LinearPolicy policy) noexcept {
    if (streams != kStreams || hidden != kHidden || rank != kRank || columns <= kHcPrefillMinColumns ||
        !valid_linear_policy(policy) || column_invariant(policy) || policy == LinearPolicy::A8Only) {
        return false;
    }
    if (inject_rows != nullptr &&
        (!decodable(*inject_rows) || inject_rows->n != kStreams || inject_rows->k != kWidth || down.n != kRank)) {
        return false;
    }
    return decodable(down) && decodable(up) && down.k == kWidth && (down.n == kRank || down.n == kRank + kStreams) &&
           up.n == kWidth && up.k == kRank;
}

HcActivations hc_prefill_activations(const Weight& down, const Weight& up, LinearRoutes routes) noexcept {
    if (!q8_rowsplit(down) || down.padded_shape[1] != kWidth || !q8_rowsplit(up) || up.padded_shape[1] != kRank) {
        return HcActivations::Bf16;
    }
    return has_route(routes, LinearRoutes::Q8Int8) ? HcActivations::Int8 : HcActivations::Bf16;
}

std::size_t hc_prefill_workspace_bytes(const Weight& down, const Weight* inject_rows, const Weight& up,
                                       std::int32_t columns, LinearRoutes routes) noexcept {
    const auto T                  = static_cast<std::size_t>(columns);
    const HcActivations operand   = hc_prefill_activations(down, up, routes);
    std::size_t bytes             = align256(T * kStreams * 4);
    // m: BF16 for the BF16 up GEMM (W_up decoded), or one-limb codes for the int8 one (--a8-activations).
    bytes += operand == HcActivations::Int8 ? align256(q8_dual_int8_planes_bytes(kRank, columns, 1))
                                            : decoded_bytes(up, kWidth) + align256(T * kRank * 2);
    if (inject_rows != nullptr && !q8_rowsplit(*inject_rows) && !bf16_contiguous(*inject_rows)) {
        bytes += align256(matrix_bytes(kStreams, kWidth));
    }
    if (operand == HcActivations::Bf16) {
        bytes += decoded_bytes(down, kRank) + align256(T * kWidth * 2);
    } else {
        bytes += align256(q8_dual_int8_planes_bytes(kWidth, columns, 1));
    }
    return bytes;
}

void hc_prefill(Tensor& residual, const Tensor& norm_weight, float eps, const Tensor* y, const Tensor* pending,
                const MoeCombinePending* moe, const Weight& down, const Weight* inject_rows, const Weight& up, Tensor& x,
                Tensor* inject, LinearRoutes routes, WorkspaceArena& workspace, cudaStream_t stream) {
    const std::int32_t T = residual.ne[1];
    const bool fp32_norm = norm_weight.dtype == DType::FP32;
    if (!hc_prefill_supported(down, inject_rows, up, x.ne[0], kStreams, kRank, T, LinearPolicy::A16Only) ||
        residual.ne[0] != kWidth || x.ne[1] != T || norm_weight.ne[0] != kWidth ||
        (inject != nullptr) != (inject_rows != nullptr || down.n == kRank + kStreams) ||
        (y != nullptr && moe != nullptr) || ((y != nullptr || moe != nullptr) != (pending != nullptr)) ||
        reinterpret_cast<std::uintptr_t>(norm_weight.data) % 16 != 0) {
        throw std::invalid_argument("hyper_connection: prefill route shapes disagree");
    }
    if (moe != nullptr) {
        const std::int64_t K = kHyperConnectionCombineTopK;
        const auto aligned   = [](const Tensor& t) { return reinterpret_cast<std::uintptr_t>(t.data) % 16 == 0; };
        if (pending->ne[0] != kStreams || pending->ne[1] != T || moe->routed.dtype != DType::BF16 ||
            moe->routed.ne[0] != kHidden || moe->routed.ne[1] != K * T || moe->shared.dtype != DType::BF16 ||
            moe->shared.ne[0] != kHidden || moe->shared.ne[1] != T || moe->weights.dtype != DType::FP32 ||
            moe->weights.numel() != K * T || moe->shared_gate.dtype != DType::FP32 || moe->shared_gate.numel() != T ||
            !moe->routed.is_contiguous() || !moe->shared.is_contiguous() || !moe->weights.is_contiguous() ||
            !moe->shared_gate.is_contiguous() || !aligned(moe->routed) ||
            !aligned(moe->shared)) {
            throw std::invalid_argument("hyper_connection: the prefill route's pending MoE combine disagrees with the call");
        }
        const auto fits = [](const CombineLora::Part& p) {
            return p.rank == 0 || (p.rank > 0 && p.rank <= kCombineLoraMaxRank && p.a != nullptr && p.b != nullptr && reinterpret_cast<std::uintptr_t>(p.a) % 16 == 0 &&
                                   reinterpret_cast<std::uintptr_t>(p.b) % 16 == 0);
        };
        if (moe->lora.present() && (moe->lora.entries != K * T || moe->lora.inter <= 0 || moe->lora.inter % 8 != 0 || !fits(moe->lora.routed) || !fits(moe->lora.shared) ||
                                    reinterpret_cast<std::uintptr_t>(moe->lora.h) % 16 != 0 || (moe->lora.routed.rank > 0 && !moe->lora.routed.a_shared && moe->lora.ids == nullptr))) {
            throw std::invalid_argument("hyper_connection: the pending combine's down terms are not CombineLora's");
        }
    }
    if (y != nullptr && (y->ne[0] != kHidden || y->ne[1] != T || pending->ne[0] != kStreams || pending->ne[1] != T)) {
        throw std::invalid_argument("hyper_connection: the prefill route's pending inject disagrees with the call");
    }
    const HcActivations operand = hc_prefill_activations(down, up, routes);
    const int limbs = operand == HcActivations::Bf16 ? 0 : 1;
    const bf16* up_bf16 = limbs == 1 ? nullptr : decode(up, kWidth, workspace, stream);
    HcNormOperands o{};
    o.residual = static_cast<bf16*>(residual.data);
    o.y        = y != nullptr ? static_cast<const bf16*>(y->data) : nullptr;
    o.pending  = pending != nullptr ? static_cast<const float*>(pending->data) : nullptr;
    if (moe != nullptr) {
        o.routed  = static_cast<const bf16*>(moe->routed.data);
        o.weights = static_cast<const float*>(moe->weights.data);
        o.gate    = static_cast<const float*>(moe->shared_gate.data);
        o.shared  = static_cast<const bf16*>(moe->shared.data);
        o.lora    = moe->lora;
    }
    o.weight   = norm_weight.data;
    o.eps      = eps;
    const bf16* down_bf16 = limbs == 0 ? decode(down, kRank, workspace, stream) : nullptr;
    int kind              = 0;
    if (inject != nullptr) {
        const Weight& rows = inject_rows != nullptr ? *inject_rows : down;
        kind               = inject_kind(rows);
        o.rows             = inject_operands(rows, inject_rows != nullptr ? 0 : kRank,
                                             inject_rows != nullptr ? nullptr : down_bf16, workspace, stream);
        o.inject           = static_cast<float*>(inject->data);
    }
    o.inverses = static_cast<float*>(workspace.alloc_bytes(static_cast<std::size_t>(T) * kStreams * 4).data);
    if (limbs == 0) {
        o.normalized = static_cast<bf16*>(workspace.alloc_bytes(static_cast<std::size_t>(T) * kWidth * 2).data);
    } else {
        const DeviceSpan span = workspace.alloc_bytes(q8_dual_int8_planes_bytes(kWidth, T, limbs));
        o.planes              = carve_q8_dual_int8_planes(span.data, kWidth, T, limbs);
    }
    auto* mix = limbs == 1 ? nullptr : static_cast<bf16*>(workspace.alloc_bytes(static_cast<std::size_t>(T) * kRank * 2).data);
    // --a8-activations: m as one-limb codes for the int8 up GEMM. The up GEMM reads the flags of columns below T only.
    Q8DualInt8Planes codes{};
    if (limbs == 1) {
        const DeviceSpan span = workspace.alloc_bytes(q8_dual_int8_planes_bytes(kRank, T, 1));
        codes                 = carve_q8_dual_int8_planes(span.data, kRank, T, 1);
        o.clear_bad           = codes.bad;
    }
    fp32_norm ? launch_norm<float>(o, kind, limbs, T, stream) : launch_norm<bf16>(o, kind, limbs, T, stream);
    // Tiles by width (bench/ops/hyper_connection_bench.cu, RTX 5090, 2026-12-05; every tile gives the same bits): the
    // BF16 down GEMM 64 x 64 (3 stages, 2 CTAs an SM) to 2,048 columns, then 64 x 128 (measured against 128 x 64,
    // 128 x 128 and 64 x 96); the int8 one below; the up GEMMs below.
    if (limbs == 0) {
        if (T <= 2048) {
            launch_down_bf16<Bf16A16TmaMmaSchedule<64, 64, 64, 32, 32, 3, 2>>(down_bf16, o.normalized, T, mix, stream);
        } else {
            launch_down_bf16<Bf16A16TmaMmaSchedule<64, 128, 64, 32, 32, 2, 1>>(down_bf16, o.normalized, T, mix, stream);
        }
    }
    if (limbs == 1) {
        const Q8LinearOperands operands{nullptr, static_cast<const std::uint8_t*>(down.qdata),
                                        static_cast<const std::uint8_t*>(down.scales), kRank, kWidth, T,
                                        down.padded_shape[1]};
        // The tokens-as-A TMA kernel, 64 weight rows x 128 tokens a CTA (hyper_connection_bench, RTX 5090, 2026-12-07,
        // the whole mix: 4,096 columns 245.6 -> 227.7 us against the cp.async ring of 128 x 64 tiles, 128 x 64 TMA
        // 229.3; 1,024: 104.8 -> 84.5; 8,192: 509 -> 474; the same bits).
        // Where 64-token tiles make at most one wave (128 CTAs of 64 rows x 64 tokens at 2,048 columns) they replace the
        // 64 x 128 tile, which fills only 64 of the 170 SMs there (hyper_connection_bench, RTX 5090, 2026-12-17: the down
        // GEMM 0.976 of the 128-token tile, end to end +1.0 %; every output's K chain is the same whatever the tile, so
        // the same bits).
        if (kRank / 64 * div_up(T, 64) <= sm_count()) {
            launch_q8_int8_tma<Q8Int8TmaTileT<2, 4, 32, 16>>(operands, o.planes.view(), HcMixCodes{codes},
                                                              HcEncodeMixEpilogue{}, 0, T, stream);
        } else {
            launch_q8_int8_tma<Q8Int8TmaTileT<2, 4, 32, 32>>(operands, o.planes.view(), HcMixCodes{codes},
                                                              HcEncodeMixEpilogue{}, 0, T, stream);
        }
        if (fp32_norm) {
            launch_up_int8(up, codes, T, HcCollapseEpilogue<float>{nullptr, o.residual, o.inverses,
                                                                   static_cast<const float*>(norm_weight.data),
                                                                   static_cast<bf16*>(x.data)}, stream);
        } else {
            launch_up_int8(up, codes, T, HcCollapseEpilogue<bf16>{nullptr, o.residual, o.inverses,
                                                                  static_cast<const bf16*>(norm_weight.data),
                                                                  static_cast<bf16*>(x.data)}, stream);
        }
        return;
    }
    const auto up_collapse = [&](const auto& collapse) {
        if (T <= 2048) {
            launch_up<Bf16A16TmaMmaSchedule<64, 64, 64, 64, 16, 2, 3>>(up_bf16, mix, T, collapse, stream);
        } else {
            launch_up<Bf16A16TmaMmaSchedule<64, 128, 64, 64, 32, 2, 2>>(up_bf16, mix, T, collapse, stream);
        }
    };
    if (fp32_norm) {
        up_collapse(HcCollapseEpilogue<float>{o.normalized, o.residual, o.inverses,
                                              static_cast<const float*>(norm_weight.data), static_cast<bf16*>(x.data)});
    } else {
        up_collapse(HcCollapseEpilogue<bf16>{o.normalized, o.residual, o.inverses,
                                             static_cast<const bf16*>(norm_weight.data), static_cast<bf16*>(x.data)});
    }
}

} // namespace infernix::ops::detail
