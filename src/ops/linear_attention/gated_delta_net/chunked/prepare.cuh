#pragma once

// One chunk of one Q/K head: its packet and Gram matrices once, then each value head's gates and
// control matrices (the per-Q/K-head structure of NInfer's chunk_prepare.cuh, Apache-2.0). The
// arithmetic is Infernix's (launch.h). Shared by the prepare kernel and the fused chunked kernel's
// prepare CTAs (recurrence.cu); any block size that is a multiple of 32 threads, at least 64.
#include "ops/linear_attention/gated_delta_net/chunked/launch.h"
#include "ops/common/math.cuh"
#include "ops/common/mma.cuh"
#include "ops/common/warp.cuh"

#include <cuda_fp16.h>

namespace infernix::ops::detail::gated_delta_net::chunked {

// Warps that prepare value heads (each with its own scratch); the others only load and form the Gram matrices.
inline constexpr int kHeadWarps = 4;

// One warp's value head: its control chunk (published with 16-byte copies) and scratch.
struct PrepareHead {
    ControlChunk control;
    float gate[kChunkSize]; // G_i, log space
    float beta[kChunkSize];
    float lower[kChunkSize * kChunkSize];
};

struct PrepareShared {
    QkChunk qk;
    float q_norm[kChunkSize], k_norm[kChunkSize]; // inverse norms (raw packet), else 1
    // dot(K_r, K_c) and dot(Q_r, K_c) with the rows' inverse norms applied, row-major.
    float kk[kChunkSize * kChunkSize];
    float qk_dot[kChunkSize * kChunkSize];
    PrepareHead head[kHeadWarps];
};

// Fp16Packet (GdnChunkArithmetic::Fp16Accumulate): the packet's 16-bit elements hold the normalized Q/K in FP16,
// published to the workspace. Otherwise (GdnChunkArithmetic::Compensated) the packet is the raw BF16 Q/K (the
// recurrence copies it from the input) and the control rows carry the inverse norms, which scale the Gram dot
// products after the MMA (the products of BF16 inputs are exact in FP32). Every thread of the block calls it; it
// ends with a block barrier after the last control store.
template <bool Normalize, bool Fp16Packet>
__device__ __forceinline__ void prepare_chunk(const Arguments& args, QkChunk* __restrict__ qk_workspace,
                                              ControlChunk* __restrict__ control_workspace, PrepareShared& sm,
                                              int qh, int chunk) {
    constexpr bool raw_packet = !Fp16Packet;
    const int tid = threadIdx.x, lane = tid & 31, warp = tid / 32, warps = blockDim.x / 32;
    const int start = chunk * kChunkSize, length = min(kChunkSize, args.tokens - start);
    const int group  = args.value_heads / args.qk_heads;
    const int chunks = chunk_count(args.tokens);

    // 256 virtual threads, 16 a row; a block of fewer threads takes several passes (whole warps each).
    for (int v = tid; v < 256; v += blockDim.x) {
        const int row = v / 16, col = (v & 15) * 8;
        const auto qo = (static_cast<std::int64_t>(start + row) * args.qk_heads + qh) * kStateDim;
        float q[8]{}, k[8]{};
        if (row < length) {
            const uint4 qp = load_vec<uint4>(args.q + qo + col);
            const uint4 kp = load_vec<uint4>(args.k + qo + col);
            const auto* qb = reinterpret_cast<const __nv_bfloat16*>(&qp);
            const auto* kb = reinterpret_cast<const __nv_bfloat16*>(&kp);
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                q[i] = __bfloat162float(qb[i]);
                k[i] = __bfloat162float(kb[i]);
            }
        }
        float q_norm = 1.0F, k_norm = 1.0F; // inverse norms (the raw packet applies them after the products)
        if constexpr (Normalize) {
            float qs = 0, ks = 0;
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                qs = fmaf(q[i], q[i], qs);
                ks = fmaf(k[i], k[i], ks);
            }
            qs             = warp_sum<16>(qs);
            ks             = warp_sum<16>(ks);
            const float qi = rsqrtf(qs + kNormEps), ki = rsqrtf(ks + kNormEps);
            if constexpr (raw_packet) {
                q_norm = qi;
                k_norm = ki;
            } else {
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    q[i] *= qi;
                    k[i] *= ki;
                }
            }
        }
        if ((v & 15) == 0) {
            sm.q_norm[row] = q_norm;
            sm.k_norm[row] = k_norm;
        }
        uint4 qv, kv;
        auto* qw = reinterpret_cast<unsigned*>(&qv);
        auto* kw = reinterpret_cast<unsigned*>(&kv);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            if constexpr (Fp16Packet) {
                qw[i] = __half_as_ushort(__float2half_rn(q[2 * i])) |
                        (static_cast<unsigned>(__half_as_ushort(__float2half_rn(q[2 * i + 1]))) << 16);
                kw[i] = __half_as_ushort(__float2half_rn(k[2 * i])) |
                        (static_cast<unsigned>(__half_as_ushort(__float2half_rn(k[2 * i + 1]))) << 16);
            } else {
                qw[i] = pack_bf16x2(q[2 * i], q[2 * i + 1]);
                kw[i] = pack_bf16x2(k[2 * i], k[2 * i + 1]);
            }
        }
        // vector_index swizzles whole 8-element groups, so a thread's eight coordinates stay contiguous.
        const int idx = vector_index(row, col);
        store_vec(sm.qk.q + idx, qv);
        store_vec(sm.qk.k + idx, kv);
        if constexpr (Fp16Packet) {
            auto& packet = qk_workspace[static_cast<std::int64_t>(qh) * chunks + chunk];
            store_vec(packet.q + idx, qv);
            store_vec(packet.k + idx, kv);
        }
    }
    __syncthreads();

    // The Gram matrices of the represented Q/K the recurrence loads, once per Q/K head.
    if (warp < 2) {
        const auto* a = warp == 0 ? sm.qk.k : sm.qk.q;
        float acc[2][4]{};
#pragma unroll
        for (int offset = 0; offset < kStateDim; offset += 16) {
            unsigned af[4];
            ldmatrix_x4(af[0], af[1], af[2], af[3],
                        smem_addr(a + vector_index((lane & 7) + ((lane >> 3) & 1) * 8, offset + (lane >> 4) * 8)));
#pragma unroll
            for (int n = 0; n < 2; ++n) {
                unsigned bf[2];
                ldmatrix_x2(bf[0], bf[1],
                            smem_addr(sm.qk.k + vector_index(n * 8 + (lane & 7), offset + ((lane >> 3) & 1) * 8)));
                if constexpr (Fp16Packet)
                    mma_f16(acc[n][0], acc[n][1], acc[n][2], acc[n][3], af[0], af[1], af[2], af[3], bf[0], bf[1]);
                else
                    mma_bf16(acc[n][0], acc[n][1], acc[n][2], acc[n][3], af[0], af[1], af[2], af[3], bf[0], bf[1]);
            }
        }
#pragma unroll
        for (int n = 0; n < 2; ++n) {
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const int r = lane / 4 + (i / 2) * 8;
                const int c = n * 8 + (lane & 3) * 2 + (i & 1);
                // A raw packet's dot products take their rows' inverse norms (K K for L, Q K for mqk).
                float value = acc[n][i];
                if constexpr (raw_packet) value *= (warp == 0 ? sm.k_norm[r] : sm.q_norm[r]) * sm.k_norm[c];
                (warp == 0 ? sm.kk : sm.qk_dot)[r * kChunkSize + c] = value;
            }
        }
    }
    __syncthreads();

    // Each head warp prepares value heads of the group independently.
    const int head_warps = min(warps, kHeadWarps);
    if (warp < head_warps) {
        PrepareHead& hs = sm.head[warp];
        for (int head = qh * group + warp; head < (qh + 1) * group; head += head_warps) {
            if (lane < kChunkSize) {
                const auto off = static_cast<std::int64_t>(start + lane) * args.value_heads + head;
                float g        = lane < length ? args.g[off] : 0.0F;
                hs.beta[lane]  = lane < length ? args.beta[off] : 0.0F;
#pragma unroll
                for (int offset = 1; offset < kChunkSize; offset <<= 1) {
                    const float previous = __shfl_up_sync(0xffffU, g, offset, kChunkSize);
                    if (lane >= offset) g += previous;
                }
                hs.gate[lane]                 = g;
                const float prefix            = exp2_approx(g * kLog2E);
                const float last              = __shfl_sync(0xffffU, g, kChunkSize - 1, kChunkSize);
                hs.control.prefix[lane]       = prefix;
                hs.control.suffix[lane]       = exp2_approx((last - g) * kLog2E) * sm.k_norm[lane];
                hs.control.key_prefix[lane]   = prefix * sm.k_norm[lane];
                hs.control.query_prefix[lane] = prefix * sm.q_norm[lane];
            }
            __syncwarp();
#pragma unroll
            for (int i = 0; i < kChunkSize * kChunkSize / 32; ++i) {
                const int e = i * 32 + lane, r = e / kChunkSize, c = e % kChunkSize;
                // Do not evaluate upper-triangle exponentials: g can be strongly negative.
                const float decay = r >= c ? exp2_approx((hs.gate[r] - hs.gate[c]) * kLog2E) : 0.0F;
                const float kk    = r >= c ? sm.kk[e] * decay : 0.0F;
                hs.lower[e]       = r > c ? hs.beta[r] * kk : 0.0F;
                hs.control.mqk[control_fragment_index(r, c)] = r >= c ? sm.qk_dot[e] * decay : 0.0F;
            }
            __syncwarp();
            // solve = (I + L)^-1 diag(beta) by forward substitution, one column a lane (held in registers),
            // stored in fragment order.
            {
                const int c = lane & 15;
                float column[kChunkSize];
#pragma unroll
                for (int r = 0; r < kChunkSize; ++r) {
                    float value = r == c ? 1.0F : 0.0F;
#pragma unroll
                    for (int j = 0; j < r; ++j) value = fmaf(-hs.lower[r * kChunkSize + j], column[j], value);
                    column[r] = value;
                }
                if (lane < 16) {
                    const float beta = hs.beta[c];
#pragma unroll
                    for (int r = 0; r < kChunkSize; ++r)
                        hs.control.solve[control_fragment_index(r, c)] = column[r] * beta;
                }
            }
            __syncwarp();
            auto* dst =
                reinterpret_cast<uint4*>(control_workspace + static_cast<std::int64_t>(head) * chunks + chunk);
            const auto* src = reinterpret_cast<const uint4*>(&hs.control);
#pragma unroll
            for (int i = lane; i < static_cast<int>(sizeof(ControlChunk) / 16); i += 32) dst[i] = src[i];
            __syncwarp();
        }
    }
    __syncthreads();
}

} // namespace infernix::ops::detail::gated_delta_net::chunked
