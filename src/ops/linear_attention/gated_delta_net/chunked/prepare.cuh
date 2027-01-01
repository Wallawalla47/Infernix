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
    float q_norm[kChunkSize], k_norm[kChunkSize]; // each packet row's factor (prepare_chunk)
    // dot(K_r, K_c) and dot(Q_r, K_c) with the rows' factors applied, row-major.
    float kk[kChunkSize * kChunkSize];
    float qk_dot[kChunkSize * kChunkSize];
    PrepareHead head[kHeadWarps];
};

// The largest power of two not above x (x positive and normal).
__device__ __forceinline__ float power_of_two_floor(float x) {
    return __uint_as_float(__float_as_uint(x) & 0x7f800000U);
}

// 1/p for a power of two p = 2^e, -126 < e < 127, exactly (its exponent field negated); no division.
__device__ __forceinline__ float power_of_two_reciprocal(float p) {
    return __uint_as_float(0x7f000000U - __float_as_uint(p));
}

__device__ __forceinline__ unsigned pack_f16x2_rn(float lo, float hi) {
    unsigned out;
    asm("cvt.rn.f16x2.f32 %0, %1, %2;\n" : "=r"(out) : "f"(hi), "f"(lo));
    return out;
}

// One value head's control chunk from a warp's gates: lane r < 16 brings step r's log decay `g` and `step_beta` (zero past the
// call's last step). kk_dot and qk_dot are the chunk's dot(K_r, K_c) and dot(Q_r, K_c) with the rows' factors applied; gate, beta and
// lower are the warp's scratch. Every lane calls it.
__device__ __forceinline__ void control_chunk(ControlChunk& control, float (&gate)[kChunkSize], float (&beta)[kChunkSize],
                                              float (&lower)[kChunkSize * kChunkSize], const float* kk_dot, const float* qk_dot,
                                              const float* k_norm, const float* q_norm, float g, float step_beta, int lane) {
    // Once a large reset dominates a prefix, subtracting two such prefixes can lose
    // ordinary decays entirely. Keep the incoming-state scan, but sum the short
    // open-left intervals from the original gates in those chunks.
    const float step = g;
    if (lane < kChunkSize) {
        beta[lane] = step_beta;
#pragma unroll
        for (int offset = 1; offset < kChunkSize; offset <<= 1) {
            const float previous = __shfl_up_sync(0xffffU, g, offset, kChunkSize);
            if (lane >= offset) g += previous;
        }
    }
    const bool reset = __any_sync(0xffffffffU, lane < kChunkSize && g < -128.0F);
    if (lane < kChunkSize) {
        gate[lane]                 = reset ? step : g;
        const float prefix         = exp2_approx(g * kLog2E);
        const float last           = __shfl_sync(0xffffU, g, kChunkSize - 1, kChunkSize);
        control.prefix[lane]       = prefix;
        if (!reset) { control.suffix[lane] = exp2_approx((last - g) * kLog2E) * k_norm[lane]; }
        control.key_prefix[lane]   = prefix * k_norm[lane];
        control.query_prefix[lane] = prefix * q_norm[lane];
    }
    __syncwarp();
    if (reset) {
#pragma unroll 1
        for (int e = lane; e < kChunkSize * kChunkSize; e += 32) {
            const int r = e / kChunkSize, c = e % kChunkSize;
            float interval = 0.0F;
#pragma unroll 1
            for (int j = c + 1; j <= r; ++j) { interval += gate[j]; }
            lower[e] = interval;
            if (r == kChunkSize - 1) { control.suffix[c] = exp2_approx(interval * kLog2E) * k_norm[c]; }
        }
    }
#pragma unroll
    for (int i = 0; i < kChunkSize * kChunkSize / 32; ++i) {
        const int e = i * 32 + lane, r = e / kChunkSize, c = e % kChunkSize;
        // Do not evaluate upper-triangle exponentials: g can be strongly negative.
        const float decay = r >= c ? exp2_approx((reset ? lower[e] : gate[r] - gate[c]) * kLog2E) : 0.0F;
        const float kk    = r >= c ? kk_dot[e] * decay : 0.0F;
        lower[e]          = r > c ? beta[r] * kk : 0.0F;
        control.mqk[control_fragment_index(r, c)] = r >= c ? qk_dot[e] * decay : 0.0F;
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
            for (int j = 0; j < r; ++j) value = fmaf(-lower[r * kChunkSize + j], column[j], value);
            column[r] = value;
        }
        if (lane < 16) {
            const float scale = beta[c];
#pragma unroll
            for (int r = 0; r < kChunkSize; ++r)
                control.solve[control_fragment_index(r, c)] = column[r] * scale;
        }
    }
}

// Publishes the chunk's FP16 Q/K packet (shared by both arithmetics: each row scaled by a power of two, below)
// and every value head's control chunk, whose rows carry the packet rows' remaining factors. Every thread of the
// block calls it; it ends with a block barrier after the last control store.
template <bool Normalize>
__device__ __forceinline__ void prepare_chunk(const Arguments& args, QkChunk* __restrict__ qk_workspace,
                                              ControlChunk* __restrict__ control_workspace, PrepareShared& sm,
                                              int qh, int chunk) {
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
        // Each row is scaled by the power of two p that puts its norm in (1/2, 1] (p <= 1/norm < 2p), which is
        // exact, so the FP16 packet holds the represented BF16 coordinates (BF16's 8 significant bits fit
        // FP16's 11) unless one falls below FP16's normal range relative to its row's norm: 2^-14, where its
        // error is at most 2^-25 of the norm. The row factor left (1/(p norm) normalized, else 1/p) multiplies
        // each product in FP32: the Gram dot products here, the prediction and readout rows and the update's
        // Delta columns in the recurrence.
        float qs = 0, ks = 0;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            qs = fmaf(q[i], q[i], qs);
            ks = fmaf(k[i], k[i], ks);
        }
        qs             = warp_sum<16>(qs);
        ks             = warp_sum<16>(ks);
        const float qi = rsqrtf(qs + kNormEps), ki = rsqrtf(ks + kNormEps);
        const float qp = power_of_two_floor(qi), kp = power_of_two_floor(ki);
        const float qr = power_of_two_reciprocal(qp), kr = power_of_two_reciprocal(kp);
        const float q_factor = Normalize ? qi * qr : qr, k_factor = Normalize ? ki * kr : kr;
        if ((v & 15) == 0) {
            sm.q_norm[row] = q_factor;
            sm.k_norm[row] = k_factor;
        }
        uint4 qv, kv;
        auto* qw = reinterpret_cast<unsigned*>(&qv);
        auto* kw = reinterpret_cast<unsigned*>(&kv);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            qw[i] = pack_f16x2_rn(q[2 * i] * qp, q[2 * i + 1] * qp);
            kw[i] = pack_f16x2_rn(k[2 * i] * kp, k[2 * i + 1] * kp);
        }
        // vector_index swizzles whole 8-element groups, so a thread's eight coordinates stay contiguous.
        const int idx = vector_index(row, col);
        store_vec(sm.qk.q + idx, qv);
        store_vec(sm.qk.k + idx, kv);
    }
    __syncthreads();
    {   // The packet to the workspace in 16-byte copies of the shared one.
        auto* dst       = reinterpret_cast<uint4*>(qk_workspace + static_cast<std::int64_t>(qh) * chunks + chunk);
        const auto* src = reinterpret_cast<const uint4*>(&sm.qk);
        for (int i = tid; i < static_cast<int>(sizeof(QkChunk) / 16); i += blockDim.x) dst[i] = src[i];
    }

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
                mma_f16(acc[n][0], acc[n][1], acc[n][2], acc[n][3], af[0], af[1], af[2], af[3], bf[0], bf[1]);
            }
        }
#pragma unroll
        for (int n = 0; n < 2; ++n) {
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const int r = lane / 4 + (i / 2) * 8;
                const int c = n * 8 + (lane & 3) * 2 + (i & 1);
                // The packet's dot products (exact products of FP16 values) take their rows' factors (K K for L,
                // Q K for mqk).
                const float value = acc[n][i] * (warp == 0 ? sm.k_norm[r] : sm.q_norm[r]) * sm.k_norm[c];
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
            const auto off   = static_cast<std::int64_t>(start + lane) * args.value_heads + head;
            const bool valid = lane < length;
            control_chunk(hs.control, hs.gate, hs.beta, hs.lower, sm.kk, sm.qk_dot, sm.k_norm, sm.q_norm,
                          valid ? args.g[off] : 0.0F, valid ? args.beta[off] : 0.0F, lane);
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
