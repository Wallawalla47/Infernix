// The chunked recurrence's warp-local structure (one producer warp with a four-stage mbarrier packet
// ring, each consumer warp owning all 128 keys of eight value columns in registers, the product B
// operands transposed from accumulators with movmatrix, the control matrices in A-fragment order) is
// ported from NInfer (Apache-2.0), src/ops/linear_attention/gated_delta_net/recurrence/rtx5090/
// chunk_recurrence.cuh. The arithmetic is Infernix's (launch.h): NInfer's single-BF16 S and Delta
// operands and single-TF32 control products are not used. The power-of-two scaling of the Q/K packet rows
// follows NInfer's chunk_prepare.cuh, here into FP16.
#include "ops/linear_attention/gated_delta_net/chunked/launch.h"
#include "ops/linear_attention/gated_delta_net/chunked/prepare.cuh"
#include "ops/common/math.cuh"
#include "ops/common/mbarrier.cuh"
#include "ops/common/mma.cuh"

#include <cuda_fp16.h>

#include <algorithm>
#include <stdexcept>
#include <type_traits>

namespace infernix::ops::detail::gated_delta_net::chunked {
namespace {

template <int DV>
inline constexpr int kConsumers = DV / 8;
template <int DV>
inline constexpr int kThreads = (kConsumers<DV> + 1) * 32;
inline constexpr int kStages = 4;

__device__ __forceinline__ void load_vector_a(const __half* p, int k, int lane, unsigned (&a)[4]) {
    ldmatrix_x4(a[0], a[1], a[2], a[3],
                smem_addr(p + vector_index((lane & 7) + ((lane >> 3) & 1) * 8, k + (lane >> 4) * 8)));
}

__device__ __forceinline__ void load_transposed_a(const __half* p, int key, int lane, unsigned (&a)[4]) {
    ldmatrix_x4_t(a[0], a[1], a[2], a[3],
                  smem_addr(p + vector_index((lane & 7) + (lane >> 4) * 8, key + ((lane >> 3) & 1) * 8)));
}

// An 8x8 tile of 16-bit pairs in accumulator order (row lane/4, columns 2(lane%4) and +1) becomes its
// transpose in the same order: an accumulator's rows turn into a B operand's inner coordinates.
__device__ __forceinline__ unsigned transpose_word(unsigned pair) {
    unsigned v;
    asm("movmatrix.sync.aligned.m8n8.trans.b16 %0, %1;" : "=r"(v) : "r"(pair));
    return v;
}

// The same transpose of an FP32 pair, its two 16-bit halves moved independently: lane (g, t) receives
// rows 2t and 2t+1 of column g exactly.
__device__ __forceinline__ void transpose_fp32(float x, float y, float& lo, float& hi) {
    const unsigned a = __float_as_uint(x), b = __float_as_uint(y);
    const unsigned low = transpose_word(__byte_perm(a, b, 0x5410)), high = transpose_word(__byte_perm(a, b, 0x7632));
    lo = __uint_as_float(__byte_perm(low, high, 0x5410));
    hi = __uint_as_float(__byte_perm(low, high, 0x7632));
}

// The FP32 state and delta operands as FP16, saturating: in range the bits of round to nearest even,
// beyond +-65504 the largest finite value instead of an infinity, which would turn the products to NaN
// and persist in the FP32 state for the rest of the sequence.
__device__ __forceinline__ std::uint32_t pack_f16x2_sat(float lo, float hi) {
    std::uint32_t out;
    asm("cvt.rn.satfinite.f16x2.f32 %0, %1, %2;\n" : "=r"(out) : "f"(hi), "f"(lo));
    return out;
}

// The k16 products an FP16 partial sum spans before its FP32 carry (measured 2026-10-16 against
// one: 1.205x the exact route's op time at the 27B's shapes for both, and the more accurate state).
inline constexpr int kFp16Carry = 2;

// One k16 step of an FP16 partial sum; every kFp16Carry steps the partial (row g's columns
// {2t, 2t+1} in part[0], row g+8's in part[1]) times `unscale` is added to the FP32 accumulator in its
// C-fragment order, and the next step starts from zero. The FP16 rounding spans at most 16 * kFp16Carry
// products.
__device__ __forceinline__ void mma_f16_partial(float (&acc)[4], unsigned (&part)[2], int step,
                                                const unsigned (&a)[4], unsigned b0, unsigned b1,
                                                float unscale = 1.0F) {
    if (step % kFp16Carry == 0)
        mma_f16_f16acc_zero(part[0], part[1], a[0], a[1], a[2], a[3], b0, b1);
    else
        mma_f16_f16acc(part[0], part[1], a[0], a[1], a[2], a[3], b0, b1);
    if (step % kFp16Carry == kFp16Carry - 1) {
        const float2 low  = __half22float2(half2_from_bits(part[0]));
        const float2 high = __half22float2(half2_from_bits(part[1]));
        acc[0]            = fmaf(low.x, unscale, acc[0]);
        acc[1]            = fmaf(low.y, unscale, acc[1]);
        acc[2]            = fmaf(high.x, unscale, acc[2]);
        acc[3]            = fmaf(high.y, unscale, acc[3]);
    }
}

// GdnChunkArithmetic::Compensated's FP16 pairs of two adjacent FP32 elements (a in the low half): high =
// RN(x) saturating, low = RN((x - high) 2^8). The scale keeps the remainder's 11 significant bits until it
// falls below 2^-22 (FP16's normal range ends at 2^-14) instead of 2^-14; with high's 11 the pair carries
// about 22. A product of `low` is accumulated in FP16 (its relative rounding acts on a term 2^-11 below the
// result) and multiplied by 2^-8 when carried into FP32.
inline constexpr float kLowScale   = 256.0F;
inline constexpr float kLowUnscale = 1.0F / 256.0F;

__device__ __forceinline__ void split_f16x2(float a, float b, unsigned& high, unsigned& low) {
    high             = pack_f16x2_sat(a, b);
    const float2 h   = __half22float2(half2_from_bits(high));
    low              = pack_f16x2_sat((a - h.x) * kLowScale, (b - h.y) * kLowScale);
}

// One key tile of the prediction K S^T and the readout Q S^T. The S^T tile (accumulator order) is split into
// an FP16 pair, each half the movmatrix of its packed pair. The packet's K takes high into an FP32
// accumulator and low into an FP16 partial; the readout takes high (S rounded to FP16) into FP32.
__device__ __forceinline__ void compensated_tile(const QkChunk& qk, const float (&s)[4], int mi, int lane,
                                                 float (&high)[4], float (&low)[4], unsigned (&low_part)[2],
                                                 float (&history)[4]) {
    unsigned ka[4], qa[4];
    load_vector_a(qk.k, mi * 16, lane, ka);
    load_vector_a(qk.q, mi * 16, lane, qa);
    unsigned h[2], l[2];
    split_f16x2(s[0], s[1], h[0], l[0]);
    split_f16x2(s[2], s[3], h[1], l[1]);
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        h[i] = transpose_word(h[i]);
        l[i] = transpose_word(l[i]);
    }
    mma_f16_partial(low, low_part, mi, ka, l[0], l[1], kLowUnscale);
    mma_f16(high[0], high[1], high[2], high[3], ka[0], ka[1], ka[2], ka[3], h[0], h[1]);
    mma_f16(history[0], history[1], history[2], history[3], qa[0], qa[1], qa[2], qa[3], h[0], h[1]);
}

// c += matrix * v in FP32 FMAs for a 16x16 control matrix (control_fragment_index order) and the 16x8
// accumulator tile v (token rows, value columns): lane (g, t) gathers rows j and j+8 of its columns 2t,
// 2t+1 from lane 4j+t and accumulates each output in the order j = 0..15 (exact products, FP32 sums).
__device__ __forceinline__ void control_product_fp32(float (&c)[4], const float (&v)[4], const float* matrix,
                                                     int lane) {
    const int g = lane / 4, t = lane & 3;
    float rows[16][2];
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        rows[j][0]     = __shfl_sync(0xffffffffU, v[0], j * 4 + t);
        rows[j][1]     = __shfl_sync(0xffffffffU, v[1], j * 4 + t);
        rows[j + 8][0] = __shfl_sync(0xffffffffU, v[2], j * 4 + t);
        rows[j + 8][1] = __shfl_sync(0xffffffffU, v[3], j * 4 + t);
    }
#pragma unroll
    for (int kb = 0; kb < 2; ++kb) {
#pragma unroll
        for (int jj = 0; jj < 4; ++jj) {
            // Columns kb*8+2jj and +1 of rows g and g+8.
            const float4 m = load_vec<float4>(matrix + (kb * 32 + g * 4 + jj) * 4);
            const int j    = kb * 8 + 2 * jj;
            c[0]           = fmaf(m.x, rows[j][0], c[0]);
            c[1]           = fmaf(m.x, rows[j][1], c[1]);
            c[2]           = fmaf(m.y, rows[j][0], c[2]);
            c[3]           = fmaf(m.y, rows[j][1], c[3]);
            c[0]           = fmaf(m.z, rows[j + 1][0], c[0]);
            c[1]           = fmaf(m.z, rows[j + 1][1], c[1]);
            c[2]           = fmaf(m.w, rows[j + 1][0], c[2]);
            c[3]           = fmaf(m.w, rows[j + 1][1], c[3]);
        }
    }
}

// Fp16Accumulate's control product: c += matrix * v as TF32 MMAs, v's FP32 rows transposed into the B
// operand (the inner coordinates in control_fragment_index's even/odd order).
__device__ __forceinline__ void control_product_tf32(float (&c)[4], const float (&v)[4], const float* matrix,
                                                     int lane) {
    float b[4];
    transpose_fp32(v[0], v[1], b[0], b[1]);
    transpose_fp32(v[2], v[3], b[2], b[3]);
#pragma unroll
    for (int k = 0; k < 2; ++k) {
        const uint4 w = load_vec<uint4>(matrix + (k * 32 + lane) * 4);
        mma_tf32_bits(c[0], c[1], c[2], c[3], w.x, w.y, w.z, w.w, __float_as_uint(b[2 * k]),
                      __float_as_uint(b[2 * k + 1]));
    }
}

template <int DV>
struct RecurrenceShared {
    struct alignas(256) Stage {
        QkChunk qk;
        ControlChunk control;
        __nv_bfloat16 value[kChunkSize * DV];
    } stage[kStages];

    std::uint64_t full[kStages], empty[kStages];
};

// The producer warp's copies of one chunk; each lane's cp.async completions arrive on the stage's
// full barrier (cp.async.mbarrier.arrive.noinc, 32 arrivals): the Q/K packet and control chunk prepare
// published, and the chunk's value columns (tokens past the end zero-filled).
template <int DV>
__device__ __forceinline__ void load_stage(typename RecurrenceShared<DV>::Stage& stage, const Arguments& args,
                                           const QkChunk* qk, const ControlChunk* control, int head,
                                           int value_start, int chunk, int lane) {
    const auto* qk_src = reinterpret_cast<const uint4*>(qk + chunk);
    auto* qk_dst       = reinterpret_cast<uint4*>(&stage.qk);
#pragma unroll
    for (int i = lane; i < sizeof(QkChunk) / 16; i += 32) cp_async<16, Cache::cg>(qk_dst + i, qk_src + i);
    const auto* ctrl_src = reinterpret_cast<const uint4*>(control + chunk);
    auto* ctrl_dst       = reinterpret_cast<uint4*>(&stage.control);
#pragma unroll
    for (int i = lane; i < sizeof(ControlChunk) / 16; i += 32) cp_async<16, Cache::cg>(ctrl_dst + i, ctrl_src + i);
    constexpr int vectors = kChunkSize * DV / 8;
#pragma unroll
    for (int i = lane; i < vectors; i += 32) {
        const int row = i / (DV / 8), col = i % (DV / 8) * 8;
        const int token       = chunk * kChunkSize + row;
        const int valid_token = token < args.tokens ? token : 0;
        const auto off =
            (static_cast<std::int64_t>(valid_token) * args.value_heads + head) * kStateDim + value_start + col;
        cp_async_zfill<16, Cache::cg>(stage.value + row * DV + col, args.v + off, token < args.tokens ? 16 : 0);
    }
}

__device__ __forceinline__ void store_output(const Arguments& args, const float (&acc)[4], int chunk, int head,
                                             int column, int lane) {
    const int row = lane / 4, col = column + (lane & 3) * 2;
    const int t0  = chunk * kChunkSize + row;
    const auto o0 = (static_cast<std::int64_t>(t0) * args.value_heads + head) * kStateDim + col;
    if (t0 < args.tokens) {
        store_vec(args.out + o0, __floats2bfloat162_rn(acc[0] * args.scale, acc[1] * args.scale));
    }
    if (t0 + 8 < args.tokens) {
        store_vec(args.out + o0 + static_cast<std::int64_t>(8) * args.value_heads * kStateDim,
                  __floats2bfloat162_rn(acc[2] * args.scale, acc[3] * args.scale));
    }
}

// fp16-gdn-state: the recurrent kernels' clamp (gated_delta_net/common.cuh), so a stored state
// saturates at FP16's largest finite magnitude instead of overflowing.
__device__ __forceinline__ float saturate_fp16_state(float value) {
    constexpr float kMaximum = 65504.0f;
    return value == value ? fminf(fmaxf(value, -kMaximum), kMaximum) : value;
}

__device__ __forceinline__ float stored_state(float value) { return value; }
__device__ __forceinline__ float stored_state(__half value) { return __half2float(value); }

template <class State>
__device__ __forceinline__ State state_to_store(float value) {
    if constexpr (std::is_same_v<State, float>) {
        return value;
    } else {
        return __float2half_rn(saturate_fp16_state(value));
    }
}

// One consumer warp: value columns [column, column + 8) of `head`, every key. state[mi] is the
// accumulator tile of S^T for keys mi*16..mi*16+15 (rows g and g+8) and value columns 2t, 2t+1.
template <int DV, bool Fp16, class State>
__device__ __forceinline__ void consume(RecurrenceShared<DV>& sm, const Arguments& args, int head, int column,
                                        int chunks, int lane) {
    const int g = lane / 4, t = lane & 3;
    const State* __restrict__ state_in = static_cast<const State*>(args.state_in);
    State* __restrict__ state_out      = static_cast<State*>(args.state_out);
    const auto state_base              = static_cast<std::int64_t>(head) * kStateDim * kStateDim;
    const int value                    = column + 2 * t; // external state is [value][key]

    float state[kStateDim / 16][4];
#pragma unroll
    for (int mi = 0; mi < kStateDim / 16; ++mi) {
        const int key = mi * 16 + g;
        state[mi][0]  = stored_state(state_in[state_base + value * kStateDim + key]);
        state[mi][1]  = stored_state(state_in[state_base + (value + 1) * kStateDim + key]);
        state[mi][2]  = stored_state(state_in[state_base + value * kStateDim + key + 8]);
        state[mi][3]  = stored_state(state_in[state_base + (value + 1) * kStateDim + key + 8]);
    }
    const int local = column % DV;
    for (int chunk = 0; chunk < chunks; ++chunk) {
        const int slot = chunk % kStages;
        cta_mbarrier_wait(&sm.full[slot], (chunk / kStages) & 1);
        const auto& stage     = sm.stage[slot];
        const ControlChunk& p = stage.control;
        const QkChunk& qk     = stage.qk;

        // The prediction K S^T and the readout Q S^T, S taken from the accumulators by transposition.
        float prediction[4]{}, history[4]{};
        if constexpr (!Fp16) {
            float low[4]{};
            unsigned low_part[2]{};
#pragma unroll
            for (int mi = 0; mi < kStateDim / 16; ++mi)
                compensated_tile(qk, state[mi], mi, lane, prediction, low, low_part, history);
#pragma unroll
            for (int i = 0; i < 4; ++i) prediction[i] += low[i];
        } else {
            // S is rounded to FP16 once per element for both products.
            unsigned prediction_part[2]{}, history_part[2]{};
#pragma unroll
            for (int mi = 0; mi < kStateDim / 16; ++mi) {
                unsigned ka[4], qa[4];
                load_vector_a(qk.k, mi * 16, lane, ka);
                load_vector_a(qk.q, mi * 16, lane, qa);
                const unsigned s0 = transpose_word(pack_f16x2_sat(state[mi][0], state[mi][1]));
                const unsigned s1 = transpose_word(pack_f16x2_sat(state[mi][2], state[mi][3]));
                mma_f16_partial(prediction, prediction_part, mi, ka, s0, s1);
                mma_f16_partial(history, history_part, mi, qa, s0, s1);
            }
        }

        // R = V - diag(key_prefix) K S^T; Delta = solve R.
        const float2 v0 = __bfloat1622float2(load_vec<__nv_bfloat162>(stage.value + g * DV + local + 2 * t));
        const float2 v1 = __bfloat1622float2(load_vec<__nv_bfloat162>(stage.value + (g + 8) * DV + local + 2 * t));
        const float k0 = p.key_prefix[g], k1 = p.key_prefix[g + 8];
        const float residual[4]{v0.x - k0 * prediction[0], v0.y - k0 * prediction[1], v1.x - k1 * prediction[2],
                                v1.y - k1 * prediction[3]};
        float delta[4]{};
        if constexpr (!Fp16) {
            control_product_fp32(delta, residual, p.solve, lane);
        } else {
            control_product_tf32(delta, residual, p.solve, lane);
        }

        // O = diag(query_prefix) Q S^T + mqk Delta.
        const float r0 = p.query_prefix[g], r1 = p.query_prefix[g + 8];
        history[0] *= r0;
        history[1] *= r0;
        history[2] *= r1;
        history[3] *= r1;
        if constexpr (!Fp16) {
            control_product_fp32(history, delta, p.mqk, lane);
        } else {
            control_product_tf32(history, delta, p.mqk, lane);
        }
        store_output(args, history, chunk, head, column, lane);

        // S^T = gamma S^T + K^T diag(suffix) Delta. The master state stays FP32.
        const float decay = p.prefix[kChunkSize - 1];
        const float u0 = p.suffix[g], u1 = p.suffix[g + 8];
        if constexpr (!Fp16) {
            // The scaled Delta as an FP16 pair (split_f16x2); its fragments serve every key tile. High goes into
            // the FP32 state, low's 16-token product is accumulated in FP16 from zero and carried in after it.
            unsigned high[2], low[2];
            split_f16x2(u0 * delta[0], u0 * delta[1], high[0], low[0]);
            split_f16x2(u1 * delta[2], u1 * delta[3], high[1], low[1]);
#pragma unroll
            for (int i = 0; i < 2; ++i) {
                high[i] = transpose_word(high[i]);
                low[i]  = transpose_word(low[i]);
            }
#pragma unroll
            for (int mi = 0; mi < kStateDim / 16; ++mi) {
#pragma unroll
                for (int i = 0; i < 4; ++i) state[mi][i] *= decay;
                unsigned af[4], part[2];
                load_transposed_a(qk.k, mi * 16, lane, af);
                mma_f16_f16acc_zero(part[0], part[1], af[0], af[1], af[2], af[3], low[0], low[1]);
                mma_f16(state[mi][0], state[mi][1], state[mi][2], state[mi][3], af[0], af[1], af[2], af[3], high[0],
                        high[1]);
                const float2 l0 = __half22float2(half2_from_bits(part[0]));
                const float2 l1 = __half22float2(half2_from_bits(part[1]));
                state[mi][0]    = fmaf(l0.x, kLowUnscale, state[mi][0]);
                state[mi][1]    = fmaf(l0.y, kLowUnscale, state[mi][1]);
                state[mi][2]    = fmaf(l1.x, kLowUnscale, state[mi][2]);
                state[mi][3]    = fmaf(l1.y, kLowUnscale, state[mi][3]);
            }
        } else {
            // The same update with FP16 operands. Each tile's 16-token product is rounded to FP16
            // once, from zero, and carried into the FP32 state together with the decay.
            const unsigned d0 = transpose_word(pack_f16x2_sat(u0 * delta[0], u0 * delta[1]));
            const unsigned d1 = transpose_word(pack_f16x2_sat(u1 * delta[2], u1 * delta[3]));
#pragma unroll
            for (int mi = 0; mi < kStateDim / 16; ++mi) {
                unsigned af[4], part[2];
                load_transposed_a(qk.k, mi * 16, lane, af);
                mma_f16_f16acc_zero(part[0], part[1], af[0], af[1], af[2], af[3], d0, d1);
                const float2 low  = __half22float2(half2_from_bits(part[0]));
                const float2 high = __half22float2(half2_from_bits(part[1]));
                state[mi][0]      = fmaf(state[mi][0], decay, low.x);
                state[mi][1]      = fmaf(state[mi][1], decay, low.y);
                state[mi][2]      = fmaf(state[mi][2], decay, high.x);
                state[mi][3]      = fmaf(state[mi][3], decay, high.y);
            }
        }
        __syncwarp();
        if (lane == 0) cta_mbarrier_arrive(&sm.empty[slot]);
    }
#pragma unroll
    for (int mi = 0; mi < kStateDim / 16; ++mi) {
        const int key                                             = mi * 16 + g;
        state_out[state_base + value * kStateDim + key]           = state_to_store<State>(state[mi][0]);
        state_out[state_base + (value + 1) * kStateDim + key]     = state_to_store<State>(state[mi][1]);
        state_out[state_base + value * kStateDim + key + 8]       = state_to_store<State>(state[mi][2]);
        state_out[state_base + (value + 1) * kStateDim + key + 8] = state_to_store<State>(state[mi][3]);
    }
}

__device__ __forceinline__ int load_acquire(const int* p) {
    int v;
    asm volatile("ld.acquire.gpu.global.b32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
    return v;
}

__device__ __forceinline__ void store_release(int* p, int v) {
    asm volatile("st.release.gpu.global.b32 [%0], %1;" : : "l"(p), "r"(v) : "memory");
}

// Fp16 selects GdnChunkArithmetic::Fp16Accumulate (launch.h), otherwise Compensated. State is the stored
// state's element type (float, or __half under fp16-gdn-state). Each of the first value_heads * 128/DV CTAs
// serves a DV-column stripe of one value head: DV/8 consumer warps and one producer warp. Fused: the CTAs
// past those run prepare (prepare.cuh) for the work counter's items in chunk-major order and publish each
// item's ready flag, on which the producers wait before they copy a chunk's packets.
template <int DV, bool Fp16, class State, bool Fused, bool Normalize>
__global__ __launch_bounds__(kThreads<DV>, (DV >= 64 ? 1 : 2)) void chunk_recurrence_kernel(
    Arguments args, QkChunk* __restrict__ qk_workspace, ControlChunk* __restrict__ control_workspace,
    int* __restrict__ ready) {
    extern __shared__ __align__(256) unsigned char backing[];
    const int lane   = threadIdx.x & 31, warp = threadIdx.x / 32;
    const int chunks = chunk_count(args.tokens);
    const int stripes = args.value_heads * (kStateDim / DV);
    if constexpr (Fused) {
        if (static_cast<int>(blockIdx.x) >= stripes) {
            __shared__ int item_shared;
            auto& psm       = *reinterpret_cast<PrepareShared*>(backing);
            const int total = chunks * args.qk_heads;
            for (;;) {
                if (threadIdx.x == 0) item_shared = atomicAdd(ready + total, 1);
                __syncthreads();
                const int item = item_shared;
                if (item >= total) return;
                prepare_chunk<Normalize>(args, qk_workspace, control_workspace, psm, item % args.qk_heads,
                                         item / args.qk_heads);
                // prepare_chunk ended with a block barrier after the last control store.
                if (threadIdx.x == 0) {
                    __threadfence();
                    store_release(ready + item, 1);
                }
            }
        }
    }
    auto& sm                    = *reinterpret_cast<RecurrenceShared<DV>*>(backing);
    const int head              = blockIdx.x / (kStateDim / DV);
    const int value_start       = blockIdx.x % (kStateDim / DV) * DV;
    const int qh                = head / (args.value_heads / args.qk_heads);
    const QkChunk* qk           = qk_workspace + static_cast<std::int64_t>(qh) * chunks;
    const ControlChunk* control = control_workspace + static_cast<std::int64_t>(head) * chunks;
    if (threadIdx.x == 0) {
        for (int i = 0; i < kStages; ++i) {
            cta_mbarrier_init(&sm.full[i], 32);
            cta_mbarrier_init(&sm.empty[i], kConsumers<DV>);
        }
        cta_mbarrier_fence_init();
    }
    __syncthreads();
    if (warp == kConsumers<DV>) {
        for (int chunk = 0; chunk < chunks; ++chunk) {
            const int slot = chunk % kStages;
            if (chunk >= kStages) cta_mbarrier_wait(&sm.empty[slot], ((chunk / kStages) - 1) & 1);
            if constexpr (Fused) {
                const int* flag = ready + chunk * args.qk_heads + qh;
                while (load_acquire(flag) == 0) __nanosleep(32);
            }
            load_stage<DV>(sm.stage[slot], args, qk, control, head, value_start, chunk, lane);
            asm volatile("cp.async.mbarrier.arrive.noinc.shared::cta.b64 [%0];" : : "r"(smem_addr(&sm.full[slot]))
                         : "memory");
        }
    } else {
        consume<DV, Fp16, State>(sm, args, head, value_start + warp * 8, chunks, lane);
    }
}

template <int DV, bool Fp16, class State, bool Fused, bool Normalize>
void launch(const Arguments& args, QkChunk* qk, ControlChunk* control, int* ready, DeviceExecutionView execution) {
    constexpr int shared_bytes = sizeof(RecurrenceShared<DV>) > sizeof(PrepareShared) ? sizeof(RecurrenceShared<DV>)
                                                                                         : sizeof(PrepareShared);
    const auto kernel = chunk_recurrence_kernel<DV, Fp16, State, Fused, Normalize>;
    CUDA_CHECK(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, shared_bytes));
    const int stripes = args.value_heads * (kStateDim / DV);
    int blocks        = stripes;
    if constexpr (Fused) {
        // Only fused when every stripe CTA and at least one prepare CTA can be resident at once (the stripe CTAs
        // wait on prepare, prepare waits on nothing); launch_chunked checked.
        int per_sm = 0;
        CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&per_sm, kernel, kThreads<DV>, shared_bytes));
        const int items = chunk_count(args.tokens) * args.qk_heads;
        // launch_chunked measured fused_capacity on one form of the kernel; this form must leave the same room, or
        // a stripe CTA would wait on a prepare CTA that cannot become resident (a hang, not a wrong answer).
        const int room = per_sm * execution.multiprocessor_count - stripes;
        if (room < 1) {
            throw std::logic_error("gated delta net: the fused chunked kernel needs every stripe CTA and a prepare CTA "
                                   "resident at once");
        }
        blocks += std::min(room, items);
        CUDA_CHECK(cudaMemsetAsync(ready, 0, (static_cast<std::size_t>(items) + 1) * sizeof(int), execution.stream));
    }
    kernel<<<blocks, kThreads<DV>, shared_bytes, execution.stream>>>(args, qk, control, ready);
    CUDA_CHECK(cudaGetLastError());
}

template <int DV, bool Fused, bool Normalize>
void dispatch(const Arguments& args, QkChunk* qk, ControlChunk* control, int* ready, DeviceExecutionView execution,
              GdnChunkArithmetic arithmetic) {
    const bool fp16 = arithmetic == GdnChunkArithmetic::Fp16Accumulate;
    if (args.fp16_state) {
        if (fp16) return launch<DV, true, __half, Fused, true>(args, qk, control, ready, execution);
        return launch<DV, false, __half, Fused, Normalize>(args, qk, control, ready, execution);
    }
    if (fp16) return launch<DV, true, float, Fused, true>(args, qk, control, ready, execution);
    return launch<DV, false, float, Fused, Normalize>(args, qk, control, ready, execution);
}

template <bool Fused, bool Normalize>
void dispatch_tile(const Arguments& args, QkChunk* qk, ControlChunk* control, int* ready,
                   DeviceExecutionView execution, GdnChunkArithmetic arithmetic) {
    switch (value_tile(args.value_heads, execution.multiprocessor_count)) {
    case 64:
        return dispatch<64, Fused, Normalize>(args, qk, control, ready, execution, arithmetic);
    case 32:
        return dispatch<32, Fused, Normalize>(args, qk, control, ready, execution, arithmetic);
    case 16:
        return dispatch<16, Fused, Normalize>(args, qk, control, ready, execution, arithmetic);
    default:
        return dispatch<8, Fused, Normalize>(args, qk, control, ready, execution, arithmetic);
    }
}

// Resident CTAs of the fused kernel for this tile (the largest dynamic shared memory of its forms).
template <int DV>
int fused_capacity(int multiprocessor_count) {
    constexpr int shared_bytes = sizeof(RecurrenceShared<DV>) > sizeof(PrepareShared) ? sizeof(RecurrenceShared<DV>)
                                                                                         : sizeof(PrepareShared);
    const auto kernel = chunk_recurrence_kernel<DV, false, float, true, true>;
    CUDA_CHECK(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, shared_bytes));
    int per_sm = 0;
    CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&per_sm, kernel, kThreads<DV>, shared_bytes));
    return per_sm * multiprocessor_count;
}

} // namespace

int value_tile(int value_heads, int multiprocessor_count) {
    // Each consumer warp's chain of tensor products is the critical path, so a warp wants an SM
    // sub-partition of its own: the widest stripe (DV/8 consumers and one producer a CTA, one CTA an SM)
    // whose CTAs still fit one wave, and 64 columns beyond that. RTX 5090, 2026-12-05
    // (gated_delta_net_bench --force-chunked, 4,096 tokens, Compensated): 32 value heads 32 columns
    // 222 us, 16 345, 64 343; 48 value heads 64 columns 349 us, 32 353 (the 22 SMs given a second CTA
    // finish last), 16 522. Two CTAs on one SM put their consumers on the same sub-partitions.
    const auto heads = static_cast<std::int64_t>(value_heads);
    if (heads * 16 <= multiprocessor_count) return 8;
    if (heads * 8 <= multiprocessor_count) return 16;
    if (heads * 4 <= multiprocessor_count) return 32;
    return 64;
}

void launch_recurrence(const Arguments& args, const QkChunk* qk, const ControlChunk* control,
                       DeviceExecutionView execution, GdnChunkArithmetic arithmetic) {
    dispatch_tile<false, true>(args, const_cast<QkChunk*>(qk), const_cast<ControlChunk*>(control), nullptr,
                               execution, arithmetic);
}

void launch_chunked(const Arguments& args, QkChunk* qk, ControlChunk* control, int* ready, bool normalize_qk,
                    DeviceExecutionView execution, GdnChunkArithmetic arithmetic) {
    const int tile    = value_tile(args.value_heads, execution.multiprocessor_count);
    const int stripes = args.value_heads * (kStateDim / tile);
    int capacity      = 0;
    switch (tile) {
    case 64: capacity = fused_capacity<64>(execution.multiprocessor_count); break;
    case 32: capacity = fused_capacity<32>(execution.multiprocessor_count); break;
    case 16: capacity = fused_capacity<16>(execution.multiprocessor_count); break;
    default: capacity = fused_capacity<8>(execution.multiprocessor_count); break;
    }
    if (stripes >= capacity) {
        launch_prepare(args, qk, control, normalize_qk, execution.stream, arithmetic);
        launch_recurrence(args, qk, control, execution, arithmetic);
        return;
    }
    if (normalize_qk) return dispatch_tile<true, true>(args, qk, control, ready, execution, arithmetic);
    return dispatch_tile<true, false>(args, qk, control, ready, execution, arithmetic);
}

} // namespace infernix::ops::detail::gated_delta_net::chunked
