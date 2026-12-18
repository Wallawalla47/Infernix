// The DSpine2 drafter's readers of the target's state (include/infernix/ops/dspine2.h): the QSA reader's attention
// over the target's paged K/V, the GDN reader over its recurrent states, and the head's top-K candidates.

#include "ops/dspine2/dspine2_common.cuh"
#include "ops/common/fp_codec.cuh"
#include "ops/kv_cache/bf16p_codec.cuh"
#include "ops/kv_cache/hadamard_d256.cuh"

#include <climits>
#include <type_traits>
#include <cmath>

namespace infernix::ops {
namespace {

using namespace dspine2_detail;
using namespace dspine2_host;

constexpr int S = kDSpine2Rows;

// ---- the QSA reader ---------------------------------------------------------------------------------------------------
//
// Split attention over the target's keys: one CTA per (split of 64 positions, query head, lane) folds its 7 rows over
// the split's keys into unnormalized FP32 partials (o, max, sum); the combine adds the block's causal keys and the sink
// and merges the splits by log-sum-exp in split order. A warp scores 4 keys of a 32-key tile (each lane 8 dimensions of
// the 7 queries, summed across the warp in xor-butterfly order); thread t accumulates dimension t of the 7 outputs.

constexpr int kSplit       = 64;
constexpr int kSplits      = kDSpine2Selected / kSplit; // 32
constexpr int kTile        = 32;
constexpr int kDim         = 256;
constexpr int kAttnThreads = 256;

struct Partial {
    float o[S][kDim];
    float m[S];
    float l[S];
};

// The target's KV storage the reader decodes (core/paged_kv_storage.h; the rows as kv_cache_append and qsa_prepare
// write them): a row is one K or V head vector of 256 values, its codes in the K/V page planes and its scales (or side
// record) in the scale planes, each at row (page kv_heads + g) 64 + slot. Every code decodes exactly in FP32:
//   bf16:  BF16 keys, FP16 values;
//   bf16p: the same values packed (ops/kv_cache/bf16p_codec.cuh), decoded to them by a warp a row;
//   int8:  code x the FP16 scale of its 64-group;
//   fp8:   E4M3 code x the row's FP16 scale;
//   nvfp4: E2M1 code x the E4M3 scale of its 16-group;
//   k8v4:  fp8 keys, nvfp4 values.
// Keys of every quantized storage, and nvfp4/k8v4 values, are stored in the normalized D256 Hadamard domain: each
// query is rotated the same way in FP32 (as the target's qsa_attention rotates its own), and a rotated value's
// output is rotated back by the combine (the rotation is linear and its own inverse, so the splits still merge by
// their weights).
template <KvCacheStorage St>
struct KvRows;

template <>
struct KvRows<KvCacheStorage::BFloat16> {
    static constexpr bool kRotK = false, kRotV = false, kPacked = false;
    static constexpr int kKBytes = 2 * kDim, kVBytes = 2 * kDim, kKScale = 0, kVScale = 0;
    __device__ static float key(const unsigned char* row, const float*, int d) {
        return __bfloat162float(reinterpret_cast<const bf16*>(row)[d]);
    }
    __device__ static float value(const unsigned char* row, const float*, int d) {
        return __half2float(reinterpret_cast<const __half*>(row)[d]);
    }
};
// Packed rows decode into the bf16 storage's words in shared memory: they then read as bf16's.
template <>
struct KvRows<KvCacheStorage::Bf16Packed> : KvRows<KvCacheStorage::BFloat16> {
    static constexpr bool kPacked = true;
};
template <>
struct KvRows<KvCacheStorage::Int8Group64> {
    static constexpr bool kRotK = true, kRotV = false, kPacked = false;
    static constexpr int kKBytes = kDim, kVBytes = kDim, kKScale = 8, kVScale = 8;
    __device__ static float key(const unsigned char* row, const float* scales, int d) {
        return static_cast<float>(reinterpret_cast<const std::int8_t*>(row)[d]) * scales[d / 64];
    }
    __device__ static float value(const unsigned char* row, const float* scales, int d) { return key(row, scales, d); }
    __device__ static float scale(const unsigned char* plane, int i) { return __half2float(reinterpret_cast<const __half*>(plane)[i]); }
};

__device__ __forceinline__ float e2m1_value(const unsigned char* row, int d) {
    const unsigned code = (row[d >> 1] >> (4 * (d & 1))) & 0xFU;
    const unsigned e = (code >> 1) & 3U, m = code & 1U;
    const float magnitude = e == 0 ? 0.5F * static_cast<float>(m) : __uint_as_float(((e + 126U) << 23) | (m << 22));
    return (code & 8U) != 0 ? -magnitude : magnitude;
}

struct Fp8Row {
    static constexpr int kBytes = kDim, kScale = 2, kScales = 1;
    __device__ static float cell(const unsigned char* row, const float* scales, int d) {
        return e4m3_to_float(row[d]) * scales[0];
    }
    __device__ static float scale(const unsigned char* plane, int i) { return __half2float(reinterpret_cast<const __half*>(plane)[i]); }
};
struct Nvfp4Row {
    static constexpr int kBytes = kDim / 2, kScale = 16, kScales = 16;
    __device__ static float cell(const unsigned char* row, const float* scales, int d) {
        return e2m1_value(row, d) * scales[d / 16];
    }
    __device__ static float scale(const unsigned char* plane, int i) { return e4m3_to_float(plane[i]); }
};

template <class K, class V, bool RotV>
struct QuantRows {
    static constexpr bool kRotK = true, kRotV = RotV, kPacked = false;
    static constexpr int kKBytes = K::kBytes, kVBytes = V::kBytes, kKScale = K::kScale, kVScale = V::kScale;
    static constexpr int kKScales = K::kScales, kVScales = V::kScales;
    __device__ static float key(const unsigned char* row, const float* scales, int d) { return K::cell(row, scales, d); }
    __device__ static float value(const unsigned char* row, const float* scales, int d) { return V::cell(row, scales, d); }
    __device__ static float key_scale(const unsigned char* plane, int i) { return K::scale(plane, i); }
    __device__ static float value_scale(const unsigned char* plane, int i) { return V::scale(plane, i); }
};
template <>
struct KvRows<KvCacheStorage::Fp8E4M3Row256> : QuantRows<Fp8Row, Fp8Row, false> {};
template <>
struct KvRows<KvCacheStorage::Nvfp4Group16> : QuantRows<Nvfp4Row, Nvfp4Row, true> {};
template <>
struct KvRows<KvCacheStorage::Fp8KeyNvfp4Value> : QuantRows<Fp8Row, Nvfp4Row, true> {};

// Decoded scales a row keeps in shared memory (int8: 4 groups; fp8: 1; nvfp4: 16).
template <class Rows>
__host__ __device__ constexpr int key_scales_of() {
    if constexpr (Rows::kKScale == 0) {
        return 1;
    } else if constexpr (requires { Rows::kKScales; }) {
        return Rows::kKScales;
    } else {
        return Rows::kKScale / 2;
    }
}
template <class Rows>
__host__ __device__ constexpr int value_scales_of() {
    if constexpr (Rows::kVScale == 0) {
        return 1;
    } else if constexpr (requires { Rows::kVScales; }) {
        return Rows::kVScales;
    } else {
        return Rows::kVScale / 2;
    }
}
template <class Rows>
__device__ __forceinline__ float key_scale_at(const unsigned char* plane, int i) {
    if constexpr (requires { Rows::key_scale(plane, i); }) {
        return Rows::key_scale(plane, i);
    } else {
        return Rows::scale(plane, i);
    }
}
template <class Rows>
__device__ __forceinline__ float value_scale_at(const unsigned char* plane, int i) {
    if constexpr (requires { Rows::value_scale(plane, i); }) {
        return Rows::value_scale(plane, i);
    } else {
        return Rows::scale(plane, i);
    }
}

template <KvCacheStorage St>
__global__ void __launch_bounds__(kAttnThreads) qsa_split_kernel(
    const void* __restrict__ k_pages, const void* __restrict__ v_pages, const void* __restrict__ k_scales,
    const void* __restrict__ v_scales, const bf16* __restrict__ q, int kv_heads,
    const std::int32_t* __restrict__ tables, int table_stride, const std::int32_t* __restrict__ table_rows,
    const std::int32_t* __restrict__ positions, const std::int32_t* __restrict__ lengths, Partial* __restrict__ partials) {
    using Rows = KvRows<St>;
    constexpr int KS = key_scales_of<Rows>(), VS = value_scales_of<Rows>();
    __shared__ __align__(16) unsigned char ks[kTile * Rows::kKBytes];
    __shared__ __align__(16) unsigned char vs[kTile * Rows::kVBytes];
    __shared__ float kscale[kTile][KS], vscale[kTile][VS];
    __shared__ float scores[S][kTile];
    __shared__ float m_run[S], l_run[S], alpha[S];
    __shared__ int tokens[kTile];
    const int split = static_cast<int>(blockIdx.x), h = static_cast<int>(blockIdx.y), b = static_cast<int>(blockIdx.z);
    const int t = static_cast<int>(threadIdx.x), warp = t / 32, lane = t % 32;
    const int g      = h / 8;
    const int length = lengths[b], first = split * kSplit;
    Partial* out     = partials + (static_cast<std::int64_t>(b) * 16 + h) * kSplits + split;
    if (first >= length) {
        if (t < S) {
            out->m[t] = -CUDART_INF_F;
            out->l[t] = 0.0F;
        }
        return;
    }
    const int last = min(first + kSplit, length);
    // Lane `lane` holds 8 dimensions of the 7 queries (head h, rows b 7 + s): [8 lane, 8 lane + 8) of unrotated keys;
    // lane + 32 i of rotated ones (normalized_hadamard_d256_inplace's layout).
    float qv[S][8];
#pragma unroll
    for (int s = 0; s < S; ++s) {
        const bf16* row = q + ((static_cast<std::int64_t>(b) * S + s) * 16 + h) * kDim;
        if constexpr (Rows::kRotK) {
#pragma unroll
            for (int i = 0; i < 8; ++i) qv[s][i] = __bfloat162float(row[lane + 32 * i]);
            normalized_hadamard_d256_inplace(qv[s], lane);
        } else {
            const uint4 w = reinterpret_cast<const uint4*>(row)[lane];
            const bf16* e = reinterpret_cast<const bf16*>(&w);
#pragma unroll
            for (int i = 0; i < 8; ++i) qv[s][i] = __bfloat162float(e[i]);
        }
    }
    if (t < S) {
        m_run[t] = -CUDART_INF_F;
        l_run[t] = 0.0F;
    }
    float acc[S];
#pragma unroll
    for (int s = 0; s < S; ++s) acc[s] = 0.0F;
    const std::int32_t* table = tables + static_cast<std::int64_t>(table_rows[b]) * table_stride;
    const auto row_of = [&](int position) {
        const int page = table[position >> 6];
        return (static_cast<std::int64_t>(page) * kv_heads + g) * 64 + (position & 63);
    };
    for (int base = first; base < last; base += kTile) {
        const int n = min(kTile, last - base);
        __syncthreads();
        if (t < kTile) tokens[t] = t < n ? positions[static_cast<std::int64_t>(b) * kDSpine2Selected + base + t] : 0;
        __syncthreads();
        if constexpr (Rows::kPacked) {
            // A warp a row: lane L decodes values 8 L .. 8 L + 7 of the packed K and V rows (code bytes 8 L, exponent
            // nibbles 256 + 4 L, the row's 8-byte side record) into the bf16 storage's BF16 keys and FP16 values.
            for (int j = warp; j < kTile; j += kAttnThreads / 32) {
                uint4 kw = make_uint4(0, 0, 0, 0), vw = make_uint4(0, 0, 0, 0);
                if (j < n) {
                    const std::int64_t row = row_of(tokens[j]);
                    const auto* kr = static_cast<const unsigned char*>(k_pages) + row * kBf16pRowBytes;
                    const auto* vr = static_cast<const unsigned char*>(v_pages) + row * kBf16pRowBytes;
                    const uint2 kside = reinterpret_cast<const uint2*>(k_scales)[row];
                    const uint2 vside = reinterpret_cast<const uint2*>(v_scales)[row];
                    kw = bf16p_decode_regs(reinterpret_cast<const uint2*>(kr)[lane],
                                           reinterpret_cast<const unsigned*>(kr + kBf16pNibbles)[lane], kside, lane);
                    vw = bf16p_decode_regs_f16(reinterpret_cast<const uint2*>(vr)[lane],
                                               reinterpret_cast<const unsigned*>(vr + kBf16pNibbles)[lane], vside, lane);
                }
                reinterpret_cast<uint4*>(ks + j * Rows::kKBytes)[lane] = kw;
                reinterpret_cast<uint4*>(vs + j * Rows::kVBytes)[lane] = vw;
            }
        } else {
            constexpr int KC = Rows::kKBytes / 16, VC = Rows::kVBytes / 16;
            for (int e = t; e < kTile * (KC + VC); e += kAttnThreads) {
                const int j = e / (KC + VC), r = e % (KC + VC);
                const bool key = r < KC;
                const int c    = key ? r : r - KC;
                uint4 w        = make_uint4(0, 0, 0, 0);
                if (j < n) {
                    const std::int64_t row = row_of(tokens[j]);
                    w = key ? reinterpret_cast<const uint4*>(static_cast<const unsigned char*>(k_pages) + row * Rows::kKBytes)[c]
                            : reinterpret_cast<const uint4*>(static_cast<const unsigned char*>(v_pages) + row * Rows::kVBytes)[c];
                }
                reinterpret_cast<uint4*>((key ? ks + j * Rows::kKBytes : vs + j * Rows::kVBytes))[c] = w;
            }
            if constexpr (Rows::kKScale > 0) {
                for (int e = t; e < kTile * (KS + VS); e += kAttnThreads) {
                    const int j = e / (KS + VS), r = e % (KS + VS);
                    float x = 0.0F;
                    if (j < n) {
                        const std::int64_t row = row_of(tokens[j]);
                        x = r < KS ? key_scale_at<Rows>(static_cast<const unsigned char*>(k_scales) + row * Rows::kKScale, r)
                                   : value_scale_at<Rows>(static_cast<const unsigned char*>(v_scales) + row * Rows::kVScale, r - KS);
                    }
                    if (r < KS) {
                        kscale[j][r] = x;
                    } else {
                        vscale[j][r - KS] = x;
                    }
                }
            }
        }
        __syncthreads();
        // Scores: warp w takes keys 4 w .. 4 w + 3.
#pragma unroll
        for (int jj = 0; jj < 4; ++jj) {
            const int j = warp * 4 + jj;
            float kf[8];
            if constexpr (Rows::kRotK) {
#pragma unroll
                for (int i = 0; i < 8; ++i) kf[i] = Rows::key(ks + j * Rows::kKBytes, kscale[j], lane + 32 * i);
            } else {
                const uint4 w = reinterpret_cast<const uint4*>(ks + j * Rows::kKBytes)[lane];
                const bf16* e = reinterpret_cast<const bf16*>(&w);
#pragma unroll
                for (int i = 0; i < 8; ++i) kf[i] = __bfloat162float(e[i]);
            }
#pragma unroll
            for (int s = 0; s < S; ++s) {
                float dot = 0.0F;
#pragma unroll
                for (int i = 0; i < 8; ++i) dot += qv[s][i] * kf[i];
                dot = warp_sum(dot);
                if (lane == 0) scores[s][j] = j < n ? dot * (1.0F / 16.0F) : -CUDART_INF_F;
            }
        }
        __syncthreads();
        // The tile's online softmax: warp s takes row s, lane j key j (kTile = 32 keys a warp).
        static_assert(kTile == 32 && S <= kAttnThreads / 32);
        if (warp < S) {
            const int s       = warp;
            const float score = lane < n ? scores[s][lane] : -CUDART_INF_F;
            const float run   = m_run[s];
            const float m     = fmaxf(run, warp_max(score));
            const float a     = run == -CUDART_INF_F ? 0.0F : expf(run - m);
            const float p     = lane < n ? expf(score - m) : 0.0F;
            scores[s][lane]   = p;
            const float l     = l_run[s] * a + warp_sum(p);
            if (lane == 0) m_run[s] = m, l_run[s] = l, alpha[s] = a;
        }
        __syncthreads();
        // o[s][t] = o alpha + sum_j p v[j][t]; thread t is dimension t (of the rotated domain for rotated values).
#pragma unroll
        for (int s = 0; s < S; ++s) acc[s] *= alpha[s];
        for (int j = 0; j < n; ++j) {
            const float v = Rows::value(vs + j * Rows::kVBytes, vscale[j], t);
#pragma unroll
            for (int s = 0; s < S; ++s) acc[s] += scores[s][j] * v;
        }
    }
#pragma unroll
    for (int s = 0; s < S; ++s) out->o[s][t] = acc[s];
    __syncthreads();
    if (t < S) {
        out->m[t] = m_run[t];
        out->l[t] = l_run[t];
    }
}

// One CTA of 256 threads (dimension t) per (head, column): the splits, the block's causal keys and the sink.
__global__ void qsa_combine_kernel(const bf16* __restrict__ q, const bf16* __restrict__ block_k,
                                   const bf16* __restrict__ key_value, const bf16* __restrict__ query, int query_rows,
                                   const float* __restrict__ sink, const Partial* __restrict__ partials,
                                   bool rotated_values, bf16* __restrict__ ao, float* __restrict__ stats) {
    __shared__ float shared[8];
    __shared__ float block_scores[S];
    const int h = static_cast<int>(blockIdx.x), column = static_cast<int>(blockIdx.y), t = static_cast<int>(threadIdx.x);
    const int b = column / S, s = column % S, g = h / 8;
    const float qd = __bfloat162float(q[(static_cast<std::int64_t>(column) * 16 + h) * kDim + t]);
    // The block keys 0..s of the lane (kv head g).
    for (int j = 0; j <= s; ++j) {
        const float kd  = __bfloat162float(block_k[((static_cast<std::int64_t>(b) * S + j) * 2 + g) * kDim + t]);
        const float dot = block_sum<256>(qd * kd, shared);
        if (t == 0) block_scores[j] = dot / 16.0F;
    }
    __syncthreads();
    const Partial* p = partials + (static_cast<std::int64_t>(b) * 16 + h) * kSplits;
    float m_pre = -CUDART_INF_F;
    for (int i = 0; i < kSplits; ++i) m_pre = fmaxf(m_pre, p[i].m[s]);
    float l_pre = 0.0F, o_pre = 0.0F;
    if (m_pre > -CUDART_INF_F) {
        for (int i = 0; i < kSplits; ++i) {
            if (p[i].m[s] == -CUDART_INF_F) continue;
            const float w = expf(p[i].m[s] - m_pre);
            l_pre += p[i].l[s] * w;
            o_pre += p[i].o[s][t] * w;
        }
    }
    if (rotated_values) {
        // The target's values were rotated (nvfp4, k8v4): rotate the merged output back (one warp, 256 dimensions).
        __shared__ float rows[kDim];
        rows[t] = o_pre;
        __syncthreads();
        if (t < 32) {
            float v[8];
#pragma unroll
            for (int r = 0; r < 8; ++r) v[r] = rows[t + 32 * r];
            normalized_hadamard_d256_inplace(v, t);
#pragma unroll
            for (int r = 0; r < 8; ++r) rows[t + 32 * r] = v[r];
        }
        __syncthreads();
        o_pre = rows[t];
    }
    float m_blk = -CUDART_INF_F;
    for (int j = 0; j <= s; ++j) m_blk = fmaxf(m_blk, block_scores[j]);
    float l_blk = 0.0F, o_blk = 0.0F;
    for (int j = 0; j <= s; ++j) {
        const float w = expf(block_scores[j] - m_blk);
        l_blk += w;
        o_blk += w * __bfloat162float(key_value[(static_cast<std::int64_t>(b) * S + j) * 1024 + 512 + g * kDim + t]);
    }
    const float lse_pre = l_pre > 0.0F ? m_pre + logf(l_pre) : -CUDART_INF_F;
    const float lse_blk = m_blk + logf(l_blk);
    const float hi      = fmaxf(lse_pre, lse_blk);
    const float lse_kv  = hi + logf(expf(lse_pre - hi) + expf(lse_blk - hi));
    const float sk      = sink[h];
    const float top     = fmaxf(lse_kv, sk);
    const float lse_all = top + logf(expf(lse_kv - top) + expf(sk - top));
    // o = exp(lse_pre - L) o_pre / l_pre + exp(lse_blk - L) o_blk / l_blk.
    float o = 0.0F;
    if (l_pre > 0.0F) o += expf(lse_pre - lse_all) * (o_pre / l_pre);
    o += expf(lse_blk - lse_all) * (o_blk / l_blk);
    const float gate = __bfloat162float(query[static_cast<std::int64_t>(column) * query_rows + h * 512 + 256 + t]);
    ao[(static_cast<std::int64_t>(column) * 16 + h) * kDim + t] = to_bf(o * dspine2_detail::sigmoid(gate));
    if (t == 0) {
        stats[static_cast<std::int64_t>(column) * 32 + h]      = dspine2_detail::sigmoid(sk - lse_kv);
        stats[static_cast<std::int64_t>(column) * 32 + 16 + h] = 2.0F * dspine2_detail::sigmoid(0.2F * lse_kv) - 1.0F;
    }
}

// ---- the GDN reader -----------------------------------------------------------------------------------------------------

// One CTA of 128 threads (channel) per (head, lane).
__global__ void gdn_conv_kernel(const bf16* __restrict__ proj, int proj_rows, int row, int lanes,
                                const std::int32_t* __restrict__ valid, const bf16* __restrict__ weight, bool l2,
                                float* __restrict__ out, int channels) {
    __shared__ float shared[4];
    const int head = static_cast<int>(blockIdx.x), b = static_cast<int>(blockIdx.y), d = static_cast<int>(threadIdx.x);
    const int c    = head * 128 + d;
    float seq[3 + S];
    for (int t = 0; t < 3; ++t) {
        const std::int64_t column = static_cast<std::int64_t>(lanes) * S + b * 3 + t;
        seq[t] = valid[b * 3 + t] != 0 ? __bfloat162float(proj[column * proj_rows + row + c]) : 0.0F;
    }
    for (int s = 0; s < S; ++s) {
        seq[3 + s] = __bfloat162float(proj[(static_cast<std::int64_t>(b) * S + s) * proj_rows + row + c]);
    }
    float w[4];
    for (int j = 0; j < 4; ++j) w[j] = __bfloat162float(weight[c * 4 + j]);
    for (int s = 0; s < S; ++s) {
        float y = 0.0F;
        for (int j = 0; j < 4; ++j) y += seq[s + j] * w[j];
        y = dspine2_detail::silu(y);
        if (l2) {
            const float sum = block_sum<128>(y * y, shared);
            y *= rsqrtf(sum + 1e-6F);
        }
        out[(static_cast<std::int64_t>(b) * S + s) * channels + c] = y;
    }
}

// One CTA of 512 threads per (value head, lane): thread t reads value row v = t % 128 of the state over the key quarter
// t / 128 (the quarters' sums added in order), then the first 128 threads (thread v: value dimension v) finish.
constexpr int kGdnThreads = 512;

// Four consecutive state values (k fastest) from FP32 or FP16 states, exactly in FP32.
template <class State>
__device__ __forceinline__ float4 state4(const State* row, int k4) {
    if constexpr (std::is_same_v<State, float>) {
        return reinterpret_cast<const float4*>(row)[k4];
    } else {
        const uint2 w  = reinterpret_cast<const uint2*>(row)[k4];
        const auto* h  = reinterpret_cast<const __half*>(&w);
        return make_float4(__half2float(h[0]), __half2float(h[1]), __half2float(h[2]), __half2float(h[3]));
    }
}

template <class State>
__global__ void __launch_bounds__(kGdnThreads) gdn_read_kernel(
    const float* __restrict__ q, const float* __restrict__ k, const float* __restrict__ v, const bf16* __restrict__ gates,
    int gate_rows, int z_row, int a_row, int b_row, const float* __restrict__ a_log, const float* __restrict__ dt_bias,
    const State* __restrict__ states, std::int64_t slot_stride, const std::int32_t* __restrict__ slots,
    const bf16* __restrict__ norm, bf16* __restrict__ out) {
    __shared__ float qs[S][128];
    __shared__ float kf[S][128];
    __shared__ float part[4][2][S][128];
    __shared__ float kk[S][S], qk[S][S], cg[S], beta[S];
    __shared__ float shared[16];
    const int h = static_cast<int>(blockIdx.x), b = static_cast<int>(blockIdx.y), t = static_cast<int>(threadIdx.x);
    const int vd = t % 128, quarter = t / 128;
    const int kh = h / 2;
    const bool wy = k != nullptr;
    constexpr float scale = 0.08838834764831845F; // 1 / sqrt(128)
    if (quarter == 0) {
        for (int s = 0; s < S; ++s) {
            const std::int64_t col = static_cast<std::int64_t>(b) * S + s;
            qs[s][vd]              = q[col * 2048 + kh * 128 + vd];
            if (wy) kf[s][vd] = k[col * 2048 + kh * 128 + vd];
        }
    }
    __syncthreads();
    // r_q[s][v] = sum_k bf16(q[s][k]) bf16(S[v][k]), r_k likewise; S [k fastest, v, heads].
    const State* row = states + static_cast<std::int64_t>(slots[b]) * slot_stride + static_cast<std::int64_t>(h) * 128 * 128 +
                       static_cast<std::int64_t>(vd) * 128 + quarter * 32;
    float rq[S], rk[S];
#pragma unroll
    for (int s = 0; s < S; ++s) rq[s] = rk[s] = 0.0F;
#pragma unroll
    for (int k4 = 0; k4 < 8; ++k4) {
        const float4 w = state4(row, k4);
        const float sv[4] = {bfr(w.x), bfr(w.y), bfr(w.z), bfr(w.w)};
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int kc = quarter * 32 + k4 * 4 + i;
#pragma unroll
            for (int s = 0; s < S; ++s) {
                rq[s] += bfr(qs[s][kc]) * sv[i];
                if (wy) rk[s] += bfr(kf[s][kc]) * sv[i];
            }
        }
    }
#pragma unroll
    for (int s = 0; s < S; ++s) {
        part[quarter][0][s][vd] = rq[s];
        part[quarter][1][s][vd] = rk[s];
    }
    __syncthreads();
#pragma unroll
    for (int s = 0; s < S; ++s) {
        rq[s] = ((part[0][0][s][vd] + part[1][0][s][vd]) + part[2][0][s][vd]) + part[3][0][s][vd];
        rk[s] = ((part[0][1][s][vd] + part[1][1][s][vd]) + part[2][1][s][vd]) + part[3][1][s][vd];
    }
    float o[S];
    if (!wy) {
        for (int s = 0; s < S; ++s) o[s] = rq[s] * scale;
    } else {
        // kk = k k^T, qk = (q scale) k^T (FP32, unrounded), the gates and the cumulative decay.
        if (t < S * S) {
            const int i = t / S, j = t % S;
            float a1 = 0.0F, a2 = 0.0F;
            for (int e = 0; e < 128; ++e) {
                a1 += kf[i][e] * kf[j][e];
                a2 += (qs[i][e] * scale) * kf[j][e];
            }
            kk[i][j] = a1;
            qk[i][j] = a2;
        }
        if (t == 64) {
            float run = 0.0F;
            for (int s = 0; s < S; ++s) {
                const std::int64_t col = static_cast<std::int64_t>(b) * S + s;
                const float av = __bfloat162float(gates[col * gate_rows + a_row + h]);
                const float bv = __bfloat162float(gates[col * gate_rows + b_row + h]);
                const float x  = av + dt_bias[h];
                const float sp = x > 20.0F ? x : log1pf(expf(x));
                run += -expf(a_log[h]) * sp;
                cg[s]   = run;
                beta[s] = dspine2_detail::sigmoid(bv);
            }
        }
        __syncthreads();
        // rhs_i = (v_i - r_k_i e^G_i) beta_i; solve (I + L) delta = rhs by forward substitution (L strict lower).
        float delta[S];
        for (int i = 0; i < S; ++i) {
            const float vi = v[(static_cast<std::int64_t>(b) * S + i) * 4096 + h * 128 + vd];
            float x        = (vi - rk[i] * expf(cg[i])) * beta[i];
            for (int j = 0; j < i; ++j) x -= kk[i][j] * beta[i] * expf(cg[i] - cg[j]) * delta[j];
            delta[i] = x;
        }
        for (int i = 0; i < S; ++i) {
            float x = rq[i] * scale * expf(cg[i]);
            for (int j = 0; j <= i; ++j) x += qk[i][j] * (j < i ? expf(cg[i] - cg[j]) : 1.0F) * delta[j];
            o[i] = x;
        }
    }
    // Gated RMSNorm over the head's 128 values (the first quarter's threads; the others add nothing).
    for (int s = 0; s < S; ++s) {
        const std::int64_t col = static_cast<std::int64_t>(b) * S + s;
        const float sum        = block_sum<kGdnThreads>(quarter == 0 ? o[s] * o[s] : 0.0F, shared);
        if (quarter != 0) continue;
        const float inv = rsqrtf(sum / 128.0F + 1e-6F);
        const float z   = __bfloat162float(gates[col * gate_rows + z_row + h * 128 + vd]);
        out[col * 4096 + h * 128 + vd] = to_bf(o[s] * inv * __bfloat162float(norm[vd]) * dspine2_detail::sigmoid(z));
    }
}

// ---- the head's top-K -------------------------------------------------------------------------------------------------
//
// Keys order a column's logits: higher value first, then lower row (key = orderable(value) << 32 | ~row, descending).
// Stage 1 sorts groups of 32 K logits (bitonic, in shared memory) and keeps each group's best K; stage 2 sorts the
// groups' survivors (at most 8192) and keeps the best K.

__device__ __forceinline__ unsigned long long sort_key(float value, int row) {
    unsigned bits = __float_as_uint(value);
    bits          = (bits & 0x80000000U) != 0 ? ~bits : bits | 0x80000000U;
    return (static_cast<unsigned long long>(bits) << 32) | static_cast<unsigned>(~static_cast<unsigned>(row));
}

template <int N, int Block>
__device__ void bitonic_descending(unsigned long long* keys) {
    for (int size = 2; size <= N; size <<= 1) {
        for (int stride = size >> 1; stride > 0; stride >>= 1) {
            __syncthreads();
            for (int i = static_cast<int>(threadIdx.x); i < N / 2; i += Block) {
                const int lo = 2 * i - (i & (stride - 1));
                const int hi = lo + stride;
                const bool descending = (lo & size) == 0;
                const unsigned long long a = keys[lo], c = keys[hi];
                if ((a < c) == descending) {
                    keys[lo] = c;
                    keys[hi] = a;
                }
            }
        }
    }
    __syncthreads();
}

template <int K>
__global__ void topk_stage1_kernel(const float* __restrict__ logits, std::int64_t column_stride, int valid,
                                   unsigned long long* __restrict__ survivors, int groups) {
    constexpr int G = 32 * K, Block = 1024;
    extern __shared__ __align__(16) unsigned char shared_bytes[];
    auto* keys      = reinterpret_cast<unsigned long long*>(shared_bytes);
    const int group = static_cast<int>(blockIdx.x), n = static_cast<int>(blockIdx.y);
    const float* x  = logits + static_cast<std::int64_t>(n) * column_stride;
    for (int i = static_cast<int>(threadIdx.x); i < G; i += Block) {
        const int row = group * G + i;
        keys[i]       = row < valid ? sort_key(x[row], row) : 0ULL;
    }
    bitonic_descending<G, Block>(keys);
    for (int i = static_cast<int>(threadIdx.x); i < K; i += Block) {
        survivors[(static_cast<std::int64_t>(n) * groups + group) * K + i] = keys[i];
    }
}

// A merge level: CTA (group, column) sorts 32 K of the column's `count` keys and keeps the best K (keys past `count`
// are 0, below every real key); the last level writes the K rows' ids.
template <int K, bool Final>
__global__ void topk_merge_kernel(const unsigned long long* __restrict__ in, int count,
                                  unsigned long long* __restrict__ out, std::int32_t* __restrict__ ids) {
    constexpr int G = 32 * K, Block = 1024;
    extern __shared__ __align__(16) unsigned char shared_bytes[];
    auto* keys       = reinterpret_cast<unsigned long long*>(shared_bytes);
    const int group  = static_cast<int>(blockIdx.x), n = static_cast<int>(blockIdx.y);
    const int groups = static_cast<int>(gridDim.x);
    for (int i = static_cast<int>(threadIdx.x); i < G; i += Block) {
        const int at = group * G + i;
        keys[i]      = at < count ? in[static_cast<std::int64_t>(n) * count + at] : 0ULL;
    }
    bitonic_descending<G, Block>(keys);
    for (int i = static_cast<int>(threadIdx.x); i < K; i += Block) {
        if constexpr (Final) {
            ids[static_cast<std::int64_t>(n) * K + i] = static_cast<std::int32_t>(~static_cast<unsigned>(keys[i] & 0xffffffffULL));
        } else {
            out[(static_cast<std::int64_t>(n) * groups + group) * K + i] = keys[i];
        }
    }
}

template <int K>
void topk_levels(const Tensor& logits, std::int32_t valid, void* scratch, Tensor& ids, cudaStream_t stream);

// One CTA of 256 threads per column (cap <= 256): entry t's rank among the live entries by sort key (a NaN logit
// counts as -inf), the ranks below k written to ids; ranks past the live count repeat rank 0.
constexpr int kListedThreads = 256;

__global__ void __launch_bounds__(kListedThreads) topk_listed_kernel(const std::int32_t* __restrict__ rows,
                                                                     const float* __restrict__ logits,
                                                                     const std::int32_t* __restrict__ counts, int cap,
                                                                     int k, std::int32_t* __restrict__ ids) {
    __shared__ unsigned long long keys[kListedThreads];
    const int n = static_cast<int>(blockIdx.x), t = static_cast<int>(threadIdx.x);
    const int count = min(counts[n], cap);
    unsigned long long key = 0;
    int row                = 0;
    if (t < count) {
        const float v = logits[static_cast<std::int64_t>(n) * cap + t];
        row           = rows[static_cast<std::int64_t>(n) * cap + t];
        key           = sort_key(v == v ? v : -CUDART_INF_F, row);
    }
    keys[t] = key;
    __syncthreads();
    std::int32_t* out = ids + static_cast<std::int64_t>(n) * k;
    if (t < count) {
        int rank = 0;
        for (int j = 0; j < count; ++j) rank += keys[j] > key ? 1 : 0;
        if (rank < k) out[rank] = row;
    }
    __syncthreads();
    if (t >= count && t < k) out[t] = count > 0 ? out[0] : 0;
}

template <class Kernel>
void allow_shared(Kernel kernel, std::size_t bytes) {
    CUDA_CHECK(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(bytes)));
}

const bf16* cbf(const Tensor& t) { return static_cast<const bf16*>(t.data); }
const float* cf(const Tensor& t) { return static_cast<const float*>(t.data); }
const std::int32_t* ci(const Tensor& t) { return static_cast<const std::int32_t*>(t.data); }

} // namespace

std::size_t dspine2_qsa_attention_scratch_bytes(std::int32_t lanes) {
    return sizeof(Partial) * static_cast<std::size_t>(kSplits) * 16 * static_cast<std::size_t>(lanes);
}

void dspine2_qsa_attention(const Tensor& q, const Tensor& block_k, const Tensor& key_value, const Tensor& query,
                           const DSpine2TargetKV& target, const Tensor& positions, const Tensor& lengths,
                           const Tensor& sink, void* scratch, Tensor& ao, Tensor& stats, cudaStream_t stream) {
    constexpr const char* op = "dspine2_qsa_attention";
    const std::int32_t B     = static_cast<std::int32_t>(lengths.numel()), R = B * S;
    need(B >= 1 && B <= 8 && is(lengths, DType::I32, B) && is(q, DType::BF16, 4096LL * R) &&
             is(block_k, DType::BF16, 512LL * R) && is(key_value, DType::BF16, 1024LL * R) &&
             query.dtype == DType::BF16 && query.ne[0] >= 8192 && query.ne[1] == R &&
             is(positions, DType::I32, static_cast<std::int64_t>(kDSpine2Selected) * B) && is(sink, DType::FP32, 16) &&
             is(ao, DType::BF16, 4096LL * R) && is(stats, DType::FP32, 32LL * R) && scratch != nullptr,
         op, "the block's tensors do not match the lanes");
    const PagedKVLayerView& kv = target.kv;
    const KvCacheStorage st    = kv.storage;
    need(kv.head_dim == kDim && kv.num_kv_heads == 2 && kv.k_pages.ne[1] == 64 &&
             kv.k_pages.ne[2] == 2,
         op, "the target's K/V must be page-major [256, 64, 2, pages] planes of two heads");
    need(target.block_tables.dtype == DType::I32 && is(target.table_rows, DType::I32, B), op,
         "block tables I32 [pages per row, rows], table rows I32 [B]");
    auto* partials = static_cast<Partial*>(scratch);
    const dim3 grid(kSplits, 16, static_cast<unsigned>(B));
    bool rotated_values = false;
    const auto launch = [&]<KvCacheStorage Storage>() {
        rotated_values = KvRows<Storage>::kRotV;
        qsa_split_kernel<Storage><<<grid, kAttnThreads, 0, stream>>>(
            kv.k_pages.data, kv.v_pages.data, kv.k_scale_pages.data, kv.v_scale_pages.data, cbf(q), 2,
            ci(target.block_tables), target.block_tables.ne[0], ci(target.table_rows), ci(positions), ci(lengths),
            partials);
    };
    switch (st) {
    case KvCacheStorage::BFloat16: launch.template operator()<KvCacheStorage::BFloat16>(); break;
    case KvCacheStorage::Bf16Packed: launch.template operator()<KvCacheStorage::Bf16Packed>(); break;
    case KvCacheStorage::Int8Group64: launch.template operator()<KvCacheStorage::Int8Group64>(); break;
    case KvCacheStorage::Fp8E4M3Row256: launch.template operator()<KvCacheStorage::Fp8E4M3Row256>(); break;
    case KvCacheStorage::Nvfp4Group16: launch.template operator()<KvCacheStorage::Nvfp4Group16>(); break;
    case KvCacheStorage::Fp8KeyNvfp4Value: launch.template operator()<KvCacheStorage::Fp8KeyNvfp4Value>(); break;
    default: fail(op, "the vector-quantized KV storages (vq2, k4v2) are not read by the DSpine2 drafter");
    }
    CUDA_CHECK(cudaGetLastError());
    qsa_combine_kernel<<<dim3(16, static_cast<unsigned>(R)), 256, 0, stream>>>(
        cbf(q), cbf(block_k), cbf(key_value), cbf(query), query.ne[0], cf(sink), partials, rotated_values,
        static_cast<bf16*>(ao.data), static_cast<float*>(stats.data));
    CUDA_CHECK(cudaGetLastError());
}

void dspine2_gdn_conv(const Tensor& proj, std::int32_t row, std::int32_t channels, const Tensor& valid,
                      const Tensor& weight, bool l2, Tensor& out, cudaStream_t stream) {
    constexpr const char* op = "dspine2_gdn_conv";
    const std::int32_t B     = static_cast<std::int32_t>(valid.numel() / 3);
    need(B >= 1 && is(valid, DType::I32, 3LL * B) && proj.dtype == DType::BF16 && proj.is_contiguous() &&
             proj.ne[1] == 10 * B && row >= 0 && channels % 128 == 0 && row + channels <= proj.ne[0] &&
             is(weight, DType::BF16, 4LL * channels) && is(out, DType::FP32, static_cast<std::int64_t>(channels) * S * B),
         op, "proj BF16 [P, 10B], channels a multiple of 128, weight [C, 4], out FP32 [C, 7B]");
    gdn_conv_kernel<<<dim3(static_cast<unsigned>(channels / 128), static_cast<unsigned>(B)), 128, 0, stream>>>(
        cbf(proj), proj.ne[0], row, B, ci(valid), cbf(weight), l2, static_cast<float*>(out.data), channels);
    CUDA_CHECK(cudaGetLastError());
}

void dspine2_gdn_read(const Tensor& q, const Tensor* k, const Tensor* v, const Tensor& gates, std::int32_t z_row,
                      std::int32_t a_row, std::int32_t b_row, const Tensor* a_log, const Tensor* dt_bias,
                      const DSpine2TargetState& state, const Tensor& norm, Tensor& out, cudaStream_t stream) {
    constexpr const char* op = "dspine2_gdn_read";
    const auto B             = static_cast<std::int32_t>(state.slots.numel());
    const std::int32_t R     = B * S;
    const bool wy            = k != nullptr;
    need(B >= 1 && B <= 8 && is(state.slots, DType::I32, B) && state.base != nullptr && state.slot_stride >= 128LL * 128 * 32 &&
             is(q, DType::FP32, 2048LL * R) && is(norm, DType::BF16, 128) && is(out, DType::BF16, 4096LL * R) &&
             gates.dtype == DType::BF16 && gates.ne[1] >= R && z_row >= 0 && z_row + 4096 <= gates.ne[0],
         op, "q FP32 [2048, 7B], gates BF16 [P, >= 7B], norm [128], out [4096, 7B]");
    need(wy == (v != nullptr) && wy == (a_log != nullptr) && wy == (dt_bias != nullptr) && wy == (a_row >= 0) &&
             wy == (b_row >= 0),
         op, "inblock reads k, v, a, b, A_log and dt_bias; readonly none of them");
    if (wy) {
        need(is(*k, DType::FP32, 2048LL * R) && is(*v, DType::FP32, 4096LL * R) && is(*a_log, DType::FP32, 32) &&
                 is(*dt_bias, DType::FP32, 32) && a_row + 32 <= gates.ne[0] && b_row + 32 <= gates.ne[0],
             op, "k FP32 [2048, 7B], v FP32 [4096, 7B], A_log and dt_bias FP32 [32]");
    }
    const dim3 grid(32, static_cast<unsigned>(B));
    if (state.fp16) {
        gdn_read_kernel<__half><<<grid, kGdnThreads, 0, stream>>>(
            cf(q), wy ? cf(*k) : nullptr, wy ? cf(*v) : nullptr, cbf(gates), gates.ne[0], z_row, a_row, b_row,
            wy ? cf(*a_log) : nullptr, wy ? cf(*dt_bias) : nullptr, static_cast<const __half*>(state.base),
            state.slot_stride, ci(state.slots), cbf(norm), static_cast<bf16*>(out.data));
    } else {
        gdn_read_kernel<float><<<grid, kGdnThreads, 0, stream>>>(
            cf(q), wy ? cf(*k) : nullptr, wy ? cf(*v) : nullptr, cbf(gates), gates.ne[0], z_row, a_row, b_row,
            wy ? cf(*a_log) : nullptr, wy ? cf(*dt_bias) : nullptr, static_cast<const float*>(state.base),
            state.slot_stride, ci(state.slots), cbf(norm), static_cast<bf16*>(out.data));
    }
    CUDA_CHECK(cudaGetLastError());
}

std::size_t dspine2_topk_scratch_bytes(std::int32_t valid, std::int32_t columns, std::int32_t k) {
    // Two ping-pong planes of the first level's survivors.
    const std::int32_t groups = (valid + 32 * k - 1) / (32 * k);
    return 2 * static_cast<std::size_t>(columns) * groups * k * sizeof(unsigned long long);
}

namespace {

template <int K>
void topk_levels(const Tensor& logits, std::int32_t valid, void* scratch, Tensor& ids, cudaStream_t stream) {
    constexpr int G = 32 * K;
    const std::int32_t N      = logits.ne[1];
    const std::size_t shared  = sizeof(unsigned long long) * G;
    static const bool ready   = [&] {
        allow_shared(topk_stage1_kernel<K>, shared);
        allow_shared(topk_merge_kernel<K, false>, shared);
        allow_shared(topk_merge_kernel<K, true>, shared);
        return true;
    }();
    (void)ready;
    std::int32_t groups = (valid + G - 1) / G;
    auto* planes        = static_cast<unsigned long long*>(scratch);
    unsigned long long* plane[2] = {planes, planes + static_cast<std::size_t>(N) * groups * K};
    topk_stage1_kernel<K><<<dim3(static_cast<unsigned>(groups), static_cast<unsigned>(N)), 1024, shared, stream>>>(
        static_cast<const float*>(logits.data), logits.ne[0], valid, plane[0], groups);
    CUDA_CHECK(cudaGetLastError());
    int from = 0;
    while (groups > 1) {
        const std::int32_t count = groups * K, next = (count + G - 1) / G;
        if (next == 1) { break; }
        topk_merge_kernel<K, false><<<dim3(static_cast<unsigned>(next), static_cast<unsigned>(N)), 1024, shared, stream>>>(
            plane[from], count, plane[1 - from], nullptr);
        CUDA_CHECK(cudaGetLastError());
        from   = 1 - from;
        groups = next;
    }
    topk_merge_kernel<K, true><<<dim3(1, static_cast<unsigned>(N)), 1024, shared, stream>>>(
        plane[from], groups * K, nullptr, static_cast<std::int32_t*>(ids.data));
    CUDA_CHECK(cudaGetLastError());
}

} // namespace

void dspine2_topk(const Tensor& logits, std::int32_t valid, std::int32_t k, void* scratch, Tensor& ids,
                  cudaStream_t stream) {
    constexpr const char* op = "dspine2_topk";
    const std::int32_t N     = logits.ne[1];
    need((k == 64 || k == 128) && logits.dtype == DType::FP32 && logits.is_contiguous() && valid >= k &&
             valid <= logits.ne[0] && N >= 1 && is(ids, DType::I32, static_cast<std::int64_t>(k) * N) && scratch != nullptr,
         op, "k 64 or 128 over FP32 logits [>= valid, N], ids I32 [k, N]");
    if (k == 64) {
        topk_levels<64>(logits, valid, scratch, ids, stream);
    } else {
        topk_levels<128>(logits, valid, scratch, ids, stream);
    }
}

void dspine2_topk_listed(const Tensor& rows, const Tensor& logits, const Tensor& counts, std::int32_t k, Tensor& ids,
                         cudaStream_t stream) {
    constexpr const char* op = "dspine2_topk_listed";
    const std::int32_t cap = rows.ne[0], N = rows.ne[1];
    need(cap >= 1 && cap <= kListedThreads && k >= 1 && k <= cap && N >= 1 &&
             is(rows, DType::I32, static_cast<std::int64_t>(cap) * N) &&
             is(logits, DType::FP32, static_cast<std::int64_t>(cap) * N) && is(counts, DType::I32, N) &&
             is(ids, DType::I32, static_cast<std::int64_t>(k) * N),
         op, "rows I32 and logits FP32 [cap, N] (cap <= 256), counts I32 [N], ids I32 [k, N] (k <= cap)");
    topk_listed_kernel<<<static_cast<unsigned>(N), kListedThreads, 0, stream>>>(ci(rows), cf(logits), ci(counts), cap,
                                                                                 k, static_cast<std::int32_t*>(ids.data));
    CUDA_CHECK(cudaGetLastError());
}

} // namespace infernix::ops
