// Producers of the q8-dual-int8 route's activations (include/infernix/ops/q8_encode.h): gated_rmsnorm's rows of 128,
// sigmoid_mul's and silu_mul's products written as the planes of ops/linear/q8/q8_dual_int8_encode.cuh instead of BF16.
//
// Each value is its Op's own BF16 result (the same arithmetic and rounding: rmsnorm_warp_bf16x2_kernel's gated rows of
// 128, a lane's pairs lane and lane + 32 summed in that order, then warp_reduce_sum; sigmoid_gate_mul_pair;
// silu_mul_pair), and each
// 32-value group is encoded with the encoder's helpers, so the planes are those linear() writes from the BF16 result.
// A group's largest |value| and its finiteness come from one integer max of the values' |bits| (a non-finite value's
// are at least 0x7F800000), the order of non-negative floats.

#include "infernix/ops/q8_encode.h"

#include "core/device.h"
#include "core/pdl.cuh"
#include "ops/common/bf16_vector.cuh"
#include "ops/common/memory.cuh"
#include "ops/common/warp.cuh"
#include "ops/kernel/rmsnorm.cuh"
#include "ops/kernel/sigmoid_gate_mul_pair.cuh"
#include "ops/kernel/silu_mul_pair.cuh"
#include "ops/linear/q8/q8_dual_int8_encode.cuh"
#include "ops/linear/q8/q8_dual_int8_ops.h"

#include <cuda_bf16.h>

#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <string>

namespace infernix::ops {
namespace {

using detail::Q8DualInt8Planes;

constexpr int kMaxK = 8192;
constexpr unsigned kNonFiniteBits = 0x7F800000u;

__device__ __forceinline__ unsigned abs_bits(float v) { return __float_as_uint(v) & 0x7FFFFFFFu; }

// The codes of `n` consecutive values (n = 2 or 8) packed little-endian: hi (s8 codes, or a code's high byte for two
// limbs) and lo (two limbs: the low bytes).
template <int Limbs, int N>
__device__ __forceinline__ void pack_codes(const float (&v)[N], int E, bool finite, std::uint32_t (&hi)[(N + 3) / 4],
                                           std::uint32_t (&lo)[(N + 3) / 4]) {
#pragma unroll
    for (int w = 0; w < (N + 3) / 4; ++w) { hi[w] = 0, lo[w] = 0; }
#pragma unroll
    for (int i = 0; i < N; ++i) {
        const int q = detail::q8_dual_int8_code<Limbs>(v[i], E, finite);
        if constexpr (Limbs == 2) {
            hi[i / 4] |= static_cast<std::uint32_t>(static_cast<std::uint8_t>(q >> 8)) << (8 * (i % 4));
            lo[i / 4] |= static_cast<std::uint32_t>(q & 0xFF) << (8 * (i % 4));
        } else {
            hi[i / 4] |= static_cast<std::uint32_t>(static_cast<std::uint8_t>(q)) << (8 * (i % 4));
        }
    }
}

// One CTA a token, 16 warps; warp w takes rows w, w + 16, ... of the token's `heads` rows of 128 (K = 128 heads), Rows
// at a time with every load issued first. A row's lane holds pairs lane and lane + 32 (elements 2 lane and 64 + 2 lane,
// +1): pair p of lanes 0-15 is group 4 r + 2 p, of lanes 16-31 group 4 r + 2 p + 1.
constexpr int kNormThreads = 512;
constexpr int kNormWarps   = kNormThreads / kWarpSize;

template <int Limbs, RmsEpilogue Epilogue, int Rows>
__global__ __launch_bounds__(kNormThreads) void gated_rmsnorm_q8_encode_kernel(
    const __nv_bfloat162* x, const __nv_bfloat162* __restrict__ weight,
    const __nv_bfloat162* z, int heads, float eps, int padded_k, Q8DualInt8Planes planes) {
    const int t    = static_cast<int>(blockIdx.x);
    const int lane = static_cast<int>(threadIdx.x) & (kWarpSize - 1);
    const int warp = static_cast<int>(threadIdx.x) / kWarpSize;
    __nv_bfloat162 weights[2];
#pragma unroll
    for (int p = 0; p < 2; ++p) { weights[p] = weight[lane + p * kWarpSize]; }
    pdl::enter();
    bool all_finite = true;
    for (int r0 = warp; r0 < heads; r0 += kNormWarps * Rows) {
        __nv_bfloat162 values[Rows][2], gates[Rows][2];
#pragma unroll
        for (int j = 0; j < Rows; ++j) {
            const int r = r0 + j * kNormWarps;
            if (r < heads) {
                const std::int64_t row_base = (static_cast<std::int64_t>(t) * heads + r) * 64;
#pragma unroll
                for (int p = 0; p < 2; ++p) {
                    values[j][p] = x[row_base + lane + p * kWarpSize];
                    gates[j][p]  = z[row_base + lane + p * kWarpSize];
                }
            }
        }
#pragma unroll
        for (int j = 0; j < Rows; ++j) {
            const int r = r0 + j * kNormWarps;
            if (r >= heads) { continue; } // warp-uniform
            float sum = 0.0f;
#pragma unroll
            for (int p = 0; p < 2; ++p) {
                const float2 xf = __bfloat1622float2(values[j][p]);
                sum += xf.x * xf.x + xf.y * xf.y;
            }
            sum       = warp_reduce_sum(sum);
            float inv = lane == 0 ? rsqrtf(sum / 128.0f + eps) : 0.0f;
            inv       = __shfl_sync(kFullWarpMask, inv, 0);
#pragma unroll
            for (int p = 0; p < 2; ++p) {
                const float2 xf = __bfloat1622float2(values[j][p]);
                const float2 wf = __bfloat1622float2(weights[p]);
                const float2 zf = __bfloat1622float2(gates[j][p]);
                const float2 y  = __bfloat1622float2(__floats2bfloat162_rn(
                    rmsnorm_epilogue<Epilogue>(xf.x, inv, wf.x, zf.x), rmsnorm_epilogue<Epilogue>(xf.y, inv, wf.y, zf.y)));
                unsigned key = max(abs_bits(y.x), abs_bits(y.y));
#pragma unroll
                for (int o = 1; o < 16; o <<= 1) { key = max(key, __shfl_xor_sync(kFullWarpMask, key, o)); }
                const bool finite = key < kNonFiniteBits;
                all_finite        = all_finite && finite;
                const int g       = 4 * r + 2 * p + lane / 16;
                const int E       = detail::q8_dual_int8_group_exponent(__uint_as_float(key), finite);
                const float v[2]  = {y.x, y.y};
                std::uint32_t hw[1], lw[1];
                pack_codes<Limbs, 2>(v, E, finite, hw, lw);
                // An even lane writes its own and its neighbour's codes in one word.
                hw[0] |= __shfl_down_sync(kFullWarpMask, hw[0], 1) << 16;
                if constexpr (Limbs == 2) { lw[0] |= __shfl_down_sync(kFullWarpMask, lw[0], 1) << 16; }
                const std::size_t at = static_cast<std::size_t>(t) * padded_k + g * 32 + (lane % 16) * 2;
                if ((lane & 1) == 0) {
                    *reinterpret_cast<std::uint32_t*>(planes.hi + at) = hw[0];
                    if constexpr (Limbs == 2) { *reinterpret_cast<std::uint32_t*>(planes.lo + at) = lw[0]; }
                }
                if (lane % 16 == 0) { detail::q8_dual_int8_store_group_scale<Limbs>(planes, g, t, E); }
            }
        }
    }
    const int any_bad = __syncthreads_or(all_finite ? 0 : 1);
    if (threadIdx.x == 0) { planes.bad[t] = static_cast<std::uint8_t>(any_bad); }
}

// One CTA a token: thread i takes packs (8 values) i, i + 256, ... of the token's K / 8, every load issued first; a
// group's four packs are four neighbouring lanes.
constexpr int kGateThreads = 256;
constexpr int kGateIters   = kMaxK / 8 / kGateThreads;

template <int Limbs>
__global__ __launch_bounds__(kGateThreads) void sigmoid_mul_q8_encode_kernel(const Bf16x8Pack* gate,
                                                                             const Bf16x8Pack* x, int k,
                                                                             Q8DualInt8Planes planes) {
    const int t     = static_cast<int>(blockIdx.x);
    const int packs = k / 8;
    pdl::enter();
    Bf16x8Pack gv[kGateIters], xv[kGateIters];
#pragma unroll
    for (int i = 0; i < kGateIters; ++i) {
        const int pack = static_cast<int>(threadIdx.x) + i * kGateThreads;
        if (pack < packs) {
            gv[i] = load_vec<Bf16x8Pack>(gate + static_cast<std::size_t>(t) * packs + pack);
            xv[i] = load_vec<Bf16x8Pack>(x + static_cast<std::size_t>(t) * packs + pack);
        }
    }
    bool all_finite = true;
#pragma unroll
    for (int i = 0; i < kGateIters; ++i) {
        const int pack0 = i * kGateThreads;
        if (pack0 >= packs) { break; } // CTA-uniform
        const int pack    = static_cast<int>(threadIdx.x) + pack0;
        const bool active = pack < packs; // a group's four lanes alike (packs is a multiple of 4)
        float v[8]   = {};
        unsigned key = 0;
        if (active) {
#pragma unroll
            for (int q = 0; q < 4; ++q) {
                const float2 y = __bfloat1622float2(sigmoid_gate_mul_pair(gv[i].pair[q], xv[i].pair[q]));
                v[2 * q] = y.x, v[2 * q + 1] = y.y;
                key = max(key, max(abs_bits(y.x), abs_bits(y.y)));
            }
        }
#pragma unroll
        for (int o = 1; o < 4; o <<= 1) { key = max(key, __shfl_xor_sync(kFullWarpMask, key, o)); }
        if (!active) { continue; }
        const bool finite = key < kNonFiniteBits;
        all_finite        = all_finite && finite;
        const int E       = detail::q8_dual_int8_group_exponent(__uint_as_float(key), finite);
        std::uint32_t hw[2], lw[2];
        pack_codes<Limbs, 8>(v, E, finite, hw, lw);
        const std::size_t at = static_cast<std::size_t>(t) * k + static_cast<std::size_t>(pack) * 8;
        *reinterpret_cast<uint2*>(planes.hi + at) = make_uint2(hw[0], hw[1]);
        if constexpr (Limbs == 2) { *reinterpret_cast<uint2*>(planes.lo + at) = make_uint2(lw[0], lw[1]); }
        if ((threadIdx.x & 3) == 0) { detail::q8_dual_int8_store_group_scale<Limbs>(planes, pack / 4, t, E); }
    }
    const int any_bad = __syncthreads_or(all_finite ? 0 : 1);
    if (threadIdx.x == 0) { planes.bad[t] = static_cast<std::uint8_t>(any_bad); }
}

// One warp a token, eight tokens a CTA: lane l takes packs l, l + 32, ... of the token's K / 8 (K a multiple of 256, so
// every lane has a pack each step and a group's four packs are four neighbouring lanes); gate and up columns at their
// own strides (in packs).
constexpr int kSiluThreads = 256;
constexpr int kSiluTokens  = kSiluThreads / kWarpSize;

template <int Limbs>
__global__ __launch_bounds__(kSiluThreads) void silu_mul_q8_encode_kernel(const Bf16x8Pack* gate,
                                                                          const Bf16x8Pack* up,
                                                                          std::int64_t gate_stride, std::int64_t up_stride,
                                                                          int k, int tokens, Q8DualInt8Planes planes) {
    const int lane = static_cast<int>(threadIdx.x) & (kWarpSize - 1);
    const int t    = static_cast<int>(blockIdx.x) * kSiluTokens + static_cast<int>(threadIdx.x) / kWarpSize;
    pdl::enter();
    if (t >= tokens) { return; } // warp-uniform
    const Bf16x8Pack* g = gate + t * gate_stride;
    const Bf16x8Pack* u = up + t * up_stride;
    const int packs     = k / 8;
    bool all_finite     = true;
#pragma unroll 2
    for (int pack = lane; pack < packs; pack += kWarpSize) {
        const Bf16x8Pack gv = load_vec<Bf16x8Pack>(g + pack);
        const Bf16x8Pack uv = load_vec<Bf16x8Pack>(u + pack);
        float v[8];
        unsigned key = 0;
#pragma unroll
        for (int q = 0; q < 4; ++q) {
            const float2 y = __bfloat1622float2(silu_mul_pair(gv.pair[q], uv.pair[q]));
            v[2 * q] = y.x, v[2 * q + 1] = y.y;
            key = max(key, max(abs_bits(y.x), abs_bits(y.y)));
        }
#pragma unroll
        for (int o = 1; o < 4; o <<= 1) { key = max(key, __shfl_xor_sync(kFullWarpMask, key, o)); }
        const bool finite = key < kNonFiniteBits;
        all_finite        = all_finite && finite;
        const int E       = detail::q8_dual_int8_group_exponent(__uint_as_float(key), finite);
        std::uint32_t hw[2], lw[2];
        pack_codes<Limbs, 8>(v, E, finite, hw, lw);
        const std::size_t at = static_cast<std::size_t>(t) * k + static_cast<std::size_t>(pack) * 8;
        *reinterpret_cast<uint2*>(planes.hi + at) = make_uint2(hw[0], hw[1]);
        if constexpr (Limbs == 2) { *reinterpret_cast<uint2*>(planes.lo + at) = make_uint2(lw[0], lw[1]); }
        if ((lane & 3) == 0) { detail::q8_dual_int8_store_group_scale<Limbs>(planes, pack / 4, t, E); }
    }
    const bool any_bad = __any_sync(kFullWarpMask, !all_finite);
    if (lane == 0) { planes.bad[t] = static_cast<std::uint8_t>(any_bad ? 1 : 0); }
}

[[noreturn]] void refuse(const char* op, const char* what) { throw std::invalid_argument(std::string(op) + ": " + what); }

// The limbs linear() runs `w` with under `routes` (its q8-dual-int8 condition), 0 if it takes another route.
int limbs_of(const Weight& w, LinearPolicy policy, LinearRoutes routes) {
    const int limbs = detail::q8_dual_int8_limbs(routes);
    if (limbs == 0 || w.qtype != QType::Q8_G32_FP16 || w.layout != QuantLayout::RowSplit || column_invariant(policy) ||
        !detail::q8_dual_int8_admits(w.n, w.k, w.padded_shape[1], limbs) || w.k > kMaxK) {
        return 0;
    }
    return limbs;
}

int require_limbs(const char* op, const Weight& w, LinearRoutes routes) {
    // The producers and linear_q8_encoded take no policy: the caller checked linear_q8_encoded_supported with its own.
    const int limbs = limbs_of(w, LinearPolicy::A16Only, routes);
    if (limbs == 0) { refuse(op, "the projection takes no q8-dual-int8 route under these routes"); }
    return limbs;
}

bool contiguous_bf16(const Tensor& t, std::uintptr_t alignment) {
    return t.dtype == DType::BF16 && t.is_contiguous() && t.data != nullptr &&
           reinterpret_cast<std::uintptr_t>(t.data) % alignment == 0;
}

Q8DualInt8Planes encoded_planes(const char* op, Tensor& encoded, const Weight& w, std::int32_t tokens, int limbs) {
    if (encoded.dtype != DType::I32 || !encoded.is_contiguous() || encoded.data == nullptr ||
        encoded.bytes() < detail::q8_dual_int8_planes_bytes(w.padded_shape[1], tokens, limbs) ||
        reinterpret_cast<std::uintptr_t>(encoded.data) % 256 != 0) {
        refuse(op, "encoded must be contiguous I32 of linear_q8_encoded_bytes, 256-byte aligned");
    }
    return detail::carve_q8_dual_int8_planes(encoded.data, w.padded_shape[1], tokens, limbs);
}

template <int Limbs, RmsEpilogue Epilogue>
void launch_gated(const Tensor& x, const Tensor& weight, const Tensor& z, std::int32_t heads, std::int32_t tokens,
                  float eps, std::int32_t padded_k, const Q8DualInt8Planes& planes, cudaStream_t stream) {
    const auto launch = [&](auto kernel) {
        CUDA_CHECK(pdl::launch_consumer({dim3(static_cast<unsigned>(tokens)), dim3(kNormThreads), 0, stream}, kernel,
                                        static_cast<const __nv_bfloat162*>(x.data),
                                        static_cast<const __nv_bfloat162*>(weight.data),
                                        static_cast<const __nv_bfloat162*>(z.data), static_cast<int>(heads), eps,
                                        static_cast<int>(padded_k), planes));
    };
    if (heads % (2 * kNormWarps) == 0) {
        launch(gated_rmsnorm_q8_encode_kernel<Limbs, Epilogue, 2>);
    } else {
        launch(gated_rmsnorm_q8_encode_kernel<Limbs, Epilogue, 1>);
    }
}

} // namespace

bool linear_q8_encoded_supported(const Weight& w, LinearPolicy policy, LinearRoutes routes) noexcept {
    return valid_linear_routes(routes) && valid_linear_policy(policy) && limbs_of(w, policy, routes) != 0;
}

std::size_t linear_q8_encoded_bytes(const Weight& w, std::int32_t tokens, LinearRoutes routes) {
    const int limbs = require_limbs("linear_q8_encoded_bytes", w, routes);
    if (tokens <= 0) { refuse("linear_q8_encoded_bytes", "tokens must be positive"); }
    return detail::q8_dual_int8_planes_bytes(w.padded_shape[1], tokens, limbs);
}

void gated_rmsnorm_q8_encoded(const Tensor& x, const Tensor& weight, const Tensor& z, RmsGate gate, float eps,
                              const Weight& w, LinearRoutes routes, Tensor& encoded, cudaStream_t stream) {
    constexpr const char* kOp = "gated_rmsnorm_q8_encoded";
    const int limbs = require_limbs(kOp, w, routes);
    if (w.k % 128 != 0) { refuse(kOp, "the projection's K must be whole rows of 128"); }
    const std::int32_t heads = w.k / 128;
    if (x.ne[0] != 128 || x.ne[2] != 1 || x.ne[3] != 1 || !contiguous_bf16(x, 4) || !contiguous_bf16(z, 4) ||
        !contiguous_bf16(weight, 4)) {
        refuse(kOp, "x, z and weight must be 4-byte aligned contiguous BF16 rows of 128");
    }
    for (int i = 0; i < 4; ++i) {
        if (z.ne[i] != x.ne[i]) { refuse(kOp, "z must have x's shape"); }
    }
    if (weight.ne[0] != 128 || weight.ne[1] != 1 || weight.ne[2] != 1 || weight.ne[3] != 1) {
        refuse(kOp, "weight must be [128]");
    }
    if (!(eps > 0.0f) || !std::isfinite(eps)) { refuse(kOp, "eps must be positive and finite"); }
    if (x.ne[1] <= 0 || x.ne[1] % heads != 0) { refuse(kOp, "x's rows must form whole columns of the projection's K"); }
    const std::int32_t tokens     = x.ne[1] / heads;
    const Q8DualInt8Planes planes = encoded_planes(kOp, encoded, w, tokens, limbs);
    const std::int32_t padded_k   = w.padded_shape[1];
    if (limbs == 2) {
        if (gate == RmsGate::Sigmoid) {
            launch_gated<2, RmsEpilogue::SigmoidGated>(x, weight, z, heads, tokens, eps, padded_k, planes, stream);
        } else {
            launch_gated<2, RmsEpilogue::Gated>(x, weight, z, heads, tokens, eps, padded_k, planes, stream);
        }
    } else if (gate == RmsGate::Sigmoid) {
        launch_gated<1, RmsEpilogue::SigmoidGated>(x, weight, z, heads, tokens, eps, padded_k, planes, stream);
    } else {
        launch_gated<1, RmsEpilogue::Gated>(x, weight, z, heads, tokens, eps, padded_k, planes, stream);
    }
}

void sigmoid_mul_q8_encoded(const Tensor& gate, const Tensor& x, const Weight& w, LinearRoutes routes, Tensor& encoded,
                            cudaStream_t stream) {
    constexpr const char* kOp = "sigmoid_mul_q8_encoded";
    const int limbs = require_limbs(kOp, w, routes);
    if (!contiguous_bf16(x, 16) || !contiguous_bf16(gate, 16) || x.ne[0] != w.k || x.ne[1] <= 0 || x.ne[2] != 1 ||
        x.ne[3] != 1) {
        refuse(kOp, "x must be contiguous 16-byte aligned BF16 [K, T] and gate the same");
    }
    for (int i = 0; i < 4; ++i) {
        if (gate.ne[i] != x.ne[i]) { refuse(kOp, "gate must have x's shape"); }
    }
    const std::int32_t tokens     = x.ne[1];
    const Q8DualInt8Planes planes = encoded_planes(kOp, encoded, w, tokens, limbs);
    const auto launch = [&](auto kernel) {
        CUDA_CHECK(pdl::launch_consumer({dim3(static_cast<unsigned>(tokens)), dim3(kGateThreads), 0, stream}, kernel,
                                        static_cast<const Bf16x8Pack*>(gate.data), static_cast<const Bf16x8Pack*>(x.data),
                                        static_cast<int>(w.k), planes));
    };
    if (limbs == 2) {
        launch(sigmoid_mul_q8_encode_kernel<2>);
    } else {
        launch(sigmoid_mul_q8_encode_kernel<1>);
    }
}

void silu_mul_q8_encoded(const Tensor& gate, const Tensor& up, const Weight& w, LinearRoutes routes, Tensor& encoded,
                         cudaStream_t stream) {
    constexpr const char* kOp = "silu_mul_q8_encoded";
    const int limbs = require_limbs(kOp, w, routes);
    const auto columns = [&](const Tensor& t) {
        return t.dtype == DType::BF16 && t.data != nullptr && t.ne[0] == w.k && t.ne[1] > 0 && t.ne[2] == 1 &&
               t.ne[3] == 1 && t.nb[0] == 2 && t.nb[1] % 16 == 0 && reinterpret_cast<std::uintptr_t>(t.data) % 16 == 0;
    };
    if (w.k % 256 != 0 || !columns(gate) || !columns(up) || up.ne[1] != gate.ne[1]) {
        refuse(kOp, "gate and up must be BF16 [K, T] with contiguous 16-byte aligned columns, K a multiple of 256");
    }
    const std::int32_t tokens     = gate.ne[1];
    const Q8DualInt8Planes planes = encoded_planes(kOp, encoded, w, tokens, limbs);
    const auto launch = [&](auto kernel) {
        CUDA_CHECK(pdl::launch_consumer(
            {dim3(static_cast<unsigned>((tokens + kSiluTokens - 1) / kSiluTokens)), dim3(kSiluThreads), 0, stream}, kernel,
            static_cast<const Bf16x8Pack*>(gate.data), static_cast<const Bf16x8Pack*>(up.data),
            static_cast<std::int64_t>(gate.nb[1] / 16), static_cast<std::int64_t>(up.nb[1] / 16), static_cast<int>(w.k),
            static_cast<int>(tokens), planes));
    };
    if (limbs == 2) {
        launch(silu_mul_q8_encode_kernel<2>);
    } else {
        launch(silu_mul_q8_encode_kernel<1>);
    }
}

void linear_q8_encoded(const Tensor& encoded, const Weight& w, Tensor& out, LinearRoutes routes, cudaStream_t stream) {
    constexpr const char* kOp = "linear_q8_encoded";
    const int limbs = require_limbs(kOp, w, routes);
    if (out.dtype != DType::BF16 || !out.is_contiguous() || out.ne[0] != w.n || out.ne[1] <= 0 || out.ne[2] != 1 ||
        out.ne[3] != 1 || out.data == nullptr || reinterpret_cast<std::uintptr_t>(out.data) % 16 != 0) {
        refuse(kOp, "out must be contiguous 16-byte aligned BF16 [N, T]");
    }
    if (encoded.data == nullptr ||
        encoded.bytes() < detail::q8_dual_int8_planes_bytes(w.padded_shape[1], out.ne[1], limbs)) {
        refuse(kOp, "encoded holds fewer bytes than the planes of out's columns");
    }
    detail::q8_dual_int8_linear_encoded(encoded.data, out.ne[1], w, out, limbs, stream);
}

bool linear_add_q8_encoded_supported(const Weight& w, LinearPolicy policy, LinearRoutes routes) noexcept {
    // linear_add's Q8 route: two limbs, the [2048, 4096] mixer output projection (the exact linear_add's own shape).
    return valid_linear_routes(routes) && valid_linear_policy(policy) && limbs_of(w, policy, routes) == 2 && w.n == 2048 &&
           w.k == 4096 && w.padded_shape[1] == w.k && w.qdata != nullptr && w.scales != nullptr && w.qhigh == nullptr &&
           w.scale_dtype == DType::FP16 && w.group_size == 32 && w.group == 32 && w.padded_shape[0] == w.n;
}

void linear_add_q8_encoded(const Tensor& encoded, const Weight& w, Tensor& residual, LinearRoutes routes, cudaStream_t stream) {
    constexpr const char* kOp = "linear_add_q8_encoded";
    if (!linear_add_q8_encoded_supported(w, LinearPolicy::A16Only, routes)) {
        refuse(kOp, "linear_add of the projection takes no two-limb q8-dual-int8 route under these routes");
    }
    if (residual.dtype != DType::BF16 || !residual.is_contiguous() || residual.ne[0] != w.n || residual.ne[1] <= 0 ||
        residual.ne[2] != 1 || residual.ne[3] != 1 || residual.data == nullptr ||
        reinterpret_cast<std::uintptr_t>(residual.data) % 16 != 0) {
        refuse(kOp, "residual must be contiguous 16-byte aligned BF16 [N, T]");
    }
    if (encoded.data == nullptr || encoded.bytes() < detail::q8_dual_int8_planes_bytes(w.padded_shape[1], residual.ne[1], 2)) {
        refuse(kOp, "encoded holds fewer bytes than the planes of residual's columns");
    }
    detail::q8_dual_int8_linear_add_encoded(encoded.data, residual.ne[1], w, residual, 2, stream);
}

} // namespace infernix::ops
