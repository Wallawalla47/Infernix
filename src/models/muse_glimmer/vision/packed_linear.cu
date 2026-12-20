#include "models/muse_glimmer/vision/packed_linear.h"

#include "models/muse_glimmer/vision/mx_tensorcore_geometry.h"
#include "ops/common/canonical_math.h"
#if defined(INFERNIX_MUSE_VISION_MX_SM120A)
#include "ops/common/mma.cuh"
#include "ops/linear/mxfp8/mxfp8_format.h"
#endif

#include <cmath>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>

namespace infernix::models::muse_glimmer::vision {
namespace {

namespace canon = ops::canon;
constexpr unsigned kLanes = 32, kWarps = 4, kThreads = kWarps * kLanes;
constexpr unsigned kLimitBlocks = 0x7fffffffU;

void check_cuda(cudaError_t status, const char* what) {
    if (status != cudaSuccess) { throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(status)); }
}

bool shape_mx(const Weight& w) {
    return (w.n == 4608 && w.k == 1536) || (w.n == 1536 && (w.k == 1536 || w.k == 8960));
}

bool shape_nv(const Weight& w) { return w.n == 8960 && w.k == 1536; }

void validate(const Weight& w, MxActivation mode, std::uint32_t tokens) {
    if (!tokens || (mode != MxActivation::A16Reference && mode != MxActivation::DynamicE4M3) ||
            !w.qdata || !w.scales || w.ndim != 2 || w.padded_shape[1] != w.k || w.padded_shape[0] != w.n) {
        throw std::invalid_argument("invalid Muse diagnostic CUDA projection arguments");
    }
    if (w.qtype == QType::FP8_E4M3FN_G32_E8M0) {
        if (!shape_mx(w) || w.layout != QuantLayout::G32ScaleRows16 || w.group_size != 32 ||
                w.scale_dtype != DType::U8) {
            throw std::invalid_argument("Muse CUDA MXFP8 shape or E8M0 scale layout differs from the release");
        }
    } else if (w.qtype == QType::NVFP4 || w.qtype == QType::NVFP4_MUL) {
        if (!shape_nv(w) || w.layout != QuantLayout::BlockScaleK16M128x4 || w.group_size != 16 ||
                w.scale_dtype != DType::FP8_E4M3FN || !std::isfinite(w.weight_multiplier) ||
                w.weight_multiplier <= 0 || w.weight_scale_divisor != 0 || w.input_scale_divisor != 0 ||
                mode != MxActivation::A16Reference) {
            throw std::invalid_argument("Muse vision FC1 requires raw W4A16 NVFP4 multiplier");
        }
    } else {
        throw std::invalid_argument("unsupported Muse packed CUDA projection format");
    }
}

unsigned blocks(std::uint64_t jobs) {
    const auto count = (jobs + kWarps - 1) / kWarps;
    if (count > kLimitBlocks) { throw std::invalid_argument("Muse CUDA projection grid overflow"); }
    return static_cast<unsigned>(count);
}

__device__ __forceinline__ float unscale(unsigned word) {
    return word == 255 ? canon::f32_from_bits(0x7fc00000) :
           word == 0 ? 0x1p-127F : canon::f32_from_bits(word << 23);
}

__device__ __forceinline__ float decode_e4(unsigned code) {
    if ((code & 127U) == 127U) { return canon::f32_from_bits(0x7fc00000); }
    const auto v = canon::e4m3_value(code & 127U);
    return code & 128U ? -v : v;
}

__global__ void quantize(const std::uint16_t* x, std::uint8_t* words, std::uint8_t* exponents,
                         std::uint64_t groups) {
    const auto group = std::uint64_t(blockIdx.x) * kWarps + threadIdx.x / kLanes;
    const auto lane = threadIdx.x % kLanes;
    if (group >= groups) { return; }
    const auto i = group * kLanes + lane;
    const float v = canon::bf16_to_f32(x[i]);
    auto max = fabsf(v);
    const bool any_nan = __any_sync(0xffffffffU, v != v);
    for (int j = 16; j != 0; j /= 2) {
        max = fmaxf(max, __shfl_xor_sync(0xffffffffU, max, j));
    }
    const auto exponent = canon::mxfp8_exponent(max, any_nan);
    words[i] = canon::mxfp8_code(v, exponent);
    if (lane == 0) { exponents[group] = static_cast<std::uint8_t>(exponent); }
}

template<bool Nvfp4, bool QuantA>
__global__ void projection(const std::uint16_t* x, const std::uint16_t* bias, std::uint16_t* y,
                           const std::uint8_t* w, const std::uint8_t* scales,
                           const std::uint8_t* a, const std::uint8_t* a_scale,
                           unsigned n, unsigned k, unsigned tokens, float multiplier) {
    const auto item = std::uint64_t(blockIdx.x) * kWarps + threadIdx.x / kLanes;
    const auto lane = threadIdx.x % kLanes;
    if (item >= std::uint64_t(n) * tokens) { return; }
    const auto out_row = static_cast<unsigned>(item % n);
    const auto token = item / n;
    float sum = 0.0F;
    for (auto i = lane; i < k; i += kLanes) {
        float decoded;
        if constexpr (Nvfp4) {
            const auto weights = w[std::uint64_t(out_row) * (k / 2) + i / 2];
            const unsigned code = (weights >> ((i % 2) * 4)) & 15U;
            const auto inner = out_row % 128;
            const auto group = i / 16;
            const auto offset = std::uint64_t(out_row / 128 * (k / 64) + group / 4) * 512 +
                                inner % 32 * 16 + inner / 32 * 4 + group % 4;
            decoded = __fmul_rn(__fmul_rn(0.5F * float(canon::e2m1_x2(code)), decode_e4(scales[offset])), multiplier);
        } else {
            const auto offset = (std::uint64_t(out_row / 16) * (k / 32) + i / 32) * 16 + out_row % 16;
            decoded = __fmul_rn(decode_e4(w[std::uint64_t(out_row) * k + i]), unscale(scales[offset]));
        }
        const auto x_offset = token * k + i;
        float input;
        if constexpr (QuantA) {
            input = __fmul_rn(decode_e4(a[x_offset]), unscale(a_scale[x_offset / 32]));
        } else {
            input = canon::bf16_to_f32(x[x_offset]);
        }
        sum = __fadd_rn(sum, __fmul_rn(input, decoded));
    }
    for (int i = 16; i != 0; i /= 2) {
        sum = __fadd_rn(sum, __shfl_down_sync(0xffffffffU, sum, i));
    }
    if (lane == 0) {
        const auto v = bias ? __fadd_rn(sum, canon::bf16_to_f32(bias[out_row])) : sum;
        y[item] = canon::f32_to_bf16_rn(v);
    }
}

#if defined(INFERNIX_MUSE_VISION_MX_SM120A)
// A CTA computes 64 output channels by 8, 16 or 32 input tokens. Each warp reuses
// its raw weight registers and scale across up to four independent token fragments.
// Row-major checkpoint codes and the 16-row transposed scale plane are consumed
// directly. There is no recode, repack, split-K reduction or intermediate BF16 cast.
template<unsigned N, unsigned K, unsigned Tiles>
__global__ void __launch_bounds__(kThreads)
mxfp8_tc_projection(const std::uint8_t* __restrict__ w, const std::uint8_t* __restrict__ ws,
                    const std::uint8_t* __restrict__ x, const std::uint8_t* __restrict__ xs,
                    const std::uint16_t* __restrict__ bias, std::uint16_t* __restrict__ y,
                    unsigned tokens) {
    static_assert(N % detail::kMxCtaOut == 0 && K % 32 == 0 && (Tiles == 1 || Tiles == 2 || Tiles == 4));
    constexpr unsigned groups = K / 32;
    const auto t0 = blockIdx.y * (detail::kMxWarpTokens * Tiles);
    const auto row = blockIdx.x * detail::kMxCtaOut + (threadIdx.x / 32U) * detail::kMxWarpOut;
    const detail::MxWarpLane lane(threadIdx.x % 32U);
    const auto* w0 = reinterpret_cast<const std::uint32_t*>(w + std::uint64_t(row + lane.g) * K);
    const auto* w1 = w0 + 8U * (K / sizeof(std::uint32_t));
    const auto* w_scale = ws + detail::mxfp8_weight_scale_offset(row + lane.weight_scale_row(), 0, groups);

    const std::uint32_t* xc[Tiles];
    const std::uint8_t* xsc[Tiles];
    float sum[Tiles][4]{};
#pragma unroll
    for (unsigned t = 0; t < Tiles; ++t) {
        // Duplicate the final valid code row only for warp operand loads on a partial
        // tile. The epilogue never writes an out-of-range token.
        const auto token = min(tokens - 1, t0 + t * detail::kMxWarpTokens + lane.g);
        xc[t] = reinterpret_cast<const std::uint32_t*>(x + std::uint64_t(token) * K);
        xsc[t] = xs + std::uint64_t(token) * groups;
    }
#pragma unroll 1
    for (unsigned g = 0; g < groups; ++g) {
        const auto k4 = 8U * g + lane.k() / 4U;
        const auto a0 = w0[k4], a1 = w1[k4], a2 = w0[k4 + 4], a3 = w1[k4 + 4];
        const unsigned sa = w_scale[16U * g];
#pragma unroll
        for (unsigned t = 0; t < Tiles; ++t) {
            const auto b0 = xc[t][k4], b1 = xc[t][k4 + 4];
            ops::mma_fp8_e4m3_scaled(sum[t][0], sum[t][1], sum[t][2], sum[t][3],
                                    a0, a1, a2, a3, b0, b1, sa, xsc[t][g]);
        }
    }
    const auto shift0 = bias ? canon::bf16_to_f32(bias[row + lane.g]) : 0.0F;
    const auto shift1 = bias ? canon::bf16_to_f32(bias[row + lane.g + 8]) : 0.0F;
#pragma unroll
    for (unsigned t = 0; t < Tiles; ++t) {
#pragma unroll
        for (unsigned i = 0; i < 4; ++i) {
            const auto token = t0 + t * detail::kMxWarpTokens + lane.out_token(i);
            if (token < tokens) {
                const auto rr = row + lane.out_row(i);
                const auto accum = bias ? __fadd_rn(sum[t][i], i < 2 ? shift0 : shift1) : sum[t][i];
                y[std::uint64_t(token) * N + rr] = canon::f32_to_bf16_rn(accum);
            }
        }
    }
}

template<unsigned N, unsigned K>
void launch_mxtc(const std::uint8_t* w, const std::uint8_t* ws, const std::uint8_t* x, const std::uint8_t* xs,
                 const std::uint16_t* bias, std::uint16_t* y, unsigned t, cudaStream_t stream) {
    const auto tiles = detail::muse_mx_token_tiles(t);
    const unsigned token_tile = detail::kMxWarpTokens * tiles;
    const dim3 grid(N / detail::kMxCtaOut, (t + token_tile - 1) / token_tile);
    switch (tiles) {
    case 1: mxfp8_tc_projection<N, K, 1><<<grid, kThreads, 0, stream>>>(w, ws, x, xs, bias, y, t); break;
    case 2: mxfp8_tc_projection<N, K, 2><<<grid, kThreads, 0, stream>>>(w, ws, x, xs, bias, y, t); break;
    default: mxfp8_tc_projection<N, K, 4><<<grid, kThreads, 0, stream>>>(w, ws, x, xs, bias, y, t); break;
    }
}

bool aligned(const void* p, std::uintptr_t n) {
    return p && reinterpret_cast<std::uintptr_t>(p) % n == 0;
}

bool overlap(const void* a, std::uint64_t a_bytes, const void* b, std::uint64_t b_bytes) {
    if (!a_bytes || !b_bytes) { return false; }
    const auto x = reinterpret_cast<std::uintptr_t>(a), y = reinterpret_cast<std::uintptr_t>(b);
    return x <= y ? y - x < a_bytes : x - y < b_bytes;
}
#endif

} // namespace

std::size_t packed_linear_cuda_workspace(const Weight& w, std::uint32_t tokens, MxActivation mode) {
    validate(w, mode, tokens);
    if (mode == MxActivation::A16Reference) { return 0; }
    const auto bytes = std::uint64_t(tokens) * w.k;
    const auto required = bytes + bytes / 32;
    if (required > std::numeric_limits<std::size_t>::max()) {
        throw std::invalid_argument("Muse MXFP8 activation workspace overflow");
    }
    return static_cast<std::size_t>(required);
}

void packed_linear_cuda(const Weight& w, const std::uint16_t* input, const std::uint16_t* bias,
                        std::uint16_t* output, std::uint32_t tokens, MxActivation mode,
                        std::span<std::byte> workspace, cudaStream_t stream) {
    const auto needed = packed_linear_cuda_workspace(w, tokens, mode);
    if (!input || !output || input == output || workspace.size() < needed) {
        throw std::invalid_argument("invalid Muse packed CUDA input, output, or activation workspace");
    }
    const unsigned n = w.n, k = w.k;
    const auto grid = blocks(std::uint64_t(n) * tokens);
    const auto* codes = static_cast<const std::uint8_t*>(w.qdata);
    const auto* scales = static_cast<const std::uint8_t*>(w.scales);
    if (mode == MxActivation::DynamicE4M3) {
        const auto count = std::uint64_t(k) * tokens;
        auto* a = reinterpret_cast<std::uint8_t*>(workspace.data());
        auto* scale = a + count;
        quantize<<<blocks(count / 32), kThreads, 0, stream>>>(input, a, scale, count / 32);
        check_cuda(cudaGetLastError(), "Muse MXFP8 dynamic activation quantize launch");
        projection<false, true><<<grid, kThreads, 0, stream>>>(input, bias, output, codes, scales,
            a, scale, n, k, tokens, 0.0F);
    } else if (w.qtype == QType::FP8_E4M3FN_G32_E8M0) {
        projection<false, false><<<grid, kThreads, 0, stream>>>(input, bias, output, codes, scales,
            nullptr, nullptr, n, k, tokens, 0.0F);
    } else {
        projection<true, false><<<grid, kThreads, 0, stream>>>(input, bias, output, codes, scales,
            nullptr, nullptr, n, k, tokens, w.weight_multiplier);
    }
    check_cuda(cudaGetLastError(), "Muse packed vision projection launch");
}

#if defined(INFERNIX_MUSE_VISION_MX_SM120A)
bool try_packed_vision_mxfp8_sm120a(const Weight& w, const std::uint16_t* input, const std::uint16_t* bias,
    std::uint16_t* output, std::uint32_t tokens, MxActivation mode, std::span<std::byte> workspace, cudaStream_t stream) {
    if (mode != MxActivation::DynamicE4M3 || w.qtype != QType::FP8_E4M3FN_G32_E8M0 ||
            !detail::muse_mx_tensorcore_shape(w.n, w.k) || tokens == 0 || tokens > detail::kMxMaxTokens) {
        return false;
    }
    // This private path can be used headlessly to reject malformed weight/space
    // contracts before any device API call. Existing fallback is the caller's choice.
    const auto geo = ops::detail::validate_mxfp8_weight(w, "Muse private MXFP8 Tensor Core");
    const auto needed = packed_linear_cuda_workspace(w, tokens, mode);
    const auto count = std::uint64_t(w.k) * tokens;
    const auto input_bytes = count * sizeof(std::uint16_t);
    const auto output_bytes = std::uint64_t(w.n) * tokens * sizeof(std::uint16_t);
    const auto* weights = w.payload;
    const auto weight_bytes = geo.scale_plane_offset + geo.scale_plane_bytes;
    const auto bias_bytes = bias ? std::uint64_t(w.n) * sizeof(std::uint16_t) : 0;
    if (!aligned(input, alignof(std::uint16_t)) || !aligned(output, alignof(std::uint16_t)) ||
            (bias && !aligned(bias, alignof(std::uint16_t))) || !aligned(workspace.data(), 16) ||
            workspace.size() < needed || overlap(input, input_bytes, output, output_bytes) ||
            overlap(input, input_bytes, workspace.data(), needed) ||
            overlap(output, output_bytes, workspace.data(), needed) ||
            overlap(output, output_bytes, weights, weight_bytes) ||
            overlap(output, output_bytes, bias, bias_bytes) ||
            overlap(workspace.data(), needed, weights, weight_bytes) ||
            overlap(workspace.data(), needed, bias, bias_bytes)) {
        throw std::invalid_argument("invalid or overlapping Muse private MXFP8 Tensor Core input/output/workspace");
    }

    int device = 0, major = 0, minor = 0;
    check_cuda(cudaGetDevice(&device), "Muse MXFP8 Tensor Core device");
    check_cuda(cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, device), "Muse MXFP8 Tensor Core major");
    check_cuda(cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, device), "Muse MXFP8 Tensor Core minor");
    if (major != 12 || minor != 0) { return false; }

    auto* x = reinterpret_cast<std::uint8_t*>(workspace.data());
    auto* xs = x + count;
    const auto* wc = static_cast<const std::uint8_t*>(w.qdata);
    const auto* ws = static_cast<const std::uint8_t*>(w.scales);
    quantize<<<blocks(count / 32), kThreads, 0, stream>>>(input, x, xs, count / 32);
    check_cuda(cudaGetLastError(), "Muse MXFP8 Tensor Core activation quantize launch");
    if (w.k == 8960) {
        launch_mxtc<1536, 8960>(wc, ws, x, xs, bias, output, tokens, stream);
    } else if (w.n == 4608) {
        launch_mxtc<4608, 1536>(wc, ws, x, xs, bias, output, tokens, stream);
    } else {
        launch_mxtc<1536, 1536>(wc, ws, x, xs, bias, output, tokens, stream);
    }
    check_cuda(cudaGetLastError(), "Muse private MXFP8 Tensor Core projection launch");
    return true;
}
#else
bool try_packed_vision_mxfp8_sm120a(const Weight&, const std::uint16_t*, const std::uint16_t*,
    std::uint16_t*, std::uint32_t, MxActivation, std::span<std::byte>, cudaStream_t) { return false; }
#endif

} // namespace infernix::models::muse_glimmer::vision
