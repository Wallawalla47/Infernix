#include "models/muse_glimmer/execution/residual_rms_fused.h"

#include "core/device.h"
#include "core/pdl.cuh"
#include "ops/kernel/rmsnorm.cuh"

#include <array>
#include <cstddef>
#include <stdexcept>

namespace infernix::models::muse_glimmer::residual_rms {
namespace {

using BF = __nv_bfloat16;
constexpr int threads = 256;
constexpr int h = static_cast<int>(kTargetHiddenSize);
constexpr int features_per_thread = h / threads;
static_assert(h % threads == 0 && sizeof(BF) == 2);

// Preserve the production offset-RMS kernel's thread i, i+256, ... accumulation order,
// shared 256-float tree, runtime-width division, rsqrt, epilogue and BF16 casts. Separate
// scratch trees prevent a fast warp overwriting the first tree before a slow warp reads it.
//
// Cut (--ablate): the normed branch y loses fl32(alpha c) d before the add, c = d . y summed in the same order.
template <bool Cut>
__global__ __launch_bounds__(threads)
void post_residual_next(const BF* __restrict__ branch, const BF* __restrict__ post_gain,
                        BF* __restrict__ residual, const BF* __restrict__ next_gain,
                        BF* __restrict__ next, int d, float post_eps, float next_eps, ops::DirectionCut cut) {
    pdl::enter();
    const auto tid = static_cast<int>(threadIdx.x);
    const auto base = static_cast<std::size_t>(blockIdx.x) * h;
    __shared__ float post_tree[threads], next_tree[threads];
    float post_sq = 0.F;
#pragma unroll
    for (int j = 0; j < features_per_thread; ++j) {
        const float x = __bfloat162float(branch[base + tid + j * threads]);
        post_sq += x * x;
    }
    const float post_inv = ops::rmsnorm_generic_inv(post_sq, post_tree, d, post_eps);
    BF hold[features_per_thread];
    float next_sq = 0.F;
    float removed = 0.F; // fl32(alpha c)
    if constexpr (Cut) {
        __shared__ float cut_tree[threads];
        if (cut.lane_on == nullptr || cut.lane_on[cut.slots[static_cast<int>(blockIdx.x) / cut.width]] != 0) {
            float dot = 0.F;
#pragma unroll
            for (int j = 0; j < features_per_thread; ++j) {
                const int feature = tid + j * threads;
                hold[j] = __float2bfloat16_rn(ops::rmsnorm_epilogue<ops::RmsEpilogue::Offset>(
                    __bfloat162float(branch[base + feature]), post_inv, __bfloat162float(post_gain[feature]), 0.F));
                dot += cut.direction[feature] * __bfloat162float(hold[j]);
            }
            cut_tree[tid] = dot;
            __syncthreads();
            for (int stride = threads / 2; stride > 0; stride >>= 1) {
                if (tid < stride) { cut_tree[tid] += cut_tree[tid + stride]; }
                __syncthreads();
            }
            removed = cut.alpha * cut_tree[0];
        }
    }
#pragma unroll
    for (int j = 0; j < features_per_thread; ++j) {
        const int feature = tid + j * threads;
        const auto i = base + feature;
        const BF post = __float2bfloat16_rn(ops::rmsnorm_epilogue<ops::RmsEpilogue::Offset>(
            __bfloat162float(branch[i]), post_inv, __bfloat162float(post_gain[feature]), 0.F));
        float added = __bfloat162float(post);
        if constexpr (Cut) {
            if (removed != 0.F) { added = fmaf(-removed, cut.direction[feature], added); }
        }
        const BF sum = __float2bfloat16_rn(__bfloat162float(residual[i]) + added);
        residual[i] = sum;
        hold[j] = sum;
        const float x = __bfloat162float(sum);
        next_sq += x * x;
    }
    const float next_inv = ops::rmsnorm_generic_inv(next_sq, next_tree, d, next_eps);
#pragma unroll
    for (int j = 0; j < features_per_thread; ++j) {
        const int feature = tid + j * threads;
        next[base + feature] = __float2bfloat16_rn(ops::rmsnorm_epilogue<ops::RmsEpilogue::Offset>(
            __bfloat162float(hold[j]), next_inv, __bfloat162float(next_gain[feature]), 0.F));
    }
}

bool shape(const Tensor& t, int width, int rows) {
    return t.data && t.dtype == DType::BF16 && t.ne[0] == width && t.ne[1] == rows &&
           t.ne[2] == 1 && t.ne[3] == 1 && t.is_contiguous() &&
           reinterpret_cast<std::uintptr_t>(t.data) % alignof(BF) == 0;
}

bool overlaps(const Tensor& a, const Tensor& b) {
    const auto x = reinterpret_cast<std::uintptr_t>(a.data), y = reinterpret_cast<std::uintptr_t>(b.data);
    return x <= y ? y - x < a.bytes() : x - y < b.bytes();
}

} // namespace

Receipt try_fused(const Tensor& branch, const Tensor& post_gain, Tensor& residual, const Tensor& next_gain,
                  Tensor& next, int capability, cudaStream_t stream, const ops::DirectionCut& cut) {
    const auto rows = branch.ne[1];
    const auto route = select(branch.ne[0], rows, capability);
    if (route != Route::Fused) { return {route}; }
    if (!shape(branch, h, rows) || !shape(post_gain, h, 1) || !shape(residual, h, rows) ||
        !shape(next_gain, h, 1) || !shape(next, h, rows)) {
        throw std::invalid_argument("Muse fused residual RMS requires exact packed BF16 tensor views");
    }
    // The two read-only gains may be shared (e.g. fixtures). Neither write view may
    // alias any source or the other write, including overlapping subviews.
    const std::array<const Tensor*, 3> read_only{&branch, &post_gain, &next_gain};
    if (overlaps(residual, next)) { throw std::invalid_argument("Muse fused residual RMS overlapping outputs"); }
    for (const auto* in : read_only) {
        if (overlaps(residual, *in) || overlaps(next, *in)) {
            throw std::invalid_argument("Muse fused residual RMS aliases input");
        }
    }
    if (cut.active() && (reinterpret_cast<std::uintptr_t>(cut.direction) % alignof(float) != 0 || !(cut.alpha > 0.F) ||
                         !(cut.alpha <= 4.F) || cut.width < 1 || (cut.lane_on != nullptr && cut.slots == nullptr))) {
        throw std::invalid_argument("Muse fused residual RMS: an invalid cut");
    }
    const auto kernel = cut.active() ? post_residual_next<true> : post_residual_next<false>;
    CUDA_CHECK(pdl::launch_consumer({dim3(rows), dim3(threads), 0, stream}, kernel,
        static_cast<const BF*>(branch.data), static_cast<const BF*>(post_gain.data),
        static_cast<BF*>(residual.data), static_cast<const BF*>(next_gain.data),
        static_cast<BF*>(next.data), static_cast<int>(branch.ne[0]), kPostEps, kNextEps, cut));
    return {Route::Fused, static_cast<std::uint32_t>(rows), 1};
}

} // namespace infernix::models::muse_glimmer::residual_rms
