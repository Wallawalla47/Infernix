#include "models/muse_glimmer/execution/residual_rms_fused.h"

#include "core/device.h"
#include "core/pdl.cuh"
#include "ops/kernel/rmsnorm.cuh"
#include "ops/linear/nvfp4/nvfp4_column_encode.cuh"
#include "ops/linear/nvfp4/nvfp4_f16.cuh"
#include "ops/linear/nvfp4/nvfp4_terms_tile.cuh"
#include "ops/linear/q8_g128/q8_g128_encode.cuh"

#include <array>
#include <cstddef>
#include <stdexcept>

namespace infernix::models::muse_glimmer::residual_rms {
namespace {

using BF = __nv_bfloat16;
using Form = NextPlanes::Form;
constexpr int threads = 256;
constexpr int h = static_cast<int>(kTargetHiddenSize);
constexpr int features_per_thread = h / threads;
static_assert(h % threads == 0 && sizeof(BF) == 2);

// Preserve the production offset-RMS kernel's thread i, i+256, ... accumulation order,
// 256-float tree, runtime-width division, rsqrt, epilogue and BF16 casts. Separate
// scratch trees prevent a fast warp overwriting the first tree before a slow warp reads it.
//
// Every operand is in registers before the first sum, so a row waits for memory once: the gains (weights, which no
// kernel writes) are read before the dependency wait, the branch and the residual together behind it.
//
// Cut (--ablate): the normed branch y loses fl32(alpha c) d before the add, c = d . y summed in the same order.
template <bool Cut, Form Planes>
__global__ __launch_bounds__(threads)
void post_residual_next(const BF* __restrict__ branch, const BF* __restrict__ post_gain,
                        BF* __restrict__ residual, const BF* __restrict__ next_gain,
                        BF* __restrict__ next, int d, float post_eps, float next_eps, ops::DirectionCut cut, NextPlanes planes) {
    const auto tid = static_cast<int>(threadIdx.x);
    const auto base = static_cast<std::size_t>(blockIdx.x) * h;
    __shared__ float post_tree[threads], next_tree[threads];
    BF post_weight[features_per_thread], next_weight[features_per_thread];
#pragma unroll
    for (int j = 0; j < features_per_thread; ++j) {
        post_weight[j] = post_gain[tid + j * threads];
        next_weight[j] = next_gain[tid + j * threads];
    }
    if constexpr (Planes == Form::Records) {
        // The tile that reads them has 156 blocks, each to have an SM to itself (nvfp4_reply_tile.cuh). While these leave it as many they all start at once, ahead of
        // their input; else they start when these leave: some would find their SM still taken.
        if (gridDim.x + 156U <= pdl::sm_count()) { pdl::trigger_dependents(); }
        pdl::wait_for_dependencies();
    } else {
        pdl::enter();
    }
    BF hold[features_per_thread], before[features_per_thread]; // the branch, its norm and the new residual in turn; the old one
#pragma unroll
    for (int j = 0; j < features_per_thread; ++j) {
        hold[j]   = branch[base + tid + j * threads];
        before[j] = residual[base + tid + j * threads];
    }
    float post_sq = 0.F;
#pragma unroll
    for (int j = 0; j < features_per_thread; ++j) {
        const float x = __bfloat162float(hold[j]);
        post_sq += x * x;
    }
    const float post_inv = ops::rmsnorm_generic_inv(post_sq, post_tree, d, post_eps);
#pragma unroll
    for (int j = 0; j < features_per_thread; ++j) {
        hold[j] = __float2bfloat16_rn(ops::rmsnorm_epilogue<ops::RmsEpilogue::Offset>(
            __bfloat162float(hold[j]), post_inv, __bfloat162float(post_weight[j]), 0.F));
    }
    float removed = 0.F; // fl32(alpha c)
    if constexpr (Cut) {
        __shared__ float cut_tree[threads];
        if (cut.lane_on == nullptr || cut.lane_on[cut.slots[static_cast<int>(blockIdx.x) / cut.width]] != 0) {
            float dot = 0.F;
#pragma unroll
            for (int j = 0; j < features_per_thread; ++j) {
                dot += cut.direction[tid + j * threads] * __bfloat162float(hold[j]);
            }
            removed = cut.alpha * ops::rmsnorm_tree_sum(dot, cut_tree);
        }
    }
    float next_sq = 0.F;
#pragma unroll
    for (int j = 0; j < features_per_thread; ++j) {
        const int feature = tid + j * threads;
        float added = __bfloat162float(hold[j]);
        if constexpr (Cut) {
            if (removed != 0.F) { added = fmaf(-removed, cut.direction[feature], added); }
        }
        const BF sum = __float2bfloat16_rn(__bfloat162float(before[j]) + added);
        residual[base + feature] = sum;
        hold[j] = sum;
        const float x = __bfloat162float(sum);
        next_sq += x * x;
    }
    const float next_inv = ops::rmsnorm_generic_inv(next_sq, next_tree, d, next_eps);
#pragma unroll
    for (int j = 0; j < features_per_thread; ++j) {
        const int feature = tid + j * threads;
        hold[j] = __float2bfloat16_rn(ops::rmsnorm_epilogue<ops::RmsEpilogue::Offset>(
            __bfloat162float(hold[j]), next_inv, __bfloat162float(next_weight[j]), 0.F));
        next[base + feature] = hold[j];
        if constexpr (Planes == Form::F16) {
            planes.f16.x[ops::detail::nvfp4_f16_place(feature, static_cast<int>(blockIdx.x), planes.f16.stride)] = ops::detail::nvfp4_f16_value(__bfloat162float(hold[j]), planes.f16.unit);
        }
    }
    if constexpr (Planes != Form::None && Planes != Form::F16) {
        __shared__ __align__(16) BF row[h]; // a group's values are 16 threads'
#pragma unroll
        for (int j = 0; j < features_per_thread; ++j) { row[tid + j * threads] = hold[j]; }
        __syncthreads();
        if constexpr (Planes == Form::Codes) {
            const auto token = static_cast<std::int64_t>(blockIdx.x);
            for (int group = tid; group < h / 16; group += threads) {
                const auto code = ops::detail::quantize_nvfp4_k16<true>(row + group * 16, planes.divisor);
                ops::store_vec(planes.codes.codes + token * (h / 2) + group * 8, make_uint2(code.codes_lo, code.codes_hi));
                planes.codes.scales[token * (h / 16) + group] = code.scale;
            }
        } else if constexpr (Planes == Form::Fixed16 || Planes == Form::Fixed8) {
            constexpr int kGroup = ops::detail::kQ8G128Group;
            static_assert(kGroup == 4 * 32 && h % kGroup == 0);
            for (int group = tid >> 5; group < h / kGroup; group += threads / 32) {
                ops::detail::q8_g128_encode_group<Planes == Form::Fixed16 ? 2 : 1>(ops::load_vec<uint2>(row + group * kGroup + (tid & 31) * 4),
                                                                                   static_cast<int>(blockIdx.x), group, h, planes.fixed);
            }
        } else if constexpr (Planes == Form::Records) {
            ops::detail::encode_nvfp4_term_record<h>(planes.records, static_cast<int>(blockIdx.x), 0.F, row);
        } else {
            constexpr bool fine   = Planes == Form::FineTerms || Planes == Form::TiledFineTerms;
            constexpr auto layout = Planes == Form::Terms || Planes == Form::FineTerms ? ops::detail::Nvfp4ScaleLayout::RowMajor : ops::detail::kNvfp4ColumnTermsTiled;
            ops::detail::encode_nvfp4_column<h, fine ? ops::detail::kNvfp4FineTerms : ops::detail::kNvfp4ColumnTerms, layout>(
                planes.terms, static_cast<int>(blockIdx.x), 0.F, [&](int group, std::uint32_t(&words)[8]) {
                    const uint4 low = ops::load_vec<uint4>(row + group * 16), high = ops::load_vec<uint4>(row + group * 16 + 8);
                    words[0] = low.x, words[1] = low.y, words[2] = low.z, words[3] = low.w;
                    words[4] = high.x, words[5] = high.y, words[6] = high.z, words[7] = high.w;
                });
        }
    }
}

template <bool Cut>
auto kernel_for(Form form) {
    return form == Form::None    ? post_residual_next<Cut, Form::None>
           : form == Form::Terms ? post_residual_next<Cut, Form::Terms>
           : form == Form::Codes ? post_residual_next<Cut, Form::Codes>
           : form == Form::Fixed16 ? post_residual_next<Cut, Form::Fixed16>
           : form == Form::Fixed8  ? post_residual_next<Cut, Form::Fixed8>
           : form == Form::FineTerms ? post_residual_next<Cut, Form::FineTerms>
           : form == Form::TiledFineTerms ? post_residual_next<Cut, Form::TiledFineTerms>
           : form == Form::F16     ? post_residual_next<Cut, Form::F16>
           : form == Form::Records ? post_residual_next<Cut, Form::Records>
                                 : post_residual_next<Cut, Form::TiledTerms>;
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
                  Tensor& next, int capability, cudaStream_t stream, const ops::DirectionCut& cut, const NextPlanes& planes) {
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
    const bool fixed = planes.form == Form::Fixed16 || planes.form == Form::Fixed8;
    const bool fine  = planes.form == Form::FineTerms || planes.form == Form::TiledFineTerms;
    if (fixed ? !planes.fixed.high || !planes.fixed.scales || planes.fixed.stride < rows || (planes.form == Form::Fixed16) != (planes.fixed.low != nullptr)
        : planes.form == Form::F16 ? !planes.f16.x || planes.f16.stride < rows || planes.f16.stride % 16 != 0 || !(planes.f16.unit > 0.F)
        : planes.form == Form::Records ? !planes.records.x || !planes.records.inverse || planes.records.stride < rows || planes.records.stride % 16 != 0
        : planes.form == Form::Codes ? !planes.codes.codes || !planes.codes.scales || planes.codes.terms != 1 || !(planes.divisor > 0.F)
                                   : planes.form != Form::None && (!planes.terms.codes || !planes.terms.scales || !planes.terms.inverse ||
                                                                   planes.terms.terms != (fine ? ops::detail::kNvfp4FineTerms : ops::detail::kNvfp4ColumnTerms))) {
        throw std::invalid_argument("Muse fused residual RMS: no planes for the encoded output");
    }
    const auto kernel = cut.active() ? kernel_for<true>(planes.form) : kernel_for<false>(planes.form);
    CUDA_CHECK(pdl::launch_consumer({dim3(rows), dim3(threads), 0, stream}, kernel,
        static_cast<const BF*>(branch.data), static_cast<const BF*>(post_gain.data),
        static_cast<BF*>(residual.data), static_cast<const BF*>(next_gain.data),
        static_cast<BF*>(next.data), static_cast<int>(branch.ne[0]), kPostEps, kNextEps, cut, planes));
    return {Route::Fused, static_cast<std::uint32_t>(rows), 1};
}

} // namespace infernix::models::muse_glimmer::residual_rms
