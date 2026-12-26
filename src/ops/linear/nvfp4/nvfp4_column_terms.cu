// The kernels that encode a call's columns as nvfp4_column_terms.h's planes, for the projections whose input no kernel before
// them encoded.
#include "ops/linear/nvfp4/nvfp4_column_encode.cuh"

#include "core/device.h"
#include "core/pdl.cuh"

#include <cuda_bf16.h>

#include <stdexcept>

namespace infernix::ops::detail {
namespace {

// One CTA a column; those past `tokens` zero a tiled layout's padding. The widest column's 72 words a thread need the registers of
// one CTA an SM.
template <int K, int Terms, Nvfp4ScaleLayout Layout, bool Reciprocal>
__global__ __launch_bounds__(256, K > 32768 ? 1 : 2) void nvfp4_column_terms_kernel(const __nv_bfloat16* __restrict__ input, Nvfp4ColumnTerms to,
                                                                    float fixed, int tokens) {
    pdl::enter();
    const int token = static_cast<int>(blockIdx.x);
    if constexpr (Layout != Nvfp4ScaleLayout::RowMajor) {
        if (token >= tokens) {
            for (int group = static_cast<int>(threadIdx.x); group < K / 16; group += 256) {
#pragma unroll
                for (int term = 0; term < Terms; ++term) {
                    store_nvfp4_column_group<K, Layout>(to, term, token, group, make_uint2(0U, 0U), 0);
                }
            }
            return;
        }
    }
    const auto* row = input + static_cast<std::int64_t>(token) * K;
    encode_nvfp4_column<K, Terms, Layout, Reciprocal>(to, token, fixed, [&](int group, std::uint32_t(&words)[8]) {
        const uint4 low = load_vec<uint4>(row + group * 16), high = load_vec<uint4>(row + group * 16 + 8);
        words[0] = low.x, words[1] = low.y, words[2] = low.z, words[3] = low.w;
        words[4] = high.x, words[5] = high.y, words[6] = high.z, words[7] = high.w;
    });
}

template <int K, int Terms = kNvfp4ColumnTerms, bool Reciprocal = false>
void launch(const Tensor& x, const Nvfp4ColumnTerms& to, Nvfp4ScaleLayout layout, float fixed, cudaStream_t stream) {
    const bool tiled     = layout == kNvfp4ColumnTermsTiled;
    auto kernel          = nvfp4_column_terms_kernel<K, Terms, kNvfp4ColumnTermsTiled, Reciprocal>;
    if constexpr (K != 33280) { // the tensor-map tile serves the drafter's features at every width
        if (!tiled) { kernel = nvfp4_column_terms_kernel<K, Terms, Nvfp4ScaleLayout::RowMajor, Reciprocal>; }
    } else if (!tiled) {
        throw std::invalid_argument("nvfp4 column terms: no row-major planes at this K");
    }
    const auto columns   = static_cast<unsigned>(tiled ? nvfp4_a4_padded_tokens(x.ne[1], layout) : x.ne[1]);
    CUDA_CHECK(pdl::launch_consumer({dim3(columns), dim3(256), 0, stream}, kernel, static_cast<const __nv_bfloat16*>(x.data), to, fixed, x.ne[1]));
}

} // namespace

void encode_nvfp4_column_terms(const Tensor& x, const Nvfp4ColumnTerms& to, Nvfp4ScaleLayout layout, float fixed, cudaStream_t stream, bool reciprocal) {
    if (x.dtype != DType::BF16 || !x.is_contiguous() || x.data == nullptr || x.ne[1] <= 0 || to.codes == nullptr || !(fixed >= 0.F) ||
        (layout != Nvfp4ScaleLayout::RowMajor && layout != kNvfp4ColumnTermsTiled)) {
        throw std::invalid_argument("nvfp4 column terms: invalid columns or planes");
    }
    if (reciprocal) {
        if (x.ne[0] != 19968 || (to.terms != kNvfp4ColumnTerms && to.terms != kNvfp4FineTerms)) {
            throw std::invalid_argument("nvfp4 column terms: no reciprocal encoder for this K and count");
        }
        return to.terms == kNvfp4FineTerms ? launch<19968, kNvfp4FineTerms, true>(x, to, layout, fixed, stream)
                                           : launch<19968, kNvfp4ColumnTerms, true>(x, to, layout, fixed, stream);
    }
    if (to.terms == kNvfp4FineTerms && (x.ne[0] == 5120 || x.ne[0] == 1536) && layout == Nvfp4ScaleLayout::RowMajor) {
        constexpr auto kRows = Nvfp4ScaleLayout::RowMajor;
        CUDA_CHECK(pdl::launch_consumer({dim3(static_cast<unsigned>(x.ne[1])), dim3(256), 0, stream},
                                        x.ne[0] == 5120 ? nvfp4_column_terms_kernel<5120, kNvfp4FineTerms, kRows, false> : nvfp4_column_terms_kernel<1536, kNvfp4FineTerms, kRows, false>,
                                        static_cast<const __nv_bfloat16*>(x.data), to, fixed, x.ne[1]));
        return;
    }
    if (to.terms == kNvfp4FineTerms && x.ne[0] == 4096) { return launch<4096, kNvfp4FineTerms>(x, to, layout, fixed, stream); }
    if (to.terms == kNvfp4FineTerms && x.ne[0] == 6656) { return launch<6656, kNvfp4FineTerms>(x, to, layout, fixed, stream); }
    if (to.terms == kNvfp4FineTerms && x.ne[0] == 19968) { return launch<19968, kNvfp4FineTerms>(x, to, layout, fixed, stream); }
    if (to.terms != kNvfp4ColumnTerms) { throw std::invalid_argument("nvfp4 column terms: no encoder of that many terms for this K and layout"); }
    switch (x.ne[0]) {
    case 2304: return launch<2304>(x, to, layout, fixed, stream);
    case 4096: return launch<4096>(x, to, layout, fixed, stream);
    case 5120: return launch<5120>(x, to, layout, fixed, stream);
    case 6656: return launch<6656>(x, to, layout, fixed, stream);
    case 6912: return launch<6912>(x, to, layout, fixed, stream);
    case 19968: return launch<19968>(x, to, layout, fixed, stream);
    case 33280: return launch<33280>(x, to, layout, fixed, stream);
    default: throw std::invalid_argument("nvfp4 column terms: no encoder for this K");
    }
}

} // namespace infernix::ops::detail
