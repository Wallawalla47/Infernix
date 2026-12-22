// linear_swiglu_terms (include/infernix/ops/linear_swiglu.h): the gate and up projection of a DFlash2 drafter's NVFP4 MLP with its
// activations as two 4-bit terms (ops/linear/nvfp4/nvfp4_column_terms.h), the SwiGLU in the projection's tile.
#include "infernix/ops/linear_swiglu.h"

#include "core/device.h"
#include "ops/linear/nvfp4/nvfp4_a4_tma.cuh"
#include "ops/linear/nvfp4/nvfp4_column_terms.cuh"
#include "ops/linear_swiglu/token_major_mma_epilogue.cuh"

#include <cuda_bf16.h>

#include <cstdint>
#include <stdexcept>

namespace infernix::ops {
namespace {

using namespace detail;

// The columns' scales undone before the SwiGLU.
struct SwiGluTermsEpilogue : SwiGluTokenMajorMmaEpilogue {
    const float* inverse;

    template <class S, bool Full, class Output>
    __device__ __forceinline__ void finish_tile(Output output, unsigned char* scratch, float (&acc)[S::kMmaTokens][S::kMmaRows][4], int row_begin,
                                                int token_begin, int rows, int token_end) const {
        const int tid = static_cast<int>(threadIdx.x) - kProducers<S>, lane = tid & 31;
        const auto of = [&](int token) { return Full || token < token_end ? inverse[token] : 0.F; };
#pragma unroll
        for (int mt = 0; mt < S::kMmaTokens; ++mt) {
            const int token = token_begin + (tid >> 5) / S::kWarpsRows * S::kWarpTokens + mt * 16 + (lane >> 2);
            const float low = of(token), high = of(token + 8);
#pragma unroll
            for (int mr = 0; mr < S::kMmaRows; ++mr) {
                acc[mt][mr][0] = __fmul_rn(acc[mt][mr][0], low), acc[mt][mr][1] = __fmul_rn(acc[mt][mr][1], low);
                acc[mt][mr][2] = __fmul_rn(acc[mt][mr][2], high), acc[mt][mr][3] = __fmul_rn(acc[mt][mr][3], high);
            }
        }
        SwiGluTokenMajorMmaEpilogue::finish_tile<S, Full>(output, scratch, acc, row_begin, token_begin, rows, token_end);
    }
};

template <int K, int BlockTokens, int BlockRows, int WarpsTokens, int WarpsRows, int Stages, int PerSm>
void tile(const Nvfp4A4Operands& p, const LinearBf16Output& out, const SwiGluTermsEpilogue& epilogue, cudaStream_t stream) {
    using S = Nvfp4ScheduleInstance<
        Nvfp4A4MmaSchedule<BlockTokens, BlockRows, 256, WarpsTokens, WarpsRows, Stages, PerSm, Cache::cg, Cache::cg, kNvfp4ColumnTerms>, K>;
    launch_nvfp4_a4_mma<S>(p, out, epilogue, stream, SwiGluTokenMajorMmaRows<S>{}, pdl::Dependency::Programmatic);
}

constexpr int kRowMajor = 64; // the widest call over row-major planes

template <int K>
void launch(const Weight& w, const Nvfp4ColumnTerms& x, Tensor& y, cudaStream_t stream) {
    const int tokens = y.ne[1];
    const LinearBf16Output out{static_cast<__nv_bfloat16*>(y.data), y.ne[0]};
    SwiGluTermsEpilogue epilogue{};
    epilogue.inverse = x.inverse;
    if (tokens > kRowMajor) {
        using S = Nvfp4ScheduleInstance<Nvfp4A4TmaMmaSchedule<128, 3, 1, CU_TENSOR_MAP_L2_PROMOTION_NONE, kNvfp4ColumnTerms>, K>;
        return launch_nvfp4_a4_tma_mma<S>(nvfp4_column_terms_operands(w, x, tokens, kNvfp4ColumnTermsTiled), out, epilogue, stream, SwiGluTokenMajorMmaRows<S>{});
    }
    const auto p = nvfp4_column_terms_operands(w, x, tokens, Nvfp4ScaleLayout::RowMajor);
    if (tokens <= 16) { return tile<K, 16, 64, 1, 4, 3, 2>(p, out, epilogue, stream); }
    if (tokens <= 32) { return tile<K, 32, 64, 2, 4, 3, 2>(p, out, epilogue, stream); }
    tile<K, 64, 128, 4, 2, 2, 1>(p, out, epilogue, stream);
}

} // namespace

bool linear_swiglu_terms_supported(std::int32_t gate_up_rows, std::int32_t input_rows) noexcept {
    return (gate_up_rows == 39936 && input_rows == 6656) || (gate_up_rows == 34816 && input_rows == 5120) ||
           (gate_up_rows == 13824 && input_rows == 2304);
}

std::size_t linear_swiglu_terms_workspace_bytes(std::int32_t input_rows, std::int32_t max_tokens) {
    return nvfp4_column_terms_bytes(max_tokens, input_rows);
}

void linear_swiglu_terms(const Tensor& x, const Weight& gate_up, Tensor& out, WorkspaceArena& ws, cudaStream_t stream) {
    (void)validate_nvfp4_weight(gate_up, "linear_swiglu_terms");
    if (!linear_swiglu_terms_supported(gate_up.n, gate_up.k) || gate_up.input_scale != 0.F || x.dtype != DType::BF16 || out.dtype != DType::BF16 ||
        !x.is_contiguous() || !out.is_contiguous() || !x.data || !out.data || x.ne[0] != gate_up.k || out.ne[0] != gate_up.n / 2 || x.ne[1] <= 0 ||
        out.ne[1] != x.ne[1]) {
        throw std::invalid_argument("linear_swiglu_terms: operands outside its profile");
    }
    auto scope       = ws.scope();
    const auto terms = allocate_nvfp4_column_terms(ws, x.ne[1], gate_up.k);
    encode_nvfp4_column_terms(x, terms, x.ne[1] > kRowMajor ? kNvfp4ColumnTermsTiled : Nvfp4ScaleLayout::RowMajor, 0.F, stream);
    switch (gate_up.k) {
    case 2304: return launch<2304>(gate_up, terms, out, stream);
    case 5120: return launch<5120>(gate_up, terms, out, stream);
    default: return launch<6656>(gate_up, terms, out, stream);
    }
}

} // namespace infernix::ops
