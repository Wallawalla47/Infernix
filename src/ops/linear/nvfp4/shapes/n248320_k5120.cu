// The Qwen3.8-27B output head [248320,5120] as NVIDIA stores it in NVFP4 (nvfp4_mul in
// block_scale_k16_m128x4_v1: NVIDIA's NVFP4-QAD 27B, bit-exact): FP32 or BF16 logits by out's dtype, 16-bit
// activations at every width (the head's Use is A16Only). Its 715 MB of codes and scales are 56 % of the
// row-scaled FP8 head's 1.27 GB, the bytes a decode or verification call streams.
//
// The column-invariant route (A16ColumnInvariant) streams the matrix once per call through the sliced-K tiles with
// eight K-warps, which reduce K in one order whatever the call's width (the MMA's columns are independent), four rows of
// tiles a block over one copy of the activations; past 32 columns through the slice ring, whose bits are theirs, 64 columns a
// slice. The A16 route (linear_topk's grouped selection on the default route, CausalScoring) takes the same tiles through 24
// columns and above that two K-warps, then the tensor-core GEMM. Cold L2, us at 8, 16, 24, 32, 48 and 64 columns (RTX 5090,
// 22 December 2026): 406, 429, 550, 620, 923 and 1,004 against 489, 662, 860, 984, 1,198 and 1,271 with one row of tiles and
// the 32-row GEMM; the invariant route 674 at 32 and 1,005 at 64 against 1,046 and 2,172.
//
// AllowA4Residual, from 17 columns: the columns as three 4-bit terms (nvfp4_column_terms.h), 16 bits' precision to about a BF16
// value's rounding, whose tensor cores keep up with the matrix's bytes at these widths.
#include "ops/linear/nvfp4/nvfp4_shapes.h"
#include "ops/linear/nvfp4/nvfp4_launch.cuh"
#include "ops/linear/nvfp4/nvfp4_instances.cuh"
#include "ops/linear/nvfp4/nvfp4_a16_slice_ring_mma.cuh"
#include "ops/linear/common/output.cuh"
#include "ops/linear/nvfp4/nvfp4_column_terms.cuh"

#include <limits>

namespace infernix::ops::detail {
namespace {
using Geometry = Nvfp4Geometry<248320, 5120>;

template <class Instance>
void sliced(const Tensor& x, const Weight& w, Tensor& out, cudaStream_t stream) {
    static_assert(Geometry::kInputRows % Instance::kBlockK == 0);
    with_linear_output(out, Geometry::kOutputRows, [&](auto output) {
        launch_nvfp4_a16_sliced_k_mma<Nvfp4ScheduleInstance<Instance, Geometry::kInputRows>>(
            nvfp4_a16_operands(x, w), output, LinearIdentityEpilogue{}, stream);
    });
}

template <class Schedule>
void mma(const Tensor& x, const Weight& w, Tensor& out, cudaStream_t stream) {
    with_linear_output(out, Geometry::kOutputRows, [&](auto output) {
        launch_nvfp4_a16_mma<Nvfp4ScheduleInstance<Schedule, Geometry::kInputRows>>(
            nvfp4_a16_operands(x, w), output, LinearIdentityEpilogue{}, stream);
    });
}

// Eight K slices at every width, side by side in a tile's warps and in turn in the ring (a column's reduction order).
void launch_invariant(const Tensor& x, const Weight& w, Tensor& out, cudaStream_t stream) {
    const int tokens = x.ne[1];
    if (tokens <= 8) return sliced<Nvfp4SlicedRowsInstance<8, 8, 2, 4, 1>>(x, w, out, stream);
    if (tokens <= 16) return sliced<Nvfp4SlicedRowsInstance<16, 8, 2, 4, 1, 3>>(x, w, out, stream);
    if (tokens <= 24) return sliced<Nvfp4SlicedRowsInstance<24, 8, 2, 4, 1>>(x, w, out, stream);
    if (tokens <= 32) return sliced<Nvfp4SlicedRowsInstance<32, 8, 1, 4, 1, 2>>(x, w, out, stream);
    with_linear_output(out, Geometry::kOutputRows, [&](auto output) {
        launch_nvfp4_a16_slice_ring_mma<Nvfp4ScheduleInstance<Nvfp4A16SliceRingSchedule<8, 128, 64, 8, 2, 6, 1>, Geometry::kInputRows>>(
            nvfp4_a16_operands(x, w), output, LinearIdentityEpilogue{}, stream);
    });
}

void launch_a16(const Tensor& x, const Weight& w, Tensor& out, cudaStream_t stream) {
    const int tokens = x.ne[1];
    if (tokens <= 24) return launch_invariant(x, w, out, stream);
    if (tokens <= 32) return sliced<Nvfp4SlicedRowsInstance<32, 2, 2, 4, 2, 4>>(x, w, out, stream);
    if (tokens <= 64) return sliced<Nvfp4SlicedRowsInstance<64, 2, 2, 4, 2>>(x, w, out, stream);
    if (tokens <= 96) return mma<Nvfp4A16MmaSchedule<64, 96, 128, 64, 16, 1, 2>>(x, w, out, stream);
    mma<Nvfp4A16MmaSchedule<64, 128, 64, 64, 16, 2, 2>>(x, w, out, stream);
}

// A column's scale undone, then the logits as `output` keeps them, FP32 or BF16.
struct LogitTermsEpilogue {
    const float* inverse;

    __device__ __forceinline__ float apply(int, int token, float value) const { return __fmul_rn(value, inverse[token]); }

    template <class S, bool Full, class Output>
    __device__ __forceinline__ void finish_tile(Output output, unsigned char*, float (&acc)[S::kMmaTokens][S::kMmaRows][4], int row_begin, int token_begin,
                                                int rows, int token_end) const {
        const int tid = static_cast<int>(threadIdx.x), lane = tid & 31, warp = tid >> 5;
        const int first = row_begin + warp % S::kWarpsRows * S::kWarpRows + 2 * (lane & 3);
#pragma unroll
        for (int mt = 0; mt < S::kMmaTokens; ++mt) {
#pragma unroll
            for (int half = 0; half < 2; ++half) {
                const int token = token_begin + warp / S::kWarpsRows * S::kWarpTokens + mt * 16 + (lane >> 2) + 8 * half;
                if (!Full && token >= token_end) { continue; }
                const float undo = inverse[token];
#pragma unroll
                for (int mr = 0; mr < S::kMmaRows; ++mr) {
                    const int row = first + mr * 8;
                    if (row >= rows) { continue; }
                    const float2 y = make_float2(__fmul_rn(acc[mt][mr][2 * half], undo), __fmul_rn(acc[mt][mr][2 * half + 1], undo));
                    if constexpr (requires { Output::kFp32; }) {
                        *reinterpret_cast<float2*>(output.at(row, token)) = y;
                    } else {
                        output.store_row_pair(row, token, y.x, y.y);
                    }
                }
            }
        }
    }
};

template <int Tokens, int Rows, int BlockK, int WarpsTokens, int WarpsRows, int Stages, int PerSm>
void terms_tile(const Weight& w, const Nvfp4ColumnTerms& x, Tensor& out, cudaStream_t stream) {
    using Schedule = Nvfp4A4MmaSchedule<Tokens, Rows, BlockK, WarpsTokens, WarpsRows, Stages, PerSm, Cache::cg, Cache::cg, kNvfp4FineTerms>;
    with_linear_output(out, Geometry::kOutputRows, [&](auto output) {
        launch_nvfp4_a4_mma<Nvfp4ScheduleInstance<Schedule, Geometry::kInputRows>>(nvfp4_column_terms_operands(w, x, out.ne[1], Nvfp4ScaleLayout::RowMajor), output,
                                                                                   LogitTermsEpilogue{x.inverse}, stream, {}, pdl::Dependency::Programmatic);
    });
}

void launch_terms(const Weight& w, const Nvfp4ColumnTerms& x, Tensor& out, cudaStream_t stream) {
    const int tokens = out.ne[1];
    if (tokens <= 32) { return terms_tile<32, 128, 256, 2, 4, 2, 1>(w, x, out, stream); }
    if (tokens <= 64) { return terms_tile<64, 128, 256, 4, 2, 2, 1>(w, x, out, stream); }
    terms_tile<128, 128, 128, 4, 2, 2, 1>(w, x, out, stream);
}

bool uses_a4(std::int32_t, std::int32_t) { return false; }
} // namespace

const Nvfp4LinearShape kNvfp4N248320K5120{248320, 5120, launch_a16, nullptr, uses_a4, launch_invariant, true,
                                          launch_terms, std::numeric_limits<std::int32_t>::max(), 17, kNvfp4FineTerms};
} // namespace infernix::ops::detail
