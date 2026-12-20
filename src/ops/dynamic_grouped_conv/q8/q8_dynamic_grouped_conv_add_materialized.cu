#include "ops/linear/q8/q8_geometry.h"
#include "core/weight.h"
#include "ops/dynamic_grouped_conv/q8/q8_dynamic_grouped_conv_add_kernels.h"
#include "core/device.h"
#include "core/grid_rows.h"
#include "ops/linear/q8/q8_schedule.cuh"
#include "ops/linear/q8/q8_launch.h"
#include "ops/linear/common/output.cuh"
#include "ops/linear/q8/q8_sliced_k_launch.cuh"
#include <cuda_bf16.h>
#include <array>
#include <algorithm>
#include <utility>
#include <stdexcept>

namespace infernix::ops::detail {
namespace {
// Hidden width (the projection's output rows) Rows, in G = Rows / 16 groups.
template <int Rows>
__device__ __forceinline__ void finish_value(int row, int col, int width, float current,
                                             float previous, const __nv_bfloat16* base,
                                             const __nv_bfloat16* delta, __nv_bfloat16* residual) {
    constexpr int kGroups = Rows / 16;
    const int index = col * Rows + row, di = col * 2 * kGroups + row / 16;
    float value = fmaf(__bfloat162float(base[2 * Rows + row]) + __bfloat162float(delta[di]),
                       current, __bfloat162float(residual[index]));
    if (col % width != 0)
        value =
            fmaf(__bfloat162float(base[3 * Rows + row]) + __bfloat162float(delta[di + kGroups]),
                 previous, value);
    residual[index] = __float2bfloat16_rn(value);
}

using Launch = Q8Launch;

// The projection's schedule for a TileColumns-wide column tile: the materialized route and the fused finish share it,
// so a column's FP32 sum is the same in both.
template <int Rows, int InputRows, int TileColumns>
struct TiledSchedule {
    // K warps take 64-wide slices: 4 where C does not divide into 512s (Inkling 2 Mini's 6912).
    static constexpr int Warps = InputRows % 512 != 0     ? 4
                                 : InputRows == 4096 ? (TileColumns <= 40 ? 8 : 4)
                                                     : (TileColumns <= 32 ? 8 : 4);
    static constexpr Cache Activation =
        InputRows == 4096 && ((TileColumns > 24 && TileColumns <= 40) || TileColumns > 48)
            ? Cache::cg
            : Cache::ca;
    // Flash-Next's attention output projection at its eight-column block (2560 rows: 160 CTAs, one a
    // row tile) double-buffers its weight stages: cold 11.0 against 11.6-12.7 us (2026-11-01); 16 K
    // warps or four were slower, and its MLP down projection was no faster with either change (the
    // other drafters' shapes were not timed).
    static constexpr int Stages = Rows == 2560 && InputRows == 4096 && TileColumns == 8 ? 2 : 1;
    using Geometry = Q8LinearGeometry<Rows, InputRows>;
    using type     = typename Q8A16SlicedKMmaSchedule<TileColumns, Warps, Stages, Warps == 8 ? 2 : 3,
                                                      Q8ScaleAccess::Shared, Activation>::
        template with_problem<Geometry::kInputRows, TileColumns, false>;
};

template <int Rows, int InputRows, int TileColumns>
void tiled_projection(const Tensor& x, const Weight& weight, Tensor& out, cudaStream_t stream) {
    LinearFp32Output output{static_cast<float*>(out.data), Rows};
    launch_q8_a16_sliced_k_mma<typename TiledSchedule<Rows, InputRows, TileColumns>::type, Q8SlicedKIdentityRows>(
        q8_linear_operands(x, weight), output, LinearIdentityEpilogue{}, stream, {}, pdl::Dependency::Programmatic);
    CUDA_CHECK(cudaGetLastError());
}

// A call of at most eight columns (one MMA column fragment, candidates RX-104) finishes in the projection's reducing
// warp. A lane holds columns 2q and 2q + 1 (q = lane % 4) of rows r and r + 8: a column's preceding one is the lane's
// own first value or, for its first, the previous lane's second (one shuffle up within the group of four); column 0
// has none. The same FP32 sums meet finish_value's two FMAs, so the residual's bits are the materialized route's.
template <int Rows>
struct ConvFinishFragment {
    const __nv_bfloat16* base;
    const __nv_bfloat16* delta;
    __nv_bfloat16* residual;
    int width;

    // A lane's four values (row r and r + 8 of columns c and c + 1, in that order): each tap's base + delta sum and the
    // residual, finish_value's operands, loaded right after the producer wait (Q8SlicedKPrefetch).
    struct Prefetched {
        float current[4];
        float previous[4];
        float residual[4];
    };

    __device__ __forceinline__ Prefetched prefetch(int row, int col, int rows, int columns) const {
        constexpr int kGroups = Rows / 16;
        Prefetched p{};
#pragma unroll
        for (int v = 0; v < 4; ++v) {
            const int r = row + (v & 1) * 8, c = col + (v >> 1);
            if (r < rows && c < columns) {
                const int di  = c * 2 * kGroups + r / 16;
                p.current[v]  = __bfloat162float(base[2 * Rows + r]) + __bfloat162float(delta[di]);
                p.previous[v] = __bfloat162float(base[3 * Rows + r]) + __bfloat162float(delta[di + kGroups]);
                p.residual[v] = __bfloat162float(residual[c * Rows + r]);
            }
        }
        return p;
    }

    // finish_value's two FMAs on the prefetched operands: the same bits.
    __device__ __forceinline__ void finish(int row, int col, float current, float previous, float tap_current,
                                           float tap_previous, float residual_value) const {
        float value = fmaf(tap_current, current, residual_value);
        if (col % width != 0) { value = fmaf(tap_previous, previous, value); }
        residual[col * Rows + row] = __float2bfloat16_rn(value);
    }

    template <class Output>
    __device__ __forceinline__ void store_fragment(const Output&, int row, int col, float4 sum, int rows, int columns,
                                                   const Prefetched& p) const {
        // Every lane of the warp shuffles before any mask.
        const float before_top    = __shfl_up_sync(0xffffffffu, sum.y, 1);
        const float before_bottom = __shfl_up_sync(0xffffffffu, sum.w, 1);
        if (col < columns) {
            if (row < rows) { finish(row, col, sum.x, before_top, p.current[0], p.previous[0], p.residual[0]); }
            if (row + 8 < rows) {
                finish(row + 8, col, sum.z, before_bottom, p.current[1], p.previous[1], p.residual[1]);
            }
        }
        if (col + 1 < columns) {
            if (row < rows) { finish(row, col + 1, sum.y, sum.x, p.current[2], p.previous[2], p.residual[2]); }
            if (row + 8 < rows) {
                finish(row + 8, col + 1, sum.w, sum.z, p.current[3], p.previous[3], p.residual[3]);
            }
        }
    }
};

template <int Rows, int InputRows>
void fused_projection_finish(const Tensor& x, const Weight& weight, const Tensor& base, const Tensor& delta,
                             Tensor& residual, int width, cudaStream_t stream) {
    const ConvFinishFragment<Rows> finish{static_cast<const __nv_bfloat16*>(base.data),
                                          static_cast<const __nv_bfloat16*>(delta.data),
                                          static_cast<__nv_bfloat16*>(residual.data), width};
    LinearFp32Output unused{nullptr, Rows}; // the fragment epilogue stores the residual itself
    launch_q8_a16_sliced_k_mma<typename TiledSchedule<Rows, InputRows, 8>::type, Q8SlicedKIdentityRows>(
        q8_linear_operands(x, weight), unused, finish, stream, {}, pdl::Dependency::Programmatic);
    CUDA_CHECK(cudaGetLastError());
}

using FusedLaunch = void (*)(const Tensor&, const Weight&, const Tensor&, const Tensor&, Tensor&, int, cudaStream_t);

// Live columns stay dynamic; only the eight-column MMA accumulator layout is specialized.
template <int Rows, int C, std::size_t... I>
constexpr auto make_launchers(std::index_sequence<I...>) {
    return std::array<Launch, sizeof...(I)>{
        &tiled_projection<Rows, C, 8 * (1 + static_cast<int>(I))>...};
}

// The registered (H, C) pairs: Qwen3.8-27B's drafter (5120; 4096 and 17408),
// Qwen3.8-Flash-Next's (2560; 4096 and 7680), Qwen3.5-122B-A10B's (3072; 4096 and 9216), Inkling 2
// Mini's (2304; 4096 and 6912) and Qwen4-35B-A3B's (2048; 2048 and 6144).
constexpr auto attention_5120 = make_launchers<5120, 4096>(std::make_index_sequence<11>{});
constexpr auto mlp_5120       = make_launchers<5120, 17408>(std::make_index_sequence<11>{});
constexpr auto attention_2560 = make_launchers<2560, 4096>(std::make_index_sequence<11>{});
constexpr auto mlp_2560       = make_launchers<2560, 7680>(std::make_index_sequence<11>{});
constexpr auto attention_3072 = make_launchers<3072, 4096>(std::make_index_sequence<11>{});
constexpr auto mlp_3072       = make_launchers<3072, 9216>(std::make_index_sequence<11>{});
constexpr auto attention_3072_24 = make_launchers<3072, 3072>(std::make_index_sequence<11>{});
constexpr auto mlp_3072_12288    = make_launchers<3072, 12288>(std::make_index_sequence<11>{});
constexpr auto attention_2304 = make_launchers<2304, 4096>(std::make_index_sequence<11>{});
constexpr auto mlp_2304       = make_launchers<2304, 6912>(std::make_index_sequence<11>{});
constexpr auto attention_2048 = make_launchers<2048, 2048>(std::make_index_sequence<11>{});
constexpr auto mlp_2048       = make_launchers<2048, 6144>(std::make_index_sequence<11>{});

__device__ __forceinline__ float projected_value(const float* p, int i) { return p[i]; }
__device__ __forceinline__ float projected_value(const __nv_bfloat16* p, int i) { return __bfloat162float(p[i]); }

// The Q8 routes' FP32 projection (no rounding before the residual's update), or the NVFP4 parent's BF16 one (the NVFP4
// linear writes FP32 only for a vocabulary head).
template <int Rows, int Taps, class Projected>
__global__ void finish_taps_kernel(const Projected* projected,
                                   const __nv_bfloat16* base, const __nv_bfloat16* delta, __nv_bfloat16* residual,
                                   int width) {
    pdl::enter();
    constexpr int kGroups = Rows / 16;
    const int row = blockIdx.x * blockDim.x + threadIdx.x, col = blockIdx.y;
    if (row >= Rows) return;
    const int index = col * Rows + row, di = col * Taps * kGroups + row / 16;
    float value     = __bfloat162float(residual[index]);
#pragma unroll
    for (int tap = 0; tap < Taps; ++tap) {
        if (col % width < tap) { break; }
        value = fmaf(__bfloat162float(base[(Taps + tap) * Rows + row]) + __bfloat162float(delta[di + tap * kGroups]),
                     projected_value(projected, index - tap * Rows), value);
    }
    residual[index] = __float2bfloat16_rn(value);
}

template <int Rows, class Projected>
__global__ void finish_kernel(const Projected* projected, const __nv_bfloat16* base,
                              const __nv_bfloat16* delta, __nv_bfloat16* residual, int width) {
    pdl::enter();
    const int row = blockIdx.x * blockDim.x + threadIdx.x, col = blockIdx.y;
    if (row >= Rows) return;
    const int index = col * Rows + row;
    finish_value<Rows>(row, col, width, projected_value(projected, index),
                       col % width ? projected_value(projected, index - Rows) : 0.0f, base, delta, residual);
}

FusedLaunch fused_launcher(int rows, int input_rows) {
    if (rows == 5120 && input_rows == 4096) return &fused_projection_finish<5120, 4096>;
    if (rows == 5120 && input_rows == 17408) return &fused_projection_finish<5120, 17408>;
    if (rows == 2560 && input_rows == 4096) return &fused_projection_finish<2560, 4096>;
    if (rows == 2560 && input_rows == 7680) return &fused_projection_finish<2560, 7680>;
    if (rows == 3072 && input_rows == 4096) return &fused_projection_finish<3072, 4096>;
    if (rows == 3072 && input_rows == 9216) return &fused_projection_finish<3072, 9216>;
    if (rows == 2304 && input_rows == 4096) return &fused_projection_finish<2304, 4096>;
    if (rows == 2304 && input_rows == 6912) return &fused_projection_finish<2304, 6912>;
    if (rows == 2048 && input_rows == 2048) return &fused_projection_finish<2048, 2048>;
    if (rows == 2048 && input_rows == 6144) return &fused_projection_finish<2048, 6144>;
    throw std::logic_error("linear dynamic grouped conv add: unregistered (H, C)");
}

const std::array<Launch, 11>& tiled_launchers(int rows, int input_rows) {
    if (rows == 5120 && input_rows == 4096) return attention_5120;
    if (rows == 5120 && input_rows == 17408) return mlp_5120;
    if (rows == 2560 && input_rows == 4096) return attention_2560;
    if (rows == 2560 && input_rows == 7680) return mlp_2560;
    if (rows == 3072 && input_rows == 4096) return attention_3072;
    if (rows == 3072 && input_rows == 9216) return mlp_3072;
    if (rows == 3072 && input_rows == 3072) return attention_3072_24;
    if (rows == 3072 && input_rows == 12288) return mlp_3072_12288;
    if (rows == 2304 && input_rows == 4096) return attention_2304;
    if (rows == 2304 && input_rows == 6912) return mlp_2304;
    if (rows == 2048 && input_rows == 2048) return attention_2048;
    if (rows == 2048 && input_rows == 6144) return mlp_2048;
    throw std::logic_error("linear dynamic grouped conv add: unregistered (H, C)");
}

template <int Rows, class Projected>
void finish_four_taps(const Tensor& projected, const Tensor& base, const Tensor& delta, Tensor& residual, int width,
                      dim3 grid, cudaStream_t stream) {
    CUDA_CHECK(pdl::launch_consumer({grid, dim3(256), 0, stream}, finish_taps_kernel<Rows, 4, Projected>,
                                    static_cast<const Projected*>(projected.data),
                                    static_cast<const __nv_bfloat16*>(base.data),
                                    static_cast<const __nv_bfloat16*>(delta.data),
                                    static_cast<__nv_bfloat16*>(residual.data), width));
}

template <int Rows>
void finish(const Tensor& projected, const Tensor& base, const Tensor& delta, Tensor& residual,
            int width, int tokens, cudaStream_t stream) {
    // One block row a token: the drafter's blocks (its width times the lanes) stay far below the grid's limit.
    if (tokens > kMaxGridRows) {
        throw std::invalid_argument("linear dynamic grouped conv add: more than 65,535 tokens in one call");
    }
    const dim3 grid((Rows + 255) / 256, tokens);
    if (base.ne[1] == 4) {
        if (projected.dtype == DType::FP32) {
            return finish_four_taps<Rows, float>(projected, base, delta, residual, width, grid, stream);
        }
        return finish_four_taps<Rows, __nv_bfloat16>(projected, base, delta, residual, width, grid, stream);
    }
    if (projected.dtype == DType::FP32) {
        CUDA_CHECK(pdl::launch_consumer({grid, dim3(256), 0, stream}, finish_kernel<Rows, float>,
                                        static_cast<const float*>(projected.data),
                                        static_cast<const __nv_bfloat16*>(base.data),
                                        static_cast<const __nv_bfloat16*>(delta.data),
                                        static_cast<__nv_bfloat16*>(residual.data), width));
    } else {
        CUDA_CHECK(pdl::launch_consumer({grid, dim3(256), 0, stream}, finish_kernel<Rows, __nv_bfloat16>,
                                        static_cast<const __nv_bfloat16*>(projected.data),
                                        static_cast<const __nv_bfloat16*>(base.data),
                                        static_cast<const __nv_bfloat16*>(delta.data),
                                        static_cast<__nv_bfloat16*>(residual.data), width));
    }
}

void finish_rows(const Tensor& projected, const Tensor& base, const Tensor& delta, Tensor& residual, int width,
                 int tokens, cudaStream_t stream) {
    const int rows = residual.ne[0];
    if (rows == 5120) {
        finish<5120>(projected, base, delta, residual, width, tokens, stream);
    } else if (rows == 3072) {
        finish<3072>(projected, base, delta, residual, width, tokens, stream);
    } else if (rows == 2304) {
        finish<2304>(projected, base, delta, residual, width, tokens, stream);
    } else if (rows == 6656) {
        finish<6656>(projected, base, delta, residual, width, tokens, stream);
    } else if (rows == 2048) {
        finish<2048>(projected, base, delta, residual, width, tokens, stream);
    } else {
        finish<2560>(projected, base, delta, residual, width, tokens, stream);
    }
}

void materialized(Q8DynamicConvAddSchedule schedule, const Tensor& x, const Weight& weight,
                  const Tensor& base, const Tensor& delta, Tensor& residual, Tensor& projected,
                  cudaStream_t stream) {
    const int rows    = residual.ne[0];
    const int tokens  = x.ne[1] * x.ne[2];
    const Tensor flat = x.view({x.ne[0], tokens});
    Tensor result     = projected.view({rows, tokens});
    if (projected.dtype != DType::FP32) {
        throw std::logic_error("linear dynamic grouped conv add: the projection is materialized in FP32");
    }
    switch (schedule) {
    case Q8DynamicConvAddSchedule::TiledMma:
        if (tokens <= 8 && base.ne[1] == 2) { // one column fragment: finished in the projection (candidates RX-104)
            fused_launcher(rows, x.ne[0])(flat, weight, base, delta, residual, x.ne[1], stream);
            return;
        }
        tiled_launchers(rows, x.ne[0])[(tokens - 1) / 8](flat, weight, result, stream);
        break;
    case Q8DynamicConvAddSchedule::MmaK128:
        launch_q8_a16_mma_r64x32_t64_k128_a1(flat, weight, result, stream);
        break;
    }
    finish_rows(projected, base, delta, residual, x.ne[1], tokens, stream);
}
} // namespace

void dynamic_grouped_conv_add_finish_launch(const Tensor& projected, const Tensor& base, const Tensor& delta,
                                            Tensor& residual, int width, int tokens, cudaStream_t stream) {
    finish_rows(projected, base, delta, residual, width, tokens, stream);
}

void q8_dynamic_grouped_conv_add_materialized_launch(Q8DynamicConvAddSchedule schedule,
                                                     const Tensor& x, const Weight& weight,
                                                     const Tensor& base, const Tensor& delta,
                                                     Tensor& residual, Tensor& projected,
                                                     cudaStream_t stream) {
    materialized(schedule, x, weight, base, delta, residual, projected, stream);
}
} // namespace infernix::ops::detail
