#include "ops/linear/q8/q8_geometry.h"
#include "ops/linear/q8/q8_grouped_sliced_k_launch.cuh"
#include "ops/linear/q8/q8_instances.cuh"
#include "core/weight.h"
#include "ops/gdn_input_proj/q8/q8_gdn_input_kernels.h"

#include "core/device.h"
#include "core/pdl.cuh"
#include "ops/common/mma.cuh"
#include "ops/common/memory.cuh"
#include "ops/gdn_input_proj/gdn_conv.cuh"
#include "ops/linear/q8/q8_sliced_k_launch.cuh"
#include "ops/linear/common/output.cuh"

#include <cuda_bf16.h>
#include <cuda_fp16.h>

#include <array>
#include <cstdint>

#include <stdexcept>
#include <utility>

namespace infernix::ops::detail {
namespace {

constexpr int kRows   = 12288;
constexpr int kHidden = 2048;

constexpr int kRowsPerCta              = 16;
constexpr int kFirstExactCols          = 2;
constexpr int kLastProjectionExactCols = 32;
constexpr int kLastSnapshotExactCols   = 16;
using Output                           = LinearBf16SegmentedOutput<8192, 4096>;

// The exact-column and sliced calls (decode and verification widths) launch as programmatic dependents of the
// kernel before them: the sliced-K kernel waits before any load and triggers after its K loop. The Qwen3.6-35B-A3B
// (INT8 KV, 3 rotated reps, RTX 5090): its Q8 projections are 1.4 % of plain decode's +2.7 % and 0.5 % of MTP's
// +1.1 % from the decode graphs' programmatic launches (candidates §58). Same bits.
constexpr pdl::Dependency kDependency = pdl::Dependency::Programmatic;

template <class Publish>
struct Q8GdnSplitKConvEpilogue {
    GdnConvEpilogue<Publish> conv;
    __nv_bfloat16* z;

    template <class Output, int ActiveCols>
    __device__ __forceinline__ void apply_row(const Output&, int row, int,
                                              const float (&projected)[ActiveCols], int) const {
        if (row < 8192) {
            conv.store(row, projected);
        } else {
#pragma unroll
            for (int token = 0; token < ActiveCols; ++token) {
                z[static_cast<std::int64_t>(token) * 4096 + row - 8192] =
                    __float2bfloat16_rn(projected[token]);
            }
        }
    }
};

// The tile's plain store, its dependents free to start once the grid is resident: the recurrence reads its state, which this kernel does not
// write, before it waits.
struct AheadIdentityEpilogue : LinearIdentityEpilogue {
    static constexpr bool kTriggersEarly = true;
};

// Nine to sixteen columns: the default schedule's eight K slices by four warps, each of which keeps two sums and takes its K blocks for
// them in turn. The same bits; six such blocks fit an SM where three of eight warps do (a layer of 16 columns in Qwen4-35B-A3B's
// rounds: 2 to 2.7 us less, RTX 5090, 22 December 2026).
using FourWarps = Q8A16SlicedKMmaSchedule<16, 4, 1, 6, Q8ScaleAccess::Shared, Cache::ca, Cache::cg, Q8ActivationStage::ActiveOnly, 0, 16, false,
                                          1, 2>;

template <int ActiveCols>
void launch_active_cols(const Tensor& x, const Weight& weight, Tensor& qkv, Tensor& z,
                        cudaStream_t stream) {
    constexpr int TileCols =
        ActiveCols <= 8 ? 8 : (ActiveCols <= 16 ? 16 : (ActiveCols <= 24 ? 24 : 32));
    using Geometry = Q8LinearGeometry<kRows, kHidden>;
    using Schedule = std::conditional_t<TileCols == 16, FourWarps, Q8SlicedKDefault<TileCols, ActiveCols>>;
    using Epilogue = std::conditional_t<ActiveCols <= 16, AheadIdentityEpilogue, LinearIdentityEpilogue>;
    static_assert((8192 % kRowsPerCta) == 0 && (4096 % kRowsPerCta) == 0);
    const Output output{static_cast<__nv_bfloat16*>(qkv.data), static_cast<__nv_bfloat16*>(z.data)};
    launch_q8_a16_sliced_k_mma<
        typename Schedule::template with_problem<Geometry::kInputRows, ActiveCols, true>>(
        q8_linear_operands(x, weight), output, Epilogue{}, stream, {}, kDependency);
}

template <int ActiveCols, class Publish>
void launch_active_cols_conv(const Tensor& x, const Weight& weight, const Tensor& conv_weight,
                             const Tensor& conv_states, const Tensor& valid_columns,
                             const Tensor& initial_slot, Tensor& query, Tensor& key, Tensor& value,
                             Tensor& z, Publish publish, cudaStream_t stream) {
    static_assert(ActiveCols >= 2 && ActiveCols <= 16);
    constexpr int TileCols = ActiveCols <= 8 ? 8 : 16;
    using Geometry         = Q8LinearGeometry<kRows, kHidden>;
    using Schedule         = Q8SlicedKDefault<TileCols, ActiveCols>;
    const Output ignored_output{static_cast<__nv_bfloat16*>(query.data),
                                static_cast<__nv_bfloat16*>(z.data)};
    const Q8GdnSplitKConvEpilogue<Publish> epilogue{
        {
            static_cast<const __nv_bfloat16*>(conv_weight.data),
            static_cast<const __nv_bfloat16*>(conv_states.data),
            static_cast<const std::int32_t*>(initial_slot.data),
            valid_columns.data == nullptr ? nullptr
                                          : static_cast<const std::int32_t*>(valid_columns.data),
            static_cast<__nv_bfloat16*>(query.data),
            static_cast<__nv_bfloat16*>(key.data),
            static_cast<__nv_bfloat16*>(value.data),
            8192,
            2048,
            2048,
            4096,
            0,
            ActiveCols,
            0,
            publish,
        },
        static_cast<__nv_bfloat16*>(z.data),
    };
    launch_q8_a16_sliced_k_mma<
        typename Schedule::template with_problem<Geometry::kInputRows, ActiveCols, true>>(
        q8_linear_operands(x, weight), ignored_output, epilogue, stream, {}, kDependency);
}

template <int ActiveCols>
void launch_active_cols_conv_snapshot(const Tensor& x, const Weight& weight,
                                      const Tensor& conv_weight, Tensor& conv_states,
                                      const Tensor& valid_columns, const Tensor& initial_slot,
                                      const Tensor& snapshot_base_slot, Tensor& query, Tensor& key,
                                      Tensor& value, Tensor& z, cudaStream_t stream) {
    launch_active_cols_conv<ActiveCols>(
        x, weight, conv_weight, conv_states, valid_columns, initial_slot, query, key, value, z,
        SnapshotHistoryPublish{static_cast<__nv_bfloat16*>(conv_states.data),
                               static_cast<const std::int32_t*>(snapshot_base_slot.data), 8192},
        stream);
}

template <int ActiveCols>
void launch_active_cols_conv_record(const Tensor& x, const Weight& weight,
                                    const Tensor& conv_weight, const Tensor& conv_states,
                                    const Tensor& valid_columns, const Tensor& initial_slot,
                                    Tensor& conv_record, Tensor& query, Tensor& key, Tensor& value,
                                    Tensor& z, cudaStream_t stream) {
    launch_active_cols_conv<ActiveCols>(
        x, weight, conv_weight, conv_states, valid_columns, initial_slot, query, key, value, z,
        RecordColumnPublish{static_cast<__nv_bfloat16*>(conv_record.data), 8192, ActiveCols},
        stream);
}

// The column-invariant route's calls wider than the exact instances: the T=32 schedule over every
// 32-column slice (runtime token count, one grid row per slice).
void launch_sliced32(const Tensor& x, const Weight& weight, Tensor& qkv, Tensor& z,
                     cudaStream_t stream) {
    using Geometry = Q8LinearGeometry<kRows, kHidden>;
    using Schedule = Q8SlicedKDefault<32, kLastProjectionExactCols>;
    const Output output{static_cast<__nv_bfloat16*>(qkv.data), static_cast<__nv_bfloat16*>(z.data)};
    launch_q8_a16_sliced_k_mma<typename Schedule::template with_problem<
        Geometry::kInputRows, kLastProjectionExactCols, false>>(q8_linear_operands(x, weight),
                                                               output, LinearIdentityEpilogue{},
                                                               stream, {}, kDependency);
}

// --lora: the column-invariant route's adapter instances, the term in warp 0's epilogue before the BF16 rounding. T=1 the
// one-column instance; wider calls run tiles of 8, 16 or 32 columns with runtime column counts (32-column slices
// beyond): the same 8 K-warp reduction as the exact instances (tile, staging and slicing change only predication), so
// B = 0 gives the column-invariant route's bits.
template <int TileCols, int ActiveCols, bool Exact>
void launch_lora(const Tensor& x, const Weight& weight, Tensor& qkv, Tensor& z, const LoraAddend& lora,
                 cudaStream_t stream) {
    using Geometry = Q8LinearGeometry<kRows, kHidden>;
    using Base     = Q8SlicedKDefault<TileCols, ActiveCols>;
    const Output output{static_cast<__nv_bfloat16*>(qkv.data), static_cast<__nv_bfloat16*>(z.data)};
    with_lora_adapter_epilogue(lora, LinearIdentityEpilogue{}, [&](auto epilogue) {
        // The no-adapter schedule with a register cap that holds the term's operands (lora_launch_min_blocks).
        using Schedule = typename Base::template with_min_blocks<
            lora_launch_min_blocks<decltype(epilogue)>(Base::kThreads, Base::kMinBlocksPerSm)>;
        launch_q8_a16_sliced_k_mma<typename Schedule::template with_problem<Geometry::kInputRows, ActiveCols, Exact>>(
            q8_linear_operands(x, weight), output, epilogue, stream, {}, kDependency);
    });
}

template <int TileCols, int KSplits, int NGroups, int MinBlocks>
void launch_medium_cols(const Tensor& x, const Weight& weight, Tensor& qkv, Tensor& z,
                        cudaStream_t stream) {
    static_assert((8192 % kRowsPerCta) == 0 && (4096 % kRowsPerCta) == 0);
    const Output output{static_cast<__nv_bfloat16*>(qkv.data), static_cast<__nv_bfloat16*>(z.data)};
    using Schedule =
        Q8A16GroupedSlicedKMmaSchedule<TileCols, KSplits, NGroups, 1, MinBlocks, kHidden>;
    launch_q8_a16_grouped_sliced_k_mma<Schedule>(q8_linear_operands(x, weight), output,
                                                 LinearIdentityEpilogue{}, stream);
}

using ProjectionLauncher = void (*)(const Tensor&, const Weight&, Tensor&, Tensor&, cudaStream_t);
using SnapshotLauncher   = void (*)(const Tensor&, const Weight&, const Tensor&, Tensor&,
                                  const Tensor&, const Tensor&, const Tensor&, Tensor&, Tensor&,
                                  Tensor&, Tensor&, cudaStream_t);
using RecordLauncher     = void (*)(const Tensor&, const Weight&, const Tensor&, const Tensor&,
                                const Tensor&, const Tensor&, Tensor&, Tensor&, Tensor&, Tensor&,
                                Tensor&, cudaStream_t);

template <std::size_t... Offsets>
constexpr auto make_projection_launchers(std::index_sequence<Offsets...>) {
    return std::array<ProjectionLauncher, sizeof...(Offsets)>{
        &launch_active_cols<kFirstExactCols + static_cast<int>(Offsets)>...};
}

template <std::size_t... Offsets>
constexpr auto make_snapshot_launchers(std::index_sequence<Offsets...>) {
    return std::array<SnapshotLauncher, sizeof...(Offsets)>{
        &launch_active_cols_conv_snapshot<kFirstExactCols + static_cast<int>(Offsets)>...};
}

template <std::size_t... Offsets>
constexpr auto make_record_launchers(std::index_sequence<Offsets...>) {
    return std::array<RecordLauncher, sizeof...(Offsets)>{
        &launch_active_cols_conv_record<kFirstExactCols + static_cast<int>(Offsets)>...};
}

constexpr auto kProjectionLaunchers = make_projection_launchers(
    std::make_index_sequence<kLastProjectionExactCols - kFirstExactCols + 1>{});
constexpr auto kSnapshotLaunchers = make_snapshot_launchers(
    std::make_index_sequence<kLastSnapshotExactCols - kFirstExactCols + 1>{});
constexpr auto kRecordLaunchers =
    make_record_launchers(std::make_index_sequence<kLastSnapshotExactCols - kFirstExactCols + 1>{});

} // namespace

void q8_gdn_input_splitk_mma_launch(const Tensor& x, const Weight& weight, Tensor& qkv, Tensor& z,
                                    cudaStream_t stream) {
    const std::int32_t cols = x.ne[1];
    if (cols < kFirstExactCols || cols > 96) {
        throw std::invalid_argument("Q8 GDN split-K MMA requires T=2..96");
    }
    if (cols <= kLastProjectionExactCols) {
        kProjectionLaunchers[cols - kFirstExactCols](x, weight, qkv, z, stream);
    } else if (cols <= 48) {
        launch_medium_cols<48, 4, 2, 3>(x, weight, qkv, z, stream);
    } else if (cols <= 64) {
        launch_medium_cols<64, 4, 2, 2>(x, weight, qkv, z, stream);
    } else {
        launch_medium_cols<96, 2, 4, 3>(x, weight, qkv, z, stream);
    }
    CUDA_CHECK(cudaGetLastError());
}

// Every width runs the 8 K-warp sliced-K reduction of the exact route's T=2..32 instances: T=1 its
// one-column instance, wider calls its T=32 schedule over 32-column slices. Tile, scale staging and
// token slicing change only staging and predication, so a column's bits do not depend on the call's
// width.
void q8_gdn_input_column_invariant_launch(const Tensor& x, const Weight& weight, Tensor& qkv,
                                          Tensor& z, cudaStream_t stream) {
    const std::int32_t cols = x.ne[1];
    if (cols < 1) { throw std::invalid_argument("Q8 GDN column-invariant route requires T >= 1"); }
    if (cols == 1) {
        launch_active_cols<1>(x, weight, qkv, z, stream);
    } else if (cols <= kLastProjectionExactCols) {
        kProjectionLaunchers[cols - kFirstExactCols](x, weight, qkv, z, stream);
    } else {
        launch_sliced32(x, weight, qkv, z, stream);
    }
    CUDA_CHECK(cudaGetLastError());
}

void q8_gdn_input_column_invariant_lora_launch(const Tensor& x, const Weight& weight, Tensor& qkv, Tensor& z,
                                               const LoraAddend& lora, cudaStream_t stream) {
    const std::int32_t cols = x.ne[1];
    if (cols < 1) { throw std::invalid_argument("Q8 GDN column-invariant route requires T >= 1"); }
    if (cols == 1) {
        launch_lora<8, 1, true>(x, weight, qkv, z, lora, stream);
    } else if (cols <= 8) {
        launch_lora<8, 8, false>(x, weight, qkv, z, lora, stream);
    } else if (cols <= 16) {
        launch_lora<16, 16, false>(x, weight, qkv, z, lora, stream);
    } else {
        launch_lora<32, kLastProjectionExactCols, false>(x, weight, qkv, z, lora, stream);
    }
    CUDA_CHECK(cudaGetLastError());
}

void q8_gdn_input_splitk_conv_snapshot_launch(
    const Tensor& x, const Weight& weight, const Tensor& conv_weight, Tensor& conv_states,
    const Tensor& valid_columns, const Tensor& initial_slot, const Tensor& snapshot_base_slot,
    Tensor& query, Tensor& key, Tensor& value, Tensor& z, cudaStream_t stream) {
    const std::int32_t cols = x.ne[1];
    if (cols < kFirstExactCols || cols > kLastSnapshotExactCols) {
        throw std::invalid_argument("Q8 fused GDN input snapshot requires T=2..16");
    }
    kSnapshotLaunchers[cols - kFirstExactCols](x, weight, conv_weight, conv_states, valid_columns,
                                               initial_slot, snapshot_base_slot, query, key, value,
                                               z, stream);
    CUDA_CHECK(cudaGetLastError());
}

void q8_gdn_input_splitk_conv_record_launch(const Tensor& x, const Weight& weight,
                                            const Tensor& conv_weight, const Tensor& conv_states,
                                            const Tensor& valid_columns, const Tensor& initial_slot,
                                            Tensor& conv_record, Tensor& query, Tensor& key,
                                            Tensor& value, Tensor& z, cudaStream_t stream) {
    const std::int32_t cols = x.ne[1];
    if (cols < kFirstExactCols || cols > kLastSnapshotExactCols) {
        throw std::invalid_argument("Q8 fused GDN input record requires T=2..16");
    }
    kRecordLaunchers[cols - kFirstExactCols](x, weight, conv_weight, conv_states, valid_columns,
                                             initial_slot, conv_record, query, key, value, z,
                                             stream);
    CUDA_CHECK(cudaGetLastError());
}

} // namespace infernix::ops::detail
