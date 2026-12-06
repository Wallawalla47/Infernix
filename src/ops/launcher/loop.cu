// Implements: include/infernix/ops/loop.h
#include "ops/launcher/loop.h"

#include "core/device.h" // CUDA_CHECK
#include "ops/kernel/loop.cuh"

#include <algorithm>
#include <array>
#include <cstdint>
#include <mutex>

namespace infernix::ops::detail {

namespace {

unsigned int blocks(std::int64_t items, int per_block) {
    return static_cast<unsigned int>((items + per_block - 1) / per_block);
}

const float* f32(const Tensor& t) { return static_cast<const float*>(t.data); }
const __nv_bfloat16* bf16(const Tensor& t) { return static_cast<const __nv_bfloat16*>(t.data); }

LoopGatePointers pointers(const LoopGateRow& row) {
    return {f32(row.base), f32(row.pass), f32(row.remaining)};
}

LowRankDowns single_down(const Tensor& down) {
    LowRankDowns downs{};
    downs.data[0]    = f32(down);
    downs.rank[0]    = down.ne[1];
    downs.tile[1]    = static_cast<std::int32_t>(blocks(down.ne[1], kLowRankRows));
    downs.count      = 1;
    downs.total_rank = down.ne[1];
    downs.stride     = down.ne[1];
    return downs;
}

// Whether a call takes the wide kernels: more columns than the narrow ones cover.
bool wide(std::int32_t columns) { return columns > kLowRankNarrowColumns; }

// Lets `kernel` take the wide product's dynamic shared memory on the current device, once.
template <class Kernel>
void allow_wide_shared(Kernel kernel) {
    constexpr int kDevices = 64;
    static std::array<std::once_flag, kDevices> once;
    int device = 0;
    CUDA_CHECK(cudaGetDevice(&device));
    if (device < 0 || device >= kDevices) {
        CUDA_CHECK(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                        kLowRankWideSharedBytes));
        return;
    }
    std::call_once(once[static_cast<std::size_t>(device)], [&] {
        CUDA_CHECK(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                        kLowRankWideSharedBytes));
    });
}

// The product of `input` through `downs` into u [total rank, columns]: a block per rank row and
// column tile up to kLowRankNarrowColumns columns (K a multiple of four), 16 x 32 tiles otherwise.
template <class Input>
void project(Input input, const LowRankDowns& downs, std::int32_t inputs, std::int32_t columns,
             float* u, cudaStream_t stream) {
    if (!wide(columns) && inputs % 4 == 0) {
        const dim3 grid(static_cast<unsigned int>(downs.total_rank),
                        blocks(columns, kLowRankRowColumns));
        lowrank_project_rows_kernel<Input>
            <<<grid, kLowRankThreads, 0, stream>>>(input, downs, inputs, columns, u);
    } else {
        allow_wide_shared(lowrank_project_wide_kernel<Input>);
        const dim3 grid(blocks(columns, kLowRankWideColumns),
                        static_cast<unsigned int>(downs.tile[downs.count]));
        lowrank_project_wide_kernel<Input>
            <<<grid, kLowRankWideWarps * kWarpSize, kLowRankWideSharedBytes, stream>>>(
                input, downs, inputs, columns, u);
    }
    CUDA_CHECK(cudaGetLastError());
}

// Lanes per output row for rank R (a multiple of four): R / 4 rounded up to a power of two, at
// most a warp.
int lanes(std::int32_t rank) {
    int lanes = 1;
    while (lanes < 32 && lanes * 4 < rank) { lanes *= 2; }
    return lanes;
}

// Calls launch.template operator()<Lanes>() for the lanes of `rank`.
template <class Launch>
void with_lanes(std::int32_t rank, Launch&& launch) {
    switch (lanes(rank)) {
    case 1: launch.template operator()<1>(); break;
    case 2: launch.template operator()<2>(); break;
    case 4: launch.template operator()<4>(); break;
    case 8: launch.template operator()<8>(); break;
    case 16: launch.template operator()<16>(); break;
    default: launch.template operator()<32>(); break;
    }
}

dim3 lane_grid(std::int32_t outputs, std::int32_t rank, std::int32_t columns) {
    return {blocks(outputs, kLowRankThreads / lanes(rank)), blocks(columns, kLoopExpandColumns)};
}

dim3 wide_grid(std::int32_t outputs, std::int32_t columns) {
    return {blocks(outputs, kWideExpandRows), blocks(columns, kWideExpandColumns)};
}

} // namespace

void loop_entry_launch(const Tensor& anchor, const Tensor& previous, const Tensor& state_norm,
                       const Tensor& anchor_norm, const Tensor& down, const Tensor& up,
                       const LoopGateRow& state_gate, const LoopGateRow& mix_gate, Tensor& out,
                       float* stats, float* u, cudaStream_t stream) {
    const std::int32_t hidden  = anchor.ne[0];
    const std::int32_t columns = anchor.ne[1];
    const std::int32_t rank    = down.ne[1];
    loop_entry_stats_kernel<<<columns, kLoopColumnThreads, 0, stream>>>(
        bf16(anchor), bf16(previous), f32(state_norm), hidden, stats);
    CUDA_CHECK(cudaGetLastError());
    // [ns; na] = [m w_s / rms_s(m); a w_a / rms_s(a)], scaled as the product reads them.
    const LowRankScaled input{bf16(previous), f32(state_norm), stats,     bf16(anchor),
                              f32(anchor_norm), stats + 1, hidden, 3};
    project(input, single_down(down), 2 * hidden, columns, u, stream);
    if (wide(columns)) {
        loop_entry_finalize_wide_kernel<<<wide_grid(hidden, columns), kLowRankThreads, 0, stream>>>(
            bf16(anchor), bf16(previous), f32(state_norm), stats, u, f32(up), pointers(state_gate),
            pointers(mix_gate), hidden, rank, columns, static_cast<__nv_bfloat16*>(out.data));
        CUDA_CHECK(cudaGetLastError());
        return;
    }
    with_lanes(rank, [&]<int Lanes>() {
        loop_entry_finalize_kernel<Lanes><<<lane_grid(hidden, rank, columns), kLowRankThreads, 0, stream>>>(
            bf16(anchor), bf16(previous), f32(state_norm), stats, u, f32(up), pointers(state_gate),
            pointers(mix_gate), hidden, rank, columns, static_cast<__nv_bfloat16*>(out.data));
    });
    CUDA_CHECK(cudaGetLastError());
}

void loop_mix_launch(Tensor& x, const Tensor& previous, const Tensor& norm, const Tensor& down,
                     const Tensor& up, const LoopGateRow& kappa, const LoopGateRow& gamma,
                     float* stats, float* u, cudaStream_t stream) {
    const std::int32_t hidden  = x.ne[0];
    const std::int32_t columns = x.ne[1];
    const std::int32_t rank    = down.ne[1];
    loop_inverse_rms_kernel<<<columns, kLoopColumnThreads, 0, stream>>>(bf16(previous), hidden,
                                                                       stats);
    CUDA_CHECK(cudaGetLastError());
    const LowRankScaled input{bf16(previous), f32(norm), stats, nullptr, nullptr, nullptr, hidden, 1};
    project(input, single_down(down), hidden, columns, u, stream);
    const Tensor ut(u, DType::FP32, {rank, columns});
    loop_mix_apply_launch(x, ut, 0, up, kappa, gamma, stream);
}

void loop_mix_project_launch(const Tensor& previous, std::span<const LoopMixDown> mixers,
                             Tensor& u, Tensor& stats, cudaStream_t stream) {
    const std::int32_t hidden  = previous.ne[0];
    const std::int32_t columns = previous.ne[1];
    auto* const scale          = static_cast<float*>(stats.data);
    loop_inverse_rms_kernel<<<columns, kLoopColumnThreads, 0, stream>>>(bf16(previous), hidden,
                                                                       scale);
    CUDA_CHECK(cudaGetLastError());
    // Up to kLowRankTableEntries mixers a launch, each writing its own rows of u.
    std::int32_t row = 0;
    for (std::size_t first = 0; first < mixers.size(); first += kLowRankTableEntries) {
        const std::size_t count =
            std::min<std::size_t>(kLowRankTableEntries, mixers.size() - first);
        LowRankMixers input{};
        input.previous = bf16(previous);
        input.scale    = scale;
        input.hidden   = hidden;
        LowRankDowns table{};
        for (std::size_t i = 0; i < count; ++i) {
            const Tensor& down = mixers[first + i].down;
            input.weight[i]    = f32(mixers[first + i].norm);
            table.data[i]      = f32(down);
            table.rank[i]      = down.ne[1];
            table.offset[i]    = table.total_rank;
            table.tile[i + 1] =
                table.tile[i] + static_cast<std::int32_t>(blocks(down.ne[1], kLowRankRows));
            table.total_rank += down.ne[1];
        }
        table.count  = static_cast<std::int32_t>(count);
        table.stride = u.ne[0];
        project(input, table, hidden, columns, static_cast<float*>(u.data) + row, stream);
        row += table.total_rank;
    }
}

void loop_mix_apply_launch(Tensor& x, const Tensor& u, std::int32_t rank_offset, const Tensor& up,
                           const LoopGateRow& kappa, const LoopGateRow& gamma,
                           cudaStream_t stream) {
    const std::int32_t hidden  = x.ne[0];
    const std::int32_t columns = x.ne[1];
    const std::int32_t rank    = up.ne[0];
    if (wide(columns)) {
        loop_mix_finalize_wide_kernel<<<wide_grid(hidden, columns), kLowRankThreads, 0, stream>>>(
            static_cast<__nv_bfloat16*>(x.data), f32(u), u.ne[0], rank_offset, f32(up),
            pointers(kappa), pointers(gamma), hidden, rank, columns);
        CUDA_CHECK(cudaGetLastError());
        return;
    }
    with_lanes(rank, [&]<int Lanes>() {
        loop_mix_finalize_kernel<Lanes><<<lane_grid(hidden, rank, columns), kLowRankThreads, 0, stream>>>(
            static_cast<__nv_bfloat16*>(x.data), f32(u), u.ne[0], rank_offset, f32(up),
            pointers(kappa), pointers(gamma), hidden, rank, columns);
    });
    CUDA_CHECK(cudaGetLastError());
}

void loop_cd_hidden_launch(Tensor& m, const Tensor& reference, const LoopLaneOmega& omega,
                           bool rms_match, cudaStream_t stream) {
    loop_cd_hidden_kernel<<<m.ne[1], kLoopColumnThreads, 0, stream>>>(
        static_cast<__nv_bfloat16*>(m.data), bf16(reference), f32(omega.lane_omega),
        static_cast<std::int32_t>(omega.lane_omega.numel()), static_cast<const std::int32_t*>(omega.rows.data), omega.row_width,
        m.ne[0], rms_match);
    CUDA_CHECK(cudaGetLastError());
}

namespace {

LoopStreamTerms stream_terms(std::int32_t hidden, const LoopStreamForm& form, const float* delta_scale) {
    return {form.streams, hidden / form.streams, form.delta_rms_match, delta_scale};
}

} // namespace

void loop_stream_gram_launch(const Tensor& up, std::int32_t streams, Tensor& gram, cudaStream_t stream) {
    const std::int32_t rank   = up.ne[0];
    const std::int32_t hidden = up.ne[1];
    const dim3 grid(static_cast<unsigned int>(rank), static_cast<unsigned int>(streams));
    loop_stream_gram_kernel<<<grid, kLoopMaximumRank, 0, stream>>>(f32(up), rank, hidden, streams,
                                                                    static_cast<float*>(gram.data));
    CUDA_CHECK(cudaGetLastError());
}

void loop_entry_streams_launch(const Tensor& anchor, const Tensor& previous, const Tensor& state_norm,
                               const Tensor& anchor_norm, const Tensor& down, const Tensor& up, const Tensor& gram,
                               const LoopGateRow& state_gate, const LoopGateRow& mix_gate, const LoopStreamForm& form,
                               Tensor& out, float* stats, float* u, float* delta_scale, cudaStream_t stream) {
    const std::int32_t hidden  = anchor.ne[0];
    const std::int32_t columns = anchor.ne[1];
    const std::int32_t rank    = down.ne[1];
    const std::int32_t G       = form.streams;
    loop_entry_stream_stats_kernel<<<columns, kLoopColumnThreads, 0, stream>>>(
        bf16(anchor), bf16(previous), f32(state_norm), hidden, G, form.mul_ref_rms, stats);
    CUDA_CHECK(cudaGetLastError());
    // [ns; na], each stream scaled by its own inverse RMS.
    const LowRankStreamScaled input{bf16(previous), f32(state_norm), stats, bf16(anchor), f32(anchor_norm),
                                    stats + G,      hidden,          4 * G, hidden / G};
    project(input, single_down(down), 2 * hidden, columns, u, stream);
    if (form.delta_rms_match) {
        loop_stream_delta_scale_kernel<<<columns, kLoopColumnThreads, 0, stream>>>(
            u, rank, 0, rank, f32(gram), nullptr, stats + 3 * G, 4 * G, hidden, G, delta_scale);
        CUDA_CHECK(cudaGetLastError());
    }
    const LoopStreamTerms terms = stream_terms(hidden, form, delta_scale);
    auto* const target          = static_cast<__nv_bfloat16*>(out.data);
    if (wide(columns)) {
        loop_entry_stream_finalize_wide_kernel<<<wide_grid(hidden, columns), kLowRankThreads, 0, stream>>>(
            bf16(anchor), bf16(previous), f32(state_norm), stats, u, f32(up), pointers(state_gate), pointers(mix_gate),
            terms, hidden, rank, columns, target);
        CUDA_CHECK(cudaGetLastError());
        return;
    }
    with_lanes(rank, [&]<int Lanes>() {
        loop_entry_stream_finalize_kernel<Lanes><<<lane_grid(hidden, rank, columns), kLowRankThreads, 0, stream>>>(
            bf16(anchor), bf16(previous), f32(state_norm), stats, u, f32(up), pointers(state_gate), pointers(mix_gate),
            terms, hidden, rank, columns, target);
    });
    CUDA_CHECK(cudaGetLastError());
}

void loop_mix_streams_project_launch(const Tensor& previous, std::span<const LoopMixDown> mixers, std::int32_t streams,
                                     Tensor& u, Tensor& stats, cudaStream_t stream) {
    const std::int32_t hidden  = previous.ne[0];
    const std::int32_t columns = previous.ne[1];
    auto* const scale          = static_cast<float*>(stats.data);
    loop_stream_inverse_rms_kernel<<<columns, kLoopColumnThreads, 0, stream>>>(bf16(previous), hidden, streams,
                                                                              scale);
    CUDA_CHECK(cudaGetLastError());
    std::int32_t row = 0;
    for (std::size_t first = 0; first < mixers.size(); first += kLowRankTableEntries) {
        const std::size_t count = std::min<std::size_t>(kLowRankTableEntries, mixers.size() - first);
        LowRankStreamMixers input{};
        input.previous = bf16(previous);
        input.scale    = scale;
        input.hidden   = hidden;
        input.streams  = streams;
        LowRankDowns table{};
        for (std::size_t i = 0; i < count; ++i) {
            const Tensor& down = mixers[first + i].down;
            input.weight[i]    = f32(mixers[first + i].norm);
            table.data[i]      = f32(down);
            table.rank[i]      = down.ne[1];
            table.offset[i]    = table.total_rank;
            table.tile[i + 1]  = table.tile[i] + static_cast<std::int32_t>(blocks(down.ne[1], kLowRankRows));
            table.total_rank += down.ne[1];
        }
        table.count  = static_cast<std::int32_t>(count);
        table.stride = u.ne[0];
        project(input, table, hidden, columns, static_cast<float*>(u.data) + row, stream);
        row += table.total_rank;
    }
}

void loop_mix_streams_apply_launch(Tensor& x, const Tensor& u, std::int32_t rank_offset, const Tensor& up,
                                   const Tensor& gram, const LoopGateRow& kappa, const LoopGateRow& gamma,
                                   const LoopStreamForm& form, Tensor& scale, cudaStream_t stream) {
    const std::int32_t hidden  = x.ne[0];
    const std::int32_t columns = x.ne[1];
    const std::int32_t rank    = up.ne[0];
    auto* const delta_scale    = static_cast<float*>(scale.data);
    auto* const target         = static_cast<__nv_bfloat16*>(x.data);
    if (form.delta_rms_match) {
        loop_stream_delta_scale_kernel<<<columns, kLoopColumnThreads, 0, stream>>>(
            f32(u), u.ne[0], rank_offset, rank, f32(gram), target, nullptr, 0, hidden, form.streams, delta_scale);
        CUDA_CHECK(cudaGetLastError());
    }
    const LoopStreamTerms terms = stream_terms(hidden, form, delta_scale);
    if (wide(columns)) {
        loop_mix_stream_finalize_wide_kernel<<<wide_grid(hidden, columns), kLowRankThreads, 0, stream>>>(
            target, f32(u), u.ne[0], rank_offset, f32(up), pointers(kappa), pointers(gamma), terms, hidden, rank,
            columns);
        CUDA_CHECK(cudaGetLastError());
        return;
    }
    with_lanes(rank, [&]<int Lanes>() {
        loop_mix_stream_finalize_kernel<Lanes><<<lane_grid(hidden, rank, columns), kLowRankThreads, 0, stream>>>(
            target, f32(u), u.ne[0], rank_offset, f32(up), pointers(kappa), pointers(gamma), terms, hidden, rank,
            columns);
    });
    CUDA_CHECK(cudaGetLastError());
}

void loop_cd_hidden_streams_launch(Tensor& m, const Tensor& reference, const LoopLaneOmega& omega, bool rms_match,
                                   std::int32_t streams, cudaStream_t stream) {
    loop_cd_hidden_stream_kernel<<<m.ne[1], kLoopColumnThreads, 0, stream>>>(
        static_cast<__nv_bfloat16*>(m.data), bf16(reference), f32(omega.lane_omega),
        static_cast<std::int32_t>(omega.lane_omega.numel()), static_cast<const std::int32_t*>(omega.rows.data),
        omega.row_width, m.ne[0], streams, rms_match);
    CUDA_CHECK(cudaGetLastError());
}

} // namespace infernix::ops::detail
