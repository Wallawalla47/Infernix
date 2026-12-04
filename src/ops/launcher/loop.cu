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

// Output rows one expansion block covers at this width.
int expansion_rows(std::int32_t rank, std::int32_t columns) {
    return wide(columns) ? kWideExpandRows : kLowRankThreads / lanes(rank);
}

} // namespace

void lowrank_project_launch(const Tensor& x, std::span<const Tensor> downs, Tensor& u,
                            cudaStream_t stream) {
    LowRankDowns table{};
    for (std::size_t i = 0; i < downs.size(); ++i) {
        table.data[i]     = f32(downs[i]);
        table.rank[i]     = downs[i].ne[1];
        table.offset[i]   = table.total_rank;
        table.tile[i + 1] = table.tile[i] + static_cast<std::int32_t>(blocks(downs[i].ne[1], kLowRankRows));
        table.total_rank += downs[i].ne[1];
    }
    table.count               = static_cast<std::int32_t>(downs.size());
    table.stride              = table.total_rank;
    const std::int32_t inputs = x.ne[0];
    project(LowRankPlain{bf16(x), inputs}, table, inputs, x.ne[1], static_cast<float*>(u.data),
            stream);
}

void lowrank_expand_add_launch(const Tensor& u, std::span<const LowRankExpansion> expansions,
                               cudaStream_t stream) {
    const std::int32_t rank    = expansions.front().up.ne[0];
    const std::int32_t columns = expansions.front().destination->ne[1];
    const bool fp32            = expansions.front().destination->dtype == DType::FP32;
    const std::int64_t element = fp32 ? 4 : 2;
    LowRankExpansions table{};
    for (std::size_t i = 0; i < expansions.size(); ++i) {
        const LowRankExpansion& e = expansions[i];
        table.up[i]               = f32(e.up);
        table.pass[i]             = f32(e.gate.pass);
        table.remaining[i]        = f32(e.gate.remaining);
        table.scale[i]            = e.gate.scale;
        table.offset[i]           = e.rank_offset;
        table.outputs[i]          = e.up.ne[1];
        table.stride[i]           = e.destination->nb[1] / element;
        table.destination[i]      = e.destination->data;
        table.first_block[i + 1] =
            table.first_block[i] +
            static_cast<std::int32_t>(blocks(e.up.ne[1], expansion_rows(rank, columns)));
    }
    table.count     = static_cast<std::int32_t>(expansions.size());
    const auto launch = [&]<class Out>() {
        if (wide(columns)) {
            const dim3 grid(static_cast<unsigned int>(table.first_block[table.count]),
                            blocks(columns, kWideExpandColumns));
            lowrank_expand_add_wide_kernel<Out>
                <<<grid, kLowRankThreads, 0, stream>>>(f32(u), u.ne[0], table, rank, columns);
            return;
        }
        const dim3 grid(static_cast<unsigned int>(table.first_block[table.count]),
                        blocks(columns, kLoopExpandColumns));
        with_lanes(rank, [&]<int Lanes>() {
            lowrank_expand_add_kernel<Lanes, Out>
                <<<grid, kLowRankThreads, 0, stream>>>(f32(u), u.ne[0], table, rank, columns);
        });
    };
    if (fp32) {
        launch.template operator()<float>();
    } else {
        launch.template operator()<__nv_bfloat16>();
    }
    CUDA_CHECK(cudaGetLastError());
}

void lowrank_gdn_gating_launch(const Tensor& a, const Tensor& b, const Tensor& u,
                               const LowRankControl& a_update, const LowRankControl& b_update,
                               const Tensor& A_log, const Tensor& dt_bias, Tensor& g,
                               Tensor& beta, cudaStream_t stream) {
    const std::int32_t heads   = g.ne[0];
    const std::int32_t columns = g.ne[1];
    LowRankControls controls{};
    const std::array<const Tensor*, 2> x{&a, &b};
    const std::array<const LowRankControl*, 2> updates{&a_update, &b_update};
    for (std::size_t role = 0; role < 2; ++role) {
        controls.x[role]         = bf16(*x[role]);
        controls.stride[role]    = x[role]->nb[1] / 2;
        controls.up[role]        = f32(updates[role]->up);
        controls.pass[role]      = f32(updates[role]->gate.pass);
        controls.remaining[role] = f32(updates[role]->gate.remaining);
        controls.scale[role]     = updates[role]->gate.scale;
        controls.offset[role]    = updates[role]->rank_offset;
    }
    // Roles [first, last] share a launch when their ranks agree; a row's lanes follow its rank, as
    // the role's own expansion takes them.
    const auto run = [&](std::int32_t first, std::int32_t last, std::int32_t rank) {
        if (wide(columns)) {
            const auto role_blocks = static_cast<std::int32_t>(blocks(heads, kWideExpandRows));
            const dim3 grid(static_cast<unsigned int>(role_blocks * (last - first + 1)),
                            blocks(columns, kWideExpandColumns));
            lowrank_gdn_gating_wide_kernel<<<grid, kLowRankThreads, 0, stream>>>(
                f32(u), u.ne[0], controls, rank, first, role_blocks, f32(A_log), f32(dt_bias),
                static_cast<float*>(g.data), static_cast<float*>(beta.data), heads, columns);
            CUDA_CHECK(cudaGetLastError());
            return;
        }
        with_lanes(rank, [&]<int Lanes>() {
            const auto role_blocks =
                static_cast<std::int32_t>(blocks(heads, kLowRankThreads / Lanes));
            const dim3 grid(static_cast<unsigned int>(role_blocks * (last - first + 1)),
                            blocks(columns, kLoopExpandColumns));
            lowrank_gdn_gating_kernel<Lanes><<<grid, kLowRankThreads, 0, stream>>>(
                f32(u), u.ne[0], controls, rank, first, role_blocks, f32(A_log), f32(dt_bias),
                static_cast<float*>(g.data), static_cast<float*>(beta.data), heads, columns);
        });
        CUDA_CHECK(cudaGetLastError());
    };
    const std::int32_t a_rank = a_update.up.data != nullptr ? a_update.up.ne[0] : 0;
    const std::int32_t b_rank = b_update.up.data != nullptr ? b_update.up.ne[0] : 0;
    if (a_rank == 0 || b_rank == 0 || a_rank == b_rank) {
        run(0, 1, std::max({a_rank, b_rank, 4}));
    } else {
        run(0, 0, a_rank);
        run(1, 1, b_rank);
    }
}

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

void loop_stack_entry_launch(const Tensor& anchor, const Tensor& previous, std::int32_t streams,
                             const Tensor& state_norm, const Tensor& anchor_norm,
                             const Tensor& down, const Tensor& up, const LoopGateRow& state_gate,
                             const LoopGateRow& mix_gate, LoopEntryScale scale, Tensor& out,
                             float* stats, float* u, cudaStream_t stream) {
    const std::int32_t width   = anchor.ne[0];
    const std::int32_t hidden  = width / streams;
    const std::int32_t columns = anchor.ne[1];
    const std::int32_t rank    = down.ne[1];
    loop_stack_entry_stats_kernel<<<columns, kLoopColumnThreads, 0, stream>>>(
        f32(anchor), f32(previous), f32(state_norm), hidden, streams,
        scale == LoopEntryScale::RmsMatch, stats);
    CUDA_CHECK(cudaGetLastError());
    // [ns; na] = [m w_s / rms_s(m); a w_a / rms_s(a)], scaled as the product reads them.
    const LowRankStack input{f32(previous), f32(state_norm), f32(anchor), f32(anchor_norm),
                             stats,         hidden,          width,       0,
                             streams,       3 * streams};
    project(input, single_down(down), 2 * width, columns, u, stream);
    auto* const o = static_cast<float*>(out.data);
    if (wide(columns)) {
        loop_stack_entry_finalize_wide_kernel<<<wide_grid(width, columns), kLowRankThreads, 0,
                                                stream>>>(
            f32(anchor), f32(previous), f32(state_norm), stats, u, f32(up), pointers(state_gate),
            pointers(mix_gate), hidden, streams, rank, columns, o);
        CUDA_CHECK(cudaGetLastError());
        return;
    }
    with_lanes(rank, [&]<int Lanes>() {
        loop_stack_entry_finalize_kernel<Lanes>
            <<<lane_grid(width, rank, columns), kLowRankThreads, 0, stream>>>(
                f32(anchor), f32(previous), f32(state_norm), stats, u, f32(up),
                pointers(state_gate), pointers(mix_gate), hidden, streams, rank, columns, o);
    });
    CUDA_CHECK(cudaGetLastError());
}

void loop_stack_mix_project_launch(const Tensor& previous, std::int32_t streams,
                                   std::span<const LoopMixDown> mixers, Tensor& u, Tensor& stats,
                                   cudaStream_t stream) {
    const std::int32_t width   = previous.ne[0];
    const std::int32_t hidden  = width / streams;
    const std::int32_t columns = previous.ne[1];
    auto* const scale          = static_cast<float*>(stats.data);
    loop_stack_inverse_rms_kernel<<<columns, kLoopColumnThreads, 0, stream>>>(
        f32(previous), hidden, streams, scale);
    CUDA_CHECK(cudaGetLastError());
    std::int32_t row = 0;
    for (std::size_t first = 0; first < mixers.size(); first += kLowRankTableEntries) {
        const std::size_t count =
            std::min<std::size_t>(kLowRankTableEntries, mixers.size() - first);
        LowRankStackMixers input{};
        input.previous = f32(previous);
        input.stats    = scale;
        input.hidden   = hidden;
        input.width    = width;
        input.streams  = streams;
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
        project(input, table, width, columns, static_cast<float*>(u.data) + row, stream);
        row += table.total_rank;
    }
}

void loop_stack_mix_apply_launch(Tensor& x, const Tensor& u, std::int32_t rank_offset,
                                 const Tensor& up, const LoopGateRow& kappa,
                                 const LoopGateRow& gamma, cudaStream_t stream) {
    const std::int32_t width   = x.ne[0];
    const std::int32_t columns = x.ne[1];
    const std::int32_t rank    = up.ne[0];
    auto* const data           = static_cast<float*>(x.data);
    if (wide(columns)) {
        loop_stack_mix_finalize_wide_kernel<<<wide_grid(width, columns), kLowRankThreads, 0,
                                              stream>>>(data, f32(u), u.ne[0], rank_offset,
                                                        f32(up), pointers(kappa), pointers(gamma),
                                                        width, rank, columns);
        CUDA_CHECK(cudaGetLastError());
        return;
    }
    with_lanes(rank, [&]<int Lanes>() {
        loop_stack_mix_finalize_kernel<Lanes>
            <<<lane_grid(width, rank, columns), kLowRankThreads, 0, stream>>>(
                data, f32(u), u.ne[0], rank_offset, f32(up), pointers(kappa), pointers(gamma),
                width, rank, columns);
    });
    CUDA_CHECK(cudaGetLastError());
}

void loop_stack_cd_hidden_launch(Tensor& m, const Tensor& reference, std::int32_t groups,
                                 const LoopLaneOmega& omega, bool rms_match, cudaStream_t stream) {
    loop_stack_cd_hidden_kernel<<<m.ne[1], kLoopColumnThreads, 0, stream>>>(
        static_cast<float*>(m.data), f32(reference), f32(omega.lane_omega),
        static_cast<std::int32_t>(omega.lane_omega.numel()),
        static_cast<const std::int32_t*>(omega.rows.data), omega.row_width, m.ne[0], groups,
        rms_match);
    CUDA_CHECK(cudaGetLastError());
}

std::size_t loop_cd_logits_partial_bytes(std::int32_t columns) {
    return static_cast<std::size_t>(columns) * kLoopCdSplits * sizeof(LoopCdTop2);
}

void loop_cd_logits_launch(Tensor& z, const Tensor& reference, const LoopLaneOmega& omega,
                           bool adaptive, std::int32_t domain, float* partial,
                           cudaStream_t stream) {
    const dim3 grid(kLoopCdSplits, static_cast<unsigned>(z.ne[1]));
    auto* stats = adaptive ? reinterpret_cast<LoopCdTop2*>(partial) : nullptr;
    if (adaptive) {
        loop_cd_stats_kernel<<<grid, kLoopCdThreads, 0, stream>>>(bf16(z), z.ne[0], domain, stats);
        CUDA_CHECK(cudaGetLastError());
    }
    loop_cd_apply_kernel<<<grid, kLoopCdThreads, 0, stream>>>(
        static_cast<__nv_bfloat16*>(z.data), bf16(reference), z.ne[0], f32(omega.lane_omega),
        static_cast<std::int32_t>(omega.lane_omega.numel()),
        static_cast<const std::int32_t*>(omega.rows.data), omega.row_width, stats);
    CUDA_CHECK(cudaGetLastError());
}

void norm_reweight_launch(const Tensor& x, const Tensor& from_weight, const Tensor& to_weight,
                          bool unit_offset, Tensor& out, cudaStream_t stream) {
    const std::int64_t count = x.numel();
    const auto grid =
        static_cast<unsigned>((count + kLoopColumnThreads - 1) / kLoopColumnThreads);
    norm_reweight_kernel<<<grid, kLoopColumnThreads, 0, stream>>>(
        bf16(x), from_weight.data, from_weight.dtype == DType::BF16, to_weight.data,
        to_weight.dtype == DType::BF16, unit_offset, x.ne[0], count,
        static_cast<__nv_bfloat16*>(out.data));
    CUDA_CHECK(cudaGetLastError());
}

} // namespace infernix::ops::detail
