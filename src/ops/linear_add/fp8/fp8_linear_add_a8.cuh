#pragma once

// The FP8 A8 linear-add launches of fp8_linear_add_a8.cu (K 17408 and the dispatch), fp8_linear_add_a8_k6144_bf16.cu
// and fp8_linear_add_a8_k6144_f32.cu (K 6144, a row-word type each): as one unit they compiled in one 402 s job that
// ended among a clean build's last (Ninja, 2026-12-07); split, they compile in parallel. The same kernels either way.
// The epilogue stays in an unnamed namespace, so each unit has its own and its kernels' names carry that unit's file.

#include "ops/linear_add/fp8/fp8_linear_add_plan.h"
#include "ops/linear/fp8/fp8_template_launch.cuh"
#include "ops/linear/fp8/fp8_instances.cuh"
#include "ops/lora/lora_device.cuh"

namespace infernix::ops::detail {

// K 6144 with BF16 row words with per-token activation scales, or (fp8_e4m3fn_row_f32) FP32 ones with the parent's
// static input scale in every token's slot.
void fp8_linear_add_a8_k6144(const Tensor& x, const Fp8A8OperandsT<__nv_bfloat16>& operands, const Weight& weight,
                             Tensor& residual, Fp8A8Workspace workspace, cudaStream_t stream, const LoraAddend* lora);
void fp8_linear_add_a8_k6144(const Tensor& x, const Fp8A8OperandsT<float>& operands, const Weight& weight,
                             Tensor& residual, Fp8A8Workspace workspace, cudaStream_t stream, const LoraAddend* lora);

namespace {
// This Op admits dense, even-width BF16 residuals. Adjacent MMA rows share one load.
struct Fp8ResidualAddEpilogue : LinearResidualAddEpilogue {
    __device__ __forceinline__ float2 apply_row_pair(int row, int token, float2 value) const {
        const auto* pointer =
            residual.data + static_cast<std::int64_t>(token) * residual.leading_dim + row;
        const float2 add = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(pointer));
        return make_float2(value.x + add.x, value.y + add.y);
    }
};

using K6144Tma32x64  = Fp8A8TmaMmaSchedule<32, 64, 128, 1, 2, 3, 2>;
using K6144Tma64x128 = Fp8A8TmaMmaSchedule<64, 128, 128, 2, 4, 3, 1>;
using K6144MidBulk =
    Fp8A8TmaSplitKSchedule<Fp8A8TmaMmaSchedule<128, 128, 128, 2, 4, 3, 1>, 170, 4, 8>;
using K6144Bulk = Fp8A8TmaSplitKSchedule<Fp8A8TmaMmaSchedule<128, 256, 128, 2, 4, 2, 1>, 170, 4, 8>;

using K17408Tma32x64 = Fp8A8TmaMmaSchedule<32, 64, 128, 1, 2, 3, 2>;
using K17408Small =
    Fp8A8TmaSplitKSchedule<Fp8A8TmaMmaSchedule<64, 128, 128, 2, 4, 3, 1>, 170, 4, 8>;
using K17408Mid = Fp8A8TmaSplitKSchedule<Fp8A8TmaMmaSchedule<128, 128, 128, 2, 4, 3, 1>, 170, 4, 8>;
using K17408Wide =
    Fp8A8TmaSplitKSchedule<Fp8A8TmaMmaSchedule<192, 128, 128, 3, 4, 2, 1>, 170, 4, 8>;
using K17408Bulk =
    Fp8A8TmaSplitKSchedule<Fp8A8TmaMmaSchedule<128, 256, 128, 2, 4, 2, 1>, 170, 4, 8>;

// `operands`: BF16 row words with per-token activation scales, or (K 6144: fp8_e4m3fn_row_f32) FP32 ones
// with the parent's static input scale in every token's slot.
template <int K, class Operands>
void launch_problem(const Tensor& x, const Operands& operands, const Weight& weight, Tensor& residual,
                    Fp8A8Workspace workspace, cudaStream_t stream, const LoraAddend* lora) {
    auto* data = static_cast<__nv_bfloat16*>(residual.data);
    const LinearBf16Output output{data, weight.n};
    const Fp8ResidualAddEpilogue epilogue{{{data, weight.n}}};
    const auto launch   = [&]<class Schedule>() {
        using S = Fp8ScheduleInstance<Schedule, K>;
        if constexpr (S::kTmaSwizzle)
            with_lora_epilogue(lora, epilogue, [&](auto e) {
                launch_fp8_a8_tma_mma<S>(operands, output, e, stream, workspace.partials);
            });
        else
            with_lora_epilogue(lora, LinearResidualAddEpilogue{{data, weight.n}},
                               [&](auto e) { launch_fp8_a8_mma<S>(operands, output, e, stream); });
    };
    if constexpr (K == 6144) {
        if (x.ne[1] <= 64) return launch.template operator()<K6144Tma32x64>();
        if (x.ne[1] <= 128) return launch.template operator()<Fp8A8T64R64K128>();
        if (x.ne[1] <= 192) return launch.template operator()<K6144Tma64x128>();
        // The narrower row tile fills the GPU before the large-tile path reaches a full wave; from 641
        // columns the 128x256 tile's 120 CTAs take 93.5-95.5 against 97-104 us (RTX 5090, 2026-11-10). It
        // has no split-K tail there, where the narrower tile's 240 CTAs had one (641-768: those columns
        // take the unsplit K order, so their bits changed).
        if (x.ne[1] <= 640) return launch.template operator()<K6144MidBulk>();
        launch.template operator()<K6144Bulk>();
    } else {
        const int tokens = x.ne[1];
        if (tokens <= 64) return launch.template operator()<K17408Tma32x64>();
        if (tokens <= 128) return launch.template operator()<K17408Small>();
        if (tokens <= 256) return launch.template operator()<K17408Mid>();
        // Wider token tiles avoid an extra wave in the gaps between the bulk anchors.
        if (tokens <= 384 || (tokens > 512 && tokens <= 768))
            return launch.template operator()<K17408Wide>();
        launch.template operator()<K17408Bulk>();
    }
}
} // namespace
} // namespace infernix::ops::detail
