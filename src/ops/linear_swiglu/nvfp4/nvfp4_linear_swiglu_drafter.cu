// The NVFP4 gate/up [12288, 2048] -> [6144] of a DFlash2 drafter's MLP at H 2048 (Qwen4-35B-A3B's bundled drafter;
// tools/convert recipes qwen4_35b_a3b_nvfp4*), 16-bit activations: the NVFP4 linear's sliced-K and MMA tiles at
// K = 2048 with the SwiGLU epilogue, on the stacked parent (gate rows [0, I), up rows [I, 2I)), so the product is
// written once instead of a [2I] matrix and a separate SwiGLU pass. The drafter's calls are W x B columns (8 to 64 at
// its block of 8); the ladder is the [12288, 2048] NVFP4 linear's.
#include "core/weight.h"
#include "ops/linear_swiglu/nvfp4/nvfp4_linear_swiglu_plan.h"

#include "core/device.h"
#include "ops/linear/nvfp4/nvfp4_schedule.cuh"
#include "ops/linear/nvfp4/nvfp4_template_launch.cuh"
#include "ops/linear/nvfp4/nvfp4_instances.cuh"
#include "ops/linear_swiglu/nvfp4/nvfp4_linear_swiglu_epilogue.cuh"

#include <cuda_bf16.h>

namespace infernix::ops::detail {
namespace {

constexpr int kInputRows    = 2048;
constexpr int kIntermediate = 6144;

template <class Schedule>
void launch_sliced(const Nvfp4A16Operands& p, LinearBf16Output output, cudaStream_t stream) {
    launch_nvfp4_a16_sliced_k_mma<Nvfp4ScheduleInstance<Schedule, kInputRows>>(p, output, Nvfp4SwiGluEpilogue{},
                                                                               stream, Nvfp4SwiGluRows<8>{});
}

} // namespace

void nvfp4_linear_swiglu_drafter_launch(const Tensor& x, const Weight& weight, Tensor& out, cudaStream_t stream) {
    const auto p = nvfp4_a16_operands(x, weight);
    const LinearBf16Output output{static_cast<__nv_bfloat16*>(out.data), kIntermediate};
    const int tokens = x.ne[1];
    if (tokens <= 8) {
        launch_sliced<Nvfp4SlicedInstance<8, 8, 2>>(p, output, stream);
    } else if (tokens <= 16) {
        launch_sliced<Nvfp4SlicedInstance<16, 8, 2>>(p, output, stream);
    } else if (tokens <= 24) {
        launch_sliced<Nvfp4SlicedInstance<32, 8, 1>>(p, output, stream);
    } else if (tokens <= 32) {
        launch_sliced<Nvfp4SlicedInstance<32, 4, 2>>(p, output, stream);
    } else if (tokens <= 48) {
        launch_sliced<Nvfp4SlicedInstance<32, 2, 2>>(p, output, stream);
    } else if (tokens <= 64) {
        launch_sliced<Nvfp4SlicedInstance<64, 2, 2>>(p, output, stream);
    } else {
        launch_nvfp4_a16_mma_any<Nvfp4ScheduleInstance<Nvfp4A16MmaSchedule<32, 64, 128, 16, 16, 1, 3>, kInputRows>>(
            p, output, Nvfp4SwiGluEpilogue{}, stream, Nvfp4SwiGluMmaRows{});
    }
}

} // namespace infernix::ops::detail
