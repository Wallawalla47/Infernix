// Muse Glimmer 1.5's DFlash2 drafter's Q/K/V parent [6144,6656] in NVFP4: q 4096, k 1024 and v 1024 rows, 16-bit
// activations at every width (a drafter's projection changes acceptance, never output).
#include "ops/attn_input_proj/nvfp4/nvfp4_attn_input_plan.h"
#include "ops/linear/common/output.cuh"
#include "ops/linear/nvfp4/nvfp4_instances.cuh"
#include "ops/linear/nvfp4/nvfp4_template_launch.cuh"

namespace infernix::ops::detail {
void nvfp4_dflash2_attn_input_launch(const Tensor& x, const Weight& weight, Tensor& q, Tensor& k, Tensor& v,
                                     cudaStream_t stream) {
    const int tokens = x.ne[1];
    const auto p     = nvfp4_a16_operands(x, weight);
    const LinearBf16SegmentedOutput<4096, 1024, 1024> output{{static_cast<__nv_bfloat16*>(q.data),
                                                              static_cast<__nv_bfloat16*>(k.data),
                                                              static_cast<__nv_bfloat16*>(v.data)}};
    const LinearIdentityEpilogue identity{};
    if (tokens <= 8)
        return launch_nvfp4_a16_sliced_k_mma<Nvfp4ScheduleInstance<Nvfp4SlicedRowsInstance<8, 8, 2, 2, 2>, 6656>>(
            p, output, identity, stream);
    if (tokens <= 16)
        return launch_nvfp4_a16_sliced_k_mma<Nvfp4ScheduleInstance<Nvfp4SlicedRowsInstance<16, 8, 2, 4, 1>, 6656>>(
            p, output, identity, stream);
    if (tokens <= 32)
        return launch_nvfp4_a16_sliced_k_mma<Nvfp4ScheduleInstance<Nvfp4SlicedInstance<32, 4, 2>, 6656>>(
            p, output, identity, stream);
    launch_nvfp4_a16_mma<Nvfp4ScheduleInstance<Nvfp4A16MmaSchedule<32, 64, 128, 16, 16, 1, 3>, 6656>>(
        p, output, identity, stream);
}
} // namespace infernix::ops::detail
