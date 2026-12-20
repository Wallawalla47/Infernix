// Muse Glimmer 1.5 30B's drafter: the candidate selector's hidden projection, of 15 columns a lane.
#include "ops/linear/bf16/bf16_instances.cuh"
#include "ops/linear/bf16/bf16_shapes.h"
#include "ops/linear/bf16/bf16_launch.cuh"

namespace infernix::ops::detail {
// K slices that divide 6,656: 13 or 8 warps of 64 values (16, the 5,120 instance's, do not).
Bf16Launch select_bf16_n256_k6656(std::int32_t tokens) {
    if (tokens <= 76)
        return launch_bf16_sliced_k_mma<Bf16ScheduleInstance<Bf16A16SlicedKMmaSchedule<16, 8, 13>, 6656>,
                                        pdl::Dependency::Programmatic>;
    if (tokens <= 160)
        return launch_bf16_sliced_k_mma<Bf16ScheduleInstance<Bf16A16SlicedKMmaSchedule<16, 16, 8>, 6656>,
                                        pdl::Dependency::Programmatic>;
    return launch_bf16_mma<Bf16ScheduleInstance<Bf16A16MmaR32T32K256S3, 6656>>;
}
} // namespace infernix::ops::detail
