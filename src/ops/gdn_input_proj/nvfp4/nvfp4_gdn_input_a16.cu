#include "ops/gdn_input_proj/nvfp4/nvfp4_gdn_input_plan.h"
#include "ops/linear/nvfp4/nvfp4_a16_slice_ring_mma.cuh"
#include "ops/linear/nvfp4/nvfp4_template_launch.cuh"
#include "ops/linear/nvfp4/nvfp4_instances.cuh"
#include "ops/gdn_input_proj/nvfp4/nvfp4_gdn_input_output.cuh"
#include "ops/lora/lora_device.cuh"

namespace infernix::ops::detail {
namespace {
// [16384, 5120], us at 16, 24, 32 and 64 columns by itself with cold weights (RTX 5090, 22 December 2026): one row tile a block took
// 47.7, 71.1 and 84.2 and the 64-row tile 92.8; these take 37.5, 50.0, 52.0 (61.4 in the invariant order) and 79.7. In the 27B's
// rounds: 34.5 against 40.3 at 16 columns, and nothing between the forms at 8.
using Tile8  = Nvfp4SlicedInstance<8, 8, 2>;
using Tile16 = Nvfp4SlicedRowsInstance<16, 8, 2, 4, 1, 3>;
using Tile24 = Nvfp4SlicedRowsInstance<24, 8, 2, 4, 1>;
using Tile32 = Nvfp4SlicedRowsInstance<32, 2, 2, 4, 2, 4>;
using Ring64 = Nvfp4A16SliceRingSchedule<8, 128, 64, 8, 2, 6, 1>;
} // namespace

void nvfp4_gdn_input_invariant_launch(const Tensor& x, const Weight& weight, Tensor& qkv,
                                      Tensor& z, cudaStream_t stream, const LoraAddend* lora) {
    // The tiles run 8 K-warps over the same K slices and reduce them in the same order, whatever their rows, and the ring takes
    // the same slices in turn (nvfp4_a16_slice_ring_mma.cuh); the MMA's columns are independent.
    const auto p      = nvfp4_a16_operands(x, weight);
    const auto output = Nvfp4GdnInputOutput{static_cast<__nv_bfloat16*>(qkv.data),
                                            static_cast<__nv_bfloat16*>(z.data)};
    with_lora_epilogue(lora, LinearIdentityEpilogue{}, [&](auto epilogue) {
        if (x.ne[1] <= 8) { return launch_nvfp4_a16_sliced_k_mma<Nvfp4ScheduleInstance<Tile8, 5120>>(p, output, epilogue, stream); }
        if (x.ne[1] <= 16) { return launch_nvfp4_a16_sliced_k_mma<Nvfp4ScheduleInstance<Tile16, 5120>>(p, output, epilogue, stream); }
        if (x.ne[1] <= 24) { return launch_nvfp4_a16_sliced_k_mma<Nvfp4ScheduleInstance<Tile24, 5120>>(p, output, epilogue, stream); }
        if (x.ne[1] <= 32) {
            return launch_nvfp4_a16_slice_ring_mma<Nvfp4ScheduleInstance<Nvfp4A16SliceRingSchedule<8, 32, 32, 2, 2, 4, 2>, 5120>>(
                p, output, epilogue, stream);
        }
        launch_nvfp4_a16_slice_ring_mma<Nvfp4ScheduleInstance<Ring64, 5120>>(p, output, epilogue, stream);
    });
}

void nvfp4_gdn_input_a16_launch(const Tensor& x, const Weight& weight, Tensor& qkv, Tensor& z,
                                cudaStream_t stream, const LoraAddend* lora) {
    const int tokens = x.ne[1];
    if (tokens == 1) {
        nvfp4_gdn_input_decode_launch(x, weight, qkv, z, stream, lora);
        return;
    }
    if (tokens <= 2) {
        nvfp4_gdn_input_small_t_launch(x, weight, qkv, z, stream, lora);
        return;
    }
    const auto p      = nvfp4_a16_operands(x, weight);
    const auto output = Nvfp4GdnInputOutput{static_cast<__nv_bfloat16*>(qkv.data),
                                            static_cast<__nv_bfloat16*>(z.data)};
    // The MMA tiles take launch_nvfp4_a16_mma_any: their adapter instances are compiled in a unit of their own
    // (nvfp4_gdn_input_a16_mma_lora.cu), so this unit's no-adapter tiles compile as they did without them.
    with_lora_epilogue(lora, LinearIdentityEpilogue{}, [&](auto epilogue) {
        if (tokens <= 8) { return launch_nvfp4_a16_sliced_k_mma<Nvfp4ScheduleInstance<Tile8, 5120>>(p, output, epilogue, stream); }
        if (tokens <= 16) { return launch_nvfp4_a16_sliced_k_mma<Nvfp4ScheduleInstance<Tile16, 5120>>(p, output, epilogue, stream); }
        if (tokens <= 24) { return launch_nvfp4_a16_sliced_k_mma<Nvfp4ScheduleInstance<Tile24, 5120>>(p, output, epilogue, stream); }
        if (tokens <= 32) { return launch_nvfp4_a16_sliced_k_mma<Nvfp4ScheduleInstance<Tile32, 5120>>(p, output, epilogue, stream); }
        if (tokens <= 64) { return launch_nvfp4_a16_slice_ring_mma<Nvfp4ScheduleInstance<Ring64, 5120>>(p, output, epilogue, stream); }
        if (tokens <= 96) {
            launch_nvfp4_a16_mma_any<
                Nvfp4ScheduleInstance<Nvfp4A16MmaSchedule<64, 96, 128, 64, 16, 1, 2>, 5120>>(
                p, output, epilogue, stream);
            return;
        }
        launch_nvfp4_a16_mma_any<
            Nvfp4ScheduleInstance<Nvfp4A16MmaSchedule<64, 128, 64, 64, 16, 2, 2>, 5120>>(
            p, output, epilogue, stream);
    });
}
} // namespace infernix::ops::detail
