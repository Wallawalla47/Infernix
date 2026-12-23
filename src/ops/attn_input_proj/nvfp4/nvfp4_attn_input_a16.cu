#include "ops/attn_input_proj/nvfp4/nvfp4_attn_input_plan.h"
#include "ops/linear/nvfp4/nvfp4_a16_slice_ring_mma.cuh"
#include "ops/linear/nvfp4/nvfp4_template_launch.cuh"
#include "ops/linear/nvfp4/nvfp4_instances.cuh"
#include "ops/attn_input_proj/nvfp4/nvfp4_attn_input_output.cuh"
#include "ops/lora/lora_device.cuh"

namespace infernix::ops::detail {
namespace {
// [14336, 5120], us at 16, 24, 32, 64 and 96 columns by itself with cold weights (RTX 5090, 22 December 2026): one row tile a block
// took 43.6 and 63.1, the tiles of 32 rows by 32 and 64 columns 60.0 and 87.9; these take 35.5, 43.5 (45.7 in the invariant
// order), 47.5 (53.6), 77.9 and 89.8.
using Tile8         = Nvfp4SlicedInstance<8, 8, 2>;
using Tile16        = Nvfp4SlicedRowsInstance<16, 8, 2, 2, 1, 3>;
using Tile32        = Nvfp4SlicedRowsInstance<32, 4, 2, 2, 2>;
using InvariantTile = Nvfp4SlicedRowsInstance<24, 8, 2, 2, 1, 3>;
using Ring64        = Nvfp4A16SliceRingSchedule<8, 128, 64, 8, 2, 6, 1>;
using Ring32        = Nvfp4A16SliceRingSchedule<8, 128, 32, 8, 1, 8, 1>;
} // namespace

void nvfp4_attn_input_invariant_launch(const Tensor& x, const Weight& weight, Tensor& q,
                                       Tensor& gate, Tensor& k, Tensor& v, cudaStream_t stream,
                                       const LoraAddend* lora) {
    // The tiles run 8 K-warps over the same K slices and reduce them in the same order, whatever their rows, and the ring takes
    // the same slices in turn (nvfp4_a16_slice_ring_mma.cuh); the MMA's columns are independent.
    const auto p      = nvfp4_a16_operands(x, weight);
    const auto output = Nvfp4AttentionInputOutput{
        static_cast<__nv_bfloat16*>(q.data), static_cast<__nv_bfloat16*>(k.data),
        static_cast<__nv_bfloat16*>(gate.data), static_cast<__nv_bfloat16*>(v.data)};
    with_lora_epilogue(lora, LinearIdentityEpilogue{}, [&](auto epilogue) {
        if (x.ne[1] <= 8) { return launch_nvfp4_a16_sliced_k_mma<Nvfp4ScheduleInstance<Tile8, 5120>>(p, output, epilogue, stream); }
        if (x.ne[1] <= 16) { return launch_nvfp4_a16_sliced_k_mma<Nvfp4ScheduleInstance<Tile16, 5120>>(p, output, epilogue, stream); }
        if (x.ne[1] <= 24) {
            return launch_nvfp4_a16_sliced_k_mma<Nvfp4ScheduleInstance<InvariantTile, 5120>>(p, output, epilogue, stream);
        }
        if (x.ne[1] <= 32) {
            return launch_nvfp4_a16_slice_ring_mma<Nvfp4ScheduleInstance<Nvfp4A16SliceRingSchedule<8, 32, 32, 2, 2, 4, 2>, 5120>>(
                p, output, epilogue, stream);
        }
        if (x.ne[1] <= 64) { return launch_nvfp4_a16_slice_ring_mma<Nvfp4ScheduleInstance<Ring64, 5120>>(p, output, epilogue, stream); }
        launch_nvfp4_a16_slice_ring_mma<Nvfp4ScheduleInstance<Ring32, 5120>>(p, output, epilogue, stream);
    });
}

void nvfp4_attn_input_a16_launch(const Tensor& x, const Weight& weight, Tensor& q, Tensor& gate,
                                 Tensor& k, Tensor& v, cudaStream_t stream, const LoraAddend* lora) {
    const int tokens = x.ne[1];
    if (tokens == 1) {
        nvfp4_attn_input_decode_launch(x, weight, q, gate, k, v, stream, lora);
        return;
    }
    if (tokens <= 2) {
        nvfp4_attn_input_small_t_launch(x, weight, q, gate, k, v, stream, lora);
        return;
    }
    const auto p      = nvfp4_a16_operands(x, weight);
    const auto output = Nvfp4AttentionInputOutput{
        static_cast<__nv_bfloat16*>(q.data), static_cast<__nv_bfloat16*>(k.data),
        static_cast<__nv_bfloat16*>(gate.data), static_cast<__nv_bfloat16*>(v.data)};
    with_lora_epilogue(lora, LinearIdentityEpilogue{}, [&](auto epilogue) {
        if (tokens <= 8) { return launch_nvfp4_a16_sliced_k_mma<Nvfp4ScheduleInstance<Tile8, 5120>>(p, output, epilogue, stream); }
        if (tokens <= 16) { return launch_nvfp4_a16_sliced_k_mma<Nvfp4ScheduleInstance<Tile16, 5120>>(p, output, epilogue, stream); }
        if (tokens <= 32) { return launch_nvfp4_a16_sliced_k_mma<Nvfp4ScheduleInstance<Tile32, 5120>>(p, output, epilogue, stream); }
        if (tokens <= 64) { return launch_nvfp4_a16_slice_ring_mma<Nvfp4ScheduleInstance<Ring64, 5120>>(p, output, epilogue, stream); }
        if (tokens <= 128) { return launch_nvfp4_a16_slice_ring_mma<Nvfp4ScheduleInstance<Ring32, 5120>>(p, output, epilogue, stream); }
        launch_nvfp4_a16_mma_any<Nvfp4ScheduleInstance<Nvfp4A16MmaSchedule<64, 128, 64, 64, 16, 2, 2>, 5120>>(
            p, output, epilogue, stream);
    });
}
} // namespace infernix::ops::detail
