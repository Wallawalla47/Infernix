#include "ops/linear/fp8/fp8_template_launch.cuh"
#include "core/weight.h"
#include "ops/gdn_input_proj/fp8/fp8_gdn_input_plan.h"

#include "core/device.h"
#include "ops/gdn_input_proj/fp8/fp8_gdn_input_output.cuh"
#include "ops/linear/fp8/fp8_schedule.cuh"
#include "ops/linear/fp8/fp8_a16_simt.cuh"
#include "ops/linear/fp8/fp8_a16_sliced_k_mma.cuh"
#include "ops/linear/fp8/fp8_a16_mma.cuh"
#include "ops/linear/fp8/fp8_a16_ring_mma.cuh"
#include "ops/linear/fp8/fp8_instances.cuh"
#include "ops/lora/lora_device.cuh"

namespace infernix::ops::detail {
namespace {

using Geometry = Fp8N16384K5120;

// The ring keeps three K tiles of 64 or 128 rows on their way while it computes one. Cold L2, us at 24, 32, 64, 96 and 128 columns (RTX
// 5090, 22 December 2026): 56, 56, 72, 109 and 138, where the sliced-K tiles of 16 rows took 66 and 71 and the 32-row tile 110 at 64.
template <class Schedule>
void launch_ring(const Tensor& x, const Weight& weight, Tensor& qkv, Tensor& z, cudaStream_t stream, const LoraAddend* lora) {
    const Fp8GdnInputOutput output{static_cast<__nv_bfloat16*>(qkv.data), static_cast<__nv_bfloat16*>(z.data)};
    with_lora_epilogue(lora, LinearIdentityEpilogue{}, [&](auto epilogue) {
        with_fp8_a16_operands(x, weight, [&](const auto& operands) {
            launch_fp8_a16_ring_mma<Fp8ScheduleInstance<Schedule, Geometry::kInputRows>>(operands, output, epilogue, stream);
        });
    });
}

template <class Schedule>
void launch_gemm(const Tensor& x, const Weight& weight, Tensor& qkv, Tensor& z,
                 cudaStream_t stream, const LoraAddend* lora) {
    static_assert(10240 % Schedule::kBlockRows == 0);
    static_assert(6144 % Schedule::kBlockRows == 0);
    static_assert(Schedule::kSharedBytes <= 48 * 1024);
    const Fp8GdnInputOutput output{static_cast<__nv_bfloat16*>(qkv.data),
                                   static_cast<__nv_bfloat16*>(z.data)};
    with_lora_epilogue(lora, LinearIdentityEpilogue{}, [&](auto epilogue) {
        with_fp8_a16_operands(x, weight, [&](const auto& operands) {
            launch_fp8_a16_mma<Fp8ScheduleInstance<Schedule, Geometry::kInputRows>>(operands, output, epilogue,
                                                                                   stream);
        });
    });
}

} // namespace

void fp8_gdn_input_n16384_invariant_launch(const Tensor& x, const Weight& weight, Tensor& qkv,
                                           Tensor& z, cudaStream_t stream, const LoraAddend* lora) {
    // The tiles run 4 K-warps over the same K slices and reduce them in the same order, whatever their rows, and the
    // MMA's columns are independent; past 16 columns two rows of tiles share a block's activations, 32 columns a slice.
    const Fp8GdnInputOutput output{static_cast<__nv_bfloat16*>(qkv.data),
                                   static_cast<__nv_bfloat16*>(z.data)};
    with_lora_epilogue(lora, LinearIdentityEpilogue{}, [&](auto epilogue) {
        const auto launch = [&]<class Tile>() {
            with_fp8_a16_operands(x, weight, [&](const auto& operands) {
                launch_fp8_a16_sliced_k_mma<
                    Fp8ScheduleInstance<Tile, Geometry::kInputRows>>(
                    operands, output, epilogue, stream);
            });
        };
        if (x.ne[1] <= 8) return launch.template operator()<Fp8SlicedInstance<8, 4, 1>>();
        if (x.ne[1] <= 16) return launch.template operator()<Fp8SlicedInstance<16, 4, 1>>();
        if (x.ne[1] <= 24) return launch.template operator()<Fp8SlicedRowsInstance<24, 4, 2, 2, 2>>();
        launch.template operator()<Fp8SlicedRowsInstance<32, 4, 2, 2, 2>>();
    });
}

void fp8_gdn_input_matrix_launch(const Tensor& x, const Weight& weight, Tensor& qkv, Tensor& z,
                                 cudaStream_t stream, const LoraAddend* lora) {
    // CTA-local K reduction through16, then bounded A16-only matrix tiles.
    const int columns = x.ne[1];
    if (columns <= 4) {
        using Schedule =
            Fp8A16SimtSchedule<8, 2, 16, 4, 1, Fp8SimtActivationAccess::SharedPhase,
                               Fp8CodeCache::Default, 1, Fp8SimtBlockOrder::RowsContiguous, 1>;
        const Fp8GdnInputOutput output{static_cast<__nv_bfloat16*>(qkv.data),
                                       static_cast<__nv_bfloat16*>(z.data)};
        return with_lora_epilogue(lora, LinearIdentityEpilogue{}, [&](auto epilogue) {
            with_fp8_a16_operands(x, weight, [&](const auto& operands) {
                launch_fp8_a16_simt<Fp8ScheduleInstance<Schedule, 5120, 4>>(operands, output, epilogue, stream);
            });
        });
    }
    if (columns <= 16) {
        using Schedule = Fp8A16SlicedKMmaSchedule<4, 16, 7, Cache::ca, Cache::cg,
                                                  Fp8ActivationStage::PaddedZero, 1>;
        const Fp8GdnInputOutput output{static_cast<__nv_bfloat16*>(qkv.data),
                                       static_cast<__nv_bfloat16*>(z.data)};
        return with_lora_epilogue(lora, LinearIdentityEpilogue{}, [&](auto epilogue) {
            with_fp8_a16_operands(x, weight, [&](const auto& operands) {
                launch_fp8_a16_sliced_k_mma<Fp8ScheduleInstance<Schedule, 5120>>(operands, output, epilogue, stream);
            });
        });
    }
    if (columns <= 32 || (columns > 64 && columns <= 96)) return launch_ring<Fp8A16RingT32R64S3>(x, weight, qkv, z, stream, lora);
    if (columns <= 128) return launch_ring<Fp8A16RingT64R128>(x, weight, qkv, z, stream, lora);
    return launch_gemm<Fp8A16MmaSchedule<64, 128, 64, 32, 16, 2, 2>>(x, weight, qkv, z, stream, lora);
}

} // namespace infernix::ops::detail
