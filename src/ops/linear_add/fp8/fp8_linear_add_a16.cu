#include "ops/linear/fp8/fp8_instances.cuh"
#include "ops/linear/fp8/fp8_template_launch.cuh"
#include "core/weight.h"
#include "ops/linear_add/fp8/fp8_linear_add_plan.h"

#include "core/device.h"
#include "ops/linear/fp8/fp8_schedule.cuh"
#include "ops/linear/common/epilogue.cuh"
#include "ops/linear/fp8/fp8_a16_simt.cuh"
#include "ops/linear/fp8/fp8_a16_ring_mma.cuh"
#include "ops/linear/fp8/fp8_a16_tma_mma.cuh"
#include "ops/lora/lora_device.cuh"

#include <stdexcept>

namespace infernix::ops::detail {
// `operands`: the weight's BF16 or (K 6144: fp8_e4m3fn_row_f32, NVIDIA's QAD 27B) FP32 row words.
template <int K, class Operands>
void launch_matrix(const Tensor& x, const Operands& operands, const Weight& weight, Tensor& residual,
                   cudaStream_t stream, const LoraAddend* lora) {
    auto* data          = static_cast<__nv_bfloat16*>(residual.data);
    const LinearBf16Output output{data, weight.n};
    with_lora_epilogue(lora, LinearResidualAddEpilogue{{data, weight.n}}, [&](auto epilogue) {
    // The short-K residual projection retains its lower-latency SIMT decode capacities.
    if constexpr (K == 6144) {
        if (x.ne[1] <= 4) {
            const auto tiny = [&]<int Tokens>() {
                using Schedule =
                    Fp8A16SimtSchedule<8, 1, 16, Tokens, 1, Fp8SimtActivationAccess::TokenPacked,
                                       Fp8CodeCache::Default, 1, Fp8SimtBlockOrder::RowsContiguous,
                                       1>;
                launch_fp8_a16_simt<Fp8ScheduleInstance<Schedule, K, Tokens, true>>(
                    operands, output, epilogue, stream, {}, pdl::Dependency::Programmatic);
            };
            if (x.ne[1] == 2) return tiny.template operator()<2>();
            if (x.ne[1] == 3) return tiny.template operator()<3>();
            return tiny.template operator()<4>();
        }
    }
    const auto sliced = [&]<int T, int W, int Stages>() {
        launch_fp8_a16_sliced_k_mma<Fp8ScheduleInstance<Fp8SlicedInstance<T, W, Stages>, K>>(
            operands, output, epilogue, stream);
    };
    if constexpr (K == 17408) {
        if (x.ne[1] <= 8) return sliced.template operator()<8, 8, 2>();
    }
    if (x.ne[1] <= 16) return sliced.template operator()<16, 8, 2>();
    if constexpr (K == 6144) {
        // Two rows of tiles over one copy of the activations: 25.3 and 27.2 us at 24 and 32 columns, the ring below 31 at 32 (cold L2,
        // RTX 5090, 22 December 2026).
        if (x.ne[1] <= 32) {
            return launch_fp8_a16_sliced_k_mma<Fp8ScheduleInstance<Fp8SlicedRowsInstance<32, 4, 2, 2, 2>, K>>(operands, output, epilogue, stream);
        }
    }
    // Wider verification rows stream both operands through the ring GEMM's consumers. 32-column tiles keep every
    // SM busy through 192 columns, where the stream rather than BF16 Tensor Core work sets the time; the
    // 64-column tile then holds the Tensor Core limit beyond 192, except where its tile count
    // would add a wave (257..384 columns). Up to 64 columns the cp.async producer stages the tiles; beyond, the
    // fenced TMA producer (the same consumers and bits), which measured 5-9 % faster from 96 columns at K 17408
    // and 4-8 % from 192 at K 6144 (equal at 96-128), and 11-17 % slower at K 6144 up to 64 (fp8_linear_add_bench,
    // RTX 5090, 2026-10-25; the cp.async producer of 9497bc13 had cost 6-11 % at those widths, candidates CF-05).
    const auto ring = [&]<class Schedule>() {
        launch_fp8_a16_ring_mma<Fp8ScheduleInstance<Schedule, K>>(operands, output, epilogue,
                                                                 stream);
    };
    const auto tma = [&]<class Schedule>() {
        launch_fp8_a16_tma_mma<Fp8ScheduleInstance<Schedule, K>>(operands, output, epilogue, stream);
    };
    const int tokens = x.ne[1];
    if (tokens <= 64) return ring.template operator()<Fp8A16RingT32R64>();
    if (tokens <= 128 || (tokens > 256 && tokens <= 384))
        return tma.template operator()<Fp8A16RingT32R128>();
    if (tokens <= 192) return tma.template operator()<Fp8A16RingT32R64S3>();
    tma.template operator()<Fp8A16RingT64R128>();
    });
}

void fp8_linear_add_invariant_launch(const Tensor& x, const Weight& weight, Tensor& residual,
                                     cudaStream_t stream, const LoraAddend* lora) {
    // The tiles run 8 K-warps over the same K slices and reduce them in the same order, whatever their rows, and the
    // MMA's columns are independent; past 16 columns two rows of tiles share a block's activations, 32 columns a slice.
    auto* data          = static_cast<__nv_bfloat16*>(residual.data);
    const LinearBf16Output output{data, weight.n};
    if (weight.k != 6144 && weight.k != 17408) {
        throw std::invalid_argument("fp8 linear_add: unsupported column-invariant problem");
    }
    with_lora_epilogue(lora, LinearResidualAddEpilogue{{data, weight.n}}, [&](auto epilogue) {
    const auto launch = [&]<int K>(const auto& operands) {
        if (x.ne[1] <= 8)
            return launch_fp8_a16_sliced_k_mma<Fp8ScheduleInstance<Fp8SlicedInstance<8, 8, 2>, K>>(
                operands, output, epilogue, stream);
        if (x.ne[1] <= 16)
            return launch_fp8_a16_sliced_k_mma<
                Fp8ScheduleInstance<Fp8SlicedInstance<16, 8, 2>, K>>(operands, output, epilogue,
                                                                    stream);
        if (x.ne[1] <= 24)
            return launch_fp8_a16_sliced_k_mma<Fp8ScheduleInstance<Fp8SlicedRowsInstance<24, 8, 2, 2, 1>, K>>(operands, output, epilogue, stream);
        launch_fp8_a16_sliced_k_mma<Fp8ScheduleInstance<Fp8SlicedRowsInstance<32, 8, 2, 2, 1>, K>>(operands, output, epilogue, stream);
    };
    if (weight.k == 6144) {
        return with_fp8_a16_operands(
            x, weight, [&](const auto& operands) { launch.template operator()<6144>(operands); });
    }
    launch.template operator()<17408>(fp8_a16_operands(x, weight));
    });
}

void fp8_linear_add_matrix_launch(const Tensor& x, const Weight& weight, Tensor& residual,
                                  cudaStream_t stream, const LoraAddend* lora) {
    if (weight.k == 6144) {
        with_fp8_a16_operands(x, weight, [&](const auto& operands) {
            launch_matrix<6144>(x, operands, weight, residual, stream, lora);
        });
    } else {
        launch_matrix<17408>(x, fp8_a16_operands(x, weight), weight, residual, stream, lora);
    }
}
} // namespace infernix::ops::detail
