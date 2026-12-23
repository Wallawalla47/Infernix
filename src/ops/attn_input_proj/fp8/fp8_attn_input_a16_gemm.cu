#include "ops/linear/fp8/fp8_template_launch.cuh"
#include "core/weight.h"
#include "ops/attn_input_proj/fp8/fp8_attn_input_plan.h"
#include "ops/attn_input_proj/fp8/fp8_attn_input_output.cuh"
#include "ops/linear/fp8/fp8_a16_mma.cuh"
#include "ops/linear/fp8/fp8_a16_ring_mma.cuh"
#include "ops/linear/fp8/fp8_instances.cuh"
#include "ops/linear/fp8/fp8_schedule.cuh"
#include "ops/common/token_slices.h"
#include "ops/lora/lora_device.cuh"
#include "core/device.h"

namespace infernix::ops::detail {
namespace {
// Ring: three K tiles of 64 or 128 rows on their way while it computes one (fp8_a16_ring_mma.cuh).
template <class S, bool Ring = false>
void run(const Tensor& x, const Weight& weight, Tensor& q, Tensor& gate, Tensor& k, Tensor& v,
         cudaStream_t stream, const LoraAddend* lora) {
    const Fp8AttentionInputOutput output{
        static_cast<__nv_bfloat16*>(q.data), static_cast<__nv_bfloat16*>(k.data),
        static_cast<__nv_bfloat16*>(gate.data), static_cast<__nv_bfloat16*>(v.data)};
    with_lora_epilogue(lora, LinearIdentityEpilogue{}, [&](auto epilogue) {
        with_fp8_scale_word(weight, [&]<class Scale>() {
            const auto operands = fp8_a16_operands<Scale>(x, weight);
            if constexpr (Ring) {
                launch_fp8_a16_ring_mma<Fp8ScheduleInstance<S, 5120>>(operands, output, epilogue, stream);
            } else {
                launch_fp8_a16_mma<Fp8ScheduleInstance<S, 5120>>(operands, output, epilogue, stream);
            }
        });
    });
}
} // namespace

void fp8_attn_input_a16_gemm_launch(const Tensor& x, const Weight& weight, Tensor& q, Tensor& gate,
                                    Tensor& k, Tensor& v, cudaStream_t stream, const LoraAddend* lora) {
    // Column tiles follow the measured whole-Op envelope, including the 129..160 tail. To 128 columns the ring: cold L2, us at 24, 32,
    // 64, 96 and 128 columns (RTX 5090, 22 December 2026) 50, 52, 67, 81 and 118; the sliced-K tiles of 16 rows took 57 and 66, the
    // 32-row tile 89 at 64.
    if (x.ne[1] <= 64)
        run<Fp8A16RingT32R64S3, true>(x, weight, q, gate, k, v, stream, lora);
    else if (x.ne[1] <= 128)
        run<Fp8A16RingT32R128, true>(x, weight, q, gate, k, v, stream, lora);
    else if (x.ne[1] <= 160)
        run<Fp8A16MmaSchedule<32, 80, 128, 32, 16, 1, 3>>(x, weight, q, gate, k, v, stream, lora);
    else
        run<Fp8A16MmaSchedule<64, 128, 64, 32, 16, 2, 2>>(x, weight, q, gate, k, v, stream, lora);
}
} // namespace infernix::ops::detail
