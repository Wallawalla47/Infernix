// The FP8 A8 linear-add's K 6144 launches over BF16 row words (fp8_linear_add_a8.cuh).
#include "ops/linear_add/fp8/fp8_linear_add_a8.cuh"

namespace infernix::ops::detail {

void fp8_linear_add_a8_k6144(const Tensor& x, const Fp8A8OperandsT<__nv_bfloat16>& operands, const Weight& weight,
                             Tensor& residual, Fp8A8Workspace workspace, cudaStream_t stream, const LoraAddend* lora) {
    launch_problem<6144>(x, operands, weight, residual, workspace, stream, lora);
}

} // namespace infernix::ops::detail
