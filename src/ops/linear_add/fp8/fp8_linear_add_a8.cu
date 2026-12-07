// The FP8 A8 linear-add's dispatch and its K 17408 launches (fp8_linear_add_a8.cuh).
#include "ops/linear_add/fp8/fp8_linear_add_a8.cuh"

namespace infernix::ops::detail {

std::size_t fp8_linear_add_partial_capacity_bytes(std::int32_t k, std::int32_t max_tokens) {
    if (k == 6144) {
        if (max_tokens > 640) return K6144Bulk::kPartialBytes;
        return max_tokens > 192 ? K6144MidBulk::kPartialBytes : 0;
    }
    if (max_tokens > 384) return K17408Bulk::kPartialBytes;
    if (max_tokens > 256) return K17408Wide::kPartialBytes;
    if (max_tokens > 128) return K17408Mid::kPartialBytes;
    return max_tokens > 64 ? K17408Small::kPartialBytes : 0;
}

void fp8_linear_add_a8_launch(const Tensor& x, const Weight& weight, Tensor& residual,
                              WorkspaceArena& workspace, cudaStream_t stream, const LoraAddend* lora) {
    auto scope         = workspace.scope();
    const auto scratch = allocate_fp8_a8_workspace(
        workspace, x.ne[1], weight.k, fp8_linear_add_partial_capacity_bytes(weight.k, x.ne[1]));
    launch_fp8_a8_quantize(x, weight, scratch, stream);
    if (weight.k == 6144) {
        with_fp8_a8_operands(weight, scratch, x.ne[1], [&](const auto& operands) {
            fp8_linear_add_a8_k6144(x, operands, weight, residual, scratch, stream, lora);
        });
    } else {
        launch_problem<17408>(x, fp8_a8_operands(weight, scratch, x.ne[1]), weight, residual, scratch, stream,
                              lora);
    }
}
} // namespace infernix::ops::detail
