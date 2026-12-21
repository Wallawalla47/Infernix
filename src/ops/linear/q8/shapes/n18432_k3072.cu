#include "ops/linear/q8/q8_instances.cuh"
#include "ops/linear/q8/q8_mma_launch.cuh"
#include "ops/linear/q8/q8_shapes.h"
#include "ops/linear/q8/q8_simt_launch.cuh"
#include "ops/linear/q8/q8_sliced_k_launch.cuh"

namespace infernix::ops::detail {
namespace {
// Mistral 5's GDP query/key/value/z parent (design §9.3, §9.9): q 3,072, keys 9,216 and values 4,608 rows (the
// convolution's 16,896 channels), then z 1,536. Its routes are the runtime-shape schedules (select_q8_generic's) until
// the shape's tuned entries are measured. One table for both outputs: linear's [18432,T] result, and the q/k/v rows and
// z rows written straight to their two destinations (gdn_input_proj). The output map changes only where a value is
// stored, so both give the same bits.
template <class Output>
void launch_routes(const Q8LinearOperands& operands, Output output, cudaStream_t stream) {
    const LinearIdentityEpilogue epilogue{};
    const std::int32_t tokens = operands.tokens;
    if (tokens <= 4) return launch_q8_a16_simt<q8_instances::SimtR8T4>(operands, output, epilogue, stream);
    if (tokens <= 8) return launch_q8_a16_simt<q8_instances::SimtR8T8>(operands, output, epilogue, stream);
    if (tokens <= 64) return launch_q8_a16_mma<q8_instances::MmaR32T64>(operands, output, epilogue, stream);
    if (tokens <= 96) return launch_q8_a16_mma<q8_instances::MmaR32T96>(operands, output, epilogue, stream);
    launch_q8_a16_mma<q8_instances::MmaR32T128>(operands, output, epilogue, stream);
}

// All tile widths use four identical K partitions and the same
// ordered sum of FP32 partials. Larger calls slice only the token axis.
template<int T>
using GdpTile = Q8A16SlicedKMmaSchedule<T, 4, 2, 2, Q8ScaleAccess::Shared, Cache::ca, Cache::cg,
                                       Q8ActivationStage::ActiveOnly, 3072>;

template <class Output>
void launch_invariant_routes(const Q8LinearOperands& operands, Output output, cudaStream_t stream) {
    const LinearIdentityEpilogue epilogue{};
    if (operands.tokens <= 8) return launch_q8_a16_sliced_k_mma<GdpTile<8>>(operands, output, epilogue, stream);
    if (operands.tokens <= 16) return launch_q8_a16_sliced_k_mma<GdpTile<16>>(operands, output, epilogue, stream);
    launch_q8_a16_sliced_k_mma<GdpTile<32>>(operands, output, epilogue, stream);
}

void launch_linear(const Tensor& x, const Weight& weight, Tensor& out, cudaStream_t stream) {
    launch_routes(q8_linear_operands(x, weight),
                  LinearBf16Output{static_cast<__nv_bfloat16*>(out.data), out.ne[0]}, stream);
}
} // namespace

Q8Launch select_q8_n18432_k3072(std::int32_t) { return launch_linear; }

void launch_q8_n18432_k3072_invariant(const Tensor& x, const Weight& weight, Tensor& out, cudaStream_t stream) {
    launch_invariant_routes(q8_linear_operands(x, weight),
                            LinearBf16Output{static_cast<__nv_bfloat16*>(out.data), out.ne[0]}, stream);
}

void launch_q8_n18432_k3072_split(const Tensor& x, const Weight& weight, Tensor& qkv, Tensor& z,
                                  bool column_invariant, cudaStream_t stream) {
    const LinearBf16SegmentedOutput<16896, 1536> output{
        {static_cast<__nv_bfloat16*>(qkv.data), static_cast<__nv_bfloat16*>(z.data)}};
    const Q8LinearOperands operands = q8_linear_operands(x, weight);
    if (column_invariant) {
        launch_invariant_routes(operands, output, stream);
        return;
    }
    launch_routes(operands, output, stream);
}

} // namespace infernix::ops::detail
