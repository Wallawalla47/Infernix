#include "ops/linear/q8/q8_dual_int8_ops.h"

#include "ops/linear/common/epilogue.cuh"
#include "ops/linear/common/output.cuh"
#include "ops/linear/q8/q8_dual_int8_encode.cuh"
#include "ops/linear/q8/q8_dual_int8_linear.cuh"
#include "ops/linear/q8/q8_operands.h"

#include <stdexcept>

namespace infernix::ops::detail {
namespace {

// The tile measured fastest at the admitted problems (eight consumer warps of 64 rows x 32 tokens).
using Tile = Q8DualInt8Tile64x32;

template <class Output>
void run(const Tensor& x, const Weight& weight, Output output, int limbs, WorkspaceArena& workspace, cudaStream_t stream) {
    if (limbs != 1 && limbs != 2) { throw std::invalid_argument("q8-dual-int8: limbs must be 1 or 2"); }
    const Q8LinearOperands operands = q8_linear_operands(x, weight);
    validate_q8_operands(operands);
    if (!q8_dual_int8_admits(operands.rows, operands.k, operands.padded_k)) {
        throw std::invalid_argument("q8-dual-int8: the problem is not admitted");
    }
    auto scope = workspace.scope();
    const DeviceSpan span = workspace.alloc_bytes(q8_dual_int8_planes_bytes(operands.padded_k, operands.tokens, limbs));
    const Q8DualInt8Planes planes = carve_q8_dual_int8_planes(span.data, operands.padded_k, operands.tokens, limbs);
    const auto* xs = static_cast<const __nv_bfloat16*>(x.data);
    if (limbs == 2) {
        launch_q8_dual_int8_encode<2>(xs, operands.k, operands.padded_k, operands.tokens, planes, stream);
        launch_q8_dual_int8_linear<2, Tile>(operands, planes.view(), output, LinearIdentityEpilogue{}, stream);
    } else {
        launch_q8_dual_int8_encode<1>(xs, operands.k, operands.padded_k, operands.tokens, planes, stream);
        launch_q8_dual_int8_linear<1, Tile>(operands, planes.view(), output, LinearIdentityEpilogue{}, stream);
    }
}

} // namespace

std::size_t q8_dual_int8_workspace_bytes(std::int32_t rows, std::int32_t k, std::int32_t padded_k, std::int32_t tokens,
                                         LinearRoutes routes) {
    const int limbs = q8_dual_int8_limbs(routes);
    if (limbs == 0 || !q8_dual_int8_admits(rows, k, padded_k)) { return 0; }
    // The arena's own alignment slack.
    return q8_dual_int8_planes_bytes(padded_k, tokens, limbs) + 256;
}

void q8_dual_int8_linear(const Tensor& x, const Weight& weight, Tensor& out, int limbs, WorkspaceArena& workspace,
                         cudaStream_t stream) {
    run(x, weight, LinearBf16Output{static_cast<__nv_bfloat16*>(out.data), weight.n}, limbs, workspace, stream);
}

void q8_dual_int8_gdn_input(const Tensor& x, const Weight& weight, Tensor& qkv, Tensor& z, int limbs,
                            WorkspaceArena& workspace, cudaStream_t stream) {
    if (weight.n != 12288 || qkv.ne[0] != 8192 || z.ne[0] != 4096) {
        throw std::invalid_argument("q8-dual-int8 GDN projection: the [12288, 2048] parent into qkv [8192] and z [4096]");
    }
    using Output = LinearBf16SegmentedOutput<8192, 4096>;
    run(x, weight, Output{static_cast<__nv_bfloat16*>(qkv.data), static_cast<__nv_bfloat16*>(z.data)}, limbs, workspace,
        stream);
}

} // namespace infernix::ops::detail
