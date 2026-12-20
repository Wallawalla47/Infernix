#include "ops/linear/q8/q8_dual_int8_ops.h"

#include "ops/linear/common/epilogue.cuh"
#include "ops/linear/common/output.cuh"
#include "ops/linear/q8/q8_dual_int8_encode.cuh"
#include "ops/linear/q8/q8_dual_int8_linear.cuh"
#include "ops/linear/q8/q8_operands.h"
#include "ops/lora/lora_device.cuh"

#include <stdexcept>

namespace infernix::ops::detail {
namespace {

void validate_problem(const Q8LinearOperands& operands, int limbs) {
    if (limbs != 1 && limbs != 2) { throw std::invalid_argument("q8-dual-int8: limbs must be 1 or 2"); }
    validate_q8_operands(operands);
    if (!q8_dual_int8_admits(operands.rows, operands.k, operands.padded_k, limbs)) {
        throw std::invalid_argument("q8-dual-int8: the problem is not admitted");
    }
}

template <class Output, class Epilogue = LinearIdentityEpilogue>
void run(const Tensor& x, const Weight& weight, Output output, int limbs, WorkspaceArena& workspace, cudaStream_t stream,
         Epilogue epilogue = {}) {
    const Q8LinearOperands operands = q8_linear_operands(x, weight);
    validate_problem(operands, limbs);
    auto scope = workspace.scope();
    const DeviceSpan span = workspace.alloc_bytes(q8_dual_int8_planes_bytes(operands.padded_k, operands.tokens, limbs));
    const Q8DualInt8Planes planes = carve_q8_dual_int8_planes(span.data, operands.padded_k, operands.tokens, limbs);
    const auto* xs = static_cast<const __nv_bfloat16*>(x.data);
    if (limbs == 2) {
        launch_q8_dual_int8_encode<2>(xs, operands.k, operands.padded_k, operands.tokens, planes, stream);
        launch_q8_dual_int8_linear<2>(operands, planes.view(), output, epilogue, stream);
    } else {
        launch_q8_dual_int8_encode<1>(xs, operands.k, operands.padded_k, operands.tokens, planes, stream);
        launch_q8_dual_int8_linear<1>(operands, planes.view(), output, epilogue, stream);
    }
}

// run() for the two-limb form only (the Qwen3.6-35B-A3B routes launch no one-limb kernel, so none is instantiated for them).
template <class Output, class Epilogue = LinearIdentityEpilogue>
void run_two_limbs(const Tensor& x, const Weight& weight, Output output, WorkspaceArena& workspace, cudaStream_t stream,
                   Epilogue epilogue = {}) {
    const Q8LinearOperands operands = q8_linear_operands(x, weight);
    validate_problem(operands, 2);
    auto scope = workspace.scope();
    const DeviceSpan span = workspace.alloc_bytes(q8_dual_int8_planes_bytes(operands.padded_k, operands.tokens, 2));
    const Q8DualInt8Planes planes = carve_q8_dual_int8_planes(span.data, operands.padded_k, operands.tokens, 2);
    launch_q8_dual_int8_encode<2>(static_cast<const __nv_bfloat16*>(x.data), operands.k, operands.padded_k, operands.tokens,
                                  planes, stream);
    launch_q8_dual_int8_linear<2>(operands, planes.view(), output, epilogue, stream);
}

// run() with the term after the rounding in the epilogue (two limbs: the ring's tiles; LoraRoundedEpilogue).
template <class Output>
void run_lora_rounded(const Tensor& x, const Weight& weight, Output output, int limbs, const LoraAddend& lora,
                      WorkspaceArena& workspace, cudaStream_t stream) {
    if (limbs != 2 || weight.n % Q8DualInt8Tile::BM != 0) {
        throw std::invalid_argument("q8-dual-int8: a LoRA term after the rounding takes two limbs and whole row tiles");
    }
    LoraRoundedEpilogue<LinearIdentityEpilogue> epilogue{};
    epilogue.lora_rounded = lora_rounded_term(lora);
    run(x, weight, output, limbs, workspace, stream, epilogue);
}

} // namespace

bool q8_dual_int8_lora_rounded_admits(std::int32_t rows, std::int32_t k, std::int32_t padded_k, int limbs) noexcept {
    return limbs == 2 && q8_dual_int8_admits(rows, k, padded_k, limbs) && rows % Q8DualInt8Tile::BM == 0;
}

void q8_dual_int8_linear_lora_rounded(const Tensor& x, const Weight& weight, Tensor& out, int limbs,
                                      const LoraAddend& lora, WorkspaceArena& workspace, cudaStream_t stream) {
    run_lora_rounded(x, weight, LinearBf16Output{static_cast<__nv_bfloat16*>(out.data), weight.n}, limbs, lora,
                     workspace, stream);
}

std::size_t q8_dual_int8_workspace_bytes(std::int32_t rows, std::int32_t k, std::int32_t padded_k, std::int32_t tokens,
                                         LinearRoutes routes) {
    const int limbs = q8_dual_int8_limbs(routes);
    if (limbs == 0 || !q8_dual_int8_admits(rows, k, padded_k, limbs)) { return 0; }
    // The arena's own alignment slack.
    return q8_dual_int8_planes_bytes(padded_k, tokens, limbs) + 256;
}

void q8_dual_int8_linear(const Tensor& x, const Weight& weight, Tensor& out, int limbs, WorkspaceArena& workspace,
                         cudaStream_t stream) {
    run(x, weight, LinearBf16Output{static_cast<__nv_bfloat16*>(out.data), weight.n}, limbs, workspace, stream);
}

void q8_dual_int8_linear_encoded(const void* planes_base, std::int32_t tokens, const Weight& weight, Tensor& out,
                                 int limbs, cudaStream_t stream) {
    // The operands' x is never read (the planes are the activations); the planes' base stands in for its checks.
    const Q8LinearOperands operands{static_cast<const __nv_bfloat16*>(planes_base),
                                    static_cast<const std::uint8_t*>(weight.qdata),
                                    static_cast<const std::uint8_t*>(weight.scales),
                                    weight.n,
                                    weight.k,
                                    tokens,
                                    weight.padded_shape[1]};
    validate_problem(operands, limbs);
    if (reinterpret_cast<std::uintptr_t>(planes_base) % 256 != 0) {
        throw std::invalid_argument("q8-dual-int8: the encoded planes must be 256-byte aligned");
    }
    const Q8DualInt8Planes planes =
        carve_q8_dual_int8_planes(const_cast<void*>(planes_base), operands.padded_k, tokens, limbs);
    const LinearBf16Output output{static_cast<__nv_bfloat16*>(out.data), weight.n};
    if (limbs == 2) {
        launch_q8_dual_int8_linear<2>(operands, planes.view(), output, LinearIdentityEpilogue{}, stream);
    } else {
        launch_q8_dual_int8_linear<1>(operands, planes.view(), output, LinearIdentityEpilogue{}, stream);
    }
}

void q8_dual_int8_linear_add_encoded(const void* planes_base, std::int32_t tokens, const Weight& weight, Tensor& residual,
                                     int limbs, cudaStream_t stream) {
    if (limbs != 2) { throw std::invalid_argument("q8-dual-int8 linear_add: two limbs only"); }
    // As q8_dual_int8_linear_encoded (the planes are the activations), with q8_dual_int8_linear_add's output and epilogue:
    // the same kernel instantiation as q8_dual_int8_linear_add's.
    const Q8LinearOperands operands{static_cast<const __nv_bfloat16*>(planes_base),
                                    static_cast<const std::uint8_t*>(weight.qdata),
                                    static_cast<const std::uint8_t*>(weight.scales),
                                    weight.n,
                                    weight.k,
                                    tokens,
                                    weight.padded_shape[1]};
    validate_problem(operands, limbs);
    if (reinterpret_cast<std::uintptr_t>(planes_base) % 256 != 0) {
        throw std::invalid_argument("q8-dual-int8: the encoded planes must be 256-byte aligned");
    }
    const Q8DualInt8Planes planes =
        carve_q8_dual_int8_planes(const_cast<void*>(planes_base), operands.padded_k, tokens, limbs);
    auto* data = static_cast<__nv_bfloat16*>(residual.data);
    launch_q8_dual_int8_linear<2>(operands, planes.view(), LinearBf16Output{data, weight.n},
                                  LinearResidualAddEpilogue{{data, weight.n, 0}}, stream);
}

void q8_dual_int8_linear_add(const Tensor& x, const Weight& weight, Tensor& residual, int limbs,
                             WorkspaceArena& workspace, cudaStream_t stream) {
    auto* data = static_cast<__nv_bfloat16*>(residual.data);
    // The epilogue reads each element's residual and the output stores it back at the same coordinate (one thread).
    if (limbs != 2) { throw std::invalid_argument("q8-dual-int8 linear_add: two limbs only"); }
    run_two_limbs(x, weight, LinearBf16Output{data, weight.n}, workspace, stream,
        LinearResidualAddEpilogue{{data, weight.n, 0}});
}

void q8_dual_int8_attn_input(const Tensor& x, const Weight& weight, Tensor& q, Tensor& gate, Tensor& k, Tensor& v,
                             int limbs, WorkspaceArena& workspace, cudaStream_t stream) {
    if (weight.n != 9216 || weight.k != 2048) {
        throw std::invalid_argument("q8-dual-int8 attention input: the [9216, 2048] parent");
    }
    // The parent's row order is q, k, gate, v (the exact route's TargetOutput).
    using Output = LinearBf16SegmentedOutput<4096, 512, 4096, 512>;
    if (limbs != 2) { throw std::invalid_argument("q8-dual-int8 attention input: two limbs only"); }
    run_two_limbs(x, weight,
        Output{{static_cast<__nv_bfloat16*>(q.data), static_cast<__nv_bfloat16*>(k.data),
                static_cast<__nv_bfloat16*>(gate.data), static_cast<__nv_bfloat16*>(v.data)}},
        workspace, stream);
}

void q8_dual_int8_gdn_input(const Tensor& x, const Weight& weight, Tensor& qkv, Tensor& z, int limbs,
                            WorkspaceArena& workspace, cudaStream_t stream, const LoraAddend* lora_rounded) {
    if (weight.n == 18432 && qkv.ne[0] == 16896 && z.ne[0] == 1536 && lora_rounded == nullptr) {
        // Mistral 5's GDP parent.
        run(x, weight, LinearBf16SegmentedOutput<16896, 1536>{{static_cast<__nv_bfloat16*>(qkv.data),
                                                               static_cast<__nv_bfloat16*>(z.data)}},
            limbs, workspace, stream);
        return;
    }
    if (weight.n != 12288 || qkv.ne[0] != 8192 || z.ne[0] != 4096) {
        throw std::invalid_argument("q8-dual-int8 GDN projection: the [12288, 2048] parent into qkv [8192] and z [4096], "
                                    "or without an adapter [18432, 3072] into [16896] and [1536]");
    }
    using Output = LinearBf16SegmentedOutput<8192, 4096>;
    const Output output{static_cast<__nv_bfloat16*>(qkv.data), static_cast<__nv_bfloat16*>(z.data)};
    if (lora_rounded != nullptr) {
        run_lora_rounded(x, weight, output, limbs, *lora_rounded, workspace, stream);
    } else {
        run(x, weight, output, limbs, workspace, stream);
    }
}

void q8_dual_int8_qsa_group(const Tensor& x, const Weight& weight, const QsaGroupParts& parts, int limbs,
                            WorkspaceArena& workspace, cudaStream_t stream) {
    if (weight.n != 9856 || weight.k != 2048) {
        throw std::invalid_argument("q8-dual-int8 QSA group: the [9856, 2048] parent");
    }
    using Output = LinearBf16SegmentedOutput<kQsaGroupRows9856[0], kQsaGroupRows9856[1], kQsaGroupRows9856[2],
                                             kQsaGroupRows9856[3], kQsaGroupRows9856[4], kQsaGroupRows9856[5]>;
    run(x, weight,
        Output{{parts.data[0], parts.data[1], parts.data[2], parts.data[3], parts.data[4], parts.data[5]}}, limbs,
        workspace, stream);
}

} // namespace infernix::ops::detail
