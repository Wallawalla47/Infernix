#pragma once

#include "infernix/ops/linear.h"

namespace infernix::models::mistral5 {

struct LoraLayer;

struct FfnOperands {
    Weight up, down;
    ops::LinearPolicy policy = ops::LinearPolicy::A16Only;
    bool lossless = false;
    bool mxfp8_inputs = false;
    bool prompt = false; // set by the call, not the load
    bool bf16_mma = false; // likewise, BF16 prompt tiles
    ops::LinearRoutes routes = ops::LinearRoutes::Exact; // prompt calls' Q8 route, set by the call
    const LoraLayer* lora = nullptr;
};

[[nodiscard]] std::size_t ffn_workspace_bytes(const FfnOperands& p, int max_columns);

// The dense FFN or the shared branch of a shortcut MoE, disjoint BF16
// [3072,T] input and output. The boundary combines any routed result.
void ffn(const FfnOperands& p, const Tensor& x, Tensor& out, WorkspaceArena& work, cudaStream_t stream);

} // namespace infernix::models::mistral5
