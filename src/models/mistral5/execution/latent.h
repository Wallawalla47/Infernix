#pragma once

#include "infernix/ops/latent_moe.h"
#include "infernix/ops/linear.h"

namespace infernix::models::mistral5 {

struct LoraLayer;

struct LatentOperands {
    Weight router;
    Tensor bias, norm;
    Weight down, up;
    float scale;
    ops::LinearPolicy policy = ops::LinearPolicy::A16Only;
    bool lossless = false;
    const LoraLayer* lora = nullptr;
};

// One workspace, reused across dispatch. Caller owns the routing buffers,
// [768,T] expert input and [768,10*T] BF16 slot results.
[[nodiscard]] std::size_t latent_workspace_bytes(const LatentOperands& p, int max_columns);

void latent_route(const LatentOperands& p, const Tensor& shortcut, ops::MoeRouting& routing,
                  Tensor& input, WorkspaceArena& work, cudaStream_t stream);

void latent_output(const LatentOperands& p, const Tensor& results, const ops::MoeRouting& routing,
                   Tensor& out, WorkspaceArena& work, cudaStream_t stream);

} // namespace infernix::models::mistral5
