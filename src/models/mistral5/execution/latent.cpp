#include "models/mistral5/execution/latent.h"

#include "core/layout.h"
#include "infernix/ops/projection_fp32.h"
#include "models/mistral5/execution/projection.h"

#include <algorithm>
#include <stdexcept>

namespace infernix::models::mistral5 {

std::size_t latent_workspace_bytes(const LatentOperands& p, int max_columns) {
    if (max_columns < 1 || p.down.n != 768 || p.down.k != 3072 || p.up.n != 3072 || p.up.k != 768) {
        throw std::invalid_argument("Mistral 5 latent dimensions");
    }
    const auto scratch = [&](const Weight& w) {
        return projection_scratch(w, max_columns, p.policy, p.lossless);
    };
    WorkspaceLayoutBuilder plan;
    {
        auto scope = plan.scope();
        (void)plan.alloc(DType::FP32, {512, max_columns});
        if (p.lossless) { (void)plan.alloc_bytes(scratch(p.router)); }
        if (p.lora && p.lora->router.count) { (void)plan.alloc_bytes(lora_workspace_bytes(p.lora->router, max_columns, false)); }
    }
    auto down = scratch(p.down);
    if (p.lora) { down = std::max(down, lora_workspace_bytes(p.lora->latent_down, max_columns, p.lossless)); }
    if (down) {
        auto scope = plan.scope();
        (void)plan.alloc_bytes(down);
    }
    (void)plan.alloc(DType::BF16, {768, max_columns});
    auto up = scratch(p.up);
    if (p.lora) { up = std::max(up, lora_workspace_bytes(p.lora->latent_up, max_columns, p.lossless)); }
    if (up) { (void)plan.alloc_bytes(up); }
    return plan.peak_bytes();
}

void latent_route(const LatentOperands& p, const Tensor& shortcut, ops::MoeRouting& routing,
                  Tensor& input, WorkspaceArena& work, cudaStream_t stream) {
    {
        auto frame = work.scope();
        auto logits = work.alloc(DType::FP32, {512, shortcut.ne[1]});
        if (p.lossless) {
            project_columns(shortcut, p.router, logits, shortcut.ne[1], p.policy, true, work, stream);
            ops::lossless_moe_route_sigmoid(logits, p.bias, p.scale, routing, stream);
        } else {
            const Tensor router(const_cast<void*>(p.router.qdata), DType::BF16, {3072, 512});
            const Tensor* rows[] = {&router};
            ops::projection_fp32(shortcut, rows, logits, stream);
            adapt_projection(p.lora, &LoraLayer::router, shortcut, logits, shortcut.ne[1], false, work, stream);
            ops::moe_route_sigmoid(logits, p.bias, p.scale, routing, stream);
        }
    }
    project_columns(shortcut, p.down, input, shortcut.ne[1], p.policy, p.lossless, work, stream);
    adapt_projection(p.lora, &LoraLayer::latent_down, shortcut, input, shortcut.ne[1], p.lossless, work, stream);
}

void latent_output(const LatentOperands& p, const Tensor& results, const ops::MoeRouting& routing,
                   Tensor& out, WorkspaceArena& work, cudaStream_t stream) {
    auto frame = work.scope();
    auto reduced = work.alloc(DType::BF16, {768, out.ne[1]});
    if (p.lossless) { ops::lossless_latent_combine_norm(results, routing, p.norm, reduced, stream); }
    else { ops::latent_combine_norm(results, routing, p.norm, reduced, stream); }
    project_columns(reduced, p.up, out, out.ne[1], p.policy, p.lossless, work, stream);
    adapt_projection(p.lora, &LoraLayer::latent_up, reduced, out, out.ne[1], p.lossless, work, stream);
}

} // namespace infernix::models::mistral5
