#include "models/mistral5/execution/ffn.h"

#include "core/layout.h"
#include "infernix/ops/clamped_relu2.h"
#include "models/mistral5/execution/projection.h"

#include <algorithm>
#include <stdexcept>

namespace infernix::models::mistral5 {
namespace {

void check(const FfnOperands& p, int n) {
    if (n < 1 || (p.up.n != 4096 && p.up.n != 12288) || p.up.k != 3072 ||
        p.down.n != 3072 || p.down.k != p.up.n) {
        throw std::invalid_argument("Mistral 5 FFN dimensions");
    }
}

} // namespace

std::size_t ffn_workspace_bytes(const FfnOperands& p, int max_columns) {
    check(p, max_columns);
    WorkspaceLayoutBuilder plan;
    (void)plan.alloc(DType::BF16, {p.up.n, max_columns});
    const auto size = [&](const Weight& w) {
        return projection_scratch(w, max_columns, call_policy(w, p.policy, p.prompt, p.bf16_mma), p.lossless, p.mxfp8_inputs,
                                  p.routes);
    };
    auto bytes = std::max(size(p.up), size(p.down));
    if (p.lora) {
        bytes = std::max({bytes, lora_workspace_bytes(p.lora->ffn_up, max_columns, p.lossless),
                          lora_workspace_bytes(p.lora->ffn_down, max_columns, p.lossless)});
    }
    if (bytes) { (void)plan.alloc_bytes(bytes); }
    return plan.peak_bytes();
}

void ffn(const FfnOperands& p, const Tensor& x, Tensor& out, WorkspaceArena& work, cudaStream_t stream) {
    check(p, x.ne[1]);
    auto frame = work.scope();
    Tensor h = work.alloc(DType::BF16, {p.up.n, x.ne[1]});
    project_columns(x, p.up, h, x.ne[1], call_policy(p.up, p.policy, p.prompt, p.bf16_mma), p.lossless, work, stream,
                    p.mxfp8_inputs, p.routes);
    adapt_projection(p.lora, &LoraLayer::ffn_up, x, h, x.ne[1], p.lossless, work, stream);
    if (p.lossless) { ops::lossless_clamped_relu2(h, stream); }
    else { ops::clamped_relu2(h, stream); }
    project_columns(h, p.down, out, x.ne[1], call_policy(p.down, p.policy, p.prompt, p.bf16_mma), p.lossless, work, stream,
                    p.mxfp8_inputs, p.routes);
    adapt_projection(p.lora, &LoraLayer::ffn_down, h, out, x.ne[1], p.lossless, work, stream);
}

} // namespace infernix::models::mistral5
