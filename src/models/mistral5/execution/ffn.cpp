#include "models/mistral5/execution/ffn.h"

#include "core/layout.h"
#include "infernix/ops/clamped_relu2.h"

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
        return ops::linear_workspace_capacity_bytes(w.qtype, w.n, w.k, p.policy, 1, max_columns);
    };
    const auto bytes = std::max(size(p.up), size(p.down));
    if (bytes) { (void)plan.alloc_bytes(bytes); }
    return plan.peak_bytes();
}

void ffn(const FfnOperands& p, const Tensor& x, Tensor& out, WorkspaceArena& work, cudaStream_t stream) {
    check(p, x.ne[1]);
    auto frame = work.scope();
    Tensor h = work.alloc(DType::BF16, {p.up.n, x.ne[1]});
    {
        auto temp = work.scope();
        ops::linear(x, p.up, h, p.policy, work, stream);
    }
    ops::clamped_relu2(h, stream);
    ops::linear(h, p.down, out, p.policy, work, stream);
}

} // namespace infernix::models::mistral5
