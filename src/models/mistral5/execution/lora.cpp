#include "models/mistral5/execution/lora.h"

#include "infernix/ops/lora_term_add.h"
#include "infernix/ops/lossless_lora.h"

#include <algorithm>
#include <stdexcept>

namespace infernix::models::mistral5 {

std::size_t lora_workspace_bytes(const LoraGroup& g, int columns, bool lossless) {
    if (!g.count) { return 0; }
    const int rows = g.count * g.rank;
    WorkspaceLayoutBuilder plan;
    (void)plan.alloc(lossless ? DType::FP32 : DType::BF16, {rows, columns});
    if (lossless) {
        auto bytes = ops::lossless_lora_shrink_workspace_bytes(rows, g.k, columns);
        for (int i = 0; i < g.count; ++i) {
            bytes = std::max(bytes, ops::lossless_lora_add_workspace_bytes(g.terms[i].rows, g.rank, columns));
        }
        if (bytes) { (void)plan.alloc_bytes(bytes); }
    }
    return plan.peak_bytes();
}

void add_lora(const LoraGroup& g, const Tensor& x, Tensor& y, bool lossless, WorkspaceArena& work,
              cudaStream_t stream, Tensor* gate, ops::LoraLaneMask lanes) {
    if (!g.count) { return; }
    const int columns = x.ne[1], rows = g.count * g.rank;
    if (x.ne[0] != g.k || y.ne[1] != columns || (gate && (lossless || gate->ne[1] != columns ||
        gate->dtype != y.dtype || !gate->is_contiguous())) || !y.is_contiguous()) {
        throw std::logic_error("Mistral 5 LoRA parent geometry");
    }
    auto frame = work.scope();
    auto u = work.alloc(lossless ? DType::FP32 : DType::BF16, {rows, columns});
    if (lossless) {
        ops::lossless_lora_shrink(x, g.a, rows, u, work, stream);
        for (int i = 0; i < g.count; ++i) {
            const auto& m = g.terms[i];
            ops::lossless_lora_add(y, m.first, static_cast<const float*>(m.b), m.rows, g.rank, u, i * g.rank,
                                   m.scale, work, stream);
        }
        return;
    }
    ops::lora_shrink(x, {g.a, rows, g.k, lanes, g.always}, u, stream);
    ops::LoraTermArgs args{};
    args.columns = columns;
    args.rank = g.rank;
    args.count = g.count;
    args.fp32_out = y.dtype == DType::FP32;
    for (int i = 0; i < g.count; ++i) {
        const auto& m = g.terms[i];
        const bool split = gate && m.first >= y.ne[0];
        auto& target = split ? *gate : y;
        const int begin = split ? m.first - y.ne[0] : m.first;
        if (begin + m.rows > target.ne[0]) { throw std::logic_error("Mistral 5 LoRA output range"); }
        auto& a = args.targets[i];
        a.b = static_cast<const std::uint16_t*>(m.b);
        a.u = static_cast<const std::uint16_t*>(u.data) + i * g.rank;
        a.y = static_cast<std::byte*>(target.data) + begin * target.nb[0];
        a.rows = m.rows;
        a.y_stride = target.ne[0];
        a.scale = m.scale;
        a.u_stride = rows;
    }
    ops::lora_term_add(args, stream);
}

} // namespace infernix::models::mistral5
