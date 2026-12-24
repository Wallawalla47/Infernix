#include "ops/sparse_moe/sparse_moe_lora.h"

#include "core/device.h"
#include "core/layout.h"
#include "infernix/ops/expert_lora.h"

#include <algorithm>
#include <stdexcept>

namespace infernix::ops::detail {
namespace {

constexpr std::int32_t kTop = 8, kScores = 257;

template <class T>
T* data_of(const Tensor& t) { return static_cast<T*>(t.data); }

} // namespace

std::size_t sparse_moe_lora_workspace_bytes(const MoeLoraTerms& lora, std::int32_t tokens, bool grouped, bool routed_q8) {
    if (!lora.any()) { return 0; }
    WorkspaceLayoutBuilder layout;
    (void)allocate_sparse_moe_lora_workspace(layout, lora, tokens, grouped, routed_q8);
    return layout.peak_bytes(1) + 256; // behind the route's own allocations, on a boundary of its own
}

MoeLoraTerms sparse_moe_lora_slice(const MoeLoraTerms& lora, std::int32_t first, std::int32_t count) {
    MoeLoraTerms out = lora;
    if (lora.lanes.slots == nullptr) { return out; }
    const std::int32_t width = std::max(lora.lanes.width, 1);
    if (first / width != (first + count - 1) / width && (first % width != 0 || count % width != 0)) { throw std::logic_error("sparse_moe: a slice cuts an adapter's lane"); }
    out.lanes.slots += first / width;
    out.lanes.width = first / width == (first + count - 1) / width ? count : width;
    out.input.lanes = out.product.lanes = out.lanes;
    return out;
}

std::int32_t sparse_moe_lora_slice_columns(const MoeLoraTerms& lora, std::int32_t first, std::int32_t tokens, std::int32_t most) {
    const std::int32_t left = std::min(tokens - first, most), width = std::max(lora.lanes.width, 1);
    if (lora.lanes.slots == nullptr || left == tokens - first) { return left; }
    return first % width == 0 && width <= left ? left / width * width : std::min(left, width - first % width);
}

SparseMoeLoraCall::SparseMoeLoraCall(const MoeLoraTerms& lora, const SparseMoeLoraWorkspace& workspace, std::int32_t tokens, cudaStream_t stream)
    : lora_(lora), workspace_(workspace), tokens_(tokens), stream_(stream) {
    lora_.gate_up.u = lora_.routing.u = workspace_.input_u.data;
    lora_.gate_up.u_rows = lora_.routing.u_rows = lora_.input.rows;
    lora_.down.u      = workspace_.product_u.data;
    lora_.down.u_rows = lora_.product.rows;
}

void SparseMoeLoraCall::input(const Tensor& x) const {
    if (!lora_.reads_input()) { return; }
    if (lora_.gate_up.present()) { // the plane holds the terms alone; the kernels behind this one depend on a kernel, not on a fill
        CUDA_CHECK(cudaMemsetAsync(workspace_.shared_terms.data, 0, workspace_.shared_terms.bytes(), stream_));
    }
    Tensor u = workspace_.input_u;
    lora_shrink(x, lora_.input, u, stream_);
    if (lora_.gate_up.present()) { add_lora_term(lora_.gate_up, workspace_.shared_terms, stream_); }
}

void SparseMoeLoraCall::routing(float* scores, std::int32_t stride) const {
    if (stride < kScores) { throw std::logic_error("sparse_moe: a router call narrower than its rows"); }
    if (routes()) { add_lora_term(lora_.routing, Tensor(scores, DType::FP32, {stride, tokens_}), stream_); }
}

void SparseMoeLoraCall::experts(const Tensor& x, const std::int32_t* ids, const std::int32_t* columns) const {
    if (!lora_.experts.gate_up()) { return; }
    Tensor terms = workspace_.terms;
    expert_lora_gate_up(x, Tensor(const_cast<std::int32_t*>(ids), DType::I32, {kTop, tokens_}), lora_.experts, lora_.lanes, terms, stream_, {.columns = columns, .chained = true});
}

void SparseMoeLoraCall::down(const std::int32_t* ids) const {
    if (lora_.product.a != nullptr) { shared_down(workspace_.shared_h); }
    if (!lora_.experts.down()) { return; }
    Tensor out = workspace_.down_terms;
    expert_lora_down(workspace_.h, Tensor(const_cast<std::int32_t*>(ids), DType::I32, {kTop, tokens_}), lora_.experts, lora_.lanes, out, stream_,
                     {.terms_alone = true, .chained = true});
}

void SparseMoeLoraCall::shared_down(const Tensor& h) const {
    if (lora_.product.a == nullptr) { return; }
    CUDA_CHECK(cudaMemsetAsync(workspace_.shared_down_terms.data, 0, workspace_.shared_down_terms.bytes(), stream_));
    Tensor u = workspace_.product_u;
    lora_shrink(h, lora_.product, u, stream_);
    add_lora_term(lora_.down, workspace_.shared_down_terms, stream_);
}

SparseMoeLoraPlanes SparseMoeLoraCall::planes() const noexcept {
    return {.terms             = data_of<const std::uint16_t>(workspace_.terms),
            .shared_terms      = data_of<const std::uint16_t>(workspace_.shared_terms),
            .h                 = data_of<std::uint16_t>(workspace_.h),
            .shared_h          = data_of<std::uint16_t>(workspace_.shared_h),
            .down_terms        = data_of<const std::uint16_t>(workspace_.down_terms),
            .shared_down_terms = data_of<const std::uint16_t>(workspace_.shared_down_terms)};
}

} // namespace infernix::ops::detail
