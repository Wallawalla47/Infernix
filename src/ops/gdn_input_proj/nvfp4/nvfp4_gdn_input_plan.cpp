#include "core/weight.h"
#include "ops/gdn_input_proj/nvfp4/nvfp4_gdn_input_plan.h"

#include "ops/linear/nvfp4/nvfp4_layout.h"
#include "ops/linear/nvfp4/nvfp4_a8_plan.h"

#include <algorithm>
#include <cstdint>
#include <stdexcept>

namespace infernix::ops::detail {
namespace {

enum class Nvfp4GdnInputRoute : std::uint8_t {
    ColumnInvariantA16,
    A16,
    A4,
    A4Residual,
    A8,
};

// From 9 columns: 31.0 against 46.1 us at 16 (RTX 5090, cold weights, 2026-12-22). At 5 to 8, 30.1-30.3 against 31.5-32.8 is no reason
// to give up 16 bits.
constexpr std::int32_t kResidualMinTokens = 9;

Nvfp4GdnInputRoute resolve_route(LinearPolicy policy, std::int32_t tokens) {
    if (tokens <= 0) { throw std::invalid_argument("nvfp4 gdn_input_proj: T must be positive"); }
    if (column_invariant(policy)) { return Nvfp4GdnInputRoute::ColumnInvariantA16; }
    if (a8_only(policy)) { return Nvfp4GdnInputRoute::A8; }
    if (policy == LinearPolicy::A16Only || policy == LinearPolicy::AllowA8 || allows_a8_residual(policy)) {
        return Nvfp4GdnInputRoute::A16;
    }
    if (allows_a4_residual(policy)) { return tokens >= kResidualMinTokens ? Nvfp4GdnInputRoute::A4Residual : Nvfp4GdnInputRoute::A16; }
    if (allows_a4(policy)) { return Nvfp4GdnInputRoute::A4; }
    throw std::invalid_argument("nvfp4 gdn_input_proj: unsupported policy");
}


} // namespace

std::size_t nvfp4_gdn_input_workspace_capacity_bytes(LinearPolicy policy, std::int32_t min_tokens,
                                                     std::int32_t max_tokens) {
    if (min_tokens <= 0 || max_tokens < min_tokens) {
        throw std::invalid_argument("nvfp4 gdn_input_proj workspace: invalid token interval");
    }
    (void)resolve_route(policy, min_tokens);
    switch (resolve_route(policy, max_tokens)) {
    case Nvfp4GdnInputRoute::A4: return nvfp4_a4_workspace_capacity_bytes(max_tokens, Nvfp4N16384K5120::kInputRows);
    case Nvfp4GdnInputRoute::A4Residual:
        return nvfp4_a4_workspace_capacity_bytes(max_tokens, Nvfp4N16384K5120::kInputRows, kNvfp4A4ResidualTerms);
    case Nvfp4GdnInputRoute::A8: return nvfp4_a8_workspace_capacity_bytes(Nvfp4N16384K5120::kInputRows, max_tokens);
    case Nvfp4GdnInputRoute::ColumnInvariantA16:
    case Nvfp4GdnInputRoute::A16: break;
    }
    return 0;
}

void nvfp4_gdn_input_dispatch(const Tensor& x, const Weight& weight, Tensor& qkv, Tensor& z,
                              LinearPolicy policy, WorkspaceArena* workspace, cudaStream_t stream,
                              const LoraAddend* lora) {
    const Nvfp4GdnInputRoute route = resolve_route(policy, x.ne[1]);
    if (route == Nvfp4GdnInputRoute::ColumnInvariantA16) {
        nvfp4_gdn_input_invariant_launch(x, weight, qkv, z, stream, lora);
        return;
    }
    if (route == Nvfp4GdnInputRoute::A16) {
        nvfp4_gdn_input_a16_launch(x, weight, qkv, z, stream, lora);
        return;
    }
    if (workspace == nullptr) {
        throw std::invalid_argument("nvfp4 A4 and A8 gdn_input_proj require caller workspace");
    }
    if (route == Nvfp4GdnInputRoute::A8) {
        nvfp4_gdn_input_a8_launch(x, weight, qkv, z, *workspace, stream, lora);
        return;
    }
    auto scope = workspace->scope();
    if (route == Nvfp4GdnInputRoute::A4Residual) {
        nvfp4_gdn_input_a4_residual_launch(x, weight, qkv, z, allocate_nvfp4_a4_workspace(*workspace, x.ne[1], weight.k, kNvfp4A4ResidualTerms), stream, lora);
        return;
    }
    const Nvfp4A4Workspace scratch = allocate_nvfp4_a4_workspace(*workspace, x.ne[1], weight.k);
    nvfp4_gdn_input_a4_launch(x, weight, qkv, z, scratch, stream, lora);
}

} // namespace infernix::ops::detail
