// infernix::ops - loop wrappers: implement the public api, validate parameters, carve workspace and
// dispatch to the launcher. Host-compiled; never includes the kernel header.
// See docs/op-development.md §2.
#include "infernix/ops/loop.h"

#include "core/layout.h"
#include "ops/launcher/loop.h"

#include <algorithm>
#include <cstdint>
#include <stdexcept>
#include <string>

namespace infernix::ops {
namespace {

constexpr std::int32_t kMaximumRank = 128;

void require(bool condition, const char* op, const char* message) {
    if (!condition) { throw std::invalid_argument(std::string(op) + ": " + message); }
}

bool matrix(const Tensor& t, DType dtype) {
    return t.data != nullptr && t.dtype == dtype && t.ne[2] == 1 && t.ne[3] == 1 &&
           t.is_contiguous();
}

bool vector(const Tensor& t, std::int64_t elements) {
    return t.data != nullptr && t.dtype == DType::FP32 && t.is_contiguous() &&
           t.numel() == elements;
}

bool optional_vector(const Tensor& t, std::int64_t elements) {
    return t.data == nullptr || vector(t, elements);
}

void require_gate(const LoopGateRow& row, std::int32_t hidden, const char* op) {
    require(optional_vector(row.base, hidden) && optional_vector(row.pass, hidden) &&
                optional_vector(row.remaining, hidden),
            op, "a gate row is FP32 [H] or empty");
}

void require_interval(std::int32_t first, std::int32_t last, const char* op) {
    require(first > 0 && last >= first, op, "invalid column interval");
}

// The statistics and u of an entry or mixer block at its widest call.
std::size_t block_bytes(std::int32_t stats, std::int32_t rank, std::int32_t last) {
    WorkspaceLayoutBuilder layout;
    (void)layout.alloc_bytes(static_cast<std::size_t>(stats) * last * sizeof(float));
    (void)layout.alloc_bytes(static_cast<std::size_t>(rank) * last * sizeof(float));
    return layout.peak_bytes(256);
}

bool lane_rank(std::int64_t rank) { return rank > 0 && rank <= kMaximumRank && rank % 4 == 0; }

} // namespace

void lowrank_project(const Tensor& x, std::span<const Tensor> downs, Tensor& u,
                     cudaStream_t stream) {
    const char* op = "lowrank_project";
    require(matrix(x, DType::BF16) && x.ne[0] > 0 && x.ne[1] > 0, op,
            "x must be a contiguous BF16 [K, T] tensor");
    require(!downs.empty() && downs.size() <= kLowRankMaximumDowns, op,
            "a product reads one to four down matrices");
    std::int64_t rank = 0;
    for (const Tensor& down : downs) {
        require(matrix(down, DType::FP32) && down.ne[0] == x.ne[0] && down.ne[1] > 0, op,
                "each down must be a contiguous FP32 [K, R_i] tensor");
        rank += down.ne[1];
    }
    require(rank <= kMaximumRank, op, "the down matrices' ranks sum to at most 128");
    require(matrix(u, DType::FP32) && u.ne[0] == rank && u.ne[1] == x.ne[1], op,
            "u must be a contiguous FP32 [R, T] tensor");
    detail::lowrank_project_launch(x, downs, u, stream);
}

void lowrank_expand_add(const Tensor& u, std::int32_t rank_offset, const Tensor& up,
                        const LowRankGate& gate, Tensor& destination, cudaStream_t stream) {
    const LowRankExpansion expansion{
        .rank_offset = rank_offset, .up = up, .gate = gate, .destination = &destination};
    lowrank_expand_add_many(u, std::span<const LowRankExpansion>(&expansion, 1), stream);
}

void lowrank_expand_add_many(const Tensor& u, std::span<const LowRankExpansion> expansions,
                             cudaStream_t stream) {
    const char* op = "lowrank_expand_add";
    require(!expansions.empty() && expansions.size() <= kLowRankMaximumExpansions, op,
            "a launch takes one to four expansions");
    const Tensor* const first = expansions.front().destination;
    require(first != nullptr, op, "every expansion needs a destination");
    for (const LowRankExpansion& expansion : expansions) {
        const Tensor& up = expansion.up;
        require(matrix(up, DType::FP32) && lane_rank(up.ne[0]) && up.ne[1] > 0, op,
                "up must be a contiguous FP32 [R, N] tensor, R a multiple of four up to 128");
        require(up.ne[0] == expansions.front().up.ne[0], op, "the expansions share one rank");
        require(expansion.destination != nullptr, op, "every expansion needs a destination");
        const Tensor& destination  = *expansion.destination;
        const std::int64_t element = destination.dtype == DType::FP32 ? 4 : 2;
        require(destination.data != nullptr &&
                    (destination.dtype == DType::BF16 || destination.dtype == DType::FP32) &&
                    destination.dtype == first->dtype && destination.ne[0] == up.ne[1] &&
                    destination.ne[1] > 0 && destination.ne[1] == first->ne[1] &&
                    destination.ne[2] == 1 && destination.ne[3] == 1 &&
                    destination.nb[0] == element &&
                    destination.nb[1] >= destination.ne[0] * element &&
                    destination.nb[1] % element == 0,
                op,
                "each destination must be a BF16 or FP32 [N, T] tensor with contiguous columns, "
                "all of one dtype and width");
        require(matrix(u, DType::FP32) && expansion.rank_offset >= 0 &&
                    expansion.rank_offset + up.ne[0] <= u.ne[0] && u.ne[1] == destination.ne[1],
                op, "u must be a contiguous FP32 [>= offset + R, T] tensor");
        require(optional_vector(expansion.gate.pass, up.ne[0]) &&
                    optional_vector(expansion.gate.remaining, up.ne[0]),
                op, "a gate row is FP32 [R] or empty");
    }
    detail::lowrank_expand_add_launch(u, expansions, stream);
}

void lowrank_gdn_gating(const Tensor& a, const Tensor& b, const Tensor& u,
                        const LowRankControl& a_update, const LowRankControl& b_update,
                        const Tensor& A_log, const Tensor& dt_bias, Tensor& g, Tensor& beta,
                        cudaStream_t stream) {
    const char* op = "lowrank_gdn_gating";
    require(matrix(g, DType::FP32) && g.ne[0] > 0 && g.ne[1] > 0 && matrix(beta, DType::FP32) &&
                beta.ne[0] == g.ne[0] && beta.ne[1] == g.ne[1] && beta.data != g.data,
            op, "g and beta must be distinct contiguous FP32 [H, T] tensors");
    const std::int32_t heads = g.ne[0];
    for (const Tensor* control : {&a, &b}) {
        require(control->data != nullptr && control->dtype == DType::BF16 &&
                    control->ne[0] == heads && control->ne[1] == g.ne[1] && control->ne[2] == 1 &&
                    control->ne[3] == 1 && control->nb[0] == 2 &&
                    control->nb[1] >= std::int64_t(heads) * 2 && control->nb[1] % 2 == 0,
                op, "a and b must be BF16 [H, T] tensors with contiguous columns");
    }
    require(vector(A_log, heads) && vector(dt_bias, heads), op, "A_log and dt_bias must be FP32 [H]");
    for (const LowRankControl* update : {&a_update, &b_update}) {
        if (update->up.data == nullptr) { continue; }
        const Tensor& up = update->up;
        require(matrix(up, DType::FP32) && lane_rank(up.ne[0]) && up.ne[1] == heads, op,
                "an update's up must be a contiguous FP32 [R, H] tensor, R a multiple of four up "
                "to 128");
        require(matrix(u, DType::FP32) && update->rank_offset >= 0 &&
                    update->rank_offset + up.ne[0] <= u.ne[0] && u.ne[1] == g.ne[1],
                op, "u must be a contiguous FP32 [>= offset + R, T] tensor");
        require(optional_vector(update->gate.pass, up.ne[0]) &&
                    optional_vector(update->gate.remaining, up.ne[0]),
                op, "a gate row is FP32 [R] or empty");
    }
    detail::lowrank_gdn_gating_launch(a, b, u, a_update, b_update, A_log, dt_bias, g, beta, stream);
}

std::size_t loop_entry_workspace_bytes(std::int32_t rank, std::int32_t first, std::int32_t last) {
    require_interval(first, last, "loop_entry");
    return block_bytes(3, rank, last);
}

std::size_t loop_mix_workspace_bytes(std::int32_t rank, std::int32_t first, std::int32_t last) {
    require_interval(first, last, "loop_mix");
    return block_bytes(1, rank, last);
}

void loop_entry(const Tensor& anchor, const Tensor& previous, const Tensor& state_norm,
                const Tensor& anchor_norm, const Tensor& down, const Tensor& up,
                const LoopGateRow& state_gate, const LoopGateRow& mix_gate, Tensor& out,
                WorkspaceArena& workspace, cudaStream_t stream) {
    const char* op = "loop_entry";
    require(matrix(anchor, DType::BF16) && anchor.ne[0] > 0 && anchor.ne[1] > 0, op,
            "anchor must be a contiguous BF16 [H, T] tensor");
    const std::int32_t hidden = anchor.ne[0];
    const std::int32_t columns = anchor.ne[1];
    require(matrix(previous, DType::BF16) && previous.ne[0] == hidden && previous.ne[1] == columns &&
                matrix(out, DType::BF16) && out.ne[0] == hidden && out.ne[1] == columns,
            op, "previous and out must be contiguous BF16 [H, T] tensors");
    require(out.data != anchor.data && out.data != previous.data, op,
            "out must not alias anchor or previous");
    require(vector(state_norm, hidden) && vector(anchor_norm, hidden), op,
            "the norms must be FP32 [H]");
    require(matrix(down, DType::FP32) && down.ne[0] == 2 * hidden && lane_rank(down.ne[1]), op,
            "down must be a contiguous FP32 [2H, R] tensor, R a multiple of four up to 128");
    require(matrix(up, DType::FP32) && up.ne[0] == down.ne[1] && up.ne[1] == hidden, op,
            "up must be a contiguous FP32 [R, H] tensor");
    require_gate(state_gate, hidden, op);
    require_gate(mix_gate, hidden, op);
    auto scope = workspace.scope();
    const std::int32_t rank   = down.ne[1];
    auto* stats   = static_cast<float*>(workspace.alloc_bytes(std::size_t(3) * columns * 4).data);
    auto* u       = static_cast<float*>(workspace.alloc_bytes(std::size_t(rank) * columns * 4).data);
    detail::loop_entry_launch(anchor, previous, state_norm, anchor_norm, down, up, state_gate,
                              mix_gate, out, stats, u, stream);
}

void loop_mix(Tensor& x, const Tensor& previous, const Tensor& norm, const Tensor& down,
              const Tensor& up, const LoopGateRow& kappa, const LoopGateRow& gamma,
              WorkspaceArena& workspace, cudaStream_t stream) {
    const char* op = "loop_mix";
    require(matrix(x, DType::BF16) && x.ne[0] > 0 && x.ne[1] > 0, op,
            "x must be a contiguous BF16 [H, T] tensor");
    const std::int32_t hidden  = x.ne[0];
    const std::int32_t columns = x.ne[1];
    require(matrix(previous, DType::BF16) && previous.ne[0] == hidden && previous.ne[1] == columns &&
                previous.data != x.data,
            op, "previous must be a contiguous BF16 [H, T] tensor apart from x");
    require(vector(norm, hidden), op, "norm must be FP32 [H]");
    require(matrix(down, DType::FP32) && down.ne[0] == hidden && lane_rank(down.ne[1]), op,
            "down must be a contiguous FP32 [H, R] tensor, R a multiple of four up to 128");
    require(matrix(up, DType::FP32) && up.ne[0] == down.ne[1] && up.ne[1] == hidden, op,
            "up must be a contiguous FP32 [R, H] tensor");
    require_gate(kappa, hidden, op);
    require_gate(gamma, hidden, op);
    auto scope = workspace.scope();
    const std::int32_t rank = down.ne[1];
    auto* stats = static_cast<float*>(workspace.alloc_bytes(std::size_t(columns) * 4).data);
    auto* u     = static_cast<float*>(workspace.alloc_bytes(std::size_t(rank) * columns * 4).data);
    detail::loop_mix_launch(x, previous, norm, down, up, kappa, gamma, stats, u, stream);
}

void loop_mix_project(const Tensor& previous, std::span<const LoopMixDown> mixers, Tensor& u,
                      Tensor& stats, cudaStream_t stream) {
    const char* op = "loop_mix_project";
    require(matrix(previous, DType::BF16) && previous.ne[0] > 0 && previous.ne[1] > 0, op,
            "previous must be a contiguous BF16 [H, T] tensor");
    const std::int32_t hidden  = previous.ne[0];
    const std::int32_t columns = previous.ne[1];
    require(!mixers.empty(), op, "a product reads one or more mixers");
    std::int64_t rank = 0;
    for (const LoopMixDown& mixer : mixers) {
        require(vector(mixer.norm, hidden), op, "a mixer's norm must be FP32 [H]");
        require(matrix(mixer.down, DType::FP32) && mixer.down.ne[0] == hidden &&
                    lane_rank(mixer.down.ne[1]),
                op, "a mixer's down must be a contiguous FP32 [H, R] tensor, R a multiple of four up "
                    "to 128");
        rank += mixer.down.ne[1];
    }
    require(matrix(u, DType::FP32) && u.ne[0] >= rank && u.ne[1] == columns, op,
            "u must be a contiguous FP32 [>= sum of R, T] tensor");
    require(stats.data != nullptr && stats.dtype == DType::FP32 && stats.is_contiguous() &&
                stats.numel() >= columns,
            op, "stats must be a contiguous FP32 [>= T] tensor");
    detail::loop_mix_project_launch(previous, mixers, u, stats, stream);
}

void loop_mix_apply(Tensor& x, const Tensor& u, std::int32_t rank_offset, const Tensor& up,
                    const LoopGateRow& kappa, const LoopGateRow& gamma, cudaStream_t stream) {
    const char* op = "loop_mix_apply";
    require(matrix(x, DType::BF16) && x.ne[0] > 0 && x.ne[1] > 0, op,
            "x must be a contiguous BF16 [H, T] tensor");
    const std::int32_t hidden = x.ne[0];
    require(matrix(up, DType::FP32) && lane_rank(up.ne[0]) && up.ne[1] == hidden, op,
            "up must be a contiguous FP32 [R, H] tensor, R a multiple of four up to 128");
    require(matrix(u, DType::FP32) && rank_offset >= 0 && rank_offset + up.ne[0] <= u.ne[0] &&
                u.ne[1] == x.ne[1],
            op, "u must be a contiguous FP32 [>= offset + R, T] tensor");
    require_gate(kappa, hidden, op);
    require_gate(gamma, hidden, op);
    detail::loop_mix_apply_launch(x, u, rank_offset, up, kappa, gamma, stream);
}

void loop_cd_hidden(Tensor& m, const Tensor& reference, const LoopLaneOmega& omega, bool rms_match,
                    cudaStream_t stream) {
    const char* op = "loop_cd_hidden";
    require(matrix(m, DType::BF16) && m.ne[0] > 0 && m.ne[1] >= 0, op,
            "m must be a contiguous BF16 [H, T] tensor");
    require(matrix(reference, DType::BF16) && reference.ne[0] == m.ne[0] &&
                reference.ne[1] == m.ne[1] && reference.data != m.data,
            op, "reference must be a contiguous BF16 [H, T] tensor apart from m");
    require(omega.lane_omega.data != nullptr && omega.lane_omega.dtype == DType::FP32 &&
                omega.lane_omega.is_contiguous() && omega.lane_omega.numel() > 0,
            op, "lane_omega must be a contiguous FP32 [lanes] tensor");
    require(omega.row_width > 0, op, "row_width must be positive");
    const std::int64_t rows = (std::int64_t(m.ne[1]) + omega.row_width - 1) / omega.row_width;
    require(omega.rows.data != nullptr && omega.rows.dtype == DType::I32 &&
                omega.rows.is_contiguous() && omega.rows.numel() >= rows,
            op, "rows must be a contiguous I32 tensor with a lane for every row of columns");
    if (m.ne[1] == 0) { return; }
    detail::loop_cd_hidden_launch(m, reference, omega, rms_match, stream);
}

namespace {

bool aligned16(const Tensor& t) { return reinterpret_cast<std::uintptr_t>(t.data) % 16 == 0; }

// A stack of `streams` streams: a contiguous, 16-byte aligned FP32 [W, T] tensor whose streams hold
// a multiple of four values each.
bool stack(const Tensor& t, std::int32_t streams) {
    return matrix(t, DType::FP32) && aligned16(t) && streams > 0 && t.ne[0] > 0 &&
           t.ne[0] % streams == 0 && (t.ne[0] / streams) % 4 == 0 && t.ne[1] > 0;
}

bool stack_vector(const Tensor& t, std::int64_t elements) {
    return vector(t, elements) && aligned16(t);
}

} // namespace

std::size_t loop_stack_entry_workspace_bytes(std::int32_t streams, std::int32_t rank,
                                             std::int32_t first, std::int32_t last) {
    require_interval(first, last, "loop_stack_entry");
    require(streams > 0, "loop_stack_entry", "streams must be positive");
    return block_bytes(3 * streams, rank, last);
}

void loop_stack_entry(const Tensor& anchor, const Tensor& previous, std::int32_t streams,
                      const Tensor& state_norm, const Tensor& anchor_norm, const Tensor& down,
                      const Tensor& up, const LoopGateRow& state_gate, const LoopGateRow& mix_gate,
                      LoopEntryScale scale, Tensor& out, WorkspaceArena& workspace,
                      cudaStream_t stream) {
    const char* op = "loop_stack_entry";
    require(stack(anchor, streams), op,
            "anchor must be a 16-byte aligned FP32 [W, T] stack of whole streams of 4k values");
    const std::int32_t width   = anchor.ne[0];
    const std::int32_t columns = anchor.ne[1];
    require(stack(previous, streams) && previous.ne[0] == width && previous.ne[1] == columns &&
                stack(out, streams) && out.ne[0] == width && out.ne[1] == columns,
            op, "previous and out must be FP32 stacks of anchor's shape");
    require(out.data != anchor.data && out.data != previous.data, op,
            "out must not alias anchor or previous");
    require(stack_vector(state_norm, width) && stack_vector(anchor_norm, width), op,
            "the norms must be 16-byte aligned FP32 [W]");
    require(matrix(down, DType::FP32) && down.ne[0] == 2 * width && lane_rank(down.ne[1]), op,
            "down must be a contiguous FP32 [2W, R] tensor, R a multiple of four up to 128");
    require(matrix(up, DType::FP32) && up.ne[0] == down.ne[1] && up.ne[1] == width, op,
            "up must be a contiguous FP32 [R, W] tensor");
    require_gate(state_gate, width, op);
    require_gate(mix_gate, width, op);
    auto scope              = workspace.scope();
    const std::int32_t rank = down.ne[1];
    auto* stats = static_cast<float*>(
        workspace.alloc_bytes(std::size_t(3) * streams * columns * 4).data);
    auto* u = static_cast<float*>(workspace.alloc_bytes(std::size_t(rank) * columns * 4).data);
    detail::loop_stack_entry_launch(anchor, previous, streams, state_norm, anchor_norm, down, up,
                                    state_gate, mix_gate, scale, out, stats, u, stream);
}

void loop_stack_mix_project(const Tensor& previous, std::int32_t streams,
                            std::span<const LoopMixDown> mixers, Tensor& u, Tensor& stats,
                            cudaStream_t stream) {
    const char* op = "loop_stack_mix_project";
    require(stack(previous, streams), op,
            "previous must be a 16-byte aligned FP32 [W, T] stack of whole streams of 4k values");
    const std::int32_t width   = previous.ne[0];
    const std::int32_t columns = previous.ne[1];
    require(!mixers.empty(), op, "a product reads one or more mixers");
    std::int64_t rank = 0;
    for (const LoopMixDown& mixer : mixers) {
        require(stack_vector(mixer.norm, width), op, "a mixer's norm must be 16-byte aligned FP32 [W]");
        require(matrix(mixer.down, DType::FP32) && mixer.down.ne[0] == width &&
                    lane_rank(mixer.down.ne[1]),
                op, "a mixer's down must be a contiguous FP32 [W, R] tensor, R a multiple of four "
                    "up to 128");
        rank += mixer.down.ne[1];
    }
    require(matrix(u, DType::FP32) && u.ne[0] >= rank && u.ne[1] == columns, op,
            "u must be a contiguous FP32 [>= sum of R, T] tensor");
    require(stats.data != nullptr && stats.dtype == DType::FP32 && stats.is_contiguous() &&
                stats.numel() >= std::int64_t(streams) * columns,
            op, "stats must be a contiguous FP32 [>= S T] tensor");
    detail::loop_stack_mix_project_launch(previous, streams, mixers, u, stats, stream);
}

void loop_stack_mix_apply(Tensor& x, const Tensor& u, std::int32_t rank_offset, const Tensor& up,
                          const LoopGateRow& kappa, const LoopGateRow& gamma,
                          cudaStream_t stream) {
    const char* op = "loop_stack_mix_apply";
    require(matrix(x, DType::FP32) && x.ne[0] > 0 && x.ne[1] > 0, op,
            "x must be a contiguous FP32 [W, T] tensor");
    const std::int32_t width = x.ne[0];
    require(matrix(up, DType::FP32) && lane_rank(up.ne[0]) && up.ne[1] == width, op,
            "up must be a contiguous FP32 [R, W] tensor, R a multiple of four up to 128");
    require(matrix(u, DType::FP32) && rank_offset >= 0 && rank_offset + up.ne[0] <= u.ne[0] &&
                u.ne[1] == x.ne[1],
            op, "u must be a contiguous FP32 [>= offset + R, T] tensor");
    require_gate(kappa, width, op);
    require_gate(gamma, width, op);
    detail::loop_stack_mix_apply_launch(x, u, rank_offset, up, kappa, gamma, stream);
}

void loop_stack_cd_hidden(Tensor& m, const Tensor& reference, std::int32_t groups,
                          const LoopLaneOmega& omega, bool rms_match, cudaStream_t stream) {
    const char* op = "loop_stack_cd_hidden";
    require(matrix(m, DType::FP32) && m.ne[0] > 0 && m.ne[1] >= 0, op,
            "m must be a contiguous FP32 [W, T] tensor");
    require(groups > 0 && m.ne[0] % groups == 0, op, "the groups must divide W");
    require(matrix(reference, DType::FP32) && reference.ne[0] == m.ne[0] &&
                reference.ne[1] == m.ne[1] && reference.data != m.data,
            op, "reference must be a contiguous FP32 [W, T] tensor apart from m");
    require(omega.lane_omega.data != nullptr && omega.lane_omega.dtype == DType::FP32 &&
                omega.lane_omega.is_contiguous() && omega.lane_omega.numel() > 0,
            op, "lane_omega must be a contiguous FP32 [lanes] tensor");
    require(omega.row_width > 0, op, "row_width must be positive");
    const std::int64_t rows = (std::int64_t(m.ne[1]) + omega.row_width - 1) / omega.row_width;
    require(omega.rows.data != nullptr && omega.rows.dtype == DType::I32 &&
                omega.rows.is_contiguous() && omega.rows.numel() >= rows,
            op, "rows must be a contiguous I32 tensor with a lane for every row of columns");
    if (m.ne[1] == 0) { return; }
    detail::loop_stack_cd_hidden_launch(m, reference, groups, omega, rms_match, stream);
}

std::size_t loop_cd_logits_workspace_bytes(std::int32_t columns) {
    WorkspaceLayoutBuilder layout;
    (void)layout.alloc_bytes(detail::loop_cd_logits_partial_bytes(std::max(columns, 1)));
    return layout.peak_bytes(256);
}

void loop_cd_logits(Tensor& z, const Tensor& reference, const LoopLaneOmega& omega, bool adaptive,
                    std::int32_t domain, WorkspaceArena& workspace, cudaStream_t stream) {
    const char* op = "loop_cd_logits";
    require(matrix(z, DType::BF16) && z.ne[0] > 0 && z.ne[1] >= 0, op,
            "z must be a contiguous BF16 [V, T] tensor");
    require(matrix(reference, DType::BF16) && reference.ne[0] == z.ne[0] &&
                reference.ne[1] == z.ne[1] && reference.data != z.data,
            op, "reference must be a contiguous BF16 [V, T] tensor apart from z");
    require(domain > 0 && domain <= z.ne[0], op, "domain must lie in 1 .. V");
    require(omega.lane_omega.data != nullptr && omega.lane_omega.dtype == DType::FP32 &&
                omega.lane_omega.is_contiguous() && omega.lane_omega.numel() > 0,
            op, "lane_omega must be a contiguous FP32 [lanes] tensor");
    require(omega.row_width > 0, op, "row_width must be positive");
    const std::int64_t rows = (std::int64_t(z.ne[1]) + omega.row_width - 1) / omega.row_width;
    require(omega.rows.data != nullptr && omega.rows.dtype == DType::I32 &&
                omega.rows.is_contiguous() && omega.rows.numel() >= rows,
            op, "rows must be a contiguous I32 tensor with a lane for every row of columns");
    if (z.ne[1] == 0) { return; }
    auto scope     = workspace.scope();
    float* partial = adaptive ? static_cast<float*>(
                                    workspace
                                        .alloc_bytes(detail::loop_cd_logits_partial_bytes(z.ne[1]))
                                        .data)
                              : nullptr;
    detail::loop_cd_logits_launch(z, reference, omega, adaptive, domain, partial, stream);
}

void norm_reweight(const Tensor& x, const Tensor& from_weight, const Tensor& to_weight,
                   bool unit_offset, Tensor& out, cudaStream_t stream) {
    const char* op = "norm_reweight";
    require(matrix(x, DType::BF16) && x.ne[0] > 0 && x.ne[1] >= 0, op,
            "x must be a contiguous BF16 [D, T] tensor");
    require(matrix(out, DType::BF16) && out.ne[0] == x.ne[0] && out.ne[1] == x.ne[1], op,
            "out must be a contiguous BF16 tensor of x's shape");
    for (const Tensor* weight : {&from_weight, &to_weight}) {
        require(weight->data != nullptr &&
                    (weight->dtype == DType::BF16 || weight->dtype == DType::FP32) &&
                    weight->is_contiguous() && weight->numel() == x.ne[0],
                op, "the weights must be contiguous BF16 or FP32 [D] tensors");
    }
    if (x.ne[1] == 0) { return; }
    detail::norm_reweight_launch(x, from_weight, to_weight, unit_offset, out, stream);
}

} // namespace infernix::ops
