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

void require_form(const LoopStreamForm& form, std::int32_t hidden, const char* op) {
    require(form.streams > 0 && hidden % form.streams == 0 && (hidden / form.streams) % 4 == 0, op,
            "H must split into the streams, each a multiple of four wide");
}

void require_gram(const Tensor& gram, std::int64_t rank, const LoopStreamForm& form, const char* op) {
    if (!form.delta_rms_match) { return; }
    require(gram.data != nullptr && gram.dtype == DType::FP32 && gram.is_contiguous() && gram.ne[0] == rank &&
                gram.ne[1] == rank && gram.ne[2] == form.streams && gram.ne[3] == 1,
            op, "gram must be a contiguous FP32 [R, R, G] tensor with delta_rms_match");
}

bool scratch(const Tensor& t, std::int64_t elements) {
    return t.data != nullptr && t.dtype == DType::FP32 && t.is_contiguous() && t.numel() >= elements;
}

} // namespace

void loop_stream_gram(const Tensor& up, std::int32_t streams, Tensor& gram, cudaStream_t stream) {
    const char* op = "loop_stream_gram";
    require(matrix(up, DType::FP32) && lane_rank(up.ne[0]) && up.ne[1] > 0, op,
            "up must be a contiguous FP32 [R, H] tensor, R a multiple of four up to 128");
    const LoopStreamForm form{.streams = streams, .delta_rms_match = true};
    require_form(form, up.ne[1], op);
    require_gram(gram, up.ne[0], form, op);
    detail::loop_stream_gram_launch(up, streams, gram, stream);
}

std::size_t loop_entry_streams_workspace_bytes(std::int32_t rank, std::int32_t streams, std::int32_t first,
                                               std::int32_t last) {
    require_interval(first, last, "loop_entry_streams");
    require(streams > 0, "loop_entry_streams", "streams must be positive");
    WorkspaceLayoutBuilder layout;
    (void)layout.alloc_bytes(static_cast<std::size_t>(4) * streams * last * sizeof(float));
    (void)layout.alloc_bytes(static_cast<std::size_t>(rank) * last * sizeof(float));
    (void)layout.alloc_bytes(static_cast<std::size_t>(streams) * last * sizeof(float));
    return layout.peak_bytes(256);
}

void loop_entry_streams(const Tensor& anchor, const Tensor& previous, const Tensor& state_norm,
                        const Tensor& anchor_norm, const Tensor& down, const Tensor& up, const Tensor& gram,
                        const LoopGateRow& state_gate, const LoopGateRow& mix_gate, const LoopStreamForm& form,
                        Tensor& out, WorkspaceArena& workspace, cudaStream_t stream) {
    const char* op = "loop_entry_streams";
    require(matrix(anchor, DType::BF16) && anchor.ne[0] > 0 && anchor.ne[1] > 0, op,
            "anchor must be a contiguous BF16 [H, T] tensor");
    const std::int32_t hidden  = anchor.ne[0];
    const std::int32_t columns = anchor.ne[1];
    require_form(form, hidden, op);
    require(matrix(previous, DType::BF16) && previous.ne[0] == hidden && previous.ne[1] == columns &&
                matrix(out, DType::BF16) && out.ne[0] == hidden && out.ne[1] == columns,
            op, "previous and out must be contiguous BF16 [H, T] tensors");
    require(out.data != anchor.data && out.data != previous.data, op, "out must not alias anchor or previous");
    require(vector(state_norm, hidden) && vector(anchor_norm, hidden), op, "the norms must be FP32 [H]");
    require(matrix(down, DType::FP32) && down.ne[0] == 2 * hidden && lane_rank(down.ne[1]), op,
            "down must be a contiguous FP32 [2H, R] tensor, R a multiple of four up to 128");
    require(matrix(up, DType::FP32) && up.ne[0] == down.ne[1] && up.ne[1] == hidden, op,
            "up must be a contiguous FP32 [R, H] tensor");
    require_gram(gram, down.ne[1], form, op);
    require_gate(state_gate, hidden, op);
    require_gate(mix_gate, hidden, op);
    auto scope              = workspace.scope();
    const std::int32_t rank = down.ne[1];
    const std::size_t G     = static_cast<std::size_t>(form.streams);
    auto* stats = static_cast<float*>(workspace.alloc_bytes(4 * G * columns * 4).data);
    auto* u     = static_cast<float*>(workspace.alloc_bytes(std::size_t(rank) * columns * 4).data);
    auto* scale = static_cast<float*>(workspace.alloc_bytes(G * columns * 4).data);
    detail::loop_entry_streams_launch(anchor, previous, state_norm, anchor_norm, down, up, gram, state_gate, mix_gate,
                                      form, out, stats, u, scale, stream);
}

void loop_mix_streams_project(const Tensor& previous, std::span<const LoopMixDown> mixers, std::int32_t streams,
                              Tensor& u, Tensor& stats, cudaStream_t stream) {
    const char* op = "loop_mix_streams_project";
    require(matrix(previous, DType::BF16) && previous.ne[0] > 0 && previous.ne[1] > 0, op,
            "previous must be a contiguous BF16 [H, T] tensor");
    const std::int32_t hidden  = previous.ne[0];
    const std::int32_t columns = previous.ne[1];
    require_form(LoopStreamForm{.streams = streams}, hidden, op);
    require(!mixers.empty(), op, "a product reads one or more mixers");
    std::int64_t rank = 0;
    for (const LoopMixDown& mixer : mixers) {
        require(vector(mixer.norm, hidden), op, "a mixer's norm must be FP32 [H]");
        require(matrix(mixer.down, DType::FP32) && mixer.down.ne[0] == hidden && lane_rank(mixer.down.ne[1]), op,
                "a mixer's down must be a contiguous FP32 [H, R] tensor, R a multiple of four up to 128");
        rank += mixer.down.ne[1];
    }
    require(matrix(u, DType::FP32) && u.ne[0] >= rank && u.ne[1] == columns, op,
            "u must be a contiguous FP32 [>= sum of R, T] tensor");
    require(scratch(stats, std::int64_t(streams) * columns), op, "stats must be a contiguous FP32 [>= G T] tensor");
    detail::loop_mix_streams_project_launch(previous, mixers, streams, u, stats, stream);
}

void loop_mix_streams_apply(Tensor& x, const Tensor& u, std::int32_t rank_offset, const Tensor& up,
                            const Tensor& gram, const LoopGateRow& kappa, const LoopGateRow& gamma,
                            const LoopStreamForm& form, Tensor& scale, cudaStream_t stream) {
    const char* op = "loop_mix_streams_apply";
    require(matrix(x, DType::BF16) && x.ne[0] > 0 && x.ne[1] > 0, op, "x must be a contiguous BF16 [H, T] tensor");
    const std::int32_t hidden = x.ne[0];
    require_form(form, hidden, op);
    require(matrix(up, DType::FP32) && lane_rank(up.ne[0]) && up.ne[1] == hidden, op,
            "up must be a contiguous FP32 [R, H] tensor, R a multiple of four up to 128");
    require(matrix(u, DType::FP32) && rank_offset >= 0 && rank_offset + up.ne[0] <= u.ne[0] && u.ne[1] == x.ne[1],
            op, "u must be a contiguous FP32 [>= offset + R, T] tensor");
    require_gram(gram, up.ne[0], form, op);
    require(scratch(scale, std::int64_t(form.streams) * x.ne[1]), op,
            "scale must be a contiguous FP32 [>= G T] tensor");
    require_gate(kappa, hidden, op);
    require_gate(gamma, hidden, op);
    detail::loop_mix_streams_apply_launch(x, u, rank_offset, up, gram, kappa, gamma, form, scale, stream);
}

void loop_cd_hidden_streams(Tensor& m, const Tensor& reference, const LoopLaneOmega& omega, bool rms_match,
                            std::int32_t streams, cudaStream_t stream) {
    const char* op = "loop_cd_hidden_streams";
    require(matrix(m, DType::BF16) && m.ne[0] > 0 && m.ne[1] >= 0, op, "m must be a contiguous BF16 [H, T] tensor");
    require(streams > 0 && m.ne[0] % streams == 0, op, "H must split into the streams");
    require(matrix(reference, DType::BF16) && reference.ne[0] == m.ne[0] && reference.ne[1] == m.ne[1] &&
                reference.data != m.data,
            op, "reference must be a contiguous BF16 [H, T] tensor apart from m");
    require(omega.lane_omega.data != nullptr && omega.lane_omega.dtype == DType::FP32 &&
                omega.lane_omega.is_contiguous() && omega.lane_omega.numel() > 0,
            op, "lane_omega must be a contiguous FP32 [lanes] tensor");
    require(omega.row_width > 0, op, "row_width must be positive");
    const std::int64_t rows = (std::int64_t(m.ne[1]) + omega.row_width - 1) / omega.row_width;
    require(omega.rows.data != nullptr && omega.rows.dtype == DType::I32 && omega.rows.is_contiguous() &&
                omega.rows.numel() >= rows,
            op, "rows must be a contiguous I32 tensor with a lane for every row of columns");
    if (m.ne[1] == 0) { return; }
    detail::loop_cd_hidden_streams_launch(m, reference, omega, rms_match, streams, stream);
}

} // namespace infernix::ops
