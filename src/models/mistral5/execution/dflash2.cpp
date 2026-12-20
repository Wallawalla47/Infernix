#include "models/mistral5/execution/dflash2.h"

#include "core/device.h"
#include "core/pinned_upload.h"
#include "infernix/ops/candidate_selector.h"
#include "infernix/ops/embedding.h"
#include "infernix/ops/linear.h"
#include "infernix/ops/linear_topk.h"
#include "infernix/ops/prepare_masked_block.h"
#include "infernix/ops/projection_fp32.h"
#include "infernix/ops/screened_head.h"
#include "infernix/ops/speculative_round.h"

#include <algorithm>
#include <array>
#include <stdexcept>

namespace infernix::models::mistral5 {
namespace {

constexpr int kHidden = 3072, kCandidates = 16, kRows = 8;
constexpr std::size_t kSlack = 256; // an arena allocation's alignment

} // namespace

std::size_t BlockDraftLayout::ring_bytes() const noexcept {
    std::size_t bytes = 0;
    for (const auto& ring : rings) { bytes += ring.payload_bytes(); }
    return bytes;
}

BlockDraftLayout plan_block_draft(LayoutBuilder& b, const BlockDraft& draft, int lanes, int context, int drafts) {
    const auto& cfg = draft.config;
    if (lanes < 1 || lanes > kRows || drafts < 1 || drafts >= cfg.block) {
        throw std::invalid_argument("invalid Mistral 5 DFlash2 layout");
    }
    BlockDraftLayout out;
    out.lanes = lanes;
    out.context = context;
    out.drafts_max = drafts;
    for (std::size_t i = 0; i < cfg.windows.size(); ++i) {
        out.rings.push_back(plan_cyclic_kv_cache(b, 1, cfg.ring(i, context), cfg.geometry.kv_heads, cfg.geometry.head_dim, lanes));
    }
    const auto words = [&](std::initializer_list<std::int32_t> shape, const char* name, DType type = DType::I32) {
        return b.add_tensor(type, shape, 256, name);
    };
    out.ids = words({cfg.block, lanes}, "DFlash2 block ids");
    out.positions = words({cfg.block, lanes}, "DFlash2 block positions");
    out.origin = words({cfg.block, lanes}, "DFlash2 unrotated positions");
    out.valid = words({lanes}, "DFlash2 block widths");
    out.masks = words({kHidden, cfg.block * lanes}, "DFlash2 mask rows", DType::BF16);
    out.candidates = words({kCandidates, drafts * lanes}, "DFlash2 candidates");
    out.proposal_q = words({kCandidates, drafts * lanes}, "DFlash2 laws", DType::FP32);
    out.context_positions = words({drafts + 1, lanes}, "DFlash2 context positions");
    out.context_counts = words({lanes}, "DFlash2 context counts");
    out.context_slots = words({lanes}, "DFlash2 context lanes");
    return out;
}

std::size_t block_context_bytes(const BlockDraft& draft, int columns) {
    const auto& cfg = draft.config;
    const auto layers = static_cast<std::int32_t>(cfg.windows.size());
    const int wide = std::min(columns, BlockDrafter::kContextColumns);
    std::size_t bytes = dflash2::materialize_bytes(cfg.geometry, layers, cfg.features(), wide, 1);
    for (int rows = 2; rows <= kRows; ++rows) {
        bytes = std::max(bytes, dflash2::materialize_bytes(cfg.geometry, layers, cfg.features(), cfg.block, rows));
    }
    return bytes + 4 * kSlack;
}

std::size_t block_draft_bytes(const BlockDraft& draft, const BlockDraftLayout& layout) {
    const auto& cfg = draft.config;
    const auto context = static_cast<std::uint32_t>(layout.context);
    std::size_t bytes = 0;
    for (int b = 1; b <= layout.lanes; ++b) {
        const std::size_t cells = std::size_t(cfg.block) * b, drafts = std::size_t(layout.drafts_max) * b;
        const auto columns = static_cast<std::int32_t>(drafts);
        const auto branches = dflash2::branch_bytes(cfg.geometry, dflash2::block_terms(cfg.geometry, cfg.block, b, context), cells);
        const int rows = draft.proposal ? draft.proposal->weight.n : draft.operands.predecessor_codebook.ne[1];
        const auto head = std::max(ops::logits_topk_workspace_capacity_bytes(rows, 1, columns),
                                   draft.proposal && draft.proposal->screen
                                       ? ops::screened_head_workspace_bytes(rows, std::min(columns, ops::kScreenedHeadMaxColumns))
                                       : 0);
        const auto selector = std::max(
            ops::linear_workspace_capacity_bytes(QType::BF16, cfg.rank, kHidden, ops::LinearPolicy::A16Only, 1, columns),
            ops::candidate_selector_path_workspace_capacity_bytes(1, layout.drafts_max, 1, b));
        const auto tail = kHidden * 2 * (cells + drafts) + kCandidates * 4 * drafts + cfg.rank * 2 * drafts +
                          std::max(head, selector) + 8 * kSlack;
        bytes = std::max(bytes, kHidden * 2 * cells + kSlack + std::max(branches, tail));
    }
    return bytes + 4 * kSlack;
}

BlockDrafter::BlockDrafter(const TextTrunk& trunk, const BlockDraftLayout& layout, DeviceSpan backing, const Tensor& ramp)
    : trunk_(trunk), draft_(trunk.block.value()), layout_(layout), backing_(backing), ramp_(ramp) {
    for (const auto& ring : layout_.rings) {
        // Finite words in every slot a block may read before its context.
        CUDA_CHECK(cudaMemset(ring.k.front().bind(backing).data, 0, ring.k.front().region.bytes));
        CUDA_CHECK(cudaMemset(ring.v.front().bind(backing).data, 0, ring.v.front().region.bytes));
        rings_.push_back({ring.k.front().bind(backing), ring.v.front().bind(backing), ring.capacity, ring.padded_capacity,
                          ring.num_kv_heads, ring.head_dim, ring.lane_capacity});
    }
    const auto origin = layout_.origin.bind(backing);
    CUDA_CHECK(cudaMemset(origin.data, 0, origin.bytes()));
    const std::vector<int> whole(layout_.lanes, draft_.config.block);
    CUDA_CHECK(cudaMemcpy(layout_.valid.bind(backing).data, whole.data(), whole.size() * sizeof(int), cudaMemcpyHostToDevice));
    // The embeddings are host memory. All of a block but its anchor is
    // one token, read here once.
    const int cells = draft_.config.block * layout_.lanes;
    const std::vector<int> token(cells, draft_.config.geometry.mask_token_id);
    const auto ids = layout_.ids.bind(backing).view({cells});
    CUDA_CHECK(cudaMemcpy(ids.data, token.data(), token.size() * sizeof(int), cudaMemcpyHostToDevice));
    auto masks = layout_.masks.bind(backing);
    ops::embedding(ids, trunk_.embedding, masks, nullptr);
    CUDA_CHECK(cudaStreamSynchronize(nullptr));
}

std::vector<Tensor> BlockDrafter::lane_planes() const {
    std::vector<Tensor> planes;
    for (const auto& ring : rings_) { planes.insert(planes.end(), {ring.k, ring.v}); }
    return planes;
}

void BlockDrafter::context(const Tensor& features, int start, int slot, WorkspaceArena& work, cudaStream_t stream) const {
    const int total = features.ne[1];
    for (int at = 0; at < total; at += kContextColumns) {
        const int n = std::min(kContextColumns, total - at);
        auto scope = work.scope();
        dflash2::materialize(draft_.operands, draft_.config.geometry, features.slice(1, at, n), n, 1,
                             ramp_.slice(0, start + at, n).view({n, 1}), ramp_.slice(0, n, 1), ramp_.slice(0, slot, 1), rings_,
                             static_cast<std::uint32_t>(n), static_cast<std::uint32_t>(n), work, stream);
    }
}

void BlockDrafter::context(const Tensor& features, int width, std::span<const int> starts, std::span<const int> counts,
                           std::span<const int> slots, WorkspaceArena& work, cudaStream_t stream) const {
    const int rows = static_cast<int>(starts.size());
    if (rows < 1 || rows > layout_.lanes || width < 1 || width > layout_.drafts_max + 1 || counts.size() != starts.size() ||
        slots.size() != starts.size()) {
        throw std::invalid_argument("invalid Mistral 5 DFlash2 context rows");
    }
    const auto [least, most] = std::minmax_element(counts.begin(), counts.end());
    if (*least < 0 || *most > width) { throw std::invalid_argument("invalid Mistral 5 DFlash2 context counts"); }
    if (!*most) { return; }
    std::array<int, kRows * 16> at{};
    for (int r = 0; r < rows; ++r) {
        for (int j = 0; j < width; ++j) { at[r * width + j] = starts[r] + j; }
    }
    const auto positions = layout_.context_positions.bind(backing_).view({(layout_.drafts_max + 1) * layout_.lanes})
                               .slice(0, 0, width * rows).view({width, rows});
    const auto lengths = layout_.context_counts.bind(backing_).slice(0, 0, rows);
    const auto lanes = layout_.context_slots.bind(backing_).slice(0, 0, rows);
    const std::array<PinnedUpload, 3> inputs{{{positions.data, at.data(), positions.bytes()},
                                              {lengths.data, counts.data(), lengths.bytes()},
                                              {lanes.data, slots.data(), lanes.bytes()}}};
    upload_pinned_group(inputs, stream);
    auto scope = work.scope();
    dflash2::materialize(draft_.operands, draft_.config.geometry, features.slice(1, 0, width * rows), width, rows, positions,
                         lengths, lanes, rings_, static_cast<std::uint32_t>(*least), static_cast<std::uint32_t>(*most), work,
                         stream);
}

void BlockDrafter::candidates(const Tensor& hidden, Tensor& logits, Tensor& ids, Tensor& scores, WorkspaceArena& work,
                              cudaStream_t stream) const {
    const auto& head = draft_.proposal;
    const int columns = hidden.ne[1];
    auto scope = work.scope();
    if (!head) {
        vocabulary_logits(trunk_, hidden, logits, work, stream);
        ops::logits_topk(logits, trunk_.head.n, ids, scores, work, stream);
        return;
    }
    const int rows = head->weight.n;
    if (head->screen) {
        // Scores are log-probabilities here: one constant a column off
        // the logits, which neither the selector's order nor law sees.
        for (int at = 0; at < columns; at += ops::kScreenedHeadMaxColumns) {
            const int n = std::min(ops::kScreenedHeadMaxColumns, columns - at);
            auto inner = work.scope();
            auto best = ids.slice(1, at, n), score = scores.slice(1, at, n);
            Tensor unused;
            ops::screened_head_top(hidden.slice(1, at, n), head->weight, *head->screen, rows, {}, best, score, {}, unused,
                                   work, stream);
        }
    } else {
        Tensor proposal(logits.data, DType::FP32, {rows, columns});
        ops::projection_fp32(hidden, head->weight, proposal, stream);
        ops::logits_topk(proposal, rows, ids, scores, work, stream);
    }
    auto flat = ids.view({kCandidates * columns});
    ops::proposal_remap_token_ids(flat, static_cast<const std::int32_t*>(head->ids.data), rows, stream);
}

void BlockDrafter::draft(const Tensor& anchors, const Tensor& frontiers, const Tensor& slots,
                         const ops::SamplingConfig* configs, int count, Tensor& logits, Tensor& out, WorkspaceArena& work,
                         cudaStream_t stream, Tensor* confidence) const {
    const auto& cfg = draft_.config;
    const auto& p = draft_.operands;
    const int rows = anchors.ne[0], w = cfg.block, n = count * rows;
    if (rows < 1 || rows > layout_.lanes || count < 1 || count > layout_.drafts_max || out.numel() != n) {
        throw std::invalid_argument("invalid Mistral 5 DFlash2 draft");
    }
    const auto words = [&](const TensorRegion& region) {
        return region.bind(backing_).view({w * layout_.lanes}).slice(0, 0, w * rows).view({w, rows});
    };
    auto ids = words(layout_.ids), positions = words(layout_.positions);
    const auto valid = layout_.valid.bind(backing_).slice(0, 0, rows);
    auto scope = work.scope();
    ops::prepare_masked_block(anchors, frontiers, valid, cfg.geometry.mask_token_id, ids, positions, stream);
    auto residual = work.alloc(DType::BF16, {kHidden, w, rows});
    auto flat = residual.view({kHidden, w * rows});
    constexpr std::size_t column = kHidden * 2;
    CUDA_CHECK(cudaMemcpyAsync(flat.data, layout_.masks.bind(backing_).data, flat.bytes(), cudaMemcpyDeviceToDevice, stream));
    if (rows == 1) {
        auto first = flat.slice(1, 0, 1);
        ops::embedding(anchors, trunk_.embedding, first, stream);
    } else {
        auto inner = work.scope();
        auto first = work.alloc(DType::BF16, {kHidden, rows});
        ops::embedding(anchors, trunk_.embedding, first, stream);
        CUDA_CHECK(cudaMemcpy2DAsync(flat.data, w * column, first.data, column, column, rows, cudaMemcpyDeviceToDevice, stream));
    }
    auto hidden = dflash2::block(p, cfg.geometry, residual, positions, valid, slots, rings_,
                                 {0, static_cast<std::uint32_t>(layout_.context)}, work, stream, words(layout_.origin));
    // Only the drafts a round can verify reach the head.
    if (rows > 1 && count < w - 1) {
        auto packed = work.alloc(DType::BF16, {kHidden, n});
        CUDA_CHECK(cudaMemcpy2DAsync(packed.data, count * column, hidden.data, (w - 1) * column, count * column, rows,
                                     cudaMemcpyDeviceToDevice, stream));
        hidden = packed;
    } else {
        hidden = hidden.slice(1, 0, n);
    }
    auto best = layout_.candidates.bind(backing_).slice(1, 0, n);
    auto scores = work.alloc(DType::FP32, {kCandidates, n});
    candidates(hidden, logits, best, scores, work, stream);
    auto projected = work.alloc(DType::BF16, {cfg.rank, n});
    ops::linear(hidden, p.selector_hidden, projected, ops::LinearPolicy::A16Only, work, stream);
    auto drafts = out.view({count, rows});
    auto q = layout_.proposal_q.bind(backing_).slice(1, 0, n).view({kCandidates, count, rows});
    ops::candidate_selector_path(best.view({kCandidates, count, rows}), scores.view({kCandidates, count, rows}),
                                 projected.view({cfg.rank, count, rows}), anchors, p.predecessor_codebook,
                                 p.successor_codebook, frontiers, configs, drafts, q, confidence, work, stream, 0.0F,
                                 /*couple_draws=*/true);
}

} // namespace infernix::models::mistral5
