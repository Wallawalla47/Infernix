// The DFlash2 drafter in Qwen4's Program (docs/maintainer/dflash.md, Qwen3.8-Flash-Next): every
// lane keeps a context ring of the drafter's K/V for its last `window` positions, projected from the
// target's features (the stream mean of the tapped layers' completed residuals). A speculating round
// proposes once (execution::DFlash2::propose, one graph per batch size); its drafts and their laws
// are verified by sparse rejection sampling; the commit then writes the committed columns' context
// into the ring (one graph per batch size and width). Prefill calls, forced tokens and layer walks
// write their last window's context eagerly. The ring rides in prefix snapshots (the state image's
// drafter group); its contents only steer drafts, which verification accepts or rejects, so a stale
// ring costs acceptance, never output.

#include "models/qwen4/program/program_impl.h"

#include "models/qwen4/program/ngram_tree_testing.h"

#include "core/dtype.h"

#include <algorithm>
#include <cstring>
#include <stdexcept>

namespace infernix::models::qwen4::detail {

void ProgramImpl::allocate_dflash2(std::int32_t lanes, std::uint64_t& allocated) {
    dflash_io_ = plan_.dflash_io;
    allocate(dflash_features_, plan_.dflash_features, allocated);
    // A zero ring: every slot a proposal may read before its context lands holds finite values.
    allocate(dflash_ring_backing_, plan_.dflash_ring, allocated);
    dflash_ring_backing_.fill(0);
    dflash_ring_ = std::make_unique<CyclicKVCache>(DeviceSpan{dflash_ring_backing_.p, dflash_ring_backing_.bytes},
                                                   plan_.dflash_ring_layout);
    allocate(dflash_device_, 4ULL * dflash_io_.words, allocated);
    dflash_device_.fill(0);
    dflash_host_ = PinnedHostBuffer(4ULL * dflash_io_.words);
    for (auto& drafts : dflash_drafts_) { drafts.assign(static_cast<std::size_t>(dflash_k_), 0); }
    dflash_propose_graphs_.resize(static_cast<std::size_t>(lanes));
    dflash_context_graphs_.resize(static_cast<std::size_t>(lanes) * max_width_);
}

void ProgramImpl::create_dflash2_drafter() {
    std::vector<CyclicKVCacheLayerView> ring;
    for (std::uint32_t l = 0; l < dflash_ring_->layer_count(); ++l) { ring.push_back(dflash_ring_->layer_view(l)); }
    // --lm-head-draft binds the proposal head; the drafts then read it instead of the text head.
    const ProposalHead head = parameters_.draft_head.rows ? ProposalHead::Optimized : ProposalHead::Full;
    drafter_ = std::make_unique<execution::DFlash2>(parameters_, *parameters_.model.config().dflash2, head, device_,
                                                    *work_, std::move(ring), options_.max_context,
                                                    static_cast<std::uint32_t*>(device_error_.data()));
}

std::int32_t ProgramImpl::proposal_drafts(std::int32_t batch) const noexcept {
    const bool rows = row_speculation_ && batch >= 2 && batch <= plan_.verify_rows && rows_ceiling(batch) > 0;
    return rows && plan_.dflash2_config->causal ? rows_ceiling(batch) : dflash_k_;
}

execution::DFlash2ProposalCall ProgramImpl::dflash2_proposal_call(std::int32_t batch) {
    const std::int32_t K = proposal_drafts(batch), W = K + 1;
    constexpr std::int32_t C = ops::kSparseSpeculativeCandidates;
    execution::DFlash2ProposalCall call{
            .anchors       = Tensor(dflash_device(dflash_io_.anchors), DType::I32, {batch}),
            .frontiers     = Tensor(dflash_device(dflash_io_.frontiers), DType::I32, {batch}),
            .valid_columns = Tensor(dflash_device(dflash_io_.valid), DType::I32, {batch}),
            .slots         = Tensor(dflash_device(dflash_io_.slots), DType::I32, {batch}),
            .configs       = static_cast<const ops::SamplingConfig*>(configs_.p),
            .batch         = batch,
            .width         = W,
            .ids           = Tensor(dflash_device(dflash_io_.ids), DType::I32, {W, batch}),
            .positions     = Tensor(dflash_device(dflash_io_.positions), DType::I32, {W, batch}),
            .drafts        = Tensor(dflash_device(dflash_io_.drafts), DType::I32, {K, batch}),
            .candidates    = Tensor(dflash_device(dflash_io_.candidates), DType::I32, {C, K, batch}),
            .proposal_q    = Tensor(dflash_device(dflash_io_.q), DType::FP32, {C, K, batch}),
            .confidence    = Tensor(dflash_device(dflash_io_.confidence), DType::FP32, {K, batch})};
    // With DFlash2 trees a one-row proposal keeps its lattice for dflash2_tree (its proposal graph keeps it in
    // place of the workspace; the other graphs are unchanged).
    if (batch == 1 && plan_.neural_tree_paths != 0) {
        call.lattice_scores    = Tensor(dflash_device(dflash_io_.lattice_scores), DType::FP32, {C, K, 1});
        call.lattice_projected = Tensor(dflash_device(dflash_io_.lattice_projected), DType::BF16,
                                        {dim(plan_.dflash2_config->selector_rank), K, 1});
    }
    return call;
}

qwen3_5::detail::NgramTree ProgramImpl::dflash2_tree(std::uint32_t index, std::int32_t extent, NeuralTreeShape shape) {
    const cudaStream_t s     = device_.stream;
    const Lane& lane         = lanes_[index];
    constexpr std::int32_t C = ops::kSparseSpeculativeCandidates;
    const std::int32_t D = extent, N = shape.nodes, K = proposal_drafts(1);
    if (D < 1 || D > K || N < D + 2 || N > plan_.tree_nodes || shape.paths < 2 || shape.paths > plan_.neural_tree_paths ||
        static_cast<std::int32_t>(drafts_[0].size()) != D) {
        throw std::logic_error("Qwen4: a DFlash2 tree is outside its plan");
    }
    const TreeIo& io     = plan_.tree_io;
    auto* host_words     = static_cast<std::int32_t*>(tree_host_.data());
    const auto tree_word = [&](std::size_t offset) { return static_cast<std::int32_t*>(tree_device_.p) + offset; };
    // The proposal's sampler (dflash2_propose's: no mask, no failure word), so the tree's main chain is the
    // proposal's; and the row's extent, a tree row's.
    auto* configs = static_cast<ops::SamplingConfig*>(host_configs_.data());
    configs[0]           = lane.sampling;
    configs[0].mask      = {};
    configs[0].nonfinite = nullptr;
    upload_pinned(configs_.p, configs, sizeof(ops::SamplingConfig), s);
    host_words[io.current] = N - 1;
    upload_pinned(tree_word(io.current), host_words + io.current, 4, s);
    // The lattice of the proposal's first D positions (row 0's: position j's candidates at j * C).
    const execution::DFlash2TreeCall call{
        .candidates        = Tensor(dflash_device(dflash_io_.candidates), DType::I32, {C, D, 1}),
        .scores            = Tensor(dflash_device(dflash_io_.lattice_scores), DType::FP32, {C, D, 1}),
        .projected         = Tensor(dflash_device(dflash_io_.lattice_projected), DType::BF16,
                                    {dim(plan_.dflash2_config->selector_rank), D, 1}),
        .anchors           = Tensor(dflash_device(dflash_io_.anchors), DType::I32, {1}),
        .frontiers         = Tensor(dflash_device(dflash_io_.frontiers), DType::I32, {1}),
        .current_extents   = Tensor(tree_word(io.current), DType::I32, {1}),
        .configs           = static_cast<const ops::SamplingConfig*>(configs_.p),
        .shape             = {.nodes = N, .main_depth = D, .paths = shape.paths, .transport = false},
        .drafts            = Tensor(tree_word(io.drafts), DType::I32, {N - 1, 1}),
        .column_candidates = Tensor(tree_word(io.candidates), DType::I32, {C, N - 1, 1}),
        .proposal_q        = Tensor(tree_word(io.q), DType::FP32, {C, N - 1, 1}),
        .tree_rows         = Tensor(tree_word(io.row), DType::I32, {ops::kSpeculativeTreeRowWords, 1}),
        .tree_masks        = Tensor(tree_word(io.masks), DType::I32, {N, 1}),
        .valid_columns     = Tensor(tree_word(io.valid), DType::I32, {1})};
    drafter_->build_tree(call);
    CUDA_CHECK(cudaMemcpyAsync(host_words + io.drafts, tree_word(io.drafts), 4ULL * static_cast<std::size_t>(N - 1),
                               cudaMemcpyDeviceToHost, s));
    CUDA_CHECK(cudaMemcpyAsync(host_words + io.row, tree_word(io.row), sizeof(ops::SpeculativeTreeRow),
                               cudaMemcpyDeviceToHost, s));
    device_.synchronize();
    check_device_error();
    qwen3_5::detail::NgramTree tree;
    std::memcpy(&tree.row, host_words + io.row, sizeof(ops::SpeculativeTreeRow));
    tree.columns = static_cast<std::uint32_t>(tree.row.nodes);
    if (tree.row.nodes < 1 || tree.row.nodes > N || tree.row.paths < 1 || tree.row.paths > shape.paths ||
        tree.row.main_depth != D) {
        throw std::logic_error("Qwen4: the DFlash2 tree builder returned a row outside its shape");
    }
    tree.drafts.assign(host_words + io.drafts, host_words + io.drafts + (tree.columns - 1));
    // The main chain (columns 1..D) is the proposal's first D drafts, bit for bit (candidate_selector_tree).
    for (std::int32_t j = 0; j < D && j + 1 < static_cast<std::int32_t>(tree.columns); ++j) {
        if (tree.drafts[static_cast<std::size_t>(j)] != drafts_[0][static_cast<std::size_t>(j)]) {
            throw std::logic_error("Qwen4: a DFlash2 tree's main chain differs from its proposal");
        }
    }
    return tree;
}

void ProgramImpl::dflash2_propose(std::span<const std::uint32_t> lanes, const std::function<void()>& while_drafting) {
    const cudaStream_t s = device_.stream;
    const auto batch     = static_cast<std::int32_t>(lanes.size());
    const std::int32_t K = proposal_drafts(batch), W = K + 1;
    // Each row's block starts at its unprocessed anchor; the ring holds every earlier position. The
    // selector draws a sampled row's drafts with its seed (verify uploads the configs again, with
    // grammar masks, after this round's synchronize). The rows' drafts, candidates and laws stand at
    // stride K (row b's draft j at b * K + j).
    auto* configs = static_cast<ops::SamplingConfig*>(host_configs_.data());
    for (std::int32_t b = 0; b < batch; ++b) {
        const Lane& lane                     = lanes_[lanes[b]];
        dflash_host(dflash_io_.anchors)[b]   = lane.history.back();
        dflash_host(dflash_io_.frontiers)[b] = static_cast<std::int32_t>(lane.state_tokens);
        dflash_host(dflash_io_.valid)[b]     = W;
        dflash_host(dflash_io_.slots)[b]     = static_cast<std::int32_t>(lanes[b]);
        configs[b]                           = lane.sampling;
        configs[b].mask                      = {};
        configs[b].nonfinite                 = nullptr; // a draft's selection never fails the request
    }
    upload_pinned(dflash_device_.p, dflash_host_.data(), 4ULL * dflash_io_.ids, s);
    upload_pinned(configs_.p, configs, sizeof(ops::SamplingConfig) * batch, s);
    const execution::DFlash2ProposalCall call = dflash2_proposal_call(batch);
    replay(dflash_propose_graphs_[static_cast<std::size_t>(batch - 1)], [&] { drafter_->propose(call); });
    // The drafts and their probabilities (adjacent regions) in one copy.
    CUDA_CHECK(cudaMemcpyAsync(dflash_host(dflash_io_.drafts), dflash_device(dflash_io_.drafts),
                               4ULL * (dflash_io_.confidence - dflash_io_.drafts + static_cast<std::size_t>(K) * batch),
                               cudaMemcpyDeviceToHost, s));
    if (while_drafting) {
        device_.flush();
        while_drafting();
    }
    device_.synchronize();
    const auto* confidence = reinterpret_cast<const float*>(dflash_host(dflash_io_.confidence));
    for (std::int32_t b = 0; b < batch; ++b) {
        dflash_confident_[b] = K;
        for (std::int32_t j = 0; j < K; ++j) {
            dflash_drafts_[b][static_cast<std::size_t>(j)] = dflash_host(dflash_io_.drafts)[b * K + j];
            dflash_confidence_[b][static_cast<std::size_t>(j)] = confidence[b * K + j];
            if (dflash_confident_[b] == K && static_cast<double>(confidence[b * K + j]) < options_.draft_min_p) {
                dflash_confident_[b] = j;
            }
        }
    }
}

std::pair<std::size_t, std::size_t> ProgramImpl::dflash2_verify_planes(std::int32_t batch, std::int32_t K) {
    const cudaStream_t s     = device_.stream;
    constexpr std::int32_t C = ops::kSparseSpeculativeCandidates;
    bool copies              = false;
    for (std::int32_t b = 0; b < batch; ++b) { copies = copies || (from_ngram_[b] && !drafts_[b].empty()); }
    // Row b's plane j stands at (b * K + j) * C in both layouts when K is the proposal's.
    const std::int32_t proposed = proposal_drafts(batch);
    if (!copies && K == proposed) { return {dflash_io_.candidates, dflash_io_.q}; }
    std::int32_t* host_candidates = dflash_host(dflash_io_.verify_candidates);
    auto* host_q                  = reinterpret_cast<float*>(dflash_host(dflash_io_.verify_q));
    for (std::int32_t b = 0; b < batch; ++b) {
        const auto n = static_cast<std::int32_t>(drafts_[b].size());
        if (n == 0) { continue; }
        const std::size_t row = static_cast<std::size_t>(b) * K * C;
        if (from_ngram_[b]) {
            for (std::int32_t j = 0; j < n; ++j) {
                const std::int32_t token = drafts_[b][static_cast<std::size_t>(j)];
                for (std::int32_t c = 0; c < C; ++c) {
                    host_candidates[row + j * C + c] = (token + c) % token_domain_;
                    host_q[row + j * C + c]          = c == 0 ? 1.0F : 0.0F;
                }
            }
            upload_pinned(dflash_device(dflash_io_.verify_candidates + row), host_candidates + row, 4ULL * C * n, s);
            upload_pinned(dflash_device(dflash_io_.verify_q + row), host_q + row, 4ULL * C * n, s);
            continue;
        }
        const std::size_t from = static_cast<std::size_t>(b) * proposed * C;
        CUDA_CHECK(cudaMemcpyAsync(dflash_device(dflash_io_.verify_candidates + row), dflash_device(dflash_io_.candidates + from),
                                   4ULL * C * n, cudaMemcpyDeviceToDevice, s));
        CUDA_CHECK(cudaMemcpyAsync(dflash_device(dflash_io_.verify_q + row), dflash_device(dflash_io_.q + from),
                                   4ULL * C * n, cudaMemcpyDeviceToDevice, s));
    }
    return {dflash_io_.verify_candidates, dflash_io_.verify_q};
}

execution::DFlash2ContextCall ProgramImpl::dflash2_context_call(std::int32_t batch, std::int32_t W) {
    auto* io = static_cast<std::byte*>(io_device_.p);
    // The round's features [F, W, batch] (column b * W + j), its positions [W, batch] and lanes, and
    // each row's committed column count; the launch covers every count 0..W.
    return {.features  = dflash_feature_columns(0, W * batch).view({dflash_feature_rows(), W, batch}),
            .positions = Tensor(io + io_layout_.positions, DType::I32, {W, batch}),
            .counts    = Tensor(spec_device(spec_layout_.commit), DType::I32, {batch}),
            .slots     = Tensor(io + io_layout_.slots, DType::I32, {batch}),
            .min_count = 0,
            .max_count = static_cast<std::uint32_t>(W)};
}

void ProgramImpl::dflash2_settle_frontiers(std::span<const SequenceHandle> rows, const std::int32_t* commit) {
    for (std::size_t b = 0; b < rows.size(); ++b) {
        Lane& lane = lanes_[ContractAccess::lane(rows[b])];
        if (commit[b] > 0) { lane.dflash_frontier = lane.state_tokens; }
    }
}

void ProgramImpl::dflash2_catch_up(std::span<const SequenceHandle> rows, std::int32_t W, const std::int32_t* commit) {
    const auto batch                          = static_cast<std::int32_t>(rows.size());
    const execution::DFlash2ContextCall call = dflash2_context_call(batch, W);
    replay(dflash_context_graphs_[static_cast<std::size_t>(batch - 1) * max_width_ + (W - 1)],
           [&] { drafter_->materialize(call); });
    dflash2_settle_frontiers(rows, commit);
}

void ProgramImpl::dflash2_wait_copies(const Lane& lane) {
    // The drafter group's events are the last of a restore's and a copy-out's (layer order).
    for (const std::span<const cudaEvent_t> events : prefix_waits(lane)) {
        if (!events.empty()) { CUDA_CHECK(cudaStreamWaitEvent(device_.stream, events.back(), 0)); }
    }
}

void ProgramImpl::dflash2_context(std::int32_t column, std::int32_t n, std::int32_t first, std::int32_t slot) {
    if (n <= 0) { return; }
    const cudaStream_t s    = device_.stream;
    std::int32_t* positions = dflash_host(dflash_io_.context_positions);
    for (std::int32_t i = 0; i < n; ++i) { positions[i] = first + i; }
    *dflash_host(dflash_io_.context_count) = n;
    *dflash_host(dflash_io_.context_slot)  = slot;
    upload_pinned(dflash_device(dflash_io_.context_positions), positions,
                  4ULL * (dflash_io_.context_slot + 1 - dflash_io_.context_positions), s);
    const execution::DFlash2ContextCall call{
        .features  = dflash_feature_columns(column, n).view({dflash_feature_rows(), n, 1}),
        .positions = Tensor(dflash_device(dflash_io_.context_positions), DType::I32, {n, 1}),
        .counts    = Tensor(dflash_device(dflash_io_.context_count), DType::I32, {1}),
        .slots     = Tensor(dflash_device(dflash_io_.context_slot), DType::I32, {1}),
        .min_count = static_cast<std::uint32_t>(n),
        .max_count = static_cast<std::uint32_t>(n)};
    drafter_->materialize(call);
}

void ProgramImpl::dflash2_call_context(std::int32_t batch, std::int32_t width) {
    if (batch != 1) { throw std::logic_error("Qwen4 DFlash2: a prefill call or forced tokens of several rows"); }
    // The call's staged positions (sequential) and lane, as forward_call left its features.
    const auto* positions  = reinterpret_cast<const std::int32_t*>(host_io() + io_layout_.positions);
    const auto* slots      = reinterpret_cast<const std::int32_t*>(host_io() + io_layout_.slots);
    const auto [column, n] = dflash_call_region(width);
    // A restore into the lane's ring or a copy-out of it (a tap after its previous call) lands first.
    dflash2_wait_copies(lanes_.at(static_cast<std::size_t>(slots[0])));
    dflash2_context(column, n, positions[width - n], slots[0]);
}

void ProgramImpl::dflash2_walk_features(std::size_t first, std::size_t end, std::uint32_t layer, const Tensor& residual) {
    // The span's last window [from, T) lands in the call region; this group holds columns [lo, hi).
    const std::int32_t T    = walk_.offsets.back() + walk_.widths.back();
    const std::int32_t from = T - std::min(T, dim(plan_.dflash2_config->window));
    const std::int32_t lo = walk_.offsets[first], hi = walk_.offsets[end - 1] + walk_.widths[end - 1];
    const std::int32_t a = std::max(lo, from);
    if (a >= hi) { return; }
    forward_->capture_draft_features(layer, residual.slice(1, a - lo, hi - a),
                                     dflash_feature_columns(plan_.dflash_round_columns + (a - from), hi - a));
}

std::optional<execution::MixerCapture> ProgramImpl::dflash2_walk_capture(std::size_t c) {
    // A drafter tapping mixer inputs: the span's last window [from, T) lands in the call region, as
    // dflash2_walk_features places a stream mean, from each chunk's mixer inputs.
    if (!dflash2_ || !forward_->taps_mixer_inputs()) { return std::nullopt; }
    const std::int32_t T    = walk_.offsets.back() + walk_.widths.back();
    const std::int32_t from = T - std::min(T, dim(plan_.dflash2_config->window));
    return execution::MixerCapture{dflash_feature_columns(plan_.dflash_round_columns, T - from), from,
                                   walk_.offsets[c]};
}

void ProgramImpl::dflash2_walk_context(Lane& lane, std::uint32_t index) {
    const std::int32_t T = walk_.offsets.back() + walk_.widths.back();
    const std::int32_t n = std::min(T, dim(plan_.dflash2_config->window));
    // Copies of the ring land first: a restore or copy-out still in flight, and the span's inner taps
    // (each copied the ring during the span).
    dflash2_wait_copies(lane);
    for (const LayerWalk::Tap& tap : walk_.taps) {
        if (tap.staged == 0) { continue; }
        if (const auto events = prefix_->staged_events(tap.staged); !events.empty()) {
            CUDA_CHECK(cudaStreamWaitEvent(device_.stream, events.back(), 0));
        }
    }
    dflash2_context(plan_.dflash_round_columns, n, walk_.begins.front() + T - n, static_cast<std::int32_t>(index));
    lane.dflash_frontier = lane.state_tokens;
}

} // namespace infernix::models::qwen4::detail
