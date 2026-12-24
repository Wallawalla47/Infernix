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
#include "core/pinned_upload.h"

#include "models/qwen4/program/ngram_tree_testing.h"

#include "core/dtype.h"

#include <array>
#include <algorithm>
#include <cmath>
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
    drafter_ = std::make_unique<RoundDrafter>();
    auto* error = static_cast<std::uint32_t*>(device_error_.data());
    if (plan_.dspine2) {
        // DSpine2 reads the target's own state at its frontier: its paged K/V and its GDN states, a lane's slot. Its
        // hops' branches run on the shared expert's stream, idle between Forward calls.
        execution::DSpine2SideStream side;
        if (overlap_.shared_stream != nullptr) {
            for (auto& event : overlap_.dspine2_events) {
                if (event == nullptr) { CUDA_CHECK(cudaEventCreateWithFlags(&event, cudaEventDisableTiming)); }
            }
            side = {overlap_.shared_stream, overlap_.dspine2_events};
        }
        drafter_->dspine2 = std::make_unique<execution::DSpine2>(parameters_, *parameters_.model.config().dspine2,
                                                                 device_, *work_, ring.front(), dspine2_kv_, *gdn_,
                                                                 options_.max_context, error, side);
        return;
    }
    // --lm-head-draft binds the proposal head; the drafts then read it instead of the text head.
    const ProposalHead head = parameters_.draft_head.rows ? ProposalHead::Optimized : ProposalHead::Full;
    drafter_->dflash2 = std::make_unique<execution::DFlash2>(parameters_, *parameters_.model.config().dflash2, head,
                                                             device_, *work_, std::move(ring), options_.max_context, error);
}

std::int32_t ProgramImpl::proposal_drafts(std::int32_t batch) const noexcept {
    const bool rows = row_speculation_ && batch >= 2 && batch <= plan_.verify_rows && plan_.dflash2_config->causal;
    if (!rows) { return dflash_k_; }
    if (rows_packed_) { return std::min(dflash_k_, packed_proposal_drafts(batch)); }
    return rows_ceiling(batch) > 0 ? rows_ceiling(batch) : dflash_k_;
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
        // DSpine2 has no selector projection (its trees rank by the kept scores alone).
        if (plan_.dflash2_config->selector_rank != 0) {
            call.lattice_projected = Tensor(dflash_device(dflash_io_.lattice_projected), DType::BF16,
                                            {dim(plan_.dflash2_config->selector_rank), K, 1});
        }
    }
    return call;
}

runtime::speculative::NgramTree ProgramImpl::dflash2_tree(std::uint32_t index, std::int32_t extent, NeuralTreeShape shape) {
    const cudaStream_t s     = device_.stream;
    Lane& lane               = lanes_[index];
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
        .projected         = plan_.dflash2_config->selector_rank != 0
                                     ? Tensor(dflash_device(dflash_io_.lattice_projected), DType::BF16,
                                              {dim(plan_.dflash2_config->selector_rank), D, 1})
                                     : Tensor{},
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
        .valid_columns     = Tensor(tree_word(io.valid), DType::I32, {1}),
        .laws              = Tensor(dflash_device(dflash_io_.q), DType::FP32, {C, D, 1}),
        .chain             = Tensor(dflash_device(dflash_io_.drafts), DType::I32, {D, 1})};
    drafter_->build_tree(call);
    const std::array<PinnedResult, 2> tree_words{
        PinnedResult{host_words + io.drafts, tree_word(io.drafts), 4ULL * static_cast<std::size_t>(N - 1)},
        PinnedResult{host_words + io.row, tree_word(io.row), sizeof(ops::SpeculativeTreeRow)}};
    store_pinned_group(tree_words, s);
    device_.synchronize();
    check_device_error();
    runtime::speculative::NgramTree tree;
    std::memcpy(&tree.row, host_words + io.row, sizeof(ops::SpeculativeTreeRow));
    tree.columns = static_cast<std::uint32_t>(tree.row.nodes);
    if (tree.row.nodes < 1 || tree.row.nodes > N || tree.row.paths < 1 || tree.row.paths > shape.paths ||
        tree.row.main_depth != D) {
        throw std::logic_error("Qwen4: the DFlash2 tree builder returned a row outside its shape");
    }
    // A sampled request's top-k, top-p and min-p can leave one token at every node: no branch grows. The round then verifies its
    // chain, and the lane learns that a tree brought nothing (neural_tree_choice).
    if (tree.row.paths < 2) {
        lane.neural_tree_gain = (1.0 - kAcceptanceWeight) * lane.neural_tree_gain + kAcceptanceWeight;
        return {};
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

std::span<const std::int32_t> ProgramImpl::tail_gates(std::int32_t batch) const noexcept {
    if (!plan_.dspine2 || batch != 1 || !options_.auto_draft_length) { return {}; }
    return kTailGates;
}

void ProgramImpl::run_proposal(std::int32_t batch) {
    const execution::DFlash2ProposalCall call = dflash2_proposal_call(batch);
    DecodeGraph& graph                        = dflash_propose_graphs_[static_cast<std::size_t>(batch - 1)];
    const std::span<const std::int32_t> gates = tail_gates(batch);
    if (gates.empty()) {
        replay(graph, [&] { drafter_->propose(call); });
        return;
    }
    const std::int32_t K = call.width - 1, pieces = static_cast<std::int32_t>(gates.size()) + 1;
    const auto begin = [&](std::int32_t j) { return j == 0 ? 0 : gates[static_cast<std::size_t>(j - 1)]; };
    const auto end   = [&](std::int32_t j) { return j + 1 == pieces ? K : gates[static_cast<std::size_t>(j)]; };
    auto* confidence = reinterpret_cast<float*>(dflash_device(dflash_io_.confidence));
    const auto* gate = reinterpret_cast<const GraphGateDraftLength*>(dflash_device(dflash_io_.gate));
    replay_gated(
        graph, pieces,
        [&](std::int32_t j) {
            if (j == 0) { drafter_->dspine2->propose_block(call); }
            for (std::int32_t step = begin(j); step < end(j); ++step) { drafter_->dspine2->propose_tail(step); }
        },
        [&](std::int32_t j, cudaGraphConditionalHandle next) {
            launch_graph_gate_draft_length(confidence, end(j), K, gate, next, device_.stream);
        });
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
    const bool gated = !tail_gates(batch).empty();
    if (gated) {
        GraphGateDraftLength gate{};
        const auto& accept = lanes_[lanes[0]].dflash_calibration.accept;
        for (std::size_t i = 0; i < accept.size(); ++i) { gate.accept[i] = static_cast<float>(accept[i]); }
        gate.onward = kTailOnwardAcceptance;
        gate.round  = static_cast<float>(1.0 + dflash_proposal_cost() - kDSpine2TailStepCost * K);
        gate.step   = static_cast<float>(kDSpine2TailStepCost);
        gate.column = static_cast<float>(dflash_draft_cost());
        static_assert(sizeof(gate.accept) / sizeof(float) == runtime::speculative::DraftCalibration::kBins);
        std::memcpy(dflash_host(dflash_io_.gate), &gate, sizeof(gate));
    }
    upload_pinned(dflash_device_.p, dflash_host_.data(), 4ULL * dflash_io_.ids, s);
    upload_pinned(configs_.p, configs, sizeof(ops::SamplingConfig) * batch, s);
    run_proposal(batch);
    // The drafts and their probabilities (adjacent regions) in one copy.
    const PinnedResult drafted{dflash_host(dflash_io_.drafts), dflash_device(dflash_io_.drafts),
                               4ULL * (dflash_io_.confidence - dflash_io_.drafts + static_cast<std::size_t>(K) * batch)};
    store_pinned_group({&drafted, 1}, s);
    if (while_drafting) {
        device_.flush();
        while_drafting();
    }
    device_.synchronize();
    const auto* confidence = reinterpret_cast<const float*>(dflash_host(dflash_io_.confidence));
    for (std::int32_t b = 0; b < batch; ++b) {
        // A gated tail left NaN after the drafts it made; the words past it are an earlier round's.
        std::int32_t made = K;
        if (gated) {
            made = 0;
            while (made < K && !std::isnan(confidence[made])) { ++made; }
        }
        if (b == 0) { dflash_made_ = made; }
        dflash_confident_[b] = made;
        for (std::int32_t j = 0; j < made; ++j) {
            dflash_drafts_[b][static_cast<std::size_t>(j)] = dflash_host(dflash_io_.drafts)[b * K + j];
            dflash_confidence_[b][static_cast<std::size_t>(j)] = confidence[b * K + j];
            if (dflash_confident_[b] == made && static_cast<double>(confidence[b * K + j]) < options_.draft_min_p) {
                dflash_confident_[b] = j;
            }
        }
    }
}

std::pair<std::size_t, std::size_t> ProgramImpl::dflash2_verify_planes(std::int32_t batch, std::int32_t K, const Tensor& drafts) {
    const cudaStream_t s     = device_.stream;
    constexpr std::int32_t C = ops::kSparseSpeculativeCandidates;
    bool copies = false, neural = false;
    for (std::int32_t b = 0; b < batch; ++b) {
        const bool drafting = !drafts_[b].empty();
        copies              = copies || (drafting && from_ngram_[b]);
        neural              = neural || (drafting && !from_ngram_[b]);
    }
    // Row b's plane j stands at (b * K + j) * C in both layouts when K is the proposal's, and row 0's at any K the proposal's
    // planes hold: the round reads them there, the copies' laws written over what the proposal left at their rows. At another K
    // the proposal's rows move to the verification's planes first.
    const std::int32_t proposed = proposal_drafts(batch);
    const bool in_place         = K == proposed || (batch == 1 && K <= dflash_k_);
    const std::size_t at_candidates = in_place ? dflash_io_.candidates : dflash_io_.verify_candidates;
    const std::size_t at_q          = in_place ? dflash_io_.q : dflash_io_.verify_q;
    if (!in_place && neural) {
        const std::size_t kept = 4ULL * C * static_cast<std::size_t>(std::min(K, proposed));
        for (const auto [from, to] : {std::pair{dflash_io_.candidates, at_candidates}, std::pair{dflash_io_.q, at_q}}) {
            CUDA_CHECK(cudaMemcpy2DAsync(dflash_device(to), 4ULL * C * static_cast<std::size_t>(K), dflash_device(from),
                                         4ULL * C * static_cast<std::size_t>(proposed), kept, static_cast<std::size_t>(batch),
                                         cudaMemcpyDeviceToDevice, s));
        }
    }
    if (copies) {
        Tensor candidates(dflash_device(at_candidates), DType::I32, {C, K, batch});
        Tensor q(dflash_device(at_q), DType::FP32, {C, K, batch});
        ops::speculative_one_hot_proposals(Tensor(spec_device(spec_layout_.keep_laws), DType::I32, {batch}), drafts, token_domain_,
                                           candidates, q, s);
    }
    return {at_candidates, at_q};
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
        if (commit[b] > 0) { context_advanced(lane, static_cast<std::uint32_t>(commit[b])); }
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
    context_advanced(lane, static_cast<std::uint32_t>(n));
}

double ProgramImpl::known_tokens(std::size_t row, const Lane& lane, std::span<const double> tokens, std::int32_t extent, std::int32_t k,
                                 std::int32_t known) const noexcept {
    if (from_ngram_[row] || !chained_confidence(lane)) { return tokens[static_cast<std::size_t>(k)]; }
    return runtime::speculative::expected_draft_tokens(
        lane.dflash_calibration, std::span<const float>(dflash_confidence_[row].data(), static_cast<std::size_t>(extent)), k, known,
        kTailOnwardAcceptance);
}

std::int32_t ProgramImpl::dflash2_pair_width(std::span<const std::uint32_t> lanes, std::span<const std::int32_t> extents) {
    std::array<std::array<double, kPairMaxDrafts + 1>, 2> tokens{};
    std::int32_t least = 0, most = 0;
    for (std::size_t b = 0; b < 2; ++b) {
        const Lane& lane = lanes_[lanes[b]];
        const std::int32_t n = extents[b];
        most                 = std::max(most, n);
        const double p       = from_ngram_[b] && ngram_bucket_[b] >= 0
                                   ? lane.ngram_accept[static_cast<std::size_t>(ngram_bucket_[b])]
                                   : 0.0;
        if (from_ngram_[b]) { least = std::max(least, n); }
        double reach = 1.0;
        tokens[b][0] = 1.0;
        for (std::int32_t k = 1; k <= kPairMaxDrafts; ++k) {
            const auto at = static_cast<std::size_t>(k);
            if (k > n) {
                tokens[b][at] = tokens[b][at - 1];
            } else if (from_ngram_[b]) {
                reach *= p;
                tokens[b][at] = tokens[b][at - 1] + reach;
            } else {
                tokens[b][at] = runtime::speculative::expected_draft_tokens(
                    lane.dflash_calibration,
                    std::span<const float>(dflash_confidence_[b].data(), static_cast<std::size_t>(n)), k);
            }
        }
    }
    std::int32_t best = 0;
    if (chained_confidence(lanes_[lanes[0]]) || chained_confidence(lanes_[lanes[1]])) {
        best = runtime::speculative::sequential_draft_length(least, most, [&](std::int32_t k, std::int32_t known) {
            return (known_tokens(0, lanes_[lanes[0]], tokens[0], extents[0], k, known) +
                    known_tokens(1, lanes_[lanes[1]], tokens[1], extents[1], k, known)) /
                   (1.0 + kDFlashPairProposalCost + kDFlashPairDraftCost * k);
        });
    } else {
        best = runtime::speculative::pair_draft_width(tokens[0], tokens[1], least, most, kDFlashPairDraftCost, kDFlashPairProposalCost);
    }
    if (++pair_policy_rounds_ % kProbeInterval == 0) { best = std::min(best + 1, most); }
    return best;
}

std::int32_t ProgramImpl::rows_max_columns() noexcept {
    static const std::int32_t columns = [] {
        try {
            return static_cast<std::int32_t>(temporary_switches::integer("INFERNIX_TMP_ROWS_MAX_COLUMNS",
                                                                         kRowsMaxColumns, 2, kRowsColumnLimit));
        } catch (...) {
            return kRowsMaxColumns;
        }
    }();
    return columns;
}

bool ProgramImpl::rows_packed(const ProgramOptions& o, const DeviceLayout& d) noexcept {
    // The round's arrays hold max_width columns a lane, so a drafter of shorter blocks keeps rectangles.
    return o.resident_experts && o.auto_draft_length && d.dflash2 && !d.dspine2 && !d.mtp && d.max_width >= kPackedColumns / 2;
}

void ProgramImpl::record_rows_cycle(std::int32_t rows, std::int32_t width, double seconds) {
    RowsCycles& c = rows_cycles_[static_cast<std::size_t>(rows)];
    auto& mean    = c.seconds[static_cast<std::size_t>(width)];
    auto& n       = c.samples[static_cast<std::size_t>(width)];
    // A cycle that held an idle gap or another call (a prefill chunk, an admission) is not a round's.
    if (n >= kTimeSamples ? seconds > kCycleGapRatio * mean : seconds > kFirstCycleSeconds) { return; }
    mean = n == 0 ? seconds : n < kTimeSamples ? mean + (seconds - mean) / static_cast<double>(n + 1)
                                               : (1.0 - kTimeWeight) * mean + kTimeWeight * seconds;
    n    = std::min<std::uint32_t>(n + 1U, 1U << 30);
    // A resident row count without a prior priced its rounds on the column guess until its plain cycle was
    // measured: its speed-up average restarts there, so the gate reads measured costs only. Offloaded experts keep
    // the gate they were measured with (2026-12-05/06).
    if (options_.resident_experts && width == 1 && n == kTimeSamples && !rows_prior(rows)) { c.gain_rounds = 0; }
}

bool ProgramImpl::rows_propose(std::int32_t rows) {
    RowsCycles& c = rows_cycles_[static_cast<std::size_t>(rows)];
    if (options_.auto_draft_length && options_.resident_experts && !rows_prior(rows) &&
        c.rounds > 0 && c.probe.take(c.samples[1], kTimeSamples, kRowsProbe)) {
        ++c.plain;
        return false;
    }
    if (!options_.auto_draft_length || c.rounds < kRowsGateRounds || c.gain >= kRowsGainFloor) { return true; }
    if (++c.gated % kRowsProbe == 0) { return true; }
    ++c.plain;
    return false;
}

std::int32_t ProgramImpl::rows_width(std::span<const std::uint32_t> lanes, std::span<const std::int32_t> extents) {
    const auto rows        = static_cast<std::int32_t>(lanes.size());
    const std::int32_t cap = rows_ceiling(rows);
    std::array<std::array<double, kRowsColumnLimit>, kRowsRowLimit> tokens{};
    std::int32_t least = 0, most = 0;
    for (std::int32_t b = 0; b < rows; ++b) {
        const Lane& lane     = lanes_[lanes[static_cast<std::size_t>(b)]];
        const std::int32_t n = std::min(extents[static_cast<std::size_t>(b)], cap);
        most                 = std::max(most, n);
        const double p       = from_ngram_[static_cast<std::size_t>(b)] && ngram_bucket_[static_cast<std::size_t>(b)] >= 0
                                   ? lane.ngram_accept[static_cast<std::size_t>(ngram_bucket_[static_cast<std::size_t>(b)])]
                                   : 0.0;
        if (from_ngram_[static_cast<std::size_t>(b)]) { least = std::max(least, n); }
        auto& row  = tokens[static_cast<std::size_t>(b)];
        double reach = 1.0;
        row[0]       = 1.0;
        for (std::int32_t k = 1; k <= cap; ++k) {
            const auto at = static_cast<std::size_t>(k);
            if (k > n) {
                row[at] = row[at - 1];
            } else if (from_ngram_[static_cast<std::size_t>(b)]) {
                reach *= p;
                row[at] = row[at - 1] + reach;
            } else {
                row[at] = runtime::speculative::expected_draft_tokens(
                    lane.dflash_calibration,
                    std::span<const float>(dflash_confidence_[static_cast<std::size_t>(b)].data(), static_cast<std::size_t>(n)), k);
            }
        }
    }
    least = std::min(least, most);
    std::int32_t best = least;
    double best_score = -1.0, best_drafting = 0.0;
    for (std::int32_t k = least; k <= most; ++k) {
        double sum = 0.0;
        for (std::int32_t b = 0; b < rows; ++b) { sum += tokens[static_cast<std::size_t>(b)][static_cast<std::size_t>(k)]; }
        // The proposal is spent: K = 0 still pays it on top of a plain round (dflash_proposal_cost() of one), as
        // every drafted width's measured cycle does. Priced as a plain round alone, K = 0 took a quarter of the
        // rounds of four rows that one draft a row would have sped up (sampled, 5.78 s against 5.47, 2026-12-04).
        const double score = sum / (k == 0 ? 1.0 + dflash_proposal_cost() : rows_cost(rows, 1 + k));
        if (k >= 1) { best_drafting = std::max(best_drafting, sum / rows_cost(rows, 1 + k)); }
        if (score > best_score) {
            best_score = score;
            best       = k;
        }
    }
    if (std::any_of(lanes.begin(), lanes.end(), [&](std::uint32_t lane) { return chained_confidence(lanes_[lane]); })) {
        best = runtime::speculative::sequential_draft_length(least, most, [&](std::int32_t k, std::int32_t known) {
            double sum = 0.0;
            for (std::size_t b = 0; b < lanes.size(); ++b) {
                sum += known_tokens(b, lanes_[lanes[b]], tokens[b], std::min(extents[b], cap), k, known);
            }
            return sum / (k == 0 ? 1.0 + dflash_proposal_cost() : rows_cost(rows, 1 + k));
        });
    }
    RowsCycles& c = rows_cycles_[static_cast<std::size_t>(rows)];
    if (most >= 1) {
        const double gain = best_drafting / static_cast<double>(rows);
        // The mean of the first 1 / kRowsGainWeight drafted rounds, then the slow average.
        const double weight = std::max(kRowsGainWeight, 1.0 / static_cast<double>(c.gain_rounds + 1));
        c.gain              = c.gain_rounds == 0 ? gain : (1.0 - weight) * c.gain + weight * gain;
    }
    ++c.gain_rounds;
    if (++c.rounds % kProbeInterval == 0) { best = std::min(best + 1, most); }
    ++c.widths[static_cast<std::size_t>(1 + best)];
    if (c.rounds % kRowsReport == 0) { report_rows(rows); }
    return best;
}

std::int32_t ProgramImpl::mtp_rows_length(std::span<const std::uint32_t> lanes) {
    const auto rows        = static_cast<std::int32_t>(lanes.size());
    const std::int32_t cap = rows_ceiling(rows);
    bool live              = false;
    for (const std::uint32_t lane : lanes) { live = live || drafter_live(lanes_[lane]); }
    if (!live || cap <= 0) { return 0; }
    if (!options_.auto_draft_length) { return cap; }
    // Until this row count has kTimeSamples plain cycles, every kRowsProbe-th round stays plain to measure one:
    // a plain cycle is recorded only on a round that drafted nothing, and the prior (DFlash2's, with its
    // proposal, or the 0.45-a-column guess where it has none) would otherwise price drafting for good.
    RowsCycles& c = rows_cycles_[static_cast<std::size_t>(rows)];
    if (c.samples[1] < kTimeSamples && ++c.gated % kRowsProbe == 0) {
        ++c.plain;
        ++c.widths[1];
        return 0;
    }
    std::array<double, kRowsColumnLimit> reach{};
    reach.fill(1.0);
    double tokens = static_cast<double>(rows), best_score = tokens, best_drafting = 0.0;
    std::int32_t best = 0;
    for (std::int32_t k = 1; k <= cap; ++k) {
        for (std::int32_t b = 0; b < rows; ++b) {
            const Lane& lane = lanes_[lanes[static_cast<std::size_t>(b)]];
            if (!drafter_live(lane)) { continue; }
            auto& r = reach[static_cast<std::size_t>(b)];
            r *= lane.mtp_accept[static_cast<std::size_t>(k - 1)];
            tokens += r;
        }
        const double score = tokens / rows_cost(rows, 1 + k);
        best_drafting      = std::max(best_drafting, score);
        if (score > best_score) {
            best_score = score;
            best       = k;
        }
    }
    const double gain   = best_drafting / static_cast<double>(rows);
    const double weight = std::max(kRowsGainWeight, 1.0 / static_cast<double>(c.rounds + 1));
    c.gain              = c.rounds == 0 ? gain : (1.0 - weight) * c.gain + weight * gain;
    if (++c.rounds % kProbeInterval == 0) { best = std::min(best + 1, cap); }
    if (best == 0) { ++c.plain; }
    ++c.widths[static_cast<std::size_t>(1 + best)];
    if (c.rounds % kRowsReport == 0) { report_rows(rows); }
    return best;
}

void ProgramImpl::report_rows(std::int32_t rows) {
    RowsCycles& c = rows_cycles_[static_cast<std::size_t>(rows)];
    std::string widths, cycles;
    // A rectangle's columns a row, or a packed round's in all (T); 1 a plain round.
    const char* const name = rows_packed_ ? "T" : "W";
    for (std::int32_t w = 1; w <= (rows_packed_ ? kPackedColumns : rows_columns(rows) / rows); ++w) {
        const auto at = static_cast<std::size_t>(w);
        if (c.widths[at] != 0) { widths += " " + std::string(name) + std::to_string(w) + ":" + std::to_string(c.widths[at]); }
        if (c.samples[at] != 0) {
            char cell[48];
            std::snprintf(cell, sizeof(cell), " %s%d %.2f ms", name, w, 1e3 * c.seconds[at]);
            cycles += cell;
        }
    }
    char text[640];
    std::snprintf(text, sizeof(text),
                  "%s, rounds of %d rows: widths%s; %llu rounds plain by the gate (%u plain-cycle probes, %u plain "
                  "cycles lost to a row change or an interruption); cycles%s; expected speed-up of drafting %.2f",
                  mtp_ ? "mtp-rows" : "dflash2-rows", rows, widths.c_str(), static_cast<unsigned long long>(c.plain),
                  c.probe.attempts, c.probe.lost_cycles, cycles.c_str(), c.gain);
    diagnostic(text, DiagnosticLevel::Debug);
    c.widths = {};
    c.plain  = 0;
}

} // namespace infernix::models::qwen4::detail
