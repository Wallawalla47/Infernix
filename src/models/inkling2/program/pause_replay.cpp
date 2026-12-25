#include "models/inkling2/program/program_impl.h"

namespace infernix::models::inkling2::detail {

bool ProgramImpl::start_pause(SequenceHandle sequence) {
    if (binding_ || pause_ || pending_) { return false; }
    const std::uint32_t index = lane_of(sequence);
    Lane& lane                = lanes_[index];
    {
        const auto wait = Clock::now();
        CUDA_CHECK(cudaStreamSynchronize(device_.stream));
        wait_ns_ += elapsed_ns(wait);
    }
    settle_prefill_events(lane, true); // synchronized above: the copy below holds no events
    {
        CommitRowResult stats;
        speculative_of(lane, stats);
        pause_timings_     = timings(lane);
        pause_speculative_ = std::move(stats.speculative);
    }
    auto saved       = std::make_unique<ResumeStateImpl>();
    saved->target    = lane.replay ? lane.replay_target : lane.processed;
    saved->generated = lane.replay || lane.processed >= lane.prompt_tokens;
    // The lane's state at its frontier (a replay short of its target publishes what it has rebuilt).
    saved->capture = pause_publish(index);
    // What the resume binds from: the request, without its device references.
    saved->lane                = lane;
    saved->lane.bound          = false;
    saved->lane.replay         = false;
    saved->lane.processed      = 0;
    saved->lane.prefix.path    = {};
    saved->lane.prefix.taps    = {};
    saved->lane.prefix.restore.reset();
    saved->lane.prefix.capture = 0;
    saved->lane.constraint_round.clear();
    if (prefix_) { saved->published = ledger_.pause(lane.prefix); }
    static_cast<runtime::paged_prefix::Publication&>(saved->lane.prefix) = {};
    release(index, true);
    const std::uint32_t frontier = saved->target;
    pause_.emplace(ContractAccess::resume(std::move(saved), frontier));
    return true;
}

void ProgramImpl::ledger_keys(Lane& lane) {
    namespace pc    = runtime::prefix_cache;
    Lane::Prefix& p = lane.prefix;
    const bool cut  = lane.gate == Lane::Gate::Cut; // --dynamic-ablation: a cut request's state is never a stock one's
    if (o_.reply_cache) {
        p.salt = cut ? cut_extra(lane.image_key) : lane.image_key; // every image lies in the prompt, before these blocks' ends
    } else {
        // Never 0 and never an image key: the high bit set, the prompt's length mixed in below it.
        p.salt = (std::uint64_t{1} << 63U) | ((0x6465636f64650000ULL ^ (std::uint64_t{lane.prompt_tokens} * 0x9E3779B97F4A7C15ULL)) >> 1U);
        if (cut) { p.salt = (std::uint64_t{1} << 63U) | (cut_extra(p.salt) >> 1U); }
    }
    p.extras.resize(p.hashes.size(), 0U);
    const std::size_t blocks = lane.tokens.size() / pc::kBlockTokens;
    while (p.hashes.size() < blocks) {
        const std::size_t bi           = p.hashes.size();
        const std::uint64_t parent     = bi == 0 ? pc::kRootLookupHash : p.hashes[bi - 1];
        const std::span<const TokenId> tokens(lane.tokens.data() + bi * pc::kBlockTokens, pc::kBlockTokens);
        p.hashes.push_back(pc::block_lookup_hash(parent, tokens, p.salt));
        p.extras.push_back(p.salt);
    }
}

std::uint64_t ProgramImpl::pause_publish(std::uint32_t idx) {
    Lane& lane = lanes_[idx];
    namespace pc     = runtime::prefix_cache;
    Lane::Prefix& p  = lane.prefix;
    const std::uint32_t F = lane.processed;
    if (!prefix_ || !p.reuse || !ledger_.usable() || F == 0) { return 0; }
    ledger_keys(lane);
    publish_blocks(idx, F);
    if (!p.reuse) { return 0; } // bf16p: a row with no packed form
    const std::uint32_t k = F / pc::kBlockTokens;
    const bool shared     = F <= lane.prompt_tokens;
    const bool keyed      = o_.reply_cache || shared || k > lane.prompt_tokens / pc::kBlockTokens;
    if (!keyed || p.path.size() < k || std::find(p.frontiers.begin(), p.frontiers.end(), F) != p.frontiers.end()) {
        return 0;
    }
    const std::size_t before = p.captures.size();
    capture_tap(idx, F, pc::SnapshotKind::Endpoint, true);
    return p.captures.size() != before ? p.captures.back() : 0U;
}

std::exception_ptr ProgramImpl::keep_reply(std::uint32_t idx) noexcept {
    namespace pc    = runtime::prefix_cache;
    Lane& lane      = lanes_[idx];
    Lane::Prefix& p = lane.prefix;
    const std::uint32_t F = lane.processed;
    // The last token is pending: forced tokens the model has not read, or a replay, leave no such state.
    // A decision (publish_endpoint) has no next turn.
    if (!o_.reply_cache || !lane.options.publish_endpoint || !prefix_ || !p.reuse || p.withdraw || !ledger_.usable() || lane.replay || F <= lane.prompt_tokens ||
        lane.tokens.size() != F + std::size_t{1} || excluded(image_spans(lane.images), F)) {
        return {};
    }
    std::uint32_t below = p.base;
    for (const std::uint32_t f : p.frontiers) { below = std::max(below, f); }
    if (F < below + pc::kBlockTokens) { return {}; } // fewer do not pay for the image's copy
    try {
        ledger_keys(lane);
        publish_blocks(idx, F);
        if (p.reuse) { capture_tap(idx, F, pc::SnapshotKind::Endpoint); }
    } catch (const DeviceMemoryExhausted&) {
        return std::current_exception();
    } catch (const std::exception& error) {
        report(DiagnosticLevel::Warning, (std::string("Inkling 2 did not cache a reply: ") + error.what()).c_str());
    }
    return {};
}

std::uint32_t ProgramImpl::pause_replay_tokens(SequenceHandle sequence) const noexcept {
    if (!valid(sequence)) { return 0; }
    const Lane& lane           = lanes_[ContractAccess::lane(sequence)];
    const std::uint32_t target = lane.replay ? lane.replay_target : lane.processed;
    if (!prefix_ || !lane.prefix.reuse || !ledger_.usable()) { return target; }
    namespace pc          = runtime::prefix_cache;
    const std::uint32_t F = lane.processed;
    const bool keyed = o_.reply_cache || F <= lane.prompt_tokens || F / pc::kBlockTokens > lane.prompt_tokens / pc::kBlockTokens;
    std::uint32_t cached = lane.prefix.base;
    for (const std::uint32_t f : lane.prefix.frontiers) {
        if (f <= F) { cached = std::max(cached, f); }
    }
    if (F != 0 && keyed) { cached = F; }
    return target > cached ? target - cached : 0U;
}

void ProgramImpl::continue_lane(std::uint32_t index, std::uint32_t end) {
    Lane& lane                = lanes_[index];
    const bool prompt         = lane.processed < lane.prompt_tokens;
    const std::uint32_t width = end - lane.processed;
    CallPlan call;
    call.first.assign(index + 1, 0);
    call.prompt = prompt;
    for (std::uint32_t p = lane.processed; p < end; ++p) {
        call.tokens.push_back(lane.tokens[p]);
        call.lane.push_back(static_cast<std::int32_t>(index));
        call.position.push_back(static_cast<std::int32_t>(p));
    }
    if (lossless_) {
        run_lossless(index, call, false);
    } else {
        upload(call);
        if (prompt) {
            const std::uint32_t at = lane.processed;
            run_forward(static_cast<std::int32_t>(width) - 1, 0, [&] { overlay_images(lane.images, at, width); });
        } else {
            run_forward(static_cast<std::int32_t>(width) - 1, 0);
        }
        if (drafter_) { drafter_->append(0, static_cast<std::int32_t>(width), device_.stream); } // its context rows
        if (dflash2_) { dflash2_->context(0, static_cast<std::int32_t>(width), device_.stream); }
    }
    index_copies(index, end); // while the device runs the call
    lane.processed = end;
    publish_prefill(index);
}

ReplayProgress ProgramImpl::advance_replay(SequenceHandle sequence) {
    const auto start = Clock::now();
    if (pending_) { throw std::logic_error("Inkling 2: a pending batch awaits its commit"); }
    const std::uint32_t index = lane_of(sequence);
    Lane& lane                = lanes_[index];
    if (!lane.replay || lane.processed >= lane.replay_target) {
        throw std::logic_error("Inkling 2: replay on a lane that is not replaying");
    }
    const bool prompt = lane.processed < lane.prompt_tokens;
    const std::uint32_t end =
        prompt ? std::min({lane.prompt_tokens, lane.processed + o_.prefill_chunk, lane.replay_target})
               : std::min(lane.replay_target,
                          lane.processed + static_cast<std::uint32_t>(
                                               lossless_ ? std::min(ops::inkling2::kMaxAttentionLaneColumns, lossless_columns(o_))
                                                         : ops::inkling2::kMaxAttentionLaneColumns));
    ReplayProgress out;
    out.processed_tokens = end - lane.processed;
    continue_lane(index, end);
    out.complete         = end == lane.replay_target;
    if (out.complete) { lane.replay = false; }
    out.timing = timing_since(start); // the Engine counts a replay's time and tokens apart from the prefill's
    return out;
}

} // namespace infernix::models::inkling2::detail
