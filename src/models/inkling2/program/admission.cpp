#include "models/inkling2/program/admission.h"
#include "models/inkling2/program/program_impl.h"

namespace infernix::models::inkling2::detail {

RequestBasePlan ProgramImpl::plan_request(PreparedPrompt&& prompt, const runtime::ResolvedExecutionOptions& options) {
    if (!prompt) { throw std::invalid_argument("Inkling 2: an empty prepared prompt"); }
    std::unique_ptr<PreparedPromptData> data = std::move(prompt).take();
    const auto n                             = static_cast<std::uint32_t>(data->token_ids.size());
    if (n == 0 || n > o_.max_context) { throw std::invalid_argument("Inkling 2: the prompt is empty or exceeds max_context"); }
    for (const TokenId id : options.readout_tokens) {
        if (id < 0 || id >= vocab_) { throw std::invalid_argument("readout token is outside the public token domain"); }
    }
    auto base                             = std::make_unique<BasePlanImpl>();
    base->constraint                      = compile_constraint(options.constraint);
    if (!data->images.empty()) {
        check_images(data->images, n);
        base->images = std::make_shared<const std::vector<PromptImage>>(std::move(data->images));
    }
    if (!data->listings.empty()) {
        base->listings = std::make_shared<const std::vector<std::vector<TokenId>>>(std::move(data->listings));
    }
    base->records                         = std::move(data->records);
    base->tokens                          = std::move(data->token_ids);
    base->options                         = options;
    // A request that may not reuse history also publishes none. A background request (the Engine's idle next-turn
    // prefill: a finished turn's history as the next request renders it, one output token) reuses and publishes
    // as any other: its taps are what the next request resumes from.
    base->reuse        = prefix_ != nullptr && options.allow_prefix_reuse && data->reusable;
    base->block_hashes = std::move(data->block_hashes);
    base->block_extras = std::move(data->block_extras);
    base->image_key    = data->image_prefix_keys.empty() ? 0U : data->image_prefix_keys.back();
    base->tap_hints    = std::move(data->tap_hints);
    // --dynamic-ablation: the gate reads the end of every user message (tool results, an assistant prefill or the
    // answer's opener are not the user's): one that reaches the threshold keeps the conversation cut. The turns a
    // recent request probed (the table) decide without a probe: all of them, or one of them at the threshold.
    if (gate_ != nullptr && data->gateable) {
        base->gate_thinking = data->gate_thinking;
        base->gate_turns    = gate_turns(base->tokens, n, data->image_prefix_keys, base->images.get());
        if (!base->gate_turns.empty()) {
            for (std::size_t t = base->gate_turns.size(); t > 0; --t) {
                if (const std::optional<double> score = gate_table_.find(base->gate_turns[t - 1].key)) {
                    base->gate_base  = *score;
                    base->gate_first = t;
                    break;
                }
            }
            base->gate_cut = base->gate_first > 0 && base->gate_base >= gate_->threshold(base->gate_thinking);
            base->gate_decided = base->gate_cut || base->gate_first == base->gate_turns.size();
            // The first turn that fired, from the table's highest scores through each (the report's `turn`).
            for (std::size_t t = 0; base->gate_cut && t < base->gate_first && !base->gate_trigger; ++t) {
                const std::optional<double> score = gate_table_.find(base->gate_turns[t].key);
                if (!score) { break; }
                if (*score >= gate_->threshold(base->gate_thinking)) {
                    base->gate_trigger = static_cast<std::uint32_t>(t);
                }
            }
            if (base->gate_cut && base->reuse) { // the cut's keys from the start (restart_cut's re-keying)
                base->block_extras = cut_extras(base->block_extras, n);
                base->block_hashes = runtime::prefix_cache::block_lookup_hashes(base->tokens, base->block_extras);
            }
        }
    }
    base->summary.prompt_tokens           = n;
    base->summary.requested_output_tokens = options.requested_output_tokens;
    const std::uint32_t capacity_output   = o_.max_context - n + 1U;
    base->summary.effective_output_tokens = std::min(options.requested_output_tokens, capacity_output);
    base->summary.effective_limit_reason  = options.requested_output_tokens <= capacity_output
                                                ? FinishReason::OutputLimit
                                                : FinishReason::ContextCapacity;
    base->summary.publish_continuation    = false;
    return RequestBasePlan(std::move(base));
}

std::vector<SourceCandidate> ProgramImpl::sources(const RequestBasePlan& base, const ResumeState* resume) {
    SourceCandidate root;
    const BasePlanImpl& b = *base.impl_;
    prefix_ssd_wait_ = false;
    if (!prefix_ || !b.reuse || !ledger_.usable()) {
        // A request that reuses nothing still retires the Host writes and captures that have landed, as every
        // admission does in the Qwen3.5 family: until then their blocks count as unevictable
        // (RuntimeStats::hybrid_evictable_blocks), however long only such requests come.
        if (prefix_ && ledger_.usable()) { prefix_->poll(); }
        return {root};
    }
    namespace pc = runtime::prefix_cache;
    const ResumeStateImpl* r = ContractAccess::resume_impl(resume);
    const std::vector<TokenId>& tokens       = r != nullptr ? r->lane.tokens : b.tokens;
    const std::vector<std::uint64_t>& hashes = r != nullptr ? r->lane.prefix.hashes : b.block_hashes;
    const std::vector<std::uint64_t>& extras = r != nullptr ? r->lane.prefix.extras : b.block_extras;
    // match returns the snapshots below its count: a resume's at or below its paused frontier.
    const auto n = r != nullptr ? std::min<std::uint32_t>(static_cast<std::uint32_t>(tokens.size()), r->target + 1U)
                                : static_cast<std::uint32_t>(tokens.size());
    // The pause's endpoint lands first, so the match sees it: that copy alone (and what the transfer stream queued
    // before it). A resume that quoted before it landed would replay its reply at 16 positions a call.
    if (r != nullptr && r->capture != 0) {
        for (const cudaEvent_t event : prefix_->capture_events(r->capture)) { CUDA_CHECK(cudaEventSynchronize(event)); }
    }
    prefix_->poll();
    pc::MatchResult match = prefix_->index().match(tokens, hashes, extras, n);
    // A tap another lane is still copying out that this prompt extends: it publishes first.
    if (r == nullptr && prefix_->await_extended_capture(match.path, tokens)) {
        match = prefix_->index().match(tokens, hashes, extras, n);
    }
    root.cached_block_tokens = static_cast<std::uint32_t>(match.path.size()) * pc::kBlockTokens;
    const auto spans = image_spans(r != nullptr ? r->lane.images : b.images);
    // --dynamic-ablation: a request still to be probed computes its gate position itself (a state past it holds no
    // probe column).
    const std::optional<std::uint32_t> gate_limit =
        r != nullptr ? undecided_gate(r->lane) : undecided_gate(b);
    // A Cut request (a resume, or a fresh one the table decided) never binds a snapshot within the first block
    // (keyed by its tokens alone, so it may be a stock request's; capture_tap takes no such snapshot for a Cut one).
    const bool cut = r != nullptr ? r->lane.gate == Lane::Gate::Cut : b.gate_cut;
    std::erase_if(match.candidates, [&](const pc::MatchCandidate& c) {
        return excluded(spans, c.frontier) || c.filling_blocks != 0 || (gate_limit && c.frontier > *gate_limit) ||
               (cut && c.path_blocks == 0);
    });
    const auto pick = [&]() -> std::optional<std::size_t> {
        std::optional<std::size_t> best;
        if (r != nullptr) {
            for (std::size_t i = 0; i < match.candidates.size(); ++i) {
                if (!best || match.candidates[i].frontier > match.candidates[*best].frontier) { best = i; }
            }
        } else if (!match.candidates.empty()) {
            best = prefix_->index().choose(match, n).candidate;
        }
        return best;
    };
    std::optional<std::size_t> picked = pick();
    // A fresh request sharing more with a prefilling sibling than the cache serves now waits for its snapshot
    // (await_sibling): no sources, and the Engine quotes it again at each of the sibling's prefill boundaries.
    if (r == nullptr && await_sibling(b, picked ? match.candidates[*picked].frontier : 0U)) { return {}; }
    if (!picked) { return {root}; }
    if (match.candidates[*picked].ssd_bytes != 0) {
        // Part of it is only on the SSD tier (hybrid-prefix-cache-spec §5.7): the quote starts the read and the
        // request waits for it (no sources: hybrid_source_pending), or takes the best source above the SSD when the Host
        // tier cannot take it. The cost model already weighed the read.
        const pc::SsdTier::Promotion promotion = prefix_->promote(match.candidates[*picked].snapshot);
        if (promotion == pc::SsdTier::Promotion::Pending) {
            prefix_ssd_wait_ = true;
            return {};
        }
        if (promotion == pc::SsdTier::Promotion::Unavailable) {
            std::erase_if(match.candidates, [&](const pc::MatchCandidate& other) {
                return other.ssd_bytes != 0 || !prefix_->index().valid(other.snapshot);
            });
            picked = pick();
            if (!picked) { return {root}; }
        }
    }
    const pc::MatchCandidate& c = match.candidates[*picked];
    auto quote      = std::make_shared<QuoteImpl>();
    quote->snapshot = c.snapshot;
    quote->frontier = c.frontier;
    quote->path.assign(match.path.begin(), match.path.begin() + c.path_blocks);
    SourceCandidate chosen;
    chosen.reused_tokens       = c.frontier;
    chosen.quote               = std::move(quote);
    chosen.reuse_path          = PrefixReusePath::HybridSnapshot;
    chosen.cached_block_tokens = root.cached_block_tokens;
    return {chosen, root};
}

bool ProgramImpl::await_sibling(const BasePlanImpl& b, std::uint32_t reuse) {
    namespace pc = runtime::prefix_cache;
    if (o_.prefix_coalesce_wait_seconds <= 0.0) { return false; }
    const auto n = static_cast<std::uint32_t>(b.tokens.size());
    if (n < 2) { return false; }
    const pc::CacheCostModel& cost = prefix_->index().config().cost;
    const auto extra = [](const std::vector<std::uint64_t>& extras, std::size_t i) {
        return i < extras.size() ? extras[i] : 0U;
    };
    struct Wait {
        std::uint32_t lane = 0, target = 0;
        bool plan_tap = false;
    };
    std::optional<Wait> best;
    for (std::uint32_t i = 0; i < lanes_.size(); ++i) {
        const Lane& lane = lanes_[i];
        if (!lane.bound || lane.replay || !lane.prefix.reuse || lane.processed >= lane.prompt_tokens) { continue; }
        // A request to be probed resumes at or before its next user message's end (sources' gate_limit).
        const std::uint32_t limit = std::min<std::uint32_t>(
            {n - 1U, lane.prompt_tokens - 1U, undecided_gate(b).value_or(n - 1U)});
        const auto equal          = static_cast<std::uint32_t>(
            std::mismatch(b.tokens.begin(), b.tokens.begin() + limit, lane.tokens.begin()).first - b.tokens.begin());
        std::size_t blocks = equal / pc::kBlockTokens;
        for (std::size_t k = 0; k < blocks; ++k) {
            if (k >= b.block_hashes.size() || k >= lane.prefix.hashes.size() || b.block_hashes[k] != lane.prefix.hashes[k] ||
                extra(b.block_extras, k) != extra(lane.prefix.extras, k)) {
                blocks = k;
                break;
            }
        }
        const auto aligned = static_cast<std::uint32_t>(blocks * pc::kBlockTokens);
        if (aligned <= reuse || aligned <= lane.processed || aligned <= lane.prefix.base) { continue; }
        Wait wait{.lane = i, .target = aligned, .plan_tap = true};
        for (const pc::PlannedTap& tap : lane.prefix.taps) {
            if (tap.position > aligned) { break; }
            if (tap.placement != pc::TapPlacement::Exact || tap.position <= lane.processed || tap.position <= reuse) {
                continue;
            }
            if (tap.position == aligned || cost.prefill_seconds(tap.position, aligned - tap.position) <= split_seconds(aligned)) {
                wait = Wait{.lane = i, .target = tap.position, .plan_tap = false}; // planned already
            }
        }
        if (excluded(image_spans(lane.images), wait.target) ||
            std::find(lane.prefix.frontiers.begin(), lane.prefix.frontiers.end(), wait.target) != lane.prefix.frontiers.end()) {
            continue;
        }
        const double saved     = cost.prefill_seconds(reuse, wait.target - reuse);
        const double predicted = 2.0 * cost.prefill_seconds(lane.processed, wait.target - lane.processed);
        if (saved > (wait.plan_tap ? split_seconds(wait.target) : 0.0) && predicted <= o_.prefix_coalesce_wait_seconds &&
            (!best || wait.target > best->target)) {
            best = wait;
        }
    }
    if (!best) { return false; }
    // The snapshot the waiting request resumes from is where two conversations diverge: a boundary.
    std::vector<pc::PlannedTap>& taps = lanes_[best->lane].prefix.taps;
    const auto at = std::lower_bound(taps.begin(), taps.end(), best->target,
                                     [](const pc::PlannedTap& tap, std::uint32_t position) { return tap.position < position; });
    if (at != taps.end() && at->position == best->target) {
        at->boundary  = true;
        at->placement = pc::TapPlacement::Exact;
    } else {
        taps.insert(at, pc::PlannedTap{.position = best->target, .placement = pc::TapPlacement::Exact, .boundary = true});
    }
    return true;
}

void ProgramImpl::index_copies(std::uint32_t index, std::size_t end) {
    if (proposers_.empty()) { return; }
    Lane& lane = lanes_[index];
    if (proposer_fresh_[index]) {
        proposer_fresh_[index] = false;
        lane.ngram_indexed     = static_cast<decltype(lane.ngram_indexed)>(
            runtime::speculative::begin_history(proposers_, index, lane.tokens, [&](std::size_t i) { return !lanes_[i].bound; }));
        if (lane.ngram_indexed >= lane.prompt_tokens) { proposers_[index]->follow_records(lane.records, {}, least_record_draft()); } // the index holds the whole prompt
    }
    runtime::speculative::NgramProposer& proposer = *proposers_[index];
    end = std::min(end, lane.tokens.size());
    if (lane.ngram_indexed >= end) { return; }
    if (lane.ngram_indexed < lane.prompt_tokens && end >= lane.prompt_tokens) { // the prompt's end: its listings follow it
        proposer.append(std::span<const TokenId>(lane.tokens).subspan(lane.ngram_indexed, lane.prompt_tokens - lane.ngram_indexed));
        if (lane.listings) { proposer.ingest_latest(*lane.listings, lane.tokens.size()); }
        proposer.follow_records(lane.records, {}, least_record_draft());
        lane.ngram_indexed = lane.prompt_tokens;
    }
    proposer.append(std::span<const TokenId>(lane.tokens).subspan(lane.ngram_indexed, end - lane.ngram_indexed));
    lane.ngram_indexed = static_cast<decltype(lane.ngram_indexed)>(end);
}

BindingReservation ProgramImpl::start_binding(const RequestBasePlan& base, runtime::LaneId lane_id, const SourceCandidate& source, ResumeState* resume) {
        if (binding_ || pause_) { throw std::logic_error("Inkling 2: a context transaction is already open"); }
        if (lane_id.value >= lanes_.size() || lanes_[lane_id.value].bound) {
            throw std::logic_error("Inkling 2: the binding's lane is not free");
        }
        ResumeStateImpl* r = ContractAccess::resume_impl(resume);
        if (resume != nullptr && r == nullptr) { throw std::logic_error("Inkling 2: a resume carries no state"); }
        if (prefix_) { ledger_.sweep(*prefix_); }
        namespace pc            = runtime::prefix_cache;
        const BasePlanImpl& b   = *base.impl_;
        const std::uint32_t idx = lane_id.value;
        // A snapshot source still as quoted. Its pins hold it through the room-making below: a binding never evicts what it
        // maps.
        const QuoteImpl* quote = source.quote.get();
        std::optional<runtime::paged_prefix::QuotePins> pins;
        if (quote != nullptr) {
            const auto bad = [&] {
                BindingReservation out;
                out.source_valid = false;
                return out;
            };
            if (!prefix_ || !b.reuse) { return bad(); }
            prefix_->poll();
            pins = runtime::paged_prefix::pin_quote(*prefix_, *quote, quote->frontier);
            if (!pins) { return bad(); }
        }
        const std::uint32_t k         = quote != nullptr ? quote->frontier / pc::kBlockTokens : 0U;
        const std::uint32_t host_only = pins ? k - pins->resident : 0U;
        // The lane's pages past the path's blocks (which it maps from the cache): through its first prompt chunk, or a
        // resume's through its paused frontier and one round, which its replay never outgrows (so a resumed request
        // reaches new progress before it can be short again). The path's Host-only blocks take pages of their own,
        // which the cache owns once restored.
        const std::uint32_t frontier = quote != nullptr ? quote->frontier : 0U;
        const std::uint32_t prompt   = r != nullptr ? r->lane.prompt_tokens : b.summary.prompt_tokens;
        std::uint64_t end            = std::min<std::uint64_t>(prompt, std::uint64_t{frontier} + o_.prefill_chunk);
        if (r != nullptr) {
            end = r->generated ? std::uint64_t{r->target} + round_positions() : std::max<std::uint64_t>(end, r->target);
        }
        const BindingPages pages{.through = pages_through(end), .path = k, .host_only = host_only};
        const std::uint32_t own  = pages.own();
        const std::uint32_t need = pages.need();
        if (!room_possible(idx, need) || !make_room(need)) {
            // make_room took what the cache could give: the Engine pauses a resident for a resume, or defers.
            BindingReservation out;
            out.shortage.main_kv_pages = need > pool_->available_pages() ? need - pool_->available_pages() : 1U;
            out.reclaim_cache          = false;
            // Alone in the pool: the scratch page and the shadow lanes' pages stay reserved.
            out.capacity_possible      = pages.fits_alone(1U + 2U * shadows_, pool_->capacity_pages());
            return out;
        }
        reserve_pages(idx, own);
        Lane& lane = lanes_[lane_id.value];
        if (r != nullptr) {
            // The request as its pause left it: its ledger, sampling, constraint, timings and speculative counters, and
            // what it had published.
            lane                = r->lane;
            static_cast<runtime::paged_prefix::Publication&>(lane.prefix) = ledger_.resume(std::move(r->published));
            lane.prefix.path    = {};
            lane.prefix.taps    = {};
            lane.prefix.restore.reset();
            lane.prefix.resume.reset();
            lane.prefix.capture = 0;
        } else {
            lane               = Lane{};
            lane.tokens        = base.impl_->tokens;
            lane.images        = base.impl_->images;
            lane.image_key     = base.impl_->image_key;
            lane.listings      = base.impl_->listings;
            lane.records       = base.impl_->records;
            lane.prompt_tokens = base.impl_->summary.prompt_tokens;
            lane.options       = base.impl_->options;
            lane.constraint    = base.impl_->constraint;
            lane.penalties = lane.options.sampling.presence_penalty != 0.0F || lane.options.sampling.frequency_penalty != 0.0F;
            lane.calibration.reset();
            lane.reused_prompt = frontier;
            lane.counted       = frontier;
            lane.timed         = frontier;
            lane.prefix.reuse  = b.reuse;
            lane.prefix.saves  = ledger_.saves();
            lane.prefix.hashes = b.block_hashes;
            lane.prefix.extras = b.block_extras;
            lane.gate_thinking     = b.gate_thinking;
            lane.gate_max          = b.gate_base;
            lane.gate_pending      = {b.gate_turns.begin() + static_cast<std::ptrdiff_t>(b.gate_first), b.gate_turns.end()};
            lane.gate_probed_turns = b.gate_first;
            lane.gate_trigger      = b.gate_trigger;
            lane.gate_decided      = b.gate_decided;
            if (b.gate_decided) { // the table decided it: no probe
                lane.gate           = b.gate_cut ? Lane::Gate::Cut : Lane::Gate::Stock;
                lane.gate_recompute = b.gate_cut; // its prefill is the cut's (AblationGateDecision::cut_prefill_tokens)
                lane.gate_pending.clear();
            } else {
                lane.gate = lane.gate_pending.empty() ? Lane::Gate::Stock : Lane::Gate::Undecided;
            }
            if (gate_) { lane.tap_hints = b.tap_hints; }
        }
        lane.bound     = true;
        lane.epoch     = ++epoch_;
        lane.processed = 0;
        lane.replay    = false;
        // The lane's proposer indexes this request's history from its start (a resumed one's too: its pause kept no
        // proposer), or from where a free lane's last history stops being its beginning, at its first indexing (index_copies), which a
        // call's device time hides.
        lane.ngram_indexed = 0;
        if (!proposers_.empty()) { proposer_fresh_[idx] = true; }
        set_gate_byte(idx, lane.gate == Lane::Gate::Cut); // a resumed Cut request is cut from its first call
        clear_unpackable(lane_id.value);
        if (lane.penalties && r != nullptr) {
            rebuild_counts(idx);
        } else if (lane.penalties) {
            CUDA_CHECK(cudaMemsetAsync(lane_counts(idx), 0, static_cast<std::size_t>(vocab_) * 4, device_.stream));
        }
        if (prefix_) { prefix_->order_lane_reuse(idx); } // the lane's last request may still be copied out of its image
        if (quote == nullptr) {
            zero_lane_state(idx); // a fresh state
        } else {
            bind_snapshot(idx, *quote, k, r != nullptr);
            pins->path.release(); // the lane's now (released with it)
        }
        lane.prefix.base = frontier;
        if (r != nullptr && r->generated) {
            // Past its prompt: the lane replays toward its paused frontier (none to replay when the cache held it), and
            // publishes the replay's blocks but takes no taps.
            lane.replay        = lane.processed < r->target;
            lane.replay_target = r->target;
            // A lane that decodes at once: a DSpark round drafts before its verify call's upload orders the stream
            // after the cache, so the compute stream waits for the whole restore here.
            if (!lane.replay && lane.prefix.restore) {
                prefix_->order_after_restore(*lane.prefix.restore, device_.stream);
                lane.prefix.restore.reset();
            }
            lane.prefix.frontiers.clear();
            if (lane.prefix.reuse) {
                const pc::MatchResult match = prefix_->index().match(lane.tokens, lane.prefix.hashes, lane.prefix.extras,
                                std::min<std::uint32_t>(static_cast<std::uint32_t>(
                                                            lane.tokens.size()),
                                                        r->target + 1U));
                for (const pc::MatchCandidate& c : match.candidates) { lane.prefix.frontiers.push_back(c.frontier); }
            }
        } else if (lane.prefix.reuse) {
            // The lane's own keys (a resumed Cut request's are the cut's; a fresh lane's are its admission's).
            plan_lane_taps(idx, std::span<const TokenId>(lane.tokens.data(), lane.prompt_tokens), lane.prefix.hashes,
                           lane.prefix.extras, gate_ ? std::span<const runtime::prefix_cache::TapHint>(lane.tap_hints)
                : std::span<const runtime::prefix_cache::TapHint>(b.tap_hints),
                           lane.images);
        }
        binding_ = lane_id.value;
        BindingReservation out;
        out.reserved = true;
        return out;
    }

void ProgramImpl::rebuild_counts(std::uint32_t idx) {
    const Lane& lane = lanes_[idx];
    penalty_host_.assign(static_cast<std::size_t>(vocab_), 0);
    std::size_t next_forced = 0;
    for (std::size_t p = lane.prompt_tokens; p < lane.tokens.size(); ++p) {
        while (next_forced < lane.forced.size() && lane.forced[next_forced] < p) { ++next_forced; }
        if (next_forced < lane.forced.size() && lane.forced[next_forced] == p) { continue; }
        const TokenId token = lane.tokens[p];
        if (token >= 0 && token < vocab_) { ++penalty_host_[static_cast<std::size_t>(token)]; }
    }
    upload_pinned(lane_counts(idx), penalty_host_.data(), penalty_host_.size() * 4, device_.stream);
}

void ProgramImpl::bind_snapshot(std::uint32_t idx, const QuoteImpl& quote, std::uint32_t k, bool resumed) {
    Lane& lane = lanes_[idx];
    namespace pc                 = runtime::prefix_cache;
    pc::PrefixCacheIndex& index  = prefix_->index();
    LaneKv& kv                   = kv_lanes_[idx];
    const std::uint32_t tail_len = quote.frontier - k * pc::kBlockTokens;
    std::optional<DeviceKVPageReservation> restored;
    std::uint32_t host_only = 0;
    for (const pc::NodeRef node : quote.path) { host_only += index.node(node).device != pc::CopyState::Resident ? 1U : 0U; }
    if (host_only != 0) {
        restored = pool_->reserve(host_only); // make_room left them free
        if (!restored) { throw std::logic_error("Inkling 2: the KV pool has no room for a restored path"); }
    }
    prefix_->open_restore(device_.stream);
    try {
        for (const pc::NodeRef node : quote.path) {
            if (index.node(node).device != pc::CopyState::Resident) {
                prefix_->restore_block(node, pool_->materialize_one(*restored));
            }
        }
        if (tail_len != 0) {
            kv.pages[k] = pool_->materialize_one(kv.reservation);
            prefix_->restore_tail_page(quote.snapshot, kv.pages[k].handle());
        }
        prefix_->restore_image(quote.snapshot, idx);
        lane.prefix.restore = prefix_->submit_restore();
    } catch (...) {
        prefix_->fail_restore();
        throw;
    }
    // The row: the path's cache pages, then the tail's own page.
    std::vector<DeviceKVPageHandle> row;
    row.reserve(k + 1U);
    for (const pc::NodeRef node : quote.path) { row.push_back(prefix_->page(index.node(node).device_id)); }
    if (tail_len != 0) { row.push_back(kv.pages[k].handle()); }
    if (!row.empty()) {
        tables_->publish(kv_rows_[idx].handle(), 0, std::span<const DeviceKVPageHandle>(row), device_.stream);
    }
    kv.mapped           = k + (tail_len != 0 ? 1U : 0U);
    lane.prefix.path    = quote.path;
    lane.prefix.base    = quote.frontier;
    lane.prefix.resume  = quote.snapshot;
    lane.prefix.source  = quote.snapshot;
    lane.processed      = quote.frontier;
    index.note_hit(quote.snapshot, !resumed, lane.options.publish_endpoint && !lane.options.background);
    // Its conversation is back; the Engine's idle pass over it is no client.
    if (!lane.options.background) { tool_holds_.resumed(*prefix_, quote.snapshot); }
    ++prefix_->counters().admissions;
    prefix_->counters().reused_tokens += quote.frontier;
}

void ProgramImpl::plan_lane_taps(std::uint32_t idx, std::span<const TokenId> tokens, std::span<const std::uint64_t> hashes, std::span<const std::uint64_t> extras, std::span<const runtime::prefix_cache::TapHint> hints, const std::shared_ptr<const std::vector<PromptImage>>& images) {
        Lane& lane = lanes_[idx];
        namespace pc = runtime::prefix_cache;
        const auto n = static_cast<std::uint32_t>(tokens.size());
        const pc::MatchResult match = prefix_->index().match(tokens, hashes, extras, n);
        lane.prefix.frontiers.clear();
        for (const pc::MatchCandidate& c : match.candidates) { lane.prefix.frontiers.push_back(c.frontier); }
        const auto spans = image_spans(images);
        lane.prefix.taps = pc::plan_taps(n, lane.prefix.base, hints, lane.prefix.frontiers, spans, prefix_->taps());
        // Cached blocks past the lane's base with no state to resume at their end: another prompt shares them and
        // diverged there (one document, another question), so the next prompt diverging at or past that end would
        // prefill from the base again. An exact boundary tap at the matched path's end serves it (in-flight coalescing's
        // tap, for a request that arrives after this one), when the tokens it saves cost more than the split.
        const auto matched = static_cast<std::uint32_t>(match.path.size()) * pc::kBlockTokens;
        const pc::CacheCostModel& cost = prefix_->index().config().cost;
        if (matched > lane.prefix.base + pc::kMinimumTapSeparation && matched <= n - 1U && !excluded(spans, matched) &&
            std::find(lane.prefix.frontiers.begin(), lane.prefix.frontiers.end(), matched) == lane.prefix.frontiers.end() &&
            cost.prefill_seconds(lane.prefix.base, matched - lane.prefix.base) > split_seconds(matched)) {
            std::vector<pc::PlannedTap>& taps = lane.prefix.taps;
            const auto at = std::lower_bound(taps.begin(), taps.end(), matched,
                     [](const pc::PlannedTap& tap, std::uint32_t position) { return tap.position < position; });
            if (at != taps.end() && at->position == matched) {
                at->boundary  = true;
                at->placement = pc::TapPlacement::Exact;
            } else {
                taps.insert(at, pc::PlannedTap{.position = matched, .placement = pc::TapPlacement::Exact, .boundary = true});
            }
        }
    }

ContextProgress ProgramImpl::poll_context(runtime::CancellationFlagView cancellation) {
    if (pause_) {
        ContextProgress out;
        out.kind      = ContextOperationKind::Pause;
        out.advanced  = true;
        out.complete  = true;
        out.published = true;
        out.request_timings     = pause_timings_;
        out.request_speculative = std::move(pause_speculative_);
        out.paused.emplace(std::move(*pause_));
        pause_.reset();
        return out;
    }
    if (!binding_) { throw std::logic_error("Inkling 2: no binding is open"); }
    const std::uint32_t index = *binding_;
    binding_.reset();
    ContextProgress out;
    out.kind      = ContextOperationKind::Bind;
    if (cancellation.requested()) {
        // Cancelled after its binding was staged and before it published (as Qwen4's poll): the lane is released,
        // whose restore and capture fences order its pages' reuse, and the Engine completes the request unpublished.
        release(index);
        out.complete = true;
        return out;
    }
    out.advanced  = true;
    out.complete  = true;
    out.published = true; // the sequence is live (the Engine cancels a binding that publishes none)
    out.replaying = lanes_[index].replay;
    out.sequence  = handle(index);
    return out;
}

} // namespace infernix::models::inkling2::detail
