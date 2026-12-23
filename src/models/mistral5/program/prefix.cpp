#include "models/mistral5/program/program.h"

#include "core/kv_window_image.h"
#include "runtime/prefix_cache/block_hash.h"
#include "runtime/prefix_cache/lane_cache.h"
#include "runtime/prefix_cache/prefix_holds.h"
#include "runtime/prefix_cache/sibling_wait.h"

#include <algorithm>
#include <array>
#include <optional>
#include <stdexcept>

namespace infernix::models::mistral5 {
namespace pc = runtime::prefix_cache;
namespace paged = runtime::paged_prefix;

std::size_t ProgramLayout::prefix_image_bytes() const noexcept {
    std::size_t bytes = mtp ? carry.region.bytes : 0;
    for (const auto& p : state.recurrent.conv) { bytes += p.bytes; }
    for (const auto& p : state.recurrent.recurrent) { bytes += p.bytes; }
    return bytes / lanes + state.windows.size() * kv_window_image_bytes(1);
}

void Program::start_prefix(const ContextCacheOptions& o) {
    if (!o.enabled || !o.host_capacity_bytes.value_or(0)) { return; }
    if (!pool_ || prefix_ || !plan_.generation) { throw std::logic_error("invalid Nano prefix cache start"); }
    paged::LaneImages images;
    const auto part = [&](const Tensor& plane, int axis) {
        if (plane.ne[axis] != plan_.lanes || !plane.is_contiguous()) {
            throw std::logic_error("noncontiguous Nano lane image");
        }
        const auto bytes = plane.bytes() / plan_.lanes;
        images.parts.push_back({static_cast<std::byte*>(plane.data), bytes, bytes});
    };
    for (const auto& state : state_.recurrent) {
        part(state.history, 2);
        part(state.recurrent, 3);
    }
    if (plan_.mtp) { part(plan_.carry.bind(backing_), 1); }
    for (const auto& w : plan_.state.windows) {
        images.windows.push_back({w.k.bind(backing_), w.v.bind(backing_), w.ks.bind(backing_), w.vs.bind(backing_),
                                  w.tags.bind(backing_), {}});
    }
    if (images.image_bytes() != plan_.prefix_image_bytes()) { throw std::logic_error("prefix image extent"); }
    paged::PrefixCacheConfig config =
        paged::lane_cache_config(o, "Mistral 5", {'N', 'I', 'N', 'F', 'M', '5', 'N', 'C'}, pool_->capacity_pages());
    if (plan_.capture_stage.bytes) {
        config.capture_stage = static_cast<std::byte*>(plan_.capture_stage.bind(backing_).data);
    }
    save_control_ = o.hybrid.persistent_save;
    // Estimate the fixed transfer cost per call separately from
    // per-token work. A row chooses 10 of 512 experts per bank.
    config.index.cost.chunk_tokens = plan_.chunk;
    config.index.cost.chunk_seconds = 0.75;
    config.index.cost.call_route_fraction = 10.0 / 512;
    config.index.cost.token_seconds = 4.6e-5;
    config.index.cost.h2d_bytes_per_second = 22e9;
    snapshot_seconds_ = 2.0 * static_cast<double>(images.image_bytes()) / config.index.cost.h2d_bytes_per_second;
    prefix_ = std::make_unique<paged::PrefixCache>(config, *pool_, images, *o.host_capacity_bytes, device_.stream);
}

void Program::start_prefix_pressure(const EngineOptions& o, bool automatic) {
    if (!o.ram_resize || (!prefix_ && !tier_)) { return; }
    paged::ExpertPressure experts;
    if (tier_) {
        experts.tier = tier_.get();
        experts.closed = [this] { return !pending_ && !has_context_transaction() && !tier_->round_open(); };
        experts.quiet = [this] {
            if (pending_ || has_context_transaction() || tier_->round_open() || tier_->stream_slots() ||
                cache_->loads_pending()) {
                return false;
            }
            // Landed promotions release their source slots.
            cache_->publish_promotions();
            return true;
        };
        experts.synchronize = [this] { device_.synchronize(); };
        experts.resident = [map = cache_->host_table()](std::uint32_t key) { return map[key] >= 0; };
    }
    pressure_ = std::make_unique<paged::HostPressure>(paged::HostTierOps::of(prefix_.get()), device_.device, o.ram_free_bytes,
                                                     automatic, o.diagnostic_observer, std::move(experts));
}

bool Program::hybrid_poll_storage() { return prefix_ && paged::poll_storage(*prefix_); }

pc::MatchResult Program::usable_prefixes(const RequestBasePlan& base, const ResumeState* resume) {
    const auto& prompt = *base.prompt;
    // Until the gate decides, keep the allocation private. A cut rewinds
    // the request in place. Its resume would need the cut's own keys.
    if (base.gate.undecided() || !prompt.reusable || !base.options.allow_prefix_reuse ||
        (resume && (resume->saved.gate.undecided() || resume->saved.gate.cut() != base.gate.cut()))) {
        return {};
    }
    auto& index = prefix_->index();
    const auto usable = [&](pc::MatchResult&& match) {
        std::erase_if(match.candidates, [&](const pc::MatchCandidate& c) {
            // Generated tokens were computed on another route than a prompt's.
            return (!plan_.free_resume && index.snapshot(c.snapshot).kind == pc::SnapshotKind::Endpoint) ||
                   !prompt.can_restore(c.frontier) || (base.gate.cut() && c.frontier < pc::kBlockTokens) ||
                   (resume && c.frontier > resume->frontier());
        });
        return std::move(match);
    };
    if (plan_.free_resume && resume && !base.gate.cut() && resume->frontier() >= base.limits.prompt_tokens) {
        const std::span<const TokenId> ledger(resume->saved.tokens);
        const auto extras = prompt.ledger_extras(ledger, plan_.mtp);
        return usable(index.match(ledger, pc::block_lookup_hashes(ledger, extras), extras, source_limit(base, resume)));
    }
    return usable(index.match(prompt.token_ids, prompt.block_hashes, prompt.block_extras, base.limits.prompt_tokens));
}

std::uint32_t Program::source_limit(const RequestBasePlan& base, const ResumeState* resume) const {
    // A resume reaches as far as its ledger, whose last token is pending.
    return plan_.free_resume && resume && resume->frontier() >= base.limits.prompt_tokens
               ? static_cast<std::uint32_t>(resume->saved.tokens.size()) : base.limits.prompt_tokens;
}

bool Program::cache_usable() noexcept {
    if (!prefix_ || ledger_.usable()) { return prefix_ != nullptr; }
    if (std::any_of(lanes_.begin(), lanes_.end(), [](const Lane& l) { return l.active; })) { return false; }
    tool_holds_.clear(); // their captures go with the cache
    finished_capture_ = 0;
    ledger_.rebuild(*prefix_);
    return true;
}

std::vector<SourceCandidate> Program::hybrid_sources(const RequestBasePlan& base, const ResumeState* resume) {
    waiting_for_ssd_ = false;
    if (!cache_usable()) { return {SourceCandidate{}}; }
    // Retire device transfers only. A sibling's promotion may have
    // landed during this scan and must wake the next one.
    prefix_->poll();
    auto& index = prefix_->index();
    auto match = usable_prefixes(base, resume);
    if (prefix_->await_extended_capture(match.path, base.prompt->token_ids)) { match = usable_prefixes(base, resume); }
    const auto filling = [](const pc::MatchCandidate& c) { return c.filling_blocks != 0; };
    if (prefix_->prefetch_landing() && std::any_of(match.candidates.begin(), match.candidates.end(), filling)) {
        // A batch takes milliseconds, and skipping it would pick a
        // shallower source.
        prefix_->await_prefetch();
        match = usable_prefixes(base, resume);
    }
    std::erase_if(match.candidates, filling);
    std::optional<std::size_t> chosen;
    if (!match.candidates.empty()) { chosen = index.choose(match, source_limit(base, resume)).candidate; }
    if (!resume && await_sibling(base, chosen ? match.candidates[*chosen].frontier : 0U)) { return {}; }
    return paged::offer_sources(*prefix_, match, chosen, waiting_for_ssd_);
}

// No sources: the Engine asks again at each of that lane's prompt calls.
bool Program::await_sibling(const RequestBasePlan& base, std::uint32_t reuse) {
    const auto& prompt = *base.prompt;
    if (plan_.lanes < 2 || coalesce_wait_ <= 0.0 || !prompt.reusable || !base.options.allow_prefix_reuse ||
        base.gate.undecided() || base.gate.cut()) {
        return false;
    }
    std::array<pc::SiblingPrompt, kMaxLanes> siblings;
    std::size_t count = 0;
    for (std::uint32_t i = 0; i < lanes_.size(); ++i) {
        const auto& l = lanes_[i];
        // A replay plans no snapshot of its prompt, and a gate may still rewind one.
        if (!l.active || l.replay_end || l.processed >= l.prompt || !l.prefix.identity || l.gate.undecided() || l.gate.cut()) { continue; }
        const auto& own   = *l.prefix.identity;
        siblings[count++] = {.keys = {std::span<const TokenId>(l.tokens).first(l.prompt), own.block_hashes, own.block_extras},
                             .lane = i, .computed = l.processed, .captured = std::max(l.prefix.base, l.prefix.captured),
                             .taps = l.prefix.taps, .placed = true};
    }
    return paged::await_sibling(*prefix_, {prompt.token_ids, prompt.block_hashes, prompt.block_extras}, reuse,
                                std::span(siblings).first(count),
                                {.limit_seconds = coalesce_wait_, .snapshot_seconds = snapshot_seconds_}, plan_.mtp,
                                [&](std::uint32_t at) { return prompt.can_restore(at); },
                                [&](std::uint32_t lane) -> auto& { return lanes_[lane].prefix.taps; });
}

std::optional<std::uint32_t> Program::hybrid_prefetch(const RequestBasePlan& base, bool spare_only) {
    if (!cache_usable() || !base.prompt) { return 0; }
    if (has_context_transaction() || prefix_->restore_open()) { return {}; }
    prefix_->poll();
    if (prefix_->prefetch_landing()) { return {}; }
    auto match = usable_prefixes(base, nullptr);
    std::erase_if(match.candidates, [](const pc::MatchCandidate& c) { return c.filling_blocks != 0; });
    const auto chosen = prefix_->index().choose(match, base.limits.prompt_tokens).candidate;
    if (!chosen) { return 0; }
    const auto& c = match.candidates[*chosen];
    if (c.ssd_bytes) {
        // Its Device copy follows once the promotion has landed.
        const auto promotion = prefix_->promote(c.snapshot);
        if (promotion == pc::SsdTier::Promotion::Pending) { return {}; }
        if (promotion == pc::SsdTier::Promotion::Unavailable) { return 0; }
    }
    if (!c.host_only_blocks) { return 0; }
    constexpr std::uint32_t kBatchPages = 256; // about 70 MB on INT8 KV
    return prefix_->prefetch(std::span(match.path).first(c.path_blocks), kBatchPages, spare_only);
}

void Program::hybrid_hold_queue(std::span<const RequestBasePlan* const> queue,
                                std::span<const ResumeState* const> resumes) {
    if (!cache_usable()) { return; }
    if (queue.size() != resumes.size()) { throw std::logic_error("missing Nano queue resume entries"); }
    auto& index = prefix_->index();
    paged::QueueHolds holds;
    for (std::size_t i = 0; i < queue.size() && !holds.full(); ++i) {
        const auto* base = queue[i];
        if (!base || !base->prompt) { continue; }
        const auto match = usable_prefixes(*base, resumes[i]);
        if (const auto chosen = index.choose(match, source_limit(*base, resumes[i])).candidate) {
            holds.add(match.candidates[*chosen].snapshot);
        }
    }
    const auto now = std::chrono::steady_clock::now();
    std::erase_if(tool_holds_, [&](const ToolHold& hold) {
        if (hold.deadline <= now) { prefix_->forget_capture(hold.capture); }
        return hold.deadline <= now;
    });
    for (auto& hold : tool_holds_) {
        const auto result = prefix_->capture_result(hold.capture);
        hold.applied = result.has_value();
        if (result && index.valid(result->snapshot)) { holds.add(result->snapshot); }
    }
    index.set_queue_holds(holds.refs());
}

void Program::hybrid_hold_continuation(std::chrono::steady_clock::time_point deadline) {
    const auto capture = std::exchange(finished_capture_, 0);
    if (!prefix_ || !capture) { return; }
    const auto at = std::find_if(tool_holds_.begin(), tool_holds_.end(),
                                 [&](const ToolHold& hold) { return hold.deadline > deadline; });
    tool_holds_.insert(at, ToolHold{.capture = capture, .deadline = deadline});
    if (tool_holds_.size() > pc::kMaxQueueHolds) {
        prefix_->forget_capture(tool_holds_.back().capture);
        tool_holds_.pop_back();
    }
    ++tool_call_holds_;
}

bool Program::hybrid_holds_stale() const noexcept {
    const auto now = std::chrono::steady_clock::now();
    return std::any_of(tool_holds_.begin(), tool_holds_.end(), [&](const ToolHold& hold) {
        return hold.deadline <= now || (!hold.applied && prefix_->capture_result(hold.capture));
    });
}

bool Program::hybrid_reclaim(runtime::ContextResourceUsage shortage) {
    return prefix_ && paged::reclaim_pages(*prefix_, *pool_, shortage.main_kv_pages);
}

bool Program::make_room(std::uint32_t pages) {
    // The pool grows out of the expert frames before a cached page without a host copy goes. Pages that a later hit can
    // restore from the host make way first.
    if (kv_) {
        while (prefix_ && pool_->available_pages() < pages) {
            const auto before = pool_->available_pages();
            prefix_->poll();
            prefix_->index().evict_backed_device_blocks(pages - before);
            if (pool_->available_pages() <= before && !prefix_->settle_oldest_transfer()) { break; }
        }
        if (grow_pages(pages)) { return true; }
    }
    return paged::make_room(prefix_.get(), *pool_, pages) || grow_pages(pages);
}

void Program::restore_prefix(Lane& l, std::uint32_t slot, const SourceCandidate& source, bool resumed) {
    const auto numbers = paged::restore_source(*prefix_, *pool_, source, l.prefix, l.permit, l.pages, slot, device_.stream, resumed);
    auto* row = static_cast<int*>(plan_.pages.bind(backing_).data) + slot * plan_.pages_per_lane;
    upload_pinned(row, numbers.data(), numbers.size() * sizeof(int), device_.stream);
    l.processed = l.prefix.base;
}

void Program::capture_prefix(Lane& l, std::uint32_t slot) {
    auto& p = l.prefix;
    if (!p.identity || p.taps.empty() || p.taps.front().position != l.processed) { return; }
    const auto tap = p.taps.front();
    p.taps.erase(p.taps.begin());
    capture_state(l, slot, tap.boundary ? pc::SnapshotKind::Boundary : pc::SnapshotKind::Tap);
}

bool Program::captures_generated(const Lane& l, std::uint32_t gain) const noexcept {
    const auto& p = l.prefix;
    return prefix_ && plan_.free_resume && p.identity && !l.replay_end && l.processed >= l.prompt &&
           l.tokens.size() == l.processed + std::size_t{1} && !l.gate.undecided() && !l.gate.cut() &&
           // A full page still lacks its last draft row (start_binding).
           !(plan_.mtp && l.processed % pc::kBlockTokens == 0) && l.processed >= p.deepest() + gain;
}

void Program::capture_generated(Lane& l, std::uint32_t slot, std::uint32_t gain) {
    if (!captures_generated(l, gain)) { return; }
    auto& p = l.prefix;
    const std::span<const TokenId> ledger(l.tokens);
    p.cut_extras = p.identity->ledger_extras(ledger, plan_.mtp);
    p.cut_hashes = pc::block_lookup_hashes(ledger, p.cut_extras);
    capture_state(l, slot, pc::SnapshotKind::Endpoint);
    // The lane's pages go back to the pool next.
    prefix_->order_page_reuse(l.pages);
}

void Program::capture_state(Lane& l, std::uint32_t slot, pc::SnapshotKind kind) {
    auto& p = l.prefix;
    if (!ledger_.usable() || (flags_ && static_cast<int*>(flags_->data())[slot])) { return; }
    prefix_->poll();
    const std::span<const TokenId> tokens(l.tokens);
    const pc::PromptKeys keys{tokens, p.cut_hashes.empty() ? p.identity->block_hashes : p.cut_hashes,
                              p.cut_extras.empty() ? p.identity->block_extras : p.cut_extras};
    paged::publish_blocks(*prefix_, p, p.path, l.pages, keys, l.processed / pc::kBlockTokens, [&](std::size_t i, DeviceKVPageHandle shared) {
        const int page = static_cast<int>(pool_->page_number(shared));
        auto* row = static_cast<int*>(plan_.pages.bind(backing_).data) + slot * plan_.pages_per_lane;
        upload_pinned(row + i, &page, sizeof(page), device_.stream);
    });
    (void)paged::capture_lane(*prefix_, p, {.id = ++next_capture_, .lane = slot, .frontier = l.processed, .kind = kind}, tokens, l.pages,
                              device_.stream);
}

void Program::release_prefix(Lane& l, paged::CacheLedger::Paused* paused) noexcept {
    auto& p = l.prefix;
    if (prefix_) {
        // Rows with no packed form may lie in what the request published, whatever ended it: a call can report one
        // after its blocks were published.
        p.withdraw = p.withdraw || (flags_ && static_cast<const int*>(flags_->data())[&l - lanes_.data()] != 0);
        const std::uint32_t created = paged::release_lane(*prefix_, ledger_, p, l.prompt, paused, [this](const std::string& line) {
            expert_diagnostic(DiagnosticLevel::Warning, "Mistral 5: " + line);
        });
        if (l.cached) { *l.cached += created; }
    }
    p = {};
}

CacheStats Program::hybrid_stats() const noexcept {
    if (!prefix_) { return {}; }
    CacheStats out      = paged::cache_stats(*prefix_);
    out.tool_call_holds = tool_call_holds_;
    return out;
}

std::vector<std::byte> Program::gate_scores() const {
    if (!plan_.dynamic_ablation) { return {}; }
    return ablate::save_gate_scores(*model_.gate, gate_table_);
}

pc::PersistResult Program::attach_prefix_file(const std::filesystem::path& path, std::string fingerprint,
                                               const StartupObserver& observer) {
    if (!prefix_) { throw std::logic_error("prefix persistence requires a host cache"); }
    return ledger_.attach(*prefix_, path, std::move(fingerprint), observer, [this](std::span<const std::byte> bytes) noexcept {
        if (plan_.dynamic_ablation) { (void)ablate::load_gate_scores(*model_.gate, bytes, gate_table_); }
    });
}

std::optional<pc::PersistResult> Program::save_prefix_cache_now(const CancellationView& abandoned) {
    if (!prefix_) { return {}; }
    return ledger_.save_due(*prefix_, device_.stream, abandoned, [this] { return gate_scores(); });
}

void Program::shutdown_cleanup() noexcept {
    fail_all_cleanup();
    save_expert_state(true);
    if (cache_usable()) { ledger_.save_at_shutdown(*prefix_, device_.stream, save_control_, [this] { return gate_scores(); }); }
}

} // namespace infernix::models::mistral5
