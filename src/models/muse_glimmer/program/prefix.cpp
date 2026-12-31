// Muse Glimmer 1.5's binding of the shared paged prefix cache (runtime/prefix_cache/paged_cache.h): a block is one page of
// the global layers, a snapshot the lane's sliding-window rings (the drafter's beside the target's) and its partial page.
//
// The target's ring keeps one unit more than the window, so after a call that ended at E an image still serves a snapshot
// at any of the last capture_reach() positions before E: a prompt call is cut for a snapshot only farther back than that.
//
// The drafter's ring holds its window alone. An image taken at E for a frontier F holds, in the slots of positions
// [F - 2048, E - 2048), the rows of [F, E). Whatever resumes at F writes those slots first, with its own rows of [F, ...): a
// later round reads one of them as it stands only when fewer than E - F tokens followed, and then a few of the oldest of 2,048
// rows the drafter conditions on are others. Its drafts may differ there; no token does.

#include "models/muse_glimmer/execution/dflash2_drafter.h"
#include "models/muse_glimmer/program/program.h"
#include "runtime/prefix_cache/block_hash.h"
#include "runtime/prefix_cache/lane_cache.h"
#include "runtime/prefix_cache/sibling_wait.h"

#include <algorithm>
#include <stdexcept>

namespace infernix::models::muse_glimmer {

namespace pc    = runtime::prefix_cache;
namespace paged = runtime::paged_prefix;

std::uint32_t Program::capture_reach() const noexcept {
    // A position F reads keys from F - 2047 on: the target's ring holds [E - kTargetRingSlots, E).
    // A prompt's last call goes on through the reply's header.
    return kRingSpareRows - plan_.spec.header;
}

void Program::start_prefix(const ContextCacheOptions& options) {
    if (!options.enabled || options.host_capacity_bytes.value_or(0) == 0) { return; }
    if (prefix_) { throw std::logic_error("Muse Glimmer: the prefix cache starts once"); }
    paged::LaneImages images;
    // Each of the target's rings, by position, and each head's of the drafter's planes.
    constexpr std::size_t kRingBytes = std::size_t{kTargetRingSlots} * kKvRowBytes;
    auto* const rings                = static_cast<std::byte*>(plan_.state.rings.bind(backing_).data);
    for (std::size_t at = 0; at < kRingLaneBytes; at += kRingBytes) { images.parts.push_back({rings + at, kRingLaneBytes, kRingBytes, kKvRowBytes}); }
    if (drafter_) {
        for (const auto& plane : drafter_->lane_planes()) {
            constexpr std::size_t kPosition = std::size_t{kTargetHeadDim} * sizeof(std::uint16_t);
            const std::size_t head          = plane.bytes / kDraftKvHeads;
            for (std::size_t h = 0; h < kDraftKvHeads; ++h) { images.parts.push_back({plane.device + h * head, plane.bytes, head, kPosition}); }
        }
    }
    paged::PrefixCacheConfig config =
        paged::lane_cache_config(options, "Muse Glimmer 1.5", {'N', 'I', 'N', 'F', 'M', 'U', 'S', 'E'}, plan_.spec.pages);
    if (plan_.capture_stage.bytes != 0) {
        if (images.image_bytes() != plan_.capture_stage.bytes) { throw std::logic_error("Muse Glimmer: a snapshot's size and its plan disagree"); }
        config.capture_stage = static_cast<std::byte*>(plan_.capture_stage.bind(backing_).data);
    }
    save_control_ = options.hybrid.persistent_save;
    // What recomputing costs against a transfer, from the first-token times of 256 to 131,072 tokens (the bring-up document).
    config.index.cost.chunk_tokens           = plan_.spec.chunk;
    config.index.cost.chunk_seconds          = 5.0e-3;
    config.index.cost.call_route_fraction    = 0.0;
    config.index.cost.token_seconds          = 1.0 / 16'700;
    config.index.cost.attention_pair_seconds = 1.0e-9;
    config.index.cost.h2d_bytes_per_second   = 22e9;
    snapshot_seconds_ = 2.0 * static_cast<double>(images.image_bytes()) / config.index.cost.h2d_bytes_per_second;
    prefix_ = std::make_unique<paged::PrefixCache>(config, *pool_, images, *options.host_capacity_bytes, device_.stream);
    tool_holds_.enable(options.hybrid.tool_call_hold.value_or(std::chrono::milliseconds{0}).count() > 0);
}

void Program::start_pressure(std::uint64_t reserve, bool trim, DiagnosticObserver observer) {
    if (!prefix_) { return; }
    pressure_ = std::make_unique<paged::HostPressure>(paged::HostTierOps::of(prefix_.get()), device_.device, reserve, trim,
                                                     std::move(observer));
}

bool Program::hybrid_poll_storage() { return prefix_ && paged::poll_storage(*prefix_); }

namespace {

// The extra keys of the lane's ledger, a full block each, as a later prompt that holds the reply has them: past the prompt's own, every
// image and video of the prompt lies before the block.
std::vector<std::uint64_t> ledger_extras(const Lane& l) {
    const PreparedPromptData& prompt = *l.source;
    std::uint64_t past               = prompt.media_keys.empty() ? 0 : prompt.media_keys.back();
    if (l.gate.cut()) { past = ablate::cut_extra(past); }
    std::vector<std::uint64_t> extras = prompt.block_extras;
    if (past != 0 || !extras.empty()) { extras.resize(l.tokens.size() / pc::kBlockTokens, past); }
    return extras;
}

} // namespace

pc::MatchResult Program::usable_prefixes(const RequestBasePlan& base, const ResumeState* resume) {
    // A paused lane the gate cut keeps its prompt under the cut's keys. A source past a user message the gate has not read
    // would skip it.
    const PreparedPromptData& prompt = resume != nullptr ? *resume->saved.source : *base.prompt;
    const ablate::RequestGate& gate  = resume != nullptr ? resume->saved.gate : base.gate;
    const auto unread                = gate.limit();
    if (!cache_usable() || !prompt.reusable || !base.options.allow_prefix_reuse) { return {}; }
    pc::MatchResult match;
    if (resumes_reply(base, resume)) {
        const std::span<const TokenId> ledger = source_tokens(base, resume);
        const auto extras                     = ledger_extras(resume->saved);
        match = prefix_->index().match(ledger, pc::block_lookup_hashes(ledger, extras), extras, static_cast<std::uint32_t>(ledger.size()));
    } else {
        match = prefix_->index().match(prompt.token_ids, prompt.block_hashes, prompt.block_extras, base.limits.prompt_tokens);
    }
    std::erase_if(match.candidates, [&](const pc::MatchCandidate& c) {
        return !prompt.can_restore(c.frontier) || (unread && c.frontier > *unread) ||
               (gate.cut() && c.frontier < pc::kBlockTokens) || // no block key tells it from a stock request's
               (resume != nullptr && c.frontier > resume->frontier());
    });
    return match;
}

bool Program::cache_usable() noexcept {
    if (!prefix_ || ledger_.usable()) { return prefix_ != nullptr; }
    if (std::ranges::any_of(lanes_, [](const Lane& l) { return l.active; })) { return false; }
    ledger_.rebuild(*prefix_);
    return true;
}

std::vector<SourceCandidate> Program::hybrid_sources(const RequestBasePlan& base, const ResumeState* resume) {
    waiting_for_ssd_ = false;
    if (!cache_usable()) { return {SourceCandidate{}}; }
    // Device transfers only: a promotion that landed during this scan wakes the next one.
    prefix_->poll();
    auto& index = prefix_->index();
    auto match  = usable_prefixes(base, resume);
    const std::span<const TokenId> tokens = source_tokens(base, resume);
    if (prefix_->await_extended_capture(match.path, tokens)) { match = usable_prefixes(base, resume); }
    const auto filling = [](const pc::MatchCandidate& c) { return c.filling_blocks != 0; };
    if (prefix_->prefetch_landing() && std::ranges::any_of(match.candidates, filling)) {
        // A batch takes milliseconds, and skipping it would pick a shallower source.
        prefix_->await_prefetch();
        match = usable_prefixes(base, resume);
    }
    std::erase_if(match.candidates, filling);
    std::optional<std::size_t> chosen;
    const auto count = static_cast<std::uint32_t>(tokens.size());
    if (!match.candidates.empty()) { chosen = index.choose(match, count).candidate; }
    if (resume == nullptr && await_sibling(base, chosen ? match.candidates[*chosen].frontier : 0U)) { return {}; }
    return paged::offer_sources(*prefix_, std::move(match), chosen, count, waiting_for_ssd_);
}

// A prompt cut in two costs its first token 11 ms (a 270-token chat, RTX 5090, 2026-12-21): the call, and this.
constexpr double kSplitSeconds = 6.0e-3;

// No sources: the Engine asks again at each of that lane's prompt calls.
bool Program::await_sibling(const RequestBasePlan& base, std::uint32_t reuse) {
    const PreparedPromptData& prompt = *base.prompt;
    if (coalesce_wait_ <= 0.0 || !prompt.reusable || !base.options.allow_prefix_reuse || base.gate.limit() || base.gate.cut()) { return false; }
    std::array<pc::SiblingPrompt, kMaxLanes> siblings;
    std::size_t count = 0;
    for (std::uint32_t i = 0; i < lanes_.size(); ++i) {
        const Lane& l = lanes_[i];
        // A replay plans no snapshot of its prompt, and a gate may still compute one again.
        if (!l.active || l.restart || l.processed < l.replay_end || l.processed >= l.prompt || !l.prefix.identity || l.gate.limit() || l.gate.cut()) { continue; }
        const PreparedPromptData& own = *l.prefix.identity;
        siblings[count++] = {.keys = {std::span<const TokenId>(l.tokens).first(l.prompt), own.block_hashes, own.block_extras},
                             .lane = i, .computed = l.processed, .captured = std::max(l.prefix.base, l.prefix.captured),
                             .taps = l.prefix.taps};
    }
    return paged::await_sibling(*prefix_, {prompt.token_ids, prompt.block_hashes, prompt.block_extras}, reuse, std::span(siblings).first(count),
                                {.limit_seconds = coalesce_wait_, .split_seconds = kSplitSeconds, .snapshot_seconds = snapshot_seconds_}, false,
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
    return paged::prefetch_source(*prefix_, match, prefix_->index().choose(match, base.limits.prompt_tokens).candidate, spare_only);
}

void Program::hybrid_hold_queue(std::span<const RequestBasePlan* const> queue, std::span<const ResumeState* const> resumes) {
    if (!cache_usable()) { return; }
    if (queue.size() != resumes.size()) { throw std::logic_error("Muse Glimmer: a queue without its resume entries"); }
    auto& index = prefix_->index();
    pc::QueueHolds holds;
    for (std::size_t i = 0; i < queue.size() && !holds.full(); ++i) {
        if (queue[i] == nullptr || !queue[i]->prompt) { continue; }
        const auto match = usable_prefixes(*queue[i], resumes[i]);
        const auto tokens = static_cast<std::uint32_t>(source_tokens(*queue[i], resumes[i]).size());
        if (const auto chosen = index.choose(match, tokens).candidate) {
            holds.add(match.candidates[*chosen].snapshot);
        }
    }
    tool_holds_.apply(*prefix_, plan_.spec.replies, holds);
    index.set_queue_holds(holds.refs());
}

bool Program::hybrid_reclaim(runtime::ContextResourceUsage shortage) {
    return prefix_ && paged::reclaim_pages(*prefix_, *pool_, shortage.main_kv_pages);
}

bool Program::make_room(std::uint32_t pages) { return paged::make_room(prefix_.get(), *pool_, pages); }

void Program::plan_prefix(Lane& next, const SourceCandidate& source, std::uint32_t target) {
    const auto reused = source.reused_tokens;
    next.prefix = {};
    const bool prompt_left = target < next.prompt;
    if (!prefix_ || !ledger_.usable() || !next.source->reusable || !next.options.allow_prefix_reuse || (!prompt_left && !plan_.spec.replies)) { return; }
    LanePrefix& p = next.prefix;
    p.identity    = next.source;
    p.path.reserve(next.prompt / pc::kBlockTokens);
    if (!prompt_left) { return; } // a resume takes snapshots only of what its prompt still has to compute, and of its reply
    p.taps = pc::plan_paged_taps({.tokens = next.prompt, .base = reused, .computed = target, .cached = source.branch_tokens},
                                 next.source->tap_hints, next.source->media_exclusions, prefix_->taps(), prefix_->index().config().cost);
    // Cutting the prompt for a snapshot takes a call more: only for one the Host store has room for or values above what it holds.
    std::uint32_t last = reused;
    std::erase_if(p.taps, [&](const pc::PlannedTap& tap) {
        const bool cuts = tap.placement == pc::TapPlacement::Exact && tap.position + capture_reach() < next.prompt;
        const bool tail = tap.position % pc::kBlockTokens != 0;
        // offer_sources asked for the branch, on its path.
        if (cuts && tap.position != source.branch_tokens &&
            !prefix_->index().has_host_image_room(tail, prefix_->index().estimate_priority(last, tap.position, tail, {}))) {
            return true;
        }
        last = std::max(last, tap.position);
        return false;
    });
}

int* Program::page_table(std::uint32_t slot) {
    return static_cast<int*>(plan_.state.tables.bind(backing_).data) + static_cast<std::size_t>(slot) * plan_.state.pages_per_lane;
}

void Program::restore_prefix(Lane& l, std::uint32_t slot, const SourceCandidate& source, bool resumed) {
    l.mapped = paged::restore_source(*prefix_, *pool_, source, l.prefix, l.permit, l.pages, slot, device_.stream, resumed,
                                     l.options.publish_endpoint && !l.options.background);
    upload_pinned(page_table(slot), l.mapped.data(), l.mapped.size() * sizeof(int), device_.stream);
    l.processed = l.prefix.base;
    // Its conversation is back; the Engine's idle pass over it is no client.
    if (!l.options.background) { tool_holds_.resumed(*prefix_, source.quote->snapshot); }
}

std::uint32_t Program::next_chunk(const Lane& l) const noexcept {
    // A call delays every other lane's next token: it is shorter while there are any. Its width changes no bit.
    const bool shared = plan_.spec.shared_chunk != 0 &&
                        std::ranges::any_of(lanes_, [&](const Lane& other) { return other.active && &other != &l; });
    const std::uint32_t count = std::min(shared ? plan_.spec.shared_chunk : plan_.spec.chunk, l.prompt - l.processed);
    for (const pc::PlannedTap& tap : l.prefix.taps) {
        if (tap.placement != pc::TapPlacement::Exact || tap.position <= l.processed) { continue; }
        if (tap.position + capture_reach() < l.processed + count) { return tap.position - l.processed; }
        break;
    }
    // The last call has room for the reply's header, or it is not the last: the header never depends on how the prompt was cut.
    const auto header = static_cast<std::uint32_t>(reply_header(l).size());
    if (header != 0 && l.processed + count == l.prompt && count + header > plan_.spec.chunk) { return count - header; }
    return count;
}

void Program::map_shared(Lane& l, std::uint32_t slot, std::size_t block, DeviceKVPageHandle page) {
    l.mapped[block] = static_cast<int>(pool_->page_number(page));
    upload_pinned(page_table(slot) + block, &l.mapped[block], sizeof(int), device_.stream);
}

void Program::publish_prefix(Lane& l, std::uint32_t slot) {
    LanePrefix& p = l.prefix;
    if (!p.identity || !ledger_.usable()) { return; }
    prefix_->poll();
    const std::uint32_t end  = l.processed;
    const auto& hashes       = p.identity->block_hashes;
    const std::size_t blocks = std::min<std::size_t>(end / pc::kBlockTokens, hashes.size());
    paged::publish_blocks(*prefix_, p, p.path, l.pages, {l.tokens, hashes, p.identity->block_extras}, blocks,
                          [&](std::size_t i, DeviceKVPageHandle shared) { map_shared(l, slot, i, shared); });
    // A snapshot at its own position when the image serves it, else (a flexible one the call passed) at the call's end;
    // never at the prompt's end, of which one token is always computed.
    while (!p.taps.empty() && p.taps.front().position <= end) {
        const pc::PlannedTap tap = p.taps.front();
        p.taps.erase(p.taps.begin());
        // Taken at the call's end it would leave no room for a later one the call also passed, such as the opener.
        if (tap.placement == pc::TapPlacement::Flexible && !p.taps.empty() && p.taps.front().position <= end) { continue; }
        const std::uint32_t at = std::min(tap.position + capture_reach() >= end ? tap.position : end, l.prompt - 1);
        if (at <= p.deepest() || !p.identity->can_restore(at) ||
            (l.gate.cut() && at < pc::kBlockTokens)) { // keyed by its tokens alone
            continue;
        }
        const auto kind = tap.boundary ? pc::SnapshotKind::Boundary : pc::SnapshotKind::Tap;
        const bool saved = paged::capture_lane(*prefix_, p,
                                               {.id = ++next_capture_, .lane = slot, .frontier = at, .kind = kind,
                                                .background = l.options.background},
                                               l.tokens, l.pages, device_.stream);
        if (saved) {
            taps_retried_ += tap.retry ? 1U : 0U;
        } else if (tap.placement == pc::TapPlacement::Flexible && !tap.retry) {
            pc::retry_paged_tap(p.taps, end, l.prompt, plan_.spec.chunk, false, p.identity->media_exclusions);
        }
    }
}

bool Program::captures_reply(const Lane& l, std::uint32_t gain) const noexcept {
    const LanePrefix& p = l.prefix;
    // The last token is pending: forced tokens the model has not read, a replay or a prompt still to compute leave no such state. A request
    // of one token never fills the drafter's ring.
    return plan_.spec.replies && prefix_ && ledger_.usable() && p.identity && !p.withdraw && !l.restart && l.replay_end <= l.processed &&
           l.processed >= l.prompt && l.tokens.size() == l.processed + std::size_t{1} && l.options.requested_output_tokens > 1 &&
           l.processed >= p.deepest() + gain && l.source->can_restore(l.processed) &&
           !(l.gate.cut() && l.processed < pc::kBlockTokens); // no block key would tell it from a stock request's
}

std::exception_ptr Program::capture_reply(Lane& l, std::uint32_t slot, bool pausing) noexcept {
    try {
        const std::span<const TokenId> ledger(l.tokens);
        const auto extras = ledger_extras(l);
        const auto hashes = pc::block_lookup_hashes(ledger, extras);
        // Each round's commit gave the drafter's ring its columns, and a round's rejected rows lie within the target's spare unit.
        (void)paged::capture_ledger(*prefix_, l.prefix, {ledger, hashes, extras}, l.pages,
                                    {.id = ++next_capture_, .lane = slot, .frontier = l.processed, .kind = pc::SnapshotKind::Endpoint, .ends = true,
                                     .prompt = l.prompt, .background = l.options.background, .resume_point = pausing},
                                    device_.stream, [&](std::size_t block, DeviceKVPageHandle page) { map_shared(l, slot, block, page); });
    } catch (const DeviceMemoryExhausted&) {
        return std::current_exception();
    } catch (const std::exception& error) {
        try {
            if (diagnostics_.callback) {
                diagnostics_.callback(Diagnostic{.level = DiagnosticLevel::Warning,
                                                 .message = std::string("Muse Glimmer 1.5 did not cache a reply: ") + error.what()});
            }
        } catch (...) {}
    }
    return {};
}

void Program::release_prefix(Lane& l, paged::CacheLedger::Paused* paused) noexcept {
    LanePrefix& p = l.prefix;
    if (prefix_ && l.active) {
        try { // rows with no packed form may lie in what the request published, whatever ended it
            p.withdraw = p.withdraw || unpackable_at(static_cast<std::uint32_t>(&l - lanes_.data())).has_value();
        } catch (...) { ledger_.fail(); }
        const std::uint32_t created = paged::release_lane(*prefix_, ledger_, tool_holds_, p, l.prompt, paused, [this](const std::string& line) {
            try {
                if (diagnostics_.callback) {
                    diagnostics_.callback(Diagnostic{.level = DiagnosticLevel::Warning, .message = "Muse Glimmer 1.5: " + line});
                }
            } catch (...) {}
        });
        if (l.cached) { *l.cached += created; }
    }
    p = {};
}

CacheStats Program::hybrid_stats() const noexcept {
    if (!prefix_) { return {}; }
    CacheStats out{paged::cache_stats(*prefix_), taps_retried_};
    out.tool_call_holds = tool_holds_.placed();
    return out;
}

pc::PersistResult Program::attach_prefix_file(const std::filesystem::path& path, std::string fingerprint,
                                              const StartupObserver& observer) {
    if (!prefix_) { throw std::logic_error("Muse Glimmer: a prefix cache file needs the Host tier"); }
    std::function<void(std::span<const std::byte>)> scores;
    if (gate_) {
        scores = [this](std::span<const std::byte> bytes) { (void)ablate::load_gate_scores(*gate_, bytes, gate_table_); };
    }
    return ledger_.attach(*prefix_, path, std::move(fingerprint), observer, std::move(scores));
}

std::optional<pc::PersistResult> Program::save_prefix_cache_now(const CancellationView& abandoned) {
    if (!prefix_) { return {}; }
    return ledger_.save_due(*prefix_, device_.stream, abandoned, [this] { return gate_scores(); });
}

void Program::shutdown_cleanup() noexcept {
    fail_all_cleanup();
    if (cache_usable()) { ledger_.save_at_shutdown(*prefix_, device_.stream, save_control_, [this] { return gate_scores(); }); }
}

} // namespace infernix::models::muse_glimmer
