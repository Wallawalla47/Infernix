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
    // A position F reads keys from F - 2047 on: the target's ring holds [E - 2112, E).
    return kRingSpareRows;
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
}

void Program::start_pressure(std::uint64_t reserve, bool trim, DiagnosticObserver observer) {
    if (!prefix_) { return; }
    pressure_ = std::make_unique<paged::HostPressure>(paged::HostTierOps::of(prefix_.get()), device_.device, reserve, trim,
                                                     std::move(observer));
}

bool Program::hybrid_poll_storage() { return prefix_ && paged::poll_storage(*prefix_); }

pc::MatchResult Program::usable_prefixes(const RequestBasePlan& base, const ResumeState* resume) {
    // A paused lane the gate cut keeps its prompt under the cut's keys. A source past a user message the gate has not read
    // would skip it.
    const PreparedPromptData& prompt = resume != nullptr ? *resume->saved.source : *base.prompt;
    const ablate::RequestGate& gate  = resume != nullptr ? resume->saved.gate : base.gate;
    const auto unread                = gate.limit();
    if (!cache_usable() || !prompt.reusable || !base.options.allow_prefix_reuse) { return {}; }
    auto match = prefix_->index().match(prompt.token_ids, prompt.block_hashes, prompt.block_extras, base.limits.prompt_tokens);
    std::erase_if(match.candidates, [&](const pc::MatchCandidate& c) {
        return c.filling_blocks != 0 || !prompt.can_restore(c.frontier) || (unread && c.frontier > *unread) ||
               (gate.cut() && c.frontier < pc::kBlockTokens) || // no block key tells it from a stock request's
               (resume != nullptr && c.frontier >= resume->frontier());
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
    if (prefix_->await_extended_capture(match.path, base.prompt->token_ids)) { match = usable_prefixes(base, resume); }
    std::optional<std::size_t> chosen;
    if (!match.candidates.empty()) { chosen = index.choose(match, base.limits.prompt_tokens).candidate; }
    if (resume == nullptr && await_sibling(base, chosen ? match.candidates[*chosen].frontier : 0U)) { return {}; }
    return paged::offer_sources(*prefix_, match, chosen, waiting_for_ssd_);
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

void Program::hybrid_hold_queue(std::span<const RequestBasePlan* const> queue, std::span<const ResumeState* const> resumes) {
    if (!cache_usable()) { return; }
    if (queue.size() != resumes.size()) { throw std::logic_error("Muse Glimmer: a queue without its resume entries"); }
    auto& index = prefix_->index();
    paged::QueueHolds holds;
    for (std::size_t i = 0; i < queue.size() && !holds.full(); ++i) {
        if (queue[i] == nullptr || !queue[i]->prompt) { continue; }
        const auto match = usable_prefixes(*queue[i], resumes[i]);
        if (const auto chosen = index.choose(match, queue[i]->limits.prompt_tokens).candidate) {
            holds.add(match.candidates[*chosen].snapshot);
        }
    }
    index.set_queue_holds(holds.refs());
}

bool Program::hybrid_reclaim(runtime::ContextResourceUsage shortage) {
    return prefix_ && paged::reclaim_pages(*prefix_, *pool_, shortage.main_kv_pages);
}

bool Program::make_room(std::uint32_t pages) { return paged::make_room(prefix_.get(), *pool_, pages); }

void Program::plan_prefix(Lane& next, std::uint32_t reused, std::uint32_t target) {
    next.prefix = {};
    // A resume captures only what its prompt still has to compute.
    if (!prefix_ || !ledger_.usable() || !next.source->reusable || !next.options.allow_prefix_reuse || target >= next.prompt) { return; }
    LanePrefix& p = next.prefix;
    p.identity    = next.source;
    p.path.reserve(next.prompt / pc::kBlockTokens);
    p.taps = pc::plan_taps(next.prompt, reused, next.source->tap_hints, {}, next.source->media_exclusions, prefix_->taps());
    std::erase_if(p.taps, [&](const pc::PlannedTap& tap) { return tap.position <= target; });
    // Cutting the prompt for a snapshot takes a call more: only for one the Host store has room for or values above what it holds.
    std::uint32_t last = reused;
    std::erase_if(p.taps, [&](const pc::PlannedTap& tap) {
        const bool cuts = tap.placement == pc::TapPlacement::Exact && tap.position + capture_reach() < next.prompt;
        const bool tail = tap.position % pc::kBlockTokens != 0;
        if (cuts && !prefix_->index().has_host_image_room(tail, prefix_->index().estimate_priority(last, tap.position, tail))) { return true; }
        last = std::max(last, tap.position);
        return false;
    });
}

int* Program::page_table(std::uint32_t slot) {
    return static_cast<int*>(plan_.state.tables.bind(backing_).data) + static_cast<std::size_t>(slot) * plan_.state.pages_per_lane;
}

void Program::restore_prefix(Lane& l, std::uint32_t slot, const SourceCandidate& source, bool resumed) {
    l.mapped = paged::restore_source(*prefix_, *pool_, source, l.prefix, l.permit, l.pages, slot, device_.stream, resumed);
    upload_pinned(page_table(slot), l.mapped.data(), l.mapped.size() * sizeof(int), device_.stream);
    l.processed = l.prefix.base;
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
    return count;
}

void Program::publish_prefix(Lane& l, std::uint32_t slot) {
    LanePrefix& p = l.prefix;
    if (!p.identity || !ledger_.usable()) { return; }
    prefix_->poll();
    const std::uint32_t end  = l.processed;
    const auto& hashes       = p.identity->block_hashes;
    const std::size_t blocks = std::min<std::size_t>(end / pc::kBlockTokens, hashes.size());
    paged::publish_blocks(*prefix_, p, p.path, l.pages, {l.tokens, hashes, p.identity->block_extras}, blocks,
                          [&](std::size_t i, DeviceKVPageHandle shared) {
                              l.mapped[i] = static_cast<int>(pool_->page_number(shared));
                              upload_pinned(page_table(slot) + i, &l.mapped[i], sizeof(int), device_.stream);
                          });
    // A snapshot at its own position when the image serves it, else (a flexible one the call passed) at the call's end;
    // never at the prompt's end, of which one token is always computed.
    while (!p.taps.empty() && p.taps.front().position <= end) {
        const pc::PlannedTap tap = p.taps.front();
        p.taps.erase(p.taps.begin());
        const std::uint32_t at = std::min(tap.position + capture_reach() >= end ? tap.position : end, l.prompt - 1);
        if (at <= p.deepest() || !p.identity->can_restore(at) ||
            (l.gate.cut() && at < pc::kBlockTokens)) { // keyed by its tokens alone
            continue;
        }
        const auto kind = tap.boundary ? pc::SnapshotKind::Boundary : pc::SnapshotKind::Tap;
        (void)paged::capture_lane(*prefix_, p, {.id = ++next_capture_, .lane = slot, .frontier = at, .kind = kind}, l.tokens, l.pages, device_.stream);
    }
}

void Program::release_prefix(Lane& l, paged::CacheLedger::Paused* paused) noexcept {
    LanePrefix& p = l.prefix;
    if (prefix_ && l.active) {
        try { // rows with no packed form may lie in what the request published, whatever ended it
            p.withdraw = p.withdraw || unpackable_at(static_cast<std::uint32_t>(&l - lanes_.data())).has_value();
        } catch (...) { ledger_.fail(); }
        const std::uint32_t created = paged::release_lane(*prefix_, ledger_, p, l.prompt, paused, [this](const std::string& line) {
            if (diagnostics_.callback) {
                diagnostics_.callback(Diagnostic{.level = DiagnosticLevel::Warning, .message = "Muse Glimmer 1.5: " + line});
            }
        });
        if (l.cached) { *l.cached += created; }
    }
    p = {};
}

CacheStats Program::hybrid_stats() const noexcept { return prefix_ ? paged::cache_stats(*prefix_) : CacheStats{}; }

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
