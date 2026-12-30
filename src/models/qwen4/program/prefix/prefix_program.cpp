// The Program side of Qwen4's prefix cache (docs/maintainer/qwen3_8-flash-next-design.md §19.3.1):
// admission against the index, activation with per-layer restores, block publication, Host-born taps
// and endpoints, and release. The binding (prefix_cache.h) moves the bytes.

#include "models/qwen4/program/program_impl.h"
#include "models/qwen4/program/prefix/test_taps.h"
#include "models/qwen3_5/program/prefix/block_keys.h"
#include "runtime/prefix_cache/block_hash.h"
#include "runtime/prefix_cache/periodic_save.h"
#include "runtime/prefix_cache/prefix_holds.h"
#include "runtime/prefix_cache/source_policy.h"

#include <algorithm>
#include <atomic>
#include <filesystem>
#include <mutex>
#include <string>
#include <system_error>
#include <vector>

namespace infernix::models::qwen4::testing {
namespace {
std::atomic<std::int64_t> forced_tap_position{-1}; // -1: none
std::atomic<std::uint32_t> restore_delay_us{0};
std::atomic<bool> restore_fault{false};
std::atomic<bool> ablation_restart_fault{false};
std::atomic<std::uint64_t> drain_count{0};
std::atomic<std::uint64_t> captures_known{0};
std::atomic<std::uint64_t> tap_block_write_count{0};
std::atomic<std::int64_t> binding_hold_until{0}; // steady_clock ticks; 0: none
std::atomic<std::uint64_t> held_finish_count{0};
std::atomic<bool> wide_recording{false};
std::mutex wide_mutex;
std::vector<WideScope> recorded_wide_scopes;
std::atomic<std::int32_t> noted_staging_slots{0};
std::atomic<bool> noted_full_tier{false};
} // namespace

void note_staging(std::int32_t slots, bool full_tier) noexcept {
    noted_full_tier.store(full_tier);
    noted_staging_slots.store(slots);
}

std::int32_t staging_slots() noexcept { return noted_staging_slots.load(); }

bool staging_full_tier() noexcept { return noted_full_tier.load(); }

void record_wide_scopes(bool enabled) {
    const std::lock_guard lock(wide_mutex);
    if (enabled) { recorded_wide_scopes.clear(); }
    wide_recording.store(enabled);
}

std::vector<WideScope> wide_scopes() {
    const std::lock_guard lock(wide_mutex);
    return recorded_wide_scopes;
}

void note_wide_scope(const WideScope& scope) {
    if (!wide_recording.load(std::memory_order_relaxed)) { return; }
    const std::lock_guard lock(wide_mutex);
    recorded_wide_scopes.push_back(scope);
}

void set_binding_hold(std::chrono::milliseconds hold) noexcept {
    binding_hold_until.store(hold.count() == 0 ? 0
                                               : (std::chrono::steady_clock::now() + hold).time_since_epoch().count());
}

bool binding_held() noexcept {
    const std::int64_t until = binding_hold_until.load();
    return until != 0 && std::chrono::steady_clock::now().time_since_epoch().count() < until;
}

void count_held_finish() noexcept { held_finish_count.fetch_add(1, std::memory_order_relaxed); }

std::uint64_t held_finishes() noexcept { return held_finish_count.load(std::memory_order_relaxed); }

void set_restore_fault() noexcept { restore_fault.store(true); }

bool take_restore_fault() noexcept { return restore_fault.exchange(false); }

void set_ablation_restart_fault() noexcept { ablation_restart_fault.store(true); }

bool take_ablation_restart_fault() noexcept { return ablation_restart_fault.exchange(false); }

void count_tap_block_writes(std::uint64_t blocks) noexcept {
    tap_block_write_count.fetch_add(blocks, std::memory_order_relaxed);
}

std::uint64_t tap_block_writes() noexcept { return tap_block_write_count.load(std::memory_order_relaxed); }

void count_drain() noexcept { drain_count.fetch_add(1, std::memory_order_relaxed); }

std::uint64_t drains() noexcept { return drain_count.load(std::memory_order_relaxed); }

void record_known_captures(std::uint64_t count) noexcept { captures_known.store(count, std::memory_order_relaxed); }

std::uint64_t known_captures() noexcept { return captures_known.load(std::memory_order_relaxed); }

void set_restore_delay(std::uint32_t microseconds) noexcept { restore_delay_us.store(microseconds); }

std::uint32_t restore_delay() noexcept { return restore_delay_us.load(); }

void set_forced_tap(std::optional<std::uint32_t> position) noexcept {
    forced_tap_position.store(position ? static_cast<std::int64_t>(*position) : -1);
}

std::optional<std::uint32_t> forced_tap() noexcept {
    const std::int64_t value = forced_tap_position.load();
    if (value < 0) { return std::nullopt; }
    return static_cast<std::uint32_t>(value);
}
} // namespace infernix::models::qwen4::testing

namespace infernix::models::qwen4::detail {

namespace pc = runtime::prefix_cache;

namespace {

constexpr std::uint32_t kBlock = pc::kBlockTokens;
constexpr std::size_t kFlushWords = 10; // an MR3 flush call's staging words
// Blocks one prefetch batch copies at most (one page each; 256 pages are ~240 MB, ~9 ms of H2D).
constexpr std::uint32_t kPrefetchBatchBlocks = 256;

} // namespace

// ---- construction ------------------------------------------------------------------------------------

void ProgramImpl::create_prefix_cache() {
    if (!options_.prefix_cache) { return; }
    const auto lanes = static_cast<std::uint32_t>(options_.max_concurrency);
    // A DFlash2 drafter's context ring: per layer, one lane's K and V (the lane is outermost).
    prefix::DraftRingGeometry ring;
    std::vector<std::byte*> ring_k, ring_v;
    if (dflash2_) {
        ring.layers = dflash_ring_->layer_count();
        for (std::uint32_t l = 0; l < ring.layers; ++l) {
            const CyclicKVCacheLayerView view = dflash_ring_->layer_view(l);
            ring.k_bytes                      = view.k.bytes() / lanes;
            ring.v_bytes                      = view.v.bytes() / lanes;
            ring_k.push_back(static_cast<std::byte*>(view.k.data));
            ring_v.push_back(static_cast<std::byte*>(view.v.data));
        }
    }
    image_layout_    = prefix::plan_state_image(prefix::state_image_spec(
        c_, mtp_, options_.kv_cache, ring, options_.fp16_gdn_state ? DType::FP16 : DType::FP32));
    lane_image_      = std::make_unique<prefix::LaneStateImage>(
        image_layout_,
        prefix::LaneStateBuffers{.gdn       = gdn_.get(),
                                 .lanes     = lanes,
                                 .ple       = static_cast<std::byte*>(ple_backing_.p),
                                 .tails     = static_cast<std::byte*>(tails_backing_.p),
                                 .mtp_saved = mtp_ ? static_cast<std::byte*>(mtp_saved_.p) : nullptr,
                                 .window    = static_cast<std::byte*>(window_backing_.p),
                                 .window_geometry = window_geometry_,
                                 .ring_k    = std::move(ring_k),
                                 .ring_v    = std::move(ring_v)});
    prefix::PrefixCacheConfig config;
    config.index.cost = options_.prefix_cost;
    config.taps       = options_.prefix_taps;
    config.kv_pages   = kv_pages_;
    config.ssd_bytes     = options_.prefix_ssd_bytes;
    config.ssd_directory = options_.prefix_ssd_directory;
    config.ssd_write_bytes_per_hour = options_.prefix_ssd_write_bytes_per_hour;
    config.ssd_kept_file            = options_.prefix_ssd_kept_file;
    config.host_ceiling_bytes       = options_.prefix_host_growth_bytes;
    tool_holds_.enable(options_.tool_call_holds);
    prefix_           = std::make_unique<prefix::PrefixCache>(config, *pool_, kv_geometry_, *lane_image_,
                                                            options_.prefix_host_bytes, device_.stream);
    if (mtp_) {
        // The MR3 flush cell's inputs: token, cell, slot and table row.
        // id, cell, slot, row, then the cell's RoPE position and its pooled-block start (3 each).
        flush_host_   = PinnedHostBuffer(kFlushWords * sizeof(std::int32_t));
        flush_device_ = DeviceBuffer(kFlushWords * sizeof(std::int32_t));
        CUDA_CHECK(cudaEventCreateWithFlags(&flush_uploaded_, cudaEventDisableTiming));
    }
}

runtime::prefix_cache::PersistResult ProgramImpl::attach_prefix_cache_file(const std::filesystem::path& path, std::string fingerprint,
                                                             const StartupObserver& observer) {
    if (!prefix_) { return {.message = "the prefix cache is not enabled"}; }
    if (path.empty()) { throw std::invalid_argument("prefix cache file path is empty"); }
    // --dynamic-ablation's turn scores come back with the cache: the conversations it holds need no probe.
    runtime::prefix_cache::PersistResult loaded = prefix_->load(
        path, fingerprint, observer, [this](std::span<const std::byte> bytes) { take_ablation_scores(bytes); });
    prefix_file_                  = path;
    prefix_fingerprint_           = std::move(fingerprint);
    prefix_saved_writes_          = prefix_->counters().host_write_bytes;
    return loaded;
}

std::optional<runtime::prefix_cache::PersistResult> ProgramImpl::save_prefix_cache_now(const CancellationView& abandoned) {
    runtime::prefix_cache::SsdTier* const kept =
        prefix_ && prefix_->ssd() != nullptr && prefix_->ssd()->kept() ? prefix_->ssd() : nullptr;
    if (!prefix_ || prefix_file_.empty() ||
        !runtime::prefix_cache::periodic_save_due(prefix_->counters().host_write_bytes, prefix_saved_writes_, kept)) {
        return std::nullopt;
    }
    // As at shutdown: Host writes and copy-outs land, then the save reads the slabs (lanes pinning a
    // path do not matter, the save only reads).
    device_.synchronize();
    prefix_->drain();
    // Withdrawn entries a transfer pinned never reach the file (hybrid-prefix-cache-spec §7.8): the SSD transfers
    // land first (their pins drop), then the withdrawal is retried. An entry a live lane still pins defers the save;
    // the cache stays dirty for the next one.
    if (!runtime::prefix_cache::settle_for_save(prefix_->index(), prefix_->ssd(), prefix_withdrawal_)) {
        return std::nullopt;
    }
    const std::uint64_t written  = prefix_->counters().host_write_bytes;
    const std::uint64_t manifest = kept != nullptr ? kept->manifest_revision() : 0;
    runtime::prefix_cache::PersistResult saved =
        prefix_->save(prefix_file_, prefix_fingerprint_, abandoned, ablation_scores());
    if (saved.ok) {
        prefix_saved_writes_ = written;
        if (kept != nullptr) { kept->manifest_committed(manifest); }
        ++prefix_saves_;
    }
    return saved;
}

// After every lane is released: Host writes and copy-outs land, then the save reads the slabs.
void ProgramImpl::save_prefix_cache_for_shutdown() noexcept {
    if (!prefix_ || prefix_file_.empty()) { return; }
    try {
        device_.synchronize();
        prefix_->drain();
        (void)runtime::prefix_cache::settle_for_save(prefix_->index(), prefix_->ssd(), prefix_withdrawal_);
        // The product may abandon the save (a Ctrl+C during the stop). It counts as running only
        // from here, so an exit never waits for the Device work above.
        const PrefixCacheSaveControl& control = options_.prefix_save;
        if (!control.begin()) {
            prefix_shutdown_save_ = runtime::prefix_cache::PersistResult{.message = "abandoned before it began"};
            return;
        }
        struct Ended {
            const PrefixCacheSaveControl& control;
            bool saved = false;
            ~Ended() { control.end(saved); }
        } ended{control};
        prefix_shutdown_save_ =
            prefix_->save(prefix_file_, prefix_fingerprint_, CancellationView([&control] { return control.abandoned(); }),
                          ablation_scores());
        ended.saved = prefix_shutdown_save_->ok;
    } catch (const std::exception& error) {
        prefix_shutdown_save_ = runtime::prefix_cache::PersistResult{.message = error.what()};
    } catch (...) { prefix_shutdown_save_ = runtime::prefix_cache::PersistResult{.message = "unknown error"}; }
}

void ProgramImpl::pc_make_room(std::uint32_t pages) {
    pc::PrefixCacheIndex& cache = prefix_->index();
    while (pool_->available_pages() < pages) {
        if (cache.evict_device_blocks(pages - pool_->available_pages()) == 0) { return; }
    }
}

// MR3: one kv-only MTP cell for the pending position (cell state_tokens - 1 from the saved residual
// and token history[state_tokens]), the cell the next round's step 0 or catch-up would write.
void ProgramImpl::mtp_flush_cell(Lane& lane, std::uint32_t index) {
    const cudaStream_t stream = device_.stream;
    CUDA_CHECK(cudaEventSynchronize(flush_uploaded_)); // the previous flush has read the staging words
    auto* words      = static_cast<std::int32_t*>(flush_host_.data());
    const auto cell  = lane.state_tokens - 1U;
    words[0]         = lane.history[lane.state_tokens];
    words[1]         = static_cast<std::int32_t>(cell);
    words[2]         = static_cast<std::int32_t>(index);
    words[3]         = static_cast<std::int32_t>(index);
    stage_rope_value(rope_of(lane.rope, cell), std::span<std::int32_t>(words + 4, 3), 1, 0);
    stage_rope_value(block_start_rope(lane.rope, cell, static_cast<std::uint32_t>(r_)), std::span<std::int32_t>(words + 7, 3),
                     1, 0);
    CUDA_CHECK(cudaMemcpyAsync(flush_device_.p, words, kFlushWords * sizeof(std::int32_t), cudaMemcpyHostToDevice, stream));
    CUDA_CHECK(cudaEventRecord(flush_uploaded_, stream));
    auto* device = static_cast<std::int32_t*>(flush_device_.p);
    execution::MtpCall call{.residuals        = saved_column(index).view({width_, 1}),
                            .ids              = Tensor(device, DType::I32, {1}),
                            .positions        = Tensor(device + 1, DType::I32, {1}),
                            .rope_positions   = Tensor(device + 4, DType::I32, {1, 3}),
                            .block_start_rope = Tensor(device + 7, DType::I32, {1, 3}),
                            .slots            = Tensor(device + 2, DType::I32, {1}),
                            .table_rows       = Tensor(device + 3, DType::I32, {1}),
                            .batch            = 1,
                            .width            = 1,
                            .kv_only          = true};
    forward_->run_mtp(call);
    lane.mtp_cells = lane.state_tokens;
}

// ---- admission ---------------------------------------------------------------------------------------

// Chooses the resume source for `prompt` in lane `lane`: the deepest affordable snapshot, else the
// root, or nothing when even the root does not fit now (design §19.3.1, plan §7.1). A resumed request
// (`resumed`) owns its service turn, and the Engine reclaims capacity from the other residents for its
// binding (resource-scheduling §5.2): it takes its deepest cached state (its pause's capture when cached)
// that the whole pool holds, whether or not it fits beside them now, so its binding reports the shortage
// instead of replaying the ledger from a shallower state, whose prefill arithmetic would change the
// request's output. Its source is its own resume point or an earlier state of its own, which shows nothing new of
// the conversation: the selection keeps what its first binding learnt (ResumeStateImpl::follow), so its opener tap
// is planned as before the pause.
std::optional<PrefixSelection> ProgramImpl::prefix_select(const qwen3_5::PreparedPromptData& prompt,
                                                                       const BasePlanImpl& base,
                                                                       std::uint32_t lane, const ResumeStateImpl* resume,
                                                                       std::optional<pc::SnapshotRef> quoted) {
    const bool resumed          = resume != nullptr;
    pc::PrefixCacheIndex& index = prefix_->index();
    const auto n                = static_cast<std::uint32_t>(prompt.token_ids.size());
    const std::uint32_t E       = binding_pages(base, n);
    const auto fits = [&](PrefixSelection& s) {
        // Entries this admission pins stop being evictable: its unpinned Device path blocks and a
        // Device copy-on-write source.
        std::uint32_t evictable_on_path = 0, host_only = 0;
        const std::uint32_t k = s.frontier / kBlock;
        for (std::uint32_t b = 0; b < k; ++b) {
            const pc::NodeView view = index.node(s.path[b]);
            if (view.evictable) { ++evictable_on_path; }
            if (b < s.shared && view.device != pc::CopyState::Resident) { ++host_only; }
        }
        if (s.cow == PrefixCow::Tail) {
            const pc::SnapshotView view = index.snapshot(*s.snapshot);
            if (view.tail_device_copy == pc::CopyState::Resident && view.pins == 0) { ++evictable_on_path; }
        }
        s.need                     = (E - s.shared) + host_only;
        const std::uint64_t room   = static_cast<std::uint64_t>(pool_->available_pages()) + index.device_evictable_blocks() +
                                   kv_grow_pages();
        return static_cast<std::uint64_t>(s.need) + evictable_on_path <= room;
    };
    std::uint32_t cached_tokens = 0; // the prompt prefix held as cached blocks
    const auto planned = [&](PrefixSelection s) {
        s.plan = plan_prefill(prompt, s.frontier, s.existing, base.reuse, branch_tap(s.frontier, cached_tokens, n), s.follow,
                              base.summary.publish_endpoint);
        s.cached_tokens = cached_tokens;
        return s;
    };
    PrefixSelection root;
    root.need = E;
    if (resumed) { root.follow = resume->follow; }
    if (lane == kNoLane) { prefix_ssd_wait_ = false; }
    // A cache waiting to be emptied (a withdrawal or an activation failed) serves nothing meanwhile (IC-D333).
    if (base.reuse && n > 1 && !clear_prefix_on_release_) {
        prefix_->poll();
        pc::MatchResult match = index.match(prompt.token_ids, prompt.block_hashes, prompt.block_extras, n);
        if (prefix_->await_extended_capture(match.path, prompt.token_ids, options_.free_cache_resume)) {
            // The endpoint, or the sibling's tap, this prompt continues has just been published.
            match = index.match(prompt.token_ids, prompt.block_hashes, prompt.block_extras, n);
        }
        if (prefetch_landing() && std::any_of(match.candidates.begin(), match.candidates.end(),
                                              [](const pc::MatchCandidate& c) { return c.filling_blocks != 0; })) {
            // A prefetch is copying blocks this prompt resumes over: they land within a batch's copy
            // time, and skipping them would pick a shallower source.
            prefix_->await_restore(*prefetch_ticket_);
            match = index.match(prompt.token_ids, prompt.block_hashes, prompt.block_extras, n);
        }
        cached_tokens = static_cast<std::uint32_t>(match.path.size()) * kBlock;
        // A frontier strictly inside a Vision item would resume half an image (design §19.3.1).
        const std::vector<pc::TapExclusion> spans = prefix_exclusions(prompt);
        // Without free cache resume a request resumes only from prefill-computed state on the
        // prefill-chunk grid (resume_grid): a tap, never an endpoint (its state is decode's).
        const bool grid = !options_.free_cache_resume;
        // --dynamic-ablation: an undecided request computes its next user message's end; a cut one binds no
        // snapshot inside its prompt's first block (ablation_source_allowed).
        const AblationGate& gate = resume != nullptr && resume->ablation.state != AblationGate::State::Off
                                       ? resume->ablation
                                       : base.ablation;
        std::erase_if(match.candidates, [&](const pc::MatchCandidate& c) {
            return c.filling_blocks != 0 || prefix::inside_exclusion(c.frontier, spans) ||
                   // A lane's selection reads no SSD (its quote promoted the source).
                   (lane != kNoLane && c.ssd_bytes != 0) || !ablation_source_allowed(gate, c.frontier) ||
                   (grid && (c.frontier % resume_grid() != 0 ||
                             index.snapshot(c.snapshot).kind == pc::SnapshotKind::Endpoint));
        });
        // A lane-resident snapshot needs no image restore: its state is still in the lane. The choice does not count that:
        // the quote, which knows no lane, chose without it.
        const std::optional<pc::SnapshotRef> resident =
            lane < lanes_.size() ? prefix_resident(lanes_[lane]) : std::nullopt;
        // The shared rules (runtime/prefix_cache/source_policy.h): a resumed request takes its deepest state,
        // its pause's own capture when that is cached, which leaves nothing to replay (a shallower one would
        // replay the tokens past it with prefill arithmetic); a fresh one the cost model's choice, and a
        // source that fits now in its place only within a prefill chunk of it. Rebuilt when a landing dropped
        // candidates (as the Qwen3.5 hybrid's), so the preference never names a source that is gone.
        std::vector<std::uint32_t> frontiers;
        std::vector<std::size_t> order;
        std::uint32_t preferred = 0;
        const auto rank_sources = [&] {
            const pc::AdmissionChoice choice = index.choose(match, n);
            frontiers.clear();
            for (const pc::MatchCandidate& c : match.candidates) { frontiers.push_back(c.frontier); }
            order = pc::source_order(match, choice.candidate, resumed);
            if (quoted) {
                order.clear();
                for (std::size_t i = 0; i < match.candidates.size(); ++i) {
                    if (match.candidates[i].snapshot == *quoted) { order.push_back(i); }
                }
            }
            preferred = order.empty() ? 0U : match.candidates[order.front()].frontier;
        };
        rank_sources();
        // `require_fit` false: the candidate is returned with its need even when it does not fit now.
        // `only_preferred`: the first candidate alone.
        // Each candidate is read only while its snapshot is in the index: another request's failed SSD read lands
        // inside an earlier candidate's promote (or the drain below) and drops it (source_policy.h).
        bool undeliverable = false; // the SSD tier cannot deliver the candidate a quote asked for: the walk ends
        const auto walk_sources = [&](bool require_fit, bool only_preferred) -> std::optional<PrefixSelection> {
        const std::span<const std::size_t> walk =
            std::span<const std::size_t>(order).first(only_preferred && !order.empty() ? 1U : order.size());
        bool waiting = false; // a quote started a read: the walk ends
        return pc::first_live_source(index, match, walk, [&](const pc::MatchCandidate& c) -> std::optional<PrefixSelection> {
            if (require_fit && !resumed &&
                !pc::may_stand_in(c.frontier, preferred, false, static_cast<std::uint32_t>(chunk_))) {
                return std::nullopt;
            }
            PrefixSelection s;
            s.snapshot = c.snapshot;
            s.frontier = c.frontier;
            if (resumed) {
                s.follow = resume->follow;
            } else if (index.snapshot(c.snapshot).kind == pc::SnapshotKind::Endpoint) {
                const bool echo = prompt.returns_reasoning && pc::resumed_past_latest_reply(c.frontier, prompt.reply_frontiers);
                s.follow        = echo ? PrefixFollow::Echo : PrefixFollow::Endpoint;
            } else if (prefix_->meta(c.snapshot).opener) {
                s.follow = PrefixFollow::Opener;
            }
            s.path.assign(match.path.begin(), match.path.begin() + c.path_blocks);
            const std::uint32_t k = c.frontier / kBlock;
            s.shared              = k;
            if (c.frontier % kBlock != 0) {
                s.cow = PrefixCow::Tail;
            } else if (mtp_ && k > 0 && prefix_->mtp_next(s.path[k - 1]) != prompt.token_ids[c.frontier]) {
                // MR6: the anchor's last MTP cell encodes another continuation; the lane rewrites it
                // in a private copy of the anchor page.
                s.cow    = PrefixCow::Anchor;
                s.shared = k - 1;
            }
            s.image_restore = !(resident && *resident == c.snapshot);
            s.existing      = frontiers;
            // Without require_fit, a source only the whole pool holds (the other residents' pages too).
            if (!fits(s) && (require_fit || static_cast<std::uint64_t>(s.need) >
                                                static_cast<std::uint64_t>(pool_->capacity_pages()) + kv_grow_pages())) {
                return std::nullopt;
            }
            if (c.ssd_bytes != 0) {
                // Part of it is only on the SSD tier (hybrid-prefix-cache-spec §5.7): the quote starts the read and
                // the request waits for it. The cost model already weighed the read.
                const pc::SsdTier::Promotion promotion = prefix_->promote(c.snapshot);
                if (promotion == pc::SsdTier::Promotion::Pending) {
                    prefix_ssd_wait_ = true;
                    waiting          = true;
                    return std::nullopt;
                }
                if (promotion == pc::SsdTier::Promotion::Unavailable) {
                    undeliverable = true;
                    return std::nullopt;
                }
            }
            return planned(std::move(s));
        }, [&] { return waiting || undeliverable; });
        };
        const auto select = [&](bool require_fit = true, bool only_preferred = false) -> std::optional<PrefixSelection> {
            std::optional<PrefixSelection> s = walk_sources(require_fit, only_preferred);
            if (!std::exchange(undeliverable, false)) { return s; }
            // The best source above the SSD serves instead, chosen again: no other candidate may stand in for the
            // undeliverable one from further than a prefill chunk (hybrid-prefix-cache-spec §5.7).
            std::erase_if(match.candidates, [&](const pc::MatchCandidate& c) { return c.ssd_bytes != 0 || !index.valid(c.snapshot); });
            rank_sources();
            return walk_sources(require_fit, only_preferred);
        };
        // A resumed request's binding reports a shortage for its deepest state instead of taking a shallower
        // one that fits beside the other residents now: the Engine reclaims for it or it waits.
        if (std::optional<PrefixSelection> s = select(!resumed)) { return s; }
        if (prefix_ssd_wait_) { return std::nullopt; }
        if (!match.candidates.empty() && prefix_->transfers_pending()) {
            // Blocks pinned only by in-flight Host writes become evictable once those land: a cached
            // source is not given up for the root while a finished lane's writes land.
            prefix_->drain();
            if (pc::erase_dropped_candidates(index, match)) { rank_sources(); }
            if (std::optional<PrefixSelection> s = select(!resumed)) { return s; }
            if (prefix_ssd_wait_) { return std::nullopt; }
        }
        // A fresh request whose preferred source does not fit beside the residents now offers it anyway when
        // the whole pool holds it: its binding reports the shortage and waits for their release, rather than
        // a shallow or root start that would recompute restorable history.
        if (!resumed) {
            if (std::optional<PrefixSelection> s = select(false, true)) { return s; }
            if (prefix_ssd_wait_) { return std::nullopt; }
        }
    }
    if (fits(root)) { return planned(std::move(root)); }
    if (prefix_->transfers_pending()) {
        // Blocks pinned only by in-flight copies become evictable once those land.
        prefix_->drain();
        if (fits(root)) { return planned(std::move(root)); }
    }
    return std::nullopt;
}

// A waiting request's Host-only blocks are copied into spare Device cache while it waits
// (hybrid-prefix-cache-spec §6.6): its matched path is pinned while room is made from free pages and
// Host-backed cached blocks, least recently used first, so a prefetch never waits for a transfer,
// never grows the pool into the expert frames, and never drops a block's last copy. With `spare_only` (a
// request that is not the next to bind) room never comes from a block a queue hold names.
std::optional<std::uint32_t> ProgramImpl::hybrid_prefetch(const RequestBasePlan& base, bool spare_only) {
    if (!prefix_ || !prefix_->host_tier() || base.impl_ == nullptr || !base.impl_->reuse || !base.impl_->prompt) {
        return 0U;
    }
    if (transaction_lane_ || prefix_->restore_open()) { return std::nullopt; }
    prefix_->poll();
    if (prefetch_landing()) { return std::nullopt; }
    prefetch_ticket_.reset();
    const auto& prompt = keyed_prompt(*base.impl_, nullptr);
    const auto n       = static_cast<std::uint32_t>(prompt.token_ids.size());
    if (n <= 1 || prompt.block_hashes.size() != n / kBlock) { return 0U; }
    // The source the admission would choose now, as in prefix_select.
    pc::PrefixCacheIndex& index = prefix_->index();
    pc::MatchResult match       = index.match(prompt.token_ids, prompt.block_hashes, prompt.block_extras, n);
    const std::vector<pc::TapExclusion> spans = prefix_exclusions(prompt);
    const bool grid                           = !options_.free_cache_resume;
    std::erase_if(match.candidates, [&](const pc::MatchCandidate& c) { // prefix_select's rules: no other source would be taken (IC-D332)
        return c.filling_blocks != 0 || prefix::inside_exclusion(c.frontier, spans) ||
               !ablation_source_allowed(base.impl_->ablation, c.frontier) ||
               (grid && (c.frontier % resume_grid() != 0 || index.snapshot(c.snapshot).kind == pc::SnapshotKind::Endpoint));
    });
    const pc::AdmissionChoice choice = index.choose(match, n);
    if (!choice.candidate) { return 0U; }
    const pc::MatchCandidate& chosen = match.candidates[*choice.candidate];
    if (chosen.ssd_bytes != 0) {
        // The request's source is read from the SSD tier into the Host tier while it waits
        // (hybrid-prefix-cache-spec §5.7); its Device prefetch follows once that lands.
        const pc::SsdTier::Promotion promotion = prefix_->promote(chosen.snapshot);
        if (promotion == pc::SsdTier::Promotion::Pending) { return std::nullopt; }
        if (promotion == pc::SsdTier::Promotion::Unavailable) { return 0U; }
    }
    if (chosen.host_only_blocks == 0) { return 0U; }
    const std::span<const pc::NodeRef> path(match.path.data(), chosen.path_blocks);
    // Declared before the try: on a failure the catch aborts the restore before the pins go.
    const pc::PathPin pinned(index, path);
    std::uint32_t started = 0;
    try {
        std::uint32_t wanted = std::min(chosen.host_only_blocks, kPrefetchBatchBlocks);
        while (pool_->available_pages() < wanted && (spare_only ? index.evict_unheld_backed_device_blocks(1)
                                                                : index.evict_backed_device_blocks(1)) != 0) {}
        wanted = std::min(wanted, pool_->available_pages());
        std::vector<pc::NodeRef> host_only;
        host_only.reserve(wanted);
        for (const pc::NodeRef node : path) {
            if (host_only.size() == wanted) { break; }
            const pc::NodeView view = index.node(node);
            if (view.device == pc::CopyState::Absent && view.host == pc::CopyState::Resident) { host_only.push_back(node); }
        }
        std::optional<DeviceKVPageReservation> reservation;
        if (!host_only.empty()) { reservation = pool_->reserve(static_cast<std::uint32_t>(host_only.size())); }
        if (reservation) {
            std::vector<DeviceKVPageLease> pages;
            pages.reserve(host_only.size());
            pool_->materialize(*reservation, static_cast<std::uint32_t>(host_only.size()), pages);
            prefix_->open_restore(device_.stream);
            for (std::size_t i = 0; i < host_only.size(); ++i) {
                prefix_->restore_block(host_only[i], std::move(pages[i]));
                ++started;
            }
            prefetch_ticket_ = prefix_->submit_restore();
            prefix_->counters().prefetched_blocks += started;
        }
    } catch (...) {
        prefix_->fail_restore(); // some of its copies may be under way
        throw;
    }
    return started;
}

std::uint32_t ProgramImpl::hybrid_prefetch_room() const noexcept {
    if (!prefix_ || !prefix_->host_tier()) { return 0U; }
    return pool_->available_pages() + prefix_->index().device_backed_evictable_blocks();
}

// The snapshot each queued request would resume from now, as prefix_select would choose it, is
// held in admission order (hybrid-prefix-cache-spec §9.6): a request paused after its first token
// over its ledger, as bind_replay chooses (the deepest state up to its paused frontier), so its
// pause's capture stays cached until it resumes. A block landing for another admission does not
// change what the request needs, so filling candidates stay eligible.
void ProgramImpl::hybrid_hold_queue(std::span<const RequestBasePlan* const> queue,
                                    std::span<const ResumeState* const> resumes) {
    if (!prefix_) { return; }
    if (resumes.size() != queue.size()) { throw std::logic_error("queue holds need one resume entry per request"); }
    pc::PrefixCacheIndex& index = prefix_->index();
    pc::QueueHolds holds;
    for (std::size_t entry = 0; entry < queue.size() && !holds.full(); ++entry) {
        const RequestBasePlan* base = queue[entry];
        if (base == nullptr || base->impl_ == nullptr || !base->impl_->reuse || !base->impl_->prompt) { continue; }
        ResumeStateImpl* resume = resumes[entry] ? resumes[entry]->impl_.get() : nullptr;
        const auto& prompt = keyed_prompt(*base->impl_, resume);
        if (prompt.token_ids.size() <= 1 || prompt.block_hashes.size() != prompt.token_ids.size() / kBlock) { continue; }
        const std::vector<pc::TapExclusion> spans = prefix_exclusions(prompt);
        if (resume && resume->generated) {
            const qwen3_5::PreparedPromptData& ledger = ledger_of(prompt, *resume);
            const auto n          = static_cast<std::uint32_t>(ledger.token_ids.size());
            pc::MatchResult match = index.match(ledger.token_ids, ledger.block_hashes, ledger.block_extras, n);
            std::erase_if(match.candidates, [&](const pc::MatchCandidate& c) {
                return c.frontier > resume->target || prefix::inside_exclusion(c.frontier, spans);
            });
            // bind_replay's choice (source_policy.h): the deepest.
            const std::vector<std::size_t> order = pc::source_order(match, std::nullopt, true);
            if (!order.empty()) { holds.add(match.candidates[order.front()].snapshot); }
            continue;
        }
        const auto n          = static_cast<std::uint32_t>(prompt.token_ids.size());
        pc::MatchResult match = index.match(prompt.token_ids, prompt.block_hashes, prompt.block_extras, n);
        const AblationGate& gate = resume != nullptr && resume->ablation.state != AblationGate::State::Off ? resume->ablation
                                                                                                            : base->impl_->ablation;
        std::erase_if(match.candidates, [&](const pc::MatchCandidate& c) { // prefix_select's rules (IC-D332)
            return prefix::inside_exclusion(c.frontier, spans) || !ablation_source_allowed(gate, c.frontier) ||
                   (!options_.free_cache_resume &&
                    (c.frontier % resume_grid() != 0 || index.snapshot(c.snapshot).kind == pc::SnapshotKind::Endpoint));
        });
        const pc::AdmissionChoice choice = index.choose(match, n);
        if (choice.candidate) { holds.add(match.candidates[*choice.candidate].snapshot); }
    }
    tool_holds_.apply(*this, options_.free_cache_resume, holds);
    index.set_queue_holds(holds.refs());
}

void ProgramImpl::forget_capture(std::uint64_t id) noexcept {
    for (Lane& lane : lanes_) {
        if (lane.prefix.capture == id && lane.prefix.capture_lent) {
            lane.prefix.capture_lent = false;
            return;
        }
    }
    prefix_->forget_capture(id);
}

std::uint64_t ProgramImpl::hybrid_cache_epoch() const noexcept {
    return prefix_ ? prefix_->index().hold_revision() : 0U; // snapshots and what they cost to restore (RX-1270)
}

// A fresh request whose prompt shares a prefix with a lane still prefilling waits for that lane's
// snapshot at the divergence instead of prefilling the shared part again (the coalescing of the
// Qwen3.5 hybrid cache, hybrid-prefix-cache-spec): a /v1/decide fan-out's questions over one state,
// or concurrent requests over one image, prefill the shared part once.
bool ProgramImpl::prefix_await_sibling(const qwen3_5::PreparedPromptData& prompt, std::uint32_t reuse) {
    // Coalescing waits on another request and inserts its tap into this one's prefill. Without free cache
    // resume (the reproducible route) the tap lies on the prefill-chunk grid (resume_grid), where the
    // sibling's calls end already, and the waiting request resumes from a prefill tap there: both prompts
    // keep their cold bits (candidates §9.2 VR-01).
    const bool grid = !options_.free_cache_resume;
    if (options_.prefix_coalesce_wait_seconds <= 0.0) { return false; }
    const auto n = static_cast<std::uint32_t>(prompt.token_ids.size());
    if (n < 2) { return false; }
    const pc::CacheCostModel& cost = options_.prefix_cost;
    struct Wait {
        std::uint32_t lane   = 0;
        std::uint32_t target = 0;
        bool plan_tap        = false;
    };
    std::optional<Wait> best;
    const auto consider = [&](const Wait& wait) {
        if (!best || wait.target > best->target) { best = wait; }
    };
    for (std::uint32_t i = 0; i < options_.max_concurrency; ++i) {
        const Lane& lane = lanes_[i];
        // A replaying lane plans no taps (its blocks are already cached up to its frontier).
        if (lane.phase == Phase::Free || !lane.prefix.reuse || !lane.prompt || lane.replay) { continue; }
        const auto& sibling = qwen3_5::PreparedPromptAccess::view(*lane.prompt);
        // The waiting request keeps at least one prompt token to prefill.
        const std::size_t limit = std::min<std::size_t>(n - 1U, lane.prompt_tokens);
        const auto equal        = static_cast<std::uint32_t>(
            std::mismatch(prompt.token_ids.begin(), prompt.token_ids.begin() + static_cast<std::ptrdiff_t>(limit),
                          lane.history.begin())
                .first -
            prompt.token_ids.begin());
        // A sibling encoding the same image saves this request the encode as well as the prefill.
        const std::uint32_t shared = qwen3_5::detail::media_agreed_prefix(prompt, sibling, equal);
        if (shared <= reuse) { continue; }
        // A capture of the lane's inside the shared prefix that has not landed publishes within a
        // copy time.
        // On the grid only a prefilling lane's capture (a tap) can serve: an endpoint's state is decode's.
        // Only this request's own capture, at its deepest frontier, and only while the cache still copies it: the
        // id of an earlier request's capture on the slot, or one whose result was forgotten, is not in flight.
        if (lane.prefix.captured && prefix_->capture_pending(lane.prefix.capture) &&
            lane.prefix.deepest > reuse && lane.prefix.deepest <= shared &&
            (!grid || (lane.phase == Phase::Prefill && lane.prefix.deepest % resume_grid() == 0))) {
            consider(Wait{.lane = i, .target = lane.prefix.deepest, .plan_tap = false});
        }
        if (lane.phase != Phase::Prefill) { continue; }
        // Taps after the lane's frontier can still be realized, except inside a running layer walk's
        // span: its calls are enqueued, and its span end is realized when the span completes.
        const bool walking            = walk_.active && walk_.lane == i;
        const std::uint32_t walk_end  = walking ? lane.calls[walk_.end_call - 1] : 0U;
        const auto realizable = [&](std::uint32_t position) {
            return position > lane.state_tokens && (!walking || position >= walk_end);
        };
        // Inside the span, the snapshots its walk has staged (walk_plan_taps took their taps off the lane's list) are published
        // when it ends: sub-agents that start together meet their shared header there (IC-D343). Nothing is cut for them,
        // and this request's own prompt could not run beside the span anyway.
        if (walking && 2.0 * cost.prefill_seconds(lane.state_tokens, walk_end - lane.state_tokens) <= options_.prefix_coalesce_wait_seconds) {
            for (const LayerWalk::Tap& tap : walk_.taps) {
                if (tap.staged != 0 && tap.frontier > reuse && tap.frontier <= shared && (!grid || tap.frontier % resume_grid() == 0)) {
                    consider(Wait{.lane = i, .target = tap.frontier, .plan_tap = false});
                }
            }
        }
        // A new tap goes on the block boundary below the divergence (its block publishes with it), on
        // the reproducible route the chunk grid's; inside an image both prompts carry it moves to the
        // image's end, so the waiting request resumes past the whole image and encodes nothing for it.
        const std::uint32_t tap_grid = grid ? resume_grid() : kBlock;
        std::uint32_t aligned        = shared / tap_grid * tap_grid;
        for (const pc::TapExclusion& span : lane.prefix.exclusions) {
            if (span.begin < aligned && aligned < span.end && span.end <= shared &&
                (!grid || span.end % resume_grid() == 0)) {
                aligned = span.end;
            }
        }
        std::optional<Wait> wait;
        if (realizable(aligned) && aligned > reuse && aligned < lane.prompt_tokens) {
            wait = Wait{.lane = i, .target = aligned, .plan_tap = true};
        }
        // An exact tap the lane already plans near the divergence serves instead, unless prefilling
        // the tokens between it and the new tap costs more than the split. (With resident experts the tokens join a
        // call this request makes anyway, so their call is not counted.)
        const double own_call = cost.call_route_fraction <= 0.0 ? cost.chunk_seconds : 0.0;
        for (const pc::PlannedTap& tap : lane.prefix.taps) {
            if (tap.position > shared) { break; }
            if (tap.placement != pc::TapPlacement::Exact || !realizable(tap.position) || tap.position <= reuse) { continue; }
            if (tap.position >= aligned ||
                cost.prefill_seconds(tap.position, aligned - tap.position) - own_call <= cost.chunk_seconds) {
                wait = Wait{.lane = i, .target = tap.position, .plan_tap = false};
            }
        }
        if (!wait || prefix::inside_exclusion(wait->target, lane.prefix.exclusions) ||
            wait->target < lane.prefix.deepest + kBlock) {
            continue;
        }
        // Waiting saves this request's prefill of the shared tokens; a new tap costs the sibling what
        // its cut adds: a call unless the tap is a call end already, and a span restart when the cut
        // leaves a call too narrow to walk (a tap between walk-eligible calls is captured inside the
        // span; nothing at a running walk's span end). The sibling's remaining prefill to the snapshot
        // is the wait, doubled because other lanes' decode rounds interleave with it.
        const double saved     = cost.prefill_seconds(reuse, wait->target - reuse);
        const double predicted = 2.0 * cost.prefill_seconds(lane.state_tokens, wait->target - lane.state_tokens);
        double split           = 0.0;
        if (wait->plan_tap && !(walking && wait->target == walk_end)) {
            // The pending call ends with the tap inserted; the calls meeting at it are [left, target)
            // and [target, right).
            std::vector<std::uint32_t> ends(lane.calls.begin() + static_cast<std::ptrdiff_t>(lane.next_call), lane.calls.end());
            const auto at = std::lower_bound(ends.begin(), ends.end(), wait->target);
            const bool cut = at == ends.end() || *at != wait->target;
            const auto tap = cut ? ends.insert(at, wait->target) : at;
            const std::uint32_t left  = tap == ends.begin() ? lane.state_tokens : *std::prev(tap);
            const std::uint32_t right = *std::next(tap); // the tap is before the prompt's end
            const auto streamed       = static_cast<std::uint32_t>(kStreamMinColumns);
            if (cut) { split += cost.chunk_seconds; }
            if (cut && right - left >= streamed && (wait->target - left < streamed || right - wait->target < streamed)) {
                split += options_.prefix_span_seconds;
            }
        }
        if (saved > split && predicted <= options_.prefix_coalesce_wait_seconds) {
            consider(*wait);
        }
    }
    if (!best) { return false; }
    // The snapshot the waiting request resumes from is where two conversations diverge: it is
    // published as a boundary, so neither lineage supersedes it.
    Lane& lane = lanes_[best->lane];
    // An in-flight capture (a decoding sibling's, or one at or before a prefilling sibling's state,
    // whose call ended there and is enqueued): nothing to plan. Splitting the remaining calls at such
    // a target would plan a call that ends where the lane already is.
    if (lane.phase != Phase::Prefill || best->target <= lane.state_tokens) { return true; }
    if (walk_.active && walk_.lane == best->lane) {
        const auto staged = std::find_if(walk_.taps.begin(), walk_.taps.end(), [&](const LayerWalk::Tap& tap) {
            return tap.staged != 0 && tap.frontier == best->target;
        });
        if (staged != walk_.taps.end()) {
            staged->kind = pc::SnapshotKind::Boundary;
            return true;
        }
    }
    auto& taps = lane.prefix.taps;
    const auto at = std::lower_bound(taps.begin(), taps.end(), best->target,
                                     [](const pc::PlannedTap& tap, std::uint32_t position) { return tap.position < position; });
    if (at != taps.end() && at->position == best->target) {
        at->boundary = true;
        if (at->placement == pc::TapPlacement::Exact) { return true; }
        at->placement = pc::TapPlacement::Exact;
    } else if (best->plan_tap) {
        taps.insert(at, pc::PlannedTap{.position = best->target, .placement = pc::TapPlacement::Exact, .boundary = true});
    }
    // An exact tap ends a call: split the call that spans it (it is not enqueued yet).
    auto& calls = lane.calls;
    const auto end = std::lower_bound(calls.begin() + static_cast<std::ptrdiff_t>(lane.next_call), calls.end(), best->target);
    if (end != calls.end() && *end != best->target) { calls.insert(end, best->target); }
    return true;
}

// Pins what a selection reads (its matched path up to the anchor and the snapshot) before room is
// made for it, so making room cannot evict them.
void ProgramImpl::prefix_pin(const PrefixSelection& s) {
    if (!s.snapshot) { return; }
    const std::span<const pc::NodeRef> path(s.path.data(), s.frontier / kBlock);
    pc::PathPin pinned(prefix_->index(), path);
    (void)pc::SnapshotPin(prefix_->index(), *s.snapshot).release();
    pinned.release(); // the selection's: prefix_unpin releases both
}

void ProgramImpl::prefix_unpin(const PrefixSelection& s) noexcept {
    if (!s.snapshot) { return; }
    try {
        const std::span<const pc::NodeRef> path(s.path.data(), s.frontier / kBlock);
        if (!path.empty()) { prefix_->index().release_path(path); }
        prefix_->index().unpin_snapshot(*s.snapshot);
    } catch (...) {}
}

// Activates a pinned selection in a lane whose pages are reserved: maps shared pages, stages
// restores and copy-on-write sources, and sets the lane's frontier and MTP state (plan §7.2).
void ProgramImpl::prefix_activate(Lane& lane, std::uint32_t index, const PrefixSelection& s,
                                  DeviceKVPageReservation& reservation, std::uint32_t pages, bool resumed) {
    pc::PrefixCacheIndex& cache = prefix_->index();
    const cudaStream_t stream   = device_.stream;
    // A copy-out of this lane's previous state must land before anything overwrites the slot.
    for (const cudaEvent_t event : prefix_->capture_events(lane.prefix.capture)) {
        CUDA_CHECK(cudaStreamWaitEvent(stream, event, 0));
    }
    const std::uint32_t k = s.frontier / kBlock;
    // The lane keeps the pins of the blocks it maps (prefix_pin took one on each up to the anchor).
    lane.prefix.path.assign(s.path.begin(), s.path.begin() + s.shared);
    lane.pages.clear();
    lane.pages.reserve(pages - s.shared);
    pool_->materialize(reservation, pages - s.shared, lane.pages);
    lane.prefix.page_base = s.shared;
    const bool restores   = s.snapshot && (s.image_restore || s.cow != PrefixCow::None ||
                                         std::any_of(lane.prefix.path.begin(), lane.prefix.path.end(), [&](pc::NodeRef n) {
                                             return cache.node(n).device != pc::CopyState::Resident;
                                         }));
    if (s.snapshot) try {
        if (restores) { prefix_->open_restore(stream); }
        for (const pc::NodeRef node : lane.prefix.path) {
            if (cache.node(node).device != pc::CopyState::Resident) {
                prefix_->restore_block(node, pool_->materialize_one(reservation));
            }
        }
        const DeviceKVPageHandle first_private = lane.pages.empty() ? DeviceKVPageHandle{} : lane.pages.front().handle();
        if (s.cow == PrefixCow::Tail) {
            const pc::SnapshotView view = cache.snapshot(*s.snapshot);
            if (view.tail_device_copy == pc::CopyState::Resident) {
                pool_->copy_page(prefix_->page(view.tail_device), first_private, stream);
            } else {
                prefix_->restore_tail_page(*s.snapshot, first_private);
            }
        } else if (s.cow == PrefixCow::Anchor) {
            const pc::NodeRef anchor = s.path[k - 1];
            const pc::NodeView view  = cache.node(anchor);
            if (view.device == pc::CopyState::Resident) {
                pool_->copy_page(prefix_->page(view.device_id), first_private, stream);
            } else {
                prefix_->restore_node_page(anchor, first_private);
            }
        }
        if (s.image_restore) { prefix_->restore_image(*s.snapshot, index); }
        if (restores && testing::take_restore_fault()) {
            // The failure an activation can meet and the Engine recovers from: out of device memory at a restore
            // copy (FS-01). Any other exception here fails the whole Engine, which empties the cache anyway.
            throw DeviceMemoryExhausted("Qwen4 prefix cache: injected restore fault (testing::set_restore_fault)");
        }
        if (restores) { lane.prefix.restore = prefix_->submit_restore(); }
        if (s.cow == PrefixCow::Anchor) {
            // The anchor's copy is stream-ordered (or pinned by the restore batch): drop its pin.
            const std::span<const pc::NodeRef> to_anchor(s.path.data(), k);
            cache.release_path(to_anchor);
            if (k > 1) { cache.acquire_path(to_anchor.first(k - 1)); }
        }
        cache.note_hit(*s.snapshot, !resumed, lane.prefix.publish_endpoint && !lane.prefix.background);
        cache.unpin_snapshot(*s.snapshot); // the restore batch holds its own pin while it lands
        lane.prefix.resume  = s.snapshot;
        lane.prefix.deepest = s.frontier;
        // The capturing request resumed from an endpoint. A paused request's own resume point is published as an
        // endpoint too: its binding keeps what the request recorded before the pause (restore_request).
        lane.prefix.lineage_echo = cache.snapshot(*s.snapshot).kind == pc::SnapshotKind::Endpoint;
        ++prefix_->counters().admissions;
        prefix_->counters().reused_tokens += s.frontier;
    } catch (...) {
        // A batch left open would keep its blocks Filling and pinned and refuse every later restore ("a restore is
        // already open") until a restart: its destinations and pins go back now, behind whatever was enqueued.
        prefix_->fail_restore();
        throw;
    }
    // The slot no longer holds the endpoint image once anything is admitted into it.
    if (!lane.prefix.capture_lent || lane.prefix.resident_capture != lane.prefix.capture) {
        prefix_->forget_capture(lane.prefix.resident_capture);
    }
    lane.prefix.resident_capture = 0;
    // The earlier request's capture on this slot: its copy-out is ordered above, and once it has landed its id
    // names nothing this request waits for. Left set, a forgotten id read as a capture still in flight, and a
    // request sharing this lane's prefix waited for it until the lane's first capture or release
    // (prefix_await_sibling). One still copying keeps its id: the lane's first call waits on it per layer.
    if (lane.prefix.capture != 0 && !prefix_->capture_pending(lane.prefix.capture)) {
        prefix_forget_latest(lane);
        lane.prefix.capture = 0;
    }
    lane.prefix.captured         = false;
    lane.prefix.saves            = prefix_saves_;
    if (!s.snapshot) { reset_slot(index); }
    // The block table: shared cache pages, then the private leases.
    std::vector<DeviceKVPageHandle> handles;
    handles.reserve(pages);
    for (const pc::NodeRef node : lane.prefix.path) { handles.push_back(prefix_->page(cache.node(node).device_id)); }
    for (const DeviceKVPageLease& lease : lane.pages) { handles.push_back(lease.handle()); }
    tables_->publish(lane.row.handle(), 0, std::span<const DeviceKVPageHandle>(handles), stream);
    lane.state_tokens = s.frontier;
    if (s.snapshot) {
        // MR6: whether the drafter's cell F - 1 holds this prompt's continuation.
        const prefix::StateImageHeader& meta = prefix_->meta(*s.snapshot);
        // The opener of an echo lineage serves only when the endpoint after it did not: the client
        // did not echo the generated turn exactly (design §19.3.1, "Generation opener").
        if (meta.opener && meta.lineage_echo) { ++prefix_->counters().endpoint_mismatch_fallbacks; }
        const bool continues = static_cast<std::size_t>(s.frontier) < lane.history.size() &&
                               meta.mtp_next == lane.history[s.frontier];
        if (s.cow == PrefixCow::Tail) {
            lane.mtp_cells = meta.mtp_written && continues ? s.frontier : s.frontier - 1U;
        } else if (s.cow == PrefixCow::Anchor) {
            lane.mtp_cells = s.frontier - 1U;
        } else {
            lane.mtp_cells = s.frontier;
        }
        if (mtp_ && lane.mtp_cells != s.frontier) { ++prefix_->counters().mtp_continuation_mismatches; }
        lane.mtp_live = mtp_;
        lane.dflash_frontier = std::min(meta.draft_frontier, s.frontier);
        // A snapshot's ring is complete up to its draft frontier (below).
        lane.dflash_run = std::min(3U, lane.dflash_frontier);
    }
    // Taps for this prompt beyond the resume frontier, realized at the plan's call boundaries.
    lane.prefix.taps  = s.plan.taps;
    const auto opener = std::find_if(s.plan.taps.begin(), s.plan.taps.end(), [](const pc::PlannedTap& tap) { return tap.opener; });
    lane.prefix.opener = opener != s.plan.taps.end() ? opener->position : 0U;
    // A conversation that continued an endpoint, or whose behaviour is not known yet, may resume its next
    // turn at this one's endpoint (one that continued only an opener resumes at this turn's opener).
    lane.prefix.close_endpoint = options_.free_cache_resume && s.follow != PrefixFollow::Opener;
    lane.prefix.follow         = s.follow;
}

// The prompt's prefill calls from `frontier` (design §19.3.1, "Prefill integration"): with `taps`, the
// prefix taps beyond the frontier (no tap inside a Vision item), exact ones admitted by their cost.
prefix::CallPlan ProgramImpl::plan_prefill(const qwen3_5::PreparedPromptData& prompt, std::uint32_t frontier,
                                           std::span<const std::uint32_t> existing, bool taps,
                                           std::uint32_t branch, PrefixFollow follow, bool endpoint) const {
    const auto n = static_cast<std::uint32_t>(prompt.token_ids.size());
    std::vector<pc::PlannedTap> planned;
    if (taps && prefix_) {
        const std::vector<pc::TapExclusion> spans = prefix_exclusions(prompt);
        // Unless the conversation echoes its generated turns, the next turn resumes at this prompt's
        // generation opener: its snapshot moves forward however close the resume frontier is (ZK-03).
        // With resident experts a short first turn without reasoning costs less to
        // replay than to split for an opener when the reply itself can be retained.
        const bool short_start = options_.resident_experts && endpoint && follow == PrefixFollow::Unknown &&
                                 !prompt.starts_in_reasoning && n - frontier <= pc::kMinimumTapSeparation;
        const bool opener_forward = options_.free_cache_resume && !from_endpoint(follow) && !short_start;
        // A client that sends replies back token for token resumes its next turn at this one's endpoint, past the
        // opener and the automatic marker. With resident experts no snapshot is taken there: it costs a call and an
        // image every turn, and without it a next turn that does not echo after all only computes this turn's tokens
        // again. With offloaded experts those tokens cost far more than the snapshot, which stays (design §19.3.1,
        // "Checkpoints").
        const bool next_at_endpoint = options_.free_cache_resume && options_.resident_experts && endpoint &&
                                      follow == PrefixFollow::Echo;
        const std::vector<pc::TapHint> hints =
            next_at_endpoint ? pc::without_latest_turn(prompt.tap_hints.hints) : prompt.tap_hints.hints;
        planned = pc::plan_taps(n, frontier, hints, existing, spans, prefix_->taps(), opener_forward);
        // A branch tap, and a test's forced tap (testing::set_forced_tap), as exact boundaries.
        const auto exact_boundary = [&](std::uint32_t position) {
            if (position <= frontier || position >= n || prefix::inside_exclusion(position, spans)) { return; }
            const auto at = std::lower_bound(planned.begin(), planned.end(), position,
                                             [](const pc::PlannedTap& tap, std::uint32_t p) { return tap.position < p; });
            if (at != planned.end() && at->position == position) {
                at->placement = pc::TapPlacement::Exact;
                at->boundary  = true;
            } else {
                planned.insert(at, pc::PlannedTap{.position = position, .placement = pc::TapPlacement::Exact,
                                                  .boundary = true});
            }
        };
        exact_boundary(branch);
        if (const auto forced = testing::forced_tap()) { exact_boundary(*forced); }
        if (!options_.free_cache_resume) {
            // Each tap moves to the chunk-grid position at or before it (resume_grid), where the cold prefill's
            // calls end too, so it adds no cut.
            const std::uint32_t grid = resume_grid();
            for (pc::PlannedTap& tap : planned) { tap.position = tap.position / grid * grid; }
            std::erase_if(planned, [&](const pc::PlannedTap& tap) {
                return tap.position <= frontier || prefix::inside_exclusion(tap.position, spans);
            });
            planned.erase(std::unique(planned.begin(), planned.end(),
                                      [](const pc::PlannedTap& a, const pc::PlannedTap& b) {
                                          return a.position == b.position;
                                      }),
                          planned.end());
        }
    }
    return prefix::plan_calls(frontier, n, static_cast<std::uint32_t>(chunk_), planned, call_cost());
}

HybridPrefixCacheStats ProgramImpl::prefix_stats() const noexcept {
    HybridPrefixCacheStats out;
    if (!prefix_) { return out; }
    const pc::PrefixIndexStats index         = prefix_->index().stats();
    const prefix::PrefixCacheCounters& count = prefix_->counters();
    out.nodes                   = index.nodes;
    out.snapshots               = index.snapshots;
    out.device_resident_blocks  = index.device_resident_blocks;
    out.device_evictable_blocks = index.device_evictable_blocks;
    out.host_slabs              = index.host_slab_limit; // in service now: a RAM release or growth moves it
    out.host_free_slabs         = index.host_free_slabs;
    out.host_slab_bytes         = prefix_->host_layout().slab_bytes;
    out.snapshot_hits           = index.snapshot_hits;
    out.reused_tokens           = count.reused_tokens;
    out.blocks_inserted         = count.blocks_inserted;
    out.blocks_reattached       = count.blocks_reattached;
    out.blocks_duplicate        = count.blocks_duplicate;
    out.taps_created            = count.taps_created;
    out.taps_skipped            = count.taps_skipped;
    out.taps_retried            = count.taps_retried;
    out.endpoints_created       = count.endpoints_created;
    out.host_image_writes       = count.host_image_writes;
    out.host_block_writes       = count.host_block_writes;
    out.host_image_restores     = count.host_image_restores;
    out.host_block_restores     = count.host_block_restores;
    out.prefetched_blocks       = count.prefetched_blocks;
    out.host_write_bytes        = count.host_write_bytes;
    out.host_restore_bytes      = count.host_restore_bytes;
    out.evicted_blocks          = index.device_block_evictions;
    out.host_snapshot_evictions = index.host_snapshot_evictions;
    out.host_dead_reclaims      = index.host_dead_reclaims;
    out.unbacked_node_losses    = index.unbacked_node_losses;
    out.tool_call_holds         = tool_holds_.placed();
    out.held_snapshots          = index.held_snapshots;
    out.held_device_evictions   = index.held_device_evictions;
    out.held_snapshot_losses    = index.held_snapshot_losses;
    out.held_host_refusals      = index.held_host_refusals;
    out.host_move_refusals      = index.host_move_refusals;
    out.ssd = pc::ssd_tier_stats(prefix_->ssd(), index, prefix_->host_layout().slab_bytes,
                                 prefix_->index().config().ssd_slabs);
    return out;
}

std::vector<pc::TapExclusion> ProgramImpl::prefix_exclusions(const qwen3_5::PreparedPromptData& prompt) {
    std::vector<pc::TapExclusion> out;
    if (prompt.vision_items.empty()) { return out; }
    for (const auto& range : qwen3_5::detail::vision_ranges(prompt)) {
        out.push_back(pc::media_exclusion(range.begin, range.end));
    }
    return out;
}

// ---- pause and replay (design §19.3.13) --------------------------------------------------------------

// The resumed request's ledger as a prompt: its tokens through the next input, their RoPE positions,
// and its lookup keys (the prompt's, chained over the output blocks as prefix_publish chains them);
// no tap hints (a replay publishes blocks, not taps).
qwen3_5::PreparedPromptData ProgramImpl::ledger_prompt(const qwen3_5::PreparedPromptData& prompt,
                                                   const ResumeStateImpl& r) const {
    qwen3_5::PreparedPromptData out = prompt;
    const std::size_t n = r.history.size(), p = prompt.token_ids.size();
    if (r.prompt_tokens != p || n <= p || !std::equal(prompt.token_ids.begin(), prompt.token_ids.end(), r.history.begin())) {
        throw std::logic_error("Qwen4: a paused ledger does not extend its prompt");
    }
    out.token_ids.assign(r.history.begin(), r.history.end());
    out.token_types.resize(n, 0);
    if (prompt.positions.size() != 3 * p) { throw std::logic_error("Qwen4: a prompt carries no RoPE positions"); }
    out.positions.resize(3 * n);
    for (std::size_t axis = 3; axis-- > 0;) {
        // Axis-major [3, n]: move the prompt's rows to their new stride, then continue each.
        std::copy_backward(prompt.positions.begin() + static_cast<std::ptrdiff_t>(axis * p),
                           prompt.positions.begin() + static_cast<std::ptrdiff_t>((axis + 1) * p),
                           out.positions.begin() + static_cast<std::ptrdiff_t>(axis * n + p));
        for (std::size_t token = p; token < n; ++token) {
            out.positions[axis * n + token] = static_cast<std::int32_t>(static_cast<std::int64_t>(token) + prompt.rope_delta);
        }
    }
    // Chained over the output blocks as prefix_publish chains them (source_policy.h).
    pc::extend_history_keys(out.token_ids, out.block_hashes, out.block_extras,
                            ablation_trailing_extra(prompt, r.ablation.cut()));
    out.tap_hints.hints.clear();
    return out;
}

// The ledger prompt of a paused request, built once: a pause's history is fixed until its resume, and every quote,
// queue hold and binding of it would otherwise copy the whole context again.
const qwen3_5::PreparedPromptData& ProgramImpl::ledger_of(const qwen3_5::PreparedPromptData& prompt,
                                                          ResumeStateImpl& r) const {
    if (!r.ledger) { r.ledger = std::make_shared<const qwen3_5::PreparedPromptData>(ledger_prompt(prompt, r)); }
    return *r.ledger;
}


// ---- publication -------------------------------------------------------------------------------------

// The frontier below which no write of the lane remains (plan §7.4).
std::uint32_t ProgramImpl::prefix_frontier(const Lane& lane, bool finishing) const noexcept {
    if (!lane.mtp_live) { return lane.state_tokens; }
    if (finishing || lane.phase == Phase::Prefill) { return lane.mtp_cells; }
    return std::min(lane.mtp_cells, lane.state_tokens - 1U);
}

void ProgramImpl::prefix_publish(Lane& lane, std::uint32_t frontier) {
    if (!prefix_ || !lane.prefix.reuse || clear_prefix_on_release_) { return; }
    // Without free cache resume only what whole prefill calls computed is published. Decode's KV differs, and so may that of
    // the prompt's shorter last call: another request that computes the same blocks in a call of another width would read
    // these pages for its own, and its reply would depend on this one. A request resumes at those boundaries alone.
    if (!options_.free_cache_resume) { frontier = std::min(frontier, lane.prompt_tokens) / resume_grid() * resume_grid(); }
    pc::PrefixCacheIndex& cache = prefix_->index();
    // Blocks past the prompt (generated output) chain their lookup hash from the previous block's
    // and carry the prompt's trailing Vision key, as Qwen3.5's publication does.
    const std::uint32_t blocks =
        std::min<std::uint32_t>(frontier, static_cast<std::uint32_t>(lane.history.size())) / kBlock;
    // Blocks another lane computed beside this one: the lane reads the cached pages from here on (behind its queued calls) and
    // gives its own back. Kept, each such block held two pages for as long as both were mapped, and the longer request met
    // the end of the pool below its context.
    std::vector<DeviceKVPageHandle> shared;
    std::uint32_t shared_first = 0;
    const auto share           = [&] {
        if (shared.empty()) { return; }
        tables_->publish(lane.row.handle(), shared_first, std::span<const DeviceKVPageHandle>(shared),
                         device_.stream);
        const std::span<DeviceKVPageLease> own(lane.pages.data() + (shared_first - lane.prefix.page_base), shared.size());
        prefix_->order_page_reuse(own);
        for (DeviceKVPageLease& page : own) { (void)page.release(); }
        shared.clear();
    };
    while (lane.prefix.path.size() < blocks) {
        const auto b = static_cast<std::uint32_t>(lane.prefix.path.size());
        const pc::NodeRef parent = b == 0 ? pc::NodeRef{} : lane.prefix.path.back();
        const std::span<const TokenId> tokens(lane.history.data() + static_cast<std::size_t>(b) * kBlock, kBlock);
        const std::uint64_t extra =
            b < lane.prefix.extras.size() ? lane.prefix.extras[b] : lane.prefix.trailing_extra;
        if (b >= lane.prefix.hashes.size()) {
            const std::uint64_t previous = b == 0 ? pc::kRootLookupHash : lane.prefix.hashes[b - 1];
            lane.prefix.hashes.push_back(pc::block_lookup_hash(previous, tokens, extra));
        }
        const std::int32_t next      = lane.history.size() > static_cast<std::size_t>(kBlock) * (b + 1U)
                                           ? lane.history[static_cast<std::size_t>(kBlock) * (b + 1U)]
                                           : -1;
        // MR5: adopt a Host-only twin only when its last MTP cell encodes this lane's next token.
        bool attach = true;
        if (const auto existing = cache.find_child(parent, lane.prefix.hashes[b], tokens, extra); existing && mtp_) {
            attach = prefix_->mtp_next(*existing) == next;
            if (!attach) { ++prefix_->counters().mtp_branch_mismatches; }
        }
        DeviceKVPageLease& lease = lane.pages.at(b - lane.prefix.page_base);
        const pc::InsertResult result =
            prefix_->insert_block(parent, lane.prefix.hashes[b], tokens, extra, lease, attach, next);
        lane.prefix.path.push_back(result.node);
        if (result.device_attached) { lane.prefix.owned.push_back(result.node); }
        // Not a page whose last MTP cell encodes another continuation (`attach`).
        const pc::NodeView node = cache.node(result.node);
        if (!result.device_attached && attach && lease.valid() && node.device == pc::CopyState::Resident) {
            if (shared.empty()) { shared_first = b; }
            shared.push_back(prefix_->page(node.device_id));
        } else {
            share();
        }
    }
    share();
}

// A tap or endpoint snapshot of the lane's state at its frontier F = state_tokens (Host-born). False when the Host
// tier had no room for it now (the cache counts taps_skipped): the caller may try again at a later frontier.
bool ProgramImpl::prefix_capture(Lane& lane, std::uint32_t index, pc::SnapshotKind kind, bool hand_over_tail,
                                 bool resume_point) {
    const std::uint32_t F = lane.state_tokens;
    const std::uint32_t k = F / kBlock;
    if (F == 0 || lane.prefix.path.size() < k) { return true; }
    // A cut request's state inside its prompt's first block would be keyed by its tokens alone (a stock request's).
    if (lane.ablation.cut() && F < kBlock) { return true; }
    prefix::PrefixCache::Capture c =
        prefix_capture_at(lane, F, kind, hand_over_tail, lane.mtp_live && lane.mtp_cells == F);
    // A paused request's frontier is its own resume point: its Host image is admitted over any retained
    // snapshot that is not pinned (a refused capture makes the resume replay, with prefill arithmetic).
    // The claim only admits it; its retention priority is the snapshot's own afterwards.
    if (resume_point) {
        c.claim           = pc::kResumePointClaim;
        c.publish_claim   = pc::kResumePointClaim; // a full snapshot table yields an entry as the Host tier its slabs
        // Its claim displaces what it must, and the paused turn is not over: it replaces nothing of its lineage yet.
        c.replaces_source.reset();
        c.replaces_opener = 0;
    }
    const std::uint64_t id = c.id;
    if (!prefix_->capture(index, std::move(c), device_.stream)) { return false; }
    prefix_captured(lane, id, F);
    // An endpoint's blocks follow it with the rest of the lane's at its finish (prefix_finish).
    if (kind != pc::SnapshotKind::Endpoint) { prefix_write_through(lane, F); }
    return true;
}

// Continuous write-through (hybrid-prefix-cache-spec §17, as Qwen3.5's since 2026-11-15): once a tap at F is taken
// the lane's blocks below F are reachable from a snapshot, so their Host writes start now, behind the tap's image
// on the transfer stream, and not in one batch when the lane releases. A pause or a finish then copies only the
// blocks past the last tap: the batch that held gigabytes of a long lane's pages on the Device until it landed, and
// that a waiting admission had to wait out, is gone. Blocks past the tap stay unwritten until a deeper snapshot
// reaches them. The blocks are final (no write of the lane remains below its published frontier) and each is held
// on the Device by its write until it lands, so no page returns to the pool under the copy; the copies are D2H,
// beside the prefill's H2D expert stream, and take no Device memory. A capture the index later refuses leaves
// blocks without a snapshot above them, which the Host tier reclaims first (dead KV).
void ProgramImpl::prefix_write_through(Lane& lane, std::uint32_t F) {
    if (lane.prefix.withdraw) { return; }
    const std::size_t covered  = std::min<std::size_t>(lane.prefix.path.size(), F / kBlock);
    const std::uint64_t before = prefix_->counters().host_block_writes;
    try {
        prefix_->write_blocks(std::span<const pc::NodeRef>(lane.prefix.path.data(), covered), device_.stream);
    } catch (...) {} // as at release: a failed write leaves the blocks for the release's batch
    testing::count_tap_block_writes(prefix_->counters().host_block_writes - before);
}

// A tap due at boundary B that the Host tier refused for room (hybrid-prefix-cache-spec §7.4): it is due again at
// the next call boundary, as a flexible tap there. Without the retry a long cold prompt that met a full Host tier
// at one ladder position kept no snapshot there or after it, and a pause or a diverging turn recomputed a ladder
// step more. The retry is a plain tap: the boundary another conversation shares was B, not the later frontier.
void ProgramImpl::prefix_retry_tap(Lane& lane, std::uint32_t B, bool forward) {
    lane.prefix.taps.insert(lane.prefix.taps.begin(),
                            pc::PlannedTap{.position = B, .placement = pc::TapPlacement::Flexible, .boundary = false,
                                           .forward = forward});
    lane.prefix.retried_tap = true; // its capture counts in taps_retried (prefix_after_prefill_call)
}

void ProgramImpl::prefix_forget_latest(Lane& lane) noexcept {
    if (!std::exchange(lane.prefix.capture_lent, false)) { prefix_->forget_capture(lane.prefix.capture); }
}

void ProgramImpl::prefix_resume_published(Lane& lane, ResumeStateImpl& r) noexcept {
    if (!prefix_) { return; }
    paused_captures_.resumed(r.captures_token);
    static_cast<PrefixPublished&>(lane.prefix) = std::move(r.published);
}

void ProgramImpl::prefix_captured(Lane& lane, std::uint64_t id, std::uint32_t F) {
    // The request's earlier captures stay known until its release, where a non-finite failure
    // withdraws their snapshots; an earlier request's capture on the slot is forgotten now.
    if (lane.prefix.captured) {
        lane.prefix.captures.push_back(lane.prefix.capture);
    } else {
        prefix_forget_latest(lane);
        // A binding's first accepted capture is the one that supersedes the snapshot it resumed from (prefix_capture_at):
        // a withdrawal undoes that supersession, and only that one (a refused capture superseded nothing).
        if (lane.prefix.resume) { lane.prefix.superseded.push_back(*lane.prefix.resume); }
    }
    lane.prefix.capture  = id;
    lane.prefix.captured = true;
    lane.prefix.deepest  = F;
}

prefix::PrefixCache::Capture ProgramImpl::prefix_capture_at(Lane& lane, std::uint32_t F, pc::SnapshotKind kind,
                                                            bool hand_over_tail, bool mtp_written) {
    const std::uint32_t k = F / kBlock;
    prefix::PrefixCache::Capture c;
    c.id       = ++next_capture_;
    c.anchor   = k == 0 ? pc::NodeRef{} : lane.prefix.path[k - 1];
    c.frontier = F;
    c.tail.assign(lane.history.begin() + static_cast<std::ptrdiff_t>(k) * kBlock, lane.history.begin() + F);
    if (!c.tail.empty()) {
        DeviceKVPageLease& page = lane.pages.at(k - lane.prefix.page_base);
        c.tail_page             = page.handle();
        if (hand_over_tail) { c.tail_lease.emplace(std::move(page)); }
    }
    c.kind             = kind;
    c.claim            = prefix_->index().estimate_priority(lane.prefix.deepest, F, !c.tail.empty(), lane.prefix.path);
    c.meta.frontier    = F;
    c.meta.mtp_written = mtp_written;
    c.meta.mtp_next    = lane.history.size() > F ? lane.history[F] : -1;
    c.meta.lineage_echo = lane.prefix.lineage_echo;
    c.meta.opener = kind != pc::SnapshotKind::Endpoint && F == lane.prefix.opener;
    c.meta.mtp_accept = lane.mtp_accept;
    c.meta.draft_frontier = !plan_.dspine2 || context_complete(lane) ? std::min(lane.dflash_frontier, F) : 0U;
    // The request's first capture supersedes the snapshot it resumed from, which then serves only
    // requests diverging before this one. Its own earlier captures stay retained: its ladder taps and
    // its system-block boundary are where edits and side calls over the history diverge (§19.3.1).
    if ((!lane.prefix.captured || lane.prefix.background) && lane.prefix.resume) {
        c.supersedes   = *lane.prefix.resume;
        // Where a repeated turn starts: not a paused turn's own resume point past its prompt, which passes on what it kept
        // itself (PrefixCache::poll). A pause inside the prompt leaves a deeper start.
        // Nor does the Engine's idle pass move the conversation on: its latest snapshot, where the next turn resumes, keeps it.
        c.keeps_source = prefix_->index().valid(*lane.prefix.resume) &&
                         (lane.prefix.background || (kind == pc::SnapshotKind::Endpoint && F >= lane.prompt_tokens &&
                                                     prefix_->index().snapshot(*lane.prefix.resume).frontier < lane.prompt_tokens));
    }
    if (lane.prefix.resume && prefix_->index().valid(*lane.prefix.resume)) {
        // On a shortage of Host room: a deeper state of the path replaces the source for every client. A first
        // capture that is an endpoint does so unless the conversation is known not to resume at endpoints (it
        // continued only an opener) or the reply did not stand (a client usually drops a cancelled one, and its next
        // turn reads the source).
        if (kind != pc::SnapshotKind::Endpoint || lane.prefix.captured ||
            (lane.prefix.follow != PrefixFollow::Opener && !lane.prefix.abandoned)) {
            c.replaces_source = *lane.prefix.resume;
        }
        if (c.supersedes || c.replaces_source) {
            const std::uint32_t from = prefix_->index().snapshot(*lane.prefix.resume).frontier;
            if (from < F) { c.continuation.assign(lane.history.begin() + from, lane.history.begin() + F); }
        }
    }
    if (kind == pc::SnapshotKind::Endpoint && lane.prefix.captured && from_endpoint(lane.prefix.follow) &&
        !lane.prefix.abandoned) {
        c.replaces_opener = lane.prefix.capture;
    }
    return c;
}

bool ProgramImpl::prefix_take_taps(Lane& lane, std::uint32_t B, std::size_t next_call, bool& boundary,
                                   bool& forward) {
    if (lane.prefix.taps.empty()) { return false; }
    // A boundary inside a Vision item cannot be resumed from: its flexible taps wait for the next.
    if (prefix::inside_exclusion(B, lane.prefix.exclusions)) { return false; }
    // An exact tap ends a call; a flexible one is realized at the first boundary at or past it, or
    // at the start of the prompt's final call.
    const bool final_next = next_call + 1U == lane.calls.size();
    bool due              = false;
    std::erase_if(lane.prefix.taps, [&](const pc::PlannedTap& tap) {
        if (tap.position > B && !(final_next && tap.placement == pc::TapPlacement::Flexible)) { return false; }
        due      = true;
        boundary = boundary || tap.boundary;
        forward  = forward || tap.forward;
        return true;
    });
    return due;
}

// After a prefill call ending at the lane's frontier: publish its blocks and realize the taps due
// at this call boundary.
void ProgramImpl::prefix_after_prefill_call(Lane& lane, std::uint32_t index, bool last) {
    if (!prefix_ || !lane.prefix.reuse) { return; }
    prefix_publish(lane, prefix_frontier(lane, false));
    if (last) { return; }
    const std::uint32_t B = lane.state_tokens;
    bool boundary = false, forward = false;
    if (prefix_take_taps(lane, B, lane.next_call, boundary, forward) &&
        prefix_tap_far_enough(lane.prefix.deepest, B, forward)) {
        if (!prefix_capture(lane, index, boundary ? pc::SnapshotKind::Boundary : pc::SnapshotKind::Tap, false)) {
            prefix_retry_tap(lane, B, forward);
        } else if (lane.prefix.retried_tap) {
            // A tap the Host tier refused for room, taken at this later boundary (serving.md's taps_retried).
            lane.prefix.retried_tap = false;
            ++prefix_->counters().taps_retried;
        }
    }
}

// Finish or a consistent abort: the M3 flush, the remaining blocks, the endpoint and write-through.
void ProgramImpl::prefix_finish(Lane& lane, std::uint32_t index, bool pausing) {
    if (!prefix_ || !lane.prefix.reuse) { return; }
    // MR3: write the pending MTP cell when its token is known, so the endpoint is final.
    if (lane.mtp_live && lane.mtp_cells + 1U == lane.state_tokens && lane.history.size() > lane.state_tokens) {
        mtp_flush_cell(lane, index);
    }
    prefix_publish(lane, prefix_frontier(lane, true));
    const std::uint32_t F = lane.state_tokens;
    const bool full_blocks = !lane.mtp_live || lane.mtp_cells >= F / kBlock * kBlock;
    // An endpoint holds decode-computed state: published only with free cache resume. Nor does a lane
    // that ends between prefill calls leave a tap there (2026-10-27): the next prompt would resume at a
    // point its cold prefill does not cut, often with fewer than 16 tokens left, whose GDN update takes
    // the recurrent kernel instead of the chunked kernel's partial last chunk (resume-equals-cold:
    // mean |dlogprob| 0.0011 with such taps, 0 without).
    // Blocks past the deepest snapshot are reachable from nothing: a Host copy would only take a slab until the
    // dead-KV sweep (as Qwen3.5's write-through skips them).
    const auto reachable = [&]() -> std::span<const pc::NodeRef> {
        return std::span<const pc::NodeRef>(lane.prefix.path.data(),
                                            std::min<std::size_t>(lane.prefix.path.size(), lane.prefix.deepest / kBlock));
    };
    if (!options_.free_cache_resume) {
        prefix_->write_blocks(reachable(), device_.stream);
        lane.prefix.resident_capture = lane.prefix.deepest == F ? lane.prefix.capture : 0;
        return;
    }
    // A finishing lane's endpoint less than a block past its deepest snapshot covers too little to pay for
    // another image, unless the next turn may resume there (`close_endpoint`: the conversation echoes its
    // generated turns, or has not shown yet whether it does); a pausing lane's is its own resume point
    // (design §19.3.13): without it the resume would replay the tokens since that snapshot with prefill
    // arithmetic, and its output would depend on when the service turns paused it.
    const bool far_enough = F >= lane.prefix.deepest + kBlock || (pausing && F > lane.prefix.deepest) ||
                            (lane.prefix.close_endpoint && F >= lane.prefix.deepest + pc::kMinimumForwardTokens);
    // A request planned without its endpoint (a /v1/decide decision) leaves none at its finish; its blocks still go to
    // the Host below (RX-1280).
    const bool endpoint_wanted = lane.prefix.publish_endpoint || pausing;
    if (endpoint_wanted && far_enough && full_blocks && lane.prefix.path.size() >= F / kBlock) {
        prefix_capture(lane, index, pc::SnapshotKind::Endpoint, true, pausing);
    } else if (endpoint_wanted && !full_blocks) {
        ++prefix_->counters().endpoint_skipped_mtp;
    }
    // Blocks reach the Host after the endpoint (one transfer stream, FIFO).
    prefix_->write_blocks(reachable(), device_.stream);
    // The lane's slot holds the image of its latest capture until the lane is reused, but only when
    // that capture is at the lane's frontier: when the endpoint was not captured (too close to the
    // deepest snapshot, unfinished MTP blocks), the latest capture is an earlier tap whose state the
    // slot no longer holds, and a resume from it must restore its image.
    lane.prefix.resident_capture = lane.prefix.deepest == F ? lane.prefix.capture : 0;
}

void ProgramImpl::prefix_note_finished(Lane& lane) {
    if (!prefix_) { return; }
    if (!lane.prefix.reuse || lane.prefix.withdraw) {
        tool_holds_.finished_without_state(*this);
        return;
    }
    // The lane's latest capture is lent, as to a paused request; the others kept leave the lane's list.
    std::vector<std::uint64_t>& captures = lane.prefix.captures;
    const bool latest                    = lane.prefix.captured && !lane.prefix.capture_lent;
    if (latest) { captures.push_back(lane.prefix.capture); }
    tool_holds_.finished(*this, captures, lane.prefix.resume);
    if (!latest) { return; }
    if (!captures.empty() && captures.back() == lane.prefix.capture) {
        captures.pop_back(); // no holds: it stays the lane's
    } else {
        lane.prefix.capture_lent = true;
    }
}

// The endpoint this lane published at its last finish, while its slot still holds that image: only
// a snapshot the capture created (a duplicate's image came from another lineage).
std::uint64_t ProgramImpl::prefix_trailing_extra(const qwen3_5::PreparedPromptData& prompt) {
    std::uint64_t cumulative = 0;
    for (const auto& range : qwen3_5::detail::vision_ranges(prompt)) {
        cumulative = qwen3_5::detail::accumulate_vision(cumulative, range.key);
    }
    return cumulative;
}

std::optional<pc::SnapshotRef> ProgramImpl::prefix_resident(const Lane& lane) const {
    if (lane.prefix.resident_capture == 0) { return std::nullopt; }
    const auto result = prefix_->capture_result(lane.prefix.resident_capture);
    if (!result || !result->created || !prefix_->index().valid(result->snapshot)) { return std::nullopt; }
    return result->snapshot;
}

void ProgramImpl::prefix_release(Lane& lane) noexcept {
    if (!prefix_) { return; }
    try {
        // A lane released before its first call (cancelled, failed or aborted after binding) may still
        // have its restore landing in its private page and state slot: whatever reuses them next runs
        // on the compute stream, so that stream waits for the restore (free once it has landed).
        if (lane.prefix.restore) { prefix_->order_after_restore(*lane.prefix.restore, device_.stream); }
        // A tap or boundary taken just before the release (a cancel, a failure, a pause) may still be
        // copying the lane's partial page, and release() returns the lane's pages to the pool next.
        prefix_->order_page_reuse(lane.pages);
    } catch (...) {
        // A wait that could not be enqueued (no memory for it): the copies end before the pages go back.
        (void)cudaDeviceSynchronize();
    }
    // Whether or not those waits could be enqueued (a failed device): the path's pins are the lane's, and the
    // path is cleared below, so a skipped release would leave its nodes unevictable until clear(). A restore
    // still landing holds pins of its own.
    try {
        if (!lane.prefix.path.empty()) { prefix_->index().release_path(lane.prefix.path); }
        prefix_->poll();
    } catch (...) {}
    if (lane.prefix.withdraw) {
        prefix_withdraw(lane);
    } else {
        for (const std::uint64_t id : lane.prefix.captures) { prefix_->forget_capture(id); }
        // Entries an earlier withdrawal found pinned go once no lane pins them. The copies of this lane's own finish are in
        // flight over the blocks it shares with them, so they land first: else each request over that prefix would leave
        // the entries pending and lose its own snapshots with them.
        if (!prefix_withdrawal_.empty()) {
            try {
                prefix_->drain();
                (void)prefix_->index().withdraw(prefix_withdrawal_);
            } catch (...) { clear_prefix_on_release_ = true; }
        }
    }
    lane.prefix.owned.clear();
    lane.prefix.captures.clear();
    lane.prefix.superseded.clear();
    lane.prefix.first_reuse.reset();
    lane.prefix.deepest_paused = 0;
    lane.prefix.withdraw  = false;
    lane.prefix.abandoned = false;
    lane.prefix.path.clear();
    lane.prefix.taps.clear();
    lane.prefix.retried_tap = false;
    lane.prefix.exclusions.clear();
    lane.prefix.restore.reset();
    lane.prefix.resume.reset();
    lane.prefix.page_base = 0;
    lane.prefix.deepest   = 0;
    lane.prefix.reused    = 0;
    lane.prefix.reuse     = false;
    lane.prefix.publish_endpoint = true;
    lane.prefix.background       = false;
    lane.prefix.close_endpoint = false;
    lane.prefix.follow         = PrefixFollow::Unknown;
    lane.prefix.lineage_echo   = false;
    paused_captures_.sweep(*prefix_);
    testing::record_known_captures(prefix_->known_captures() - tool_holds_.known(*this));
}

// After a non-finite failure, once the lane's pins are released (hybrid-prefix-cache-spec §7.8):
// the request's captures land, then its blocks (with what later requests built on them) and its
// snapshots leave the cache, so a resend resumes from what was cached before it. What another lane
// still maps waits in prefix_withdrawal_ for a later release. The attached cache file is rewritten
// at its next save, and deleted now when a save since the request's admission may hold them.
void ProgramImpl::prefix_withdraw(Lane& lane) noexcept {
    try {
        prefix_->drain(); // each capture pins its anchor until it has landed and published
        if (lane.prefix.captured) { lane.prefix.captures.push_back(lane.prefix.capture); }
        for (const std::uint64_t id : lane.prefix.captures) {
            if (const auto result = prefix_->capture_result(id); result && result->created) {
                prefix_withdrawal_.snapshots.push_back(result->snapshot);
            }
            prefix_->forget_capture(id);
        }
        const bool published = !lane.prefix.captures.empty() || !lane.prefix.owned.empty();
        prefix_withdrawal_.nodes.insert(prefix_withdrawal_.nodes.end(), lane.prefix.owned.begin(),
                                        lane.prefix.owned.end());
        const std::uint32_t removed = pc::withdraw_failed(prefix_->index(), prefix_->ssd(), prefix_withdrawal_);
        // The snapshots its bindings' first captures superseded serve again.
        for (const pc::SnapshotRef snapshot : lane.prefix.superseded) {
            if (prefix_->index().valid(snapshot)) { prefix_->index().unsupersede(snapshot); }
        }
        lane.prefix.superseded.clear();
        // The slot holds the failed state: nothing resumes from it in place.
        if (lane.prefix.captured) { lane.prefix.capture = 0; }
        lane.prefix.captured         = false;
        lane.prefix.resident_capture = 0;
        if (published && !prefix_file_.empty()) {
            prefix_saved_writes_ = ~std::uint64_t{0};
            if (prefix_saves_ != lane.prefix.saves) {
                std::error_code ignored;
                std::filesystem::remove(prefix_file_, ignored);
            }
        }
        const std::size_t waiting = prefix_withdrawal_.nodes.size() + prefix_withdrawal_.snapshots.size();
        if (published || waiting != 0) {
            diagnostic("non-finite logits: withdrew " + std::to_string(removed) +
                           " prefix-cache entries the request published" +
                           (waiting != 0 ? "; " + std::to_string(waiting) + " go once other requests release them"
                                         : std::string()),
                       DiagnosticLevel::Warning);
        }
    } catch (...) {
        // What the request published cannot be told apart now: the cache is emptied once no lane maps it.
        clear_prefix_on_release_ = true;
    }
}

std::array<std::span<const cudaEvent_t>, 2> ProgramImpl::prefix_waits(const Lane& lane) const noexcept {
    if (!prefix_) { return {}; }
    return {lane.prefix.restore ? prefix_->restore_events(*lane.prefix.restore) : std::span<const cudaEvent_t>{},
            prefix_->capture_events(lane.prefix.capture)};
}

bool ProgramImpl::binding_room_possible(std::uint32_t index, std::uint32_t pages) const noexcept {
    if (!prefix_) { return true; }
    bool resident = false;
    for (std::uint32_t other = 0; other < lanes_.size(); ++other) {
        resident = resident || (other != index && lanes_[other].phase != Phase::Free);
    }
    const runtime::prefix_cache::PrefixCacheIndex& cache = prefix_->index();
    return !resident || static_cast<std::uint64_t>(pages) <=
                            static_cast<std::uint64_t>(pool_->available_pages()) + cache.device_evictable_blocks() +
                                cache.device_transfer_held_blocks() + kv_grow_pages();
}

} // namespace infernix::models::qwen4::detail
