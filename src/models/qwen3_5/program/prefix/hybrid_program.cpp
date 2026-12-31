// Hybrid prefix cache orchestration inside the Qwen3.5 Program
// (docs/maintainer/hybrid-prefix-cache-spec.md). Admission (staging, Host restores, activation),
// block publication, prefill taps and terminal snapshots; the index and physical bindings live in
// hybrid_cache.{h,cpp}.

#include "models/qwen3_5/program/program_impl.h"
#include "models/qwen3_5/program/execution_context.h"
#include "models/qwen3_5/program/context_work.h"
#include "models/qwen3_5/program/internal.h"
#include "models/qwen3_5/execution/vision_overlay.h"
#include "models/qwen3_5/execution/vision.h"
#include "models/qwen3_5/program/vision_control.h"
#include "models/qwen3_5/program/vision_prefill.h"
#include "models/qwen3_5/program/prefix/block_keys.h"
#include "models/qwen3_5/program/planning/idle_prefill.h"
#include "core/device.h"
#include "core/startup.h"
#include "runtime/prefix_cache/block_hash.h"
#include "runtime/prefix_cache/periodic_save.h"
#include "runtime/prefix_cache/prefix_holds.h"
#include "runtime/prefix_cache/source_policy.h"
#include "runtime/prefix_cache/ssd_write_budget.h"

#include <algorithm>
#include <array>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <cstring>
#include <limits>
#include <memory>
#include <optional>
#include <span>
#include <stdexcept>
#include <system_error>
#include <utility>
#include <vector>

namespace infernix::models::qwen3_5::detail {

namespace pc = runtime::prefix_cache;

namespace {

constexpr std::uint32_t kBlock = pc::kBlockTokens;

// Runs its (non-throwing) rollback on every way out of a scope but the one that dismisses it: a return as well as a
// throw. run() rolls back at once, where what follows reads the rolled-back state.
template <class F>
class ScopeRollback {
public:
    explicit ScopeRollback(F rollback) noexcept : rollback_(std::move(rollback)) {}
    ScopeRollback(const ScopeRollback&)            = delete;
    ScopeRollback& operator=(const ScopeRollback&) = delete;
    ~ScopeRollback() { run(); }
    void run() noexcept {
        if (armed_) {
            armed_ = false;
            rollback_();
        }
    }
    void dismiss() noexcept { armed_ = false; }

private:
    F rollback_;
    bool armed_ = true;
};

// Blocks one prefetch batch copies (§6.6): about 20 ms of PCIe for 27B INT8, the longest a quote
// may wait for blocks it is about to resume over.
constexpr std::uint32_t kPrefetchBatchBlocks = 256;

// The extra key the blocks past a prompt carry: every Vision item's (ranges, the prompt's), with the prompt's LoopCD
// mark (prompt_identity_extra).
std::uint64_t trailing_extra_key(const PreparedPromptData& prompt, std::span<const VisionTokenRange> ranges) noexcept {
    std::uint64_t cumulative = 0;
    for (const VisionTokenRange& range : ranges) {
        cumulative = accumulate_vision(cumulative, range.key);
    }
    return prompt_identity_extra(prompt, cumulative);
}

// A frontier inside an item's exclusion (pc::media_exclusion): inside its tokens, or past its start
// in the block it begins in, where no key would cover it.
bool inside_vision(std::uint32_t frontier, std::span<const VisionTokenRange> ranges) noexcept {
    return std::any_of(ranges.begin(), ranges.end(), [&](const VisionTokenRange& range) {
        const pc::TapExclusion span = pc::media_exclusion(range.begin, range.end);
        return span.begin < frontier && frontier < span.end;
    });
}

bool inside_exclusion(std::uint32_t frontier,
                      std::span<const pc::TapExclusion> exclusions) noexcept {
    return std::any_of(exclusions.begin(), exclusions.end(), [&](const pc::TapExclusion& span) {
        return span.begin < frontier && frontier < span.end;
    });
}

PrefixReusePath reuse_path_for(pc::SnapshotKind kind) noexcept {
    return kind == pc::SnapshotKind::Endpoint ? PrefixReusePath::HybridEndpoint
                                              : PrefixReusePath::HybridSnapshot;
}

// The lookup keys of the history a source is matched over: a fresh request's prompt, or a paused
// request's whole ledger (its generated tokens through the next input), whose blocks past the prompt
// chain their hashes from the prompt's and carry its trailing Vision key, as hybrid_publish_blocks
// published them.
struct HistoryKeys {
    std::span<const TokenId> tokens;
    std::vector<std::uint64_t> hashes;
    std::vector<std::uint64_t> extras;
};

HistoryKeys history_keys(const PreparedPromptData& prompt, std::span<const TokenId> ledger,
                         std::uint64_t trailing_extra) {
    const std::size_t prompt_tokens = prompt.token_ids.size();
    if (prompt.block_hashes.size() != prompt_tokens / kBlock) {
        throw std::logic_error("prepared prompt carries no hybrid block keys");
    }
    HistoryKeys out;
    out.tokens = prompt.token_ids;
    out.hashes.assign(prompt.block_hashes.begin(), prompt.block_hashes.end());
    out.extras.assign(prompt.block_extras.begin(), prompt.block_extras.end());
    if (ledger.size() <= prompt_tokens) { return out; }
    if (!std::equal(prompt.token_ids.begin(), prompt.token_ids.end(), ledger.begin())) {
        throw std::logic_error("a paused ledger does not extend its prompt");
    }
    out.tokens = ledger;
    pc::extend_history_keys(ledger, out.hashes, out.extras, trailing_extra);
    return out;
}

// A block's transfer destinations, the text pool's and (with `backend`) the backend pool's: a failure of the second
// returns the first, which no one would own otherwise (an occupied page outside every list).
HybridBlockPages materialize_destinations(LogicalKVPageStore& text, DeviceKVPageReservation& text_reservation,
                                          LogicalKVPageStore* backend, DeviceKVPageReservation* backend_reservation,
                                          std::uint32_t columns) {
    HybridBlockPages pages{.text = text.materialize_transfer_destination(text_reservation, columns)};
    if (backend != nullptr) {
        try {
            pages.backend = backend->materialize_transfer_destination(*backend_reservation, columns);
        } catch (...) {
            text.abort_transfer_destination(pages.text, text_reservation);
            throw;
        }
    }
    return pages;
}

// Destinations not adopted by the cache (restore_block, register_tail_copy) go back to their reservations.
void abort_destinations(const HybridBlockPages& pages, LogicalKVPageStore& text,
                        DeviceKVPageReservation& text_reservation, LogicalKVPageStore* backend,
                        DeviceKVPageReservation* backend_reservation) noexcept {
    text.abort_transfer_destination(pages.text, text_reservation);
    if (backend != nullptr && pages.backend) {
        backend->abort_transfer_destination(*pages.backend, *backend_reservation);
    }
}

} // namespace

std::span<const TokenId> ProgramImpl::resume_ledger(const ResumeState& resume) noexcept {
    return resume.impl_->sequence.ledger;
}

// ---- construction ------------------------------------------------------------------------------

void ProgramImpl::create_hybrid_prefix_cache(const StartupObserver& observer) {
    if (!context_cache.enabled || causal_scoring) { return; }
    const DeviceKVPagePool& text_pool = text_kv_pages->physical_pool();
    const KVPageGeometry* backend_geometry =
        backend_kv_pages ? &backend_kv_pages->physical_pool().geometry() : nullptr;
    const HybridHostLayout host = plan_hybrid_host_layout(text_pool.geometry(), backend_geometry,
                                                          state_images->host_layout().image_bytes);
    // An automatic tier with --ram-resize auto is sized for the RAM other programs may free later and page-locks its
    // startup size; the index serves the locked slabs until a growth links more (HostSlabStore).
    const std::uint64_t startup_bytes = context_cache.host_capacity_bytes.value_or(0U);
    const std::uint32_t locked        = hybrid_host_slabs(host, startup_bytes);
    const std::uint64_t growth_bytes  = context_cache.host_growth_capacity_bytes.value_or(0U);
    const std::uint32_t slabs =
        locked != 0 && growth_bytes > startup_bytes ? std::max(locked, hybrid_host_slabs(host, growth_bytes)) : locked;
    const HybridPrefixCacheOptions& options = context_cache.hybrid;
    const std::uint32_t device_slots        = options.device_snapshot_slots.value_or(0U);
    if (device_slots == 0 || !options.max_new_taps || !options.tap_ladder_tokens ||
        !options.tap_min_gap_tokens) {
        throw std::logic_error("hybrid prefix cache options are not normalized");
    }
    // The SSD tier holds whole Host slabs (§5.7): its size rounds down to them.
    const std::uint64_t ssd_slabs64 =
        slabs == 0 ? 0U : context_cache.ssd_capacity_bytes / std::max<std::size_t>(host.slab_bytes, 1U);
    if (context_cache.ssd_capacity_bytes != 0 && ssd_slabs64 < host.image_slabs + 2U) {
        throw std::invalid_argument("--ssd-context-gib is too small: one snapshot and its block need " +
                                    std::to_string(((host.image_slabs + 2ULL) * host.slab_bytes + (1ULL << 30U) - 1U) >> 30U) +
                                    " GiB");
    }
    const auto ssd_slabs = static_cast<std::uint32_t>(std::min<std::uint64_t>(ssd_slabs64, pc::kNoId / 4U));
    pc::PrefixIndexConfig config;
    // Every node holds a Device page bundle, a Host slab or an SSD slab.
    config.max_nodes             = text_pool.capacity_pages() + slabs + ssd_slabs + 1U;
    config.max_snapshots         = device_slots + (slabs + ssd_slabs) / host.image_slabs + 1U;
    config.host_slabs            = slabs;
    config.ssd_slabs             = ssd_slabs;
    config.image_slabs           = host.image_slabs;
    config.device_snapshot_slots = device_slots;
    config.block_bytes           = host.block_payload_bytes;
    config.image_bytes           = host.image_bytes;
    config.host_blocks           = slabs != 0;
    config.cost                  = hybrid_cost_;
    config.cost.chunk_tokens     = prefill_chunk;
    const pc::TapPlannerConfig taps{
        .max_new_taps   = *options.max_new_taps,
        .ladder_tokens  = *options.tap_ladder_tokens,
        .min_gap_tokens = *options.tap_min_gap_tokens,
    };
    const std::uint64_t host_bytes = static_cast<std::uint64_t>(locked) * host.slab_bytes;
    std::optional<StartupPhaseScope> phase;
    if (host_bytes != 0) {
        phase.emplace(observer, StartupPhase::HostContextPin, StartupProgressUnit::Bytes,
                      host_bytes);
    }
    // Restores land in forward order: each layer's KV planes or recurrent state.
    const TextConfig& text = parameters.model.config().text;
    std::vector<HybridRestoreLayer> layers;
    layers.reserve(text.layer_types.size());
    for (std::size_t layer = 0; layer < text.layer_types.size(); ++layer) {
        layers.push_back(
            HybridRestoreLayer{.attention = text.layer_types[layer] == MixerKind::FullAttention,
                               .index     = text.compact_layer_indices[layer]});
    }
    hybrid_ = std::make_unique<HybridPrefixCache>(
        config, taps, *text_kv_pages, backend_kv_pages.get(), *state_store, *state_images, host, locked,
        std::move(layers), phase ? &*phase : nullptr, context_cache.ssd_directory,
        pc::program_ssd_write_bytes_per_hour(context_cache.ssd_write_bytes_per_hour),
        // With a prefix cache file the SSD tier's content outlives the process too (spec §5.5).
        context_cache.ssd_capacity_bytes != 0 && !options.persistent_file.empty()
            ? pc::kept_ssd_file(context_cache.ssd_directory, options.persistent_file)
            : std::filesystem::path{});
    if (phase) {
        const std::uint64_t pinned = hybrid_->host_tier_pinned_bytes(); // whole chunks
        phase->complete(pinned, pinned);
    }
}

void ProgramImpl::set_hybrid_cost(const pc::CacheCostModel& cost) {
    hybrid_cost_              = cost;
    hybrid_cost_.chunk_tokens = prefill_chunk;
    if (!hybrid_) { return; }
    // Offloaded experts: the start measured the link for its expert traffic (ExpertOffload::measure_link), so the
    // restore rate starts from it instead of the compiled coefficient (another machine's link). A resident start
    // measures nothing: its first large Host restore does (HybridPrefixCache::finish_landing).
    if (offload && hybrid_->measured_h2d_bytes_per_second() == 0.0) {
        hybrid_->observe_h2d_rate(offload->engine().link_bytes_per_second());
    }
    hybrid_applied_prefill_scale_ = hybrid_prefill_scale_.scale();
    hybrid_->set_cost(hybrid_prefill_scale_.apply(hybrid_cost_));
}

void ProgramImpl::hybrid_observe_prefill(std::uint32_t lane, std::uint32_t base, std::uint32_t prompt_tokens,
                                         double seconds) {
    if (!hybrid_ || lane >= max_concurrency || prompt_tokens <= base) { return; }
    const HybridLaneState& state = hybrid_lanes_[lane];
    // Only a prefill the model's terms describe and nothing else stretched: bound at this base (not a resume, whose
    // time spans its pause), no Host restore to wait for, at least a chunk long, and no other lane on the device
    // as it ended.
    if (!state.active || state.restore_ticket != 0 || state.resume_frontier != base ||
        prompt_tokens - base < prefill_chunk || other_lane_generating(lane) || other_lane_prefilling(lane)) {
        return;
    }
    hybrid_prefill_scale_.observe(seconds, hybrid_cost_.prefill_seconds(base, prompt_tokens - base));
    // The index revalues its snapshots with a new model, so it gets one only when the scale moved by 5 % or more.
    const double scale = hybrid_prefill_scale_.scale();
    if (std::abs(scale - hybrid_applied_prefill_scale_) < 0.05 * hybrid_applied_prefill_scale_) { return; }
    hybrid_applied_prefill_scale_ = scale;
    hybrid_->set_cost(hybrid_prefill_scale_.apply(hybrid_cost_));
}

runtime::prefix_cache::PersistResult ProgramImpl::attach_hybrid_cache_file(const std::filesystem::path& path,
                                                             std::string fingerprint,
                                                             const StartupObserver& observer) {
    if (!hybrid_) { return {.message = "the hybrid prefix cache is not enabled"}; }
    if (path.empty()) { throw std::invalid_argument("hybrid prefix cache file path is empty"); }
    // --dynamic-ablation's decision table comes back with the cache it was saved beside.
    runtime::prefix_cache::PersistResult loaded =
        hybrid_->load(path, fingerprint, observer, [this](std::span<const std::byte> bytes) { take_ablation_scores(bytes); });
    hybrid_file_                  = path;
    hybrid_fingerprint_           = std::move(fingerprint);
    hybrid_saved_writes_          = hybrid_->counters().host_write_bytes;
    return loaded;
}

std::optional<runtime::prefix_cache::PersistResult> ProgramImpl::save_hybrid_cache_now(const CancellationView& abandoned) {
    runtime::prefix_cache::SsdTier* const kept =
        hybrid_ && hybrid_->ssd() != nullptr && hybrid_->ssd()->kept() ? hybrid_->ssd() : nullptr;
    if (!hybrid_ || hybrid_file_.empty() ||
        !runtime::prefix_cache::periodic_save_due(hybrid_->counters().host_write_bytes, hybrid_saved_writes_, kept)) {
        return std::nullopt;
    }
    // As at shutdown: every Host write lands before the slabs are read; lanes pinning a path do not
    // matter, the save only reads.
    device.synchronize();
    if (device.transfer_stream != nullptr) { CUDA_CHECK(cudaStreamSynchronize(device.transfer_stream)); }
    hybrid_->drain();
    // Withdrawn entries a transfer pinned never reach the file (spec §7.8): the SSD transfers land first (their pins
    // drop), then the withdrawal is retried. An entry a live lane still pins defers the save; the cache stays dirty.
    if (!runtime::prefix_cache::settle_for_save(hybrid_->index(), hybrid_->ssd(), hybrid_withdrawal_)) {
        return std::nullopt;
    }
    const std::uint64_t written  = hybrid_->counters().host_write_bytes;
    const std::uint64_t manifest = kept != nullptr ? kept->manifest_revision() : 0;
    runtime::prefix_cache::PersistResult saved =
        hybrid_->save(hybrid_file_, hybrid_fingerprint_, abandoned, ablation_scores());
    if (saved.ok) {
        hybrid_saved_writes_ = written;
        if (kept != nullptr) { kept->manifest_committed(manifest); }
        ++hybrid_saves_;
    }
    return saved;
}

void ProgramImpl::save_hybrid_cache_for_shutdown() noexcept {
    if (!hybrid_ || hybrid_file_.empty()) { return; }
    try {
        // Only Host-resident entries are saved, so every Host write must land before the slabs
        // are read. Lanes still pinning a path do not matter: the save only reads.
        device.synchronize();
        if (device.transfer_stream != nullptr) {
            CUDA_CHECK(cudaStreamSynchronize(device.transfer_stream));
        }
        hybrid_->drain();
        (void)runtime::prefix_cache::settle_for_save(hybrid_->index(), hybrid_->ssd(), hybrid_withdrawal_);
        // The product may abandon the save (a Ctrl+C during the stop). It counts as running only
        // from here, so an exit never waits for the Device work above.
        const PrefixCacheSaveControl& control = context_cache.hybrid.persistent_save;
        if (!control.begin()) {
            hybrid_shutdown_save_ = runtime::prefix_cache::PersistResult{.message = "abandoned before it began"};
            return;
        }

        struct Ended {
            const PrefixCacheSaveControl& control;
            bool saved = false;

            ~Ended() { control.end(saved); }
        } ended{control};

        hybrid_shutdown_save_ = hybrid_->save(hybrid_file_, hybrid_fingerprint_,
                                              CancellationView([&control] { return control.abandoned(); }),
                                              ablation_scores());
        ended.saved = hybrid_shutdown_save_->ok;
    } catch (const std::exception& error) {
        hybrid_shutdown_save_ = runtime::prefix_cache::PersistResult{.message = error.what()};
    } catch (...) { hybrid_shutdown_save_ = runtime::prefix_cache::PersistResult{.message = "unknown error"}; }
}

std::uint32_t ProgramImpl::hybrid_backend_frontier(std::uint32_t frontier) const noexcept {
    return speculative_backend == SpeculativeBackend::Mtp && frontier != 0 ? frontier - 1U
                                                                           : frontier;
}

// ---- admission ---------------------------------------------------------------------------------

std::vector<SourceCandidate> ProgramImpl::hybrid_sources(const RequestBasePlan& base,
                                                         const ResumeState* resume) {
    if (base.impl_ == nullptr || !base.impl_->prompt) {
        throw std::logic_error("admission requires a prepared prompt");
    }
    if (hybrid_) { hybrid_->poll(); }
    hybrid_source_pending_ = false;
    // A resumed request is keyed as its own plan is (a probe may have cut it since its admission).
    const std::shared_ptr<const RequestBasePlanImpl> keyed = keyed_base(base.impl_, resume);
    const RequestBasePlanImpl& plan  = *keyed;
    const PreparedPromptData& prompt = *plan.prompt;
    if (prompt.token_ids.empty() || prompt.token_ids.size() != plan.summary.prompt_tokens) {
        throw std::logic_error("hybrid admission prompt does not match its base plan");
    }
    // A resumed request's source never passes the frontier it replays to.
    const std::uint32_t maximum_frontier = resume ? resume->frontier() : UINT32_MAX;
    const auto source = [](std::shared_ptr<HybridQuoteImpl> quote, PrefixReusePath path) {
        SourceCandidate candidate;
        candidate.reused_tokens       = quote->reuse_frontier;
        candidate.reuse_path          = path;
        candidate.cached_block_tokens = quote->cached_prefix_tokens;
        candidate.hybrid              = std::move(quote);
        return candidate;
    };
    auto root = std::make_shared<HybridQuoteImpl>();
    // Without a prefix cache every request starts from the root.
    if (!hybrid_ || !plan.allow_prefix_reuse || !prompt.identity.reusable) {
        return {source(std::move(root), PrefixReusePath::Root)};
    }

    pc::PrefixCacheIndex& index = hybrid_->index();
    const bool backend_pool     = backend_kv_pages != nullptr;
    // Preparation computed the prompt's lookup keys once; every quote of this prompt reads them. A
    // paused request's are its whole ledger's: its own pause snapshot lies past the prompt when it was
    // paused while generating.
    const std::vector<VisionTokenRange> ranges =
        prompt.vision_items.empty() ? std::vector<VisionTokenRange>{} : vision_ranges(prompt);
    const HistoryKeys keys = history_keys(prompt, resume ? resume_ledger(*resume) : std::span<const TokenId>{},
                                          trailing_extra_key(prompt, ranges));
    // The history a source leaves at least one token of: the prompt to prefill, or a paused
    // request's ledger through its next input.
    const auto n = static_cast<std::uint32_t>(keys.tokens.size());
    // Device pages a source needs beyond what the pools have free plus the cache can give up
    // (hybrid_cache_room): the restored blocks and tail, the private tail copy and the first unit's
    // growth. The source's snapshot tail on the Device stops being evictable once pinned. With
    // `after_transfers`, the room once in-flight transfers land (after a drain).
    const auto fits = [&](const pc::MatchCandidate& candidate, std::span<const pc::NodeRef> path,
                          bool after_transfers = false) {
        const std::uint32_t frontier = candidate.frontier;
        const std::uint32_t restored =
            candidate.host_only_blocks + (candidate.tail && !candidate.tail_on_device ? 1U : 0U);
        std::uint64_t evictable = hybrid_cache_room(path, after_transfers);
        if (candidate.tail && candidate.tail_on_device && index.snapshot(candidate.snapshot).pins == 0 &&
            evictable != 0) {
            --evictable;
        }
        const std::uint32_t first     = std::min(n, frontier + prefill_chunk);
        const auto need               = [&](std::uint32_t reuse) {
            return static_cast<std::uint64_t>(kv_pages_for_frontier(first)) - reuse / kBlock +
                   restored;
        };
        // An elastic text pool may also grow into the expert frames (the binding reclaims, then grows).
        if (need(frontier) > text_kv_pages->physical_pool().available_pages() + evictable + kv_growable_pages()) {
            return false;
        }
        return !backend_pool || need(hybrid_backend_frontier(frontier)) <=
                                    backend_kv_pages->physical_pool().available_pages() + evictable;
    };

    pc::MatchResult match = index.match(keys.tokens, keys.hashes, keys.extras, n);
    const auto filling = [](const pc::MatchResult& result) {
        return std::any_of(
            result.candidates.begin(), result.candidates.end(),
            [](const pc::MatchCandidate& candidate) { return candidate.filling_blocks != 0; });
    };
    if (hybrid_->prefetch_landing() && filling(match)) {
        // A prefetch (§6.6) is copying blocks this prompt resumes over: they land within a
        // batch's copy time, and skipping them would pick a shallower source.
        hybrid_->settle_prefetch();
        match = index.match(keys.tokens, keys.hashes, keys.extras, n);
    }
    const auto cached          = static_cast<std::uint32_t>(match.path.size()) * kBlock;
    root->cached_prefix_tokens = cached;
    // A source keeps at least one token to compute, and a resumed request's source never passes
    // the frontier it replays to.
    std::erase_if(match.candidates, [&](const pc::MatchCandidate& candidate) {
        return candidate.filling_blocks != 0 || candidate.frontier >= n ||
               candidate.frontier > maximum_frontier || inside_vision(candidate.frontier, ranges) ||
               !ablation_source_allowed(keyed_gate(plan, resume), candidate.frontier) ||
               !short_source_allowed(*plan.prompt, candidate.frontier);
    });
    const pc::AdmissionChoice choice = index.choose(match, n);
    // The shared rules (runtime/prefix_cache/source_policy.h): a resumed request's deepest source
    // first, a fitting stand-in only within a prefill chunk of the preferred one.
    std::vector<std::size_t> order = pc::source_order(match, choice.candidate, resume != nullptr);
    std::uint32_t preferred        = order.empty() ? 0U : match.candidates[order.front()].frontier;
    const auto select = [&](bool after_transfers) -> std::optional<pc::MatchCandidate> {
        for (const std::size_t i : order) {
            const pc::MatchCandidate& candidate = match.candidates[i];
            if (pc::may_stand_in(candidate.frontier, preferred, resume != nullptr, prefill_chunk) &&
                fits(candidate, std::span<const pc::NodeRef>(match.path.data(), candidate.path_blocks),
                     after_transfers)) {
                return candidate;
            }
        }
        return std::nullopt;
    };
    std::optional<pc::MatchCandidate> selected = select(false);
    // Blocks pinned only by in-flight transfers (a finished lane's Host writes) become evictable once those
    // land: a cached source is not given up for a root bind while they land. Waited for only when that
    // makes a source fit; a request waiting for the residents' pages would otherwise wait for every copy
    // (its own prefetch among them) on each admission pass, stalling the residents' decode.
    if (!selected && hybrid_->transfers_pending() && select(true)) {
        hybrid_->drain();
        // The landings may have failed another request's SSD read and dropped candidates (source_policy.h).
        if (pc::erase_dropped_candidates(index, match)) {
            order     = pc::source_order(match, index.choose(match, n).candidate, resume != nullptr);
            preferred = order.empty() ? 0U : match.candidates[order.front()].frontier;
        }
        selected = select(false);
    }
    // Otherwise the preferred source is offered even when it does not fit beside the residents now:
    // its binding reports the shortage, and the Engine reclaims cached blocks for it or defers it
    // until capacity frees (a resumed request owns its service turn, and the Engine reclaims from
    // the other residents for it: resource-scheduling §5.2), rather than a root or shallow bind that
    // would recompute the history. Only one the whole pool holds.
    if (!selected && !order.empty()) {
        const pc::MatchCandidate& candidate = match.candidates[order.front()];
        const auto usage                    = physical_usage();
        const std::uint32_t first           = std::min(n, candidate.frontier + prefill_chunk);
        if (kv_pages_for_frontier(first) <= usage.capacity.main_kv_pages + kv_growable_pages()) {
            selected = candidate;
        }
    }
    if (selected && selected->ssd_bytes != 0) {
        // Part of the source is only on the SSD tier (§5.7): it is read into the Host tier first and
        // the request waits for it (no source; the Engine quotes it again when the read lands). The
        // cost model already weighed the read against a shallower source and the prefill.
        const pc::SsdTier::Promotion promotion = hybrid_->promote(selected->snapshot);
        if (promotion == pc::SsdTier::Promotion::Pending) {
            hybrid_source_pending_ = true;
            return {};
        }
        if (promotion == pc::SsdTier::Promotion::Unavailable) {
            // The Host tier cannot take it now, or a failed read dropped it: the best source above the SSD serves
            // instead (the quote's landings may have dropped others too).
            std::erase_if(match.candidates, [&](const pc::MatchCandidate& c) {
                return c.ssd_bytes != 0 || !index.valid(c.snapshot);
            });
            order     = pc::source_order(match, index.choose(match, n).candidate, resume != nullptr);
            preferred = order.empty() ? 0U : match.candidates[order.front()].frontier;
            selected  = select(false);
        }
        // Ready: it landed meanwhile; the binding validates the source as it stands.
    }
    // Coalescing only defers a fresh request; a resumed one replays from what exists.
    if (!resume && hybrid_await_sibling(prompt, selected ? selected->frontier : 0U)) {
        return {};
    }
    std::vector<SourceCandidate> out;
    if (selected) {
        auto quote                  = std::make_shared<HybridQuoteImpl>();
        quote->snapshot             = selected->snapshot;
        quote->reuse_frontier       = selected->frontier;
        quote->cached_prefix_tokens = cached;
        out.push_back(
            source(std::move(quote), reuse_path_for(index.snapshot(selected->snapshot).kind)));
    }
    out.push_back(source(std::move(root), PrefixReusePath::Root));
    return out;
}

std::optional<std::uint32_t> ProgramImpl::hybrid_prefetch(const RequestBasePlan& base, bool spare_only) {
    if (!hybrid_ || !hybrid_->host_tier() || base.impl_ == nullptr || !base.impl_->prompt ||
        !base.impl_->allow_prefix_reuse || !base.impl_->prompt->identity.reusable) {
        return 0U;
    }
    const PreparedPromptData& prompt = *base.impl_->prompt;
    if (has_context_transaction() || hybrid_->restore_open()) { return std::nullopt; }
    hybrid_->poll();
    if (hybrid_->prefetch_landing()) { return std::nullopt; }
    const auto n = static_cast<std::uint32_t>(prompt.token_ids.size());
    if (n == 0 || prompt.block_hashes.size() != prompt.token_ids.size() / kBlock) { return 0U; }

    // The source the admission would choose now, as in hybrid_sources.
    pc::PrefixCacheIndex& index = hybrid_->index();
    pc::MatchResult match =
        index.match(prompt.token_ids, prompt.block_hashes, prompt.block_extras, n);
    const std::vector<VisionTokenRange> ranges =
        prompt.vision_items.empty() ? std::vector<VisionTokenRange>{} : vision_ranges(prompt);
    std::erase_if(match.candidates, [&](const pc::MatchCandidate& candidate) {
        return candidate.filling_blocks != 0 || candidate.frontier >= n ||
               inside_vision(candidate.frontier, ranges) || !ablation_source_allowed(base.impl_->ablation, candidate.frontier) ||
               !short_source_allowed(prompt, candidate.frontier);
    });
    const pc::AdmissionChoice choice = index.choose(match, n);
    if (!choice.candidate) { return 0U; }
    const pc::MatchCandidate& chosen = match.candidates[*choice.candidate];
    if (chosen.ssd_bytes != 0) {
        // The request's source is read from the SSD tier into the Host tier while it waits (§5.7); its
        // Device prefetch follows once that lands.
        const pc::SsdTier::Promotion promotion = hybrid_->promote(chosen.snapshot);
        if (promotion == pc::SsdTier::Promotion::Pending) { return std::nullopt; }
        if (promotion == pc::SsdTier::Promotion::Unavailable) { return 0U; }
    }
    if (chosen.host_only_blocks == 0) { return 0U; }
    const std::span<const pc::NodeRef> path(match.path.data(), chosen.path_blocks);

    // Pinned while room is made, so no block of this path is evicted to hold another of them.
    // Room comes from free pages and host-backed cache, least recently used first: a prefetch
    // never waits for a transfer and never drops a block's last copy. For a request that is not the
    // next to bind (`spare_only`) it never takes a block a queue hold names either: those are what the
    // requests ahead of it, and it, resume over.
    // Declared before the try: on a failure the catch aborts the restore before the pins go.
    const pc::PathPin pinned(index, path);
    std::uint32_t started = 0;
    try {
        DeviceKVPagePool& text_pool = text_kv_pages->physical_pool();
        DeviceKVPagePool* backend_pool =
            backend_kv_pages ? &backend_kv_pages->physical_pool() : nullptr;
        const auto available = [&] {
            const std::uint32_t text = text_pool.available_pages();
            return backend_pool != nullptr ? std::min(text, backend_pool->available_pages()) : text;
        };
        std::uint32_t wanted = std::min(chosen.host_only_blocks, kPrefetchBatchBlocks);
        while (available() < wanted && (spare_only ? index.evict_unheld_backed_device_blocks(1)
                                                   : index.evict_backed_device_blocks(1)) != 0) {}
        wanted = std::min(wanted, available());
        std::vector<pc::NodeRef> host_only;
        host_only.reserve(wanted);
        for (const pc::NodeRef node : path) {
            if (host_only.size() == wanted) { break; }
            const pc::NodeView view = index.node(node);
            if (view.device == pc::CopyState::Absent && view.host == pc::CopyState::Resident) {
                host_only.push_back(node);
            }
        }
        const auto blocks = static_cast<std::uint32_t>(host_only.size());
        std::optional<DeviceKVPageReservation> text_pages;
        std::optional<DeviceKVPageReservation> backend_pages;
        if (blocks != 0) {
            text_pages = text_pool.reserve(blocks);
            if (backend_pool != nullptr) { backend_pages = backend_pool->reserve(blocks); }
        }
        if (text_pages && (backend_pool == nullptr || backend_pages)) {
            hybrid_->open_restore(device.stream);
            for (const pc::NodeRef node : host_only) {
                // restore_block adopts the pages (and returns them on its own failure).
                hybrid_->restore_block(node, materialize_destinations(
                                                 *text_kv_pages, *text_pages,
                                                 backend_pool != nullptr ? backend_kv_pages.get() : nullptr,
                                                 backend_pages ? &*backend_pages : nullptr, kBlock));
                ++started;
            }
            hybrid_->submit_restore();
            hybrid_->detach_prefetch();
        }
    } catch (...) {
        hybrid_->abort_restore();
        throw;
    }
    return started;
}

std::uint64_t ProgramImpl::hybrid_cache_room(std::span<const pc::NodeRef> path, bool after_transfers) const {
    if (!hybrid_) { return 0U; }
    const pc::PrefixCacheIndex& index = hybrid_->index();
    std::uint64_t room =
        index.device_evictable_blocks() + (after_transfers ? index.device_transfer_held_blocks() : 0U);
    for (const pc::NodeRef node : path) {
        const pc::NodeView view = index.node(node);
        if (view.evictable || (after_transfers && view.transfer_held)) { --room; }
    }
    return room;
}

std::uint32_t ProgramImpl::hybrid_prefetch_room() const noexcept {
    if (!hybrid_ || !hybrid_->host_tier()) { return 0U; }
    const std::uint32_t cached = hybrid_->index().device_backed_evictable_blocks();
    std::uint32_t room         = text_kv_pages->physical_pool().available_pages() + cached;
    if (backend_kv_pages) {
        room = std::min(room, backend_kv_pages->physical_pool().available_pages() + cached);
    }
    return room;
}

// The snapshot each queued request would resume from now, as hybrid_sources would choose it, is
// held in admission order (§9.6): a paused request's over its whole ledger, so its pause snapshot
// stays cached until it resumes. A block landing for another admission does not change what the
// request needs, so filling candidates stay eligible.
void ProgramImpl::hybrid_hold_queue(std::span<const RequestBasePlan* const> queue,
                                    std::span<const ResumeState* const> resumes) {
    if (!hybrid_) { return; }
    if (resumes.size() != queue.size()) { throw std::logic_error("queue holds need one resume entry per request"); }
    pc::PrefixCacheIndex& index = hybrid_->index();
    std::vector<pc::SnapshotRef> holds;
    const std::size_t queued = context_cache.hybrid.queue_holds ? queue.size() : 0U;
    // A snapshot several queued requests resume from takes one slot, in its first request's rank: repeats must not use
    // the bounded slots before the independent sources behind them are seen (RX-1220).
    const auto add_hold = [&](pc::SnapshotRef snapshot) {
        if (holds.size() < pc::kMaxQueueHolds && std::find(holds.begin(), holds.end(), snapshot) == holds.end()) {
            holds.push_back(snapshot);
        }
    };
    for (std::size_t entry = 0; entry < queued; ++entry) {
        if (holds.size() == pc::kMaxQueueHolds) { break; }
        const RequestBasePlan* base = queue[entry];
        const ResumeState* resume   = resumes[entry];
        if (base == nullptr || base->impl_ == nullptr || !base->impl_->prompt ||
            !base->impl_->allow_prefix_reuse || !base->impl_->prompt->identity.reusable) {
            continue;
        }
        // Keyed as its admission will be (a gate may have cut it since): a source of the other keys is none it may start from (IC-D332).
        const std::shared_ptr<const RequestBasePlanImpl> keyed = keyed_base(base->impl_, resume);
        const PreparedPromptData& prompt = *keyed->prompt;
        if (prompt.token_ids.empty() || prompt.block_hashes.size() != prompt.token_ids.size() / kBlock) { continue; }
        const std::vector<VisionTokenRange> ranges =
            prompt.vision_items.empty() ? std::vector<VisionTokenRange>{} : vision_ranges(prompt);
        const HistoryKeys keys = history_keys(prompt, resume ? resume_ledger(*resume) : std::span<const TokenId>{},
                                              trailing_extra_key(prompt, ranges));
        const auto n                   = static_cast<std::uint32_t>(keys.tokens.size());
        const std::uint32_t maximum    = resume ? resume->frontier() : UINT32_MAX;
        pc::MatchResult match          = index.match(keys.tokens, keys.hashes, keys.extras, n);
        std::erase_if(match.candidates, [&](const pc::MatchCandidate& candidate) {
            return candidate.frontier >= n || candidate.frontier > maximum || inside_vision(candidate.frontier, ranges) ||
                   !ablation_source_allowed(keyed_gate(*keyed, resume), candidate.frontier) ||
                   !short_source_allowed(prompt, candidate.frontier);
        });
        // hybrid_sources' first choice (source_policy.h): a resume's deepest source, else the cost model's.
        const std::optional<std::size_t> choice = resume ? std::nullopt : index.choose(match, n).candidate;
        const std::vector<std::size_t> order    = pc::source_order(match, choice, resume != nullptr);
        if (!order.empty() && (resume || choice)) { add_hold(match.candidates[order.front()].snapshot); }
    }
    // Tool-call holds rank after every waiting request: a conversation whose client has not come
    // back yet gives way before any that has. The earliest deadline (the oldest tool call, the
    // soonest return) ranks first.
    const auto now = std::chrono::steady_clock::now();
    std::erase_if(hybrid_tool_holds_, [&](const HybridToolHold& hold) {
        return hold.deadline <= now ||
               std::none_of(hold.sources.begin(), hold.sources.end(),
                            [&](pc::SnapshotRef source) { return index.valid(source); });
    });
    for (const HybridToolHold& tool_hold : hybrid_tool_holds_) {
        for (const pc::SnapshotRef source : tool_hold.sources) {
            if (index.valid(source)) { add_hold(source); }
        }
    }
    hybrid_tool_holds_changed_ = false;
    index.set_queue_holds(holds);
}

void ProgramImpl::hybrid_hold_continuation(std::chrono::steady_clock::time_point deadline) {
    if (!hybrid_) { return; }
    const std::array<pc::SnapshotRef, 2> sources = std::exchange(hybrid_finished_sources_, {});
    const pc::SnapshotRef from                   = std::exchange(hybrid_finished_from_, {});
    const pc::PrefixCacheIndex& index            = hybrid_->index();
    if (std::none_of(sources.begin(), sources.end(),
                     [&](pc::SnapshotRef source) { return index.valid(source); })) {
        return;
    }
    // The idle pass over a turn that ended in a tool call leaves a later state of the same conversation, which replaces the
    // hold it started from (ToolHolds::place).
    if (from.valid()) {
        std::erase_if(hybrid_tool_holds_, [&](const HybridToolHold& hold) {
            return std::find(hold.sources.begin(), hold.sources.end(), from) != hold.sources.end();
        });
    }
    hybrid_tool_holds_.push_back(HybridToolHold{.sources = sources, .deadline = deadline});
    std::stable_sort(hybrid_tool_holds_.begin(), hybrid_tool_holds_.end(),
                     [](const HybridToolHold& left, const HybridToolHold& right) {
                         return left.deadline < right.deadline;
                     });
    if (hybrid_tool_holds_.size() > pc::kMaxQueueHolds) {
        hybrid_tool_holds_.resize(pc::kMaxQueueHolds);
    }
    hybrid_tool_holds_changed_ = true;
    ++hybrid_->counters().tool_call_holds;
}

bool ProgramImpl::hybrid_holds_stale() const noexcept {
    if (hybrid_tool_holds_changed_) { return true; }
    const auto now = std::chrono::steady_clock::now();
    return std::any_of(hybrid_tool_holds_.begin(), hybrid_tool_holds_.end(),
                       [&](const HybridToolHold& hold) { return hold.deadline <= now; });
}

std::uint64_t ProgramImpl::hybrid_cache_epoch() const noexcept {
    return hybrid_ ? hybrid_->index().hold_revision() : 0U; // snapshots and what they cost to restore (RX-1270)
}

bool ProgramImpl::hybrid_await_sibling(const PreparedPromptData& prompt, std::uint32_t reuse) {
    // The prices the Engine has corrected by its own prompts, as the index has them (IC-D266): by the fitted set alone, three times too
    // dear on some artifacts, two cold requests of one beginning computed it twice.
    const pc::CacheCostModel cost = hybrid_prefill_scale_.apply(hybrid_cost_);
    if (hybrid_coalesce_wait_seconds_ <= 0.0) {
        return false;
    }
    // Without free cache resume (the reproducible route) a request resumes only on the prefill chunk
    // grid, where the sibling's prefill splits anyway: it waits for the sibling's grid boundary below the
    // divergence (candidates §9.2 VR-01), and both prompts keep their cold bits.
    const bool grid = execution_schedule.grid_cache;
    const auto n = static_cast<std::uint32_t>(prompt.token_ids.size());

    struct Wait {
        std::uint32_t lane   = 0;
        std::uint32_t target = 0;
        bool plan_tap        = false;
    };

    std::optional<Wait> best;
    for (std::uint32_t lane = 0; lane < max_concurrency; ++lane) {
        const HybridLaneState& state  = hybrid_lanes_[lane];
        const RequestControl& request = requests[lane];
        if (!state.active || !state.publish || request.lifecycle != Lifecycle::Prefilling ||
            !request.prefill) {
            continue;
        }
        const RequestControl::Prefill& prefill = *request.prefill;
        // The waiting request keeps at least one prompt token to prefill.
        const std::size_t limit = std::min<std::size_t>(n - 1U, prefill.prompt.token_ids.size());
        const auto equal_tokens = static_cast<std::uint32_t>(
            std::mismatch(prompt.token_ids.begin(), prompt.token_ids.begin() + limit,
                          prefill.prompt.token_ids.begin())
                .first -
            prompt.token_ids.begin());
        // A sibling encoding the same image saves this request the encode as well as the prefill.
        const std::uint32_t shared = media_agreed_prefix(prompt, prefill.prompt, equal_tokens);
        if (shared <= reuse) { continue; }
        const auto consider = [&](const Wait& wait) {
            if (!best || wait.target > best->target) { best = wait; }
        };
        // A new tap goes on the block boundary below the divergence: a frontier inside a block
        // publishes only once the sibling completes that block. On the grid it goes on the chunk
        // boundary below the divergence (prefill_chunk is a whole number of blocks).
        std::uint32_t aligned = grid ? shared / prefill_chunk * prefill_chunk : shared / kBlock * kBlock;
        // A block boundary inside an image both prompts carry moves to the image's end: the
        // whole image is shared, and resuming past it saves its encode as well as its prefill. A grid
        // boundary inside an image stays put (the image's end is off the grid): no wait below.
        for (const pc::TapExclusion& span : state.exclusions) {
            if (!grid && span.begin < aligned && aligned < span.end && span.end <= shared) {
                aligned = span.end;
            }
        }
        std::optional<Wait> wait;
        if (aligned > prefill.cursor && aligned > reuse) {
            wait = Wait{.lane = lane, .target = aligned, .plan_tap = true};
        }
        // An exact tap the sibling already plans near the divergence serves instead, unless
        // prefilling the tokens between it and the new tap costs more than the split. (On the grid
        // every tap is realized at a chunk boundary, so the grid boundary is the only one.)
        for (std::size_t tap = grid ? state.taps.size() : state.next_tap; tap < state.taps.size(); ++tap) {
            const pc::PlannedTap& planned = state.taps[tap];
            if (planned.position > shared) { break; }
            if (planned.placement != pc::TapPlacement::Exact ||
                planned.position <= prefill.cursor || planned.position <= reuse) {
                continue;
            }
            if (planned.position >= aligned ||
                cost.prefill_seconds(planned.position, aligned - planned.position) <=
                    cost.chunk_seconds) {
                wait = Wait{.lane = lane, .target = planned.position, .plan_tap = false};
            }
        }
        if (wait && !inside_exclusion(wait->target, state.exclusions) &&
            wait->target > state.last_capture) {
            // Waiting saves this request's prefill of the shared tokens; a new tap costs the
            // sibling one split. The sibling's remaining prefill to the snapshot is the wait,
            // doubled because decode rounds of other lanes interleave with it.
            // On the grid the tap splits nothing: the sibling's prefill ends a chunk there anyway.
            const double saved = cost.prefill_seconds(reuse, wait->target - reuse);
            const double predicted =
                2.0 * cost.prefill_seconds(prefill.cursor, wait->target - prefill.cursor);
            if (saved > (wait->plan_tap && !grid ? cost.chunk_seconds : 0.0) &&
                predicted <= hybrid_coalesce_wait_seconds_) {
                consider(*wait);
                continue;
            }
        }
        // A snapshot the sibling captured inside the shared prefix but has not published yet (its
        // block or its MTP backend page is incomplete) publishes within the sibling's next chunk.
        for (const HybridPendingTap& tap : state.pending) {
            if (tap.frontier > reuse && tap.frontier <= shared) {
                consider(Wait{.lane = lane, .target = tap.frontier, .plan_tap = false});
            }
        }
    }
    if (!best) { return false; }
    // The snapshot the waiting request resumes from is where two conversations diverge: it is
    // published as a boundary, so neither lineage supersedes it.
    HybridLaneState& state = hybrid_lanes_[best->lane];
    const auto first       = state.taps.begin() + static_cast<std::ptrdiff_t>(state.next_tap);
    const auto at = std::upper_bound(first, state.taps.end(), best->target,
                                     [](std::uint32_t position, const pc::PlannedTap& planned) {
                                         return position < planned.position;
                                     });
    if (at != first && std::prev(at)->position == best->target &&
        std::prev(at)->placement == pc::TapPlacement::Exact) {
        std::prev(at)->boundary = true;
    } else if (best->plan_tap) {
        state.taps.insert(at, pc::PlannedTap{.position  = best->target,
                                             .placement = pc::TapPlacement::Exact,
                                             .boundary  = true});
    }
    for (HybridPendingTap& tap : state.pending) {
        if (tap.frontier == best->target) { tap.boundary = true; }
    }
    return true;
}

bool ProgramImpl::hybrid_make_room(std::uint32_t text_pages, std::uint32_t backend_pages) {
    const DeviceKVPagePool& text_pool = text_kv_pages->physical_pool();
    const DeviceKVPagePool* backend_pool =
        backend_kv_pages ? &backend_kv_pages->physical_pool() : nullptr;
    while (text_pool.available_pages() < text_pages ||
           (backend_pool != nullptr && backend_pool->available_pages() < backend_pages)) {
        if (!hybrid_) { return false; }
        if (hybrid_->index().evict_device_blocks(1) != 0) { continue; }
        // Waiting helps only while a transfer alone holds a block (a landed Host write or prefetch leaves it
        // evictable), and then only for the oldest such transfer: another lane's restore lands blocks that lane
        // maps, and waiting for its gigabytes stalled every lane for nothing.
        if (!hybrid_->settle_oldest_transfer()) { return false; }
    }
    return true;
}

BindingReservation
ProgramImpl::start_hybrid_binding(const RequestBasePlan& base, std::uint32_t lane,
                                  const SourceCandidate& candidate, ResumeState* resume,
                                  ExecutionUnitKind resume_kind, std::uint32_t resume_tokens) {
    if (!candidate.hybrid || !base.impl_ || !base.impl_->prompt) {
        throw std::logic_error("binding requires a prefix cache source");
    }
    if (!hybrid_ && candidate.hybrid->reuse_frontier != 0) {
        throw std::logic_error("a reusing source requires the prefix cache");
    }
    if (hybrid_) { hybrid_->poll(); }
    // A resumed request binds as its own plan is keyed (hybrid_sources).
    const std::shared_ptr<const RequestBasePlanImpl> keyed = keyed_base(base.impl_, resume);
    const PreparedPromptData& prompt = *keyed->prompt;
    const HybridQuoteImpl& quote     = *candidate.hybrid;
    const std::uint32_t reuse        = quote.reuse_frontier;
    const std::uint32_t full         = reuse / kBlock;
    const std::uint32_t tail         = reuse % kBlock;
    // A paused request resumes over its whole ledger (hybrid_sources).
    const std::span<const TokenId> history =
        resume && resume_ledger(*resume).size() > prompt.token_ids.size() ? resume_ledger(*resume)
                                                                         : std::span<const TokenId>(prompt.token_ids);
    const auto n = static_cast<std::uint32_t>(history.size());
    if (reuse >= n || (resume && reuse > resume->frontier()) || !ablation_source_allowed(keyed_gate(*keyed, resume), reuse) ||
        !short_source_allowed(prompt, reuse)) {
        return {.source_valid = false};
    }
    pc::PrefixCacheIndex* const cache = hybrid_ ? &hybrid_->index() : nullptr;

    // The quote may have gone stale since it was made; the Engine then tries its next source.
    std::vector<pc::NodeRef> path;
    pc::SnapshotView snapshot;
    std::uint64_t path_hash = pc::kRootLookupHash;
    if (reuse != 0) {
        if (!cache->valid(quote.snapshot)) { return {.source_valid = false}; }
        snapshot = cache->snapshot(quote.snapshot);
        const HistoryKeys keys = history_keys(
            prompt, history,
            trailing_extra_key(prompt, prompt.vision_items.empty() ? std::vector<VisionTokenRange>{}
                                                                   : vision_ranges(prompt)));
        pc::MatchResult match = cache->match(keys.tokens, keys.hashes, keys.extras, n);
        const auto filling = [&] {
            return std::any_of(match.path.begin(), match.path.begin() + std::min<std::size_t>(full, match.path.size()),
                               [&](pc::NodeRef node) { return cache->node(node).device == pc::CopyState::Filling; });
        };
        if (hybrid_->prefetch_landing() && filling()) {
            // A waiting request's prefetch (§6.6) is copying blocks this source stands on while it
            // waited for room: they land within a batch's copy time, and a stale source here would
            // send the request to a root start.
            hybrid_->settle_prefetch();
            match = cache->match(keys.tokens, keys.hashes, keys.extras, n);
        }
        if (snapshot.frontier != reuse || match.path.size() < full ||
            (full != 0 ? !(snapshot.anchor == match.path[full - 1U]) : snapshot.anchor.valid())) {
            return {.source_valid = false};
        }
        path.assign(match.path.begin(), match.path.begin() + full);
        if (full != 0) { path_hash = keys.hashes[full - 1U]; }
        for (const pc::NodeRef node : path) {
            const pc::NodeView view = cache->node(node);
            if (view.device != pc::CopyState::Absent && view.device != pc::CopyState::Resident) {
                return {.source_valid = false};
            }
            // Only on the SSD tier: the quote promotes it first (§5.7); evicted again since, it is stale.
            if (view.device == pc::CopyState::Absent && view.host != pc::CopyState::Resident) {
                return {.source_valid = false};
            }
        }
        const bool image_above = snapshot.device_slot != pc::kNoId || snapshot.host == pc::CopyState::Resident;
        const bool tail_above  = tail == 0 || snapshot.tail_device_copy == pc::CopyState::Resident ||
                                snapshot.host == pc::CopyState::Resident;
        if (!image_above || !tail_above) { return {.source_valid = false}; }
    }

    ContextTransaction transaction;
    transaction.kind             = ContextOperationKind::Bind;
    transaction.lane             = lane;
    transaction.epoch            = lane_epochs[lane];
    transaction.base             = keyed;
    transaction.resume           = resume;
    transaction.reuse_frontier   = reuse;
    transaction.backend_frontier = backend_kv_cache() ? hybrid_backend_frontier(reuse) : 0U;
    auto& binding                = transaction.hybrid.emplace();
    binding.quote                = candidate.hybrid;
    binding.path_hash            = path_hash;
    // Every way out before the transaction is the Program's (context_transaction_, below) unwinds it, a shortage
    // return as well as a throw. Armed before plan_binding_units, which sets the lane's request: a throw after it
    // would otherwise leave the lane Prefilling, refused by every later binding until a recovery swept it.
    ScopeRollback unwind([&]() noexcept {
        abort_hybrid_binding(transaction);
        // The state slot reserved below goes back here: the transaction is not the Program's yet, so abort_context
        // never sees it, and a staging failure (a vision encoder, an allocation, the prompt's copy) would otherwise
        // lose a slot for good until admission reported a state-slot shortage.
        if (transaction.reserved_state) {
            (void)state_store->release(*transaction.reserved_state);
            transaction.reserved_state.reset();
        }
        requests[lane] = {};
    });
    plan_binding_units(transaction, base, resume, resume_kind, resume_tokens);
    const UnitDemand& demand = transaction.reservation_demand;

    std::vector<pc::NodeRef> host_only;
    for (const pc::NodeRef node : path) {
        if (cache->node(node).device == pc::CopyState::Absent) { host_only.push_back(node); }
    }
    const bool tail_restore  = tail != 0 && snapshot.tail_device_copy != pc::CopyState::Resident;
    const bool image_restore = reuse != 0 && snapshot.device_slot == pc::kNoId;
    const auto restored = static_cast<std::uint32_t>(host_only.size()) + (tail_restore ? 1U : 0U);
    const auto growth   = [](std::uint32_t frontier, std::uint32_t target) {
        return kv_pages_for_frontier(std::max(frontier, target)) - kv_pages_for_frontier(frontier);
    };
    const std::uint32_t backend_reuse = transaction.backend_frontier;
    const std::uint32_t text_growth   = growth(reuse, demand.main_frontier);
    const std::uint32_t backend_growth =
        backend_kv_addresses ? growth(backend_reuse, demand.backend_frontier) : 0U;
    const std::uint32_t text_need = restored + text_growth + (tail != 0 ? 1U : 0U);
    const std::uint32_t backend_need =
        backend_kv_pages ? restored + backend_growth + (backend_reuse % kBlock != 0 ? 1U : 0U) : 0U;

    // The source is pinned while room is made, so eviction never takes a block it stands on.
    if (cache != nullptr) { cache->acquire_path(path); }
    binding.path = std::move(path);
    // The pages of the path's blocks already on the Device: pinned for this binding, so they are part of its footprint
    // in the pools beside the pages it adds (RX-1307).
    const auto held_blocks = static_cast<std::uint32_t>(binding.path.size() - host_only.size());
    if (reuse != 0) {
        cache->pin_snapshot(quote.snapshot);
        binding.snapshot_pinned = true;
    }
    {
        runtime::ContextResourceUsage shortage;
        // While another lane holds KV, a binding the pools cannot hold even with every evictable cached
        // Device block evicted and every transfer landed (hybrid_cache_room) makes no room: it would evict
        // the cache's Device copies (a waiting request's prefetched blocks among them) and wait for the
        // copies on every admission pass, and the Engine's reclaim would then evict the request's own
        // cached history for nothing. Without another lane every cached block can go, so the binding
        // makes room in any case.
        bool lane_resident = false;
        for (std::uint32_t other = 0; other < max_concurrency; ++other) {
            lane_resident = lane_resident || (other != lane && sequences[other].kv);
        }
        // This binding's path is pinned already: none of it counts.
        const std::uint64_t cache_room = hybrid_cache_room({}, true);
        const auto reachable = [&](const DeviceKVPagePool& pool, std::uint32_t need, std::uint64_t growth) {
            return static_cast<std::uint64_t>(need) <=
                   static_cast<std::uint64_t>(pool.available_pages()) + cache_room + growth;
        };
        const bool possible =
            !lane_resident ||
            (reachable(text_kv_pages->physical_pool(), text_need, kv_growable_pages()) &&
             (!backend_kv_pages || reachable(backend_kv_pages->physical_pool(), backend_need, 0U)));
        if (!possible || !hybrid_make_room(text_need, backend_need)) {
            const auto missing = [](std::uint32_t need, std::uint32_t available) {
                return need > available ? need - available : 0U;
            };
            shortage.main_kv_pages =
                missing(text_need, text_kv_pages->physical_pool().available_pages());
            if (backend_kv_pages) {
                shortage.backend_kv_pages =
                    missing(backend_need, backend_kv_pages->physical_pool().available_pages());
            }
        }
        if (shortage.main_kv_pages || shortage.backend_kv_pages) {
            unwind.run(); // before the pools' usage is read
            // Waiting helps only when the binding fits the pools at all.
            const auto usage = physical_usage();
            const bool capacity_possible =
                held_blocks + text_need <= usage.capacity.main_kv_pages &&
                (!backend_kv_pages || held_blocks + backend_need <= usage.capacity.backend_kv_pages);
            return {.capacity_possible = capacity_possible, .shortage = shortage, .reclaim_cache = possible};
        }
        transaction.reserved_state = state_store->reserve_destination();
        if (!transaction.reserved_state) { return {.shortage = {.state_slots = 1}}; }
        // The request's prefill state is staged only now that the binding has its room: an attempt that reports
        // a shortage, which the Engine repeats on later admission passes, copies no prompt and encodes no image.
        // A resumed request brings its own (install_binding), so it stages none.
        if (!resume) {
            initialize_prefill(lane, reuse);
            // The Begin summary names the hybrid path the Engine admitted (initialize_prefill knows only
            // the legacy Checkpoint/Root pair).
            if (reuse != 0) { requests[lane].prefill->reuse = candidate.reuse_path; }
        } else if (offload) {
            // Offloaded experts: the replay's routes credit the cache from zero, as a prompt's do.
            offload->engine().clear_prompt_uses(lane);
        }
    }

    context_transaction_.emplace(std::move(transaction));
    unwind.dismiss();
    auto& tx = *context_transaction_;
    auto& hb = *tx.hybrid;
    try {
        // Host restores run on the restore stream while other lanes keep executing; the restored
        // pages become the cache's Device copies at once, so the forks below can share them. The
        // lane's Device work queues behind the copies when the binding completes (§6.5).
        if (restored != 0 || image_restore) {
            std::optional<DeviceKVPageReservation> text_pages =
                text_kv_pages->physical_pool().reserve(restored);
            std::optional<DeviceKVPageReservation> backend_pages;
            if (backend_kv_pages) {
                backend_pages = backend_kv_pages->physical_pool().reserve(restored);
            }
            if ((restored != 0 && !text_pages) ||
                (backend_kv_pages && restored != 0 && !backend_pages)) {
                throw std::logic_error("hybrid binding lost the room it made for its restore");
            }
            const std::uint64_t block_bytes = hybrid_->host_layout().block_payload_bytes;
            hb.restore_bytes =
                static_cast<std::uint64_t>(restored) * block_bytes +
                (image_restore ? static_cast<std::uint64_t>(hybrid_->host_layout().image_bytes)
                               : 0U);
            hybrid_->open_restore(device.stream);
            hb.restore_staged      = true;
            const auto destination = [&](std::uint32_t columns) {
                return materialize_destinations(*text_kv_pages, *text_pages, backend_kv_pages.get(),
                                                backend_pages ? &*backend_pages : nullptr, columns);
            };
            for (const pc::NodeRef node : host_only) {
                hybrid_->restore_block(node, destination(kBlock));
            }
            if (tail_restore) { hybrid_->restore_tail(quote.snapshot, destination(tail)); }
            if (image_restore) {
                hybrid_->restore_image(quote.snapshot,
                                       state_store->physical_slot(*tx.reserved_state));
                hb.state_restored = true;
            }
            hybrid_->submit_restore();
            ++tx.operations.state_restores;
        }

        // KV: cached full pages are shared; a partial tail is copied into a private page.
        const auto main = text_kv_addresses->create_inactive();
        if (!main) { throw std::logic_error("hybrid binding exhausted bounded KV descriptors"); }
        tx.reserved_kv = SequenceKVBundle{.text = *main};
        if (backend_kv_addresses) {
            const auto backend = backend_kv_addresses->create_inactive();
            if (!backend) {
                throw std::logic_error("hybrid binding exhausted backend descriptors");
            }
            tx.reserved_kv->backend = *backend;
        }
        const pc::SnapshotView landed =
            reuse != 0 ? cache->snapshot(quote.snapshot) : pc::SnapshotView{};
        const auto prepare = [&](KVAddressSpaceStore& addresses, KVAddressSpaceHandle address,
                                 std::uint32_t frontier, std::uint32_t growth_pages, bool backend,
                                 std::optional<KVPagePrefixForkReservation>& fork,
                                 std::optional<KVActivationReservation>& activation) {
            if (frontier == 0) {
                activation.emplace(addresses.prepare_activation(address, growth_pages,
                                                                static_cast<std::int32_t>(lane)));
                return;
            }
            const std::uint32_t full_pages   = frontier / kBlock;
            const std::uint32_t tail_columns = frontier % kBlock;
            std::vector<LogicalKVPageHandle> shared;
            shared.reserve(full_pages);
            for (std::uint32_t page = 0; page < full_pages; ++page) {
                const HybridBlockPages& block = hybrid_->block(cache->node(hb.path[page]).device_id);
                shared.push_back(backend ? *block.backend : block.text);
            }
            std::optional<LogicalKVPageHandle> tail_source;
            if (tail_columns != 0) {
                const HybridBlockPages& block =
                    full_pages < full ? hybrid_->block(cache->node(hb.path[full_pages]).device_id)
                                      : hybrid_->block(landed.tail_device);
                tail_source = backend ? *block.backend : block.text;
            }
            fork.emplace(addresses.prepare_page_prefix_fork(address, shared, tail_source,
                                                            tail_columns, growth_pages,
                                                            static_cast<std::int32_t>(lane)));
        };
        prepare(*text_kv_addresses, tx.reserved_kv->text, reuse, text_growth, false, hb.text_fork,
                tx.text_activation);
        if (tx.reserved_kv->backend) {
            prepare(*backend_kv_addresses, *tx.reserved_kv->backend, backend_reuse, backend_growth,
                    true, hb.backend_fork, tx.backend_activation);
        }
        requests[lane].lifecycle = Lifecycle::Binding;
        return {.reserved = true};
    } catch (...) {
        abort_context();
        throw;
    }
}

void ProgramImpl::abort_hybrid_binding(ContextTransaction& tx) noexcept {
    if (!hybrid_ || !tx.hybrid) { return; }
    auto& hb = *tx.hybrid;
    try {
        // The forks first: they pin their shared pages as sources, among them the restore's
        // destinations, and the cache cannot drop a source-pinned page's last reference (2026-11-14:
        // an Engine stopping during a resume's Host restore terminated here). A fork's own tail page
        // is no restore destination.
        hb.text_fork.reset();
        hb.backend_fork.reset();
        // A submitted restore may still be writing the reserved state slot and the destination
        // pages; it returns every destination once its copies are done.
        if (hb.restore_staged) {
            hybrid_->abort_restore();
            hb.restore_staged = false;
        }
        // A restore that landed for a binding the lane never adopted (a later step of complete_hybrid_binding
        // failed): its batch keeps its own pages and pins until it lands, but its copies may still be writing the
        // reserved state slot, which the abort releases next.
        if (hb.landed_ticket != 0 && !tx.adopted) {
            const std::span<const cudaEvent_t> layers = hybrid_->restore_layer_events(hb.landed_ticket);
            if (!layers.empty()) { (void)cudaEventSynchronize(layers.back()); }
        }
        hb.landed_ticket            = 0;
        pc::PrefixCacheIndex& index = hybrid_->index();
        if (hb.snapshot_pinned && index.valid(hb.quote->snapshot)) {
            index.unpin_snapshot(hb.quote->snapshot);
        }
        hb.snapshot_pinned = false;
        if (!hb.path.empty()) { index.release_path(hb.path); }
        hb.path.clear();
    } catch (...) { std::terminate(); }
}

void ProgramImpl::complete_hybrid_binding(ContextTransaction& tx, ContextProgress& out) {
    auto& hb                         = *tx.hybrid;
    const HybridQuoteImpl& quote     = *hb.quote;
    const std::uint32_t lane         = tx.lane;
    const std::uint32_t reuse        = quote.reuse_frontier;
    const RequestBasePlanImpl& base  = *tx.base;
    const PreparedPromptData& prompt = *base.prompt;
    const auto n                     = static_cast<std::uint32_t>(prompt.token_ids.size());

    // A Host restore does not hold the binding: the lane's Device work queues behind its prelude
    // now and each layer of the first prefill pass behind that layer's copies (§6.5).
    std::uint64_t ticket = 0;
    if (hb.restore_staged) {
        ticket            = hybrid_->land_restore(device.stream);
        hb.restore_staged = false;
        hb.landed_ticket  = ticket;
    }
    const auto commit = [&](KVAddressSpaceStore& addresses, LogicalKVPageStore& pages,
                            std::optional<KVPagePrefixForkReservation>& fork,
                            std::optional<KVActivationReservation>& activation) {
        if (fork) {
            if (fork->needs_tail_copy()) {
                pages.physical_pool().copy_page(addresses.page_prefix_fork_tail_source(*fork),
                                                addresses.page_prefix_fork_tail_destination(*fork),
                                                device.stream);
                ++tx.operations.partial_tail_cow_pages;
            }
            addresses.commit_page_prefix_fork(std::move(*fork), device.stream);
            fork.reset();
        } else if (activation) {
            addresses.commit_activation(std::move(*activation), device.stream);
            activation.reset();
        }
    };
    commit(*text_kv_addresses, *text_kv_pages, hb.text_fork, tx.text_activation);
    if (tx.reserved_kv->backend) {
        commit(*backend_kv_addresses, *backend_kv_pages, hb.backend_fork, tx.backend_activation);
    }
    auto history     = std::make_shared<KVHistory>();
    history->text    = tx.reserved_kv->text;
    history->backend = tx.reserved_kv->backend;
    history->owner   = this;
    tx.reserved_kv.reset();
    // From here an abort releases the lane's state and KV.
    tx.adopted                   = true;
    SequenceState& state         = sequences[lane];
    state.kv                     = history;
    // The lane's release waits for the restore that still writes its state slot and pages, whatever fails below (IC-D275).
    hybrid_lanes_[lane].restore_ticket = ticket;
    const StateImageHandle image = *tx.reserved_state;
    tx.reserved_state.reset();
    state.state = ActiveStateBinding{.read = image, .write = image};
    if (reuse == 0) {
        state_store->activate_reset(image, device.stream);
    } else if (hb.state_restored) {
        state_store->activate_copied(image);
    } else {
        state_images->copy_slot(state_store->physical_slot(hybrid_->image(quote.snapshot)),
                                state_store->physical_slot(image), device.stream);
        state_store->activate_copied(image);
        ++tx.operations.state_forks;
    }
    install_binding(tx);
    // The snapshot image's continuation hidden belongs to the snapshot, not to a committed tail.
    // A resume's Replay bridges MTP from it: every snapshot image holds the target hidden of the
    // column before its frontier, as the lane that published it did.
    state.tail_hidden_valid = tx.resume != nullptr && reuse != 0;
    if (!hybrid_) {
        // Without a prefix cache the lane publishes nothing.
        out.sequence  = sequence_handle(lane);
        out.replaying = requests[lane].lifecycle == Lifecycle::Replaying;
        return;
    }
    pc::PrefixCacheIndex& index = hybrid_->index();

    // Taps are planned over the prompt the lane prefills, past its reuse frontier.
    const std::vector<VisionTokenRange> ranges = vision_ranges(prompt);
    const bool publish = base.summary.publish_continuation && prompt.identity.reusable;
    std::vector<pc::TapExclusion> exclusions;
    exclusions.reserve(ranges.size());
    for (const VisionTokenRange& range : ranges) {
        exclusions.push_back(pc::media_exclusion(range.begin, range.end));
    }
    // A paused prefill plans its taps over the prompt it has still to prefill: its Replay up to the
    // paused frontier publishes blocks only, and a request paused again within the prompt resumes from
    // its pause snapshot or the taps past it. A paused generation has no prompt left.
    const std::uint32_t paused_at =
        tx.resume ? std::max(reuse, tx.resume->frontier()) : reuse;
    std::vector<pc::PlannedTap> taps;
    if (publish && paused_at < n) {
        // A request that resumed from its latest reply's endpoint (at or past where that reply's
        // generated ids begin) proves the reply came back token for token (agent loops, preserved
        // reasoning): its own endpoint will serve the next turn, so the generation opener is not worth
        // the prefill split an exact tap costs. Otherwise the history is re-rendered (reasoning
        // stripped, or an empty reasoning, whose rendered "\n\n" is one token the model did not generate) and
        // the next turn diverges at the opener. An endpoint
        // older than the latest reply proves nothing: without its opener tap each turn of such a
        // run would fall back further (2026-11-14).
        std::vector<pc::TapHint> hints = prompt.tap_hints.hints;
        const bool latest_reply_echoed =
            prompt.reply_frontiers.empty() || reuse >= prompt.reply_frontiers.back();
        if (reuse != 0 && latest_reply_echoed &&
            index.snapshot(quote.snapshot).kind == pc::SnapshotKind::Endpoint) {
            // An API's automatic marker keeps its tap a few tokens before: inside the pass (the pair window) it costs
            // nothing measurable on the 27B (hybrid-prefix-cache-spec §7.1).
            std::erase_if(hints, [](const pc::TapHint& hint) {
                return hint.kind == pc::TapHintKind::GenerationOpener;
            });
        }
        const std::array<std::uint32_t, 1> existing{paused_at};
        taps = pc::plan_taps(n, paused_at, hints,
                             paused_at != 0 ? std::span<const std::uint32_t>(existing)
                                            : std::span<const std::uint32_t>(),
                             exclusions, hybrid_->taps());
    }
    // A marked prompt (a cut one, another loop depth) takes no snapshot inside its first block (short_source_allowed).
    if (prompt.marked()) {
        std::erase_if(taps, [](const pc::PlannedTap& tap) { return tap.position < kBlock; });
    }
    const std::uint32_t full    = reuse / kBlock;
    HybridLaneState& lane_state = hybrid_lanes_[lane];
    lane_state                  = HybridLaneState{};
    lane_state.marked           = prompt.marked();
    lane_state.taps.swap(taps);
    lane_state.exclusions.swap(exclusions);
    lane_state.prompt_extras = prompt.block_extras;
    lane_state.path.swap(hb.path);
    lane_state.active           = true;
    lane_state.publish          = publish;
    lane_state.publish_endpoint = base.summary.publish_endpoint;
    lane_state.background       = base.background;
    lane_state.path_hash        = full == 0 ? pc::kRootLookupHash : hb.path_hash;
    lane_state.trailing_extra   = trailing_extra_key(prompt, ranges);
    lane_state.deepest_snapshot = reuse;
    lane_state.prompt_tokens    = n;
    lane_state.resume_snapshot  = reuse != 0 ? quote.snapshot : pc::SnapshotRef{};
    lane_state.resume_frontier  = reuse;
    lane_state.source_snapshot  = lane_state.resume_snapshot;
    lane_state.latest_snapshot  = lane_state.resume_snapshot;
    lane_state.latest_frontier  = reuse;
    lane_state.last_capture     = reuse;
    lane_state.restore_ticket   = ticket;
    lane_state.restore_layers_pending = ticket != 0;
    lane_state.saves            = hybrid_saves_;
    if (tx.resume != nullptr) { static_cast<HybridPublished&>(lane_state) = std::move(tx.resume->impl_->published); }
    if (execution_schedule.grid_cache) { lane_state.publish_frontier = reuse; }

    HybridCacheCounters& counters = hybrid_->counters();
    ++counters.admissions;
    if (reuse != 0) {
        // A resume is the request admitted before, recovering: no GDSF frequency.
        index.note_hit(quote.snapshot, tx.resume == nullptr, base.summary.publish_endpoint && !base.background);
        ++counters.snapshot_hits;
        counters.reused_tokens += reuse;
        index.unpin_snapshot(quote.snapshot);
        hb.snapshot_pinned = false;
        // The lane resumes its own conversation now: a hold for its next turn has served. The idle pass is no client: one that
        // yields leaves nothing in the hold's place (hybrid-prefix-cache-spec §9.7).
        if (!base.background && std::erase_if(hybrid_tool_holds_, [&](const HybridToolHold& hold) {
                return std::find(hold.sources.begin(), hold.sources.end(), quote.snapshot) !=
                       hold.sources.end();
            }) != 0) {
            hybrid_tool_holds_changed_ = true;
        }
    }
    out.sequence  = sequence_handle(lane);
    out.replaying = requests[lane].lifecycle == Lifecycle::Replaying;
}

// ---- publication -------------------------------------------------------------------------------

void ProgramImpl::hybrid_publish_blocks(SequenceState& sequence) {
    if (!hybrid_ || sequence.lane >= max_concurrency) { return; }
    HybridLaneState& lane = hybrid_lanes_[sequence.lane];
    if (!lane.active || !lane.publish || !sequence.kv) { return; }
    hybrid_->poll();
    std::uint32_t frontier = sequence.text_kv_valid;
    // Every enabled pool must hold the whole block. The DFlash2 draft ring is StateImage content,
    // not block content, so it does not bound block publication.
    if (sequence.kv->backend) { frontier = std::min(frontier, backend_kv_valid(sequence)); }
    frontier =
        std::min<std::uint32_t>(frontier, static_cast<std::uint32_t>(sequence.ledger.size()));
    frontier                 = std::min(frontier, lane.publish_frontier);
    const std::uint32_t full = frontier / kBlock;
    // Blocks another sequence computed beside this one: the lane reads the cached pages from here on and gives its own back.
    // Kept, each such block held two pages for as long as both were mapped, and the longer request met the end of the pool
    // below its context.
    std::vector<LogicalKVPageHandle> shared, shared_backend;
    std::uint32_t shared_first = 0;
    const auto share           = [&] {
        if (shared.empty()) { return; }
        text_kv_addresses->share_pages(sequence.kv->text, shared_first, shared, device.stream);
        if (!shared_backend.empty()) {
            backend_kv_addresses->share_pages(*sequence.kv->backend, shared_first, shared_backend, device.stream);
        }
        shared.clear();
        shared_backend.clear();
    };
    while (lane.path.size() < full) {
        const auto block = static_cast<std::uint32_t>(lane.path.size());
        const std::span<const TokenId> tokens(
            sequence.ledger.data() + static_cast<std::size_t>(block) * kBlock, kBlock);
        const std::uint64_t extra =
            block < lane.prompt_extras.size() ? lane.prompt_extras[block] : lane.trailing_extra;
        const std::uint64_t hash = pc::block_lookup_hash(lane.path_hash, tokens, extra);
        HybridBlockPages pages{.text = text_kv_addresses->logical_page(sequence.kv->text, block)};
        if (sequence.kv->backend) {
            pages.backend = backend_kv_addresses->logical_page(*sequence.kv->backend, block);
        }
        const pc::NodeRef parent      = lane.path.empty() ? pc::NodeRef{} : lane.path.back();
        const pc::InsertResult result = hybrid_->insert_block(parent, hash, tokens, extra, pages);
        lane.path.push_back(result.node);
        if (result.device_attached) { lane.owned.push_back(result.node); }
        lane.path_hash = hash;
        bool shares = false;
        if (const pc::NodeView node = hybrid_->index().node(result.node);
            !result.device_attached && node.device == pc::CopyState::Resident) {
            const HybridBlockPages cached = hybrid_->block(node.device_id);
            shares = cached.backend.has_value() == sequence.kv->backend.has_value() &&
                     text_kv_addresses->can_share_page(sequence.kv->text, block, cached.text) &&
                     (!cached.backend || backend_kv_addresses->can_share_page(*sequence.kv->backend, block, *cached.backend));
            if (shares) {
                if (shared.empty()) { shared_first = block; }
                shared.push_back(cached.text);
                if (cached.backend) { shared_backend.push_back(*cached.backend); }
            }
        }
        if (!shares) { share(); }
    }
    share();
    if (!lane.pending.empty()) { hybrid_publish_pending(sequence, false); }
}

std::optional<std::uint32_t> ProgramImpl::hybrid_copy_tail(const HybridBlockPages& source,
                                                           std::uint32_t columns) {
    const bool backend_pool = backend_kv_pages != nullptr;
    if (!hybrid_make_room(1U, backend_pool ? 1U : 0U)) { return std::nullopt; }
    std::optional<DeviceKVPageReservation> text_reservation =
        text_kv_pages->physical_pool().reserve(1U);
    std::optional<DeviceKVPageReservation> backend_reservation;
    if (!text_reservation) { return std::nullopt; }
    if (backend_pool) {
        backend_reservation = backend_kv_pages->physical_pool().reserve(1U);
        if (!backend_reservation) { return std::nullopt; }
    }
    LogicalKVPageStore* const backend = backend_pool ? backend_kv_pages.get() : nullptr;
    DeviceKVPageReservation* const backend_held = backend_reservation ? &*backend_reservation : nullptr;
    const HybridBlockPages copy = materialize_destinations(*text_kv_pages, *text_reservation, backend, backend_held, columns);
    try {
        // Each tail owns its bundle, so evicting any cache entry returns exactly one page per pool.
        text_kv_pages->physical_pool().copy_page(text_kv_pages->physical(source.text),
                                                 text_kv_pages->physical(copy.text), device.stream);
        if (backend_pool) {
            backend_kv_pages->physical_pool().copy_page(backend_kv_pages->physical(*source.backend),
                                                        backend_kv_pages->physical(*copy.backend),
                                                        device.stream);
        }
    } catch (...) {
        // A copy that could not be enqueued (a failed device): the destinations go back, behind what was.
        (void)cudaStreamSynchronize(device.stream);
        abort_destinations(copy, *text_kv_pages, *text_reservation, backend, backend_held);
        throw;
    }
    return hybrid_->register_tail_copy(copy, columns);
}

void ProgramImpl::hybrid_publish_pending(SequenceState& sequence, bool finishing) {
    HybridLaneState& lane         = hybrid_lanes_[sequence.lane];
    pc::PrefixCacheIndex& index   = hybrid_->index();
    HybridCacheCounters& counters = hybrid_->counters();
    // A tap taken off the pending list holds its staging slot and image below until the publication takes the slot
    // and the snapshot (or a release) the image: a dropped tap needs only its supersession undone.
    const auto drop = [&](const HybridPendingTap& tap) {
        hybrid_undo_supersession(lane, tap.superseded);
        ++counters.taps_skipped;
    };
    while (!lane.pending.empty()) {
        const HybridPendingTap tap  = lane.pending.front();
        const std::uint32_t full    = tap.frontier / kBlock;
        const std::uint32_t tail    = tap.frontier % kBlock;
        const bool anchored         = lane.path.size() >= full;
        const bool tail_block_ready = tail == 0 || lane.path.size() > full;
        std::optional<HybridBlockPages> tail_source;
        const auto own_page = [&] {
            HybridBlockPages own{.text = text_kv_addresses->logical_page(sequence.kv->text, full)};
            if (sequence.kv->backend) {
                own.backend = backend_kv_addresses->logical_page(*sequence.kv->backend, full);
            }
            return own;
        };
        if (anchored && tail != 0) {
            if (tail_block_ready) {
                // A node whose Device copy another sequence's restore is still filling has no readable page yet
                // (nothing orders this stream behind that copy). The lane then kept its own page, which holds the
                // same tokens and was written on this stream.
                const pc::NodeView node = index.node(lane.path[full]);
                tail_source = node.device == pc::CopyState::Resident ? hybrid_->block(node.device_id) : own_page();
            } else if (finishing && sequence.kv && sequence.text_kv_valid >= tap.frontier &&
                       (!sequence.kv->backend ||
                        backend_kv_valid(sequence) >= hybrid_backend_frontier(tap.frontier))) {
                // The finishing lane's own partial page holds the tail; it is copied before the
                // lane releases it.
                tail_source = own_page();
            }
        }
        // A marked lane's snapshot inside its first block would be keyed by its tokens alone (short_source_allowed).
        const bool publishable = anchored && (tail == 0 || tail_source) && (!lane.marked || full != 0);
        if (!publishable && !finishing) { return; }
        lane.pending.erase(lane.pending.begin());
        StateSlotHold image(*state_store, tap.image);
        pc::DeviceSlotHold slot(index, tap.slot);
        if (!publishable) {
            drop(tap);
            continue;
        }
        std::optional<std::uint32_t> tail_id;
        if (tail != 0) {
            try {
                tail_id = hybrid_copy_tail(*tail_source, tail);
            } catch (...) {
                drop(tap);
                throw;
            }
            if (!tail_id) {
                drop(tap);
                continue;
            }
        }
        const pc::NodeRef anchor = full == 0 ? pc::NodeRef{} : lane.path[full - 1U];
        const std::span<const TokenId> tail_tokens(
            sequence.ledger.data() + static_cast<std::size_t>(full) * kBlock, tail);
        // publish_snapshot consumes the staging slot and the tail id on every outcome, a throw included (nothing
        // between the tail's copy and the call can throw).
        const std::uint64_t evicted = counters.evicted_blocks;
        pc::PublishResult published;
        try {
            published = index.publish_snapshot(anchor, tap.frontier, tail_tokens, tail_id, slot.release(),
                                               tap.boundary ? pc::SnapshotKind::Boundary : pc::SnapshotKind::Tap,
                                               std::nullopt, /*adopt=*/true);
        } catch (...) {
            drop(tap);
            throw;
        }
        if (!published.created) {
            // The tail copy came back through release_device_block, which counts evictions: it was none.
            counters.evicted_blocks = evicted;
            ++counters.taps_skipped;
            if (!published.snapshot.valid()) {
                // A full snapshot table: the superseded snapshots stay the lineage's resume point.
                image.reset();
                hybrid_undo_supersession(lane, tap.superseded);
                continue;
            }
            // An identical snapshot serves the lineage. One that had lost its Device image took this tap's
            // staging slot, so the image is its own now (a resume from it then needs no Host restore);
            // otherwise the copy goes.
            if (published.device_adopted) {
                hybrid_->attach_image(published.snapshot, image.get());
                (void)image.release();
            } else {
                image.reset();
            }
            // It is the lineage's snapshot at this frontier as one the lane created would be, so a deeper
            // one supersedes it; the lane did not create it, so a withdrawal leaves it.
            lane.deepest_snapshot = std::max(lane.deepest_snapshot, tap.frontier);
            if (tap.frontier >= lane.latest_frontier) {
                lane.latest_snapshot = published.snapshot;
                lane.latest_frontier = tap.frontier;
            }
            if (!tap.boundary) {
                hybrid_supersede_tap(lane, tap.frontier);
                lane.tap_snapshot = published.snapshot;
                lane.tap_frontier = tap.frontier;
            }
            continue;
        }
        hybrid_->attach_image(published.snapshot, image.get());
        (void)image.release();
        lane.created.push_back(published.snapshot);
        lane.deepest_snapshot = std::max(lane.deepest_snapshot, tap.frontier);
        if (tap.frontier >= lane.latest_frontier) {
            lane.latest_snapshot = published.snapshot;
            lane.latest_frontier = tap.frontier;
        }
        ++counters.taps_created;
        if (!tap.boundary) {
            // A previous tap still pending when this one was captured is superseded here, before
            // the Host write below can take its slabs.
            hybrid_supersede_tap(lane, tap.frontier);
            lane.tap_snapshot = published.snapshot;
            lane.tap_frontier = tap.frontier;
        }
        const bool written = hybrid_->start_snapshot_host_write(published.snapshot, device.stream, device.transfer_stream);
        if (lane.background) { hybrid_keep_pass_source(lane, sequence, published.snapshot, written); }
        // Continuous write-through: the blocks up to this tap are now reachable from a snapshot, so they go to the
        // Host tier as the prefill passes them (about 34 MB a 1,024-token chunk on the 27B's INT8 KV, behind the
        // chunk on the transfer stream) and not in one batch when the lane releases. A pause or a finish then
        // leaves only the blocks past the last tap to copy: the batch that pinned gigabytes of a paused lane's
        // pages, and that room-making had to wait for, is gone. Blocks past the tap stay unwritten until a deeper
        // snapshot reaches them (start_block_host_writes skips blocks no snapshot reaches).
        if (!lane.withdraw) {
            const std::size_t covered = std::min<std::size_t>(lane.path.size(), tap.frontier / kBlock);
            try {
                hybrid_->start_block_host_writes(std::span<const pc::NodeRef>(lane.path.data(), covered), device.stream,
                                                 device.transfer_stream);
            } catch (...) {} // as at release: a refused or failed write leaves the blocks for the release's batch
        }
    }
}

void ProgramImpl::hybrid_keep_pass_source(HybridLaneState& lane, SequenceState& sequence, pc::SnapshotRef snapshot, bool written) {
    pc::PrefixCacheIndex& index = hybrid_->index();
    if (lane.resume_snapshot.valid()) {
        if (!written && hybrid_->host_tier()) {
            // It gives way only where the pass's own snapshot finds no room.
            (void)hybrid_supersede_resume(lane, lane.deepest_snapshot, sequence.ledger);
            (void)hybrid_->start_snapshot_host_write(snapshot, device.stream, device.transfer_stream);
            return;
        }
        lane.pass_source = std::exchange(lane.resume_snapshot, pc::SnapshotRef{});
    }
    if (!lane.pass_source.valid() || !index.valid(lane.pass_source)) { return; }
    if (!written && hybrid_->host_tier()) { // a later snapshot of the pass: likewise
        const bool changed = index.supersede(lane.pass_source);
        if (hybrid_->start_snapshot_host_write(snapshot, device.stream, device.transfer_stream)) {
            lane.pass_source = {};
            return;
        }
        if (changed && index.valid(lane.pass_source)) { index.unsupersede(lane.pass_source); }
    }
    // The pass's latest snapshot keeps it: an earlier one is superseded by this one.
    if (index.valid(lane.pass_source)) { index.keep_behind(snapshot, lane.pass_source, true); }
}

bool ProgramImpl::hybrid_capture_tap(SequenceState& sequence, std::uint32_t frontier,
                                     bool boundary, bool retry) {
    // A tap no prefill plan foresaw (a coalescing sibling's) may find the DFlash2 ring missing
    // positions YE-01 skipped: a snapshot always carries a whole ring, so the tap is passed over.
    if (frontier == 0 || frontier > sequence.text_kv_valid || !dflash_ring_whole(sequence, frontier)) {
        if (!retry) { ++hybrid_->counters().taps_skipped; }
        return false;
    }
    bool no_room = false;
    const std::optional<HybridPendingTap> reserved = hybrid_reserve_tap(sequence, frontier, boundary, retry, no_room);
    if (!reserved) { return no_room; }
    try {
        state_images->copy_slot(state_store->physical_slot(sequence.state.write),
                                state_store->physical_slot(reserved->image), device.stream);
    } catch (...) {
        hybrid_release_reserved(sequence, *reserved);
        throw;
    }
    hybrid_publish_reserved(sequence, *reserved, retry);
    return false;
}

std::optional<HybridPendingTap> ProgramImpl::hybrid_reserve_tap(SequenceState& sequence, std::uint32_t frontier,
                                                                bool boundary, bool retry, bool& no_room) {
    HybridLaneState& lane         = hybrid_lanes_[sequence.lane];
    pc::PrefixCacheIndex& index   = hybrid_->index();
    HybridCacheCounters& counters = hybrid_->counters();
    no_room                       = true;
    // Superseded first so the slot can come from the lineage; undone if the tap is not taken. The idle pass's source gives way
    // only where the tap finds no slot otherwise (hybrid_keep_pass_source).
    const bool keeps_source = lane.background && hybrid_keeps_start();
    HybridSupersession superseded{
        .resume = keeps_source ? HybridSuperseded{} : hybrid_supersede_resume(lane, frontier, sequence.ledger),
        .tap    = hybrid_supersede_tap(lane, frontier),
    };
    const double claim = index.estimate_priority(lane.last_capture, frontier, frontier % kBlock != 0, lane.path);
    std::optional<std::uint32_t> slot = index.acquire_device_slot(claim);
    if (!slot && keeps_source) {
        superseded.resume = hybrid_supersede_resume(lane, frontier, sequence.ledger);
        slot              = index.acquire_device_slot(claim);
    }
    if (!slot) {
        hybrid_undo_supersession(lane, superseded);
        if (!retry) {
            ++counters.taps_skipped;
            ++counters.taps_skipped_no_slot;
        }
        return std::nullopt;
    }
    const std::optional<StateImageHandle> image = state_store->reserve_destination();
    if (!image) {
        index.release_device_slot(*slot);
        hybrid_undo_supersession(lane, superseded);
        if (!retry) { ++counters.taps_skipped; }
        return std::nullopt;
    }
    no_room = false;
    return HybridPendingTap{
        .frontier = frontier, .image = *image, .slot = *slot, .boundary = boundary, .superseded = superseded};
}

void ProgramImpl::hybrid_publish_reserved(SequenceState& sequence, const HybridPendingTap& reserved, bool retry) {
    HybridLaneState& lane = hybrid_lanes_[sequence.lane];
    try {
        state_store->publish_copied_snapshot(reserved.image);
        lane.pending.push_back(reserved);
    } catch (...) {
        hybrid_release_reserved(sequence, reserved);
        throw;
    }
    lane.last_capture = reserved.frontier;
    if (retry) { ++hybrid_->counters().taps_retried; }
    hybrid_publish_pending(sequence, false);
}

void ProgramImpl::hybrid_release_reserved(SequenceState& sequence, const HybridPendingTap& reserved) {
    (void)state_store->release(reserved.image);
    hybrid_->index().release_device_slot(reserved.slot);
    hybrid_undo_supersession(hybrid_lanes_[sequence.lane], reserved.superseded);
}

void ProgramImpl::hybrid_after_prefill_chunk(SequenceState& sequence, std::uint32_t cursor,
                                             std::uint32_t prompt_tokens) {
    if (!hybrid_ || sequence.lane >= max_concurrency) { return; }
    HybridLaneState& lane = hybrid_lanes_[sequence.lane];
    if (!lane.active || !lane.publish || cursor >= prompt_tokens) { return; }
    const std::optional<HybridTapDue> due = hybrid_tap_due(sequence, cursor, prompt_tokens);
    if (!due) { return; }
    const bool no_room = hybrid_capture_tap(sequence, cursor, due->boundary, due->retry_only);
    lane.tap_retry     = false;
    if (no_room) { hybrid_tap_no_room(sequence, *due); }
}

void ProgramImpl::hybrid_tap_no_room(SequenceState& sequence, const HybridTapDue& due) {
    HybridLaneState& lane = hybrid_lanes_[sequence.lane];
    lane.tap_retry        = due.last_flexible.has_value();
    if (due.last_flexible) { lane.next_tap = *due.last_flexible; }
}

std::optional<ProgramImpl::HybridTapDue> ProgramImpl::hybrid_tap_due(SequenceState& sequence, std::uint32_t cursor,
                                                                     std::uint32_t prompt_tokens, bool apply) {
    HybridLaneState& lane = hybrid_lanes_[sequence.lane];
    // Without free cache resume prefill splits only on the chunk grid, every tap is realized at a
    // grid boundary, and blocks publish up to the last one reached.
    const bool invariant = execution_schedule.grid_cache;
    const bool on_grid   = cursor % prefill_chunk == 0;
    if (invariant) {
        if (!on_grid) { return std::nullopt; }
        if (apply) {
            lane.publish_frontier = cursor;
            hybrid_publish_blocks(sequence);
        }
    }
    // The next chunk reaches the prompt end, so a flexible tap inside it is realized here.
    const bool final_chunk_next = prompt_tokens - cursor <= prefill_chunk;
    bool exact                  = false;
    bool flexible               = false;
    bool boundary               = false;
    // A flexible tap skipped for lack of room stays planned (next_tap points at it): this boundary may take it,
    // as a flexible tap may be realized at any boundary at or after its position. Kept planned, it also keeps
    // the DFlash2 ring whole for it (YE-01 projects from the earliest planned read on).
    const std::optional<std::size_t> pending = lane.tap_retry ? std::optional<std::size_t>(lane.next_tap) : std::nullopt;
    std::optional<std::size_t> last_flexible;
    bool fresh       = false; // a tap is due here for the first time
    std::size_t next = lane.next_tap;
    while (next < lane.taps.size()) {
        const pc::PlannedTap& tap = lane.taps[next];
        if (tap.placement == pc::TapPlacement::Exact && !invariant) {
            if (tap.position > cursor) { break; }
            exact    = exact || tap.position == cursor;
            fresh    = fresh || tap.position == cursor;
            boundary = boundary || (tap.position == cursor && tap.boundary);
        } else if (tap.position > cursor && !final_chunk_next) {
            break;
        } else {
            flexible      = true;
            last_flexible = next;
            fresh         = fresh || !pending || next != *pending;
            // On the grid a coalescing tap (VR-01) lands at its grid boundary and stays a boundary, so
            // the sibling's deeper taps do not supersede the snapshot the waiting request resumes from.
            boundary = boundary || (invariant && tap.boundary && tap.position == cursor);
        }
        ++next;
    }
    if (apply) { lane.next_tap = next; }
    if (!exact && !flexible) { return std::nullopt; }
    // A retried tap counts no second skip; one taken counts in taps_retried.
    const HybridTapDue due{.boundary = boundary, .retry_only = pending.has_value() && !fresh,
                           .last_flexible = last_flexible};
    if (inside_exclusion(cursor, lane.exclusions) || cursor <= lane.last_capture ||
        (!exact && cursor - lane.last_capture < pc::kMinimumTapSeparation)) {
        if (apply && !due.retry_only) { ++hybrid_->counters().taps_skipped; }
        // A retried tap waits for a boundary it may take.
        if (apply && pending) { hybrid_tap_no_room(sequence, due); }
        return std::nullopt;
    }
    return due;
}

std::uint32_t ProgramImpl::hybrid_wide_step_limit(std::uint32_t lane, std::uint32_t cursor,
                                                  std::uint32_t prompt_tokens,
                                                  std::uint32_t tokens) const {
    if (tokens <= prefill_chunk || !hybrid_ || lane >= max_concurrency) { return tokens; }
    const HybridLaneState& state = hybrid_lanes_[lane];
    if (!state.active || !state.publish) { return tokens; }
    for (std::size_t tap = state.next_tap; tap < state.taps.size(); ++tap) {
        const pc::PlannedTap& planned = state.taps[tap];
        // An exact tap splits a wide step where it splits a chunk-wide one.
        if (planned.placement == pc::TapPlacement::Exact) { continue; }
        // Later flexible taps are realized at this tap's boundary or after it.
        return flexible_tap_step_limit(cursor, prompt_tokens, prefill_chunk, planned.position,
                                       tokens);
    }
    return tokens;
}

bool ProgramImpl::hybrid_keeps_start() const noexcept {
    return hybrid_->host_tier() || hybrid_->index().free_device_slots() != 0;
}

HybridSuperseded ProgramImpl::hybrid_supersede_resume(HybridLaneState& lane,
                                                      std::uint32_t frontier,
                                                      std::span<const TokenId> ledger) {
    pc::PrefixCacheIndex& index = hybrid_->index();
    if (!lane.resume_snapshot.valid() || frontier <= lane.resume_frontier ||
        !index.valid(lane.resume_snapshot)) {
        return {};
    }
    HybridSuperseded out{.snapshot = lane.resume_snapshot, .frontier = lane.resume_frontier};
    // The lineage's tokens past its source, so the endpoints it went past are superseded too.
    const std::size_t end = std::min<std::size_t>(frontier, ledger.size());
    out.index_changed     = index.supersede(
        lane.resume_snapshot, end > lane.resume_frontier
                                  ? ledger.subspan(lane.resume_frontier, end - lane.resume_frontier)
                                  : std::span<const TokenId>{});
    lane.resume_snapshot = {};
    if (out.index_changed) { lane.superseded.push_back(out); }
    return out;
}

HybridSuperseded ProgramImpl::hybrid_supersede_tap(HybridLaneState& lane, std::uint32_t frontier) {
    pc::PrefixCacheIndex& index = hybrid_->index();
    if (!lane.tap_snapshot.valid() || frontier <= lane.tap_frontier ||
        !index.valid(lane.tap_snapshot)) {
        return {};
    }
    HybridSuperseded out{.snapshot = lane.tap_snapshot, .frontier = lane.tap_frontier};
    out.index_changed = index.supersede(lane.tap_snapshot);
    lane.tap_snapshot = {};
    if (out.index_changed) { lane.superseded.push_back(out); }
    return out;
}

void ProgramImpl::hybrid_undo_supersession(HybridLaneState& lane,
                                           const HybridSupersession& superseded) {
    pc::PrefixCacheIndex& index = hybrid_->index();
    const auto undo = [&](const HybridSuperseded& entry, pc::SnapshotRef& ref,
                          std::uint32_t& frontier) {
        // Gone already (evicted as a superseded snapshot), or the lineage has a deeper snapshot.
        if (!entry.snapshot.valid() || !index.valid(entry.snapshot) ||
            lane.deepest_snapshot > entry.frontier) {
            return;
        }
        if (entry.index_changed) { index.unsupersede(entry.snapshot); }
        if (!ref.valid()) {
            ref      = entry.snapshot;
            frontier = entry.frontier;
        }
    };
    undo(superseded.resume, lane.resume_snapshot, lane.resume_frontier);
    undo(superseded.tap, lane.tap_snapshot, lane.tap_frontier);
}

std::span<const cudaEvent_t> ProgramImpl::hybrid_take_restore_layers(std::uint32_t lane) {
    if (!hybrid_ || lane >= max_concurrency) { return {}; }
    HybridLaneState& state = hybrid_lanes_[lane];
    if (!std::exchange(state.restore_layers_pending, false)) { return {}; }
    return hybrid_->restore_layer_events(state.restore_ticket);
}

void ProgramImpl::hybrid_release_lane(std::uint32_t lane) noexcept {
    if (!hybrid_ || lane >= max_concurrency) { return; }
    HybridLaneState& state = hybrid_lanes_[lane];
    try {
        // The state slot the lane returns may still be a destination of its restore (a lane can
        // end before its first prefill pass waits for the copies), so later Device work waits
        // for whatever of the restore is still landing.
        if (state.restore_ticket != 0) {
            try {
                hybrid_->order_after_restore(state.restore_ticket, device.stream);
            } catch (const DeviceMemoryExhausted&) { // the host waits instead, and the Engine recovers (IC-D311)
                hybrid_release_error_ = std::current_exception();
                const std::span<const cudaEvent_t> layers = hybrid_->restore_layer_events(state.restore_ticket);
                if (!layers.empty()) { (void)cudaEventSynchronize(layers.back()); }
                (void)cudaGetLastError();
            }
        }
        pc::PrefixCacheIndex& index = hybrid_->index();
        for (const HybridPendingTap& tap : state.pending) {
            (void)state_store->release(tap.image);
            index.release_device_slot(tap.slot);
            hybrid_undo_supersession(state, tap.superseded);
        }
        state.pending.clear();
        if (state.active) {
            // The lane's blocks become evictable once its pins go: back them on the Host tier
            // first, in one batch, so eviction drops Device copies instead of losing nodes. A lane
            // whose logits went non-finite backs nothing: its blocks are withdrawn below.
            if (!state.withdraw) {
                try {
                    hybrid_->start_block_host_writes(state.path, device.stream, device.transfer_stream);
                } catch (...) {}
            }
            index.release_path(state.path);
        }
        if (state.withdraw) {
            try {
                hybrid_withdraw(state);
            } catch (const DeviceMemoryExhausted&) { hybrid_release_error_ = std::current_exception(); } // its recovery empties the cache
        } else if (!hybrid_withdrawal_.empty()) {
            // Entries an earlier withdrawal found pinned go once no lane pins them. The Host writes started above are in
            // flight over the blocks this lane shares with them, so they land first: else each request over that prefix
            // would leave the entries pending and lose its own snapshots with them. Another lane's withdrawal retried
            // here is not this lane's to finish (RX-1062): an allocation failing under host pressure leaves the index
            // whole (its removals allocate before they change anything) and the entries pending, retried at the next
            // release.
            try {
                hybrid_->drain();
                (void)index.withdraw(hybrid_withdrawal_);
            } catch (...) {}
        }
    } catch (...) { std::terminate(); }
    state = HybridLaneState{};
}

void ProgramImpl::hybrid_withdraw(HybridLaneState& lane) {
    // A snapshot's Host write (and a restore landing over the lane's blocks) pins what it reads.
    hybrid_->drain();
    hybrid_withdrawal_.nodes.insert(hybrid_withdrawal_.nodes.end(), lane.owned.begin(), lane.owned.end());
    hybrid_withdrawal_.snapshots.insert(hybrid_withdrawal_.snapshots.end(), lane.created.begin(),
                                        lane.created.end());
    const bool published = !lane.owned.empty() || !lane.created.empty();
    lane.owned.clear();
    lane.created.clear();
    pc::PrefixCacheIndex& index = hybrid_->index();
    (void)pc::withdraw_failed(index, hybrid_->ssd(), hybrid_withdrawal_);
    // What its captures superseded serves again (unsupersede is a no-op on one already restored).
    for (const HybridSuperseded& entry : lane.superseded) {
        if (entry.snapshot.valid() && index.valid(entry.snapshot)) { index.unsupersede(entry.snapshot); }
    }
    lane.superseded.clear();
    if (!published || hybrid_file_.empty()) { return; }
    // The next save rewrites the file without the withdrawn entries, and a file saved since the
    // lane's admission, which may hold them, goes now (a restart then starts cold).
    hybrid_saved_writes_ = ~std::uint64_t{0};
    if (hybrid_saves_ != lane.saves) {
        std::error_code ignored;
        std::filesystem::remove(hybrid_file_, ignored);
    }
}

void ProgramImpl::hybrid_finish_lane(SequenceState& sequence, bool endpoint,
                                     std::optional<std::uint32_t>* created) noexcept {
    if (!hybrid_ || sequence.lane >= max_concurrency) { return; }
    const pc::SnapshotRef published = hybrid_publish_endpoint(sequence, endpoint);
    const HybridLaneState& lane     = hybrid_lanes_[sequence.lane];
    hybrid_finished_sources_[0]     = published.valid() ? published : lane.latest_snapshot;
    hybrid_finished_sources_[1]     = lane.tap_snapshot;
    // A turn whose only state is its reply: a client that does not send the reply back as it was resumes where the turn began.
    if (!lane.tap_snapshot.valid() && published.valid()) { hybrid_finished_sources_[1] = hybrid_->index().kept_source(published); }
    // And the idle pass's own snapshot keeps what the pass started from.
    if (lane.background && !hybrid_finished_sources_[1].valid() && lane.pass_source.valid()) { hybrid_finished_sources_[1] = lane.pass_source; }
    hybrid_finished_from_ = lane.source_snapshot;
    if (created != nullptr && lane.publish) {
        // The prompt tokens past the resume frontier whose state this sequence's snapshots made
        // reusable (Anthropic's cache_creation_input_tokens).
        const std::uint32_t deepest = std::min(std::max(lane.deepest_snapshot, lane.deepest_paused), lane.prompt_tokens);
        const std::uint32_t reused  = lane.first_reuse.value_or(lane.resume_frontier);
        *created                    = deepest > reused ? deepest - reused : 0U;
    }
    hybrid_release_lane(sequence.lane);
}

pc::SnapshotRef ProgramImpl::hybrid_publish_endpoint(SequenceState& sequence, bool endpoint,
                                                     bool pausing) noexcept {
    pc::SnapshotRef out;
    if (!hybrid_ || sequence.lane >= max_concurrency) { return out; }
    HybridLaneState& lane_state = hybrid_lanes_[sequence.lane];
    try {
        if (lane_state.active && lane_state.publish && sequence.kv) {
            hybrid_publish_blocks(sequence);
            hybrid_publish_pending(sequence, true);
            const std::uint32_t frontier         = sequence.text_kv_valid;
            const std::uint32_t backend_frontier = hybrid_backend_frontier(frontier);
            // A lane that ends inside a prompt whose prefill skipped drafter positions (YE-01) publishes
            // nothing: its ring is not whole there.
            const bool backend_caught_up =
                (!sequence.kv->backend || backend_kv_valid(sequence) >= backend_frontier) &&
                (!is_masked_draft_backend(speculative_backend) ||
                 (sequence.dflash_context_frontier == frontier && dflash_ring_whole(sequence, frontier)));
            const std::uint32_t anchor_blocks = frontier / kBlock;
            // On the reproducible route only prefill-computed state on the chunk grid is reusable: a
            // lane that ends there (a prompt cancelled between chunks, the idle-time pass yielding to
            // a request, hybrid-prefix-cache-spec §7.9) leaves it as a tap; decode-computed state is
            // never published there.
            const bool grid_state = execution_schedule.grid_cache &&
                                    frontier <= lane_state.prompt_tokens &&
                                    frontier % prefill_chunk == 0;
            // Inside the prompt (a pause during prefill) the state is a tap's; past it, a generation's endpoint.
            const pc::SnapshotKind kind = execution_schedule.grid_cache || frontier <= lane_state.prompt_tokens
                                              ? pc::SnapshotKind::Tap
                                              : pc::SnapshotKind::Endpoint;
            // A pausing lane's snapshot is its resume point: without it the resume replays the tokens since
            // the deepest snapshot, however few. An endpoint whose deepest snapshot is the one the lane
            // resumed from (its own pause's capture, or the previous turn's endpoint) replaces it, as the
            // lineage supersedes it below, so it costs no image of its own however close it lies; the next
            // turn resumes there instead of recomputing the tokens since (2026-11-14: a DFlash2 turn resumed
            // 57 tokens past its pause capture and its next turn recomputed them). A shared boundary stays.
            const bool replaces_resume =
                !pausing && lane_state.resume_snapshot.valid() &&
                lane_state.resume_frontier == lane_state.deepest_snapshot &&
                hybrid_->index().valid(lane_state.resume_snapshot) &&
                hybrid_->index().snapshot(lane_state.resume_snapshot).kind != pc::SnapshotKind::Boundary;
            const bool far_enough = pausing || replaces_resume
                                        ? frontier > lane_state.deepest_snapshot
                                        : frontier >= lane_state.deepest_snapshot + pc::kMinimumTapSeparation;
            // A request planned without its endpoint (ResolvedExecutionOptions::publish_endpoint false) takes no
            // Device snapshot slot at its finish; only its own pause keeps a resume point.
            if (endpoint && (lane_state.publish_endpoint || pausing) &&
                (!execution_schedule.grid_cache || grid_state) && backend_caught_up &&
                frontier != 0 && far_enough && (!lane_state.marked || anchor_blocks != 0) &&
                frontier <= sequence.ledger.size() && lane_state.path.size() >= anchor_blocks &&
                sequence.state.read == sequence.state.write &&
                state_store->role(sequence.state.write) == StateImageRole::ActiveMutable) {
                pc::PrefixCacheIndex& index = hybrid_->index();
                // The lineage moves past its source here, so a slot it needs comes from its own
                // lineage before another conversation's snapshot. Undone if no endpoint results. A turn that took
                // no snapshot of its own starts again at that source, which then stays until the next turn resumes
                // at the endpoint (keep_behind) and gives way only where the endpoint finds no room otherwise.
                // Not a paused turn's own resume point past its prompt: a repeated turn cannot start there, and the start
                // that one kept passes to this endpoint.
                // Without a Host tier it stays only while a slot is free: the endpoint's slot would else be another
                // conversation's only snapshot.
                pc::SnapshotRef kept, start;
                if ((kind == pc::SnapshotKind::Endpoint || lane_state.background) && lane_state.resume_snapshot.valid() &&
                    index.valid(lane_state.resume_snapshot)) {
                    if (lane_state.resume_frontier < lane_state.prompt_tokens) {
                        if (hybrid_keeps_start()) { kept = lane_state.resume_snapshot; }
                    } else {
                        start = index.kept_source(lane_state.resume_snapshot);
                    }
                }
                HybridSupersession superseded;
                if (!kept.valid()) { superseded.resume = hybrid_supersede_resume(lane_state, frontier, sequence.ledger); }
                bool endpoint_published = false;
                const auto skipped      = [&] {
                    hybrid_undo_supersession(lane_state, superseded);
                    ++hybrid_->counters().endpoints_skipped;
                };
                // A pause's resume point takes a slot over any Device-only snapshot that is not pinned or
                // held, as its Host image is admitted below.
                const double claim = pausing ? pc::kResumePointClaim
                                             : index.estimate_priority(lane_state.deepest_snapshot, frontier,
                                                                       frontier % kBlock != 0, lane_state.path);
                std::optional<std::uint32_t> slot = index.acquire_device_slot(claim);
                if (!slot && kept.valid()) {
                    superseded.resume = hybrid_supersede_resume(lane_state, frontier, sequence.ledger);
                    slot              = index.acquire_device_slot(claim);
                }
                if (!slot) { skipped(); }
                if (slot) {
                    try {
                        // The slot and the registered tail go back on every way out until publish_snapshot, which
                        // consumes both on every outcome, a throw included.
                        pc::DeviceSlotHold staging(index, *slot);
                        pc::DeviceBlockHold tail_hold;
                        const std::uint32_t tail = frontier % kBlock;
                        if (tail != 0) {
                            // The finishing lane hands its last partial page to the snapshot.
                            HybridBlockPages pages{.text = text_kv_addresses->logical_page(
                                                       sequence.kv->text, anchor_blocks)};
                            std::uint32_t backend_columns = 0;
                            if (sequence.kv->backend) {
                                pages.backend = backend_kv_addresses->logical_page(
                                    *sequence.kv->backend, anchor_blocks);
                                backend_columns =
                                    backend_frontier > anchor_blocks * kBlock
                                        ? backend_frontier - anchor_blocks * kBlock
                                        : 0U;
                            }
                            tail_hold = pc::DeviceBlockHold(*hybrid_, hybrid_->register_tail(pages, tail, backend_columns));
                        }
                        const StateImageHandle image = sequence.state.write;
                        state_store->freeze(image);
                        const std::span<const TokenId> tail_tokens(
                            sequence.ledger.data() +
                                static_cast<std::size_t>(anchor_blocks) * kBlock,
                            tail);
                        const pc::NodeRef anchor = anchor_blocks == 0
                                                       ? pc::NodeRef{}
                                                       : lane_state.path[anchor_blocks - 1U];
                        const std::uint64_t evicted = hybrid_->counters().evicted_blocks;
                        std::optional<std::uint32_t> tail_id;
                        if (tail_hold.held()) { tail_id = tail_hold.release(); }
                        // A pause's resume point is admitted to a full snapshot table as it is to the Device
                        // slots and the Host tier: over any snapshot that is not pinned or held.
                        const pc::PublishResult published = index.publish_snapshot(
                            anchor, frontier, tail_tokens, tail_id, staging.release(), kind,
                            pausing ? std::optional<double>(pc::kResumePointClaim) : std::nullopt, /*adopt=*/true);
                        if (published.created) {
                            endpoint_published = true;
                            lane_state.deepest_snapshot =
                                std::max(lane_state.deepest_snapshot, frontier);
                            out = published.snapshot;
                        } else if (published.snapshot.valid()) {
                            // An identical snapshot exists already (another lane of the same conversation, or
                            // an earlier run of this one): it is the lineage's resume point and is returned as
                            // such, but this lane published nothing, so its source is not superseded for it
                            // and its deepest snapshot stays (the supersession below then leaves the source).
                            // The lane's tail came back through release_device_block: no eviction.
                            hybrid_->counters().evicted_blocks = evicted;
                            endpoint_published                 = true;
                            hybrid_undo_supersession(lane_state, superseded);
                            out = published.snapshot;
                        } else {
                            skipped(); // a full snapshot table
                        }
                        if (published.created) {
                            hybrid_->attach_image(published.snapshot, image);
                            sequence.state = {};
                            if (kind == pc::SnapshotKind::Tap) {
                                ++hybrid_->counters().taps_created;
                            } else {
                                ++hybrid_->counters().endpoints_created;
                            }
                            // Superseded first, so the Host write below can take its slabs; a kept one only if the
                            // write finds none.
                            if (!kept.valid()) {
                                (void)hybrid_supersede_resume(lane_state, lane_state.deepest_snapshot,
                                                              sequence.ledger);
                            }
                            // A pause's resume point goes to the Host over any retained snapshot that is
                            // not pinned or held (a refused image would be lost with its Device slot, and
                            // the resume would replay); its retention priority is its own afterwards.
                            const auto write = [&] {
                                return hybrid_->start_snapshot_host_write(
                                    published.snapshot, device.stream, device.transfer_stream,
                                    pausing ? std::optional<double>(pc::kResumePointClaim) : std::nullopt);
                            };
                            if (!write() && kept.valid() && hybrid_->host_tier()) {
                                (void)hybrid_supersede_resume(lane_state, lane_state.deepest_snapshot, sequence.ledger);
                                (void)write();
                            }
                            if (lane_state.resume_snapshot.valid() && index.valid(lane_state.resume_snapshot)) {
                                index.keep_behind(published.snapshot, std::exchange(lane_state.resume_snapshot, pc::SnapshotRef{}),
                                                  lane_state.background);
                            } else if (start.valid() && index.valid(start)) {
                                index.keep_behind(published.snapshot, start);
                            }
                        } else if (published.device_adopted) {
                            // The identical snapshot had lost its Device image and took this one's slot: the
                            // lane's image is its own now, and backs it on the Host where it has no copy.
                            hybrid_->attach_image(published.snapshot, image);
                            sequence.state = {};
                            (void)hybrid_->start_snapshot_host_write(published.snapshot, device.stream,
                                                                     device.transfer_stream);
                        } else {
                            state_store->thaw(image);
                        }
                    } catch (...) {
                        if (!endpoint_published) { skipped(); }
                        throw;
                    }
                }
            }
            (void)hybrid_supersede_resume(lane_state, lane_state.deepest_snapshot,
                                          sequence.ledger);
        }
    } catch (...) {
        // Terminal publication is optional; a failure keeps whatever was published and the lane
        // is released normally.
    }
    return out;
}

// ---- Device pressure and statistics ------------------------------------------------------------

bool ProgramImpl::hybrid_reclaim(runtime::ContextResourceUsage shortage) {
    const DeviceKVPagePool& text_pool = text_kv_pages->physical_pool();
    const DeviceKVPagePool* backend_pool =
        backend_kv_pages ? &backend_kv_pages->physical_pool() : nullptr;
    const std::uint32_t text_target = text_pool.available_pages() + shortage.main_kv_pages;
    const std::uint32_t backend_target =
        backend_pool != nullptr ? backend_pool->available_pages() + shortage.backend_kv_pages : 0U;
    std::uint32_t released = 0;
    if (hybrid_) {
        hybrid_->poll();
        while (text_pool.available_pages() < text_target ||
               (backend_pool != nullptr && backend_pool->available_pages() < backend_target)) {
            const std::uint32_t count = hybrid_->index().evict_device_blocks(1);
            if (count == 0) {
                // Blocks held only by an in-flight Host write or prefetch become evictable once it lands: the
                // oldest one is waited for, and only while such blocks exist. Another lane's restore is never
                // waited for (its blocks stay mapped); that wait stalled every lane's decode for its whole copy.
                if (hybrid_->index().device_transfer_held_blocks() == 0 || !hybrid_->settle_oldest_transfer()) {
                    break;
                }
                continue;
            }
            released += count;
        }
    }
    // An elastic text pool grows by what eviction could not free, from the expert frames, so idle
    // cache blocks never hold memory the experts could use (elastic_kv.cpp).
    if (text_pool.available_pages() < text_target && kv_elastic && grow_kv(text_target)) { return true; }
    return released != 0;
}

HybridPrefixCacheStats ProgramImpl::hybrid_stats() const noexcept {
    HybridPrefixCacheStats out;
    if (!hybrid_) { return out; }
    const pc::PrefixIndexStats index    = hybrid_->index().stats();
    const HybridCacheCounters& counters = hybrid_->counters();
    const pc::PrefixIndexConfig& config = hybrid_->index().config();
    out.nodes                           = index.nodes;
    out.snapshots                       = index.snapshots;
    out.device_resident_blocks          = index.device_resident_blocks;
    out.device_evictable_blocks         = index.device_evictable_blocks;
    out.host_slabs                      = index.host_slab_limit; // in service now: a RAM release or growth moves it
    out.host_free_slabs                 = index.host_free_slabs;
    out.host_slab_bytes                 = hybrid_->host_layout().slab_bytes;
    out.free_device_snapshot_slots      = index.free_device_slots;
    out.admissions                      = counters.admissions;
    out.snapshot_hits                   = counters.snapshot_hits;
    out.reused_tokens                   = counters.reused_tokens;
    out.blocks_inserted                 = counters.blocks_inserted;
    out.blocks_reattached               = counters.blocks_reattached;
    out.blocks_duplicate                = counters.blocks_duplicate;
    out.taps_created                    = counters.taps_created;
    out.taps_skipped                    = counters.taps_skipped;
    out.taps_skipped_no_slot            = counters.taps_skipped_no_slot;
    out.taps_retried                    = counters.taps_retried;
    out.endpoints_created               = counters.endpoints_created;
    out.endpoints_skipped               = counters.endpoints_skipped;
    out.host_image_write_refusals       = counters.host_image_write_refusals;
    out.host_block_write_refusals       = counters.host_block_write_refusals;
    out.device_slot_evictions           = index.device_slot_evictions;
    out.device_slot_refusals            = index.device_slot_refusals;
    out.host_image_writes               = counters.host_image_writes;
    out.host_block_writes               = counters.host_block_writes;
    out.host_image_restores             = counters.host_image_restores;
    out.host_block_restores             = counters.host_block_restores;
    out.prefetched_blocks               = counters.prefetched_blocks;
    out.host_tail_restores              = counters.host_tail_restores;
    out.host_write_bytes                = counters.host_write_bytes;
    out.host_restore_bytes              = counters.host_restore_bytes;
    out.host_write_copies               = counters.host_write_copies;
    out.host_restore_copies             = counters.host_restore_copies;
    out.evicted_blocks                  = counters.evicted_blocks;
    out.host_snapshot_evictions         = index.host_snapshot_evictions;
    out.host_dead_reclaims              = index.host_dead_reclaims;
    out.unbacked_node_losses            = index.unbacked_node_losses;
    out.held_snapshots                  = index.held_snapshots;
    out.held_device_evictions           = index.held_device_evictions;
    out.held_snapshot_losses            = index.held_snapshot_losses;
    out.held_host_refusals              = index.held_host_refusals;
    out.host_move_refusals              = index.host_move_refusals;
    out.tool_call_holds                 = counters.tool_call_holds;
    out.ssd = pc::ssd_tier_stats(hybrid_->ssd(), index, hybrid_->host_layout().slab_bytes, config.ssd_slabs);
    return out;
}

} // namespace infernix::models::qwen3_5::detail
