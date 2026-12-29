#include "models/mistral5/program/program.h"
#include "models/mistral5/program/calibrated_order.h"

#include <algorithm>
#include <cstdio>
#include <stdexcept>
#include <utility>

namespace infernix::models::mistral5 {

bool Program::Stage::drain() const noexcept {
    bool drained = true;
    for (auto stream : {transfer, gates}) { drained = (!stream || cudaStreamSynchronize(stream) == cudaSuccess) && drained; }
    return drained;
}

Program::Stage::~Stage() {
    (void)drain();
    for (auto event : events) { if (event) { (void)cudaEventDestroy(event); } }
    for (auto stream : {transfer, gates}) { if (stream) { (void)cudaStreamDestroy(stream); } }
}

void Program::Stage::start() {
    CUDA_CHECK(cudaStreamCreateWithFlags(&transfer, cudaStreamNonBlocking));
    CUDA_CHECK(cudaStreamCreateWithFlags(&gates, cudaStreamNonBlocking));
    for (auto& event : events) { CUDA_CHECK(cudaEventCreateWithFlags(&event, cudaEventDisableTiming)); }
}

// Each bank where the device reads it, the only address a batched copy
// may take (core/copy_batch.h). A tier's banks hold no records.
static std::vector<const std::uint8_t*> copy_sources(const TextTrunk& model) {
    std::vector<const std::uint8_t*> banks;
    for (const auto& layer : model.layers) {
        if (layer.bank) { banks.push_back(reinterpret_cast<const std::uint8_t*>(layer.bank->device_records)); }
    }
    return banks;
}

void Program::start_ahead() {
    if (model_.lossless) { return; }
    const auto shape = expert_layout(static_cast<std::uint32_t>(sources_.size()), false);
    const auto banks = copy_sources(model_);
    const auto stride = ops::offloaded_moe::mxfp4_record_bytes(ops::offloaded_moe::kMistral5Shape);
    likely_.assign(static_cast<std::size_t>(shape.layers) * shape.experts, 0);
    ahead_ = std::make_unique<runtime::expert_offload::ExpertStream>(
        shape.layers, shape.experts, stride,
        [this, banks, stride, experts = shape.experts](std::uint32_t l, std::uint32_t e) {
            return likely_[static_cast<std::size_t>(l) * experts + e] ? banks[l] + e * stride : nullptr;
        },
        true);
}

// Records copied ahead for each layer of a prompt call. A narrow call
// routes too few experts to guess them, and the ring's frames come
// out of the cache. Measured on one RTX 5090 at x8 (design §16.1).
static std::uint32_t ahead_slots(int columns) {
    if (columns >= 12288) { return 320; }
    if (columns >= 7168) { return 256; }
    if (columns >= 3072) { return 160; }
    if (columns >= 2048) { return 96; }
    if (columns >= kAheadPromptColumns) { return 64; }
    return 0;
}

// The same for a call whose copies follow a routed guess (RouteGuess)
// and whose other misses the CPU shares. Below 512 columns the guess
// took longer than its copies saved, and in wider calls the CPU has no
// part in it lost to the ranked ones (design §16.14, §16.15).
std::uint32_t Program::guess_slots(int columns) const noexcept {
    if (columns < 512 || columns > std::max(cpu_prompt_columns_, kAheadPromptColumns - 1)) { return 0; }
    return columns >= 8192 ? 288 : columns >= 4096 ? 192 : 96;
}
// Guessed columns above which an expert is copied: the CPU takes the
// narrower ones, and does not take a copied one.
constexpr std::int32_t kGuessedColumns = ops::offloaded_moe::kMixedExactColumns;

// The ring for a call of `columns`, at most `room` bytes. The last 256
// align its start inside a lease.
std::size_t Program::ahead_bytes(int columns, std::size_t room) const {
    const auto guessed = guess_slots(columns);
    const std::size_t wanted = !ahead_ ? 0 : guessed ? guessed : ahead_slots(columns);
    const std::size_t fixed = (likely_.size() * sizeof(std::int32_t) + 255) / 256 * 256 + 256;
    if (!wanted || room <= fixed) { return 0; }
    const auto pair = 2 * ops::offloaded_moe::mxfp4_record_bytes(ops::offloaded_moe::kMistral5Shape);
    const auto slots = std::min<std::size_t>(wanted, (room - fixed) / pair);
    return slots >= 16 ? fixed + slots * pair : 0;
}

// Marks each layer's best-ranked missing experts and starts their
// copies. The residency table is already the call's.
void Program::copy_ahead(DeviceSpan ring, int columns) {
    if (guess_slots(columns)) {
        std::fill(likely_.begin(), likely_.end(), std::uint8_t{1});
        if (!guess_told_) {
            guess_told_.emplace(device_);
            guess_offsets_ = std::make_unique<PinnedHostBuffer>((likely_.size() / sources_.size() + 1) * sizeof(std::int32_t));
            guess_none_.assign(likely_.size() / sources_.size(), 1);
        }
        guess_.emplace(RouteGuess{static_cast<std::int32_t*>(guess_offsets_->data()), *guess_told_,
                                  [this](std::uint32_t bank, std::span<const std::int32_t> guessed) {
            if (bank) { (void)ahead_->plan_ahead(bank, guessed, kGuessedColumns, 0); }
            (void)ahead_->plan_layer(bank, guessed, guess_none_); // its slot table: what the guess missed is staged
        }});
        ahead_->begin(ring, cache_->host_table(), device_.stream, true);
        return;
    }
    const std::size_t slots = ahead_->slots_in(ring.bytes) / 2;
    const auto layers = static_cast<std::uint32_t>(sources_.size());
    const auto experts = static_cast<std::uint32_t>(likely_.size() / layers);
    const auto* frames = cache_->host_table();
    std::fill(likely_.begin(), likely_.end(), std::uint8_t{0});
    std::vector<std::pair<double, std::uint32_t>> missing;
    for (std::uint32_t l = 0; l < layers; ++l) {
        missing.clear();
        for (std::uint32_t e = 0; e < experts; ++e) {
            if (frames[l * experts + e] < 0) { missing.emplace_back(cache_->score(l, e), e); }
        }
        if (missing.size() > slots) {
            std::nth_element(missing.begin(), missing.begin() + static_cast<std::ptrdiff_t>(slots), missing.end(),
                             [](const auto& a, const auto& b) {
                                 return a.first > b.first || (a.first == b.first && a.second < b.second);
                             });
            missing.resize(slots);
        }
        for (const auto& [score, e] : missing) { likely_[l * experts + e] = 1; }
    }
    ahead_->begin(ring, frames, device_.stream);
}

void Program::start_cache(std::uint32_t frames, VramBudgetSource& vram, runtime::expert_offload::GrowthLimit limit) {
    if ((!model_.expert_store && (!frames || !plan_.generation)) || sources_.empty() || cache_) {
        throw std::logic_error("invalid Mistral 5 frame cache start");
    }
    const auto shape = expert_layout(static_cast<std::uint32_t>(sources_.size()), model_.lossless);
    const auto stride = ops::offloaded_moe::mxfp4_record_bytes(ops::offloaded_moe::kMistral5Shape);
    for (const auto& layer : model_.layers) {
        if (!layer.bank) { continue; }
        const auto& bank = *layer.bank;
        if ((!bank.device_records && !model_.expert_store) || bank.experts != shape.experts ||
            bank.record_stride != stride) {
            throw std::logic_error("Mistral 5 frame and pinned record geometry differ");
        }
    }
    auto cache = std::make_unique<runtime::expert_offload::ExpertResidency>(
        shape, copy_sources(model_), stride, plan_.columns(), device_.device);
    const auto grown = cache->resize(frames, device_.stream, vram, limit);
    // A failed growth may still leave the pinned miss path usable
    // for text. Do not advertise a vision budget we can no longer lend.
    if (plan_.vision_required > plan_.vision_window.bytes &&
        (!grown.frames || cache->lend_capacity_bytes() < plan_.vision_required)) {
        throw std::runtime_error("Mistral 5 expert pool cannot lend the planned Pixtral workspace");
    }
    if (!grown.frames && !model_.expert_store) { return; }
    const auto slots = runtime::expert_offload::ExpertResidency::landing_stride(shape);
    for (std::uint32_t i = 0; i < shape.layers; ++i) {
        auto& source = sources_[i];
        source.frame_base = cache->frame_base(i);
        source.frames = cache->table(i);
        source.frame_stride = cache->frame_pitch(i);
        if (model_.lossless) { continue; }
        source.landing = cache->landing_table() + i * slots;
        source.landed = cache->landed_log() + i * slots;
    }
    cache_ = std::move(cache);
}

void Program::start_elastic(std::unique_ptr<VramBudgetSource> vram, std::optional<std::uint64_t> headroom) {
    namespace eo = runtime::expert_offload;
    if (elastic_ || !vram) { throw std::logic_error("invalid Mistral 5 elastic frame start"); }
    if (!cache_ || !cache_->frames() || !cache_->elastic()) {
        // No frames to grow from: back the whole pool now, or keep
        // the one context it has.
        if (kv_) {
            if (kv_->map(pool_->capacity_pages(), device_.stream)) { pool_->set_backed_pages(pool_->capacity_pages()); }
            else { expert_diagnostic(DiagnosticLevel::Warning, "Mistral 5 KV stays at one context, no VRAM for more"); }
        }
        return;
    }
    std::uint32_t floor = 0;
    if (plan_.vision_required > plan_.vision_window.bytes) {
        // The smallest cache that can still lend the encoder's window.
        std::uint32_t low = 1, high = cache_->frames();
        while (low < high) {
            const auto mid = low + (high - low) / 2;
            if (cache_->lend_capacity(mid).lends(plan_.vision_required)) { high = mid; } else { low = mid + 1; }
        }
        floor = low;
    }
    vram_ = std::move(vram);
    elastic_ = std::make_unique<eo::ElasticFrames>(*cache_, *vram_, [this](const std::string& text, DiagnosticLevel level) {
        expert_diagnostic(level, text);
    });
    elastic_->start({.headroom = headroom, .elastic = true, .frame_bytes = cache_->frame_bytes(),
                     .max_frames = cache_->frame_limit()}, device_.device, eo::testing::vram_grow_delay(), floor);
    if (kv_) { elastic_->set_due([this] { return kv_->idle_due(); }); }
}

// The Engine calls this between rounds. A commit still open keeps the
// frames its routes name.
bool Program::frames_quiet() const noexcept {
    return elastic_ && !pending_ && !route_columns_ && (!tier_ || !tier_->round_open());
}

void Program::follow_vram(bool idle) {
    namespace eo = runtime::expert_offload;
    if (!frames_quiet() || has_context_transaction()) { return; }
    // Grown pages stay while requests come, so lanes do not pay for the
    // same growth twice. An idle Engine returns them.
    if (idle && kv_ && kv_->idle_due()) {
        kv_->busy();
        std::optional<eo::ElasticKv::IdleCache> cache;
        if (prefix_) {
            prefix_->poll();
            cache.emplace(eo::ElasticKv::IdleCache{
                prefix_->index(), [this](std::uint32_t id) { return pool_->page_number(prefix_->page(id)); }});
        }
        kv_->shrink(*pool_, *elastic_, device_.stream, [this] { device_.synchronize(); }, true, cache ? &*cache : nullptr);
    }
    elastic_->apply(device_.stream, idle);
}

bool Program::grow_pages(std::uint32_t pages) {
    return kv_ && frames_quiet() &&
           kv_->grow(*pool_, pages, *elastic_, device_.stream, [this] { device_.synchronize(); });
}

void Program::expert_diagnostic(DiagnosticLevel level, const std::string& message) const noexcept {
    try {
        if (expert_observer_.enabled && !expert_observer_.enabled(level)) { return; }
        if (expert_observer_.callback) { expert_observer_.callback(Diagnostic{.level = level, .message = message}); }
        else { std::fprintf(stderr, "[engine] %s\n", message.c_str()); }
    } catch (...) {}
}

void Program::start_expert_history(const EngineOptions& o, std::string identity,
                                   const ExpertTierPlan* tier, LoadSummary* summary) {
    namespace eo = runtime::expert_offload;
    if (!cache_) {
        if (!o.route_trace_path.empty()) { throw std::runtime_error("Mistral 5 route tracing needs expert frames"); }
        return;
    }
    const auto shape = expert_layout(static_cast<std::uint32_t>(sources_.size()), model_.lossless);
    expert_observer_ = o.diagnostic_observer;
    const bool history = plan_.generation && !o.expert_state_off;
    auto load = eo::expert_cache::choose_warm_start(
        o.expert_state_path, identity, shape.layers * shape.experts, history, calibration::order(shape));
    std::vector<std::uint32_t> order;
    if (cpu_assist_requested(o) || tier) { start_expert_status(); }
    if (tier) {
        if (!model_.expert_store || !summary) { throw std::logic_error("missing expert store or load summary"); }
        order = start_tier(*tier, load.state ? &*load.state : nullptr);
        if (load.state) { eo::expert_cache::continue_ranking(*load.state, order); }
    }
    if (cpu_assist_requested(o)) { start_cpu_assist(o, identity); }
    // Each waiting CPU merge warms the GPU's L2 cache with the next
    // block's route, then its first projection in the remaining budget.
    const bool batch = plan_.staging_slots > 32;
    if (cpu_ && !tier && (plan_.lanes == 1 || batch)) {
        // 24 and 48 MiB measured alike and ahead of none (design §16.1).
        constexpr std::size_t kWarmBytes = 48ULL << 20;
        std::size_t bank = 0;
        for (std::size_t i = 0; i + 1 < model_.layers.size(); ++i) {
            if (!model_.layers[i].bank) { continue; }
            const auto& next = model_.layers[i + 1];
            auto& warm = sources_.at(bank++).l2_warm;
            std::size_t left = kWarmBytes;
            int spans = 0;
            const auto add = [&](const Weight& w) {
                if (spans >= ops::MoeL2Warm::kSpans || !w.payload || !left || !w.payload_bytes) { return; }
                const auto n = std::min<std::size_t>(left, w.payload_bytes);
                warm.ptr[spans] = w.payload;
                warm.bytes[spans++] = n;
                left -= n;
            };
            if (next.latent) {
                add(next.latent->router);
                add(next.latent->down);
            }
            if (const auto* gdp = std::get_if<GdpOperands>(&next.mixer)) { add(gdp->input); }
            else {
                const auto& mqa = std::get<SparseMqaOperands>(next.mixer);
                add(mqa.index_query);
                add(mqa.index_key);
                add(mqa.qkv);
            }
        }
    }
    // A batch with room to stage its misses in one pass computes resident experts beside the copies.
    const bool profile = plan_.lanes == 1 && o.kv_cache == KvCacheStorage::Int8Group64;
    if (cpu_ && !tier && (plan_.chunk >= 512 || profile)) {
        stage_.start();
        if (plan_.chunk >= 512) { start_ahead(); }
        stage_.fork = batch || (profile && plan_.drafts <= 1);
        // Every width of the drafter's rounds uses the same expert arena.
        // Extra staging is a scoped slice only on calls exceeding
        // the fixed slots. The wide prompt and verification cannot
        // execute concurrently in a Program.
        if (profile && plan_.drafts > 1) {
            const auto stride = ops::offloaded_moe::mxfp4_record_bytes(ops::offloaded_moe::kMistral5Shape);
            const int records = 10 * (1 + plan_.drafts);
            const auto bytes = records > plan_.staging_slots ? stride * records : 0;
            const auto decode = trunk_workspace_bytes(model_, 1 + plan_.drafts, plan_.context, o.kv_cache);
            if (bytes <= plan_.experts.bytes && decode.experts <= plan_.experts.bytes - bytes) {
                stage_.verify_bytes = bytes;
                stage_.fork = true;
                expert_diagnostic(DiagnosticLevel::Info, "Nano verification overlaps the copies of up to " + std::to_string(records) +
                                                            " records");
            }
        }
        for (auto& source : sources_) {
            std::copy_n(stage_.events, 2, source.fork_events);
            std::copy_n(stage_.events, 5, source.overlap_events);
        }
    }
    if (history) {
        expert_file_ = o.expert_state_path;
        expert_identity_ = std::move(identity);
        if (!load.message.empty()) {
            expert_diagnostic(DiagnosticLevel::Info, "Mistral 5 expert state not used, " + load.message);
        }
        if (load.state) {
            const bool prior = load.source == eo::expert_cache::WarmStartSource::Calibrated;
            // Leave free frames to adopt staged records.
            const bool full_prior = tier && tier->exclusive;
            const auto slots = prior && !full_prior ? (cache_->frames() + 1) / 2 : cache_->frames();
            const auto loaded = cache_->warm_start(*load.state, 16, slots, device_.stream);
            expert_diagnostic(DiagnosticLevel::Info, "Mistral 5 seeded " + std::to_string(loaded) +
                              " routed experts from " + (prior ? "the calibrated order" : expert_file_.string()));
        }
        expert_schedule_.mark_clean(std::chrono::steady_clock::now(), cache_->stats().routed);
    }
    if (tier) { finish_tier(order, *summary); }
    if (!o.route_trace_path.empty()) {
        const eo::RouteTraceSetup setup{
            .layers = shape.layers, .experts = shape.experts, .top_k = shape.top_k, .frames = cache_->frames(),
            .max_columns = static_cast<unsigned>(plan_.columns()), .lanes = static_cast<unsigned>(plan_.lanes),
            .max_width = static_cast<unsigned>(1 + plan_.window()), .mtp_draft_tokens = static_cast<unsigned>(plan_.drafts),
            .prefill_chunk = static_cast<unsigned>(plan_.chunk)};
        trace_ = std::make_unique<eo::RouteTrace>(o.route_trace_path, setup);
    }
}

void Program::doubt_cpu_rate() noexcept {
    namespace eo = runtime::expert_offload;
    if (!cpu_ || kept_cpu_rate_.path.empty()) { return; }
    const double ratio = cpu_->whole_time_ratio();
    try {
        if (!eo::cpu_rate_doubted(ratio)) {
            char line[128];
            std::snprintf(line, sizeof(line), "Mistral 5: the CPU team took %.2f of the time its rate predicts", ratio);
            expert_diagnostic(DiagnosticLevel::Debug, line);
            return;
        }
        const eo::KeptCpuRate rate = std::exchange(kept_cpu_rate_, {});
        const std::string error    = eo::forget_cpu_rate_reference(rate.path, rate.key);
        char line[256];
        std::snprintf(line, sizeof(line), "Mistral 5: the CPU computed experts in %.2f of the time its saved rate predicts: that rate was "
                      "read while the memory was slow, and the next start measures it again", ratio);
        expert_diagnostic(error.empty() ? DiagnosticLevel::Info : DiagnosticLevel::Warning,
                          error.empty() ? std::string(line) : std::string(line) + " (but " + error + ")");
    } catch (...) {}
}

void Program::save_expert_state(bool shutdown) noexcept {
    if (shutdown) {
        trace_.reset();
        doubt_cpu_rate();
    }
    if (expert_file_.empty() || !cache_) { return; }
    const auto now = std::chrono::steady_clock::now();
    const auto routed = cache_->stats().routed;
    if (shutdown ? expert_schedule_.unchanged(routed) :
                   !expert_schedule_.due(now, routed, std::chrono::minutes(10))) { return; }
    expert_schedule_.attempted = now;
    try {
        const auto error = runtime::expert_offload::expert_cache::save_expert_state(
            expert_file_, expert_identity_, cache_->saved_state());
        expert_schedule_.finish(now, routed, error);
        if (!error.empty()) {
            expert_diagnostic(DiagnosticLevel::Warning, "Mistral 5 expert state not saved, " + error);
        }
    } catch (const std::exception& e) {
        try { expert_diagnostic(DiagnosticLevel::Warning, e.what()); } catch (...) {}
    } catch (...) {}
}

bool Program::borrows_next() const noexcept {
    return std::ranges::any_of(lanes_, [&](const Lane& l) {
        const auto end = l.replay_end ? l.replay_end : l.prompt;
        return l.active && l.processed < end &&
               (l.replay_end ? end - l.processed : next_prompt_call(l)) > static_cast<std::uint32_t>(kResidentPromptColumns);
    });
}

void Program::settle_experts(std::span<const std::uint8_t> live, bool goes_on) {
    // Adopt completed records first. Bound additional PCIe transfers
    // to a few per bank on decode and up to ten per bank on prefill.
    const int columns = std::exchange(route_columns_, 0);
    auto budget = route_decode_ ? 1 : std::min(columns, 10);
    if (route_decode_) {
        // One a bank for each token the round took: a verified round moves the text on as several plain ones do, and with one
        // a round the cache fell behind it. Replayed on 20 short texts with three drafts, 7,700 frames: 2.62 absent experts a layer
        // with one, 2.07 with this (21 December 2026).
        budget = std::clamp(static_cast<int>(std::count(live.begin(), live.end(), std::uint8_t{1})), 1, 4);
    } else {
        // A wide prompt call routes to nearly every expert of a bank, so a promotion behind it would only trade
        // one of the next call's misses for another. That call's loan waits for the copies (0.94 GB, 37 ms at x8):
        // they follow the prompt's last call. Behind a narrower call they are made beside the prompt's short last one, whose
        // work never enters the copy engine's queue: its uploads and results go by the SMs, and the caller has taken the
        // snapshot first, whose partial page that call waits for.
        if (goes_on && (ahead_slots(columns) != 0 || borrows_next())) { budget = 0; }
    }
    if (trace_) {
        auto& r = trace_round_;
        r.budget = budget;
        if (r.kind == runtime::expert_offload::RouteTraceKind::Verify) {
            r.tokens = 0;
            for (unsigned b = 0; b < r.rows; ++b) {
                const auto row = live.subspan(b * r.width, r.width);
                r.tokens = std::max(r.tokens, static_cast<unsigned>(std::count(row.begin(), row.end(), 1)));
            }
        }
        trace_->append(r, std::span(trace_lanes_).first(r.rows), live, cache_->route_host(), cache_->route_stride());
    }
    // The next round of one request launches its drafts before the promotions take the link.
    const bool hold = route_decode_ && plan_.auto_drafts && !proposals_.empty();
    cache_->after_round(device_.stream, columns, budget, live, {}, hold);
    const auto& totals = cache_->stats();
    // Include wider decode rounds that could not reserve landing frames.
    if (route_decode_) {
        cache_stats_.decode_hits += totals.hits - cache_stats_.hits;
        cache_stats_.decode_routed += totals.routed - cache_stats_.routed;
    }
    cache_stats_.hits = totals.hits;
    cache_stats_.routed = totals.routed;
}

std::optional<ExpertCacheTotals> Program::expert_cache_totals() const noexcept {
    if (!cache_) { return {}; }
    const auto& stats = cache_->stats();
    return ExpertCacheTotals{.frames = cache_->frames(), .routed = stats.routed, .hits = stats.hits,
                             .promotions = stats.promotions, .landed = stats.landed,
                             .duplicate_landings = stats.duplicate_landings,
                             .cpu_served = cpu_ ? cpu_->served_experts() : 0};
}

} // namespace infernix::models::mistral5
