// Warm start and the expert tiers' fill and saved state (design §19.3.5 S4b): ProgramImpl's members declared in program_impl.h.

#include "models/qwen4/program/program_impl.h"

namespace infernix::models::qwen4::detail {

void ProgramImpl::warm_start_experts() {
    auto [load, source] = startup_expert_state(true);
    const expert_cache::SavedState* state = load.state ? &*load.state : nullptr;
    TierFill fill;
    if (tier_) {
        fill = prefill_tier(state, source);
        // The frames seed along the whole fill order, which starts with the saved ranking: when that ranking
        // holds fewer experts than the frames' share (a session of the full layout, whose warm start seeds half
        // the frames), the next keys of the order take the rest, so the frames and RAM together hold every expert
        // as the exclusive layout sizes RAM for (2026-10-27: Dense8 seeded 5,188 of its 6,306 and left 796 experts
        // on the SSD).
        if (load.state && load.state->ranked.size() < fill.order.size()) { load.state->ranked = fill.order; }
    }
    const std::uint32_t seeded = warm_start_frames(load, source);
    if (tier_) { finish_tier_fill(fill, seeded); }
}

bool ProgramImpl::mult_miss_plan() {
    if (!mult_miss_plan_) {
        const auto& bank = *parameters_.layers.front().moe.bank;
        mult_miss_plan_  = bank.planes.gate_up_format == QType::NVFP4_MUL && a4_bank() && !c_.moe.a16_decode;
        if (const auto value = temporary_switches::value("INFERNIX_TMP_MULT_MISS_PLAN")) {
            if (*value == "off" || *value == "0") {
                mult_miss_plan_ = false;
            } else if (*value == "on" || *value == "1") {
                mult_miss_plan_ = true;
            } else {
                diagnostic("INFERNIX_TMP_MULT_MISS_PLAN=" + *value + " ignored (on, off, 1 or 0)",
                           DiagnosticLevel::Warning);
            }
        }
    }
    return *mult_miss_plan_;
}

void ProgramImpl::init_mult_miss_plan(execution::ForwardExperts& experts) {
    if (cpu_service_ == nullptr || experts.cpu.empty()) { return; } // no CPU team: nothing to split
    if (tier_ == nullptr && parameters_.layers.front().moe.bank->planes.records == nullptr) { return; }
    const std::uint64_t record_bytes = parameters_.layers.front().moe.bank->planes.record_stride;
    const auto& ch0                  = experts.cpu.front();
    // The link factor follows the measured link rate (mult_link_factor); INFERNIX_TMP_MULT_LINK_FACTOR fixes it.
    const double link_factor = temporary_switches::number(
        "INFERNIX_TMP_MULT_LINK_FACTOR", runtime::expert_offload::mult_link_factor(link_bytes_per_second_), 0.1, 20.0);
    auto calibrated = runtime::expert_offload::calibrate_mult_cost_params(
        record_bytes, link_bytes_per_second_, link_factor, cpu_decode_expert_rate(), cpu_decode_column_rate(),
        static_cast<std::uint16_t>(ch0.max_jobs), static_cast<std::uint16_t>(ch0.max_job_columns));
    // Misses outside pinned RAM (tier mode) keep the divisor plan's cap, for which the tier's ring is sized; the
    // CPU reads them through the tier (HostExpertTier::demand).
    calibrated.max_forced_cpu_jobs = static_cast<std::uint16_t>(
        std::min<std::uint32_t>(options_.cpu_expert_jobs, ops::offloaded_moe::kMaxCpuJobs));
    mult_plans_              = std::make_unique<MultMissPlanBuffers>(calibrated, options_.reproducible);
    experts.mult_cost_params = mult_plans_->cost_params();
    char msg[256];
    std::snprintf(msg, sizeof(msg),
                  "expert misses split by the multiplicity planner: link %.1f us/expert (factor %.2f at %.1f GB/s), "
                  "CPU %.1f + %.1f us/column, up to %u CPU jobs",
                  calibrated.pcie_expert_us, link_factor, link_bytes_per_second_ / 1e9, calibrated.cpu_base_us,
                  calibrated.cpu_per_col_us, static_cast<unsigned>(calibrated.max_cpu_jobs));
    diagnostic(msg, DiagnosticLevel::Info);
}

std::vector<std::uint32_t> ProgramImpl::tier_fill_order(const expert_cache::SavedState* state) const {
    const std::uint32_t layers = c_.stored_layers(), experts = c_.moe.experts, keys = layers * experts;
    if (tier_ && tier_->keys() != keys) { throw std::logic_error(who() + ": the SSD tier has another key count"); }
    // A key's place in the layer-interleaved order: expert e of every layer before expert e + 1.
    const auto spread = [&](std::uint32_t key) { return (key % experts) * layers + key / experts; };
    std::vector<std::uint32_t> order;
    order.reserve(keys);
    std::vector<std::uint8_t> listed(keys, 0);
    if (state != nullptr) {
        for (const std::uint32_t key : state->ranked) {
            if (key < keys && listed[key] == 0) {
                order.push_back(key);
                listed[key] = 1;
            }
        }
        if (state->counts.size() == keys) {
            std::vector<std::uint32_t> used;
            for (std::uint32_t key = 0; key < keys; ++key) {
                if (listed[key] == 0 && state->counts[key] != 0) { used.push_back(key); }
            }
            std::sort(used.begin(), used.end(), [&](std::uint32_t a, std::uint32_t b) {
                const std::uint32_t ca = state->counts[a], cb = state->counts[b];
                return ca != cb ? ca > cb : spread(a) < spread(b);
            });
            for (const std::uint32_t key : used) {
                order.push_back(key);
                listed[key] = 1;
            }
        }
    }
    // Then the calibrated order (unless --expert-state off): it ranks every key, so the keys a saved session
    // never used follow its ranking rather than the file's.
    if (const auto* calibrated = options_.expert_seed ? calibrated_order() : nullptr; calibrated != nullptr) {
        for (const std::uint32_t key : calibrated->ranked) {
            if (key < keys && listed[key] == 0) {
                order.push_back(key);
                listed[key] = 1;
            }
        }
    }
    for (std::uint32_t i = 0; i < keys; ++i) {
        const std::uint32_t key = (i % layers) * experts + i / layers; // spread(key) == i
        if (listed[key] == 0) { order.push_back(key); }
    }
    return order;
}

ProgramImpl::TierFill ProgramImpl::prefill_tier(const expert_cache::SavedState* state, SeedSource source) {
    const auto start = std::chrono::steady_clock::now();
    TierFill fill;
    fill.source = source;
    fill.order = tier_fill_order(state);
    if (state != nullptr && state->counts.size() == tier_->keys()) {
        tier_->controller().seed_uses(state->counts, kSeedCountCap);
    }
    fill.filled  = tier_->prefill(fill.order);
    fill.seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
    return fill;
}

void ProgramImpl::finish_tier_fill(const TierFill& fill, std::uint32_t seeded) {
    const auto start        = std::chrono::steady_clock::now();
    std::uint32_t refilled  = 0;
    const std::int32_t* in_vram = residency_->host_table();
    const auto vram_holds = [in_vram](std::uint32_t key) { return in_vram != nullptr && in_vram[key] >= 0; };
    // The seeds' RAM copies the first pass read; the slots the others hold are the order's other keys.
    const auto seed_copies = static_cast<std::uint32_t>(tier_->controller().shadow_count());
    if (seeded > 0 && seed_copies > 0) {
        // The whole order again, past the keys VRAM holds: with record-size classes the first pass passed over
        // the keys of a class it had filled, wherever they rank, so the freed slots are theirs first. From the
        // position the first pass stopped at, IQ3_S kept 17 experts on the SSD beside 2,895 shadows, and the
        // first 16K prefill read them (6,700-6,723 against 6,836-6,845 tok/s, 2026-10-29). Only the copies those
        // keys need go; releasing them all read the least-used again as shadows below (1,860 records a start).
        refilled = tier_->refill_over_seeds(fill.order, vram_holds).refilled;
    }
    // The unpinned records take the next keys of the order that neither the slots nor the frames
    // hold: they keep them for good, so a copy of a VRAM seed would be wasted.
    const std::uint32_t unpinned = tier_->fill_unpinned(fill.order, vram_holds);
    if (seeded > 0 && in_vram != nullptr) {
        std::vector<std::uint32_t> least_used_seeds;
        for (auto it = fill.order.rbegin(); it != fill.order.rend(); ++it) {
            if (in_vram[*it] >= 0) { least_used_seeds.push_back(*it); }
        }
        (void)tier_->prefill_shadows(least_used_seeds);
    }
    const auto shadows = static_cast<std::uint32_t>(tier_->controller().shadow_count());
    const double seconds =
        fill.seconds + std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
    const std::uint32_t keys = tier_->keys(), in_ram = fill.filled - seed_copies + refilled;
    const std::uint32_t slots = tier_->pinned_slots();
    const double gib          = static_cast<double>(tier_->record_bytes()) / (1ULL << 30); // an unpinned record: the largest
    char split[160] = "";
    if (tier_->unpinned_records() > 0) {
        std::snprintf(split, sizeof(split), " and %u unpinned records (%.1f GiB, served by the CPU) hold %u more",
                      tier_->unpinned_records(), gib * tier_->unpinned_records(), unpinned);
    }
    char shadow_text[96] = "";
    if (shadows > 0) {
        std::snprintf(shadow_text, sizeof(shadow_text), " and copies of the %u least-used in VRAM", shadows);
    }
    const std::uint32_t on_ssd = keys - in_ram - seed_copies - unpinned;
    // An EngineHost's slots: the records still there from its last Engine were kept, the rest read. This start's own
    // pool (fill_pool): the records read while their slots were page-locked, then the rest.
    char read[128];
    if (startup_pool_ && tier_->stats().kept > 0) {
        std::snprintf(read, sizeof(read), "%llu read in %.1f s as their slots were page-locked, the rest in %.1f s",
                      static_cast<unsigned long long>(tier_->stats().kept), startup_fill_.seconds, seconds);
    } else if (tier_->stats().kept > 0) {
        std::snprintf(read, sizeof(read), "%llu kept from the last Engine, the rest read in %.1f s",
                      static_cast<unsigned long long>(tier_->stats().kept), seconds);
    } else {
        std::snprintf(read, sizeof(read), "read in %.1f s", seconds);
    }
    char line[640];
    if (on_ssd == 0) {
        std::snprintf(line, sizeof(line),
                      "experts in RAM: %u (%s); with the expert cache they hold all %u experts, so none "
                      "is read from the model files",
                      in_ram + unpinned, read, keys);
    } else {
        std::snprintf(line, sizeof(line),
                      "experts in RAM: %u (%s); %u of the %u experts are read from the model files when "
                      "used",
                      in_ram + unpinned, read, on_ssd, keys);
    }
    diagnostic(line);
    std::snprintf(line, sizeof(line),
                  "SSD expert tier: %u RAM slots (%.1f GiB) hold %u experts (%s)%s%s%s, read in %.1f s; %u of %u "
                  "experts are read from the artifact when used",
                  slots, static_cast<double>(tier_->pinned_bytes()) / (1ULL << 30), in_ram,
                  fill.source == SeedSource::Saved        ? "the saved ranking, then the last session's use counts"
                  : fill.source == SeedSource::Calibrated ? "the calibrated expert order"
                                                          : "spread across the layers",
                  seed_copies > 0 ? (", none of them among the " + std::to_string(seed_copies) + " in VRAM").c_str() : "",
                  shadow_text, split, seconds, on_ssd, keys);
    diagnostic(line, DiagnosticLevel::Debug);
    if (const std::string csf = tier_->csf_summary(); !csf.empty()) { diagnostic(csf, DiagnosticLevel::Debug); }
}

std::uint32_t ProgramImpl::warm_start_frames(const expert_cache::ExpertStateLoad& load, SeedSource source) {
    if (!options_.expert_cache) { return 0; }
    if (source == SeedSource::None) {
        diagnostic(!options_.expert_seed ? "expert cache: --expert-state off, so it starts empty and fills as requests arrive"
                                         : "expert cache: no saved state yet, so it starts empty and fills as requests arrive");
        if (!load.message.empty()) { diagnostic("expert cache starts empty: " + load.message, DiagnosticLevel::Debug); }
        expert_state_saved_ = std::chrono::steady_clock::now();
        return 0;
    }
    const auto start           = std::chrono::steady_clock::now();
    const auto max_keys = static_cast<std::uint32_t>(options_.expert_seed_share * residency_->frames());
    const std::uint32_t loaded = residency_->warm_start(*load.state, kSeedCountCap, max_keys, device_.stream);
    device_.synchronize();
    const double seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
    const double loaded_gib =
        static_cast<double>(loaded) * static_cast<double>(residency_->frame_bytes()) / (1ULL << 30);
    char line[256];
    if (source == SeedSource::Saved) {
        std::snprintf(line, sizeof(line),
                      "expert cache: restored the %u most-used experts from the last session (%.1f GiB in %.2f s)",
                      loaded, loaded_gib, seconds);
    } else {
        std::snprintf(line, sizeof(line),
                      "expert cache: no saved state yet, so it starts with the %u highest-ranked experts of "
                      "the calibrated order (%.1f GiB in %.2f s)",
                      loaded, loaded_gib, seconds);
    }
    diagnostic(line);
    std::snprintf(line, sizeof(line), "expert cache warm start: %u of %u frames from %s", loaded,
                  residency_->frames(),
                  source == SeedSource::Saved ? options_.expert_state.string().c_str() : "the calibrated order");
    diagnostic(line, DiagnosticLevel::Debug);
    expert_state_saved_  = std::chrono::steady_clock::now();
    expert_state_routed_ = residency_->stats().routed;
    return loaded;
}

void ProgramImpl::check_device_error() {
    auto* word           = static_cast<volatile std::uint32_t*>(device_error_.data());
    std::uint32_t value  = *word;
    if (value == 0 && runtime::expert_offload::testing::take_expert_fault()) { value = EIO; } // layer 0
    if (value == 0) { return; }
    *word                    = 0;
    clear_prefix_on_release_ = true;
    // A stopped service or read agent fails every later call too: stop the Engine with its cause.
    if (cpu_service_) {
        if (const std::string why = cpu_service_->failure(); !why.empty()) {
            throw std::runtime_error(who() + ": the CPU expert service stopped (" + why + ")");
        }
    }
    if (tier_) {
        if (const std::string why = tier_->failure(); !why.empty()) {
            throw std::runtime_error(who() + ": the SSD expert tier's read agent stopped (" + why + ")");
        }
    }
    const std::uint32_t code = value & 0xFFFFU;
    if (code == execution::kErrorTokenId) {
        throw runtime::RecoverableExecutionError(who() + ": a token id outside the vocabulary reached the "
                                                 "token embedding");
    }
    if (code == execution::kErrorRowGateTimeout) {
        throw runtime::RecoverableExecutionError(
            who() + " layer " + std::to_string(value >> 16U) + ": the n-gram rows were not published within " +
            std::to_string(kPinnedGateTimeoutNs / 1000000000ULL) + " s (the host thread reading them stalled)");
    }
    if (code == execution::kErrorCommitGateTimeout) {
        throw runtime::RecoverableExecutionError(who() + ": a verification round's commit was not released within " +
                                                 std::to_string(kPinnedGateTimeoutNs / 1000000000ULL) + " s");
    }
    // ECANCELED comes only from the SSD tier's round-change backstop (HostExpertTier::fetch_cancel_report).
    const bool cancelled     = code == static_cast<std::uint32_t>(ECANCELED) && tier_ != nullptr;
    std::string what         = code == ops::offloaded_moe::kErrorUnservedRecord ? "an SSD-only expert had no path to it"
                               : code == ops::offloaded_moe::kErrorHostSilent   ? "the CPU expert service stopped answering"
                               : code == ops::offloaded_moe::kErrorFetchSilent  ? "the SSD expert tier's read agent stopped answering"
                               : code == ops::offloaded_moe::kErrorDownStalled  ? "an expert's down pass waited past its bound for its h"
                               : code == ops::offloaded_moe::kErrorHostStalled  ? "the CPU expert service did not answer within its bound"
                               : code == ops::offloaded_moe::kErrorFetchStalled ? "the SSD expert tier's read agent did not land a record within its bound"
                               : cancelled ? "the SSD expert tier cancelled a fetch request still open when the next tier round began"
                                           : "an expert record could not be read (" +
                                                 std::generic_category().message(static_cast<int>(code)) + ")";
    if (tier_ && (code == ops::offloaded_moe::kErrorFetchStalled || cancelled)) {
        const std::string report = cancelled ? tier_->fetch_cancel_report() : tier_->fetch_stall_report();
        if (!report.empty()) { what += " [" + report + "]"; }
    }
    throw runtime::RecoverableExecutionError(who() + " layer " + std::to_string(value >> 16U) + ": " + what);
}

void ProgramImpl::save_expert_state() noexcept {
    if (options_.expert_state.empty() || !residency_ || residency_->frames() == 0) { return; }
    try {
        const std::string error =
            expert_cache::save_expert_state(options_.expert_state, options_.expert_state_identity, residency_->saved_state());
        if (!error.empty()) { diagnostic("expert state not saved: " + error, DiagnosticLevel::Warning); }
        expert_state_saved_  = std::chrono::steady_clock::now();
        expert_state_routed_ = residency_->stats().routed;
    } catch (const std::exception& error) {
        diagnostic(std::string("expert state not saved: ") + error.what(), DiagnosticLevel::Warning);
    } catch (...) {}
}

void ProgramImpl::report_cache_layers() noexcept {
    if (!residency_) { return; }
    try {
        const std::span<const std::uint64_t> routed = residency_->routed_by_layer();
        const std::span<const std::uint64_t> hits   = residency_->hits_by_layer();
        if (routed.empty()) { return; }
        std::string text = "expert cache per layer (hit% of routed uses):";
        char part[40];
        std::uint64_t total_routed = 0, total_hits = 0;
        for (std::size_t layer = 0; layer < routed.size(); ++layer) {
            total_routed += routed[layer];
            total_hits += hits[layer];
            std::snprintf(part, sizeof(part), " %zu:%.1f%%(%llu)", layer,
                          routed[layer] ? 100.0 * static_cast<double>(hits[layer]) / static_cast<double>(routed[layer]) : 0.0,
                          static_cast<unsigned long long>(routed[layer]));
            text += part;
        }
        std::snprintf(part, sizeof(part), "; run %.1f%% of %llu",
                      total_routed ? 100.0 * static_cast<double>(total_hits) / static_cast<double>(total_routed) : 0.0,
                      static_cast<unsigned long long>(total_routed));
        text += part;
        diagnostic(text, DiagnosticLevel::Debug);
    } catch (...) {}
}

void ProgramImpl::apply_vram_target(bool idle) {
    if (idle && kv_idle_due() &&
        std::all_of(lanes_.begin(), lanes_.end(), [](const Lane& l) { return l.phase == Phase::Free; })) {
        kv_busy(); // one attempt per idle period: blocks without host copies may still hold the top
        shrink_kv(true);
    } else if (kv_shrink_busy_ && !idle && kv_idle_due()) {
        // TEMPORARY (INFERNIX_TMP_KV_SHRINK_BUSY, candidates §8.3 CF-06): while requests decode, a pool
        // grown past its base with no admission or release for kKvIdleShrink gives back what other
        // conversations' idle blocks hold: their host-backed device copies (unpinned: no lane maps
        // them) are released and the free top returns to the expert frames. Once per idle period.
        kv_busy();
        shrink_kv(true);
    }
    if (!control_) { return; }
    const std::lock_guard<std::mutex> lock(vram_mutex_);
    const VramSnapshot reading = monitor_->latest();
    const auto d               = control_->decide(reading, pool_now_, frames_now_, vram_seconds(), idle);
    if (!d.grow && !d.shrink) { return; } // a grow may keep the count: an uneven pool evened at more bytes
    const std::uint32_t before = frames_now_;
    const auto resized         = residency_->resize(d.frames, device_.stream, *vram_, growth_limit());
    if (resized.spilled != 0) { control_->note_spill(reading, pool_now_); }
    frames_now_                = resized.frames;
    pool_now_                  = residency_->pool_bytes();
    const VramSnapshot after   = monitor_->refresh();
    diagnostic(std::string(d.shrink ? "free VRAM fell to " : "free VRAM rose to ") +
               std::to_string(after.device_free >> 20) + " MiB: expert cache " + std::to_string(before) +
               " -> " + std::to_string(frames_now_) + " frames" +
               (resized.spilled != 0 ? " (a chunk placed in system memory was given back)"
                : resized.short_of_room ? " (free memory went while it grew)" : ""), DiagnosticLevel::Info);
    if (resized.spilled != 0) {
        diagnostic("expert frames: the chunk read as placed in system memory: " + resized.spill_readings,
                   DiagnosticLevel::Debug);
    }
    if (d.shrink && frames_now_ * 4 < startup_frames_ && !low_frames_warned_) {
        diagnostic("another program holds VRAM: the expert cache is down to " + std::to_string(frames_now_) + " of " +
                   std::to_string(startup_frames_) +
                   " frames, so decode is slower until that memory is released", DiagnosticLevel::Warning);
        low_frames_warned_ = true;
    }
    if (frames_now_ * 4 >= startup_frames_) { low_frames_warned_ = false; }
}

} // namespace infernix::models::qwen4::detail
