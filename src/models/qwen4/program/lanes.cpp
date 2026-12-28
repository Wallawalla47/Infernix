// Lane bookkeeping, diagnostics, release and the host I/O staging of a call: ProgramImpl's members declared in program_impl.h.

#include "models/qwen4/program/program_impl.h"

namespace infernix::models::qwen4::detail {

void ProgramImpl::trace_round(RouteTraceKind kind, std::int32_t rows, std::int32_t width, std::uint32_t tokens,
                     std::size_t budget, std::uint32_t position, std::span<const std::uint8_t> live,
                     std::span<const std::int32_t> lanes, std::int32_t first_column) {
    if (!trace_) { return; }
    // `first_column`: the round's first column of the route log (a pair call's tail).
    const std::int32_t* routes =
        residency_->route_host() + static_cast<std::size_t>(c_.moe.top_k) * static_cast<std::size_t>(first_column);
    trace_->append({.kind     = kind,
                    .rows     = static_cast<std::uint32_t>(rows),
                    .width    = static_cast<std::uint32_t>(width),
                    .tokens   = tokens,
                    .budget   = static_cast<std::uint32_t>(std::min<std::size_t>(budget, 0xFFFFFFFFU)),
                    .position = position,
                    .frames   = residency_->frames()},
                   lanes.empty() ? std::span<const std::int32_t>(host_lanes_.data(), static_cast<std::size_t>(rows))
                                 : lanes,
                   live, routes, residency_->route_stride());
}

void ProgramImpl::report_cache(const Lane& lane) noexcept {
    try {
        const auto& at_admission = lane.cache_at_admission;
        const auto& s       = residency_->stats();
        const auto routed   = s.routed - at_admission.routed;
        const auto hits     = s.hits - at_admission.hits;
        const auto promoted = s.promotions - at_admission.promotions;
        const auto landed   = s.landed - at_admission.landed;
        const auto cpu      = cpu_service_ ? cpu_service_->served_experts() - lane.cpu_served_at_admission : 0;
        // The free memory the frames are sized against: past the OS budget (--vram-past-budget) the driver's own
        // reading is 0.
        std::size_t free_vram = 0, total_vram = 0;
        if (vram_) {
            free_vram = static_cast<std::size_t>(vram_->query().device_free);
        } else if (cudaMemGetInfo(&free_vram, &total_vram) != cudaSuccess) {
            free_vram = 0;
        }
        // The process's RAM beside the plan (candidates §22 RAM comparison: the engines' totals were only derived).
        const HostMemorySnapshot ram = host_memory_snapshot();
        constexpr double kGiB        = 1024.0 * 1024.0 * 1024.0;
        char text[640];
        std::snprintf(text, sizeof(text),
                      "expert cache: %u frames; request %.1f%% of %llu routed experts hit, %llu promotions, "
                      "%llu landed, %llu misses CPU-served (the CPU team at %.2fx its measured rates' time); since "
                      "start %.1f%%; VRAM free %zu MiB; RAM: process %.1f GiB private, %.1f GiB resident, %.1f of "
                      "%.1f GiB free",
                      residency_->frames(), routed ? 100.0 * static_cast<double>(hits) / static_cast<double>(routed) : 0.0,
                      static_cast<unsigned long long>(routed), static_cast<unsigned long long>(promoted),
                      static_cast<unsigned long long>(landed),
                      static_cast<unsigned long long>(cpu), cpu_service_ ? cpu_service_->time_ratio() : 1.0,
                      s.routed ? 100.0 * static_cast<double>(s.hits) / static_cast<double>(s.routed) : 0.0,
                      free_vram >> 20, static_cast<double>(ram.process_private) / kGiB,
                      static_cast<double>(ram.process_resident) / kGiB, static_cast<double>(ram.available_physical) / kGiB,
                      static_cast<double>(ram.total_physical) / kGiB);
        diagnostic(text, DiagnosticLevel::Debug);
        if (tier_) {
            // The tier's counters as of the last round boundary.
            const auto& t = tier_->stats();
            const auto& a = lane.tier_at_admission;
            const auto reads = t.demand_reads - a.demand_reads;
            std::snprintf(text, sizeof(text),
                          "SSD expert tier: request %llu expert reads (%.2f GiB, mean %.2f ms), %llu failed; %llu "
                          "read for the prefill stream (%.2f GiB), %llu failed; %llu "
                          "fetched (%llu from RAM slots, %llu copied from unpinned records); %llu served in place "
                          "from unpinned records; %llu admitted to RAM, %llu kept in free unpinned records, %llu demoted "
                          "from VRAM, %llu promoted from unpinned records",
                          static_cast<unsigned long long>(reads),
                          static_cast<double>(reads) * static_cast<double>(residency_->frame_bytes()) / (1ULL << 30),
                          reads ? 1e-6 * static_cast<double>(t.read_ns - a.read_ns) / static_cast<double>(reads) : 0.0,
                          static_cast<unsigned long long>(t.demand_failures - a.demand_failures),
                          static_cast<unsigned long long>(t.stream_reads - a.stream_reads),
                          static_cast<double>(t.stream_reads - a.stream_reads) *
                              static_cast<double>(residency_->frame_bytes()) / (1ULL << 30),
                          static_cast<unsigned long long>(t.stream_failures - a.stream_failures),
                          static_cast<unsigned long long>(t.fetch_records - a.fetch_records),
                          static_cast<unsigned long long>(t.fetch_from_ram - a.fetch_from_ram),
                          static_cast<unsigned long long>(t.unpinned_copies - a.unpinned_copies),
                          static_cast<unsigned long long>(t.unpinned_served - a.unpinned_served),
                          static_cast<unsigned long long>(t.admitted - a.admitted),
                          static_cast<unsigned long long>(t.record_fills - a.record_fills),
                          static_cast<unsigned long long>(s.demotions - at_admission.demotions),
                          static_cast<unsigned long long>(s.unpinned_promotions - at_admission.unpinned_promotions));
            diagnostic(text, DiagnosticLevel::Debug);
            // Where the reads came from: the keys that left both tiers this request, by cause.
            const auto& l  = tier_->controller().losses();
            const auto& la = lane.losses_at_admission;
            std::snprintf(text, sizeof(text),
                          "SSD expert tier: request lost %llu experts to the SSD: %llu VRAM victims unpublished "
                          "(loans, shrinks, evicted loading), %llu without a demotion slot, %llu not worth one; %llu "
                          "RAM-only experts evicted",
                          static_cast<unsigned long long>((l.unpublished - la.unpublished) + (l.no_slot - la.no_slot) +
                                                          (l.unworthy - la.unworthy) +
                                                          (l.residents_evicted - la.residents_evicted)),
                          static_cast<unsigned long long>(l.unpublished - la.unpublished),
                          static_cast<unsigned long long>(l.no_slot - la.no_slot),
                          static_cast<unsigned long long>(l.unworthy - la.unworthy),
                          static_cast<unsigned long long>(l.residents_evicted - la.residents_evicted));
            diagnostic(text, DiagnosticLevel::Debug);
            std::snprintf(text, sizeof(text),
                          "SSD expert tier: request's loans and shrinks evicted %llu experts with a RAM copy and %llu "
                          "without; %llu shadows before the last loan, %zu now, %zu RAM-only; %llu refill reads failed "
                          "(copied over the link); %llu demotions copied over the link since start",
                          static_cast<unsigned long long>(s.loan_victims_kept - at_admission.loan_victims_kept),
                          static_cast<unsigned long long>(s.loan_victims_lost - at_admission.loan_victims_lost),
                          static_cast<unsigned long long>(s.shadows_at_loan), tier_->controller().shadow_count(),
                          tier_->controller().resident_count() - tier_->controller().shadow_count(),
                          static_cast<unsigned long long>(s.refill_fallbacks),
                          static_cast<unsigned long long>(s.d2h_demotions));
            diagnostic(text, DiagnosticLevel::Debug);
        }
    } catch (...) {}
}

void ProgramImpl::report_lane_cost(std::int32_t lanes, std::uint64_t record_stride) noexcept {
    if (record_stride == 0) { return; } // resident experts: no expert cache, no frames to count
    try {
        const auto n         = static_cast<std::size_t>(lanes);
        const bool fixed_kv  = options_.kv_capacity_tokens != 0;
        const std::size_t kv = fixed_kv ? 0 : kv_span_.bytes / n;
        // The feature buffer's call region (one window) is shared; its round region is per lane.
        const std::size_t dflash_round =
            plan_.dflash2 ? 2ULL * plan_.dflash2_config->feature_width(c_.hidden_size) *
                                static_cast<std::size_t>(plan_.dflash_round_columns)
                          : 0;
        const std::size_t state =
            (state_backing_.bytes + ple_backing_.bytes + tails_backing_.bytes + logits32_.bytes + logits16_.bytes +
             token_counts_.bytes + records_backing_.bytes + ple_records_.bytes + qsa_records_.bytes +
             mtp_residuals_.bytes + mtp_saved_.bytes + mtp_chain_.bytes + mtp_records_.bytes +
             dflash_ring_backing_.bytes + dflash_round) /
            n;
        // The workspace grows with the lane count by its sampling, acceptance and drafter rows:
        // the mean step from one lane to this count, or the second lane's at one lane.
        const std::size_t wide   = workspace_capacity(lanes > 1 ? lanes : 2);
        const std::size_t narrow = workspace_capacity(1);
        const std::size_t workspace = wide > narrow ? (wide - narrow) / (lanes > 1 ? n - 1 : 1) : 0;
        const double lane_frames = static_cast<double>(kv + state + workspace) /
                                   static_cast<double>(std::max<std::uint64_t>(record_stride, 1));
        char kv_text[64];
        if (fixed_kv) {
            std::snprintf(kv_text, sizeof(kv_text), "KV in the fixed --kv-capacity pool");
        } else {
            std::snprintf(kv_text, sizeof(kv_text), "KV %zu MiB", kv >> 20);
        }
        char text[320];
        std::snprintf(text, sizeof(text),
                      "expert cache: %u frames of %.2f MiB at %d lane%s; each lane holds %.1f frames (%s; "
                      "recurrent state, records and workspace %zu MiB)",
                      residency_->frames(), static_cast<double>(record_stride) / 1048576.0, lanes,
                      lanes == 1 ? "" : "s", lane_frames, kv_text, (state + workspace) >> 20);
        diagnostic(text, DiagnosticLevel::Debug);
    } catch (...) {}
}

void ProgramImpl::report_ngram(const Lane& lane) noexcept {
    try {
        const auto& n = lane.ngram;
        char text[192];
        std::snprintf(text, sizeof(text),
                      "n-gram rows: %llu requested, %.1f%% host-cache hits, %llu NVMe reads, %.1f ms of reads",
                      static_cast<unsigned long long>(n.rows),
                      n.rows ? 100.0 * static_cast<double>(n.hits) / static_cast<double>(n.rows) : 0.0,
                      static_cast<unsigned long long>(n.reads), static_cast<double>(n.read_ns) * 1e-6);
        std::string line = text;
        if (const auto& g = lane.gate; g.rounds > 0) {
            std::uint64_t waits[2] = {};
            CUDA_CHECK(cudaMemcpyAsync(waits, static_cast<const std::byte*>(gate_stats_.p) + kGateStatsBytes * lane_index(lane),
                                       sizeof(waits), cudaMemcpyDeviceToHost, device_.stream));
            device_.synchronize();
            std::snprintf(text, sizeof(text),
                          "; %llu gated rounds: %llu NVMe reads (%.1f ms) behind the gate, the GPU waited in %llu "
                          "(mean %.1f us)",
                          static_cast<unsigned long long>(g.rounds), static_cast<unsigned long long>(g.reads),
                          static_cast<double>(g.read_ns) * 1e-6, static_cast<unsigned long long>(waits[1]),
                          waits[1] ? static_cast<double>(waits[0]) * 1e-3 / static_cast<double>(waits[1]) : 0.0);
            line += text;
        }
        diagnostic(line, DiagnosticLevel::Debug);
    } catch (...) {}
}

void ProgramImpl::probe_ngram_volume() noexcept {
    constexpr double kSlowReadsPerSecond = 200000.0;
    ngram_reads_per_second_              = 0.0;
    if (options_.ngram_in_ram) {
        try {
            char text[160];
            std::snprintf(text, sizeof text, "n-gram table: read into RAM in %.1f s, %.1f s of them waited for after the weights",
                          volume_.resident_read_seconds(), volume_.resident_waited_seconds());
            diagnostic(text, DiagnosticLevel::Debug);
            if (const std::string why = volume_.resident_lock_failure(); !why.empty()) {
                diagnostic("the n-gram table is in RAM but the OS would not lock it there (" + why +
                               "); it still serves rows, but under memory pressure the OS may page part of it out "
                               "and long prompts slow down",
                           DiagnosticLevel::Warning);
            }
        } catch (...) {}
        return;
    }
    try {
        const NgramVolume::ReadProbe probe = volume_.probe_reads();
        if (probe.reads == 0) { return; }
        const double rate       = probe.reads_per_second();
        ngram_reads_per_second_ = rate;
        // Seconds a 100K-token prompt spends reading rows at this rate.
        const double per_100k = NgramVolume::prompt_read_seconds(1e5, rate);
        char text[480];
        if (rate >= kSlowReadsPerSecond) {
            std::snprintf(text, sizeof text,
                          "n-gram volume read probe: %.0f reads/s (%zu threads, %zu reads in flight each; %zu reads), "
                          "about %.1f s of reads per 100K prompt tokens",
                          rate, NgramVolume::kReadThreads, NgramVolume::kParallelInFlight, probe.reads, per_100k);
            diagnostic(text, DiagnosticLevel::Debug);
        } else {
            std::snprintf(text, sizeof text,
                          "n-gram volume reads are slow: %.0f reads/s (%zu reads; fast NVMe drives read over 1,000,000), "
                          "so a 100K-token prompt spends about %.0f s reading n-gram rows; keep the table in RAM with "
                          "--ngram-residency ram if the experts fit beside it, or move the volume to a faster drive",
                          rate, probe.reads, per_100k);
            diagnostic(text, DiagnosticLevel::Warning);
        }
    } catch (...) {}
}

void ProgramImpl::charge_commit(std::span<const SequenceHandle> rows, Clock::time_point start, bool decode_round) {
    const std::uint64_t ns = elapsed_ns(start);
    for (const auto& row : rows) {
        Lane& lane = lanes_[ContractAccess::lane(row)];
        if (decode_round) {
            lane.decode_ns += ns;
            lane.decode_share_ns += ns / rows.size();
        } else {
            lane.prefill_ns += ns;
        }
    }
}

void ProgramImpl::keep_proposer(Lane& lane) noexcept {
    if (lane.proposer) {
        try {
            if (kept_proposers_.size() >= options_.max_concurrency) { kept_proposers_.erase(kept_proposers_.begin()); }
            kept_proposers_.push_back(std::move(lane.proposer));
        } catch (...) {} // no memory for the list: the index goes
    }
    lane.proposer.reset();
}

void ProgramImpl::withdraw_unpackable(std::uint32_t index) {
    if (options_.kv_cache != KvCacheStorage::Bf16Packed || scoring_) { return; }
    device_.synchronize();
    if (std::exchange(*unpackable_flag(index), 0) != 0) { lanes_[index].prefix.withdraw = true; }
}

void ProgramImpl::release(std::uint32_t index) noexcept {
    Lane& lane = lanes_[index];
    if (continuing_calls_ != 0) {
        // TEMPORARY (INFERNIX_TMP_CONTINUING_PROMPT, CF-01): the positive control of the arm.
        try {
            diagnostic("continuing prompts: " + std::to_string(continuing_calls_) +
                       " prefill calls left out of the expert cache's scores");
        } catch (...) {}
    }
    if (replay_clock_) {
        // TEMPORARY (INFERNIX_TMP_REPLAY_BENCH): the decode rounds' device time since startup, the
        // CPU waits inside it, and the residency's state (frozen once its warm rounds passed).
        try {
            replay_clock_->drain();
            unsigned long long wait_ns = 0;
            CUDA_CHECK(cudaMemcpy(&wait_ns, replay_wait_.p, sizeof(wait_ns), cudaMemcpyDeviceToHost));
            const double round_ms = replay_clock_->milliseconds(), wait_ms = static_cast<double>(wait_ns) * 1e-6;
            const auto rounds     = replay_clock_->rounds();
            diagnostic("replay bench: " + std::to_string(rounds) + " rounds, " + std::to_string(round_ms) +
                       " ms device time, " + std::to_string(wait_ms) + " ms CPU waits, " +
                       std::to_string(round_ms - wait_ms) + " ms less waits (" +
                       std::to_string(rounds != 0 ? (round_ms - wait_ms) / static_cast<double>(rounds) : 0.0) +
                       " ms a round); residency " + (residency_ && residency_->frozen() ? "frozen" : "not frozen"));
        } catch (...) {}
    }
    if (walk_.active && walk_.lane == index) { walk_abandon(); }
    if (stream_lease_.valid() && !prefilling_besides(index)) {
        try { return_stream_lease(); } catch (...) {}
    }
    if (!prefilling_besides(index)) {
        try { return_wide_work(); } catch (...) {}
    }
    try {
        withdraw_unpackable(index);
    } catch (...) { lane.prefix.withdraw = true; } // a failed device: whether the lane's rows are whole is unknown
    prefix_release(lane);
    lane.pages.clear();
    lane.reservation.reset();
    lane.row = KVExecutionRowLease{};
    lane.history.clear();
    lane.forced.clear();
    lane.history.shrink_to_fit();
    lane.rope = {};
    if (lane.vision) { vision_release(lane); }
    keep_proposer(lane);
    lane.readout.clear();
    lane.constraint.reset();
    lane.prompt.reset();
    lane.constraint_round.clear();
    lane.constraint_trace.clear();
    lane.ablation = {};
    lane.ablation_base.reset();
    try { set_lane_cut(index, false); } catch (...) {}
    lane.phase        = Phase::Free;
    lane.state_tokens = 0;
    lane.prefill_end  = 0;
    lane.replay       = false;
    lane.extent       = 0;
    ++revision_;
    kv_busy();
    try { shrink_kv(); } catch (...) {}
    // A cache a failure may have left wrong state in (prefix_withdraw could not tell its entries
    // apart) is emptied once no lane maps it.
    if (clear_prefix_on_release_ && prefix_ && !in_transaction() &&
        std::all_of(lanes_.begin(), lanes_.begin() + static_cast<std::ptrdiff_t>(options_.max_concurrency),
                    [](const Lane& other) { return other.phase == Phase::Free; })) {
        try { device_.synchronize(); } catch (...) {}
        prefix_->clear();
        prefix_withdrawal_       = {};
        paused_captures_.clear();
        clear_prefix_on_release_ = false;
    }
}

std::uint32_t ProgramImpl::kv_grow_pages() const noexcept {
    if (!kv_elastic_ || !residency_ || !residency_->elastic() || residency_->frames() == 0 ||
        (residency_->stats().lent_frames != 0 && !leases_returnable())) {
        return 0;
    }
    const std::uint32_t room = pool_->capacity_pages() - pool_->backed_pages();
    const std::uint64_t page_bytes =
        std::max<std::uint64_t>(1, kv_span_.bytes / std::max<std::uint32_t>(1, pool_->capacity_pages()));
    const std::uint64_t frame_room = static_cast<std::uint64_t>(residency_->frames()) * residency_->frame_bytes();
    const std::uint64_t slack      = residency_->pools() * ExpertResidency::kChunkBytes + 2 * kKvChunkBytes * plan_.pool.planes.size();
    const std::uint64_t usable     = frame_room > slack ? frame_room - slack : 0;
    return static_cast<std::uint32_t>(std::min<std::uint64_t>(room, usable / page_bytes));
}

void ProgramImpl::reset_slot(std::uint32_t slot) {
    // One launch: a driver call a range held a cold prompt's binding for about 80 of them (Qwen4-35B-A3B).
    zero_device_ranges(state_ranges(slot, false), device_.stream);
}

std::vector<DeviceRange> ProgramImpl::state_ranges(std::uint32_t slot, bool whole_windows) const {
    std::vector<DeviceRange> cleared;
    cleared.reserve(2ULL * c_.gdn_layers + (whole_windows ? 6ULL : 2ULL) * c_.attention_layers + 7U);
    for (std::uint32_t l = 0; l < c_.gdn_layers; ++l) {
        for (const Tensor& state : {gdn_->conv_slot(l, static_cast<std::int32_t>(slot)),
                                    gdn_->recurrent_slot(l, static_cast<std::int32_t>(slot))}) {
            cleared.push_back({state.data, state.bytes()});
        }
    }
    const std::size_t ple_bytes = static_cast<std::size_t>(width_) * span_ * 2;
    cleared.push_back({static_cast<std::byte*>(ple_backing_.p) + slot * ple_bytes, ple_bytes});
    const auto lanes            = static_cast<std::size_t>(options_.max_concurrency);
    const std::size_t tail_bytes = static_cast<std::size_t>(di_) * (r_ - 1) * 2;
    for (std::uint32_t l = 0; l < c_.attention_layers + (mtp_ ? 1U : 0U); ++l) {
        cleared.push_back({static_cast<std::byte*>(tails_backing_.p) + (l * lanes + slot) * tail_bytes, tail_bytes});
        // The window's tags: without them no earlier history's row is read.
        for (int plane = whole_windows ? 0 : 4; window_geometry_.present() && plane < 5; ++plane) {
            const std::size_t bytes = window_geometry_.lane_bytes(plane);
            cleared.push_back({static_cast<std::byte*>(window_backing_.p) + window_geometry_.plane_offset(l, plane) + slot * bytes,
                               bytes});
        }
    }
    return cleared;
}

void ProgramImpl::bind_token_counts(Lane& lane, std::uint32_t index) {
    const bool penalties     = lane.sampling.presence_penalty != 0.0F || lane.sampling.frequency_penalty != 0.0F;
    lane.sampling.token_counts =
        penalties ? static_cast<std::int32_t*>(token_counts_.p) + static_cast<std::size_t>(index) * token_domain_
                            : nullptr;
    if (lane.sampling.token_counts != nullptr) {
        CUDA_CHECK(cudaMemsetAsync(lane.sampling.token_counts, 0, 4ULL * token_domain_, device_.stream));
    }
}

void ProgramImpl::read_ngram_to(Lane& lane, std::int32_t count, std::byte* out) {
    const nvtx::ScopedRange rows_range(nvtx::Name::PleRows, nvtx::Category::Control, static_cast<std::uint64_t>(count));
    const std::size_t heads = hash_.heads();
    row_ids_.resize(static_cast<std::size_t>(count) * heads);
    hash_.row_ids(window_, static_cast<std::size_t>(count), row_ids_.data());
    const std::size_t row_bytes = ngram_table().row_bytes;
    const NgramVolume::Counters before = volume_.counters();
    volume_.read_rows(row_ids_, std::span<std::byte>(out, static_cast<std::size_t>(count) * heads * row_bytes));
    const NgramVolume::Counters& after = volume_.counters();
    lane.ngram.rows += after.rows - before.rows;
    lane.ngram.hits += after.hits - before.hits;
    lane.ngram.reads += after.reads - before.reads;
    lane.ngram.read_ns += after.read_ns - before.read_ns;
}

void ProgramImpl::stage_sequence(std::uint32_t lane, std::int32_t begin, std::int32_t width,
                        const std::vector<std::int32_t>& history, bool rows) {
    auto* ids       = reinterpret_cast<std::int32_t*>(host_io() + io_layout_.ids);
    auto* positions = reinterpret_cast<std::int32_t*>(host_io() + io_layout_.positions);
    auto* columns   = reinterpret_cast<std::int32_t*>(host_io() + io_layout_.columns);
    for (std::int32_t i = 0; i < width; ++i) {
        ids[i]       = history[static_cast<std::size_t>(begin + i)];
        positions[i] = begin + i;
    }
    columns[0] = width - 1;
    stage_call_rope(lanes_[lane], static_cast<std::uint32_t>(begin), width, width, 0, 1, 0);
    reinterpret_cast<std::int32_t*>(host_io() + io_layout_.slots)[0] = static_cast<std::int32_t>(lane);
    reinterpret_cast<std::int32_t*>(host_io() + io_layout_.rows)[0]  = static_cast<std::int32_t>(lane);
    if (rows) { stage_ngram(lanes_[lane], history, begin, width, 0); }
    host_lanes_[0] = static_cast<std::int32_t>(lane);
}

void ProgramImpl::stage_decode(std::span<const std::uint32_t> lanes, std::span<const std::int32_t> positions) {
    auto* ids     = reinterpret_cast<std::int32_t*>(host_io() + io_layout_.ids);
    auto* pos     = reinterpret_cast<std::int32_t*>(host_io() + io_layout_.positions);
    auto* columns = reinterpret_cast<std::int32_t*>(host_io() + io_layout_.columns);
    auto* slots   = reinterpret_cast<std::int32_t*>(host_io() + io_layout_.slots);
    auto* rows    = reinterpret_cast<std::int32_t*>(host_io() + io_layout_.rows);
    for (std::size_t b = 0; b < lanes.size(); ++b) {
        Lane& lane       = lanes_[lanes[b]];
        ids[b]           = lane.history[static_cast<std::size_t>(positions[b])];
        pos[b]           = positions[b];
        columns[b]       = static_cast<std::int32_t>(b);
        slots[b]         = static_cast<std::int32_t>(lanes[b]);
        rows[b]          = static_cast<std::int32_t>(lanes[b]);
        host_lanes_[b]   = static_cast<std::int32_t>(lanes[b]);
        stage_call_rope(lane, static_cast<std::uint32_t>(positions[b]), 1, static_cast<std::int32_t>(lanes.size()),
                        static_cast<std::int32_t>(b), static_cast<std::int32_t>(lanes.size()), static_cast<std::int32_t>(b));
    }
}

bool ProgramImpl::decode_rows_cached(std::span<const std::uint32_t> lanes, std::span<const std::int32_t> positions) {
    const std::int32_t context = static_cast<std::int32_t>(c_.ple.ngram.ngram_size) - 1;
    for (std::size_t b = 0; b < lanes.size(); ++b) {
        const Lane& lane = lanes_[lanes[b]];
        window_.clear();
        for (std::int32_t p = positions[b] - context; p <= positions[b]; ++p) {
            window_.push_back(p < 0 ? static_cast<std::int32_t>(c_.eos_token_id) : lane.history[static_cast<std::size_t>(p)]);
        }
        row_ids_.resize(hash_.heads());
        hash_.row_ids(window_, 1, row_ids_.data());
        if (!volume_.cached(row_ids_)) { return false; }
    }
    return true;
}

} // namespace infernix::models::qwen4::detail
