// The wide workspace and its plan (design §19.3.7 VRAM item 1; candidates QG-01): ProgramImpl's members declared in program_impl.h.

#include "models/qwen4/program/program_impl.h"

namespace infernix::models::qwen4::detail {

std::uint64_t ProgramImpl::fit_wide_work_to_cache(std::uint32_t frames, std::uint32_t nominal) {
    if (wide_work_ == 0 || frames == 0) { return 0; }
    const std::uint32_t growth = kv_growth_frames();
    const auto now             = residency_->lend_capacity(frames);
    const auto smallest        = residency_->lend_capacity(frames - std::min(frames, growth));
    const auto nominal_lends   = residency_->lend_capacity(nominal - std::min(nominal, growth));
    smallest_chunk_            = chunk_lent_by(std::min(smallest_chunk_, chunk_), smallest);
    if (options_.reproducible) {
        nominal_chunk_  = chunk_lent_by(nominal_chunk_, nominal_lends);
        smallest_chunk_ = std::min(smallest_chunk_, nominal_chunk_);
    }
    chunk_     = options_.free_cache_resume ? chunk_lent_by(chunk_, now) : smallest_chunk_;
    wide_work_ = chunk_ > plan_.static_columns ? wide_need(chunk_) : 0;
    const bool nominal_binds = options_.reproducible && chunk_ == nominal_chunk_;
    const auto& lent         = options_.free_cache_resume ? now : nominal_binds ? nominal_lends : smallest;
    // Without free cache resume the chunk never moves, nor do a walk's MoE groups: their budget is what this
    // cache lends at its smallest (or nominal) beside a full span's walk area, the ring's least and a frame.
    if (!options_.free_cache_resume) { walk_budget_ = walk_room(lent.frames * lent.pitch); }
    return lent.frames * lent.pitch;
}

void ProgramImpl::fit_calls_to_cache() {
    if (!options_.free_cache_resume || !options_.expert_cache || wide_work_ == 0 || residency_->frames() == 0) { return; }
    if (stream_lease_.valid() || work_lease_.valid() || wide_fallback_.p != nullptr || wide_active_) { return; }
    const std::uint64_t pitch    = residency_->lend_pitch();
    const std::uint64_t lendable = residency_->lendable_bytes();
    const std::size_t need       = pending_wide_bytes(0);
    if (need == 0 || need + pitch <= lendable) { return; }
    const std::int32_t chunk = widest_fitting_chunk(chunk_, [&](std::int32_t width) {
        return wide_need(width) + pitch <= lendable;
    });
    diagnostic("prefill chunk " + std::to_string(chunk_) + " -> " + std::to_string(chunk) +
                   " for the prompts in progress: the expert cache can lend " + std::to_string(lendable >> 20) +
                   " MiB now",
               DiagnosticLevel::Debug);
    chunk_     = chunk;
    wide_work_ = chunk_ > plan_.static_columns ? wide_need(chunk_) : 0;
    std::vector<std::uint32_t> cuts;
    for (std::uint32_t i = 0; i < options_.max_concurrency; ++i) {
        Lane& lane = lanes_[i];
        if (lane.phase != Phase::Prefill || lane.next_call >= lane.calls.size()) { continue; }
        // A call in flight has advanced next_call; its end is where the next call starts.
        const std::uint32_t from = lane.next_call > 0 ? lane.calls[lane.next_call - 1] : lane.state_tokens;
        const std::uint32_t end  = lane.calls.back();
        cuts.clear();
        for (const runtime::prefix_cache::PlannedTap& tap : lane.prefix.taps) {
            if (tap.placement == runtime::prefix_cache::TapPlacement::Exact && tap.position > from && tap.position < end) {
                cuts.push_back(tap.position);
            }
        }
        // A replaying lane keeps the cuts the original pass made (a reasoning close inside a call's span): its replan
        // must keep them where the cached taps no longer say so (RX-1323).
        if (lane.replay && lane.splits_epoch == lane.epoch) {
            for (const std::uint32_t split : lane.splits) {
                if (split > from && split < end) { cuts.push_back(split); }
            }
            std::sort(cuts.begin(), cuts.end());
            cuts.erase(std::unique(cuts.begin(), cuts.end()), cuts.end());
        }
        const auto ends = prefix::segment_ends(from, end, static_cast<std::uint32_t>(chunk_), cuts);
        lane.calls.resize(lane.next_call);
        lane.calls.insert(lane.calls.end(), ends.begin(), ends.end());
    }
}

void ProgramImpl::refit_chunk_for_binding(std::uint64_t reserved) {
    if (loaded_chunk_ == 0) { loaded_chunk_ = chunk_; }
    if (!options_.free_cache_resume || !options_.expert_cache || loaded_chunk_ <= plan_.static_columns) { return; }
    if (stream_lease_.valid() || work_lease_.valid() || wide_fallback_.p != nullptr || wide_active_) { return; }
    for (std::uint32_t i = 0; i < options_.max_concurrency; ++i) {
        if (lanes_[i].phase == Phase::Prefill) { return; }
    }
    const std::uint64_t pitch    = residency_->lend_pitch();
    const std::uint64_t lendable = residency_->lendable_bytes();
    const std::int32_t chunk     = widest_fitting_chunk(loaded_chunk_, [&](std::int32_t width) {
        return wide_need(width) + pitch + reserved <= lendable;
    });
    if (chunk == chunk_) { return; }
    diagnostic("prefill chunk " + std::to_string(chunk_) + " -> " + std::to_string(chunk) + ": the expert cache can lend " +
                   std::to_string(lendable >> 20) + " MiB now",
               DiagnosticLevel::Debug);
    chunk_     = chunk;
    wide_work_ = chunk_ > plan_.static_columns ? wide_need(chunk_) : 0;
}

void ProgramImpl::enter_wide(std::int32_t columns, testing::WideSite site, std::size_t planned) {
    DeviceSpan span{};
    // This scope's need (its plan with kWideSlack; on the lossless route the formula's for its columns), and a
    // lease for the prefilling lanes' remaining calls (one too small for this scope is lent again).
    const std::size_t need =
        planner_ ? planned + kWideSlack
                 : (columns >= chunk_ ? wide_work_
                                      : std::min(wide_work_, workspace_bytes(c_, options_, plan_, plan_.lanes, columns)));
    if (stream_lease_.valid() && stream_wide_bytes_ >= need) {
        span = {stream_wide_lease_.memory.data, need};
    } else {
        if (work_lease_.valid() && work_lease_.memory.bytes < need) {
            residency_->give_back(work_lease_, device_.stream);
            work_lease_ = {};
        }
        if (wide_fallback_.p != nullptr && wide_fallback_.bytes < need) {
            device_.synchronize(); // the earlier calls' kernels may still read it
            wide_fallback_ = DeviceBuffer{};
        }
        if (!work_lease_.valid() && wide_fallback_.p == nullptr) {
            const std::size_t lend = std::max(need, pending_wide_bytes(columns));
            if (residency_->frames() > 0 && lend + residency_->lend_pitch() <= residency_->lendable_bytes()) {
                const cudaStream_t writers[] = {device_.stream};
                work_lease_ = residency_->lend(lend, device_.stream, writers);
            } else {
                diagnostic("the prefill workspace could not be lent from the expert cache; " +
                               std::to_string(lend >> 20) + " MiB are allocated for the prompt",
                           DiagnosticLevel::Warning);
                // The cache shrank under VRAM pressure: a failed allocation fails this prompt's
                // requests, not the Engine.
                try {
                    wide_fallback_ = DeviceBuffer(lend);
                } catch (const std::exception& error) {
                    throw runtime::RecoverableExecutionError(
                        "the prefill workspace (" + std::to_string(lend >> 20) +
                        " MiB) could neither be lent from the expert cache nor allocated (" + error.what() +
                        "); a smaller --prefill-chunk needs less");
                }
            }
        }
        span = work_lease_.valid() ? DeviceSpan{work_lease_.memory.data, need} : DeviceSpan{wide_fallback_.p, need};
    }
    wide_arena_ = std::make_unique<WorkspaceArena>(span);
    std::swap(*work_, *wide_arena_);
    wide_active_ = true;
    wide_scope_  = testing::WideScope{.site = site, .columns = columns, .inner = columns, .planned = planned};
}

void ProgramImpl::return_stream_lease() {
    if (!stream_lease_.valid() || walk_.active) { return; }
    expert_stream_->require_retired();
    const auto stream_ring_frames = stream_lease_.count;
    const auto stream_wide_frames = stream_wide_lease_.count;
    const auto stream_walk_frames = stream_walk_lease_.count;
    const auto frames             = stream_ring_frames + stream_wide_frames + stream_walk_frames;
    residency_->give_back(stream_lease_, device_.stream);
    residency_->give_back(stream_wide_lease_, device_.stream);
    residency_->give_back(stream_walk_lease_, device_.stream);
    stream_lease_         = {};
    stream_ring_bytes_    = 0;
    stream_wide_bytes_    = 0;
    stream_walk_bytes_    = 0;
    const auto& now       = expert_stream_->stats();
    const auto streamed   = now.streamed - stream_at_lease_.streamed;
    const auto copies     = now.copies - stream_at_lease_.copies;
    const auto split      = forward_->split_stats();
    char line[480];
    std::snprintf(line, sizeof(line),
                  "prefill expert stream: %llu experts (%.2f GiB, %llu read from the SSD) in %llu copies through "
                  "%u lent frames (wide arena %u, ring %u, walk %u); CPU split: %llu experts on the CPU, %llu "
                  "gated copies; n-gram rows of %llu walk chunks read during the previous span",
                  static_cast<unsigned long long>(streamed),
                  static_cast<double>(now.bytes - stream_at_lease_.bytes) / (1ULL << 30),
                  static_cast<unsigned long long>(now.ssd - stream_at_lease_.ssd),
                  static_cast<unsigned long long>(copies), frames, stream_wide_frames, stream_ring_frames,
                  stream_walk_frames,
                  static_cast<unsigned long long>(split.cpu_experts - split_at_lease_.cpu_experts),
                  static_cast<unsigned long long>(split.streamed_experts - split_at_lease_.streamed_experts),
                  static_cast<unsigned long long>(walk_prefetched_chunks_ - prefetched_at_lease_));
    diagnostic(line, DiagnosticLevel::Debug);
    // The copy-ahead (ExpertStream::plan_ahead): how well the guess served the gated layers.
    if (const auto ahead = now.ahead - stream_at_lease_.ahead; ahead > 0) {
        const auto heavy = now.heavy - stream_at_lease_.heavy;
        const auto used  = now.ahead_used - stream_at_lease_.ahead_used;
        const auto late  = now.late - stream_at_lease_.late;
        std::snprintf(line, sizeof(line),
                      "prefill copy-ahead: %llu experts ahead, %llu of them routed (precision %.3f); %llu of %llu heavy "
                      "experts ahead (recall %.3f); %llu copied after their layer's routing",
                      static_cast<unsigned long long>(ahead), static_cast<unsigned long long>(used),
                      static_cast<double>(used) / static_cast<double>(ahead),
                      static_cast<unsigned long long>(now.heavy_ahead - stream_at_lease_.heavy_ahead),
                      static_cast<unsigned long long>(heavy),
                      heavy > 0 ? static_cast<double>(now.heavy_ahead - stream_at_lease_.heavy_ahead) / static_cast<double>(heavy) : 0.0,
                      static_cast<unsigned long long>(late));
        diagnostic(line, DiagnosticLevel::Debug);
    }
}

void ProgramImpl::run_decode(std::int32_t batch, std::int32_t position, DecodeGraph& graph, bool screened) {
    const cudaStream_t s = device_.stream;
    if (one_column_divisor() != 0) { *reinterpret_cast<std::int32_t*>(host_io() + io_layout_.divisor) = plain_divisor(position); }
    stage_miss_costs();
    upload_pinned(io_device_.p, io_host_.data(), io_layout_.ngram, s);
    if (cpu_service_) { cpu_service_->wake(); } // its first request comes within this round
    settle_round(); // a deferred update precedes the next forward
    residency_->before_round(s, /*landing=*/true, /*walking=*/walk_.active);
    // The lossless route runs eagerly (its experts' pass reads job counts on the host).
    if (c_.lossless) {
        decode_graph_body(batch, screened);
    } else {
        replay(graph, [&] { decode_graph_body(batch, screened); });
    }
}

bool ProgramImpl::screened_round(std::span<const std::uint32_t> lanes, std::int32_t columns) const {
    if (!screened_head_ || c_.lossless || columns > ops::kCertifiedHeadMaxColumns || parameters_.head_lora.present() || parameters_.always_head_lora.present()) { return false; }
    for (std::size_t b = 0; b < lanes.size(); ++b) {
        const Lane& lane              = lanes_[lanes[b]];
        const ops::SamplingConfig& sc = lane.sampling;
        if ((sc.temperature > 0.0F && sc.full_vocabulary) || sc.frequency_penalty != 0.0F || lane.constraint != nullptr) { return false; }
    }
    return true;
}

bool ProgramImpl::stage_head(std::span<const std::uint32_t> lanes, std::int32_t columns) {
    const bool screened = screened_round(lanes, columns);
    std::fill_n(reinterpret_cast<std::int32_t*>(host_io() + io_layout_.mask_slots), ops::kCertifiedHeadMaxColumns, -1);
    staged_masks_.fill(std::nullopt); // of a round that failed before its draw
    // Every column gets the most that a row of the round needs. The best rows a draw reads are the best of those it may still take: an open thinking bans up to
    // kBannedTokens of them behind the head. A presence penalty lowers a token by its size, or raises it.
    constexpr std::int32_t kBannedTokens = 4; // SamplingConfig::reasoning_ends and reasoning_withheld, and one to spare
    constexpr std::int32_t kDrawn = 20; // of SamplingConfig::top_k, whose 0 means as many
    std::int32_t ranks = 1;
    float slack        = 0.0F;
    for (std::size_t b = 0; screened && b < lanes.size(); ++b) {
        const ops::SamplingConfig& sc = lanes_[lanes[b]].sampling;
        ranks = std::max(ranks, sc.temperature <= 0.0F ? 1 : sc.top_k >= 1 && sc.top_k < kDrawn ? sc.top_k : kDrawn);
        slack = std::max(slack, std::fabs(sc.presence_penalty));
    }
    std::fill_n(reinterpret_cast<std::int32_t*>(host_io() + io_layout_.head_ranks), ops::kCertifiedHeadMaxColumns, ranks + kBannedTokens);
    std::fill_n(reinterpret_cast<float*>(host_io() + io_layout_.head_slack), ops::kCertifiedHeadMaxColumns, slack);
    return screened;
}

} // namespace infernix::models::qwen4::detail
