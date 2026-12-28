#include "serve/metrics.h"

#include "product/speculative_options.h"

#include <algorithm>
#include <array>
#include <charconv>
#include <chrono>
#include <cmath>
#include <iomanip>
#include <locale>
#include <sstream>
#include <string_view>
#include <tuple>
#include <utility>

namespace infernix::serve {
namespace {

constexpr std::array kBuckets{0.001, 0.002, 0.005, 0.01, 0.025, 0.05, 0.1,   0.25,  0.5,   1.0,
                              2.5,   5.0,   10.0,  20.0, 40.0,  80.0, 160.0, 320.0, 640.0, 1280.0};

std::string escape_label(std::string_view value) {
    std::string out;
    for (char c : value) {
        switch (c) {
        case '\\':
            out += "\\\\";
            break;
        case '"':
            out += "\\\"";
            break;
        case '\n':
            out += "\\n";
            break;
        default:
            out += c;
            break;
        }
    }
    return out;
}

} // namespace

void Metrics::Histogram::observe(double seconds) {
    if (!std::isfinite(seconds) || seconds < 0.0) { return; }
    ++bins[std::lower_bound(kBuckets.begin(), kBuckets.end(), seconds) - kBuckets.begin()];
    sum += seconds;
}

void Metrics::configure(std::string model, const EngineOptions& options,
                        const MemorySummary& memory, RuntimeStats baseline) {
    model_    = std::move(model);
    options_  = options;
    memory_   = memory;
    baseline_ = baseline;
    start_seconds_ =
        std::chrono::duration<double>(std::chrono::system_clock::now().time_since_epoch()).count();
}

Metrics::RequestCounts Metrics::counts() const {
    std::lock_guard lock(mutex_);
    return RequestCounts{.completed         = requests_.completed,
                         .cancelled         = requests_.cancelled,
                         .failed            = requests_.failed,
                         .rejected          = requests_.rejected,
                         .response_failures = requests_.response_failures};
}

void Metrics::first_token(const GenerationFirstTokenObservation& observation) {
    std::lock_guard lock(mutex_);
    requests_.ttft.observe(observation.prepare_seconds + observation.elapsed_since_submit_seconds);
}

void Metrics::done(const GenerationOutcome& outcome, std::optional<double> wall_seconds) {
    std::lock_guard lock(mutex_);
    if (outcome.finish_reason == FinishReason::Cancelled) {
        ++requests_.cancelled;
    } else {
        ++requests_.completed;
    }
    if (outcome.constraint) {
        const auto& c = *outcome.constraint;
        ++requests_.constraint_outcomes[c.terminated ? 0 : c.complete ? 1 : 2];
        ++requests_.constraint_cache[static_cast<unsigned>(c.cache)];
        requests_.constraint_prepare_seconds += c.prepare_seconds;
        requests_.constraint_compile_seconds += c.compile_seconds;
        requests_.constraint_wait_seconds += c.wait_seconds;
        requests_.constraint_mask_seconds += c.mask_seconds;
        requests_.constraint_matcher_seconds += c.matcher_seconds;
        requests_.constraint_positions += c.mask_positions;
        requests_.constraint_upload_bytes += c.mask_upload_bytes;
    }
    requests_.tool_arguments_unwrapped += outcome.tool_call_parse.arguments_unwrapped;
    requests_.tool_required_arguments_missing += outcome.tool_call_parse.required_arguments_missing;
    requests_.tool_notation_calls += outcome.tool_call_parse.notation_calls;
    requests_.tool_repeated_call_text += outcome.tool_call_parse.repeated_call_text ? 1U : 0U;
    requests_.repeated_answer_text += outcome.tool_call_parse.repeated_answer_text ? 1U : 0U;
    requests_.duration.observe(outcome.timings.total_seconds);
    if (wall_seconds) { requests_.wall.observe(*wall_seconds); }
    // A response of several generations (server-side tools) carries their summed queue wait.
    requests_.queue.observe(outcome.engine_timing.queue_wait_seconds);
    if (outcome.timings.max_output_gap_seconds) {
        requests_.output_pause.observe(*outcome.timings.max_output_gap_seconds);
    }
}

void Metrics::rejected(const RequestFailure& failure) {
    std::lock_guard lock(mutex_);
    if (failure_counts_as_cancelled(failure)) {
        ++requests_.cancelled;
    } else {
        ++requests_.rejected;
    }
}

void Metrics::failed(bool cancelled) {
    std::lock_guard lock(mutex_);
    if (cancelled) {
        ++requests_.cancelled;
    } else {
        ++requests_.failed;
    }
}

void Metrics::response_failed() {
    std::lock_guard lock(mutex_);
    ++requests_.response_failures;
}

void Metrics::reasoning(const ReasoningRestore& counts) {
    std::lock_guard lock(mutex_);
    requests_.reasoning.missing.tool_calls += counts.missing.tool_calls;
    requests_.reasoning.missing.answers += counts.missing.answers;
    requests_.reasoning.restored.tool_calls += counts.restored.tool_calls;
    requests_.reasoning.restored.answers += counts.restored.answers;
}

std::string Metrics::render(const RuntimeStats& stats, bool ready) const {
    Requests requests;
    {
        std::lock_guard lock(mutex_);
        requests = requests_;
    }
    std::ostringstream out;
    out.imbue(std::locale::classic());
    out << std::setprecision(17);
    const auto header = [&](std::string_view name, std::string_view type, std::string_view help) {
        out << "# HELP infernix_" << name << ' ' << help << '\n'
            << "# TYPE infernix_" << name << ' ' << type << '\n';
    };
    const auto gauge = [&](std::string_view name, auto value, std::string_view help) {
        header(name, "gauge", help);
        out << "infernix_" << name << ' ' << value << '\n';
    };
    const auto counter = [&](std::string_view name, auto current, auto baseline,
                             std::string_view help) {
        header(name, "counter", help);
        out << "infernix_" << name << ' ' << current - baseline << '\n';
    };
    header("constraint_requests_total", "counter",
           "Settled constrained requests by language completion.");
    const char* outcomes[]    = {"terminated", "complete_interrupted", "incomplete_interrupted"};
    const char* cache_names[] = {"hit", "built", "waited"};
    for (std::size_t i = 0; i < 3; ++i)
        out << "infernix_constraint_requests_total{outcome=\"" << outcomes[i] << "\"} "
            << requests.constraint_outcomes[i] << '\n';
    header("constraint_cache_total", "counter",
           "Compilation cache access for settled constrained requests.");
    for (std::size_t i = 0; i < 3; ++i)
        out << "infernix_constraint_cache_total{result=\"" << cache_names[i] << "\"} "
            << requests.constraint_cache[i] << '\n';
    counter("constraint_prepare_seconds_total", requests.constraint_prepare_seconds, 0.0,
            "Observed constraint preparation work.");
    counter("constraint_compile_seconds_total", requests.constraint_compile_seconds, 0.0,
            "Observed grammar compiles run beside the prefill.");
    counter("constraint_wait_seconds_total", requests.constraint_wait_seconds, 0.0,
            "Observed time first masks waited for those compiles.");
    counter("constraint_mask_seconds_total", requests.constraint_mask_seconds, 0.0,
            "Observed CPU mask work, including lookahead rollback.");
    counter("constraint_matcher_seconds_total", requests.constraint_matcher_seconds, 0.0,
            "Observed matcher acceptance and discard work.");
    counter("constraint_mask_positions_total", requests.constraint_positions, 0,
            "Evaluated constrained prediction positions.");
    counter("constraint_mask_upload_bytes_total", requests.constraint_upload_bytes, 0,
            "Submitted mask payload bytes.");
    counter("constraint_draft_wait_seconds_total", stats.host_work.constraint_draft_wait_ns * 1e-9,
            baseline_.host_work.constraint_draft_wait_ns * 1e-9,
            "Draft-ready wait, counted once per batch.");
    gauge("engine_ready", ready ? 1 : 0, "Whether Engine can accept work.");
    gauge("server_start_time_seconds", start_seconds_,
          "Unix time at service attachment after warmup.");
    header("model_info", "gauge", "Resident model and speculative backend.");
    out << "infernix_model_info{model_name=\"" << escape_label(model_)
        << "\",speculative_backend=\""
        << product::speculative_backend_name(options_.speculative.backend) << "\",kv=\""
        << infernix::kv_cache_cli_name(options_.kv_cache) << "\"} 1\n";
    gauge("max_concurrency", options_.max_concurrency, "Maximum resident execution lanes.");
    gauge("decision_lanes", options_.decision_lanes,
          "Resident lanes, of max_concurrency, that only decisions take.");
    gauge("max_context_tokens", options_.max_context, "Per-request logical context limit.");
    gauge("spec_decode_draft_window", options_.speculative.draft_tokens,
          "Configured speculative draft window.");

#define GAUGE(field, name, help)   gauge(name, stats.field, help)
#define COUNTER(field, name, help) counter(name, stats.field, baseline_.field, help)
    GAUGE(running_requests, "requests_running", "Resident requests, including prefill and decode.");
    GAUGE(waiting_requests, "requests_waiting", "Requests waiting for initial admission.");
    GAUGE(paused_requests, "requests_paused", "Paused requests waiting for recovery.");
    GAUGE(prefilling_requests, "requests_prefilling", "Resident requests in initial prefill.");
    GAUGE(decode_ready_requests, "requests_decode_ready", "Resident requests ready for decode.");
    GAUGE(replaying_requests, "requests_replaying",
          "Resident requests rebuilding committed history.");
    GAUGE(materializing_requests, "requests_materializing",
          "Requests with a binding transaction in progress.");
    GAUGE(no_progress_seconds, "no_progress_seconds",
          "Seconds the Engine has held requests without completing any unit (0 while it progresses).");
    COUNTER(no_progress_recoveries, "no_progress_recoveries_total",
            "Stalls healed after two minutes by failing the running and paused requests.");
    COUNTER(device_memory_recoveries, "device_memory_recoveries_total",
            "Units that ran out of device memory, recovered by failing the running and paused requests.");
    COUNTER(workspace_overflow_recoveries, "workspace_overflow_recoveries_total",
            "Units that did not fit their workspace or plan (an engine defect), recovered by failing the running and "
            "paused requests.");
    COUNTER(prompt_tokens, "prompt_tokens_total",
            "Full input tokens counted once on initial binding.");
    COUNTER(reused_prompt_tokens, "prompt_tokens_cached_total",
            "Input tokens supplied by exact checkpoints.");
    COUNTER(computed_prefill_tokens, "prefill_tokens_total",
            "Initial input tokens actually computed, excluding Replay.");
    COUNTER(generated_tokens, "generation_tokens_total",
            "Committed output tokens, including first and control tokens.");
    COUNTER(committed_decode_tokens, "decode_tokens_total",
            "Committed decode/control tokens, excluding the first token.");
    COUNTER(replayed_tokens, "replayed_tokens_total", "History tokens recomputed during recovery.");
    COUNTER(decode_rounds, "decode_rounds_total", "Decode batch executions.");
    COUNTER(decode_row_rounds, "decode_row_rounds_total", "Sum of decode batch sizes.");
    COUNTER(preemptions, "preemptions_total", "Resource-pressure pauses.");
    COUNTER(ablation_gate_probes, "ablation_gate_probes_total",
            "Finished requests whose --dynamic-ablation gate was read.");
    COUNTER(ablation_gate_cuts, "ablation_gate_cuts_total",
            "Finished requests the --dynamic-ablation gate sent to the sidecar's cut.");
    COUNTER(snapshot_restores, "snapshot_restores_total",
            "Restores from a prefix-cache snapshot at the paused frontier.");
    COUNTER(replay_restores, "replay_restores_total", "Recovery operations that rebuild history.");
    COUNTER(root_selections, "root_selections_total", "Initial bindings without prefix reuse.");
    COUNTER(prefix_selections, "prefix_selections_total",
            "Initial bindings from a prefix-cache snapshot.");
    COUNTER(speculative_rounds, "spec_decode_rounds_total",
            "Native speculative verification rounds.");
    COUNTER(speculative_draft_tokens, "spec_decode_draft_tokens_total",
            "Draft tokens evaluated by native verification.");
    COUNTER(speculative_accepted_tokens, "spec_decode_accepted_tokens_total",
            "Draft tokens accepted by native verification.");
    COUNTER(speculative_fallback_steps, "spec_decode_fallback_steps_total",
            "Speculative fallback steps without drafts.");
    GAUGE(device_state_occupied_slots, "device_state_used_slots",
          "Occupied device StateImage slots.");
    gauge("device_state_capacity_slots",
          options_.max_concurrency + options_.context_cache.hybrid.device_snapshot_slots.value(),
          "Total device StateImage slots, including resident lanes.");
    GAUGE(device_main_kv_occupied_pages, "device_kv_used_pages",
          "Occupied physical Main KV pages, including retained history.");
    gauge("device_kv_capacity_pages", memory_.kv_capacity_page_groups,
          "Main KV pool capacity in pages.");
    GAUGE(device_backend_kv_occupied_pages, "device_backend_kv_used_pages",
          "Occupied speculative backend KV pages.");
    // The prefix cache's tree and Host tier (zero without the cache or without --host-context-mib).
    GAUGE(hybrid_tree_blocks, "prefix_cache_blocks", "Prefix-cache tree blocks, Device or Host.");
    GAUGE(hybrid_cached_blocks, "prefix_cache_device_blocks",
          "Prefix-cache tree blocks resident in Device KV.");
    GAUGE(hybrid_evictable_blocks, "prefix_cache_evictable_blocks",
          "Device-resident tree blocks no request holds.");
    GAUGE(hybrid_snapshots, "prefix_cache_snapshots", "Prefix-cache state snapshots, Device or Host.");
    GAUGE(hybrid_host_used_bytes, "host_context_used_bytes",
          "Host context-cache bytes in occupied slabs.");
    GAUGE(hybrid_host_capacity_bytes, "host_context_capacity_bytes", "Host context-cache capacity.");
    COUNTER(hybrid_snapshot_hits, "prefix_cache_snapshot_hits_total",
            "Admissions that resumed from a prefix-cache snapshot.");
    COUNTER(hybrid_evicted_blocks, "prefix_cache_evicted_blocks_total",
            "Tree blocks evicted from the prefix cache.");
    COUNTER(hybrid_host_snapshot_evictions, "host_context_snapshot_evictions_total",
            "Snapshots evicted from the Host tier.");
    COUNTER(hybrid_host_write_bytes, "host_context_write_bytes_total",
            "Bytes copied into the Host tier.");
    COUNTER(hybrid_host_restore_bytes, "host_context_restore_bytes_total",
            "Bytes restored from the Host tier.");
    // The SSD tier below it (zero without --ssd-context-gib).
    GAUGE(hybrid_ssd_capacity_bytes, "ssd_context_capacity_bytes", "SSD context-cache capacity.");
    GAUGE(hybrid_ssd_used_bytes, "ssd_context_used_bytes", "SSD context-cache bytes in occupied slabs.");
    COUNTER(hybrid_ssd_write_bytes, "ssd_context_write_bytes_total", "Bytes written to the SSD tier.");
    COUNTER(hybrid_ssd_read_bytes, "ssd_context_read_bytes_total", "Bytes read back from the SSD tier.");
    COUNTER(hybrid_ssd_promotions, "ssd_context_promotions_total",
            "Sources read from the SSD tier into the Host tier.");
    COUNTER(hybrid_ssd_promotion_room_waits, "ssd_context_promotion_room_waits_total",
            "Times an SSD promotion found no Host room and waited for write-backs in flight.");
    COUNTER(hybrid_ssd_snapshot_evictions, "ssd_context_snapshot_evictions_total",
            "Snapshots lost from the SSD tier.");
    // The VRAM expert cache (Qwen3.8-Flash-Next): a gauge for its size, counters for its traffic.
    if (stats.expert_cache) {
        const ExpertCacheTotals& e = *stats.expert_cache;
        const ExpertCacheTotals b  = baseline_.expert_cache.value_or(ExpertCacheTotals{});
        gauge("expert_cache_frames", e.frames,
              "VRAM expert-cache frames backed now, one routed expert each.");
        counter("expert_cache_routed_total", e.routed, b.routed, "Routed (layer, expert) uses.");
        counter("expert_cache_hits_total", e.hits, b.hits, "Routed uses served from a VRAM frame.");
        counter("expert_cache_promotions_total", e.promotions, b.promotions,
                "Experts copied into frames by the cache policy.");
        counter("expert_cache_landed_total", e.landed, b.landed,
                "Staged misses adopted into frames.");
        counter("expert_cache_duplicate_landings_total", e.duplicate_landings, b.duplicate_landings,
                "Live staged expert copies discarded because another frame already holds or is loading the key.");
        counter("expert_cache_cpu_served_total", e.cpu_served, b.cpu_served,
                "Misses computed by the CPU expert team.");
    }
#undef GAUGE
#undef COUNTER

    header("host_work_seconds_total", "counter",
           "Exclusive Engine Host phases, excluding device waits.");
    const auto host = [&](std::string_view phase, std::uint64_t value, std::uint64_t baseline) {
        out << "infernix_host_work_seconds_total{phase=\"" << phase << "\"} "
            << static_cast<double>(value - baseline) * 1e-9 << '\n';
    };
#define HOST(field) host(#field, stats.host_work.field##_ns, baseline_.host_work.field##_ns)
    HOST(engine_boundary);
    HOST(program_submit);
    HOST(program_post);
    HOST(engine_commit_output);
    HOST(engine_maintenance);
#undef HOST
    const std::array long_phases{
        std::tuple{"engine_boundary", &stats.host_work.long_boundary, &baseline_.host_work.long_boundary},
        std::tuple{"program", &stats.host_work.long_program, &baseline_.host_work.long_program},
        std::tuple{"engine_commit_output", &stats.host_work.long_commit_output, &baseline_.host_work.long_commit_output},
        std::tuple{"engine_maintenance", &stats.host_work.long_maintenance, &baseline_.host_work.long_maintenance}};
    header("host_long_phases_total", "counter",
           "Stretches of 20 ms or more of one Engine Host phase while a request held a lane.");
    for (const auto& [phase, now, then] : long_phases) {
        out << "infernix_host_long_phases_total{phase=\"" << phase << "\"} " << now->count - then->count << '\n';
    }
    header("host_long_phase_max_seconds", "gauge", "The longest such stretch since the warm-up; 0 when there was none.");
    for (const auto& [phase, now, then] : long_phases) {
        out << "infernix_host_long_phase_max_seconds{phase=\"" << phase << "\"} " << static_cast<double>(now->max_ns) / 1e9
            << '\n';
    }
    counter("device_wait_seconds_total", stats.host_work.device_wait_ns * 1e-9,
            baseline_.host_work.device_wait_ns * 1e-9,
            "Engine wall time waiting for device work, not kernel time.");
    // The Engine's execution units (RuntimeStats::execution): counts and wall time since startup,
    // the longest since the warm-up (the serve restarts the maxima after it). Seconds are ns / 1e9,
    // correctly rounded.
    const RuntimeExecutionLatency& run  = stats.execution;
    const RuntimeExecutionLatency& base = baseline_.execution;
    const std::array kinds{std::tuple{"prefill", &run.prefill, &base.prefill},
                           std::tuple{"replay", &run.replay, &base.replay},
                           std::tuple{"control", &run.control, &base.control},
                           std::tuple{"decode", &run.decode, &base.decode}};
    header("executions_total", "counter", "Engine execution units by kind.");
    for (const auto& [kind, now, then] : kinds) {
        out << "infernix_executions_total{kind=\"" << kind << "\"} " << now->count - then->count
            << '\n';
    }
    header("execution_seconds_total", "counter", "Engine execution units' wall time by kind.");
    for (const auto& [kind, now, then] : kinds) {
        out << "infernix_execution_seconds_total{kind=\"" << kind << "\"} "
            << static_cast<double>(now->total_ns - then->total_ns) / 1e9 << '\n';
    }
    header("execution_max_seconds", "gauge",
           "The longest execution unit since the warm-up, by kind.");
    for (const auto& [kind, now, then] : kinds) {
        out << "infernix_execution_max_seconds{kind=\"" << kind << "\"} "
            << static_cast<double>(now->max_ns) / 1e9 << '\n';
    }
    // Decode rounds by batch size, the sizes the lanes allow.
    header("decode_batch_rounds_total", "counter", "Decode rounds by batch size.");
    for (std::uint32_t b = 1; b <= options_.max_concurrency; ++b) {
        out << "infernix_decode_batch_rounds_total{batch=\"" << b << "\"} "
            << run.decode_by_batch[b - 1].count - base.decode_by_batch[b - 1].count << '\n';
    }
    header("decode_batch_seconds_total", "counter", "Decode rounds' wall time by batch size.");
    for (std::uint32_t b = 1; b <= options_.max_concurrency; ++b) {
        out << "infernix_decode_batch_seconds_total{batch=\"" << b << "\"} "
            << static_cast<double>(run.decode_by_batch[b - 1].total_ns - base.decode_by_batch[b - 1].total_ns) / 1e9
            << '\n';
    }
    header("decode_batch_max_seconds", "gauge",
           "The longest decode round since the warm-up by batch size.");
    for (std::uint32_t b = 1; b <= options_.max_concurrency; ++b) {
        out << "infernix_decode_batch_max_seconds{batch=\"" << b << "\"} "
            << static_cast<double>(run.decode_by_batch[b - 1].max_ns) / 1e9 << '\n';
    }
    header("requests_total", "counter",
           "Generation attempts entering preparation, by terminal outcome.");
    for (const auto& [outcome, count] : std::array{
             std::pair{"completed", requests.completed}, std::pair{"cancelled", requests.cancelled},
             std::pair{"failed", requests.failed}, std::pair{"rejected", requests.rejected}}) {
        out << "infernix_requests_total{outcome=\"" << outcome << "\"} " << count << '\n';
    }
    counter("response_failures_total", requests.response_failures, 0U,
            "Response rendering, storage or transport failures after generation settlement.");
    // Assistant messages by kind: `tool_call` counts every tool-call message without reasoning, `answer`
    // only answers whose response from this server had reasoning.
    const auto by_message = [&](std::string_view name, const ReasoningCounts& counts, std::string_view help) {
        header(name, "counter", help);
        out << "infernix_" << name << "{message=\"tool_call\"} " << counts.tool_calls << '\n'
            << "infernix_" << name << "{message=\"answer\"} " << counts.answers << '\n';
    };
    by_message("chat_reasoning_missing_total", requests.reasoning.missing,
               "Chat Completions assistant messages received without reasoning: every tool-call message, and "
               "answers whose response from this server had reasoning.");
    by_message("chat_reasoning_restored_total", requests.reasoning.restored,
               "Of those, messages given back the reasoning this server generated (--restore-reasoning).");
    counter("tool_call_arguments_unwrapped_total", requests.tool_arguments_unwrapped, 0U,
            "Generated tool calls whose only parameter, an undeclared `arguments`, held the whole argument "
            "object and was unwrapped.");
    counter("tool_call_required_arguments_missing_total", requests.tool_required_arguments_missing, 0U,
            "Generated tool calls whose arguments leave out a property their declared tool's schema requires "
            "(published as written; strict tools cannot).");
    counter("tool_call_repeated_text_total", requests.tool_repeated_call_text, 0U,
            "Requests ended inside a tool call whose text only repeated itself (finish reason: the output limit).");
    counter("constrained_answer_repeated_text_total", requests.repeated_answer_text, 0U,
            "Requests ended inside a string of a JSON answer that only repeated itself (finish reason: the output limit).");
    counter("tool_call_notation_total", requests.tool_notation_calls, 0U,
            "Generated tool calls read from an XML notation the model was not given (Inkling 2: a text block of "
            "<invoke name=...> calls).");
    const auto histogram = [&](std::string_view name, const Histogram& value,
                               std::string_view help) {
        header(name, "histogram", help);
        std::uint64_t count = 0;
        for (std::size_t i = 0; i < value.bins.size(); ++i) {
            count += value.bins[i];
            out << "infernix_" << name << "_bucket{le=\"";
            if (i == kBuckets.size()) {
                out << "+Inf";
            } else {
                // The bound's shortest round-trip text ("0.1", not 17 digits' "0.10000000000000001"): stable label
                // text for string-keyed dashboards and diffs.
                char bound[32];
                const auto written = std::to_chars(bound, bound + sizeof(bound), kBuckets[i]);
                out.write(bound, written.ptr - bound);
            }
            out << "\"} " << count << '\n';
        }
        out << "infernix_" << name << "_sum " << value.sum << '\n'
            << "infernix_" << name << "_count " << count << '\n';
    };
    histogram("time_to_first_token_seconds", requests.ttft,
              "Preparation through first committed token; observed once, before completion.");
    histogram("request_duration_seconds", requests.duration,
              "Generation request duration through settlement, including cancellation.");
    histogram("request_wall_seconds", requests.wall,
              "Whole wall time of settled generation requests, from the server taking the request to its "
              "settlement, hosted-tool waits and the gaps between a response's generations included.");
    histogram("request_queue_seconds", requests.queue,
              "Initial Engine queue wait of settled generation requests.");
    histogram("output_pause_max_seconds", requests.output_pause,
              "Longest wall time between two successive output commits of a settled generation request, after "
              "its first token; requests with fewer than two commits are not observed.");
    return out.str();
}

} // namespace infernix::serve
