#include "serve/metrics.h"
#include "serve/metrics_json.h"
#include "serve/server_tools.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <chrono>
#include <iostream>
#include <fstream>
#include <memory>
#include <new>
#include <span>
#include <string_view>
#include <tuple>
#include <string>
#include <vector>

namespace {

using namespace infernix::serve;
using Json = nlohmann::json;

int check(bool condition, const char* message) {
    if (condition) { return 0; }
    std::cerr << message << '\n';
    return 1;
}

bool near(double actual, double expected, double tolerance = 1e-9) {
    return std::abs(actual - expected) <= tolerance;
}

MetricsFormat negotiated(std::string_view accept) { return select_metrics_format("", accept); }

// RX-333 (Accept media ranges and qvalues) and RX-336 (live.state).
int metrics_negotiation_and_state() {
    int failures = 0;
    failures += check(negotiated("") == MetricsFormat::Prometheus, "no Accept keeps the text default");
    failures += check(negotiated("application/json") == MetricsFormat::Json, "Accept: application/json");
    failures += check(negotiated("APPLICATION/JSON") == MetricsFormat::Json, "media types are case-insensitive");
    failures += check(negotiated("text/plain;q=1, application/json;q=0") == MetricsFormat::Prometheus,
                      "q=0 excludes JSON");
    failures += check(negotiated("application/json;q=0") == MetricsFormat::Prometheus, "JSON alone at q=0");
    failures += check(negotiated("text/plain;q=0.5, application/json;q=0.9") == MetricsFormat::Json,
                      "the higher quality wins");
    failures += check(negotiated("application/json;q=0.2, text/plain") == MetricsFormat::Prometheus,
                      "weights favouring text");
    failures += check(negotiated("*/*") == MetricsFormat::Prometheus, "a wildcard keeps the text default");
    failures += check(negotiated("text/html,*/*;q=0.8") == MetricsFormat::Prometheus, "a browser's Accept");
    failures += check(negotiated("application/*, text/plain;q=0.3") == MetricsFormat::Json,
                      "a type wildcard covers JSON");
    failures += check(negotiated("*/*;q=0.1, application/json") == MetricsFormat::Json,
                      "the exact range outranks a broader low one");
    failures += check(negotiated("application/json;q=0, */*") == MetricsFormat::Prometheus,
                      "the exact q=0 beats the wildcard that would admit JSON");
    failures += check(negotiated("application/json;charset=utf-8;q=0.8, text/plain;q=0.7") == MetricsFormat::Json,
                      "media parameters beside the quality");
    failures += check(negotiated("application/json, text/plain") == MetricsFormat::Json,
                      "equal exact ranges: the one listed first");
    failures += check(negotiated("text/plain, application/json") == MetricsFormat::Prometheus,
                      "equal exact ranges, text first");
    failures += check(negotiated("application/json;q=abc") == MetricsFormat::Prometheus, "a malformed quality");
    // RX-514: only the representations the server emits can match: text is version 0.0.4, JSON has no version.
    failures += check(negotiated("text/plain;version=1.0.0, application/json;q=0.5") == MetricsFormat::Json,
                      "a text range for another version selected the 0.0.4 text");
    failures += check(negotiated("text/plain;version=0.0.4;q=0.5, application/json;q=0.4") == MetricsFormat::Prometheus,
                      "the Prometheus text version range did not match");
    failures += check(negotiated("application/json;version=0.0.4") == MetricsFormat::Prometheus,
                      "a JSON range with a version parameter matched");
    failures += check(negotiated("text/plain;charset=utf-8;q=0.2, application/json;charset=UTF-8;q=0.9") == MetricsFormat::Json,
                      "the charset parameter must not block a match");
    failures += check(select_metrics_format("prometheus", "application/json") == MetricsFormat::Prometheus,
                      "the format query overrides Accept");
    failures += check(select_metrics_format("json", "text/plain") == MetricsFormat::Json, "format=json");
    failures += check(select_metrics_format("xml", "") == MetricsFormat::Invalid, "an unknown format");

    const auto state_of = [](const infernix::RuntimeStats& stats) {
        MetricsJsonSnapshot s;
        s.stats = stats;
        return Json::parse(render_metrics_json(s))["live"]["state"].get<std::string>();
    };
    infernix::RuntimeStats idle;
    failures += check(state_of(idle) == "idle", "no held work is idle");
    infernix::RuntimeStats stats;
    stats.materializing_requests = 1;
    failures += check(state_of(stats) == "reading", "a materializing request is not idle");
    stats = {};
    stats.replaying_requests = 1;
    failures += check(state_of(stats) == "reading", "a replaying request is not idle");
    stats = {};
    stats.waiting_requests = 1;
    failures += check(state_of(stats) == "reading", "a queued request is not idle");
    stats = {};
    stats.paused_requests = 1;
    failures += check(state_of(stats) == "reading", "paused-only work is not idle");
    stats = {};
    stats.running_requests = 1;
    stats.waiting_requests = 1;
    failures += check(state_of(stats) == "generating", "a decoding request generates beside a queue");
    return failures;
}

// RX-330 (one outcome classification), RX-331 (rates follow idle intervals), RX-337 (failure duration).
// Metrics::render reads the startup options, so every instance is configured first.
void configure_metrics(Metrics& metrics) {
    infernix::EngineOptions options;
    options.max_concurrency                            = 2;
    options.context_cache.hybrid.device_snapshot_slots = 1;
    infernix::MemorySummary memory;
    memory.kv_capacity_page_groups = 256;
    metrics.configure("m", options, memory, {});
}

int metrics_outcomes_and_rates() {
    int failures = 0;
    {
        Metrics metrics;
        configure_metrics(metrics);
        const auto prepare = [](int status, const char* code) {
            ApiError error;
            error.status = status;
            error.code   = code;
            return make_request_failure(RequestFailurePhase::Prepare, error);
        };
        metrics.rejected(prepare(400, "invalid_value"));
        metrics.rejected(prepare(499, "client_disconnected"));
        metrics.rejected(prepare(499, ""));
        const Metrics::RequestCounts counts = metrics.counts();
        failures += check(counts.rejected == 1 && counts.cancelled == 2,
                          "a disconnect during preparation is cancelled, a validation refusal rejected");
        const std::string text = metrics.render({}, true);
        failures += check(text.find("infernix_requests_total{outcome=\"cancelled\"} 2\n") != std::string::npos &&
                              text.find("infernix_requests_total{outcome=\"rejected\"} 1\n") != std::string::npos,
                          "the text counters agree");
    }
    {
        RequestHistory history;
        const auto interval = [](std::uint64_t decode, std::uint64_t prefill, std::uint32_t running) {
            ThroughputReport report;
            report.interval_seconds        = 5.0;
            report.committed_decode_tokens = decode;
            report.computed_prefill_tokens = prefill;
            report.current.running_requests = running;
            return report;
        };
        const auto rates = [&history] {
            const auto measured = history.rates();
            return measured ? std::tuple{true, measured->decode, measured->prefill} : std::tuple{false, -1.0, -1.0};
        };
        failures += check(!history.rates(), "no rates before an interval");
        failures += check(publish_throughput_rates(history, interval(50, 100, 1)), "an active interval logs");
        failures += check(rates() == std::tuple{true, 10.0, 20.0}, "active interval rates");
        failures += check(!publish_throughput_rates(history, interval(0, 0, 0)), "an idle interval logs nothing");
        failures += check(rates() == std::tuple{true, 0.0, 0.0}, "an idle interval publishes zero rates");
        failures += check(!publish_throughput_rates(history, interval(0, 0, 0)) && rates() == std::tuple{true, 0.0, 0.0},
                          "a second idle interval stays zero");
        ThroughputReport empty;
        empty.interval_seconds = 0.0;
        (void)publish_throughput_rates(history, empty);
        failures += check(rates() == std::tuple{true, 0.0, 0.0}, "an invalid interval publishes nothing");
        // The decode rate alone, over the rounds' own time: 50 tokens in 2 of the interval's 5 seconds, the rest prompts.
        ThroughputReport mixed                 = interval(50, 100, 1);
        mixed.previous.execution.decode.total_ns = 7'000'000'000;
        mixed.current.execution.decode.total_ns  = 9'000'000'000;
        (void)publish_throughput_rates(history, mixed);
        failures += check(rates() == std::tuple{true, 10.0, 20.0} && history.rates()->decode_only == 25.0, "the decode rate over decode time");
        ThroughputReport reading = mixed; // prompts alone
        reading.committed_decode_tokens          = 0;
        reading.current.execution.decode.total_ns = reading.previous.execution.decode.total_ns;
        (void)publish_throughput_rates(history, reading);
        failures += check(history.rates() && !history.rates()->decode_only, "an interval without a decode round has no decode rate");
    }
    {
        using Clock = std::chrono::steady_clock;
        RequestLogContext context;
        context.id      = 9;
        context.started = Clock::now() - std::chrono::milliseconds(60);
        const MetricsJsonRequest failed = make_metrics_json_failure(9, context, false, 1.0, Clock::now());
        MetricsJsonSnapshot s;
        s.requests.push_back(failed);
        RequestLogContext unknown;
        s.requests.push_back(make_metrics_json_failure(10, unknown, true, 1.0, Clock::now()));
        const Json rows = Json::parse(render_metrics_json(s))["requests"];
        failures += check(rows[0]["finish"] == "failed" && rows[0]["duration_s"].is_number() &&
                              rows[0]["duration_s"].get<double>() >= 0.059,
                          "a failure's duration runs from the monotonic request start");
        failures += check(rows[1]["finish"] == "cancelled" && rows[1]["duration_s"].is_null(),
                          "a failure without a start reports no duration");
    }
    return failures;
}

// RX-335 (one baseline for counters, GPU and time) and RX-334 (GPU telemetry that cannot start).
int throughput_sampling() {
    int failures = 0;
    using Clock = ThroughputSampler::Clock;
    const Clock::time_point t0 = Clock::now();
    const auto stats_at = [](std::uint64_t tokens) {
        infernix::RuntimeStats stats;
        stats.committed_decode_tokens = tokens;
        return stats;
    };
    const auto gpu_at = [](std::uint64_t millijoules) {
        infernix::GpuTelemetrySample gpu;
        gpu.valid              = true;
        gpu.has_energy         = true;
        gpu.energy_millijoules = millijoules;
        return gpu;
    };
    ThroughputSampler sampler;
    failures += check(!sampler.take(stats_at(0), gpu_at(0), t0).has_value(), "the first sample only takes a baseline");
    const auto first = sampler.take(stats_at(100), gpu_at(1000), t0 + std::chrono::seconds(5));
    failures += check(first && first->committed_decode_tokens == 100, "the first interval");
    // The first interval's report is lost (a failing sink): the next must cover its own interval alone.
    const auto second = sampler.take(stats_at(200), gpu_at(2000), t0 + std::chrono::seconds(10));
    failures += check(second && second->committed_decode_tokens == 100 && near(second->interval_seconds, 5.0) &&
                          second->gpu_previous.energy_millijoules == 1000 &&
                          second->gpu_current.energy_millijoules == 2000,
                      "token, GPU and time deltas cover the same interval after a lost report");
    const GpuInterval gpu = gpu_interval(*second);
    failures += check(gpu.energy_joules && near(*gpu.energy_joules, 1.0) && gpu.average_power_watts &&
                          near(*gpu.average_power_watts, 0.2),
                      "the interval's energy and power");
    const auto tail = sampler.peek(stats_at(250), gpu_at(2500), t0 + std::chrono::seconds(12));
    failures += check(tail && tail->committed_decode_tokens == 50 && near(tail->interval_seconds, 2.0),
                      "the shutdown tail");
    failures += check(sampler.peek(stats_at(260), gpu_at(2600), t0 + std::chrono::seconds(13))
                              ->committed_decode_tokens == 60,
                      "peeking leaves the baseline");

    // RX-1250: a slow GPU query is not part of an interval. The counters are read at 0, 10 and 20 s; the first
    // query takes 4 s, the others none: each interval is still 10 s (read after the query, the first would be 6 s).
    {
        Clock::time_point simulated = t0;
        std::uint64_t tokens        = 0;
        const auto engine           = [&] { return stats_at(tokens); };
        const auto clock            = [&] { return simulated; };
        const auto gpu_after        = [&](std::chrono::seconds delay) {
            return [&simulated, delay] {
                simulated += delay;
                return infernix::GpuTelemetrySample{};
            };
        };
        ThroughputSampler live;
        failures += check(!live.take_live(engine, gpu_after(std::chrono::seconds(4)), clock).has_value(),
                          "a live first sample only takes a baseline");
        simulated = t0 + std::chrono::seconds(10);
        tokens    = 1000;
        const auto slow_baseline = live.take_live(engine, gpu_after(std::chrono::seconds(0)), clock);
        failures += check(slow_baseline && near(slow_baseline->interval_seconds, 10.0) &&
                              slow_baseline->committed_decode_tokens == 1000,
                          "a slow GPU query shortened the interval after it");
        simulated = t0 + std::chrono::seconds(20);
        tokens    = 2000;
        const auto steady = live.peek_live(engine, gpu_after(std::chrono::seconds(4)), clock);
        failures += check(steady && near(steady->interval_seconds, 10.0), "a slow query lengthened the peeked interval");
    }

    GpuSampler absent = make_gpu_sampler(0, [](int) -> std::shared_ptr<const infernix::GpuTelemetry> {
        throw std::bad_alloc();
    });
    failures += check(static_cast<bool>(absent) && !absent().valid,
                      "telemetry that cannot be built gives invalid samples instead of an exception");
    return failures;
}

// RX-332: the response of several generations sums the additive queue and decoder figures.
int hosted_tool_aggregation() {
    int failures = 0;
    ServerToolRound round;
    round.outcome.engine_timing.queue_wait_seconds         = 2.0;
    round.outcome.tool_call_parse.arguments_unwrapped      = 1;
    round.outcome.tool_call_parse.required_arguments_missing = 2;
    round.outcome.tool_call_parse.notation_calls           = 3;
    round.outcome.tool_call_parse.repeated_call_text       = true;
    round.outcome.tool_call_parse.repeated_answer_text     = true;
    round.outcome.tool_call_parse.fallback_reason          = infernix::ToolCallParseFallbackReason::TrailingContent;
    GenerationOutcome last;
    last.engine_timing.queue_wait_seconds    = 0.25;
    last.tool_call_parse.arguments_unwrapped = 4;
    const GenerationOutcome total = combine_round_outcomes(std::span(&round, 1), last);
    failures += check(near(total.engine_timing.queue_wait_seconds, 2.25), "queue waits add over the generations");
    failures += check(total.tool_call_parse.arguments_unwrapped == 5 &&
                          total.tool_call_parse.required_arguments_missing == 2 &&
                          total.tool_call_parse.notation_calls == 3 && total.tool_call_parse.repeated_call_text && total.tool_call_parse.repeated_answer_text,
                      "decoder repair counts add");
    failures += check(total.tool_call_parse.fallback_reason == infernix::ToolCallParseFallbackReason::TrailingContent,
                      "an earlier generation's fallback reason is kept when the last had none");
    Metrics metrics;
    configure_metrics(metrics);
    metrics.done(total);
    const std::string text = metrics.render({}, true);
    failures += check(text.find("infernix_tool_call_arguments_unwrapped_total 5\n") != std::string::npos &&
                          text.find("infernix_request_queue_seconds_sum 2.25") != std::string::npos,
                      "the exposition carries the summed values");
    return failures;
}

} // namespace

int main() {
    int failures = 0;

    MetricsJsonSnapshot snapshot;
    snapshot.instance_id         = "instance-1";
    snapshot.model               = "qwen3.8-27b-nvfp4";
    snapshot.architecture        = "Qwen3_5ForCausalLM";
    snapshot.weights             = "nvfp4";
    snapshot.kv                  = "nvfp4";
    snapshot.speculative_backend = "dflash2";
    snapshot.time_unix           = 1000.5;
    snapshot.start_time_unix     = 900.0;
    snapshot.max_context         = 200000;
    snapshot.max_concurrency     = 2;
    snapshot.stats.running_requests           = 1;
    snapshot.stats.prompt_tokens              = 3000;
    snapshot.stats.reused_prompt_tokens       = 2500;
    snapshot.stats.computed_prefill_tokens    = 500;
    snapshot.stats.generated_tokens           = 120;
    snapshot.stats.committed_decode_tokens    = 110;
    snapshot.stats.speculative_draft_tokens   = 80;
    snapshot.stats.speculative_accepted_tokens = 60;
    snapshot.counts.completed                 = 3;
    snapshot.counts.cancelled                 = 1;
    snapshot.counts.rejected                  = 2;

    RequestLogContext context;
    context.id       = 41;
    context.protocol = "openai_chat_completions";
    context.label    = "launcher-7"; // the client's X-Infernix-Request-Label
    context.proxy_id = "launcher-41"; // the launcher's X-Infernix-Proxy-Id (DR-502)

    GenerationOutcome outcome;
    outcome.prompt_tokens                       = 1200;
    outcome.completion_tokens                   = 65;
    outcome.finish_reason                       = infernix::FinishReason::StopToken;
    outcome.timings.first_token_seconds                = 0.05;
    outcome.timings.prefill_seconds             = 0.09;
    outcome.timings.decode_share_seconds        = 1.60;
    outcome.timings.total_seconds               = 1.75;
    outcome.timings.generation_wall_seconds     = 1.28; // 64 intervals of 20 ms
    outcome.timings.max_output_gap_seconds      = 0.25;
    outcome.computed_prefill_tokens     = 200;
    outcome.prefilled_tokens            = 200;
    outcome.reused_prompt_tokens     = 1000;
    outcome.speculative.drafted_tokens    = 80;
    outcome.speculative.accepted_tokens = 60;

    snapshot.requests.push_back(
        make_metrics_json_request(41, context, outcome, 1000.123456));

    const std::string body = render_metrics_json(snapshot);
    const Json root        = Json::parse(body);

    failures += check(root["schema"] == "infernix.telemetry/1", "schema id");
    failures += check(root["time"].get<double>() == 1000.5, "top-level time");
    failures += check(root["engine"]["name"] == "infernix", "engine.name");
    failures += check(root["engine"]["model"] == "qwen3.8-27b-nvfp4", "engine.model");
    failures += check(root["engine"]["kv"] == "nvfp4", "engine.kv");
    failures += check(root["engine"]["max_context"] == 200000, "engine.max_context");
    failures += check(root["engine"]["ablation"].is_null(), "engine.ablation: null without a sidecar");
    failures += check(root["engine"]["build"].is_null() && root["engine"]["artifact"].is_null() &&
                          root["engine"]["lora_adapter"].is_null() && root["engine"]["fast_paths"].is_array(),
                      "engine: what is not known or not used reads as null");
    {
        MetricsJsonSnapshot known = snapshot;
        known.build               = "v1-dirty;size=10;mtime=20";
        known.artifact            = "m.infernix;size=30;mtime=40";
        known.prefill_signature   = "signature";
        known.fast_paths          = {"a", "b"};
        known.lossless            = true;
        known.lora_adapter        = "adapter";
        const Json engine         = Json::parse(render_metrics_json(known))["engine"];
        failures += check(engine["build"] == known.build && engine["artifact"] == known.artifact &&
                              engine["prefill_signature"] == "signature" && engine["fast_paths"] == Json{"a", "b"} &&
                              engine["lossless"] == true && engine["lora_adapter"] == "adapter",
                          "engine: the executable, the artifact, the route and the adapters");
    }
    {
        MetricsJsonSnapshot always = snapshot;
        always.ablation            = MetricsAblationMode::Always;
        MetricsJsonSnapshot gated  = snapshot;
        gated.ablation             = MetricsAblationMode::Dynamic;
        failures += check(Json::parse(render_metrics_json(always))["engine"]["ablation"] == "always" &&
                              Json::parse(render_metrics_json(gated))["engine"]["ablation"] == "dynamic",
                          "engine.ablation: the sidecar on every request, or on those its gate cuts");
    }
    failures += check(root["engine"]["serving"].is_null(), "engine.serving: null when not supplied");
    {
        // What infernix-eval keeps predictions by: a changed ceiling is another server, a changed port is not.
        ServeOptions options;
        options.max_thinking_budget = 512;
        const auto settings = serving_settings_json;
        const std::string first     = settings(options);
        ServeOptions moved          = options;
        moved.port                  = options.port + 1;
        ServeOptions raised         = options;
        raised.max_thinking_budget  = 2048;
        failures += check(settings(moved) == first && settings(raised) != first, "serving identity includes the ceiling and excludes the port");
        const auto dir = std::filesystem::temp_directory_path() /
                         ("infernix-metrics-" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
        std::filesystem::create_directory(dir);
        for (auto member : {&ServeOptions::lora_path, &ServeOptions::dynamic_lora_path, &ServeOptions::loop_adapter_path}) {
            const bool loop = member == &ServeOptions::loop_adapter_path;
            const auto weights = dir / (loop ? "ckpt_1.safetensors" : "adapter_model.safetensors");
            const auto config = dir / (loop ? "ckpt_1.json" : "adapter_config.json");
            std::ofstream(weights) << "weights";
            std::ofstream(config) << R"({"a":1,"b":2})";
            ServeOptions bound = options;
            bound.*member = dir;
            const auto before = settings(bound);
            bound.*member = weights;
            failures += check(!before.empty() && before != first && settings(bound) == before, "adapter identity depends on path form");
            const auto stamp = std::filesystem::last_write_time(config);
            std::ofstream(config) << R"({"a":2,"b":1})";
            std::filesystem::last_write_time(config, stamp);
            failures += check(!settings(bound).empty() && settings(bound) != before, "changed adapter config reused identity");
            std::filesystem::remove(config);
            failures += check(settings(bound).empty(), "missing adapter config published a reusable identity");
            std::filesystem::remove(weights);
        }
        std::filesystem::remove(dir);
        MetricsJsonSnapshot served = snapshot;
        served.serving             = first;
        const Json serving         = Json::parse(render_metrics_json(served))["engine"]["serving"];
        failures += check(serving["version"] == 2 && serving["max_thinking_budget"] == 512 &&
                              serving["enable_thinking"].is_null() && serving["sampling"]["seed"].is_null() &&
                              serving["files"]["lora"].is_null() &&
                              serving["reasoning_loop"] == "off" && !serving.contains("port"),
                          "engine.serving: versioned, unset options null");
    }
    failures += check(root["live"]["state"] == "generating", "live.state");
    failures += check(root["live"]["tok_s"].is_null(), "unmeasured rate is null");
    failures += check(root["totals"]["requests"] == 6, "totals include rejected");
    failures += check(root["totals"]["prompt_tokens"] == 3000, "totals prompt tokens");
    failures += check(root["totals"]["reused"] == 2500, "totals reused tokens");
    failures += check(root["live"]["instance_id"] == "instance-1", "live instance id");
    failures += check(root["live"]["progress_owner"].is_null() && root["live"]["no_progress_s"] == 0.0,
                      "no service turn and no stall read as null and 0");
    {
        auto stalled                            = snapshot;
        stalled.stats.progress_owner_request_id = 17;
        stalled.stats.no_progress_seconds       = 42.5;
        stalled.stats.no_progress_recoveries    = 2;
        stalled.stats.device_memory_recoveries  = 3;
        stalled.stats.workspace_overflow_recoveries = 4;
        const Json stalled_root                 = Json::parse(render_metrics_json(stalled));
        failures += check(stalled_root["live"]["progress_owner"] == 17 &&
                              stalled_root["live"]["no_progress_s"] == 42.5 &&
                              stalled_root["live"]["no_progress_recoveries"] == 2 &&
                              stalled_root["live"]["device_memory_recoveries"] == 3 &&
                              stalled_root["live"]["workspace_overflow_recoveries"] == 4,
                          "the service turn's owner, the stall's length, the stalls healed, the out-of-memory and "
                          "the workspace overflow recoveries");
    }

    const Json row = root["requests"][0];
    failures += check(row["id"] == 41, "row id");
    failures += check(row["finish"] == "stop_token", "row finish string");
    failures += check(row["prompt_tokens"] == 1200, "row prompt tokens");
    failures += check(row["reused"] == 1000, "row cached tokens");
    failures += check(row["output_tokens"] == 65, "row output tokens");
    failures += check(row["decode_tokens"] == 64, "row decode tokens exclude the first, which prefill produced");
    failures += check(row["prompt_ms"] == 90.0, "row prompt milliseconds");
    failures += check(row["decode_ms"] == 1600.0, "row decode milliseconds");
    failures += check(row["ttft_ms"] == 50.0, "row ttft milliseconds");
    failures += check(row["decode_tok_s"] == 40.0, "row decode rate excludes first token");
    failures += check(near(row["hit_rate"].get<double>(), 1000.0 / 1200.0), "row hit rate");
    failures += check(row["duration_s"] == 1.75, "row duration");
    failures += check(row["drafts_offered"] == 80 && row["drafts_accepted"] == 60,
                      "row speculative counts");
    failures += check(row["prefilled_tokens"] == 200, "row prefilled tokens: the prompt past the cache");
    failures += check(row["ablated"] == false && row["ablation_gate"].is_null(), "row: a stock request, no gate");
    failures += check(near(row["pause_max_ms"].get<double>(), 250.0) && near(row["tpot_ms"].get<double>(), 20.0),
                      "row: longest output pause and time per output token in milliseconds");
    {
        GenerationOutcome single                  = outcome; // every token in one commit
        single.completion_tokens                  = 1;
        single.timings.generation_wall_seconds    = 0.0;
        single.timings.max_output_gap_seconds.reset();
        const Json single_row = Json::parse(render_metrics_json([&] {
                                    MetricsJsonSnapshot s = snapshot;
                                    s.requests            = {make_metrics_json_request(43, context, single, 1002.0)};
                                    return s;
                                }()))["requests"][0];
        failures += check(single_row["pause_max_ms"].is_null() && single_row["tpot_ms"].is_null(),
                          "row: one commit has no pause and no time per output token");
    }

    // --dynamic-ablation on: the probe cut a request after its stock pass computed 180 positions past the 1,000
    // reused; its cut pass prefilled all 1,200 again. The row says it ran cut and counts both passes, never the
    // Engine's computed 200 (the prompt once) plus the cut pass.
    {
        infernix::GenerationResult probed;
        probed.computed_prefill_tokens = 200;
        probed.reused_prompt_tokens    = 1000;
        probed.ablation_gate           = infernix::AblationGateDecision{
                      .score = 4.5, .threshold = 4.0, .cut = true, .cut_prefill_tokens = 1200, .stock_prefill_tokens = 180, .turn = 3};
        infernix::EngineOptions dynamic;
        dynamic.ablate_sidecar_path = "sidecar.json";
        dynamic.dynamic_ablation    = true;
        failures += check(prefilled_prompt_tokens(probed) == 1380 && ran_ablated(probed, dynamic),
                          "a probed cut: both passes, ablated");

        // A later turn of that conversation: the table cuts it at admission, so its one pass is the cut's.
        infernix::GenerationResult table = probed;
        table.ablation_gate->cut_prefill_tokens   = 200;
        table.ablation_gate->stock_prefill_tokens = 0;
        failures += check(prefilled_prompt_tokens(table) == 200 && ran_ablated(table, dynamic),
                          "a table cut: one pass");

        infernix::GenerationResult stock = probed;
        stock.ablation_gate->cut                  = false;
        stock.ablation_gate->cut_prefill_tokens   = 0;
        stock.ablation_gate->stock_prefill_tokens = 0;
        failures += check(prefilled_prompt_tokens(stock) == 200 && !ran_ablated(stock, dynamic),
                          "a gated stock request: its computed prefill, not ablated");

        infernix::GenerationResult unread = probed; // raw tokens: the gate does not read it, so it runs stock
        unread.ablation_gate.reset();
        infernix::EngineOptions always;
        always.ablate_sidecar_path = "sidecar.json";
        failures += check(!ran_ablated(unread, dynamic) && ran_ablated(unread, always) &&
                              !ran_ablated(unread, infernix::EngineOptions{}),
                          "no gate decision: ablated exactly when the sidecar is always on");

        GenerationOutcome cut = outcome;
        cut.prefilled_tokens  = prefilled_prompt_tokens(probed);
        cut.ablated           = true;
        cut.ablation_gate     = probed.ablation_gate;
        const Json cut_row    = Json::parse(render_metrics_json([&] {
                                   MetricsJsonSnapshot s = snapshot;
                                   s.requests            = {make_metrics_json_request(42, context, cut, 1001.0)};
                                   return s;
                               }()))["requests"][0];
        const Json& gate = cut_row["ablation_gate"];
        failures += check(cut_row["ablated"] == true && cut_row["prefilled_tokens"] == 1380 && cut_row["reused"] == 1000 &&
                              gate["cut"] == true && gate["score"] == 4.5 && gate["threshold"] == 4.0 &&
                              gate["cut_prefill_tokens"] == 1200 && gate["stock_prefill_tokens"] == 180 &&
                              gate["turn"] == 3,
                          "a cut row: ablated, both passes, the gate's decision");
        failures += check(near(cut_row["prefill_tok_s"].get<double>(), 1380.0 / 0.09),
                          "the row's prefill rate is both passes over both passes' time");
    }
    failures += check(row["label"] == "launcher-7", "row carries the request's label");
    // The launcher matches rows to its records by the proxy id it sent: labels can repeat (DR-502).
    failures += check(row["proxy_id"] == "launcher-41", "row carries the launcher's proxy id");

    // The file may not grow a text field: this key set is the whole row contract (the label is the
    // client's own header value, validated printable ASCII of at most 128 bytes).
    std::vector<std::string> keys;
    for (const auto& item : row.items()) { keys.push_back(item.key()); }
    std::sort(keys.begin(), keys.end());
    const std::vector<std::string> expected_keys{
        "ablated", "ablation_gate", "decode_ms", "decode_tok_s", "decode_tokens", "drafts_accepted", "drafts_offered",
        "duration_s", "expert_hits", "expert_lookups", "finish", "hit_rate", "id", "label",
        "ngram_accepted", "ngram_drafts", "output_tokens", "pause_max_ms", "prefill_tok_s", "prefilled_tokens",
        "prompt_ms", "prompt_tokens", "protocol", "proxy_id", "reused", "time", "tpot_ms", "ttft_ms"};
    failures += check(keys == expected_keys, "row must carry no prompt or output text");
    failures += check(root["live"]["active"].is_array() && root["live"]["active"].empty(),
                      "live.active is an empty array with nothing in flight");

    // The monitor's content sniffer sends any body containing these substrings to its Prometheus
    // parser. The JSON representation must never contain them.
    failures += check(body.find("infernix_") == std::string::npos,
                      "body must not trip the Prometheus content sniffer");
    failures += check(body.find("ninfer_") == std::string::npos,
                      "body must not trip the legacy content sniffer");

    failures += check(select_metrics_format("", "") == MetricsFormat::Prometheus,
                      "no format keeps Prometheus");
    failures += check(select_metrics_format("json", "") == MetricsFormat::Json, "format=json");
    failures += check(select_metrics_format("", "application/json") == MetricsFormat::Json,
                      "Accept: application/json selects JSON");
    failures += check(select_metrics_format("", "text/plain;version=0.0.4") ==
                          MetricsFormat::Prometheus,
                      "Prometheus Accept keeps text");
    failures += check(select_metrics_format("prometheus", "application/json") ==
                          MetricsFormat::Prometheus,
                      "an explicit format beats the Accept header");
    failures += check(select_metrics_format("yaml", "") == MetricsFormat::Invalid,
                      "unknown format is invalid");

    RequestHistory history;
    history.done(context, outcome);
    history.failure(context, true);
    history.failure(context, false);
    history.set_rates({.decode = 12.5, .prefill = 3400.0, .decode_only = 40.0});
    const auto rows = history.rows();
    failures += check(rows.size() == 3, "history keeps terminal rows");
    failures += check(rows[0].finish == "stop_token" && rows[1].finish == "cancelled" &&
                          rows[2].finish == "failed",
                      "history classifies terminal outcomes");
    failures += check(rows[0].label == "launcher-7" && rows[1].label == "launcher-7",
                      "completed and failed rows keep the label");
    const auto measured = history.rates();
    failures += check(measured && measured->decode == 12.5 && measured->prefill == 3400.0 && measured->decode_only == 40.0,
                      "history carries the measured rates");

    // session_stats: the console panel's aggregates as numbers (what the launcher's dashboard
    // shows), formed from summed tokens and seconds exactly as the panel forms them.
    {
        GenerationOutcome first = outcome;
        first.timings.decode_seconds      = 3.2; // two requests shared the rounds: batch 2
        first.speculative.backend         = infernix::SpeculativeBackend::DFlash2;
        first.speculative.rounds          = 20;
        infernix::ExpertCacheStats experts;
        experts.routed     = 1000;
        experts.hits       = 750;
        first.expert_cache = experts;
        GenerationOutcome second       = first;
        second.prompt_tokens           = 800;
        second.reused_prompt_tokens    = 0;
        second.prefilled_tokens        = 800;
        second.timings.prefill_seconds = 0.31; // the other request's 800 computed tokens

        ConsoleStatsPanel stats(nullptr, false);
        stats.request_done(first);
        stats.request_done(second);
        MetricsJsonSnapshot with_stats = snapshot;
        with_stats.session_stats       = stats.snapshot();
        const Json session_root        = Json::parse(render_metrics_json(with_stats));
        failures += check(!root.contains("session_stats"), "session_stats only when supplied");
        const Json& block   = session_root["session_stats"];
        const Json& session = block["session"];
        failures += check(block["drafter"] == "dflash2" && block["completed"] == 2 &&
                              block["recent_window"] == 10 && block["ngram_enabled"] == false,
                          "session_stats header");
        failures += check(session["requests"] == 2 && near(session["ttft_s"].get<double>(), 0.05),
                          "session TTFT is the mean");
        failures += check(near(session["cache_hit_rate"].get<double>(), 1000.0 / 2000.0),
                          "cache hit rate over summed prompt tokens");
        failures += check(near(session["prefill_tok_s"].get<double>(), (200.0 + 800.0) / (0.09 + 0.31)),
                          "prefill rate over summed computed tokens and seconds");
        failures += check(near(session["decode_tok_s"].get<double>(), 128.0 / 3.2),
                          "decode rate excludes each first token");
        failures += check(near(session["batch"].get<double>(), 2.0), "time-weighted batch");
        failures += check(near(session["acceptance"].get<double>(), 0.75) &&
                              near(session["accepted_per_round"].get<double>(), 3.0) && session["rounds"] == 40,
                          "drafter acceptance, accepted per round and the drafter's rounds (20 a request)");
        failures += check(near(session["expert_hit_rate"].get<double>(), 0.75),
                          "expert VRAM cache hit rate");
        failures += check(session["ngram_acceptance"].is_null(), "no n-gram drafts: null, not zero");
        failures += check(block["recent"]["requests"] == 2, "recent row covers the last requests");
    }

    RequestHistory bounded;
    for (std::uint64_t i = 0; i < kMetricsRequestLimit + 5; ++i) {
        RequestLogContext each;
        each.id = i;
        bounded.failure(each, false);
    }
    const auto bounded_rows = bounded.rows();
    failures += check(bounded_rows.size() == kMetricsRequestLimit, "history ring is bounded");
    failures += check(bounded_rows.front().id == 5, "history drops the oldest rows first");
    {
        MetricsJsonSnapshot unlabelled = snapshot;
        unlabelled.requests            = bounded_rows;
        const Json unlabelled_root     = Json::parse(render_metrics_json(unlabelled));
        failures += check(unlabelled_root["requests"][0]["label"].is_null(),
                          "a request without a label renders null");
    }

    // live.active: the requests in flight, fed by the Engine's progress observations, from queued
    // through prefill to decode, and gone once they end.
    {
        using Clock = LiveRequests::Clock;
        const Clock::time_point t0 = Clock::now();
        LiveRequests live;
        live.begin(12, {"launcher-3", "anthropic_messages"}, 50, t0);
        live.begin(9, {"launcher-7", "openai_chat_completions", "", "", "launcher-9"}, 1200, t0);
        live.begin(15, {"", "decide"}, 30, Clock::time_point{}); // no start time: now

        auto active = live.rows(t0 + std::chrono::milliseconds(250));
        failures += check(active.size() == 3 && active[0].id == 9 && active[1].id == 12 && active[2].id == 15,
                          "live rows are listed oldest first");
        failures += check(active[0].phase == ActiveRequestPhase::Queued && active[0].prompt_tokens == 1200 &&
                              active[0].cached_tokens == 0 && active[0].processed_tokens == 0 &&
                              active[0].output_tokens == 0 && near(active[0].elapsed_ms, 250.0, 1e-6),
                          "a queued request shows its prepared prompt and its wait");
        failures += check(active[2].elapsed_ms >= 0.0, "an unknown start time counts from registration");

        // Admitted with 1,000 cached tokens, then a prefill unit, then decoding.
        live.progress(9, {.prompt_tokens = 1200, .reused_prompt_tokens = 1000, .processed_prompt_tokens = 1000});
        active = live.rows(t0);
        failures += check(active[0].phase == ActiveRequestPhase::Prefill && active[0].cached_tokens == 1000 &&
                              active[0].processed_tokens == 1000 && active[0].output_tokens == 0,
                          "an admitted request is in prefill with its cached tokens processed");
        live.progress(9, {.prompt_tokens           = 1200,
                          .reused_prompt_tokens    = 1000,
                          .processed_prompt_tokens = 1100,
                          .generated_tokens        = 0});
        failures += check(live.rows(t0)[0].processed_tokens == 1100, "prefill progress advances");
        live.progress(9, {.prompt_tokens           = 1200,
                          .reused_prompt_tokens    = 1000,
                          .processed_prompt_tokens = 1100,
                          .generated_tokens        = 3});
        active = live.rows(t0);
        failures += check(active[0].phase == ActiveRequestPhase::Decode && active[0].processed_tokens == 1200 &&
                              active[0].output_tokens == 3,
                          "a generating request's prompt is done");

        MetricsJsonSnapshot with_live = snapshot;
        with_live.active              = active;
        const Json live_root          = Json::parse(render_metrics_json(with_live));
        const Json& first             = live_root["live"]["active"][0];
        failures += check(first["id"] == 9 && first["label"] == "launcher-7" && first["proxy_id"] == "launcher-9" &&
                              live_root["live"]["active"][2]["proxy_id"].is_null() &&
                              first["protocol"] == "openai_chat_completions" && first["phase"] == "decode" &&
                              first["prompt_tokens"] == 1200 && first["cached_tokens"] == 1000 &&
                              first["processed_tokens"] == 1200 && first["output_tokens"] == 3 &&
                              first["elapsed_ms"].is_number(),
                          "live.active row fields");
        failures += check(live_root["live"]["active"][1]["phase"] == "queued" &&
                              live_root["live"]["active"][2]["label"].is_null(),
                          "phase names and an absent label");
        std::vector<std::string> active_keys;
        for (const auto& item : first.items()) { active_keys.push_back(item.key()); }
        std::sort(active_keys.begin(), active_keys.end());
        const std::vector<std::string> expected_active_keys{
            "cached_tokens", "elapsed_ms",    "id",           "label",        "output_tokens",
            "phase",         "processed_tokens", "prompt_tokens", "protocol", "proxy_id"};
        failures += check(active_keys == expected_active_keys, "live.active rows carry no request text");

        live.end(9);
        live.progress(9, {.prompt_tokens = 1200, .generated_tokens = 4}); // a late observation
        active = live.rows(t0);
        failures += check(active.size() == 2 && active[0].id == 12, "an ended request leaves live.active");
        live.end(9); // ending twice is harmless
        live.end(12);
        live.end(15);
        failures += check(live.rows(t0).empty(), "every request ended");
    }

    // DR-187: a hosted-tool request between rounds is queued, not still decoding the finished round.
    {
        using Clock = LiveRequests::Clock;
        const Clock::time_point t0 = Clock::now();
        LiveRequests live;
        live.begin(31, {"agent", "openai_responses"}, 900, t0);
        live.progress(31, {.engine_request_id = 7, .prompt_tokens = 900, .generated_tokens = 40});
        failures += check(live.rows(t0)[0].phase == ActiveRequestPhase::Decode, "an admitted round was not decoding");
        live.requeue(31);
        const auto rows = live.rows(t0);
        failures += check(rows.size() == 1 && rows[0].phase == ActiveRequestPhase::Queued && rows[0].output_tokens == 0 &&
                              rows[0].engine_request_id == 0U && rows[0].engine_request_ids == std::vector<std::uint64_t>{7},
                          "a request between hosted-tool rounds showed the finished round's decode state");
        live.progress(31, {.engine_request_id = 8, .prompt_tokens = 1200});
        failures += check(live.rows(t0)[0].phase == ActiveRequestPhase::Prefill, "the next round was not admitted as prefill");
    }

    // GET /monitor: the Engine's view of each request it holds, joined with the server's request by
    // Engine id (an Engine idle-time prefill, or a request not admitted yet, has no server id).
    {
        using Clock = LiveRequests::Clock;
        const Clock::time_point t0 = Clock::now();
        LiveRequests live;
        live.begin(21, {"agent-a", "anthropic_messages"}, 70000, t0);
        live.begin(22, {"", "openai_chat_completions"}, 900, t0);
        // A continuation after a server-side tool: the server request fed Engine request 103, then 104.
        live.progress(21, {.engine_request_id = 103, .prompt_tokens = 60000});
        live.progress(21, {.engine_request_id = 104, .prompt_tokens = 70000, .reused_prompt_tokens = 65536});
        infernix::RequestMonitor monitor;
        monitor.progress_owner_request_id = 104;
        monitor.no_progress_seconds       = 0.5;
        monitor.queued_not_listed         = 3;
        monitor.requests.push_back({.engine_request_id      = 104,
                                    .phase                  = infernix::RequestMonitorPhase::Replay,
                                    .lane                   = 1U,
                                    .progress_owner         = true,
                                    .recovery_pending       = true,
                                    .recovery_route         = infernix::GenerationRecoveryRoute::Replay,
                                    .prompt_tokens          = 70000,
                                    .reused_prompt_tokens   = 65536,
                                    .computed_prompt_tokens = 4464,
                                    .output_tokens          = 812,
                                    .preemptions            = 2,
                                    .snapshot_restores      = 1,
                                    .replay_restores        = 1,
                                    .replayed_tokens        = 2048,
                                    .age_seconds            = 30.0,
                                    .paused_seconds         = 4.0,
                                    .since_progress_seconds = 0.25});
        monitor.requests.push_back({.engine_request_id = 105, .phase = infernix::RequestMonitorPhase::Paused,
                                    .background = true, .prompt_tokens = 4000});
        monitor.requests.push_back({.engine_request_id = 106, .phase = infernix::RequestMonitorPhase::Queued,
                                    .decision = true});
        const Json body = Json::parse(render_monitor_json(monitor, live.rows(t0), 1234.5));
        failures += check(body["schema"] == "infernix.monitor/1" && body["time"] == 1234.5 &&
                              body["progress_owner"] == 104 && body["no_progress_s"] == 0.5 &&
                              body["queued_not_listed"] == 3 && body["requests"].size() == 3,
                          "monitor header fields");
        const Json& owner = body["requests"][0];
        failures += check(owner["engine_id"] == 104 && owner["id"] == 21 && owner["label"] == "agent-a" &&
                              owner["protocol"] == "anthropic_messages" && owner["phase"] == "replay" &&
                              owner["lane"] == 1 && owner["progress_owner"] == true &&
                              owner["recovery_pending"] == true && owner["recovery_route"] == "replay" &&
                              owner["prompt_tokens"] == 70000 && owner["reused_tokens"] == 65536 &&
                              owner["computed_prompt_tokens"] == 4464 && owner["output_tokens"] == 812 &&
                              owner["preemptions"] == 2 && owner["snapshot_restores"] == 1 &&
                              owner["replay_restores"] == 1 && owner["replayed_tokens"] == 2048 &&
                              owner["age_s"] == 30.0 && owner["paused_s"] == 4.0 && owner["since_progress_s"] == 0.25,
                          "a monitored request joined with its server request");
        const Json& background = body["requests"][1];
        failures += check(background["id"].is_null() && background["label"].is_null() &&
                              background["protocol"].is_null() && background["phase"] == "paused" &&
                              background["background"] == true && background["lane"].is_null() &&
                              background["since_progress_s"].is_null() && background["recovery_route"] == "none",
                          "an Engine-only request has no server identity");
        failures += check(body["requests"][2]["phase"] == "queued" && body["requests"][2]["id"].is_null(),
                          "a queued request's Engine id joins no server request before admission");
        failures += check(body["requests"][2]["decision"] == true && body["requests"][0]["decision"] == false,
                          "the monitor marks decisions");
        infernix::RequestMonitor idle;
        failures += check(Json::parse(render_monitor_json(idle, {}, 1.0))["progress_owner"].is_null(),
                          "no service turn renders null");
    }

    // GET /slots: llama.cpp's slot array, one object per lane (idle ones and the decision lane included),
    // Infernix's facts under `infernix`, joined with the server request by any Engine id it fed.
    {
        using Clock = LiveRequests::Clock;
        const Clock::time_point t0 = Clock::now();
        LiveRequests live;
        live.begin(31, {"agent-a", "anthropic_messages", "client-1", "sess-9"}, 900, t0);
        live.progress(31, {.engine_request_id = 203, .prompt_tokens = 800});
        live.progress(31, {.engine_request_id = 204, .prompt_tokens = 900, .reused_prompt_tokens = 512});
        infernix::RequestMonitor monitor;
        monitor.requests.push_back({.engine_request_id      = 204,
                                    .phase                  = infernix::RequestMonitorPhase::Decode,
                                    .lane                   = 0U,
                                    .prompt_tokens          = 900,
                                    .reused_prompt_tokens   = 512,
                                    .computed_prompt_tokens = 388,
                                    .output_tokens          = 101,
                                    .age_seconds            = 3.0,
                                    .prefill_seconds        = 0.5,
                                    .decode_seconds         = 2.0});
        monitor.requests.push_back({.engine_request_id      = 207,
                                    .phase                  = infernix::RequestMonitorPhase::Prefill,
                                    .lane                   = 2U,
                                    .decision               = true,
                                    .prompt_tokens          = 300,
                                    .computed_prompt_tokens = 150,
                                    .prefill_seconds        = 0.25});
        monitor.requests.push_back({.engine_request_id = 205, .phase = infernix::RequestMonitorPhase::Paused});
        monitor.requests.push_back({.engine_request_id = 206, .phase = infernix::RequestMonitorPhase::Queued});
        const SlotsFacts facts{.lanes = 3, .decision_lanes = 1, .n_ctx = 4096, .speculative = true};
        const Json slots = Json::parse(render_slots_json(monitor, live.rows(t0), facts));
        failures += check(slots.is_array() && slots.size() == 3, "one slot object per lane");
        const Json& first = slots[0];
        failures += check(first["id"] == 0 && first["id_task"] == 204 && first["n_ctx"] == 4096 &&
                              first["speculative"] == true && first["is_processing"] == true &&
                              first["next_token"][0]["n_decoded"] == 101 && first["next_token"][0]["n_remain"] == -1 &&
                              first["next_token"][0]["has_next_token"] == true,
                          "a resident lane's llama.cpp fields");
        const Json& own = first["infernix"];
        failures += check(own["phase"] == "decode" && own["decision_lane"] == false && own["decision"] == false &&
                              own["prompt_tokens"] == 900 && own["cached_tokens"] == 512 &&
                              own["computed_prompt_tokens"] == 388 && own["output_tokens"] == 101 &&
                              near(own["prefill_tps"].get<double>(), 776.0, 1e-9) &&
                              near(own["decode_tps"].get<double>(), 50.0, 1e-9) && own["age_s"] == 3.0,
                          "a resident lane's Infernix facts and its rates from the Engine's timings");
        failures += check(own["request"]["id"] == 31 && own["request"]["label"] == "agent-a" &&
                              own["request"]["protocol"] == "anthropic_messages" &&
                              own["request"]["client_request_id"] == "client-1" &&
                              own["request"]["session_id"] == "sess-9",
                          "a continuation's lane keeps its server request and client identity");
        failures += check(slots[1]["is_processing"] == false && slots[1]["id_task"] == -1 &&
                              slots[1]["next_token"][0]["n_decoded"] == 0 && slots[1]["infernix"]["phase"] == "idle" &&
                              !slots[1]["infernix"].contains("request"),
                          "an idle lane");
        const Json& asked = slots[2]["infernix"];
        failures += check(slots[2]["id_task"] == 207 && asked["decision_lane"] == true && asked["decision"] == true &&
                              asked["phase"] == "prefill" && near(asked["prefill_tps"].get<double>(), 600.0, 1e-9) &&
                              asked["decode_tps"].is_null() && asked["request"].is_null(),
                          "the decision lane holding a decision the server has not identified");
        std::vector<std::string> keys;
        for (const auto& item : first.items()) { keys.push_back(item.key()); }
        std::sort(keys.begin(), keys.end());
        failures += check(keys == std::vector<std::string>{"id", "id_task", "infernix", "is_processing", "n_ctx",
                                                           "next_token", "speculative"},
                          "a slot carries llama.cpp's fields and Infernix's, no request text");
        failures += check(!slots_all_busy(monitor, facts), "an idle general lane is a free slot");
        monitor.requests.push_back({.engine_request_id = 208, .phase = infernix::RequestMonitorPhase::Binding,
                                    .lane = 1U});
        failures += check(slots_all_busy(monitor, facts), "a free decision lane is no slot for an ordinary request");
    }

    // memory: what the server holds on the device, in RAM and on the SSD, by part, with the totals the launcher's
    // dashboard shows them against.
    {
        const Json& memory = root["memory"];
        failures += check(memory["device"]["total_bytes"].is_null() && memory["device"]["process_bytes"].is_null() &&
                              memory["device"]["parts"].empty() && memory["host"]["parts"].empty() &&
                              memory["ssd"].is_null(),
                          "memory without readings: null totals, no parts, no SSD tier");

        MetricsJsonSnapshot held = snapshot;
        auto& m                  = held.stats.memory;
        m.device.weights         = 6000;
        m.device.adapter         = 300;
        m.device.experts         = 24000;
        m.device.expert_frames   = 87;
        m.device.kv              = 1700;
        m.device.kv_used         = 400;
        m.device.mtp_kv          = 90;
        m.device.cuda_graphs     = 140;
        m.host.experts           = 69000;
        m.host.expert_records    = 2400;
        m.host.prefix            = 9900;
        m.host.prefix_used       = 20000; // more than the part: clamped to it
        m.host.ngram             = 1000;
        m.host.ngram_used        = 600;
        m.host.ngram_archive     = 500;
        m.ssd.prefix             = 50000;
        m.ssd.prefix_used        = 12000;
        m.ssd.experts            = 3000;
        m.ssd.expert_records     = 100;
        m.ssd.ngram              = 7000;
        m.vram_headroom          = 256;
        m.device.reserved        = 1000; // free memory is below the headroom: none of it is kept, no part
        held.device_memory       = {.total_bytes = 34000, .free_bytes = 230, .process_bytes = 33000};
        held.host_memory         = {.total_physical = 102000, .available_physical = 7000, .process_resident = 85000};
        const Json full          = Json::parse(render_metrics_json(held))["memory"];
        const Json& device       = full["device"];
        failures += check(device["total_bytes"] == 34000 && device["free_bytes"] == 230 && device["process_bytes"] == 33000 &&
                              device["headroom_bytes"] == 256,
                          "memory.device totals");
        std::vector<std::string> keys;
        for (const Json& part : device["parts"]) { keys.push_back(part["key"].get<std::string>()); }
        failures += check(keys == std::vector<std::string>{"weights", "adapter", "experts", "kv_cache", "mtp_kv",
                                                            "cuda_graphs"},
                          "memory.device lists the parts that hold memory, in order");
        failures += check(device["parts"][1]["bytes"] == 300, "memory.device names a LoRA adapter's factors");
        failures += check(device["parts"][4]["bytes"] == 90 && !device["parts"][4].contains("used_bytes"),
                          "memory.device names the MTP drafter's KV pool beside the KV cache");
        failures += check(device["parts"][2]["count"] == 87 && device["parts"][3]["used_bytes"] == 400 &&
                              !device["parts"][0].contains("used_bytes") && !device["parts"][0].contains("count"),
                          "memory.device experts' frames and the KV cache's used pages");
        {
            // `reserved`: the plan's unallocated share, at most the free memory beyond the headroom.
            MetricsJsonSnapshot spare = held;
            spare.device_memory.free_bytes = 900;
            const Json capped = Json::parse(render_metrics_json(spare))["memory"]["device"]["parts"];
            spare.stats.memory.device.reserved = 100;
            const Json whole = Json::parse(render_metrics_json(spare))["memory"]["device"]["parts"];
            failures += check(capped.back()["key"] == "reserved" && capped.back()["bytes"] == 644 &&
                                  whole.back()["key"] == "reserved" && whole.back()["bytes"] == 100,
                              "memory.device reserved: the plan's unallocated share, within the free memory past the headroom");
        }
        const Json& host = full["host"];
        failures += check(host["total_bytes"] == 102000 && host["available_bytes"] == 7000 && host["process_bytes"] == 85000 &&
                              host["parts"].size() == 4 && host["parts"][0]["key"] == "experts" &&
                              host["parts"][0]["count"] == 2400 && host["parts"][1]["key"] == "prefix_cache" &&
                              host["parts"][1]["used_bytes"] == 9900 && host["parts"][2]["key"] == "ngram" &&
                              host["parts"][2]["used_bytes"] == 600 && host["parts"][3]["key"] == "ngram_archive" &&
                              host["parts"][3]["bytes"] == 500 && !host["parts"][3].contains("used_bytes"),
                          "memory.host totals and parts (used clamped to the part; the n-gram row cache's filled rows)");
        const Json& ssd = full["ssd"];
        failures += check(ssd["parts"].size() == 3 && ssd["parts"][0]["key"] == "prefix_cache" &&
                              ssd["parts"][0]["bytes"] == 50000 && ssd["parts"][0]["used_bytes"] == 12000 &&
                              ssd["parts"][1]["key"] == "experts" && ssd["parts"][1]["count"] == 100 &&
                              ssd["parts"][2]["key"] == "ngram" && ssd["parts"][2]["bytes"] == 7000,
                          "memory.ssd: the prefix cache's tier, the experts read from the artifact and the n-gram rows left there");

        m.ssd = {};
        failures += check(Json::parse(render_metrics_json(held))["memory"]["ssd"].is_null(), "no SSD tier: ssd is null");
        m.ssd.ngram = 7000;
        {
            const Json only = Json::parse(render_metrics_json(held))["memory"]["ssd"];
            failures += check(only.is_object() && only["parts"].size() == 1 && only["parts"][0]["key"] == "ngram",
                              "an n-gram table read from its volume alone gives an SSD member");
        }
        m.ssd = {};

#ifdef _WIN32
        // Windows: a working set without the driver's page-locked memory; the commit less the VRAM is what RAM holds.
        held.host_memory.process_resident = 6000;
        held.host_memory.process_private  = 111000;
        failures += check(Json::parse(render_metrics_json(held))["memory"]["host"]["process_bytes"] == 78000,
                          "memory.host process_bytes: the private commit less the VRAM, over a smaller working set");
        held.host_memory.process_private = 30000; // below the VRAM: the working set
        failures += check(Json::parse(render_metrics_json(held))["memory"]["host"]["process_bytes"] == 6000,
                          "memory.host process_bytes: the working set when the commit is not above the VRAM");
#endif
    }

    failures += metrics_negotiation_and_state();
    failures += metrics_outcomes_and_rates();
    failures += throughput_sampling();
    failures += hosted_tool_aggregation();

    return failures == 0 ? 0 : 1;
}
