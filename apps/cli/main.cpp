#include "strict_tool_numbers.h"
#include "infernix_build_id.h"
#include "answer_sink.h"
#include "options.h"
#include "product/config/config_file.h"
#include "product/logging/logging.h"
#include "product/logging/pretty_format.h"
#include "product/logging/engine_diagnostics.h"
#include "product/logging/startup_log.h"
#include "product/log_colour/log_colour.h"
#include "product/prompt_input/prompt_input.h"
#include "product/speculative_options.h"

#include "infernix/engine.h"
#include "infernix/option_table.h"

#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#endif
#include <csignal>
#include <cstdlib>
#include <algorithm>
#include <chrono>
#include <cstdint>
#include <exception>
#include <fstream>
#include <iterator>
#include <iomanip>
#include <iostream>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>

#include <spdlog/logger.h>

namespace {

std::string format_seconds(double seconds) {
    return infernix::product::format_pretty_duration(seconds);
}

std::string format_rate(double tokens, double seconds) {
    if (tokens <= 0.0 || seconds <= 0.0) { return "n/a"; }
    return infernix::product::format_pretty_rate(tokens / seconds, "tok");
}

std::string format_percent(std::uint64_t numerator, std::uint64_t denominator) {
    if (denominator == 0) { return "n/a"; }
    return infernix::product::format_pretty_percent(static_cast<double>(numerator) /
                                                  static_cast<double>(denominator));
}

std::string format_bytes(std::uint64_t bytes) {
    return infernix::product::format_pretty_bytes(bytes);
}

std::string format_arena_used(const infernix::ArenaMemorySummary& arena) {
    return format_bytes(arena.used_bytes) + " / " + format_bytes(arena.capacity_bytes);
}

std::string format_arena_peak(const infernix::ArenaMemorySummary& arena) {
    return format_bytes(arena.peak_used_bytes) + " / " + format_bytes(arena.capacity_bytes);
}

std::string format_sampling(const infernix::ResolvedSamplingParameters& sampling) {
    if (sampling.temperature <= 0.0F) { return "greedy (temperature 0)"; }
    std::ostringstream output;
    output << std::fixed << std::setprecision(2) << "temp=" << sampling.temperature
           << " top_p=" << sampling.top_p << " top_k=" << sampling.top_k
           << " min_p=" << sampling.min_p << " presence=" << sampling.presence_penalty
           << " freq=" << sampling.frequency_penalty << " seed=" << sampling.seed;
    return output.str();
}

std::string format_finish(infernix::FinishReason reason) {
    switch (reason) {
    case infernix::FinishReason::None:
        return "none";
    case infernix::FinishReason::OutputLimit:
        return "output-limit";
    case infernix::FinishReason::ContextCapacity:
        return "context-capacity";
    case infernix::FinishReason::StopToken:
        return "stop-token";
    case infernix::FinishReason::StopString:
        return "stop-string";
    case infernix::FinishReason::Cancelled:
        return "cancelled";
    }
    return "unknown";
}

std::string format_kv_cache(infernix::KvCacheStorage storage) {
    switch (storage) {
    case infernix::KvCacheStorage::BFloat16:
        return "bf16";
    case infernix::KvCacheStorage::Int8Group64:
        return "int8-group64";
    case infernix::KvCacheStorage::Fp8E4M3Row256:
        return "fp8-e4m3-row256";
    case infernix::KvCacheStorage::Fp8Blocked:
        return "fp8-blocked";
    case infernix::KvCacheStorage::Nvfp4Group16:
        return "nvfp4";
    case infernix::KvCacheStorage::Fp8KeyNvfp4Value:
        return "k8v4";
    case infernix::KvCacheStorage::Q4KeyVq2Value:
        return "k4v2";
    case infernix::KvCacheStorage::Bf16Packed:
        return "bf16p";
    }
    return "unknown";
}

std::string format_kv_capacity_mode(infernix::KvCapacityMode mode) {
    return mode == infernix::KvCapacityMode::Automatic ? "auto" : "explicit";
}

// Stats colouring (stderr only). Each statistic gets a stable 256-colour ANSI
// colour keyed by its name (see product/log_colour), so it keeps the same
// colour on every line and can be tracked across the log as its value
// changes. Colours are on by default when stderr is a terminal, so logs
// captured to files stay plain; --log-colours on|off overrides either way.
std::optional<bool> log_colours_flag; // set from --log-colours before any output

bool stats_color_enabled() {
    static const bool enabled = [] {
        if (log_colours_flag.has_value()) { return *log_colours_flag; }
        return infernix::product::log_colour::stderr_is_console();
    }();
    return enabled;
}

std::string colorize(std::string_view text, std::string_view key) {
    return infernix::product::log_colour::colourize(text, key, stats_color_enabled());
}

void print_stage(std::string_view group, std::string_view detail, double seconds) {
    const std::string elapsed = format_seconds(seconds);
    std::cerr << std::left << std::setw(12) << group << colorize(detail, detail);
    const std::size_t detail_width = std::max<std::size_t>(detail.size(), 26);
    for (std::size_t i = detail.size(); i < detail_width; ++i) { std::cerr << ' '; }
    for (std::size_t i = elapsed.size(); i < std::max<std::size_t>(elapsed.size(), 12); ++i) {
        std::cerr << ' ';
    }
    std::cerr << colorize(elapsed, detail) << '\n';
}

void print_metric(std::string_view label, std::string_view value) {
    std::cerr << std::left << std::setw(12) << "summary" << colorize(label, label);
    const std::size_t label_width = std::max<std::size_t>(label.size(), 26);
    for (std::size_t i = label.size(); i < label_width; ++i) { std::cerr << ' '; }
    std::cerr << colorize(value, label) << '\n';
}

void print_generation_summary(const infernix::GenerationResult& result,
                              const infernix::ResolvedSamplingParameters& sampling,
                              const infernix::MemorySummary& memory) {
    print_stage("prepare", "request preparation", result.timings.prepare_seconds);
    print_stage("generate", "vision", result.timings.vision_seconds);
    print_stage("generate", "text prefill", result.timings.prefill_seconds);
    print_stage("generate", "decode", result.timings.decode_seconds);
    print_stage("generate", "total", result.timings.total_seconds);

    const std::size_t generated = result.generated_token_ids.size();
    const std::size_t decoded   = generated == 0 ? 0 : generated - 1;
    const double model_seconds  = result.timings.vision_seconds + result.timings.prefill_seconds +
                                 result.timings.decode_seconds;
    print_metric("sampling", format_sampling(sampling));
    print_metric("finish reason", format_finish(result.finish_reason));
    print_metric("prompt tokens", std::to_string(result.prompt.prompt_tokens));
    print_metric("reused prompt tokens", std::to_string(result.reused_prompt_tokens));
    print_metric("generated tokens", std::to_string(generated));
    if (result.thinking.configured_budget) {
        print_metric("thinking budget", std::to_string(*result.thinking.configured_budget));
        print_metric("model thinking tokens",
                     std::to_string(result.thinking.model_thinking_tokens));
        print_metric("thinking control tokens", std::to_string(result.thinking.injected_tokens));
        print_metric("thinking control", result.thinking.applied ? "applied" : "not applied");
    }
    print_metric("model elapsed", format_seconds(model_seconds));
    print_metric("prefill speed", format_rate(static_cast<double>(result.prompt.prompt_tokens),
                                              result.timings.prefill_seconds));
    print_metric("decode speed",
                 format_rate(static_cast<double>(decoded), result.timings.decode_seconds));
    print_metric("throughput (overall)",
                 format_rate(static_cast<double>(generated), model_seconds));

    const std::uint64_t reserved = static_cast<std::uint64_t>(memory.weights.capacity_bytes) +
                                   memory.draft_screen_bytes + memory.adapter_bytes + memory.runtime_reservation_bytes;
    print_metric("device", std::to_string(memory.device));
    print_metric("max context", std::to_string(memory.max_context));
    print_metric("KV capacity policy", format_kv_capacity_mode(memory.kv_capacity_mode));
    print_metric("KV capacity", std::to_string(memory.kv_capacity));
    print_metric("KV page groups", std::to_string(memory.kv_capacity_page_groups) + " / " +
                                       std::to_string(memory.kv_capacity_max_page_groups));
    print_metric("gpu weights used", format_arena_used(memory.weights));
    if (memory.draft_screen_bytes != 0) { print_metric("draft screen", format_bytes(memory.draft_screen_bytes)); }
    if (memory.adapter_bytes != 0) { print_metric("adapters", format_bytes(memory.adapter_bytes)); }
    print_metric("gpu sequence used", format_arena_used(memory.sequence));
    print_metric("kv cache dtype", format_kv_cache(memory.kv_cache));
    print_metric("kv cache payload", format_bytes(memory.kv_payload_bytes));
    print_metric("gpu workspace peak", format_arena_peak(memory.workspace));
    print_metric("runtime reservation", format_bytes(memory.runtime_reservation_bytes));
    print_metric("free after weights", format_bytes(memory.available_after_weights_bytes));
    print_metric("free after startup", format_bytes(memory.available_after_startup_bytes));
    print_metric("VRAM headroom", format_bytes(memory.vram_headroom_bytes));
    print_metric("planned slack", format_bytes(memory.planned_slack_bytes));
    print_metric("CUDA Graph allowance", format_bytes(memory.cuda_graph_allowance_bytes));
    print_metric("CUDA Graph memory used", format_bytes(memory.cuda_graph_measured_bytes));
    print_metric("planned device total", format_bytes(reserved));
    if (const auto& cache = memory.expert_cache) {
        print_metric("expert cache frames",
                     std::to_string(cache->frames) + " (" + format_bytes(cache->frames * cache->frame_bytes) + ", " +
                         format_percent(cache->frames, cache->routed_experts) + " of " +
                         std::to_string(cache->routed_experts) + " experts; " + std::to_string(cache->startup_frames) +
                         " at startup)");
        print_metric("expert staging", format_bytes(cache->staging_bytes));
        print_metric("expert host RAM", format_bytes(cache->host_ram_bytes) +
                                            (cache->ssd_tier ? " (the rest read from the artifact)" : " (every expert)"));
        if (cache->kv_capacity_pages != 0) {
            print_metric("elastic KV", std::to_string(cache->kv_backed_pages) + " of " +
                                           std::to_string(cache->kv_capacity_pages) + " pages backed (" +
                                           format_bytes(cache->kv_backed_bytes) + ")");
        }
    }

    if (const auto& experts = result.expert_cache; experts && experts->routed != 0) {
        print_metric("expert cache hits", format_percent(experts->hits, experts->routed) + " of " +
                                                std::to_string(experts->routed) + " routed");
        if (experts->decode_routed != 0) {
            print_metric("expert cache decode hits", format_percent(experts->decode_hits, experts->decode_routed) +
                                                       " of " + std::to_string(experts->decode_routed) + " routed");
        }
    }

    const infernix::SpeculativeStats& speculative = result.speculative;
    if (speculative.enabled) {
        const std::string backend = infernix::product::speculative_backend_name(speculative.backend);
        print_metric(backend + " draft window", std::to_string(speculative.draft_window));
        print_metric(backend + " rounds", std::to_string(speculative.rounds));
        print_metric(backend + " fallback steps", std::to_string(speculative.fallback_steps));
        print_metric(backend + " drafted tokens", std::to_string(speculative.drafted_tokens));
        print_metric(backend + " accepted tokens", std::to_string(speculative.accepted_tokens));
        print_metric(backend + " acceptance rate",
                     format_percent(speculative.accepted_tokens, speculative.drafted_tokens));
        if (speculative.rounds != 0) {
            std::ostringstream length;
            length << std::fixed << std::setprecision(2)
                   << 1.0 + static_cast<double>(speculative.accepted_tokens) /
                                static_cast<double>(speculative.rounds)
                   << " tok/round";
            print_metric(backend + " acceptance length", length.str());
        }
        if (!speculative.accepted_per_position.empty()) {
            std::ostringstream positions;
            for (std::size_t i = 0; i < speculative.accepted_per_position.size(); ++i) {
                if (i != 0) { positions << ','; }
                positions << speculative.accepted_per_position[i];
            }
            print_metric(backend + " accepted by pos", positions.str());
        }
        if (!speculative.rounds_by_draft_length.empty()) {
            std::ostringstream lengths;
            for (std::size_t i = 0; i < speculative.rounds_by_draft_length.size(); ++i) {
                if (i != 0) { lengths << ','; }
                lengths << speculative.rounds_by_draft_length[i];
            }
            print_metric(backend + " rounds by length", lengths.str());
        }
        if (speculative.tree_rounds != 0) {
            print_metric(backend + " tree rounds", std::to_string(speculative.tree_rounds));
            print_metric(backend + " tree side rounds",
                         std::to_string(speculative.tree_side_rounds));
            print_metric(backend + " tree side drafts",
                         std::to_string(speculative.tree_side_accepted_tokens));
        }
        if (speculative.ngram_tree_rounds != 0) {
            print_metric(backend + " ngram tree rounds", std::to_string(speculative.ngram_tree_rounds));
            print_metric(backend + " ngram tree other-source rounds",
                         std::to_string(speculative.ngram_tree_side_rounds));
            print_metric(backend + " ngram tree other-source drafts",
                         std::to_string(speculative.ngram_tree_side_accepted_tokens));
        }
    }
}

} // namespace

int main(int argc, char** argv) {
#ifndef _WIN32
    // A closed stdout pipe is reported as a failed write (docs/cli.md), not by ending the process.
    std::signal(SIGPIPE, SIG_IGN);
#else
    // The answer is UTF-8: an attached console is switched to it for this run (a redirected stream keeps its bytes
    // unchanged). The console belongs to the calling shell, so its own code page comes back at exit.
    static const UINT console_code_page = GetConsoleOutputCP();
    if (console_code_page != 0 && console_code_page != CP_UTF8 && SetConsoleOutputCP(CP_UTF8)) {
        std::atexit([] { SetConsoleOutputCP(console_code_page); });
    }
#endif
    infernix::cli::Options cli;
    try {
        cli = infernix::cli::parse_options(argc, argv, &infernix::Engine::artifact_architecture);
    } catch (const std::exception& error) {
        std::cerr << "error: " << error.what() << '\n';
        std::cerr << infernix::cli::usage_text(argv[0]);
        return 1;
    }
    if (cli.help_requested) {
        std::cout << infernix::cli::usage_text(argv[0]);
        return 0;
    }
    log_colours_flag = cli.log_colours;

    infernix::product::LoggingRuntime logging(
        {.logger_name  = "infernix",
         .level        = cli.log_level,
         .presentation = infernix::product::LogPresentation::Tool});
    const std::shared_ptr<spdlog::logger> logger = logging.logger();
#if defined(INFERNIX_BUILD_ID) && defined(INFERNIX_CUDA_COMPILER_VERSION)
    logger->info("build {} (CUDA {})", INFERNIX_BUILD_ID, INFERNIX_CUDA_COMPILER_VERSION);
#elif defined(INFERNIX_BUILD_ID)
    logger->info("build {}", INFERNIX_BUILD_ID);
#endif
    if (cli.config_path) {
        logger->info("{}", infernix::product::describe_config(*cli.config_path, cli.config_arguments));
    }
    infernix::product::StartupLogRenderer startup_log(logging);

    try {
        if (!cli.messages_path.empty()) { infernix::cli::require_exact_strict_tool_numbers(cli.messages_path.string()); }
        infernix::PromptInput input =
            cli.messages_path.empty()
                ? infernix::product::prompt_from_text(cli.prompt, cli.enable_thinking)
                : infernix::product::prompt_from_messages(cli.messages_path, cli.enable_thinking,
                                                        cli.enable_vision);
        input.options.reasoning_effort = cli.reasoning_effort;

        infernix::RequestOptions request;
        if (cli.json_object)
            request.constraint = infernix::OutputConstraint::json_object();
        else if (cli.regex)
            request.constraint = infernix::OutputConstraint::regex(*cli.regex);
        else if (!cli.choices.empty())
            request.constraint = infernix::OutputConstraint::choice(cli.choices);
        else if (!cli.grammar_path.empty() || !cli.json_schema_path.empty()) {
            const auto& path = cli.grammar_path.empty() ? cli.json_schema_path : cli.grammar_path;
            std::ifstream file(path, std::ios::binary);
            if (!file) throw std::invalid_argument("cannot open constraint file: " + path.string());
            std::string source(std::istreambuf_iterator<char>(file), {});
            if (file.bad()) throw std::runtime_error("failed to read constraint file");
            request.constraint = cli.grammar_path.empty()
                                     ? infernix::OutputConstraint::json_schema(std::move(source))
                                     : infernix::OutputConstraint::grammar(std::move(source));
        }
        request.execution.sampling                = cli.sampling;
        request.execution.requested_output_tokens = cli.max_new;
        request.execution.thinking.budget         = cli.thinking_budget;
        request.execution.thinking.loop           = cli.reasoning_loop;
        request.stop.token_ids                    = cli.stop_token_ids;
        request.stop.strings                      = cli.stop_strings;
        request.output.raw                        = cli.raw_output;

        infernix::EngineOptions engine_options;
        engine_options.artifact_path            = cli.artifact_path;
        engine_options.lora_path                = cli.lora_path;
        engine_options.loop_adapter_path        = cli.loop_adapter_path;
        engine_options.loop_passes              = cli.loop_passes;
        engine_options.loop_cd_omega            = cli.loop_cd_omega;
        engine_options.loop_default_passes      = cli.loop_default_passes;
        engine_options.loop_prompt_split        = cli.loop_prompt_split;
        engine_options.ablate_sidecar_path      = cli.ablate_sidecar_path;
        engine_options.dynamic_lora_path        = cli.dynamic_lora_path;
        engine_options.dynamic_ablation         = cli.dynamic_ablation;
        engine_options.chat_template_path       = cli.chat_template_path;
        engine_options.ngram_volume_path        = cli.ngram_volume_path;
        engine_options.expert_stripe_path       = cli.expert_stripe_path;
        engine_options.ngram_residency          = cli.ngram_residency;
        if (cli.expert_state) {
            engine_options.expert_state_path = *cli.expert_state;
        } else if (infernix::product::launch_model_limits(cli.artifact_architecture).allows_implicit_expert_state()) {
            engine_options.expert_state_path = cli.artifact_path.string() + ".expert-state";
        }
        engine_options.expert_state_off         = cli.expert_state && cli.expert_state->empty(); // --expert-state off
        engine_options.ram_free_bytes           = cli.ram_free_bytes;
        engine_options.ram_resize               = false; // one generation: the Engine is never idle to resize
        engine_options.expert_ram_bytes         = cli.expert_ram_bytes;
        engine_options.expert_ram_layout        = cli.expert_ram_layout;
        engine_options.expert_csf               = cli.expert_csf;
        engine_options.expert_pin_bytes         = cli.expert_pin_bytes;
        engine_options.device                   = cli.device;
        engine_options.max_context              = cli.max_context;
        engine_options.max_context_auto         = cli.max_context_auto;
        engine_options.rope_yarn_factor         = cli.rope_yarn_factor;
        engine_options.kv_capacity              = cli.kv_capacity;
        engine_options.vram_headroom_bytes      = cli.vram_headroom_bytes;
        engine_options.vram_past_budget         = cli.vram_past_budget;
        engine_options.expert_tail_skip         = cli.expert_tail_skip;
        engine_options.expert_a4_activations    = cli.expert_a4_activations;
        engine_options.expert_a16_activations   = cli.expert_a16_activations;
        engine_options.a8_activations           = cli.a8_activations;
        engine_options.q8_weights               = cli.q8_weights;
        engine_options.mistral5_weights         = cli.weights;
        engine_options.reference                = cli.reference;
        engine_options.mistral5_reference_experts = cli.reference_experts;
        engine_options.embedding_host           = cli.embedding_host;
        engine_options.head_screens             = cli.head_screens;
        engine_options.prefill_chunk            = cli.prefill_chunk;
        engine_options.kv_cache                 = cli.kv_cache;
        engine_options.kv_cache_auto            = cli.kv_cache_auto;
        engine_options.kv_window_cache          = cli.kv_window_cache;
        engine_options.logits_dtype             = cli.logits_dtype;
        engine_options.original_int8_prefill_kernel = cli.original_int8_prefill_kernel;
        engine_options.prefill_split_workspace_mib  = cli.prefill_split_workspace_mib;
        engine_options.original_nvfp4_prefill_kernel = cli.original_nvfp4_prefill_kernel;
        // The lossless route runs no fast path.
        engine_options.fast_paths                    = cli.fast_paths && !cli.lossless;
        engine_options.lossless                      = cli.lossless;
        engine_options.fast_path_candidates          = cli.fast_path_candidates;
        engine_options.fast_path_exclusions          = cli.fast_path_exclusions;
        engine_options.speculative              = cli.speculative;
        engine_options.enable_vision            = cli.enable_vision;
        engine_options.vision_offload           = cli.vision_offload;
        engine_options.vision_max_merged_tokens = cli.vision_max_merged_tokens;
        engine_options.use_cuda_graph           = cli.use_cuda_graph;
        // One CLI invocation owns exactly one request and needs no prefix cache.
        engine_options.context_cache.enabled             = false;
        engine_options.context_cache.host_capacity_bytes = 0;
        engine_options.startup_observer                  = startup_log.observer();
        engine_options.diagnostic_observer = infernix::product::engine_diagnostic_observer(logger);

        // Read from the artifact's directory before the Engine allocates anything, so a bad option is refused as
        // itself rather than after (or hidden by) a model load (RX-1144).
        if (const infernix::ModelKind* const kind = infernix::model_kind_of_architecture(cli.artifact_architecture)) {
            // What the Engine's options cannot tell from their defaults, or the CLI's own, as the option table
            // states them (the Engine refuses the rest before the load).
            const infernix::GivenOption given[] = {
                {"--reasoning-loop", cli.reasoning_loop != infernix::ReasoningLoopAction::Off},
                {"--expert-state", cli.expert_state.has_value()},
            };
            infernix::refuse_given_options(given, infernix::option_models_of_architecture(cli.artifact_architecture), kind->refusal_prefix);
            if (kind->model == infernix::OptionModel::Inkling2 && cli.kv_capacity_explicit) {
                throw std::invalid_argument("Inkling 2: --kv-capacity sizes the KV pool infernix-serve's lanes share; "
                                            "the CLI serves one request, whose pool is its context (--max-context)");
            }
        }
        infernix::Engine engine(std::move(engine_options));
        startup_log.engine_ready(engine.load_summary());
        startup_log.chat_template_roles(engine.chat_template_role_support(),
                                        cli.chat_template_path.string());
        engine.reset_memory_peaks();

        infernix::PreparedPrompt prompt = engine.prepare(std::move(input));
        // A budget caps thinking; with --no-thinking only a model whose output opens its reasoning (Inkling 2) still
        // thinks (serve's settle_thinking takes the same rule).
        if (cli.thinking_budget && cli.enable_thinking == false && !prompt.summary().opens_reasoning &&
            !prompt.summary().starts_in_reasoning) {
            throw std::invalid_argument("--thinking-budget cannot be combined with --no-thinking on this model: "
                                        "thinking is off");
        }

        if (cli.raw_output) { infernix::cli::prepare_raw_stdout(); }
        infernix::cli::AnswerSink sink(std::cout, std::cerr, cli.raw_output, infernix::cli::is_terminal(stdout),
                                       infernix::cli::is_terminal(stderr));
        infernix::GenerationHandle generation = engine.submit(std::move(prompt), std::move(request),
                                                            infernix::OutputConsumerMode::Streaming);
        const infernix::ResolvedSamplingParameters sampling = generation.resolved_sampling();
        infernix::GenerationResult result;
        const auto delivery_error = [] {
            return std::runtime_error("writing the answer to stdout failed; the output is incomplete");
        };
        try {
            // A failed write to stdout stops the generation: nothing more can be delivered.
            result = generation.wait(&sink, infernix::CancellationView([&sink] { return sink.delivery_failed(); }));
            sink.finish_streams(true, result.tool_calls);
        } catch (...) {
            // A write that failed first cancelled the generation: that is the cause. An error the Engine raised
            // first stays the error, whatever finishing the streams then meets.
            const bool delivery_first = sink.delivery_failed();
            sink.finish_streams(false);
            if (delivery_first) { throw delivery_error(); }
            throw;
        }
        if (sink.delivery_failed()) { throw delivery_error(); }

        std::cerr << "phase       detail                      elapsed/progress\n";
        if (cli.print_token_ids) {
            std::cerr << std::left << std::setw(12) << "tokens" << std::setw(26) << "generated ids";
            for (std::size_t i = 0; i < result.generated_token_ids.size(); ++i) {
                if (i != 0) { std::cerr << ' '; }
                std::cerr << result.generated_token_ids[i];
            }
            std::cerr << '\n';
        }
        print_generation_summary(result, sampling, engine.memory_summary());
        return 0;
    } catch (const std::exception& error) {
        logger->error("{}", infernix::product::format_pretty_text(error.what()));
        return 1;
    }
}
