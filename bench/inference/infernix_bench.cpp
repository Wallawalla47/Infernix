#include "infernix_bench_support.h"

#include "bench_io.h"
#include "core/gpu_telemetry.h"
#include "core/link_probe.h"
#include "infernix/engine.h"

#include <cuda_profiler_api.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <exception>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace {

std::vector<std::string> argument_vector(int argc, char** argv) {
    return std::vector<std::string>(argv, argv + argc);
}

std::string cuda_version_string(int version) {
    if (version <= 0) { return {}; }
    return std::to_string(version / 1000) + "." + std::to_string((version % 1000) / 10);
}

void fill_cuda_environment(infernix::bench::BenchEnvironment& env, int device) {
    env.device_id       = device;
    int runtime_version = 0;
    if (cudaRuntimeGetVersion(&runtime_version) == cudaSuccess) {
        env.cuda_runtime_version = cuda_version_string(runtime_version);
    }
    int driver_version = 0;
    if (cudaDriverGetVersion(&driver_version) == cudaSuccess) {
        env.cuda_driver_version = cuda_version_string(driver_version);
    }
    cudaDeviceProp properties{};
    if (cudaGetDeviceProperties(&properties, device) == cudaSuccess) {
        env.gpu_name = properties.name;
    }
}

void require_cuda(cudaError_t status, const char* operation) {
    if (status != cudaSuccess) {
        throw std::runtime_error(std::string(operation) + ": " + cudaGetErrorString(status));
    }
}

// The pinned host-to-device rate on the loaded Engine's device (its context and flags already
// set); 0 when the probe buffers cannot be allocated.
double measure_h2d(int device) {
    require_cuda(cudaSetDevice(device), "cudaSetDevice");
    void* host   = nullptr;
    void* target = nullptr;
    if (cudaHostAlloc(&host, infernix::bench::kH2dProbeBytes, cudaHostAllocDefault) !=
        cudaSuccess) {
        (void)cudaGetLastError();
        return 0.0;
    }
    double rate = 0.0;
    if (cudaMalloc(&target, infernix::bench::kH2dProbeBytes) == cudaSuccess) {
        std::memset(host, 0, infernix::bench::kH2dProbeBytes);
        rate = infernix::measure_h2d_bytes_per_second(host, target, infernix::bench::kH2dProbeBytes,
                                                      3);
        require_cuda(cudaFree(target), "cudaFree");
    } else {
        (void)cudaGetLastError();
    }
    require_cuda(cudaFreeHost(host), "cudaFreeHost");
    return rate;
}

void fill_pcie_link(infernix::bench::BenchMachine& machine, int device) {
    const infernix::GpuPcieLink link = infernix::GpuTelemetry(device).pcie_link();
    machine.pcie_generation          = link.generation;
    machine.pcie_width               = link.width;
    machine.pcie_max_generation      = link.max_generation;
    machine.pcie_max_width           = link.max_width;
}

bool has_decode_tests(const std::vector<infernix::bench::BenchTest>& tests) {
    for (const auto& test : tests) {
        if (test.has_decode()) { return true; }
    }
    return false;
}

infernix::RequestOptions
benchmark_request(const infernix::bench::BenchTest& test,
                  const std::optional<infernix::OutputConstraint>& constraint,
                  const infernix::bench::BenchEnvironment& env, std::uint64_t seed) {
    infernix::RequestOptions options;
    options.execution.requested_output_tokens = test.requested_output_tokens();
    options.execution.allow_prefix_reuse      = false;
    options.execution.sampling.temperature    = env.temperature.value_or(0.0F);
    if (env.temperature) {
        options.execution.sampling.top_p = env.top_p;
        options.execution.sampling.top_k = env.top_k;
        options.execution.sampling.min_p = env.min_p;
        options.execution.sampling.seed  = seed;
    }
    options.stop.include_model_defaults       = env.stop_at_eos;
    options.output.raw                        = true;
    options.output.preserve_special_tokens    = true;
    if (constraint) {
        options.constraint                     = constraint;
        options.stop.include_model_defaults    = true;
        options.output.raw                     = false;
        options.output.preserve_special_tokens = false;
    }
    return options;
}

void run_repetition(infernix::Engine& engine, const infernix::bench::BenchEnvironment& env,
                    const infernix::bench::BenchTest& test,
                    const std::vector<infernix::TokenId>& corpus,
                    infernix::bench::TestResult* measured = nullptr, std::uint64_t seed = 0,
                    std::uint32_t* fewest_generated = nullptr) {
    const int prompt_tokens = test.kind == infernix::bench::TestKind::Decode
                                  ? infernix::bench::kDecodeSeedTokens
                                  : test.n_prompt;
    std::vector<infernix::PreparedPrompt> prompts;
    std::vector<infernix::GenerationHandle> handles;
    std::vector<infernix::GenerationResult> generated;
    prompts.reserve(env.concurrency);
    handles.reserve(env.concurrency);
    generated.reserve(env.concurrency);
    std::vector<std::vector<infernix::TokenId>> rows;
    rows.reserve(env.concurrency);
    for (std::uint32_t row = 0; row < env.concurrency; ++row) {
        const std::size_t start = infernix::bench::row_prompt_start(corpus.size(), row, env.concurrency, env.distinct_rows);
        rows.push_back(infernix::bench::prompt_slice(corpus, prompt_tokens, start));
    }
    // RX-41: distinct starts in a repeating corpus can still build identical prompts, which would credit a batch with
    // the expert diversity it lacks: each test reports what its rows share (TestResult::rows).
    if (measured != nullptr) { measured->rows = infernix::bench::row_diversity(rows); }
    for (auto& row : rows) { prompts.push_back(engine.prepare_tokens(std::move(row), false)); }
    const auto started = std::chrono::steady_clock::now();
    for (std::uint32_t row = 0; row < env.concurrency; ++row) {
        const bool constrained =
            env.constraint.has_value() && (!env.mixed_constraints || row % 2 == 0);
        handles.push_back(
            engine.submit(std::move(prompts[row]),
                          benchmark_request(test, constrained ? env.constraint : std::nullopt, env, seed + row),
                          infernix::OutputConsumerMode::Aggregate, {.phase_timings = true}));
    }
    for (auto& handle : handles) { generated.push_back(handle.wait()); }
    const double wall_seconds =
        std::chrono::duration<double>(std::chrono::steady_clock::now() - started).count();
    for (std::uint32_t row = 0; row < env.concurrency; ++row) {
        auto& result           = generated[row];
        const bool constrained =
            env.constraint.has_value() && (!env.mixed_constraints || row % 2 == 0);
        const auto count       = static_cast<std::uint32_t>(result.generated_token_ids.size());
        const bool at_limit    = result.finish_reason == infernix::FinishReason::OutputLimit &&
                              count == test.requested_output_tokens();
        const bool grammar_done = constrained &&
                                  result.finish_reason == infernix::FinishReason::StopToken &&
                                  count <= test.requested_output_tokens();
        const bool eos_done = env.stop_at_eos && result.finish_reason == infernix::FinishReason::StopToken &&
                              count <= test.requested_output_tokens();
        if (!at_limit && !grammar_done && !eos_done) {
            throw std::runtime_error(test.label +
                                     " did not finish at its output limit or grammar EOS");
        }
        if (fewest_generated != nullptr) { *fewest_generated = std::min(*fewest_generated, count); }
        if (measured) {
            measured->reps.push_back({result.timings, std::move(result.speculative), count,
                                      result.constraint,
                                      result.engine_timing.constraint_draft_wait_exposed_seconds,
                                      result.expert_cache,
                                      env.record_qualification_ids ? std::move(result.generated_token_ids)
                                                                   : std::vector<infernix::TokenId>{}});
        }
    }
    if (measured) { measured->repetition_wall_seconds.push_back(wall_seconds); }
}

// Primes the decode graphs with the shape the resolved speculation (`env.speculative`, after the Engine loaded) will
// run. The request runs to its whole output limit: no EOS stop and no constraint, which would end it before the shape
// ran. The graph is reported primed only when every row produced all the requested tokens (observed, not assumed).
void prime_decode_graph(infernix::Engine& engine, infernix::bench::BenchEnvironment& env,
                        const std::vector<infernix::TokenId>& corpus) {
    if (!env.use_cuda_graph) { return; }
    // The geometry depends on the resolved drafter and draft widths only: the automatic-choice flags have done their
    // work (and validating them again against a resolved backend is not this function's business).
    infernix::SpeculativeOptions resolved = env.speculative;
    resolved.backend_auto                 = false;
    resolved.draft_tokens_auto            = false;
    std::uint32_t needed = 0;
    try {
        env.decode_graph_prime_output_tokens = infernix::bench::decode_graph_prime_output_tokens(resolved);
        needed                               = infernix::bench::decode_graph_prime_required_context(resolved);
    } catch (const std::exception& error) {
        std::fprintf(stderr, "warning: the decode graph prime geometry of the resolved speculation is not defined (%s): "
                             "the graphs are not primed\n", error.what());
        env.decode_graph_prime_observed_tokens = 0;
        env.decode_graph_primed                = false;
        return;
    }
    if (needed > env.max_context) {
        // The run was sized before the drafter was known: it stays alive and reports the graphs as not primed.
        std::fprintf(stderr,
                     "warning: the decode graph prime of the resolved speculation needs a context of %u, above the %u "
                     "this run was sized for (--max-ctx): the graphs are not primed\n",
                     needed, env.max_context);
        env.decode_graph_prime_observed_tokens = 0;
        env.decode_graph_primed                = false;
        return;
    }
    const int decode_tokens = static_cast<int>(env.decode_graph_prime_output_tokens - 1);
    const infernix::bench::BenchTest prime{infernix::bench::TestKind::Decode, 0, decode_tokens,
                                         "decode-graph-prime"};
    infernix::bench::BenchEnvironment prime_env = env;
    prime_env.stop_at_eos                       = false;
    prime_env.constraint.reset();
    prime_env.mixed_constraints = false;
    std::uint32_t fewest        = std::numeric_limits<std::uint32_t>::max();
    run_repetition(engine, prime_env, prime, corpus, nullptr, 0, &fewest);
    env.decode_graph_prime_observed_tokens = fewest;
    env.decode_graph_primed                = fewest == env.decode_graph_prime_output_tokens;
}

// The report appears at its path only when it was written, flushed and closed without error.
void write_output(const infernix::bench::BenchOptions& options, const std::string& text) {
    if (options.output_file.empty()) {
        // Standard output may be a redirected file: a report it could not take (a full disk, a closed pipe) fails the
        // run rather than ending it with status 0 (RX-1365).
        std::cout << text;
        std::cout.flush();
        if (!std::cout) { throw std::runtime_error("the report could not be written to standard output"); }
        return;
    }
    const std::filesystem::path path(options.output_file);
    if (!path.parent_path().empty()) { std::filesystem::create_directories(path.parent_path()); }
    bench_io::StagedOutput output(path);
    output.stream() << text;
    output.commit();
    std::cout << "wrote " << options.output_file << '\n';
}

} // namespace

int main(int argc, char** argv) {
    infernix::bench::BenchOptions options;
    try {
        options = infernix::bench::parse_args(argc, argv, &infernix::Engine::artifact_architecture);
    } catch (const std::exception& error) {
        std::cerr << "infernix_bench: " << error.what() << '\n';
        return 2;
    }
    if (options.help_requested) {
        std::cout << infernix::bench::usage_text(argc > 0 ? argv[0] : "infernix_bench");
        return 0;
    }

    try {
        const bool exact_prompt = !options.prompt_ids_path.empty();
        // The report and the route trace are written to files this run also reads (or each other): refused now, before
        // anything is measured, not after the report overwrote its own input.
        if (!options.output_file.empty()) {
            bench_io::refuse_alias(options.output_file,
                                   {options.artifact_path, options.corpus_path,
                                    infernix::bench::corpus_manifest_path(options.corpus_path), options.prompt_ids_path,
                                    options.lora_path, options.dynamic_lora_path, options.loop_adapter_path, options.ablate_sidecar_path,
                                    options.ngram_volume_path, options.expert_stripe_path, options.expert_state_path,
                                    options.constraint_file, options.route_trace_path},
                                   "--output");
        }
        std::string corpus_sha256;
        std::vector<infernix::TokenId> corpus = exact_prompt ? infernix::bench::load_prompt_ids(options.prompt_ids_path)
                                                             : infernix::bench::load_corpus_ids(options.corpus_path, &corpus_sha256);
        // --corpus-offset: every prompt starts that far into the corpus (wrapping round its end).
        std::rotate(corpus.begin(),
                    corpus.begin() + static_cast<std::ptrdiff_t>(options.corpus_offset % corpus.size()),
                    corpus.end());
        std::vector<infernix::bench::BenchTest> tests = infernix::bench::expand_tests(options);
        if (exact_prompt) {
            // Each -n N prefills the whole prompt, then decodes N tokens.
            const int prompt_tokens = static_cast<int>(corpus.size());
            for (auto& test : tests) {
                test = {infernix::bench::TestKind::PrefillDecode, prompt_tokens, test.n_gen,
                        "ids" + std::to_string(prompt_tokens) + "+tg" + std::to_string(test.n_gen)};
            }
        }
        if (options.profile_measured && (tests.size() != 1 || options.repetitions != 1)) {
            throw std::invalid_argument(
                "--profile-measured requires exactly one benchmark test and -r 1");
        }
        infernix::bench::validate_prompt_lengths(tests, corpus.size());
        const std::uint32_t max_context = infernix::bench::resolve_max_context(
            tests, options.max_context, options.speculative, options.use_cuda_graph);

        infernix::EngineOptions engine_options;
        engine_options.artifact_path   = options.artifact_path;
        engine_options.lora_path       = options.lora_path;
        engine_options.loop_adapter_path = options.loop_adapter_path;
        engine_options.loop_passes       = options.loop_passes;
        engine_options.ablate_sidecar_path = options.ablate_sidecar_path;
        engine_options.dynamic_lora_path   = options.dynamic_lora_path;
        engine_options.dynamic_ablation    = options.dynamic_ablation;
        engine_options.device          = options.device;
        engine_options.max_context     = max_context;
        engine_options.max_concurrency = options.concurrency;
        engine_options.prefill_groups  = options.prefill_groups;
        const std::uint64_t kv_capacity =
            ((static_cast<std::uint64_t>(max_context) + 63U) / 64U) * 64U * options.concurrency;
        if (kv_capacity > std::numeric_limits<std::uint32_t>::max()) {
            throw std::invalid_argument("concurrent benchmark KV capacity exceeds uint32");
        }
        engine_options.kv_capacity =
            infernix::KvCapacityPolicy::explicit_capacity(static_cast<std::uint32_t>(kv_capacity));
        engine_options.prefill_chunk                     = options.prefill_chunk;
        engine_options.original_int8_prefill_kernel      = options.original_int8_prefill_kernel;
        engine_options.kv_cache                          = options.kv_cache;
        engine_options.kv_window_cache                   = options.kv_window_cache;
        engine_options.logits_dtype                      = options.logits_dtype;
        engine_options.rope_yarn_factor                  = options.rope_yarn_factor;
        engine_options.original_nvfp4_prefill_kernel     = options.original_nvfp4_prefill_kernel;
        engine_options.fast_paths                        = options.fast_paths;
        engine_options.fast_path_candidates              = options.fast_path_candidates;
        engine_options.fast_path_exclusions              = options.fast_path_exclusions;
        engine_options.prefill_split_workspace_mib       = options.prefill_split_workspace_mib;
        engine_options.ngram_volume_path = options.ngram_volume_path;
        engine_options.ngram_residency   = options.ngram_residency;
        engine_options.expert_stripe_path = options.expert_stripe_path;
        engine_options.expert_state_path  = options.expert_state_path;
        engine_options.expert_state_off   = options.expert_state_off;
        engine_options.ram_free_bytes = options.ram_free_bytes;
        engine_options.expert_ram_bytes   = options.expert_ram_bytes;
        engine_options.expert_ram_layout  = options.expert_ram_layout;
        engine_options.expert_csf         = options.expert_csf;
        engine_options.expert_pin_bytes   = options.expert_pin_bytes;
        engine_options.vram_headroom_bytes = options.vram_headroom_bytes;
        engine_options.vram_past_budget    = options.vram_past_budget;
        engine_options.expert_tail_skip    = options.expert_tail_skip;
        engine_options.expert_a4_activations = options.expert_a4_activations;
        engine_options.expert_a16_activations = options.expert_a16_activations;
        engine_options.a8_activations        = options.a8_activations;
        engine_options.q8_weights            = options.q8_weights;
        engine_options.mistral5_weights      = options.weight_set;
        engine_options.embedding_host        = options.embedding_host;
        engine_options.head_screens          = options.head_screens;
        engine_options.context_cache.enabled            = false;
        engine_options.context_cache.host_capacity_bytes = 0;
        engine_options.speculative                       = options.speculative;
        engine_options.use_cuda_graph                    = options.use_cuda_graph;
        engine_options.route_trace_path                  = options.route_trace_path;
        // Every Engine diagnostic, Debug included: the link probe and the CPU expert team's rates
        // that tools/bench/abba.py checks are detail the products log only at debug.
        engine_options.diagnostic_observer.callback = [](const infernix::Diagnostic& diagnostic) {
            std::fprintf(stderr, "[engine] %s\n", diagnostic.message.c_str());
        };

        infernix::bench::BenchEnvironment env;
        env.artifact_path            = options.artifact_path;
        env.artifact_file_size_bytes = infernix::bench::file_size_or_zero(options.artifact_path);
        env.max_context              = max_context;
        env.rope_yarn_factor         = options.rope_yarn_factor;
        env.prefill_chunk            = options.prefill_chunk;
        env.original_int8_prefill_kernel = options.original_int8_prefill_kernel;
        env.prefill_split_workspace_mib  = options.prefill_split_workspace_mib;
        env.original_nvfp4_prefill_kernel = options.original_nvfp4_prefill_kernel;
        env.fast_paths                   = options.fast_paths;
        env.expert_tail_skip             = options.expert_tail_skip;
        env.expert_a4_activations        = options.expert_a4_activations;
        env.expert_a16_activations       = options.expert_a16_activations;
        env.a8_activations               = options.a8_activations;
        env.q8_weights                   = options.q8_weights;
        env.ngram_volume_path            = options.ngram_volume_path;
        env.ngram_residency              = options.ngram_residency;
        env.expert_stripe_path           = options.expert_stripe_path;
        env.lora_path                    = options.lora_path;
        env.ablate_sidecar_path          = options.ablate_sidecar_path;
        env.dynamic_lora_path            = options.dynamic_lora_path;
        env.dynamic_ablation             = options.dynamic_ablation;
        env.prefill_groups               = options.prefill_groups;
        env.expert_state                 = options.expert_state_off           ? std::string("off")
                                           : options.expert_state_path.empty() ? std::string("calibrated")
                                                                               : options.expert_state_path;
        env.ram_free_bytes               = options.ram_free_bytes;
        env.expert_ram_bytes             = options.expert_ram_bytes;
        env.expert_ram_layout            = options.expert_ram_layout;
        env.expert_csf                   = options.expert_csf;
        env.expert_pin_bytes            = options.expert_pin_bytes;
        env.kv_cache                 = options.kv_cache;
        env.kv_window_cache          = options.kv_window_cache;
        env.logits_dtype             = options.logits_dtype;
        env.speculative              = options.speculative;
        env.use_cuda_graph           = options.use_cuda_graph;
        env.repetitions              = options.repetitions;
        env.warmup                   = options.warmup;
        env.record_qualification_ids = options.record_qualification_ids;
        env.corpus_path              = options.corpus_path;
        env.corpus_tokens            = corpus.size();
        env.corpus_offset            = options.corpus_offset;
        env.prompt_ids_path          = options.prompt_ids_path;
        env.temperature              = options.temperature;
        env.top_p                    = options.top_p;
        env.top_k                    = options.top_k;
        env.min_p                    = options.min_p;
        env.seed                     = options.seed;
        env.stop_at_eos              = options.stop_at_eos;
        env.route_trace_path         = options.route_trace_path;
        env.concurrency              = options.concurrency;
        env.distinct_rows            = options.distinct_rows;
        env.constraint_file          = options.constraint_file;
        env.constraint               = options.constraint;
        env.mixed_constraints        = options.mixed_constraints;
        if (env.constraint && (env.constraint->kind == infernix::OutputConstraintKind::Grammar ||
                               env.constraint->kind == infernix::OutputConstraintKind::JsonSchema)) {
            std::ifstream input(options.constraint_file, std::ios::binary);
            if (!input)
                throw std::runtime_error("cannot read constraint: " + options.constraint_file);
            env.constraint->source.assign(std::istreambuf_iterator<char>(input), {});
            if (input.bad()) throw std::runtime_error("failed to read constraint file");
        }
        // Before the model loads, so the buffer never adds to the loaded model's RAM pressure.
        env.machine.ram_read_threads          = std::max(1U, std::thread::hardware_concurrency());
        env.machine.ram_read_bytes_per_second = infernix::bench::measure_ram_read_bytes_per_second(
            infernix::bench::kRamProbeBytes, env.machine.ram_read_threads);

        std::cerr << "[infernix_bench] loading " << options.artifact_path
                  << " (max_context=" << max_context
                  << ", kv_cache=" << infernix::bench::kv_cache_name(options.kv_cache) << ")\n";
        infernix::Engine engine(std::move(engine_options));
        if (!options.profile_measured) {
            env.machine.h2d_bytes_per_second = measure_h2d(options.device);
        }
        env.prefill_chunk = engine.options().prefill_chunk; // the model's default when unset
        env.a8_activations = engine.options().a8_activations; // Qwen4-35B-A3B Dense8's default takes them
        // --spec auto resolves to the artifact's drafter (or none); --draft-tokens auto to a ceiling,
        // or on Qwen3.5/3.6 without adaptive-mtp to a fixed length.
        env.speculative.backend           = engine.options().speculative.backend;
        env.speculative.backend_auto      = engine.options().speculative.backend_auto;
        env.speculative.draft_tokens      = engine.options().speculative.draft_tokens;
        env.speculative.draft_tokens_auto = engine.options().speculative.draft_tokens_auto;
        env.speculative.proposal_head     = engine.options().speculative.proposal_head;
        fill_cuda_environment(env, options.device);
        env.load   = engine.load_summary();
        if (env.load.weights_converted_at_load) {
            env.use_cuda_graph = engine.options().use_cuda_graph;
            env.fast_paths = engine.options().fast_paths;
        }
        env.memory = engine.memory_summary();
        env.head_screens      = options.head_screens;
        env.draft_head_screen = env.load.draft_head_screen;
        {
            // RX-40: are the corpus's ids this artifact's tokens for the text they were baked from?
            const std::optional<infernix::bench::CorpusProbe> probe =
                exact_prompt ? std::nullopt : infernix::bench::load_corpus_probe(options.corpus_path);
            std::optional<std::vector<infernix::TokenId>> artifact_ids;
            if (probe) { artifact_ids = engine.tokenize_text(probe->text); }
            env.corpus_tokenizer          = infernix::bench::corpus_tokenizer_label(probe, artifact_ids, exact_prompt, corpus_sha256);
            if (env.corpus_tokenizer == "corpus_changed") {
                std::fprintf(stderr,
                             "warning: %s does not match the ids_sha256 of its manifest: the manifest's tokenizer probe "
                             "describes other ids, so the corpus's tokenizer is unverified\n",
                             options.corpus_path.c_str());
            }
            env.corpus_tokenizer_model_id = probe ? probe->tokenizer_model_id : std::string();
            if (env.corpus_tokenizer == "mismatched") {
                std::fprintf(stderr,
                             "warning: the corpus was baked with %s's tokenizer, and this artifact's tokenizer encodes "
                             "its probe differently: the prompts are synthetic token sequences (a throughput shape, "
                             "not what a drafter, acceptance or expert locality would see on text)\n",
                             env.corpus_tokenizer_model_id.c_str());
            }
        }

        // The route trace's phases (DR-855): priming, then each test's warm-ups and measured repetitions.
        engine.mark_route_trace_phase(infernix::RouteTracePhase::Prime, 0);
        if (options.use_cuda_graph && has_decode_tests(tests)) { prime_decode_graph(engine, env, corpus); }

        std::vector<infernix::bench::TestResult> results;
        results.reserve(tests.size());
        for (std::size_t i = 0; i < tests.size(); ++i) {
            const auto& test = tests[i];
            std::cerr << "[infernix_bench] test " << (i + 1) << '/' << tests.size() << ' '
                      << test.label << ": warmup=" << options.warmup
                      << " reps=" << options.repetitions << '\n';

            infernix::bench::TestResult result;
            result.test        = test;
            result.concurrency = env.concurrency;
            engine.reset_memory_peaks();
            // Sampled requests: row k of measured repetition r draws with seed + r * concurrency + k;
            // warm-ups with seeds a million further on.
            engine.mark_route_trace_phase(infernix::RouteTracePhase::Warmup, static_cast<std::uint32_t>(i));
            for (int warmup = 0; warmup < options.warmup; ++warmup) {
                run_repetition(engine, env, test, corpus, nullptr,
                               env.seed + 1000000ULL + static_cast<std::uint64_t>(warmup) * env.concurrency);
            }
            result.reps.reserve(static_cast<std::size_t>(options.repetitions) * env.concurrency);
            // The measured repetitions' execution units: maxima restarted after the warm-ups.
            engine.reset_execution_maxima();
            const infernix::RuntimeStats before = engine.runtime_stats();
            if (options.profile_measured) {
                require_cuda(cudaDeviceSynchronize(), "profile pre-boundary synchronize");
                require_cuda(cudaProfilerStart(), "cudaProfilerStart");
            }
            engine.mark_route_trace_phase(infernix::RouteTracePhase::Measured, static_cast<std::uint32_t>(i));
            for (int repetition = 0; repetition < options.repetitions; ++repetition) {
                run_repetition(engine, env, test, corpus, &result,
                               env.seed + static_cast<std::uint64_t>(repetition) * env.concurrency);
            }
            if (options.profile_measured) {
                require_cuda(cudaDeviceSynchronize(), "profile post-boundary synchronize");
                require_cuda(cudaProfilerStop(), "cudaProfilerStop");
            }
            // memory_summary waits for the worker's boundary, so the runtime stats are the runs'
            // last.
            const infernix::MemorySummary memory    = engine.memory_summary();
            const infernix::RuntimeStats after = engine.runtime_stats();
            result.execution = infernix::bench::execution_delta(before.execution, after.execution);
            result.prefill_shared_units =
                after.host_work.prefill_shared_units - before.host_work.prefill_shared_units;
            result.workspace_peak_bytes           = memory.workspace_logical_peak_bytes;
            result.workspace_allocator_peak_bytes = memory.workspace.peak_used_bytes;
            results.push_back(std::move(result));
        }
        // Right after the measured runs: an idle GPU lowers its link generation.
        fill_pcie_link(env.machine, options.device);

        std::string report;
        switch (options.output) {
        case infernix::bench::OutputFormat::Table:
            report = infernix::bench::format_table(env, results);
            break;
        case infernix::bench::OutputFormat::Json:
            report = infernix::bench::format_json(env, argument_vector(argc, argv), results);
            break;
        case infernix::bench::OutputFormat::Csv:
            report = infernix::bench::format_csv(env, results);
            break;
        }
        write_output(options, report);
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "infernix_bench: " << error.what() << '\n';
        return 1;
    }
}
