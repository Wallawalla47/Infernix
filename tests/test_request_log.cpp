#include "serve/operational_log.h"
#include "serve/request_log.h"
#include "serve/server_tools.h"

#include <nlohmann/json.hpp>
#include <spdlog/logger.h>
#include <spdlog/sinks/ostream_sink.h>

#include <chrono>
#include <thread>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <memory>
#include <optional>
#include <span>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#include <process.h>
#else
#include <unistd.h>
#endif

namespace {

using namespace infernix::serve;
using Json = nlohmann::json;

long long test_process_id() {
#ifdef _WIN32
    return _getpid();
#else
    return ::getpid();
#endif
}

int check(bool condition, const char* message) {
    if (condition) { return 0; }
    std::cerr << message << '\n';
    return 1;
}

std::vector<Json> read_records(const std::filesystem::path& path) {
    std::vector<Json> records;
    std::ifstream input(path);
    for (std::string line; std::getline(input, line);) {
        if (!line.empty()) { records.push_back(Json::parse(line)); }
    }
    return records;
}

} // namespace

int main() {
    int failures = 0;

    bool protected_artifact_rejected = false;
    try {
        JsonlRequestLog unsafe("same-path.ninfer", "same-path.ninfer");
    } catch (const std::invalid_argument&) { protected_artifact_rejected = true; }
    failures += check(protected_artifact_rejected,
                      "request log accepted the model artifact as its output path");

    ServeOptions options;
    options.artifact_path                  = "/models/qwen3_6_27b.ninfer";
    options.host                           = "127.0.0.1";
    options.port                           = 8123;
    options.api_key                        = "must-not-appear";
    options.model_id_override              = "deployment-alias";
    options.request_log_jsonl              = "requests.jsonl";
    options.max_context                    = 262144;
    options.kv_capacity                    = infernix::KvCapacityPolicy::explicit_capacity(524288);
    options.prefill_chunk                  = 1024;
    options.log_stats_interval_ms          = 2500;
    options.kv_cache                       = infernix::KvCacheStorage::Fp8E4M3Row256;
    options.speculative.backend            = infernix::SpeculativeBackend::Mtp;
    options.speculative.draft_tokens       = 3;
    options.speculative.proposal_head      = infernix::ProposalHead::Optimized;
    options.enable_vision                  = false;
    options.allow_prefix_reuse             = true;
    options.preserve_thinking              = true;
    options.default_thinking_budget        = 512;
    options.max_thinking_budget            = 2048;
    options.sampling_overrides.temperature = 0.6F;
    options.startup_argv = {"infernix-serve", options.artifact_path, "--api-key", "<redacted>"};

    infernix::EngineOptions engine_options;
    engine_options.artifact_path                     = options.artifact_path;
    engine_options.device                            = options.device;
    engine_options.max_context                       = options.max_context;
    engine_options.max_concurrency                   = 2;
    engine_options.max_pending_requests              = options.max_pending_requests;
    engine_options.pending_timeout_ms                = options.pending_timeout_ms;
    engine_options.prefill_chunk                     = options.prefill_chunk;
    engine_options.kv_cache                          = options.kv_cache;
    engine_options.speculative                       = options.speculative;
    engine_options.enable_vision                     = options.enable_vision;
    engine_options.use_cuda_graph                    = options.use_cuda_graph;
    engine_options.context_cache.hybrid.device_snapshot_slots  = 2;
    engine_options.context_cache.host_capacity_bytes = 64ULL << 20;

    const infernix::ModelSamplingDefaults sampling_defaults{
        .thinking     = {.temperature = 1.0F, .top_k = 20, .top_p = 0.95F},
        .non_thinking = {.temperature = 0.7F, .top_k = 20, .top_p = 0.8F, .presence_penalty = 1.5F},
    };

    infernix::LoadSummary load;
    load.architecture         = "Qwen3_5ForCausalLM";
    load.model_name           = "qwen3.6-27b";
    load.weight_formats       = {"q4_g64_fp16", "q8_g32_fp16"};
    load.load_seconds         = 1.234567890123;
    load.upload_seconds       = 0.345678901234;
    load.artifact_bytes_read  = 1000;
    load.host_to_device_bytes = 900;
    load.peak_staging_bytes   = 128;
    load.device_object_count  = 42;
    load.host_object_count    = 6;
    load.context_cost         = {
                .transfer_source   = infernix::ContextCostPresetSource::External,
                .prefill_source    = infernix::ContextCostPresetSource::CompiledDefault,
                .hardware_class    = "nvidia-geforce-rtx-5090-sm120",
                .prefill_signature = "example-prefill-signature",
                .preset_path       = "local-costs.json",
    };

    infernix::MemorySummary memory;
    memory.max_context                 = 262144;
    memory.kv_capacity_mode            = infernix::KvCapacityMode::Explicit;
    memory.kv_capacity                 = 524288;
    memory.kv_capacity_page_groups     = 8192;
    memory.kv_capacity_max_page_groups = 16384;
    memory.kv_cache                    = infernix::KvCacheStorage::Fp8E4M3Row256;
    memory.weights.capacity_bytes      = 100;
    memory.sequence.capacity_bytes     = 200;
    memory.workspace.capacity_bytes    = 500;
    memory.vision_workspace            = infernix::VisionWorkspaceMemorySummary{
                   .aggregate_prompt_tokens = 32768,
                   .max_item_tokens         = 16384,
                   .general_capacity_bytes  = 300,
                   .encode_peak_bytes       = 400,
                   .handoff_offset_bytes    = 300,
                   .handoff_capacity_bytes  = 200,
                   .handoff_active_bytes    = 0,
                   .handoff_peak_bytes      = 150,
    };
    memory.draft_screen_bytes                = 357;
    memory.adapter_bytes                     = 304;
    memory.minimum_runtime_reservation_bytes = 1300;
    memory.kv_capacity_increment_bytes       = 100;
    memory.runtime_reservation_bytes         = 1600;
    memory.available_after_weights_bytes     = 1700;
    memory.available_after_startup_bytes     = 180;
    memory.planned_slack_bytes               = 100;
    memory.cuda_graph_allowance_bytes        = 600;
    memory.cuda_graph_measured_bytes         = 450;
    memory.kv_payload_bytes                  = 400;

    ServerLogEnvironment environment;
    environment.device                    = 0;
    environment.gpu_name                  = "NVIDIA GeForce RTX 5090";
    environment.gpu_uuid                  = "GPU-00000000-0000-0000-0000-000000000000";
    environment.total_device_memory_bytes = 32000000000ULL;
    environment.compute_capability_major  = 12;
    environment.compute_capability_minor  = 0;
    environment.cuda_compile_version      = "13.1";
    environment.cuda_runtime_version      = "13.1";
    environment.cuda_driver_version       = "13.1";

    const Json server = Json::parse(format_server_start_json(
        "serve-test", 1000, options, engine_options, sampling_defaults, "deployment-alias", load,
        memory, environment, std::uint64_t{123456}));
    failures += check(server.at("artifact_type") == kRequestLogArtifactType,
                      "server record artifact type mismatch");
    failures += check(server.at("schema_version") == kRequestLogSchemaVersion,
                      "server record schema mismatch");
    failures += check(server.at("event") == "server_start", "server event mismatch");
    failures += check(server.at("server").at("public_model_id") == "deployment-alias",
                      "resolved public model id missing");
    failures += check(server.at("artifact").at("architecture") == "Qwen3_5ForCausalLM",
                      "server target missing");
    failures +=
        check(server.at("artifact").at("formats") == Json::array({"q4_g64_fp16", "q8_g32_fp16"}),
              "server weights id missing");
    failures += check(server.at("artifact").at("size_bytes") == 123456, "artifact size missing");
    failures += check(server.at("artifact").at("ablate_sidecar").is_null(),
                      "server_start names no ablation sidecar when none was applied");
    failures += check(server.at("artifact").at("loop_adapter").is_null(),
                      "server_start names no loop adapter when none was applied");
    failures += check(server.at("engine").at("max_context") == 262144, "max context missing");
    failures += check(server.at("engine").at("kv_capacity") == 524288, "KV capacity missing");
    failures += check(server.at("engine").at("kv_capacity_mode") == "explicit" &&
                          server.at("engine").at("kv_capacity_page_groups") == 8192 &&
                          server.at("engine").at("kv_capacity_max_page_groups") == 16384,
                      "KV capacity resolution metadata missing");
    failures +=
        check(server.at("engine").at("log_stats_interval_ms") == 2500, "stats interval missing");
    failures += check(server.at("server").at("request_log_jsonl") == "requests.jsonl",
                      "request log path missing");
    failures += check(server.at("server").at("thinking_answer_room") == true,
                      "server_start did not record the thinking answer room");
    failures += check(server.at("server").at("default_thinking_budget") == 512,
                      "server thinking budget missing");
    failures += check(server.at("server").at("max_thinking_budget") == 2048,
                      "server_start did not record --max-thinking-budget");
    failures += check(server.at("engine").at("kv_cache") == "fp8-e4m3-row256", "KV type missing");
    failures += check(server.at("engine").at("logits_dtype") == "fp32", "logits dtype missing");
    failures += check(server.at("engine").at("kv_window_cache") == "auto", "the windows' KV format missing");
    failures +=
        check(server.at("engine").at("draft_tree_nodes") == Json::array({0, 0, 0, 0, 0, 0, 0, 0}) &&
                  server.at("engine").at("draft_tree_auto") == false &&
                  server.at("engine").at("draft_tree_paths") == 8 &&
                  server.at("engine").at("ngram_tree_nodes") == 0,
              "tree verification table missing");
    options.kv_cache        = infernix::KvCacheStorage::Nvfp4Group16;
    engine_options.kv_cache = options.kv_cache;
    memory.kv_cache         = options.kv_cache;
    const Json nvfp4_server = Json::parse(format_server_start_json(
        "serve-test", 1000, options, engine_options, sampling_defaults, "deployment-alias", load,
        memory, environment, std::uint64_t{123456}));
    failures +=
        check(nvfp4_server.at("engine").at("kv_cache") == "nvfp4", "NVFP4 KV report name missing");
    options.kv_cache        = infernix::KvCacheStorage::Fp8KeyNvfp4Value;
    engine_options.kv_cache = options.kv_cache;
    memory.kv_cache         = options.kv_cache;
    const Json k8v4_server  = Json::parse(format_server_start_json(
        "serve-test", 1000, options, engine_options, sampling_defaults, "deployment-alias", load,
        memory, environment, std::uint64_t{123456}));
    failures +=
        check(k8v4_server.at("engine").at("kv_cache") == "k8v4", "K8V4 KV report name missing");
    for (const auto& [storage, name] :
         {std::pair{infernix::KvCacheStorage::Q4KeyVq2Value, "k4v2"},
          std::pair{infernix::KvCacheStorage::Bf16Packed, "bf16p"},
          std::pair{infernix::KvCacheStorage::Fp8Blocked, "fp8-blocked"}}) {
        options.kv_cache        = storage;
        engine_options.kv_cache = storage;
        memory.kv_cache         = storage;
        const Json named_server = Json::parse(format_server_start_json(
            "serve-test", 1000, options, engine_options, sampling_defaults, "deployment-alias",
            load, memory, environment, std::uint64_t{123456}));
        failures += check(named_server.at("engine").at("kv_cache") == name,
                          (std::string("the server record does not name the KV format ") + name).c_str());
    }
    failures += check(server.at("engine").at("vision") == false, "Vision state missing");
    failures += check(server.at("engine").at("speculative_backend") == "mtp",
                      "speculative backend missing");
    failures +=
        check(server.at("engine").at("proposal_head") == "optimized", "proposal head missing");
    failures += check(
        server.at("engine").at("context_cost").at("transfer_source") == "external" &&
            server.at("engine").at("context_cost").at("prefill_source") == "compiled-default" &&
            server.at("engine").at("context_cost").at("hardware_class") ==
                "nvidia-geforce-rtx-5090-sm120" &&
            server.at("engine").at("context_cost").at("preset_path") == "local-costs.json",
        "resolved context-cost layers missing");
    failures += check(server.at("engine").at("prefix_reuse") == true, "prefix-reuse state missing");
    {
        // A scoring Engine turns the prefix cache off whatever the command line says.
        infernix::EngineOptions scoring = engine_options;
        scoring.context_cache.enabled   = false;
        const Json record               = Json::parse(format_server_start_json(
            "serve-test", 1000, options, scoring, sampling_defaults, "deployment-alias", load, memory, environment,
            std::uint64_t{123456}));
        failures += check(record.at("engine").at("prefix_reuse") == false, "server_start's prefix reuse is not the Engine's");
    }
    failures += check(
        server.at("engine").at("context_cache").at("device_snapshot_slots") == 2 &&
            server.at("engine").at("context_cache").at("total_device_state_slots") == 4 &&
            server.at("engine").at("context_cache").at("host_capacity_bytes") == (64ULL << 20),
        "resolved context-cache configuration missing");
    failures += check(server.at("server").at("default_preserve_thinking") == true,
                      "server preserve-thinking default missing");
    failures += check(server.at("server").at("claude_code_prompt") == "as-sent",
                      "server Claude Code prompt setting missing");
    failures +=
        check(server.at("sampling_defaults").at("thinking").at("temperature") == 1.0 &&
                  server.at("sampling_defaults").at("non_thinking").at("presence_penalty") == 1.5,
              "registered mode-specific sampling defaults missing");
    failures += check(
        server.at("sampling_defaults").at("server_overrides").at("temperature").get<float>() ==
                0.6F &&
            server.at("sampling_defaults").at("server_overrides").at("top_p").is_null(),
        "server sampling overrides lost omission state");
    failures += check(server.at("environment").at("gpu_name") == "NVIDIA GeForce RTX 5090",
                      "GPU name missing");
    failures +=
        check(server.at("memory").at("workspace").at("capacity_bytes") == 500 &&
                  server.at("memory").at("vision_workspace").at("general_capacity_bytes") == 300 &&
                  server.at("memory").at("vision_workspace").at("handoff_capacity_bytes") == 200 &&
                  server.at("memory").at("vision_workspace").at("handoff_peak_bytes") == 150,
              "Vision workspace layout missing");
    failures += check(server.at("memory").at("cuda_graph_measured_bytes") == 450,
                      "server_start memory reports the measured CUDA Graph bytes");
    failures += check(server.at("memory").at("cuda_graph_allowance_bytes") == 600,
                      "CUDA Graph allowance missing");
    failures += check(server.at("memory").at("runtime_reservation_bytes") == 1600 &&
                          server.at("memory").at("available_after_weights_bytes") == 1700 &&
                          server.at("memory").at("available_after_startup_bytes") == 180 &&
                          server.at("memory").at("vram_headroom_bytes") == 0 &&
                          server.at("memory").at("planned_slack_bytes") == 100,
                      "adaptive KV memory ledger missing");
    failures += check(server.at("memory").at("draft_screen_bytes") == 357 &&
                          server.at("memory").at("adapter_bytes") == 304,
                      "server_start memory names the draft screen and the LoRA adapter beside the weights");
    failures += check(!server.at("memory").contains("host_context_capacity_bytes"),
                      "the removed Host context ledger is still reported");
    failures += check(server.dump().find("must-not-appear") == std::string::npos,
                      "server JSON leaked the API key");
    failures += check(server.at("argv").at(3) == "<redacted>",
                      "server argv did not retain the redaction marker");
    failures += check(server.at("config").is_null(), "server_start reports a config file it was not given");
    {
        ServeOptions configured     = options;
        configured.config_path      = "serve.toml";
        configured.config_arguments = {"--port", "9000", "--api-key", "<redacted>"};
        const Json with_config      = Json::parse(format_server_start_json(
            "serve-test", 1000, configured, engine_options, sampling_defaults, "deployment-alias", load, memory,
            environment, std::uint64_t{123456}));
        failures += check(with_config.at("config").at("path") == "serve.toml" &&
                              with_config.at("config").at("arguments").size() == 4 &&
                              with_config.at("config").at("arguments").at(3) == "<redacted>",
                          "server_start does not record the config file and its redacted options");
    }

    GenerationRequest request;
    request.max_tokens = 4096;
    request.messages.resize(2);
    request.messages.front().content.push_back(ContentPart{.kind = ContentKind::Image});

    PreparedRequest prepared;
    prepared.enable_thinking                           = true;
    prepared.thinking_budget                           = 256;
    prepared.reasoning_effort                          = infernix::ReasoningEffort::XHigh;
    prepared.preserve_thinking                         = true;
    prepared.sampling.temperature                      = 0.6F;
    prepared.sampling.top_p                            = 0.95F;
    prepared.sampling.top_k                            = 20;
    prepared.sampling.min_p                            = 0.0F;
    prepared.sampling.presence_penalty                 = 1.0F;
    prepared.sampling.frequency_penalty                = 0.0F;
    prepared.sampling.seed                             = 7632647173703958409ULL;
    prepared.acquisition_seconds                       = 0.004;
    prepared.preparation.seconds                       = 0.12;
    prepared.preparation.media_preprocess_seconds      = 0.08;
    prepared.preparation.media_preprocess_work_seconds = 0.31;
    prepared.preparation.tokenize_seconds              = 0.02;
    prepared.preparation.media_items                   = 1;
    prepared.preparation.media_cache_misses            = 1;
    prepared.preparation.built_patch_bytes             = 49152;
    prepared.preparation.instruction_role_lowerings    = 2;

    const RequestLogMetadata metadata{
        .http_request_id                   = "req_wire_923",
        .response_id                       = "chatcmpl_wire_471",
        .model                             = "qwen3.6-27b",
        .stream                            = false,
        .output_tokens_explicit            = true,
        .preserve_thinking_semantic_change = true,
        .label                             = "bench fl02/a",
    };
    const RequestLogContext context =
        make_request_log_context(7, "openai_chat_completions", request, metadata, prepared);
    const OperationalRecord pretty_start = render_request_start(context);
    failures += check(
        pretty_start.message ==
            "req#7 started | openai-chat non-stream | 2 messages | max output 4,096 | thinking "
            "xhigh, budget 256 | media 1, prepared 120 ms | preserve thinking",
        "pretty request-start record mismatch");
    {
        // A request whose instruction roles the template lowered says so once per process, at info;
        // a request without one adds nothing.
        std::ostringstream stream;
        auto sink = std::make_shared<spdlog::sinks::ostream_sink_mt>(stream);
        sink->set_pattern("%l %v");
        auto logger = std::make_shared<spdlog::logger>("operational-test", sink);
        logger->set_level(spdlog::level::info);
        const OperationalLog log(logger);
        RequestLogContext plain = context;
        plain.preparation.instruction_role_lowerings = 0;
        log.request_start(plain);
        log.request_start(context);
        log.request_start(context);
        logger->flush();
        const std::string text = stream.str();
        const std::string note =
            "info chat template | req#7: 2 system or developer messages were sent under another role, since "
            "the artifact's template cannot place them there (a later one as user, a leading developer one "
            "as system; text and position unchanged; later requests count theirs in --request-log-jsonl) | "
            "to keep every role, pass --chat-template tools/chat_templates/qwen3_8.jinja";
        const std::size_t first = text.find("chat template |");
        failures += check(text.find(note) != std::string::npos &&
                              text.find("chat template |", first + 1) == std::string::npos,
                          "the chat template role note is missing, unclear or repeated");
    }
    {
        // A top_k above the sampler's candidates says so once per process, as a warning; one within them adds nothing.
        std::ostringstream stream;
        auto sink = std::make_shared<spdlog::sinks::ostream_sink_mt>(stream);
        sink->set_pattern("%l %v");
        auto logger = std::make_shared<spdlog::logger>("operational-test", sink);
        const OperationalLog log(logger);
        GenerationRequest wide = request;
        wide.sampling.top_k    = 20;
        log.request_start(make_request_log_context(7, "openai_chat_completions", wide, metadata, prepared));
        wide.sampling.top_k = -1;
        log.request_start(make_request_log_context(8, "openai_chat_completions", wide, metadata, prepared));
        failures += check(stream.str().find("top_k |") == std::string::npos,
                          "a top_k within the sampler's candidates was reported as narrowed");
        wide.sampling.top_k = 64;
        const RequestLogContext narrowed =
            make_request_log_context(9, "openai_chat_completions", wide, metadata, prepared);
        log.request_start(narrowed);
        log.request_start(narrowed);
        logger->flush();
        const std::string text  = stream.str();
        const std::size_t first = text.find("warning top_k | req#9: top_k 64 is above the sampler's 20 candidates; it "
                                            "samples with top_k 20");
        failures += check(first != std::string::npos && text.find("top_k |", first + 16) == std::string::npos,
                          "the narrowed top_k note is missing, unclear or repeated");
    }
    RequestLogContext default_thinking = context;
    default_thinking.requested_reasoning_effort.reset();
    default_thinking.thinking_budget.reset();
    const std::string default_thinking_start = render_request_start(default_thinking).message;
    failures +=
        check(default_thinking_start.find("thinking template default") != std::string::npos &&
                  default_thinking_start.find("unresolved") == std::string::npos,
              "default thinking state leaks an internal resolution detail");
    const Json started = Json::parse(format_request_start_json("serve-test", 2000, context));
    failures +=
        check(started.at("request").at("request_id") == 7, "request id missing from start record");
    failures += check(started.at("request").at("http_request_id") == "req_wire_923" &&
                          started.at("request").at("response_id") == "chatcmpl_wire_471",
                      "public wire identities were not preserved in the start record");
    failures += check(started.at("request").at("label") == "bench fl02/a",
                      "request label missing from the start record");
    failures += check(started.at("request").at("requested_output_tokens") == 4096,
                      "request output budget missing");
    failures += check(started.at("request").at("enable_thinking") == true,
                      "resolved thinking mode missing");
    failures += check(started.at("request").at("thinking_budget") == 256,
                      "resolved thinking budget missing");
    failures += check(started.at("request").at("requested_reasoning_effort") == "xhigh" &&
                          !started.at("request").contains("resolved_reasoning_effort"),
                      "requested and resolved reasoning effort are not distinguished");
    failures += check(started.at("request").at("preserve_thinking") == true &&
                          started.at("request").at("preserve_thinking_semantic_change") == true,
                      "resolved preserve-thinking metadata missing");
    failures += check(started.at("request").at("sampling").at("seed") == 7632647173703958409ULL,
                      "resolved seed missing");
    failures += check(started.at("request").at("media_item_count") == 1 &&
                          started.at("preparation_seconds").at("acquisition") == 0.004 &&
                          started.at("preparation_seconds").at("media_preprocess_work") == 0.31 &&
                          started.at("preparation_seconds").at("tokenize") == 0.02 &&
                          started.at("preparation_seconds").at("cache_misses") == 1,
                      "request-scoped media preparation diagnostics missing");
    failures += check(started.at("preparation_seconds").at("instruction_role_lowerings") == 2,
                      "instruction role lowering count missing from the preparation block");
    {
        // Chat Completions' assistant messages without reasoning, by kind, as /metrics counts them; null on a
        // request that does not count them.
        failures += check(started.at("request").at("reasoning_missing").is_null() &&
                              started.at("request").at("reasoning_restored").is_null(),
                          "a request without reasoning counts must log them as null");
        RequestLogMetadata counted = metadata;
        counted.reasoning = ReasoningRestore{.missing  = {.tool_calls = 1, .answers = 3},
                                             .restored = {.tool_calls = 0, .answers = 3}};
        const Json chat = Json::parse(format_request_start_json(
            "serve-test", 2000, make_request_log_context(9, "openai_chat_completions", request, counted, prepared)));
        failures += check(chat.at("request").at("reasoning_missing") == Json{{"tool_call", 1}, {"answer", 3}} &&
                              chat.at("request").at("reasoning_restored") == Json{{"tool_call", 0}, {"answer", 3}},
                          "the request's missing and restored reasoning counts are not in its start record");
    }

    ApiError preparation_error;
    preparation_error.status             = 400;
    preparation_error.type               = "invalid_request_error";
    preparation_error.param              = "messages";
    preparation_error.code               = "context_length_exceeded";
    preparation_error.message            = "sentinel-client-value\nsecond-record";
    GenerationRequest rejected_request   = request;
    rejected_request.reasoning_effort    = RequestedReasoningEffort::High;
    RequestLogMetadata rejected_metadata = metadata;
    rejected_metadata.http_request_id    = "req_rejected_812";
    rejected_metadata.response_id.clear();
    rejected_metadata.label.clear();
    const RequestRejectionLogContext rejected_context = make_request_rejection_log_context(
        8, "anthropic_messages", rejected_request, rejected_metadata, preparation_error);
    const Json rejected =
        Json::parse(format_request_rejected_json("serve-test", 2500, rejected_context));
    failures +=
        check(rejected.at("event") == "request_rejected" && rejected.at("phase") == "prepare",
              "preparation rejection event or phase mismatch");
    failures += check(rejected.at("request").at("request_id") == 8 &&
                          rejected.at("request").at("http_request_id") == "req_rejected_812" &&
                          rejected.at("request").at("response_id") == "" &&
                          rejected.at("request").at("label").is_null() &&
                          rejected.at("request").at("media_item_count") == 1 &&
                          rejected.at("request").at("message_count") == 2,
                      "preparation rejection request shape missing");
    failures += check(rejected.at("request").at("requested_reasoning_effort") == "high" &&
                          !rejected.at("request").contains("resolved_reasoning_effort"),
                      "rejection log fabricated a resolved reasoning effort");
    failures += check(rejected.at("error").at("status") == 400 &&
                          rejected.at("error").at("code") == "context_length_exceeded" &&
                          rejected.at("error").at("param") == "messages" &&
                          rejected.at("error").at("message") == preparation_error.message,
                      "preparation rejection API error missing");
    // IC-D45: every tool choice has its name in the start and the rejection record (a named tool and Anthropic's
    // `any` and `tool` are Required).
    for (const auto& [mode, name] : {std::pair{infernix::ToolChoiceMode::Auto, "auto"},
                                     std::pair{infernix::ToolChoiceMode::None, "none"},
                                     std::pair{infernix::ToolChoiceMode::Required, "required"}}) {
        GenerationRequest choosing = request;
        choosing.tool_choice.mode  = mode;
        const Json start           = Json::parse(format_request_start_json(
            "serve-test", 2000, make_request_log_context(10, "openai_chat_completions", choosing, metadata, prepared)));
        const Json refusal = Json::parse(format_request_rejected_json(
            "serve-test", 2500,
            make_request_rejection_log_context(11, "anthropic_messages", choosing, rejected_metadata,
                                               preparation_error)));
        failures += check(start.at("request").at("tool_choice") == name &&
                              refusal.at("request").at("tool_choice") == name,
                          (std::string("the request records do not name the tool choice ") + name).c_str());
    }
    const OperationalRecord client_rejection = render_request_rejected(rejected_context);
    failures += check(
        client_rejection.severity == OperationalSeverity::Info &&
            client_rejection.message.find("req#8 rejected during prepare") != std::string::npos &&
            client_rejection.message.find("context length exceeded") != std::string::npos &&
            client_rejection.message.find("sentinel-client-value") == std::string::npos &&
            client_rejection.message.find('\n') == std::string::npos,
        "operational rejection severity or client-data policy mismatch");
    RequestRejectionLogContext overload_context = rejected_context;
    overload_context.error.status               = 429;
    overload_context.error.code                 = "server_overloaded";
    failures +=
        check(render_request_rejected(overload_context).severity == OperationalSeverity::Warning,
              "operational overload rejection is not warning severity");

    GenerationOutcome outcome;
    outcome.prompt_tokens                   = 401;
    outcome.completion_tokens               = 1024;
    outcome.finish_reason                   = infernix::FinishReason::OutputLimit;
    outcome.timings.prepare_seconds         = 0.1234567890123;
    outcome.timings.first_token_seconds     = 0.3580246791357;
    outcome.timings.vision_seconds          = 0.0;
    outcome.timings.prefill_seconds         = 0.2345678901234;
    outcome.timings.decode_seconds          = 5.3456789012345;
    outcome.timings.total_seconds           = 5.7037035803702;
    outcome.timings.generation_wall_seconds = 5.115; // 1,023 intervals of 5 ms
    outcome.timings.max_output_gap_seconds  = 0.7425;
    outcome.reused_prompt_tokens            = 101;
    outcome.computed_prefill_tokens         = 300;
    outcome.prefilled_tokens                = 300;
    outcome.prefix_reuse_path               = infernix::PrefixReusePath::HybridSnapshot;
    outcome.engine_timing                   = {
        .queue_wait_seconds                   = 0.001,
        .engine_boundary_exposed_seconds      = 0.001,
        .program_submit_exposed_seconds       = 0.002,
        .program_post_exposed_seconds         = 0.003,
        .engine_commit_output_exposed_seconds = 0.004,
        .engine_maintenance_exposed_seconds   = 0.005,
        .device_wait_exposed_seconds          = 0.3,
        .decode_host_exposed_seconds          = 0.01,
        .decode_device_wait_exposed_seconds   = 0.2,
        .prefill_units                        = 4,
        .decode_rounds                        = 2,
        .control_units                        = 1,
    };
    outcome.speculative.backend                   = infernix::SpeculativeBackend::Mtp;
    outcome.speculative.draft_window              = 3;
    outcome.speculative.rounds                    = 300;
    outcome.speculative.drafted_tokens            = 900;
    outcome.speculative.accepted_tokens           = 720;
    outcome.speculative.fallback_steps            = 2;
    outcome.speculative.accepted_per_position     = {290, 240, 190};
    outcome.speculative.round_steps               = {{.drafted = 3, .accepted = 3},
                                                     {.drafted = 3, .accepted = 0},
                                                     {.drafted = 5, .accepted = 3, .ngram = true}};
    outcome.output_4grams                         = 37;
    outcome.output_4grams_in_prompt               = 9;
    outcome.engine_request_id                     = 991;
    outcome.speculative.ngram_archive_rounds      = 7;
    outcome.speculative.tree_side_accepted_tokens = 11;
    outcome.speculative.ngram_tree_rounds               = 5;
    outcome.speculative.ngram_tree_side_rounds          = 2;
    outcome.speculative.ngram_tree_side_accepted_tokens = 7;
    outcome.speculative.ngram_archive_drafted_tokens  = 441;
    outcome.speculative.ngram_archive_accepted_tokens = 400;
    outcome.ngram_archive                             = {.enabled       = true,
                                                         .bound         = true,
                                                         .published     = true,
                                                         .generation    = 3,
                                                         .sources       = 12,
                                                         .session_bytes = 1024,
                                                         .total_bytes   = 4096,
                                                         .sampling_seed = 0};
    outcome.scheduling                                = {
        .preemptions       = 3,
        .snapshot_restores = 1,
        .replay_restores   = 2,
        .replayed_tokens   = 640,
        .paused_ns         = 123456789012345ULL,
    };
    outcome.thinking = infernix::ThinkingBudgetStats{.configured_budget     = 256,
                                                   .model_thinking_tokens = 256,
                                                   .injected_tokens       = 19,
                                                   .applied               = true};

    const Json done = Json::parse(format_request_done_json("serve-test", 3000, context, outcome));
    failures += check(done.at("request").at("request_id") == 7 &&
                          done.at("request").at("http_request_id") == "req_wire_923" &&
                          done.at("request").at("response_id") == "chatcmpl_wire_471",
                      "terminal log cannot be joined to the same public request and response");
    failures += check(done.at("prefix_miss").is_null(), "a request without a miss record logged one");
    // --dynamic-ablation: null without a gate decision; the decision's fields with one.
    failures += check(done.at("ablation_gate").is_null(), "a request without a gate decision logged one");
    GenerationOutcome gated = outcome;
    gated.ablation_gate     = infernix::AblationGateDecision{.score = 4.5, .threshold = 4.0772, .cut = true,
                                                             .cut_prefill_tokens = 37, .stock_prefill_tokens = 12, .turn = 2};
    const Json gate = Json::parse(format_request_done_json("serve-test", 3000, context, gated)).at("ablation_gate");
    failures += check(gate.at("score") == 4.5 && gate.at("threshold") == 4.0772 && gate.at("cut") == true &&
                          gate.at("cut_prefill_tokens") == 37 && gate.at("stock_prefill_tokens") == 12 &&
                          gate.at("turn") == 2 && gate.size() == 6,
                      "the gate decision lost its fields");
    gated.ablation_gate->turn = std::nullopt; // stock, or a cut whose firing turn is not known
    failures += check(Json::parse(format_request_done_json("serve-test", 3000, context, gated))
                          .at("ablation_gate")
                          .at("turn")
                          .is_null(),
                      "a gate decision without a turn logged one");
    GenerationOutcome missed = outcome;
    missed.prefix_miss       = PrefixMiss{.kind                      = PrefixMiss::Kind::Diverged,
                                          .earlier_engine_request_id = 990,
                                          .earlier_context_tokens    = 9000,
                                          .common_prefix_tokens      = 6000,
                                          .reused_tokens             = 5952,
                                          .computed_prefill_tokens   = 6100,
                                          .lost_reuse_tokens         = 48,
                                          .earlier = PrefixMissWindow{.first = 5936, .token_ids = {1, 2}, .text = "ab"},
                                          .current = PrefixMissWindow{.first = 5936, .token_ids = {1, 3}, .text = "ac"}};
    const Json miss = Json::parse(format_request_done_json("serve-test", 3000, context, missed)).at("prefix_miss");
    failures += check(miss.at("kind") == "diverged" && miss.at("earlier_engine_request_id") == 990 &&
                          miss.at("common_prefix_tokens") == 6000 && miss.at("lost_reuse_tokens") == 48 &&
                          miss.at("earlier").at("first") == 5936 && miss.at("current").at("text") == "ac" &&
                          miss.at("current").at("token_ids") == Json::array({1, 3}),
                      "prefix-miss record lost its fields");
    failures +=
        check(done.at("generation").at("engine_request_id") == 991 &&
                  done.at("generation").at("scheduling") == Json{{"preemptions", 3},
                                                                 {"snapshot_restores", 1},
                                                                 {"replay_restores", 2},
                                                                 {"replayed_tokens", 640},
                                                                 {"paused_ns", 123456789012345ULL}},
              "per-request scheduling observations or Engine request ID missing");
    failures +=
        check(done.at("result").at("finish_reason") == "output_limit", "finish reason missing");
    failures += check(done.at("result").at("prompt_tokens") == 401, "prompt tokens missing");
    failures += check(done.at("result").at("computed_prefill_tokens") == 300,
                      "initial computed prompt tokens must exclude separately reported replay");
    auto cancelled                            = outcome;
    cancelled.finish_reason                   = infernix::FinishReason::Cancelled;
    cancelled.completion_tokens               = 0;
    cancelled.computed_prefill_tokens         = 128;
    cancelled.prefilled_tokens                = 128;
    cancelled.timings.prefill_seconds         = 0.25;
    const Json cancelled_done =
        Json::parse(format_request_done_json("server-test", 123456789, context, cancelled));
    failures += check(cancelled_done.at("result").at("computed_prefill_tokens") == 128,
                      "cancelled prefill reported the uncomputed remainder as executed work");
    failures += check(cancelled_done.at("first_output_timing").is_null() &&
                          cancelled_done.at("result").at("generated_token_ids").empty(),
                      "cancelled before output fabricated an output boundary or generated tokens");
    failures += check(render_request_done(context, cancelled).message.find("prefill 512.0 tok/s") !=
                          std::string::npos,
                      "cancelled prefill rate must use completed work, not the remaining prompt");
    {
        // IC-27: a reply that ran a quarter of its steps or more without drafts says so; a few of them, or a server without a drafter, do not.
        GenerationOutcome plain;
        plain.completion_tokens                = 60;
        plain.speculative.backend              = infernix::SpeculativeBackend::DFlash2;
        plain.speculative.rounds               = 10;
        plain.speculative.fallback_steps       = 30;
        const auto line                        = [&] { return render_request_done(context, plain).message; };
        failures += check(line().find("30 of 40 steps without drafts") != std::string::npos, ("a request that hardly drafted does not say so: " + line()).c_str());
        plain.speculative.fallback_steps = 2;
        failures += check(line().find("without drafts") == std::string::npos, "two plain steps are no news");
        plain.speculative.fallback_steps = 30;
        plain.speculative.backend        = infernix::SpeculativeBackend::None;
        failures += check(line().find("without drafts") == std::string::npos, "a server without a drafter names its drafts");
    }
    {
        // A response that continued after a server-side tool (issue #98): two generations of three tokens decoded
        // four in their 80 ms of decode, each first token coming from its generation's prefill.
        GenerationOutcome generation;
        generation.completion_tokens      = 3;
        generation.timings.decode_seconds = 0.040;
        const ServerToolRound search{.outcome = generation};
        const GenerationOutcome merged = combine_round_outcomes(std::span(&search, 1), generation);
        const std::string line         = render_request_done(context, merged).message;
        failures += check(line.find("decode 50.0 tok/s") != std::string::npos,
                          ("a response's decode rate must exclude every generation's first token: " + line).c_str());
    }
    {
        // DR-885: the preparation before the first output is the generations' through the one that emitted it.
        GenerationOutcome first;
        first.timings.prepare_seconds = 0.010;
        first.first_output_timing     = infernix::GenerationFirstOutputTiming{};
        GenerationOutcome final_round;
        final_round.timings.prepare_seconds = 0.200;
        final_round.first_output_timing     = infernix::GenerationFirstOutputTiming{};
        const ServerToolRound round{.outcome = first};
        const GenerationOutcome merged = combine_round_outcomes(std::span(&round, 1), final_round);
        failures += check(merged.first_output_prepare_seconds && *merged.first_output_prepare_seconds == 0.010 &&
                              merged.timings.prepare_seconds == 0.010 + 0.200,
                          "a later generation's preparation was counted before the first output");
        GenerationOutcome silent = first;
        silent.first_output_timing.reset();
        const ServerToolRound silent_round{.outcome = silent};
        const GenerationOutcome late = combine_round_outcomes(std::span(&silent_round, 1), final_round);
        failures += check(late.first_output_prepare_seconds && *late.first_output_prepare_seconds == 0.010 + 0.200,
                          "a first output from the final generation must count every preparation");
        const Json record = Json::parse(format_request_done_json("serve-test", 3000, context, merged));
        failures += check(record.at("timings_seconds").at("prepare_first_output") == 0.010,
                          "the request log lacks prepare_first_output");
    }
    {
        // A server-side tool search in a conversation whose cached state was lost: the first generation computed the
        // prompt again and thought to its budget, and the continuation reused it. The record and the line tell of both.
        GenerationOutcome first;
        first.prefix_miss = PrefixMiss{.kind                    = PrefixMiss::Kind::Evicted,
                                       .common_prefix_tokens    = 30000,
                                       .computed_prefill_tokens = 30100,
                                       .lost_reuse_tokens       = 30000};
        first.prefix_miss_diagnostic_failed = true;
        first.thinking = infernix::ThinkingBudgetStats{.configured_budget     = 200,
                                                     .model_thinking_tokens = 200,
                                                     .injected_tokens       = 9,
                                                     .applied               = true,
                                                     .loop_detected         = true,
                                                     .loop_thinking_tokens  = 180,
                                                     .loop_coverage         = 0.75F};
        GenerationOutcome last;
        last.thinking = infernix::ThinkingBudgetStats{.configured_budget = 200, .model_thinking_tokens = 40};
        const ServerToolRound round{.outcome = first};
        const GenerationOutcome merged = combine_round_outcomes(std::span(&round, 1), last);
        const Json record              = Json::parse(format_request_done_json("serve-test", 3000, context, merged));
        const Json& result             = record.at("result");
        failures += check(record.at("prefix_miss").is_object() && record.at("prefix_miss").at("kind") == "evicted" &&
                              record.at("prefix_miss").at("lost_reuse_tokens") == 30000 &&
                              record.value("prefix_miss_diagnostic_failed", false),
                          "a response of several generations lost its first generation's prefix miss");
        failures += check(result.at("model_thinking_tokens") == 240 && result.at("thinking_budget") == 400 &&
                              result.at("thinking_control_tokens") == 9 && result.at("thinking_control_applied") == true &&
                              result.at("reasoning_loop_detected") == true &&
                              result.at("reasoning_loop_thinking_tokens") == 180,
                          "a response of several generations lost its first generation's thinking");
        const std::string line = render_request_done(context, merged).message;
        failures += check(line.find(" | miss evicted, shared 30,000, 30,100 tok computed, 30,000 lost reuse") != std::string::npos &&
                              line.find(" | thinking 240/400, control 9") != std::string::npos,
                          ("the completion line lost the first generation's miss or thinking: " + line).c_str());
        // Two generations that both lost reuse: the larger loss is the one to explain.
        last.prefix_miss = PrefixMiss{.lost_reuse_tokens = 40000};
        failures += check(combine_round_outcomes(std::span(&round, 1), last).prefix_miss->lost_reuse_tokens == 40000,
                          "a smaller prefix miss hid the one that explains the response's prefill");
    }
    failures += check(done.at("result").at("prefix_reuse_path") == "hybrid_snapshot",
                      "prefix reuse path missing");
    // RX-703: whether the published content held anything but whitespace, beside ids that may hold a hidden stop string.
    {
        auto visible = outcome;
        visible.text = "hi";
        auto blank = outcome;
        blank.text = " \n\t";
        const Json shown = Json::parse(format_request_done_json("serve-test", 3001, context, visible));
        const Json empty = Json::parse(format_request_done_json("serve-test", 3002, context, blank));
        failures += check(shown.at("result").at("published_content") == true &&
                              empty.at("result").at("published_content") == false,
                          "RX-703: the request log lacks or misreports published_content");
    }
    // Cached blocks past the reused prefix with no state to resume from (issue #59: a restored
    // file whose snapshots did not cover the prompt) show in the record and the log line.
    auto stateless                 = outcome;
    stateless.reused_prompt_tokens = 0;
    stateless.prefix_reuse_path    = infernix::PrefixReusePath::Root;
    stateless.cached_block_tokens  = 384;
    const Json stateless_done =
        Json::parse(format_request_done_json("serve-test", 3000, context, stateless));
    failures += check(stateless_done.at("result").at("prefix_cache_block_tokens") == 384 &&
                          stateless_done.at("result").at("prefix_cache_hit_tokens") == 0,
                      "cached blocks without a resumable state missing from the record");
    failures += check(render_request_done(context, stateless).message.find(
                          "cache 0 (0.0%; 384 in cached blocks, no state to resume)") != std::string::npos,
                      "the log line does not show cached blocks left without a resumable state");
    failures += check(render_request_done(context, outcome).message.find("in cached blocks") == std::string::npos,
                      "a resumed request was reported as missing a resumable state");
    // A large re-prefill's cause shows in the line: the client changed the history, or the cache lost it.
    GenerationOutcome diverged = stateless;
    // RX-29: the two counts by name. A divergence whose shared prefix was reused lost no reuse, yet computed the rest.
    diverged.prefix_miss       = PrefixMiss{.kind                    = PrefixMiss::Kind::Diverged,
                                            .common_prefix_tokens    = 12345,
                                            .computed_prefill_tokens = 9000,
                                            .lost_reuse_tokens       = 0};
    failures += check(render_request_done(context, diverged).message.find(
                          "no state to resume) | miss diverged at 12,345, 9,000 tok computed, 0 lost reuse | TTFT") !=
                          std::string::npos,
                      "the log line does not name a diverged history and its two counts");
    GenerationOutcome evicted = stateless;
    evicted.prefix_miss       = PrefixMiss{.kind                    = PrefixMiss::Kind::Evicted,
                                           .common_prefix_tokens    = 71000,
                                           .computed_prefill_tokens = 71000,
                                           .lost_reuse_tokens       = 60000};
    failures += check(render_request_done(context, evicted).message.find(
                          " | miss evicted, shared 71,000, 71,000 tok computed, 60,000 lost reuse | ") !=
                          std::string::npos,
                      "the log line does not name an evicted history and its two counts");
    failures += check(render_request_done(context, outcome).message.find(" | miss ") == std::string::npos,
                      "a request without a miss record names one");
    failures += check(done.at("result").at("thinking_budget") == 256 &&
                          done.at("result").at("model_thinking_tokens") == 256 &&
                          done.at("result").at("thinking_control_tokens") == 19 &&
                          done.at("result").at("thinking_control_applied") == true,
                      "thinking-control result accounting missing");
    failures +=
        check(done.at("result").at("tool_call_parse").at("marker_seen") == false &&
                  done.at("result").at("tool_call_parse").at("tolerant_recovered") == false &&
                  done.at("result").at("tool_call_parse").at("structured_call_count") == 0 &&
                  done.at("result").at("tool_call_parse").at("empty_arguments_omitted") == 0 &&
                  done.at("result").at("tool_call_parse").at("schema_mismatch_arguments") == 0 &&
                  done.at("result").at("tool_call_parse").at("arguments_unwrapped") == 0 &&
                  done.at("result").at("tool_call_parse").at("fallback_reason") == "none",
              "default tool-call parse diagnostics missing");
    failures += check(done.at("timings_seconds").at("decode").get<double>() ==
                          outcome.timings.decode_seconds,
                      "decode time lost precision");
    failures += check(done.at("timings_seconds").at("ttft").get<double>() ==
                          outcome.timings.first_token_seconds,
                      "TTFT missing or lost precision");
    failures += check(done.at("timings_seconds").at("output_pause_max").get<double>() == 0.7425 &&
                          std::abs(done.at("timings_seconds").at("per_output_token").get<double>() - 0.005) < 1e-12,
                      "longest output pause and time per output token recorded");
    {
        GenerationOutcome one_commit = outcome;
        one_commit.timings.max_output_gap_seconds.reset();
        one_commit.timings.generation_wall_seconds = 0.0;
        const Json single = Json::parse(format_request_done_json("server", 1, context, one_commit));
        failures += check(single.at("timings_seconds").at("output_pause_max").is_null() &&
                              single.at("timings_seconds").at("per_output_token").is_null(),
                          "one commit records neither a pause nor a time per output token");
    }
    failures += check(done.at("speculative").at("backend") == "mtp", "speculative backend missing");
    failures += check(done.at("speculative").at("tree_side_accepted_tokens") == 11 &&
                          done.at("speculative").at("tree_rounds") == 0,
                      "speculative tree counters missing");
    failures += check(done.at("speculative").at("ngram_tree_rounds") == 5 &&
                          done.at("speculative").at("ngram_tree_side_rounds") == 2 &&
                          done.at("speculative").at("ngram_tree_side_accepted_tokens") == 7,
                      "n-gram tree counters missing");
    failures += check(done.at("speculative").at("ngram_archive_accepted_tokens") == 400 &&
                          done.at("speculative").at("ngram_archive").at("generation") == 3 &&
                          done.at("speculative").at("ngram_archive").at("bound") == true &&
                          done.at("speculative").at("ngram_archive").at("sampling_seed") == 0 &&
                          done.at("speculative").at("ngram_archive").at("session_bytes") == 1024,
                      "archive provenance or memory metrics missing");
    failures +=
        check(done.at("speculative").at("draft_window") == 3, "speculative draft window missing");
    failures += check(done.at("speculative").at("fallback_steps") == 2,
                      "speculative fallback count missing");
    failures +=
        check(done.at("speculative").at("accepted_per_position") == Json::array({290, 240, 190}),
              "speculative position counts missing");
    failures += check(done.at("speculative").at("round_steps") ==
                              Json::array({Json::array({3, 3, 0}), Json::array({3, 0, 0}), Json::array({5, 3, 1})}) &&
                          done.at("speculative").at("accepted_length_histogram") == Json::array({1, 0, 0, 2}) &&
                          done.at("speculative").at("output_4grams") == 37 &&
                          done.at("speculative").at("output_4grams_in_prompt") == 9,
                      "speculation round detail or prompt overlap missing");
    failures += check(
        done.at("engine_timing").at("queue_wait_seconds") == 0.001 &&
            std::abs(done.at("engine_timing").at("host_exposed_seconds").at("total").get<double>() -
                     0.015) < 1.0e-15 &&
            done.at("engine_timing").at("decode").at("rounds") == 2 &&
            done.at("engine_timing").at("units").at("prefill") == 4,
        "request Engine timing exposure is incomplete");

    auto observed                        = outcome;
    observed.generated_token_ids         = {17, 151645};
    observed.completion_tokens           = 2;
    observed.first_output_timing         = infernix::GenerationFirstOutputTiming{
        .elapsed_seconds         = 0.312345678901234,
        .initial_binding_seconds = 0.023456789012345,
        .engine                  = {.queue_wait_seconds             = 0.001,
                                    .program_submit_exposed_seconds = 0.0015,
                                    .device_wait_exposed_seconds    = 0.12,
                                    .prefill_units                  = 3},
        .prefill                 = {.submit_seconds = 0.002,
                                    .wait_seconds   = 0.003,
                                    .post_seconds   = 0.004,
                                    .gpu_seconds    = 0.005},
        .replay                  = {.submit_seconds = 0.006,
                                    .wait_seconds   = 0.007,
                                    .post_seconds   = 0.008,
                                    .gpu_seconds    = 0.009},
        .scheduling              = {.preemptions     = 1,
                                    .replay_restores = 1,
                                    .replayed_tokens = 64,
                                    .paused_ns       = 123456789},
        .computed_prefill_tokens = 192,
    };
    const auto& first = *observed.first_output_timing;
    const Json observed_done =
        Json::parse(format_request_done_json("serve-test", 3001, context, observed));
    const auto& first_json = observed_done.at("first_output_timing");
    failures += check(observed_done.at("schema_version") == kRequestLogSchemaVersion &&
                          observed_done.at("result").at("generated_token_ids") ==
                              Json::array({17, 151645}) &&
                          observed_done.at("result").at("completion_tokens") == 2,
                      "request diagnostics lost exact generated token IDs or schema version");
    observed.admission = {.preferred_reused_tokens = 19057,
                          .source_wait_seconds     = 0.25,
                          .fallback_reason = infernix::AdmissionFallbackReason::SourceInvalid};
    const auto admission_done =
        Json::parse(format_request_done_json("serve-test", 3002, context, observed));
    failures +=
        check(admission_done.at("generation").at("admission") ==
                  Json{{"preferred_reused_tokens", 19057},
                       {"source_wait_seconds", 0.25},
                       {"fallback_reason", "source_invalid"}},
              "admission observation lost selected source, queue subset or fallback reason");

    const infernix::GenerationSchedulingObservation scheduling{
        .transition              = infernix::GenerationSchedulingTransition::ReplayComplete,
        .route                   = infernix::GenerationRecoveryRoute::Replay,
        .engine_request_id       = 19,
        .steady_ns               = 9007199254740993ULL,
        .elapsed_ns              = 123456789,
        .preemption_index        = 2,
        .global_prefill_tokens   = 4000,
        .global_decode_tokens    = 190,
        .global_replayed_tokens  = 2048,
        .request_prefill_tokens  = 192,
        .request_decode_tokens   = 17,
        .request_replayed_tokens = 512,
    };
    const Json scheduling_json = Json::parse(
        format_request_scheduling_json("serve-test", 3002, 8, "http-eight", scheduling));
    failures += check(
        scheduling_json.at("event") == "request_scheduling" &&
            scheduling_json.at("request").at("request_id") == 8 &&
            scheduling_json.at("request").at("http_request_id") == "http-eight" &&
            scheduling_json.at("engine_request_id") == 19 &&
            scheduling_json.at("transition") == "replay_complete" &&
            scheduling_json.at("route") == "replay" &&
            scheduling_json.at("steady_ns").get<std::uint64_t>() == scheduling.steady_ns &&
            scheduling_json.at("elapsed_ns") == scheduling.elapsed_ns &&
            scheduling_json.at("preemption_index") == 2 &&
            scheduling_json.at("progress").at("global_decode_tokens") == 190 &&
            scheduling_json.at("progress").at("request_decode_tokens") == 17 &&
            scheduling_json.at("progress").at("global_prefill_tokens") == 4000 &&
            scheduling_json.at("progress").at("request_prefill_tokens") == 192 &&
            scheduling_json.at("progress").at("global_replayed_tokens") == 2048 &&
            scheduling_json.at("progress").at("request_replayed_tokens") == 512,
        "scheduling observation lost request identity, precise clock or paired work counters");
    auto pausing       = scheduling;
    pausing.transition = infernix::GenerationSchedulingTransition::PauseStarted;
    pausing.route      = infernix::GenerationRecoveryRoute::None;
    const Json pausing_json =
        Json::parse(format_request_scheduling_json("serve-test", 3003, 8, "http-eight", pausing));
    failures += check(pausing_json.at("transition") == "pause_started" &&
                          pausing_json.at("route").is_null(),
                      "pause preparation claimed a completed recovery route");
    failures += check(
        first_json.at("elapsed_seconds") == first.elapsed_seconds &&
            first_json.at("initial_binding_seconds") == first.initial_binding_seconds &&
            first_json.at("computed_prefill_tokens") == 192 &&
            first_json.at("engine").at("units").at("prefill") == 3 &&
            first_json.at("engine").at("host_exposed_seconds").at("program_submit") == 0.0015 &&
            first_json.at("engine").at("device_wait_exposed_seconds") == 0.12 &&
            first_json.at("scheduling").at("replayed_tokens") == 64 &&
            first_json.at("scheduling").at("paused_ns") == 123456789 &&
            observed_done.at("engine_timing") == done.at("engine_timing") &&
            observed_done.at("generation").at("scheduling") ==
                done.at("generation").at("scheduling"),
        "first-output snapshot lost its boundary or replaced terminal request statistics");
    failures += check(first_json.at("prefill") == Json{{"submit_seconds", 0.002},
                                                       {"wait_seconds", 0.003},
                                                       {"post_seconds", 0.004},
                                                       {"gpu_seconds", 0.005}} &&
                          first_json.at("replay") == Json{{"submit_seconds", 0.006},
                                                          {"wait_seconds", 0.007},
                                                          {"post_seconds", 0.008},
                                                          {"gpu_seconds", 0.009}},
                      "request work timing merged replay, prefill or overlapping GPU intervals");

    const OperationalRecord pretty_done = render_request_done(context, outcome);
    failures += check(
        pretty_done.message ==
            "req#7 done | openai-chat | output limit | prompt 401 | output 1,024 | cache 101 "
            "(25.2%, hybrid_snapshot) | TTFT 358 ms | total 5.7s | prefill 1.28k tok/s | "
            "decode 191.4 tok/s | mtp accepted 720/900 (80.0%) | ngram trees 5 rounds, 7 other-source drafts | "
            "archive bound 400/441 accepted, "
            "gen 3, 12 sources | thinking 256/256, control 19",
        "pretty request-done record mismatch");

    GenerationOutcome normalized_tool_outcome = outcome;
    normalized_tool_outcome.tool_calls.push_back(
        infernix::GeneratedToolCall{.name = "Edit", .arguments_json = R"({"file_path":"x"})"});
    normalized_tool_outcome.tool_call_parse = {
        .marker_seen               = true,
        .structured_call_count     = 1,
        .empty_arguments_omitted   = 1,
        .schema_mismatch_arguments = 2,
        .arguments_unwrapped        = 1,
        .required_arguments_missing = 1,
        .notation_calls             = 1,
        .fallback_reason            = infernix::ToolCallParseFallbackReason::None,
        .repeated_call_text         = true,
        .repeated_answer_text       = true,
        .tolerant_recovered         = true,
    };
    const Json normalized_tool_done =
        Json::parse(format_request_done_json("serve-test", 3002, context, normalized_tool_outcome));
    failures += check(
        normalized_tool_done.at("result").at("tool_call_count") == 1 &&
            normalized_tool_done.at("result").at("tool_call_parse").at("structured_call_count") ==
                1 &&
            normalized_tool_done.at("result").at("tool_call_parse").at("empty_arguments_omitted") ==
                1 &&
            normalized_tool_done.at("result")
                    .at("tool_call_parse")
                    .at("schema_mismatch_arguments") == 2 &&
            normalized_tool_done.at("result").at("tool_call_parse").at("arguments_unwrapped") == 1 &&
            normalized_tool_done.at("result").at("tool_call_parse").at("required_arguments_missing") == 1 &&
            normalized_tool_done.at("result").at("tool_call_parse").at("notation_calls") == 1 &&
            normalized_tool_done.at("result").at("tool_call_parse").at("repeated_call_text") == true &&
            normalized_tool_done.at("result").at("tool_call_parse").at("repeated_answer_text") == true &&
            normalized_tool_done.at("result").at("tool_call_parse").at("fallback_reason") ==
                "none" &&
            normalized_tool_done.at("result").at("tool_call_parse").at("tolerant_recovered") ==
                true &&
            !render_tool_call_fallback(context, normalized_tool_outcome),
        "successful tool-call normalization diagnostics are incomplete or noisy");

    GenerationOutcome reasoning_tool_outcome = normalized_tool_outcome;
    reasoning_tool_outcome.tool_call_parse = {
        .marker_seen              = true,
        .structured_call_count    = 2,
        .recovered_from_reasoning = true,
    };
    const Json reasoning_tool_done =
        Json::parse(format_request_done_json("serve-test", 3004, context, reasoning_tool_outcome));
    const std::optional<OperationalRecord> reasoning_tool_note =
        render_tool_call_fallback(context, reasoning_tool_outcome);
    failures += check(
        reasoning_tool_done.at("result").at("tool_call_parse").at("recovered_from_reasoning") ==
                true &&
            normalized_tool_done.at("result").at("tool_call_parse").at(
                "recovered_from_reasoning") == false &&
            reasoning_tool_note && reasoning_tool_note->severity == OperationalSeverity::Info &&
            reasoning_tool_note->message ==
                "req#7 tool calls recovered from unclosed thinking | calls=2",
        "a reasoning-stream tool-call recovery is not logged");

    GenerationOutcome fallback_outcome = outcome;
    fallback_outcome.tool_call_parse   = {
          .marker_seen               = true,
          .structured_call_count     = 0,
          .empty_arguments_omitted   = 0,
          .schema_mismatch_arguments = 0,
          .fallback_reason           = infernix::ToolCallParseFallbackReason::DuplicateParameter,
    };
    const Json fallback_done =
        Json::parse(format_request_done_json("serve-test", 3003, context, fallback_outcome));
    failures += check(fallback_done.at("result").at("tool_call_parse").at("marker_seen") &&
                          fallback_done.at("result").at("tool_call_parse").at("fallback_reason") ==
                              "duplicate_parameter",
                      "tool-call text fallback diagnostics missing from JSONL");
    const std::optional<OperationalRecord> fallback_warning =
        render_tool_call_fallback(context, fallback_outcome);
    failures += check(
        fallback_warning && fallback_warning->severity == OperationalSeverity::Warning &&
            fallback_warning->message == "req#7 tool markup returned as text | duplicate parameter",
        "tool-call text fallback warning is absent or exposes raw content");
    // With returned markup, the warning shows at most 240 bytes of it from the first marker on,
    // on one line, and none of the answer text before it.
    fallback_outcome.text = "sentinel-answer-text\n<tool_call>\n<function=edit>\t" +
                            std::string(400, 'x') + "</function>\n</tool_call>";
    const std::optional<OperationalRecord> snippet_warning =
        render_tool_call_fallback(context, fallback_outcome);
    const std::string expected_snippet =
        "<tool_call> <function=edit> " + std::string(240 - 28, 'x') + "...";
    failures += check(snippet_warning &&
                          snippet_warning->message ==
                              "req#7 tool markup returned as text | duplicate parameter | " +
                                  expected_snippet &&
                          snippet_warning->message.find("sentinel-answer-text") ==
                              std::string::npos,
                      "tool-call fallback snippet is unbounded, multi-line or leaks prior text");

    const Json error =
        Json::parse(format_request_error_json("serve-test", 4000, context, "generation failed"));
    failures += check(error.at("event") == "request_error", "request error event mismatch");
    failures += check(error.at("error").at("message") == "generation failed",
                      "request error message missing");
    failures += check(!error.contains("completed"), "an error before any generation finished names completed ones");
    const Json later = Json::parse(format_request_error_json(
        "serve-test", 4000, context, "tool failed",
        {.generations = 2, .prompt_tokens = 300, .reused_prompt_tokens = 100, .completion_tokens = 40, .seconds = 1.5}));
    failures += check(later.at("completed") == Json{{"generations", 2}, {"prompt_tokens", 300}, {"reused_prompt_tokens", 100},
                                                    {"completion_tokens", 40}, {"seconds", 1.5}},
                      "an error after two generations does not name them");

    const OperationalRecord internal_failure = render_request_failure(
        context,
        make_internal_request_failure(RequestFailurePhase::Generation, "sentinel-internal-detail"));
    // The record names what broke: the exception's text, as the client's error event carries it.
    failures +=
        check(internal_failure.severity == OperationalSeverity::Error &&
                  internal_failure.message.find("sentinel-internal-detail") != std::string::npos,
              "operational internal failure severity or reason mismatch");
    const OperationalRecord disconnected = render_request_failure(
        context, make_client_disconnected_failure(RequestFailurePhase::Transport));
    failures += check(disconnected.severity == OperationalSeverity::Info &&
                          disconnected.message.find("req#7 cancelled during transport") !=
                              std::string::npos,
                      "client disconnect is not an informational cancellation");

    ThroughputReport throughput;
    throughput.interval_seconds                         = 2.0;
    throughput.computed_prefill_tokens                  = 100;
    throughput.committed_decode_tokens                  = 40;
    throughput.decode_rounds                            = 10;
    throughput.decode_row_rounds                        = 18;
    throughput.previous.root_selections                 = 2;
    throughput.previous.prefix_selections               = 3;
    throughput.previous.preemptions                     = 8;
    throughput.previous.snapshot_restores               = 4;
    throughput.previous.replay_restores                 = 2;
    throughput.previous.replayed_tokens                 = 128;
    throughput.previous.state_forks                     = 100;
    throughput.current.running_requests                 = 2;
    throughput.current.prefilling_requests              = 1;
    throughput.current.decode_ready_requests            = 1;
    throughput.current.waiting_requests                 = 3;
    throughput.current.paused_requests                  = 2;
    throughput.current.replaying_requests               = 1;
    throughput.current.preemptions                      = 11;
    throughput.current.snapshot_restores                = 5;
    throughput.current.replay_restores                  = 4;
    throughput.current.replayed_tokens                  = 896;
    throughput.current.materializing_requests           = 1;
    throughput.current.terminal_pending_requests        = 1;
    throughput.current.root_selections                  = 3;
    throughput.current.prefix_selections                = 5;
    throughput.current.state_forks                      = 132;
    throughput.current.device_state_occupied_slots      = 3;
    throughput.current.last_selected_frontier_tokens    = 64;
    throughput.current.partial_tail_cow_pages           = 4;
    throughput.current.host_work                        = {
                               .engine_boundary_ns            = 1000000,
                               .program_submit_ns             = 2000000,
                               .program_post_ns               = 3000000,
                               .engine_commit_output_ns       = 4000000,
                               .engine_maintenance_ns         = 5000000,
                               .device_wait_ns                = 300000000,
                               .decode_host_ns                = 10000000,
                               .decode_device_wait_ns         = 200000000,
                               .prefill_host_ns               = 3000000,
                               .prefill_device_wait_ns        = 50000000,
                               .control_host_ns               = 2000000,
                               .control_device_wait_ns        = 50000000,
                               .prefill_units                 = 4,
                               .control_units                 = 1,
                               .stats_publication_ns          = 250000,
                               .stats_publication_invocations = 5,
                               .stats_publication_wait_ns = 100000,
                               .stats_publication_copy_ns = 40000,
                               .long_boundary = {.count = 3, .total_ns = 400'000'000, .max_ns = 250'000'000},
                               .long_program  = {.count = 1, .total_ns = 30'000'000, .max_ns = 30'000'000},
    };
    throughput.previous.host_work.prefill_shared_units = 1;
    throughput.current.host_work.prefill_shared_units = 2;
    throughput.previous.host_work.long_boundary = {.count = 1, .total_ns = 150'000'000, .max_ns = 150'000'000};
    throughput.previous.host_work.long_program  = {.count = 1, .total_ns = 30'000'000, .max_ns = 30'000'000};
    const std::string pretty_throughput = render_throughput(throughput).message;
    failures +=
        check(pretty_throughput ==
                  "throughput | 2.0s | prefill 50.0 tok/s (100 tok) | decode 20.0 tok/s (40 tok) | "
                  "running 2 (prefill 1, decode-ready 1) | waiting 3 | paused 2 | replaying 1 | "
                  "materializing 1 | terminal-pending 1 | pauses 3, resumes 1 from snapshot, 2 by replay "
                  "(768 tok replayed, 88.5% of prefill) | batch 1.80 | host 0.8% (15.0 ms)",
              ("pretty throughput record mismatch: " + pretty_throughput).c_str());
    ThroughputReport single_decode;
    single_decode.interval_seconds                     = 5.000168;
    single_decode.committed_decode_tokens              = 1025;
    single_decode.decode_rounds                        = 1025;
    single_decode.decode_row_rounds                    = 1025;
    single_decode.current.running_requests             = 1;
    single_decode.current.decode_ready_requests        = 1;
    single_decode.current.host_work.engine_boundary_ns = 69'241'000;
    const std::string single_decode_pretty             = render_throughput(single_decode).message;
    failures += check(
        single_decode_pretty ==
                "throughput | 5.0s | decode 205.0 tok/s (1,025 tok) | running 1 (decode-ready 1) | "
                "batch 1.00 | host 1.4% (69.2 ms)" &&
            single_decode_pretty.find("prefill") == std::string::npos &&
            single_decode_pretty.find("waiting") == std::string::npos &&
            single_decode_pretty.find("pauses") == std::string::npos,
        "single-request pretty throughput is noisy or incomplete");
    // Recovery over the interval: pauses, resumes by kind, and Replay's share of all prefill work.
    ThroughputReport recovery;
    recovery.interval_seconds           = 2.0;
    recovery.computed_prefill_tokens    = 3000;
    recovery.previous.preemptions       = 4;
    recovery.current.preemptions        = 7;
    recovery.previous.snapshot_restores = 3;
    recovery.current.snapshot_restores  = 5;
    recovery.previous.replay_restores   = 1;
    recovery.current.replay_restores    = 2;
    recovery.previous.replayed_tokens   = 500;
    recovery.current.replayed_tokens    = 1500;
    const std::string recovery_pretty   = render_throughput(recovery).message;
    failures += check(recovery_pretty.find(" | pauses 3, resumes 2 from snapshot, 1 by replay (1,000 tok replayed, "
                                           "25.0% of prefill) | ") != std::string::npos,
                      ("pretty throughput lacks the interval's recovery: " + recovery_pretty).c_str());
    const Json throughput_json =
        Json::parse(format_throughput_json("serve-test", 5000, throughput));
    failures += check(throughput_json.at("event") == "throughput", "throughput event mismatch");
    failures += check(!throughput_json.at("final_interval").get<bool>(),
                      "periodic interval was marked as shutdown tail");
    ThroughputReport tail = throughput;
    tail.final_interval   = true;
    tail.interval_seconds = 0.125;
    const Json tail_json  = Json::parse(format_throughput_json("serve-test", 5125, tail));
    failures += check(
        tail_json.at("final_interval").get<bool>() && tail_json.at("interval_seconds") == 0.125 &&
            tail_json.at("context_cache").at("occupancy").at("device_state_slots") == 3,
        "shutdown interval or its occupancy gauges were lost");
    failures += check(throughput_json.at("tokens").at("computed_prefill") == 100 &&
                          throughput_json.at("tokens").at("committed_decode") == 40,
                      "throughput token deltas mismatch");
    failures += check(throughput_json.at("decode_batch").at("average_size") == 1.8,
                      "throughput batch average mismatch");
    failures += check(throughput_json.at("scheduler").at("materializing") == 1 &&
                          throughput_json.at("scheduler").at("paused") == 2 &&
                          throughput_json.at("scheduler").at("replaying") == 1 &&
                          throughput_json.at("scheduler").at("terminal_pending") == 1,
                      "context scheduler gauges missing");
    failures += check(throughput_json.at("scheduling") == Json{{"preemptions", 3},
                                                               {"snapshot_restores", 1},
                                                               {"replay_restores", 2},
                                                               {"replayed_tokens", 768}},
                      "scheduling counters were not reported as interval deltas");
    failures += check(
        std::abs(throughput_json.at("host_work").at("elapsed_seconds").at("total").get<double>() -
                 0.015) < 1.0e-15 &&
            std::abs(throughput_json.at("host_work").at("device_wait_seconds").get<double>() -
                     0.3) < 1.0e-15 &&
            std::abs(throughput_json.at("host_work")
                         .at("decode_host_microseconds_per_round")
                         .get<double>() -
                     1000.0) < 1.0e-12 &&
            std::abs(throughput_json.at("host_work")
                         .at("decode_device_wait_microseconds_per_round")
                         .get<double>() -
                     20000.0) < 1.0e-12 &&
            std::abs(throughput_json.at("host_work")
                         .at("detail_microseconds_per_invocation")
                         .at("stats_publication")
                         .get<double>() -
                     50.0) < 1.0e-12,
        "throughput Host work deltas or normalization are incorrect");
    failures += check(throughput_json.at("host_work").at("units").at("prefill_shared") == 1,
                      "only companion units in the interval");
    const auto& publication = throughput_json.at("host_work").at("detail_subset_seconds");
    failures += check(std::abs(publication.at("stats_publication_wait").get<double>() - 0.0001) < 1e-15 &&
                      std::abs(publication.at("stats_publication_copy").get<double>() - 0.00004) < 1e-15,
                      "publication reports lock wait and snapshot copying separately");
    const Json& long_phases = throughput_json.at("host_work").at("long_phases");
    failures += check(long_phases.at("from_seconds") == 0.02 &&
                          long_phases.at("engine_boundary") == Json{{"count", 2}, {"seconds", 0.25}, {"longest_seconds", 0.25}} &&
                          long_phases.at("program") == Json{{"count", 0}, {"seconds", 0.0}, {"longest_seconds", nullptr}},
                      "an interval reports its own long Host phases, and no longest without one");

    // The device's NVML readings: end-of-interval readings, the interval's energy and limited time,
    // joules per decode token only for a pure decode interval; null without NVML.
    failures += check(throughput_json.at("gpu").is_null() && pretty_throughput.find("gpu") == std::string::npos,
                      "an interval without NVML readings reported a device");
    {
        // RX-601, DR-387: an unread sensor is null, not zero; each violation policy stands on its own.
        ThroughputReport gpu = single_decode;
        gpu.gpu_previous     = {.valid = true, .has_power_violation = true, .power_violation_ns = 1'000'000'000};
        gpu.gpu_current      = {.valid = true, .has_sm_clock = true, .sm_clock_mhz = 2000,
                                .has_power_violation = true, .power_violation_ns = 1'500'000'000};
        const Json json      = Json::parse(format_throughput_json("serve-test", 5002, gpu)).at("gpu");
        failures += check(json.at("sm_clock_mhz") == 2000 && json.at("memory_clock_mhz").is_null() &&
                              json.at("temperature_c").is_null() && json.at("power_watts").is_null() &&
                              json.at("power_violation_fraction").is_number() &&
                              json.at("thermal_violation_fraction").is_null(),
                          "unread GPU readings were zeros, or one missing policy erased the other");
    }
    {
        ThroughputReport gpu = single_decode;
        gpu.gpu_previous     = {.valid                = true,
                                .has_energy           = true,
                                .energy_millijoules   = 1'000'000,
                                .has_power_violation  = true,
                                .has_thermal_violation = true,
                                .power_violation_ns   = 1'000'000'000,
                                .thermal_violation_ns = 0};
        gpu.gpu_current      = {.valid                = true,
                                .has_sm_clock         = true,
                                .has_memory_clock     = true,
                                .has_temperature      = true,
                                .has_power            = true,
                                .sm_clock_mhz         = 2805,
                                .memory_clock_mhz     = 14001,
                                .temperature_c        = 61,
                                .power_watts          = 412.6,
                                .has_energy           = true,
                                .energy_millijoules   = 3'050'084,
                                .clock_event_reasons  = 0x5, // idle, power cap
                                .has_power_violation  = true,
                                .has_thermal_violation = true,
                                .power_violation_ns   = 1'500'008'400,
                                .thermal_violation_ns = 0};
        const Json json = Json::parse(format_throughput_json("serve-test", 5002, gpu)).at("gpu");
        failures += check(json.at("sm_clock_mhz") == 2805 && json.at("memory_clock_mhz") == 14001 &&
                              json.at("temperature_c") == 61 &&
                              json.at("clock_event_reasons") == Json::array({"idle", "sw-power-cap"}) &&
                              std::abs(json.at("energy_joules").get<double>() - 2050.084) < 1e-9 &&
                              std::abs(json.at("average_power_watts").get<double>() - 2050.084 / 5.000168) < 1e-9 &&
                              std::abs(json.at("joules_per_decode_token").get<double>() - 2050.084 / 1025.0) < 1e-12 &&
                              std::abs(json.at("power_violation_fraction").get<double>() - 0.5000084 / 5.000168) < 1e-12 &&
                              json.at("thermal_violation_fraction") == 0.0,
                          "throughput GPU readings or interval deltas mismatch");
        ThroughputReport mixed      = gpu;
        mixed.computed_prefill_tokens = 10;
        failures += check(Json::parse(format_throughput_json("serve-test", 5003, mixed))
                              .at("gpu")
                              .at("joules_per_decode_token")
                              .is_null(),
                          "an interval with prefill reported joules per decode token");
        ThroughputReport reloaded             = gpu;
        reloaded.gpu_current.energy_millijoules = 10;
        failures += check(Json::parse(format_throughput_json("serve-test", 5004, reloaded))
                              .at("gpu")
                              .at("energy_joules")
                              .is_null(),
                          "an energy counter that went backwards gave an interval delta");
        const std::string pretty = render_throughput(gpu).message;
        failures += check(pretty.find(" | gpu 2805/14001 MHz 413 W 61 C avg 410 W 2.00 J/tok limited sw-power-cap "
                                      "power-capped 10.0%") != std::string::npos,
                          ("pretty throughput lacks the device readings: " + pretty).c_str());
    }

    const auto limit_note = render_output_limit_note(262144, 8192);
    failures += check(limit_note && limit_note->message ==
                                        "output limit | a request that sets no output limit stops "
                                        "after 8,192 tokens (--default-max-tokens), though its "
                                        "context allows 262,144",
                      "no output-limit note at 32 times the default limit");
    failures +=
        check(render_output_limit_note(32768, 8192) && !render_output_limit_note(32767, 8192),
              "the output-limit note does not start at exactly four times the default limit");

    ThroughputReport zero_rounds;
    const Json zero_rounds_json =
        Json::parse(format_throughput_json("serve-test", 5001, zero_rounds));
    failures += check(
        zero_rounds_json.at("decode_batch").at("average_size").is_null() &&
            zero_rounds_json.at("host_work").at("decode_host_microseconds_per_round").is_null() &&
            zero_rounds_json.at("host_work")
                .at("detail_microseconds_per_invocation")
                .at("stats_publication")
                .is_null(),
        "zero Host-work denominators must serialize as null");
    failures += check(
        throughput_json.at("context_cache").at("selections").at("root") == 1 &&
            throughput_json.at("context_cache").at("state_operations").at("forks") == 32 &&
            throughput_json.at("context_cache").at("occupancy").at("device_state_slots") == 3 &&
            throughput_json.at("context_cache").at("partial_tail_cow_pages") == 4 &&
            throughput_json.at("context_cache").at("selections").at("prefix") == 2,
        "context-cache throughput statistics missing or not interval-scoped");

    const std::filesystem::path log_path =
        std::filesystem::temp_directory_path() /
        ("infernix-request-log-test-" + std::to_string(test_process_id()) + ".jsonl");
    std::filesystem::remove(log_path);
    {
        JsonlRequestLog writer(log_path.string());
        writer.write_request_start(context);
    }
    {
        JsonlRequestLog writer(log_path.string());
        writer.write_request_rejected(rejected_context);
        writer.write_request_error(context, "generation failed");
    }
    std::ifstream input(log_path);
    std::string first_line;
    std::string second_line;
    std::string third_line;
    std::string extra_line;
    std::getline(input, first_line);
    std::getline(input, second_line);
    std::getline(input, third_line);
    std::getline(input, extra_line);
    failures += check(!first_line.empty() && !second_line.empty() && !third_line.empty() &&
                          extra_line.empty(),
                      "JSONL writer did not append exactly one flushed line per event");
    if (!first_line.empty() && !second_line.empty() && !third_line.empty()) {
        failures += check(Json::parse(first_line).at("event") == "request_start",
                          "first appended event mismatch");
        failures += check(Json::parse(second_line).at("event") == "request_rejected",
                          "second appended event mismatch");
        failures += check(Json::parse(third_line).at("event") == "request_error",
                          "third appended event mismatch");
    }
    input.close();
    std::filesystem::remove(log_path);

    // DR-464: a file whose last line was torn (a crash mid-write) gets its record boundary back, so the next
    // server's first record is a line of its own and the torn one stays the only unparseable line.
    {
        {
            std::ofstream torn(log_path, std::ios::binary);
            torn << "{\"event\":\"request_start\",\"a\":1\n{\"event\":\"torn";
        }
        {
            JsonlRequestLog writer(log_path.string());
            writer.write_request_start(context);
        }
        std::ifstream reopened(log_path);
        std::vector<std::string> lines;
        for (std::string line; std::getline(reopened, line);) { lines.push_back(line); }
        failures += check(lines.size() == 3 && lines[1] == "{\"event\":\"torn" &&
                              Json::parse(lines[2], nullptr, false).is_object(),
                          "a torn JSONL tail swallowed the next record");
        reopened.close();
        std::filesystem::remove(log_path);
    }

    // Size-based rotation keeps the newest files, each starting with the server's start record.
    const std::filesystem::path rotation_dir =
        std::filesystem::temp_directory_path() /
        ("infernix-request-log-rotation-" + std::to_string(test_process_id()));
    const std::filesystem::path rotation_log = rotation_dir / "requests.jsonl";
    const auto rotated                       = [&](int index) {
        return std::filesystem::path(rotation_log.string() + '.' + std::to_string(index));
    };
    const auto reset_rotation_dir = [&] {
        std::filesystem::remove_all(rotation_dir);
        std::filesystem::create_directories(rotation_dir);
    };
    const auto write_server_start = [&](JsonlRequestLog& writer) {
        writer.write_server_start(options, engine_options, sampling_defaults, "deployment-alias",
                                  load, memory);
    };
    const auto write_request = [&](JsonlRequestLog& writer, std::uint64_t id) {
        RequestLogContext numbered = context;
        numbered.id                = id;
        writer.write_request_start(numbered);
    };
    const auto file_bytes = [](const std::filesystem::path& path) -> std::optional<std::uintmax_t> {
        std::error_code error;
        const std::uintmax_t bytes = std::filesystem::file_size(path, error);
        return error ? std::nullopt : std::optional<std::uintmax_t>(bytes);
    };
    const auto request_ids = [](const std::vector<Json>& records) {
        std::vector<std::uint64_t> ids;
        for (std::size_t index = 1; index < records.size(); ++index) {
            ids.push_back(records[index].at("request").at("request_id").get<std::uint64_t>());
        }
        return ids;
    };

    reset_rotation_dir();
    std::uint64_t server_start_bytes = 0;
    std::uint64_t request_bytes      = 0;
    {
        JsonlRequestLog probe(rotation_log.string());
        write_server_start(probe);
        server_start_bytes = std::filesystem::file_size(rotation_log);
        write_request(probe, 1);
        request_bytes = std::filesystem::file_size(rotation_log) - server_start_bytes;
    }
    // Each file reaches the limit with its third request.
    const std::uint64_t limit = server_start_bytes + 2 * request_bytes + request_bytes / 2;
    reset_rotation_dir();
    {
        JsonlRequestLog writer(rotation_log.string(), {}, {},
                               RequestLogRotation{.max_bytes = limit, .keep = 2});
        write_server_start(writer);
        for (std::uint64_t id = 1; id <= 9; ++id) { write_request(writer, id); }
    }
    const std::vector<Json> oldest  = read_records(rotated(2));
    const std::vector<Json> newer   = read_records(rotated(1));
    const std::vector<Json> current = read_records(rotation_log);
    failures += check(!std::filesystem::exists(rotated(3)) && oldest.size() == 4 &&
                          newer.size() == 4 && current.size() == 1,
                      "rotation did not keep exactly the two newest full files");
    if (oldest.size() == 4 && newer.size() == 4 && current.size() == 1) {
        failures += check(oldest[0].at("event") == "server_start" && oldest[0] == newer[0] &&
                              oldest[0] == current[0],
                          "a rotated-in file does not start with the server_start record");
        failures += check(request_ids(oldest) == std::vector<std::uint64_t>{4, 5, 6} &&
                              request_ids(newer) == std::vector<std::uint64_t>{7, 8, 9},
                          "rotation lost, reordered or kept the wrong records");
        const std::uintmax_t newer_bytes = file_bytes(rotated(1)).value_or(0);
        failures += check(newer_bytes >= limit && newer_bytes - request_bytes < limit,
                          "a file did not rotate at the record that reached the limit");
    }

    // A file already at the limit is rotated before the new server writes to it.
    reset_rotation_dir();
    {
        std::ofstream previous(rotation_log);
        previous << std::string(1024, 'x') << '\n';
    }
    {
        JsonlRequestLog reopened(rotation_log.string(), {}, {},
                                 RequestLogRotation{.max_bytes = 1024, .keep = 1});
        failures += check(file_bytes(rotated(1)).value_or(0) > 1024 &&
                              file_bytes(rotation_log) == std::uintmax_t{0},
                          "a log already at its limit was not rotated at startup");
    }

    // A staged file an earlier rotation left behind (its retire and its move back both failed) is retired before the
    // next rotation stages PATH, so its records are kept, not replaced.
    reset_rotation_dir();
    {
        std::ofstream orphan(rotation_log.string() + ".rotating");
        orphan << "{\"orphaned\":true}\n";
    }
    {
        JsonlRequestLog writer(rotation_log.string(), {}, {},
                               RequestLogRotation{.max_bytes = server_start_bytes + request_bytes / 2, .keep = 2});
        write_server_start(writer);
        write_request(writer, 1); // past the limit: rotated
    }
    {
        const std::vector<Json> older = read_records(rotated(2));
        failures += check(!std::filesystem::exists(rotation_log.string() + ".rotating") && older.size() == 1 &&
                              older[0].value("orphaned", false) && read_records(rotated(1)).size() == 2,
                          "a rotation replaced a staged file an earlier rotation left, or did not retire it");
    }

    // keep 0 deletes the full file instead of retaining it.
    reset_rotation_dir();
    {
        JsonlRequestLog unkept(
            rotation_log.string(), {}, {},
            RequestLogRotation{.max_bytes = server_start_bytes + request_bytes / 2, .keep = 0});
        write_server_start(unkept);
        write_request(unkept, 1);
    }
    const std::vector<Json> unkept_records = read_records(rotation_log);
    failures += check(!std::filesystem::exists(rotated(1)) && unkept_records.size() == 1 &&
                          unkept_records[0].at("event") == "server_start",
                      "keep 0 retained a rotated file or lost the server_start record");

#ifdef _WIN32
    // A rotation that cannot move the full file (another process holds it open without delete sharing, as an MSVC
    // ifstream does) touches no retained file: PATH.1 survives, and the log keeps appending (audit 2026-11-17
    // SS-01; with keep 1 every failed attempt used to delete the only retained file).
    reset_rotation_dir();
    {
        JsonlRequestLog held(rotation_log.string(), {}, {},
                             RequestLogRotation{.max_bytes = server_start_bytes + request_bytes / 2, .keep = 1});
        write_server_start(held);
        write_request(held, 1);
        write_request(held, 2); // rotated: PATH.1 is the first full file
        std::ifstream holder(rotation_log);
        write_request(held, 3);
        write_request(held, 4); // past the limit while held: the rotation fails
        holder.close();
    }
    failures += check(std::filesystem::exists(rotated(1)) && !read_records(rotated(1)).empty() &&
                          !read_records(rotation_log).empty(),
                      "a failed rotation removed the retained file");

    // A write that fails (a full disk; here another program's lock on the file) does not end the log: the file is opened again after
    // five seconds, and the console says how many records are missing (IC-D200).
    reset_rotation_dir();
    {
        std::ostringstream said;
        const auto logger = std::make_shared<spdlog::logger>("request-log", std::make_shared<spdlog::sinks::ostream_sink_mt>(said));
        JsonlRequestLog log(rotation_log.string(), {}, logger);
        write_request(log, 1);
        const HANDLE holder = CreateFileW(rotation_log.c_str(), GENERIC_READ | GENERIC_WRITE, FILE_SHARE_READ | FILE_SHARE_WRITE, nullptr,
                                          OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
        OVERLAPPED range{};
        failures += check(holder != INVALID_HANDLE_VALUE && LockFileEx(holder, LOCKFILE_EXCLUSIVE_LOCK, 0, MAXDWORD, 0, &range) != 0,
                          "the test could not lock the request log");
        write_request(log, 2);
        CloseHandle(holder);
        write_request(log, 3); // within the five seconds: lost as well
        std::this_thread::sleep_for(std::chrono::milliseconds(5200));
        write_request(log, 4);
        const std::string console = said.str();
        failures += check(read_records(rotation_log).size() == 2, "the request log stays silent after one failed write");
        failures += check(console.find("request log stopped") != std::string::npos && console.find("request log written again") != std::string::npos,
                          "the request log's failure or its return is not said");
    }

    // A retained file that cannot be moved (held open without delete sharing) fails the rotation without discarding
    // any retained file: the shift into a held file's place or out of it must not delete the newest history
    // (candidates RX-338).
    reset_rotation_dir();
    {
        const auto write_text = [](const std::filesystem::path& path, const std::string& text) {
            std::ofstream out(path);
            out << text << '\n';
        };
        write_text(rotated(1), "LATEST");
        write_text(rotated(2), "MIDDLE");
        write_text(rotated(3), "OLDEST");
        {
            std::ofstream live(rotation_log);
            live << std::string(2048, 'x') << '\n';
        }
        std::ifstream holder(rotated(2));
        {
            JsonlRequestLog writer(rotation_log.string(), {}, {}, RequestLogRotation{.max_bytes = 1024, .keep = 3});
            write_server_start(writer);
        }
        holder.close();
        const auto contains = [&](const char* word) {
            for (int index = 1; index <= 3; ++index) {
                std::ifstream in(rotated(index));
                std::string line;
                if (std::getline(in, line) && line == word) { return true; }
            }
            return false;
        };
        failures += check(contains("LATEST") && contains("MIDDLE") && contains("OLDEST") &&
                              file_bytes(rotation_log).value_or(0) >= 2048,
                          "a rotation blocked by a held retained file discarded retained history or the live log");
    }
#endif

    // A string that is not UTF-8 (a path or an argv in the Windows ANSI code page) is logged with replacement
    // characters instead of throwing out of the formatter (audit 2026-11-17 SS-02).
    {
        const std::string ansi = std::string("cannot open E:\\Mod") + static_cast<char>(0xE8) + "les\\m.infernix";
        bool parsed = false;
        try {
            parsed = Json::parse(format_request_error_json("serve-test", 1, context, ansi)).is_object();
        } catch (const std::exception&) {}
        failures += check(parsed, "a non-UTF-8 message did not make a JSON record");
    }

    bool rotated_artifact_rejected = false;
    try {
        JsonlRequestLog unsafe_rotation((rotation_dir / "model.jsonl").string(),
                                        (rotation_dir / "model.jsonl.2").string(), {},
                                        RequestLogRotation{.max_bytes = 1, .keep = 2});
    } catch (const std::invalid_argument&) { rotated_artifact_rejected = true; }
    failures += check(rotated_artifact_rejected,
                      "request log rotation accepted the model artifact as a rotated file");
    std::filesystem::remove_all(rotation_dir);

    if (failures == 0) { std::cout << "ok\n"; }
    return failures == 0 ? 0 : 1;
}
