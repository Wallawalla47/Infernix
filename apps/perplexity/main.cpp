#include "infernix_build_id.h"
#include "corpus.h"
#include "distribution.h"
#include "evaluation.h"
#include "output_paths.h"

#include "artifact/reader.h"
#include "product/kv_window_options.h"
#include "product/logits_options.h"
#include "product/weights_options.h"
#include "product/loop_options.h"
#include "product/rope_yarn_options.h"
#include "infernix/engine.h"
#include "product/logging/logging.h"
#include "product/logging/pretty_format.h"
#include "product/logging/engine_diagnostics.h"
#include "product/logging/startup_log.h"

#include <nlohmann/json.hpp>
#include <spdlog/logger.h>

#include <algorithm>
#include <charconv>
#include <chrono>
#include <cctype>
#include <cstdint>
#include <ctime>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <map>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <system_error>
#include <utility>
#include <vector>

namespace {

using Clock = std::chrono::steady_clock;
using json  = nlohmann::json;
using infernix::perplexity::CorpusSelection;
using infernix::perplexity::DivergenceAggregate;
using infernix::perplexity::ScoreAggregate;
using infernix::perplexity::WindowPlan;

struct Options {
    bool help_requested = false;
    std::filesystem::path artifact;
    std::optional<std::filesystem::path> corpus;
    std::optional<std::filesystem::path> text;
    std::optional<std::filesystem::path> output;
    std::optional<std::filesystem::path> save_top_tokens;
    std::optional<std::filesystem::path> save_tokens;
    std::optional<std::filesystem::path> kl_reference;
    std::filesystem::path expert_stripe; // offloaded experts' record tails on a second drive
    std::filesystem::path lora;          // --lora: EngineOptions::lora_path
    std::filesystem::path loop_adapter;  // --loop-adapter: EngineOptions::loop_adapter_path
    std::uint32_t loop_passes = 0;       // --loop-passes: EngineOptions::loop_passes
    float loop_cd_omega       = 0;       // --loop-cd-omega: EngineOptions::loop_cd_omega
    std::uint32_t loop_default_passes = 0; // --loop-default-passes: EngineOptions::loop_default_passes
    std::filesystem::path ablate;        // --ablate: EngineOptions::ablate_sidecar_path
    float rope_yarn_factor              = 1.0F;
    std::uint32_t context               = 4096;
    std::uint32_t stride                = 2048;
    std::optional<std::uint32_t> prefill_chunk;
    int device                          = 0;
    infernix::KvCacheStorage kv           = infernix::KvCacheStorage::Fp8E4M3Row256;
    bool kv_explicit = false;
    std::optional<infernix::KvCacheStorage> kv_window; // EngineOptions::kv_window_cache (empty: auto)
    infernix::LogitsDtype logits_dtype    = infernix::LogitsDtype::FP32;
    bool quick                          = false;
    bool original_int8_prefill_kernel   = false;
    bool original_nvfp4_prefill_kernel  = false;
    bool lossless                       = false;
    bool reference                      = false; // the design reference (with lossless)
    bool expert_a4_activations          = false;
    bool expert_a16_activations         = false;
    bool a8_activations                 = false; // EngineOptions::a8_activations
    bool q8_weights                     = false; // EngineOptions::q8_weights
    infernix::Mistral5Weights weights    = infernix::Mistral5Weights::Automatic;
    std::optional<infernix::Mistral5ReferenceExperts> reference_experts;
    bool fast_paths                     = true;
    std::vector<infernix::FastPath> fast_path_candidates;
    std::vector<infernix::FastPath> fast_path_exclusions;
    std::optional<std::filesystem::path> ngram_volume;
    infernix::product::LogLevel log_level = infernix::product::LogLevel::Info;
};

std::string usage_text() {
    return "usage: infernix-perplexity <model.infernix> "
           "(--corpus <manifest.json> [--quick] | --text <utf8-file>)\n"
           "       [--context N] [--stride N] [--device N]\n"
           "       [--prefill-chunk N] (tokens per scoring prefill pass, a multiple of 128; default\n"
           "        the Engine's: 16384 with offloaded experts, 4096 on Inkling 2 and on Qwen4-35B-A3B\n"
           "        with resident experts, up to 128 on Mistral 5 and 1024 otherwise)\n"
           "       [--rope-yarn-factor F] (startup-fixed, finite [1,4], default 1; ceiling only)\n"
           "       [--kv-dtype bf16|bf16p|int8|fp8|fp8-blocked|nvfp4|k8v4|vq2|k4v2] (default fp8,\n"
           "        fp8-blocked for the Mistral 5 design reference)\n"
           "       [--kv-window-dtype auto|bf16|bf16p|int8] (Inkling 2's sliding windows; default auto:\n"
           "        bf16 under --kv-dtype bf16, bf16p under bf16p, int8 under every other)\n"
           "       [--logits-dtype fp32|bf16] (the head's logits scoring reads; default fp32, bf16\n"
           "        rounds each once, as Transformers returns them, for comparisons)\n"
           "       [--use-original-int8-prefill-kernel (int8 only; default fast kernel)]\n"
           "       [--use-original-nvfp4-prefill-kernel (nvfp4 only; default fast kernel)]\n"
           "       [--loop-adapter PATH] [--loop-passes N] [--loop-cd-omega X] [--loop-default-passes D]\n"
           "        (Qwen3.8-27B, Qwen4-35B-A3B and Qwen3.8-Flash-Next: a loop adapter applied at runtime, with\n"
           "        LoopCD-Hidden of weight X on its last pass; D scores at a shallower depth than the N passes\n"
           "        allocated, Qwen3.8-27B only; docs/looped-qwen.md)\n"
           "       [--lora PATH] (Qwen3.5 dense, Qwen4-35B-A3B, Inkling 2: a LoRA adapter applied at runtime, a Hugging Face PEFT\n"
           "        adapter directory or its adapter_model.safetensors with adapter_config.json beside it)\n"
           "       [--ablate FILE] (an ablation sidecar applied at runtime, except on Mistral 5: its\n"
           "        .safetensors file)\n"
           "       [--lossless] (Qwen3.5/3.6/3.8, Qwen3.8-Flash-Next, Mistral 5 and Inkling 2: the quality\n"
           "        reference's route, every operation of the model correctly rounded; no fast path,\n"
           "        use --prefill-chunk equal to the context for Qwen. Inkling 2 always scores a\n"
           "        window in one pass. Mistral 5 allows split text windows with BF16 KV)\n"
           "       [--reference] (the design reference: --lossless with the configuration's declared\n"
           "        steps applied exactly, the activation quantization its artifact permits and\n"
           "        the --kv-dtype's codec; implies --lossless)\n"
           "       [--expert-a4-activations] (nvidia/Qwen3.8-Flash-Next-FP4-Local and Qwen4-35B-A3B\n"
           "        only: routed experts with 4-bit activations, using the checkpoint's calibrated\n"
           "        static activation scales; lossier; default 16-bit)\n"
           "       [--a16-activations] (16-bit activations where the checkpoint specifies fewer\n"
           "        bits: Flash-Next's W4A4 NVFP4 experts, NVIDIA's NVFP4 27B's NVFP4 and FP8 layers;\n"
           "        Qwen4-35B-A3B's NVFP4 prompt experts, three A4 terms by default)\n"
           "       [--a8-activations] (8-bit activations where infernix-serve's option takes them;\n"
           "        not on the reproducible or lossless route)\n"
           "       [--weights default|served|exact] (Mistral 5 uses served when omitted, exact for --lossless,\n"
           "        default explicitly selects the lossy Q8 set)\n"
           "       [--reference-experts mxfp8|bf16] (Mistral 5 --reference, default mxfp8)\n"
           "       [--q8-weights] (8-bit weights where infernix-serve's option takes them: Inkling 2;\n"
           "        not on the reproducible or lossless route)\n"
           "       [--reproducible] (score the reproducible route; by default the qualified fast\n"
           "        paths run, as in infernix-serve)\n"
           "       [--fast-path NAME]... (qualification: also run this fast path, qualified or\n"
           "        not; repeatable)\n"
           "       [--no-fast-path NAME]... (leave-one-out: score the default route without this\n"
           "        selected fast path)\n"
           "       [--ngram-volume <file>] (Qwen3.8-Flash-Next n-gram volume; default\n"
           "        <artifact>.ngram)\n"
           "       [--output <directory>]\n"
           "       [--save-top-tokens <file>] (record each position's 256 most probable tokens)\n"
           "       [--save-tokens <file>] (record each window's input tokens as JSON, for an external\n"
           "        evaluator that writes a --kl-reference of the same windows)\n"
           "       [--kl-reference <file>] (KL divergence from a --save-top-tokens run of the\n"
           "        same corpus, context and stride, by context length)\n"
           "       [--expert-stripe <file>] (offloaded Qwen and Mistral 5 experts:\n"
           "        the expert record tails on a second drive, read beside the artifact by the SSD\n"
           "        expert tier)\n"
           "       [--log-level trace|debug|info|warning|error|critical|off]\n";
}

[[noreturn]] void usage_error(std::string_view message) {
    throw std::invalid_argument(std::string(message));
}

template <class Integer>
Integer parse_integer(std::string_view text, const char* label) {
    Integer value{};
    const auto [end, error] = std::from_chars(text.data(), text.data() + text.size(), value);
    if (error != std::errc{} || end != text.data() + text.size()) {
        usage_error(std::string("invalid ") + label + ": " + std::string(text));
    }
    return value;
}

Options parse_options(int argc, char** argv) {
    if (argc == 2 && std::string_view(argv[1]) == "--help") {
        return Options{.help_requested = true};
    }
    if (argc < 2 || std::string_view(argv[1]).starts_with("--")) {
        usage_error("artifact path is required");
    }
    Options out;
    out.artifact = argv[1];
    for (int i = 2; i < argc; ++i) {
        const std::string_view option = argv[i];
        const auto value              = [&](const char* label) -> std::string_view {
            if (++i >= argc) { usage_error(std::string(label) + " requires a value"); }
            return argv[i];
        };
        if (option == "--corpus") {
            out.corpus = std::filesystem::path(value("--corpus"));
        } else if (option == "--text") {
            out.text = std::filesystem::path(value("--text"));
        } else if (option == "--quick") {
            out.quick = true;
        } else if (option == "--rope-yarn-factor") {
            out.rope_yarn_factor = infernix::product::parse_rope_yarn_factor(value("--rope-yarn-factor"));
        } else if (option == "--context") {
            out.context = parse_integer<std::uint32_t>(value("--context"), "context");
        } else if (option == "--stride") {
            out.stride = parse_integer<std::uint32_t>(value("--stride"), "stride");
        } else if (option == "--prefill-chunk") {
            out.prefill_chunk = parse_integer<std::uint32_t>(value("--prefill-chunk"), "prefill-chunk");
        } else if (option == "--device") {
            out.device = parse_integer<int>(value("--device"), "device");
        } else if (option == "--use-original-int8-prefill-kernel") {
            out.original_int8_prefill_kernel = true;
        } else if (option == "--use-original-nvfp4-prefill-kernel") {
            out.original_nvfp4_prefill_kernel = true;
        } else if (option == "--lossless") {
            out.lossless = true;
        } else if (option == "--reference") {
            out.lossless  = true;
            out.reference = true;
        } else if (option == "--expert-a4-activations") {
            out.expert_a4_activations = true;
        } else if (option == "--a16-activations") {
            out.expert_a16_activations = true;
        } else if (option == "--a8-activations") {
            out.a8_activations = true;
        } else if (option == "--q8-weights") {
            out.q8_weights = true;
        } else if (option == "--weights") {
            out.weights = infernix::product::parse_mistral5_weights(value("--weights"));
        } else if (option == "--reference-experts") {
            out.reference_experts = infernix::product::parse_mistral5_reference_experts(value("--reference-experts"));
        } else if (option == "--ngram-volume") {
            out.ngram_volume = std::filesystem::path(value("--ngram-volume"));
        } else if (option == "--lora") {
            out.lora = std::filesystem::path(value("--lora"));
        } else if (option == "--loop-adapter") {
            out.loop_adapter = std::filesystem::path(value("--loop-adapter"));
        } else if (option == "--loop-passes") {
            out.loop_passes = infernix::product::parse_loop_depth("--loop-passes", value("--loop-passes"));
        } else if (option == "--loop-cd-omega") {
            out.loop_cd_omega = infernix::product::parse_loop_cd_omega(value("--loop-cd-omega"));
        } else if (option == "--loop-default-passes") {
            out.loop_default_passes =
                infernix::product::parse_loop_depth("--loop-default-passes", value("--loop-default-passes"));
        } else if (option == "--ablate") {
            out.ablate = std::filesystem::path(value("--ablate"));
        } else if (option == "--reproducible") {
            out.fast_paths = false;
        } else if (option == "--fast-path") {
            const std::string_view name = value("--fast-path");
            const std::optional<infernix::FastPath> path = infernix::parse_fast_path(name);
            if (!path) { usage_error("unknown fast path: " + std::string(name)); }
            out.fast_path_candidates.push_back(*path);
        } else if (option == "--no-fast-path") {
            const std::string_view name = value("--no-fast-path");
            const std::optional<infernix::FastPath> path = infernix::parse_fast_path(name);
            if (!path) { usage_error("unknown fast path: " + std::string(name)); }
            out.fast_path_exclusions.push_back(*path);
        } else if (option == "--kv-dtype") {
            const std::string_view dtype = value("--kv-dtype");
            out.kv_explicit = true;
            if (dtype == "bf16") {
                out.kv = infernix::KvCacheStorage::BFloat16;
            } else if (dtype == "int8") {
                out.kv = infernix::KvCacheStorage::Int8Group64;
            } else if (dtype == "fp8") {
                out.kv = infernix::KvCacheStorage::Fp8E4M3Row256;
            } else if (dtype == "fp8-blocked") {
                out.kv = infernix::KvCacheStorage::Fp8Blocked;
            } else if (dtype == "nvfp4") {
                out.kv = infernix::KvCacheStorage::Nvfp4Group16;
            } else if (dtype == "k8v4") {
                out.kv = infernix::KvCacheStorage::Fp8KeyNvfp4Value;
            } else if (dtype == "vq2") {
                out.kv = infernix::KvCacheStorage::Vq2;
            } else if (dtype == "k4v2") {
                out.kv = infernix::KvCacheStorage::Q4KeyVq2Value;
            } else if (dtype == "bf16p") {
                out.kv = infernix::KvCacheStorage::Bf16Packed;
            } else {
                usage_error("--kv-dtype must be bf16, bf16p, int8, fp8, fp8-blocked, nvfp4, k8v4, vq2, or k4v2");
            }
        } else if (option == "--kv-window-dtype") {
            try {
                out.kv_window = infernix::product::parse_kv_window_dtype(value("--kv-window-dtype"));
            } catch (const std::invalid_argument& error) { usage_error(error.what()); }
        } else if (option == "--logits-dtype") {
            try {
                out.logits_dtype = infernix::product::parse_logits_dtype(value("--logits-dtype"));
            } catch (const std::invalid_argument& error) { usage_error(error.what()); }
        } else if (option == "--output") {
            out.output = std::filesystem::path(value("--output"));
        } else if (option == "--save-top-tokens") {
            out.save_top_tokens = std::filesystem::path(value("--save-top-tokens"));
        } else if (option == "--save-tokens") {
            out.save_tokens = std::filesystem::path(value("--save-tokens"));
        } else if (option == "--kl-reference") {
            out.kl_reference = std::filesystem::path(value("--kl-reference"));
        } else if (option == "--expert-stripe") {
            out.expert_stripe = std::filesystem::path(value("--expert-stripe"));
        } else if (option == "--log-level") {
            out.log_level = infernix::product::parse_log_level(value("--log-level"));
        } else {
            usage_error("unknown option: " + std::string(option));
        }
    }
    if (out.corpus.has_value() == out.text.has_value()) {
        usage_error("exactly one of --corpus and --text is required");
    }
    if (out.quick && !out.corpus) { usage_error("--quick requires --corpus"); }
    if (out.context < 2 || out.stride == 0 || out.stride >= out.context) {
        usage_error("context/stride must satisfy context>=2 and 1<=stride<context");
    }
    return out;
}

std::string kv_name(infernix::KvCacheStorage value) {
    switch (value) {
    case infernix::KvCacheStorage::BFloat16:
        return "bf16";
    case infernix::KvCacheStorage::Int8Group64:
        return "int8-g64";
    case infernix::KvCacheStorage::Fp8E4M3Row256:
        return "fp8-e4m3-r256";
    case infernix::KvCacheStorage::Fp8Blocked:
        return "fp8-blocked";
    case infernix::KvCacheStorage::Nvfp4Group16:
        return "nvfp4";
    case infernix::KvCacheStorage::Fp8KeyNvfp4Value:
        return "k8v4";
    case infernix::KvCacheStorage::Vq2:
        return "vq2";
    case infernix::KvCacheStorage::Q4KeyVq2Value:
        return "k4v2";
    case infernix::KvCacheStorage::Bf16Packed:
        return "bf16p";
    }
    throw std::logic_error("unknown KV dtype");
}

std::string safe_component(std::string_view value) {
    std::string out;
    out.reserve(value.size());
    for (const unsigned char c : value) {
        out.push_back(std::isalnum(c) || c == '-' || c == '_' || c == '.' ? static_cast<char>(c)
                                                                          : '-');
    }
    return out.empty() ? "unknown" : out;
}

std::string timestamp() {
    const std::time_t now = std::chrono::system_clock::to_time_t(std::chrono::system_clock::now());
    std::tm utc{};
#ifdef _WIN32
    gmtime_s(&utc, &now);
#else
    gmtime_r(&now, &utc);
#endif
    std::ostringstream out;
    out << std::put_time(&utc, "%Y%m%d-%H%M%S");
    return out.str();
}

std::filesystem::path prepare_output_directory(const Options& options,
                                               const infernix::LoadSummary& load,
                                               const CorpusSelection& corpus) {
    std::filesystem::path output = options.output.value_or(
        std::filesystem::path("profiles/perplexity") / safe_component(load.model_name) /
        safe_component(load.prefill_signature) / kv_name(options.kv) /
        safe_component(corpus.corpus_id) / safe_component(corpus.mode) / timestamp());
    if (std::filesystem::exists(output)) {
        if (!std::filesystem::is_directory(output) ||
            std::filesystem::directory_iterator(output) != std::filesystem::directory_iterator()) {
            throw std::runtime_error("output directory exists and is not empty: " +
                                     output.string());
        }
    } else if (!std::filesystem::create_directories(output)) {
        throw std::runtime_error("cannot create output directory: " + output.string());
    }
    return std::filesystem::absolute(output).lexically_normal();
}

double seconds_since(Clock::time_point begin) {
    return std::chrono::duration<double>(Clock::now() - begin).count();
}

json aggregate_json(const ScoreAggregate& value) {
    // exp(mean_nll) beyond the largest double is reported as perplexity null with perplexity_overflow true; mean_nll
    // stays the finite log-perplexity (candidates RX-363).
    const bool overflow = value.ppl_overflows();
    return json{{"scored_tokens", value.scored_tokens},
                {"total_nll", value.total_nll},
                {"mean_nll", value.mean_nll()},
                {"perplexity", overflow ? json(nullptr) : json(value.ppl())},
                {"perplexity_overflow", overflow}};
}

// A file by name, size and modification time (a file replaced under its name is another model): the identity the
// certify tool records for what it scored (RX-1258).
json file_identity(const std::filesystem::path& file) {
    std::error_code error;
    const std::uintmax_t bytes = std::filesystem::file_size(file, error);
    const auto modified        = std::filesystem::last_write_time(file, error);
    return json{{"name", file.filename().string()},
                {"bytes", error ? json(nullptr) : json(bytes)},
                {"modified", error ? json(nullptr) : json(modified.time_since_epoch().count())}};
}

// The files the Engine opened for the artifact: its entry and every continuation file its directory declares.
json artifact_files_json(const std::filesystem::path& artifact) {
    json files = json::array();
    try {
        const infernix::artifact::Reader reader(artifact);
        for (std::size_t file = 0; file < reader.directory().files.size(); ++file) {
            files.push_back(file_identity(reader.file_path(file)));
        }
    } catch (const std::exception&) {
        files = json::array({file_identity(artifact)});
    }
    return files;
}

// The n-gram volume the Engine read: --ngram-volume, else a Qwen4 artifact's own sidecar beside it
// (models::qwen4::default_ngram_volume); null: none.
json ngram_volume_json(const Options& options, const infernix::LoadSummary& load) {
    std::filesystem::path volume;
    if (options.ngram_volume) {
        volume = *options.ngram_volume;
    } else if (load.architecture.starts_with("Qwen4")) {
        volume = options.artifact;
        volume += ".ngram";
    }
    std::error_code error;
    if (volume.empty() || !std::filesystem::is_regular_file(volume, error)) { return nullptr; }
    json identity = file_identity(volume);
    identity["path"] = std::filesystem::absolute(volume).lexically_normal().string();
    return identity;
}

struct EvaluationStream {
    infernix::perplexity::CorpusStream source;
    std::vector<infernix::TokenId> tokens;
    std::vector<WindowPlan> windows;
};

int run(Options options, const std::shared_ptr<spdlog::logger>& logger,
        infernix::product::StartupLogRenderer& startup_log,
        const std::shared_ptr<infernix::product::TerminalProgress>& progress) {
    const Clock::time_point total_started = Clock::now();
    // No output may be an input or another output: refused before the model loads and before any file is created
    // (RX-72: --save-top-tokens naming the --kl-reference file truncated the reference on opening).
    {
        const auto given = [](const char* role, const std::optional<std::filesystem::path>& path) {
            return infernix::perplexity::NamedPath{role, path.value_or(std::filesystem::path{})};
        };
        // The exports and the files written through (<path>.tmp) and, in a named output directory, the report's own.
        std::vector<infernix::perplexity::NamedPath> outputs =
            infernix::perplexity::export_files(options.save_top_tokens, options.save_tokens);
        if (options.output) {
            for (infernix::perplexity::NamedPath& file : infernix::perplexity::report_files(*options.output)) {
                outputs.push_back(std::move(file));
            }
        }
        std::vector<infernix::perplexity::NamedPath> inputs = {
            {"the artifact", options.artifact},       given("--corpus", options.corpus),
            given("--text", options.text),            given("--kl-reference", options.kl_reference),
            given("--ngram-volume", options.ngram_volume), {"--lora", options.lora},
            {"--loop-adapter", options.loop_adapter}, {"--ablate", options.ablate},
            {"--expert-stripe", options.expert_stripe}};
        // What the load reads without naming it (RX-1254): the n-gram sidecar beside the artifact (Qwen4's default
        // --ngram-volume, models::qwen4::default_ngram_volume) and the artifact's continuation files.
        {
            std::filesystem::path sidecar = options.artifact;
            sidecar += ".ngram";
            inputs.push_back({"the artifact's n-gram sidecar", sidecar});
            try {
                const infernix::artifact::Reader artifact(options.artifact);
                for (std::size_t file = 1; file < artifact.directory().files.size(); ++file) {
                    inputs.push_back({"a continuation file of the artifact", artifact.file_path(file)});
                }
            } catch (const std::exception&) {} // an artifact that cannot be read is refused by the load
        }
        infernix::perplexity::refuse_output_collisions(outputs, inputs);
    }
    infernix::EngineOptions engine_options;
    engine_options.artifact_path    = options.artifact;
    engine_options.lora_path        = options.lora;
    engine_options.loop_adapter_path = options.loop_adapter;
    engine_options.loop_passes      = options.loop_passes;
    engine_options.loop_cd_omega    = options.loop_cd_omega;
    engine_options.loop_default_passes = options.loop_default_passes;
    engine_options.ablate_sidecar_path = options.ablate;
    engine_options.purpose          = infernix::EnginePurpose::CausalScoring;
    engine_options.device           = options.device;
    engine_options.max_context      = options.context;
    engine_options.rope_yarn_factor  = options.rope_yarn_factor;
    if (options.prefill_chunk) { engine_options.prefill_chunk = *options.prefill_chunk; }
    engine_options.kv_cache         = options.kv;
    engine_options.reference_kv_auto = options.reference && !options.kv_explicit;
    engine_options.kv_window_cache  = options.kv_window;
    engine_options.logits_dtype     = options.logits_dtype;
    engine_options.original_int8_prefill_kernel = options.original_int8_prefill_kernel;
    engine_options.original_nvfp4_prefill_kernel = options.original_nvfp4_prefill_kernel;
    engine_options.lossless                      = options.lossless;
    engine_options.reference                     = options.reference;
    engine_options.expert_a4_activations         = options.expert_a4_activations;
    engine_options.expert_a16_activations        = options.expert_a16_activations;
    engine_options.a8_activations                = options.a8_activations;
    engine_options.q8_weights                    = options.q8_weights;
    engine_options.mistral5_weights              = options.weights;
    engine_options.mistral5_reference_experts    = options.reference_experts;
    // The lossless route runs no fast path.
    engine_options.fast_paths           = options.fast_paths && !options.lossless;
    engine_options.fast_path_candidates = options.fast_path_candidates;
    engine_options.fast_path_exclusions = options.fast_path_exclusions;
    if (options.ngram_volume) { engine_options.ngram_volume_path = *options.ngram_volume; }
    engine_options.expert_stripe_path   = options.expert_stripe;
    engine_options.startup_observer = startup_log.observer();
    engine_options.diagnostic_observer = infernix::product::engine_diagnostic_observer(logger);
    infernix::Engine engine(std::move(engine_options));
    options.kv = engine.options().kv_cache;
    const infernix::LoadSummary load = engine.load_summary();
    startup_log.engine_ready(load);

    const Clock::time_point preflight_started = Clock::now();
    logger->info("preparing corpus");
    CorpusSelection corpus = options.corpus
                                 ? infernix::perplexity::load_corpus(*options.corpus, options.quick)
                                 : infernix::perplexity::load_custom_text(*options.text);
    // No output may be a document of the corpus either (candidates DR-476): the documents are named by the manifest.
    {
        // The staging files too (candidates RX-751): a document named like an export's `<path>.tmp` is truncated.
        const std::vector<infernix::perplexity::NamedPath> outputs =
            infernix::perplexity::export_files(options.save_top_tokens, options.save_tokens);
        const std::vector<infernix::perplexity::NamedPath> documents = infernix::perplexity::corpus_documents(corpus);
        infernix::perplexity::refuse_output_collisions(outputs, documents);
    }
    std::vector<EvaluationStream> streams;
    streams.reserve(corpus.streams.size());
    std::uint64_t total_scored_tokens = 0;
    std::uint64_t total_input_tokens  = 0;
    std::uint64_t total_windows       = 0;
    for (auto& source : corpus.streams) {
        std::vector<infernix::TokenId> tokens = engine.tokenize_text(source.text);
        if (tokens.size() < 2) {
            throw std::runtime_error("stream tokenized to fewer than two tokens: " + source.id);
        }
        std::vector<WindowPlan> windows =
            infernix::perplexity::plan_windows(tokens.size(), options.context, options.stride);
        total_input_tokens += static_cast<std::uint64_t>(tokens.size());
        total_scored_tokens += static_cast<std::uint64_t>(tokens.size() - 1);
        total_windows += static_cast<std::uint64_t>(windows.size());
        streams.push_back(EvaluationStream{.source  = std::move(source),
                                           .tokens  = std::move(tokens),
                                           .windows = std::move(windows)});
    }
    const double preflight_seconds = seconds_since(preflight_started);
    logger->info("corpus ready | {} streams | {} input tokens | {} scored tokens | {} windows | {}",
                 infernix::product::format_pretty_count(streams.size()),
                 infernix::product::format_pretty_count(total_input_tokens),
                 infernix::product::format_pretty_count(total_scored_tokens),
                 infernix::product::format_pretty_count(total_windows),
                 infernix::product::format_pretty_duration(preflight_seconds));

    const std::filesystem::path output_directory = prepare_output_directory(options, load, corpus);
    // The model's vocabulary, which a top-token reference's ids are read under (RX-1255): only with a reference to
    // write, compare or hand to the FP64 tool (--save-tokens), as it reads every token's spelling.
    const std::string vocabulary =
        options.save_top_tokens || options.kl_reference || options.save_tokens
            ? infernix::perplexity::vocabulary_fingerprint(
                  engine.model_metadata().vocab_size,
                  [&](infernix::TokenId id) { return engine.detokenize_bytes(std::span<const infernix::TokenId>(&id, 1)); })
            : std::string();
    const infernix::perplexity::ReferenceHeader reference_header{.corpus_id  = corpus.corpus_id,
                                                                .mode       = corpus.mode,
                                                                .context    = options.context,
                                                                .stride     = options.stride,
                                                                .vocabulary = vocabulary};
    // --kl-reference is read and checked before --save-top-tokens is created (open_reference_files).
    infernix::perplexity::ReferenceFiles reference_files =
        infernix::perplexity::open_reference_files(options.save_top_tokens, options.kl_reference, reference_header);
    std::optional<infernix::perplexity::ReferenceWriter>& top_tokens   = reference_files.save;
    std::optional<infernix::perplexity::ReferenceReader>& kl_reference = reference_files.compare;
    // The evaluated run's own most probable token, for top-1 agreement.
    const std::uint32_t own_top_tokens =
        top_tokens ? infernix::perplexity::kReferenceTopTokens : (kl_reference ? 1U : 0U);
    DivergenceAggregate overall_divergence;
    // --save-tokens: every window's input tokens and its targets, in scoring order.
    json saved_windows                           = json::array();
    const Clock::time_point scoring_started      = Clock::now();
    logger->info("scoring | {} streams | {} tokens | {} windows",
                 infernix::product::format_pretty_count(streams.size()),
                 infernix::product::format_pretty_count(total_scored_tokens),
                 infernix::product::format_pretty_count(total_windows));
    Clock::time_point next_progress = scoring_started + std::chrono::seconds(10);
    ScoreAggregate overall;
    std::map<std::string, ScoreAggregate> domains;
    json stream_reports             = json::array();
    std::uint64_t completed_windows = 0;

    for (std::size_t stream_index = 0; stream_index < streams.size(); ++stream_index) {
        EvaluationStream& stream = streams[stream_index];
        std::ostringstream stream_status;
        stream_status << "  scoring [" << stream_index + 1 << '/' << streams.size() << "] "
                      << infernix::product::format_pretty_text(stream.source.id) << " | "
                      << infernix::product::format_pretty_count(stream.tokens.size()) << " tokens | "
                      << infernix::product::format_pretty_count(stream.windows.size()) << " windows";
        if (progress->enabled()) {
            progress->update(stream_status.str());
        } else {
            logger->debug("{}", stream_status.str());
        }
        const Clock::time_point stream_started = Clock::now();
        ScoreAggregate stream_score;
        DivergenceAggregate stream_divergence;
        json window_reports = json::array();
        for (std::size_t window_index = 0; window_index < stream.windows.size(); ++window_index) {
            const WindowPlan& window = stream.windows[window_index];
            std::vector<infernix::TokenId> input(
                stream.tokens.begin() + static_cast<std::ptrdiff_t>(window.input_begin),
                stream.tokens.begin() + static_cast<std::ptrdiff_t>(window.input_end));
            const Clock::time_point window_started = Clock::now();
            const std::uint64_t input_hash = infernix::perplexity::token_fingerprint(input);
            if (options.save_tokens) {
                saved_windows.push_back({{"stream_index", stream_index},
                                         {"target_begin", window.target_begin},
                                         {"target_end", window.target_end},
                                         {"first_target", window.first_target},
                                         {"input_hash", input_hash},
                                         {"tokens", input}});
            }
            infernix::ScoreOptions score_options{.top_k = own_top_tokens};
            std::optional<infernix::perplexity::ReferenceWindow> reference;
            if (kl_reference) {
                reference = kl_reference->next();
                if (reference->stream_index != stream_index ||
                    reference->target_begin != window.target_begin ||
                    reference->target_end != window.target_end ||
                    reference->input_hash != input_hash) {
                    throw std::runtime_error("--kl-reference window " +
                                             std::to_string(window_index) + " of " +
                                             stream.source.id + " scored different tokens");
                }
                // The reference's stored target log-probabilities must agree with its own top tokens for the
                // tokens this window scores (candidates DR-485).
                infernix::perplexity::check_reference_targets(
                    *reference,
                    std::span<const infernix::TokenId>(stream.tokens.data() + window.target_begin,
                                                       window.target_end - window.target_begin),
                    kl_reference->header().top_k, *options.kl_reference);
                score_options.candidates_per_position = kl_reference->header().top_k;
                score_options.candidates              = reference->top_ids;
            }
            infernix::ScoreResult scored;
            try {
                scored = engine.score_tokens(std::move(input), window.first_target,
                                             std::move(score_options));
            } catch (const std::exception& error) {
                throw std::runtime_error("scoring " + stream.source.id + " window " +
                                         std::to_string(window_index) + " failed: " + error.what());
            }
            const std::vector<float>& logprobs = scored.logprobs;
            const std::size_t expected         = window.target_end - window.target_begin;
            if (logprobs.size() != expected) {
                throw std::runtime_error("scoring returned an invalid target count for " +
                                         stream.source.id);
            }
            if (top_tokens) {
                top_tokens->write({.stream_index    = static_cast<std::uint32_t>(stream_index),
                                   .target_begin    = window.target_begin,
                                   .target_end      = window.target_end,
                                   .input_hash      = input_hash,
                                   .target_logprobs = logprobs,
                                   .top_ids         = scored.top_ids,
                                   .top_logprobs    = scored.top_logprobs});
            }
            DivergenceAggregate window_divergence;
            if (reference) {
                const std::size_t k = kl_reference->header().top_k;
                for (std::size_t position = 0; position < expected; ++position) {
                    const std::span<const float> reference_top(
                        reference->top_logprobs.data() + position * k, k);
                    const std::span<const float> evaluated_top(
                        scored.candidate_logprobs.data() + position * k, k);
                    const bool top1_match =
                        scored.top_ids[position * own_top_tokens] == reference->top_ids[position * k];
                    // The predicted token at window input index first_target + position follows
                    // that many tokens of context.
                    window_divergence.add(window.first_target + position,
                                          infernix::perplexity::position_divergence(
                                              reference_top, evaluated_top, top1_match,
                                              reference->target_logprobs[position],
                                              logprobs[position]));
                }
                stream_divergence.add(window_divergence);
            }
            ScoreAggregate window_score;
            window_score.add(logprobs);
            stream_score.add(window_score);
            overall.add(window_score);
            domains[stream.source.domain].add(window_score);
            ++completed_windows;
            json window_report            = aggregate_json(window_score);
            window_report["index"]        = window_index;
            window_report["input_hash"]   = input_hash; // FNV-1a of the window's input tokens
            window_report["input_begin"]  = window.input_begin;
            window_report["input_end"]    = window.input_end;
            window_report["target_begin"] = window.target_begin;
            window_report["target_end"]   = window.target_end;
            window_report["first_target"] = window.first_target;
            window_report["seconds"]      = seconds_since(window_started);
            // Windows are independent samples, which a comparison pairs between runs.
            if (reference) { window_report["kl_divergence"] = window_divergence.summary_json(); }
            window_reports.push_back(std::move(window_report));

            if (Clock::now() >= next_progress) {
                const double elapsed = seconds_since(scoring_started);
                const double rate    = static_cast<double>(overall.scored_tokens) / elapsed;
                const std::uint64_t remaining = total_scored_tokens - overall.scored_tokens;
                const double eta = rate > 0 ? static_cast<double>(remaining) / rate : 0.0;
                std::ostringstream line;
                line << "scoring | " << infernix::product::format_pretty_count(overall.scored_tokens)
                     << '/' << infernix::product::format_pretty_count(total_scored_tokens)
                     << " tokens | " << completed_windows << '/' << total_windows
                     << " windows | PPL " << std::fixed << std::setprecision(4) << overall.ppl();
                if (kl_reference && stream_divergence.positions() > 0) {
                    line << " | stream KL " << std::scientific << std::setprecision(3)
                         << stream_divergence.mean_kl() << std::fixed;
                }
                line
                     << " | " << infernix::product::format_pretty_rate(rate, "tok") << " | elapsed "
                     << infernix::product::format_pretty_duration(elapsed) << " | ETA "
                     << infernix::product::format_pretty_duration(eta);
                if (progress->enabled()) {
                    progress->update("  " + line.str());
                } else {
                    logger->info("{}", line.str());
                }
                next_progress = Clock::now() + std::chrono::seconds(10);
            }
        }
        const double stream_seconds = seconds_since(stream_started);
        progress->clear();
        logger->info("[{}/{}] {} | {} scored tokens | PPL {:.6g} | {}", stream_index + 1,
                     streams.size(), infernix::product::format_pretty_text(stream.source.id),
                     infernix::product::format_pretty_count(stream_score.scored_tokens),
                     stream_score.ppl(), infernix::product::format_pretty_duration(stream_seconds));
        json stream_report               = aggregate_json(stream_score);
        if (kl_reference) {
            logger->info("[{}/{}] {} | KL {:.4e} | top-1 agreement {:.4f} | by context {}",
                         stream_index + 1, streams.size(),
                         infernix::product::format_pretty_text(stream.source.id),
                         stream_divergence.mean_kl(), stream_divergence.top1_agreement(),
                         stream_divergence.bucket_summary());
            stream_report["kl_divergence"] = stream_divergence.to_json();
            overall_divergence.add(stream_divergence);
        }
        stream_report["id"]              = stream.source.id;
        stream_report["domain"]          = stream.source.domain;
        stream_report["path"]            = stream.source.path.string();
        stream_report["input_tokens"]    = stream.tokens.size();
        stream_report["token_fingerprint"] = infernix::perplexity::token_fingerprint(stream.tokens);
        stream_report["unscored_tokens"] = 1;
        stream_report["seconds"]         = stream_seconds;
        stream_report["windows"]         = std::move(window_reports);
        stream_reports.push_back(std::move(stream_report));
    }

    const double scoring_seconds = seconds_since(scoring_started);
    progress->clear();
    if (top_tokens) { top_tokens->finish(); }
    if (kl_reference) { kl_reference->finish(); }
    if (options.save_tokens) {
        infernix::perplexity::write_file_staged(*options.save_tokens,
                                                json{{"corpus_id", corpus.corpus_id},
                                                     {"mode", corpus.mode},
                                                     {"context", options.context},
                                                     {"stride", options.stride},
                                                     {"vocabulary", vocabulary},
                                                     {"windows", std::move(saved_windows)}}
                                                    .dump());
    }
    logger->info("scoring complete | {} tokens | {} windows | PPL {:.6g} | {} | {}",
                 infernix::product::format_pretty_count(overall.scored_tokens), completed_windows,
                 overall.ppl(), infernix::product::format_pretty_duration(scoring_seconds),
                 infernix::product::format_pretty_rate(
                     static_cast<double>(overall.scored_tokens) / scoring_seconds, "tok"));
    json domain_reports = json::array();
    for (const auto& [domain, aggregate] : domains) {
        json item      = aggregate_json(aggregate);
        item["domain"] = domain;
        domain_reports.push_back(std::move(item));
    }

    json report{
        {"schema_version", 3},
        {"metric",
         {{"name", "fixed-window truncated-context causal perplexity"}, {"log_base", "natural"}}},
        {"artifact",
         {{"path", std::filesystem::absolute(options.artifact).lexically_normal().string()},
          {"architecture", load.architecture},
          {"name", load.model_name},
          {"prefill_signature", load.prefill_signature},
          {"formats", load.weight_formats},
          {"files", artifact_files_json(options.artifact)},
          {"ngram_volume", ngram_volume_json(options, load)}}},
        {"corpus",
         {{"id", corpus.corpus_id},
          {"mode", corpus.mode},
          {"source", corpus.source.string()},
          {"stream_count", streams.size()}}},
        {"execution",
         {{"purpose", "causal_scoring"},
          {"device", options.device},
          {"context_tokens", options.context},
          {"rope_yarn_factor", options.rope_yarn_factor},
          {"original_int8_prefill_kernel", options.original_int8_prefill_kernel},
          {"original_nvfp4_prefill_kernel", options.original_nvfp4_prefill_kernel},
          {"lossless", options.lossless},
          {"reference", options.reference},
          {"expert_a4_activations", options.expert_a4_activations},
          {"expert_a16_activations", options.expert_a16_activations},
          {"a8_activations", engine.options().a8_activations}, // resolved: Qwen4-35B-A3B Dense8 takes it by default
          {"lora_adapter", load.lora_adapter.empty() ? nlohmann::json(nullptr) : nlohmann::json(load.lora_adapter)},
          {"loop_adapter", load.loop_adapter.empty() ? nlohmann::json(nullptr) : nlohmann::json(load.loop_adapter)},
          {"ablate_sidecar",
           load.ablate_sidecar.empty() ? nlohmann::json(nullptr) : nlohmann::json(load.ablate_sidecar)},
          {"q8_weights", engine.options().q8_weights}, // resolved: --a8-activations implies it (Inkling 2)
          {"q8_weights_requested", options.q8_weights},
          {"weights", load.weights_converted_at_load ? load.weights_converted_at_load->weight_set : "default"},
          {"reference_experts", options.reference && load.weights_converted_at_load
              ? json(options.reference_experts == infernix::Mistral5ReferenceExperts::Bf16 ? "bf16" : "mxfp8")
              : json(nullptr)},
          // The loop evaluation settings (they change the score): the Engine's resolved values.
          {"loop_passes", engine.options().loop_passes},
          {"loop_default_passes", engine.options().loop_default_passes},
          {"loop_cd_omega", engine.options().loop_cd_omega},
          {"fast_paths", load.fast_paths},
          {"fast_path_configuration", load.fast_path_configuration},
          {"stride_tokens", options.stride},
          {"prefill_chunk_tokens", engine.options().prefill_chunk},
          {"kv_dtype", kv_name(options.kv)},
          {"kv_window_dtype", infernix::product::kv_window_dtype_name(options.kv_window)},
          {"logits_dtype", infernix::product::logits_dtype_name(options.logits_dtype)}}},
        {"timing",
         {{"load_seconds", load.load_seconds},
          {"read_and_tokenize_seconds", preflight_seconds},
          {"score_seconds", scoring_seconds},
          {"total_seconds", seconds_since(total_started)},
          {"scored_tokens_per_second",
           static_cast<double>(overall.scored_tokens) / scoring_seconds}}},
        {"streams", std::move(stream_reports)},
        {"domains", std::move(domain_reports)},
        {"overall", aggregate_json(overall)},
    };
    if (top_tokens) {
        report["top_tokens"] = {{"path", std::filesystem::absolute(*options.save_top_tokens).string()},
                                {"per_position", infernix::perplexity::kReferenceTopTokens}};
    }
    if (kl_reference) {
        json divergence         = overall_divergence.to_json();
        divergence["reference"] = std::filesystem::absolute(*options.kl_reference).string();
        divergence["reference_top_tokens"] = kl_reference->header().top_k;
        divergence["definition"] =
            "KL(reference || this run) over the reference's top tokens plus one bucket for all "
            "others (a lower bound); context is the number of tokens before the predicted one";
        report["kl_divergence"] = std::move(divergence);
    }

    const std::filesystem::path temporary = output_directory / "report.json.tmp";
    const std::filesystem::path final     = output_directory / "report.json";
    {
        std::ofstream output(temporary, std::ios::binary | std::ios::trunc);
        if (!output) { throw std::runtime_error("cannot create report: " + temporary.string()); }
        output << std::setw(2) << report << '\n';
        output.flush();
        if (!output) { throw std::runtime_error("cannot write report: " + temporary.string()); }
    }
    std::filesystem::rename(temporary, final);

    std::cout << "Perplexity result\n"
              << "artifact: " << load.model_name << '\n'
              << "kv: " << kv_name(options.kv) << ", corpus: " << corpus.corpus_id << " / "
              << corpus.mode << ", context/stride: " << options.context << '/' << options.stride
              << "\n\n";
    std::cout << std::left << std::setw(24) << "domain" << std::right << std::setw(16) << "tokens"
              << std::setw(16) << "mean_nll" << std::setw(16) << "ppl" << '\n';
    for (const auto& [domain, aggregate] : domains) {
        std::cout << std::left << std::setw(24) << domain << std::right << std::setw(16)
                  << aggregate.scored_tokens << std::setw(16) << std::fixed << std::setprecision(6)
                  << aggregate.mean_nll() << std::setw(16) << aggregate.ppl() << '\n';
    }
    std::cout << std::left << std::setw(24) << "overall" << std::right << std::setw(16)
              << overall.scored_tokens << std::setw(16) << std::fixed << std::setprecision(6)
              << overall.mean_nll() << std::setw(16) << overall.ppl() << "\n\n";
    if (kl_reference) {
        std::cout << "KL divergence from reference: mean " << std::scientific
                  << std::setprecision(4) << overall_divergence.mean_kl() << ", top-1 agreement "
                  << std::fixed << std::setprecision(4) << overall_divergence.top1_agreement()
                  << "\nby context: " << overall_divergence.bucket_summary() << "\n\n";
    }
    std::cout << "score rate: " << std::fixed << std::setprecision(1)
              << static_cast<double>(overall.scored_tokens) / scoring_seconds << " tok/s\n"
              << "report: " << final << '\n';
    return 0;
}

} // namespace

int main(int argc, char** argv) {
    Options options;
    try {
        options = parse_options(argc, argv);
    } catch (const std::exception& error) {
        std::cerr << "infernix-perplexity: " << error.what() << '\n';
        std::cerr << usage_text();
        return 1;
    }
    if (options.help_requested) {
        std::cout << usage_text();
        return 0;
    }

    infernix::product::LoggingRuntime logging(
        {.logger_name  = "infernix-perplexity",
         .level        = options.log_level,
         .presentation = infernix::product::LogPresentation::Tool});
    const std::shared_ptr<spdlog::logger> logger = logging.logger();
#if defined(INFERNIX_BUILD_ID) && defined(INFERNIX_CUDA_COMPILER_VERSION)
    logger->info("build {} (CUDA {})", INFERNIX_BUILD_ID, INFERNIX_CUDA_COMPILER_VERSION);
#elif defined(INFERNIX_BUILD_ID)
    logger->info("build {}", INFERNIX_BUILD_ID);
#endif
    infernix::product::StartupLogRenderer startup_log(logging);
    try {
        return run(options, logger, startup_log, logging.terminal_progress());
    } catch (const std::exception& error) {
        logging.terminal_progress()->clear();
        logger->error("{}", infernix::product::format_pretty_text(error.what()));
        return 1;
    }
}
