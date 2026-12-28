// infernix-certify: the IQS-2 measurement tool (docs/maintainer/model-quality.md §6). One reference pass per
// window serves every arm: the reference scores each window's positions once (the lossless route, the
// design reference or the noise twin), a prefill arm scores the same windows on a shipped route, and a
// decode arm forces each window's continuation through the decode path at the set's decode starts, every
// forced step observing the reference's top tokens at that position. Arms write one row per position
// (KL over the reference's top tokens plus one bucket for the rest, top-1 flip, NLL change), which
// tools/quality/iqs.py turns into bounds and verdicts.
//
//   infernix-certify reference <artifact> --corpus M --set S --out REF [--design --kv-dtype K]
//                    [--noise-seed N [--noise-units LIST] [--noise-scale S]] [--windows i,j,...]
//                    [--logits-dtype fp32|bf16] (the head's exact sums correctly rounded to it; default fp32)
//   infernix-certify verify    <artifact> --reference REF [--windows i,j,...]
//   infernix-certify capture   <artifact> --corpus M --set S --out PREFIX --windows i,j [--tokens N] [--every K]
//   infernix-certify mask      <artifact> --corpus M --set S --out FILE.json
//   infernix-certify prefill   <artifact> --corpus M --set S --reference REF --out PREFIX [route options]
//   infernix-certify decode    <artifact> --corpus M --set S --reference REF --out PREFIX [route options]
//                    [--windows i,j,...]
//   --reference may repeat: a reference written in parts (reference --windows), each window in one part. Every
//   command scores the windows --windows selects (all by default) and needs those windows in the reference.
//                    [--concurrency N] [--spec mtp|dflash|dflash2] [--draft-tokens N|auto]
//                    [--lm-head-draft|--no-lm-head-draft]
//                    [--ngram-draft-tokens N|auto] [--draft-tree-nodes auto|LIST] [--draft-model FILE]
//                    [--prefix-reuse [--warm-tokens N]] [--kv-tokens N]
//   route options: [--reproducible] [--fast-path NAME]... [--no-fast-path NAME]... [--kv-dtype K] [--logits-dtype fp32|bf16]
//   Nano: [--weights dense8|mixed8|exact] [--design --reference-experts mxfp8|bf16]; Qwen4-35B-A3B: [--weights dense8|exact]
//                  [--prefill-chunk N] [--ngram-volume FILE] [--expert-a4-activations] [--a16-activations]
//                  [--a8-activations]
//
// llama.cpp's KL-divergence measurement (llama_kld.h): the same exact reference as llama-perplexity's
// `_logits_` base file, which llama-perplexity --kl-divergence scores llama.cpp against, and arms that score
// Infernix against it with llama.cpp's own definitions and summary.
//   infernix-certify reference <artifact> --format llama-kld --out FILE (--text F [--context N] [--chunks N] |
//                    --tokens-from BASE) [--design --kv-dtype K] [--logits-dtype fp32|bf16]
//   infernix-certify prefill   <artifact> --llama-base FILE --out PREFIX [route options | --lossless [--noise-seed N]]
//   infernix-certify decode    <artifact> --llama-base FILE --out PREFIX [route options] [--concurrency N] [--spec ...]
//                    [--no-cuda-graph] [--observed-only] [--round-logits bf16 [--softcap C]]
//   infernix-certify llama-compare --llama-base FILE --logits OTHER --out PREFIX
//   infernix-certify llama-rows --llama-base FILE --rows ROWS|- --out PREFIX [--label TEXT] [--chunks N]
//                    [--round-logits bf16 [--softcap C]] [--stride S]
//   --softcap C: the BF16 rounding at a softcapped model's own point, the head's sums before the cap
//   (llama::round_to_bf16_under_softcap; Inkling 2's cap is 30). --stride S: the rows hold every S-th scored
//   position of a chunk (n_ctx/2, n_ctx/2 + S, ...) and only those are scored (an engine that can give a row only
//   one request at a time, e.g. a first token after a cold prefill).
//   [--threads N]: the CPU threads of the per-row arithmetic (default half the hardware threads).
//   --text is tokenized whole and cut into --context-token chunks (default 512; the first --chunks N, default
//   every whole chunk), as llama-perplexity cuts its -f file; an arm's --chunks N scores the base's first N; --tokens-from takes another base file's
//   tokens (llama.cpp's tokenization). prefill scores each chunk in one pass (the prompt path, llama-perplexity
//   -b n_ctx); decode prefills each chunk's first half and forces the rest through the decode path, one request
//   per chunk (Basalt's ppl_gate protocol). llama-compare scores a base file llama-perplexity saved of its own
//   logits; llama-rows scores another engine's logits rows (binary32, the base's rows in order), as an adapter in
//   tools/quality/engines streams them. Every arm writes PREFIX.positions.csv, PREFIX.summary.txt
//   (llama-perplexity's summary) and PREFIX.json.

#include "infernix_build_id.h"
#include "artifact/reader.h"
#include "distribution.h"
#include "output_paths.h"
#include "iqs_corpus.h"
#include "llama_kld.h"
#include "infernix/engine.h"
#include "infernix/model_kinds.h"
#include "product/logits_options.h"
#include "product/speculative_options.h"
#include "product/weights_options.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <array>
#include <atomic>
#include <charconv>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <exception>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <iterator>
#include <optional>
#include <span>
#include <regex>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>
#include <vector>

#ifdef _WIN32
#include <fcntl.h>
#include <io.h>
#endif

namespace {

using infernix::TokenId;
using nlohmann::json;
namespace perplexity = infernix::perplexity;
namespace certify    = infernix::certify;
namespace llama      = infernix::certify::llama;

// IQS-2 metrics: KL over the reference's 256 most probable tokens plus one bucket for the rest, in
// prefill (scoring candidates) and decode (observed tokens).
constexpr std::uint32_t kTop = 256;
static_assert(kTop <= infernix::kMaximumScoreTopTokens && kTop <= infernix::kMaximumObservedTokens);

// Top-1 agreement in every arm: the evaluated distribution's most probable token is the reference's, or the
// reference's ties it at the top. Selection breaks an exact tie by token id, which says nothing about the two
// distributions (BF16 logits make ties common); the decode arm sees only log-probabilities and so compares them.
bool top1_agrees(infernix::TokenId evaluated_top, infernix::TokenId reference_top, float evaluated_logprob_of_reference_top,
                 float evaluated_top_logprob) noexcept {
    return evaluated_top == reference_top || evaluated_logprob_of_reference_top >= evaluated_top_logprob;
}

struct Options {
    std::string command;
    std::string artifact;
    std::filesystem::path corpus;
    std::string set = "main";
    std::filesystem::path out;
    std::vector<std::filesystem::path> references; // one reference, possibly in parts (windows split between files)
    bool lossless              = false; // prefill: score on the exact route (lossless, --design, --noise-seed)
    bool design                = false;
    std::uint64_t noise_seed   = 0;
    std::uint32_t noise_units  = 0x1FFU; // the operation groups the noise applies to (ops::LosslessNoiseUnit): all
    float noise_scale          = 1.0F;  // its strength
    bool noise_units_named     = false; // --noise-units given (verify of a reference that lacks the units)
    bool noise_scale_named     = false; // --noise-scale given (verify of a reference that lacks the scale)
    std::string kv             = "bf16";
    bool kv_explicit           = false;
    infernix::DenseWeights weights = infernix::DenseWeights::Automatic;
    std::optional<infernix::Mistral5ReferenceExperts> reference_experts;
    std::string logits         = "fp32"; // --logits-dtype, every route and reference
    bool reproducible          = false;
    std::vector<infernix::FastPath> candidates, exclusions; // --fast-path, --no-fast-path
    std::optional<std::uint32_t> prefill_chunk;
    std::uint32_t concurrency  = 1;
    // Decode: the speculative options as infernix-serve parses them (no --spec: none).
    infernix::SpeculativeOptions speculative;
    bool prefix_reuse          = false;
    std::uint32_t warm_tokens  = 200;
    std::uint32_t kv_tokens    = 0;
    std::string ngram_volume;
    bool expert_a4_activations = false;
    bool a16_activations       = false; // --a16-activations (EngineOptions::expert_a16_activations)
    bool a8_activations        = false; // --a8-activations (EngineOptions::a8_activations)
    std::vector<std::uint32_t> windows;
    std::uint32_t capture_tokens = 512;
    std::uint32_t capture_every  = 16;
    // llama.cpp's KL-divergence format: reference --format llama-kld, the arms' --llama-base, llama-compare.
    std::string format = "iqs";
    std::filesystem::path text;
    std::filesystem::path tokens_from;
    std::uint32_t context = 512;
    std::uint32_t chunks  = 0; // the reference's chunks, or the first chunks an arm scores; 0: all
    std::filesystem::path llama_base;
    std::filesystem::path logits_file;
    // llama-rows: another engine's logits (--rows FILE, or - for standard input) and what produced them (--label).
    std::filesystem::path rows_file;
    std::string label;
    // --round-logits bf16 (prefill, decode and llama-rows): every evaluated logit rounded to nearest-even BF16 before
    // it is scored, so engines whose logits are FP32 and BF16 are compared at one precision.
    bool round_logits = false;
    // --softcap C with --round-logits bf16: the rounding at a softcapped model's point (0: after every operation).
    double softcap = 0.0;
    // llama-rows --stride S: the rows hold every S-th scored position of a chunk.
    std::uint32_t stride = 1;
    // The llama-kld decode arm: observe 255 tokens and a bucket instead of capturing whole rows, and run
    // without CUDA graphs (the Qwen3.5 family's row capture needs eager rounds).
    bool observed_only = false;
    bool no_cuda_graph = false;
    // The llama-kld arms' CPU threads for the per-row arithmetic (default: half the hardware threads).
    std::uint32_t threads = std::max(1U, std::thread::hardware_concurrency() / 2);
};

template <class Integer>
Integer parse_integer(std::string_view text, const char* label) {
    Integer value{};
    const auto [end, error] = std::from_chars(text.data(), text.data() + text.size(), value);
    if (error != std::errc{} || end != text.data() + text.size()) {
        throw std::invalid_argument(std::string("invalid ") + label + ": " + std::string(text));
    }
    return value;
}

// A comma-separated list of the noise twin's operation groups (ops::LosslessNoiseUnit): elementwise, attention,
// flash, deltarule, moe, rope, linear, gguf, inkling2; "all".
std::uint32_t parse_noise_units(std::string_view list) {
    std::uint32_t mask = 0;
    while (!list.empty()) {
        const std::size_t comma = list.find(',');
        const std::string_view name = list.substr(0, comma);
        if (name == "all") { mask |= 0x1FFU; }
        else if (name == "elementwise") { mask |= 1U << 0; }
        else if (name == "attention") { mask |= 1U << 1; }
        else if (name == "flash") { mask |= 1U << 2; }
        else if (name == "deltarule") { mask |= 1U << 3; }
        else if (name == "moe") { mask |= 1U << 4; }
        else if (name == "rope") { mask |= 1U << 5; }
        else if (name == "linear") { mask |= 1U << 6; }
        else if (name == "gguf") { mask |= 1U << 7; }
        else if (name == "inkling2") { mask |= 1U << 8; }
        else { throw std::invalid_argument("--noise-units: unknown group " + std::string(name)); }
        list = comma == std::string_view::npos ? std::string_view{} : list.substr(comma + 1);
    }
    return mask;
}

std::vector<std::uint32_t> parse_list(std::string_view list) {
    std::vector<std::uint32_t> out;
    while (!list.empty()) {
        const std::size_t comma = list.find(',');
        out.push_back(parse_integer<std::uint32_t>(list.substr(0, comma), "window"));
        list = comma == std::string_view::npos ? std::string_view{} : list.substr(comma + 1);
    }
    return out;
}

Options parse(int argc, char** argv) {
    if (argc < 3) {
        throw std::invalid_argument("usage: infernix-certify reference|verify|prefill|decode|capture|mask <artifact> ... | "
                                    "llama-compare ... | llama-rows ...");
    }
    Options out{.command = argv[1]};
    // llama-compare and llama-rows read files and run no engine.
    const bool artifact = out.command != "llama-compare" && out.command != "llama-rows";
    if (artifact) { out.artifact = argv[2]; }
    for (int i = artifact ? 3 : 2; i < argc; ++i) {
        const std::string_view option = argv[i];
        const auto value              = [&]() -> std::string_view {
            if (++i >= argc) { throw std::invalid_argument(std::string(option) + " needs a value"); }
            return argv[i];
        };
        if (option == "--corpus") {
            out.corpus = std::string(value());
        } else if (option == "--set") {
            out.set = value();
        } else if (option == "--out") {
            out.out = std::string(value());
        } else if (option == "--reference") {
            out.references.emplace_back(std::string(value()));
        } else if (option == "--lossless") {
            out.lossless = true;
        } else if (option == "--design") {
            out.design = true;
        } else if (option == "--noise-seed") {
            out.noise_seed = parse_integer<std::uint64_t>(value(), "noise seed");
        } else if (option == "--noise-units") {
            out.noise_units       = parse_noise_units(value());
            out.noise_units_named = true;
        } else if (option == "--noise-scale") {
            out.noise_scale       = std::stof(std::string(value()));
            out.noise_scale_named = true;
        } else if (option == "--kv-dtype") {
            out.kv = value();
            out.kv_explicit = true;
        } else if (option == "--weights") {
            out.weights = infernix::product::parse_dense_weights(value());
        } else if (option == "--reference-experts") {
            out.reference_experts = infernix::product::parse_mistral5_reference_experts(value());
        } else if (option == "--logits-dtype") {
            out.logits = std::string(value());
            (void)infernix::product::parse_logits_dtype(out.logits);
        } else if (option == "--reproducible") {
            out.reproducible = true;
        } else if (option == "--fast-path" || option == "--no-fast-path") {
            const std::string_view name = value();
            const std::optional<infernix::FastPath> path = infernix::parse_fast_path(name);
            if (!path) { throw std::invalid_argument("unknown fast path " + std::string(name)); }
            (option == "--fast-path" ? out.candidates : out.exclusions).push_back(*path);
        } else if (option == "--prefill-chunk") {
            out.prefill_chunk = parse_integer<std::uint32_t>(value(), "prefill chunk");
        } else if (option == "--concurrency") {
            out.concurrency = parse_integer<std::uint32_t>(value(), "concurrency");
        } else if (option == "--spec") {
            out.speculative.backend = infernix::product::parse_speculative_backend(value());
        } else if (option == "--draft-tokens") {
            infernix::product::apply_draft_tokens(out.speculative, value());
        } else if (option == "--ngram-draft-tokens") {
            infernix::product::apply_ngram_draft_tokens(out.speculative, value());
        } else if (option == "--draft-tree-nodes") {
            infernix::product::apply_draft_tree_nodes(out.speculative, value());
        } else if (option == "--draft-model") {
            out.speculative.draft_model = std::filesystem::path(std::string(value()));
        } else if (option == "--lm-head-draft" || option == "--no-lm-head-draft") {
            if (out.speculative.proposal_head != infernix::ProposalHead::Auto) {
                throw std::invalid_argument("select one draft head");
            }
            out.speculative.proposal_head = option == "--lm-head-draft" ? infernix::ProposalHead::Optimized
                                                                        : infernix::ProposalHead::Full;
        } else if (option == "--prefix-reuse") {
            out.prefix_reuse = true;
        } else if (option == "--warm-tokens") {
            out.warm_tokens = parse_integer<std::uint32_t>(value(), "warm tokens");
        } else if (option == "--kv-tokens") {
            out.kv_tokens = parse_integer<std::uint32_t>(value(), "KV tokens");
        } else if (option == "--ngram-volume") {
            out.ngram_volume = value();
        } else if (option == "--expert-a4-activations") {
            out.expert_a4_activations = true;
        } else if (option == "--a16-activations") {
            out.a16_activations = true;
        } else if (option == "--a8-activations") {
            out.a8_activations = true;
        } else if (option == "--windows") {
            out.windows = parse_list(value());
        } else if (option == "--tokens") {
            out.capture_tokens = parse_integer<std::uint32_t>(value(), "tokens");
        } else if (option == "--every") {
            out.capture_every = parse_integer<std::uint32_t>(value(), "every");
        } else if (option == "--format") {
            out.format = value();
            if (out.format != "iqs" && out.format != "llama-kld") { throw std::invalid_argument("--format takes iqs or llama-kld"); }
        } else if (option == "--text") {
            out.text = std::string(value());
        } else if (option == "--tokens-from") {
            out.tokens_from = std::string(value());
        } else if (option == "--context") {
            out.context = parse_integer<std::uint32_t>(value(), "context");
        } else if (option == "--chunks") {
            out.chunks = parse_integer<std::uint32_t>(value(), "chunks");
        } else if (option == "--llama-base") {
            out.llama_base = std::string(value());
        } else if (option == "--logits") {
            out.logits_file = std::string(value());
        } else if (option == "--rows") {
            out.rows_file = std::string(value());
        } else if (option == "--label") {
            out.label = std::string(value());
        } else if (option == "--observed-only") {
            out.observed_only = true;
        } else if (option == "--no-cuda-graph") {
            out.no_cuda_graph = true;
        } else if (option == "--round-logits") {
            const std::string_view to = value();
            if (to != "bf16" && to != "none") { throw std::invalid_argument("--round-logits takes bf16 or none"); }
            out.round_logits = to == "bf16";
        } else if (option == "--softcap") {
            out.softcap = std::stod(std::string(value()));
            if (!(out.softcap > 0.0) || !std::isfinite(out.softcap)) { throw std::invalid_argument("--softcap takes a positive cap"); }
        } else if (option == "--stride") {
            out.stride = parse_integer<std::uint32_t>(value(), "stride");
            if (out.stride == 0) { throw std::invalid_argument("--stride must be positive"); }
        } else if (option == "--threads") {
            out.threads = std::max(1U, parse_integer<std::uint32_t>(value(), "threads"));
        } else {
            throw std::invalid_argument("unknown option " + std::string(option));
        }
    }
    if (out.concurrency == 0 || out.concurrency > 8) { throw std::invalid_argument("--concurrency must be 1..8"); }
    if (out.softcap > 0.0 && !out.round_logits) { throw std::invalid_argument("--softcap needs --round-logits bf16"); }
    if (out.stride != 1 && out.command != "llama-rows") { throw std::invalid_argument("--stride is llama-rows' option"); }
    if ((out.weights != infernix::DenseWeights::Automatic || out.reference_experts) &&
        out.command != "reference" && out.command != "prefill" && out.command != "decode") {
        throw std::invalid_argument("--weights and --reference-experts belong to reference, prefill or decode");
    }
    if (out.reference_experts && (!out.design || out.command == "decode")) {
        throw std::invalid_argument("--reference-experts requires --design on reference or lossless prefill");
    }
    return out;
}

infernix::KvCacheStorage kv_storage(std::string_view name) {
    if (name == "bf16") { return infernix::KvCacheStorage::BFloat16; }
    if (name == "int8") { return infernix::KvCacheStorage::Int8Group64; }
    if (name == "fp8") { return infernix::KvCacheStorage::Fp8E4M3Row256; }
    if (name == "fp8-blocked") { return infernix::KvCacheStorage::Fp8Blocked; }
    if (name == "nvfp4") { return infernix::KvCacheStorage::Nvfp4Group16; }
    if (name == "k8v4") { return infernix::KvCacheStorage::Fp8KeyNvfp4Value; }
    if (name == "k4v2") { return infernix::KvCacheStorage::Q4KeyVq2Value; }
    if (name == "bf16p") { return infernix::KvCacheStorage::Bf16Packed; }
    throw std::invalid_argument("--kv-dtype must be bf16, bf16p, int8, fp8, fp8-blocked, nvfp4, k8v4 or k4v2");
}

std::string artifact_path(const std::string& artifact) {
    return std::filesystem::absolute(artifact).lexically_normal().string();
}

std::string hex(std::uint64_t value) {
    std::ostringstream out;
    out << std::hex << std::setw(16) << std::setfill('0') << value;
    return out.str();
}

double seconds_since(std::chrono::steady_clock::time_point begin) {
    return std::chrono::duration<double>(std::chrono::steady_clock::now() - begin).count();
}

// Written beside the final name and renamed over it once flushed and closed without error: a write that fails late
// (the implicit close flushes the last buffer) leaves no truncated manifest under the final name and is no success.
void write_json(const std::filesystem::path& path, const json& value) {
    std::filesystem::path staging = path;
    staging += ".tmp";
    try {
        {
            std::ofstream out(staging);
            if (!out) { throw std::runtime_error("cannot write " + path.string()); }
            out << value.dump(2) << '\n';
            out.flush();
            if (!out) { throw std::runtime_error("cannot write " + path.string()); }
            out.close();
            if (out.fail()) { throw std::runtime_error("cannot write " + path.string()); }
        }
        std::filesystem::rename(staging, path);
    } catch (...) {
        std::error_code ignored;
        std::filesystem::remove(staging, ignored);
        throw;
    }
}

json read_json(const std::filesystem::path& path) {
    std::ifstream in(path);
    if (!in) { throw std::runtime_error("cannot read " + path.string()); }
    return json::parse(in);
}

// The files a command writes from --out, by suffix ("" is --out itself), checked against every input and against each
// other before the command creates any (RX-72: reference --out naming a --reference part truncated it on opening),
// each with the staging file it may be written through, which is truncated on opening too (IC-D427).
void refuse_output_collisions(const Options& options, std::initializer_list<const char*> suffixes,
                              const certify::Corpus* corpus = nullptr) {
    std::vector<perplexity::NamedPath> outputs;
    for (const char* suffix : suffixes) {
        const std::string role =
            std::string("--out") + (*suffix != '\0' ? std::string(" (") + suffix + ")" : std::string());
        const std::filesystem::path path =
            options.out.empty() ? std::filesystem::path{} : std::filesystem::path(options.out.string() + suffix);
        outputs.push_back({role, path});
        if (path.empty()) { continue; }
        // `.partial`: the llama.cpp arms' rows and summary; `.tmp`: a JSON file (write_json) or a reference.
        const std::string_view extension(suffix);
        const bool partial = extension.ends_with(".csv") || extension.ends_with(".txt");
        outputs.push_back({"the staging file of " + role,
                           std::filesystem::path(path.string() + (partial ? ".partial" : ".tmp"))});
    }
    std::vector<perplexity::NamedPath> inputs{{"the artifact", std::filesystem::path(options.artifact)},
                                              {"--corpus", options.corpus},
                                              {"--text", options.text},
                                              {"--tokens-from", options.tokens_from},
                                              {"--llama-base", options.llama_base},
                                              {"--logits", options.logits_file},
                                              {"--rows", options.rows_file == "-" ? std::filesystem::path{} : options.rows_file},
                                              {"--draft-model", std::filesystem::path(options.speculative.draft_model)},
                                              {"--ngram-volume", std::filesystem::path(options.ngram_volume)}};
    for (const std::filesystem::path& part : options.references) {
        inputs.push_back({"--reference", part});
        inputs.push_back({"--reference's metadata", std::filesystem::path(part.string() + ".json")});
    }
    // What the load reads without naming it: the artifact's other parts and its n-gram sidecar.
    for (perplexity::NamedPath& file : perplexity::load_inputs(std::filesystem::path(options.artifact))) {
        inputs.push_back(std::move(file));
    }
    // The set's documents, which the manifest names: an output over one would destroy corpus text after it was read.
    if (corpus != nullptr) {
        for (const certify::CorpusDocument& document : corpus->set.documents) {
            inputs.push_back({"the corpus document " + document.id, document.path});
        }
    }
    perplexity::refuse_output_collisions(outputs, inputs);
}

// The same artifact can materialize three different sets of operands.
// Bind the effective selection, including automatic defaults, to every
// part and arm. A verifier restores this before loading its Engine.
bool is_nano(const infernix::LoadSummary& load) {
    return load.architecture == infernix::model_kind(infernix::OptionModel::Mistral5).architecture;
}

json nano_settings(const infernix::Engine& engine, const infernix::LoadSummary& load) {
    const auto& options = engine.options();
    const auto& converted = load.weights_converted_at_load;
    if (!converted) { return nullptr; }
    json result = {{"weights", converted->weight_set}};
    if (options.mistral5_reference_experts) {
        result["reference_experts"] = options.mistral5_reference_experts ==
            infernix::Mistral5ReferenceExperts::Bf16 ? "bf16" : "mxfp8";
    }
    return result;
}

std::string effective_kv(const Options& options, const infernix::Engine& engine) {
    if (engine.options().kv_cache == infernix::KvCacheStorage::Fp8Blocked) { return "fp8-blocked"; }
    return options.kv;
}

json load_json(const infernix::Engine& engine) {
    const infernix::LoadSummary load = engine.load_summary();
    json result{{"architecture", load.architecture},
                {"model_name", load.model_name},
                {"prefill_signature", load.prefill_signature},
                {"fast_paths", load.fast_paths},
                {"fast_path_configuration", load.fast_path_configuration},
                {"fast_paths_applicable", load.fast_paths_applicable},
                {"request_invariant", load.request_invariant},
                {"load_seconds", load.load_seconds}};
    if (is_nano(load)) {
        result["mistral5"] = nano_settings(engine, load);
    } else if (load.weights_converted_at_load) {
        result["weights"] = load.weights_converted_at_load->weight_set;
    }
    return result;
}

infernix::SpeculativeOptions decode_speculation(const Options& options) {
    auto spec = options.speculative;
    if (spec.backend == infernix::SpeculativeBackend::None || spec.proposal_head != infernix::ProposalHead::Auto) {
        return spec;
    }
    // Nano's automatic head depends on depth, weight profile and
    // the optional ranking. Leave that decision with its Engine.
    // Muse Glimmer's drafter has one head, which its Engine takes under Auto alone.
    // Keep the existing optimized-head policy for the other arms.
    const infernix::artifact::Reader reader{std::filesystem::path(artifact_path(options.artifact))};
    const std::string model = reader.directory().component("text").config.value("model_type", "");
    if (model == "muse_glimmer_text" || (spec.backend == infernix::SpeculativeBackend::Mtp && model == "mistral_large5")) { return spec; }
    spec.proposal_head = infernix::ProposalHead::Optimized;
    return spec;
}

// What the Engine decoded with, beside the requested --spec and --draft-model (RX-1343): `--spec auto` starts plain,
// DSpark or DFlash2 by what the artifact bundles and lies beside it, and the Engine's resolved options say which. The
// round and token counters show the drafter drafted.
void record_effective_speculation(json& meta, const infernix::Engine& engine, const infernix::RuntimeStats& stats) {
    const infernix::SpeculativeOptions& effective = engine.options().speculative;
    meta["effective_spec"]        = infernix::product::speculative_backend_name(effective.backend);
    if (effective.backend != infernix::SpeculativeBackend::None) {
        meta["effective_draft_head"] = effective.proposal_head == infernix::ProposalHead::Optimized ? "optimized" : "full";
        meta["draft_head_screen"] = engine.load_summary().draft_head_screen;
    }
    meta["effective_draft_model"] = effective.draft_model.string();
    meta["speculative_rounds"]    = stats.speculative_rounds;
    meta["speculative_draft_tokens"]    = stats.speculative_draft_tokens;
    meta["speculative_accepted_tokens"] = stats.speculative_accepted_tokens;
}

json provenance(const Options& options, const certify::Corpus* corpus) {
    json out{{"tool", "infernix-certify"}, {"command", options.command}};
    if (!options.artifact.empty()) { out["artifact"] = artifact_path(options.artifact); }
#ifdef INFERNIX_BUILD_ID
    out["build"] = INFERNIX_BUILD_ID;
#endif
    if (corpus != nullptr) {
        out["corpus"] = {{"id", corpus->corpus_id},
                         {"manifest", corpus->manifest.string()},
                         {"content_hash", hex(corpus->content_hash)},
                         {"set", corpus->set.name},
                         {"window_tokens", corpus->set.window_tokens}};
    }
    return out;
}

// llama::compare_logits, its refusals naming the row (candidates RX-179, RX-180: a row rounded past BF16's largest,
// or one whose offset leaves FP32 no room for its normalization).
llama::Position compare_row(std::span<const float> row, std::span<const std::uint16_t> base, TokenId target,
                            std::size_t chunk, std::size_t row_index) {
    try {
        return llama::compare_logits(row, base, target);
    } catch (const std::invalid_argument& error) {
        throw std::runtime_error("chunk " + std::to_string(chunk) + " row " + std::to_string(row_index) + ": " +
                                 error.what());
    }
}

// An evaluated row at the comparison's logits precision (--round-logits, --softcap), and the record of it.
void round_row(const Options& options, std::span<float> row) noexcept {
    if (!options.round_logits) { return; }
    if (options.softcap > 0.0) {
        llama::round_to_bf16_under_softcap(row, options.softcap);
    } else {
        llama::round_to_bf16(row);
    }
}

std::string rounding_label(const Options& options) {
    if (!options.round_logits) { return "none"; }
    if (options.softcap > 0.0) {
        std::ostringstream text;
        text << "bf16 under softcap " << options.softcap;
        return text.str();
    }
    return "bf16";
}

// A route's options shared by the arms.
void apply_route(const Options& options, infernix::EngineOptions& engine_options) {
    engine_options.artifact_path         = options.artifact;
    engine_options.kv_cache              = kv_storage(options.kv);
    engine_options.dense_weights         = options.weights;
    engine_options.logits_dtype          = infernix::product::parse_logits_dtype(options.logits);
    engine_options.fast_paths            = !options.reproducible;
    engine_options.fast_path_candidates  = options.candidates;
    engine_options.fast_path_exclusions  = options.exclusions;
    engine_options.expert_a4_activations = options.expert_a4_activations;
    engine_options.expert_a16_activations = options.a16_activations;
    engine_options.a8_activations        = options.a8_activations;
    if (options.prefill_chunk) { engine_options.prefill_chunk = *options.prefill_chunk; }
    if (!options.ngram_volume.empty()) { engine_options.ngram_volume_path = options.ngram_volume; }
}

bool selected(const Options& options, std::uint32_t window);

// The files of an artifact as the Engine opens them: the entry and every continuation file its directory declares
// (RX-1089), not names guessed from a pattern.
std::vector<std::filesystem::path> artifact_files(const std::string& artifact) {
    const infernix::artifact::Reader reader{std::filesystem::path(artifact_path(artifact))};
    std::vector<std::filesystem::path> out;
    for (std::size_t file = 0; file < reader.directory().files.size(); ++file) { out.push_back(reader.file_path(file)); }
    return out;
}

// What a reference was computed from and how (candidates RX-174, RX-175): the artifact's files by name, size and
// modification time (a file replaced under its name is another model; one moved or copied to another folder keeps
// all three) and every setting of the reference Engine that changes its bits. Every part of a reference records it,
// and a reference's parts must agree on it.
json file_identity(const std::filesystem::path& file) {
    return json{{"name", file.filename().string()},
                {"bytes", std::filesystem::file_size(file)},
                {"modified", std::filesystem::last_write_time(file).time_since_epoch().count()}};
}

// The n-gram volume the Engine reads for these options (candidates DR-788): --ngram-volume, else the artifact's own
// sidecar `<artifact>.ngram` when one is there (a Qwen4 artifact's, which the Engine reads by default:
// models::qwen4::default_ngram_volume); empty: none.
std::filesystem::path effective_ngram_volume(const Options& options) {
    if (!options.ngram_volume.empty()) { return std::filesystem::path(options.ngram_volume); }
    std::filesystem::path sidecar = std::filesystem::path(options.artifact);
    sidecar += ".ngram";
    std::error_code error;
    return std::filesystem::is_regular_file(sidecar, error) ? sidecar : std::filesystem::path();
}

// The files this run evaluates (`files` in every stored item's metadata): the artifact's and the n-gram volume the
// Engine reads with it, null for none.
json evaluated_files(const Options& options) {
    json artifact = json::array();
    for (const std::filesystem::path& file : artifact_files(options.artifact)) { artifact.push_back(file_identity(file)); }
    const std::filesystem::path volume = effective_ngram_volume(options);
    return json{{"artifact", std::move(artifact)},
                {"ngram_volume", volume.empty() ? json(nullptr) : file_identity(volume)}};
}

// An identity as parts compare it: a part written before identities named the n-gram volume has no
// "ngram_volume", which is the same as one recording none (null).
json comparable_identity(json identity) {
    if (identity.is_object() && identity.contains("ngram_volume") && identity.at("ngram_volume").is_null()) {
        identity.erase("ngram_volume");
    }
    return identity;
}

json reference_identity(const Options& options, const infernix::Engine& engine) {
    const auto load = engine.load_summary();
    const json files = evaluated_files(options);
    json identity{{"artifact", files.at("artifact")},
                // The n-gram volume the reference was scored with: --ngram-volume or the artifact's own sidecar
                // (effective_ngram_volume); null: none.
                {"ngram_volume", files.at("ngram_volume")},
                {"route", options.design ? "design" : "lossless"},
                {"kv_dtype", options.design ? effective_kv(options, engine) : std::string("bf16")},
                {"logits_dtype", options.logits},
                {"noise_seed", options.noise_seed},
                {"noise_units", options.noise_units},
                {"noise_scale", options.noise_scale},
                {"expert_a4_activations", options.expert_a4_activations},
                {"prefill_signature", load.prefill_signature}};
    if (is_nano(load)) { identity["mistral5"] = nano_settings(engine, load); }
    return identity;
}

// The fields every reference's metadata has recorded, also those written before the identity was.
json recorded_settings(const json& meta) {
    return json{{"artifact", std::filesystem::path(meta.value("artifact", std::string())).filename().string()},
                {"route", meta.at("route")},
                {"kv_dtype", meta.at("kv_dtype")},
                {"mistral5", meta.value("load", json::object()).value("mistral5", json(nullptr))},
                {"logits_dtype", meta.value("logits_dtype", std::string("fp32"))},
                {"noise_seed", meta.at("noise_seed")},
                {"expert_a4_activations", meta.value("expert_a4_activations", false)},
                {"prefill_signature", meta.contains("load") ? meta.at("load").value("prefill_signature", std::string())
                                                             : std::string()}};
}

// Every part's metadata, checked to describe one reference: the recorded settings agree, and so do the identities
// where every part has one. Parts written before identities were recorded are checked on their settings alone, and
// that is said.
std::vector<json> reference_metadata(const Options& options) {
    std::vector<json> metas;
    for (const std::filesystem::path& path : options.references) {
        metas.push_back(read_json(std::filesystem::path(path.string() + ".json")));
        const auto& meta = metas.back();
        const auto load = meta.value("load", json::object());
        const auto identity = meta.value("identity", json::object());
        const auto nano = load.value("mistral5", json(nullptr));
        if (nano != identity.value("mistral5", json(nullptr)) ||
            (!nano.is_null() && (identity.at("kv_dtype") != meta.at("kv_dtype") ||
                                 identity.at("route") != meta.at("route") ||
                                 nano.contains("reference_experts") != (meta.at("route") == "design")))) {
            throw std::invalid_argument("Mistral 5 reference settings disagree with the recorded identity");
        }
    }
    for (std::size_t i = 0; i < metas.size(); ++i) {
        if (recorded_settings(metas[i]) != recorded_settings(metas.front())) {
            throw std::runtime_error("reference parts " + options.references.front().string() + " and " +
                                     options.references[i].string() + " were written from different artifacts or "
                                     "settings: " + recorded_settings(metas.front()).dump() + " against " +
                                     recorded_settings(metas[i]).dump());
        }
    }
    // A part written before identities were recorded does not exempt the others: every part that has one is compared
    // with the first that has one.
    std::size_t first_identified = metas.size();
    bool identified              = true;
    for (std::size_t i = 0; i < metas.size(); ++i) {
        if (!metas[i].contains("identity")) {
            identified = false;
            continue;
        }
        if (first_identified == metas.size()) {
            first_identified = i;
        } else if (comparable_identity(metas[i].at("identity")) !=
                   comparable_identity(metas[first_identified].at("identity"))) {
            throw std::runtime_error("reference parts " + options.references[first_identified].string() + " and " +
                                     options.references[i].string() + " were written from different artifact files "
                                     "or settings: " + metas[first_identified].at("identity").dump() + " against " +
                                     metas[i].at("identity").dump());
        }
    }
    if (!identified && metas.size() > 1) {
        std::cerr << "note: reference parts without a recorded identity (written before 2026-12-14): their parts "
                     "agree on artifact file name, route, KV and logits types, noise seed and prefill signature; "
                     "artifact file sizes and noise units and scale are not recorded for them (provenance incomplete)\n";
    }
    return metas;
}

// A reference judges the artifact it was made from: one converted again under the same name, or another file, has
// other exact logits, and an arm scored against the old ones measures the difference of the two artifacts. Parts
// without a recorded identity cannot be checked (reference_metadata says so); one written before the volume was
// recorded is checked on its artifact.
void require_same_files(const Options& options, const std::vector<json>& metas) {
    const json files = evaluated_files(options);
    for (std::size_t i = 0; i < metas.size(); ++i) {
        if (!metas[i].contains("identity")) { continue; }
        const json& identity = metas[i].at("identity");
        for (const char* key : {"artifact", "ngram_volume"}) {
            if (identity.contains(key) && identity.at(key) != files.at(key)) {
                throw std::invalid_argument("reference " + options.references[i].string() + " was made from other " +
                                            (std::string_view(key) == "artifact" ? "artifact files" : "n-gram volume files") +
                                            " than this run's (name, size, modification time): " + identity.at(key).dump() +
                                            " against " + files.at(key).dump() + "; write the reference again");
            }
        }
    }
}

// The stored windows of a reference, which may be in parts (each file holds the windows it was written with,
// e.g. a corpus layer added later): indexed like `windows`, filled for the windows this run selects. Every
// stored window must carry the tokens this corpus gives it, and every selected window must be in one part.
// The engine's vocabulary fingerprint, which a top-token reference's ids are read under (RX-1255).
std::string engine_vocabulary(const infernix::Engine& engine) {
    return perplexity::vocabulary_fingerprint(engine.model_metadata().vocab_size, [&](TokenId id) {
        return engine.detokenize_bytes(std::span<const TokenId>(&id, 1));
    });
}

std::vector<perplexity::ReferenceWindow> read_reference(const Options& options, const certify::Corpus& corpus,
                                                        const std::vector<certify::Window>& windows,
                                                        const std::string& vocabulary, json* nano_baseline = nullptr) {
    std::vector<perplexity::ReferenceWindow> out(windows.size());
    std::vector<bool> found(windows.size(), false);
    const auto metas = reference_metadata(options);
    require_same_files(options, metas);
    if (nano_baseline && !metas.empty() && metas.front().contains("identity") &&
        metas.front().at("identity").contains("mistral5")) {
        // Preserve the operands this arm saw even if a path is reused later.
        *nano_baseline = metas.front().at("identity");
    }
    for (const std::filesystem::path& path : options.references) {
        perplexity::ReferenceReader reader(path);
        const perplexity::ReferenceHeader& header = reader.header();
        if (header.corpus_id != corpus.corpus_id || header.mode != corpus.set.name ||
            header.context != corpus.set.window_tokens || header.top_k != kTop) {
            throw std::runtime_error(path.string() + " is a reference for corpus " + header.corpus_id + " set " +
                                     header.mode + ", not this corpus set");
        }
        if (header.vocabulary != vocabulary) {
            throw std::runtime_error(path.string() + " was recorded with another vocabulary (fingerprint " +
                                     header.vocabulary + ", this model's " + vocabulary +
                                     "): its token ids name other tokens here");
        }
        while (std::optional<perplexity::ReferenceWindow> ref = reader.try_next()) {
            if (ref->stream_index >= windows.size()) {
                throw std::runtime_error(path.string() + " holds window " + std::to_string(ref->stream_index) +
                                         ", beyond this corpus set's " + std::to_string(windows.size()));
            }
            const certify::Window& window = windows[ref->stream_index];
            if (ref->input_hash != window.input_hash || ref->target_begin != 1 || ref->target_end != window.tokens.size()) {
                throw std::runtime_error(path.string() + " window " + std::to_string(ref->stream_index) +
                                         " does not match " + window.id + " (other text or tokenizer)");
            }
            // The stored target log-probabilities must agree with the window's own top tokens (RX-1267), as
            // infernix-perplexity checks its reference: a partly regenerated reference would otherwise move the
            // NLL difference without moving the KL.
            perplexity::check_reference_targets(
                *ref, std::span<const TokenId>(window.tokens.data() + 1, window.tokens.size() - 1), header.top_k, path);
            if (found[window.index]) {
                throw std::runtime_error("window " + std::to_string(window.index) + " is in more than one reference part");
            }
            found[window.index] = true;
            if (selected(options, window.index)) { out[window.index] = std::move(*ref); }
        }
    }
    for (const certify::Window& window : windows) {
        if (selected(options, window.index) && !found[window.index]) {
            throw std::runtime_error("no reference part holds window " + std::to_string(window.index) + " (" +
                                     window.id + ")");
        }
    }
    return out;
}

json reference_paths(const Options& options) {
    json out = json::array();
    for (const std::filesystem::path& path : options.references) { out.push_back(std::filesystem::absolute(path).string()); }
    return out;
}

// The windows an arm scored, as its reference was checked to hold them (index, id, domain): kept with the arm, so its
// evaluation reads them there rather than from a reference file that may since have moved or been rebuilt (RX-1333).
json window_identity(const Options& options, const std::vector<certify::Window>& windows) {
    json out = json::array();
    for (const certify::Window& window : windows) {
        if (!selected(options, window.index)) { continue; }
        out.push_back({{"index", window.index}, {"id", window.id}, {"domain", window.domain}});
    }
    return out;
}

// One scored window of a reference: positions 1 .. window-1 (row r predicts token r + 1).
perplexity::ReferenceWindow score_reference_window(infernix::Engine& engine, const certify::Window& window) {
    infernix::ScoreResult scored =
        engine.score_tokens(window.tokens, 1, infernix::ScoreOptions{.top_k = kTop});
    perplexity::ReferenceWindow out{.stream_index    = window.index,
                                    .target_begin    = 1,
                                    .target_end      = window.tokens.size(),
                                    .input_hash      = window.input_hash,
                                    .target_logprobs = std::move(scored.logprobs),
                                    .top_ids         = std::move(scored.top_ids),
                                    .top_logprobs    = std::move(scored.top_logprobs)};
    return out;
}

infernix::EngineOptions reference_engine(const Options& options, std::uint32_t window_tokens) {
    infernix::EngineOptions engine_options;
    engine_options.artifact_path         = options.artifact;
    engine_options.purpose               = infernix::EnginePurpose::CausalScoring;
    engine_options.max_context           = window_tokens;
    engine_options.kv_capacity           = infernix::KvCapacityPolicy::explicit_capacity(window_tokens);
    engine_options.kv_cache              = options.design ? kv_storage(options.kv) : infernix::KvCacheStorage::BFloat16;
    engine_options.kv_cache_auto         = options.design && !options.kv_explicit;
    engine_options.dense_weights         = options.weights;
    engine_options.mistral5_reference_experts = options.reference_experts;
    engine_options.logits_dtype          = infernix::product::parse_logits_dtype(options.logits);
    engine_options.prefill_chunk         = window_tokens;
    engine_options.lossless              = true;
    engine_options.reference             = options.design;
    engine_options.lossless_noise_seed   = options.noise_seed;
    engine_options.lossless_noise_units  = options.noise_units;
    engine_options.lossless_noise_scale  = options.noise_scale;
    engine_options.expert_a4_activations = options.expert_a4_activations;
    engine_options.fast_paths            = false;
    if (!options.ngram_volume.empty()) { engine_options.ngram_volume_path = options.ngram_volume; }
    return engine_options;
}

bool selected(const Options& options, std::uint32_t window) {
    return options.windows.empty() ||
           std::find(options.windows.begin(), options.windows.end(), window) != options.windows.end();
}

// Every requested window must be one of the set's, and the set must have one (candidates RX-177: a window past the
// set compared nothing and passed; reference, prefill, decode and capture published such an empty run as a success).
// Checked before the Engine loads.
void require_windows(const Options& options, const certify::Corpus& corpus) {
    if (corpus.set.documents.empty()) {
        throw std::invalid_argument("set " + corpus.set.name + " has no documents");
    }
    for (const std::uint32_t index : options.windows) {
        if (index >= corpus.set.documents.size()) {
            throw std::invalid_argument("--windows " + std::to_string(index) + " is not a window of set " +
                                        corpus.set.name + " (" + std::to_string(corpus.set.documents.size()) +
                                        " windows)");
        }
    }
}

// One row per compared position: the arm's per-position output tools/quality/iqs.py reads. The arm's metadata (its
// row count) is written only after finish() has the rows on disk, and a stale one is removed when the rows start: a
// write that fails or a rerun cut short leaves rows without metadata, which iqs.py refuses (candidates RX-75: the
// metadata could be written beside rows still buffered, or an old run's beside a new run's partial rows).
struct RowWriter {
    std::filesystem::path path;
    std::ofstream out;
    std::uint64_t rows = 0, nonfinite = 0;
    RowWriter(const std::filesystem::path& rows_path, const std::filesystem::path& metadata_path) : path(rows_path) {
        std::filesystem::remove(metadata_path);
        out.open(rows_path);
        if (!out) { throw std::runtime_error("cannot write " + path.string()); }
        out << "window,segment,position,kl,top_mass,flip,dnll\n" << std::setprecision(9);
    }
    void add(std::uint32_t window, int segment, std::uint64_t position, const perplexity::PositionDivergence& d) {
        if (!std::isfinite(d.kl) || !std::isfinite(d.delta_nll)) { ++nonfinite; }
        out << window << ',' << segment << ',' << position << ',' << d.kl << ',' << d.reference_top_mass << ','
            << (d.top1_match ? 0 : 1) << ',' << d.delta_nll << '\n';
        ++rows;
    }
    // The divergence of one position, a refusal naming the window and position (candidates RX-412).
    static perplexity::PositionDivergence divergence(std::uint32_t window, std::uint64_t position,
                                                     std::span<const float> reference_top,
                                                     std::span<const float> evaluated_top, bool top1,
                                                     float reference_target, float evaluated_target) {
        try {
            return perplexity::position_divergence(reference_top, evaluated_top, top1, reference_target, evaluated_target);
        } catch (const std::runtime_error& error) {
            throw std::runtime_error("window " + std::to_string(window) + " position " + std::to_string(position) + ": " +
                                     error.what());
        }
    }
    void finish() {
        out.flush();
        const bool written = static_cast<bool>(out);
        out.close();
        if (!written || out.fail()) { throw std::runtime_error("cannot write " + path.string()); }
    }
};

int run_reference(const Options& options) {
    if (options.out.empty()) { throw std::invalid_argument("reference needs --out"); }
    if (!options.design && options.kv != "bf16") {
        throw std::invalid_argument("the lossless reference uses bf16 KV; a KV format's codec needs --design");
    }
    if (!options.references.empty() && !options.design) {
        throw std::invalid_argument("reference --reference compares a design reference: add --design");
    }
    const certify::Corpus corpus = certify::load_corpus(options.corpus, options.set);
    refuse_output_collisions(options, {"", ".json", ".compare.json", ".compare.positions.csv"}, &corpus);
    require_windows(options, corpus);
    const auto started           = std::chrono::steady_clock::now();
    infernix::Engine engine(reference_engine(options, corpus.set.window_tokens));
    // The identity of what is scored, taken before any scoring.
    const json identity = reference_identity(options, engine);
    const std::vector<certify::Window> windows = certify::load_windows(engine, corpus);
    // --reference REF (with --design): the same pass also measures the design against REF (the lossless
    // reference), its design error, written as an arm (OUT.compare.*), so disclosure costs no second pass. REF is
    // read before any output is created, so a part that fails leaves every file as it was.
    std::vector<perplexity::ReferenceWindow> compared;
    const std::string vocabulary = engine_vocabulary(engine);
    if (!options.references.empty()) { compared = read_reference(options, corpus, windows, vocabulary); }
    perplexity::ReferenceWriter writer(options.out, perplexity::ReferenceHeader{.corpus_id  = corpus.corpus_id,
                                                                                .mode       = corpus.set.name,
                                                                                .context    = corpus.set.window_tokens,
                                                                                .stride     = corpus.set.window_tokens,
                                                                                .top_k      = kTop,
                                                                                .vocabulary = vocabulary});
    std::optional<RowWriter> compare_rows;
    if (!options.references.empty()) {
        compare_rows.emplace(std::filesystem::path(options.out.string() + ".compare.positions.csv"),
                             std::filesystem::path(options.out.string() + ".compare.json"));
    }
    json window_list = json::array();
    for (std::size_t w = 0; w < windows.size(); ++w) {
        const certify::Window& window = windows[w];
        if (!selected(options, window.index)) { continue; }
        const auto begin = std::chrono::steady_clock::now();
        if (compare_rows) {
            const perplexity::ReferenceWindow& base = compared[w];
            infernix::ScoreResult scored = engine.score_tokens(
                window.tokens, 1, infernix::ScoreOptions{.top_k = kTop, .candidates_per_position = kTop, .candidates = base.top_ids});
            for (std::size_t r = 0; r < scored.logprobs.size(); ++r) {
                compare_rows->add(window.index, -1, r + 1,
                                  RowWriter::divergence(
                                      window.index, r + 1,
                                      std::span<const float>(base.top_logprobs.data() + r * kTop, kTop),
                                      std::span<const float>(scored.candidate_logprobs.data() + r * kTop, kTop),
                                      top1_agrees(scored.top_ids[r * kTop], base.top_ids[r * kTop],
                                                  scored.candidate_logprobs[r * kTop], scored.top_logprobs[r * kTop]),
                                      base.target_logprobs[r],
                                      scored.logprobs[r]));
            }
            writer.write(perplexity::ReferenceWindow{.stream_index    = window.index,
                                                     .target_begin    = 1,
                                                     .target_end      = window.tokens.size(),
                                                     .input_hash      = window.input_hash,
                                                     .target_logprobs = std::move(scored.logprobs),
                                                     .top_ids         = std::move(scored.top_ids),
                                                     .top_logprobs    = std::move(scored.top_logprobs)});
        } else {
            writer.write(score_reference_window(engine, window));
        }
        window_list.push_back({{"index", window.index}, {"id", window.id}, {"domain", window.domain},
                               {"input_hash", hex(window.input_hash)}, {"seconds", seconds_since(begin)}});
        std::cerr << "reference window " << window.index + 1 << "/" << windows.size() << " (" << window.id << ")\n";
    }
    writer.finish();
    if (compare_rows) {
        compare_rows->finish();
        json compare         = provenance(options, &corpus);
        compare["arm"]       = "design_error";
        compare["route"]     = "design";
        compare["kv_dtype"]  = effective_kv(options, engine);
        compare["load"]      = load_json(engine);
        compare["reference"] = reference_paths(options);
        compare["rows"]      = compare_rows->rows;
        compare["nonfinite"] = compare_rows->nonfinite;
        write_json(std::filesystem::path(options.out.string() + ".compare.json"), compare);
    }
    json meta          = provenance(options, &corpus);
    meta["route"]      = options.design ? "design" : "lossless";
    meta["kv_dtype"]   = identity.at("kv_dtype");
    meta["logits_dtype"] = options.logits;
    meta["noise_seed"] = options.noise_seed;
    meta["noise_units"] = options.noise_units;
    meta["noise_scale"] = options.noise_scale;
    meta["expert_a4_activations"] = options.expert_a4_activations;
    meta["identity"]   = identity;
    meta["windows"]    = window_list;
    meta["load"]       = load_json(engine);
    meta["seconds"]    = seconds_since(started);
    write_json(std::filesystem::path(options.out.string() + ".json"), meta);
    return 0;
}

// The release spot check: re-score stored windows with the reference's own settings; any bit that differs
// fails (the lossless route and the design reference never change their bits).
int run_verify(Options options) {
    if (options.references.empty()) { throw std::invalid_argument("verify needs --reference"); }
    // Every part of a reference was written with the same settings (reference_metadata checks them); the first
    // part's metadata gives them.
    const json meta = reference_metadata(options).front();
    options.corpus     = meta.at("corpus").at("manifest").get<std::string>();
    options.set        = meta.at("corpus").at("set").get<std::string>();
    options.design     = meta.at("route") == "design";
    options.kv         = meta.at("kv_dtype").get<std::string>();
    options.kv_explicit = true;
    const auto nano = meta.value("load", json::object()).value("mistral5", json(nullptr));
    if (!nano.is_null()) {
        options.weights = infernix::product::parse_dense_weights(nano.at("weights").get<std::string>());
        if (options.design) {
            options.reference_experts = infernix::product::parse_mistral5_reference_experts(
                nano.at("reference_experts").get<std::string>());
        }
    }
    options.logits     = meta.value("logits_dtype", std::string("fp32"));
    options.noise_seed = meta.at("noise_seed").get<std::uint64_t>();
    options.expert_a4_activations = meta.value("expert_a4_activations", false);
    // The noise's groups and strength (candidates RX-174): a reference records them since 2026-12-14. A noisy one
    // written before cannot say which it used, so the invocation must name each one the reference lacks (naming one
    // does not stand for the other, DR-783).
    if (meta.contains("noise_units")) {
        options.noise_units = meta.at("noise_units").get<std::uint32_t>();
    } else if (options.noise_seed != 0 && !options.noise_units_named) {
        throw std::invalid_argument("the reference records noise seed " + std::to_string(options.noise_seed) +
                                    " but not its noise units (provenance incomplete): pass the --noise-units it "
                                    "was written with");
    }
    if (meta.contains("noise_scale")) {
        options.noise_scale = meta.at("noise_scale").get<float>();
    } else if (options.noise_seed != 0 && !options.noise_scale_named) {
        throw std::invalid_argument("the reference records noise seed " + std::to_string(options.noise_seed) +
                                    " but not its noise scale (provenance incomplete): pass the --noise-scale it "
                                    "was written with");
    }
    // The n-gram volume a reference was scored with (candidates DR-788): the run must read the same file, named with
    // --ngram-volume or found as the artifact's own sidecar (effective_ngram_volume).
    if (meta.contains("identity") && meta.at("identity").contains("ngram_volume")) {
        const json& recorded                  = meta.at("identity").at("ngram_volume");
        const std::filesystem::path effective = effective_ngram_volume(options);
        if (recorded.is_null() && !effective.empty()) {
            throw std::invalid_argument(
                options.ngram_volume.empty()
                    ? "the reference was written without an n-gram volume, but the Engine would read " +
                          effective.string() + " beside the artifact: move it away or write the reference again"
                    : std::string("the reference was written without an n-gram volume: drop --ngram-volume"));
        }
        if (!recorded.is_null()) {
            if (effective.empty()) {
                throw std::invalid_argument("the reference was written with n-gram volume " +
                                            recorded.value("name", std::string()) + ": pass that file as --ngram-volume");
            }
            if (file_identity(effective) != recorded) {
                throw std::invalid_argument("the n-gram volume " + effective.string() + " is not the file the reference "
                                            "was written with: " + recorded.dump());
            }
        }
    }
    // Without --windows every window is scored again, as the usage says (a window-0 default verified one window of
    // many and passed with the others diverging; RX-1253). The IQS spot check names its window.
    const certify::Corpus corpus = certify::load_corpus(options.corpus, options.set);
    // Checked before the Engine loads.
    require_windows(options, corpus);
    infernix::Engine engine(reference_engine(options, corpus.set.window_tokens));
    const std::vector<certify::Window> windows = certify::load_windows(engine, corpus);
    // A stored window whose text or tokenizer changed fails here, before any scoring.
    const std::vector<perplexity::ReferenceWindow> references = read_reference(options, corpus, windows, engine_vocabulary(engine));
    bool identical = true;
    std::size_t compared = 0;
    for (const certify::Window& window : windows) {
        if (!selected(options, window.index)) { continue; }
        const perplexity::ReferenceWindow& stored = references[window.index];
        const perplexity::ReferenceWindow fresh   = score_reference_window(engine, window);
        const auto same = [](const auto& a, const auto& b) {
            return a.size() == b.size() && std::memcmp(a.data(), b.data(), a.size() * sizeof(a[0])) == 0;
        };
        const bool equal = stored.input_hash == fresh.input_hash && same(stored.target_logprobs, fresh.target_logprobs) &&
                           same(stored.top_ids, fresh.top_ids) && same(stored.top_logprobs, fresh.top_logprobs);
        std::cout << (equal ? "IDENTICAL" : "DIFFERENT") << " window " << window.index << " (" << window.id << ")\n";
        identical = identical && equal;
        ++compared;
    }
    if (compared == 0) { throw std::runtime_error("verify compared no window"); }
    return identical ? 0 : 1;
}

// Reference conformance (IQS-2 G1): the lossless route's whole FP32 logits at every --every'th position of the
// first --tokens tokens of the chosen windows, for tools/quality/shadow to compare bit for bit with the
// publisher's model code run in exact arithmetic. PREFIX.json holds the tokens and positions, PREFIX.f32 the
// logits rows (little-endian binary32, one vocabulary-sized row per position, in order).
int run_capture(const Options& options, std::uint32_t tokens, std::uint32_t every) {
    // Before anything loads or any output is created (RX-140): position r predicts token r + 1, so the first scored
    // position, every - 1, needs tokens > every; with none the vocabulary width below was a division by zero.
    if (every == 0) { throw std::invalid_argument("--every must be positive"); }
    if (tokens <= every) {
        throw std::invalid_argument("--tokens " + std::to_string(tokens) + " scores no position at --every " +
                                    std::to_string(every) + ": --tokens must exceed --every");
    }
    if (options.out.empty()) { throw std::invalid_argument("capture needs --out"); }
    // The pair is the exact, unperturbed FP32 reference the publisher's model code is compared with (RX-1315): the
    // diagnostic settings the shared parser accepts for the other commands would give different rows under the same
    // label, so they are refused here, before any output is created.
    if (options.design) { throw std::invalid_argument("capture is the lossless route: --design is not accepted"); }
    if (options.logits != "fp32") {
        throw std::invalid_argument("capture records FP32 logits: --logits-dtype " + options.logits + " is not accepted");
    }
    if (options.noise_seed != 0 || options.noise_units_named || options.noise_scale_named) {
        throw std::invalid_argument("capture records unperturbed logits: --noise-seed, --noise-units and --noise-scale "
                                    "are not accepted");
    }
    const certify::Corpus corpus = certify::load_corpus(options.corpus, options.set);
    refuse_output_collisions(options, {".f32", ".json"}, &corpus);
    require_windows(options, corpus);
    Options exact                = options;
    exact.design                 = false;
    infernix::Engine engine(reference_engine(exact, std::max(tokens, 2U)));
    // What the capture was scored with (the artifact's files and n-gram volume), taken before any scoring and recorded
    // beside the path so a consumer compares content, not only where the file was (RX-894).
    const json identity = reference_identity(exact, engine);
    const std::vector<certify::Window> windows = certify::load_windows(engine, corpus);
    for (const certify::Window& window : windows) {
        if (selected(options, window.index) && window.tokens.size() < tokens) {
            throw std::invalid_argument("window " + std::to_string(window.index) + " holds " +
                                        std::to_string(window.tokens.size()) + " tokens, fewer than --tokens " +
                                        std::to_string(tokens));
        }
    }
    // An earlier capture's metadata must not outlive the logits it described: a run cut short after this point leaves
    // rows without metadata (which certify.py refuses), never a new partial file beside an old run's manifest (DR-454).
    // A metadata file that cannot be removed stops the run before the logits are touched (RX-893): the old pair
    // stays whole rather than old metadata beside new rows.
    {
        const std::filesystem::path stale(options.out.string() + ".json");
        std::error_code error;
        std::filesystem::remove(stale, error);
        if (error) {
            throw std::runtime_error("cannot retire the earlier capture's metadata " + stale.string() + ": " +
                                     error.message());
        }
    }
    std::ofstream logits_out(std::filesystem::path(options.out.string() + ".f32"), std::ios::binary | std::ios::trunc);
    if (!logits_out) { throw std::runtime_error("cannot write " + options.out.string() + ".f32"); }
    json sequences = json::array();
    std::size_t vocab = 0;
    for (const certify::Window& window : windows) {
        if (!selected(options, window.index)) { continue; }
        const std::vector<TokenId> input(window.tokens.begin(), window.tokens.begin() + tokens);
        infernix::ScoreOptions score;
        // Scored position r predicts token r + 1.
        for (std::uint32_t r = every - 1; r + 1 < tokens; r += every) { score.logits_positions.push_back(r); }
        const infernix::ScoreResult scored = engine.score_tokens(input, 1, score);
        if (scored.logits.empty() || scored.logits.size() % score.logits_positions.size() != 0) {
            throw std::runtime_error("window " + std::to_string(window.index) + ": " + std::to_string(scored.logits.size()) +
                                     " logits for " + std::to_string(score.logits_positions.size()) + " positions");
        }
        vocab = scored.logits.size() / score.logits_positions.size();
        logits_out.write(reinterpret_cast<const char*>(scored.logits.data()),
                         static_cast<std::streamsize>(scored.logits.size() * sizeof(float)));
        sequences.push_back({{"index", window.index}, {"id", window.id}, {"domain", window.domain}, {"tokens", input},
                             {"positions", score.logits_positions}});
    }
    // The metadata is written last and only over complete logits: certify.py takes the pair as done when the metadata
    // parses and the logits hold every row it names (RX-138).
    logits_out.close();
    if (logits_out.fail()) { throw std::runtime_error("cannot finish " + options.out.string() + ".f32"); }
    json meta          = provenance(options, &corpus);
    meta["route"]      = "lossless";
    meta["vocab"]      = vocab;
    meta["sequences"]  = sequences;
    meta["load"]       = load_json(engine);
    meta["reference_identity"] = identity;
    write_json(std::filesystem::path(options.out.string() + ".json"), meta);
    return 0;
}

// The positions each window of the set scores, written once per artifact (its template and tokenizer decide where
// the assistant turns lie): a position, the index of a target token in the window, is scored when the model writes
// that token. tools/quality/iqs.py filters every arm of the artifact with it; the references and arms still
// compute every position.
int run_mask(const Options& options) {
    if (options.out.empty()) { throw std::invalid_argument("mask needs --out"); }
    const certify::Corpus corpus = certify::load_corpus(options.corpus, options.set);
    refuse_output_collisions(options, {""}, &corpus);
    Options exact                = options;
    exact.design                 = false;
    infernix::Engine engine(reference_engine(exact, 128U)); // only its tokenizer is used: the smallest chunk
    const json files = evaluated_files(options);
    const std::vector<certify::Window> windows = certify::load_windows(engine, corpus);
    json entries                               = json::array();
    for (const certify::Window& window : windows) {
        json runs = json::array();
        std::uint64_t scored = 0;
        for (std::size_t t = 1; t < window.generated.size();) {
            if (window.generated[t] == 0) {
                ++t;
                continue;
            }
            std::size_t end = t;
            while (end + 1 < window.generated.size() && window.generated[end + 1] != 0) { ++end; }
            runs.push_back({t, end}); // inclusive
            scored += end - t + 1;
            t = end + 1;
        }
        entries.push_back({{"index", window.index}, {"id", window.id}, {"domain", window.domain},
                           {"positions", window.generated.size() - 1}, {"scored", scored}, {"runs", runs}});
    }
    json meta         = provenance(options, &corpus);
    meta["files"]     = files;
    meta["windows"]   = entries;
    write_json(options.out, meta);
    return 0;
}

int run_prefill(const Options& options) {
    if (options.out.empty() || options.references.empty()) { throw std::invalid_argument("prefill needs --reference and --out"); }
    const certify::Corpus corpus = certify::load_corpus(options.corpus, options.set);
    refuse_output_collisions(options, {".positions.csv", ".json"}, &corpus);
    require_windows(options, corpus);
    const auto started           = std::chrono::steady_clock::now();
    infernix::EngineOptions engine_options;
    if (options.lossless) {
        // An exact route against a reference: the noise twin (--noise-seed), or the design reference
        // (--design) against the lossless one (a declared design's error).
        engine_options = reference_engine(options, corpus.set.window_tokens);
    } else {
        if (options.design || options.noise_seed != 0) {
            throw std::invalid_argument("--design and --noise-seed score the exact route: add --lossless");
        }
        apply_route(options, engine_options);
        engine_options.purpose     = infernix::EnginePurpose::CausalScoring;
        engine_options.max_context = corpus.set.window_tokens;
        engine_options.kv_capacity = infernix::KvCapacityPolicy::explicit_capacity(corpus.set.window_tokens);
    }
    infernix::Engine engine(engine_options);
    const std::vector<certify::Window> windows = certify::load_windows(engine, corpus);
    json baseline;
    const auto references = read_reference(options, corpus, windows, engine_vocabulary(engine), &baseline);
    const json files      = evaluated_files(options);
    if (options.noise_seed && is_nano(engine.load_summary())) {
        Options clean = options;
        clean.noise_seed = 0;
        clean.noise_units = Options{}.noise_units;
        clean.noise_scale = 1.0F;
        if (reference_identity(clean, engine) != baseline) {
            throw std::invalid_argument("Mistral 5 noise twin requires its own unperturbed reference");
        }
    }
    RowWriter rows(std::filesystem::path(options.out.string() + ".positions.csv"),
                   std::filesystem::path(options.out.string() + ".json"));
    for (std::size_t w = 0; w < windows.size(); ++w) {
        if (!selected(options, windows[w].index)) { continue; }
        const perplexity::ReferenceWindow& ref = references[w];
        infernix::ScoreOptions score{.top_k = 1, .candidates_per_position = kTop, .candidates = ref.top_ids};
        const infernix::ScoreResult scored = engine.score_tokens(windows[w].tokens, 1, std::move(score));
        const std::size_t positions        = ref.target_logprobs.size();
        for (std::size_t r = 0; r < positions; ++r) {
            const std::span<const float> reference_top(ref.top_logprobs.data() + r * kTop, kTop);
            const std::span<const float> evaluated(scored.candidate_logprobs.data() + r * kTop, kTop);
            rows.add(windows[w].index, -1, r + 1,
                     RowWriter::divergence(windows[w].index, r + 1, reference_top, evaluated,
                                           top1_agrees(scored.top_ids[r], ref.top_ids[r * kTop], evaluated[0],
                                                       scored.top_logprobs[r]),
                                           ref.target_logprobs[r], scored.logprobs[r]));
        }
        std::cerr << "prefill window " << w + 1 << "/" << windows.size() << '\n';
    }
    rows.finish();
    json meta                = provenance(options, &corpus);
    meta["arm"]              = "prefill";
    meta["files"]            = files;
    meta["route"]            = options.lossless ? (options.noise_seed != 0 ? "noise_twin" : (options.design ? "design" : "lossless"))
                                                : (options.reproducible ? "reproducible" : "default");
    meta["noise_seed"]       = options.noise_seed;
    meta["noise_units"]      = options.noise_units;
    meta["noise_scale"]      = options.noise_scale;
    meta["windows"]          = options.windows;
    meta["kv_dtype"]         = effective_kv(options, engine);
    meta["logits_dtype"]     = options.logits;
    meta["reference"]        = reference_paths(options);
    if (!baseline.is_null()) { meta["reference_identity"] = baseline; }
    meta["window_identity"]  = window_identity(options, windows);
    meta["prefill_chunk"]    = engine.options().prefill_chunk;
    meta["load"]             = load_json(engine);
    meta["rows"]             = rows.rows;
    meta["nonfinite"]        = rows.nonfinite;
    meta["seconds"]          = seconds_since(started);
    write_json(std::filesystem::path(options.out.string() + ".json"), meta);
    return 0;
}

struct Segment {
    std::uint32_t window = 0; // index into the windows
    int index            = 0; // the decode start's index
    std::uint32_t start  = 0;
};

int run_decode(const Options& options) {
    if (options.out.empty() || options.references.empty()) { throw std::invalid_argument("decode needs --reference and --out"); }
    const certify::Corpus corpus = certify::load_corpus(options.corpus, options.set);
    refuse_output_collisions(options, {".positions.csv", ".json"}, &corpus);
    require_windows(options, corpus);
    const std::uint32_t forced   = corpus.set.decode_tokens;
    if (forced == 0 || corpus.set.decode_starts.empty()) {
        throw std::invalid_argument("set " + corpus.set.name + " forces no decode token (decode_tokens and decode_starts)");
    }
    if (forced > infernix::kMaximumConstraintSteps) { throw std::runtime_error("decode_tokens exceeds the constraint step limit"); }
    const auto started = std::chrono::steady_clock::now();
    infernix::EngineOptions engine_options;
    apply_route(options, engine_options);
    engine_options.max_context = (corpus.set.window_tokens + 127) / 128 * 128;
    engine_options.kv_capacity = infernix::KvCapacityPolicy::explicit_capacity(
        options.kv_tokens != 0 ? options.kv_tokens : engine_options.max_context * options.concurrency);
    engine_options.max_concurrency    = options.concurrency;
    engine_options.pending_timeout_ms = 3'600'000;
    if (!options.prefix_reuse) {
        engine_options.context_cache.enabled             = false;
        engine_options.context_cache.host_capacity_bytes = 0;
    }
    engine_options.speculative = decode_speculation(options);
    infernix::Engine engine(engine_options);
    const std::vector<certify::Window> windows = certify::load_windows(engine, corpus);
    json baseline;
    const auto references = read_reference(options, corpus, windows, engine_vocabulary(engine), &baseline);
    const json files      = evaluated_files(options);

    // Window-major: a window's segments run together, so in a prefix-reuse run they resume from its warm prefix.
    std::vector<Segment> segments;
    for (std::uint32_t w = 0; w < windows.size(); ++w) {
        if (!selected(options, windows[w].index)) { continue; }
        for (std::size_t j = 0; j < corpus.set.decode_starts.size(); ++j) {
            segments.push_back(Segment{.window = w, .index = static_cast<int>(j), .start = corpus.set.decode_starts[j]});
        }
    }
    const auto request_of = [&](const Segment& segment) {
        const certify::Window& window          = windows[segment.window];
        const perplexity::ReferenceWindow& ref = references[segment.window];
        infernix::RequestOptions request;
        request.execution.requested_output_tokens = forced;
        request.execution.sampling.temperature    = 0.0F;
        request.execution.allow_prefix_reuse      = options.prefix_reuse;
        request.stop.include_model_defaults       = false;
        for (std::uint32_t k = 0; k < forced; ++k) {
            const std::size_t token = segment.start + k; // the forced token; its reference row is token - 1
            request.execution.constraint.steps.push_back({window.tokens[token]});
            request.execution.constraint.observe.emplace_back(ref.top_ids.begin() + static_cast<std::ptrdiff_t>((token - 1) * kTop),
                                                              ref.top_ids.begin() + static_cast<std::ptrdiff_t>(token * kTop));
        }
        return request;
    };
    const auto prompt_of = [&](const Segment& segment) {
        const certify::Window& window = windows[segment.window];
        return engine.prepare_tokens(std::vector<TokenId>(window.tokens.begin(), window.tokens.begin() + segment.start),
                                     options.prefix_reuse);
    };

    // The warm prefix every segment of a window can reuse: starts are in any order, so the earliest one bounds it, and
    // it is recorded beside the configured depth.
    const std::uint32_t warm_applied = std::min<std::uint32_t>(
        options.warm_tokens, *std::min_element(corpus.set.decode_starts.begin(), corpus.set.decode_starts.end()));
    std::vector<std::optional<infernix::GenerationResult>> results(segments.size());
    if (!options.prefix_reuse) {
        // Rolling lanes: `concurrency` requests in flight, each lane taking the next segment.
        std::atomic<std::size_t> next{0};
        std::vector<std::exception_ptr> errors(options.concurrency);
        std::vector<std::thread> lanes;
        for (std::uint32_t lane = 0; lane < options.concurrency; ++lane) {
            lanes.emplace_back([&, lane] {
                try {
                    for (std::size_t s = next++; s < segments.size(); s = next++) {
                        results[s] = engine.submit(prompt_of(segments[s]), request_of(segments[s])).wait();
                    }
                } catch (...) {
                    errors[lane] = std::current_exception();
                    next         = segments.size();
                }
            });
        }
        for (std::thread& lane : lanes) { lane.join(); }
        for (const std::exception_ptr& error : errors) {
            if (error) { std::rethrow_exception(error); }
        }
    } else {
        // Per window: a warm request publishes its first warm_tokens tokens (off the prefill chunk grid), then
        // its segments run together and resume from that prefix, in groups of `concurrency`.
        const std::size_t per_window = corpus.set.decode_starts.size();
        for (std::size_t base = 0; base < segments.size(); base += per_window) {
            const std::uint32_t w = segments[base].window;
            infernix::RequestOptions warm;
            warm.execution.requested_output_tokens = 1;
            warm.execution.sampling.temperature    = 0.0F;
            warm.execution.allow_prefix_reuse      = true;
            warm.stop.include_model_defaults       = false;
            const std::uint32_t warm_tokens = warm_applied;
            (void)engine.generate(engine.prepare_tokens(std::vector<TokenId>(windows[w].tokens.begin(),
                                                                             windows[w].tokens.begin() + warm_tokens),
                                                        true),
                                  std::move(warm));
            for (std::size_t first = 0; first < per_window; first += options.concurrency) {
                std::vector<infernix::GenerationHandle> handles;
                const std::size_t end = std::min(per_window, first + options.concurrency);
                for (std::size_t j = first; j < end; ++j) {
                    const Segment& segment = segments[base + j];
                    handles.push_back(engine.submit(prompt_of(segment), request_of(segment)));
                }
                for (std::size_t j = first; j < end; ++j) { results[base + j] = handles[j - first].wait(); }
            }
        }
    }

    RowWriter rows(std::filesystem::path(options.out.string() + ".positions.csv"),
                   std::filesystem::path(options.out.string() + ".json"));
    std::uint64_t reused = 0;
    double prefill_seconds = 0, decode_seconds = 0;
    for (std::size_t s = 0; s < segments.size(); ++s) {
        const Segment& segment                 = segments[s];
        const infernix::GenerationResult& result = *results[s];
        const perplexity::ReferenceWindow& ref = references[segment.window];
        if (result.constrained_draws.size() != forced) {
            throw std::runtime_error("window " + std::to_string(segment.window) + " start " + std::to_string(segment.start) +
                                     " forced " + std::to_string(result.constrained_draws.size()) + " of " +
                                     std::to_string(forced) + " tokens");
        }
        reused += result.reused_prompt_tokens;
        prefill_seconds += result.timings.prefill_seconds;
        decode_seconds += result.timings.decode_share_seconds;
        for (std::uint32_t k = 0; k < forced; ++k) {
            const infernix::ConstrainedDraw& draw = result.constrained_draws[k];
            const std::size_t row                 = segment.start + k - 1;
            const std::span<const float> reference_top(ref.top_logprobs.data() + row * kTop, kTop);
            // top1_agrees without ids: the step reports log-probabilities only (the observed list is the reference's).
            const bool top1 = !draw.observed_logprobs.empty() && draw.observed_logprobs[0] >= draw.top_logprob;
            rows.add(windows[segment.window].index, segment.index, segment.start + k,
                     RowWriter::divergence(windows[segment.window].index, segment.start + k, reference_top,
                                           draw.observed_logprobs, top1, ref.target_logprobs[row],
                                           draw.log_mass)); // exact where the mass underflows (DR-329)
        }
    }
    rows.finish();
    const infernix::RuntimeStats stats = engine.runtime_stats();
    json meta                    = provenance(options, &corpus);
    meta["arm"]                  = "decode";
    meta["files"]                = files;
    meta["route"]                = options.reproducible ? "reproducible" : "default";
    meta["kv_dtype"]             = options.kv;
    meta["logits_dtype"]         = options.logits;
    meta["reference"]            = reference_paths(options);
    if (!baseline.is_null()) { meta["reference_identity"] = baseline; }
    meta["window_identity"]      = window_identity(options, windows);
    meta["windows"]              = options.windows;
    meta["concurrency"]          = options.concurrency;
    meta["spec"]                 = infernix::product::speculative_backend_name(options.speculative.backend);
    meta["draft_tokens"]         = options.speculative.draft_tokens_auto ? json("auto") : json(options.speculative.draft_tokens);
    meta["ngram_draft_tokens"]   = options.speculative.ngram_draft_tokens_auto ? json("auto")
                                                                               : json(options.speculative.ngram_draft_tokens);
    meta["draft_tree"]           = options.speculative.draft_tree_auto ? json("auto")
                                                                       : json(options.speculative.draft_tree_nodes);
    meta["draft_model"]          = options.speculative.draft_model.string();
    record_effective_speculation(meta, engine, stats);
    meta["prefix_reuse"]        = options.prefix_reuse;
    meta["warm_tokens"]          = options.prefix_reuse ? options.warm_tokens : 0;
    meta["warm_tokens_applied"]  = options.prefix_reuse ? warm_applied : 0;
    meta["kv_tokens"]            = options.kv_tokens;
    meta["decode_starts"]        = corpus.set.decode_starts;
    meta["decode_tokens"]        = forced;
    meta["reused_prompt_tokens"] = reused;
    meta["preemptions"]          = stats.preemptions;
    meta["replayed_tokens"]      = stats.replayed_tokens;
    meta["prefill_seconds"]      = prefill_seconds;
    meta["decode_seconds"]       = decode_seconds;
    meta["load"]                 = load_json(engine);
    meta["rows"]                 = rows.rows;
    meta["nonfinite"]            = rows.nonfinite;
    meta["seconds"]              = seconds_since(started);
    write_json(std::filesystem::path(options.out.string() + ".json"), meta);
    return 0;
}

// ---------------------------------------------------------------------------- llama.cpp's KL divergence

std::string read_file(const std::filesystem::path& path) {
    std::ifstream in(path, std::ios::binary);
    if (!in) { throw std::runtime_error("cannot read " + path.string()); }
    return std::string(std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>());
}

// The scored positions of a chunk whose logits llama.cpp's rows hold: n_ctx/2 .. n_ctx-2 (scored position r
// predicts token r + 1).
std::vector<std::uint32_t> llama_positions(const llama::BaseHeader& header) {
    std::vector<std::uint32_t> out;
    for (std::uint32_t r = header.first_row(); r + 1 < header.context; ++r) { out.push_back(r); }
    return out;
}

// score_tokens returns at most kMaximumScoreLogitPositions whole logits vectors a request: a chunk with more scored
// positions (a context above 512) is scored again, the same tokens, once per group of positions.
infernix::ScoreResult score_llama_chunk(infernix::Engine& engine, const std::span<const TokenId> chunk,
                                        const std::vector<std::uint32_t>& positions) {
    const std::size_t group = infernix::kMaximumScoreLogitPositions;
    infernix::ScoreResult all;
    for (std::size_t first = 0; first < positions.size(); first += group) {
        const std::size_t count = std::min(group, positions.size() - first);
        infernix::ScoreResult part = engine.score_tokens(
            std::vector<TokenId>(chunk.begin(), chunk.end()), 1,
            infernix::ScoreOptions{.logits_positions = std::vector<std::uint32_t>(
                                       positions.begin() + static_cast<std::ptrdiff_t>(first),
                                       positions.begin() + static_cast<std::ptrdiff_t>(first + count))});
        if (first == 0) {
            all = std::move(part);
        } else {
            all.logits.insert(all.logits.end(), part.logits.begin(), part.logits.end());
        }
    }
    return all;
}

// An arm's outputs: PREFIX.positions.csv (written as it goes), PREFIX.summary.txt (llama.cpp's summary, also
// printed) and PREFIX.json, which records each chunk's output digest (llama::output_digest) and what it digests. The
// CSV is closed, and the summary written and closed, before the JSON that declares the rows (RX-131).
void finish_llama_arm(const Options& options, json meta, const llama::Summary& summary, llama::PositionWriter& rows,
                      const std::vector<std::uint64_t>& chunk_digests, std::string_view digest_of) {
    rows.close();
    const std::string text = summary.text();
    // Staged too, then the rows, the summary and (last) the metadata take the report's names: a run that failed
    // before here replaced none of a previous run's (RX-1299).
    const std::filesystem::path summary_path(options.out.string() + ".summary.txt");
    const std::filesystem::path summary_staging(summary_path.string() + ".partial");
    {
        std::ofstream out(summary_staging, std::ios::binary);
        out << text;
        out.close();
        if (out.fail()) {
            std::error_code ignored;
            std::filesystem::remove(summary_staging, ignored);
            throw std::runtime_error("cannot write " + summary_staging.string());
        }
    }
    rows.publish();
    std::filesystem::rename(summary_staging, summary_path);
    std::cout << text;
    meta["rows"]    = rows.rows();
    meta["summary"] = summary.to_json();
    meta["digest_of"]     = digest_of;
    meta["chunk_digests"] = json::array();
    for (const std::uint64_t digest : chunk_digests) { meta["chunk_digests"].push_back(llama::digest_hex(digest)); }
    write_json(std::filesystem::path(options.out.string() + ".json"), meta);
}

void llama_base_json(json& meta, const Options& options, const llama::BaseHeader& header) {
    meta["llama_base"] = std::filesystem::absolute(options.llama_base).string();
    // Which file that path held (its size and modification time): two arms scored against different references can
    // agree on every target's NLL, so the pairing compares the reference itself (RX-1405).
    {
        std::error_code error;
        const auto size = std::filesystem::file_size(options.llama_base, error);
        const auto time = error ? std::filesystem::file_time_type{} : std::filesystem::last_write_time(options.llama_base, error);
        if (!error) {
            meta["llama_base_identity"] =
                std::to_string(size) + ";" + std::to_string(time.time_since_epoch().count());
        }
    }
    meta["context"]    = header.context;
    meta["chunks"]     = header.chunks;
    meta["vocab"]      = header.vocab;
}

// The chunks an arm scores: the base's first --chunks N, or all of them.
std::int32_t arm_chunks(const Options& options, const llama::BaseHeader& header) {
    if (options.chunks > static_cast<std::uint32_t>(header.chunks)) {
        throw std::invalid_argument("--chunks " + std::to_string(options.chunks) + ": the base holds " + std::to_string(header.chunks));
    }
    return options.chunks == 0 ? header.chunks : static_cast<std::int32_t>(options.chunks);
}

int run_llama_reference(const Options& options) {
    if (options.out.empty()) { throw std::invalid_argument("reference needs --out"); }
    refuse_output_collisions(options, {"", ".json"});
    if (options.text.empty() == options.tokens_from.empty()) {
        throw std::invalid_argument("reference --format llama-kld takes exactly one of --text and --tokens-from");
    }
    if (!options.design && options.kv != "bf16") {
        throw std::invalid_argument("the lossless reference uses bf16 KV; a KV format's codec needs --design");
    }
    const auto started = std::chrono::steady_clock::now();
    llama::BaseHeader header;
    if (!options.tokens_from.empty()) {
        header = llama::BaseReader(options.tokens_from).header();
    } else {
        header.context = options.context;
    }
    if (header.context < 4 || header.context % 128 != 0) {
        throw std::invalid_argument("the llama-kld context must be a multiple of 128");
    }
    infernix::Engine engine(reference_engine(options, header.context));
    if (!options.text.empty()) {
        const std::vector<TokenId> tokens = engine.tokenize_text(read_file(options.text));
        const std::size_t whole           = tokens.size() / header.context;
        const std::size_t chunks          = options.chunks == 0 ? whole : std::min<std::size_t>(options.chunks, whole);
        if (chunks == 0 || (options.chunks != 0 && chunks < options.chunks)) {
            throw std::runtime_error(options.text.string() + " holds " + std::to_string(whole) + " chunks of " +
                                     std::to_string(header.context) + " tokens");
        }
        header.chunks = static_cast<std::int32_t>(chunks);
        header.tokens.assign(tokens.begin(), tokens.begin() + static_cast<std::ptrdiff_t>(chunks * header.context));
    }
    const std::vector<std::uint32_t> positions = llama_positions(header);
    std::optional<llama::BaseWriter> writer;
    for (std::int32_t c = 0; c < header.chunks; ++c) {
        const std::span<const TokenId> chunk = header.chunk(static_cast<std::size_t>(c));
        const infernix::ScoreResult scored = score_llama_chunk(engine, chunk, positions);
        const std::size_t vocab = scored.logits.size() / positions.size();
        if (!writer) {
            if (header.vocab != 0 && static_cast<std::size_t>(header.vocab) != vocab) {
                throw std::runtime_error(options.tokens_from.string() + " has a vocabulary of " + std::to_string(header.vocab) +
                                         ", the artifact " + std::to_string(vocab));
            }
            header.vocab = static_cast<std::int32_t>(vocab);
            writer.emplace(options.out, header);
        }
        for (std::size_t k = 0; k < positions.size(); ++k) {
            writer->write_row(std::span<const float>(scored.logits.data() + k * vocab, vocab));
        }
        std::cerr << "llama-kld reference chunk " << c + 1 << "/" << header.chunks << '\n';
    }
    writer->finish();
    json meta            = provenance(options, nullptr);
    meta["format"]       = "llama-kld";
    meta["route"]        = options.design ? "design" : "lossless";
    meta["kv_dtype"]     = options.design ? effective_kv(options, engine) : "bf16";
    meta["logits_dtype"] = options.logits;
    meta["noise_seed"]   = options.noise_seed;
    meta["source"]       = options.text.empty() ? json{{"tokens_from", std::filesystem::absolute(options.tokens_from).string()}}
                                                : json{{"text", std::filesystem::absolute(options.text).string()}};
    meta["context"]      = header.context;
    meta["chunks"]       = header.chunks;
    meta["vocab"]        = header.vocab;
    meta["load"]         = load_json(engine);
    meta["seconds"]      = seconds_since(started);
    write_json(std::filesystem::path(options.out.string() + ".json"), meta);
    return 0;
}

// Runs body(i) for every i in [0, count) on up to `threads` threads.
template <class Body>
void parallel_for(std::size_t count, std::uint32_t threads, const Body& body) {
    const std::size_t workers = std::min<std::size_t>(std::max<std::uint32_t>(threads, 1), count);
    if (workers <= 1) {
        for (std::size_t i = 0; i < count; ++i) { body(i); }
        return;
    }
    std::atomic<std::size_t> next{0};
    std::vector<std::exception_ptr> errors(workers);
    std::vector<std::thread> pool;
    for (std::size_t w = 0; w < workers; ++w) {
        pool.emplace_back([&, w] {
            try {
                for (std::size_t i = next++; i < count; i = next++) { body(i); }
            } catch (...) {
                errors[w] = std::current_exception();
                next      = count;
            }
        });
    }
    for (std::thread& thread : pool) { thread.join(); }
    for (const std::exception_ptr& error : errors) {
        if (error) { std::rethrow_exception(error); }
    }
}

int run_llama_prefill(const Options& options) {
    if (options.out.empty()) { throw std::invalid_argument("prefill needs --out"); }
    refuse_output_collisions(options, {".positions.csv", ".summary.txt", ".json"});
    llama::BaseReader base(options.llama_base);
    const llama::BaseHeader& header = base.header();
    const auto started              = std::chrono::steady_clock::now();
    infernix::EngineOptions engine_options;
    if (options.lossless) {
        engine_options = reference_engine(options, header.context);
    } else {
        if (options.design || options.noise_seed != 0) {
            throw std::invalid_argument("--design and --noise-seed score the exact route: add --lossless");
        }
        apply_route(options, engine_options);
        engine_options.purpose     = infernix::EnginePurpose::CausalScoring;
        engine_options.max_context = (header.context + 127) / 128 * 128;
        engine_options.kv_capacity = infernix::KvCapacityPolicy::explicit_capacity(engine_options.max_context);
    }
    infernix::Engine engine(engine_options);
    const std::vector<std::uint32_t> positions = llama_positions(header);
    const std::size_t words                    = header.row_words();
    llama::Summary summary;
    llama::PositionWriter rows(std::filesystem::path(options.out.string() + ".positions.csv"));
    const std::int32_t chunks = arm_chunks(options, header);
    std::vector<std::uint64_t> chunk_digests;
    for (std::int32_t c = 0; c < chunks; ++c) {
        const std::vector<std::uint16_t> base_rows = base.next_chunk();
        const std::span<const TokenId> chunk       = header.chunk(static_cast<std::size_t>(c));
        infernix::ScoreResult scored = score_llama_chunk(engine, chunk, positions);
        if (scored.logits.size() != positions.size() * static_cast<std::size_t>(header.vocab)) {
            throw std::runtime_error("the artifact's vocabulary differs from the base file's " + std::to_string(header.vocab));
        }
        const auto vocab = static_cast<std::size_t>(header.vocab);
        std::vector<llama::Position> scored_rows(positions.size());
        std::vector<std::uint64_t> row_digests(positions.size());
        parallel_for(positions.size(), options.threads, [&](std::size_t k) {
            const std::span<float> row(scored.logits.data() + k * vocab, vocab);
            row_digests[k] = llama::output_digest(std::span<const float>(row));
            round_row(options, row);
            scored_rows[k] = compare_row(row, std::span<const std::uint16_t>(base_rows.data() + k * words, words),
                                         chunk[positions[k] + 1], static_cast<std::size_t>(c), k);
        });
        for (std::size_t k = 0; k < positions.size(); ++k) {
            summary.add(scored_rows[k]);
            rows.add(static_cast<std::uint32_t>(c), positions[k], scored_rows[k]);
        }
        chunk_digests.push_back(llama::output_digest(std::span<const std::uint64_t>(row_digests)));
        if ((c + 1) % 20 == 0 || c + 1 == chunks) { std::cerr << "llama-kld prefill chunk " << c + 1 << "/" << chunks << '\n'; }
    }
    if (chunks == header.chunks) { base.finish(); }
    json meta             = provenance(options, nullptr);
    meta["arm"]           = "llama_prefill";
    meta["chunks_scored"] = chunks;
    meta["kld_definition"] = "full";
    meta["round_logits"]   = rounding_label(options);
    meta["fast_path_candidates"] = json::array();
    for (const infernix::FastPath path : options.candidates) { meta["fast_path_candidates"].push_back(infernix::fast_path_name(path)); }
    for (const infernix::FastPath path : options.exclusions) { meta["fast_path_exclusions"].push_back(infernix::fast_path_name(path)); }
    meta["route"]         = options.lossless ? (options.noise_seed != 0 ? "noise_twin" : (options.design ? "design" : "lossless"))
                                             : (options.reproducible ? "reproducible" : "default");
    meta["noise_seed"]    = options.noise_seed;
    meta["noise_units"]   = options.noise_units;
    meta["noise_scale"]   = options.noise_scale;
    meta["kv_dtype"]      = effective_kv(options, engine);
    meta["logits_dtype"]  = options.logits;
    meta["prefill_chunk"] = engine.options().prefill_chunk;
    llama_base_json(meta, options, header);
    meta["load"]    = load_json(engine);
    meta["seconds"] = seconds_since(started);
    finish_llama_arm(options, std::move(meta), summary, rows, chunk_digests, "each scored row's FP32 logits");
    return 0;
}

// The decode path (protocol D; Basalt's ppl_gate, llama-perplexity -b 1's counterpart for the scored half): each
// chunk in one request whose prompt is its first half (n_ctx/2 tokens, prefilled), forcing tokens n_ctx/2 ..
// n_ctx-1 through the decode path, so every scored distribution and the scored half's KV and state come from
// decode (or verification) steps, as in a generation. The first forced token's distribution is the prompt's
// and unscored. Each step's whole logits row is captured (TokenConstraint::capture_logits) and scored as the
// prompt arms score theirs; the Qwen3.5 family copies rows on eager rounds only, so its arms take
// --no-cuda-graph. --observed-only instead observes the target and the base's 255 most probable tokens, the
// rest of the KL sum's tokens as one bucket (compare_bucket, a lower bound): it runs with CUDA graphs, so the
// two forms on one route check that graphs change nothing. --concurrency N runs N chunks at once.
int run_llama_decode(const Options& options) {
    if (options.out.empty()) { throw std::invalid_argument("decode needs --out"); }
    refuse_output_collisions(options, {".positions.csv", ".summary.txt", ".json"});
    if (options.prefix_reuse) {
        throw std::invalid_argument("the llama-kld decode arm forces each chunk in one request: no --prefix-reuse");
    }
    if (options.round_logits && options.observed_only) {
        throw std::invalid_argument("--observed-only reads the engine's own log-probabilities: use --logits-dtype bf16");
    }
    llama::BaseReader base(options.llama_base);
    const llama::BaseHeader& header    = base.header();
    const std::uint32_t half           = header.first_row();
    const std::uint32_t steps          = header.context - half;
    const std::uint32_t rows_per_chunk = header.rows_per_chunk();
    if (steps > infernix::kMaximumConstraintSteps) {
        throw std::invalid_argument("the decode arm forces " + std::to_string(steps) + " tokens per chunk; the Engine allows " +
                                    std::to_string(infernix::kMaximumConstraintSteps));
    }
    static_assert(llama::kObservedTokens <= infernix::kMaximumObservedTokens);
    const auto started = std::chrono::steady_clock::now();
    infernix::EngineOptions engine_options;
    apply_route(options, engine_options);
    engine_options.max_context = (header.context + 127) / 128 * 128;
    engine_options.kv_capacity = infernix::KvCapacityPolicy::explicit_capacity(
        options.kv_tokens != 0 ? options.kv_tokens : engine_options.max_context * options.concurrency);
    engine_options.max_concurrency    = options.concurrency;
    engine_options.pending_timeout_ms = 3'600'000;
    engine_options.use_cuda_graph     = !options.no_cuda_graph;
    // The chunks share no prefix: the context cache would only take memory.
    engine_options.context_cache.enabled             = false;
    engine_options.context_cache.host_capacity_bytes = 0;
    engine_options.speculative                       = decode_speculation(options);
    infernix::Engine engine(engine_options);
    const std::size_t words = header.row_words();
    struct ChunkResult {
        std::vector<llama::Position> positions;
        double prefill_seconds = 0, decode_seconds = 0;
        std::uint64_t digest   = 0; // llama::output_digest over its steps' outputs
    };
    std::vector<ChunkResult> results(static_cast<std::size_t>(arm_chunks(options, header)));
    // Each lane reads its chunk's rows in blocks and selects their observed tokens on its share of the threads.
    constexpr std::size_t kBlock       = 64;
    const std::uint32_t lane_threads   = std::max<std::uint32_t>(1, options.threads / options.concurrency);
    std::atomic<std::size_t> next{0}, finished{0};
    std::vector<std::exception_ptr> errors(options.concurrency);
    std::vector<std::thread> lanes;
    for (std::uint32_t lane = 0; lane < options.concurrency; ++lane) {
        lanes.emplace_back([&, lane] {
            try {
                std::ifstream in(options.llama_base, std::ios::binary);
                if (!in) { throw std::runtime_error("cannot read " + options.llama_base.string()); }
                std::vector<std::uint16_t> block(kBlock * words);
                std::vector<std::uint16_t> base_rows(options.observed_only ? 0 : rows_per_chunk * words);
                for (std::size_t c = next++; c < results.size(); c = next++) {
                    const std::span<const TokenId> chunk = header.chunk(c);
                    std::vector<llama::BucketRow> buckets(options.observed_only ? rows_per_chunk : 0);
                    for (std::size_t k = 0; !options.observed_only && k < rows_per_chunk; ++k) {
                        llama::BaseReader::read_row(in, header, c, k, std::span<std::uint16_t>(base_rows.data() + k * words, words));
                    }
                    for (std::size_t first = 0; options.observed_only && first < rows_per_chunk; first += kBlock) {
                        const std::size_t count = std::min<std::size_t>(kBlock, rows_per_chunk - first);
                        for (std::size_t k = 0; k < count; ++k) {
                            llama::BaseReader::read_row(in, header, c, first + k,
                                                        std::span<std::uint16_t>(block.data() + k * words, words));
                        }
                        parallel_for(count, lane_threads, [&](std::size_t k) {
                            // Row first + k predicts token half + 1 + first + k.
                            buckets[first + k] = llama::bucket_row(std::span<const std::uint16_t>(block.data() + k * words, words),
                                                                   header.vocab, chunk[half + 1 + first + k]);
                        });
                    }
                    infernix::RequestOptions request;
                    request.execution.requested_output_tokens = steps;
                    request.execution.sampling.temperature    = 0.0F;
                    request.execution.allow_prefix_reuse      = false;
                    request.stop.include_model_defaults       = false;
                    request.execution.constraint.steps.push_back({chunk[half]});
                    request.execution.constraint.capture_logits = !options.observed_only;
                    if (options.observed_only) { request.execution.constraint.observe.emplace_back(); }
                    for (std::uint32_t k = 0; k < rows_per_chunk; ++k) {
                        request.execution.constraint.steps.push_back({chunk[half + 1 + k]});
                        if (options.observed_only) { request.execution.constraint.observe.push_back(buckets[k].tokens); }
                    }
                    const infernix::GenerationResult result =
                        engine.submit(engine.prepare_tokens(std::vector<TokenId>(chunk.begin(), chunk.begin() + half), false),
                                      std::move(request))
                            .wait();
                    if (result.constrained_draws.size() != steps) {
                        throw std::runtime_error("chunk " + std::to_string(c) + " forced " + std::to_string(result.constrained_draws.size()) +
                                                 " of " + std::to_string(steps) + " tokens");
                    }
                    ChunkResult& out = results[c];
                    out.positions.resize(rows_per_chunk);
                    std::vector<std::uint64_t> step_digests(rows_per_chunk);
                    if (!options.observed_only) {
                        // Each step's captured row against its base row (step k + 1 forces token half + 1 + k: row k).
                        parallel_for(rows_per_chunk, lane_threads, [&](std::size_t k) {
                            std::vector<float> row = result.constrained_draws[k + 1].logits;
                            if (row.size() != static_cast<std::size_t>(header.vocab)) {
                                throw std::runtime_error("a decode step captured " + std::to_string(row.size()) +
                                                         " logits; the base has " + std::to_string(header.vocab));
                            }
                            step_digests[k] = llama::output_digest(std::span<const float>(row));
                            round_row(options, row);
                            out.positions[k] = compare_row(
                                row, std::span<const std::uint16_t>(base_rows.data() + k * words, words), chunk[half + 1 + k],
                                static_cast<std::size_t>(c), k);
                        });
                    }
                    for (std::uint32_t k = 0; options.observed_only && k < rows_per_chunk; ++k) {
                        const llama::BucketRow& row           = buckets[k];
                        const infernix::ConstrainedDraw& draw = result.constrained_draws[k + 1];
                        if (draw.observed_logprobs.size() != row.tokens.size()) {
                            throw std::runtime_error("a decode step reported the wrong observation count");
                        }
                        // The base's most probable token is the target or the first other.
                        const std::size_t top = row.tokens[0] == row.top ? 0 : 1;
                        if (row.tokens[top] != row.top) { throw std::logic_error("the observed tokens do not lead with the base's top"); }
                        const bool same_top = std::memcmp(&draw.observed_logprobs[top], &draw.top_logprob, sizeof(float)) == 0;
                        out.positions[k]    = llama::compare_bucket(row, draw.observed_logprobs, same_top);
                        // The step's observed ids, their log-probabilities' bits and its top log-probability's: the
                        // winner's id is not reported, its log-probability is.
                        const std::array<std::uint64_t, 3> parts{
                            llama::output_digest(std::span<const TokenId>(row.tokens)),
                            llama::output_digest(std::span<const float>(draw.observed_logprobs)),
                            llama::output_digest(&draw.top_logprob, sizeof(float))};
                        step_digests[k] = llama::output_digest(std::span<const std::uint64_t>(parts));
                    }
                    out.digest          = llama::output_digest(std::span<const std::uint64_t>(step_digests));
                    out.prefill_seconds = result.timings.prefill_seconds;
                    out.decode_seconds  = result.timings.decode_share_seconds;
                    const std::size_t total = ++finished;
                    if (total % 10 == 0 || total == results.size()) {
                        std::cerr << "llama-kld decode " << total << "/" << results.size() << " chunks\n";
                    }
                }
            } catch (...) {
                errors[lane] = std::current_exception();
                next         = results.size();
            }
        });
    }
    for (std::thread& lane : lanes) { lane.join(); }
    for (const std::exception_ptr& error : errors) {
        if (error) { std::rethrow_exception(error); }
    }
    llama::Summary summary;
    llama::PositionWriter rows(std::filesystem::path(options.out.string() + ".positions.csv"));
    double prefill_seconds = 0, decode_seconds = 0;
    std::vector<std::uint64_t> chunk_digests;
    for (std::size_t c = 0; c < results.size(); ++c) {
        chunk_digests.push_back(results[c].digest);
        for (std::uint32_t k = 0; k < rows_per_chunk; ++k) {
            summary.add(results[c].positions[k]);
            rows.add(static_cast<std::uint32_t>(c), half + k, results[c].positions[k]);
        }
        prefill_seconds += results[c].prefill_seconds;
        decode_seconds += results[c].decode_seconds;
    }
    const infernix::RuntimeStats stats = engine.runtime_stats();
    json meta                = provenance(options, nullptr);
    meta["arm"]              = "llama_decode";
    meta["chunks_scored"]    = results.size();
    meta["kld_definition"]   = options.observed_only ? "observed_bucket" : "full";
    meta["round_logits"]     = rounding_label(options);
    meta["cuda_graphs"]      = !options.no_cuda_graph;
    meta["route"]            = options.reproducible ? "reproducible" : "default";
    meta["fast_path_candidates"] = json::array();
    for (const infernix::FastPath path : options.candidates) { meta["fast_path_candidates"].push_back(infernix::fast_path_name(path)); }
    for (const infernix::FastPath path : options.exclusions) { meta["fast_path_exclusions"].push_back(infernix::fast_path_name(path)); }
    meta["kv_dtype"]         = options.kv;
    meta["logits_dtype"]     = options.logits;
    meta["concurrency"]      = options.concurrency;
    meta["spec"]             = infernix::product::speculative_backend_name(options.speculative.backend);
    meta["draft_tokens"]     = options.speculative.draft_tokens_auto ? json("auto") : json(options.speculative.draft_tokens);
    meta["ngram_draft_tokens"] = options.speculative.ngram_draft_tokens_auto ? json("auto")
                                                                             : json(options.speculative.ngram_draft_tokens);
    meta["draft_model"]      = options.speculative.draft_model.string();
    record_effective_speculation(meta, engine, stats);
    meta["preemptions"]      = stats.preemptions;
    meta["prefill_seconds"]  = prefill_seconds;
    meta["decode_seconds"]   = decode_seconds;
    llama_base_json(meta, options, header);
    meta["load"]    = load_json(engine);
    meta["seconds"] = seconds_since(started);
    finish_llama_arm(options, std::move(meta), summary, rows, chunk_digests,
                     options.observed_only ? "each step's observed ids, their log-probabilities' bits and the step's top log-probability's"
                                           : "each step's captured FP32 logits");
    return 0;
}

// Another base file (llama-perplexity --kl-divergence-base of llama.cpp's own logits, the same tokens) against
// --llama-base, by the arms' definitions: its log-probabilities are its codes' (those more than 16 below its
// maximum read as its floor).
int run_llama_compare(const Options& options) {
    if (options.out.empty() || options.llama_base.empty() || options.logits_file.empty()) {
        throw std::invalid_argument("llama-compare needs --llama-base, --logits and --out");
    }
    refuse_output_collisions(options, {".positions.csv", ".summary.txt", ".json"});
    llama::BaseReader base(options.llama_base);
    llama::BaseReader other(options.logits_file);
    const llama::BaseHeader& header = base.header();
    const llama::BaseHeader& theirs = other.header();
    if (header.context != theirs.context || header.vocab != theirs.vocab || header.chunks != theirs.chunks) {
        throw std::runtime_error("the base files hold different chunk geometries or vocabularies");
    }
    const auto mismatch = std::mismatch(header.tokens.begin(), header.tokens.end(), theirs.tokens.begin());
    if (mismatch.first != header.tokens.end()) {
        throw std::runtime_error("the base files hold different tokens (first at index " +
                                 std::to_string(mismatch.first - header.tokens.begin()) + ")");
    }
    const auto started      = std::chrono::steady_clock::now();
    const std::size_t words = header.row_words();
    llama::Summary summary;
    llama::PositionWriter rows(std::filesystem::path(options.out.string() + ".positions.csv"));
    std::vector<std::uint64_t> chunk_digests;
    for (std::int32_t c = 0; c < header.chunks; ++c) {
        const std::vector<std::uint16_t> base_rows  = base.next_chunk();
        const std::vector<std::uint16_t> other_rows = other.next_chunk();
        const std::span<const TokenId> chunk        = header.chunk(static_cast<std::size_t>(c));
        std::vector<llama::Position> positions(header.rows_per_chunk());
        parallel_for(positions.size(), options.threads, [&](std::size_t k) {
            const std::span<const std::uint16_t> row(base_rows.data() + k * words, words);
            const std::span<const std::uint16_t> evaluated(other_rows.data() + k * words, words);
            const TokenId target               = chunk[header.first_row() + k + 1];
            const std::vector<TokenId> support = llama::kl_support(row, header.vocab);
            std::vector<float> log_probs(support.size());
            for (std::size_t j = 0; j < support.size(); ++j) { log_probs[j] = llama::row_log_prob(evaluated, support[j]); }
            const bool same = llama::base_top(evaluated, header.vocab) == llama::base_top(row, header.vocab);
            positions[k]    = llama::compare_observed(row, header.vocab, support, log_probs, llama::row_log_prob(evaluated, target),
                                                      same, target);
        });
        for (std::uint32_t k = 0; k < header.rows_per_chunk(); ++k) {
            summary.add(positions[k]);
            rows.add(static_cast<std::uint32_t>(c), header.first_row() + k, positions[k]);
        }
        std::vector<std::uint64_t> row_digests(header.rows_per_chunk());
        for (std::uint32_t k = 0; k < header.rows_per_chunk(); ++k) {
            row_digests[k] = llama::output_digest(std::span<const std::uint16_t>(other_rows.data() + k * words, words));
        }
        chunk_digests.push_back(llama::output_digest(std::span<const std::uint64_t>(row_digests)));
    }
    base.finish();
    other.finish();
    json meta      = provenance(options, nullptr);
    meta["arm"]    = "llama_compare";
    meta["logits"] = std::filesystem::absolute(options.logits_file).string();
    llama_base_json(meta, options, header);
    meta["seconds"] = seconds_since(started);
    finish_llama_arm(options, std::move(meta), summary, rows, chunk_digests, "each row's 16-bit codes in the other base file");
    return 0;
}

// Another engine's logits (an adapter's, tools/quality/engines): binary32 rows of the base's vocabulary, the base's
// rows in order (chunk by chunk, positions n_ctx/2 .. n_ctx-2) for its first --chunks N (default all), from --rows
// FILE or - (standard input, as an adapter streams them), each scored as the prompt arms score Infernix's.
int run_llama_rows(const Options& options) {
    if (options.out.empty() || options.llama_base.empty() || options.rows_file.empty()) {
        throw std::invalid_argument("llama-rows needs --llama-base, --rows and --out");
    }
    refuse_output_collisions(options, {".positions.csv", ".summary.txt", ".json"});
    llama::BaseReader base(options.llama_base);
    const llama::BaseHeader& header = base.header();
    const std::int32_t chunks       = arm_chunks(options, header);
    std::ifstream file;
    std::istream* in = &std::cin;
    if (options.rows_file == "-") {
#ifdef _WIN32
        if (_setmode(_fileno(stdin), _O_BINARY) == -1) { throw std::runtime_error("cannot read standard input as binary"); }
#endif
        std::ios::sync_with_stdio(false);
    } else {
        file.open(options.rows_file, std::ios::binary);
        if (!file) { throw std::runtime_error("cannot read " + options.rows_file.string()); }
        in = &file;
    }
    const auto started                       = std::chrono::steady_clock::now();
    const std::vector<std::uint32_t> all_rows = llama_positions(header);
    // --stride S: the k-th row the stream holds is the chunk's scored row k * S (its base row k * S).
    std::vector<std::size_t> base_index;
    std::vector<std::uint32_t> positions;
    for (std::size_t k = 0; k < all_rows.size(); k += options.stride) {
        base_index.push_back(k);
        positions.push_back(all_rows[k]);
    }
    const auto vocab        = static_cast<std::size_t>(header.vocab);
    const std::size_t words = header.row_words();
    llama::Summary summary;
    llama::PositionWriter rows(std::filesystem::path(options.out.string() + ".positions.csv"));
    std::vector<float> logits(positions.size() * vocab);
    std::vector<std::uint64_t> chunk_digests;
    for (std::int32_t c = 0; c < chunks; ++c) {
        const std::vector<std::uint16_t> base_rows = base.next_chunk();
        const std::span<const TokenId> chunk       = header.chunk(static_cast<std::size_t>(c));
        in->read(reinterpret_cast<char*>(logits.data()), static_cast<std::streamsize>(logits.size() * sizeof(float)));
        if (!*in) { throw std::runtime_error("the rows end in chunk " + std::to_string(c) + " of " + std::to_string(chunks)); }
        std::vector<llama::Position> scored(positions.size());
        std::vector<std::uint64_t> row_digests(positions.size());
        parallel_for(positions.size(), options.threads, [&](std::size_t k) {
            const std::span<float> row(logits.data() + k * vocab, vocab);
            if (!std::all_of(row.begin(), row.end(), [](float value) { return std::isfinite(value) || value == -INFINITY; })) {
                throw std::runtime_error("chunk " + std::to_string(c) + " row " + std::to_string(k) + " holds a NaN or +inf logit");
            }
            if (!llama::has_finite_logit(row)) {
                throw std::runtime_error("chunk " + std::to_string(c) + " row " + std::to_string(k) +
                                         " holds no finite logit (every token masked)");
            }
            row_digests[k] = llama::output_digest(std::span<const float>(row));
            round_row(options, row);
            scored[k] = compare_row(row, std::span<const std::uint16_t>(base_rows.data() + base_index[k] * words, words),
                                    chunk[positions[k] + 1], static_cast<std::size_t>(c), k);
        });
        for (std::size_t k = 0; k < positions.size(); ++k) {
            summary.add(scored[k]);
            rows.add(static_cast<std::uint32_t>(c), positions[k], scored[k]);
        }
        chunk_digests.push_back(llama::output_digest(std::span<const std::uint64_t>(row_digests)));
    }
    if (in->peek() != std::char_traits<char>::eof()) { throw std::runtime_error("the rows hold more than the base's chunks"); }
    if (chunks == header.chunks) { base.finish(); }
    json meta             = provenance(options, nullptr);
    meta["arm"]           = "llama_rows";
    meta["kld_definition"] = "full";
    meta["round_logits"]   = rounding_label(options);
    meta["label"]         = options.label;
    meta["rows"]          = options.rows_file == "-" ? "-" : std::filesystem::absolute(options.rows_file).string();
    meta["chunks_scored"] = chunks;
    meta["stride"]        = options.stride;
    llama_base_json(meta, options, header);
    meta["seconds"] = seconds_since(started);
    finish_llama_arm(options, std::move(meta), summary, rows, chunk_digests, "each row's FP32 logits as the rows file holds them");
    return 0;
}

} // namespace

int main(int argc, char** argv) {
    // The build this binary is (tools/quality/engine_compare.py binds a run to it).
    if (argc == 2 && std::string_view(argv[1]) == "--version") {
#ifdef INFERNIX_BUILD_ID
        std::cout << INFERNIX_BUILD_ID << '\n';
#endif
        return 0;
    }
    try {
        const Options options = parse(argc, argv);
        const bool llama_format = options.format == "llama-kld";
        if (llama_format && options.command != "reference") { throw std::invalid_argument("--format belongs to reference"); }
        if (!options.llama_base.empty() && options.command != "prefill" && options.command != "decode" &&
            options.command != "llama-compare" && options.command != "llama-rows") {
            throw std::invalid_argument("--llama-base belongs to prefill, decode, llama-compare and llama-rows");
        }
        if (options.command == "reference") { return llama_format ? run_llama_reference(options) : run_reference(options); }
        if (options.command == "verify") { return run_verify(options); }
        if (options.command == "prefill") { return options.llama_base.empty() ? run_prefill(options) : run_llama_prefill(options); }
        if (options.command == "decode") { return options.llama_base.empty() ? run_decode(options) : run_llama_decode(options); }
        if (options.command == "llama-compare") { return run_llama_compare(options); }
        if (options.command == "llama-rows") { return run_llama_rows(options); }
        if (options.command == "capture") { return run_capture(options, options.capture_tokens, options.capture_every); }
        if (options.command == "mask") { return run_mask(options); }
        throw std::invalid_argument("unknown command " + options.command);
    } catch (const std::exception& error) {
        std::cerr << "infernix-certify: " << error.what() << '\n';
        return 2;
    }
}
