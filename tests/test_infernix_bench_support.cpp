#include "infernix_bench_support.h"

#include "bench_io.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <iostream>
#include <filesystem>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace {

using Json   = nlohmann::json;
namespace qb = infernix::bench;

int fail(std::string_view message) {
    std::cerr << message << '\n';
    return 1;
}

int expect(bool value, std::string_view label) { return value ? 0 : fail(label); }

int expect_u32(std::uint32_t actual, std::uint32_t expected, std::string_view label) {
    if (actual == expected) { return 0; }
    std::cerr << label << " expected " << expected << ", got " << actual << '\n';
    return 1;
}

int expect_string(std::string_view actual, std::string_view expected, std::string_view label) {
    if (actual == expected) { return 0; }
    std::cerr << label << " expected `" << expected << "`, got `" << actual << "`\n";
    return 1;
}

int expect_near(double actual, double expected, std::string_view label) {
    if (std::abs(actual - expected) < 1e-6) { return 0; }
    std::cerr << label << " expected " << expected << ", got " << actual << '\n';
    return 1;
}

template <typename Exception, typename Fn>
int expect_throws(Fn&& fn, std::string_view label) {
    try {
        fn();
    } catch (const Exception&) { return 0; }
    return fail(std::string(label) + " did not throw");
}

qb::BenchOptions parse_for_test(std::vector<std::string> arguments) {
    std::vector<char*> argv;
    argv.reserve(arguments.size());
    for (std::string& argument : arguments) { argv.push_back(argument.data()); }
    return qb::parse_args(static_cast<int>(argv.size()), argv.data());
}

int test_cli_contract() {
    int failures = 0;
    const auto choices =
        parse_for_test({"bench", "--weights", "model.ninfer", "--choice", "", "--choice", "a|b",
                        "--concurrency", "2", "--mixed-constraints"});
    failures += expect(choices.constraint == infernix::OutputConstraint::choice({"", "a|b"}) &&
                           choices.mixed_constraints,
                       "choice flags retain literal candidates in mixed batches");
    failures +=
        expect(parse_for_test({"bench", "--weights", "model.ninfer", "--regex", ""}).constraint ==
                   infernix::OutputConstraint::regex(""),
               "empty regex remains an active constraint");
    for (const auto& flags :
         std::vector<std::vector<std::string>>{{"--choice", "yes", "--regex", "yes"},
                                               {"--regex", "", "--choice", "yes"},
                                               {"--json-object", "--choice", "yes"}}) {
        failures += expect_throws<std::invalid_argument>(
            [&] {
                std::vector<std::string> arguments{"bench", "--weights", "model.ninfer"};
                arguments.insert(arguments.end(), flags.begin(), flags.end());
                (void)parse_for_test(std::move(arguments));
            },
            "conflicting benchmark constraints");
    }
    failures += expect(parse_for_test({"infernix_bench", "--weights", "model.ninfer"}).rope_yarn_factor == 1.0F,
                       "benchmark YaRN defaults off");
    for (const auto* factor : {"1", "2.5", "4"}) {
        const auto yarn = parse_for_test({"infernix_bench", "--weights", "model.ninfer", "--rope-yarn-factor", factor});
        failures += expect(yarn.rope_yarn_factor == std::stof(factor) && !yarn.max_context,
                           "YaRN preserves factor without overriding benchmark auto-context");
    }
    for (const auto* factor : {"0", "0.99", "4.01", "-1", "nan", "inf", "-inf", "1e999", "2x", ""}) {
        failures += expect_throws<std::invalid_argument>([&] {
            (void)parse_for_test({"infernix_bench", "--weights", "model.ninfer", "--rope-yarn-factor", factor});
        }, "invalid benchmark YaRN factor");
    }
    failures += expect_throws<std::invalid_argument>([] {
        (void)parse_for_test({"infernix_bench", "--weights", "model.ninfer", "--rope-yarn-factor"});
    }, "missing benchmark YaRN factor");
    failures += expect(qb::usage_text("infernix_bench").find("--rope-yarn-factor") != std::string::npos,
                       "benchmark help includes YaRN");
    // Exact prompts and sampling (the Basalt fixture runs, tools/bench/basalt_parity.py).
    const auto fixture = parse_for_test({"infernix_bench", "--weights", "model.ninfer", "--prompt-ids", "conv.ids",
                                         "-n", "1200", "--temperature", "0.6", "--top-p", "0.95", "--top-k", "20",
                                         "--seed", "7", "--stop-at-eos", "--route-trace", "routes.bin"});
    failures += expect(fixture.prompt_ids_path == "conv.ids" && fixture.temperature == 0.6F && fixture.top_p == 0.95F &&
                           fixture.top_k == 20 && !fixture.min_p && fixture.seed == 7 && fixture.stop_at_eos &&
                           fixture.route_trace_path == "routes.bin",
                       "exact-prompt and sampling options");
    for (const auto& flags : std::vector<std::vector<std::string>>{{"--prompt-ids", "a.ids", "-p", "512"},
                                                                    {"--prompt-ids", "a.ids", "-pg", "512,64"},
                                                                    {"--prompt-ids", "a.ids"},
                                                                    {"--prompt-ids", "a.ids", "-n", "8", "--corpus-offset", "3"},
                                                                    {"--top-k", "20"},
                                                                    {"--temperature", "2.5"},
                                                                    {"--top-p", "1.5", "--temperature", "1"},
                                                                    {"--seed", "-1"}}) {
        failures += expect_throws<std::invalid_argument>(
            [&] {
                std::vector<std::string> arguments{"infernix_bench", "--weights", "model.ninfer"};
                arguments.insert(arguments.end(), flags.begin(), flags.end());
                (void)parse_for_test(std::move(arguments));
            },
            "invalid exact-prompt or sampling options");
    }
    const qb::BenchOptions parsed = parse_for_test({
        "infernix_bench",
        "--weights",
        "model.ninfer",
        "-p",
        "128,512",
        "-n",
        "64",
        "-pg",
        "2048,128",
        "-r",
        "3",
        "--warmup",
        "2",
        "--max-ctx",
        "4096",
        "--prefill-chunk",
        "128",
        "--kv-dtype",
        "int8",
        "--spec",
        "mtp",
        "--draft-tokens",
        "5",
        "--lm-head-draft",
        "--device",
        "1",
        "--no-cuda-graph",
        "--profile-measured",
        "--output",
        "json",
        "--output-file",
        "report.json",
    });

    failures += expect_string(parsed.artifact_path, "model.ninfer", "artifact path");
    failures += expect(parsed.n_prompt == std::vector<int>({128, 512}), "prompt list");
    failures += expect(parsed.n_gen == std::vector<int>({64}), "generation list");
    failures += expect(parsed.prompt_gen == std::vector<std::pair<int, int>>({{2048, 128}}),
                       "combined list");
    failures += expect(parsed.repetitions == 3 && parsed.warmup == 2, "repetition settings");
    failures += expect(parsed.max_context == std::optional<std::uint32_t>(4096), "max context");
    failures += expect(parsed.prefill_chunk == 128, "prefill chunk");
    failures += expect(parsed.kv_cache == infernix::KvCacheStorage::Int8Group64, "INT8 KV");
    failures += expect(parsed.speculative.draft_tokens == 5, "MTP window");
    failures += expect(parsed.speculative.proposal_head == infernix::ProposalHead::Optimized,
                       "optimized proposal head");
    failures += expect(infernix::bench::BenchOptions{}.speculative.proposal_head == infernix::ProposalHead::Auto,
                       "the bench's drafting head is not automatic by default");
    failures += expect(parsed.device == 1 && !parsed.use_cuda_graph, "device and graph settings");
    failures += expect(parsed.profile_measured, "profile-measured flag");
    failures +=
        expect(parsed.output == qb::OutputFormat::Json && parsed.output_file == "report.json",
               "output settings");

    for (const auto k : {1U, 7U, 15U}) {
        const auto dflash2 =
            parse_for_test({"infernix_bench", "--weights", "model.ninfer", "--spec", "dflash2",
                            "--draft-tokens", std::to_string(k), "--lm-head-draft"});
        failures += expect(dflash2.speculative.backend == infernix::SpeculativeBackend::DFlash2 &&
                               dflash2.speculative.draft_tokens == k,
                           "DFlash2 benchmark window");
    }
    failures += expect_throws<std::invalid_argument>(
        [] {
            (void)parse_for_test({"infernix_bench", "--weights", "model.ninfer", "--spec", "dflash2",
                                  "--draft-tokens", "16"});
        },
        "unsupported DFlash2 window");
    const auto defaults = qb::expand_tests(qb::BenchOptions{});
    failures += expect(parse_for_test({"infernix_bench", "--weights", "model.ninfer"})
                               .speculative.ngram_draft_tokens == 0,
                       "ngram is disabled by default");
    // --ngram-residency: the Engine's residency, auto unless set.
    failures += expect(parse_for_test({"infernix_bench", "--weights", "model.ninfer"}).ngram_residency ==
                           infernix::NgramResidency::Auto,
                       "n-gram residency defaults to auto");
    failures += expect(parse_for_test({"infernix_bench", "--weights", "model.ninfer", "--ngram-residency", "ram"})
                                   .ngram_residency == infernix::NgramResidency::Ram &&
                           parse_for_test({"infernix_bench", "--weights", "model.ninfer", "--ngram-residency", "volume"})
                                   .ngram_residency == infernix::NgramResidency::Volume,
                       "--ngram-residency ram and volume");
    failures += expect_throws<std::invalid_argument>(
        [] { (void)parse_for_test({"infernix_bench", "--weights", "model.ninfer", "--ngram-residency", "disk"}); },
        "--ngram-residency rejects other values");
    // --expert-state: absent seeds from the calibrated order (no file), off starts empty, a path warm-starts.
    {
        const auto absent = parse_for_test({"infernix_bench", "--weights", "model.ninfer"});
        const auto off    = parse_for_test({"infernix_bench", "--weights", "model.ninfer", "--expert-state", "off"});
        const auto file   = parse_for_test({"infernix_bench", "--weights", "model.ninfer", "--expert-state", "s.expert-state"});
        failures += expect(absent.expert_state_path.empty() && !absent.expert_state_off, "--expert-state absent: the calibrated seed");
        failures += expect(off.expert_state_path.empty() && off.expert_state_off, "--expert-state off: an empty cache");
        failures += expect(file.expert_state_path == "s.expert-state" && !file.expert_state_off, "--expert-state FILE");
    }
    // --ram-free-mib: 4 GiB by default.
    failures += expect(parse_for_test({"infernix_bench", "--weights", "model.ninfer"}).ram_free_bytes == (4096ULL << 20),
                       "--ram-free-mib defaults to 4 GiB");
    // --a8-activations: off by default, a flag without a value.
    failures += expect(!parse_for_test({"infernix_bench", "--weights", "model.ninfer"}).a8_activations &&
                           parse_for_test({"infernix_bench", "--weights", "model.ninfer", "--a8-activations"}).a8_activations,
                       "--a8-activations is an opt-in flag");
    failures += expect(!parse_for_test({"infernix_bench", "--weights", "model.ninfer"}).q8_weights &&
                           parse_for_test({"infernix_bench", "--weights", "model.ninfer", "--q8-weights"}).q8_weights,
                       "--q8-weights is an opt-in flag");
    failures += expect(parse_for_test({"bench", "--weights", "m.infernix", "--weight-set", "served"}).weight_set ==
                           infernix::Mistral5Weights::Served, "benchmark selects served weights independently of the artifact");
    failures += expect_throws<std::invalid_argument>(
        [] { (void)parse_for_test({"bench", "--weights", "m.infernix", "--weight-set", "q4"}); },
        "unknown weight set refused");
    for (const std::string backend : {"mtp", "dflash", "dflash2"}) {
        for (unsigned width = 0; width <= 63; ++width) {
            for (const unsigned minimum : {4U, 12U, 64U}) {
                const auto parsed_ngram = parse_for_test(
                    {"infernix_bench", "--weights", "model.ninfer", "--spec", backend,
                     "--draft-tokens", "5", "--ngram-draft-tokens", std::to_string(width),
                     "--ngram-min-match", std::to_string(minimum)});
                failures += expect(parsed_ngram.speculative.draft_tokens == 5 &&
                                       parsed_ngram.speculative.ngram_draft_tokens == width &&
                                       parsed_ngram.speculative.ngram_min_match == minimum,
                                   "independent neural and ngram benchmark options");
            }
        }
    }
    // --spec auto takes the automatic draft length with or without --draft-tokens auto, in either order.
    for (const std::vector<std::string>& spec : std::vector<std::vector<std::string>>{
             {"--spec", "auto"}, {"--spec", "auto", "--draft-tokens", "auto"}, {"--draft-tokens", "auto", "--spec", "auto"}}) {
        std::vector<std::string> command{"infernix_bench", "--weights", "model.ninfer"};
        command.insert(command.end(), spec.begin(), spec.end());
        bool parsed = false;
        try {
            const auto options = parse_for_test(std::move(command));
            parsed = options.speculative.backend_auto && options.speculative.draft_tokens_auto;
        } catch (const std::exception&) {}
        failures += expect(parsed, "--spec auto implies --draft-tokens auto in infernix_bench");
    }
    // --spec-min-p: unset keeps the model default; a probability in [0,1] with MTP only.
    failures += expect(!parse_for_test({"infernix_bench", "--weights", "model.ninfer", "--spec", "mtp",
                                        "--draft-tokens", "3"})
                            .speculative.draft_min_p,
                       "--spec-min-p defaults to the model's value");
    for (const std::string p : {"0", "0.35", "1"}) {
        const auto gated = parse_for_test(
            {"infernix_bench", "--weights", "model.ninfer", "--spec", "mtp", "--draft-tokens", "3", "--spec-min-p", p});
        failures += expect(gated.speculative.draft_min_p && *gated.speculative.draft_min_p == std::stof(p),
                           "--spec-min-p keeps its probability");
    }
    for (const auto arguments : std::vector<std::vector<std::string>>{
             {"--spec", "mtp", "--draft-tokens", "3", "--spec-min-p", "-0.1"},
             {"--spec", "mtp", "--draft-tokens", "3", "--spec-min-p", "1.5"},
             {"--spec", "mtp", "--draft-tokens", "3", "--spec-min-p", "half"},
             {"--spec", "dflash", "--draft-tokens", "3", "--spec-min-p", "0.5"},
             {"--spec-min-p", "0.5"}}) {
        failures += expect_throws<std::invalid_argument>(
            [&] {
                std::vector<std::string> command{"infernix_bench", "--weights", "model.ninfer"};
                command.insert(command.end(), arguments.begin(), arguments.end());
                (void)parse_for_test(std::move(command));
            },
            "invalid --spec-min-p benchmark options");
    }
    // Copy proposals without a neural drafter parse: which drafter combinations a model verifies is
    // its Program's decision (Qwen3.5 refuses them at startup; Qwen3.8-Flash-Next accepts them).
    failures += expect(parse_for_test({"infernix_bench", "--weights", "model.ninfer", "--ngram-draft-tokens", "15"})
                               .speculative.ngram_draft_tokens == 15,
                       "ngram drafts without a neural drafter parse");
    for (const auto arguments : std::vector<std::vector<std::string>>{
             {"--spec", "mtp", "--ngram-draft-tokens", "64"},
             {"--spec", "mtp", "--ngram-draft-tokens", "-1"},
             {"--spec", "mtp", "--ngram-draft-tokens", "1.5"},
             {"--spec", "mtp", "--ngram-draft-tokens", "31", "--ngram-min-match", "3"},
             {"--spec", "mtp", "--ngram-draft-tokens", "31", "--ngram-min-match", "65"},
             {"--spec", "mtp", "--ngram-draft-tokens"}}) {
        failures += expect_throws<std::invalid_argument>(
            [&] {
                std::vector<std::string> command{"infernix_bench", "--weights", "model.ninfer"};
                command.insert(command.end(), arguments.begin(), arguments.end());
                (void)parse_for_test(std::move(command));
            },
            "invalid ngram benchmark options");
    }
    failures +=
        expect(qb::usage_text("infernix_bench").find("--ngram-draft-tokens") != std::string::npos &&
                   qb::usage_text("infernix_bench").find("--ngram-min-match") != std::string::npos &&
                   qb::usage_text("infernix_bench").find("copy proposals 1..63") != std::string::npos,
               "benchmark help describes ngram options");
    failures +=
        expect(defaults.size() == 2 && defaults[0].label == "pp512" && defaults[1].label == "tg128",
               "default pp/tg matrix");
    failures += expect(qb::usage_text("infernix_bench").find("artifact.ninfer") != std::string::npos,
                       "help names native artifact");
    failures += expect(parse_for_test({"infernix_bench", "--help"}).help_requested, "help flag");

    failures += expect_throws<std::invalid_argument>([] { (void)parse_for_test({"infernix_bench"}); },
                                                     "missing artifact");
    failures += expect_throws<std::invalid_argument>(
        [] {
            (void)parse_for_test({"infernix_bench", "--weights", "model.ninfer", "--lm-head-draft"});
        },
        "optimized head without a backend");
    failures += expect_throws<std::invalid_argument>(
        [] {
            (void)parse_for_test({"infernix_bench", "--weights", "model.ninfer", "--spec", "mtp",
                                  "--draft-tokens", "8"});
        },
        "unsupported MTP window");
    {
        const auto automatic = parse_for_test(
            {"infernix_bench", "--weights", "model.ninfer", "--spec", "mtp", "--draft-tokens", "auto"});
        failures += expect(automatic.speculative.draft_tokens_auto && automatic.speculative.draft_tokens == 0,
                           "automatic MTP draft length");
    }
    failures += expect_throws<std::invalid_argument>(
        [] {
            (void)parse_for_test(
                {"infernix_bench", "--weights", "model.ninfer", "--prefill-chunk", "129"});
        },
        "misaligned prefill chunk");
    const qb::BenchOptions fp8 =
        parse_for_test({"infernix_bench", "--weights", "model.ninfer", "--kv-dtype", "fp8"});
    failures += expect(parse_for_test({"infernix_bench", "--weights", "model.ninfer", "--logits-dtype", "bf16"})
                               .logits_dtype == infernix::LogitsDtype::BF16,
                       "BF16 logits");
    failures += expect(fp8.kv_cache == infernix::KvCacheStorage::Fp8E4M3Row256, "FP8 KV");
    const qb::BenchOptions nvfp4 =
        parse_for_test({"infernix_bench", "--weights", "model.ninfer", "--kv-dtype", "nvfp4"});
    failures += expect(nvfp4.kv_cache == infernix::KvCacheStorage::Nvfp4Group16, "NVFP4 KV");
    const qb::BenchOptions k8v4 =
        parse_for_test({"infernix_bench", "--weights", "model.ninfer", "--kv-dtype", "k8v4"});
    failures += expect(k8v4.kv_cache == infernix::KvCacheStorage::Fp8KeyNvfp4Value, "K8V4 KV");
    failures += expect(qb::usage_text("infernix_bench").find("nvfp4|k8v4") != std::string::npos,
                       "benchmark help omits new KV modes");
    failures += expect_string(qb::kv_cache_name(infernix::KvCacheStorage::Nvfp4Group16), "nvfp4",
                              "NVFP4 report name");
    failures += expect_string(qb::kv_cache_name(infernix::KvCacheStorage::Fp8KeyNvfp4Value), "k8v4",
                              "K8V4 report name");
    failures += expect(parse_for_test({"infernix_bench", "--weights", "model.ninfer", "--kv-dtype",
                                       "vq2"})
                               .kv_cache == infernix::KvCacheStorage::Vq2,
                       "VQ2 KV");
    failures += expect(parse_for_test({"infernix_bench", "--weights", "model.ninfer", "--kv-dtype",
                                       "k4v2"})
                               .kv_cache == infernix::KvCacheStorage::Q4KeyVq2Value,
                       "K4V2 KV");
    failures += expect_string(qb::kv_cache_name(infernix::KvCacheStorage::Vq2), "vq2",
                              "VQ2 report name");
    failures += expect_string(qb::kv_cache_name(infernix::KvCacheStorage::Q4KeyVq2Value), "k4v2",
                              "K4V2 report name");
    failures += expect(parse_for_test({"infernix_bench", "--weights", "model.ninfer", "--kv-dtype",
                                       "bf16p"})
                               .kv_cache == infernix::KvCacheStorage::Bf16Packed,
                       "packed BF16 KV");
    failures += expect_string(qb::kv_cache_name(infernix::KvCacheStorage::Bf16Packed), "bf16p",
                              "packed BF16 report name");
    failures += expect(!parse_for_test({"infernix_bench", "--weights", "model.ninfer"}).kv_window_cache &&
                           parse_for_test({"infernix_bench", "--weights", "model.ninfer", "--kv-window-dtype", "bf16p"})
                                   .kv_window_cache == infernix::KvCacheStorage::Bf16Packed,
                       "--kv-window-dtype (default auto)");
    failures += expect_throws<std::invalid_argument>(
        [] {
            (void)parse_for_test({"infernix_bench", "--weights", "model.ninfer", "--kv-window-dtype", "fp8"});
        },
        "unsupported window storage");
    failures += expect_throws<std::invalid_argument>(
        [] {
            (void)parse_for_test(
                {"infernix_bench", "--weights", "model.ninfer", "--kv-dtype", "fp4"});
        },
        "unsupported KV storage");
    return failures;
}

int test_measurement_contract() {
    int failures = 0;
    const infernix::SpeculativeOptions mtp5{.backend = infernix::SpeculativeBackend::Mtp, .draft_tokens = 5};
    const qb::BenchTest pp{qb::TestKind::Prefill, 512, 0, "pp512"};
    const qb::BenchTest tg{qb::TestKind::Decode, 0, 128, "tg128"};
    const qb::BenchTest combined{qb::TestKind::PrefillDecode, 2048, 128, "pp2048+tg128"};

    failures += expect_u32(pp.requested_output_tokens(), 1, "pp begin output");
    failures += expect_u32(tg.requested_output_tokens(), 129, "tg begin plus G outputs");
    failures +=
        expect_u32(combined.requested_output_tokens(), 129, "combined begin plus G outputs");
    failures += expect_u32(pp.required_context({}), 512, "pp context");
    failures += expect_u32(pp.required_context(mtp5), 522, "MTP pp context");
    failures += expect_u32(tg.required_context({}), 129, "tg context");
    failures += expect_u32(tg.required_context(mtp5), 139, "MTP tg context");
    failures += expect_u32(combined.required_context(mtp5), 2186, "MTP combined context");
    failures +=
        expect_u32(qb::decode_graph_prime_output_tokens(mtp5), 13, "MTP graph-prime outputs");
    failures +=
        expect_u32(qb::decode_graph_prime_required_context(mtp5), 23, "MTP graph-prime context");

    const std::vector<qb::BenchTest> matrix = {pp, tg, combined};
    failures +=
        expect_u32(qb::resolve_max_context(matrix, std::nullopt, mtp5, true), 2186, "auto context");
    failures +=
        expect_u32(qb::resolve_max_context(matrix, std::optional<std::uint32_t>(4096), mtp5, true),
                   4096, "explicit context");
    failures += expect_throws<std::invalid_argument>(
        [&] {
            (void)qb::resolve_max_context(matrix, std::optional<std::uint32_t>(2048), mtp5, true);
        },
        "undersized context");
    const infernix::SpeculativeOptions dflash2{.backend = infernix::SpeculativeBackend::DFlash2, .draft_tokens = 15};
    failures +=
        expect_u32(combined.required_context(dflash2), 2176, "DFlash2 uses no MTP lookahead KV");
    failures += expect_u32(qb::decode_graph_prime_required_context(dflash2), 33,
                           "DFlash2 full rounds fit the prime context");
    failures += expect_string(qb::decode_path_name(true, dflash2), "dflash2_cuda_graph",
                              "DFlash2 report route");
    auto mtp_ngram                  = mtp5;
    mtp_ngram.ngram_draft_tokens    = 31;
    auto dflash_ngram               = dflash2;
    dflash_ngram.ngram_draft_tokens = 31;
    failures += expect_u32(qb::decode_graph_prime_output_tokens(mtp_ngram), 65,
                           "wide MTP/ngram graph-prime output budget");
    failures += expect_u32(qb::decode_graph_prime_required_context(mtp_ngram), 75,
                           "wide MTP/ngram graph-prime context includes neural KV margin");
    failures += expect_u32(qb::decode_graph_prime_required_context(dflash_ngram), 65,
                           "wide DFlash2/ngram graph-prime context");
    const std::vector<qb::BenchTest> tiny{{qb::TestKind::Decode, 0, 1, "tg1"}};
    failures += expect_u32(qb::resolve_max_context(tiny, std::nullopt, mtp_ngram, true), 75,
                           "tiny benchmark auto-sizing reserves the wide graph prime");
    failures += expect_throws<std::invalid_argument>(
        [&] { (void)qb::resolve_max_context(tiny, 74, mtp_ngram, true); },
        "explicit benchmark capacity must fit the wide graph prime");
    mtp_ngram.ngram_draft_tokens    = 63;
    dflash_ngram.ngram_draft_tokens = 63;
    failures += expect_u32(qb::decode_graph_prime_output_tokens(mtp_ngram), 129,
                           "NG63 graph prime reserves two full verification rounds");
    failures += expect_u32(qb::decode_graph_prime_required_context(mtp_ngram), 139,
                           "NG63 MTP graph-prime context includes neural KV margin");
    failures += expect_u32(qb::decode_graph_prime_required_context(dflash_ngram), 129,
                           "NG63 DFlash2 graph-prime context");
    failures += expect_u32(qb::resolve_max_context(tiny, std::nullopt, mtp_ngram, true), 139,
                           "tiny benchmark reserves the NG63 graph prime");
    failures += expect_throws<std::invalid_argument>(
        [&] { (void)qb::resolve_max_context(tiny, 138, mtp_ngram, true); },
        "explicit benchmark capacity must fit the NG63 graph prime");
    return failures;
}

infernix::GenerationTimings timings(double prepare, double prefill, double decode, double total) {
    return {.prepare_seconds = prepare,
            .vision_seconds  = 0.0,
            .prefill_seconds = prefill,
            .decode_seconds  = decode,
            .total_seconds   = total};
}

infernix::SpeculativeStats speculative(std::uint64_t rounds, std::uint64_t drafted,
                                     std::uint64_t accepted, std::uint64_t fallback,
                                     std::vector<std::uint64_t> per_position) {
    return {.backend               = infernix::SpeculativeBackend::Mtp,
            .enabled               = true,
            .draft_window          = 5,
            .rounds                = rounds,
            .drafted_tokens        = drafted,
            .accepted_tokens       = accepted,
            .fallback_steps        = fallback,
            .accepted_per_position = std::move(per_position)};
}

std::vector<qb::TestResult> sample_results() {
    qb::TestResult pp;
    pp.test = {qb::TestKind::Prefill, 512, 0, "pp512"};
    pp.reps = {{timings(0.01, 0.5, 0.0, 0.52), speculative(0, 0, 0, 0, {0, 0, 0, 0, 0}), 1},
               {timings(0.02, 0.25, 0.0, 0.28), speculative(0, 0, 0, 0, {0, 0, 0, 0, 0}), 1}};
    pp.workspace_peak_bytes           = 5ULL * 1024ULL * 1024ULL * 1024ULL;
    pp.workspace_allocator_peak_bytes = 4ULL * 1024ULL * 1024ULL;
    pp.prefill_shared_units           = 3;

    qb::TestResult tg;
    tg.test = {qb::TestKind::Decode, 0, 3, "tg3"};
    tg.reps = {{timings(0.01, 0.1, 0.5, 0.62), speculative(1, 5, 5, 0, {1, 1, 1, 1, 1}), 4},
               {timings(0.02, 0.1, 1.0, 1.13), speculative(0, 0, 0, 3, {0, 0, 0, 0, 0}), 4}};
    tg.workspace_peak_bytes                      = 1024ULL * 1024ULL;
    tg.workspace_allocator_peak_bytes            = 512ULL * 1024ULL;
    tg.reps[0].speculative.ngram_rounds          = 1;
    tg.reps[0].speculative.ngram_drafted_tokens  = 5;
    tg.reps[0].speculative.ngram_accepted_tokens = 5;
    return {std::move(pp), std::move(tg)};
}

qb::BenchEnvironment sample_environment() {
    qb::BenchEnvironment env;
    env.gpu_name                 = "RTX 5090";
    env.cuda_runtime_version     = "13.1";
    env.cuda_driver_version      = "590.1";
    env.device_id                = 0;
    env.artifact_path            = "model.ninfer";
    env.artifact_file_size_bytes = 17500000000ULL;
    env.load                     = {.architecture         = "Qwen3_5ForCausalLM",
                                    .model_name           = "qwen3.6-27b",
                                    .prefill_signature    = "groupwise-int",
                                    .load_seconds         = 2.5,
                                    .upload_seconds       = 2.0,
                                    .artifact_bytes_read  = 17500000000ULL,
                                    .host_to_device_bytes = 17400000000ULL,
                                    .peak_staging_bytes   = 134217728ULL,
                                    .device_object_count  = 1118,
                                    .host_object_count    = 6};
    env.memory.device            = 0;
    env.memory.max_context       = 4096;
    env.memory.kv_capacity       = 8192;
    env.memory.kv_cache          = infernix::KvCacheStorage::Int8Group64;
    env.memory.weights           = {17400000000ULL, 17400000000ULL, 17400000000ULL};
    env.memory.sequence          = {2000000000ULL, 1900000000ULL, 1900000000ULL};
    env.memory.workspace         = {100000000ULL, 0, 0};
    env.memory.vision_workspace  = infernix::VisionWorkspaceMemorySummary{
         .aggregate_prompt_tokens = 4096,
         .max_item_tokens         = 4096,
         .general_capacity_bytes  = 75000000ULL,
         .encode_peak_bytes       = 90000000ULL,
         .handoff_offset_bytes    = 75000000ULL,
         .handoff_capacity_bytes  = 25000000ULL,
         .handoff_active_bytes    = 0,
         .handoff_peak_bytes      = 20000000ULL,
    };
    env.memory.cuda_graph_allowance_bytes = 150000000ULL;
    env.memory.kv_payload_bytes           = 123456ULL;
    env.rope_yarn_factor                  = 2.5F;
    env.max_context                       = 4096;
    env.prefill_chunk                     = 1024;
    env.kv_cache                          = infernix::KvCacheStorage::Int8Group64;
    env.speculative.backend               = infernix::SpeculativeBackend::Mtp;
    env.speculative.draft_tokens          = 5;
    env.speculative.ngram_draft_tokens    = 31;
    env.speculative.ngram_min_match       = 12;
    env.speculative.proposal_head         = infernix::ProposalHead::Optimized;
    env.use_cuda_graph                    = true;
    env.decode_graph_primed               = true;
    env.decode_graph_prime_output_tokens  = 65;
    env.repetitions                       = 2;
    env.warmup                            = 1;
    env.corpus_path                       = "bench/fixtures/bench_corpus.ids";
    env.corpus_tokens                     = 65536;
    return env;
}

int test_report_contract() {
    int failures                   = 0;
    const qb::BenchEnvironment env = sample_environment();
    const auto results             = sample_results();
    Json report;
    try {
        report = Json::parse(qb::format_json(env,
                                             std::vector<std::string>{"infernix_bench", "--weights", "model.ninfer",
                                                                      "--spec", "mtp", "--draft-tokens", "5",
                                                                      "--ngram-draft-tokens", "31"},
                                             results));
    } catch (const nlohmann::json::exception& error) {
        return fail(std::string("invalid benchmark JSON: ") + error.what());
    }

    failures += expect(report.at("config").at("rope_yarn_factor") == 2.5,
                       "report preserves runtime YaRN factor");
    failures += expect(report.at("schema_version") == 33 && report.at("config").at("weight_set").is_null(),
                       "report schema v33, weight set absent on other families");
    auto nano = env;
    nano.load.weights_converted_at_load.emplace().weight_set = "exact";
    nano.memory.expert_cache.emplace().frames = 322;
    auto measured = results;
    measured.front().reps.front().timings.prompt_wall_seconds = 0.037;
    measured.front().reps.front().timings.generation_wall_seconds = 1.125;
    measured.front().reps.front().expert_cache = infernix::ExpertCacheStats{81, 31, 21, 6};
    const auto interval = Json::parse(qb::format_json(nano, {"bench"}, measured));
    const auto& timings = interval["tests"][0]["reps"][0]["timings"];
    failures += expect(timings.at("prompt_wall_seconds") == 0.037 && timings.at("generation_wall_seconds") == 1.125,
                       "report separates prompt and generation wall intervals");
    failures += expect(interval["memory"]["expert_frames"] == 322 &&
                       interval["tests"][0]["reps"][0]["expert_cache_interval"]["decode_hits"] == 6,
                       "benchmark records the frame count and the per-request hit interval");
    failures += expect(Json::parse(qb::format_json(nano, {"bench"}, results)).at("config").at("weight_set") == "exact" &&
                           qb::format_csv(nano, results).find(",exact,") != std::string::npos &&
                           qb::format_table(nano, results).find(" weight_set=exact") != std::string::npos,
                       "resolved weight set in every benchmark format");
    failures += expect(report.at("load").at("loop_adapter") == "", "no loop adapter: none named in load");
    failures += expect(report.at("config").at("prefill_groups") == true &&
                           report.at("config").at("dynamic_ablation") == false,
                       "report records --prefill-groups and --dynamic-ablation");
    failures += expect(report.at("config").at("kv_window_cache") == "auto", "report records the windows' KV format");
    failures += expect(report.at("config").at("lora") == "" && report.at("load").at("lora_adapter") == "" &&
                           report.at("memory").at("adapter_bytes") == 0 &&
                           report.at("memory").at("draft_screen_bytes") == 0,
                       "no adapter: an empty path and no bytes beside the weights");
    auto lora_env                      = env;
    lora_env.lora_path                 = "C:/adapters/pi";
    lora_env.load.lora_adapter         = "C:/adapters/pi: 64 attention and 192 MLP projections";
    lora_env.memory.adapter_bytes      = 318767104ULL;
    lora_env.memory.draft_screen_bytes = 357600000ULL;
    lora_env.memory.cuda_graph_measured_bytes = 31457280ULL;
    const Json lora = Json::parse(qb::format_json(lora_env, std::vector<std::string>{"infernix_bench", "--lora", "C:/adapters/pi"}, results));
    failures += expect(lora.at("config").at("lora") == "C:/adapters/pi" &&
                           lora.at("load").at("lora_adapter") == lora_env.load.lora_adapter &&
                           lora.at("memory").at("adapter_bytes") == 318767104ULL &&
                           lora.at("memory").at("draft_screen_bytes") == 357600000ULL &&
                           lora.at("memory").at("cuda_graph_measured_bytes") == 31457280ULL,
                       "report records the adapter, the bytes beside the weights and the graphs' memory");
    const std::string lora_table = qb::format_table(lora_env, results);
    failures += expect(lora_table.find(", LoRA adapter ") != std::string::npos &&
                           lora_table.find(" lora=C:/adapters/pi") != std::string::npos,
                       "the table names the adapter in its memory and config lines");
    failures += expect(report.at("config").at("ablate") == "" && report.at("load").at("ablate_sidecar") == "",
                       "no ablation sidecar: an empty path and no sidecar named");
    auto ablate_env                = env;
    ablate_env.ablate_sidecar_path = "C:/sidecars/refusal-cut.safetensors";
    ablate_env.load.ablate_sidecar = "C:/sidecars/refusal-cut.safetensors: v3, one shared direction";
    const Json ablate = Json::parse(qb::format_json(
        ablate_env, std::vector<std::string>{"infernix_bench", "--ablate", "C:/sidecars/refusal-cut.safetensors"}, results));
    failures += expect(ablate.at("config").at("ablate") == "C:/sidecars/refusal-cut.safetensors" &&
                           ablate.at("load").at("ablate_sidecar") == ablate_env.load.ablate_sidecar,
                       "report records the ablation sidecar and what the Engine applied");
    failures += expect(qb::format_table(ablate_env, results).find(" ablate=C:/sidecars/refusal-cut.safetensors") !=
                           std::string::npos,
                       "the table names the sidecar in its config line");
    failures += expect(report.at("config").at("expert_state") == "calibrated" &&
                           report.at("config").at("ram_free_mib") == 4096,
                       "report records the expert seed and the RAM kept free");
    failures += expect(report.at("machine").at("pcie_generation").is_null() &&
                           report.at("machine").at("h2d_gbps").is_null() &&
                           report.at("machine").at("ram_read_gbps").is_null(),
                       "an unmeasured machine reports nulls, not zeros");
    auto machine_env                              = env;
    machine_env.machine.pcie_generation           = 5;
    machine_env.machine.pcie_width                = 8;
    machine_env.machine.pcie_max_generation       = 5;
    machine_env.machine.pcie_max_width            = 16;
    machine_env.machine.h2d_bytes_per_second      = 27.5e9;
    machine_env.machine.ram_read_bytes_per_second = 70.31e9;
    machine_env.machine.ram_read_threads          = 32;
    const Json machine = Json::parse(qb::format_json(machine_env, std::vector<std::string>{"infernix_bench"}, results)).at("machine");
    failures += expect(machine.at("pcie_generation") == 5 && machine.at("pcie_width") == 8 &&
                           machine.at("pcie_max_width") == 16 &&
                           std::abs(machine.at("h2d_gbps").get<double>() - 27.5) < 1e-6 &&
                           std::abs(machine.at("ram_read_gbps").get<double>() - 70.31) < 1e-6 &&
                           machine.at("ram_read_threads") == 32,
                       "report records the machine's link and rates in GB/s");
    failures += expect(qb::format_table(machine_env, results)
                               .find("machine:    PCIe 5 x8 (max 5 x16), H2D 27.5 GB/s, RAM read 70.3 GB/s") !=
                           std::string::npos,
                       "table names the machine's link and rates");
    {
        infernix::RuntimeExecutionLatency before, after;
        before.decode = {.count = 4, .total_ns = 40'000'000, .max_ns = 9'000'000};
        after         = before;
        after.decode.add(3'000'000);
        after.decode.add(5'000'000);
        after.decode.max_ns      = 5'000'000; // restarted after the warm-ups
        after.decode_by_batch[1] = {.count = 2, .total_ns = 8'000'000, .max_ns = 5'000'000};
        auto timed               = results;
        timed[0].execution       = qb::execution_delta(before, after);
        const Json e             = Json::parse(qb::format_json(env, std::vector<std::string>{"infernix_bench"}, timed))
                                       .at("tests")
                                       .at(0)
                                       .at("execution");
        failures += expect(e.at("decode").at("count") == 2 &&
                               std::abs(e.at("decode").at("mean_ms").get<double>() - 4.0) < 1e-9 &&
                               std::abs(e.at("decode").at("max_ms").get<double>() - 5.0) < 1e-9 &&
                               e.at("prefill").at("count") == 0 &&
                               e.at("prefill").at("mean_ms").is_null() &&
                               e.at("decode_by_batch").size() == 1 &&
                               e.at("decode_by_batch").at(0).at("batch") == 2 &&
                               e.at("decode_by_batch").at(0).at("count") == 2,
                           "report gives the measured runs' executions: counts and means as "
                           "differences, the maxima restarted");
    }
    failures += expect(qb::measure_ram_read_bytes_per_second(1 << 20, 2) > 0.0 &&
                           qb::measure_ram_read_bytes_per_second(1 << 20, 0) == 0.0 &&
                           qb::measure_ram_read_bytes_per_second(4, 2) == 0.0,
                       "RAM read probe measures a buffer and refuses empty work");
    failures += expect(report.at("config").at("speculative_backend") == "mtp" &&
                           report.at("config").at("draft_tokens") == 5,
                       "report identifies its backend and window");
    failures += expect(report.at("config").at("ngram_draft_tokens") == 31 &&
                           report.at("config").at("ngram_min_match") == 12,
                       "report identifies ngram configuration independently");
    failures += expect(report.at("config").at("spec_min_p").is_null(), "unset --spec-min-p reports null");
    auto gated_env                    = env;
    gated_env.speculative.draft_min_p = 0.25F;
    failures += expect(Json::parse(qb::format_json(gated_env, std::vector<std::string>{"infernix_bench"}, results))
                               .at("config")
                               .at("spec_min_p") == 0.25,
                       "report records --spec-min-p");
    failures += expect(report.at("artifact_type") == "infernix_bench_report", "report identity");
    failures += expect(report.at("artifact").at("path") == "model.ninfer", "artifact path");
    failures +=
        expect(report.at("load").at("architecture") == "Qwen3_5ForCausalLM", "load architecture");
    failures +=
        expect(report.at("load").at("prefill_signature") == "groupwise-int", "load weights id");
    failures +=
        expect(report.at("load").at("host_to_device_bytes") == 17400000000ULL, "load H2D bytes");
    failures += expect(report.at("memory").at("kv_cache") == "int8-group64", "memory KV");
    failures += expect(report.at("memory").at("kv_capacity") == 8192, "memory KV capacity");
    failures += expect(report.at("memory").at("workspace").at("capacity_bytes") == 100000000ULL,
                       "workspace capacity");
    failures += expect(
        report.at("memory").at("vision_workspace").at("general_capacity_bytes") == 75000000ULL &&
            report.at("memory").at("vision_workspace").at("handoff_capacity_bytes") == 25000000ULL,
        "Vision workspace layout");
    failures += expect(report.at("memory").at("cuda_graph_allowance_bytes") == 150000000ULL,
                       "CUDA Graph allowance");
    failures += expect(report.at("memory").at("kv_payload_bytes") == 123456ULL, "KV payload");
    failures += expect(report.at("config").at("proposal_head") == "optimized", "proposal head");
    failures += expect(report.at("config").at("decode_graph_prime").at("output_tokens") == 65,
                       "graph prime output count");

    const Json& pp = report.at("tests").at(0);
    failures +=
        expect(pp.at("kind") == "pp" && pp.at("requested_output_tokens") == 1, "pp request shape");
    failures += expect_near(pp.at("prefill_tok_s_mean").get<double>(), 1536.0, "pp throughput");
    failures += expect(pp.at("decode_output_tok_s_mean").is_null(), "pp decode is null");
    failures += expect(pp.at("speculative").at("ngram_rounds") == 0 &&
                           pp.at("speculative").at("ngram_drafted_tokens") == 0 &&
                           pp.at("speculative").at("ngram_accepted_tokens") == 0,
                       "prefill does not invent ngram activity");
    failures += expect(pp.at("workspace_peak_bytes") == 5ULL * 1024ULL * 1024ULL * 1024ULL,
                       "pp workspace peak");
    failures += expect(pp.at("workspace_allocator_peak_bytes") == 4ULL * 1024ULL * 1024ULL,
                       "pp allocator workspace peak");
    failures += expect(pp.at("prefill_shared_units") == 3, "pp prefill units in other lanes' calls");

    const Json& tg = report.at("tests").at(1);
    failures +=
        expect(tg.at("kind") == "tg" && tg.at("requested_output_tokens") == 4, "tg request shape");
    failures += expect_near(tg.at("decode_output_tok_s_mean").get<double>(), 4.5,
                            "decode output throughput");
    failures += expect_near(tg.at("decode_engine_tok_s_mean").get<double>(), 7.5,
                            "decode engine throughput");
    failures += expect(tg.at("speculative").at("rounds") == 1, "speculative rounds");
    for (const std::string key :
         {"ngram_rounds", "ngram_drafted_tokens", "ngram_accepted_tokens"}) {
        const int expected = key == "ngram_rounds" ? 1 : 5;
        failures += expect(tg.at("speculative").at(key) == expected &&
                               tg.at("reps").at(0).at("speculative").at(key) == expected &&
                               tg.at("reps").at(1).at("speculative").at(key) == 0,
                           "ngram aggregate and per-repetition counters");
    }
    failures += expect(tg.at("speculative").at("fallback_steps") == 3, "speculative fallbacks");
    failures += expect_near(tg.at("speculative").at("acceptance_rate").get<double>(), 1.0,
                            "speculative acceptance");
    failures += expect(tg.at("speculative").at("accepted_per_position").size() == 5,
                       "per-position acceptance");
    failures +=
        expect(tg.at("reps").at(0).at("generated_output_tokens") == 4, "rep generated tokens");
    failures += expect(tg.at("reps").at(0).at("decode_engine_tokens") == 6, "rep engine tokens");
    failures += expect_near(tg.at("reps").at(0).at("timings").at("decode_seconds").get<double>(),
                            0.5, "rep GenerationTimings");
    failures += expect(tg.at("reps").at(0).at("speculative").at("drafted_tokens") == 5,
                       "rep SpeculativeStats");
    return failures;
}

int test_human_and_csv_reports() {
    int failures                   = 0;
    const qb::BenchEnvironment env = sample_environment();
    const auto results             = sample_results();
    const std::string table        = qb::format_table(env, results);
    failures += expect(table.find("Qwen3_5ForCausalLM") != std::string::npos, "table target");
    failures += expect(table.find("qwen3.6-27b") != std::string::npos, "table model name");
    failures += expect(table.find("model.ninfer") != std::string::npos, "table artifact");
    failures +=
        expect(table.find("proposal_head=optimized") != std::string::npos, "table proposal head");
    failures +=
        expect(table.find("decode eng t/s") != std::string::npos, "table engine throughput");
    failures += expect(table.find("work peak") != std::string::npos, "table workspace peak");
    failures +=
        expect(table.find("ngram_draft_tokens=31 ngram_min_match=12 ngram_tree_nodes=0 spec_min_p=default") !=
                       std::string::npos &&
                   table.find("ngram acc/draft/round") != std::string::npos &&
                   table.find("5/5/1") != std::string::npos,
               "table separates ngram configuration and counters");

    auto csv_env            = env;
    csv_env.load.model_name = "trained, \"custom\"";
    csv_env.artifact_path   = "/weights/user,model.ninfer";
    const std::string csv   = qb::format_csv(csv_env, results);
    failures += expect(csv.find("\"trained, \"\"custom\"\"\"") != std::string::npos &&
                           csv.find("\"/weights/user,model.ninfer\"") != std::string::npos,
                       "CSV preserves and escapes the actual training instance");
    failures += expect(csv.starts_with("label,kind,n_prompt,n_gen,architecture,prefill_signature"),
                       "CSV identity columns");
    for (const std::string_view field :
         {"model_name", "artifact_path", "proposal_head", "ngram_draft_tokens", "ngram_min_match",
          "spec_min_p", "ngram_rounds", "ngram_drafted_tokens", "ngram_accepted_tokens", "kv_payload_bytes",
          "load_host_to_device_bytes", "workspace_general_capacity_bytes",
          "vision_handoff_capacity_bytes", "cuda_graph_allowance_bytes", "workspace_peak_bytes",
          "workspace_allocator_peak_bytes", "spec_acceptance_rate", "decode_output_tok_s_mean",
          "decode_engine_tok_s_mean", "total_seconds_mean"}) {
        failures += expect(csv.find(field) != std::string::npos,
                           std::string("CSV field ") + std::string(field));
    }
    failures += expect(std::count(csv.begin(), csv.end(), '\n') == 3, "CSV header plus two rows");
    return failures;
}

int test_constrained_batch_metrics() {
    qb::TestResult result;
    result.test        = {qb::TestKind::Decode, 0, 128, "tg128"};
    result.concurrency = 2;
    result.reps        = {{timings(0, 0.1, 1.0, 1.1), {}, 11}, {timings(0, 0.1, 2.0, 2.1), {}, 21}};
    result.repetition_wall_seconds = {2.5};
    int failures                   = expect_near(qb::output_tok_s_series(result).at(0), 32.0 / 2.5,
                                                 "concurrent throughput uses elapsed wall time and actual outputs");
    const auto decode              = qb::decode_output_tok_s_series(result);
    failures += expect_near(decode.at(0), 10.0, "grammar EOS counts actual decode outputs");
    failures +=
        expect_near(decode.at(1), 10.0, "per-request rate stays separate from batch throughput");
    const auto report = Json::parse(qb::format_json(sample_environment(), std::vector<std::string>{"bench"}, {result}));
    failures += expect(report["tests"][0]["reps"][1]["row"] == 1,
                       "report retains concurrent request identity");
    failures += expect_throws<std::invalid_argument>(
        [] { (void)parse_for_test({"bench", "--weights", "model.ninfer", "--mixed-constraints"}); },
        "mixed grammar needs a grammar and multiple requests");
    auto env = sample_environment();
    for (const auto& constraint :
         {infernix::OutputConstraint::choice({"", "a|b", "\"\\\n你好", std::string("a\0b", 3)}),
          infernix::OutputConstraint::regex(R"(a\d{2})")}) {
        env.constraint    = constraint;
        const auto config = Json::parse(qb::format_json(env, std::vector<std::string>{"bench"}, {result}))["config"];
        failures += expect(
            config["constraint_choices"] == constraint.choices &&
                config["constraint_source"] == constraint.source &&
                config["constraint_type"] ==
                    (constraint.kind == infernix::OutputConstraintKind::Choice ? "choice" : "regex"),
            "report preserves the exact constraint language");
    }
    return failures;
}

// --rows (TensorFold review TF-01): concurrent rows take distinct shares of the corpus by default, so a MoE
// model's rows route as separate requests do; `same` repeats the first row's prompt; --prompt-ids is `same`.
int test_row_prompts() {
    int failures = 0;
    failures += expect(parse_for_test({"bench", "--weights", "model.ninfer", "--concurrency", "4"}).distinct_rows,
                       "rows are distinct by default");
    failures += expect(!parse_for_test({"bench", "--weights", "model.ninfer", "--concurrency", "4", "--rows", "same"})
                            .distinct_rows,
                       "--rows same repeats the prompt");
    failures += expect_throws<std::invalid_argument>(
        [] { (void)parse_for_test({"bench", "--weights", "model.ninfer", "--rows", "shared"}); }, "--rows takes two values");
    failures += expect(!parse_for_test({"bench", "--weights", "model.ninfer", "--prompt-ids", "p.ids", "-n", "8",
                                        "--concurrency", "2"})
                            .distinct_rows,
                       "--prompt-ids gives every row its prompt");
    failures += expect_throws<std::invalid_argument>(
        [] {
            (void)parse_for_test({"bench", "--weights", "model.ninfer", "--prompt-ids", "p.ids", "-n", "8", "--concurrency",
                                  "2", "--rows", "distinct"});
        },
        "--prompt-ids refuses distinct rows");
    const std::vector<infernix::TokenId> corpus{10, 11, 12, 13, 14, 15, 16, 17, 18, 19};
    failures += expect(qb::row_prompt_start(corpus.size(), 0, 4, true) == 0 && qb::row_prompt_start(corpus.size(), 3, 4, true) == 6 &&
                           qb::row_prompt_start(corpus.size(), 3, 4, false) == 0 && qb::row_prompt_start(corpus.size(), 0, 1, true) == 0,
                       "each distinct row starts its own share of the corpus");
    failures += expect(qb::prompt_slice(corpus, 4, 8) == std::vector<infernix::TokenId>{18, 19, 10, 11},
                       "a row's prompt wraps round the corpus's end");
    // RX-41: a corpus that repeats with the rows' stride gives distinct starts identical prompts.
    const std::vector<infernix::TokenId> periodic{1, 2, 3, 4, 1, 2, 3, 4};
    std::vector<std::vector<infernix::TokenId>> rows;
    for (std::uint32_t row = 0; row < 2; ++row) {
        rows.push_back(qb::prompt_slice(periodic, 4, qb::row_prompt_start(periodic.size(), row, 2, true)));
    }
    const qb::RowDiversity same = qb::row_diversity(rows);
    rows[1][3] = 9;
    const qb::RowDiversity shared = qb::row_diversity(rows);
    failures += expect(same.distinct == 1 && same.shared_prefix == 4 && shared.distinct == 2 && shared.shared_prefix == 3,
                       "row diversity did not count identical rows or the longest shared prefix");
    // RX-40: the committed corpus carries a probe, and the label compares the artifact's ids with it.
    failures += expect(qb::corpus_manifest_path("dir/bench_corpus.ids") ==
                           (std::filesystem::path("dir/bench_corpus.manifest.json")).string(),
                       "the manifest path is not the corpus's sibling");
    const std::optional<qb::CorpusProbe> probe = qb::load_corpus_probe(std::string(qb::kDefaultCorpusPath));
    failures += expect(probe.has_value() && !probe->text.empty() && !probe->ids.empty() &&
                           probe->tokenizer_model_id == "Qwen/Qwen3.6-27B",
                       "the committed corpus manifest carries no probe");
    if (probe) {
        std::vector<infernix::TokenId> other = probe->ids;
        other.back() += 1;
        failures += expect(qb::corpus_tokenizer_label(probe, probe->ids, false) == "matched" &&
                               qb::corpus_tokenizer_label(probe, other, false) == "mismatched" &&
                               qb::corpus_tokenizer_label(std::nullopt, other, false) == "unverified" &&
                               qb::corpus_tokenizer_label(probe, probe->ids, true) == "prompt_ids",
                           "the corpus tokenizer label is wrong");
        // The probe vouches for the committed ids file itself: the digest of the ids read is the manifest's.
        std::string sha;
        (void)qb::load_corpus_ids(std::string(qb::kDefaultCorpusPath), &sha);
        failures += expect(!probe->ids_sha256.empty() && sha == probe->ids_sha256,
                           "the committed corpus's ids do not hash to its manifest's ids_sha256");
    }
    return failures;
}

// Provenance and identity of what a report says it measured.
int test_report_provenance() {
    int failures                   = 0;
    const qb::BenchEnvironment env = sample_environment();
    const auto results             = sample_results();
    // Two argument vectors whose space-joined texts are the same stay distinct in the report, and the display line
    // quotes the argument that holds a space.
    const Json a = Json::parse(qb::format_json(env, std::vector<std::string>{"infernix_bench", "--weights", "C:/Model Library/m.ninfer"}, results));
    const Json b = Json::parse(qb::format_json(env, std::vector<std::string>{"infernix_bench", "--weights", "C:/Model", "Library/m.ninfer"}, results));
    failures += expect(a.at("argv") != b.at("argv") && a.at("argv").size() == 3 && b.at("argv").size() == 4,
                       "the report keeps the argument vector");
    failures += expect(a.at("command") != b.at("command") &&
                           a.at("command") == "infernix_bench --weights \"C:/Model Library/m.ninfer\"",
                       "the display command quotes an argument with a space");
    failures += expect_string(qb::quote_argument("a\"b"), "\"a\\\"b\"", "a quote inside an argument is escaped");
    failures += expect_string(qb::quote_argument("C:\\dir with space\\"), "\"C:\\dir with space\\\\\"",
                              "a trailing backslash is doubled before the closing quote");
    failures += expect_string(qb::quote_argument(""), "\"\"", "an empty argument is quoted");

    // Priming: requested and observed output tokens are reported apart.
    auto env_short                            = env;
    env_short.decode_graph_primed             = false;
    env_short.decode_graph_prime_output_tokens = 17;
    env_short.decode_graph_prime_observed_tokens = 5;
    const Json prime = Json::parse(qb::format_json(env_short, std::vector<std::string>{"b"}, results)).at("config").at("decode_graph_prime");
    failures += expect(prime.at("primed") == false && prime.at("output_tokens") == 17 && prime.at("observed_output_tokens") == 5,
                       "the report separates the requested and the observed priming");

    // The manifest's digest is bound to the ids that were read.
    failures += expect_string(bench_io::sha256_hex("abc"), "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad",
                              "sha256 of abc");
    failures += expect_string(bench_io::sha256_hex(""), "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855",
                              "sha256 of nothing");
    qb::CorpusProbe probe;
    probe.ids        = {1, 2, 3};
    probe.ids_sha256 = "aaaa";
    const std::optional<std::vector<infernix::TokenId>> same = probe.ids;
    failures += expect(qb::corpus_tokenizer_label(probe, same, false, "aaaa") == "matched" &&
                           qb::corpus_tokenizer_label(probe, same, false, "bbbb") == "corpus_changed" &&
                           qb::corpus_tokenizer_label(probe, same, false) == "matched",
                       "a probe only vouches for the ids file its manifest hashed");

    // Distinct rows over a corpus shorter than the rows no longer all start at the first token.
    failures += expect(qb::row_prompt_start(8, 3, 4, true) == 6, "a whole share per row when the corpus is long enough");
    std::vector<std::size_t> starts;
    for (std::uint32_t row = 0; row < 8; ++row) { starts.push_back(qb::row_prompt_start(3, row, 8, true)); }
    failures += expect(starts == std::vector<std::size_t>({0, 1, 2, 0, 1, 2, 0, 1}), "rows spread over a short corpus");
    return failures;
}

} // namespace

int main() {
    int failures = 0;
    failures += test_report_provenance();
    failures += test_constrained_batch_metrics();
    failures += test_cli_contract();
    failures += test_row_prompts();
    failures += test_measurement_contract();
    failures += test_report_contract();
    failures += test_human_and_csv_reports();
    return failures == 0 ? 0 : fail("infernix_bench support contract failed");
}
