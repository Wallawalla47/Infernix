// A continuation resumed from the prefix cache after speculative decoding against a cold run, on Qwen3.8-Flash-Next
// (candidates §15 PR6-02; tests/models/resume_cold_probe.h). INFERNIX_QWEN4_ARTIFACT names the artifact,
// INFERNIX_QWEN4_NGRAM its n-gram volume, INFERNIX_QWEN4_DFLASH2 the DFlash2 companion (dflash2 skips without it),
// INFERNIX_QWEN4_KV the KV storage (default int8), INFERNIX_QWEN4_EXPERT_A4 (set) the routed experts W4A4
// (--expert-a4-activations), INFERNIX_QWEN4_A8 (set) --a8-activations (Dense8's default already), INFERNIX_QWEN4_A16
// (set) --a16-activations (Dense8's 16-bit class), INFERNIX_EXPERT_RAM_MIB the experts' RAM share (Qwen4-35B-A3B's
// NVFP4 artifacts then keep them out of VRAM). Per drafter (arguments mtp, dflash2):
// - the reproducible route (fast paths off): the resumed continuation equals the cold one, tokens and
//   teacher-forced log-probability bits;
// - the default route resumes from the endpoint the speculative request's decode left (the terminal frontier;
//   2026-10-25 on Dense8: 947 of 949 prompt tokens), and that state is no less accurate than a cold recompute:
//   against the lossless route (the exact model, one CausalScoring call over the same tokens, no prefix cache),
//   the resumed continuations' teacher-forced log-probabilities of every second of the 16 tokens past each of eight
//   prompts have a mean |error| within max(2 x, 0.05) of the cold continuations'. A stale or wrong state (Penny Royal #115: 3.99 from
//   cold) fails it. Measured with faults put in (2026-12-20, Dense8): 64 generated tokens missing from every resumed
//   state 4.3x, caught; all 256 missing on one prompt of the eight 2.2x, caught; 64 on one prompt 1.2x, not caught.
//   One prompt alone, at 1.5 x, failed healthy states: which 16
//   tokens the cold run picks moved the ratio from 0.5 to 2.5 (2026-12-20, NVIDIA Dense8, 16 prompts measured twice: 3
//   of 32 above the bound with the experts in VRAM, 10 of 32 in RAM, the resumed log-probabilities of 12 of the 16
//   prompts bit-equal in both). The route's own distance from the exact model, which a decode-made state and a prefill-made
//   one each carry (2026-12-09, NVIDIA Dense8: resumed 0.105, cold 0.165, against each other 0.173), does not fail it.
//   Every prompt's distances are printed; the chunked prefill's precision is gated by the Op oracle and the n-gram tree
//   limits, not here. The reference is always the lossless route with BF16 KV, whatever INFERNIX_QWEN4_KV,
//   _EXPERT_A4 or _A8 select: those are the tested routes' approximations of that one model.
//
//   infernix_qwen4_resume_cold_real_test mtp|dflash2...

#include "real_test_env.h"
#include "real_family.h"
#include "kv_cache_storage.h"
#include "models/resume_cold_probe.h"
#include "dflash2_drafter.h"
#include "models/engine_host.h"
#include "infernix/engine.h"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <exception>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace {

// The resumed continuations' mean |error| against the exact model, over every prompt, may be at most this factor of the
// cold ones', or this floor where the cold ones are close to exact. Healthy states measured 0.94x to 1.26x over 16
// prompts, and no eight of those prompts came to 2x, with 16 tokens scored a prompt or every second one (20,000 draws
// each).
constexpr double kResumedErrorFactor = 2.0;
constexpr double kResumedErrorFloor  = 0.05;
constexpr std::size_t kStride        = 2; // each scored token is a resumed and a cold request: most of the test's time
const char* const kThemes[]          = {"lighthouses",       "river deltas",         "medieval bridges", "the history of tea",
                                        "mountain railways", "bees and their hives", "early computers",  "glass making"};

struct Setup {
    const char* artifact = nullptr;
    const char* ngram    = nullptr;
    const char* drafter  = nullptr;
};

infernix::EngineOptions engine_options(const Setup& setup, std::string_view drafter, bool fast_paths) {
    infernix::EngineOptions options;
    options.artifact_path = setup.artifact;
    if (setup.ngram != nullptr) { options.ngram_volume_path = setup.ngram; }
    options.max_context                       = 4096;
    options.kv_capacity                       = infernix::KvCapacityPolicy::explicit_capacity(4096);
    const char* kv                            = ::infernix::test::test_env("INFERNIX_QWEN4_KV");
    options.kv_cache                          = kv != nullptr ? infernix::test::parse_kv_cache_storage(kv)
                                                              : infernix::KvCacheStorage::Int8Group64;
    options.max_concurrency                   = 1;
    options.max_pending_requests              = 1;
    options.prefill_chunk                     = 512;
    // Room for every prompt's snapshots: a full Host tier refuses a new endpoint that claims less than what it holds.
    options.context_cache.host_capacity_bytes = 4ULL << 30;
    options.fast_paths                        = fast_paths;
    options.expert_a4_activations             = ::infernix::test::test_env("INFERNIX_QWEN4_EXPERT_A4") != nullptr;
    options.a8_activations                    = ::infernix::test::test_env("INFERNIX_QWEN4_A8") != nullptr;
    // Qwen4-35B-A3B Dense8's default route is the 8-bit one: INFERNIX_QWEN4_A16 runs its 16-bit class instead.
    options.expert_a16_activations            = ::infernix::test::test_env("INFERNIX_QWEN4_A16") != nullptr;
    if (const char* mib = ::infernix::test::test_env("INFERNIX_EXPERT_RAM_MIB")) { options.expert_ram_bytes = std::stoull(mib) << 20; }
    if (drafter == "mtp") {
        options.speculative.backend      = infernix::SpeculativeBackend::Mtp;
        options.speculative.draft_tokens = 3;
    } else if (drafter == "dflash2") {
        options.speculative.backend      = infernix::SpeculativeBackend::DFlash2;
        options.speculative.draft_tokens = 7;
        options.speculative.draft_model  = infernix::test::dflash2_draft_model(setup.drafter);
    } else {
        throw std::invalid_argument("the drafter must be mtp or dflash2");
    }
    return options;
}

// One route's probe. The reproducible route also resumes a prefill-made state (its resumes are on the chunk grid);
// the default route's probes, one a theme, are kept in `resumed` for the comparison with the exact model.
int run(const Setup& setup, std::string_view drafter, bool fast_paths, std::vector<infernix::test::ResumeProbe>& resumed) {
    infernix::Engine engine(engine_options(setup, drafter, fast_paths), infernix::test::engine_host());
    const std::string route = fast_paths ? "default" : "reproducible";
    const auto separator    = engine.tokenize_text("\n\n");
    if (separator.empty()) { throw std::runtime_error("the tokenizer encoded no separator"); }
    int failures     = 0;
    const auto check = [&](bool condition, const std::string& what) {
        if (!condition) {
            std::fprintf(stderr, "FAIL %s %s: %s\n", std::string(drafter).c_str(), route.c_str(), what.c_str());
            ++failures;
        }
    };
    const auto measure = [&](const char* theme, std::size_t stride) {
        const auto start = engine.tokenize_text(infernix::test::resume_probe_text(theme, 24));
        auto probe       = infernix::test::resume_probe(engine, start, 256, separator.front(), stride);
        std::printf("%s %s, %s: start %zu, continuation %zu, reused %zu; resumed against cold mean |dlogprob| %.6f\n",
                    std::string(drafter).c_str(), route.c_str(), theme, probe.start, probe.continuation, probe.reused,
                    probe.mean_abs_delta());
        check(probe.reused > 0, std::string(theme) + ": the continuation reused nothing");
        return probe;
    };
    if (!fast_paths) {
        const auto probe       = measure(kThemes[0], 1);
        const auto calibration = engine.tokenize_text(infernix::test::resume_probe_text("river deltas", 24));
        const auto prefill     = infernix::test::resume_probe(engine, calibration, 0, separator.front());
        check(probe.bit_identical(), "the resumed continuation differs from the cold one");
        check(prefill.bit_identical(), "the continuation resumed from a prefill-made state differs from the cold one");
    } else {
        for (const char* theme : kThemes) {
            auto probe = measure(theme, kStride);
            check(probe.reused > probe.start, std::string(theme) + ": the continuation did not resume from the decode-computed "
                                              "endpoint (reused " + std::to_string(probe.reused) + " of " +
                                              std::to_string(probe.start) + " prompt tokens before the decode)");
            resumed.push_back(std::move(probe));
        }
        const infernix::RuntimeStats stats = engine.runtime_stats();
        std::printf("%s default: Host tier %llu of %llu MiB, %llu snapshot writes refused\n", std::string(drafter).c_str(),
                    static_cast<unsigned long long>(stats.hybrid_host_used_bytes >> 20),
                    static_cast<unsigned long long>(stats.hybrid_host_capacity_bytes >> 20),
                    static_cast<unsigned long long>(stats.hybrid_host_image_write_refusals));
    }
    engine.stop();
    return failures;
}

// The default route's resumed and cold continuations against the exact model: the lossless route scores each
// continuation and the cold tokens past it in one call (no prefix cache, BF16 KV, no speculation).
int compare_with_exact(const Setup& setup, std::string_view drafter, const std::vector<infernix::test::ResumeProbe>& probes) {
    constexpr std::int32_t kContext = 4096;
    infernix::EngineOptions options;
    options.artifact_path = setup.artifact;
    if (setup.ngram != nullptr) { options.ngram_volume_path = setup.ngram; }
    options.purpose       = infernix::EnginePurpose::CausalScoring;
    options.max_context   = kContext;
    options.prefill_chunk = kContext;
    options.kv_cache      = infernix::KvCacheStorage::BFloat16;
    options.fast_paths    = false;
    options.lossless      = true;
    infernix::Engine engine(options, infernix::test::engine_host());
    double resumed_error = 0.0, cold_error = 0.0;
    for (std::size_t p = 0; p < probes.size(); ++p) {
        const auto& probe                     = probes[p];
        std::vector<infernix::TokenId> tokens = probe.continuation_tokens;
        tokens.insert(tokens.end(), probe.cold.begin(), probe.cold.end());
        if (tokens.size() > static_cast<std::size_t>(kContext)) {
            throw std::runtime_error("a probe does not fit the exact model's window");
        }
        const infernix::ScoreResult exact =
            engine.score_tokens(tokens, static_cast<std::uint32_t>(probe.continuation_tokens.size()));
        if (exact.logprobs.size() != probe.cold.size()) {
            throw std::runtime_error("the exact model scored " + std::to_string(exact.logprobs.size()) + " of " +
                                     std::to_string(probe.cold.size()) + " tokens");
        }
        if (probe.resumed_logprobs.size() != probe.cold_logprobs.size()) {
            throw std::runtime_error(std::string(kThemes[p]) + ": the resumed and the cold run measured different positions");
        }
        const double resumed = infernix::test::mean_abs_error(probe.resumed_logprobs, exact.logprobs, probe.stride,
                                                            std::string(kThemes[p]) + ", resumed");
        const double cold    = infernix::test::mean_abs_error(probe.cold_logprobs, exact.logprobs, probe.stride,
                                                            std::string(kThemes[p]) + ", cold");
        std::printf("%s default, %s, against the exact model: resumed mean |error| %.6f, cold %.6f\n",
                    std::string(drafter).c_str(), kThemes[p], resumed, cold);
        resumed_error += resumed / static_cast<double>(probes.size());
        cold_error += cold / static_cast<double>(probes.size());
    }
    engine.stop();
    const double bound = std::max(kResumedErrorFactor * cold_error, kResumedErrorFloor);
    std::printf("%s default against the exact model, %zu prompts: resumed mean |error| %.6f, cold %.6f (bound %.6f)\n",
                std::string(drafter).c_str(), probes.size(), resumed_error, cold_error, bound);
    if (resumed_error > bound) {
        std::fprintf(stderr,
                     "FAIL %s default: the resumed continuations are further from the exact model than cold ones "
                     "(mean |error| %.6f against %.6f, bound %.6f)\n",
                     std::string(drafter).c_str(), resumed_error, cold_error, bound);
        return 1;
    }
    return 0;
}

} // namespace

INFERNIX_REAL_TEST(resume_cold) {
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    Setup setup;
    setup.artifact = ::infernix::test::test_env("INFERNIX_QWEN4_ARTIFACT");
    setup.ngram    = ::infernix::test::test_env("INFERNIX_QWEN4_NGRAM");
    setup.drafter  = ::infernix::test::test_env("INFERNIX_QWEN4_DFLASH2");
    if (setup.artifact == nullptr || *setup.artifact == '\0') {
        std::printf("SKIP: set INFERNIX_QWEN4_ARTIFACT\n");
        return 77;
    }
    if (argc < 2) {
        // No case named: report it instead of passing with nothing checked.
        std::fprintf(stderr, "FAIL: usage: infernix_qwen4_resume_cold_real_test mtp|dflash2...\n");
        return 2;
    }
    try {
        int failures = 0;
        int cases    = 0;
        for (int i = 1; i < argc; ++i) {
            const std::string_view drafter = argv[i];
            if (drafter == "dflash2" && (setup.drafter == nullptr || *setup.drafter == '\0')) {
                std::printf("skip dflash2: INFERNIX_QWEN4_DFLASH2 is not set\n");
                continue;
            }
            std::vector<infernix::test::ResumeProbe> resumed;
            for (const bool fast_paths : {false, true}) {
                failures += run(setup, drafter, fast_paths, resumed);
                ++cases;
            }
            if (resumed.size() != std::size(kThemes)) { throw std::runtime_error("the default route left probes out"); }
            failures += compare_with_exact(setup, drafter, resumed);
        }
        if (cases == 0) {
            std::printf("SKIP: every named case was skipped\n");
            return 77;
        }
        std::printf(failures == 0 ? "resume against cold passed (%d cases)\n" : "FAIL: %d checks failed\n",
                    failures == 0 ? cases : failures);
        return failures == 0 ? 0 : 1;
    } catch (const std::exception& error) {
        std::fprintf(stderr, "FAIL: %s\n", error.what());
        return 1;
    }
}
