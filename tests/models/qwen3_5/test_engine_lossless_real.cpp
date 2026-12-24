// The lossless route on a real Qwen3.5 artifact (INFERNIX_TEST_ARTIFACT): every scored value is a function
// of the window's tokens alone. A repeated score is bit-identical, and a shorter window scores its
// positions bit-identically to a longer one (so no output depends on the call's width: the
// projections' 512-column chunks and the MLP/MoE 4,096-column passes are crossed); log-probabilities
// are valid and a repeated text is predicted well. A noise twin (lossless_noise_seed) moves nearly every
// log-probability, and the route's bits return after it.
//
// `offloaded` (INFERNIX_TEST_OFFLOADED_ARTIFACT, the 122B-A10B): a call wider than the MoE's 4,096-column passes logs
// every column's experts, not its last pass's: the route trace of a 5,000-token prompt in one call holds the experts of
// the same prompt in calls of 4,096, and the next token is the same.

#include "real_family.h"
#include "real_test_artifact.h"
#include "test_temp_path.h"
#include "models/engine_host.h"
#include "infernix/engine.h"

#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <iterator>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace {

// The experts each prompt column chose, [layer][column * top_k], from a route trace (runtime/expert_offload/route_trace.h).
std::vector<std::vector<std::int32_t>> prompt_routes(const std::filesystem::path& path) {
    std::ifstream in(path, std::ios::binary);
    const std::vector<char> bytes{std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>()};
    const auto word = [&](std::size_t at) {
        std::uint32_t value = 0;
        if (at + 4 > bytes.size()) { throw std::runtime_error("the route trace is cut short"); }
        std::memcpy(&value, bytes.data() + at, 4);
        return value;
    };
    if (bytes.size() < 64 || std::memcmp(bytes.data(), "NRTRACE1", 8) != 0) { throw std::runtime_error("no route trace was written"); }
    const std::size_t layers = word(12), top_k = word(20);
    std::vector<std::vector<std::int32_t>> out(layers);
    for (std::size_t at = 64; at < bytes.size();) {
        const std::uint32_t kind = word(at), columns = word(at + 4), rows = word(at + 8);
        at += 32;
        if (kind > 3) { continue; } // a graph or a phase: no payload
        at += 4ULL * rows + (columns + 3ULL) / 4 * 4;
        const std::size_t count = top_k * columns;
        for (std::size_t layer = 0; layer < layers; ++layer, at += 4 * count) {
            if (kind != 0) { continue; }
            if (at + 4 * count > bytes.size()) { throw std::runtime_error("the route trace is cut short"); }
            const std::size_t before = out[layer].size();
            out[layer].resize(before + count);
            std::memcpy(out[layer].data() + before, bytes.data() + at, 4 * count);
        }
    }
    return out;
}

int logged_routes(const char* artifact) {
    constexpr std::uint32_t kTokens = 5000;
    std::vector<std::vector<std::vector<std::int32_t>>> routes;
    std::vector<std::vector<infernix::TokenId>> replies;
    for (const std::uint32_t chunk : {4096U, 8192U}) {
        const std::filesystem::path trace = infernix::test::unique_temp_path("infernix-lossless-routes");
        infernix::EngineOptions options;
        options.artifact_path    = artifact;
        options.max_context      = 8192;
        options.kv_capacity      = infernix::KvCapacityPolicy::explicit_capacity(8192);
        options.context_cache.enabled = false;
        options.prefill_chunk    = chunk;
        options.kv_cache         = infernix::KvCacheStorage::BFloat16;
        options.fast_paths       = false;
        options.lossless         = true;
        options.route_trace_path = trace;
        std::optional<infernix::Engine> engine(infernix::test::start_engine(options));
        std::string text;
        std::vector<infernix::TokenId> tokens;
        for (int i = 0; tokens.size() < kTokens; ++i) {
            text += "Entry " + std::to_string(i) + ": the survey team logged " + std::to_string(3 * i + 7) + " birds near marker " +
                    std::to_string(i % 17) + ", and wrote the count into the station's book before the wind turned.\n";
            if (i % 40 == 39) { tokens = engine->tokenize_text(text); }
        }
        tokens.resize(kTokens);
        infernix::RequestOptions greedy;
        greedy.execution.requested_output_tokens = 2;
        greedy.execution.sampling.temperature    = 0.0F;
        greedy.stop.include_model_defaults       = false;
        replies.push_back(engine->generate(engine->prepare_tokens(tokens), greedy).generated_token_ids);
        engine.reset(); // writes the trace's end
        routes.push_back(prompt_routes(trace));
        std::error_code ignored;
        std::filesystem::remove(trace, ignored);
    }
    if (replies[0].size() != 2 || replies[0] != replies[1]) {
        std::cerr << "FAIL a lossless reply depends on the prompt call's width\n";
        return 1;
    }
    std::size_t compared = 0, differ = 0;
    for (std::size_t layer = 0; layer < routes[0].size(); ++layer) {
        const auto &split = routes[0][layer], &whole = routes[1][layer];
        if (split.size() != whole.size()) {
            std::cerr << "FAIL layer " << layer << " logged " << split.size() << " and " << whole.size() << " experts\n";
            return 1;
        }
        for (std::size_t i = 0; i < split.size(); ++i) {
            if (split[i] < 0 || whole[i] < 0) { continue; } // a trimmed last layer's skipped columns
            ++compared;
            differ += split[i] != whole[i] ? 1U : 0U;
        }
    }
    std::cout << "lossless: " << differ << " of " << compared << " logged experts of a " << kTokens
              << "-token call differ from those of its 4,096-token calls\n";
    return compared == 0 || differ != 0 ? 1 : 0;
}

} // namespace

INFERNIX_REAL_TEST_REPEATABLE(lossless) {
    if (argc > 1 && std::string_view(argv[1]) == "offloaded") {
        const char* offloaded = infernix::test::real_test_artifact(infernix::test::kOffloadedArtifactVariable);
        if (offloaded == nullptr) { return 77; }
        try {
            return logged_routes(offloaded);
        } catch (const std::exception& error) {
            std::cerr << "FAIL " << error.what() << '\n';
            return 1;
        }
    }
    const char* artifact = std::getenv("INFERNIX_TEST_ARTIFACT");
    if (artifact == nullptr || *artifact == '\0') {
        std::cout << "SKIP: INFERNIX_TEST_ARTIFACT is not set\n";
        return 77;
    }
    constexpr std::uint32_t kContext = 4608;
    infernix::EngineOptions options;
    options.artifact_path = artifact;
    options.purpose       = infernix::EnginePurpose::CausalScoring;
    options.max_context   = kContext;
    options.prefill_chunk = kContext;
    options.kv_cache      = infernix::KvCacheStorage::BFloat16;
    options.fast_paths    = false;
    options.lossless      = true;
    infernix::Engine engine = infernix::test::start_engine(options);

    const std::string paragraph =
        "The lossless route computes each operation of the model exactly and rounds it once, so a "
        "token's log-probability depends on nothing but the tokens before it. Rivers carve canyons "
        "over millions of years; the Colorado cut the Grand Canyon through layers of sandstone, "
        "limestone and shale, exposing nearly two billion years of geological history.\n";
    std::string text;
    std::vector<infernix::TokenId> tokens;
    while (tokens.size() < 4400) {
        text += paragraph;
        tokens = engine.tokenize_text(text);
    }
    tokens.resize(4400);

    constexpr std::uint32_t kTop = 8;
    const infernix::ScoreResult full   = engine.score_tokens(tokens, 1, {.top_k = kTop});
    const infernix::ScoreResult repeat = engine.score_tokens(tokens, 1, {.top_k = kTop});
    if (full.logprobs.size() != tokens.size() - 1) {
        std::cerr << "FAIL lossless scoring returned an invalid shape\n";
        return 1;
    }
    if (full.logprobs != repeat.logprobs || full.top_ids != repeat.top_ids || full.top_logprobs != repeat.top_logprobs) {
        std::cerr << "FAIL a repeated lossless score differs\n";
        return 1;
    }
    // Candidates RX-291: the lossless noise is set per device, so a second lossless Engine on this device with
    // another setting (a noise twin) is refused before it changes it, and this Engine's scores keep their bits.
    // Whatever ends the twin's start (on the old code a second 27B could run out of memory after writing the
    // noise), this Engine's bits are compared.
    infernix::EngineOptions twin = options;
    twin.lossless_noise_seed     = 7;
    {
        bool refused = false;
        try {
            (void)infernix::test::start_engine(twin);
        } catch (const std::invalid_argument& error) {
            refused = std::string(error.what()).find("noise") != std::string::npos;
            if (!refused) { std::cerr << "the twin's start failed: " << error.what() << "\n"; }
        } catch (const std::exception& error) {
            std::cerr << "the twin's start failed: " << error.what() << "\n";
        }
        const infernix::ScoreResult after = engine.score_tokens(tokens, 1, {.top_k = kTop});
        if (after.logprobs != full.logprobs || after.top_ids != full.top_ids) {
            std::cerr << "FAIL a noise twin's start changed this Engine's lossless scores\n";
            return 1;
        }
        if (!refused) {
            std::cerr << "FAIL a lossless Engine of another noise setting was not refused beside this one\n";
            return 1;
        }
        // RX-1098: Engine::plan refuses the twin the same way (no device work), and the matching setting plans.
        bool plan_refused = false;
        try {
            (void)infernix::Engine::plan(twin);
        } catch (const std::invalid_argument& error) {
            plan_refused = std::string(error.what()).find("noise") != std::string::npos;
        } catch (const std::exception&) {}
        if (!plan_refused) {
            std::cerr << "FAIL Engine::plan approved a lossless noise setting a held Engine refuses\n";
            return 1;
        }
        try {
            (void)infernix::Engine::plan(options);
        } catch (const std::invalid_argument& error) {
            if (std::string(error.what()).find("noise") != std::string::npos) {
                std::cerr << "FAIL Engine::plan refused the held Engine's own noise setting: " << error.what() << "\n";
                return 1;
            }
        } catch (const std::exception&) {} // another plan failure (memory beside the held Engine) is not this case
    }
    for (const float v : full.logprobs) {
        if (!std::isfinite(v) || v > 0.0F) {
            std::cerr << "FAIL lossless scoring returned an invalid log-probability\n";
            return 1;
        }
    }
    // Shorter windows over the same prefix: the same bits at every shared position.
    for (const std::size_t length : {std::size_t{700}, std::size_t{2049}}) {
        std::vector<infernix::TokenId> prefix(tokens.begin(), tokens.begin() + static_cast<std::ptrdiff_t>(length));
        const infernix::ScoreResult part = engine.score_tokens(prefix, 1, {.top_k = kTop});
        for (std::size_t i = 0; i < part.logprobs.size(); ++i) {
            if (part.logprobs[i] != full.logprobs[i]) {
                std::cerr << "FAIL position " << i << " of a " << length << "-token window scores "
                          << part.logprobs[i] << ", the 4,400-token window " << full.logprobs[i] << "\n";
                return 1;
            }
        }
        for (std::size_t i = 0; i < part.top_ids.size(); ++i) {
            if (part.top_ids[i] != full.top_ids[i] || part.top_logprobs[i] != full.top_logprobs[i]) {
                std::cerr << "FAIL top tokens differ between window widths at " << i / kTop << "\n";
                return 1;
            }
        }
    }
    // The paragraph repeats: from its third copy on the model predicts it closely.
    double sum = 0.0;
    const std::size_t from = tokens.size() / 2;
    for (std::size_t i = from; i < full.logprobs.size(); ++i) { sum += full.logprobs[i]; }
    const double mean = sum / static_cast<double>(full.logprobs.size() - from);
    std::cout << "lossless: mean log-probability over the repeated half " << mean << "\n";
    if (mean < -0.5) {
        std::cerr << "FAIL the repeated text is predicted poorly (mean log-probability " << mean << ")\n";
        return 1;
    }
    // One after another the settings take turns: once this Engine ends the twin starts and scores, and once the
    // twin ends a new lossless Engine gives this one's bits again (the claim ends with its Engine and the next
    // holder writes its own setting).
    engine.stop();
    { const infernix::Engine ended = std::move(engine); }
    std::vector<float> twin_logprobs;
    {
        infernix::Engine noisy = infernix::test::start_engine(twin);
        twin_logprobs          = noisy.score_tokens(tokens, 1, {.top_k = kTop}).logprobs;
        noisy.stop();
    }
    std::size_t moved = 0;
    for (std::size_t i = 0; i < twin_logprobs.size() && i < full.logprobs.size(); ++i) {
        moved += twin_logprobs[i] != full.logprobs[i] ? 1U : 0U;
    }
    {
        infernix::Engine again = infernix::test::start_engine(options);
        const infernix::ScoreResult back = again.score_tokens(tokens, 1, {.top_k = kTop});
        if (back.logprobs != full.logprobs || back.top_ids != full.top_ids) {
            std::cerr << "FAIL a lossless Engine after a noise twin does not give the route's bits\n";
            return 1;
        }
        again.stop();
    }
    std::cout << "lossless: the twin (seed 7) ran after the reference ended, " << moved << " of "
              << full.logprobs.size() << " log-probabilities moved; the route's bits returned after it\n";
    // The twin rounds every result of the route at random, so a log-probability it leaves is a coincidence (4,399 of 4,399
    // moved on the 27B). One that moves few or none did not get its seed, and the noise floors measured with it would be 0.
    if (twin_logprobs.size() != full.logprobs.size() || moved < full.logprobs.size() / 10 * 9) {
        std::cerr << "FAIL the noise twin moved " << moved << " of " << full.logprobs.size() << " log-probabilities\n";
        return 1;
    }
    std::cout << "lossless: deterministic and width-invariant over " << tokens.size() << " tokens\n";
    return 0;
}
