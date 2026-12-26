// The target forward on a real artifact (INFERNIX_TEST_MUSE_TARGET_ARTIFACT), of the NVFP4 or the 8-bit weights:
//   - its 16 best tokens' log probabilities against the BF16 checkpoint's (fixtures/muse_reference_top16.json). The
//     distance holds the quantization, so the limit of the NVFP4 weights is set between the correct arithmetic's and the nearest defect
//     seen: 0.31 over these cases, and 0.48 with the final norm's gain read as 1 + weight. The 8-bit weights are at 0.056;
//   - with 16-bit activations, with attention-a4-residual's 4-bit terms and with head-a4-residual-3's beside them (the default) a call's
//     columns have the bits of one-column calls at every width, narrow and wide, so logits do not depend on how the prefix cache cut a
//     prompt, nor on a round's width. The same with --a8-activations and --a16-activations, and of the 8-bit weights with 16-bit activations and with --a8-activations.

#include "models/muse_glimmer/execution/dflash2_drafter.h"
#include "program_driver.h"
#include "runtime/engine/muse_glimmer_instance.h"

#include "core/device.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <numeric>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
using namespace infernix;
using namespace infernix::runtime;
using namespace infernix::models::muse_glimmer;
using infernix::models::muse_glimmer::testing::fitted;

constexpr std::uint32_t kContext = 4096;

struct Route {
    const char* name;
    double limit;
    bool terms = false, head_terms = false, a8 = false;
    std::uint32_t mlp_terms = 0;
};
std::vector<Route> routes_of(WeightPrecision weights) {
    if (weights == WeightPrecision::Q8G128) { return {{"16 bits", 0.1}, {.name = "8-bit activations", .limit = 0.2, .a8 = true}}; }
    return {{"16 bits", 0.39}, {"4-bit terms in the attention projections", 0.39, true}, {"4-bit terms there and in the head", 0.39, true, true},
            {.name = "--a8-activations", .limit = 0.39, .terms = true, .head_terms = true, .mlp_terms = 2},
            {.name = "--a16-activations", .limit = 0.39, .terms = true, .head_terms = true, .mlp_terms = 3},
            {.name = "--a16-activations --reproducible", .limit = 0.39, .mlp_terms = 3}};
}

// The logits of positions first - 1 on (the last token is a target only), computed in calls of `width` tokens.
std::vector<float> logits_of(const MuseGlimmerInstance& instance, DeviceContext& device, const std::vector<TokenId>& ids,
                             std::uint32_t width, std::uint32_t first, const Route& route) {
    ProgramSpec spec{.lanes = 1, .context = kContext, .chunk = width, .score_rows = std::min(width, 64U), .terms = route.terms, .head_terms = route.head_terms, .a8 = route.a8, .mlp_terms = route.mlp_terms, .reply_terms = route.mlp_terms};
    spec.pages = minimum_pages(spec);
    Program program(instance.trunk, plan_program(fitted(instance.trunk, spec)), device);
    ScoreOptions options;
    options.logits_positions.resize(ids.size() - first);
    std::iota(options.logits_positions.begin(), options.logits_positions.end(), 0U);
    return program.causal_score(instance.frontend.prepare_tokens(ids), first, options).logits;
}

// A window's log-probabilities and ranks, in calls wider and narrower than a head's tile, against FP64 over the logits the
// same call returns.
bool statistics(const MuseGlimmerInstance& instance, DeviceContext& device, const std::vector<TokenId>& ids, std::uint32_t width) {
    ProgramSpec spec{.lanes = 1, .context = kContext, .chunk = width, .score_rows = std::min(width, 64U)};
    spec.pages = minimum_pages(spec);
    Program program(instance.trunk, plan_program(fitted(instance.trunk, spec)), device);
    constexpr std::uint32_t kFirst = 3, kTop = 5, kCandidates = 2;
    const std::size_t scored       = ids.size() - kFirst;
    ScoreOptions options;
    options.top_k                   = kTop;
    options.candidates_per_position = kCandidates;
    for (std::size_t i = 0; i < scored; ++i) {
        options.candidates.push_back(static_cast<TokenId>(i * 977 % kTargetVocabSize));
        options.candidates.push_back(static_cast<TokenId>(kTargetVocabSize - 1));
    }
    options.logits_positions.resize(scored);
    std::iota(options.logits_positions.begin(), options.logits_positions.end(), 0U);
    const auto got = program.causal_score(instance.frontend.prepare_tokens(ids), kFirst, options);
    ScoreOptions narrow;
    narrow.argmax_only = true;
    const auto best    = program.causal_score(instance.frontend.prepare_tokens(ids), kFirst, narrow).top_ids;
    double worst       = 0;
    bool ranked        = best.size() == scored;
    for (std::size_t i = 0; i < scored && ranked; ++i) {
        const float* x   = got.logits.data() + i * kTargetVocabSize;
        const double top = *std::max_element(x, x + kTargetVocabSize);
        double sum       = 0;
        for (std::uint32_t v = 0; v < kTargetVocabSize; ++v) { sum += std::exp(x[v] - top); }
        const auto want = [&](TokenId id) { return x[id] - top - std::log(sum); };
        worst           = std::max(worst, std::abs(got.logprobs[i] - want(ids[kFirst + i])));
        for (std::uint32_t k = 0; k < kCandidates; ++k) {
            const std::size_t at = i * kCandidates + k;
            worst                = std::max(worst, std::abs(got.candidate_logprobs[at] - want(options.candidates[at])));
        }
        std::vector<TokenId> order(kTargetVocabSize);
        std::iota(order.begin(), order.end(), 0);
        std::partial_sort(order.begin(), order.begin() + kTop, order.end(),
                          [&](TokenId a, TokenId b) { return x[a] > x[b] || (x[a] == x[b] && a < b); });
        ranked = ranked && best[i] == order[0];
        for (std::uint32_t k = 0; k < kTop; ++k) {
            ranked = ranked && got.top_ids[i * kTop + k] == order[k];
            worst  = std::max(worst, std::abs(got.top_logprobs[i * kTop + k] - want(order[k])));
        }
    }
    std::cout << "scores in calls of " << width << ": log-probabilities within " << worst << " of FP64, ranks "
              << (ranked ? "equal" : "DIFFERENT") << "\n";
    return ranked && worst < 2e-5;
}

// The mean distance over a case's positions of the reference's best tokens' log probabilities, the median position's.
double top_distance(const nlohmann::json& c, const std::vector<float>& logits) {
    std::vector<double> rows;
    for (std::size_t r = 0; r < c.at("positions").size(); ++r) {
        const float* x    = logits.data() + c.at("positions")[r].get<std::size_t>() * kTargetVocabSize;
        const double best = *std::max_element(x, x + kTargetVocabSize);
        double sum        = 0;
        for (std::uint32_t v = 0; v < kTargetVocabSize; ++v) { sum += std::exp(x[v] - best); }
        const double norm = best + std::log(sum);
        const auto &ids = c.at("top_ids")[r], &reference = c.at("top_logprobs")[r];
        double distance = 0;
        for (std::size_t i = 0; i < ids.size(); ++i) {
            distance += std::abs(x[ids[i].get<std::size_t>()] - norm - reference[i].get<double>());
        }
        rows.push_back(distance / static_cast<double>(ids.size()));
    }
    std::ranges::sort(rows);
    return (rows[rows.size() / 2] + rows[(rows.size() - 1) / 2]) / 2;
}

} // namespace

int main(int argc, char** argv) {
    const char* path = std::getenv("INFERNIX_TEST_MUSE_TARGET_ARTIFACT");
    if (path == nullptr || *path == '\0') {
        std::cout << "SKIP: set INFERNIX_TEST_MUSE_TARGET_ARTIFACT\n";
        return 77;
    }
    try {
        if (argc != 2) { throw std::invalid_argument("usage: test_text_forward_real <fixtures directory>"); }
        std::ifstream file(std::string(argv[1]) + "/muse_reference_top16.json");
        const auto fixture = nlohmann::json::parse(file);
        EngineOptions options;
        options.artifact_path         = path;
        options.max_context           = kContext;
        options.kv_capacity           = KvCapacityPolicy::explicit_capacity(kContext);
        options.use_cuda_graph        = false;
        options.fast_paths            = false; // the reproducible route
        options.context_cache.enabled = false;
        DeviceContext device(options.device);
        const auto load = construct_muse_glimmer(options, device);

        const auto routes = routes_of(load.instance->trunk.weights());
        bool ok = true;
        for (const Route& route : routes) {
            double total = 0;
            for (const auto& c : fixture.at("cases")) {
                auto ids = c.at("token_ids").get<std::vector<TokenId>>();
                ids.push_back(0); // a target only: every real token is an input
                const double d = top_distance(c, logits_of(*load.instance, device, ids, 16, 1, route));
                std::cout << route.name << ", " << c.at("name").get<std::string>() << ": best tokens' log probabilities " << d << " from the reference\n";
                total += d;
            }
            const double mean = total / static_cast<double>(fixture.at("cases").size());
            std::cout << route.name << ", mean " << mean << " (limit " << route.limit << ")\n";
            if (!(mean < route.limit)) {
                std::cerr << "FAILED: the target's distribution is too far from the reference\n";
                ok = false;
            }
        }
        {
            auto ids = fixture.at("cases")[0].at("token_ids").get<std::vector<TokenId>>();
            while (ids.size() < 150) { ids.push_back(ids[ids.size() % 37]); }
            ids.resize(150);
            for (const std::uint32_t width : {48U, 100U, 1024U}) { ok = statistics(*load.instance, device, ids, width) && ok; }
        }
        // Inside the window, and past it across page and ring boundaries: the last 24 positions' logits.
        constexpr std::size_t kRows = 24;
        const auto seed             = fixture.at("cases")[0].at("token_ids").get<std::vector<TokenId>>();
        for (const std::size_t length : {std::size_t{90}, std::size_t{2300}}) {
            std::vector<TokenId> ids;
            for (std::size_t i = 0; i < length + 1; ++i) { ids.push_back(seed[i % seed.size()]); }
            const auto first = static_cast<std::uint32_t>(length + 1 - kRows);
            std::vector<float> before;
            for (const Route& route : routes) {
                const auto base = logits_of(*load.instance, device, ids, 16, first, route);
                if (base == before) { throw std::runtime_error(std::string("the route did not run: ") + route.name); }
                before = base;
                const auto widths = length < 100 ? std::vector<std::uint32_t>{1, 2, 3, 5, 8, 9, 15, 17, 33, 64, 90}
                                                 : std::vector<std::uint32_t>{65, 640, 1024, 2048};
                for (const std::uint32_t width : widths) {
                    const auto got = logits_of(*load.instance, device, ids, width, first, route);
                    for (std::size_t p = 0; p < kRows; ++p) {
                        if (std::memcmp(&got[p * kTargetVocabSize], &base[p * kTargetVocabSize], kTargetVocabSize * sizeof(float)) != 0) {
                            std::cerr << "FAILED: " << length << " tokens, position " << first - 1 + p
                                      << " has other logits in calls of " << width << " than of 16: " << route.name << '\n';
                            ok = false;
                            break;
                        }
                    }
                }
            }
        }
        std::cout << (ok ? "OK" : "FAIL") << " Muse text forward\n";
        return ok ? 0 : 1;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
