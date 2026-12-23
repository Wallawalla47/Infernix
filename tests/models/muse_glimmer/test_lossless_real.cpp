// The --lossless route on the real NVFP4 artifact (INFERNIX_TEST_MUSE_TARGET_ARTIFACT). Its operations are checked one by one
// against exact oracles (infernix_lossless_ops_test, infernix_lossless_linear_test, infernix_muse_glimmer_text_kernels_test);
// here, what they compose to:
//   - its best tokens' log probabilities are as near the BF16 checkpoint's as test_text_forward_real asks of the other routes;
//   - a position's logits have the same bits in calls of any width, inside and past the sliding window;
//   - a request's tokens are the same alone, beside others, from a cached prefix and after a pause that recomputes it.

#include "program_driver.h"
#include "core/device.h"
#include "runtime/engine/muse_glimmer_instance.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <numeric>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace {
using namespace infernix;
using namespace infernix::runtime;
using namespace infernix::models::muse_glimmer;
using infernix::models::muse_glimmer::testing::Driver;
using infernix::models::muse_glimmer::testing::fitted;
using infernix::models::muse_glimmer::testing::Request;

constexpr double kTopLimit       = 0.39; // test_text_forward_real.cpp's
constexpr std::uint32_t kContext = 4096, kLanes = 2;

std::vector<float> logits_of(const MuseGlimmerInstance& instance, DeviceContext& device, const std::vector<TokenId>& ids,
                             std::uint32_t width, std::uint32_t first) {
    ProgramSpec spec{.lanes = 1, .context = kContext, .chunk = width, .score_rows = std::min(width, 64U), .lossless = true};
    spec.pages = minimum_pages(spec);
    Program program(instance.trunk, plan_program(fitted(instance.trunk, spec)), device);
    ScoreOptions options;
    options.logits_positions.resize(ids.size() - first);
    std::iota(options.logits_positions.begin(), options.logits_positions.end(), 0U);
    return program.causal_score(instance.frontend.prepare_tokens(ids), first, options).logits;
}

double top_distance(const nlohmann::json& c, const std::vector<float>& logits) {
    std::vector<double> rows;
    for (std::size_t r = 0; r < c.at("positions").size(); ++r) {
        const float* x    = logits.data() + c.at("positions")[r].get<std::size_t>() * kTargetVocabSize;
        const double best = *std::max_element(x, x + kTargetVocabSize);
        double sum        = 0;
        for (std::uint32_t v = 0; v < kTargetVocabSize; ++v) { sum += std::exp(x[v] - best); }
        const auto &ids = c.at("top_ids")[r], &reference = c.at("top_logprobs")[r];
        double distance = 0;
        for (std::size_t i = 0; i < ids.size(); ++i) {
            distance += std::abs(x[ids[i].get<std::size_t>()] - best - std::log(sum) - reference[i].get<double>());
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
        if (argc != 2) { throw std::invalid_argument("usage: test_lossless_real <fixtures directory>"); }
        std::ifstream file(std::string(argv[1]) + "/muse_reference_top16.json");
        const auto fixture = nlohmann::json::parse(file);
        EngineOptions options;
        options.artifact_path                     = path;
        options.max_context                       = kContext;
        options.max_concurrency                   = kLanes;
        options.kv_capacity                       = KvCapacityPolicy::explicit_capacity((kLanes + 1) * kContext);
        options.lossless                          = true;
        options.fast_paths                        = false;
        options.context_cache.host_capacity_bytes = 1ULL << 30;
        DeviceContext device(options.device);
        const auto load = construct_muse_glimmer(options, device);
        bool ok         = true;

        double total = 0;
        for (const auto& c : fixture.at("cases")) {
            auto ids = c.at("token_ids").get<std::vector<TokenId>>();
            ids.push_back(0); // a target only: every real token is an input
            total += top_distance(c, logits_of(*load.instance, device, ids, 64, 1));
        }
        const double mean = total / static_cast<double>(fixture.at("cases").size());
        std::cout << "best tokens' log probabilities " << mean << " from the reference (limit " << kTopLimit << ")\n";
        if (!(mean < kTopLimit)) {
            std::cerr << "FAILED: the target's distribution is too far from the reference\n";
            ok = false;
        }

        constexpr std::size_t kRows = 12;
        const auto seed             = fixture.at("cases")[0].at("token_ids").get<std::vector<TokenId>>();
        const auto repeated         = [&](std::size_t length) {
            std::vector<TokenId> ids;
            for (std::size_t i = 0; i < length; ++i) { ids.push_back(seed[(i + i / seed.size()) % seed.size()]); }
            return ids;
        };
        for (const std::size_t length : {std::size_t{40}, std::size_t{2300}}) {
            const auto ids    = repeated(length + 1);
            const auto first  = static_cast<std::uint32_t>(length + 1 - kRows);
            const auto widths = length < 100 ? std::vector<std::uint32_t>{16, 1, 7, 40} : std::vector<std::uint32_t>{256, 600, 2048};
            const auto base   = logits_of(*load.instance, device, ids, widths.front(), first);
            for (std::size_t w = 1; w < widths.size(); ++w) {
                const auto got = logits_of(*load.instance, device, ids, widths[w], first);
                const bool equal = std::memcmp(got.data(), base.data(), base.size() * sizeof(float)) == 0;
                std::cout << length << " tokens in calls of " << widths[w] << (equal ? ": the same bits\n" : ": OTHER bits\n");
                ok = ok && equal;
            }
        }

        Program& program = *load.instance->program;
        Driver driver(program, load.instance->frontend);
        const auto request = [&](std::size_t length, std::uint32_t tokens) { return Request{.ids = repeated(length), .tokens = tokens}; };
        const auto same    = [&](const Request& want, const Request& got, const char* what) {
            std::cout << what << (want.out == got.out ? ": tokens equal\n" : ": OTHER tokens\n");
            ok = ok && want.out == got.out;
        };
        Request alone = request(300, 12), other = request(77, 12);
        driver.start(alone, 0, true); // publishes its prompt
        driver.run(std::vector<Request*>{&alone});
        driver.start(other, 1);
        driver.run(std::vector<Request*>{&other});
        Request beside = request(300, 12), beside_other = request(77, 12);
        driver.start(beside, 1);
        driver.start(beside_other, 0);
        driver.run(std::vector<Request*>{&beside, &beside_other});
        same(alone, beside, "beside another request");
        same(other, beside_other, "beside a longer request");
        Request cached;
        for (int wait = 0; wait < 500; ++wait) { // the snapshots' transfers land
            program.maintain();
            cached = request(300, 12);
            cached.base.emplace(program.plan_request(load.instance->frontend.prepare_tokens(cached.ids), {.requested_output_tokens = cached.tokens}));
            if (program.hybrid_sources(*cached.base, nullptr).front().reused_tokens != 0) { break; }
            std::this_thread::sleep_for(std::chrono::milliseconds(10));
        }
        driver.start(cached, 0, true);
        driver.run(std::vector<Request*>{&cached});
        std::cout << cached.reused << " tokens from the prefix cache\n";
        ok = ok && cached.reused != 0;
        same(alone, cached, "from a cached prefix");
        Request paused = request(300, 12);
        driver.start(paused, 0);
        for (int i = 0; i < 5; ++i) { driver.round(std::vector<Request*>{&paused}); }
        driver.replay(paused, 1);
        driver.run(std::vector<Request*>{&paused});
        same(alone, paused, "after a pause");
        std::cout << (ok ? "OK" : "FAIL") << " Muse lossless route\n";
        return ok ? 0 : 1;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
