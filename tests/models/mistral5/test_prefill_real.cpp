// Whole vs split public execution on the same histories. Include the
// first sparse decision in decode and in prefill, and a full 4K call.
#include "infernix/engine.h"
#include "runtime/contract/execution.h"

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <stdexcept>
#include <vector>

namespace {
using namespace infernix;

std::vector<std::uint32_t> capture(Engine& engine, const std::vector<TokenId>& ids, int length) {
    RequestOptions request;
    request.execution.requested_output_tokens = 3;
    request.execution.sampling.temperature = 0.0F;
    request.execution.constraint.capture_logits = true;
    request.stop.include_model_defaults = false;
    request.output.raw = true;
    for (int i = 0; i < 3; ++i) {
        request.execution.constraint.steps.push_back({ids[(length + i) % ids.size()]});
    }
    const std::vector<TokenId> prompt(ids.begin(), ids.begin() + length);
    const auto result = engine.generate(engine.prepare_tokens(prompt), request);
    if (result.constrained_draws.size() != 3) { throw std::runtime_error("incomplete draws"); }
    std::vector<std::uint32_t> words;
    for (const auto& draw : result.constrained_draws) {
        if (draw.logits.size() != 262144) { throw std::runtime_error("incomplete logits"); }
        for (float x : draw.logits) {
            if (!std::isfinite(x)) { throw std::runtime_error("nonfinite logit"); }
            words.push_back(std::bit_cast<std::uint32_t>(x));
        }
    }
    return words;
}

void test(const char* path, const char* corpus) {
    std::ifstream input(corpus);
    std::vector<TokenId> ids(4096);
    for (auto& id : ids) {
        if (!(input >> id)) { throw std::runtime_error("need 4096 Tekken IDs"); }
    }
    EngineOptions opts;
    opts.artifact_path = path;
    opts.max_context = 4100;
    opts.max_concurrency = 1;
    opts.kv_capacity = KvCapacityPolicy::automatic();
    opts.kv_cache = KvCacheStorage::Int8Group64;
    opts.context_cache.enabled = false;
    opts.use_cuda_graph = false;
    opts.fast_paths = false;
    const auto automatic = Engine::plan(opts);
    auto forced = opts;
    forced.prefill_chunk = 4096;
    const auto fixed = Engine::plan(forced);
    if (!automatic.fits || !fixed.fits || automatic.vram.workspace_bytes != fixed.vram.workspace_bytes) {
        throw std::runtime_error("expected full-width automatic prefill on the test GPU");
    }
    const auto room = automatic.vram.headroom_bytes + automatic.vram.left_bytes +
                      automatic.vram.expert_cache_bytes.value_or(0);
    // Leave 512 MiB less than the full-width workspace needs.
    const auto pressure = room + (512ULL << 20);
    auto limited = opts;
    limited.vram_headroom_bytes = pressure;
    forced.vram_headroom_bytes = pressure;
    const auto smaller = Engine::plan(limited);
    if (!smaller.fits || smaller.vram.workspace_bytes >= fixed.vram.workspace_bytes || Engine::plan(forced).fits) {
        throw std::runtime_error("automatic vs explicit prefill under pressure");
    }
    std::vector<std::uint32_t> reference;
    bool different = false;
    for (auto chunk : {128U, 512U, 1024U, 2048U, 4096U}) {
        opts.prefill_chunk = chunk == 4096 ? 0 : chunk;
        Engine engine(opts);
        if (engine.options().prefill_chunk != chunk || engine.load_summary().prefill_chunk != chunk) {
            throw std::runtime_error("resolved chunk differs at load");
        }
        std::vector<std::uint32_t> got;
        for (int length : {2047, 4096}) {
            const auto words = capture(engine, ids, length);
            got.insert(got.end(), words.begin(), words.end());
        }
        if (reference.empty()) { reference = got; }
        std::size_t count = 0;
        for (std::size_t i = 0; i < got.size(); ++i) { count += got[i] != reference[i]; }
        std::printf("chunk %u differing %zu/%zu\n", chunk, count, got.size());
        different |= count != 0;
    }
    if (different) { throw std::runtime_error("forced logits changed with prefill chunk"); }
}
} // namespace

int main() {
    try {
        const auto* path = std::getenv("INFERNIX_TEST_MISTRAL5_FULL");
        const auto* corpus = std::getenv("INFERNIX_TEST_MISTRAL5_CORPUS");
        if (!path || !*path || !corpus || !*corpus) { return 77; }
        test(path, corpus);
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "%s\n", e.what());
        return 1;
    }
}
