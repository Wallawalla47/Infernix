// Sequential EngineHost handovers use immutable weights only. Run
// with a two-block text slice or the full two-part Nano artifact.
#include "infernix/engine.h"

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>
#include <vector>

namespace {
using namespace infernix;
using Clock = std::chrono::steady_clock;

void check(bool ok, const char* message) {
    if (!ok) { throw std::runtime_error(message); }
}

void test(const char* path) {
    EngineHost host;
    EngineOptions o;
    o.artifact_path = path;
    o.expert_state_off = true;
    // The reference is mixed8, the set --a8-activations takes; automatic resolves to dense8 without it.
    o.mistral5_weights = Mistral5Weights::Mixed8;
    o.max_context = 128;
    o.kv_cache = KvCacheStorage::Int8Group64;
    o.kv_capacity = KvCapacityPolicy::automatic();
    o.context_cache.enabled = false;
    o.prefill_chunk = 8;
    o.fast_paths = false;
    const std::vector<TokenId> ids{1, 1200, 596, 34444, 121, 99};
    auto check_load = [&](const Engine& engine, bool reused, Clock::time_point started) {
        const auto& s = engine.load_summary();
        const auto elapsed = std::chrono::duration<double>(Clock::now() - started).count();
        check(!host.kept_bytes() && s.weights_reused == reused, "shelf take");
        check(s.weights_converted_at_load.has_value(), "conversion summary missing");
        const auto& conversion = *s.weights_converted_at_load;
        std::printf("Nano host %s %s %.3f s read %llu upload %llu\n", conversion.weight_set.c_str(),
                    s.weights_reused ? "kept" : "cold", elapsed, static_cast<unsigned long long>(s.artifact_bytes_read),
                    static_cast<unsigned long long>(s.host_to_device_bytes));
        if (reused) {
            constexpr auto record = 2ULL * 4096 * 768 * 17 / 32;
            check(bool(s.expert_ram_records_read) == o.expert_ram_bytes.has_value(), "tier prefill on restart");
            check(!conversion.seconds && !s.host_to_device_bytes && !s.upload_seconds && !s.peak_staging_bytes &&
                  s.artifact_bytes_read == record * s.expert_ram_records_read, "shelf reported reloading weights");
        } else {
            check(conversion.seconds && s.host_to_device_bytes && s.artifact_bytes_read, "cold weight reads");
        }
    };
    auto score = [&](bool reused) {
        auto scoring = o;
        scoring.purpose = EnginePurpose::CausalScoring;
        const auto start = Clock::now();
        Engine engine(scoring, host);
        check_load(engine, reused, start);
        ScoreOptions query;
        query.logits_positions = {0, 1, 2, 3, 4};
        auto result = engine.score_tokens(ids, 1, query);
        check(result.logits.size() == 5 * 262144, "missing full scores");
        return std::move(result.logits);
    };
    auto generate = [&](bool reused) {
        const auto start = Clock::now();
        Engine engine(o, host);
        check_load(engine, reused, start);
        RequestOptions request;
        request.stop.include_model_defaults = false;
        request.execution.requested_output_tokens = 7;
        request.execution.sampling.temperature = 0.0F;
        request.output.raw = true;
        auto result = engine.generate(engine.prepare_tokens(ids), request);
        check(result.generated_token_ids.size() == 7, "generation length");
        return result.generated_token_ids;
    };

    const auto cold = generate(false);
    const auto retained = host.kept_bytes();
    check(retained > (1536ULL << 20), "expected full bank and embedding");
    check(cold == generate(true) && retained == host.kept_bytes(), "generation handover");
    const auto reference = score(true);
    o.prefill_chunk = 3;
    check(reference == score(true), "changed workspace retained a prior sequence");
    const auto reject = [&](EngineOptions invalid) {
        try { (void)Engine::plan(invalid); } catch (const std::invalid_argument&) { return; }
        throw std::runtime_error("incompatible MXFP8 activations were accepted");
    };
    o.a8_activations = true;
    reject(o); // reproducible
    o.fast_paths = true;
    auto incompatible = o;
    incompatible.expert_a16_activations = true;
    reject(incompatible);
    incompatible = o;
    incompatible.lossless = true;
    incompatible.kv_cache = KvCacheStorage::BFloat16;
    incompatible.mistral5_weights = Mistral5Weights::Exact;
    reject(incompatible);
    const auto mx = score(false);
    o.prefill_chunk = 8;
    check(reference != mx && mx == score(true), "stale MXFP8 binding or chunk dependence");
    o.a8_activations = o.fast_paths = false;
    o.expert_a16_activations = true;
    check(reference == score(false), "stale A16 binding");
    o.expert_a16_activations = false;
    o.prefill_chunk = 3;
    o.mistral5_weights = Mistral5Weights::Dense8;
    const auto dense = score(false);
    check(reference != dense && score(true) == dense, "stale Q8 binding");
    o.mistral5_weights = Mistral5Weights::Mixed8;
    check(reference == score(false), "mixed8 rebind");
    o.logits_dtype = LogitsDtype::BF16;
    const auto bf16 = score(false);
    check(bf16 != reference && bf16 == score(true), "stale logits precision");
    o.logits_dtype = LogitsDtype::FP32;
    o.expert_ram_bytes = 768ULL << 20;
    check(reference == score(false) && host.kept_bytes() < retained, "tier switch");
    check(reference == score(true), "new fetch channel on kept model");
    o.expert_ram_bytes.reset();
    check(reference == score(false) && host.kept_bytes() == retained, "full bank after tier");
    host.release();
    check(!host.kept_bytes(), "shelf release");
    check(cold == generate(false), "release and reload");
    host.release();
    std::puts("PASS Nano EngineHost, scoring and generation, precision, placement and release");
}
} // namespace

int main() {
    const auto* path = std::getenv("INFERNIX_TEST_MISTRAL5_HOST");
    if (!path || !*path) { return 77; }
    try {
        test(path);
    } catch (const std::exception& e) {
        std::fprintf(stderr, "%s\n", e.what());
        return 1;
    }
}
