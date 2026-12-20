// Compare real artifact fetches against the same native operands
// resident in RAM. The frozen history spans three scoring chunks.
// A missing stripe variable selects the ordinary unstriped tier.
// The tier also gives RAM back under a simulated shortage, with no
// prefix cache beside it, and takes it again, without changing a logit.
#include "infernix/engine.h"
#include "runtime/expert_offload/prefix_pressure.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <numeric>
#include <stdexcept>
#include <thread>
#include <vector>

namespace {
using namespace infernix;

void require(bool ok, const char* why) {
    if (!ok) { throw std::runtime_error(why); }
}

void check_tier(Engine& engine, const EnginePlan& plan) {
    const auto memory = engine.memory_summary().expert_cache;
    const auto& load = engine.load_summary();
    require(memory && memory->ssd_tier && memory->host_ram_bytes > 0 &&
            memory->host_ram_bytes <= plan.ram.experts_bytes.value(), "tier RAM usage");
    require(load.expert_ram_records_read > 0 &&
            load.expert_ram_records_read < memory->routed_experts, "not a partial bank");
    std::printf("tier %llu bytes, read %llu/%llu records, frames %u\n",
                static_cast<unsigned long long>(memory->host_ram_bytes),
                static_cast<unsigned long long>(load.expert_ram_records_read),
                static_cast<unsigned long long>(memory->routed_experts), memory->frames);
}

void test(const char* artifact, const char* stripe) {
    constexpr std::uint64_t mib = 1ULL << 20;
    EngineOptions o;
    o.artifact_path = artifact;
    o.max_context = 128;
    o.prefill_chunk = 8;
    o.kv_capacity = KvCapacityPolicy::automatic();
    o.kv_cache = KvCacheStorage::Int8Group64;
    o.context_cache.enabled = false;
    o.expert_state_off = true;
    o.fast_paths = std::getenv("INFERNIX_TEST_MISTRAL5_FAST") != nullptr;
    o.purpose = EnginePurpose::CausalScoring;
    std::vector<TokenId> ids{1};
    for (int i = 0; i < 21; ++i) { ids.push_back(1234 + 10127 * i); }
    ScoreOptions query;
    query.logits_positions.resize(ids.size() - 1);
    std::iota(query.logits_positions.begin(), query.logits_positions.end(), 0);
    const auto full = Engine::plan(o);
    require(full.fits && full.ram.tier == EnginePlanExpertTier::Full, "requires a full-bank control");
    RequestOptions r;
    r.execution.requested_output_tokens = static_cast<std::uint32_t>(ids.size() - 1);
    r.execution.sampling.temperature = 0.0F;
    r.execution.constraint.capture_logits = true;
    r.output.raw = true;
    r.stop.include_model_defaults = false;
    for (auto it = ids.begin() + 1; it != ids.end(); ++it) { r.execution.constraint.steps.push_back({*it}); }
    std::vector<float> expected, decoded;
    std::uint64_t weight_bytes = 0;
    {
        Engine engine(o);
        expected = engine.score_tokens(ids, 1, query).logits;
        require(expected.size() == (ids.size() - 1) * 262144, "control logit rows");
        weight_bytes = engine.model_metadata().weight_bytes;
    }
    {
        // Decode sums in its own order, so its reference is the full
        // bank's decode. The first row is the prompt's and equals scoring.
        auto control = o;
        control.purpose = EnginePurpose::Generation;
        control.use_cuda_graph = true;
        Engine engine(control);
        const auto run = engine.generate(engine.prepare_tokens({ids.front()}), r);
        require(run.constrained_draws.size() + 1 == ids.size(), "control generation");
        for (const auto& draw : run.constrained_draws) {
            decoded.insert(decoded.end(), draw.logits.begin(), draw.logits.end());
        }
        require(decoded.size() == expected.size() &&
                std::equal(decoded.begin(), decoded.begin() + 262144, expected.begin()), "control prompt logits");
    }
    o.expert_ram_bytes = 768 * mib;
    o.expert_pin_bytes = 32 * mib;
    const auto invalid = Engine::plan(o);
    require(!invalid.fits && invalid.error.find("pinned expert slots") != std::string::npos,
            "insufficient pinned ring accepted");
    o.expert_pin_bytes.reset();
    if (stripe && *stripe) { o.expert_stripe_path = stripe; }
    if (!o.expert_stripe_path.empty()) {
        auto collision = o;
        collision.purpose = EnginePurpose::Generation;
        collision.route_trace_path = o.expert_stripe_path;
        bool refused = false;
        try { (void)Engine::plan(collision); }
        catch (const std::invalid_argument& e) {
            refused = std::string_view(e.what()).find("overlaps the expert stripe") != std::string_view::npos;
        }
        require(refused, "trace could overwrite expert stripe");
    }
    const auto scoring = Engine::plan(o);
    require(scoring.fits && scoring.ram.tier == EnginePlanExpertTier::Ssd &&
            scoring.ram.experts_bytes.value() <= *o.expert_ram_bytes &&
            scoring.ram.pinned_bytes < full.ram.pinned_bytes, "incorrect tier planning");
    {
        Engine engine(o);
        check_tier(engine, scoring);
        require(engine.model_metadata().weight_bytes == weight_bytes, "missing logical expert bytes");
        for (int repeat = 0; repeat < 2; ++repeat) {
            require(engine.score_tokens(ids, 1, query).logits == expected, "tiered scoring logits");
        }
    }
    o.purpose = EnginePurpose::Generation;
    o.expert_ram_bytes = 1024 * mib;
    o.expert_pin_bytes = 768 * mib;
    o.use_cuda_graph = true;
    o.ram_resize = true;
    std::atomic<std::uint64_t> available{64ULL << 30};
    struct ResetReader {
        ~ResetReader() { runtime::paged_prefix::testing::set_ram_available({}); }
    } reset;
    runtime::paged_prefix::testing::set_ram_available([&] { return available.load(); });
    const auto generation = Engine::plan(o);
    require(generation.fits && generation.ram.tier == EnginePlanExpertTier::Ssd, "tier generation plan");
    Engine engine(o);
    check_tier(engine, generation);
    const auto check_logits = [&] {
        const auto result = engine.generate(engine.prepare_tokens({ids.front()}), r);
        require(result.generated_token_ids.size() + 1 == ids.size() &&
                std::equal(result.generated_token_ids.begin(), result.generated_token_ids.end(), ids.begin() + 1) &&
                result.constrained_draws.size() == r.execution.requested_output_tokens, "forced history");
        for (std::size_t i = 0; i < result.constrained_draws.size(); ++i) {
            const auto& row = result.constrained_draws[i].logits;
            require(row.size() == 262144 && std::equal(row.begin(), row.end(), decoded.begin() + i * 262144),
                    "tiered generation logits");
        }
    };
    check_logits();
    check_logits();
    const auto experts = [&] { return engine.runtime_stats().memory.host.experts; };
    const auto wait_until = [&](auto ready, const char* what) {
        const auto end = std::chrono::steady_clock::now() + std::chrono::seconds(40);
        while (!ready(experts())) {
            require(std::chrono::steady_clock::now() < end, what);
            std::this_thread::sleep_for(std::chrono::milliseconds(50));
        }
    };
    const auto initial = experts();
    available = 1ULL << 30;
    wait_until([&](auto n) { return n && n < initial; }, "the tier kept its RAM under pressure");
    const auto reduced = experts();
    check_logits();
    available = 64ULL << 30;
    wait_until([&](auto n) { return n >= initial; }, "the tier did not take its RAM back");
    check_logits();
    std::printf("expert RAM %llu -> %llu -> %llu bytes\n", static_cast<unsigned long long>(initial),
                static_cast<unsigned long long>(reduced), static_cast<unsigned long long>(experts()));
    const auto stats = engine.runtime_stats();
    require(stats.expert_cache && stats.expert_cache->cpu_served && stats.expert_cache->landed &&
            stats.expert_cache->hits && !stats.device_main_kv_occupied_pages, "tier traffic or leaked pages");
    std::printf("PASS tier, 21 full-vocabulary rows x 6, %llu hits, %llu landed, %llu CPU\n",
                static_cast<unsigned long long>(stats.expert_cache->hits),
                static_cast<unsigned long long>(stats.expert_cache->landed),
                static_cast<unsigned long long>(stats.expert_cache->cpu_served));
}
} // namespace

int main() {
    const auto* path = std::getenv("INFERNIX_TEST_MISTRAL5_TIER");
    if (!path || !*path) { return 77; }
    try { test(path, std::getenv("INFERNIX_TEST_MISTRAL5_STRIPE")); }
    catch (const std::exception& error) {
        std::fprintf(stderr, "%s\n", error.what());
        return 1;
    }
}
