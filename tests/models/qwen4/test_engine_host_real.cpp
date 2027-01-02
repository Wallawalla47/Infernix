// An EngineHost's reused SSD expert tier on a real Qwen3.8-Flash-Next artifact (INFERNIX_QWEN4_ARTIFACT, its n-gram
// volume in INFERNIX_QWEN4_NGRAM; include/infernix/engine.h, docs/maintainer/engine-architecture.md): Engines started
// one after another on one host keep the expert records the last left in the tier's page-locked slots, and give the
// tokens Engines without a host give. The reproducible route (fast paths off), whose output depends only on the request,
// the artifact and the options, whatever the caches hold:
//   A  without a host (its own start pool reads most records while their slots are page-locked): a 1,500-token
//      prompt's greedy continuation and a seeded sampled one (the reference).
//   B  on a new host (nothing kept: every record read): the same tokens; then a 4,000-token prompt moves the RAM tier.
//   C  on the host with other options (two lanes, MTP 3): it keeps most of B's records and serves a request.
//   D  on the host with A's options: it keeps most records, reads the rest, and gives A's tokens.
//   E  on the host with D's options again: it takes D's model (LoadSummary::weights_reused; B, C and D, each after
//      other weights, load theirs), sizes D's expert cache, and gives A's tokens.
// Between Engines the host keeps their slots (EngineHost::kept_bytes), none while an Engine runs, and release() frees
// them. Each start's time and the records it read and kept are printed. Skips (77) without the artifact.
// With INFERNIX_QWEN4_LORA (a PEFT adapter folder the artifact accepts) it also starts adapted Engines on the host, for
// the folder and the weights-file form: an unchanged restart, or a file beside the adapter's, reuses the kept model; an
// edit of adapter_config.json's lora_alpha does not, and gives a fresh Engine's tokens (RX-314).

#include "real_test_env.h"
#include "real_family.h"
#include "infernix/engine.h"
#include "resident_experts.h"

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <exception>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace {

using Tokens = std::vector<infernix::TokenId>;

int failures = 0;

void check(bool ok, const std::string& what) {
    std::printf("%s %s\n", ok ? "  ok  " : "  FAIL", what.c_str());
    if (!ok) { ++failures; }
}

std::string first_difference(const Tokens& a, const Tokens& b) {
    for (std::size_t i = 0; i < a.size() && i < b.size(); ++i) {
        if (a[i] != b[i]) { return "first difference at " + std::to_string(i); }
    }
    return a.size() == b.size() ? "identical" : "lengths differ";
}

Tokens synthetic_tokens(std::size_t count, std::uint32_t seed) {
    Tokens tokens;
    std::uint32_t state = seed * 2654435761U + 1U;
    for (std::size_t i = 0; i < count; ++i) {
        state = state * 1664525U + 1013904223U;
        tokens.push_back(static_cast<infernix::TokenId>(1000U + (state >> 8U) % 30000U));
    }
    return tokens;
}

infernix::EngineOptions base_options(const char* artifact) {
    infernix::EngineOptions options;
    options.artifact_path = artifact;
    if (const char* volume = ::infernix::test::test_env("INFERNIX_QWEN4_NGRAM"); volume != nullptr && *volume != '\0') {
        options.ngram_volume_path = volume;
    }
    options.max_context           = 6144;
    options.kv_capacity           = infernix::KvCapacityPolicy::explicit_capacity(6144); // B's 4,000-token prompt
    options.kv_cache              = infernix::KvCacheStorage::Int8Group64;
    options.fast_paths            = false;
    options.context_cache.enabled = false;
    return options;
}

infernix::RequestOptions request(float temperature, std::uint64_t seed, std::uint32_t tokens) {
    infernix::RequestOptions options;
    options.execution.requested_output_tokens = tokens;
    options.execution.sampling.temperature    = temperature;
    options.execution.sampling.top_k          = 20;
    options.execution.sampling.top_p          = 0.95F;
    options.execution.sampling.seed           = seed;
    options.stop.include_model_defaults       = false;
    return options;
}

struct Outputs {
    Tokens greedy, sampled;
};

Outputs run(infernix::Engine& engine, const Tokens& prompt) {
    Outputs out;
    out.greedy  = engine.generate(engine.prepare_tokens(prompt), request(0.0F, 0, 48)).generated_token_ids;
    out.sampled = engine.generate(engine.prepare_tokens(prompt), request(1.0F, 7, 48)).generated_token_ids;
    return out;
}

struct Start {
    std::uint64_t read = 0, kept = 0;
    bool reused         = false; // LoadSummary::weights_reused
    bool offloaded      = false; // the start has an expert cache (offloaded experts)
    std::uint32_t frames = 0;    // the expert cache's frames the start sized (0: resident experts)
};

Start report(const char* name, infernix::Engine& engine) {
    const infernix::LoadSummary load = engine.load_summary();
    const auto cache                 = engine.memory_summary().expert_cache;
    const Start start{load.expert_ram_records_read, load.expert_ram_records_kept, load.weights_reused, cache.has_value(),
                      cache ? static_cast<std::uint32_t>(cache->startup_frames) : 0U};
    std::printf("  %s: started in %.1f s; weights %s; expert records read %llu, kept %llu; expert cache %u frames\n",
                name, load.load_seconds, start.reused ? "kept by the host" : "loaded",
                static_cast<unsigned long long>(start.read), static_cast<unsigned long long>(start.kept), start.frames);
    return start;
}

// The adapter configuration's lora_alpha multiplied by `factor` (candidates RX-314: alpha sets every module's scale, so
// the adapted logits change with it while the weights file does not).
void scale_lora_alpha(const std::filesystem::path& config, double factor) {
    std::string text;
    {
        std::ifstream in(config, std::ios::binary);
        text.assign(std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>());
    }
    const std::size_t key = text.find("\"lora_alpha\"");
    if (key == std::string::npos) { throw std::runtime_error(config.string() + " has no lora_alpha"); }
    const std::size_t begin = text.find_first_of("0123456789.-", text.find(':', key));
    const std::size_t end   = text.find_first_not_of("0123456789.-eE+", begin);
    char value[64];
    std::snprintf(value, sizeof(value), "%.9g", std::stod(text.substr(begin, end - begin)) * factor);
    text.replace(begin, end - begin, value);
    std::ofstream out(config, std::ios::binary | std::ios::trunc);
    out << text;
}

// A --lora adapter whose adapter_config.json changes alpha between starts on one host, for the folder and the weights-file
// form: an unchanged restart takes the kept model, an edited one does not, and its tokens are a fresh Engine's, which
// differ from the unedited adapter's (INFERNIX_QWEN4_LORA: an adapter folder this model accepts; it is copied first).
void lora_alpha_case(const char* artifact, infernix::EngineHost& host, const Tokens& prompt, const char* adapter) {
    namespace fs = std::filesystem;
    const fs::path copy = fs::temp_directory_path() / "infernix_engine_host_lora";
    const auto greedy = [&](infernix::EngineOptions options, infernix::EngineHost* on, bool* reused) {
        const auto start = [&](infernix::Engine& engine) {
            if (reused != nullptr) { *reused = engine.load_summary().weights_reused; }
            return engine.generate(engine.prepare_tokens(prompt), request(0.0F, 0, 24)).generated_token_ids;
        };
        if (on == nullptr) {
            infernix::Engine engine(std::move(options));
            return start(engine);
        }
        infernix::Engine engine(std::move(options), *on);
        return start(engine);
    };
    const fs::path forms[] = {copy, copy / "adapter_model.safetensors"};
    for (const fs::path& form : forms) {
        fs::remove_all(copy); // each form starts from the adapter as it came
        fs::copy(adapter, copy, fs::copy_options::recursive);
        const std::string name = form == copy ? "folder" : "weights-file";
        infernix::EngineOptions options = base_options(artifact);
        options.lora_path               = form;
        bool reused                     = false;
        const Tokens first              = greedy(options, &host, &reused);
        const Tokens again = greedy(options, &host, &reused);
        check(reused && again == first, "an unchanged " + name + " adapter restarts on the kept model");
        const std::string unrelated = (copy / "notes.txt").string();
        { std::ofstream(unrelated) << "unrelated"; }
        (void)greedy(options, &host, &reused);
        check(reused, "a file beside the " + name + " adapter's own leaves the kept model in use");
        fs::remove(unrelated);
        // Four times: a rank-1 adapter at twice its alpha can leave 24 greedy tokens as they are.
        scale_lora_alpha(copy / "adapter_config.json", 4.0);
        const Tokens edited = greedy(options, &host, &reused);
        check(!reused, "a changed lora_alpha (" + name + " form) does not take the kept model");
        host.release(); // the host keeps the edited start's model: a fresh Engine beside it would not fit
        const Tokens fresh = greedy(options, nullptr, nullptr);
        check(edited == fresh, "the " + name + " form's tokens after the alpha edit equal a fresh Engine's (" +
                                   first_difference(edited, fresh) + ")");
        check(edited != first, "four times lora_alpha changes the adapted tokens (the case discriminates)");
    }
    fs::remove_all(copy);
}

} // namespace

INFERNIX_REAL_TEST(engine_host) {
    const char* artifact = ::infernix::test::test_env("INFERNIX_QWEN4_ARTIFACT");
    if (artifact == nullptr || *artifact == '\0') {
        std::printf("SKIP: INFERNIX_QWEN4_ARTIFACT is not set\n");
        return 77;
    }
    try {
        // Resident experts (Qwen4-35B-A3B) have no RAM expert tier: no records to read or keep, so only the tokens and the
        // host's release are checked.
        const bool offloaded = !infernix::test::resident_experts(base_options(artifact));
        const Tokens prompt = synthetic_tokens(1500, 21);
        Outputs reference;
        Start fresh;
        {
            infernix::Engine engine(base_options(artifact));
            fresh     = report("A (no host)", engine);
            reference = run(engine, prompt);
        }
        infernix::EngineHost host;
        Start b;
        {
            infernix::Engine engine(base_options(artifact), host);
            b = report("B (new host)", engine);
            check(host.kept_bytes() == 0, "the host keeps nothing while its Engine runs");
            const Outputs got = run(engine, prompt);
            check(got.greedy == reference.greedy, "B's greedy tokens equal A's (" + first_difference(got.greedy, reference.greedy) + ")");
            check(got.sampled == reference.sampled,
                  "B's sampled tokens equal A's (" + first_difference(got.sampled, reference.sampled) + ")");
            (void)engine.generate(engine.prepare_tokens(synthetic_tokens(4000, 22)), request(0.0F, 0, 8));
        }
        if (offloaded) { check(b.read > 0 && b.kept == 0, "B on a new host reads every record"); }
        check(!b.reused, "B on a new host loads its weights");
        // Without a host the start's own pool (HostExpertTier::fill_pool) reads most records while their slots are
        // page-locked, and the tier keeps them: A reads as many records in its start as B does.
        const std::uint64_t a_total = fresh.read + fresh.kept;
        check(!offloaded || (fresh.kept > 0 && 100 * a_total >= 99 * b.read && 100 * a_total <= 101 * b.read),
              "A keeps the records its own pool read (" + std::to_string(fresh.kept) + " kept, " +
                  std::to_string(fresh.read) + " read, against B's " + std::to_string(b.read) + ")");
        check(!offloaded || host.kept_bytes() > 0, "the host keeps B's slots");
        {
            infernix::EngineOptions options        = base_options(artifact);
            options.max_concurrency                = 2;
            options.speculative.backend            = infernix::SpeculativeBackend::Mtp;
            options.speculative.draft_tokens       = 3;
            infernix::Engine engine(std::move(options), host);
            const Start c = report("C (two lanes, MTP)", engine);
            check(!c.reused, "C (other load options: MTP) loads its weights");
            check(!offloaded || 2 * c.kept > b.read, "C keeps most of B's records (" + std::to_string(c.kept) + " of " + std::to_string(b.read) + ")");
            const Tokens out = engine.generate(engine.prepare_tokens(prompt), request(0.0F, 0, 16)).generated_token_ids;
            check(out.size() == 16, "C serves a request");
        }
        Start d;
        {
            infernix::Engine engine(base_options(artifact), host);
            d = report("D (A's options)", engine);
            check(!d.reused, "D (after C's weights) loads its weights");
            check(!offloaded || (2 * d.kept > b.read && d.read < d.kept),
                  "D keeps most records and reads fewer (" + std::to_string(d.kept) + " kept, " + std::to_string(d.read) + " read)");
            const Outputs got = run(engine, prompt);
            check(got.greedy == reference.greedy, "D's greedy tokens equal A's (" + first_difference(got.greedy, reference.greedy) + ")");
            check(got.sampled == reference.sampled,
                  "D's sampled tokens equal A's (" + first_difference(got.sampled, reference.sampled) + ")");
        }
        check(!offloaded || host.kept_bytes() > 0, "the host keeps D's slots");
        {
            infernix::Engine engine(base_options(artifact), host);
            const Start e = report("E (D's options again)", engine);
            check(e.reused, "E takes the model D left on the host");
            // The start plans with the kept model's memory counted as free, so its RAM tier and expert cache are a
            // fresh start's (D's): the same records, and the frames within the drift of two fresh starts of the same
            // options (B and D) and 4 frames (about 10 MiB on Dense8) of the device's free memory between starts.
            const auto apart          = [](std::uint32_t a, std::uint32_t b) { return a > b ? a - b : b - a; };
            const std::uint32_t fresh = apart(b.frames, d.frames);
            check(!offloaded || d.frames != 0, "D sized an expert cache (" + std::to_string(d.frames) + " frames)");
            check(apart(e.frames, d.frames) <= fresh + 4,
                  "E's expert cache has D's frames (" + std::to_string(e.frames) + " against " + std::to_string(d.frames) +
                      "; B " + std::to_string(b.frames) + ")");
            check(e.read + e.kept == d.read + d.kept, "E's RAM tier holds D's records (" +
                                                          std::to_string(e.read + e.kept) + " against " +
                                                          std::to_string(d.read + d.kept) + ")");
            const Outputs got = run(engine, prompt);
            check(got.greedy == reference.greedy, "E's greedy tokens equal A's (" + first_difference(got.greedy, reference.greedy) + ")");
            check(got.sampled == reference.sampled,
                  "E's sampled tokens equal A's (" + first_difference(got.sampled, reference.sampled) + ")");
        }
        if (const char* adapter = ::infernix::test::test_env("INFERNIX_QWEN4_LORA"); adapter != nullptr && *adapter != '\0') {
            lora_alpha_case(artifact, host, prompt, adapter);
        } else {
            std::printf("SKIP: set INFERNIX_QWEN4_LORA for the LoRA alpha case\n");
        }
        host.release();
        check(host.kept_bytes() == 0, "release() frees them");
    } catch (const std::exception& error) {
        std::printf("FAIL: %s\n", error.what());
        return 1;
    }
    std::printf(failures == 0 ? "engine host checks passed\n" : "%d engine host check(s) failed\n", failures);
    return failures == 0 ? 0 : 1;
}
