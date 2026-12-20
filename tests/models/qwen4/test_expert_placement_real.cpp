// Qwen4-35B-A3B's reproducible route with its routed experts resident in VRAM against offloaded to RAM. A start whose
// experts fit the card by size but not beside what other programs hold falls back to RAM, so on --reproducible the
// placement must not change a request's output (until 2026-12-20 resident experts ran prompts on BF16 tensor cores and
// offloaded ones on the exact integer sums: other tokens from the 27th).
//
// Two Engines, the second with an explicit expert RAM share, which keeps the experts off the card; each on its own
// default prefill chunk (4,096 tokens resident, 16,384 offloaded, or what the expert cache lends):
// - prompts of 40 to 9,000 tokens, below and past the resident chunk: the log-probabilities of 256 next tokens and the
//   top token must be equal bit for bit;
// - two chat prompts, alone and then together, 160 greedy tokens each: equal ids. DFlash2 drafts them when
//   INFERNIX_QWEN4_DFLASH2 is set (bundled, or a companion's file), otherwise plain decoding.
// Skips (77) without INFERNIX_QWEN4_ARTIFACT and where the first Engine does not keep every routed expert resident
// (Flash-Next, the FP8 artifacts, or a card other programs fill). INFERNIX_QWEN4_KV selects the KV format (default
// int8), INFERNIX_EXPERT_RAM_MIB the second Engine's expert RAM (default 18,600, every expert of an NVFP4 artifact).
//
//   INFERNIX_QWEN4_ARTIFACT=qwen4-35b-nvfp4.infernix [INFERNIX_QWEN4_NGRAM=out.ngram] [INFERNIX_QWEN4_DFLASH2=bundled]
//   infernix_qwen4_expert_placement_real_test

#include "real_test_env.h"
#include "real_family.h"
#include "kv_cache_storage.h"
#include "dflash2_drafter.h"
#include "models/resume_cold_probe.h"
#include "models/engine_host.h"
#include "infernix/engine.h"

#include <algorithm>
#include <atomic>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <exception>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace {

constexpr std::uint32_t kMaxContext = 12288;
constexpr std::uint32_t kReadouts   = infernix::kMaximumReadoutTokens;
constexpr std::uint32_t kMaxTokens  = 160;
const std::size_t kLengths[]        = {40, 700, 4096, 4396, 9000};
const char* const kPrompts[]        = {
    "Write a C++ function `int classify(int code)` that returns 1 for each of the codes 100, 101, 102, 103, 104, 105, "
    "106, 107, 108 and 109 and 0 otherwise, as a switch statement with one case line per code. Then write the same "
    "function again for the codes 200 to 209.",
    "In two short paragraphs, explain why lighthouses were built on headlands and how their lights were kept burning "
    "before electricity.",
};

struct Readout {
    std::vector<float> logprobs;
    infernix::TokenId top = 0;
    float top_logprob     = 0.0F;
};

struct Arm {
    bool resident = false;
    std::vector<Readout> readouts;                          // [length]
    std::vector<std::vector<infernix::TokenId>> alone, together; // [prompt]
};

infernix::EngineOptions engine_options(const char* artifact, bool offload, std::atomic<bool>& resident) {
    infernix::EngineOptions options;
    options.artifact_path = artifact;
    if (const char* ngram = ::infernix::test::test_env("INFERNIX_QWEN4_NGRAM"); ngram != nullptr && *ngram != '\0') {
        options.ngram_volume_path = ngram;
    }
    options.max_context          = kMaxContext;
    options.kv_capacity          = infernix::KvCapacityPolicy::explicit_capacity(2 * kMaxContext);
    const char* kv               = ::infernix::test::test_env("INFERNIX_QWEN4_KV");
    options.kv_cache             = kv != nullptr ? infernix::test::parse_kv_cache_storage(kv) : infernix::KvCacheStorage::Int8Group64;
    options.max_concurrency      = 2;
    options.max_pending_requests = 2;
    options.context_cache.enabled = false;
    options.fast_paths            = false; // the reproducible route
    if (const char* drafter = ::infernix::test::test_env("INFERNIX_QWEN4_DFLASH2"); drafter != nullptr && *drafter != '\0') {
        options.speculative.backend      = infernix::SpeculativeBackend::DFlash2;
        options.speculative.draft_tokens = 7;
        options.speculative.draft_model  = infernix::test::dflash2_draft_model(drafter);
    }
    if (offload) {
        const char* mib          = ::infernix::test::test_env("INFERNIX_EXPERT_RAM_MIB");
        options.expert_ram_bytes = (mib != nullptr ? std::stoull(mib) : 18600ULL) << 20;
    }
    options.diagnostic_observer.callback = [&resident](const infernix::Diagnostic& d) {
        if (d.message.find("every routed expert resident") != std::string::npos) { resident = true; }
    };
    return options;
}

// The readout tokens of a prompt of `length` tokens: its next token, then ids counting up.
std::vector<infernix::TokenId> readout_tokens(const std::vector<infernix::TokenId>& tokens, std::size_t length) {
    std::vector<infernix::TokenId> out{tokens[length]};
    for (infernix::TokenId id = 0; out.size() < kReadouts; ++id) {
        if (id != tokens[length]) { out.push_back(id); }
    }
    return out;
}

Readout read(infernix::Engine& engine, const std::vector<infernix::TokenId>& tokens, std::size_t length) {
    const std::vector<infernix::TokenId> prompt(tokens.begin(), tokens.begin() + static_cast<std::ptrdiff_t>(length));
    infernix::RequestOptions options        = infernix::test::resume_probe_request(1, false);
    options.execution.readout_tokens        = readout_tokens(tokens, length);
    const infernix::GenerationResult result = engine.generate(engine.prepare_tokens(prompt), options);
    if (!result.readout.has_value() || result.readout->logprobs.size() != kReadouts) {
        throw std::runtime_error("a readout returned no log-probabilities");
    }
    return {result.readout->logprobs, result.readout->top_token, result.readout->top_logprob};
}

infernix::PromptInput chat(const char* text) {
    infernix::PromptInput input;
    infernix::ChatMessage message;
    message.role = infernix::ChatRole::User;
    message.parts.push_back({.kind = infernix::MessagePartKind::Text, .text = text});
    input.messages.push_back(std::move(message));
    input.options.enable_thinking = false;
    return input;
}

Arm run(const char* artifact, bool offload, std::vector<infernix::TokenId>& tokens) {
    std::atomic<bool> resident{false};
    Arm arm;
    infernix::Engine engine(engine_options(artifact, offload, resident), infernix::test::engine_host());
    arm.resident = resident;
    if (arm.resident == offload) { return arm; } // not the placement asked for: the caller skips or fails
    if (tokens.empty()) {
        tokens = engine.tokenize_text(infernix::test::resume_probe_text("lighthouses and the people who kept them", 800));
        if (tokens.size() <= *std::max_element(std::begin(kLengths), std::end(kLengths))) {
            throw std::runtime_error("the prompt text is too short");
        }
    }
    for (const std::size_t length : kLengths) { arm.readouts.push_back(read(engine, tokens, length)); }
    infernix::RequestOptions request;
    request.execution.requested_output_tokens = kMaxTokens;
    request.execution.sampling.temperature    = 0.0F;
    request.execution.allow_prefix_reuse      = false;
    for (const char* text : kPrompts) {
        arm.alone.push_back(engine.generate(engine.prepare(chat(text)), request).generated_token_ids);
    }
    std::vector<infernix::GenerationHandle> handles;
    for (const char* text : kPrompts) { handles.push_back(engine.submit(engine.prepare(chat(text)), request)); }
    for (auto& handle : handles) { arm.together.push_back(handle.wait().generated_token_ids); }
    return arm;
}

bool same_ids(const char* what, std::size_t prompt, const std::vector<infernix::TokenId>& a,
              const std::vector<infernix::TokenId>& b) {
    const auto at = std::mismatch(a.begin(), a.end(), b.begin(), b.end()).first - a.begin();
    const bool equal = a == b && !a.empty();
    std::printf("prompt %zu, %s: %s", prompt, what, equal ? "equal ids\n" : "DIFFERS");
    if (!equal) { std::printf(" from token %lld (%zu / %zu tokens)\n", static_cast<long long>(at), a.size(), b.size()); }
    return equal;
}

} // namespace

INFERNIX_REAL_TEST(expert_placement) {
    (void)argc;
    (void)argv;
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    const char* artifact = ::infernix::test::test_env("INFERNIX_QWEN4_ARTIFACT");
    if (artifact == nullptr || *artifact == '\0') {
        std::printf("SKIP: set INFERNIX_QWEN4_ARTIFACT\n");
        return 77;
    }
    try {
        std::vector<infernix::TokenId> tokens;
        const Arm vram = run(artifact, false, tokens);
        if (!vram.resident) {
            std::printf("SKIP: the artifact's routed experts are not all resident in VRAM on this card now\n");
            return 77;
        }
        const Arm ram = run(artifact, true, tokens);
        if (ram.resident) {
            std::fprintf(stderr, "FAIL: an explicit expert RAM share left the experts resident\n");
            return 1;
        }
        int failures = 0;
        for (std::size_t l = 0; l < std::size(kLengths); ++l) {
            const Readout& a   = vram.readouts[l];
            const Readout& b   = ram.readouts[l];
            std::size_t differ = 0;
            double worst       = 0.0;
            for (std::size_t i = 0; i < kReadouts; ++i) {
                if (std::bit_cast<std::uint32_t>(a.logprobs[i]) != std::bit_cast<std::uint32_t>(b.logprobs[i])) {
                    ++differ;
                    worst = std::max(worst, std::fabs(static_cast<double>(a.logprobs[i]) - static_cast<double>(b.logprobs[i])));
                }
            }
            const bool top = a.top == b.top && std::bit_cast<std::uint32_t>(a.top_logprob) == std::bit_cast<std::uint32_t>(b.top_logprob);
            std::printf("%zu prompt tokens: %s", kLengths[l], differ == 0 && top ? "bit-identical\n" : "DIFFERS");
            if (differ != 0 || !top) {
                std::printf(" (%zu of %u log-probabilities, max |d| %.3g; top token %s)\n", differ, kReadouts, worst,
                            top ? "equal" : "differs");
                ++failures;
            }
        }
        for (std::size_t p = 0; p < std::size(kPrompts); ++p) {
            failures += !same_ids("alone, VRAM against RAM", p, vram.alone[p], ram.alone[p]);
            failures += !same_ids("together, VRAM against RAM", p, vram.together[p], ram.together[p]);
            failures += !same_ids("in RAM, alone against together", p, ram.alone[p], ram.together[p]);
        }
        if (failures != 0) {
            std::printf("FAIL: %d comparisons differ\n", failures);
            return 1;
        }
        std::printf("the experts' placement changes no output on the reproducible route\n");
        return 0;
    } catch (const std::exception& error) {
        std::fprintf(stderr, "FAIL: %s\n", error.what());
        return 1;
    }
}
