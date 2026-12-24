// Qwen4 with a prefill chunk of 128 tokens, the least there is: calls wider than the chunk must have room, or be cut.
//
//   pair      offloaded experts, no drafter: a prompt's last two calls, a whole chunk and a tail of 2 to 8 tokens, run as one
//             (ProgramImpl::pair_ready), whose routes the expert cache logs. The request completes, and so does the next one.
//   message   a --thinking-budget-message of more tokens than the chunk is forced into the reply, in calls of at most a chunk. On
//             the lossless route no width changes a bit, so the reply equals the one of a start whose chunk holds the message.
//   grid      on the reproducible route a prompt leaves in the cache the blocks its whole calls computed, and not those of its
//             shorter last call, whose bits another request with a longer prompt would not compute.
//
// Skips (77) unless INFERNIX_QWEN4_ARTIFACT names a Qwen4 artifact (INFERNIX_QWEN4_NGRAM: its n-gram volume).
// INFERNIX_EXPERT_RAM_MIB: the experts' RAM of the first case (default 18,600, every expert of a Qwen4-35B-A3B NVFP4 artifact).

#include "real_test_env.h"
#include "real_family.h"
#include "models/engine_host.h"
#include "infernix/engine.h"

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cstdio>
#include <exception>
#include <string>
#include <utility>
#include <vector>

namespace {

using Tokens = std::vector<infernix::TokenId>;

int check(bool ok, const std::string& what) {
    std::printf("%s %s\n", ok ? "  ok  " : "  FAIL", what.c_str());
    return ok ? 0 : 1;
}

infernix::EngineOptions start_options(const char* artifact, std::uint32_t chunk) {
    infernix::EngineOptions options;
    options.artifact_path = artifact;
    if (const char* volume = ::infernix::test::test_env("INFERNIX_QWEN4_NGRAM"); volume != nullptr) { options.ngram_volume_path = volume; }
    options.max_context         = 4096;
    options.max_concurrency     = 1;
    options.kv_capacity         = infernix::KvCapacityPolicy::explicit_capacity(4096);
    options.prefill_chunk       = chunk;
    options.speculative.backend = infernix::SpeculativeBackend::None;
    return options;
}

int run_pair(const char* artifact) {
    std::printf("== pair\n");
    infernix::EngineOptions options = start_options(artifact, 128);
    options.kv_cache                = infernix::KvCacheStorage::Int8Group64;
    const char* mib                 = ::infernix::test::test_env("INFERNIX_EXPERT_RAM_MIB");
    options.expert_ram_bytes        = std::stoull(mib != nullptr ? mib : "18600") << 20;
    std::atomic<int> pairs{0};
    options.diagnostic_observer.callback = [&](const infernix::Diagnostic& d) {
        if (d.message.find("prefill pair call: 128 + ") != std::string::npos) { ++pairs; }
    };
    infernix::Engine engine(options, infernix::test::engine_host());
    int failures = 0;
    for (const std::size_t tail : {5U, 8U}) {
        Tokens prompt = engine.tokenize_text("The keeper wrote every night of the fog, the ships and the lamp that burned above the cliff. "
                                             "She counted the days until spring, and the boats that came home before the ice. ");
        while (prompt.size() < 128 + tail) { prompt.insert(prompt.end(), prompt.begin(), prompt.begin() + static_cast<std::ptrdiff_t>(std::min<std::size_t>(prompt.size(), 32))); }
        prompt.resize(128 + tail);
        infernix::RequestOptions request;
        request.execution.requested_output_tokens = 8;
        request.execution.sampling.temperature    = 0.0F;
        request.execution.allow_prefix_reuse      = false;
        std::string error;
        std::size_t written = 0;
        try {
            written = engine.generate(engine.prepare_tokens(prompt), request).generated_token_ids.size();
        } catch (const std::exception& failure) { error = failure.what(); }
        failures += check(written == 8, "a prompt of 128 and " + std::to_string(tail) + " tokens completes" + (error.empty() ? "" : " (" + error + ")"));
        if (failures != 0) { return failures; }
    }
    return failures + check(pairs == 2, "both ran their last two calls as one (" + std::to_string(pairs) + ")");
}

int run_message(const char* artifact) {
    std::printf("== message\n");
    std::string message = " Time is up.";
    for (int i = 0; i < 24; ++i) { message += " Point " + std::to_string(i + 1) + " of the plan stays as it was agreed."; }
    message += " So I will answer now.";
    std::vector<Tokens> replies;
    int failures = 0;
    for (const std::uint32_t chunk : {1024U, 128U}) {
        infernix::EngineOptions options = start_options(artifact, chunk);
        options.lossless                = true;
        options.fast_paths              = false;
        options.kv_cache                = infernix::KvCacheStorage::BFloat16;
        options.thinking_budget_message = message;
        infernix::Engine engine(options, infernix::test::engine_host());
        const std::size_t forced = engine.tokenize_text(message).size();
        infernix::PromptInput input;
        input.options.enable_thinking = true;
        input.messages.push_back({.role = infernix::ChatRole::User, .parts = {{.text = "Which weighs more, a kilogram of iron or a kilogram of feathers?"}}});
        infernix::RequestOptions request;
        request.execution.requested_output_tokens = static_cast<std::uint32_t>(forced) + 64;
        request.execution.sampling.temperature    = 0.0F;
        request.execution.allow_prefix_reuse      = false;
        request.execution.thinking.budget         = 8;
        const infernix::GenerationResult result = engine.generate(engine.prepare(std::move(input)), request);
        failures += check(result.thinking.applied && result.thinking.injected_tokens > 128, "a message of " + std::to_string(result.thinking.injected_tokens) +
                                                                                                " tokens is forced at chunk " + std::to_string(chunk));
        replies.push_back(result.generated_token_ids);
    }
    const auto differ = std::mismatch(replies[0].begin(), replies[0].end(), replies[1].begin(), replies[1].end()).first - replies[0].begin();
    return failures + check(replies[0] == replies[1], "the reply does not depend on the chunk (first difference at " + std::to_string(differ) + " of " +
                                                          std::to_string(replies[0].size()) + ")");
}

int run_grid(const char* artifact) {
    std::printf("== grid\n");
    infernix::EngineOptions options = start_options(artifact, 1024);
    options.fast_paths              = false;
    // Nor does it copy more than seven tokens a round: a longer round's bits would depend on its length, which is timed.
    options.speculative.ngram_draft_tokens     = 15;
    options.speculative.ngram_draft_tokens_set = true;
    infernix::Engine engine(options, infernix::test::engine_host());
    const std::uint32_t copies = engine.options().speculative.ngram_draft_tokens;
    int failures               = check(copies == 7, "copies of at most seven tokens (" + std::to_string(copies) + ")");
    Tokens prompt;
    for (std::uint32_t i = 0; i < 1024 + 200; ++i) { prompt.push_back(static_cast<infernix::TokenId>(1000U + (i * 7919U) % 30011U)); }
    infernix::RequestOptions request;
    request.execution.requested_output_tokens = 2;
    request.execution.sampling.temperature    = 0.0F;
    (void)engine.generate(engine.prepare_tokens(prompt), request);
    const std::uint64_t blocks = engine.runtime_stats().hybrid_blocks_inserted;
    return failures + check(blocks == 1024 / 64, "a prompt of 1,024 and 200 tokens leaves the 16 blocks of its first call (" + std::to_string(blocks) + ")");
}

} // namespace

INFERNIX_REAL_TEST(small_chunks) {
    const char* artifact = ::infernix::test::test_env("INFERNIX_QWEN4_ARTIFACT");
    if (artifact == nullptr || *artifact == '\0') {
        std::printf("SKIP: INFERNIX_QWEN4_ARTIFACT is not set\n");
        return 77;
    }
    std::string only;
    for (int i = 1; i < argc; ++i) { only = argv[i]; }
    try {
        int failures = 0;
        if (only.empty() || only == "pair") { failures += run_pair(artifact); }
        if (only.empty() || only == "message") { failures += run_message(artifact); }
        if (only.empty() || only == "grid") { failures += run_grid(artifact); }
        std::printf("%s: %d failure(s)\n", failures == 0 ? "PASS" : "FAIL", failures);
        return failures == 0 ? 0 : 1;
    } catch (const std::exception& error) {
        std::printf("FAIL: %s\n", error.what());
        return 1;
    }
}
