#pragma once

// What the Engine conformance suite (test_conformance_real.cpp) needs to know of a model family: its artifact, how it
// starts, and which scenarios do not apply to it, each with its reason. A new family adds a record here and nothing
// else; a scenario it cannot pass is a defect or a stated absence, never a scenario left out.

#include "infernix/engine.h"
#include "memory_exhausted_recovery.h"
#include "models/engine_host.h"
#include "models/qwen4/dflash2_drafter.h"
#include "real_test_env.h"

#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace infernix::test::conformance {

using Tokens = std::vector<TokenId>;

struct Absence {
    std::string_view scenario;
    std::string_view reason;
};

// What a family adds to a penalised lane's token counts from the host, as runtime::testing::penalty_counted reports it.
enum class HostCounts : std::uint8_t {
    Unreported, // its Program does not report them: its own penalty tests cover the rule
    Rebuilds,   // drafted rounds and resumes only: the sampler counts a plain round's token on the device
    EveryDraw,  // each committed token but a request's last
};

struct FamilyRecord {
    std::string_view name;
    const char* artifact_variable;
    const char* ngram_variable = nullptr; // an n-gram volume the artifact needs beside it
    std::optional<KvCacheStorage> kv;     // empty: the family's default on the reproducible route
    // Publishes blocks of a request's output on the reproducible route too, so a decode failure has some to withdraw.
    bool free_resume = false;
    // A prompt publishes at its end, so what a neighbour with the same beginning published hangs below no entry of a failed
    // request and its withdrawal leaves it. Elsewhere it may go with the failed request's (hybrid-prefix-cache-spec §7.8).
    bool neighbour_kept = false;
    bool pause_is_fast_path = false; // the reproducible route holds a request's whole extent unless FastPath::Preemption runs
    bool always_reasons = false; // the model has no turn without reasoning: a test asks for its least
    // A token has the same bits in a prompt and in a reply, so the cache keeps replies on the reproducible route too.
    bool replies_exact = false;
    HostCounts host_counts = HostCounts::Unreported;
    bool cancel_aborts     = false; // Program::abort issues device work when a decoding request is cancelled: a fault there must fire
    memory_exhausted::Coverage memory_coverage = {}; // what the memory scenario's sweep must reach
    std::span<const Absence> absent            = {};
    std::span<const Absence> absent_offloaded  = {}; // on an artifact whose routed experts are offloaded, as well
    const char* vision_variable = nullptr; // names an artifact with the vision component; nullptr: the family takes no images
    bool penalties_plain = false; // a request with a presence or frequency penalty decodes without drafts
    // The drafter of the scenarios that draft. With draft_tokens_auto the count is the calibrated one, at most draft_tokens
    // where that is not 0.
    SpeculativeBackend drafter = SpeculativeBackend::None;
    std::uint32_t draft_tokens = 0;
    bool draft_tokens_auto     = false;
    // Names a companion DFlash2 drafter ("bundled": the artifact's own); unset, the settings above run.
    const char* drafter_variable = nullptr;
};

inline constexpr Absence kQwen35Absent[] = {{"memory", "infernix_qwen3_5_memory_exhausted_real_test runs its steps"},
                                            {"branch", "it plans no snapshot where a prompt leaves the cached blocks (hybrid-prefix-cache-spec §16.8)"}};
inline constexpr Absence kQwen4Absent[]  = {{"memory", "infernix_qwen4_memory_exhausted_real_test runs its steps"}};
inline constexpr Absence kQwen4OffloadedAbsent[] = {
    {"paused_prompt", "a long prompt runs as one walk of the layers, inside which no request is paused"},
    {"packed_rows", "the seam for a planted row is in a prompt call of its own, and a long prompt runs as one walk of the layers"},
    {"side_by_side", "a second prompt waits while the first walks the layers, so nothing is computed twice"}};

inline constexpr Absence kInklingAbsent[] = {{"waiting", "its Program does not load a waiting request's blocks ahead of its lane"},
                                             {"branch", "it plans no snapshot where a prompt leaves the cached blocks"},
                                             {"packed_rows", "it reads the lanes' flags before every publication, with no seam for a planted one"}};
inline constexpr Absence kNanoAbsent[]    = {{"packed_rows", "it reads the lane's flag at every release, with no seam for a planted one"},
                                             {"side_by_side", "the first prompt is done before the second has waited for its snapshot, so nothing is computed twice"}};
inline constexpr Absence kMuseAbsent[]    = {{"packed_rows", "it reads the lane's flag at every release, with no seam for a planted one"}};

inline constexpr FamilyRecord kFamilies[] = {
    {.name               = "qwen3_5",
     .artifact_variable  = "INFERNIX_TEST_ARTIFACT",
     .pause_is_fast_path = true,
     .absent             = kQwen35Absent,
     .vision_variable    = "INFERNIX_TEST_ARTIFACT",
     .drafter            = SpeculativeBackend::DFlash2,
     .draft_tokens       = 7},
    {.name              = "qwen4",
     .artifact_variable = "INFERNIX_QWEN4_ARTIFACT",
     .ngram_variable    = "INFERNIX_QWEN4_NGRAM",
     .kv                = KvCacheStorage::Int8Group64,
     .free_resume       = true,
     .pause_is_fast_path = true,
     .absent            = kQwen4Absent,
     .absent_offloaded  = kQwen4OffloadedAbsent,
     .vision_variable   = "INFERNIX_QWEN4_ARTIFACT",
     .drafter           = SpeculativeBackend::Mtp,
     .draft_tokens      = 4,
     .drafter_variable  = "INFERNIX_QWEN4_DFLASH2"},
    {.name              = "inkling2",
     .artifact_variable = "INFERNIX_INKLING2_ARTIFACT",
     .kv                = KvCacheStorage::BFloat16,
     .neighbour_kept    = true,
     .cancel_aborts     = true,
     .absent            = kInklingAbsent,
     .vision_variable   = "INFERNIX_INKLING2_VISION_ARTIFACT",
     .penalties_plain   = true,
     .drafter           = SpeculativeBackend::DSpark,
     .draft_tokens      = 7,
     .draft_tokens_auto = true},
    {.name              = "mistral5",
     .artifact_variable = "INFERNIX_TEST_MISTRAL5_FULL",
     .kv                = KvCacheStorage::BFloat16,
     .always_reasons    = true,
     .host_counts       = HostCounts::Rebuilds,
     .absent            = kNanoAbsent,
     .vision_variable   = "INFERNIX_TEST_MISTRAL5_FULL",
     .drafter           = SpeculativeBackend::Mtp,
     .draft_tokens      = 3},
    {.name              = "muse_glimmer",
     .artifact_variable = "INFERNIX_TEST_MUSE_TARGET_ARTIFACT",
     .replies_exact     = true,
     .host_counts       = HostCounts::EveryDraw,
     .absent            = kMuseAbsent,
     .vision_variable   = "INFERNIX_TEST_MUSE_TARGET_ARTIFACT",
     .drafter           = SpeculativeBackend::DFlash2,
     .draft_tokens_auto = true,
     .drafter_variable  = "INFERNIX_TEST_MUSE_DFLASH2_ARTIFACT"},
};

inline constexpr std::uint32_t kContext = 8192;

// The start every scenario begins from: the reproducible route without a drafter, so a request's tokens may depend on
// nothing but the request.
inline EngineOptions start_options(const FamilyRecord& family, const char* artifact, std::uint32_t lanes) {
    EngineOptions options;
    options.artifact_path = artifact;
    if (family.ngram_variable != nullptr) {
        if (const char* volume = test_env(family.ngram_variable)) { options.ngram_volume_path = volume; }
    }
    if (family.kv) { options.kv_cache = *family.kv; }
    options.max_context                       = kContext;
    options.kv_capacity                       = KvCapacityPolicy::explicit_capacity(lanes * kContext);
    options.max_concurrency                   = lanes;
    options.max_pending_requests              = 4;
    options.prefill_chunk                     = 512;
    options.fast_paths                        = false;
    if (family.free_resume) { options.fast_path_candidates = {FastPath::FreeCacheResume}; }
    options.context_cache.enabled             = true;
    options.context_cache.host_capacity_bytes = std::size_t{4} << 30U;
    options.speculative.backend               = SpeculativeBackend::None;
    options.diagnostic_observer.callback      = [](const Diagnostic& d) {
        if (d.level >= DiagnosticLevel::Warning) { std::printf("        [engine] %s\n", d.message.c_str()); }
    };
    return options;
}

// The same with the family's drafter.
inline EngineOptions drafted_options(const FamilyRecord& family, const char* artifact, std::uint32_t lanes) {
    EngineOptions options                 = start_options(family, artifact, lanes);
    options.speculative.backend           = family.drafter;
    options.speculative.draft_tokens      = family.draft_tokens;
    options.speculative.draft_tokens_auto = family.draft_tokens_auto;
    if (family.drafter_variable != nullptr) {
        // Muse's variable may name the target itself, whose own drafter an empty draft model selects.
        if (const char* named = test_env(family.drafter_variable); named != nullptr && std::string_view(named) != artifact) {
            options.speculative.draft_model = dflash2_draft_model(named);
            if (family.drafter != SpeculativeBackend::DFlash2) {
                options.speculative.backend      = SpeculativeBackend::DFlash2;
                options.speculative.draft_tokens = 7;
            }
        }
    }
    return options;
}

// A scenario's result where its artifact is not named: reported as skipped, not passed.
inline constexpr int kSkipped = -1;

inline int check(bool ok, const std::string& what) {
    std::printf("%s %s\n", ok ? "  ok  " : "  FAIL", what.c_str());
    return ok ? 0 : 1;
}

// Numbered sentences' ids, the first `count`: text every tokenizer encodes. `salt` makes another prompt from its first
// block on.
inline Tokens prompt(const Engine& engine, std::size_t count, int salt) {
    std::string text;
    for (int i = 0; text.size() < count * 12; ++i) {
        text += "Entry " + std::to_string(i + salt) + " records the " + std::to_string(i * 37 % 101) + "th reading of gauge " +
                std::to_string((i + salt) % 17) + " at " + std::to_string(i % 24) + ":00.\n";
    }
    Tokens ids = engine.tokenize_text(text);
    if (ids.size() < count) { throw std::runtime_error("the prompt's text encodes to too few ids"); }
    ids.resize(count);
    return ids;
}

inline RequestOptions greedy(std::uint32_t outputs, bool reuse) {
    RequestOptions options;
    options.execution.requested_output_tokens = outputs;
    options.execution.sampling.temperature    = 0.0F;
    options.execution.allow_prefix_reuse      = reuse;
    options.stop.include_model_defaults       = false;
    return options;
}

struct Run {
    Tokens tokens;
    std::uint32_t reused = 0;
    std::uint32_t blocks = 0; // the prompt's tokens in cached blocks at its admission, resumed from or not
    std::optional<std::uint32_t> created; // cache_created_prompt_tokens: those past its reuse that it made reusable
};

inline Run generate(Engine& engine, const Tokens& ids, std::uint32_t outputs, bool reuse) {
    const GenerationResult result = engine.generate(engine.prepare_tokens(ids), greedy(outputs, reuse));
    return {result.generated_token_ids, result.reused_prompt_tokens, result.cached_block_tokens, result.cache_created_prompt_tokens};
}

// The same of a conversation, with its prompt's length.
struct ChatRun {
    Run run;
    std::uint32_t prompt = 0;
};
inline ChatRun generate_chat(Engine& engine, PromptInput input, std::uint32_t outputs, bool reuse = true) {
    PreparedPrompt prepared        = engine.prepare(std::move(input));
    const std::uint32_t tokens     = prepared.summary().prompt_tokens;
    RequestOptions options         = greedy(outputs, reuse);
    options.stop.include_model_defaults = true; // declared tools need them
    const GenerationResult result = engine.generate(std::move(prepared), options);
    return {{result.generated_token_ids, result.reused_prompt_tokens, result.cached_block_tokens, result.cache_created_prompt_tokens}, tokens};
}

} // namespace infernix::test::conformance
