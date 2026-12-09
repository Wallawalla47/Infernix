// Qwen3.5's prefill groups (engine-architecture "Prefill groups", candidates KJ-02): prompts admitted together prefill
// their passes in one call (TextContext::prefill_group): each lane's mixer on its own columns with its own state, one
// MLP over all of them. The MLP's dense kernels go by the call's width, so the grouped prompts couple: groups form only
// with the prefill-groups fast path, here as a candidate (as --fast-path adds one), on the default route with free
// cache resume and eight Device snapshot slots. Against the same prompts run one at a time on a fresh Engine of the
// same options (raw), or submitted together to one with prefill groups off (chat):
//   raw   four token prompts of 37, 61, 120 and 200 tokens (one pass each), submitted behind a 900-token prompt so they
//         are admitted together: each prompt's readout (the log-probabilities of 256 next tokens and its top token at
//         the prompt's end) and its 12-token greedy reply;
//   chat  three chat prompts with prefix reuse, each with a context paragraph of its own (about 200 tokens: the
//         generation opener's tap lies past the tap planner's separation from position 0, so each prompt's last pass
//         is a pair window, its tap captured in the group's call), then each one's next turn alone, which resumes
//         from the snapshot the first turn left. Its reference is the same submission on an Engine with prefill groups
//         off (run one at a time, the later prompts would resume from the earlier ones' snapshots, a cache state no
//         concurrent run sees): the same readouts, and the same reused prompt tokens.
// Coupled prompts may differ from their alone runs: differences are counted and printed, and a readout more than 1.0
// from its alone run's anywhere (a lane reading another's state or rows) fails. Groups must form with the path; with
// INFERNIX_PREFILL_GROUPS_CANDIDATE=0 (no path) or INFERNIX_PREFILL_GROUPS_OFF=1 (--prefill-groups off) none may, and
// every readout then equals its alone run's bit for bit. Replies are counted, never judged: concurrent requests decode
// in batched rounds, whose default-route kernels go by the batch. Resumed prompt tokens must equal the alone runs', and
// every next turn must resume (free cache resume: the default on the NVFP4 27B). INFERNIX_PREFILL_GROUP_SPEC=dflash2 runs both
// scenarios with the artifact's DFlash2 drafter (each lane's ring takes its columns after the call). Skips (77) without
// INFERNIX_TEST_ARTIFACT.
//
//   INFERNIX_TEST_ARTIFACT=model.infernix [INFERNIX_PREFILL_GROUP_SPEC=dflash2] [INFERNIX_PREFILL_GROUPS_CANDIDATE=0]
//   [INFERNIX_PREFILL_GROUPS_OFF=1] infernix_qwen3_5_prefill_group_real_test

#include "real_family.h"
#include "real_test_artifact.h"
#include "infernix/engine.h"
#include "models/engine_host.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <mutex>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using Tokens = std::vector<infernix::TokenId>;

constexpr std::uint32_t kMaxContext  = 4096;
constexpr std::uint32_t kReplyTokens = 12;
// A coupled readout's widest gap from its alone run (a BF16 MLP's other kernels move a log-probability by hundredths).
constexpr float kCoupledReadoutBound = 1.0F;

const char* env(const char* name) {
    const char* value = std::getenv(name);
    return value != nullptr && *value != '\0' ? value : nullptr;
}
bool groups_off() { return env("INFERNIX_PREFILL_GROUPS_OFF") != nullptr && std::strcmp(env("INFERNIX_PREFILL_GROUPS_OFF"), "1") == 0; }
bool candidate() {
    const char* value = env("INFERNIX_PREFILL_GROUPS_CANDIDATE");
    return value == nullptr || std::strcmp(value, "0") != 0;
}
bool dflash2() {
    const char* value = env("INFERNIX_PREFILL_GROUP_SPEC");
    return value != nullptr && std::strcmp(value, "dflash2") == 0;
}
// Groups form only with the path and the Engine's groups on.
bool expect_groups() { return candidate() && !groups_off(); }

struct Run {
    std::vector<float> logprobs;
    infernix::TokenId top = 0;
    float top_logprob     = 0.0F;
    Tokens reply;
    std::uint32_t reused = 0;
};

infernix::EngineOptions engine_options(const char* artifact, bool reference = false) {
    infernix::EngineOptions options;
    options.artifact_path                     = artifact;
    options.context_cache.host_capacity_bytes = infernix::test::kTestHostTierBytes;
    options.max_context                       = kMaxContext;
    options.kv_capacity                       = infernix::KvCapacityPolicy::explicit_capacity(4 * kMaxContext);
    options.max_concurrency                   = 4;
    options.max_pending_requests              = 8;
    options.context_cache.hybrid.device_snapshot_slots = 8; // room for every concurrent prompt's taps
    if (dflash2()) {
        options.speculative.backend      = infernix::SpeculativeBackend::DFlash2;
        options.speculative.draft_tokens = 3;
    } else {
        options.speculative.backend = infernix::SpeculativeBackend::None;
    }
    options.prefill_groups = !groups_off() && !reference;
    if (candidate()) { options.fast_path_candidates = {infernix::FastPath::PrefillGroups}; }
    options.diagnostic_observer.callback = [](const infernix::Diagnostic& d) {
        if (d.level >= infernix::DiagnosticLevel::Warning) { std::fprintf(stderr, "%s\n", d.message.c_str()); }
    };
    return options;
}

// The readout tokens of a prompt: its distinct tokens, then ids counting up, kMaximumReadoutTokens in all.
Tokens readout_tokens(std::span<const infernix::TokenId> prompt) {
    Tokens out;
    for (const infernix::TokenId t : prompt) {
        if (out.size() >= infernix::kMaximumReadoutTokens / 2) { break; }
        if (std::find(out.begin(), out.end(), t) == out.end()) { out.push_back(t); }
    }
    for (infernix::TokenId id = 0; out.size() < infernix::kMaximumReadoutTokens; ++id) {
        if (std::find(out.begin(), out.end(), id) == out.end()) { out.push_back(id); }
    }
    return out;
}

infernix::RequestOptions request(const Tokens& readout, bool reuse, std::uint32_t outputs = kReplyTokens) {
    infernix::RequestOptions options;
    options.execution.requested_output_tokens = outputs;
    options.execution.sampling.temperature    = 0.0F;
    options.execution.sampling.seed           = 0;
    options.execution.allow_prefix_reuse      = reuse;
    options.execution.readout_tokens          = readout;
    options.stop.include_model_defaults       = false;
    return options;
}

Run collect(const infernix::GenerationResult& result) {
    if (!result.readout.has_value() || result.readout->logprobs.size() != infernix::kMaximumReadoutTokens) {
        throw std::runtime_error("a request returned no readout");
    }
    return {result.readout->logprobs, result.readout->top_token, result.readout->top_logprob, result.generated_token_ids,
            result.reused_prompt_tokens};
}

Tokens synthetic(const infernix::Engine& engine, std::size_t count, int seed) {
    static const char* const words[] = {"quiet", "amber", "harbour", "ledger", "orchard", "signal", "bridge", "lantern",
                                        "archive", "valley", "engine", "garden", "compass", "river", "meadow"};
    std::string text;
    for (int i = 0; text.size() < count * 12; ++i) {
        text += std::string("Note ") + std::to_string(i * 7 + seed) + ": the " + words[(i + seed) % 15] + " near the " +
                words[(i * 3 + seed) % 15] + " was " + std::to_string((i * 13 + seed) % 97) + " steps away.\n";
    }
    Tokens ids = engine.tokenize_text(text);
    if (ids.size() < count) { throw std::runtime_error("a synthetic prompt's text is too short"); }
    ids.resize(count);
    return ids;
}

infernix::PromptInput chat(const std::string& text, const std::string& earlier_reply = {}, const std::string& next = {}) {
    infernix::PromptInput input;
    input.options.enable_thinking = false;
    const auto message = [](infernix::ChatRole role, const std::string& body) {
        infernix::ChatMessage m;
        m.role = role;
        m.parts.push_back(infernix::MessagePart{.kind = infernix::MessagePartKind::Text, .text = body});
        return m;
    };
    input.messages.push_back(message(infernix::ChatRole::User, text));
    if (!next.empty()) {
        input.messages.push_back(message(infernix::ChatRole::Assistant, earlier_reply));
        input.messages.push_back(message(infernix::ChatRole::User, next));
    }
    return input;
}

const char* const kChatQuestions[] = {
    "List three facts about lighthouses, one line each.",
    "Explain in two sentences why bridges have expansion joints, and give one example of a famous bridge.",
    "Write a short haiku about a harbour at dawn, then name the season it suggests and say why in one sentence."};

// Chat prompt i: a context paragraph of its own (about 200 tokens), then its question.
std::string chat_text(std::size_t i) {
    static const char* const places[] = {"Harwick", "Lowmere", "Calder Bay", "Stonebridge", "Elmsford", "Rookhaven"};
    std::string text = "Context notes:\n";
    for (int line = 0; line < 12; ++line) {
        const std::size_t k = i * 31 + static_cast<std::size_t>(line) * 7;
        text += "- In " + std::string(places[k % 6]) + ", record " + std::to_string(k * 13 + 5) + " lists a " +
                std::to_string(k % 9 + 2) + "-storey building beside the old " + places[(k + 3) % 6] +
                " road, built in " + std::to_string(1850 + k % 120) + ".\n";
    }
    return text + "\nQuestion: " + kChatQuestions[i];
}
constexpr std::size_t kChats = std::size(kChatQuestions);

int failures    = 0;
int differences = 0;

int reply_differences = 0;

void differ(const std::string& message) {
    std::printf("%s %s\n", expect_groups() ? "DIFFERS" : "FAIL", message.c_str());
    ++(expect_groups() ? differences : failures);
}

void same(const std::string& what, const Run& alone, const Run& grouped) {
    const bool equal = alone.logprobs.size() == grouped.logprobs.size() && alone.top == grouped.top &&
                       std::memcmp(&alone.top_logprob, &grouped.top_logprob, sizeof(float)) == 0 &&
                       std::memcmp(alone.logprobs.data(), grouped.logprobs.data(), alone.logprobs.size() * sizeof(float)) == 0;
    if (!equal) {
        std::size_t count = 0;
        float worst       = std::abs(alone.top_logprob - grouped.top_logprob);
        for (std::size_t i = 0; i < alone.logprobs.size() && i < grouped.logprobs.size(); ++i) {
            if (std::memcmp(&alone.logprobs[i], &grouped.logprobs[i], sizeof(float)) != 0) {
                ++count;
                worst = std::max(worst, std::abs(alone.logprobs[i] - grouped.logprobs[i]));
            }
        }
        char text[256];
        std::snprintf(text, sizeof text, "%s: readout differs (%zu of %zu log-probabilities, worst %.3g; top %d vs %d)",
                      what.c_str(), count, alone.logprobs.size(), static_cast<double>(worst), alone.top, grouped.top);
        differ(text);
        if (!(worst <= kCoupledReadoutBound)) {
            std::printf("FAIL %s: a readout %.3g from its alone run's (more than coupling's %.1f)\n", what.c_str(),
                        static_cast<double>(worst), static_cast<double>(kCoupledReadoutBound));
            ++failures;
        }
    }
    if (alone.reply != grouped.reply) {
        std::printf("REPLY %s: the greedy reply differs (batched decode)\n", what.c_str());
        ++reply_differences;
    }
    if (alone.reused != grouped.reused) {
        std::printf("FAIL %s: reused prompt tokens %u alone, %u grouped\n", what.c_str(), alone.reused, grouped.reused);
        ++failures;
    }
}

void judge_shared(const std::string& name, std::uint64_t shared) {
    if (expect_groups() && shared == 0) {
        std::printf("FAIL %s: no prompt's pass ran in another lane's call\n", name.c_str());
        ++failures;
    } else if (!expect_groups() && shared != 0) {
        std::printf("FAIL %s: a group formed without the prefill-groups fast path (%llu units)\n", name.c_str(),
                    static_cast<unsigned long long>(shared));
        ++failures;
    }
}

// Submits `prompts` right after a 900-token blocker (whose prefill runs while they queue, so they are admitted
// together), waits for them, and returns their runs and how many prefill passes joined another lane's call.
std::vector<Run> grouped(infernix::Engine& engine, std::vector<infernix::PreparedPrompt> prompts,
                         const std::vector<Tokens>& readouts, bool reuse, std::uint64_t& shared) {
    const std::uint64_t before = engine.runtime_stats().host_work.prefill_shared_units;
    auto blocker = engine.submit(engine.prepare_tokens(synthetic(engine, 900, 99)), request({}, false, 2));
    std::vector<infernix::GenerationHandle> handles;
    for (std::size_t i = 0; i < prompts.size(); ++i) {
        handles.push_back(engine.submit(std::move(prompts[i]), request(readouts[i], reuse)));
    }
    std::vector<Run> out;
    for (auto& handle : handles) { out.push_back(collect(handle.wait())); }
    (void)blocker.wait();
    shared = engine.runtime_stats().host_work.prefill_shared_units - before;
    return out;
}

void raw_scenario(const char* artifact) {
    const std::string name = dflash2() ? "raw-dflash2" : "raw";
    const std::size_t lengths[] = {37, 61, 120, 200};
    std::vector<Tokens> prompts, readouts;
    std::vector<Run> alone;
    {
        infernix::Engine engine = infernix::test::start_engine(engine_options(artifact));
        for (std::size_t i = 0; i < std::size(lengths); ++i) {
            prompts.push_back(synthetic(engine, lengths[i], static_cast<int>(i)));
            readouts.push_back(readout_tokens(prompts.back()));
            alone.push_back(collect(engine.generate(engine.prepare_tokens(prompts.back()), request(readouts.back(), false))));
        }
    }
    infernix::Engine engine = infernix::test::start_engine(engine_options(artifact));
    std::vector<infernix::PreparedPrompt> prepared;
    for (const Tokens& p : prompts) { prepared.push_back(engine.prepare_tokens(p)); }
    std::uint64_t shared = 0;
    const std::vector<Run> runs = grouped(engine, std::move(prepared), readouts, false, shared);
    for (std::size_t i = 0; i < runs.size(); ++i) { same(name + " prompt " + std::to_string(lengths[i]), alone[i], runs[i]); }
    std::printf("%s: %llu of %zu prompts' passes ran in another lane's call\n", name.c_str(),
                static_cast<unsigned long long>(shared), runs.size());
    judge_shared(name, shared);
}

void chat_scenario(const char* artifact) {
    const std::string name   = dflash2() ? "chat-dflash2" : "chat";
    const std::string second = "Thanks. Now summarise that in one sentence.";
    const std::string reply  = "Here is my earlier answer.";
    std::vector<Tokens> readouts;
    std::vector<Run> alone, alone_next;
    {
        // The reference: the same submission, prefill groups off.
        infernix::Engine engine = infernix::test::start_engine(engine_options(artifact, true));
        std::vector<infernix::PreparedPrompt> prepared;
        for (std::size_t i = 0; i < kChats; ++i) {
            prepared.push_back(engine.prepare(chat(chat_text(i))));
            readouts.push_back(readout_tokens(prepared.back().token_ids()));
        }
        std::uint64_t shared = 0;
        alone = grouped(engine, std::move(prepared), readouts, true, shared);
        if (shared != 0) {
            std::printf("FAIL %s: the reference (prefill groups off) grouped %llu units\n", name.c_str(),
                        static_cast<unsigned long long>(shared));
            ++failures;
        }
        for (std::size_t i = 0; i < kChats; ++i) {
            alone_next.push_back(
                collect(engine.generate(engine.prepare(chat(chat_text(i), reply, second)), request(readouts[i], true))));
        }
    }
    infernix::Engine engine = infernix::test::start_engine(engine_options(artifact));
    {
        std::string paths;
        for (const std::string& path : engine.load_summary().fast_paths) { paths += " " + path; }
        std::printf("%s: fast paths%s\n", name.c_str(), paths.empty() ? " none" : paths.c_str());
    }
    std::vector<infernix::PreparedPrompt> prepared;
    for (std::size_t i = 0; i < kChats; ++i) { prepared.push_back(engine.prepare(chat(chat_text(i)))); }
    std::uint64_t shared = 0;
    const std::vector<Run> runs = grouped(engine, std::move(prepared), readouts, true, shared);
    for (std::size_t i = 0; i < runs.size(); ++i) { same(name + " prompt " + std::to_string(i), alone[i], runs[i]); }
    // Each next turn resumes from the snapshot its first turn's pair window took (inside the group's call).
    for (std::size_t i = 0; i < kChats; ++i) {
        const Run next =
            collect(engine.generate(engine.prepare(chat(chat_text(i), reply, second)), request(readouts[i], true)));
        same(name + " prompt " + std::to_string(i) + "'s next turn", alone_next[i], next);
        std::printf("%s prompt %zu's next turn resumed %u prompt tokens (reference: %u)\n", name.c_str(), i, next.reused,
                    alone_next[i].reused);
        if (next.reused == 0) {
            std::printf("FAIL %s prompt %zu's next turn resumed nothing\n", name.c_str(), i);
            ++failures;
        }
    }
    std::printf("%s: %llu of %zu prompts' passes ran in another lane's call\n", name.c_str(),
                static_cast<unsigned long long>(shared), runs.size());
    judge_shared(name, shared);
}

} // namespace

INFERNIX_REAL_TEST(prefill_group) {
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    const char* artifact = env("INFERNIX_TEST_ARTIFACT");
    if (artifact == nullptr) {
        std::printf("SKIP: set INFERNIX_TEST_ARTIFACT\n");
        return 77;
    }
    std::printf("prefill groups: %s%s%s\n", candidate() ? "the prefill-groups candidate" : "no fast path",
                groups_off() ? ", --prefill-groups off" : "", dflash2() ? ", DFlash2" : ", plain decode");
    try {
        raw_scenario(artifact);
        chat_scenario(artifact);
    } catch (const std::exception& e) {
        std::fprintf(stderr, "FAIL: %s\n", e.what());
        return 1;
    }
    std::printf("%d readout difference(s) from the alone runs (coupled prompts); %d reply difference(s)\n", differences,
                reply_differences);
    std::printf(failures == 0 ? "PASS\n" : "FAIL: %d check(s)\n", failures);
    return failures == 0 ? 0 : 1;
}
