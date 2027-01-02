// Qwen3.8-Flash-Next's prefill groups (engine-architecture "Prefill groups", candidates KJ-02): prompts admitted
// together prefill their last units in one joint call (Forward::run_joint): each lane's mixers on its own columns and
// one MoE over all of them. On the default route (free cache resume and the artifact's fast paths, both arms without
// those that couple a decode round's columns, kDecodeCoupling: replies decoded beside other lanes would otherwise
// differ with no group formed), against the same prompts run one at a time on a fresh Engine of the same options:
//   raw   four token prompts of 37, 61, 120 and 200 tokens (one call each), submitted behind a 900-token prompt so they
//         are admitted together: each prompt's readout (the log-probabilities of 256 next tokens and its top token at
//         the prompt's end) and its 12-token greedy reply;
//   chat  three chat prompts with prefix reuse (the generation opener's tap makes each a pair call, its tap captured in
//         the joint call), then each one's next turn alone, which resumes from a snapshot the first turn left: the same
//         readouts and replies, and the same reused prompt tokens as the alone runs' (whose taps their own pair calls
//         captured).
// Judged by the Program's startup line ("prefill groups: exact up to N columns" or "coupled up to M ... past N"):
// readouts and replies equal the alone runs' bit for bit unless the groups are coupled (the prefill-groups fast path
// selected: differences are counted and printed). Groups must form (at least one prompt's last unit in another lane's
// call, and the chat group a pair call on the default route) where they are coupled or exact up to the scenarios'
// widest group (418 columns: exact W4A16, block-FP8 and GGUF expert routes), and none may where they are exact only
// below the narrowest (W4A4 experts and expert-a4-residual past 8 columns, without the path): the gate. Every scenario decodes plain (MTP keeps prompts out of groups); with
// INFERNIX_QWEN4_DFLASH2 (the drafter companion) the raw and chat scenarios run again with DFlash2, whose rings take
// each lane's positions after the call (a pair call's head, its tap's copy of the drafter group, then its tail). INFERNIX_QWEN4_REPRODUCIBLE=1 runs the reproducible route (no fast path: FP4-Local's
// W4A16 experts then take their exact routes, and each prompt runs its cold calls, so the chat prompts' units are
// single calls and no pair call is required; it publishes only on the prefill-chunk grid, so the next turns resume
// nothing, alone or grouped). The `candidate` argument adds the prefill-groups fast path as a
// candidate (as --fast-path does), for an artifact whose expert kernels go by the call's width (W4A4 Dense8, the
// expert-a4-residual configurations), where no group forms without it; it skips (77) where the probe Engine does not
// select the path, since its Engines are then those of the case without it. INFERNIX_QWEN4_PREFILL_GROUPS_OFF=1 runs with
// EngineOptions::prefill_groups off (--prefill-groups off): no group may form. Skips (77) without INFERNIX_QWEN4_ARTIFACT
// (INFERNIX_QWEN4_NGRAM: its n-gram volume).
//
//   INFERNIX_QWEN4_ARTIFACT=out.infernix [INFERNIX_QWEN4_NGRAM=out.ngram] [INFERNIX_QWEN4_DFLASH2=drafter.infernix]
//   [INFERNIX_QWEN4_REPRODUCIBLE=1] infernix_qwen4_real_cases prefill_group [candidate]

#include "real_test_env.h"
#include "real_family.h"
#include "dflash2_drafter.h"
#include "models/engine_host.h"
#include "infernix/engine.h"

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

constexpr std::uint32_t kMaxContext = 8192;
constexpr std::uint32_t kReplyTokens = 12;

bool flag(const char* name) {
    const char* value = ::infernix::test::test_env(name);
    return value != nullptr && std::strcmp(value, "1") == 0;
}
bool reproducible() { return flag("INFERNIX_QWEN4_REPRODUCIBLE"); }
bool groups_off() { return flag("INFERNIX_QWEN4_PREFILL_GROUPS_OFF"); }
// The `candidate` argument: the prefill-groups path as a candidate (as --fast-path adds one), for an artifact whose
// expert kernels go by the call's width (W4A4, expert-a4-residual), where no group forms without it.
bool group_candidate = false;
// Whether the probe Engine (decode_exclusions) selected the prefill-groups fast path.
bool prefill_groups_selected = false;

// The Program's "prefill group:" lines (its units' widths, "head + tail" for a pair call), its latest startup line
// "prefill groups: <mode> ...", and warnings to stderr.
std::mutex group_mutex;
std::vector<std::string> group_lines;
std::string group_mode;

struct Run {
    std::vector<float> logprobs;
    infernix::TokenId top = 0;
    float top_logprob     = 0.0F;
    Tokens reply;
    std::uint32_t reused = 0;
};

infernix::EngineOptions base_options(const char* artifact, const char* drafter) {
    infernix::EngineOptions options;
    options.artifact_path = artifact;
    if (const char* ngram = ::infernix::test::test_env("INFERNIX_QWEN4_NGRAM"); ngram != nullptr && *ngram != '\0') {
        options.ngram_volume_path = ngram;
    }
    options.max_context          = kMaxContext;
    options.kv_capacity          = infernix::KvCapacityPolicy::explicit_capacity(4 * kMaxContext);
    options.max_concurrency      = 4;
    options.max_pending_requests = 8;
    if (drafter != nullptr) {
        options.speculative.backend      = infernix::SpeculativeBackend::DFlash2;
        options.speculative.draft_tokens = 3;
        options.speculative.draft_model  = infernix::test::dflash2_draft_model(drafter);
    } else {
        options.speculative.backend = infernix::SpeculativeBackend::None;
    }
    options.fast_paths     = !reproducible();
    options.prefill_groups = !groups_off();
    if (group_candidate) { options.fast_path_candidates = {infernix::FastPath::PrefillGroups}; }
    options.diagnostic_observer.callback = [](const infernix::Diagnostic& d) {
        if (d.message.rfind("prefill group:", 0) == 0) {
            const std::lock_guard<std::mutex> lock(group_mutex);
            group_lines.push_back(d.message);
        } else if (d.message.rfind("prefill groups: ", 0) == 0) {
            const std::lock_guard<std::mutex> lock(group_mutex);
            group_mode = d.message;
        } else if (d.level >= infernix::DiagnosticLevel::Warning) {
            std::fprintf(stderr, "%s\n", d.message.c_str());
        }
    };
    return options;
}

// The default-route fast paths that couple a decode round's columns whatever the groups do: q8-sliced-k's and
// fp8-a8-pair's dense routes go by the round's width,
// dflash2-pairs verifies two rows at one width, and gdn-conv-fused gives plain decode other bits than verification
// (its convolution from the FP32 projection), while a DFlash2 row verifies alone and decodes plain beside other rows.
// A grouped prompt decodes beside the other lanes and its alone run by itself, so under one of them its greedy reply
// can differ from the alone run's with no group formed (NVIDIA Dense8: q8-sliced-k, and gdn-conv-fused in the DFlash2
// scenarios, 2026-12-02). Both arms leave out the ones the configuration selects, so readouts and replies stay judged
// bit for bit; the paths that decide whether a group is exact (the routed experts') stay.
constexpr infernix::FastPath kDecodeCoupling[] = {infernix::FastPath::Q8SlicedK,       infernix::FastPath::Fp8A8Pair,
                                                  infernix::FastPath::Fp8A8PairBlock32,
                                                  infernix::FastPath::DFlash2Pairs,     infernix::FastPath::GdnConvFused};

// The decode-coupling paths a configuration (plain or with the drafter) selects, read once from an Engine's load
// summary; none on the reproducible route.
const std::vector<infernix::FastPath>& decode_exclusions(const char* artifact, const char* drafter) {
    static std::vector<infernix::FastPath> paths[2];
    static bool probed[2] = {false, false};
    const int k           = drafter != nullptr ? 1 : 0;
    if (!probed[k]) {
        probed[k] = true;
        std::string names, kept;
        if (!reproducible()) {
            const infernix::Engine probe(base_options(artifact, drafter), infernix::test::engine_host());
            const infernix::LoadSummary summary = probe.load_summary();
            prefill_groups_selected = std::find(summary.fast_paths.begin(), summary.fast_paths.end(),
                                                infernix::fast_path_name(infernix::FastPath::PrefillGroups)) !=
                                      summary.fast_paths.end();
            for (const infernix::FastPath path : kDecodeCoupling) {
                if (std::find(summary.fast_paths.begin(), summary.fast_paths.end(), infernix::fast_path_name(path)) !=
                    summary.fast_paths.end()) {
                    paths[k].push_back(path);
                    names += std::string(names.empty() ? "" : ", ") + infernix::fast_path_name(path);
                }
            }
            for (const std::string& name : summary.fast_paths) {
                const bool left_out = std::any_of(paths[k].begin(), paths[k].end(), [&](infernix::FastPath path) {
                    return name == infernix::fast_path_name(path);
                });
                if (!left_out) { kept += std::string(kept.empty() ? "" : ", ") + name; }
            }
        }
        std::printf("%s: decode-coupling fast paths left out of both arms: %s; selected in both: %s\n",
                    drafter != nullptr ? "dflash2" : "plain", names.empty() ? "none" : names.c_str(),
                    kept.empty() ? "none" : kept.c_str());
    }
    return paths[k];
}

infernix::EngineOptions engine_options(const char* artifact, const char* drafter) {
    infernix::EngineOptions options = base_options(artifact, drafter);
    options.fast_path_exclusions    = decode_exclusions(artifact, drafter);
    return options;
}

// The group lines since `from`, printed; whether one of them ran a pair call.
bool print_groups(std::size_t from) {
    const std::lock_guard<std::mutex> lock(group_mutex);
    bool pair = false;
    for (std::size_t i = from; i < group_lines.size(); ++i) {
        std::printf("  %s\n", group_lines[i].c_str());
        pair = pair || group_lines[i].find(" + ") != std::string::npos;
    }
    return pair;
}

std::size_t group_count() {
    const std::lock_guard<std::mutex> lock(group_mutex);
    return group_lines.size();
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

// Each more than 64 tokens with the template: with resident experts a shorter first turn is not split for the opener's
// snapshot (ProgramImpl::plan_prefill's short_start), and its next turn would resume nothing.
const char* const kChatTexts[] = {
    "List three facts about lighthouses, one line each. The first should be about how their light was made before "
    "electricity, the second about how a sailor tells one lighthouse from the next at night, and the third about who "
    "looked after them. Use plain words that a child of ten would know, and no numbers.",
    "Explain in two sentences why bridges have expansion joints, and give one example of a famous bridge. Say what the "
    "deck is made of, what happens to it between a cold winter night and a hot summer afternoon, and what would go "
    "wrong if the builders had left no gap at all between its parts.",
    "Write a short haiku about a harbour at dawn, then name the season it suggests and say why in one sentence. The "
    "poem should mention the boats, the colour of the water and one sound, should not use the word morning, and should "
    "end on an image of somebody who has been waiting there since before it was light."};

int failures = 0;
bool coupled = false; // differences are counted, not failed (the Engine runs the prefill-groups fast path)
int differences = 0;

// The group Engine's mode (its startup line): groups expected (exact or coupled), and whether they couple prompts.
bool expect_groups = false, forbid_groups = false;
constexpr int kWidestGroup   = 37 + 61 + 120 + 200; // the raw scenario's four prompts
constexpr int kNarrowestPair = 24 + 32;             // two chat prompts (each with its opener tail)
void note_mode() {
    const std::lock_guard<std::mutex> lock(group_mutex);
    coupled = group_mode.rfind("prefill groups: coupled", 0) == 0;
    int exact = 0;
    if (const std::string prefix = "prefill groups: exact up to "; group_mode.rfind(prefix, 0) == 0) {
        exact = std::stoi(group_mode.substr(prefix.size()));
    }
    expect_groups = !groups_off() && (coupled || exact >= kWidestGroup);
    forbid_groups = groups_off() || (!coupled && exact < kNarrowestPair);
    std::printf("%s\n", group_mode.empty() ? "no prefill groups line" : group_mode.c_str());
}

// The scenario's group count against the mode.
void judge_shared(const std::string& name, std::uint64_t shared) {
    if (expect_groups && shared == 0) {
        std::printf("FAIL %s: no prompt's last unit ran in another lane's call\n", name.c_str());
        ++failures;
    } else if (forbid_groups && shared != 0) {
        std::printf("FAIL %s: a group formed where only exact groups may (%llu units)\n", name.c_str(),
                    static_cast<unsigned long long>(shared));
        ++failures;
    }
}

void differ(const std::string& message) {
    std::printf("%s %s\n", coupled ? "DIFFERS" : "FAIL", message.c_str());
    ++(coupled ? differences : failures);
}

void same(const std::string& what, const Run& alone, const Run& grouped) {
    bool equal = alone.logprobs.size() == grouped.logprobs.size() && alone.top == grouped.top &&
                 std::memcmp(&alone.top_logprob, &grouped.top_logprob, sizeof(float)) == 0 &&
                 std::memcmp(alone.logprobs.data(), grouped.logprobs.data(), alone.logprobs.size() * sizeof(float)) == 0;
    if (!equal) {
        std::size_t count = 0;
        float worst       = 0.0F;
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
    }
    if (alone.reply != grouped.reply) { differ(what + ": the greedy reply differs"); }
    if (alone.reused != grouped.reused) {
        std::printf("FAIL %s: reused prompt tokens %u alone, %u grouped\n", what.c_str(), alone.reused, grouped.reused);
        ++failures;
    }
}

// Submits `prompts` right after a 900-token blocker (whose prefill runs while they queue, so they are admitted
// together), waits for them, and returns their runs and how many prefill units joined another lane's call.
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

void raw_scenario(const char* artifact, const char* drafter) {
    const std::string name = drafter != nullptr ? "raw-dflash2" : "raw";
    const std::size_t lengths[] = {37, 61, 120, 200};
    std::vector<Tokens> prompts, readouts;
    std::vector<Run> alone;
    {
        infernix::Engine engine(engine_options(artifact, drafter), infernix::test::engine_host());
        for (std::size_t i = 0; i < std::size(lengths); ++i) {
            prompts.push_back(synthetic(engine, lengths[i], static_cast<int>(i)));
            readouts.push_back(readout_tokens(prompts.back()));
            alone.push_back(collect(engine.generate(engine.prepare_tokens(prompts.back()), request(readouts.back(), false))));
        }
    }
    infernix::Engine engine(engine_options(artifact, drafter), infernix::test::engine_host());
    note_mode();
    std::vector<infernix::PreparedPrompt> prepared;
    for (const Tokens& p : prompts) { prepared.push_back(engine.prepare_tokens(p)); }
    std::uint64_t shared = 0;
    const std::size_t lines = group_count();
    const std::vector<Run> runs = grouped(engine, std::move(prepared), readouts, false, shared);
    for (std::size_t i = 0; i < runs.size(); ++i) { same(name + " prompt " + std::to_string(lengths[i]), alone[i], runs[i]); }
    std::printf("%s: %llu of %zu prompts' last units ran in another lane's call\n", name.c_str(),
                static_cast<unsigned long long>(shared), runs.size());
    (void)print_groups(lines);
    judge_shared(name, shared);
}

void chat_scenario(const char* artifact, const char* drafter) {
    const std::string name = drafter != nullptr ? "chat-dflash2" : "chat";
    const std::string second = "Thanks. Now summarise that in one sentence.";
    const std::string reply  = "Here is my earlier answer.";
    std::vector<Tokens> readouts;
    std::vector<Run> alone, alone_next;
    {
        infernix::Engine engine(engine_options(artifact, drafter), infernix::test::engine_host());
        for (const char* text : kChatTexts) {
            infernix::PreparedPrompt prompt = engine.prepare(chat(text));
            readouts.push_back(readout_tokens(prompt.token_ids()));
            alone.push_back(collect(engine.generate(std::move(prompt), request(readouts.back(), true))));
        }
        for (std::size_t i = 0; i < std::size(kChatTexts); ++i) {
            alone_next.push_back(
                collect(engine.generate(engine.prepare(chat(kChatTexts[i], reply, second)), request(readouts[i], true))));
        }
    }
    infernix::Engine engine(engine_options(artifact, drafter), infernix::test::engine_host());
    note_mode();
    std::vector<infernix::PreparedPrompt> prepared;
    for (const char* text : kChatTexts) { prepared.push_back(engine.prepare(chat(text))); }
    std::uint64_t shared = 0;
    const std::size_t lines = group_count();
    const std::vector<Run> runs = grouped(engine, std::move(prepared), readouts, true, shared);
    for (std::size_t i = 0; i < runs.size(); ++i) { same(name + " prompt " + std::to_string(i), alone[i], runs[i]); }
    if (!print_groups(lines) && expect_groups && !reproducible()) {
        std::printf("FAIL %s: no prompt of the group ran its pair call (the generation opener's tap)\n", name.c_str());
        ++failures;
    }
    for (std::size_t i = 0; i < std::size(kChatTexts); ++i) {
        const Run next =
            collect(engine.generate(engine.prepare(chat(kChatTexts[i], reply, second)), request(readouts[i], true)));
        same(name + " prompt " + std::to_string(i) + "'s next turn", alone_next[i], next);
        std::printf("%s prompt %zu's next turn resumed %u prompt tokens (alone: %u)\n", name.c_str(), i, next.reused,
                    alone_next[i].reused);
        // The reproducible route publishes on the prefill-chunk grid only: these short prompts leave nothing to resume.
        if (next.reused == 0 && !reproducible()) {
            std::printf("FAIL %s prompt %zu's next turn resumed nothing\n", name.c_str(), i);
            ++failures;
        }
    }
    std::printf("%s: %llu of %zu prompts' last units ran in another lane's call\n", name.c_str(),
                static_cast<unsigned long long>(shared), runs.size());
    judge_shared(name, shared);
}

} // namespace

INFERNIX_REAL_TEST(prefill_group) {
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    const char* artifact = ::infernix::test::test_env("INFERNIX_QWEN4_ARTIFACT");
    if (artifact == nullptr || *artifact == '\0') {
        std::printf("SKIP: set INFERNIX_QWEN4_ARTIFACT\n");
        return 77;
    }
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "candidate") != 0) {
            std::fprintf(stderr, "FAIL: usage: prefill_group [candidate]\n");
            return 2;
        }
        group_candidate = true;
    }
    try {
        // With the candidate, an Engine that does not select the path runs the Engines of the case without it again.
        if (group_candidate && !reproducible()) {
            (void)decode_exclusions(artifact, nullptr);
            if (!prefill_groups_selected) {
                std::printf("SKIP: the prefill-groups candidate is not selected on this artifact (the case without it "
                            "runs the same Engines)\n");
                return 77;
            }
        }
        raw_scenario(artifact, nullptr);
        chat_scenario(artifact, nullptr);
        if (const char* drafter = ::infernix::test::test_env("INFERNIX_QWEN4_DFLASH2"); drafter != nullptr && *drafter != '\0') {
            raw_scenario(artifact, drafter);
            chat_scenario(artifact, drafter);
        } else {
            std::printf("raw-dflash2, chat-dflash2: skipped (set INFERNIX_QWEN4_DFLASH2)\n");
        }
    } catch (const std::exception& e) {
        std::fprintf(stderr, "FAIL: %s\n", e.what());
        return 1;
    }
    std::printf("%d difference(s) from the alone runs where the prefill-groups fast path ran\n", differences);
    std::printf(failures == 0 ? "PASS\n" : "FAIL: %d check(s)\n", failures);
    return failures == 0 ? 0 : 1;
}
