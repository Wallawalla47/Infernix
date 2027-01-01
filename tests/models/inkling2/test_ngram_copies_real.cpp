// Inkling 2's n-gram copies (--ngram-draft-tokens) through the public Engine on a real artifact. A copy round verifies
// the continuation of the lane's longest earlier match as a drafter round verifies its drafts (a copied token kept only
// where it equals the target's own draw), so every configuration must give plain decoding's tokens:
// 1. Copy workloads, the reference an Engine without speculation (graphs, one request at a time): a passage repeated
//    word for word (greedy, raw), a function rewritten with a renamed variable (greedy, parsed: its columns sample under
//    the reasoning ban), the passage repeated sampled (temperature 1, top 20, a seed), and the passage as a JSON string
//    under a schema (a constrained row: each column under its mask).
// 2. `policy`: copies alone (graphs and eager), beside DSpark (auto), and beside the DFlash2 companion (auto; with
//    INFERNIX_INKLING2_DFLASH2) give the reference's tokens, and copy rounds ran on the greedy repeat.
// 3. `forced`: forced copies (testing::set_copy_everything, minimum match 4): every one-row round with a match copies
//    all it continues, to 15 drafts, and every third copy of 8 or more proposes a first draft the target rejects, so wide
//    copies rejected at their first draft are followed by more rounds (the rejected columns' writes into the window,
//    conv and drafter rings must leave the output plain decoding's), alone and beside each drafter; the JSON case must
//    copy (under its grammar's masks).
// 4. `storage`: forced copies beside DSpark under every --kv-dtype (each format's default windows) and the bf16 pool's
//    int8 and bf16p --kv-window-dtype, each against that storage's plain tokens.
// 5. `c2`: two requests at once give their solo tokens: rounds of two rows deal each row's copy (at most 7 drafts, a
//    row's group) or its drafter's block, by the policy and forced, and the greedy repeat ran copy rounds. With copies
//    alone, a greedy reply with presence and frequency penalties beside the greedy repeat rides its rounds (CR-C15): its
//    tokens alone, no drafts of its own, rounds of the two run. Copies of at most three drafts alone too, forced: a
//    round's rows then reserve fewer positions than a drafter's block, across every page boundary.
// 6. `trees`: n-gram trees (--ngram-tree-nodes 16) and DFlash2 trees (--draft-tree-nodes 16), 3 paths, on the copy
//    workloads and the two-versions prompt. Every tree that forms (testing::set_tree_policy Always): n-gram trees with
//    copies as their policy takes them and forced (a rejected wide copy's other source wins), alone (graphs and eager)
//    and beside each drafter; DFlash2 trees alone and with forced n-gram trees; then the cost policy (with DFlash2 it
//    must run tree rounds); prompts of ~2.4K tokens at 8192 context (every ring wrapped); two requests at once; forced
//    trees under --kv-dtype int8, fp8, nvfp4, k8v4 and --kv-window-dtype int8 and on the reproducible route, each against
//    that start's plain tokens. Forced arms must have had a side path win (its shadow lane's state copied back), an
//    incremental shadow sync and two whole ones (requests' first tree rounds). Starts trees cannot run are refused:
//    --kv-dtype bf16p, --max-concurrency 8, trees of DSpark drafts.
// 7. `probe`: the tree probe (testing::set_tree_probe; copies alone at minimum match 12, and DFlash2 alone) on the copy
//    workloads and a two-versions prompt (a function shown as version 1 and as version 2 with renamed identifiers, then
//    asked for version 1 again), and on each prompt file given: rejected copy rounds another source would have
//    continued (and which source), rejected DFlash2 rounds by the target token's rank among the head's alternates and
//    whether the rejected draft was the least confident, both by depth (what trees could gain); outputs plain's.
// Every configuration runs to its end and reports its mismatches; the test fails if any did. Reported: each
// configuration's copy rounds and acceptance, the copy rounds a reasoning close cut short (the parsed case may draw
// none: then a close inside a copy is not exercised), each request's measured one-row round times (Debug report) and
// each section's seconds.
//
//   INFERNIX_INKLING2_ARTIFACT         an artifact converted with the inkling2_mini recipe (with its dspark component)
//   INFERNIX_INKLING2_DFLASH2          its DFlash2 companion (optional: the DFlash2 cases run with it)
//   INFERNIX_NGRAM_COPIES_SECTIONS     comma-separated sections to run (default all: policy,forced,storage,c2,trees,probe)
//   INFERNIX_NGRAM_COPIES_PROBE_PROMPTS  ';'-separated raw-text prompt files for the probe, each prompt ended by a line
//                                      "<<<END>>>" (infernix_decode_quality_gen's `prompts`), continued greedily
//   INFERNIX_NGRAM_COPIES_PROBE_TOKENS   their output tokens a prompt (default 400)

#include "real_test_env.h"
#include "infernix/engine.h"
#include "models/inkling2/program/test_taps.h"

#include <chrono>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iostream>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace {

using Tokens = std::vector<infernix::TokenId>;
namespace testing = infernix::models::inkling2::testing;

std::vector<std::string> failures;

void check(bool condition, const std::string& message) {
    if (condition) { return; }
    std::cout << "FAILED: " << message << '\n';
    failures.push_back(message);
}

void check_same(const std::string& label, const Tokens& a, const Tokens& b) {
    std::size_t at = 0;
    while (at < a.size() && at < b.size() && a[at] == b[at]) { ++at; }
    if (!a.empty() && a == b) {
        std::cout << label << ": " << a.size() << " tokens identical\n";
        return;
    }
    check(false, label + ": tokens differ at " + std::to_string(at) + " of " + std::to_string(a.size()) + "/" +
                     std::to_string(b.size()));
}

// One configuration: its body runs to its end, an exception (an Engine that does not start) a failure of its own.
void configuration(const std::string& label, const std::function<void()>& body) {
    try {
        body();
    } catch (const std::exception& error) {
        check(false, label + ": " + error.what());
    }
}

const std::string kPassage =
    "The lighthouse stood on a spur of black rock at the mouth of the bay, and for forty years its keeper had climbed "
    "the one hundred and twelve steps at dusk to light the lamp. He kept a ledger of every ship that passed: its name, "
    "its flag, the hour, and the state of the sea. In winter the spray reached the gallery and froze on the glass, and "
    "he scraped it away with a knife his father had given him. In summer the evenings were long and gold, and he read "
    "by the last of the daylight before the lamp was needed. One autumn morning, walking the shingle below the rock, he "
    "found a green bottle wedged between two stones, its cork sealed with red wax. Inside was a single sheet of paper, "
    "folded twice, and on it, in a careful hand, were the words: the light you keep is seen further than you know.";

const std::string kFunction =
    "def summarize(orders):\n"
    "    total = 0\n"
    "    count = 0\n"
    "    for order in orders:\n"
    "        if order.status == \"cancelled\":\n"
    "            continue\n"
    "        total += order.amount\n"
    "        count += 1\n"
    "        if order.amount > 1000:\n"
    "            print(\"large order\", order.id, order.amount, total)\n"
    "    average = total / count if count else 0\n"
    "    return {\"total\": total, \"count\": count, \"average\": average}\n";

// kFunction's version 2: its identifiers renamed and its numbers changed (two sources that diverge at every edit).
const std::string kFunction2 =
    "def summarize(orders):\n"
    "    running_sum = 0\n"
    "    n_items = 0\n"
    "    for order in orders:\n"
    "        if order.status == \"cancelled\":\n"
    "            continue\n"
    "        running_sum += order.amount\n"
    "        n_items += 1\n"
    "        if order.amount > 2500:\n"
    "            print(\"large order\", order.id, order.amount, running_sum)\n"
    "    average = running_sum / n_items if n_items else 0\n"
    "    return {\"total\": running_sum, \"count\": n_items, \"average\": average}\n";

const std::string kTextSchema =
    R"({"type":"object","properties":{"text":{"type":"string"}},"required":["text"],"additionalProperties":false})";

infernix::PromptInput chat(const std::string& text) {
    infernix::PromptInput input;
    infernix::ChatMessage user;
    user.role = infernix::ChatRole::User;
    user.parts.push_back({.text = text});
    input.messages.push_back(std::move(user));
    input.options.reasoning_effort = infernix::ReasoningEffort::Low;
    return input;
}

struct Case {
    std::string name;
    infernix::PromptInput prompt;
    infernix::RequestOptions options;
};

infernix::RequestOptions greedy_raw(std::uint32_t tokens) {
    infernix::RequestOptions o;
    o.execution.requested_output_tokens = tokens;
    o.execution.sampling.temperature    = 0.0F;
    o.stop.include_model_defaults       = false;
    o.output.raw                        = true;
    return o;
}

std::vector<Case> cases() {
    std::vector<Case> out;
    out.push_back({"repeat (greedy, raw)", chat("Repeat the following passage exactly, word for word:\n\n" + kPassage),
                   greedy_raw(320)});
    {
        infernix::RequestOptions o;
        o.execution.requested_output_tokens = 320;
        o.execution.sampling.temperature    = 0.0F;
        o.output.raw                        = false; // the reasoning ban while the reply's reasoning is open
        out.push_back({"rename (greedy, parsed)",
                       chat("Rewrite this Python function with the variable `total` renamed to `running_sum`. Output "
                            "the whole function and nothing else.\n\n" + kFunction),
                       o});
    }
    {
        infernix::RequestOptions o          = greedy_raw(200);
        o.execution.sampling.temperature    = 1.0F;
        o.execution.sampling.top_k          = 20;
        o.execution.sampling.seed           = 11;
        out.push_back({"repeat (sampled)", chat("Repeat the following passage exactly, word for word:\n\n" + kPassage), o});
    }
    {
        infernix::RequestOptions o;
        o.execution.requested_output_tokens = 300;
        o.execution.sampling.temperature    = 0.0F;
        o.execution.thinking.budget         = 32; // the answer follows the control
        o.constraint                        = infernix::OutputConstraint::json_schema(kTextSchema);
        out.push_back({"repeat as JSON (constrained)",
                       chat("Return the following passage verbatim as the string field \"text\" of a JSON object:\n\n" +
                            kPassage),
                       o});
    }
    return out;
}

Case two_versions() {
    return {"two versions (greedy, raw)",
            chat("Here is version 1 of a function:\n\n" + kFunction + "\nHere is version 2 of it:\n\n" + kFunction2 +
                 "\nNow write out version 1 again, exactly as it was, and nothing else."),
            greedy_raw(300)};
}

struct Storage {
    std::string name;
    infernix::KvCacheStorage kv = infernix::KvCacheStorage::BFloat16;
    std::optional<infernix::KvCacheStorage> window;
};

infernix::EngineOptions engine_options(const std::filesystem::path& artifact, std::uint32_t concurrency, bool graphs,
                                       const Storage& storage = {}, std::uint32_t context = 4096) {
    infernix::EngineOptions options;
    options.artifact_path        = artifact;
    options.max_context          = context;
    options.kv_capacity          = infernix::KvCapacityPolicy::explicit_capacity(concurrency * context);
    options.max_concurrency      = concurrency;
    options.max_pending_requests = 16;
    options.kv_cache             = storage.kv;
    options.kv_window_cache      = storage.window;
    options.context_cache.host_capacity_bytes = std::size_t{2} << 30U;
    options.use_cuda_graph       = graphs;
    options.speculative.backend  = infernix::SpeculativeBackend::None;
    options.diagnostic_observer.callback = [](const infernix::Diagnostic& d) {
        if (d.level >= infernix::DiagnosticLevel::Warning) { std::cerr << "[engine] " << d.message << '\n'; }
        if (d.message.find("one-row round ms") != std::string::npos) { std::cout << "[costs] " << d.message << '\n'; }
    };
    return options;
}

enum class Drafter { None, DSpark, DFlash2 };

infernix::EngineOptions with_drafter(infernix::EngineOptions options, Drafter drafter, const char* companion) {
    if (drafter == Drafter::None) { return options; }
    options.speculative.backend = drafter == Drafter::DSpark ? infernix::SpeculativeBackend::DSpark
                                                             : infernix::SpeculativeBackend::DFlash2;
    if (drafter == Drafter::DFlash2) { options.speculative.draft_model = companion; }
    options.speculative.draft_tokens_auto = true;
    options.speculative.draft_tokens      = 7;
    return options;
}

infernix::EngineOptions with_copies(infernix::EngineOptions options, Drafter drafter, const char* companion,
                                    std::uint32_t min_match) {
    options.speculative.ngram_draft_tokens = 15;
    options.speculative.ngram_min_match    = min_match;
    return with_drafter(std::move(options), drafter, companion);
}

std::vector<Tokens> run_cases(infernix::Engine& engine, const std::vector<Case>& all, const std::string& label,
                              std::vector<infernix::SpeculativeStats>* stats = nullptr) {
    std::vector<Tokens> out;
    for (const Case& c : all) {
        infernix::PromptInput prompt = c.prompt;
        const infernix::GenerationResult r = engine.generate(engine.prepare(std::move(prompt)), c.options);
        check(r.speculative.ngram_accepted_tokens <= r.speculative.accepted_tokens &&
              r.speculative.ngram_accepted_tokens <= r.speculative.ngram_drafted_tokens,
              label + ": retained copy drafts must be a subset of accepted drafts");
        const auto stats_now = engine.runtime_stats();
        const auto& host = stats_now.host_work;
        check(host.stats_publication_invocations && host.stats_publication_ns >=
              host.stats_publication_wait_ns + host.stats_publication_copy_ns,
              label + ": publication subsets must fit in the completed publication");
        const auto memory = engine.memory_summary();
        const auto& d = stats_now.memory.device;
        check(d.weights + d.drafter + d.workspace == memory.weights.capacity_bytes + memory.workspace.capacity_bytes,
              label + ": draft storage is charged exactly once");
        if (stats != nullptr) { stats->push_back(r.speculative); }
        if (!label.empty()) {
            const infernix::SpeculativeStats& s = r.speculative;
            std::cout << label << ", " << c.name << ": " << r.generated_token_ids.size() << " tokens, " << s.rounds
                      << " rounds, n-gram " << s.ngram_rounds << " rounds, " << s.ngram_accepted_tokens << " of "
                      << s.ngram_drafted_tokens << " copied drafts accepted; all drafts " << s.accepted_tokens << " of "
                      << s.drafted_tokens << '\n';
        }
        out.push_back(r.generated_token_ids);
    }
    return out;
}

void check_cases(const std::string& label, const std::vector<Case>& all, const std::vector<Tokens>& reference,
                 const std::vector<Tokens>& mine) {
    for (std::size_t i = 0; i < all.size(); ++i) { check_same(label + ": " + all[i].name, reference[i], mine[i]); }
}

bool selected(const std::string& section) {
    const char* sections = ::infernix::test::test_env("INFERNIX_NGRAM_COPIES_SECTIONS");
    if (sections == nullptr || *sections == '\0') { return true; }
    const std::string list = std::string(",") + sections + ",";
    return list.find("," + section + ",") != std::string::npos;
}

// The probe's prompt files (INFERNIX_NGRAM_COPIES_PROBE_PROMPTS, ';'-separated) and its tokens a prompt
// (INFERNIX_NGRAM_COPIES_PROBE_TOKENS, default 400).
std::vector<std::string> probe_files() {
    std::vector<std::string> files;
    const char* list = ::infernix::test::test_env("INFERNIX_NGRAM_COPIES_PROBE_PROMPTS");
    if (list == nullptr) { return files; }
    std::stringstream in(list);
    for (std::string file; std::getline(in, file, ';');) {
        if (!file.empty()) { files.push_back(file); }
    }
    return files;
}

std::uint32_t probe_tokens() {
    const char* tokens = ::infernix::test::test_env("INFERNIX_NGRAM_COPIES_PROBE_TOKENS");
    return tokens != nullptr && *tokens != '\0' ? static_cast<std::uint32_t>(std::stoul(tokens)) : 400U;
}

// A section, timed.
void section(const std::string& name, const std::function<void()>& body) {
    if (!selected(name)) { return; }
    const auto start = std::chrono::steady_clock::now();
    std::cout << "== section " << name << '\n';
    body();
    std::cout << "== section " << name << ": "
              << std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count() << " s\n";
}

} // namespace

int main() {
    const char* artifact  = ::infernix::test::test_env("INFERNIX_INKLING2_ARTIFACT");
    const char* companion = ::infernix::test::test_env("INFERNIX_INKLING2_DFLASH2");
    if (artifact == nullptr) {
        std::cout << "skip: set INFERNIX_INKLING2_ARTIFACT\n";
        return 77;
    }
    try {
        std::vector<Case> all = cases();
        std::vector<Drafter> drafters{Drafter::None, Drafter::DSpark};
        const bool dflash2 = companion != nullptr && *companion != '\0';
        if (dflash2) { drafters.push_back(Drafter::DFlash2); }
        const auto drafter_name = [](Drafter d) {
            return d == Drafter::None ? "copies alone" : d == Drafter::DSpark ? "copies + dspark" : "copies + dflash2";
        };
        // The reference: plain decoding of the copy workloads and the two-versions prompt (the probe's).
        std::vector<Case> with_versions = all;
        with_versions.push_back(two_versions());
        std::vector<Tokens> reference;
        {
            infernix::Engine engine(engine_options(artifact, 1, true));
            reference = run_cases(engine, with_versions, "plain");
        }
        const std::vector<Tokens> copy_reference(reference.begin(), reference.begin() + static_cast<std::ptrdiff_t>(all.size()));

        section("policy", [&] {
            for (const Drafter drafter : drafters) {
                for (const bool graphs : {true, false}) {
                    if (!graphs && drafter != Drafter::None) { continue; }
                    const std::string label = std::string(drafter_name(drafter)) + (graphs ? " (graphs)" : " (eager)");
                    configuration(label, [&] {
                        infernix::Engine engine(with_copies(engine_options(artifact, 1, graphs), drafter, companion, 12));
                        std::vector<infernix::SpeculativeStats> stats;
                        check_cases(label, all, copy_reference, run_cases(engine, all, label, &stats));
                        check(stats[0].ngram_rounds > 0, label + ": the greedy repeat ran no copy round");
                    });
                }
            }
        });

        // Forced wide copies, rejected ones among them (every third copy of 8+ drafts has a rejected first draft).
        const auto forced = [&](const std::string& label, const infernix::EngineOptions& options,
                                const std::vector<Tokens>& expected) {
            configuration(label, [&] {
                const testing::CopyRounds before = testing::copy_rounds();
                infernix::Engine engine(options);
                std::vector<infernix::SpeculativeStats> stats;
                check_cases(label, all, expected, run_cases(engine, all, label, &stats));
                const testing::CopyRounds after = testing::copy_rounds();
                std::cout << label << ": " << after.rounds - before.rounds << " copy rounds, "
                          << after.wide_rejected - before.wide_rejected << " of 8+ drafts rejected at the first, "
                          << after.closed - before.closed << " cut by a reasoning close\n";
                check(after.wide_rejected > before.wide_rejected, label + ": no wide copy was rejected at its first draft");
                // The JSON case copies under its grammar's masks (a token constraint would decode plainly instead).
                check(stats.size() == all.size() && stats[3].ngram_rounds > 0,
                      label + ": the constrained case ran no copy round");
            });
        };
        section("forced", [&] {
            testing::set_copy_everything(true, 3);
            for (const Drafter drafter : drafters) {
                forced(std::string(drafter_name(drafter)) + " (forced copies)",
                       with_copies(engine_options(artifact, 1, true), drafter, companion, 4), copy_reference);
            }
            testing::set_copy_everything(false);
        });

        section("storage", [&] {
            using infernix::KvCacheStorage;
            const std::vector<Storage> storages = {
                {"--kv-dtype bf16p", KvCacheStorage::Bf16Packed, {}},
                {"--kv-dtype int8", KvCacheStorage::Int8Group64, {}},
                {"--kv-dtype fp8", KvCacheStorage::Fp8E4M3Row256, {}},
                {"--kv-dtype nvfp4", KvCacheStorage::Nvfp4Group16, {}},
                {"--kv-dtype k8v4", KvCacheStorage::Fp8KeyNvfp4Value, {}},
                {"--kv-dtype k4v2", KvCacheStorage::Q4KeyVq2Value, {}},
                {"--kv-window-dtype int8", KvCacheStorage::BFloat16, KvCacheStorage::Int8Group64},
                {"--kv-window-dtype bf16p", KvCacheStorage::BFloat16, KvCacheStorage::Bf16Packed},
            };
            testing::set_copy_everything(true, 3);
            for (const Storage& storage : storages) {
                const std::string label = "copies + dspark (forced copies, " + storage.name + ")";
                std::vector<Tokens> plain;
                configuration(label + " plain", [&] {
                    infernix::Engine engine(engine_options(artifact, 1, true, storage));
                    plain = run_cases(engine, all, "");
                });
                if (plain.size() == all.size()) {
                    forced(label, with_copies(engine_options(artifact, 1, true, storage), Drafter::DSpark, companion, 4),
                           plain);
                }
            }
            testing::set_copy_everything(false);
        });

        section("c2", [&] {
            for (const bool force : {false, true}) {
                testing::set_copy_everything(force, 3);
                for (const Drafter drafter : drafters) {
                    const std::string label =
                        std::string(drafter_name(drafter)) + (force ? " (forced copies)" : "") + ", C = 2";
                    configuration(label, [&] {
                        const testing::CopyRounds before = testing::copy_rounds();
                        infernix::Engine engine(
                            with_copies(engine_options(artifact, 2, true), drafter, companion, force ? 4 : 12));
                        infernix::PromptInput a = all[0].prompt, b = all[1].prompt;
                        auto first  = engine.submit(engine.prepare(std::move(a)), all[0].options);
                        auto second = engine.submit(engine.prepare(std::move(b)), all[1].options);
                        const infernix::GenerationResult one = first.wait(), two = second.wait();
                        check_same(label + ": " + all[0].name, copy_reference[0], one.generated_token_ids);
                        check_same(label + ": " + all[1].name, copy_reference[1], two.generated_token_ids);
                        const testing::CopyRounds after = testing::copy_rounds();
                        for (const auto* s : {&one.speculative, &two.speculative}) {
                            check(s->ngram_accepted_tokens <= s->accepted_tokens, label + ": grouped copy overcount");
                        }
                        std::cout << label << ": n-gram rounds " << one.speculative.ngram_rounds << " + "
                                  << two.speculative.ngram_rounds << ", copied drafts accepted "
                                  << one.speculative.ngram_accepted_tokens + two.speculative.ngram_accepted_tokens
                                  << " of "
                                  << one.speculative.ngram_drafted_tokens + two.speculative.ngram_drafted_tokens << "; "
                                  << after.wide_rejected - before.wide_rejected << " wide copies rejected at the first; "
                                  << one.speculative.rounds << " + " << two.speculative.rounds << " rounds\n";
                        // In a round of several rows the drafter drafts every row, so a row copies only where its copy
                        // expects more tokens than its drafts: with a drafter the policy may rightly copy nothing (on
                        // the verbatim repeat DFlash2's drafts took no more rounds than forced copies, 2026-12-08).
                        // Copies alone and forced copies must copy.
                        if (force || drafter == Drafter::None) {
                            check(one.speculative.ngram_rounds > 0, label + ": the greedy repeat ran no copy round");
                        }
                        if (!force && drafter == Drafter::None) {
                            // A penalised row rides the copying row's rounds (CR-C15).
                            infernix::RequestOptions penalised = all[1].options;
                            penalised.execution.sampling.presence_penalty  = 0.5F;
                            penalised.execution.sampling.frequency_penalty = 0.3F;
                            infernix::PromptInput alone_prompt = all[1].prompt;
                            const Tokens alone =
                                engine.generate(engine.prepare(std::move(alone_prompt)), penalised).generated_token_ids;
                            const std::uint64_t together_before = testing::rows_drafted_together();
                            infernix::PromptInput c = all[0].prompt, r = all[1].prompt;
                            auto copying = engine.submit(engine.prepare(std::move(c)), all[0].options);
                            auto rider   = engine.submit(engine.prepare(std::move(r)), penalised);
                            const infernix::GenerationResult copied = copying.wait(), rode = rider.wait();
                            check_same(label + ": " + all[0].name + " beside a penalised reply", copy_reference[0],
                                       copied.generated_token_ids);
                            check_same(label + ": a penalised reply beside the copying one", alone,
                                       rode.generated_token_ids);
                            const std::uint64_t together = testing::rows_drafted_together() - together_before;
                            std::cout << label << ", a penalised row beside the copying one: " << together
                                      << " rows in rounds of several rows, the penalised row drafted "
                                      << rode.speculative.drafted_tokens + rode.speculative.ngram_drafted_tokens << "\n";
                            check(together > 0, label + ": a penalised row made every round of the two plain");
                        }
                    });
                }
            }
            testing::set_copy_everything(true, 3);
            configuration("copies of three, C = 2", [&] {
                infernix::EngineOptions options        = with_copies(engine_options(artifact, 2, true), Drafter::None, companion, 4);
                options.speculative.ngram_draft_tokens = 3;
                infernix::Engine engine(options);
                infernix::PromptInput a = all[0].prompt, b = all[1].prompt;
                auto first  = engine.submit(engine.prepare(std::move(a)), all[0].options);
                auto second = engine.submit(engine.prepare(std::move(b)), all[1].options);
                const infernix::GenerationResult one = first.wait(), two = second.wait();
                check_same("copies of three, C = 2: " + all[0].name, copy_reference[0], one.generated_token_ids);
                check_same("copies of three, C = 2: " + all[1].name, copy_reference[1], two.generated_token_ids);
                check(one.speculative.ngram_rounds > 0, "copies of three, C = 2: the greedy repeat ran no copy round");
            });
            testing::set_copy_everything(false);
        });

        // Trees: each path of a one-row round's tree verifies on a lane of its own (the row's, or a shadow lane past
        // --max-concurrency), a side path's state copied back to the row's lane when it wins; whichever path a round
        // keeps, the tokens are plain decoding's. `side` asks a side path to have won (promotion exercised), an
        // incremental shadow sync to have run beside the whole ones, and two requests' first tree rounds to have synced
        // whole (a new binding's). `workload`: the cases (default the copy workloads and the two-versions prompt).
        const auto tree_arm = [&](const std::string& label, const infernix::EngineOptions& options,
                                  const std::vector<Tokens>& expected, bool ngram, bool neural, bool side,
                                  const std::vector<Case>* workload = nullptr) {
            const std::vector<Case>& cases_run = workload != nullptr ? *workload : with_versions;
            configuration(label, [&] {
                const testing::TreeRounds before = testing::tree_rounds();
                infernix::Engine engine(options);
                std::vector<infernix::SpeculativeStats> stats;
                check_cases(label, cases_run, expected, run_cases(engine, cases_run, label, &stats));
                const testing::TreeRounds after = testing::tree_rounds();
                std::uint64_t ngram_rounds = 0, ngram_side = 0, neural_rounds = 0, neural_side = 0;
                for (const infernix::SpeculativeStats& s : stats) {
                    ngram_rounds += s.ngram_tree_rounds;
                    ngram_side += s.ngram_tree_side_rounds;
                    neural_rounds += s.tree_rounds;
                    neural_side += s.tree_side_rounds;
                }
                std::cout << label << ": tree rounds " << after.rounds - before.rounds << " (n-gram " << ngram_rounds
                          << ", " << ngram_side << " won by a side path; DFlash2 " << neural_rounds << ", " << neural_side
                          << " won by a side path), side tokens past the branch " << after.side_tokens - before.side_tokens
                          << ", shadow syncs " << after.syncs - before.syncs << " (" << after.full_syncs - before.full_syncs
                          << " whole)\n";
                check(!ngram || ngram_rounds > 0, label + ": no n-gram tree round");
                check(!neural || neural_rounds > 0, label + ": no DFlash2 tree round");
                if (side) {
                    check(after.side_wins > before.side_wins, label + ": no side path won (promotion not exercised)");
                    check(after.syncs - before.syncs > after.full_syncs - before.full_syncs,
                          label + ": no incremental shadow sync");
                    check(cases_run.size() < 2 || after.full_syncs - before.full_syncs >= 2,
                          label + ": fewer than two whole shadow syncs (each request's first tree round)");
                }
            });
        };
        const auto with_trees = [](infernix::EngineOptions options, std::uint32_t ngram_nodes, std::uint32_t neural_nodes) {
            options.speculative.ngram_tree_nodes    = ngram_nodes;
            options.speculative.draft_tree_nodes[0] = neural_nodes;
            options.speculative.draft_tree_paths    = 3;
            return options;
        };
        section("trees", [&] {
            using testing::TreePolicy;
            // Every tree that forms (TreePolicy::Always): copies at minimum match 4 as their policy takes them, then
            // forced (every third wide copy's first draft rejected, so another source's path wins where one continues).
            testing::set_tree_policy(TreePolicy::Always);
            for (const bool force : {false, true}) {
                testing::set_copy_everything(force, 3);
                for (const Drafter drafter : drafters) {
                    const std::string label =
                        std::string(drafter_name(drafter)) + ", n-gram trees" + (force ? " (forced copies)" : "");
                    // (where the policy takes copies, a drafter wins most rounds: n-gram trees are required of copies alone
                    // and of forced copies)
                    tree_arm(label, with_trees(with_copies(engine_options(artifact, 1, true), drafter, companion, 4), 16, 0),
                             reference, force || drafter == Drafter::None, false, force);
                }
            }
            tree_arm("copies alone, n-gram trees (forced copies, eager)",
                     with_trees(with_copies(engine_options(artifact, 1, false), Drafter::None, companion, 4), 16, 0),
                     reference, true, false, true);
            testing::set_copy_everything(false);
            if (dflash2) {
                tree_arm("dflash2, DFlash2 trees",
                         with_trees(with_drafter(engine_options(artifact, 1, true), Drafter::DFlash2, companion), 0, 16),
                         reference, false, true, true);
                testing::set_copy_everything(true, 3);
                tree_arm("copies + dflash2, n-gram and DFlash2 trees (forced copies)",
                         with_trees(with_copies(engine_options(artifact, 1, true), Drafter::DFlash2, companion, 4), 16, 16),
                         reference, true, true, true);
                testing::set_copy_everything(false);
            }
            // The cost policy (the default) takes trees where it expects them faster, and the other choice on a probe,
            // the first 32 offers after the choice last changed (every DFlash2 round offers a tree, so with DFlash2 some
            // tree round must run).
            testing::set_tree_policy(TreePolicy::Cost);
            const Drafter last = drafters.back();
            tree_arm(std::string(drafter_name(last)) + ", trees by the policy",
                     with_trees(with_copies(engine_options(artifact, 1, true), last, companion, 12), 16,
                                last == Drafter::DFlash2 ? 16U : 0U),
                     reference, false, last == Drafter::DFlash2, false);

            // A prompt past the windows' ring (1,088 positions) and the conv rings: forced trees at frontiers where
            // every ring has wrapped (a whole sync copies each ring's slots once), against its plain tokens.
            testing::set_tree_policy(TreePolicy::Always);
            {
                std::string material;
                for (int i = 0; i < 6; ++i) { material += kPassage + "\n\n" + kFunction + "\n"; }
                const std::vector<Case> long_cases = {
                    {"two versions after long material (greedy, raw)",
                     chat("Reference material:\n\n" + material + "\nHere is version 1 of a function:\n\n" + kFunction +
                          "\nHere is version 2 of it:\n\n" + kFunction2 +
                          "\nNow write out version 1 again, exactly as it was, and nothing else."),
                     greedy_raw(300)},
                    {"long repeat (sampled)",
                     chat("Reference material:\n\n" + material + "\nRepeat the passage above exactly, word for word."),
                     [] {
                         infernix::RequestOptions o       = greedy_raw(300);
                         o.execution.sampling.temperature = 1.0F;
                         o.execution.sampling.top_k       = 20;
                         o.execution.sampling.seed        = 17;
                         return o;
                     }()}};
                std::vector<Tokens> plain;
                configuration("long material plain", [&] {
                    infernix::Engine engine(engine_options(artifact, 1, true, {}, 8192));
                    plain = run_cases(engine, long_cases, "long material plain");
                });
                if (plain.size() == long_cases.size()) {
                    testing::set_copy_everything(true, 3);
                    tree_arm(std::string(drafter_name(last)) + ", trees (forced copies, long material)",
                             with_trees(with_copies(engine_options(artifact, 1, true, {}, 8192), last, companion, 4), 16,
                                        last == Drafter::DFlash2 ? 16U : 0U),
                             plain, true, last == Drafter::DFlash2, true, &long_cases);
                    testing::set_copy_everything(false);
                }
            }

            // Two requests at once (their shadow lanes from index 2), forced: each gives its solo tokens.
            testing::set_tree_policy(TreePolicy::Always);
            testing::set_copy_everything(true, 3);
            configuration(std::string(drafter_name(last)) + ", trees (forced copies), C = 2", [&] {
                const std::string label = std::string(drafter_name(last)) + ", trees (forced copies), C = 2";
                const testing::TreeRounds before = testing::tree_rounds();
                infernix::Engine engine(with_trees(with_copies(engine_options(artifact, 2, true), last, companion, 4), 16,
                                                   last == Drafter::DFlash2 ? 16U : 0U));
                const std::size_t versions = with_versions.size() - 1;
                infernix::PromptInput a = with_versions[1].prompt, b = with_versions[versions].prompt;
                auto first  = engine.submit(engine.prepare(std::move(a)), with_versions[1].options);
                auto second = engine.submit(engine.prepare(std::move(b)), with_versions[versions].options);
                const infernix::GenerationResult one = first.wait(), two = second.wait();
                check_same(label + ": " + with_versions[1].name, reference[1], one.generated_token_ids);
                check_same(label + ": " + with_versions[versions].name, reference[versions], two.generated_token_ids);
                const testing::TreeRounds after = testing::tree_rounds();
                std::cout << label << ": tree rounds " << after.rounds - before.rounds << ", " << after.side_wins - before.side_wins
                          << " won by a side path\n";
                check(after.rounds > before.rounds, label + ": no tree round once a request ran alone");
            });

            // KV storages whose rows the shadow lanes copy: forced trees against each storage's plain tokens.
            using infernix::KvCacheStorage;
            const std::vector<Storage> storages = {
                {"--kv-dtype int8", KvCacheStorage::Int8Group64, {}},
                {"--kv-dtype fp8", KvCacheStorage::Fp8E4M3Row256, {}},
                {"--kv-dtype nvfp4", KvCacheStorage::Nvfp4Group16, {}},
                {"--kv-dtype k8v4", KvCacheStorage::Fp8KeyNvfp4Value, {}},
                {"--kv-window-dtype int8", KvCacheStorage::BFloat16, KvCacheStorage::Int8Group64},
            };
            for (const Storage& storage : storages) {
                std::vector<Tokens> plain;
                configuration(storage.name + " plain", [&] {
                    infernix::Engine engine(engine_options(artifact, 1, true, storage));
                    plain = run_cases(engine, with_versions, "");
                });
                if (plain.size() != with_versions.size()) { continue; }
                tree_arm(std::string(drafter_name(last)) + ", trees (forced copies, " + storage.name + ")",
                         with_trees(with_copies(engine_options(artifact, 1, true, storage), last, companion, 4), 16,
                                    last == Drafter::DFlash2 ? 16U : 0U),
                         plain, true, last == Drafter::DFlash2, true);
            }

            // The reproducible route (no fast paths) takes trees: its plain tokens, forced trees.
            {
                infernix::EngineOptions plain_options = engine_options(artifact, 1, true);
                plain_options.fast_paths              = false;
                std::vector<Tokens> plain;
                configuration("--reproducible plain", [&] {
                    infernix::Engine engine(plain_options);
                    plain = run_cases(engine, with_versions, "");
                });
                if (plain.size() == with_versions.size()) {
                    infernix::EngineOptions options =
                        with_trees(with_copies(plain_options, last, companion, 4), 16, last == Drafter::DFlash2 ? 16U : 0U);
                    tree_arm(std::string(drafter_name(last)) + ", trees (forced copies, --reproducible)", options, plain,
                             true, last == Drafter::DFlash2, true);
                }
            }
            testing::set_copy_everything(false);
            testing::set_tree_policy(TreePolicy::Cost);

            // Refused starts: a storage the shadow lanes cannot copy, no lane left past --max-concurrency, DSpark trees.
            const auto refused = [&](const std::string& label, const infernix::EngineOptions& options,
                                     const std::string& expect) {
                try {
                    infernix::Engine engine(options);
                    check(false, label + ": started");
                } catch (const std::exception& error) {
                    const std::string what = error.what();
                    check(what.find(expect) != std::string::npos, label + ": refused with \"" + what + "\"");
                    if (what.find(expect) != std::string::npos) { std::cout << label << ": refused\n"; }
                }
            };
            refused("n-gram trees, --kv-dtype bf16p",
                    with_trees(with_copies(engine_options(artifact, 1, true, {"bf16p", KvCacheStorage::Bf16Packed, {}}, 1024),
                                           Drafter::None, companion, 4),
                               16, 0),
                    "trees need a KV storage");
            refused("n-gram trees, --max-concurrency 8",
                    with_trees(with_copies(engine_options(artifact, 8, true, {}, 1024), Drafter::None, companion, 4), 16, 0),
                    "--max-concurrency 7 or less");
            refused("DSpark trees",
                    with_trees(with_drafter(engine_options(artifact, 1, true, {}, 1024), Drafter::DSpark, companion), 0, 16),
                    "DFlash2 drafts only");
        });

        section("probe", [&] {
            testing::set_tree_probe(true);
            const auto report = [](const std::string& label, const testing::TreeProbe& b) {
                const testing::TreeProbe a = testing::tree_probes();
                const auto list = [](const auto& after, const auto& before) {
                    std::string out;
                    for (std::size_t i = 0; i < after.size(); ++i) {
                        out += (i == 0 ? "" : " ") + std::to_string(after[i] - before[i]);
                    }
                    return out;
                };
                std::cout << label << ": copy rounds rejected " << a.copy_rejected - b.copy_rejected
                          << ", another source continued " << a.copy_side_hits - b.copy_side_hits
                          << " (its index 1 / 2 / 3 / 4+: " << list(a.copy_source, b.copy_source)
                          << "), rejected by depth 0..15: " << list(a.copy_at, b.copy_at) << "; DFlash2 rounds rejected "
                          << a.neural_rejected - b.neural_rejected << ", the target among the 16 candidates "
                          << a.neural_candidate_hits - b.neural_candidate_hits
                          << " (alternate rank 0 / 1 / 2 / 3-7 / 8-15 / none: " << list(a.neural_rank, b.neural_rank)
                          << "), at the least confident draft " << a.neural_least - b.neural_least
                          << " (the target its first or second alternate " << a.neural_least_top2 - b.neural_least_top2
                          << "), rejected by depth 0..7: " << list(a.neural_at, b.neural_at) << '\n';
            };
            // A probe workload: its plain tokens, then copies alone (the policy, minimum match 12) and DFlash2 alone,
            // each giving the plain tokens.
            const auto probe = [&](const std::string& name, std::uint32_t context,
                                   const std::function<std::vector<Tokens>(infernix::Engine&, const std::string&)>& run) {
                std::vector<Tokens> plain;
                configuration(name + " plain", [&] {
                    infernix::Engine engine(engine_options(artifact, 1, true, {}, context));
                    plain = run(engine, "");
                });
                if (plain.empty()) { return; }
                std::vector<std::pair<std::string, infernix::EngineOptions>> arms;
                arms.emplace_back("copies alone",
                                  with_copies(engine_options(artifact, 1, true, {}, context), Drafter::None, companion, 12));
                if (dflash2) {
                    arms.emplace_back("dflash2 alone",
                                      with_drafter(engine_options(artifact, 1, true, {}, context), Drafter::DFlash2, companion));
                }
                for (const auto& [arm, options] : arms) {
                    const std::string label = "probe: " + name + ", " + arm;
                    configuration(label, [&] {
                        const testing::TreeProbe before = testing::tree_probes();
                        infernix::Engine engine(options);
                        const std::vector<Tokens> mine = run(engine, label);
                        for (std::size_t i = 0; i < plain.size(); ++i) {
                            check_same(label + ": prompt " + std::to_string(i), plain[i], i < mine.size() ? mine[i] : Tokens{});
                        }
                        report(label, before);
                    });
                }
            };
            probe("built-in cases", 4096, [&](infernix::Engine& engine, const std::string& label) {
                return run_cases(engine, with_versions, label);
            });
            // Raw-text prompt files (each prompt ended by a line "<<<END>>>", as infernix_decode_quality_gen's `prompts`):
            // the two-versions and single-source copy workloads of tree-verification.md's measurements.
            for (const std::string& path : probe_files()) {
                std::ifstream in(path, std::ios::binary);
                std::stringstream text;
                text << in.rdbuf();
                const std::string all = text.str(), end = "\n<<<END>>>\n";
                std::vector<std::string> prompts;
                for (std::size_t begin = 0, at = all.find(end); at != std::string::npos;
                     begin = at + end.size(), at = all.find(end, begin)) {
                    prompts.push_back(all.substr(begin, at - begin));
                }
                check(!prompts.empty(), path + ": no prompt ended by <<<END>>>");
                const std::uint32_t tokens = probe_tokens();
                probe(std::filesystem::path(path).filename().string(), 8192,
                      [&](infernix::Engine& engine, const std::string& label) {
                          std::vector<Tokens> out;
                          infernix::SpeculativeStats total;
                          for (const std::string& prompt : prompts) {
                              std::vector<infernix::TokenId> ids = engine.tokenize_text(prompt);
                              const infernix::GenerationResult r =
                                  engine.generate(engine.prepare_tokens(std::move(ids), false), greedy_raw(tokens));
                              total.rounds += r.speculative.rounds;
                              total.ngram_rounds += r.speculative.ngram_rounds;
                              total.ngram_drafted_tokens += r.speculative.ngram_drafted_tokens;
                              total.ngram_accepted_tokens += r.speculative.ngram_accepted_tokens;
                              total.drafted_tokens += r.speculative.drafted_tokens;
                              total.accepted_tokens += r.speculative.accepted_tokens;
                              out.push_back(r.generated_token_ids);
                          }
                          if (!label.empty()) {
                              std::cout << label << ": " << prompts.size() << " prompts, " << total.rounds
                                        << " rounds, n-gram " << total.ngram_rounds << " rounds, "
                                        << total.ngram_accepted_tokens << " of " << total.ngram_drafted_tokens
                                        << " copied drafts accepted; all drafts " << total.accepted_tokens << " of "
                                        << total.drafted_tokens << '\n';
                          }
                          return out;
                      });
            }
            testing::set_tree_probe(false);
        });

        if (!failures.empty()) {
            std::cerr << "FAIL: " << failures.size() << " checks failed; the first: " << failures.front() << '\n';
            return 1;
        }
        std::cout << "PASS\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "FAIL: " << error.what() << '\n';
        return 1;
    }
}
