// The Program on the real artifacts (INFERNIX_TEST_MUSE_TARGET_ARTIFACT, INFERNIX_TEST_MUSE_DFLASH2_ARTIFACT; both the same file for a drafter
// of the artifact itself).
//
// On the default route (attention-a4-residual, head-a4-residual-3), a step-constrained request draws only its steps' tokens, and its
// logits keep their bits after a pause that recomputes its prompt and what it generated, in other prompt calls, and where a prompt holds
// what it generated; they are not the reproducible route's. An INT8 history's integer attention, of prompts alone, ends the last of these.
// A request's tokens are the same drafted beside others and plain alone.
//
// On the reproducible route a request's tokens, greedy or sampled, are the same
//   - drafted and plain, through captured graphs and eager calls;
//   - alone and beside other requests, a penalized one (which verifies no draft) among them;
//   - from the root and from a cached prefix, past the sliding window, and from one short of it, whose snapshot moves the rings'
//     live rows alone, into a lane that held a longer request's;
//   - after a pause that recomputes its state on another lane;
//   - when its short prompt shared its call with others;
//   - while it copies its own text, up to 127 tokens a round: alone, beside requests that do not, paused, and without a drafter;
//   - while its rounds verify trees of drafts and of copies, side paths winning some, over histories of every kind, also under masks that
//     follow each path;
//   - beside a request that a grammar's masks, a penalty or another sampling route apart from its own;
//   - while it copies from an earlier request of its session;
//   - when its prompt's last call verifies a header (prompt-headers), kept, kept in part or refused.
// On the default route, where a header has the prompt's bits, those tokens do not depend on a pause, on the prompt's calls or on other lanes.
//
// A scoring window that goes on from the last one's beginning scores as a fresh one, whatever part of the rings that left.

#include "program_driver.h"
#include "core/device.h"
#include "runtime/engine/muse_glimmer_instance.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>
#include <vector>

namespace {
using namespace infernix;
using namespace infernix::runtime;
using namespace infernix::models::muse_glimmer;
using infernix::models::muse_glimmer::testing::Driver;
using infernix::models::muse_glimmer::testing::fitted;
using infernix::models::muse_glimmer::testing::Request;

constexpr std::uint32_t kContext = 4096, kLanes = 3;

bool failed = false;
void same(const Request& want, const Request& got, const std::string& what) {
    const auto at = static_cast<std::size_t>(std::ranges::mismatch(want.out, got.out).in1 - want.out.begin());
    if (want.out == got.out) {
        std::cout << what << ": " << got.out.size() << " tokens equal";
        if (got.rounds != 0) { std::cout << ", " << got.rounds << " rounds, " << got.accepted << " drafts accepted"; }
        std::cout << '\n';
        return;
    }
    failed = true;
    std::cerr << "FAILED: " << what << " differs from token " << at << " of " << want.out.size() << '\n';
}

} // namespace

int main(int argc, char** argv) {
    std::setvbuf(stdout, nullptr, _IONBF, 0); // a crash behind a line leaves it readable
    const char* target = std::getenv("INFERNIX_TEST_MUSE_TARGET_ARTIFACT");
    const char* draft  = std::getenv("INFERNIX_TEST_MUSE_DFLASH2_ARTIFACT");
    if (!target || !*target || !draft || !*draft) {
        std::cout << "SKIP: set INFERNIX_TEST_MUSE_TARGET_ARTIFACT and INFERNIX_TEST_MUSE_DFLASH2_ARTIFACT\n";
        return 77;
    }
    try {
        const bool controls = argc == 3 && std::string_view(argv[2]) == "--controls";
        if (argc != 2 && !controls) { throw std::invalid_argument("usage: test_program_real <fixtures directory> [--controls]"); }
        std::ifstream file(std::string(argv[1]) + "/muse_reference_top16.json");
        const auto fixture = nlohmann::json::parse(file);
        std::vector<TokenId> text;
        for (const auto& c : fixture.at("cases")) {
            const auto ids = c.at("token_ids").get<std::vector<TokenId>>();
            text.insert(text.end(), ids.begin(), ids.end());
        }
        EngineOptions options;
        options.artifact_path                     = target;
        options.max_context                       = kContext;
        options.max_concurrency                   = kLanes;
        options.prefill_chunk                     = 2048; // the widest call; the Programs it is compared with take 640
        options.kv_capacity                       = KvCapacityPolicy::explicit_capacity((kLanes + 1) * kContext);
        options.fast_paths                        = false;
        options.speculative.backend               = SpeculativeBackend::DFlash2;
        options.speculative.draft_model           = std::string_view(draft) == target ? "" : draft; // or the artifact's own
        options.speculative.ngram_draft_tokens    = kMaxCopies;
        options.speculative.ngram_archive_bytes   = 64ULL << 20;
        options.speculative.ngram_session_bytes   = 32ULL << 20;
        options.context_cache.host_capacity_bytes = 2ULL << 30;
        DeviceContext device(options.device);
        if (controls) {
            options.max_concurrency = 1;
            options.fast_paths = true;
            options.fast_path_candidates = {FastPath::PromptHeaders};
            options.kv_cache = KvCacheStorage::Int8Group64;
            // Compare the same offered header with and without CUDA
            // graphs. Dropping the header changes the verification
            // schedule after rejection on the fast route.
            std::vector<std::vector<TokenId>> proposals, answers;
            const auto headers = [&](Driver& driver, bool eager, std::uint32_t slot = 0) {
                std::size_t trial = 0;
                for (const float temperature : {0.0F, 0.7F}) {
                    for (int count : {9, 10, 12, 13, 14, 29, 30}) {
                        const auto generate = [&](std::vector<TokenId> header) {
                            Request r;
                            r.ids.assign(text.begin(), text.begin() + count);
                            r.tokens = 20;
                            r.sampling.temperature = temperature;
                            r.sampling.top_k = 20;
                            r.sampling.seed = 42;
                            r.header = std::move(header);
                            driver.start(r, slot);
                            Request* const row = &r;
                            driver.run({&row, 1});
                            return r;
                        };
                        if (eager) {
                            const auto first = generate({});
                            proposals.push_back({first.out.at(0), first.out.at(1), first.out.at(2)});
                        }
                        auto header = proposals.at(trial / 2);
                        for (const bool reject : {false, true}) {
                            if (reject) { header.back() = header.back() == 1000 ? 1001 : 1000; }
                            const auto got = generate(header);
                            if (got.first != (reject ? 3U : 4U)) { throw std::runtime_error("wrong prompt header acceptance"); }
                            if (eager) {
                                answers.push_back(got.out);
                            } else {
                                Request want;
                                want.out = answers.at(trial);
                                same(want, got, "short prompt width " + std::to_string(count + 3) +
                                                (reject ? " rejected" : " accepted"));
                            }
                            ++trial;
                        }
                    }
                }
            };
            {
                auto eager = options;
                eager.use_cuda_graph = false;
                const auto load = construct_muse_glimmer(eager, device);
                Driver driver(*load.instance->program, load.instance->frontend);
                headers(driver, true);
            }
            // Replayed prompt and answer graphs read the active lane from
            // the call words. Include a nonzero slot and a replay there.
            for (const std::uint32_t slot : {0U, 1U}) {
                options.max_concurrency = slot + 1;
                const auto controlled = construct_muse_glimmer(options, device);
                Program& program = *controlled.instance->program;
                Driver driver(program, controlled.instance->frontend);
                headers(driver, false, slot);
                for (const float temperature : {0.0F, 0.7F}) {
                    const auto run = [&](std::vector<TokenId> recipient, std::size_t draws, bool replay) {
                        Request r;
                        r.ids.assign(text.begin(), text.begin() + 253);
                        r.tokens = 36;
                        r.sampling.temperature = temperature;
                        r.sampling.top_k = 20;
                        r.sampling.top_p = 0.95F;
                        r.sampling.seed = 42;
                        r.recipient = std::move(recipient);
                        driver.start(r, slot);
                        const std::array<TokenId, 3> close{kEndMessage, kMessageStart, 140680}; // assistant
                        program.append_forced_tokens({&r.sequence, 1}, close, close.size(), {});
                        r.out.insert(r.out.end(), close.begin(), close.end());
                        Request* const row = &r;
                        driver.round({&row, 1});
                        if (draws && r.out.size() != 4 + draws) { throw std::runtime_error("wrong recipient acceptance"); }
                        if (replay) { driver.replay(r, slot); }
                        driver.run({&row, 1});
                        return r;
                    };
                    const auto want = run({}, 0, false);
                    for (std::size_t matched : {0, 1, 2}) {
                        std::vector<TokenId> proposal{want.out.at(4), want.out.at(5)};
                        if (matched < 2) { proposal[matched] = proposal[matched] == 1000 ? 1001 : 1000; }
                        for (bool replay : {false, true}) {
                            same(want, run(proposal, matched + 1, replay), replay ? "replayed recipient" : "recipient");
                        }
                    }
                }
            }
            return failed ? 1 : 0;
        }
        auto load        = construct_muse_glimmer(options, device);
        Program& drafted = *load.instance->program;
        const auto& frontend = load.instance->frontend;
        const bool eight_bit = load.instance->trunk.weights() == WeightPrecision::Q8G128; // whose default route has no 4-bit terms

        // Three prompts: short, past one page, and past the ring's window; greedy, sampled, and sampled with a penalty.
        const auto request = [&](std::size_t offset, std::size_t length, std::uint32_t tokens, int kind) {
            Request r;
            r.ids.push_back(200000); // BOS
            while (r.ids.size() < length) { r.ids.push_back(text[(offset + r.ids.size()) % text.size()]); }
            r.tokens = tokens;
            r.sampling.temperature = kind == 0 ? 0.0F : 1.0F;
            if (kind != 0) {
                r.sampling.top_k = 64;
                r.sampling.top_p = 0.95F;
                r.sampling.seed  = 20261219 + offset;
            }
            if (kind == 2) { r.sampling.presence_penalty = 0.5F; }
            return r;
        };
        const std::vector<Request> requests{request(0, 2600, 96, 0), request(311, 90, 120, 1), request(97, 700, 70, 2)};
        // A prompt whose end repeats its beginning: the model goes on with the text that followed there.
        const auto repeating = [&](int kind) {
            Request r = request(0, 400, 240, kind); // more than three rounds can copy
            r.ids.insert(r.ids.end(), text.begin() + 1, text.begin() + 161);
            return r;
        };
        std::vector<Request> copying{repeating(0), repeating(1)};

        {
            Request steps = request(0, 900, 40, 0);
            for (std::uint32_t i = 0; i < steps.tokens; ++i) { // two tokens a step, distinct
                const TokenId one = text.at(200 + i), other = text.at(400 + i);
                steps.constraint.steps.push_back({one, other == one ? one + 1 : other});
            }
            steps.constraint.capture_logits = true;
            constexpr int kMade = 25;
            std::uint32_t mlp_terms = 0, reply_terms = 0; // --a8-activations and --a16-activations, of the NVFP4 weights; reply-mlp-a4-residual
            bool bf16_replies = false; // reply-mlp-bf16
            const auto generate = [&](bool terms, std::uint32_t chunk, int pause, KvCacheStorage kv = KvCacheStorage::BFloat16, bool integers = false,
                                      const Request* made = nullptr) {
                ProgramSpec spec{.lanes = 2, .context = kContext, .chunk = chunk, .terms = terms, .head_terms = terms, .int8_scores = integers, .pv8 = integers, .kv = kv};
                spec.a8    = eight_bit && !terms; // the 8-bit weights' other route: --a8-activations
                spec.mlp_terms = mlp_terms, spec.reply_terms = reply_terms, spec.bf16_replies = bf16_replies;
                spec.pages = minimum_pages(spec) * 2;
                Program program(load.instance->trunk, plan_program(fitted(load.instance->trunk, spec)), device);
                if (program.memory_summary().kv_cache != kv) { throw std::runtime_error("the memory summary names another KV format"); }
                Driver driver(program, frontend);
                Request r = steps;
                if (made != nullptr) { // goes on from the first kMade tokens that one generated, as its prompt's
                    r.ids.insert(r.ids.end(), made->out.begin(), made->out.begin() + kMade);
                    r.constraint.steps.erase(r.constraint.steps.begin(), r.constraint.steps.begin() + kMade);
                    r.tokens -= kMade;
                }
                driver.start(r, 0);
                Request* const row = &r;
                for (int n = 0; n < pause; ++n) { driver.round({&row, 1}); }
                if (pause != 0) { driver.replay(r, 1); }
                driver.run({&row, 1});
                return r;
            };
            const Request whole = generate(true, 640, 0), paused = generate(true, 640, 25), cut = generate(true, 77, 0),
                          exact = generate(false, 640, 0);
            const Request coded = generate(true, 640, 0, KvCacheStorage::Int8Group64), // an INT8-G64 history
                          coded_paused = generate(true, 77, 25, KvCacheStorage::Int8Group64),
                          summed = generate(true, 640, 0, KvCacheStorage::Int8Group64, true), // on integer tensor cores
                          summed_paused = generate(true, 77, 25, KvCacheStorage::Int8Group64, true);
            for (const Request* r : {&whole, &paused, &cut, &exact, &coded, &coded_paused, &summed, &summed_paused}) {
                if (r->draws.size() != steps.tokens) { throw std::runtime_error("a constrained request lost its draws"); }
            }
            if (exact.draws[0].logits == whole.draws[0].logits) { throw std::runtime_error("the 4-bit terms, or --a8-activations, did not run"); }
            if (eight_bit) {
                const Request again = generate(false, 77, 25);
                for (std::size_t i = 0; i < steps.tokens; ++i) {
                    if (exact.draws[i].logits != again.draws[i].logits) { throw std::runtime_error("8-bit activations: other logits after a pause or in other prompt calls"); }
                }
            }
            if (coded.draws[0].logits == whole.draws[0].logits) { throw std::runtime_error("the INT8 history did not run"); }
            if (summed.draws[0].logits == coded.draws[0].logits) { throw std::runtime_error("prompt-int8-scores and prompt-pv8 did not run"); }
            std::size_t legal = 0, equal = 0, coded_equal = 0;
            for (std::size_t i = 0; i < steps.tokens; ++i) {
                const auto& allowed = steps.constraint.steps[i];
                legal += std::ranges::find(allowed, whole.out[i]) != allowed.end() && whole.draws[i].token == whole.out[i] ? 1U : 0U;
                equal += whole.draws[i].logits.size() == kTargetVocabSize && whole.draws[i].logits == paused.draws[i].logits &&
                                 whole.draws[i].logits == cut.draws[i].logits ? 1U : 0U;
                coded_equal += coded.draws[i].logits == coded_paused.draws[i].logits &&
                                       summed.draws[i].logits == summed_paused.draws[i].logits ? 1U : 0U;
            }
            std::cout << "steps: " << legal << " of " << steps.tokens << " draws legal, " << equal
                      << " with the same logits after a pause and in other prompt calls, " << coded_equal << " with INT8 keys and values\n";
            { // A cached answer holds the bits its tokens have in a prompt, and so changes nothing, but where prompts sum in integers.
                const auto goes_on = [&](const Request& made, KvCacheStorage kv, bool integers) {
                    const Request r   = generate(true, 640, 0, kv, integers, &made);
                    std::size_t found = 0;
                    for (std::size_t i = 0; i < r.draws.size(); ++i) { found += r.draws[i].logits == made.draws[kMade + i].logits ? 1U : 0U; }
                    return found;
                };
                const std::size_t all = steps.tokens - kMade, plain_rows = goes_on(whole, KvCacheStorage::BFloat16, false),
                                  coded_rows = goes_on(coded, KvCacheStorage::Int8Group64, false), summed_rows = goes_on(summed, KvCacheStorage::Int8Group64, true);
                std::cout << "generated tokens in a prompt: of " << all << " draws after them the same logits in " << plain_rows << ", with INT8 keys and values "
                          << coded_rows << ", with prompts summed in integers " << summed_rows << '\n';
                if (plain_rows != all || coded_rows != all) { throw std::runtime_error("generated tokens have other bits in a prompt"); }
                if (summed_rows == all) { throw std::runtime_error("the comparison does not see a prompt's integer attention"); }
            }
            // Replies with other activations than prompts, wherever these are computed; a prompt that repeats a reply has other bits. The default: a prompt's 4-bit MLP
            // and two terms in replies. --a16-activations: three terms, in the replies' attention projections too, and BF16 values in their MLP.
            for (const bool values : {false, true}) {
                if (eight_bit) { break; }
                mlp_terms = reply_terms = values ? 3 : 0;
                const Request same_as_prompts = generate(true, 640, 0);
                reply_terms = values ? 3 : 2, bf16_replies = values; // the attention projections' terms
                const Request finer = generate(true, 640, 0), again = generate(true, 77, 25), after = generate(true, 640, 0, KvCacheStorage::BFloat16, false, &finer);
                mlp_terms = reply_terms = 0, bf16_replies = false;
                std::size_t same = 0, repeated = 0, prompts = 0;
                for (std::size_t i = 0; i < steps.tokens; ++i) {
                    same += finer.draws.at(i).logits == again.draws.at(i).logits ? 1U : 0U;
                    prompts += finer.draws[i].logits == same_as_prompts.draws[i].logits ? 1U : 0U;
                }
                for (std::size_t i = 0; i < after.draws.size(); ++i) { repeated += after.draws[i].logits == finer.draws[kMade + i].logits ? 1U : 0U; }
                std::cout << "replies alone " << (values ? "with BF16 activations: " : "in two terms: ") << same << " of " << steps.tokens << " draws alike after a pause and in other prompt calls, "
                          << prompts << " as with the prompts' activations, " << repeated << " of " << steps.tokens - kMade << " after the reply in a prompt\n";
                if (same != steps.tokens) { throw std::runtime_error("a reply's activations depend on the call"); }
                if (prompts != 1 || finer.draws[0].logits != same_as_prompts.draws[0].logits) { throw std::runtime_error("the prompt's own draw, and no other, has the prompts' activations"); }
                if (repeated == steps.tokens - kMade) { throw std::runtime_error("the comparison does not see a prompt's activations"); }
            }
            // More than the release's 4 bits in every call. Nothing else changes a bit of three terms; two run on tiles of their own in replies, which sum in another
            // order, so a reply that a prompt repeats need not keep its bits.
            for (mlp_terms = eight_bit ? 0U : 2U; mlp_terms != 0;) {
                reply_terms = mlp_terms;
                const Request finer = generate(true, 640, 0), again = generate(true, 77, 25), after = generate(true, 640, 0, KvCacheStorage::BFloat16, false, &finer);
                std::size_t same = 0, cached = 0;
                for (std::size_t i = 0; i < steps.tokens; ++i) { same += finer.draws.at(i).logits == again.draws.at(i).logits ? 1U : 0U; }
                for (std::size_t i = 0; i < after.draws.size(); ++i) { cached += after.draws[i].logits == finer.draws[kMade + i].logits ? 1U : 0U; }
                std::cout << "the MLP in " << mlp_terms << " terms: " << same << " of " << steps.tokens << " draws alike after a pause and in other calls, " << cached << " of "
                          << steps.tokens - kMade << " after a cached reply\n";
                if (same != steps.tokens || (mlp_terms == 3 && cached != steps.tokens - kMade)) { throw std::runtime_error("the MLP's terms depend on the call"); }
                if (finer.draws[0].logits == whole.draws[0].logits || finer.draws[1].logits == whole.draws[1].logits) { throw std::runtime_error("the MLP's terms did not run"); }
                mlp_terms = mlp_terms == 2 ? 3 : 0;
            }
            reply_terms = 0;
            { // The same steps recorded on the device, with tokens observed, against the host's records of the same logits.
                ProgramSpec spec{.lanes = 2, .context = kContext, .chunk = 640, .terms = true, .head_terms = true};
                spec.pages = minimum_pages(spec) * 2;
                Program program(load.instance->trunk, plan_program(fitted(load.instance->trunk, spec)), device);
                Driver driver(program, frontend);
                Request host = steps;
                for (std::uint32_t i = 0; i < steps.tokens; ++i) { host.constraint.observe.push_back({text.at(200 + i), 7, static_cast<TokenId>(kTargetVocabSize) - 1}); }
                Request on_device                   = host;
                on_device.constraint.capture_logits = false;
                double worst                        = 0;
                for (Request* r : {&host, &on_device}) {
                    driver.start(*r, 1);
                    driver.run({&r, 1});
                }
                bool agree = host.out == on_device.out && on_device.draws.size() == steps.tokens;
                for (std::size_t i = 0; agree && i < steps.tokens; ++i) {
                    const auto &a = host.draws[i], &b = on_device.draws[i];
                    agree = b.logits.empty() && a.token == b.token && a.probabilities.size() == b.probabilities.size() && a.observed_logprobs.size() == b.observed_logprobs.size();
                    for (std::size_t k = 0; agree && k < a.probabilities.size(); ++k) { worst = std::max(worst, std::abs(double{a.probabilities[k]} - b.probabilities[k])); }
                    for (std::size_t k = 0; agree && k < a.observed_logprobs.size(); ++k) { worst = std::max(worst, std::abs(double{a.observed_logprobs[k]} - b.observed_logprobs[k])); }
                    worst = std::max({worst, std::abs(double{a.log_mass} - b.log_mass), std::abs(double{a.top_logprob} - b.top_logprob)});
                }
                std::cout << "steps on the device: largest difference from the host's records " << worst << '\n';
                if (!agree || !(worst < 1e-4)) { throw std::runtime_error("a step's record on the device differs from the host's"); }
            }
            { // A readout, on the device, against FP64 log-probabilities of the logits the same prompt call gave above.
                ProgramSpec spec{.lanes = 2, .context = kContext, .chunk = 640, .terms = true, .head_terms = true};
                spec.pages = minimum_pages(spec) * 2;
                Program program(load.instance->trunk, plan_program(fitted(load.instance->trunk, spec)), device);
                Driver driver(program, frontend);
                Request asked        = request(0, 900, 1, 0);
                const auto& logits   = whole.draws[0].logits;
                const auto top       = std::ranges::max_element(logits);
                asked.readout_tokens = {steps.constraint.steps[0][0], static_cast<TokenId>(top - logits.begin()), 0, static_cast<TokenId>(kTargetVocabSize) - 1};
                driver.start(asked, 1);
                Request* const row = &asked;
                driver.run({&row, 1});
                if (!asked.readout || asked.readout->logprobs.size() != asked.readout_tokens.size()) { throw std::runtime_error("no readout"); }
                double sum = 0, worst = 0;
                for (const float v : logits) { sum += std::exp(static_cast<double>(v) - *top); }
                const auto error = [&](float got, float logit) { worst = std::max(worst, std::abs(got - (static_cast<double>(logit) - *top - std::log(sum)))); };
                error(asked.readout->top_logprob, *top);
                for (std::size_t i = 0; i < asked.readout_tokens.size(); ++i) { error(asked.readout->logprobs[i], logits[static_cast<std::size_t>(asked.readout_tokens[i])]); }
                std::cout << "readout: largest error " << worst << '\n';
                if (!(worst < 1e-4) || asked.readout->top_token != asked.readout_tokens[1]) { throw std::runtime_error("a readout differs from its logits"); }
            }
            if (legal != steps.tokens || equal != steps.tokens || coded_equal != steps.tokens) {
                std::cerr << "FAILED: a constrained request's draws, or its logits after a pause or in other calls\n";
                failed = true;
            }
        }
        { // Scoring windows that share a beginning give what each gives after an unrelated window.
            for (const KvCacheStorage kv : {KvCacheStorage::Int8Group64, KvCacheStorage::BFloat16}) {
                ProgramSpec spec{.lanes = 1, .context = kContext, .chunk = 640, .score_rows = 64, .terms = true, .head_terms = true, .kv = kv};
                spec.pages = minimum_pages(spec);
                Program program(load.instance->trunk, plan_program(fitted(load.instance->trunk, spec)), device);
                const auto window = [&](std::size_t shared, std::size_t tail, std::size_t salt) {
                    std::vector<TokenId> ids{200000}; // BOS
                    while (ids.size() < shared) { ids.push_back(text[ids.size() % text.size()]); }
                    for (std::size_t i = 0; i < tail; ++i) { ids.push_back(text[(salt * 617 + 13 * i + 1) % text.size()]); }
                    return ids;
                };
                const auto score = [&](const std::vector<TokenId>& ids, std::uint32_t scored) {
                    ScoreOptions wanted;
                    wanted.logits_positions     = {0};
                    if (scored > 1) { wanted.logits_positions.push_back(scored - 1); }
                    wanted.prompt_hidden_states = true;
                    wanted.top_k                = 4;
                    const auto began            = std::chrono::steady_clock::now();
                    auto result                 = program.causal_score(frontend.prepare_tokens(ids), static_cast<std::uint32_t>(ids.size()) - scored, wanted);
                    return std::pair{std::move(result), std::chrono::duration<double>(std::chrono::steady_clock::now() - began).count()};
                };
                const auto equal = [&](const ScoreResult& a, const ScoreResult& b, const std::string& what) {
                    if (a.logits != b.logits || a.logprobs != b.logprobs || a.hidden_states != b.hidden_states || a.top_ids != b.top_ids || a.top_logprobs != b.top_logprobs) {
                        throw std::runtime_error("scoring: " + what + " differs from a fresh window");
                    }
                };
                struct Case {
                    std::vector<TokenId> ids;
                    std::uint32_t scored;
                    ScoreResult fresh;
                    const char* name;
                };
                // Past the ring, with ends that leave it whole and ends that do not; inside the window; a target inside the shared part; whole again.
                std::vector<Case> cases;
                const auto add = [&](std::vector<TokenId> ids, std::uint32_t scored, const char* name) {
                    (void)score(window(1, 40, 9 + cases.size()), 4);
                    auto fresh = score(ids, scored);
                    std::cout << "scoring " << ids.size() << " tokens: " << fresh.second * 1e3 << " ms\n";
                    cases.push_back({std::move(ids), scored, std::move(fresh.first), name});
                };
                add(window(3500, 20, 1), 8, "the first");
                add(window(3500, 20, 2), 8, "a short end");
                add(window(3500, 500, 3), 200, "a long end");
                add(window(3500, 300, 4), 4, "another long end");
                add(window(3500, 20, 5), 600, "a target inside the shared part");
                add(window(1100, 700, 6), 4, "a shorter beginning");
                add(window(3500, 500, 7), 8, "a long end again");
                add(window(3500, 500, 7), 8, "the same window");
                (void)score(window(1, 40, 3), 4);
                double shared = 0;
                for (int pass = 0; pass < 2; ++pass) {
                    for (const Case& c : cases) {
                        const auto [got, seconds] = score(c.ids, c.scored);
                        equal(c.fresh, got, c.name);
                        std::cout << "  " << c.name << ": " << seconds * 1e3 << " ms\n";
                        shared = seconds; // the last: a repeated window
                    }
                }
                (void)score(window(1, 40, 3), 4);
                const double whole = score(cases.back().ids, cases.back().scored).second;
                if (!(shared < 0.6 * whole)) { throw std::runtime_error("scoring computed a shared beginning again"); }
                // Beginnings of one text, each window's own end the next one's cut: shorter by less than the rings' spare rows every
                // time, longer again, past a snapshot, and all within the rings.
                const auto text_of = window(kContext, 0, 1);
                for (const std::vector<std::uint32_t>& lengths : {std::vector<std::uint32_t>{4096, 4033, 3970, 3907, 4029, 4096, 4033},
                                                                  std::vector<std::uint32_t>{4096, 4033, 4032, 3969, 2500, 2440, 2380, 4096},
                                                                  std::vector<std::uint32_t>{kTargetRingSlots, 1500, 2050, 700, kTargetRingSlots + 1, 2049, 1985}}) {
                    const auto beginning = [&](std::uint32_t length) { return std::vector<TokenId>(text_of.begin(), text_of.begin() + length); };
                    std::vector<ScoreResult> fresh;
                    for (const std::uint32_t length : lengths) {
                        (void)score(window(1, 40, 3), 4);
                        fresh.push_back(score(beginning(length), 1).first);
                    }
                    (void)score(window(1, 40, 3), 4);
                    for (std::size_t i = 0; i < lengths.size(); ++i) {
                        equal(fresh[i], score(beginning(lengths[i]), 1).first,
                              "window " + std::to_string(i) + " of beginnings from " + std::to_string(lengths[0]) + ", " + std::to_string(lengths[i]) + " tokens,");
                    }
                }
            }
        }
        std::vector<Request> plain = requests, uncopied = copying;
        {
            ProgramSpec spec{.lanes = 1, .context = kContext, .chunk = 640};
            spec.pages = minimum_pages(spec);
            Program eager(load.instance->trunk, plan_program(fitted(load.instance->trunk, spec)), device);
            Driver driver(eager, frontend);
            for (Request& r : plain) {
                driver.start(r, 0);
                Request* const row = &r;
                driver.run({&row, 1});
            }
            for (Request& r : uncopied) {
                driver.start(r, 0);
                Request* const row = &r;
                driver.run({&row, 1});
            }
        }
        // `want` as its prompt's last call verifies the first tokens of its reply: all of them, one and then others, or none.
        const auto headed = [&](const Request& want, std::size_t right) {
            Request r = want;
            r.header  = {want.out.at(0), want.out.at(1), want.out.at(2)};
            for (std::size_t i = right; i < r.header.size(); ++i) { r.header[i] = r.header[i] == 1000 ? 1001 : 1000; }
            r.out.clear();
            return r;
        };
        const auto kept = [&](const Request& got, std::size_t right) {
            if (got.first != right + 1) { throw std::runtime_error("a prompt's last call gave " + std::to_string(got.first) + " tokens with " + std::to_string(right) + " of its header right"); }
        };
        {
            Request masked = request(500, 200, 60, 1);
            masked.ruled   = true;
            for (const std::uint32_t chunk : {640U, 650U, 77U}) { // the first prompt is four calls of 650: the header takes a fifth
                ProgramSpec spec{.lanes = 1, .context = kContext, .chunk = chunk, .header = kMostReplyHeader};
                spec.pages = minimum_pages(spec);
                Program program(load.instance->trunk, plan_program(fitted(load.instance->trunk, spec)), device);
                Driver driver(program, frontend);
                const auto run = [&](Request r) {
                    Request* const row = &r;
                    driver.start(r, 0);
                    driver.run({&row, 1});
                    return r;
                };
                if (masked.out.empty()) { masked = run(masked); }
                const std::array<const Request*, 3> wants{&plain[0], &plain[1], &masked};
                const char* const what[] = {"greedy", "sampled", "under masks"};
                for (std::size_t i = 0; i < wants.size(); ++i) {
                    for (const std::size_t right : {3, 1, 0}) {
                        const Request got = run(headed(*wants[i], right));
                        kept(got, right);
                        same(*wants[i], got, std::string(what[i]) + ", with " + std::to_string(right) + " of 3 header tokens right in calls of " + std::to_string(chunk));
                    }
                }
                const Request penalised = run(headed(plain[2], 3)); // whose draws depend on the ones before: no header
                kept(penalised, 0);
                same(plain[2], penalised, "penalised, a header offered");
            }
        }
        // The default route's arithmetic: other bits in a prompt than in a reply. The header's stay the prompt's however the request runs.
        if (!eight_bit) {
            const auto generate = [&](const Request& of, std::uint32_t header, std::uint32_t chunk, int pause) {
                ProgramSpec spec{.lanes = 2, .context = kContext, .chunk = chunk, .header = header, .terms = true, .head_terms = true, .int8_scores = true, .pv8 = true, .kv = KvCacheStorage::Int8Group64};
                spec.reply_terms = 2;
                spec.pages       = minimum_pages(spec) * 2;
                Program program(load.instance->trunk, plan_program(fitted(load.instance->trunk, spec)), device);
                Driver driver(program, frontend);
                Request r          = of;
                Request* const row = &r;
                driver.start(r, 0);
                for (int n = 0; n < pause; ++n) { driver.round({&row, 1}); }
                if (pause >= 0) { driver.replay(r, 1); }
                driver.run({&row, 1});
                return r;
            };
            for (std::size_t i = 0; i < 4; ++i) {
                const Request first = generate(request(100 * i, 300 + 250 * i, 240, 1), 0, 640, -1);
                const Request of    = headed(first, 3);
                const Request whole = generate(of, kMostReplyHeader, 640, -1);
                kept(whole, 3);
                same(whole, generate(of, kMostReplyHeader, 77, -1), "a header on the default route, in other prompt calls");
                same(whole, generate(of, kMostReplyHeader, 640, 0), "a header on the default route, paused at once");
                same(whole, generate(of, kMostReplyHeader, 77, 9), "a header on the default route, paused later");
            }
        }
        const char* const copiers[] = {"copying greedily", "copying, sampled"};
        const auto copied = [&](const Request& want, const Request& got, const std::string& what) {
            same(want, got, what);
            std::cout << "  " << got.copies << " rounds verified a copy, " << got.copied << " copied tokens accepted\n";
        };
        {
            ProgramSpec spec{.lanes = 2, .context = kContext, .chunk = 640, .copies = kMaxCopies};
            spec.pages = minimum_pages(spec) * 2;
            Program alone(load.instance->trunk, plan_program(fitted(load.instance->trunk, spec)), device); // copies without a drafter
            Driver driver(alone, frontend);
            std::vector<Request> both = copying;
            std::vector<Request*> rows{&both[0], &both[1]};
            for (std::uint32_t i = 0; i < 2; ++i) { driver.start(both[i], i); }
            driver.run(rows);
            for (std::size_t i = 0; i < 2; ++i) { copied(uncopied[i], both[i], std::string(copiers[i]) + ", without a drafter"); }
            if (both[0].copied < 40) { throw std::runtime_error("the repeated text was not copied"); }
        }
        Driver driver(drafted, frontend);
        for (std::size_t i = 0; i < copying.size(); ++i) {
            Request r = copying[i];
            driver.start(r, 0);
            Request* const row = &r;
            for (int n = 0; n < 3; ++n) { driver.round({&row, 1}); }
            driver.replay(r, 1); // its index starts again
            driver.run({&row, 1});
            copied(uncopied[i], r, std::string(copiers[i]) + ", beside the drafter, paused and recomputed");
            if (i == 0 && r.copies == 0) { throw std::runtime_error("no copy was verified beside the drafter"); }
        }
        {
            std::vector<Request> mixed{copying[0], requests[1], requests[2]};
            std::vector<Request*> rows;
            for (std::size_t i = 0; i < mixed.size(); ++i) {
                driver.start(mixed[i], static_cast<std::uint32_t>(i));
                rows.push_back(&mixed[i]);
            }
            driver.run(rows);
            copied(uncopied[0], mixed[0], "copying greedily, beside others");
            same(plain[1], mixed[1], "sampled, beside a copying request");
            same(plain[2], mixed[2], "penalized, beside a copying request");
        }
        { // Trees. Two earlier places went on differently from the prompt's last words.
            const auto branching = [&](int kind) {
                Request r       = request(0, 1, 200, kind);
                const auto part = [&](std::size_t from, std::size_t count) {
                    for (std::size_t i = 0; i < count; ++i) { r.ids.push_back(text.at(from + i)); }
                };
                part(1, 160), part(500, 90), part(101, 60), part(330, 90), part(101, 60);
                return r;
            };
            const std::vector<Request> cases{requests[0], requests[1], copying[0], branching(0), branching(1)};
            std::uint64_t trees = 0, sides = 0;
            drafted.force_trees(8);
            for (std::size_t i = 0; i < cases.size(); ++i) {
                Request r = cases[i], chain = cases[i];
                Request* row = &r;
                driver.start(r, static_cast<std::uint32_t>(i % kLanes));
                driver.run({&row, 1});
                if (i < 3) {
                    chain.out = i < 2 ? plain[i].out : uncopied[0].out;
                } else {
                    ProgramSpec spec{.lanes = 1, .context = kContext, .chunk = 640};
                    spec.pages = minimum_pages(spec);
                    Program eager(load.instance->trunk, plan_program(fitted(load.instance->trunk, spec)), device);
                    Driver alone(eager, frontend);
                    row = &chain;
                    alone.start(chain, 0);
                    alone.run({&row, 1});
                }
                same(chain, r, "trees, case " + std::to_string(i));
                std::cout << "  " << r.trees << " trees of drafts (" << r.sides << " won by a side path), " << r.copy_trees << " of copies ("
                          << r.copy_sides << ")\n";
                trees += r.trees, sides += r.sides;
            }
            if (trees == 0 || sides == 0) { throw std::runtime_error("no tree was verified, or no side path won"); }
            // The same under masks that follow the path (a grammar's): greedy and drawn, alone and beside a request without any.
            trees = sides = 0;
            for (const std::size_t i : {0, 1, 4}) {
                Request serial = cases[i], tree = cases[i];
                serial.ruled = tree.ruled = true;
                {
                    ProgramSpec spec{.lanes = 1, .context = kContext, .chunk = 640};
                    spec.pages = minimum_pages(spec);
                    Program eager(load.instance->trunk, plan_program(fitted(load.instance->trunk, spec)), device);
                    Driver alone(eager, frontend);
                    Request* const row = &serial;
                    alone.start(serial, 0);
                    alone.run({&row, 1});
                }
                Request beside = tree, other = requests[1 - i % 2];
                Request* const row = &tree;
                driver.start(tree, 1);
                driver.run({&row, 1});
                same(serial, tree, "trees under masks, case " + std::to_string(i));
                std::vector<Request*> rows{&beside, &other};
                driver.start(beside, 0), driver.start(other, 2);
                driver.run(rows);
                same(serial, beside, "trees under masks beside another, case " + std::to_string(i));
                same(plain[1 - i % 2], other, "trees under masks, the other");
                if (serial.out == plain[i == 1 ? 1 : 0].out) { throw std::runtime_error("the masks changed nothing"); }
                trees += tree.trees, sides += tree.sides;
                std::cout << "  " << tree.trees << " trees of drafts (" << tree.sides << " won by a side path)\n";
            }
            if (trees == 0 || sides == 0) { throw std::runtime_error("no tree was verified under masks, or no side path won"); }
            drafted.force_trees(0);
            // Trees of copies alone, over each kind of row a settled path moves.
            for (const KvCacheStorage kv : {KvCacheStorage::BFloat16, KvCacheStorage::Int8Group64, KvCacheStorage::Q4KeyVq2Value, KvCacheStorage::Bf16Packed}) {
                Request outputs[2];
                for (const bool tree : {false, true}) {
                    ProgramSpec spec{.lanes = 2, .context = kContext, .chunk = 640, .copies = tree ? kMaxCopies : 0U, .kv = kv};
                    spec.pages = minimum_pages(spec) * 2;
                    Program coded(load.instance->trunk, plan_program(fitted(load.instance->trunk, spec)), device);
                    if (tree) { coded.force_trees(16); }
                    Driver alone(coded, frontend);
                    Request& r         = outputs[tree ? 1 : 0] = branching(0);
                    Request* const row = &r;
                    alone.start(r, 1);
                    alone.run({&row, 1});
                }
                same(outputs[0], outputs[1], "trees of copies");
                std::cout << "  " << outputs[1].copy_trees << " trees of copies (" << outputs[1].copy_sides << " won by a side path)\n";
                if (outputs[1].copy_trees == 0) { throw std::runtime_error("no tree of copies was verified"); }
            }
        }
        { // The archive: a question asked again copies the session's first answer. No drafter: it predicts much of it without a copy.
            ProgramSpec spec{.lanes = 2, .context = kContext, .chunk = 640, .copies = kMaxCopies};
            spec.pages = minimum_pages(spec) * 2;
            Program copies(load.instance->trunk, plan_program(fitted(load.instance->trunk, spec)), device);
            Driver copier(copies, frontend);
            runtime::speculative::NgramArchive archive({.session_bytes = 32ULL << 20, .total_bytes = 64ULL << 20});
            Request first = request(0, 161, 120, 0), second = first;
            Request* row  = &first;
            copier.start(first, 0, false, &archive);
            copier.run({&row, 1});
            if (!copier.archived || !archive.publish(std::move(copier.archived), first.out, 0)) { throw std::runtime_error("the session kept nothing"); }
            row = &second;
            copier.start(second, 1, false, &archive);
            copier.run({&row, 1});
            copied(first, second, "copying the session's first answer");
            std::cout << "  " << second.recalled << " of them from the archive\n";
            if (second.recalled == 0 || first.recalled != 0) { throw std::runtime_error("the archive's copies"); }
        }
        const char* const names[] = {"greedy", "sampled", "penalized"};
        std::array<std::uint64_t, 3> accepted{}; // alone
        for (std::size_t i = 0; i < requests.size(); ++i) {
            Request r = requests[i];
            driver.start(r, static_cast<std::uint32_t>(i));
            Request* const row = &r;
            driver.run({&row, 1});
            same(plain[i], r, std::string(names[i]) + ", drafted alone");
            accepted[i] = r.accepted;
            if (i < 2 && (r.rounds == 0 || r.accepted == 0)) { throw std::runtime_error("no draft was verified and accepted"); }
            if (i == 2 && (r.rounds == 0 || r.accepted == 0)) { throw std::runtime_error("a penalized request verified no draft"); }
        }
        { // Penalties whose counts change within a round: text that repeats itself, with both, with a negative one, drawn and greedy.
            for (const int kind : {0, 1, 2, 3}) {
                Request serial = copying[kind & 1];
                serial.sampling.presence_penalty  = kind < 2 ? 0.6F : -0.2F;
                serial.sampling.frequency_penalty = kind < 2 ? 0.35F : 0.0F;
                Request paused = serial, beside = serial, other = requests[0];
                {
                    ProgramSpec spec{.lanes = 1, .context = kContext, .chunk = 640};
                    spec.pages = minimum_pages(spec);
                    Program eager(load.instance->trunk, plan_program(fitted(load.instance->trunk, spec)), device);
                    Driver alone(eager, frontend);
                    Request* const row = &serial;
                    alone.start(serial, 0);
                    alone.run({&row, 1});
                }
                drafted.force_trees(kind == 2 ? 16 : 0);
                Request* const row = &paused;
                driver.start(paused, 0);
                for (int n = 0; n < 3; ++n) { driver.round({&row, 1}); }
                driver.replay(paused, 1);
                driver.run({&row, 1});
                drafted.force_trees(0);
                const std::string what = "penalties, case " + std::to_string(kind);
                same(serial, paused, what + ", paused and recomputed");
                std::vector<Request*> rows{&beside, &other};
                driver.start(beside, 1), driver.start(other, 0);
                driver.run(rows);
                same(serial, beside, what + ", beside another");
                same(plain[0], other, what + ", the other");
                std::cout << "  " << beside.rounds << " rounds with drafts, " << beside.accepted << " accepted\n";
                if (beside.rounds == 0) { throw std::runtime_error("a penalized request verified no draft"); }
            }
        }
        {
            std::vector<Request> together = requests;
            std::vector<Request*> rows;
            for (std::size_t i = 0; i < together.size(); ++i) { // each starts while the ones before it decode
                driver.start(together[i], static_cast<std::uint32_t>(kLanes - 1 - i));
                rows.push_back(&together[i]);
                driver.round(rows);
            }
            driver.run(rows);
            for (std::size_t i = 0; i < together.size(); ++i) { same(plain[i], together[i], std::string(names[i]) + ", together"); }
        }
        { // The drafter's batch holds the second and third rows alone: drafts given to another row would not be accepted.
            std::vector<Request> behind = requests;
            std::vector<Request*> rows{&behind[2], &behind[0], &behind[1]};
            for (std::size_t i = 0; i < rows.size(); ++i) { driver.start(*rows[i], static_cast<std::uint32_t>(i)); }
            driver.run(rows);
            for (std::size_t i = 0; i < behind.size(); ++i) {
                same(plain[i], behind[i], std::string(names[i]) + ", behind a row without drafts");
                if (behind[i].accepted * 2 < accepted[i]) { throw std::runtime_error("a row behind one without drafts lost its own"); }
            }
        }
        { // Lanes that take different numbers of rows of one call: every round a wide tree call, whatever it promises.
            std::vector<Request> split = requests;
            split.push_back(copying[0]), split.push_back(copying[1]);
            const std::uint64_t before = drafted.tree_rounds();
            drafted.force_trees(32);
            for (std::size_t from : {std::size_t{0}, std::size_t{2}}) { // requests 0 to 2, then 2 to 4
                std::vector<Request*> rows;
                if (from == 2) { split[2] = requests[2]; }
                for (std::size_t i = from; i < from + kLanes; ++i) {
                    driver.start(split[i], static_cast<std::uint32_t>((2 * i + 1) % kLanes));
                    rows.push_back(&split[i]);
                    driver.round(rows);
                }
                driver.replay(*rows[1], static_cast<std::uint32_t>((2 * (from + 1) + 1) % kLanes)); // paused and recomputed between two of them
                driver.run(rows);
                for (std::size_t i = from; i < from + kLanes; ++i) {
                    if (i < 3) {
                        same(plain[i], split[i], std::string(names[i]) + ", in wide rounds");
                        if (split[i].accepted * 2 < accepted[i]) { throw std::runtime_error("a wide round lost a lane's drafts"); }
                    } else {
                        Request alone = copying[i - 3];
                        Request* const row = &alone;
                        driver.start(alone, 0);
                        driver.run({&row, 1});
                        same(alone, split[i], "repeating text, in wide rounds");
                    }
                }
            }
            drafted.force_trees(0);
            std::cout << "  " << drafted.tree_rounds() - before << " tree calls\n";
            if (drafted.tree_rounds() - before < 10) { throw std::runtime_error("the rounds verified no trees"); }
            Request after = requests[0]; // the drafter's ring holds what the tree rounds committed, or a lane's next drafts would miss
            Request* const row = &after;
            driver.start(after, 0);
            driver.run({&row, 1});
            same(plain[0], after, "greedy, after wide rounds");
        }
        { // Rows of different sampling routes in one call: the head's winners, a small top-k, and the whole vocabulary.
            std::vector<Request> mixed{requests[0], requests[1], request(500, 200, 80, 1)};
            mixed[2].sampling.top_k = 0;
            mixed[2].sampling.top_p = 0.9F;
            Request alone = mixed[2];
            {
                ProgramSpec spec{.lanes = 1, .context = kContext, .chunk = 640};
                spec.pages = minimum_pages(spec);
                Program eager(load.instance->trunk, plan_program(fitted(load.instance->trunk, spec)), device);
                Driver one(eager, frontend);
                Request* const row = &alone;
                one.start(alone, 0);
                one.run({&row, 1});
            }
            for (const std::uint32_t rows : {0U, 16U}) {
                drafted.force_trees(rows);
                std::vector<Request> now = mixed;
                std::vector<Request*> live;
                for (std::size_t i = 0; i < now.size(); ++i) { driver.start(now[i], static_cast<std::uint32_t>(kLanes - 1 - i)), live.push_back(&now[i]); }
                driver.run(live);
                same(plain[0], now[0], "greedy, beside two sampling routes");
                same(plain[1], now[1], "a small top-k, beside a nucleus");
                same(alone, now[2], "a nucleus, beside a small top-k");
            }
            drafted.force_trees(0);
        }
        {
            // One token, 40 and as many as a ring's spare rows; the decisions below are of the same prompts.
            const std::vector<Request> brief{request(20, 1, 24, 0), request(150, 40, 24, 1), request(333, kRingSpareRows, 24, 0)};
            // Whole prompts, one of the most tokens a lane brings.
            for (const auto& fresh : {std::vector<Request>{request(700, 200, 24, 0), request(900, 7, 24, 1), request(1100, PromptGroup::kFreshColumns, 24, 0)}, brief}) {
                std::vector<Request> own = fresh, shared = fresh;
                std::vector<Request*> together;
                for (std::size_t i = 0; i < fresh.size(); ++i) {
                    driver.start(own[i], 0);
                    Request* const row = &own[i];
                    driver.run({&row, 1});
                    together.push_back(&shared[i]);
                }
                driver.start_group(together);
                driver.run(together);
                for (std::size_t i = 0; i < fresh.size(); ++i) {
                    same(own[i], shared[i], "a whole prompt of " + std::to_string(fresh[i].ids.size()) + " tokens, in one call with two others");
                    if (shared[i].accepted * 2 < own[i].accepted) { throw std::runtime_error("a packed prompt did not reach the drafter"); }
                }
            }
            std::vector<Request> alone = brief, grouped = brief;
            std::vector<Request*> rows;
            for (std::size_t i = 0; i < brief.size(); ++i) {
                driver.start(alone[i], 0);
                Request* const row = &alone[i];
                driver.run({&row, 1});
                rows.push_back(&grouped[i]);
            }
            driver.start_group(rows);
            driver.run(rows);
            for (std::size_t i = 0; i < brief.size(); ++i) {
                same(alone[i], grouped[i], "a prompt of " + std::to_string(brief[i].ids.size()) + " tokens, in one call with two others");
                if (grouped[i].accepted * 2 < alone[i].accepted) { throw std::runtime_error("a group's prompt did not reach the drafter"); }
            }
            // Decisions: one token and a readout each, and one request without, in one call; each as in its own.
            std::vector<Request> asked = brief, apart = brief;
            rows.clear();
            for (std::size_t i = 0; i < asked.size(); ++i) {
                for (auto* const list : {&asked, &apart}) {
                    Request& r = (*list)[i];
                    r.tokens   = 1;
                    if (i != 1) { r.readout_tokens = i == 0 ? std::vector<TokenId>{5, 99} : std::vector<TokenId>{text.at(9), 0, static_cast<TokenId>(kTargetVocabSize) - 1}; }
                }
                driver.start(apart[i], 0);
                Request* const row = &apart[i];
                driver.run({&row, 1});
                rows.push_back(&asked[i]);
            }
            driver.start_group(rows);
            driver.run(rows);
            for (std::size_t i = 0; i < asked.size(); ++i) {
                const auto &a = apart[i].readout, &b = asked[i].readout;
                if (apart[i].out != asked[i].out || a.has_value() != b.has_value() || a.has_value() != (i != 1) ||
                    (a && (a->top_token != b->top_token || a->top_logprob != b->top_logprob || a->logprobs != b->logprobs || a->logprobs.size() != asked[i].readout_tokens.size()))) {
                    throw std::runtime_error("a grouped decision differs from its own call's");
                }
            }
            { // The lanes that skipped the drafter's fill draft as before for their next requests.
                Request after = requests[0];
                Request* const row = &after;
                driver.start(after, 0);
                driver.run({&row, 1});
                same(plain[0], after, "greedy, on a lane a decision used");
                if (after.accepted * 2 < accepted[0]) { throw std::runtime_error("a decision left its lane's drafter behind"); }
            }
        }
        for (const std::size_t i : {std::size_t{0}, std::size_t{1}}) {
            Request r = requests[i];
            driver.start(r, 0);
            Request* const row = &r;
            while (r.out.size() * 3 < r.tokens) { driver.round({&row, 1}); } // a round adds up to 32 tokens
            driver.replay(r, 2);
            driver.run({&row, 1});
            same(plain[i], r, std::string(names[i]) + ", paused and recomputed");
        }
        Request under = request(40, 1500, 96, 0), from_root = under;
        {
            Request* const row = &from_root;
            driver.start(from_root, 0);
            driver.run({&row, 1});
        }
        for (const bool brief_prefix : {false, true}) {
            const Request& prompt = brief_prefix ? under : requests[0];
            const Request& want   = brief_prefix ? from_root : plain[0];
            const std::uint32_t least = brief_prefix ? 1024 : 2048; // the tokens it must reuse more than
            const std::string name    = brief_prefix ? "a prompt inside the window" : "greedy";
            Request first = prompt;
            driver.start(first, 1, true);
            Request* row = &first;
            driver.run({&row, 1});
            same(want, first, name + ", publishing its prompt");
            if (brief_prefix) { // the lane it comes back to
                Request longer = requests[0];
                driver.start(longer, 2);
                row = &longer;
                driver.run({&row, 1});
            }
            Request second;
            for (int wait = 0; wait < 200; ++wait) { // its snapshots' transfers land
                drafted.maintain();
                second = prompt;
                second.base.emplace(drafted.plan_request(frontend.prepare_tokens(second.ids), {.requested_output_tokens = second.tokens}));
                if (drafted.hybrid_sources(*second.base, nullptr).front().reused_tokens > least) { break; }
                std::this_thread::sleep_for(std::chrono::milliseconds(10));
            }
            driver.start(second, 2, true);
            row = &second;
            driver.run({&row, 1});
            std::cout << "reused " << second.reused << " of " << second.ids.size() << " prompt tokens\n";
            if (second.reused <= least) { throw std::runtime_error("the cached prefix was not used"); }
            same(want, second, name + ", from the cached prefix");
        }
        { // Three questions over one cached beginning, from wherever its snapshot lies in a page: in one call as from the root, each alone.
            std::vector<Request> own, shared;
            for (const std::size_t tail : {std::size_t{5}, std::size_t{61}, std::size_t{130}}) {
                Request r = under;
                r.tokens  = 24;
                for (std::size_t i = 0; i < tail; ++i) { r.ids.push_back(text[(5000 + 37 * tail + i) % text.size()]); }
                own.push_back(r), shared.push_back(r);
            }
            std::vector<Request*> together;
            for (std::size_t i = 0; i < own.size(); ++i) {
                driver.start(own[i], 0);
                Request* const row = &own[i];
                driver.run({&row, 1});
                together.push_back(&shared[i]);
            }
            driver.start_group(together, true);
            driver.run(together);
            for (std::size_t i = 0; i < own.size(); ++i) {
                std::cout << "a question resumed at " << shared[i].reused << " of " << shared[i].ids.size() << " tokens\n";
                if (shared[i].reused <= 1024) { throw std::runtime_error("a question did not resume from the cached beginning"); }
                same(own[i], shared[i], "a question over a cached beginning, in one call with two others");
            }
        }
        { // A fixed number of drafts: rounds of chains. Two targets do not fit: the first goes.
            load.instance.reset();
            EngineOptions fixed                   = options;
            fixed.speculative                     = {};
            fixed.speculative.backend             = SpeculativeBackend::DFlash2;
            fixed.speculative.draft_model         = std::string_view(draft) == target ? "" : draft; // or the artifact's own
            fixed.speculative.draft_tokens        = 7;
            fixed.context_cache.enabled           = false;
            const auto chains = construct_muse_glimmer(fixed, device);
            Driver chained(*chains.instance->program, chains.instance->frontend);
            std::vector<Request> now = requests;
            std::vector<Request*> live;
            for (std::size_t i = 0; i < now.size(); ++i) { chained.start(now[i], static_cast<std::uint32_t>(i)), live.push_back(&now[i]); }
            chained.run(live);
            for (std::size_t i = 0; i < now.size(); ++i) { same(plain[i], now[i], std::string(names[i]) + ", in rounds of seven drafts"); }
            if (now[0].accepted == 0 || chains.instance->program->tree_rounds() != 0) { throw std::runtime_error("the rounds verified no chains"); }
        }
        { // Headers beside a drafter and other lanes, some resumed from a cached prefix, some paused.
            EngineOptions with        = options;
            with.fast_path_candidates = {FastPath::PromptHeaders};
            const auto headers        = construct_muse_glimmer(with, device);
            Program& program          = *headers.instance->program;
            Driver both(program, headers.instance->frontend);
            for (const std::size_t right : {3, 1}) {
                std::vector<Request> now{headed(plain[0], right), headed(plain[1], right), plain[2]};
                now[2].out.clear();
                std::vector<Request*> live;
                for (std::size_t i = 0; i < now.size(); ++i) {
                    both.start(now[i], static_cast<std::uint32_t>(i), true); // the first pass publishes what the second resumes from
                    live.push_back(&now[i]);
                    if (i < 2) { kept(now[i], right); }
                    both.round(live);
                }
                if (right == 1 && now[0].reused == 0) { throw std::runtime_error("no header after a cached prefix"); }
                if (now[0].drafted == 0) { throw std::runtime_error("no drafts after a header"); }
                both.run(live);
                for (std::size_t i = 0; i < now.size(); ++i) { same(plain[i], now[i], std::string(names[i]) + ", after a header, drafted beside others"); }
                for (int wait = 0; right == 3 && wait < 200; ++wait) { // the snapshots' transfers land
                    program.maintain();
                    const auto again = program.plan_request(headers.instance->frontend.prepare_tokens(plain[0].ids), {.requested_output_tokens = plain[0].tokens});
                    if (program.hybrid_sources(again, nullptr).front().reused_tokens != 0) { break; }
                    std::this_thread::sleep_for(std::chrono::milliseconds(10));
                }
            }
            for (std::size_t i = 0; i < 2; ++i) {
                Request r          = headed(plain[i], 3);
                Request* const row = &r;
                both.start(r, 0);
                both.replay(r, 1);
                both.round({&row, 1});
                both.replay(r, 0);
                both.run({&row, 1});
                same(plain[i], r, std::string(names[i]) + ", after a header, drafted and paused");
            }
        }
        // The default route, then --a16-activations': every fast path over INT8 keys and values. Drafted, three side by side, as each plain and alone.
        for (const bool sixteen : {false, true}) {
            if (sixteen && eight_bit) { break; }
            const std::string route = sixteen ? "--a16-activations" : "the default route";
            EngineOptions usual         = options;
            usual.fast_paths            = true;
            usual.kv_cache              = KvCacheStorage::Int8Group64;
            usual.context_cache.enabled = false;
            usual.expert_a16_activations = sixteen;
            const auto shipped          = construct_muse_glimmer(usual, device);
            std::vector<Request> want{requests[0], requests[1], requests[2], copying[0], copying[1]}, got = want;
            {
                ProgramSpec spec{.lanes = 1, .context = kContext, .chunk = 640, .terms = true, .head_terms = true, .int8_scores = !sixteen, .pv8 = !sixteen, .kv = KvCacheStorage::Int8Group64};
                spec.reply_terms = eight_bit ? 0U : sixteen ? 3U : 2U;
                spec.mlp_terms   = sixteen ? 3U : 0U, spec.bf16_replies = sixteen;
                spec.pages       = minimum_pages(spec);
                Program eager(shipped.instance->trunk, plan_program(fitted(shipped.instance->trunk, spec)), device);
                Driver one(eager, shipped.instance->frontend);
                for (Request& r : want) {
                    Request* const row = &r;
                    one.start(r, 0);
                    one.run({&row, 1});
                }
            }
            if (!eight_bit && want[0].out == plain[0].out && want[1].out == plain[1].out && want[2].out == plain[2].out) { throw std::runtime_error(route + " did not run"); }
            Driver together(*shipped.instance->program, shipped.instance->frontend);
            std::uint64_t accepted_drafts = 0;
            for (const std::vector<std::size_t>& group : {std::vector<std::size_t>{0, 1, 2}, std::vector<std::size_t>{3, 4}}) {
                std::vector<Request*> live;
                for (const std::size_t i : group) { together.start(got[i], static_cast<std::uint32_t>(live.size())), live.push_back(&got[i]); }
                together.run(live);
            }
            for (std::size_t i = 0; i < got.size(); ++i) {
                same(want[i], got[i], std::string(i < 3 ? names[i] : copiers[i - 3]) + ", on " + route + ", drafted beside others");
                accepted_drafts += got[i].accepted;
            }
            if (accepted_drafts == 0) { throw std::runtime_error(route + ": the rounds accepted no draft"); }
        }
        std::cout << (failed ? "FAIL" : "OK") << " Muse Program\n";
        return failed ? 1 : 0;
    } catch (const std::exception& error) {
        std::cerr << "FAILED: " << error.what() << '\n';
        return 1;
    }
}
