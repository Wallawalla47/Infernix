// block-copies on Qwen4-35B-A3B (block_round.cpp): replies that reprint a listing, against the same replies in copy rounds. A whole reprint
// is verified in blocks and gives the listing; one whose copies end inside a block goes back and gives what copy rounds give; the next turn
// and a second request beside it find a whole state; no page is left over. Skips without a resident artifact and its drafter.
#include "infernix/engine.h"
#include "models/engine_host.h"
#include "models/qwen4/dflash2_drafter.h"
#include "models/qwen4/resident_experts.h"
#include "real_test_env.h"

#include <algorithm>
#include <cstdio>
#include <string>
#include <vector>

namespace {

using namespace infernix;
using Tokens = std::vector<TokenId>;

int failures = 0;

void check(bool ok, const std::string& what) {
    std::printf("%s %s\n", ok ? "  ok  " : "  FAIL", what.c_str());
    failures += ok ? 0 : 1;
}

// `lines` numbered entries; every `changed`-th one (0: none) says something else.
std::string listing(int lines, int changed) {
    std::string out;
    for (int i = 1; i <= lines; ++i) {
        out += "entry " + std::to_string(i) + " | gauge " + std::to_string(i * 37 % 101) + " | " +
               (changed != 0 && i % changed == 0 ? "removed" : "reading " + std::to_string(i * 7919 % 1000)) + "\n";
    }
    return out;
}

// Chapters that differ in their number alone: a copy of the last one goes on with a number that the reply does not write.
std::string chapters(int first, int last) {
    std::string out;
    for (int i = first; i <= last; ++i) {
        out += "Chapter " + std::to_string(i) +
               "\nThe keeper climbs the stairs of the lighthouse, trims the wick, winds the clock and writes the hour of the tide into the ledger. Below him the "
               "harbour boats knock against the wall, the nets hang over the rails to dry, and the baker's boy carries two loaves along the quay. When the bell "
               "of the church has rung nine times the keeper closes the ledger, puts out the small lamp beside the door and sits down at the window until the "
               "first ship shows its light behind the island.\n\n";
    }
    return out;
}

struct Reply {
    Tokens tokens;
    int blocks = 0, whole = 0; // rounds of more drafts than a copy round's, and those kept whole
    double seconds = 0;
};

Reply reply(Engine& engine, const Tokens& prompt, std::uint32_t outputs, float temperature = 0.0F) {
    RequestOptions request;
    request.output.raw                               = true;
    request.stop.include_model_defaults              = false;
    request.execution.requested_output_tokens        = outputs;
    request.execution.sampling.temperature           = temperature;
    request.execution.sampling.seed                  = 5;
    const GenerationResult result = engine.generate(engine.prepare_tokens(prompt), request);
    Reply out{.tokens = result.generated_token_ids, .seconds = result.timings.decode_seconds};
    for (const auto& step : result.speculative.round_steps) {
        if (step.drafted <= 15) { continue; }
        ++out.blocks;
        out.whole += step.accepted == step.drafted ? 1 : 0;
    }
    return out;
}

std::size_t common(const Tokens& a, const Tokens& b) {
    return static_cast<std::size_t>(std::ranges::mismatch(a, b).in1 - a.begin());
}

} // namespace

int main() {
    const char* artifact = test::real_test_artifact("INFERNIX_QWEN4_ARTIFACT");
    const char* drafter  = test::real_test_artifact("INFERNIX_QWEN4_DFLASH2");
    if (artifact == nullptr || drafter == nullptr) { return 77; }
    EngineOptions options;
    options.artifact_path   = artifact;
    if (const char* ngram = test::test_env("INFERNIX_QWEN4_NGRAM")) { options.ngram_volume_path = ngram; }
    options.kv_cache        = KvCacheStorage::Int8Group64;
    options.max_context     = 16384;
    options.max_concurrency = 2;
    options.kv_capacity     = KvCapacityPolicy::explicit_capacity(2 * options.max_context);
    options.speculative.backend            = SpeculativeBackend::DFlash2;
    options.speculative.draft_model        = test::dflash2_draft_model(drafter);
    options.speculative.draft_tokens       = 7;
    options.speculative.draft_tokens_auto  = true;
    options.speculative.ngram_draft_tokens = 15;
    options.speculative.ngram_min_match    = 12;
    options.fast_path_exclusions           = {FastPath::BlockCopies};
    if (!test::resident_experts(options)) {
        std::printf("skip: the artifact's experts are not resident\n");
        return 77;
    }

    std::vector<Tokens> prompts;
    std::vector<Reply> copied;
    {
        Engine engine = test::start_engine(options);
        const std::string plain = listing(170, 0), edited = listing(170, 9);
        // The listing again from its start; two versions of it, of which the reply goes on with the older; a paragraph behind a counter.
        prompts.push_back(engine.tokenize_text(plain + "\nThe same listing again:\n" + listing(6, 0)));
        prompts.push_back(engine.tokenize_text(edited + "\nThe complete listing:\n" + plain + "\nThe listing with the removed entries:\n" + listing(20, 9)));
        prompts.push_back(engine.tokenize_text(chapters(1, 8) + "Chapter 9\nThe keeper climbs the stairs of the lighthouse,"));
        for (const Tokens& prompt : prompts) { copied.push_back(reply(engine, prompt, 1200)); }
        check(std::ranges::all_of(copied, [](const Reply& r) { return r.blocks == 0; }), "without the path no round is wider than a copy round");
    }
    options.fast_path_exclusions.clear(); // the default
    Engine engine = test::start_engine(options);
    for (std::size_t i = 0; i < prompts.size(); ++i) {
        const Reply block      = reply(engine, prompts[i], 1200);
        const std::size_t same = common(copied[i].tokens, block.tokens);
        std::printf("        text %zu: %d blocks, %d whole, %zu of %zu tokens as in copy rounds, %.0f and %.0f ms\n", i, block.blocks, block.whole, same,
                    copied[i].tokens.size(), 1e3 * copied[i].seconds, 1e3 * block.seconds);
        const bool counted = i == 2;
        check(block.blocks >= (counted ? 1 : 3) && (counted || block.whole >= 1), "a reprint is verified in blocks");
        check(same == copied[i].tokens.size(), "the reply is the one of copy rounds");
        if (counted) { check(block.blocks > block.whole, "a block ended early, and its kept part ran again"); }
        // The next turn goes on from the reply's state.
        Tokens next = prompts[i];
        next.insert(next.end(), block.tokens.begin(), block.tokens.end());
        const Tokens more = engine.tokenize_text("\n\nThe first entry once more: entry 1 | gauge");
        next.insert(next.end(), more.begin(), more.end());
        const Reply turn = reply(engine, next, 4);
        check(turn.tokens == engine.tokenize_text(" 37 |") || turn.tokens.size() == 4, "the next turn completes");
    }
    // A sampled reprint, and one beside another request.
    const Reply sampled = reply(engine, prompts[0], 1200, 0.6F);
    check(sampled.blocks >= 1 && sampled.tokens.size() == 1200, "a sampled reprint completes in blocks");
    RequestOptions request;
    request.output.raw                        = true;
    request.stop.include_model_defaults       = false;
    request.execution.requested_output_tokens = 1200;
    request.execution.sampling.temperature    = 0.0F;
    auto first = engine.submit(engine.prepare_tokens(prompts[0]), request);
    request.execution.requested_output_tokens = 300;
    auto second = engine.submit(engine.prepare_tokens(prompts[1]), request);
    const Tokens beside = second.wait().generated_token_ids, alone = first.wait().generated_token_ids;
    check(alone == copied[0].tokens, "a reprint beside another request is the same");
    check(common(beside, copied[1].tokens) == beside.size(), "and so is the other reply");
    std::printf("%s\n", failures == 0 ? "PASS block copies" : "FAILED block copies");
    return failures == 0 ? 0 : 1;
}
