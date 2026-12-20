// Prefill and decode times through the Program the Engine runs, target-only or with the DFlash2 drafter (then also the
// drafts a round accepts).
//   muse_route_bench [--draft <companion artifact> [--drafts <n>]] [--copies <n>] [--again] [--group] [--sample <seed>] [--lanes <n>] [--texts <n>] [--repeat <n>] [--ends] [--kv <--kv-dtype's>] [--trees <n>] [--whole-head] [--no-graphs]
//                    [--penalty <presence>] [--decide] [--edits <n>] [--skew <tokens>]
//                    <target artifact> <prefill chunk> <UTF-8 text file> <decode tokens> <prompt tokens>...
// --exact-prompt: 16-bit prompt projections (--reproducible). --kv: the history's format. --trees: --draft-tree-nodes (and --ngram-tree-nodes with --copies).
// --sample: the model's published sampling (temperature 1, top-k 64, top-p 0.95) instead of greedy.
// --copies: up to n tokens a round copied from the request's own text. --again: the last third of a prompt repeats its
// beginning, so the model goes on copying it.
// --group: the lanes' prompts, of at most 64 tokens, share one call.
// --penalty: a presence penalty. --decide: every request is one token with a readout of four.
// --edits: --again for the first n lanes alone. --skew: the prompts of the lanes after the first.
// --lanes: that many requests decode together, each on its own part of the text; the decode rate is their sum.
// --texts: each length's rate over n places of the text. --ends: a place's prompts of every length end at the same token, so
// only the context before it differs.
// One load; each prompt length runs three times (--repeat) after a warm-up and prints the median. The generated tokens' hash lets two
// routes or builds be compared: with and without the drafter it is the same.

#include "program_driver.h"
#include "kv_cache_storage.h"
#include "core/device.h"
#include "runtime/engine/muse_glimmer_instance.h"

#include <chrono>
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <iterator>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace {
using namespace infernix;
using namespace infernix::runtime;
using namespace infernix::models::muse_glimmer;
using infernix::models::muse_glimmer::testing::Driver;
using infernix::models::muse_glimmer::testing::Request;
using Clock = std::chrono::steady_clock;

double since(Clock::time_point t) { return std::chrono::duration<double>(Clock::now() - t).count(); }

struct Run {
    double ttft = 0, decode = 0;
    std::vector<Request> requests;
};

Run generate(MuseGlimmerInstance& instance, std::vector<Request> requests, bool group) {
    Driver driver(*instance.program, instance.frontend);
    Run run;
    std::vector<Request*> rows;
    auto began = Clock::now();
    for (std::size_t i = 0; i < requests.size(); ++i) {
        if (!group) { driver.start(requests[i], static_cast<std::uint32_t>(i)); }
        rows.push_back(&requests[i]);
    }
    if (group) { driver.start_group(rows); }
    run.ttft = since(began);
    began    = Clock::now();
    driver.run(rows);
    run.decode   = since(began);
    run.requests = std::move(requests);
    return run;
}
} // namespace

int main(int argc, char** argv) {
    try {
        std::string draft;
        std::uint32_t lanes = 1, drafts = 0, copies = 0; // drafts 0: the Engine's default
        std::uint32_t texts = 1, repeat = 3;
        bool screens = true, graphs = true, again = false, group = false, ends = false, exact_prompt = false;
        KvCacheStorage kv = KvCacheStorage::BFloat16;
        std::uint32_t trees = 0, edits = 0, skew = 0;
        bool decide = false;
        float penalty = 0;
        ResolvedSamplingParameters sampling;
        sampling.temperature = 0;
        int at               = 1;
        for (; at < argc && std::string_view(argv[at]).starts_with("--"); ++at) {
            const std::string_view flag = argv[at];
            if (flag == "--whole-head") {
                screens = false;
            } else if (at + 1 < argc && flag == "--texts") {
                texts = static_cast<std::uint32_t>(std::stoul(argv[++at]));
            } else if (at + 1 < argc && flag == "--repeat") {
                repeat = std::max(1U, static_cast<std::uint32_t>(std::stoul(argv[++at])));
            } else if (flag == "--no-graphs") {
                graphs = false;
            } else if (at + 1 < argc && flag == "--kv") {
                kv = infernix::test::parse_kv_cache_storage(argv[++at]);
            } else if (at + 1 < argc && flag == "--trees") {
                trees = static_cast<std::uint32_t>(std::stoul(argv[++at]));
            } else if (flag == "--exact-prompt") {
                exact_prompt = true;
            } else if (flag == "--ends") {
                ends = true;
            } else if (at + 1 < argc && flag == "--penalty") {
                penalty = std::stof(argv[++at]);
            } else if (flag == "--decide") {
                decide = true;
            } else if (at + 1 < argc && flag == "--edits") {
                edits = static_cast<std::uint32_t>(std::stoul(argv[++at]));
            } else if (at + 1 < argc && flag == "--skew") {
                skew = static_cast<std::uint32_t>(std::stoul(argv[++at]));
            } else if (flag == "--group") {
                group = true;
            } else if (flag == "--again") {
                again = true;
            } else if (at + 1 < argc && flag == "--copies") {
                copies = static_cast<std::uint32_t>(std::stoul(argv[++at]));
            } else if (at + 1 < argc && flag == "--draft") {
                draft = argv[++at];
            } else if (at + 1 < argc && flag == "--drafts") {
                drafts = static_cast<std::uint32_t>(std::stoul(argv[++at]));
            } else if (at + 1 < argc && flag == "--lanes") {
                lanes = static_cast<std::uint32_t>(std::stoul(argv[++at]));
            } else if (at + 1 < argc && flag == "--sample") {
                sampling.temperature = 1.0F;
                sampling.top_k       = 64;
                sampling.top_p       = 0.95F;
                sampling.seed        = std::stoull(argv[++at]);
            } else {
                throw std::invalid_argument("unknown option " + std::string(flag));
            }
        }
        if (argc - at < 5) {
            throw std::invalid_argument("usage: muse_route_bench [options] <artifact> <chunk> <text> <decode tokens> <prompt tokens>...");
        }
        const auto tokens = decide ? 0U : static_cast<std::uint32_t>(std::stoul(argv[at + 3]));
        sampling.presence_penalty = penalty;
        std::vector<std::uint32_t> lengths;
        for (int i = at + 4; i < argc; ++i) { lengths.push_back(static_cast<std::uint32_t>(std::stoul(argv[i]))); }
        EngineOptions options;
        options.artifact_path         = argv[at];
        options.max_context           = std::max((*std::ranges::max_element(lengths) + tokens + 64) / 64 * 64, group ? 1024U : 64U); // a group is at most a prompt call
        options.prefill_chunk         = static_cast<std::uint32_t>(std::stoul(argv[at + 1]));
        options.max_concurrency       = lanes;
        options.kv_capacity           = KvCapacityPolicy::explicit_capacity((options.max_context + 64) * lanes);
        options.context_cache.enabled = false;
        options.kv_cache              = kv;
        options.speculative.draft_tree_nodes[0] = trees;
        options.fast_paths            = !exact_prompt;
        options.head_screens          = screens;
        options.use_cuda_graph        = graphs;
        options.speculative.ngram_draft_tokens = copies;
        if (!draft.empty()) {
            options.speculative.draft_model = draft;
            options.speculative.backend     = SpeculativeBackend::DFlash2;
            options.speculative.draft_tokens = drafts;
        }
        DeviceContext device(options.device);
        auto load = construct_muse_glimmer(options, device);
        std::ifstream file(argv[at + 2], std::ios::binary);
        const std::string text((std::istreambuf_iterator<char>(file)), std::istreambuf_iterator<char>());
        const auto corpus = load.instance->frontend.tokenize_text(text);
        const auto memory = load.instance->program->memory_summary();
        std::printf("%s, %u lanes, prefill chunk %u, context %u, corpus %zu tokens, graphs %.1f MiB\n",
                    load.load.prefill_signature.c_str(), lanes, load.load.prefill_chunk, options.max_context, corpus.size(),
                    static_cast<double>(memory.cuda_graph_measured_bytes) / 1048576.0);
        const std::size_t longest = *std::ranges::max_element(lengths);
        if (ends && corpus.size() <= longest) { throw std::invalid_argument("--ends needs a text longer than every prompt"); }
        for (const auto length : lengths) {
          double every_token = 0, every_second = 0, every_round = 0;
          for (std::uint32_t place = 0; place < texts; ++place) {
            std::vector<Request> requests(lanes);
            for (std::uint32_t l = 0; l < lanes; ++l) {
                Request& r = requests[l];
                r.ids.push_back(200000); // BOS
                if (ends) {
                    const std::size_t end = longest + (l * texts + place + 1) * (corpus.size() - longest) / (lanes * texts);
                    r.ids.insert(r.ids.end(), corpus.begin() + static_cast<std::ptrdiff_t>(end - length + 1),
                                 corpus.begin() + static_cast<std::ptrdiff_t>(end));
                }
                for (std::size_t i = 0; r.ids.size() < (l != 0 && skew != 0 ? std::min(skew, length) : length); ++i) {
                    const std::size_t from = again || l < edits ? i % (length - length / 3) : i;
                    r.ids.push_back(corpus[(from + (l * texts + place) * corpus.size() / (lanes * texts)) % corpus.size()]);
                }
                r.tokens   = std::min(tokens, 8U) + 1;
                r.sampling = sampling;
                if (decide) { r.readout_tokens = {1000, 2000, 3000, static_cast<TokenId>(4000 + l)}; }
            }
            (void)generate(*load.instance, requests, group);
            for (Request& r : requests) { r.tokens = tokens + 1; }
            std::vector<Run> runs;
            for (std::uint32_t i = 0; i < repeat; ++i) { runs.push_back(generate(*load.instance, requests, group)); }
            bool same = true;
            for (std::uint32_t l = 0; l < lanes; ++l) {
                for (const Run& r : runs) { same = same && r.requests[l].out == runs[0].requests[l].out; }
            }
            std::uint64_t hash = 0xcbf29ce484222325ULL, rounds = 0, drafted = 0, accepted = 0, plain = 0, copied_rounds = 0, copied = 0;
            for (const Request& r : runs[0].requests) {
                for (const auto id : r.out) { hash = (hash ^ static_cast<std::uint32_t>(id)) * 0x100000001b3ULL; }
                rounds += r.rounds;
                drafted += r.drafted;
                accepted += r.accepted;
                plain += r.plain;
                copied_rounds += r.copies;
                copied += r.copied;
            }
            const auto median = [&](auto member) {
                std::vector<double> values;
                for (const Run& r : runs) { values.push_back(r.*member); }
                std::ranges::sort(values);
                return values[values.size() / 2];
            };
            const double ttft = median(&Run::ttft), decode = median(&Run::decode), total = double(tokens) * lanes;
            std::printf("prompt %u: TTFT %.1f ms (%.0f tok/s), decode %.2f tok/s (%.3f ms a token), tokens %016llx%s:", length,
                        ttft * 1e3, double(length) * lanes / ttft, total / decode, decode / total * 1e3,
                        static_cast<unsigned long long>(hash), same ? "" : " NOT REPEATABLE");
            const auto& first = runs[0].requests[0].out;
            for (std::size_t i = 0; i < std::min<std::size_t>(first.size(), 12); ++i) { std::printf(" %d", first[i]); }
            std::printf("\n");
            if (lanes == 1 && length > load.load.prefill_chunk) {
                double best = runs[0].requests[0].last_call;
                for (const Run& r : runs) { best = std::min(best, r.requests[0].last_call); }
                std::printf("  last prompt call, %u tokens after %u: %.2f ms\n", (length - 1) % load.load.prefill_chunk + 1,
                            (length - 1) / load.load.prefill_chunk * load.load.prefill_chunk, best * 1e3);
            }
            if (rounds != 0) {
                const double all = double(rounds + plain);
                std::printf("  %llu row rounds with drafts (%.2f verified, %.2f accepted), %llu without, %.3f tokens and %.3f ms a round\n",
                            static_cast<unsigned long long>(rounds), double(drafted) / double(rounds), double(accepted) / double(rounds),
                            static_cast<unsigned long long>(plain), total / all, decode * 1e3 * lanes / all);
                if (copied_rounds != 0) {
                    std::printf("  of them %llu with a copy (%.2f accepted)\n", static_cast<unsigned long long>(copied_rounds),
                                double(copied) / double(copied_rounds));
                }
            }
            std::fflush(stdout);
            if (!same) { return 1; }
            every_token += total;
            every_second += decode;
            every_round += double(rounds + plain);
          }
          if (texts > 1) {
              std::printf("%llu split rounds; ", static_cast<unsigned long long>(load.instance->program->split_rounds()));
              std::printf("prompt %u, %u texts: decode %.2f tok/s, %.3f tokens and %.3f ms a round\n", length, texts,
                          every_token / every_second, every_token / every_round, every_second * 1e3 * lanes / every_round);
          }
        }
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "%s\n", e.what());
        return 1;
    }
}
