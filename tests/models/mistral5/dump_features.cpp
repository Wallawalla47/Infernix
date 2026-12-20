// Development tool: Nano's own replies and the features a block drafter reads, for tools outside the engine.
//
//   infernix_mistral5_dump_features ARTIFACT OUT_DIR TOKENS PROMPT.ids ...
//
// For every prompt, a greedy reply (NAME-greedy) and one at the model's recommended sampling (NAME-sampled), each
// written as NAME.tokens (I32: prompt then reply), NAME.meta (prompt and total length) and NAME.features (BF16
// [3072, 40] a column, all columns but the last token's): after block b, the next mixer's normalized input, and after
// the last block the final readout.
#include "infernix/engine.h"
#include "models/mistral5/program/program.h"

#include <cstdio>
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>

using namespace infernix;
namespace fs = std::filesystem;

namespace {

struct Reply {
    std::string name;
    std::vector<TokenId> tokens;
    std::size_t prompt = 0;
};

template <class T>
void write(const fs::path& path, const std::vector<T>& words) {
    std::ofstream out(path, std::ios::binary);
    out.write(reinterpret_cast<const char*>(words.data()), static_cast<std::streamsize>(words.size() * sizeof(T)));
    if (!out) { throw std::runtime_error("cannot write " + path.string()); }
}

void run(int argc, char** argv) {
    const fs::path out = argv[2];
    fs::create_directories(out);
    EngineOptions options;
    options.artifact_path = argv[1];
    options.max_context = 8192;
    options.max_concurrency = 1;
    options.kv_cache = KvCacheStorage::Int8Group64;
    options.mistral5_weights = Mistral5Weights::Served;
    options.expert_state_off = true;
    options.kv_capacity = KvCapacityPolicy::automatic();
    options.context_cache.enabled = false;
    std::vector<Reply> replies;
    {
        Engine engine(options);
        for (int i = 4; i < argc; ++i) {
            std::ifstream in(argv[i]);
            std::vector<TokenId> prompt;
            for (TokenId id = 0; in >> id;) { prompt.push_back(id); }
            if (prompt.size() < 2) { throw std::runtime_error(std::string("no prompt in ") + argv[i]); }
            for (const bool greedy : {true, false}) {
                RequestOptions request;
                request.execution.requested_output_tokens = static_cast<std::uint32_t>(std::stoul(argv[3]));
                request.output.raw = true;
                if (greedy) { request.execution.sampling.temperature = 0.0F; }
                request.execution.sampling.seed = 11;
                const auto got = engine.generate(engine.prepare_tokens(prompt), request);
                Reply r{fs::path(argv[i]).stem().string() + (greedy ? "-greedy" : "-sampled"), prompt, prompt.size()};
                r.tokens.insert(r.tokens.end(), got.generated_token_ids.begin(), got.generated_token_ids.end());
                std::printf("%s: %zu + %zu tokens\n", r.name.c_str(), r.prompt, r.tokens.size() - r.prompt);
                replies.push_back(std::move(r));
            }
        }
    }
    options.purpose = EnginePurpose::CausalScoring;
    Engine scoring(options);
    namespace testing = models::mistral5::testing;
    for (const auto& r : replies) {
        testing::FeatureSink sink;
        for (int b = 0; b < 40; ++b) { sink.blocks.push_back(b); }
        testing::set_feature_sink(&sink);
        ScoreOptions query;
        query.top_k = 1;
        const auto scored = scoring.score_tokens(r.tokens, 1, query);
        testing::set_feature_sink(nullptr);
        if (sink.words.size() != (r.tokens.size() - 1) * 40 * 3072) { throw std::runtime_error("feature count"); }
        write(out / (r.name + ".tokens"), r.tokens);
        write(out / (r.name + ".top"), scored.top_ids);
        write(out / (r.name + ".features"), sink.words);
        write(out / (r.name + ".meta"), std::vector<std::int32_t>{static_cast<int>(r.prompt), static_cast<int>(r.tokens.size())});
    }
    std::printf("wrote %zu replies\n", replies.size());
}

} // namespace

int main(int argc, char** argv) {
    if (argc < 5) {
        std::fputs("usage: infernix_mistral5_dump_features ARTIFACT OUT_DIR TOKENS PROMPT.ids ...\n", stderr);
        return 2;
    }
    try {
        run(argc, argv);
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "%s\n", e.what());
        return 1;
    }
}
