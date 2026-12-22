#include "options.h"
#include "infernix_bench_support.h"
#include "serve/serve_options.h"
#include "serve/translate.h"

#include <filesystem>
#include <initializer_list>
#include <iostream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace {

std::string muse(const std::filesystem::path& path) {
    if (path.filename() != "target.infernix") { throw std::runtime_error("wrong artifact"); }
    return std::string(infernix::model_kind(infernix::OptionModel::MuseGlimmer).architecture);
}
std::string other(const std::filesystem::path&) { return "Qwen3_5ForCausalLM"; }

template<class Parser>
auto parse(Parser parser, infernix::product::ArtifactArchitectureReader reader,
           std::initializer_list<std::string_view> args) {
    std::vector<std::string> strings(args.begin(), args.end());
    std::vector<char*> argv;
    for (auto& input : strings) { argv.push_back(input.data()); }
    return parser(static_cast<int>(argv.size()), argv.data(), reader);
}

void check(bool condition, const char* error) {
    if (!condition) { throw std::runtime_error(error); }
}
template<class Action> void rejects(Action action) {
    try { action(); }
    catch (const std::invalid_argument&) { return; }
    throw std::runtime_error("invalid architecture-specific product option was accepted");
}

} // namespace

int main() {
    using infernix::KvCacheStorage;
    namespace cli = infernix::cli;
    namespace serve = infernix::serve;
    namespace bench = infernix::bench;
    try {
        const auto cli_run = parse(cli::parse_options, muse,
            {"infernix", "target.infernix", "--prompt", "hi", "--max-context", "128",
             "--prefill-chunk", "16", "--top-k", "64", "--greedy", "--spec", "off", "--kv-dtype", "bf16"});
        check(cli_run.prefill_chunk == 16 && cli_run.sampling.top_k == 64 && cli_run.sampling.temperature == 0 &&
              cli_run.kv_cache == KvCacheStorage::BFloat16, "CLI did not route the exact requested Muse options");
        rejects([&] { (void)parse(cli::parse_options, other, {"infernix", "target.infernix", "--prompt", "hi",
                                                            "--prefill-chunk", "16"}); });
        rejects([&] { (void)parse(cli::parse_options, other, {"infernix", "target.infernix", "--prompt", "hi",
                                                            "--top-k", "64"}); });
        rejects([&] { (void)parse(cli::parse_options, muse, {"infernix", "target.infernix", "--prompt", "hi",
                                                           "--prefill-chunk", "2049"}); });

        const auto score = parse(serve::parse_serve_options, muse,
            {"infernix-serve", "target.infernix", "--plan", "-", "--causal-scoring",
             "--max-context", "128", "--kv-capacity", "128", "--prefill-chunk", "1", "--no-prefix-reuse"});
        check(score.causal_scoring && score.plan_path == "-" && score.prefill_chunk == 1 &&
              score.host == "127.0.0.1" && !score.context_cache.enabled, "Serve lost Muse plan or scoring inputs");
        const auto paired = parse(serve::parse_serve_options, muse,
            {"infernix-serve", "target.infernix", "--model-id", "muse-smoke", "--max-context", "128",
             "--prefill-chunk", "16", "--top-k", "64", "--greedy", "--spec", "dflash2",
             "--draft-model", "draft.infernix", "--draft-tokens", "15"});
        check(paired.speculative.backend == infernix::SpeculativeBackend::DFlash2 &&
              paired.speculative.draft_model == "draft.infernix" && paired.sampling_overrides.top_k == 64 &&
              paired.greedy, "Serve lost the explicit assistant or greedy policy");
        serve::GenerationRequest request;
        request.max_tokens = 16;
        request.sampling.top_k = 64;
        request.sampling.temperature = 0.8;
        request.sampling.seed = 1;
        const auto muse_wire = serve::to_request_options(request, paired, {}, false);
        check(muse_wire.execution.sampling.top_k == 64 && muse_wire.execution.sampling.temperature == 0,
              "Muse HTTP wire sampling narrowed top-64 or lost server greedy");
        const auto other_wire = serve::to_request_options(request, {}, {}, false);
        check(other_wire.execution.sampling.top_k == 20, "classic HTTP top-k translation changed");
        request.sampling.top_k = -1;
        check(serve::to_request_options(request, paired, {}, false).execution.sampling.top_k == 0,
              "HTTP unlimited top-k did not use the Engine zero sentinel");
        rejects([&] { (void)parse(serve::parse_serve_options, other,
                                  {"infernix-serve", "target.infernix", "--top-k", "64"}); });

        const auto speed = parse(bench::parse_args, muse,
            {"infernix_bench", "--weights", "target.infernix", "-n", "16", "--warmup", "0",
             "--prefill-chunk", "32", "--temperature", "0", "--top-k", "64"});
        check(speed.prefill_chunk == 32 && speed.top_k == 64 && speed.use_cuda_graph && speed.warmup == 0,
              "benchmark did not retain the native Muse scope");
        rejects([&] { (void)parse(bench::parse_args, other,
                                {"infernix_bench", "--weights", "target.infernix", "--prefill-chunk", "32"}); });
        const auto qualification = parse(bench::parse_args, muse,
            {"infernix_bench", "--weights", "target.infernix", "--prompt-ids", "fixture.ids", "-n", "16",
             "--output", "json", "--qualification-token-ids"});
        check(qualification.record_qualification_ids && !speed.record_qualification_ids,
              "benchmark did not make token-id reporting opt-in");
        rejects([&] { (void)parse(bench::parse_args, muse,
                                 {"infernix_bench", "--weights", "target.infernix", "-n", "16",
                                  "--output", "json", "--qualification-token-ids"}); });
        rejects([&] { (void)parse(bench::parse_args, muse,
                                 {"infernix_bench", "--weights", "target.infernix", "-n", "16",
                                  "--prompt-ids", "fixture.ids", "--qualification-token-ids"}); });
        std::cout << "PASS: target-specific CLI, Serve and benchmark qualification options\n";
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "FAIL: " << e.what() << '\n';
        return 1;
    }
}
