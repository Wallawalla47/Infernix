#include "test_temp_path.h"
#include "serve/generation_service.h"
#include "serve/serve_options.h"
#include "serve/translate.h"

#include <array>
#include <cstdint>
#include <exception>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <map>
#include <regex>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace {

using namespace infernix::serve;

int check(bool condition, const char* message) {
    if (condition) { return 0; }
    std::cerr << message << '\n';
    return 1;
}

ServeOptions parse(std::vector<std::string> arguments) {
    std::vector<char*> argv;
    argv.reserve(arguments.size());
    for (std::string& argument : arguments) { argv.push_back(argument.data()); }
    return parse_serve_options(static_cast<int>(argv.size()), argv.data());
}

// The message of the exception parsing `arguments` raises, or empty when it parses.
std::string parse_error(std::vector<std::string> arguments) {
    try {
        (void)parse(std::move(arguments));
    } catch (const std::exception& error) { return error.what(); }
    return {};
}

// The help's options as the launcher (launcher/serve_help.cpp) and tools/ablate (serve_flags.arities_from_help) read
// them: "  --flag[, -x] [ARG]   description" at an indent of 2 to 4, continued by lines indented further, the first
// listing of a flag counting; a flag takes a value when ARG is given and repeats when its description says
// "(...; repeatable)".
struct HelpOption {
    bool takes_value = false;
    std::string description;
};
std::map<std::string, HelpOption> help_options(const std::string& help) {
    std::map<std::string, HelpOption> options;
    std::string* current = nullptr;
    std::istringstream lines(help);
    for (std::string line; std::getline(lines, line);) {
        const std::size_t lead = line.find_first_not_of(' ');
        if (lead == std::string::npos) {
            current = nullptr;
            continue;
        }
        if (lead >= 2 && lead <= 4 && line.compare(lead, 2, "--") == 0) {
            const std::string rest = line.substr(lead);
            const std::size_t gap  = rest.find("  ");
            const std::string head = rest.substr(0, gap);
            const std::size_t space = head.find(' ');
            std::string flag        = head.substr(0, space);
            if (!flag.empty() && flag.back() == ',') { flag.pop_back(); }
            std::string arg = space == std::string::npos ? std::string{} : head.substr(space + 1);
            if (arg.starts_with("-")) { arg.clear(); }
            // The NOTES section names options again ("  --greedy forces temperature 0"): the first listing counts.
            if (options.contains(flag)) {
                current = nullptr;
                continue;
            }
            HelpOption& option = options[flag];
            option.takes_value = !arg.empty();
            option.description = gap == std::string::npos ? std::string{} : rest.substr(gap);
            current            = &option.description;
            continue;
        }
        if (current != nullptr && lead > 4) { *current += " " + line.substr(lead); }
    }
    return options;
}

bool says_repeatable(const std::string& description) {
    static const std::regex pattern(R"([(;]\s*repeatable\))");
    return std::regex_search(description, pattern);
}

// Replaces the scratch --config file's contents and returns its path.
std::string write_config(const std::string& text) {
    const std::filesystem::path path =
        infernix::test::unique_temp_path("infernix-serve-options-config.toml");
    std::ofstream file(path, std::ios::binary | std::ios::trunc);
    file << text;
    return path.string();
}

} // namespace

int main() {
    int failures       = 0;
    failures += check(parse({"infernix-serve", "model.ninfer"}).rope_yarn_factor == 1.0F,
                      "serving YaRN must default off");
    for (const auto* host : {"127.0.0.1", "127.1.2.3", "localhost", "::1", "[::1]"}) {
        failures += check(is_loopback_host(host), "a loopback --host warned of external reach");
    }
    // A name that only starts like a loopback address, and malformed quads (audit 2026-11-17 SS-08).
    for (const auto* host : {"0.0.0.0", "::", "192.168.1.20", "myhost", "128.0.0.1", "", "127.example.com",
                             "127.1.2.3.evil", "127.0.0.256", "127.0.0", "127..0.1"}) {
        failures += check(!is_loopback_host(host), "a --host reachable beyond this machine passed as loopback");
    }
    for (const auto* factor : {"1", "2.5", "4"}) {
        const auto yarn = parse({"infernix-serve", "model.ninfer", "--rope-yarn-factor", factor});
        failures += check(yarn.rope_yarn_factor == std::stof(factor) && yarn.max_context == 8192 &&
                              yarn.kv_capacity.mode == infernix::KvCapacityMode::Automatic &&
                              !yarn.vram_headroom_bytes,
                          "YaRN must not grow serving context or KV defaults");
    }
    for (const auto* factor : {"0", "0.99", "4.01", "-1", "nan", "inf", "-inf", "1e999", "2x", ""}) {
        bool rejected = false;
        try {
            (void)parse({"infernix-serve", "model.ninfer", "--rope-yarn-factor", factor});
        } catch (const std::invalid_argument&) { rejected = true; }
        failures += check(rejected, "invalid serving YaRN factor accepted");
    }
    bool missing_yarn_rejected = false;
    try {
        (void)parse({"infernix-serve", "model.ninfer", "--rope-yarn-factor"});
    } catch (const std::invalid_argument&) { missing_yarn_rejected = true; }
    failures += check(missing_yarn_rejected, "missing serving YaRN factor accepted");
    failures += check(serve_usage_text("infernix-serve").find("--rope-yarn-factor") != std::string::npos,
                      "serving help omits YaRN");
    // The help lists exactly the options the parser accepts, each with its arity: the launcher and tools/ablate read
    // a server's command line through its --help.
    {
        const std::map<std::string, HelpOption> listed = help_options(serve_usage_text("infernix-serve"));
        std::set<std::string> table;
        for (const infernix::product::ConfigOption& option : serve_option_arities()) {
            table.insert(std::string(option.name));
            const auto it = listed.find(std::string(option.name));
            if (it == listed.end()) {
                std::cerr << "serve help omits " << option.name << '\n';
                ++failures;
                continue;
            }
            if (it->second.takes_value != option.takes_value) {
                std::cerr << "serve help gives " << option.name << " the wrong arity\n";
                ++failures;
            }
            if (says_repeatable(it->second.description) != option.repeatable) {
                std::cerr << "serve help " << (option.repeatable ? "omits" : "claims") << " that " << option.name
                          << " repeats\n";
                ++failures;
            }
        }
        for (const auto& [flag, option] : listed) {
            // --help and --option-table are queries read before parsing (as the first argument); --config is the
            // parser's own.
            if (flag != "--help" && flag != "--option-table" && flag != "--config" && !table.contains(flag)) {
                std::cerr << "serve help lists " << flag << ", which the parser refuses\n";
                ++failures;
            }
        }
    }
    // --option-table is a query like --help: the first argument, no artifact; after a model it is an unknown option.
    failures += check(parse({"infernix-serve", "--option-table"}).option_table_requested,
                      "--option-table as the first argument is not the table query");
    failures += check(!parse_error({"infernix-serve", "model.ninfer", "--option-table"}).empty(),
                      "--option-table after the model was accepted as a server option");
    // Integer options past int's range are refused, not saturated (Windows' long is int's size), and the pending
    // queue (one HTTP worker each) is bounded (candidates QA-13).
    for (const auto* option : {"--max-http-clients", "--pending-timeout-ms", "--max-pending-requests"}) {
        failures += check(!parse_error({"infernix-serve", "model.ninfer", option, "99999999999"}).empty(),
                          "an integer option past int's range was accepted");
    }
    failures += check(parse({"infernix-serve", "model.ninfer", "--max-pending-requests", "1024"}).max_pending_requests == 1024,
                      "--max-pending-requests 1024 refused");
    failures += check(!parse_error({"infernix-serve", "model.ninfer", "--max-pending-requests", "1025"}).empty(),
                      "--max-pending-requests past 1024 accepted");
    // RX-809: a scoring server scores one request at a time, so its lifetime slots are that one plus the pending
    // ones, whatever the generation lanes say; a generation server counts its lanes and decision lanes.
    {
        const ServeOptions generating = parse({"infernix-serve", "model.ninfer", "--max-concurrency", "4",
                                               "--decision-lanes", "1", "--max-pending-requests", "2"});
        failures += check(request_lifetime_capacity(generating) == 7, "a generation server's request slots are not lanes + pending");
        const ServeOptions scoring = parse({"infernix-serve", "model.ninfer", "--causal-scoring", "--max-concurrency", "4",
                                            "--max-pending-requests", "2"});
        failures += check(scoring.causal_scoring && request_lifetime_capacity(scoring) == 3,
                          "a scoring server's request slots are not one plus --max-pending-requests");
        // RX-1170: a scoring start has no prefix cache, so a cache file in a directory that does not exist is not a
        // start failure there (a generation start refuses it before loading anything).
        const std::string missing_directory = "no-such-directory-rx-1170/prefix.cache";
        failures += check(parse_error({"infernix-serve", "model.ninfer", "--causal-scoring", "--prefix-cache-file",
                                       missing_directory})
                              .empty(),
                          "a scoring start was refused for a prefix cache file it never uses");
        failures += check(!parse_error({"infernix-serve", "model.ninfer", "--prefix-cache-file", missing_directory}).empty(),
                          "a generation start accepted a prefix cache file in a missing directory");
    }
    // --max-context auto: the Engine sizes the context at startup (make_engine_options carries it); the KV
    // capacity defaults to automatic even without the prefix cache, and an explicit one is the search's ceiling.
    {
        const ServeOptions sized = parse({"infernix-serve", "model.ninfer", "--max-context", "auto"});
        const infernix::EngineOptions engine = make_engine_options(sized);
        failures += check(sized.max_context_auto && engine.max_context_auto &&
                              sized.kv_capacity.mode == infernix::KvCapacityMode::Automatic,
                          "--max-context auto does not reach the Engine with an automatic KV capacity");
        const ServeOptions uncached =
            parse({"infernix-serve", "model.ninfer", "--max-context", "auto", "--no-prefix-reuse"});
        failures += check(uncached.kv_capacity.mode == infernix::KvCapacityMode::Automatic,
                          "--max-context auto without the prefix cache did not size the KV pool automatically");
        const ServeOptions bounded =
            parse({"infernix-serve", "model.ninfer", "--max-context", "auto", "--kv-capacity", "4096"});
        failures += check(bounded.max_context_auto && bounded.kv_capacity.explicit_tokens == 4096,
                          "--max-context auto refused an explicit KV capacity below its starting point");
        failures += check(!parse({"infernix-serve", "model.ninfer"}).max_context_auto &&
                              !parse_error({"infernix-serve", "model.ninfer", "--max-context", "automatic"}).empty(),
                          "--max-context accepted a word other than auto");
    }
    // --plan FILE: the start's options as given, plus where the plan goes; the Engine's options are the
    // start's (make_engine_options), so the plan sizes that start.
    {
        const ServeOptions planned = parse({"infernix-serve", "model.ninfer", "--plan", "plan.json", "--max-context",
                                            "65536", "--max-concurrency", "2", "--kv-dtype", "int8", "--lossless"});
        const infernix::EngineOptions engine = make_engine_options(planned);
        failures += check(planned.plan_path == std::filesystem::path("plan.json") && planned.max_context == 65536 &&
                              planned.max_concurrency == 2,
                          "--plan keeps the other launch options");
        failures += check(engine.artifact_path == std::filesystem::path("model.ninfer") && engine.max_context == 65536 &&
                              engine.max_concurrency == 2 && engine.kv_cache == infernix::KvCacheStorage::Int8Group64 &&
                              engine.lossless && !engine.fast_paths,
                          "the planned Engine options are the start's");
        failures += check(parse({"infernix-serve", "model.ninfer"}).plan_path.empty(), "no --plan: a start");
        const ServeOptions beside = parse({"infernix-serve", "model.ninfer", "--plan", "plan.json", "--plan-freed-vram-mib",
                                           "31729", "--plan-freed-ram-mib", "77113"});
        failures += check(beside.plan_release.vram_bytes == (31729ULL << 20) && beside.plan_release.ram_bytes == (77113ULL << 20) &&
                              planned.plan_release.vram_bytes == 0 && planned.plan_release.ram_bytes == 0,
                          "the memory a plan counts as free");
        failures += check(!parse_error({"infernix-serve", "model.ninfer", "--plan-freed-ram-mib", "0"}).empty() &&
                              !parse_error({"infernix-serve", "model.ninfer", "--plan-freed-vram-mib", "0"}).empty() &&
                              !parse_error({"infernix-serve", "model.ninfer", "--plan-freed-ram-mib", "1"}).empty() &&
                              !parse_error({"infernix-serve", "model.ninfer", "--plan-freed-vram-mib", "1"}).empty() &&
                              !parse_error({"infernix-serve", "model.ninfer", "--plan", "p.json", "--plan-freed-vram-mib",
                                            "18446744073709551615"}).empty(),
                          "a start took memory as freed, or a size overflowed");
        failures += check(!parse_error({"infernix-serve", "model.ninfer", "--plan"}).empty(),
                          "--plan without a file accepted");
        failures += check(serve_usage_text("infernix-serve").find("--plan FILE") != std::string::npos,
                          "serving help omits --plan");
    }
    const auto archive = parse({"infernix-serve", "model.ninfer", "--spec", "mtp", "--draft-tokens",
                                "5", "--ngram-draft-tokens", "63", "--ngram-archive-mib", "512",
                                "--ngram-session-mib", "128", "--ngram-native-sessions"});
    failures += check(archive.speculative.ngram_archive_bytes == (512ULL << 20) &&
                          archive.speculative.ngram_session_bytes == (128ULL << 20) &&
                          archive.ngram_native_sessions,
                      "archive capacities or native opt-in not preserved");
    for (const auto& extra : std::vector<std::vector<std::string>>{
             {"--ngram-native-sessions"},
             {"--ngram-archive-mib", "64"},
             {"--ngram-archive-mib", "512", "--ngram-session-mib", "0"},
             {"--ngram-archive-mib", "18446744073709551615"}}) {
        std::vector<std::string> args{"infernix-serve",
                                      "model.ninfer",
                                      "--spec",
                                      "mtp",
                                      "--draft-tokens",
                                      "5",
                                      "--ngram-draft-tokens",
                                      "63"};
        args.insert(args.end(), extra.begin(), extra.end());
        bool rejected = false;
        try {
            (void)parse(args);
        } catch (const std::invalid_argument&) { rejected = true; }
        failures += check(rejected, "invalid archive contract admitted");
    }
    // IC-D234: --spec auto (the default) copies by itself, so it takes an archive without --ngram-draft-tokens; with
    // copies off, or a named drafter and none, there is nothing to archive.
    failures += check(parse_error({"infernix-serve", "model.ninfer", "--ngram-archive-mib", "512",
                                   "--ngram-session-mib", "128"}).empty(),
                      "the archive beside the default --spec auto was refused");
    failures += check(!parse_error({"infernix-serve", "model.ninfer", "--ngram-archive-mib", "512",
                                    "--ngram-draft-tokens", "0"}).empty() &&
                          !parse_error({"infernix-serve", "model.ninfer", "--spec", "off", "--ngram-archive-mib", "512"}).empty(),
                      "an archive without copies was accepted");
    const auto ngram = parse({"infernix-serve", "model.ninfer", "--spec", "dflash2", "--draft-tokens",
                              "5", "--ngram-draft-tokens", "15", "--ngram-min-match", "12"});
    failures +=
        check(ngram.speculative.ngram_draft_tokens == 15 && ngram.speculative.draft_tokens == 5 &&
                  ngram.speculative.ngram_min_match == 12,
              "ngram and neural widths were not kept separate");
    const auto ngram_tree = parse({"infernix-serve", "model.ninfer", "--spec", "dflash2", "--draft-tokens", "5",
                                   "--ngram-draft-tokens", "31", "--ngram-tree-nodes", "16"});
    failures += check(ngram_tree.speculative.ngram_tree_nodes == 16 && ngram_tree.speculative.ngram_draft_tokens == 31,
                      "--ngram-tree-nodes was not kept");
    for (const auto& tail : std::vector<std::vector<std::string>>{{"--ngram-tree-nodes", "16"},
                                                                  {"--ngram-draft-tokens", "15", "--ngram-tree-nodes", "3"},
                                                                  {"--ngram-draft-tokens", "15", "--ngram-tree-nodes", "33"}}) {
        std::vector<std::string> arguments{"infernix-serve", "model.ninfer", "--spec", "dflash2", "--draft-tokens", "5"};
        arguments.insert(arguments.end(), tail.begin(), tail.end());
        bool rejected = false;
        try {
            (void)parse(arguments);
        } catch (const std::invalid_argument&) { rejected = true; }
        failures += check(rejected, "n-gram trees without copies or outside 4..32 were admitted");
    }
    const auto ngram_auto = parse({"infernix-serve", "model.ninfer", "--spec", "dflash2", "--draft-tokens",
                                   "auto", "--ngram-draft-tokens", "auto"});
    failures += check(ngram_auto.speculative.ngram_draft_tokens_auto &&
                          ngram_auto.speculative.ngram_draft_tokens == 0,
                      "the automatic ngram window was not selected");
    // A window startup chooses takes the given minimum match, so its range holds there too.
    for (const auto& chosen : std::vector<std::vector<std::string>>{
             {"--spec", "auto"}, {"--spec", "dflash2", "--draft-tokens", "auto", "--ngram-draft-tokens", "auto"}}) {
        for (const std::string minimum : {"3", "4", "64", "65"}) {
            std::vector<std::string> arguments{"infernix-serve", "model.ninfer", "--ngram-min-match", minimum};
            arguments.insert(arguments.end(), chosen.begin(), chosen.end());
            std::string refusal;
            try {
                (void)parse(arguments);
            } catch (const std::invalid_argument& error) { refusal = error.what(); }
            const bool in_range = minimum == "4" || minimum == "64";
            failures += check(in_range ? refusal.empty() : refusal.find("minimum match") != std::string::npos,
                              "the minimum match's range beside an automatic ngram window");
        }
    }
    for (const auto& tail : std::vector<std::vector<std::string>>{{"--ngram-draft-tokens", "128"},
                                                                  {"--ngram-draft-tokens", "sometimes"},
                                                                  {"--ngram-min-match", "3"},
                                                                  {"--spec", "none"}}) {
        std::vector<std::string> arguments{"infernix-serve",
                                           "model.ninfer",
                                           "--spec",
                                           "dflash2",
                                           "--draft-tokens",
                                           "5",
                                           "--ngram-draft-tokens",
                                           "15"};
        arguments.insert(arguments.end(), tail.begin(), tail.end());
        bool rejected = false;
        try {
            (void)parse(arguments);
        } catch (const std::invalid_argument&) { rejected = true; }
        failures += check(rejected, "unsupported ngram configuration admitted");
    }
    // ngram with concurrency>1 is admitted for every backend at every width 1..63.
    for (const std::string backend : {"mtp", "dflash", "dflash2"}) {
        for (const std::string width : {"15", "31", "63"}) {
            const auto concurrent =
                parse({"infernix-serve", "model.ninfer", "--spec", backend, "--draft-tokens", "3",
                       "--ngram-draft-tokens", width, "--max-concurrency", "4"});
            failures += check(concurrent.speculative.ngram_draft_tokens ==
                                      static_cast<std::uint32_t>(std::stoul(width)) &&
                                  concurrent.max_concurrency == 4,
                              "ngram with concurrency>1 was not admitted");
        }
    }

    // --prefill-groups: on by default; off and on parse, anything else is refused.
    failures += check(parse({"infernix-serve", "model.ninfer"}).prefill_groups &&
                          !parse({"infernix-serve", "model.ninfer", "--prefill-groups", "off"}).prefill_groups &&
                          parse({"infernix-serve", "model.ninfer", "--prefill-groups", "off", "--prefill-groups", "on"})
                              .prefill_groups,
                      "--prefill-groups must default to on and parse off and on");
    {
        bool rejected = false;
        try {
            (void)parse({"infernix-serve", "model.ninfer", "--prefill-groups", "auto"});
        } catch (const std::invalid_argument&) {
            rejected = true;
        }
        failures += check(rejected, "--prefill-groups must refuse a value other than on or off");
    }
    // --decision-lanes adds decision-only lanes beside --max-concurrency, within the 8-lane limit.
    {
        const auto lanes = parse({"infernix-serve", "model.ninfer", "--max-concurrency", "3",
                                  "--decision-lanes", "1"});
        failures += check(lanes.max_concurrency == 3 && lanes.decision_lanes == 1 &&
                              parse({"infernix-serve", "model.ninfer"}).decision_lanes == 0,
                          "--decision-lanes did not parse beside --max-concurrency (default 0)");
        failures += check(parse({"infernix-serve", "model.ninfer", "--max-concurrency", "7",
                                 "--decision-lanes", "1"})
                                  .decision_lanes == 1,
                          "seven general lanes and one decision lane were refused");
        failures += check(parse_error({"infernix-serve", "model.ninfer", "--max-concurrency", "7",
                                       "--decision-lanes", "2"})
                                  .find("at most 8") != std::string::npos,
                          "more than eight lanes in all were accepted");
        failures += check(serve_usage_text("infernix-serve").find("--decision-lanes") !=
                              std::string::npos,
                          "serving help omits --decision-lanes");
    }
    failures += check(parse({"infernix-serve", "model.ninfer", "--expert-tail-skip", "7"}).expert_tail_skip == 7 &&
                          parse({"infernix-serve", "model.ninfer"}).expert_tail_skip == 0,
                      "--expert-tail-skip did not parse (default off)");
    failures += check(parse({"infernix-serve", "model.ninfer"}).cpu_rates_saved &&
                          !parse({"infernix-serve", "model.ninfer", "--cpu-rates", "measure"}).cpu_rates_saved &&
                          parse({"infernix-serve", "model.ninfer", "--cpu-rates", "saved"}).cpu_rates_saved,
                      "--cpu-rates did not parse (default saved)");
    {
        bool rejected = false;
        try {
            (void)parse({"infernix-serve", "model.ninfer", "--cpu-rates", "sometimes"});
        } catch (const std::invalid_argument&) { rejected = true; }
        failures += check(rejected, "--cpu-rates accepted a value other than saved or measure");
    }
    {
        // --tolerant-tool-calls on|off; unset, it follows the loaded model: on for Qwen4-35B-A3B, off for every other.
        const auto resolved = [&](std::vector<std::string> arguments, const char* architecture) {
            infernix::serve::ServeOptions options = parse(arguments);
            infernix::serve::resolve_model_defaults(options, architecture);
            return options.tolerant_tool_calls;
        };
        failures += check(resolved({"infernix-serve", "model.ninfer"}, "Qwen4MoeForCausalLM") == true &&
                              resolved({"infernix-serve", "model.ninfer"}, "Qwen4ExpForCausalLM") == false &&
                              resolved({"infernix-serve", "model.ninfer"}, "Qwen3_5ForCausalLM") == false &&
                              resolved({"infernix-serve", "model.ninfer", "--tolerant-tool-calls", "off"},
                                       "Qwen4MoeForCausalLM") == false &&
                              resolved({"infernix-serve", "model.ninfer", "--tolerant-tool-calls", "on"},
                                       "Qwen3_5ForCausalLM") == true,
                          "--tolerant-tool-calls follows the model unless given");
        bool rejected = false;
        try {
            (void)parse({"infernix-serve", "model.ninfer", "--tolerant-tool-calls", "yes"});
        } catch (const std::invalid_argument&) { rejected = true; }
        failures += check(rejected, "--tolerant-tool-calls accepted a value other than on or off");
    }
    {
        // Mistral 5 always reasons: thinking off for every request would refuse them all.
        const auto start = [&](const char* architecture, std::vector<std::string> arguments) {
            try {
                infernix::serve::refuse_unsupported_options(parse(arguments), architecture);
            } catch (const std::invalid_argument& error) { return std::string(error.what()); }
            return std::string();
        };
        failures += check(start("MistralLarge5ForCausalLM", {"infernix-serve", "model.infernix", "--no-thinking"})
                                  .find("--reasoning-effort low") != std::string::npos,
                          "Mistral 5 started with --no-thinking");
        failures += check(start("MistralLarge5ForCausalLM", {"infernix-serve", "model.infernix", "--reasoning-effort", "none"})
                                  .find("--reasoning-effort low") != std::string::npos,
                          "Mistral 5 started with --reasoning-effort none");
        failures += check(start("MistralLarge5ForCausalLM", {"infernix-serve", "model.infernix", "--reasoning-effort", "low"}).empty(),
                          "the effort the refusal names is refused itself");
        failures += check(start("MistralLarge5ForCausalLM", {"infernix-serve", "model.infernix"}).empty() &&
                              start("Qwen3_5ForCausalLM", {"infernix-serve", "model.infernix", "--no-thinking"}).empty(),
                          "a start without --no-thinking, or of another model, was refused");
    }
    {
        // A model without saved rates refuses an explicit selection.
        const auto refused_for = [&](const char* architecture, std::vector<std::string> arguments) {
            try {
                infernix::serve::refuse_unsupported_options(parse(arguments), architecture);
            } catch (const std::invalid_argument& error) {
                return std::string(error.what()).find("--cpu-rates") != std::string::npos;
            }
            return false;
        };
        failures += check(!refused_for("MistralLarge5ForCausalLM", {"infernix-serve", "model.infernix", "--cpu-rates", "measure"}),
                          "Mistral 5 refused --cpu-rates");
        failures += check(!refused_for("Qwen4ExpForCausalLM", {"infernix-serve", "model.ninfer", "--cpu-rates", "measure"}),
                          "Flash-Next refused --cpu-rates");
        failures += check(!refused_for("Qwen4MoeForCausalLM", {"infernix-serve", "model.ninfer", "--cpu-rates", "measure"}),
                          "the Qwen4 start's other architecture (Qwen4-35B-A3B) refused --cpu-rates");
        for (const char* architecture : {"Qwen3_5ForCausalLM", "Qwen3_5MoeForCausalLM", "Inkling2LoopForCausalLM"}) {
            failures += check(refused_for(architecture, {"infernix-serve", "model.ninfer", "--cpu-rates", "saved"}),
                              (std::string(architecture) + " accepted --cpu-rates, which it never reads").c_str());
            failures += check(!refused_for(architecture, {"infernix-serve", "model.ninfer"}),
                              (std::string(architecture) + " refused the --cpu-rates default").c_str());
        }
    }
    failures += check(parse({"infernix-serve", "model.ninfer", "--expert-a4-activations"}).expert_a4_activations &&
                          !parse({"infernix-serve", "model.ninfer"}).expert_a4_activations,
                      "--expert-a4-activations did not parse (default off)");
    failures += check(parse({"infernix-serve", "model.ninfer", "--a16-activations"}).expert_a16_activations &&
                          !parse({"infernix-serve", "model.ninfer"}).expert_a16_activations,
                      "--a16-activations did not parse (default off)");
    failures += check(parse({"infernix-serve", "model.ninfer", "--a8-activations"}).a8_activations &&
                          !parse({"infernix-serve", "model.ninfer"}).a8_activations,
                      "--a8-activations did not parse (default off)");
    failures += check(parse({"infernix-serve", "model.ninfer", "--q8-weights"}).q8_weights &&
                          !parse({"infernix-serve", "model.ninfer"}).q8_weights,
                      "--q8-weights did not parse (default off)");
    failures += check(make_engine_options(parse({"infernix-serve", "model.infernix", "--weights", "mixed8"}))
                          .dense_weights == infernix::DenseWeights::Mixed8, "Mistral 5 mixed8 weight selection");
    failures += check(make_engine_options(parse({"infernix-serve", "model.infernix", "--lossless"}))
                          .dense_weights == infernix::DenseWeights::Automatic &&
                      make_engine_options(parse({"infernix-serve", "model.infernix", "--weights", "dense8"}))
                          .dense_weights == infernix::DenseWeights::Dense8, "omitted versus explicit Mistral weights");
    failures += check(parse({"infernix-serve", "model.ninfer", "--embedding-host"}).embedding_host &&
                          !parse({"infernix-serve", "model.ninfer"}).embedding_host,
                      "--embedding-host did not parse (default off)");

    const auto mtp_ngram = parse({"infernix-serve", "model.ninfer", "--spec", "mtp", "--draft-tokens",
                                  "3", "--ngram-draft-tokens", "15"});
    failures += check(mtp_ngram.speculative.draft_tokens == 3 &&
                          mtp_ngram.speculative.ngram_draft_tokens == 15,
                      "MTP and ngram widths were not kept separate");
    for (const std::string backend : {"mtp", "dflash", "dflash2"}) {
        const int neural_limit = backend == "mtp" ? 7 : 15;
        for (int neural = 1; neural <= neural_limit; ++neural) {
            for (int lookup = 1; lookup <= 63; ++lookup) {
                const auto options =
                    parse({"infernix-serve", "model.ninfer", "--spec", backend, "--draft-tokens",
                           std::to_string(neural), "--ngram-draft-tokens", std::to_string(lookup)});
                failures += check(options.speculative.draft_tokens == neural &&
                                      options.speculative.ngram_draft_tokens == lookup,
                                  "valid neural/ngram width pair changed");
            }
        }
        for (const auto& tail : std::vector<std::vector<std::string>>{
                 {"--draft-tokens", std::to_string(neural_limit + 1)},
                 {"--ngram-draft-tokens", "-1"},
                 {"--ngram-draft-tokens", "128"}, // a model may take fewer
                 {"--ngram-min-match", "65"}}) {
            std::vector<std::string> arguments{"infernix-serve",
                                               "model.ninfer",
                                               "--spec",
                                               backend,
                                               "--draft-tokens",
                                               "3",
                                               "--ngram-draft-tokens",
                                               "15"};
            arguments.insert(arguments.end(), tail.begin(), tail.end());
            bool rejected = false;
            try {
                (void)parse(arguments);
            } catch (const std::invalid_argument&) { rejected = true; }
            failures += check(rejected, "unsupported neural/ngram pair admitted");
        }
        // --draft-tokens auto with every drafter, the ceiling left to the Engine.
        const auto automatic =
            parse({"infernix-serve", "model.ninfer", "--spec", backend, "--draft-tokens", "auto"});
        failures += check(automatic.speculative.draft_tokens_auto && automatic.speculative.draft_tokens == 0,
                          "--draft-tokens auto did not select the automatic length");
        const auto wide_single =
            parse({"infernix-serve", "model.ninfer", "--spec", backend, "--draft-tokens", "3",
                   "--ngram-draft-tokens", "63", "--max-concurrency", "1"});
        failures += check(wide_single.speculative.ngram_draft_tokens == 63,
                          "wide ngram rejected at concurrency one");
        const auto disabled =
            parse({"infernix-serve", "model.ninfer", "--spec", backend, "--draft-tokens", "3",
                   "--ngram-draft-tokens", "0", "--max-concurrency", "8"});
        failures += check(disabled.speculative.ngram_draft_tokens == 0,
                          "disabled ngram changed multi-slot configuration");
    }
    // Qwen3.8-Flash-Next's DFlash2 drafter is a companion artifact named by path, with dflash2 only.
    const auto companion = parse({"infernix-serve", "model.infernix", "--spec", "dflash2", "--draft-tokens", "5",
                                  "--draft-model", "drafter.infernix", "--lm-head-draft"});
    failures += check(companion.speculative.draft_model == std::filesystem::path("drafter.infernix") &&
                          companion.speculative.draft_tokens == 5 &&
                          companion.speculative.proposal_head == infernix::ProposalHead::Optimized,
                      "--draft-model did not keep the companion artifact");
    {
        bool rejected = false;
        try {
            (void)parse({"infernix-serve", "model.infernix", "--spec", "mtp", "--draft-tokens", "3", "--draft-model",
                         "drafter.infernix"});
        } catch (const std::invalid_argument&) { rejected = true; }
        failures += check(rejected, "--draft-model admitted without --spec dflash2");
    }
    // A DSpine drafter: its own artifact by path, which --spec dspine requires.
    const auto dspine = parse({"infernix-serve", "model.ninfer", "--spec", "dspine", "--draft-tokens", "auto",
                               "--ngram-draft-tokens", "auto", "--draft-model", "dspine.ninfer"});
    failures += check(dspine.speculative.backend == infernix::SpeculativeBackend::DSpine &&
                          dspine.speculative.draft_model == std::filesystem::path("dspine.ninfer") &&
                          dspine.speculative.draft_tokens_auto && dspine.speculative.ngram_draft_tokens_auto,
                      "--spec dspine did not keep its drafter, --draft-tokens auto and --ngram-draft-tokens auto");
    {
        bool rejected = false;
        try {
            (void)parse({"infernix-serve", "model.ninfer", "--spec", "dspine", "--draft-tokens", "7"});
        } catch (const std::invalid_argument&) { rejected = true; }
        failures += check(rejected, "--spec dspine admitted a missing drafter");
    }
    // The model decides the drafting head and trees: Qwen3.5's DSpine startup refuses both, Qwen4's DSpine2 runs both.
    const auto dspine_full = parse({"infernix-serve", "model.ninfer", "--spec", "dspine", "--draft-tokens", "7",
                                    "--draft-model", "dspine.ninfer", "--lm-head-draft", "--draft-tree-nodes", "auto"});
    failures += check(dspine_full.speculative.draft_tree_auto &&
                          dspine_full.speculative.proposal_head == infernix::ProposalHead::Optimized,
                      "--spec dspine did not keep --lm-head-draft and trees for the model to decide");
    // DFlash2 tree table: entry c applies to rounds of c rows and the last entry to larger batches.
    using TreeTable  = std::array<std::uint32_t, infernix::kMaximumConcurrency>;
    const auto table = parse({"infernix-serve", "model.ninfer", "--spec", "dflash2", "--draft-tokens",
                              "7", "--draft-tree-nodes", "20,12,10,0", "--max-concurrency", "8"});
    failures += check(table.speculative.draft_tree_nodes == TreeTable{20, 12, 10, 0, 0, 0, 0, 0} &&
                          table.speculative.draft_tree_paths == 8,
                      "tree table or default path cap changed");
    const auto single =
        parse({"infernix-serve", "model.ninfer", "--spec", "dflash2", "--draft-tokens", "7",
               "--draft-tree-nodes", "9", "--draft-tree-paths", "2"});
    failures += check(single.speculative.draft_tree_nodes == TreeTable{9, 9, 9, 9, 9, 9, 9, 9} &&
                          single.speculative.draft_tree_paths == 2,
                      "a single tree entry did not apply to every batch size");
    const auto tree_auto = parse({"infernix-serve", "model.ninfer", "--spec", "dflash2",
                                  "--draft-tokens", "7", "--draft-tree-nodes", "auto"});
    const auto tree_off = parse({"infernix-serve", "model.ninfer", "--spec", "dflash2", "--draft-tokens", "auto", "--draft-tree-nodes", "0"});
    failures += check(tree_off.speculative.draft_trees_off && !tree_off.speculative.draft_tree_auto &&
                          tree_off.speculative.draft_tree_nodes == TreeTable{} && !tree_auto.speculative.draft_trees_off &&
                          !table.speculative.draft_trees_off,
                      "--draft-tree-nodes 0 asks for chains");
    failures += check(tree_auto.speculative.draft_tree_auto &&
                          tree_auto.speculative.draft_tree_nodes == TreeTable{},
                      "auto did not select automatic tree widths");
    const auto replaced =
        parse({"infernix-serve", "model.ninfer", "--spec", "dflash2", "--draft-tokens", "7",
               "--draft-tree-nodes", "auto", "--draft-tree-nodes", "12"});
    failures += check(!replaced.speculative.draft_tree_auto &&
                          replaced.speculative.draft_tree_nodes ==
                              TreeTable{12, 12, 12, 12, 12, 12, 12, 12},
                      "a later tree table did not replace auto");
    for (const auto& tail : std::vector<std::vector<std::string>>{
             {"--draft-tree-nodes", "8"}, // below draft tokens + 2
             {"--draft-tree-nodes", "129"}, // a model may take fewer: the option matrix
             {"--draft-tree-nodes", "12,,0"},
             {"--draft-tree-nodes", "12,12,12,12,12,12,12,12,12"},
             {"--draft-tree-nodes", "12x"},
             {"--draft-tree-nodes", "12", "--draft-tree-paths", "1"},
             {"--draft-tree-nodes", "12", "--draft-tree-paths", "9"},
             {"--draft-tree-nodes", "Auto"}}) {
        std::vector<std::string> arguments{"infernix-serve", "model.ninfer",   "--spec",
                                           "dflash2",      "--draft-tokens", "7"};
        arguments.insert(arguments.end(), tail.begin(), tail.end());
        bool rejected = false;
        try {
            (void)parse(arguments);
        } catch (const std::invalid_argument&) { rejected = true; }
        failures += check(rejected, "unsupported tree table admitted");
    }
    // DFlash v1 rounds verify trees too (ops::candidate_tree over the head's independent positions).
    for (const char* table : {"12", "auto"}) {
        bool admitted = true;
        try {
            (void)parse({"infernix-serve", "model.ninfer", "--spec", "dflash2", "--draft-tokens", "7",
                         "--draft-tree-nodes", table, "--spec", "dflash"});
        } catch (const std::invalid_argument&) { admitted = false; }
        failures += check(admitted, (std::string("a DFlash tree table was refused: ") + table).c_str());
    }
    const ServeOptions defaults = parse({"infernix-serve", "model.ninfer"});
    failures += check(defaults.speculative.ngram_draft_tokens == 0,
                      "ngram is unexpectedly enabled by default");
    failures += check(defaults.allow_prefix_reuse, "prefix reuse is not enabled by default");
    failures +=
        check(!defaults.preserve_thinking, "thinking history is unexpectedly preserved by default");
    failures += check(!defaults.enable_vision, "Vision is not disabled by default");
    failures += check(defaults.vision_offload == infernix::VisionOffload::Auto, "Vision offload is not auto by default");
    failures += check(defaults.vision_max_merged_tokens == 32768,
                      "merged Vision token default mismatch");
    failures += check(defaults.request_log_jsonl.empty(),
                      "request JSONL logging is not disabled by default");
    failures += check(defaults.context_cost_presets.empty(),
                      "external context-cost presets are unexpectedly configured by default");
    failures += check(defaults.log_stats_interval_ms == 5000,
                      "periodic throughput interval default mismatch");
    failures += check(defaults.media_cache_bytes == infernix::kDefaultMediaCacheBytes &&
                          defaults.media_live_bytes == infernix::kDefaultMediaLiveBytes &&
                          defaults.media_preprocess_threads == 0,
                      "media preparation resource defaults mismatch");
    failures += check(defaults.context_cache.enabled, "the prefix cache is not the default");
    failures += check(defaults.kv_capacity.mode == infernix::KvCapacityMode::Automatic &&
                          !defaults.vram_headroom_bytes,
                      "default KV capacity is not sized to free VRAM for the hybrid cache");
    failures += check(!defaults.context_cache.host_capacity_bytes.has_value(),
                      "default Host context capacity was resolved before Engine startup");
    failures += check(defaults.speculative.backend == infernix::SpeculativeBackend::None &&
                          defaults.speculative.backend_auto && defaults.speculative.draft_tokens_auto,
                      "speculative decoding is not --spec auto --draft-tokens auto by default");
    failures += check(defaults.response_store_max_records == kDefaultResponseStoreRecords &&
                          defaults.response_store_max_bytes == kDefaultResponseStoreBytes,
                      "Responses store defaults mismatch");
    failures += check(!defaults.model_id_override.has_value(),
                      "model id override is unexpectedly configured by default");
    failures += check(!defaults.default_thinking_budget,
                      "thinking budget is unexpectedly limited by default");
    failures += check(
        !defaults.sampling_overrides.temperature && !defaults.sampling_overrides.top_p &&
            !defaults.sampling_overrides.top_k && !defaults.sampling_overrides.presence_penalty &&
            !defaults.sampling_overrides.frequency_penalty,
        "server defaults unexpectedly override registered model sampling");
    failures += check(resolve_public_model_id(defaults, "artifact-model") == "artifact-model",
                      "artifact model id was not selected by default");

    failures += check(parse({"infernix-serve", "model.ninfer"}).logits_dtype == infernix::LogitsDtype::FP32,
                      "serve logits are not FP32 by default");
    failures += check(parse({"infernix-serve", "model.ninfer", "--logits-dtype", "bf16"}).logits_dtype ==
                          infernix::LogitsDtype::BF16,
                      "--logits-dtype bf16 did not select BF16 logits");
    const ServeOptions fp8 = parse({"infernix-serve", "model.ninfer", "--kv-dtype", "fp8"});
    failures += check(fp8.kv_cache == infernix::KvCacheStorage::Fp8E4M3Row256,
                      "--kv-dtype fp8 did not select row-scaled E4M3 KV");
    const ServeOptions nvfp4 = parse({"infernix-serve", "model.ninfer", "--kv-dtype", "nvfp4"});
    failures += check(nvfp4.kv_cache == infernix::KvCacheStorage::Nvfp4Group16,
                      "--kv-dtype nvfp4 did not select group-16 NVFP4 KV");
    const ServeOptions k8v4 = parse({"infernix-serve", "model.ninfer", "--kv-dtype", "k8v4"});
    failures += check(k8v4.kv_cache == infernix::KvCacheStorage::Fp8KeyNvfp4Value,
                      "--kv-dtype k8v4 did not select asymmetric K8V4 KV");
    {
        std::string message;
        try {
            (void)parse({"infernix-serve", "model.ninfer", "--kv-dtype", "vq2"});
        } catch (const std::invalid_argument& error) { message = error.what(); }
        failures += check(message == "invalid kv-dtype: vq2 (must be bf16, bf16p, int8, fp8, fp8-blocked, nvfp4, k8v4 or k4v2)",
                          "the server did not refuse an unknown --kv-dtype with the formats it takes");
    }
    failures += check(parse({"infernix-serve", "model.ninfer", "--kv-dtype", "k4v2"}).kv_cache ==
                          infernix::KvCacheStorage::Q4KeyVq2Value,
                      "--kv-dtype k4v2 did not select 4-bit K / 2-bit V KV");
    failures += check(parse({"infernix-serve", "model.ninfer", "--kv-dtype", "bf16p"}).kv_cache ==
                          infernix::KvCacheStorage::Bf16Packed,
                      "--kv-dtype bf16p did not select packed BF16 KV");
    failures += check(!parse({"infernix-serve", "model.ninfer"}).kv_window_cache &&
                          !parse({"infernix-serve", "model.ninfer", "--kv-window-dtype", "auto"}).kv_window_cache &&
                          parse({"infernix-serve", "model.ninfer", "--kv-window-dtype", "bf16"}).kv_window_cache ==
                              infernix::KvCacheStorage::BFloat16 &&
                          parse({"infernix-serve", "model.ninfer", "--kv-window-dtype", "int8"}).kv_window_cache ==
                              infernix::KvCacheStorage::Int8Group64,
                      "--kv-window-dtype did not parse (default auto)");
    {
        bool threw = false;
        try {
            (void)parse({"infernix-serve", "model.ninfer", "--kv-window-dtype", "nvfp4"});
        } catch (const std::invalid_argument&) { threw = true; }
        failures += check(threw, "--kv-window-dtype nvfp4 was accepted");
    }
    const std::string kv_help = serve_usage_text("infernix-serve");
    failures += check(kv_help.find("--kv-window-dtype") != std::string::npos, "serve help omits --kv-window-dtype");
    failures += check(kv_help.find("nvfp4") != std::string::npos &&
                          kv_help.find("k8v4") != std::string::npos &&
                          kv_help.find("k4v2") != std::string::npos &&
                          kv_help.find("bf16p") != std::string::npos,
                      "serve help omits a production KV storage mode");

    const ServeOptions model_alias =
        parse({"infernix-serve", "model.ninfer", "--model-id", "deployment-alias"});
    failures +=
        check(model_alias.model_id_override == "deployment-alias" &&
                  resolve_public_model_id(model_alias, "artifact-model") == "deployment-alias",
              "explicit model id did not override the artifact identity");

    failures += check(!parse({"infernix-serve", "model.ninfer"}).any_model_name &&
                          parse({"infernix-serve", "model.ninfer", "--any-model-name"}).any_model_name,
                      "--any-model-name is not an opt-in flag");

    const ServeOptions context_cost =
        parse({"infernix-serve", "model.ninfer", "--context-cost-presets", "local-costs.json"});
    failures += check(context_cost.context_cost_presets == "local-costs.json",
                      "--context-cost-presets did not preserve its path");

    // --ablate: its own path, alone and beside --context-cost-presets (an earlier draft of this option
    // split that option's branch, so --ablate checked the other path and always failed), and off by default.
    const ServeOptions ablate = parse({"infernix-serve", "model.ninfer", "--ablate", "refusal/sidecar.json"});
    failures += check(ablate.ablate_sidecar_path == std::filesystem::path("refusal/sidecar.json") &&
                          ablate.context_cost_presets.empty(),
                      "--ablate did not preserve its path on its own");
    const ServeOptions ablate_beside = parse({"infernix-serve", "model.ninfer", "--context-cost-presets",
                                              "local-costs.json", "--ablate", "refusal/sidecar.json"});
    failures += check(ablate_beside.ablate_sidecar_path == std::filesystem::path("refusal/sidecar.json") &&
                          ablate_beside.context_cost_presets == "local-costs.json",
                      "--ablate and --context-cost-presets did not each keep their own path");
    failures += check(parse({"infernix-serve", "model.ninfer"}).ablate_sidecar_path.empty(),
                      "--ablate is not off by default");
    {
        const auto conditional = parse({"infernix-serve", "model.ninfer", "--ablation-gate", "g.safetensors",
                                        "--dynamic-lora", "adapter"});
        failures += check(conditional.dynamic_ablation && conditional.lora_path.empty() &&
                              conditional.dynamic_lora_path == "adapter" && conditional.ablate_sidecar_path == "g.safetensors",
                          "a gate selects a conditional adapter in either flag order");
        for (const auto& conflict : std::vector<std::vector<std::string>>{
                 {"--ablate", "file"}, {"--dynamic-ablation", "off"}}) {
            std::vector<std::string> args{"infernix-serve", "model.ninfer", "--dynamic-lora", "adapter",
                                          "--ablation-gate", "gate"};
            args.insert(args.end(), conflict.begin(), conflict.end());
            failures += check(!parse_error(args).empty(), "conflicting dynamic LoRA flags must fail");
        }
        const auto beside = parse({"infernix-serve", "model.ninfer", "--dynamic-lora", "adapter", "--ablation-gate", "gate", "--lora", "harness", "--loop-adapter", "loop"});
        failures += check(beside.lora_path == "harness" && beside.dynamic_lora_path == "adapter" && beside.dynamic_ablation && beside.loop_adapter_path == "loop",
                          "an always-on adapter and a loop adapter stand beside a dynamic one");
        failures += check(!parse_error({"infernix-serve", "model.ninfer", "--dynamic-lora", "a"}).empty() &&
                              !parse_error({"infernix-serve", "model.ninfer", "--ablation-gate", "g"}).empty(),
                          "a dynamic LoRA needs both files");
    }
    // --dynamic-ablation: off by default; on and off parse (the Engine refuses on without --ablate), anything else is
    // refused.
    failures += check(!parse({"infernix-serve", "model.ninfer"}).dynamic_ablation &&
                          parse({"infernix-serve", "model.ninfer", "--ablate", "refusal/sidecar.json",
                                 "--dynamic-ablation", "on"})
                              .dynamic_ablation &&
                          !parse({"infernix-serve", "model.ninfer", "--dynamic-ablation", "on", "--dynamic-ablation",
                                  "off"})
                               .dynamic_ablation,
                      "--dynamic-ablation must default to off and parse on and off");
    {
        bool rejected = false;
        try {
            (void)parse({"infernix-serve", "model.ninfer", "--dynamic-ablation", "auto"});
        } catch (const std::invalid_argument&) {
            rejected = true;
        }
        failures += check(rejected, "--dynamic-ablation must refuse a value other than on or off");
    }
    // The loop adapter's options (docs/looped-qwen.md): off by default (the Engine takes 0 as its defaults); passes 1
    // to 8, a finite LoopCD weight of 0 or more; anything else is refused at parse.
    {
        const ServeOptions none = parse({"infernix-serve", "model.ninfer"});
        failures += check(none.loop_adapter_path.empty() && none.loop_passes == 0 && none.loop_default_passes == 0 &&
                              none.loop_cd_omega == 0.0F && !none.loop_prompt_split,
                          "the loop adapter's options must default to off");
        const ServeOptions looped =
            parse({"infernix-serve", "model.ninfer", "--loop-adapter", "adapters/looped", "--loop-passes", "4",
                   "--loop-default-passes", "2", "--loop-cd-omega", "0.15"});
        failures += check(looped.loop_adapter_path == std::filesystem::path("adapters/looped") &&
                              looped.loop_passes == 4 && looped.loop_default_passes == 2 &&
                              looped.loop_cd_omega == 0.15F,
                          "the loop adapter's options did not parse");
        failures += check(parse({"infernix-serve", "model.ninfer", "--loop-adapter", "adapters/looped",
                                 "--loop-prompt-split"})
                              .loop_prompt_split,
                          "--loop-prompt-split did not parse");
        const auto refused = [&](const std::string& option, const std::string& value) {
            try {
                (void)parse({"infernix-serve", "model.ninfer", option, value});
            } catch (const std::invalid_argument&) { return true; }
            return false;
        };
        for (const char* passes : {"0", "9", "12", "x", ""}) {
            const std::string message = std::string("loop passes '") + passes + "' were accepted";
            failures += check(refused("--loop-passes", passes) && refused("--loop-default-passes", passes),
                              message.c_str());
        }
        for (const char* omega : {"-0.1", "nan", "inf", "0.1x", ""}) {
            const std::string message = std::string("--loop-cd-omega '") + omega + "' was accepted";
            failures += check(refused("--loop-cd-omega", omega), message.c_str());
        }
        failures += check(refused("--loop-adapter", ""), "an empty --loop-adapter was accepted");
    }

    const ServeOptions thinking_budget =
        parse({"infernix-serve", "model.ninfer", "--default-thinking-budget", "37"});
    failures += check(thinking_budget.default_thinking_budget == 37,
                      "--default-thinking-budget did not preserve its positive value");
    bool zero_thinking_budget_rejected = false;
    try {
        (void)parse({"infernix-serve", "model.ninfer", "--default-thinking-budget", "0"});
    } catch (const std::invalid_argument&) { zero_thinking_budget_rejected = true; }
    failures += check(zero_thinking_budget_rejected, "zero --default-thinking-budget was accepted");
    failures += check(defaults.thinking_budget_message.empty(),
                      "thinking budget message is unexpectedly configured by default");
    const ServeOptions thinking_message =
        parse({"infernix-serve", "model.ninfer", "--thinking-budget-message",
               "Time to stop thinking. I must act now:"});
    failures += check(thinking_message.thinking_budget_message ==
                          "Time to stop thinking. I must act now:",
                      "--thinking-budget-message did not preserve its value");
    bool empty_thinking_message_rejected = false;
    try {
        (void)parse({"infernix-serve", "model.ninfer", "--thinking-budget-message", ""});
    } catch (const std::invalid_argument&) { empty_thinking_message_rejected = true; }
    failures += check(empty_thinking_message_rejected, "empty --thinking-budget-message accepted");

    bool empty_model_id_rejected = false;
    try {
        (void)parse({"infernix-serve", "model.ninfer", "--model-id", ""});
    } catch (const std::invalid_argument&) { empty_model_id_rejected = true; }
    failures += check(empty_model_id_rejected, "empty --model-id was accepted");

    const ServeOptions dflash = parse({"infernix-serve", "model.ninfer", "--spec", "dflash",
                                       "--draft-tokens", "15", "--lm-head-draft"});
    failures += check(dflash.speculative.backend == infernix::SpeculativeBackend::DFlash,
                      "--spec dflash did not select DFlash");
    failures += check(dflash.speculative.draft_tokens == 15,
                      "--draft-tokens did not preserve the DFlash window");
    failures += check(dflash.speculative.proposal_head == infernix::ProposalHead::Optimized,
                      "--lm-head-draft did not select the optimized proposal head");

    for (const auto k : {1U, 2U, 7U, 15U}) {
        const auto options = parse({"infernix-serve", "model.ninfer", "--spec", "dflash2",
                                    "--draft-tokens", std::to_string(k), "--lm-head-draft"});
        failures += check(options.speculative.backend == infernix::SpeculativeBackend::DFlash2 &&
                              options.speculative.draft_tokens == k &&
                              options.speculative.proposal_head == infernix::ProposalHead::Optimized,
                          "serve options did not preserve DFlash2 configuration");
    }

    // --spec auto leaves the drafter to the Engine (backend none until it reads the artifact), with an
    // automatic draft length and no drafter-specific cut; --draft-model and the drafter flags ride along.
    {
        const ServeOptions automatic =
            parse({"infernix-serve", "model.ninfer", "--spec", "auto", "--draft-tokens", "auto", "--lm-head-draft",
                   "--draft-model", "drafter.infernix", "--ngram-draft-tokens", "auto", "--draft-tree-nodes", "auto"});
        failures += check(automatic.speculative.backend_auto &&
                              automatic.speculative.backend == infernix::SpeculativeBackend::None &&
                              automatic.speculative.draft_tokens_auto &&
                              automatic.speculative.proposal_head == infernix::ProposalHead::Optimized &&
                              automatic.speculative.draft_model == "drafter.infernix",
                          "--spec auto did not leave the drafter to the Engine with its settings");
        failures += check(!parse({"infernix-serve", "model.ninfer", "--spec", "auto", "--draft-tokens", "auto", "--spec",
                                  "mtp", "--draft-tokens", "3"})
                               .speculative.backend_auto,
                          "a later --spec mtp kept --spec auto");
        failures += check(parse({"infernix-serve", "model.ninfer"}).speculative.proposal_head ==
                                  infernix::ProposalHead::Auto &&
                              parse({"infernix-serve", "model.ninfer", "--no-lm-head-draft"}).speculative.proposal_head ==
                                  infernix::ProposalHead::Full,
                          "the server's drafting head is not automatic by default, or --no-lm-head-draft was ignored");
        failures += check(parse({"infernix-serve", "model.ninfer"}).head_screens &&
                              !parse({"infernix-serve", "model.ninfer", "--no-head-screens"}).head_screens,
                          "the head screens are not on by default, or --no-head-screens was ignored");
        // The default: a --draft-model alone makes auto take it; --spec off decodes plain; one drafter's fixed
        // length still needs its --spec.
        const ServeOptions companion = parse({"infernix-serve", "model.ninfer", "--draft-model", "drafter.infernix"});
        failures += check(companion.speculative.backend_auto && companion.speculative.draft_model == "drafter.infernix",
                          "--draft-model without --spec did not ride with the default --spec auto");
        const ServeOptions off = parse({"infernix-serve", "model.ninfer", "--spec", "off"});
        failures += check(!off.speculative.backend_auto && off.speculative.backend == infernix::SpeculativeBackend::None,
                          "--spec off did not decode plain");
        failures += check(parse_error({"infernix-serve", "model.ninfer", "--draft-tokens", "3"}).find("--spec") !=
                              std::string::npos,
                          "a fixed --draft-tokens without --spec was accepted");
        // --spec auto implies --draft-tokens auto, its only length: a fixed one fails before or after it.
        const ServeOptions implied = parse({"infernix-serve", "model.ninfer", "--spec", "auto"});
        failures += check(implied.speculative.backend_auto && implied.speculative.draft_tokens_auto,
                          "--spec auto alone did not imply --draft-tokens auto");
        failures += check(parse_error({"infernix-serve", "model.ninfer", "--spec", "auto", "--draft-tokens", "3"})
                                  .find("--draft-tokens") != std::string::npos &&
                              parse_error({"infernix-serve", "model.ninfer", "--draft-tokens", "3", "--spec", "auto"})
                                  .find("--draft-tokens") != std::string::npos,
                          "--spec auto was accepted with a fixed --draft-tokens");
        failures += check(parse_error({"infernix-serve", "model.ninfer", "--spec", "auto", "--draft-tokens", "auto",
                                       "--spec-min-p", "0.5"})
                                  .find("--spec-min-p") != std::string::npos,
                          "--spec auto was accepted with one drafter's --spec-min-p");
        failures += check(!parse_error({"infernix-serve", "model.ninfer", "--spec", "automatic", "--draft-tokens",
                                        "auto"})
                               .empty(),
                          "an unknown --spec value was accepted");
    }

    const ServeOptions dflash_vision = parse(
        {"infernix-serve", "model.ninfer", "--spec", "dflash", "--draft-tokens", "15", "--vision"});
    failures += check(dflash_vision.enable_vision &&
                          dflash_vision.speculative.backend == infernix::SpeculativeBackend::DFlash &&
                          dflash_vision.speculative.draft_tokens == 15,
                      "serve options did not preserve combined DFlash and Vision features");

    const ServeOptions offload = parse({"infernix-serve", "model.ninfer", "--vision",
                                        "--vision-offload", "on", "--vision-max-merged", "512"});
    failures += check(offload.enable_vision && offload.vision_offload == infernix::VisionOffload::On,
                      "--vision-offload on did not reach serving options");
    failures += check(offload.vision_max_merged_tokens == 512,
                      "--vision-max-merged did not preserve its value");
    failures +=
        check(parse({"infernix-serve", "model.ninfer", "--vision-offload", "off"}).vision_offload ==
                  infernix::VisionOffload::Off,
              "--vision-offload off did not reach serving options");
    failures += check(parse({"infernix-serve", "model.ninfer", "--vision-offload", "auto"}).vision_offload ==
                          infernix::VisionOffload::Auto,
                      "--vision-offload auto (no --vision) is accepted");
    bool offload_without_vision_rejected = false;
    try {
        (void)parse({"infernix-serve", "model.ninfer", "--vision-offload", "on"});
    } catch (const std::invalid_argument&) { offload_without_vision_rejected = true; }
    failures +=
        check(offload_without_vision_rejected, "--vision-offload on without --vision was accepted");
    bool bad_offload_rejected = false;
    try {
        (void)parse({"infernix-serve", "model.ninfer", "--vision", "--vision-offload", "overlay"});
    } catch (const std::invalid_argument&) { bad_offload_rejected = true; }
    failures +=
        check(bad_offload_rejected, "--vision-offload accepted a value other than on or off");
    bool low_merged_rejected = false;
    try {
        (void)parse({"infernix-serve", "model.ninfer", "--vision-max-merged", "33"});
    } catch (const std::invalid_argument&) { low_merged_rejected = true; }
    failures += check(low_merged_rejected, "--vision-max-merged below 64 was accepted");
    bool high_merged_rejected = false;
    try {
        (void)parse({"infernix-serve", "model.ninfer", "--vision-max-merged", "40000"});
    } catch (const std::invalid_argument&) { high_merged_rejected = true; }
    failures += check(high_merged_rejected, "--vision-max-merged above 32768 was accepted");

    bool implicit_backend_rejected = false;
    try {
        (void)parse({"infernix-serve", "model.ninfer", "--draft-tokens", "3"});
    } catch (const std::invalid_argument&) { implicit_backend_rejected = true; }
    failures += check(implicit_backend_rejected, "--draft-tokens selected a backend implicitly");

    const ServeOptions configured = parse({"infernix-serve",
                                           "model.ninfer",
                                           "--no-prefix-reuse",
                                           "--vision",
                                           "--usage-chunk-choice",
                                           "--claude-code-usage-compat",
                                           "--max-concurrency",
                                           "4",
                                           "--max-pending-requests",
                                           "12",
                                           "--pending-timeout-ms",
                                           "2500",
                                           "--keep-alive-timeout-sec",
                                           "90",
                                           "--max-http-clients",
                                           "32",
                                           "--max-context",
                                           "4096",
                                           "--kv-capacity",
                                           "8192",
                                           "--log-stats-interval-ms",
                                           "0",
                                           "--log-stats-panel",
                                           "off",
                                           "--preserve-thinking",
                                           "--restore-reasoning",
                                           "--media-cache-mib",
                                           "256",
                                           "--media-live-mib",
                                           "512",
                                           "--media-preprocess-threads",
                                           "6"});
    failures += check(!configured.allow_prefix_reuse,
                      "--no-prefix-reuse did not disable server prefix reuse");
    failures += check(!configured.context_cache.enabled &&
                          configured.context_cache.host_capacity_bytes ==
                              defaults.context_cache.host_capacity_bytes &&
                          configured.context_cache.hybrid.device_snapshot_slots ==
                              defaults.context_cache.hybrid.device_snapshot_slots,
                      "--no-prefix-reuse changed context capacities or retained cache enablement");
    failures += check(configured.enable_vision, "--vision did not enable Vision");
    failures += check(configured.usage_chunk_choice,
                      "--usage-chunk-choice did not reach serving options");
    failures += check(configured.claude_code_usage_compat,
                      "--claude-code-usage-compat did not reach serving options");
    failures += check(configured.preserve_thinking == true,
                      "--preserve-thinking did not reach serving options");
    failures += check(configured.restore_reasoning && !defaults.restore_reasoning,
                      "--restore-reasoning did not reach serving options, or is on by default");
    bool tool_reasoning_name_rejected = false;
    try {
        (void)parse({"infernix-serve", "model.ninfer", "--restore-tool-reasoning"});
    } catch (const std::invalid_argument&) { tool_reasoning_name_rejected = true; }
    failures += check(tool_reasoning_name_rejected,
                      "the replaced name --restore-tool-reasoning was still accepted");
    failures += check(defaults.tool_parameter_names == ToolParameterNames::Open &&
                          parse({"infernix-serve", "model.ninfer", "--tool-parameter-names", "declared"})
                                  .tool_parameter_names == ToolParameterNames::Declared &&
                          parse({"infernix-serve", "model.ninfer", "--tool-parameter-names", "open"})
                                  .tool_parameter_names == ToolParameterNames::Open,
                      "--tool-parameter-names did not reach serving options, or is not open by default");
    bool parameter_names_refused = false;
    try {
        (void)parse({"infernix-serve", "model.ninfer", "--tool-parameter-names", "strict"});
    } catch (const std::invalid_argument&) { parameter_names_refused = true; }
    failures += check(parameter_names_refused, "--tool-parameter-names accepted a value other than open or declared");
    failures +=
        check(configured.max_concurrency == 4, "--max-concurrency did not reach serving options");
    failures += check(configured.max_context == 4096 &&
                          configured.kv_capacity.mode == infernix::KvCapacityMode::Explicit &&
                          configured.kv_capacity.explicit_tokens == 8192,
                      "context and KV capacity options were not kept distinct");
    failures += check(configured.max_pending_requests == 12,
                      "--max-pending-requests did not reach serving options");
    failures += check(configured.pending_timeout_ms == 2500,
                      "--pending-timeout-ms did not reach serving options");
    failures += check(configured.keep_alive_timeout_sec == 90,
                      "--keep-alive-timeout-sec did not reach serving options");
    failures += check(configured.max_http_clients == 32,
                      "--max-http-clients did not reach serving options");
    failures += check(parse_error({"infernix-serve", "model.ninfer"}).empty() &&
                          parse({"infernix-serve", "model.ninfer"}).keep_alive_timeout_sec == 360,
                      "--keep-alive-timeout-sec does not outlast a 5-minute client pool by default");
    failures += check(parse_error({"infernix-serve", "model.ninfer"}).empty() &&
                          parse({"infernix-serve", "model.ninfer"}).max_http_clients == 64,
                      "--max-http-clients is not 64 by default");
    for (const char* bad : {"0", "3601", "-1", "abc"}) {
        const std::string error =
            parse_error({"infernix-serve", "model.ninfer", "--keep-alive-timeout-sec", bad});
        failures += check(error.find("keep-alive-timeout-sec") != std::string::npos,
                          "--keep-alive-timeout-sec accepted an invalid value");
    }
    for (const char* bad : {"0", "-1", "abc"}) {
        const std::string error =
            parse_error({"infernix-serve", "model.ninfer", "--max-http-clients", bad});
        failures += check(error.find("max-http-clients") != std::string::npos,
                          "--max-http-clients accepted an invalid value");
    }
    failures += check(configured.log_stats_interval_ms == 0,
                      "--log-stats-interval-ms did not disable periodic reporting");
    failures += check(!configured.log_stats_panel &&
                          parse({"infernix-serve", "model.ninfer"}).log_stats_panel,
                      "--log-stats-panel did not reach serving options or is not on by default");
    bool invalid_panel_rejected = false;
    try {
        (void)parse({"infernix-serve", "model.ninfer", "--log-stats-panel", "yes"});
    } catch (const std::invalid_argument&) { invalid_panel_rejected = true; }
    failures +=
        check(invalid_panel_rejected, "--log-stats-panel accepted a value other than on|off");
    failures += check(configured.media_cache_bytes == (256ULL << 20) &&
                          configured.media_live_bytes == (512ULL << 20) &&
                          configured.media_preprocess_threads == 6,
                      "media preparation limits did not reach serving options");

    const ServeOptions logging = parse({"infernix-serve", "model.ninfer", "--log-level", "debug"});
    failures += check(logging.log_level == infernix::product::LogLevel::Debug,
                      "log level did not reach serving options");

    const ServeOptions zero_host_context =
        parse({"infernix-serve", "model.ninfer", "--host-context-mib", "0"});
    failures += check(zero_host_context.context_cache.enabled &&
                          zero_host_context.context_cache.host_capacity_bytes == 0,
                      "zero Host context capacity was not retained as an explicit budget");
    // --host-context-mib auto (the default): no size, left to the Engine's RAM plan; a later number replaces it,
    // and a later auto replaces a number.
    const ServeOptions auto_host_context = parse({"infernix-serve", "model.ninfer", "--host-context-mib", "auto"});
    failures += check(!auto_host_context.context_cache.host_capacity_bytes,
                      "--host-context-mib auto must leave the size to the RAM plan");
    const ServeOptions auto_then_number =
        parse({"infernix-serve", "model.ninfer", "--host-context-mib", "auto", "--host-context-mib", "2048"});
    failures += check(auto_then_number.context_cache.host_capacity_bytes == (2048ULL << 20),
                      "a later --host-context-mib N must replace auto");
    const ServeOptions number_then_auto =
        parse({"infernix-serve", "model.ninfer", "--host-context-mib", "2048", "--host-context-mib", "auto"});
    failures += check(!number_then_auto.context_cache.host_capacity_bytes,
                      "a later --host-context-mib auto must replace a number");
    // --ram-free-mib: the RAM everything Infernix plans leaves free (4 GiB by default).
    failures += check(parse({"infernix-serve", "model.ninfer"}).ram_free_bytes == (4096ULL << 20),
                      "--ram-free-mib must default to 4 GiB");
    failures += check(parse({"infernix-serve", "model.ninfer", "--ram-free-mib", "6144"}).ram_free_bytes == (6144ULL << 20),
                      "--ram-free-mib must set the RAM left free");
    // --gpu-awake-seconds: off unless given, at most an hour.
    failures += check(parse({"infernix-serve", "model.ninfer"}).gpu_awake_seconds == 0 &&
                          parse({"infernix-serve", "model.ninfer", "--gpu-awake-seconds", "60"}).gpu_awake_seconds == 60 &&
                          parse({"infernix-serve", "model.ninfer", "--gpu-awake-seconds", "3600"}).gpu_awake_seconds == 3600,
                      "--gpu-awake-seconds must default to 0 and take up to an hour");
    // --keep-awake: the PC does not go to sleep while requests run unless it is off.
    failures += check(parse({"infernix-serve", "model.ninfer"}).keep_awake &&
                          !parse({"infernix-serve", "model.ninfer", "--keep-awake", "off"}).keep_awake &&
                          parse({"infernix-serve", "model.ninfer", "--keep-awake", "on"}).keep_awake,
                      "--keep-awake must default to on and parse off and on");

    // --ram-resize: the RAM tiers follow memory pressure unless it is off.
    failures += check(parse({"infernix-serve", "model.ninfer"}).ram_resize &&
                          !parse({"infernix-serve", "model.ninfer", "--ram-resize", "off"}).ram_resize &&
                          parse({"infernix-serve", "model.ninfer", "--ram-resize", "off", "--ram-resize", "auto"}).ram_resize,
                      "--ram-resize must default to auto and parse off and auto");
    {
        bool rejected = false;
        try {
            (void)parse({"infernix-serve", "model.ninfer", "--ram-resize", "on"});
        } catch (const std::exception&) { rejected = true; }
        failures += check(rejected, "--ram-resize must reject another value");
    }
    // --end-in-thinking: a reply may not end while its thinking is open unless allowed.
    failures += check(!parse({"infernix-serve", "model.ninfer"}).end_turn_in_thinking &&
                          parse({"infernix-serve", "model.ninfer", "--end-in-thinking", "allow"}).end_turn_in_thinking &&
                          !parse({"infernix-serve", "model.ninfer", "--end-in-thinking", "allow", "--end-in-thinking",
                                  "refuse"}).end_turn_in_thinking,
                      "--end-in-thinking must default to refuse and parse allow and refuse");
    {
        bool rejected = false;
        try {
            (void)parse({"infernix-serve", "model.ninfer", "--end-in-thinking", "off"});
        } catch (const std::exception&) { rejected = true; }
        failures += check(rejected, "--end-in-thinking must reject another value");
    }
    // --log-file: duplicate console records to a plain timestamped file (console-only by default).
    failures += check(parse({"infernix-serve", "model.ninfer"}).log_file.empty(),
                      "--log-file must default to console-only");
    failures += check(parse({"infernix-serve", "model.ninfer", "--log-file", "logs/console.log"}).log_file == "logs/console.log",
                      "--log-file must set the duplicate path");
    failures += check(!parse_error({"infernix-serve", "model.ninfer", "--log-file", ""}).empty(),
                      "an empty --log-file path must be refused");
    failures += check(!parse_error({"infernix-serve", "model.ninfer", "--log-file"}).empty(),
                      "a missing --log-file value must be refused");
    failures += check(!parse({"infernix-serve", "model.ninfer"}).gpu_step_trace &&
                          parse({"infernix-serve", "model.ninfer", "--gpu-step-trace"}).gpu_step_trace,
                      "--gpu-step-trace is off unless given");
    failures += check(serve_usage_text("infernix-serve").find("--log-file") != std::string::npos,
                      "serving help must list --log-file");

    for (const auto& [mib, bytes] : std::vector<std::pair<std::string, std::size_t>>{
             {"146.822265625", 153954304},
             {"587.2890625", 615817216},
             {"186.822265625", 195897344},
             {"0.00000095367431640625", 1},
             {"0.000000953674316406250000", 1},
             {"000146.822265625000", 153954304},
             {"64.0000", 64ULL << 20},
             {"000.0000", 0},
         }) {
        const ServeOptions exact_host_context =
            parse({"infernix-serve", "model.ninfer", "--host-context-mib", mib});
        failures += check(exact_host_context.context_cache.host_capacity_bytes == bytes,
                          ("Host context MiB did not preserve exact bytes: " + mib).c_str());
    }

    // --vram-headroom-mib N|auto sets the headroom startup sizing leaves (Qwen3.5: after automatic
    // KV capacity, its Engine refusing it beside an explicit capacity; Qwen3.8-Flash-Next: after the
    // expert cache). 0 leaves none.
    failures += check(parse({"infernix-serve", "model.ninfer", "--vram-headroom-mib", "0"}).vram_headroom_bytes ==
                          std::optional<std::size_t>(0),
                      "--vram-headroom-mib 0 must leave no sizing headroom");

    constexpr std::size_t bytes_per_mib  = 1ULL << 20;
    constexpr std::size_t max_host_bytes = std::numeric_limits<std::size_t>::max();
    std::string maximum_host_mib         = std::to_string(max_host_bytes / bytes_per_mib);
    std::size_t fractional_bytes         = max_host_bytes % bytes_per_mib;
    if (fractional_bytes != 0) { maximum_host_mib += '.'; }
    while (fractional_bytes != 0) {
        fractional_bytes *= 10;
        maximum_host_mib += static_cast<char>('0' + fractional_bytes / bytes_per_mib);
        fractional_bytes %= bytes_per_mib;
    }
    const ServeOptions maximum_host_context =
        parse({"infernix-serve", "model.ninfer", "--host-context-mib", maximum_host_mib});
    failures += check(maximum_host_context.context_cache.host_capacity_bytes == max_host_bytes,
                      "maximum size_t Host context capacity was not accepted exactly");

    bool overflowing_host_context_rejected = false;
    try {
        (void)parse({"infernix-serve", "model.ninfer", "--host-context-mib",
                     std::to_string(std::numeric_limits<std::size_t>::max() / (1ULL << 20) + 1)});
    } catch (const std::invalid_argument&) { overflowing_host_context_rejected = true; }
    failures +=
        check(overflowing_host_context_rejected, "overflowing Host context capacity was accepted");

    for (const std::string mib : {"0.1", "0.0000001", "0.000000476837158203125", "-1", "-0", "+1",
                                  "nan", "inf", "1e3", "1.", ".5", "", " 1", "1 ", "1.2.3"}) {
        bool invalid_host_context_rejected = false;
        try {
            (void)parse({"infernix-serve", "model.ninfer", "--host-context-mib", mib});
        } catch (const std::invalid_argument&) { invalid_host_context_rejected = true; }
        failures +=
            check(invalid_host_context_rejected,
                  ("invalid or fractional-byte Host context MiB was accepted: " + mib).c_str());
    }

    for (const std::string option : {"--max-request-mib", "--media-cache-mib", "--media-live-mib",
                                     "--response-store-max-mib"}) {
        bool fractional_mib_rejected = false;
        try {
            (void)parse({"infernix-serve", "model.ninfer", option, "1.5"});
        } catch (const std::invalid_argument&) { fractional_mib_rejected = true; }
        failures += check(fractional_mib_rejected,
                          ("integer-only MiB option accepted a fraction: " + option).c_str());
    }

    // Prefix cache capacities.
    const ServeOptions hybrid =
        parse({"infernix-serve", "model.ninfer", "--host-context-mib", "4096",
               "--device-snapshot-slots", "3", "--cache-taps-per-request", "5",
               "--cache-tap-ladder", "8192", "--cache-tap-min-gap", "512"});
    failures += check(hybrid.context_cache.enabled &&
                          hybrid.context_cache.host_capacity_bytes == (4096ULL << 20) &&
                          hybrid.context_cache.hybrid.device_snapshot_slots == 3 &&
                          hybrid.context_cache.hybrid.max_new_taps == 5 &&
                          hybrid.context_cache.hybrid.tap_ladder_tokens == 8192 &&
                          hybrid.context_cache.hybrid.tap_min_gap_tokens == 512,
                      "prefix-cache options did not reach serving options");
    // The default is a complete configuration: the KV pool defaults to free VRAM (the Device
    // block cache) and every hybrid tuning value is left for the Engine to derive.
    const ServeOptions hybrid_minimal = parse({"infernix-serve", "model.ninfer"});
    failures += check(hybrid_minimal.kv_capacity.mode == infernix::KvCapacityMode::Automatic &&
                          !hybrid_minimal.vram_headroom_bytes &&
                          !hybrid_minimal.context_cache.host_capacity_bytes &&
                          !hybrid_minimal.context_cache.hybrid.device_snapshot_slots &&
                          !hybrid_minimal.context_cache.hybrid.max_new_taps &&
                          !hybrid_minimal.context_cache.hybrid.tap_ladder_tokens &&
                          !hybrid_minimal.context_cache.hybrid.tap_min_gap_tokens &&
                          hybrid_minimal.context_cache.hybrid.queue_holds,
                      "the hybrid default must size KV automatically and leave tuning derived");
    failures += check(!parse({"infernix-serve", "model.ninfer", "--no-queue-holds"})
                           .context_cache.hybrid.queue_holds,
                      "--no-queue-holds did not turn queue holds off");
    // The tool-call hold is left to the Engine's per-model default unless given (0 turns it off),
    // and the Host state stays exact unless a packed form is chosen.
    failures += check(!hybrid_minimal.context_cache.hybrid.tool_call_hold.has_value() &&
                          hybrid_minimal.context_cache.hybrid.host_state_precision ==
                              infernix::HybridHostStatePrecision::Fp32,
                      "serving must leave the tool-call hold to the Engine and keep exact Host state");
    {
        const ServeOptions policies = parse({"infernix-serve", "model.ninfer", "--cache-tool-hold-secs",
                                             "45", "--cache-host-state", "fp24"});
        failures += check(policies.context_cache.hybrid.tool_call_hold == std::chrono::seconds(45) &&
                              policies.context_cache.hybrid.host_state_precision ==
                                  infernix::HybridHostStatePrecision::Fp24,
                          "the prefix-cache policy flags did not reach serving options");
        failures += check(parse({"infernix-serve", "model.ninfer", "--cache-tool-hold-secs", "0"})
                                  .context_cache.hybrid.tool_call_hold == std::chrono::milliseconds{0},
                          "--cache-tool-hold-secs 0 did not turn the tool-call hold off");
        failures += check(parse({"infernix-serve", "model.ninfer", "--cache-host-state", "bf16"})
                                  .context_cache.hybrid.host_state_precision ==
                              infernix::HybridHostStatePrecision::Bf16,
                          "--cache-host-state bf16 was not parsed");
        // Next-turn prefill (hybrid-prefix-cache-spec §7.9): the Engine's default unless given, 0 off.
        failures += check(!hybrid_minimal.context_cache.hybrid.next_turn_prefill_quiet.has_value(),
                          "serving must leave the next-turn prefill's quiet period to the Engine");
        failures += check(parse({"infernix-serve", "model.ninfer", "--cache-next-turn-ms", "400"})
                                      .context_cache.hybrid.next_turn_prefill_quiet ==
                                  std::chrono::milliseconds{400} &&
                              parse({"infernix-serve", "model.ninfer", "--cache-next-turn-ms", "0"})
                                      .context_cache.hybrid.next_turn_prefill_quiet ==
                                  std::chrono::milliseconds{0},
                          "--cache-next-turn-ms did not reach serving options");
        for (const std::vector<std::string>& bad :
             std::vector<std::vector<std::string>>{{"--cache-host-state", "fp16"},
                                                   {"--cache-tool-hold-secs", "3601"},
                                                   {"--cache-tool-hold-secs", "-1"},
                                                   {"--cache-next-turn-ms", "3600001"},
                                                   {"--cache-next-turn-ms", "-1"},
                                                   {"--no-prefix-reuse", "--cache-next-turn-ms", "150"},
                                                   // RX-1287: the presets price a cache that is off
                                                   {"--no-prefix-reuse", "--context-cost-presets", "presets.json"}}) {
            std::vector<std::string> arguments{"infernix-serve", "model.ninfer"};
            arguments.insert(arguments.end(), bad.begin(), bad.end());
            bool rejected = false;
            try {
                (void)parse(std::move(arguments));
            } catch (const std::exception&) { rejected = true; }
            failures += check(rejected, "a malformed prefix-cache policy value was accepted");
        }
    }
    const ServeOptions hybrid_headroom =
        parse({"infernix-serve", "model.ninfer", "--vram-headroom-mib", "2048"});
    failures += check(hybrid_headroom.kv_capacity.mode == infernix::KvCapacityMode::Automatic &&
                          hybrid_headroom.vram_headroom_bytes == (2048ULL << 20),
                      "hybrid automatic KV capacity must accept --vram-headroom-mib");
    // The headroom also applies to Qwen3.8-Flash-Next's expert cache, so the parser accepts it
    // with an explicit capacity (Qwen3.5's Engine refuses that combination) and accepts auto.
    const ServeOptions explicit_headroom =
        parse({"infernix-serve", "model.ninfer", "--kv-capacity", "8192", "--vram-headroom-mib", "512"});
    failures += check(explicit_headroom.kv_capacity.mode == infernix::KvCapacityMode::Explicit &&
                          explicit_headroom.vram_headroom_bytes == (512ULL << 20),
                      "--vram-headroom-mib must parse beside an explicit --kv-capacity");
    failures += check(!parse({"infernix-serve", "model.ninfer", "--vram-headroom-mib", "512",
                              "--vram-headroom-mib", "auto"})
                           .vram_headroom_bytes,
                      "--vram-headroom-mib auto must select the automatic headroom");
    failures += check(parse({"infernix-serve", "model.ninfer", "--expert-ram-mib", "32768"}).expert_ram_bytes == (32768ULL << 20) &&
                          !parse({"infernix-serve", "model.ninfer", "--expert-ram-mib", "32768", "--expert-ram-mib", "auto"})
                               .expert_ram_bytes &&
                          !parse({"infernix-serve", "model.ninfer"}).expert_ram_bytes,
                      "--expert-ram-mib must parse a MiB count and auto");
    for (const auto* bad : {"0", "-1", "12x", ""}) {
        bool rejected = false;
        try {
            (void)parse({"infernix-serve", "model.ninfer", "--expert-ram-mib", bad});
        } catch (const std::exception&) { rejected = true; }
        failures += check(rejected, "--expert-ram-mib must reject a zero or malformed size");
    }
    failures += check(parse({"infernix-serve", "model.ninfer", "--expert-ram-layout", "full"}).expert_ram_layout ==
                              infernix::ExpertRamLayout::Full &&
                          parse({"infernix-serve", "model.ninfer", "--expert-ram-layout", "exclusive"}).expert_ram_layout ==
                              infernix::ExpertRamLayout::Exclusive &&
                          !parse({"infernix-serve", "model.ninfer"}).expert_ram_layout.has_value(),
                      "--expert-ram-layout must parse exclusive and full, unset leaving the model's default");
    failures += check(parse({"infernix-serve", "model.ninfer", "--expert-csf"}).expert_csf &&
                          !parse({"infernix-serve", "model.ninfer"}).expert_csf,
                      "--expert-csf must set CSF records, off by default");
    {
        bool rejected = false;
        try {
            (void)parse({"infernix-serve", "model.ninfer", "--expert-ram-layout", "all"});
        } catch (const std::exception&) { rejected = true; }
        failures += check(rejected, "--expert-ram-layout must reject another value");
    }
    failures += check(parse({"infernix-serve", "model.ninfer", "--expert-pin-mib", "24576"}).expert_pin_bytes == (24576ULL << 20) &&
                          !parse({"infernix-serve", "model.ninfer", "--expert-pin-mib", "24576", "--expert-pin-mib", "auto"})
                               .expert_pin_bytes &&
                          !parse({"infernix-serve", "model.ninfer"}).expert_pin_bytes,
                      "--expert-pin-mib must parse a MiB count and auto");
    for (const auto* bad : {"0", "-1", "12x", ""}) {
        bool rejected = false;
        try {
            (void)parse({"infernix-serve", "model.ninfer", "--expert-pin-mib", bad});
        } catch (const std::exception&) { rejected = true; }
        failures += check(rejected, "--expert-pin-mib must reject a zero or malformed size");
    }
    const ServeOptions hybrid_explicit_kv =
        parse({"infernix-serve", "model.ninfer", "--max-context", "8192", "--kv-capacity", "16384",
               "--host-context-mib", "0"});
    failures += check(hybrid_explicit_kv.kv_capacity.mode == infernix::KvCapacityMode::Explicit &&
                          hybrid_explicit_kv.kv_capacity.explicit_tokens == 16384 &&
                          hybrid_explicit_kv.context_cache.host_capacity_bytes == 0U,
                      "the prefix cache must keep an explicit KV capacity and a zero Host budget");
    // The cache file resolves to an absolute path at launch, so the shutdown save writes where
    // startup read. A path with backslashes and a drive, as a Windows shell passes a quoted
    // argument, names the same file.
    const auto cache_file = [&](std::vector<std::string> extra) {
        std::vector<std::string> arguments{"infernix-serve", "model.ninfer"};
        arguments.insert(arguments.end(), extra.begin(), extra.end());
        return parse(std::move(arguments)).context_cache.hybrid.persistent_file;
    };
    failures +=
        check(cache_file({"--prefix-cache-file", "file.cache"}) ==
                  (std::filesystem::current_path() / "file.cache").lexically_normal(),
              "a relative --prefix-cache-file did not resolve against the launch directory");
    const std::filesystem::path absolute =
        (std::filesystem::temp_directory_path() / "infernix-serve-options.cache").lexically_normal();
    failures += check(cache_file({"--prefix-cache-file", absolute.string()}) == absolute,
                      "an absolute --prefix-cache-file was not kept as given");
    const auto rejected_cache_file = [&](std::vector<std::string> extra) {
        try {
            (void)cache_file(std::move(extra));
        } catch (const std::invalid_argument&) { return true; }
        return false;
    };
    failures += check(rejected_cache_file({"--prefix-cache-file",
                                           (std::filesystem::temp_directory_path() /
                                            "infernix-missing-directory-for-test" / "file.cache")
                                               .string()}),
                      "--prefix-cache-file accepted a file in a directory that does not exist");
    failures += check(rejected_cache_file(
                          {"--prefix-cache-file", std::filesystem::temp_directory_path().string()}),
                      "--prefix-cache-file accepted a directory");
    // RX-1293: a file a save cannot replace (read-only) fails at launch, not at the first save; a writable one passes.
    {
        const std::filesystem::path locked =
            (std::filesystem::temp_directory_path() / "infernix-serve-options-readonly.cache").lexically_normal();
        { std::ofstream(locked, std::ios::binary) << "x"; }
        failures += check(!rejected_cache_file({"--prefix-cache-file", locked.string()}),
                          "a writable --prefix-cache-file was refused");
        std::filesystem::permissions(locked, std::filesystem::perms::owner_write | std::filesystem::perms::group_write | std::filesystem::perms::others_write, std::filesystem::perm_options::remove);
        // Only where the permission takes effect (a POSIX superuser writes regardless).
        const bool unwritable = !std::ofstream(locked, std::ios::binary | std::ios::app);
        failures += check(!unwritable || rejected_cache_file({"--prefix-cache-file", locked.string()}),
                          "--prefix-cache-file accepted a read-only file a save cannot replace");
        std::filesystem::permissions(locked, std::filesystem::perms::owner_write, std::filesystem::perm_options::add);
        std::error_code ignored;
        std::filesystem::remove(locked, ignored);
    }
    failures +=
        check(rejected_cache_file({"--prefix-cache-file", "file.cache", "--host-context-mib", "0"}),
              "--prefix-cache-file was accepted without a Host tier to save");
    // The periodic save: minutes, only with a cache file, never zero.
    {
        std::vector<std::string> arguments{"infernix-serve", "model.ninfer", "--prefix-cache-file", "file.cache",
                                           "--prefix-cache-save-mins", "15"};
        failures += check(parse(std::move(arguments)).context_cache.hybrid.persistent_save_interval ==
                              std::chrono::seconds(15 * 60),
                          "--prefix-cache-save-mins did not set the save interval in minutes");
        failures += check(parse({"infernix-serve", "model.ninfer"}).context_cache.hybrid.persistent_save_interval ==
                              std::chrono::seconds(0),
                          "the periodic save is on by default");
    }
    failures += check(rejected_cache_file({"--prefix-cache-save-mins", "15"}),
                      "--prefix-cache-save-mins was accepted without --prefix-cache-file");
    // Output files that name the model artifact or one another (audit 2026-11-17 SS-07): a prefix cache save
    // renames its file over its path, so --prefix-cache-file equal to the artifact would replace the model.
    {
        const std::string model = (std::filesystem::temp_directory_path() / "infernix-alias-test.infernix").string();
        const auto refused = [&](std::vector<std::string> extra) {
            std::vector<std::string> arguments{"infernix-serve", model};
            arguments.insert(arguments.end(), extra.begin(), extra.end());
            try {
                (void)parse(std::move(arguments));
            } catch (const std::invalid_argument&) { return true; }
            return false;
        };
        failures += check(refused({"--prefix-cache-file", model}), "--prefix-cache-file accepted the model artifact");
        failures += check(refused({"--route-trace", model}), "--route-trace accepted the model artifact");
        failures += check(refused({"--log-file", "same.log", "--request-log-jsonl", "same.log"}),
                          "--log-file and --request-log-jsonl accepted one file");
        failures += check(!refused({"--log-file", "a.log", "--request-log-jsonl", "b.jsonl"}),
                          "distinct output files were refused");
        // DR-238: the plan report is written over its file, so it may not be the model.
        failures += check(refused({"--plan", model}), "--plan accepted the model artifact");
        // DR-697: the expert state file is replaced on save, so it may be neither the model nor another output.
        failures += check(refused({"--expert-state", model}), "--expert-state accepted the model artifact");
        failures += check(refused({"--expert-state", "state.bin", "--log-file", "state.bin"}),
                          "--expert-state and --log-file accepted one file");
        failures += check(refused({"--plan", "same.json", "--log-file", "same.json"}), "--plan and --log-file accepted one file");
        // DR-165: Windows storage ignores case, so two spellings of one path are one file.
#ifdef _WIN32
        {
            std::string upper = model;
            for (char& c : upper) { c = c >= 'a' && c <= 'z' ? static_cast<char>(c - 'a' + 'A') : c; }
            failures += check(refused({"--prefix-cache-file", upper}), "a case-variant spelling of the model artifact was accepted");
            failures += check(refused({"--log-file", "Same.log", "--request-log-jsonl", "same.LOG"}),
                              "case-variant spellings of one output file were accepted");
        }
#endif
        // DR-225: the request log's rotation writes NAME.N and NAME.rotating beside NAME.
        failures += check(refused({"--request-log-jsonl", "req.jsonl", "--request-log-max-mib", "1", "--log-file", "req.jsonl.1"}),
                          "a log file named like a rotated request log was accepted");
        failures += check(refused({"--request-log-jsonl", "req.jsonl", "--request-log-max-mib", "1", "--log-file", "req.jsonl.rotating"}),
                          "a log file named like the rotation's staging file was accepted");
#ifdef _WIN32
        // RX-1354: Windows names files without case, so a case variant of a rotated name is that file.
        failures += check(refused({"--request-log-jsonl", "req.jsonl", "--request-log-max-mib", "1", "--prefix-cache-file", "REQ.JSONL.1"}),
                          "a case variant of a rotated request log name was accepted");
#endif
        failures += check(!refused({"--request-log-jsonl", "req.jsonl", "--log-file", "req.jsonl.1"}),
                          "a name beside an unrotated request log was refused");
        failures += check(!refused({"--request-log-jsonl", "req.jsonl", "--request-log-max-mib", "1", "--log-file", "req.jsonl.txt"}),
                          "a non-rotation name beside the request log was refused");
        // DR-522: a positive value FP32 cannot hold is refused, not narrowed to the greedy setting 0.
        failures += check(refused({"--temperature", "1e-50"}), "--temperature 1e-50 narrowed to 0 (greedy)");
        failures += check(!refused({"--temperature", "0"}) && !refused({"--temperature", "1e-30"}), "a representable temperature was refused");
    }
    // Past a year the Engine's next-save time would overflow steady_clock (audit 2026-11-17 SS-04).
    failures += check(rejected_cache_file({"--prefix-cache-file", "file.cache", "--prefix-cache-save-mins", "200000000"}),
                      "a --prefix-cache-save-mins past a year was accepted");
    // The SSD tier (hybrid-prefix-cache-spec §5.7): off by default, GiB with an existing directory
    // (resolved absolute at launch), refused alone, without a Host tier or in a missing directory.
    {
        const ServeOptions off = parse({"infernix-serve", "model.ninfer"});
        failures += check(off.context_cache.ssd_capacity_bytes == 0 && off.context_cache.ssd_directory.empty(),
                          "the SSD tier is on by default");
        const std::filesystem::path temp = std::filesystem::temp_directory_path();
        const ServeOptions on =
            parse({"infernix-serve", "model.ninfer", "--ssd-context-gib", "64", "--ssd-context-dir", temp.string()});
        failures += check(on.context_cache.ssd_capacity_bytes == (64ULL << 30U) &&
                              on.context_cache.ssd_directory == std::filesystem::absolute(temp).lexically_normal(),
                          "--ssd-context-gib and --ssd-context-dir did not set the SSD tier");
        const auto rejected_ssd = [&](std::vector<std::string> extra) {
            std::vector<std::string> arguments{"infernix-serve", "model.ninfer"};
            arguments.insert(arguments.end(), extra.begin(), extra.end());
            try {
                (void)parse(std::move(arguments));
            } catch (const std::invalid_argument&) { return true; }
            return false;
        };
        failures += check(rejected_ssd({"--ssd-context-gib", "64"}), "--ssd-context-gib was accepted without a directory");
        failures += check(rejected_ssd({"--ssd-context-dir", temp.string()}),
                          "--ssd-context-dir was accepted without a size");
        failures += check(rejected_ssd({"--ssd-context-gib", "64", "--ssd-context-dir",
                                        (temp / "infernix-missing-directory-for-test").string()}),
                          "--ssd-context-dir accepted a directory that does not exist");
        failures += check(rejected_ssd({"--ssd-context-gib", "64", "--ssd-context-dir", temp.string(),
                                        "--host-context-mib", "0"}),
                          "the SSD tier was accepted without a Host tier");
        failures += check(rejected_ssd({"--ssd-context-gib", "x", "--ssd-context-dir", temp.string()}),
                          "--ssd-context-gib accepted a malformed size");
        failures += check(rejected_ssd({"--ssd-context-gib", "64", "--ssd-context-dir", temp.string(),
                                        "--no-prefix-reuse"}),
                          "the SSD tier was accepted with --no-prefix-reuse");
        // The write budget: unset until the Engine resolves it (8 GiB an hour), a GiB count or
        // unlimited, and only with the tier.
        failures += check(on.context_cache.ssd_write_bytes_per_hour == 0, "the write budget was set without the flag");
        const ServeOptions budget = parse({"infernix-serve", "model.ninfer", "--ssd-context-gib", "64", "--ssd-context-dir",
                                           temp.string(), "--ssd-context-gib-per-hour", "16"});
        failures += check(budget.context_cache.ssd_write_bytes_per_hour == (16ULL << 30U),
                          "--ssd-context-gib-per-hour 16 did not set a 16 GiB budget");
        const ServeOptions unlimited = parse({"infernix-serve", "model.ninfer", "--ssd-context-gib", "64",
                                              "--ssd-context-dir", temp.string(), "--ssd-context-gib-per-hour", "unlimited"});
        failures += check(unlimited.context_cache.ssd_write_bytes_per_hour == infernix::ContextCacheOptions::kSsdWritesUnlimited,
                          "--ssd-context-gib-per-hour unlimited did not lift the budget");
        failures += check(rejected_ssd({"--ssd-context-gib", "64", "--ssd-context-dir", temp.string(),
                                        "--ssd-context-gib-per-hour", "0"}),
                          "--ssd-context-gib-per-hour accepted zero");
        failures += check(rejected_ssd({"--ssd-context-gib-per-hour", "16"}),
                          "--ssd-context-gib-per-hour was accepted without an SSD tier");
    }
    failures += check(rejected_cache_file({"--prefix-cache-file", "file.cache", "--prefix-cache-save-mins", "0"}),
                      "--prefix-cache-save-mins accepted zero");
    for (const std::vector<std::string>& cache_flag :
         std::vector<std::vector<std::string>>{{"--prefix-cache-file", "file.cache"},
                                               {"--device-snapshot-slots", "2"},
                                               {"--cache-taps-per-request", "2"},
                                               {"--cache-tap-ladder", "2048"},
                                               {"--cache-tap-min-gap", "64"},
                                               {"--no-queue-holds"},
                                               {"--cache-tool-hold-secs", "30"},
                                               {"--cache-host-state", "bf16"},
                                               {"--host-context-mib", "64"}}) {
        for (const bool disable_first : {false, true}) {
            std::vector<std::string> arguments{"infernix-serve", "model.ninfer"};
            if (disable_first) { arguments.push_back("--no-prefix-reuse"); }
            arguments.insert(arguments.end(), cache_flag.begin(), cache_flag.end());
            if (!disable_first) { arguments.push_back("--no-prefix-reuse"); }
            bool rejected = false;
            try {
                (void)parse(std::move(arguments));
            } catch (const std::invalid_argument&) { rejected = true; }
            failures += check(rejected, "a prefix-cache flag was accepted with --no-prefix-reuse");
        }
    }
    // --no-prefix-reuse disables the prefix cache and keeps the KV pool at --max-context.
    const ServeOptions without_reuse =
        parse({"infernix-serve", "model.ninfer", "--max-context", "16384", "--no-prefix-reuse"});
    failures += check(!without_reuse.context_cache.enabled &&
                          without_reuse.kv_capacity.mode == infernix::KvCapacityMode::Explicit &&
                          without_reuse.kv_capacity.explicit_tokens == 16384,
                      "--no-prefix-reuse did not disable the default prefix cache");

    const ServeOptions response_store =
        parse({"infernix-serve", "model.ninfer", "--response-store-max-records", "42",
               "--response-store-max-mib", "8"});
    failures += check(response_store.response_store_max_records == 42 &&
                          response_store.response_store_max_bytes == (8ULL << 20),
                      "Responses store limits did not reach serving options");

    const ServeOptions sampling =
        parse({"infernix-serve", "model.ninfer", "--temperature", "0", "--top-p", "0.9", "--top-k",
               "20", "--min-p", "0.1", "--presence-penalty", "1.25", "--frequency-penalty", "-0.5",
               "--seed", "0"});
    failures += check(sampling.sampling_overrides.temperature == 0.0F &&
                          sampling.sampling_overrides.top_p == 0.9F &&
                          sampling.sampling_overrides.top_k == 20 &&
                          sampling.sampling_overrides.min_p == 0.1F &&
                          sampling.sampling_overrides.presence_penalty == 1.25F &&
                          sampling.sampling_overrides.frequency_penalty == -0.5F &&
                          sampling.sampling_overrides.seed == 0,
                      "server sampling flags did not preserve explicit values and zeros");
    bool oversized_top_k_rejected = false;
    try {
        (void)parse({"infernix-serve", "model.ninfer", "--top-k", "21"});
    } catch (const std::invalid_argument&) { oversized_top_k_rejected = true; }
    failures += check(oversized_top_k_rejected,
                      "server accepted top_k beyond the executable candidate domain");

    GenerationRequest request;
    request.max_tokens   = 1;
    const auto semantics = resolve_prompt_semantics(request, defaults);
    failures += check(!semantics.reasoning_effort && semantics.enable_thinking == true,
                      "omitted thinking did not resolve to the enabled template default");
    {
        // --reasoning-effort (GitHub issue 124): the effort of a request that names none and thinks; the request's own wins.
        using infernix::ReasoningEffort;
        const ServeOptions low = parse({"infernix-serve", "model.ninfer", "--reasoning-effort", "low"});
        const auto resolved    = [&](const ServeOptions& server, auto&& change) {
            GenerationRequest asked;
            asked.max_tokens = 1;
            change(asked);
            return resolve_prompt_semantics(asked, server);
        };
        const auto plain = resolved(low, [](GenerationRequest&) {});
        failures += check(plain.reasoning_effort == ReasoningEffort::Low && plain.enable_thinking == true && !plain.requested_effort(),
                          "the server's effort did not reach a request without one, or counts as the client's");
        const auto own = resolved(low, [](GenerationRequest& r) { r.reasoning_effort = RequestedReasoningEffort::Max; });
        failures += check(own.reasoning_effort == ReasoningEffort::Max && own.requested_effort() == ReasoningEffort::Max,
                          "the server's effort replaced the request's");
        const auto nested = resolved(low, [](GenerationRequest& r) { r.chat_template_kwargs_json = R"({"reasoning_effort":"high"})"; });
        failures += check(nested.reasoning_effort == ReasoningEffort::High, "the server's effort replaced the one in chat_template_kwargs");
        const auto off = resolved(low, [](GenerationRequest& r) { r.enable_thinking = false; });
        failures += check(!off.reasoning_effort && off.enable_thinking == false, "the server's effort turned thinking on again");
        const ServeOptions none = parse({"infernix-serve", "model.ninfer", "--reasoning-effort", "none"});
        const auto asked        = resolved(none, [](GenerationRequest& r) { r.enable_thinking = true; });
        failures += check(none.enable_thinking == false && !none.reasoning_effort && asked.enable_thinking == true && !asked.reasoning_effort,
                          "--reasoning-effort none is not --no-thinking");
        for (const auto& wrong : {std::vector<std::string>{"infernix-serve", "model.ninfer", "--reasoning-effort", "lowest"},
                                  std::vector<std::string>{"infernix-serve", "model.ninfer", "--reasoning-effort", "low", "--no-thinking"}}) {
            bool refused = false;
            try {
                (void)parse(wrong);
            } catch (const std::invalid_argument&) { refused = true; }
            failures += check(refused, "an unknown effort, or one beside --no-thinking, was accepted");
        }
    }
    failures +=
        check(to_request_options(request, defaults, semantics, true).execution.allow_prefix_reuse,
              "resolved read-write cache policy did not reach Engine options");
    failures +=
        check(!to_request_options(request, defaults, semantics, false).execution.allow_prefix_reuse,
              "resolved disabled cache policy inherited external enablement");
    const infernix::RequestOptions inherited_sampling =
        to_request_options(request, sampling, semantics, sampling.allow_prefix_reuse);
    failures += check(inherited_sampling.execution.sampling.temperature == 0.0F &&
                          inherited_sampling.execution.sampling.top_p == 0.9F &&
                          inherited_sampling.execution.sampling.seed == 0,
                      "server sampling overrides did not reach Engine options");
    request.sampling.temperature = 1.1;
    failures += check(to_request_options(request, sampling, semantics, sampling.allow_prefix_reuse)
                              .execution.sampling.temperature == 1.1F,
                      "request sampling override did not win over the server override");
    // The client's own numbers against the wire contract, before narrowing (candidates RX-172): a value just past an
    // endpoint is refused, not rounded onto it, and so is a positive temperature FP32 cannot hold; the endpoints and
    // FP32's smallest positive temperature stand.
    {
        const auto refused = [&](auto set) {
            GenerationRequest bad = request;
            set(bad.sampling);
            try {
                (void)to_request_options(bad, defaults, semantics, true);
            } catch (const ApiException&) { return true; }
            return false;
        };
        failures += check(refused([](SamplingParams& p) { p.temperature = 2.00000001; }) &&
                              refused([](SamplingParams& p) { p.top_p = 1.00000001; }) &&
                              refused([](SamplingParams& p) { p.min_p = -1e-50; }) &&
                              refused([](SamplingParams& p) { p.top_p = -1e-50; }) &&
                              refused([](SamplingParams& p) { p.presence_penalty = 2.0000000001; }) &&
                              refused([](SamplingParams& p) { p.frequency_penalty = -2.0000000001; }) &&
                              refused([](SamplingParams& p) { p.temperature = 1e-50; }),
                          "a sampling value outside its wire range was accepted after rounding");
        GenerationRequest edge = request;
        edge.sampling.temperature = 2.0;
        edge.sampling.top_p       = 1.0;
        edge.sampling.min_p       = 0.0;
        const auto at_edges       = to_request_options(edge, defaults, semantics, true).execution.sampling;
        edge.sampling.temperature = 1.5e-45;
        const auto tiny           = to_request_options(edge, defaults, semantics, true).execution.sampling;
        failures += check(at_edges.temperature == 2.0F && at_edges.top_p == 1.0F && at_edges.min_p == 0.0F &&
                              tiny.temperature && *tiny.temperature > 0.0F,
                          "a sampling value at its range's edge was refused or changed");
    }
    failures += check(
        to_request_options(request, thinking_budget, semantics, thinking_budget.allow_prefix_reuse)
                .execution.thinking.budget == 37,
        "thinking-enabled request did not inherit the server budget");
    // Without a budget, thinking leaves the answer a quarter of the effective output limit (at
    // least 256, at most half) from a limit of 1024; below that, or with
    // --no-thinking-answer-room, it may use all. The limit is max_tokens, or the room the prompt
    // leaves in the context when that is less.
    {
        failures += check(thinking_answer_room_budget(defaults, 8192) == 6144U,
                          "a thinking request without a budget did not leave a quarter of max_tokens to answer");
        failures += check(thinking_answer_room_budget(defaults, 1024) == 768U,
                          "the answer room did not keep its 256-token minimum");
        failures += check(!thinking_answer_room_budget(defaults, 1023),
                          "the answer room applied below an output limit of 1024");
        // Claude Code sends max_tokens 32,000; a 250,000-token prompt at 262,144 context leaves
        // 12,145 tokens, so thinking must close at 9,109, not at 24,000 (past the context end).
        const std::uint32_t long_prompt = effective_output_limit(32000, 262144, 250000);
        failures += check(long_prompt == 12145U && thinking_answer_room_budget(defaults, long_prompt) == 9109U,
                          "the answer room followed max_tokens instead of the room the context leaves");
        failures += check(effective_output_limit(8192, 262144, 1000) == 8192U &&
                              effective_output_limit(8192, 8192, 8192) == 1U &&
                              effective_output_limit(8192, 8192, 8193) == 0U,
                          "the effective output limit did not match Engine's context capacity");
        failures += check(!thinking_answer_room_budget(defaults, effective_output_limit(32000, 262144, 261500)),
                          "the answer room applied when the context leaves less than 1024 tokens");
        GenerationRequest capped;
        capped.max_tokens           = 8192;
        const auto capped_semantics = resolve_prompt_semantics(capped, defaults);
        failures += check(!to_request_options(capped, defaults, capped_semantics, true).execution.thinking.budget,
                          "the answer room was set before the prompt length was known");
        capped.thinking_budget = 7000;
        failures += check(to_request_options(capped, defaults, capped_semantics, true).execution.thinking.budget == 7000U,
                          "the request's own budget did not reach Engine options");
        const auto no_room = parse({"infernix-serve", "model.ninfer", "--no-thinking-answer-room"});
        failures += check(!no_room.thinking_answer_room && !thinking_answer_room_budget(no_room, 8192),
                          "--no-thinking-answer-room did not let thinking use all of max_tokens");
        // The settled budget: the answer room for a request with none, a cap on
        // --default-thinking-budget, and in place of a request's own budget at or above its limit
        // or too close below it for the thinking to close. kClose: Inkling 2's canonical close (the block header,
        // <|end_message|> and one model token; PromptSummary::thinking_close_tokens).
        constexpr std::uint32_t kClose = 4;
        failures += check(settle_thinking_budget(defaults, std::nullopt, 8192, kClose) == 6144U &&
                              !settle_thinking_budget(defaults, std::nullopt, 1023, kClose),
                          "a request without any budget did not get the answer room");
        const auto large_default =
            parse({"infernix-serve", "model.ninfer", "--default-thinking-budget", "16384"});
        failures += check(settle_thinking_budget(large_default, std::nullopt, 8192, kClose) == 6144U,
                          "--default-thinking-budget 16384 left no answer at the default max_tokens");
        failures += check(settle_thinking_budget(large_default, std::nullopt, 32768, kClose) == 16384U,
                          "--default-thinking-budget was lowered where it leaves the answer its room");
        failures += check(settle_thinking_budget(large_default, std::nullopt, 1023, kClose) == 16384U,
                          "--default-thinking-budget changed below the answer room's threshold");
        // --max-thinking-budget: the ceiling over a client's own budget, the default and none at all.
        const auto ceiling = parse({"infernix-serve", "model.ninfer", "--max-thinking-budget", "4096"});
        failures += check(ceiling.max_thinking_budget == 4096U &&
                              !parse({"infernix-serve", "model.ninfer"}).max_thinking_budget &&
                              settle_thinking_budget(ceiling, 31999U, 65536, kClose) == 4096U &&
                              settle_thinking_budget(ceiling, 1000U, 65536, kClose) == 1000U &&
                              settle_thinking_budget(ceiling, std::nullopt, 65536, kClose) == 4096U &&
                              settle_thinking_budget(ceiling, std::nullopt, 1023, kClose) == 4096U &&
                              settle_thinking_budget(ceiling, std::nullopt, 4096, kClose) == 3072U,
                          "--max-thinking-budget did not cap every budget at 4,096 (or leave a lower one)");
        {
            bool rejected = false;
            try {
                (void)parse({"infernix-serve", "model.ninfer", "--max-thinking-budget", "0"});
            } catch (const std::invalid_argument&) {
                rejected = true;
            }
            failures += check(rejected, "--max-thinking-budget 0 was accepted");
        }
        failures += check(settle_thinking_budget(large_default, std::nullopt, long_prompt, kClose) == 9109U,
                          "--default-thinking-budget ignored the room the context leaves");
        failures += check(settle_thinking_budget(defaults, 8192U, 8192, kClose) == 6144U &&
                              settle_thinking_budget(large_default, 20000U, 8192, kClose) == 6144U,
                          "a request budget at or above its output limit left no answer");
        failures += check(settle_thinking_budget(large_default, 7000U, 8192, kClose) == 7000U &&
                              settle_thinking_budget(defaults, 8192U - kClose, 8192, kClose) == 8192U - kClose,
                          "a request budget below its output limit that leaves room to close did not stand as sent");
        // A budget closer below the limit than its close: the Anthropic API takes any budget below max_tokens, and Qwen
        // Code's compaction sends max_tokens 20,000 with budget_tokens 19,999. Thinking could not close there (the
        // Engine refused it with HTTP 400), so the answer room takes its place, as for a budget at the limit.
        failures += check(settle_thinking_budget(defaults, 8192U - kClose + 1U, 8192, kClose) == 6144U &&
                              settle_thinking_budget(defaults, 8191U, 8192, kClose) == 6144U &&
                              settle_thinking_budget(defaults, 19999U, 20000, kClose) == 15000U,
                          "a request budget that leaves no room to close its thinking did not take the answer room");
        failures += check(settle_thinking_budget(defaults, 20000U, 1023, kClose) == 20000U,
                          "a request budget changed below the answer room's threshold");
        const auto no_room_default = parse(
            {"infernix-serve", "model.ninfer", "--default-thinking-budget", "16384", "--no-thinking-answer-room"});
        failures += check(settle_thinking_budget(no_room_default, std::nullopt, 8192, kClose) == 16384U &&
                              settle_thinking_budget(no_room_default, 20000U, 8192, kClose) == 20000U &&
                              !settle_thinking_budget(no_room, std::nullopt, 8192, kClose),
                          "--no-thinking-answer-room changed a budget");
        // Without an answer room (turned off, or an output limit below its threshold), and where a ceiling or the
        // default lands within the close of the limit, the budget comes down to the last one that closes, never up; a
        // limit shorter than any close keeps the budget at the limit, which ends thinking first.
        const auto low_ceiling = parse({"infernix-serve", "model.ninfer", "--max-thinking-budget", "1020"});
        failures += check(settle_thinking_budget(no_room, 8191U, 8192, kClose) == 8192U - kClose &&
                              settle_thinking_budget(no_room_default, std::nullopt, 16386, kClose) == 16386U - kClose &&
                              settle_thinking_budget(defaults, 1020U, 1022, kClose) == 1022U - kClose &&
                              settle_thinking_budget(low_ceiling, std::nullopt, 1022, kClose) == 1022U - kClose &&
                              settle_thinking_budget(low_ceiling, std::nullopt, 1023, kClose) == 1019U &&
                              settle_thinking_budget(low_ceiling, std::nullopt, 1024, kClose) == 768U &&
                              settle_thinking_budget(no_room, 2U, 6, kClose) == 2U &&
                              settle_thinking_budget(no_room, 2U, 5, kClose) == 1U,
                          "a budget that cannot close was not lowered to the last one that can");
        // An output limit no close fits in (candidates RX-173): the budget never rises to the limit, past the client's
        // budget or the server's ceiling; the output stops at it instead. At the exact fit (limit = budget + close) the
        // budget stands and the output keeps its limit.
        const auto tiny_ceiling = parse({"infernix-serve", "model.ninfer", "--max-thinking-budget", "2"});
        failures += check(settle_thinking_budget(no_room, 2U, 3, kClose) == 2U &&
                              settle_thinking_budget(tiny_ceiling, std::nullopt, 3, kClose) == 2U &&
                              settle_thinking_budget(tiny_ceiling, 3U, 3, kClose) == 2U &&
                              settle_thinking_budget(no_room, 2U, 4, kClose) == 2U &&
                              thinking_output_cap(2U, 3, kClose) == 2U && thinking_output_cap(2U, 4, kClose) == 2U &&
                              !thinking_output_cap(2U, 6, kClose) && !thinking_output_cap(1U, 5, kClose) &&
                              !thinking_output_cap(3U, 3, kClose) && !thinking_output_cap(std::nullopt, 3, kClose),
                          "an output limit too short to close thinking lifted its budget");
        // Once the prompt is prepared (settle_thinking): a Qwen prompt that does not start in reasoning runs without a
        // budget and one that does settles it, as before; an Inkling 2 prompt opens reasoning in the output, so every
        // request settles one, thinking off included (it runs at effort none with a thinking request's controls).
        const infernix::PromptSummary qwen_thinking{.starts_in_reasoning = true, .prompt_tokens = 1000};
        const infernix::PromptSummary qwen_plain{.prompt_tokens = 1000};
        const infernix::PromptSummary inkling{.opens_reasoning = true, .prompt_tokens = 1000};
        const auto settle = [](const GenerationRequest& req, const ServeOptions& server,
                               const infernix::PromptSummary& prompt) {
            const auto semantics = resolve_prompt_semantics(req, server);
            return settle_thinking(req, server, semantics, prompt,
                                   to_request_options(req, server, semantics, true).execution.thinking,
                                   static_cast<std::uint32_t>(req.max_tokens), 262144);
        };
        {
            // The settled request: a ceiling of 2 with room for 3 outputs and a 4-position close thinks for 2 and
            // stops there (RX-173), and a limit that closes keeps its output.
            const auto tiny_ceiling = parse({"infernix-serve", "model.ninfer", "--max-thinking-budget", "2"});
            infernix::PromptSummary short_close = inkling;
            short_close.thinking_close_tokens   = kClose;
            GenerationRequest tiny;
            tiny.max_tokens       = 3;
            const auto capped     = settle(tiny, tiny_ceiling, short_close);
            tiny.max_tokens       = 64;
            const auto uncapped   = settle(tiny, tiny_ceiling, short_close);
            failures += check(capped.controls.budget == 2U && capped.output_cap == 2U &&
                                  uncapped.controls.budget == 2U && !uncapped.output_cap,
                              "a settled request too short to close thinking was not stopped at its budget");
        }
        GenerationRequest turn;
        turn.max_tokens = 8192;
        GenerationRequest off = turn;
        off.enable_thinking   = false;
        SettledThinking settled = settle(turn, defaults, qwen_thinking);
        failures += check(settled.enabled && settled.controls.budget == 6144U,
                          "a Qwen prompt that starts in reasoning did not get the answer room");
        settled = settle(turn, large_default, qwen_plain);
        failures += check(!settled.enabled && !settled.controls.budget,
                          "a Qwen prompt that cannot think kept a thinking budget");
        // Thinking off, but the (custom) template opened the thinking block in the prompt (RX-465): the turn thinks, so
        // it settles the answer room and the server's ceiling as a thinking request does, with no effort named; the
        // normal off render (qwen_plain) starts outside reasoning and takes no budget.
        settled = settle(off, defaults, qwen_thinking);
        failures += check(settled.enabled && settled.controls.budget == 6144U && !settled.effort,
                          "a template-opened thinking block with thinking off took no answer room");
        {
            const auto ceiling_12 = parse({"infernix-serve", "model.ninfer", "--max-thinking-budget", "12"});
            settled = settle(off, ceiling_12, qwen_thinking);
            failures += check(settled.enabled && settled.controls.budget == 12U,
                              "a template-opened thinking block with thinking off skipped --max-thinking-budget");
            settled = settle(off, ceiling_12, qwen_plain);
            failures += check(!settled.enabled && !settled.controls.budget,
                              "a Qwen request with thinking off and a closed block took a thinking budget");
        }
        settled = settle(turn, defaults, inkling);
        failures += check(settled.enabled && settled.controls.budget == 6144U && !settled.effort,
                          "an Inkling 2 request did not get the answer room");
        settled = settle(turn, large_default, inkling);
        failures += check(settled.controls.budget == 6144U, "--default-thinking-budget did not reach Inkling 2");
        GenerationRequest own = turn;
        own.thinking_budget   = 1500;
        settled = settle(own, defaults, inkling);
        failures += check(settled.controls.budget == 1500U, "an Inkling 2 request's own budget did not stand");
        // The close size comes from the prepared prompt: budget_tokens one below max_tokens takes the answer room.
        GenerationRequest compaction = turn;
        compaction.max_tokens        = 20000;
        compaction.thinking_budget   = 19999;
        infernix::PromptSummary inkling_close = inkling;
        inkling_close.thinking_close_tokens   = kClose;
        settled = settle(compaction, defaults, inkling_close);
        failures += check(settled.controls.budget == 15000U,
                          "a budget one below max_tokens did not take the answer room with the prompt's close size");
        settled = settle(off, defaults, inkling);
        failures += check(settled.enabled && settled.controls.budget == 6144U &&
                              settled.effort == infernix::ReasoningEffort::None,
                          "an Inkling 2 request with thinking off (effort none, which still thinks) took no budget");
        const auto server_off = parse({"infernix-serve", "model.ninfer", "--no-thinking", "--end-in-thinking", "allow",
                                       "--default-thinking-budget", "2048"});
        settled = settle(turn, server_off, inkling);
        failures += check(settled.controls.budget == 2048U && settled.controls.end_turn_in_thinking,
                          "--no-thinking dropped Inkling 2's --default-thinking-budget or --end-in-thinking allow");
        settled = settle(turn, server_off, qwen_plain);
        failures += check(!settled.enabled && !settled.controls.budget,
                          "--no-thinking gave a Qwen prompt that cannot think a budget");
        // An Inkling 2 prompt that opened the answer (POST /v1/decide: its token constraints own every output step)
        // opens no reasoning: no budget, whatever the server's default.
        const infernix::PromptSummary inkling_answer{.prompt_tokens = 100};
        GenerationRequest decision = off;
        decision.open_answer       = true;
        decision.token_constraint.steps.assign(1024, std::vector<infernix::TokenId>{7});
        decision.max_tokens = 1024;
        settled = settle(decision, large_default, inkling_answer);
        failures += check(!settled.enabled && !settled.controls.budget,
                          "an Inkling 2 prompt that opened the answer took a thinking budget");
    }
    request.enable_thinking = false;
    const auto non_thinking = resolve_prompt_semantics(request, thinking_budget);
    failures += check(!non_thinking.reasoning_effort,
                      "disabled thinking retained an effective reasoning effort");
    failures += check(!to_request_options(request, thinking_budget, non_thinking,
                                          thinking_budget.allow_prefix_reuse)
                           .execution.thinking.budget,
                      "non-thinking request inherited the server thinking budget");
    request.enable_thinking.reset();
    request.reasoning_effort   = RequestedReasoningEffort::Low;
    const auto explicit_effort = resolve_prompt_semantics(request, defaults);
    failures += check(explicit_effort.reasoning_effort == infernix::ReasoningEffort::Low &&
                          explicit_effort.enable_thinking == true,
                      "explicit reasoning effort did not remain the effective effort");
    request.reasoning_effort.reset();
    failures += check(resolve_prompt_semantics(request, configured).preserve_thinking == true,
                      "server preserve-thinking default was not resolved");
    request.preserve_thinking = false;
    failures += check(resolve_prompt_semantics(request, configured).preserve_thinking == false,
                      "request preserve-thinking override did not win");

    failures +=
        check(serve_usage_text("infernix-serve").find("--no-prefix-reuse") != std::string::npos,
              "serve help omits --no-prefix-reuse");
    failures +=
        check(serve_usage_text("infernix-serve").find("--host-context-mib") != std::string::npos,
              "serve help omits context-cache capacities");
    failures +=
        check(serve_usage_text("infernix-serve").find("--preserve-thinking") != std::string::npos,
              "serve help omits --preserve-thinking");
    failures += check(serve_usage_text("infernix-serve").find("--default-thinking-budget") !=
                          std::string::npos,
                      "serve help omits --default-thinking-budget");
    failures += check(serve_usage_text("infernix-serve").find("--thinking-budget-message") !=
                          std::string::npos,
                      "serve help omits --thinking-budget-message");
    failures += check(serve_usage_text("infernix-serve").find("--vision") != std::string::npos,
                      "serve help omits --vision");
    failures += check(serve_usage_text("infernix-serve").find("--usage-chunk-choice") !=
                          std::string::npos,
                      "serve help omits --usage-chunk-choice");
    failures +=
        check(serve_usage_text("infernix-serve").find("--log-stats-interval-ms") != std::string::npos,
              "serve help omits --log-stats-interval-ms");
    failures += check(serve_usage_text("infernix-serve").find("--log-stats-panel") != std::string::npos,
                      "serve help omits --log-stats-panel");
    failures += check(serve_usage_text("infernix-serve").find("--log-level") != std::string::npos,
                      "serve help omits the log-level control");
    failures += check(serve_usage_text("infernix-serve").find("--media-preprocess-threads") !=
                          std::string::npos,
                      "serve help omits media preparation controls");
    failures += check(serve_usage_text("infernix-serve").find("--kv-capacity") != std::string::npos,
                      "serve help omits --kv-capacity");
    failures += check(serve_usage_text("infernix-serve").find("--response-store-max-mib") !=
                          std::string::npos,
                      "serve help omits Responses store limits");
    failures +=
        check(serve_usage_text("infernix-serve").find("--context-cost-presets") != std::string::npos,
              "serve help omits external context-cost presets");
    failures += check(serve_usage_text("infernix-serve").find("metadata.name") != std::string::npos,
                      "serve help omits the artifact-derived model id default");

    const ServeOptions inherited = parse({"infernix-serve", "model.ninfer", "--max-context", "16384",
                                          "--no-prefix-reuse"});
    failures += check(inherited.kv_capacity.mode == infernix::KvCapacityMode::Explicit &&
                          inherited.kv_capacity.explicit_tokens == 16384,
                      "omitted --kv-capacity did not follow --max-context");

    const ServeOptions automatic = parse({"infernix-serve", "model.ninfer", "--kv-capacity", "auto"});
    failures += check(automatic.kv_capacity.mode == infernix::KvCapacityMode::Automatic &&
                          automatic.kv_capacity.explicit_tokens == 0 &&
                          !automatic.vram_headroom_bytes,
                      "--kv-capacity auto did not select automatic sizing");

    const ServeOptions logged = parse({"infernix-serve", "model.ninfer", "--request-log-jsonl",
                                       "requests.jsonl", "--api-key", "do-not-log"});
    failures += check(logged.request_log_jsonl == "requests.jsonl",
                      "--request-log-jsonl did not preserve its path");
    failures +=
        check(serve_usage_text("infernix-serve").find("--request-log-jsonl") != std::string::npos,
              "serve help omits --request-log-jsonl");
    const ServeOptions traced = parse({"infernix-serve", "model.ninfer", "--route-trace", "trace.bin"});
    failures += check(traced.route_trace == "trace.bin", "--route-trace did not preserve its path");
    failures += check(defaults.route_trace.empty(), "--route-trace must default to off");
    failures +=
        check(serve_usage_text("infernix-serve").find("--route-trace") != std::string::npos,
              "serve help omits --route-trace");
    // --spec-min-p: unset keeps the model's default; a probability in [0,1], MTP and DFlash2 only.
    failures += check(!defaults.speculative.draft_min_p, "--spec-min-p must default to the model's value");
    const ServeOptions gated =
        parse({"infernix-serve", "model.ninfer", "--spec", "mtp", "--draft-tokens", "4", "--spec-min-p", "0"});
    failures += check(gated.speculative.draft_min_p && *gated.speculative.draft_min_p == 0.0F,
                      "--spec-min-p 0 did not survive parsing");
    const ServeOptions selector = parse({"infernix-serve", "model.ninfer", "--spec", "dflash2", "--draft-tokens", "7",
                                         "--draft-model", "drafter.infernix", "--spec-min-p", "0.4"});
    failures += check(selector.speculative.draft_min_p && *selector.speculative.draft_min_p == 0.4F,
                      "--spec-min-p was refused with dflash2");
    for (const auto& tail : std::vector<std::vector<std::string>>{
             {"--spec", "mtp", "--draft-tokens", "4", "--spec-min-p", "1.01"},
             {"--spec", "mtp", "--draft-tokens", "4", "--spec-min-p", "-1"},
             {"--spec", "mtp", "--draft-tokens", "4", "--spec-min-p", ""},
             {"--spec", "dflash", "--draft-tokens", "7", "--spec-min-p", "0.5"},
             {"--spec-min-p", "0.5"}}) {
        std::vector<std::string> command{"infernix-serve", "model.ninfer"};
        command.insert(command.end(), tail.begin(), tail.end());
        bool rejected = false;
        try {
            (void)parse(command);
        } catch (const std::invalid_argument&) { rejected = true; }
        failures += check(rejected, "an invalid --spec-min-p was accepted");
    }
    failures += check(serve_usage_text("infernix-serve").find("--spec-min-p") != std::string::npos,
                      "serve help omits --spec-min-p");
    failures += check(logged.request_log_rotation.max_bytes == 0 &&
                          logged.request_log_rotation.keep == kDefaultRequestLogKeep,
                      "the request log must not rotate unless --request-log-max-mib is given");
    const ServeOptions rotating =
        parse({"infernix-serve", "model.ninfer", "--request-log-jsonl", "requests.jsonl",
               "--request-log-max-mib", "256", "--request-log-keep", "0"});
    failures += check(rotating.request_log_rotation.max_bytes == (256ULL << 20) &&
                          rotating.request_log_rotation.keep == 0,
                      "--request-log-max-mib/--request-log-keep did not set the rotation");
    for (const std::vector<std::string>& arguments : std::vector<std::vector<std::string>>{
             {"--request-log-jsonl", "requests.jsonl", "--request-log-max-mib", "0"},
             {"--request-log-jsonl", "requests.jsonl", "--request-log-max-mib", "-1"},
             {"--request-log-jsonl", "requests.jsonl", "--request-log-max-mib", "17592186044416"},
             {"--request-log-max-mib", "64"},
             {"--request-log-jsonl", "requests.jsonl", "--request-log-keep", "2"},
             {"--request-log-jsonl", "requests.jsonl", "--request-log-max-mib", "64",
              "--request-log-keep", "1001"},
             {"--request-log-jsonl", "requests.jsonl", "--request-log-max-mib", "64",
              "--request-log-keep", "two"}}) {
        std::vector<std::string> command{"infernix-serve", "model.ninfer"};
        command.insert(command.end(), arguments.begin(), arguments.end());
        bool rejected = false;
        try {
            (void)parse(command);
        } catch (const std::invalid_argument&) { rejected = true; }
        failures += check(rejected, "an invalid request-log rotation option was accepted");
    }
    failures +=
        check(serve_usage_text("infernix-serve").find("--request-log-max-mib") != std::string::npos &&
                  serve_usage_text("infernix-serve").find("--request-log-keep") != std::string::npos,
              "serve help omits the request-log rotation options");
    bool secret_present    = false;
    bool redaction_present = false;
    for (const std::string& argument : logged.startup_argv) {
        secret_present    = secret_present || argument == "do-not-log";
        redaction_present = redaction_present || argument == "<redacted>";
    }
    failures += check(!secret_present, "startup argv retained the API key");
    failures += check(redaction_present, "startup argv omitted the API-key redaction marker");

    failures += check(!archive.original_int8_prefill_kernel,
                      "the original INT8 prefill kernel must default off");
    failures += check(parse({"infernix-serve", "model.ninfer", "--use-original-int8-prefill-kernel"})
                          .original_int8_prefill_kernel,
                      "--use-original-int8-prefill-kernel was not preserved");
    failures += check(serve_usage_text("infernix-serve").find("--use-original-int8-prefill-kernel") !=
                          std::string::npos,
                      "serve help omits --use-original-int8-prefill-kernel");
    failures += check(!archive.original_nvfp4_prefill_kernel,
                      "the original NVFP4 prefill kernel must default off");
    failures += check(parse({"infernix-serve", "model.ninfer", "--use-original-nvfp4-prefill-kernel"})
                          .original_nvfp4_prefill_kernel,
                      "--use-original-nvfp4-prefill-kernel was not preserved");
    failures += check(serve_usage_text("infernix-serve").find("--use-original-nvfp4-prefill-kernel") !=
                          std::string::npos,
                      "serve help omits --use-original-nvfp4-prefill-kernel");
    failures += check(archive.fast_paths, "fast paths must default on");
    failures += check(!parse({"infernix-serve", "model.ninfer", "--reproducible"}).fast_paths,
                      "--reproducible was not preserved");
    failures += check(serve_usage_text("infernix-serve").find("--reproducible") != std::string::npos,
                      "serve help omits --reproducible");
    {
        const auto timed = parse({"infernix-serve", "model.ninfer", "--reproducible", "--fast-path",
                                  "free-cache-resume", "--fast-path", "adaptive-speculation"});
        failures += check(timed.fast_path_candidates == std::vector<infernix::FastPath>{
                                                            infernix::FastPath::FreeCacheResume,
                                                            infernix::FastPath::AdaptiveSpeculation},
                          "--fast-path candidates were not kept in order");
        bool rejected = false;
        try {
            (void)parse({"infernix-serve", "model.ninfer", "--fast-path", "no-such-path"});
        } catch (const std::invalid_argument&) { rejected = true; }
        failures += check(rejected, "an unknown --fast-path name was accepted");
        const auto left = parse({"infernix-serve", "model.ninfer", "--no-fast-path", "free-cache-resume",
                                 "--no-fast-path", "prompt-pv8"});
        failures += check(left.fast_paths && left.fast_path_candidates.empty() &&
                              left.fast_path_exclusions == std::vector<infernix::FastPath>{
                                                               infernix::FastPath::FreeCacheResume,
                                                               infernix::FastPath::PromptPv8},
                          "--no-fast-path exclusions were not kept in order");
        rejected = false;
        try {
            (void)parse({"infernix-serve", "model.ninfer", "--no-fast-path", "no-such-path"});
        } catch (const std::invalid_argument&) { rejected = true; }
        failures += check(rejected, "an unknown --no-fast-path name was accepted");
        failures += check(serve_usage_text("infernix-serve").find("--no-fast-path") != std::string::npos,
                          "serve help omits --no-fast-path");
    }
    failures += check(serve_usage_text("infernix-serve").find("prefill-8bit-pv") == std::string::npos,
                      "serve help still lists the removed 8-bit prefill P*V flags");
    failures += check(archive.prefill_split_workspace_mib == infernix::kDefaultPrefillSplitWorkspaceMiB,
                      "the prompt split workspace must default to its product default");
    failures += check(parse({"infernix-serve", "model.ninfer", "--prefill-split-workspace-mib", "0"})
                              .prefill_split_workspace_mib == 0,
                      "--prefill-split-workspace-mib 0 was not preserved");
    failures += check(serve_usage_text("infernix-serve").find("--prefill-split-workspace-mib") !=
                          std::string::npos,
                      "serve help omits --prefill-split-workspace-mib");
    bool split_rejected = false;
    try {
        (void)parse({"infernix-serve", "model.ninfer", "--prefill-split-workspace-mib", "16385"});
    } catch (const std::invalid_argument&) { split_rejected = true; }
    failures += check(split_rejected, "a prompt split workspace above 16384 MiB was accepted");
    bool fast_flag_rejected = false;
    try {
        (void)parse({"infernix-serve", "model.ninfer", "--fast-prefill-kernel"});
    } catch (const std::invalid_argument&) { fast_flag_rejected = true; }
    failures += check(fast_flag_rejected, "the removed --fast-prefill-kernel was accepted");

    // --expert-state: absent keeps the default (the artifact path + .expert-state), "off" disables.
    failures += check(!parse({"infernix-serve", "model.ninfer"}).expert_state.has_value(),
                      "serve expert state must default to the artifact's file");
    const auto state_off = parse({"infernix-serve", "model.ninfer", "--expert-state", "off"});
    failures += check(state_off.expert_state.has_value() && state_off.expert_state->empty(),
                      "serve --expert-state off must disable the saved state");
    const auto state_file = parse({"infernix-serve", "model.ninfer", "--expert-state", "cache.state"});
    failures += check(state_file.expert_state && *state_file.expert_state == "cache.state",
                      "serve --expert-state FILE must name the file");
    failures += check(parse({"infernix-serve", "model.ninfer"}).expert_stripe_path.empty(),
                      "serve expert stripe must default to none");
    failures += check(parse({"infernix-serve", "model.ninfer", "--expert-stripe", "D:/m.stripe"}).expert_stripe_path ==
                          "D:/m.stripe",
                      "serve --expert-stripe FILE must name the file");

    // --claude-code-prompt as-sent|local: Claude Code's System prompt is used as sent by default.
    failures += check(defaults.claude_code_prompt == ClaudeCodePrompt::AsSent,
                      "Claude Code's System prompt must be used as sent by default");
    failures += check(parse({"infernix-serve", "model.ninfer", "--claude-code-prompt", "local"})
                                  .claude_code_prompt == ClaudeCodePrompt::Local &&
                          parse({"infernix-serve", "model.ninfer", "--claude-code-prompt", "local",
                                 "--claude-code-prompt", "as-sent"})
                                  .claude_code_prompt == ClaudeCodePrompt::AsSent,
                      "--claude-code-prompt did not select the Claude Code System rewrite");
    for (const auto* value : {"Local", "as_sent", "on", ""}) {
        failures += check(!parse_error({"infernix-serve", "model.ninfer", "--claude-code-prompt",
                                        value})
                               .empty(),
                          "--claude-code-prompt accepted a value other than as-sent or local");
    }
    failures += check(serve_usage_text("infernix-serve").find("--claude-code-prompt") !=
                          std::string::npos,
                      "serve help omits --claude-code-prompt");

    // --remote-media (IC-D325): requests may name public addresses by default; off refuses them.
    failures += check(defaults.remote_media && parse({"infernix-serve", "model.ninfer"}).remote_media &&
                          parse({"infernix-serve", "model.ninfer", "--remote-media", "on"}).remote_media &&
                          !parse({"infernix-serve", "model.ninfer", "--remote-media", "off"}).remote_media,
                      "--remote-media on|off was not kept (on by default)");
    failures += check(!parse_error({"infernix-serve", "model.ninfer", "--remote-media", "no"}).empty() &&
                          !parse_error({"infernix-serve", "model.ninfer", "--remote-media"}).empty(),
                      "--remote-media took another value");
    failures += check(serve_usage_text("infernix-serve").find("--remote-media on|off") != std::string::npos,
                      "serve help omits --remote-media");

    // --claude-code-usage-compat: an explicit opt-in for the affected Claude Code streaming usage
    // merge. It never turns on through --claude-code-prompt or any other Claude Code option.
    failures += check(!defaults.claude_code_usage_compat &&
                          !parse({"infernix-serve", "model.ninfer"}).claude_code_usage_compat,
                      "--claude-code-usage-compat must be off by default");
    failures += check(parse({"infernix-serve", "model.ninfer", "--claude-code-usage-compat"})
                          .claude_code_usage_compat,
                      "--claude-code-usage-compat did not enable the usage workaround");
    failures += check(
        !parse({"infernix-serve", "model.ninfer", "--claude-code-prompt", "local"})
            .claude_code_usage_compat,
        "--claude-code-prompt enabled the usage workaround implicitly");
    failures += check(!parse_error({"infernix-serve", "model.ninfer",
                                    "--claude-code-usage-compat=local"})
                           .empty(),
                      "--claude-code-usage-compat accepted a value");
    failures += check(serve_usage_text("infernix-serve").find("--claude-code-usage-compat") !=
                          std::string::npos,
                      "serve help omits --claude-code-usage-compat");

    // --config FILE: options from a TOML file keyed by their long names. The command line
    // overrides the file wherever --config appears, and the file overrides the defaults.
    {
        const std::string config = write_config("# serving defaults\n"
                                                 "port = 9000\n"
                                                 "max-context = 4096\n"
                                                 "kv-dtype = \"int8\"\n"
                                                 "temperature = 0.7\n"
                                                 "greedy = true\n"
                                                 "no-thinking = true\n"
                                                 "preserve-thinking = false\n"
                                                 "claude-code-prompt = \"local\"\n"
                                                 "claude-code-usage-compat = true\n");
        // DR-529: an output may not be the configuration file the server read its options from.
        failures += check(!parse_error({"infernix-serve", "model.ninfer", "--config", config, "--log-file", config}).empty(),
                          "--log-file was accepted over the launch configuration");
        failures += check(!parse_error({"infernix-serve", "model.ninfer", "--config", config, "--plan", config}).empty(),
                          "--plan was accepted over the launch configuration");
        const ServeOptions from_file = parse({"infernix-serve", "model.ninfer", "--config", config});
        failures += check(from_file.port == 9000 && from_file.max_context == 4096 &&
                              from_file.kv_cache == infernix::KvCacheStorage::Int8Group64 &&
                              from_file.sampling_overrides.temperature == 0.7F &&
                              from_file.greedy && from_file.enable_thinking == false &&
                              !from_file.preserve_thinking.has_value() &&
                              from_file.claude_code_prompt == ClaudeCodePrompt::Local &&
                              from_file.claude_code_usage_compat,
                          "--config values did not reach serving options");
        failures += check(from_file.host == "127.0.0.1" && from_file.max_concurrency == 1 &&
                              from_file.prefill_chunk == 0,
                          "options absent from --config lost their defaults");
        for (const std::vector<std::string>& command : std::vector<std::vector<std::string>>{
                 {"infernix-serve", "model.ninfer", "--port", "9100", "--claude-code-prompt",
                  "as-sent", "--config", config},
                 {"infernix-serve", "model.ninfer", "--config", config, "--port", "9100",
                  "--claude-code-prompt", "as-sent"}}) {
            const ServeOptions overridden = parse(command);
            failures += check(overridden.port == 9100 &&
                                  overridden.claude_code_prompt == ClaudeCodePrompt::AsSent &&
                                  overridden.max_context == 4096 && overridden.greedy,
                              "the command line did not override --config");
        }
        // A configured spec = "auto" implies no draft length of its own: --spec off overrides it as it does
        // alone, a fixed length still fails, and --draft-tokens 0 means none in either order with --spec auto.
        {
            const std::string auto_config = write_config("spec = \"auto\"\n");
            const ServeOptions off_over_auto = parse({"infernix-serve", "model.ninfer", "--config", auto_config, "--spec", "off"});
            failures += check(!off_over_auto.speculative.backend_auto && !off_over_auto.speculative.draft_tokens_auto &&
                                  off_over_auto.speculative.backend == infernix::SpeculativeBackend::None,
                              "--spec off did not override a configured --spec auto");
            failures += check(parse({"infernix-serve", "model.ninfer", "--config", auto_config})
                                  .speculative.draft_tokens_auto &&
                                  !parse_error({"infernix-serve", "model.ninfer", "--config", auto_config, "--draft-tokens", "3"}).empty(),
                              "a configured --spec auto lost its automatic draft length or accepted a fixed one");
            failures += check(parse({"infernix-serve", "model.ninfer", "--draft-tokens", "0", "--spec", "auto"})
                                      .speculative.draft_tokens_auto &&
                                  parse({"infernix-serve", "model.ninfer", "--spec", "auto", "--draft-tokens", "0"})
                                      .speculative.draft_tokens_auto,
                              "--draft-tokens 0 with --spec auto depends on the option order");
        }
        // A secret-bearing value reaches the option but is redacted in the recorded provenance.
        const ServeOptions secret = parse(
            {"infernix-serve", "model.ninfer", "--config", write_config("api-key = \"from-file\"\nport = 9001\n")});
        failures += check(secret.api_key == "from-file" && secret.config_path &&
                              secret.config_arguments == std::vector<std::string>{"--api-key", "<redacted>",
                                                                                  "--port", "9001"},
                          "--config did not set a secret-bearing option, or recorded its value");

        // The [serve] table overrides the top level; [cli] is infernix's and is not read here.
        const ServeOptions tabled =
            parse({"infernix-serve", "model.ninfer", "--config",
                   write_config("max-context = 4096\ntop-k = 20\n[serve]\nmax-context = 8192\n"
                                "[cli]\nprompt = \"hello\"\nmax-context = 2048\n")});
        failures += check(tabled.max_context == 8192 && tabled.sampling_overrides.top_k == 20,
                          "[serve] did not override the top level, or [cli] was read by infernix-serve");

        // The `model` key names the artifact when the command line does not.
        const std::string with_model = write_config("model = \"from-file.infernix\"\nport = 9002\n");
        failures += check(parse({"infernix-serve", "--config", with_model}).artifact_path == "from-file.infernix" &&
                              parse({"infernix-serve", "--config", with_model}).port == 9002,
                          "--config's model key did not name the artifact");
        failures += check(parse({"infernix-serve", "cmd.infernix", "--config", with_model}).artifact_path ==
                              "cmd.infernix",
                          "the command line's artifact path did not override the file's");
        failures += check(parse_error({"infernix-serve", "--config", write_config("port = 9000\n")})
                                  .find("artifact path is required") != std::string::npos,
                          "a config without a model ran with no artifact path");

        // The repository's example file configures infernix-serve as written.
        const ServeOptions example =
            parse({"infernix-serve", "--config", std::string(INFERNIX_SOURCE_DIR) + "/infernix.example.toml"});
        failures += check(example.artifact_path.ends_with(".infernix") && example.max_context == 262144 &&
                              example.max_concurrency == 2 &&
                              example.kv_cache == infernix::KvCacheStorage::Int8Group64,
                          "infernix.example.toml does not configure infernix-serve as written");

        // A repeatable option takes an array; the command line's values add to the file's.
        const ServeOptions repeated =
            parse({"infernix-serve", "model.ninfer", "--config",
                   write_config("fast-path = [\"sampled-mtp-drafts\"]\n"), "--fast-path", "preemption"});
        failures += check(repeated.fast_path_candidates ==
                              std::vector<infernix::FastPath>{infernix::FastPath::SampledMtpDrafts,
                                                              infernix::FastPath::Preemption},
                          "--config's array of a repeatable option did not reach the option in order");

        // Each rejection names the offending key and its line, so a bad file is never applied in
        // part silently.
        for (const auto& [text, expected] : std::vector<std::pair<std::string, std::string>>{
                 {"prefil-chunk = 4096", "unknown option 'prefil-chunk'"},
                 {"\n\nprefil-chunk = 4096", ":3:1: unknown option 'prefil-chunk'"},
                 {"\"--port\" = 9000", "unknown option '--port'"},
                 {"help = true", "unknown option 'help'"},
                 {"max_context = 4096", "option names use dashes"},
                 {"port = true", "'port' takes a string or a number"},
                 {"port = [8080, 8081]", "'port' takes one value, not an array"},
                 {"fast-path = [true]", "'fast-path' takes strings or numbers"},
                 {"max-context = 2026-10-19", "'max-context' takes a string or a number"},
                 {"greedy = \"yes\"", "'greedy' is a flag"},
                 {"greedy = 1", "'greedy' is a flag"},
                 {"port = 9000\nport = 9100", "invalid TOML"},
                 {"config = \"other.toml\"", "cannot name another"},
                 {"model = 5", "'model' takes the artifact path as a string"},
                 {"model = \"m.infernix\\u0000.old\"", "'model' contains a NUL character"},
                 {"[server]\nport = 9000", "unknown table 'server'"},
                 {"serve = 1", "'serve' must be a table"},
                 {"[serve.http]\nport = 9000", "a table holds options, not other tables"},
                 {"port = 9000,", "invalid TOML"},
                 {"prefill-chunk = 100", "--prefill-chunk must be a positive multiple of 128"},
                 {"port = \"http\"", "invalid port: http"}}) {
            const std::string error =
                parse_error({"infernix-serve", "model.ninfer", "--config", write_config(text)});
            failures += check(error.find(expected) != std::string::npos,
                              ("--config did not reject " + text + " with: " + expected).c_str());
        }
        for (const auto& [command, expected] :
             std::vector<std::pair<std::vector<std::string>, std::string>>{
                 {{"infernix-serve", "model.ninfer", "--config", config, "--config", config},
                  "--config may be given only once"},
                 {{"infernix-serve", "model.ninfer", "--config"}, "--config needs a value"},
                 {{"infernix-serve", "model.ninfer", "--config",
                   (std::filesystem::temp_directory_path() / "infernix-missing-directory-for-test" /
                    "serve.toml")
                       .string()},
                  "cannot be read"}}) {
            failures += check(parse_error(command).find(expected) != std::string::npos,
                              ("--config was not rejected with: " + expected).c_str());
        }
        // An option's value is never read as --config.
        failures += check(parse({"infernix-serve", "model.ninfer", "--model-id", "--config"})
                                  .model_id_override == "--config",
                          "an option value spelled --config was read as a config file");

        // Every option the help lists is a --config key with the command line's arity.
        const std::string help = serve_usage_text("infernix-serve");
        std::set<std::string> listed;
        for (std::size_t at = help.find("--"); at != std::string::npos; at = help.find("--", at + 2)) {
            std::size_t end = at + 2;
            while (end < help.size() &&
                   ((help[end] >= 'a' && help[end] <= 'z') || (help[end] >= '0' && help[end] <= '9') ||
                    help[end] == '-')) {
                ++end;
            }
            listed.insert(help.substr(at, end - at));
        }
        listed.erase("--help");
        listed.erase("--option-table");
        listed.erase("--config");
        failures += check(listed.contains("--port") && listed.contains("--greedy") &&
                              listed.contains("--claude-code-prompt"),
                          "the help lists no options to compare with --config");
        for (const std::string& option : listed) {
            const bool takes_value = parse_error({"infernix-serve", "model.ninfer", option})
                                         .ends_with(option + " needs a value");
            const std::string key   = option.substr(2);
            const std::string error =
                parse_error({"infernix-serve", "model.ninfer", "--config",
                             write_config(takes_value ? key + " = \"1\"\n" : key + " = true\n")});
            failures += check(error.find("unknown option") == std::string::npos &&
                                  error.find("is a flag") == std::string::npos &&
                                  error.find("takes a string") == std::string::npos &&
                                  error.find("invalid TOML") == std::string::npos &&
                                  error.find("has no parser") == std::string::npos,
                              ("--config does not accept the serve option " + option).c_str());
        }
        std::error_code ignored;
        std::filesystem::remove(config, ignored);
    }
    if (failures == 0) { std::cout << "ok\n"; }
    return failures == 0 ? 0 : 1;
}
