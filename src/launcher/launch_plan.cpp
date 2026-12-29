// The launcher's launch planning (Launcher members, launcher.h): launch scripts matched to the library,
// infernix-serve --plan fits and the configuration preview.

#include "launcher/launcher.h"

#include "launcher/launch_script.h"
#include "launcher/load_advice.h"
#include "launcher/option_support.h"
#include "launcher/process.h"
#include "launcher/route_support.h"
#include "launcher/telemetry.h"

#include <algorithm>
#include <cstdio>
#include <span>

namespace infernix::launcher {
namespace {

// The options that name a file or folder the server reads or writes.
constexpr std::string_view kInputPaths[]  = {"--draft-model", "--ngram-volume", "--chat-template", "--expert-stripe", "--lora",
                                             "--loop-adapter", "--context-cost-presets", "--ablate", "--dynamic-lora",
                                             "--ablation-gate"};
constexpr std::string_view kOutputPaths[] = {"--ssd-context-dir", "--prefix-cache-file", "--log-file", "--request-log-jsonl",
                                             "--route-trace", "--expert-state"};

std::string joined(const std::vector<std::string>& items) {
    std::string list;
    for (const std::string& item : items) { list += (list.empty() ? "" : ", ") + item; }
    return list;
}

// What removing these managed flags means: most the launcher sets itself, but the options of a --config file are lost, and
// keys and CORS are the launcher's own settings.
std::vector<std::string> removed_flag_notes(std::vector<std::string> removed, const char* verb) {
    std::vector<std::string> notes;
    const auto take = [&removed](std::string_view flag) { return std::erase(removed, std::string(flag)) != 0; };
    if (take("--config")) {
        notes.push_back("--config is " + std::string(verb) + ": the launcher does not read that file, so none of its options "
                        "apply. Add the ones you need as launch parameters");
    }
    const bool key = take("--api-key"), cors = take("--cors");
    if (key || cors) {
        notes.push_back(std::string(key && cors ? "--api-key and --cors are " : key ? "--api-key is " : "--cors is ") + verb +
                        ": the launcher answers clients itself (Settings, " +
                        (key && cors ? "API keys and Browser access from other origins" : key ? "API keys" : "Browser access from other origins") + ")");
    }
    if (!removed.empty()) { notes.push_back("set by the launcher, so " + std::string(verb) + ": " + joined(removed)); }
    return notes;
}

} // namespace

Json Launcher::import_script_json(const std::string& text, const std::string& file_name) const {
    const ServeOptions serve = serve_options();
    const TakesValue takes   = [&serve](std::string_view flag) { return serve.takes_value(flag); };
    Json commands            = Json::array();
    const EnvLookup inherited = [](const std::string& name) { return environment_variable(name); };
    for (ScriptCommand& command : parse_launch_script(text, script_shell(text, file_name), takes,
                                                      path_utf8(serve_executable().filename()), inherited, file_name.empty())) {
        std::vector<std::string> warnings;
        // NInfer's and earlier releases' bare --tolerant-tool-calls meant on: completed first, or the flag after
        // it would be taken for its value below.
        complete_former_switches(command.args, takes);
        split_equals_forms(command.args, takes);
        const std::optional<std::string> alias = flag_value(command.args, "--model-id");
        std::vector<std::string> removed = strip_managed_flags(command.args, takes);
        // A script the launcher exported names the file it keeps for that configuration (completed_args). Another one gets its own.
        if (const auto kept = flag_value(command.args, "--prefix-cache-file");
            kept && utf8_path(*kept).parent_path().filename() == kPrefixCacheFolder) {
            remove_flag(command.args, "--prefix-cache-file", takes);
            removed.emplace_back("--prefix-cache-file");
        }
        for (std::string& note : removed_flag_notes(std::move(removed), "dropped")) { warnings.push_back(std::move(note)); }
        if (!command.dropped.empty()) {
            warnings.push_back("the script's own arguments are not known here, so dropped: " + joined(command.dropped));
        }
        if (!command.inherited.empty()) {
            warnings.push_back(joined(command.inherited) + ": the script takes in the value of another variable of this computer; "
                               "the configuration keeps it as it is now");
        }
        if (!command.follows.empty()) {
            warnings.push_back(joined(command.follows) + ": the script adds to this computer's own value, which stands as " +
                               "%" + command.follows.front() + "% in the configuration and is read again at each start (what the "
                               "script took from other variables stays as it is now)");
        }
        if (!command.unset.empty()) {
            warnings.push_back(joined(command.unset) + ": set nowhere in the script or on this computer (the import does not "
                               "read an if or for line), so empty here, as when the script runs without them");
        }
        // The script's relative paths start at the folder it changed to; the launcher starts the server in its data folder.
        const auto rebase = [&](std::string& path) {
            if (path.empty() || utf8_path(path).is_absolute() || path_identity(utf8_path(command.folder)) == path_identity(options_.data_dir)) {
                return true;
            }
            if (!command.folder.empty()) { path = path_utf8((utf8_path(command.folder) / utf8_path(path)).lexically_normal()); }
            return !command.folder.empty();
        };
        std::vector<std::string> unplaced;
        if (!command.folder.empty() || command.folder_unknown) {
            (void)rebase(command.artifact); // else found by its file name
            for (const auto& flags : {std::span<const std::string_view>(kInputPaths), std::span<const std::string_view>(kOutputPaths)}) {
                for (const std::string_view flag : flags) {
                    std::optional<std::string> value = flag_value(command.args, flag);
                    if (!value || (flag == "--expert-state" && *value == "off")) { continue; }
                    const std::string written = *value;
                    if (!rebase(*value)) { unplaced.push_back(std::string(flag) + " " + written); }
                    if (*value != written) { set_flag(command.args, flag, *value); }
                }
            }
        }
        if (!unplaced.empty()) {
            warnings.push_back("the script changes to a folder the launcher does not know, and these paths start there: " +
                               joined(unplaced) + ". Give them in full");
        }
        if (command.script_relative) {
            warnings.push_back("the command's paths start at the script's own folder (%~dp0), which the launcher does not "
                               "know: check the artifact and option paths against the folder the script lives in");
        }
        if (lower(path_utf8(utf8_path(command.executable).filename())).starts_with("ninfer")) {
            warnings.push_back("a command for NInfer's server (ninfer-serve): options infernix-serve lacks are named below");
        }
        if (serve.found && !serve.options.empty()) {
            for (const std::string& arg : command.args) {
                if (!arg.starts_with("--")) { continue; }
                const std::string flag = arg.substr(0, arg.find('='));
                if (!serve.known(flag)) { warnings.push_back(flag + " is not an option of this infernix-serve"); }
            }
        }
        // The artifact: by its path, else by its file name when exactly one model has it. Paths and names
        // compare as the filesystem does (not case-folded on Linux); a name two models share is not a match.
        Json model = nullptr;
        if (!command.artifact.empty()) {
            std::lock_guard lock(library_mutex_);
            const ScriptArtifactMatch match = match_script_artifact(library_.models, command.artifact);
            if (match.model != nullptr) {
                model = {{"key", match.model->key}, {"name", match.model->name}, {"file_name", match.model->file_name}};
            } else if (!match.candidates.empty()) {
                std::string list;
                for (const ScannedModel* candidate : match.candidates) {
                    list += (list.empty() ? "" : ", ") + path_utf8(candidate->path);
                }
                warnings.push_back(std::to_string(match.candidates.size()) + " models of the library are named " +
                                   path_utf8(utf8_path(command.artifact).filename()) + " and none is at " + command.artifact +
                                   ": choose one (" + list + ")");
            }
        } else {
            warnings.push_back("the command names no artifact");
        }
        Json env = Json::array();
        for (const auto& [name, value] : command.env) { env.push_back({{"name", name}, {"value", value}}); }
        commands.push_back({{"artifact", command.artifact},
                            {"model", model},
                            {"alias", alias ? Json(*alias) : Json(nullptr)},
                            {"args", command.args},
                            {"env", env},
                            {"warnings", warnings}});
    }
    return {{"commands", commands}};
}

Launcher::LoadedMemory Launcher::loaded_memory(const std::string& config_id, const Args& args, const EnvVars& env) const {
    LoadedMemory out;
    const auto [instance, metrics] = supervisor_->snapshot_with_metrics();
    if (instance.state != InstanceState::Ready && instance.state != InstanceState::Starting) { return out; }
    out.alias = instance.alias.empty() ? "a model" : instance.alias;
    out.own   = instance.model_key == config_id;
    // Read once it is ready: while it loads, what it holds still grows and it reports nothing.
    if (instance.state != InstanceState::Ready || !metrics.is_object()) { return out; }
    const Json memory = metrics.value("memory", Json::object());
    const auto held   = [&memory](const char* where) -> std::uint64_t {
        if (!memory.is_object() || !memory.contains(where) || !memory[where].is_object()) { return 0; }
        return json_or<std::uint64_t>(memory[where], "process_bytes", 0);
    };
    out.ram = held("host");
    // Another GPU's memory frees nothing on the planned one. With one GPU there is nothing to tell apart.
    if (const std::optional<SystemReading> reading = telemetry_->latest(); reading && reading->gpus.size() > 1) {
        const auto planned = effective_gpu_position(reading->gpus, device_selection(args, env));
        const auto loaded  = effective_gpu_position(
            reading->gpus, device_selection(instance.argv, instance.attached ? EnvVars{} : effective_env(instance.model_key)));
        out.other_gpu = !planned || !loaded || *planned != *loaded;
    }
    if (!out.other_gpu) { out.vram = held("device"); }
    return out;
}

Json Launcher::fit_plan_json(const std::string& config_id, const ScannedModel& model, const Args& args,
                             const EnvVars& env, std::chrono::milliseconds timeout) const {
    Json out = {{"supported", true},    {"fits", nullptr},       {"summary", ""},      {"vram", nullptr},
                {"ram", nullptr},       {"max_context", nullptr}, {"kv_tokens", nullptr}, {"kv_tokens_max", nullptr}, {"error", nullptr},
                {"suggestions", Json::array()}, {"report", nullptr}};
    const ServeOptions serve = serve_options();
    if (!serve.options.empty() && !serve.known("--plan")) {
        out["supported"] = false;
        out["summary"]   = "this infernix-serve cannot plan (no --plan); update it";
        return out;
    }
    if (!serve.options.empty() && serve.option_table.rows.empty()) {
        out["supported"] = false;
        out["summary"]   = serve.error.value_or("infernix-serve gave no option table");
        return out;
    }
    const TakesValue takes = [&serve](std::string_view flag) { return serve.takes_value(flag); };
    Args own               = args;
    strip_managed_flags(own, takes);
    strip_unsupported_options(serve.option_table, own, model, takes);
    own = completed_args(config_id, std::move(own)); // the plan of what a load would run
    // The loaded model is unloaded before another one (or this one again) loads: what it holds counts as free.
    LoadedMemory loaded = loaded_memory(config_id, args, env);
    if (!serve.known("--plan-freed-vram-mib")) { loaded.vram = loaded.ram = 0; } // an infernix-serve before these options
    if (loaded.vram >> 20 != 0) { own.insert(own.end(), {"--plan-freed-vram-mib", std::to_string(loaded.vram >> 20)}); }
    if (loaded.ram >> 20 != 0) { own.insert(own.end(), {"--plan-freed-ram-mib", std::to_string(loaded.ram >> 20)}); }
    // From the data directory, as the load runs, so relative options mean the same.
    const PlanCapture captured =
        capture_serve_plan(serve_executable(), model.path, own, options_.data_dir, timeout, env);
    const std::optional<CaptureResult>& run = captured.run;
    const std::optional<std::string>& text  = captured.report_text;
    Json plan;
    try {
        if (text) { plan = Json::parse(*text); }
    } catch (const Json::exception&) {}
    if (!plan.is_object()) {
        out["error"]   = plan_run_failure(run);
        out["summary"] = out["error"];
        return out;
    }
    out["report"] = plan;
    if (plan.value("error", Json(nullptr)).is_string()) { out["error"] = plan["error"]; }
    if (plan.contains("fits") && plan["fits"].is_boolean()) { out["fits"] = plan["fits"]; }
    const auto bytes = [](const Json& object, const char* key) { return json_or<std::uint64_t>(object, key, 0); };
    const Json gpu   = plan.value("gpu", Json::object());
    const Json vram  = plan.value("vram", Json::object());
    const Json ram   = plan.value("ram", Json::object());
    // An elastic KV pool's "KV cache" part is what the start maps (kv_mapped_bytes), so the parts add up to the planned
    // total; kv_bytes is the ceiling it can grow to by borrowing from the expert cache (RX-845).
    Json vram_parts = vram;
    if (vram.is_object() && vram.contains("kv_mapped_bytes") && vram["kv_mapped_bytes"].is_number()) {
        vram_parts["kv_bytes"] = vram["kv_mapped_bytes"];
    }
    const auto parts = [&](const Json& source, std::initializer_list<std::pair<const char*, const char*>> names) {
        Json list = Json::array();
        for (const auto& [key, label] : names) {
            if (const std::uint64_t value = bytes(source, key); value > 0) { list.push_back({{"label", label}, {"bytes", value}}); }
        }
        return list;
    };
    if (vram.is_object() && !vram.empty()) {
        out["vram"] = {{"total", bytes(gpu, "total_bytes")},
                       {"available", bytes(gpu, "free_bytes")},
                       {"planned", bytes(vram, "planned_bytes")},
                       {"parts", parts(vram_parts, {{"weights_bytes", "Weights"},
                                              {"draft_screen_bytes", "Draft screen"},
                                              {"dspine_head_write_bytes", "Drafter head writes"},
                                              {"adapter_bytes", "Adapters"},
                                              {"kv_bytes", "KV cache"},
                                              {"workspace_bytes", "Workspace"},
                                              {"graph_allowance_bytes", "CUDA graph reserve"},
                                              {"expert_cache_bytes", "Expert cache"},
                                              {"headroom_bytes", "Headroom"}})}};
    }
    if (ram.is_object() && !ram.empty()) {
        out["ram"] = {{"total", bytes(ram, "total_bytes")},
                      {"available", bytes(ram, "available_bytes")},
                      {"planned", bytes(ram, "planned_bytes")},
                      {"parts", parts(ram, {{"experts_bytes", "Experts"},
                                            {"pinned_bytes", "Pinned"},
                                            {"host_context_bytes", "Host prefix cache"},
                                            {"ngram_bytes", "N-gram table"},
                                            {"ram_free_bytes", "Left free (--ram-free-mib)"}})}};
    }
    if (plan.contains("max_context") && plan["max_context"].is_number()) { out["max_context"] = plan["max_context"]; }
    if (vram.contains("kv_tokens") && vram["kv_tokens"].is_number()) { out["kv_tokens"] = vram["kv_tokens"]; }
    // A start that sizes its KV once its CUDA graphs are captured: kv_tokens is the floor, this the most it reaches.
    if (vram.contains("kv_tokens_max") && vram["kv_tokens_max"].is_number()) { out["kv_tokens_max"] = vram["kv_tokens_max"]; }

    const auto gib = [](std::uint64_t value) {
        char text_buffer[32];
        std::snprintf(text_buffer, sizeof(text_buffer), "%.1f", static_cast<double>(value) / (1ull << 30));
        return std::string(text_buffer);
    };
    std::string summary;
    if (out["fits"].is_boolean()) {
        summary = out["fits"].get<bool>() ? "Fits: " : "Does not fit: ";
        if (!out["vram"].is_null()) {
            summary += gib(bytes(vram, "planned_bytes")) + " of " + gib(bytes(gpu, "total_bytes")) + " GiB VRAM";
        }
        if (!out["ram"].is_null()) {
            summary += (out["vram"].is_null() ? "" : ", ") + gib(bytes(ram, "planned_bytes")) + " of " +
                       gib(bytes(ram, "total_bytes")) + " GiB RAM";
        }
        if (!out["fits"].get<bool>() && out["error"].is_string()) { summary += " (" + out["error"].get<std::string>() + ")"; }
    } else {
        summary = out["error"].is_string() ? out["error"].get<std::string>() : "no answer";
    }
    // What the running model holds, and whether the plan could count it as free.
    if (!loaded.alias.empty()) {
        const std::string who = loaded.own ? "this model" : loaded.alias;
        if (loaded.vram != 0 && loaded.ram != 0) {
            summary += " (" + who + " is loaded: the memory it holds counts as free)";
        } else if (loaded.ram != 0 && loaded.other_gpu) {
            summary += " (" + who + " is loaded, on another GPU as far as the launcher can tell: only the RAM it holds counts as free)";
        } else {
            summary += " (measured with " + who + " loaded: its memory counts as used; unload it for an exact answer)";
        }
    }
    out["summary"] = summary;

    if (out["fits"] == false) {
        const std::string error = out["error"].is_string() ? out["error"].get<std::string>() : std::string();
        const PlanFigures figures = plan_figures(plan);
        std::string kind          = figures.kv_required_bytes ? "vram" : classify_load_failure(error).value_or("");
        if (kind.empty()) { kind = bytes(vram, "left_bytes") == 0 && !vram.empty() ? "vram" : "ram"; }
        ResourceFacts facts;
        facts.ram_total     = bytes(ram, "total_bytes");
        facts.ram_available = bytes(ram, "available_bytes");
        facts.vram_total    = bytes(gpu, "total_bytes");
        Json suggestions    = Json::array();
        for (const LoadSuggestion& suggestion : suggest_load_fixes(kind, model, args, figures, facts)) {
            suggestions.push_back(to_json(suggestion));
        }
        // The plan's own largest context comes first when it is smaller than asked, in place of the
        // estimate from the shortfall's figures.
        if (!context_auto(args) && out["max_context"].is_number_unsigned() && out["max_context"].get<std::uint64_t>() < context_length(args) &&
            out["max_context"].get<std::uint64_t>() > 0) {
            const std::uint64_t fit_tokens = out["max_context"].get<std::uint64_t>();
            Json kept = Json::array();
            for (const Json& suggestion : suggestions) {
                const Json& changes = suggestion.at("changes");
                if (std::none_of(changes.begin(), changes.end(), [](const Json& change) { return change.value("flag", "") == "--max-context"; })) {
                    kept.push_back(suggestion);
                }
            }
            std::string tokens = std::to_string(fit_tokens);
            for (int at = static_cast<int>(tokens.size()) - 3; at > 0; at -= 3) { tokens.insert(static_cast<std::size_t>(at), ","); }
            const std::vector<FlagChange> lowered = lower_context(args, fit_tokens);
            const LoadSuggestion fit{"Lower the context to " + tokens + " tokens" + (lowered.size() > 1 ? " and the KV capacity with it" : ""),
                                     "The largest --max-context that fits with these settings, by the server's own sizing.", lowered};
            kept.insert(kept.begin(), to_json(fit));
            suggestions = std::move(kept);
        }
        out["suggestions"] = suggestions;
    }
    return out;
}

Json Launcher::preview_json(const std::string& config_id, const ScannedModel& model, const std::string& alias,
                            Args args, const EnvVars& env) const {
    const ServeOptions serve = serve_options();
    const TakesValue takes   = [&serve](std::string_view flag) { return serve.takes_value(flag); };
    std::vector<std::string> warnings;
    split_equals_forms(args, takes); // as Save writes them
    const std::vector<std::string> removed = strip_managed_flags(args, takes);
    for (std::string& note : removed_flag_notes(removed, "removed")) { warnings.push_back(std::move(note)); }
    // An offload option on a model whose experts would stay resident (Qwen4-35B-A3B's NVFP4 artifacts) keeps them
    // offloaded, which refuses --max-context auto: the strip below drops it, said here as what it is.
    const bool offloaded_auto = context_auto(args) && supports_context_auto(model) && !supports_context_auto(model, args);
    std::vector<std::string> unsupported = strip_unsupported_options(serve.option_table, args, model, takes);
    if (offloaded_auto) {
        std::erase(unsupported, std::string("--max-context"));
        warnings.push_back("--max-context auto is left out: the expert offload options (--expert-ram-mib N, --expert-csf, "
                           "--expert-stripe, --expert-tail-skip) keep " + model.family_label +
                           "'s routed experts offloaded, which share the VRAM with the KV cache; infernix-serve's default "
                           "context (8192) applies unless --max-context N is given (Will it fit? reports the largest)");
    }
    if (!unsupported.empty()) {
        std::string list;
        for (const std::string& flag : unsupported) { list += (list.empty() ? "" : ", ") + flag; }
        warnings.push_back(model.family_label + " does not take these options, so they are left out: " + list);
    }
    if (serve.found && !serve.options.empty()) {
        for (const std::string& arg : args) {
            if (!arg.starts_with("--")) { continue; }
            const std::string flag = arg.substr(0, arg.find('='));
            if (!serve.known(flag)) {
                warnings.push_back(flag + " is not an option of this infernix-serve");
            } else if (arg.size() > flag.size() && serve.takes_value(flag) == false) {
                warnings.push_back(flag + " takes no value, so infernix-serve refuses " + arg);
            }
        }
    } else if (serve.error) {
        warnings.push_back(*serve.error);
    }
    for (const std::string_view flag : kInputPaths) {
        if (const std::optional<std::string> value = flag_value(args, flag)) {
            std::error_code error;
            // The server starts in the data folder: a relative path means a file there.
            if (!std::filesystem::exists(options_.data_dir / utf8_path(*value), error)) {
                warnings.push_back(std::string(flag) + ": file not found: " + *value);
            }
        }
    }
    if (const std::optional<std::string> sidecar = flag_value(args, "--ablate");
        sidecar && iequals(path_utf8(utf8_path(*sidecar).extension()), ".json")) {
        warnings.push_back("--ablate names an old-format sidecar (" + *sidecar +
                           "): infernix-serve reads .safetensors sidecars; convert it under Models, Ablation sidecars");
    }
    // Options infernix-serve refuses without another (the NOTES of its --help): named here, before
    // a load fails on them.
    const auto set = [&args](std::string_view flag) {
        const std::optional<std::string> value = flag_value(args, flag);
        return value ? *value != "0" : has_flag(args, flag);
    };
    const auto needs = [&](std::string_view flag, std::string_view other, bool other_set) {
        if (set(flag) && !other_set) { warnings.push_back(std::string(flag) + " needs " + std::string(other)); }
    };
    needs("--dynamic-lora", "--ablation-gate", set("--ablation-gate"));
    needs("--ablation-gate", "--dynamic-lora", set("--dynamic-lora"));
    if (set("--dynamic-lora")) {
        for (const char* flag : {"--ablate", "--dynamic-ablation", "--lossless"}) {
            if (set(flag)) { warnings.push_back(std::string("--dynamic-lora conflicts with ") + flag); }
        }
    }
    needs("--ssd-context-gib", "--ssd-context-dir", set("--ssd-context-dir"));
    needs("--ssd-context-dir", "--ssd-context-gib", set("--ssd-context-gib"));
    needs("--ssd-context-gib-per-hour", "--ssd-context-gib and --ssd-context-dir",
          set("--ssd-context-gib") && set("--ssd-context-dir"));
    if (const std::optional<std::string> folder = flag_value(args, "--ssd-context-dir")) {
        std::error_code error;
        if (!std::filesystem::is_directory(options_.data_dir / utf8_path(*folder), error)) {
            warnings.push_back("--ssd-context-dir: folder not found: " + *folder);
        }
    }
    needs("--prefix-cache-save-mins",
          "a prefix cache file (Settings, Keep each model's prefix cache, or --prefix-cache-file)",
          has_flag(args, "--prefix-cache-file") || has_flag(args, "--causal-scoring") || // which leaves both unused
              prefix_cache_file(config_id, args).has_value());
    if (refuses_zero_host_tier(model, args)) {
        warnings.push_back("--host-context-mib 0 is refused: " + model.family_label +
                           " keeps its prefix cache's snapshots in RAM. Give it a size (or auto), or turn the cache off with "
                           "--no-prefix-reuse");
    }
    if (has_flag(args, "--no-thinking") && flag_value(args, "--reasoning-effort").value_or("none") != "none") {
        warnings.push_back("--reasoning-effort conflicts with --no-thinking");
    }
    needs("--ngram-native-sessions", "--ngram-archive-mib", set("--ngram-archive-mib"));
    needs("--request-log-max-mib", "--request-log-jsonl", set("--request-log-jsonl"));
    needs("--request-log-keep", "--request-log-max-mib", set("--request-log-max-mib"));
    if (flag_value(args, "--dynamic-ablation").value_or("") == "on") {
        if (const std::optional<std::string> sidecar = flag_value(args, "--ablate")) {
            // A sidecar of the library says whether it carries a gate; one outside it is checked at load.
            const std::filesystem::path wanted = options_.data_dir / utf8_path(*sidecar);
            std::lock_guard lock(library_mutex_);
            for (const ScannedSidecar& known : library_.sidecars) {
                std::error_code error;
                if (!known.gated && std::filesystem::equivalent(known.path, wanted, error)) {
                    warnings.push_back("--dynamic-ablation on needs a sidecar with a gate: " + known.name +
                                       " has none");
                }
            }
        } else {
            warnings.push_back("--dynamic-ablation on needs --ablate");
        }
    }
    if (flag_value(args, "--vision-offload").value_or("") == "on" && !has_flag(args, "--vision")) {
        warnings.push_back("--vision-offload on needs --vision");
    }
    // The dense 27Bs' default context is auto, which sizes a generation server; a scoring server refuses it.
    if (has_flag(args, "--causal-scoring") && flag_value(args, "--max-context").value_or("") == "auto") {
        warnings.push_back("--causal-scoring needs --max-context N: auto sizes a generation server's KV cache");
    }
    if (model.needs_ngram_volume && !model.own_ngram_volume && !has_flag(args, "--ngram-volume")) {
        warnings.push_back(model.family_label +
                           " needs an n-gram volume (--ngram-volume): none was found in the model folders; download one "
                           "in Discover");
    }
    if (!model.missing_files.empty()) {
        warnings.push_back("missing or incomplete parts: " + std::to_string(model.missing_files.size()));
    }
    // infernix-serve serves at most 1,048,576 positions: a native context of that many (Qwen4-35B-A3B) leaves YaRN
    // nothing to add.
    if (model.native_context >= kMaxContextPositions && context_length(args) > kMaxContextPositions) {
        warnings.push_back("--max-context is beyond the 1,048,576 positions infernix-serve serves");
    } else if (model.native_context != 0 && context_length(args) > model.native_context &&
               !has_flag(args, "--rope-yarn-factor")) {
        warnings.push_back("--max-context is beyond the model's native " + std::to_string(model.native_context) +
                           " tokens: add --rope-yarn-factor");
    }
    for (const auto& [name, value] : env) {
        if (name.empty() || name.find('=') != std::string::npos) { warnings.push_back("not a variable name: " + name); }
    }
    // A runnable line: the configured child port, else 8080 as an exported script uses (a load picks a free port
    // itself when none is configured).
    const int child_port                   = store_.settings().child_port;
    const std::vector<std::string> managed = {"--host", "127.0.0.1", "--port", std::to_string(child_port != 0 ? child_port : 8080),
                                              "--model-id", alias,
                                              "--any-model-name", "--log-stats-panel", "off", "--log-colours", "off"};
    std::vector<std::string> argv = {path_utf8(serve_executable()), path_utf8(model.path)};
    const Args own                = completed_args(config_id, std::move(args));
    argv.insert(argv.end(), own.begin(), own.end());
    argv.insert(argv.end(), managed.begin(), managed.end());
    const std::string command_line = runnable_command_line(env, argv);
    return {{"executable", path_utf8(serve_executable())},
            {"argv", argv},
            {"command_line", command_line},
            {"warnings", warnings},
            {"managed", Json::array({"--host", "--port", "--model-id", "--any-model-name", "--log-stats-panel",
                                     "--log-colours"})}};
}

} // namespace infernix::launcher
