#include "models/qwen4_exp/loop.h"

#include "artifact/schema.h"
#include "models/qwen3_5/load/loop.h" // loop_adapter_files: the same file naming

#include <algorithm>
#include <cstdio>
#include <fstream>
#include <map>
#include <sstream>
#include <string>
#include <vector>

namespace infernix::models::qwen4_exp {
namespace {

using artifact::ArtifactError;
using artifact::Json;

[[noreturn]] void refuse(const std::filesystem::path& source, const std::string& what) {
    throw ArtifactError("loop adapter " + source.string() + " is refused: " + what);
}

std::uint32_t member(const Json& value, const char* key, const std::filesystem::path& source) {
    if (!value.contains(key) || !value.at(key).is_number_integer() || value.at(key).get<std::int64_t>() < 0) {
        refuse(source, std::string("its loop_config has no non-negative integer '") + key + "'");
    }
    return static_cast<std::uint32_t>(value.at(key).get<std::int64_t>());
}

std::string text_member(const Json& value, const char* key, const char* fallback) {
    return value.contains(key) && value.at(key).is_string() ? value.at(key).get<std::string>() : fallback;
}

Json read_json(const std::filesystem::path& path, const std::filesystem::path& source) {
    std::ifstream in(path, std::ios::binary);
    std::stringstream body;
    body << in.rdbuf();
    try {
        return Json::parse(body.str());
    } catch (const Json::exception& parse) {
        refuse(source, path.string() + " is not JSON (" + parse.what() + ")");
    }
}

// The LoRA modules a qwen4_exp layer carries in an alesha-v3 checkpoint (the router's with router LoRA).
std::vector<std::string> lora_modules(const TextConfig& text, std::uint32_t layer, bool router) {
    std::vector<std::string> out;
    if (text.layer_types.at(layer) == MixerKind::Gdn) {
        out = {"linear_attn.in_proj_qkv", "linear_attn.in_proj_z", "linear_attn.in_proj_a", "linear_attn.in_proj_b",
               "linear_attn.out_proj"};
    } else {
        out = {"self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.o_proj"};
    }
    for (const char* leaf : {"mlp.shared_expert.gate_proj", "mlp.shared_expert.up_proj", "mlp.shared_expert.down_proj"}) {
        out.emplace_back(leaf);
    }
    if (router) { out.emplace_back("mlp.gate"); }
    return out;
}

} // namespace

std::string loop_mixer_prefix(std::uint32_t step) { return "core_steps." + std::to_string(step) + ".mixer."; }

void apply_loop_config(TextConfig& text, const LoadOptions& options) {
    if (options.loop_adapter.empty()) { return; }
    const auto files                    = qwen3_5::loop_adapter_files(options.loop_adapter);
    const std::filesystem::path& source = files.weights.parent_path();
    const Json root                     = read_json(files.config, source);
    if (!root.is_object() || !root.contains("loop_config") || !root.at("loop_config").is_object()) {
        refuse(source, files.config.string() + " has no loop_config");
    }
    const Json& c = root.at("loop_config");
    if (text_member(c, "mode", "") != "gated_workspace") {
        refuse(source, "it is not an alesha-v3 gated_workspace checkpoint (convert a looped-qwen4-exp-v1 checkpoint "
                       "with its trainer's export first)");
    }
    if (options.lossless) { refuse(source, "the lossless route runs no loop adapter"); }
    if (!options.ablate.empty()) { refuse(source, "--ablate and --loop-adapter cannot be combined"); }
    if (c.value("enable_dflash_bridges", false)) {
        refuse(source, "it trains DFlash bridges (enable_dflash_bridges), which Infernix does not implement");
    }
    if (!c.value("per_pass_conditioning", false)) {
        refuse(source, "it trains no per-pass conditioning (per_pass_conditioning), which Infernix requires");
    }
    if (member(c, "hc_count", source) != text.hc.streams || member(c, "hidden_size", source) != text.hidden_size) {
        refuse(source, "it was trained for " + std::to_string(member(c, "hc_count", source)) + " streams of " +
                           std::to_string(member(c, "hidden_size", source)) + ", this model has " +
                           std::to_string(text.hc.streams) + " of " + std::to_string(text.hidden_size));
    }
    LoopConfig& loop     = text.loop;
    loop.core_begin      = member(c, "core_start", source);
    loop.core_end        = member(c, "core_end", source);
    loop.max_passes      = member(c, "max_passes", source);
    loop.entry_rank      = member(c, "entry_rank", source);
    loop.mixer_rank      = member(c, "mixer_rank", source);
    loop.trained_passes  = c.contains("max_trained_passes") ? member(c, "max_trained_passes", source)
                           : root.contains("T_max")         ? member(root, "T_max", source)
                                                            : loop.max_passes + 1;
    // The last layer stays out of the core: its trimmed MoE (the logit columns only) must run once, after the loop.
    if (loop.core_begin >= loop.core_end || loop.core_end >= text.num_hidden_layers) {
        refuse(source, "its core [" + std::to_string(loop.core_begin) + ", " + std::to_string(loop.core_end) +
                           ") does not lie before the last of this model's " + std::to_string(text.num_hidden_layers) +
                           " layers");
    }
    if (loop.in_core(text.ple.layer)) {
        refuse(source, "its core holds the PLE injection's layer");
    }
    for (const auto rank : {loop.entry_rank, loop.mixer_rank}) {
        if (rank == 0 || rank > 128 || rank % 4 != 0) {
            refuse(source, "its mixer and entry ranks must be multiples of four up to 128");
        }
    }
    if (loop.max_passes < 2) { refuse(source, "its max_passes is below 2"); }
    // The alesha-v3 schema's defaults where a key is absent (the trainer's LoopNextConfig.from_dict).
    if (c.contains("mixer_layers")) {
        if (!c.at("mixer_layers").is_array()) { refuse(source, "its mixer_layers is not a list"); }
        for (const Json& layer : c.at("mixer_layers")) {
            if (!layer.is_number_integer() || !loop.in_core(layer.get<std::uint32_t>())) {
                refuse(source, "a mixer layer lies outside its core");
            }
            loop.mixer_steps.push_back(layer.get<std::uint32_t>() - loop.core_begin);
        }
        std::sort(loop.mixer_steps.begin(), loop.mixer_steps.end());
        loop.mixer_steps.erase(std::unique(loop.mixer_steps.begin(), loop.mixer_steps.end()), loop.mixer_steps.end());
    } else {
        for (std::uint32_t step = 0; step < loop.core_layers(); ++step) { loop.mixer_steps.push_back(step); }
    }
    if (loop.mixer_steps.size() > 16) { refuse(source, "it has more than 16 cross-pass mixers"); }
    if (text_member(c, "mixer_source", "core_exit") != "core_exit") {
        refuse(source, "its mixers read pre-layer taps (mixer_source layer_tap); Infernix implements core_exit");
    }
    const std::string s_hat = text_member(c, "s_hat_mode", "mul_ref_rms");
    if (s_hat != "rms_match" && s_hat != "mul_ref_rms") { refuse(source, "its s_hat_mode is '" + s_hat + "'"); }
    loop.mul_ref_rms     = s_hat == "mul_ref_rms";
    loop.delta_rms_match = c.value("delta_rms_match", false);
    const std::string cd_mode = text_member(c, "loop_cd_rms_mode", "global");
    const std::string cd_ref  = text_member(c, "loop_cd_ref", "prev");
    if ((cd_mode != "per_stream" && cd_mode != "global") || (cd_ref != "first" && cd_ref != "prev")) {
        refuse(source, "its LoopCD-Hidden mode or reference is not one Infernix implements");
    }
    loop.cd_per_stream      = cd_mode == "per_stream";
    loop.cd_reference_first = cd_ref == "first";
    loop.cd_rms_match       = c.value("loop_cd_rms_match", true);
    loop.passes = options.loop_passes != 0 ? options.loop_passes : std::max<std::uint32_t>(1, c.value("num_passes", 3U));
    if (loop.passes > loop.max_passes) {
        refuse(source, "--loop-passes " + std::to_string(loop.passes) + " exceeds its max_passes " +
                           std::to_string(loop.max_passes));
    }
    if (options.loop_default_passes != 0 && options.loop_default_passes != loop.passes) {
        refuse(source, "a qwen4_exp model runs every request at --loop-passes: --loop-default-passes is not offered");
    }
    if (options.loop_cd_omega != 0.0F && loop.passes < 2) {
        refuse(source, "--loop-cd-omega contrasts the last pass with an earlier one: it needs --loop-passes 2 or more");
    }
    loop.cd_omega = options.loop_cd_omega;
    if (options.loop_prompt_split && loop.passes < 2) {
        refuse(source, "--loop-prompt-split runs the prompt on one pass and generation on all of them: it needs "
                       "--loop-passes 2 or more");
    }
    loop.prompt_split = options.loop_prompt_split;
    // The later passes' state slots, after the stored layers' of each kind.
    loop.state_index.clear();
    for (std::uint32_t p = 1; loop.active() && p < loop.passes; ++p) {
        for (std::uint32_t l = loop.core_begin; l < loop.core_end; ++l) {
            loop.state_index.push_back(text.layer_types[l] == MixerKind::Gdn ? text.gdn_layers++
                                                                            : text.attention_layers++);
        }
    }
}

LoopAdapter read_loop_adapter(const std::filesystem::path& path, const TextConfig& text) {
    const auto files = qwen3_5::loop_adapter_files(path);
    const LoopConfig& loop = text.loop;
    LoopAdapter out;
    out.source = files.weights.parent_path();
    out.file   = std::make_shared<const artifact::SafetensorsFile>(files.weights);
    const Json root   = read_json(files.config, out.source);
    const Json& c     = root.at("loop_config");
    const bool router = c.value("lora_moe_router", false) || c.value("router_lora_rank", 0) > 0 ||
                        c.value("gate_lora_rank", 0) > 0;
    const std::uint32_t coda = c.value("coda_lora_layers", 0U);
    const std::uint64_t h = std::uint64_t(text.hc.streams) * text.hidden_size, slots = loop.max_passes - 1;
    std::map<std::string, std::vector<std::uint64_t>> expected;
    const std::string e = kLoopEntryPrefix;
    expected[e + "norm_s.weight"] = {h};
    expected[e + "norm_a.weight"] = {h};
    expected[e + "entry_a"]       = {loop.entry_rank, 2 * h};
    expected[e + "entry_b"]       = {h, loop.entry_rank};
    for (const char* gate : {"g_state", "g_mix"}) {
        expected[e + gate + "_base"] = {h};
        expected[e + gate + "_pass"] = {slots, h};
        expected[e + gate + "_rem"]  = {slots, h};
    }
    for (const std::uint32_t step : loop.mixer_steps) {
        const std::string m = loop_mixer_prefix(step);
        expected[m + "norm.weight"] = {h};
        expected[m + "mix_a"]       = {loop.mixer_rank, h};
        expected[m + "mix_b"]       = {h, loop.mixer_rank};
        for (const char* base : {"delta_kappa", "gamma"}) { expected[m + base] = {h}; }
        for (const char* table : {"dkappa_pass", "dkappa_rem", "gamma_pass", "gamma_rem"}) {
            expected[m + table] = {slots, h};
        }
    }
    for (const auto& [name, shape] : expected) {
        const auto found = out.file->tensors().find(name);
        if (found == out.file->tensors().end()) {
            refuse(out.source, "it has no tensor '" + name + "': it was trained for another base model or is not a "
                               "Looped Qwen4 adapter");
        }
        if (found->second.shape != shape) {
            refuse(out.source, "its tensor '" + name + "' has another shape than this model needs");
        }
    }
    // The LoRA pairs may be stored (their B zero, so the layers run as stored); a nonzero B is a trained update
    // Infernix does not run on qwen4_exp.
    const auto lora = [&](const std::string& prefix, std::uint32_t layer, bool core) {
        for (const std::string& leaf : lora_modules(text, layer, router && core)) {
            const std::string p = prefix + leaf + ".";
            if (!out.file->tensors().contains(p + "lora_b")) { continue; }
            const auto b = out.read(p + "lora_b");
            if (std::any_of(b.begin(), b.end(), [](float v) { return v != 0.0F; })) {
                refuse(out.source, "its LoRA " + p + "lora_b is trained (nonzero): Infernix runs qwen4_exp loop "
                                   "adapters without core or coda LoRA");
            }
            for (const char* part : {"lora_a", "lora_b", "pass_delta", "rem_delta"}) { expected[p + part] = {}; }
        }
    };
    for (std::uint32_t l = loop.core_begin; l < loop.core_end; ++l) {
        lora("core_steps." + std::to_string(l - loop.core_begin) + ".layer.", l, true);
    }
    for (std::uint32_t j = 0; j < coda && loop.core_end + j < text.num_hidden_layers; ++j) {
        lora("coda." + std::to_string(j) + ".", loop.core_end + j, false);
    }
    for (const auto& [name, tensor] : out.file->tensors()) {
        if (!expected.contains(name)) { refuse(out.source, "its tensor '" + name + "' has no place in the loop"); }
        if (tensor.dtype != "F32" && tensor.dtype != "BF16" && tensor.dtype != "F16") {
            refuse(out.source, "its tensor '" + name + "' is " + tensor.dtype);
        }
    }
    return out;
}

LoopTensors read_loop_tensors(const LoopAdapter& adapter, const LoopConfig& loop) {
    const auto gates = [&](const std::string& base, const std::string& tables) {
        return LoopGateTensors{adapter.read(base), adapter.read(tables + "_pass"), adapter.read(tables + "_rem")};
    };
    LoopTensors out;
    const std::string e = kLoopEntryPrefix;
    out.entry.norm = adapter.read(e + "norm_s.weight");
    const std::vector<float> anchor_norm = adapter.read(e + "norm_a.weight");
    out.entry.norm.insert(out.entry.norm.end(), anchor_norm.begin(), anchor_norm.end());
    out.entry.down   = adapter.read(e + "entry_a");
    out.entry.up     = adapter.read(e + "entry_b");
    out.entry.first  = gates(e + "g_state_base", e + "g_state");
    out.entry.second = gates(e + "g_mix_base", e + "g_mix");
    for (const std::uint32_t step : loop.mixer_steps) {
        const std::string m = loop_mixer_prefix(step);
        LoopBlockTensors block;
        block.norm   = adapter.read(m + "norm.weight");
        block.down   = adapter.read(m + "mix_a");
        block.up     = adapter.read(m + "mix_b");
        block.first  = gates(m + "delta_kappa", m + "dkappa");
        block.second = gates(m + "gamma", m + "gamma");
        out.mixers.push_back(std::move(block));
    }
    return out;
}

std::uint64_t loop_device_bytes(const TextConfig& text) {
    const LoopConfig& loop = text.loop;
    if (!loop.active()) { return 0; }
    const std::uint64_t h = std::uint64_t(text.hc.streams) * text.hidden_size, slots = loop.max_passes - 1;
    const std::uint64_t gates = 2 * (h + 2 * slots * h);
    const auto block          = [&](std::uint64_t norms, std::uint64_t inputs, std::uint64_t rank) {
        return norms * h + inputs * rank + rank * h + gates +
               (loop.delta_rms_match ? rank * rank * text.hc.streams : 0);
    };
    std::uint64_t floats = block(2, 2 * h, loop.entry_rank) + 2;
    floats += loop.mixer_steps.size() * block(1, h, loop.mixer_rank);
    return floats * sizeof(float);
}

std::string LoopAdapter::describe(const LoopConfig& loop) const {
    char line[256];
    std::snprintf(line, sizeof(line),
                  "%u passes over layers %u-%u (trained up to %u), %zu cross-pass mixers of rank %u, entry rank %u%s",
                  loop.passes, loop.core_begin, loop.core_end - 1, loop.trained_passes, loop.mixer_steps.size(),
                  loop.mixer_rank, loop.entry_rank, loop.delta_rms_match ? ", v4 deltas" : "");
    std::string out = line;
    if (loop.cd_omega != 0.0F) {
        std::snprintf(line, sizeof(line), ", LoopCD-Hidden omega %g", loop.cd_omega);
        out += line;
    }
    if (loop.prompt_split) { out += ", prompt split (prompts at one pass)"; }
    return out;
}

} // namespace infernix::models::qwen4_exp
