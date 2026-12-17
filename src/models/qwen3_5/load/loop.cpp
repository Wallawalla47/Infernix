#include "models/qwen3_5/load/loop.h"

#include "artifact/schema.h"
#include "infernix/ops/lora.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <limits>
#include <map>
#include <set>
#include <sstream>
#include <stdexcept>
#include <utility>
#include <vector>

namespace infernix::models::qwen3_5 {
namespace {

using artifact::ArtifactError;
using artifact::Json;

// The release's default depth (its card and every published runner: three passes).
constexpr std::uint32_t kDefaultPasses = 3;

[[noreturn]] void refuse(const std::filesystem::path& source, const std::string& what) {
    throw ArtifactError("loop adapter " + source.string() + " is refused: " + what);
}

// A module the adapter updates in one stored layer: its MLX leaf name and the LoraLayer slot it fills.
struct LoopModule {
    const char* leaf;
    std::optional<std::size_t> LoraLayer::*slot;
};

constexpr LoopModule kGdnModules[] = {
    {"linear_attn.in_proj_qkv", &LoraLayer::gdn_qkv},
    {"linear_attn.in_proj_a", &LoraLayer::gdn_a},
    {"linear_attn.in_proj_b", &LoraLayer::gdn_b},
    {"linear_attn.out_proj", &LoraLayer::gdn_output},
    {"mlp.up_proj", &LoraLayer::up},
    {"mlp.down_proj", &LoraLayer::down},
};
constexpr LoopModule kAttentionModules[] = {
    {"self_attn.q_proj", &LoraLayer::query},
    {"self_attn.k_proj", &LoraLayer::key},
    {"self_attn.v_proj", &LoraLayer::value},
    {"self_attn.o_proj", &LoraLayer::output},
    {"mlp.up_proj", &LoraLayer::up},
    {"mlp.down_proj", &LoraLayer::down},
};

std::span<const LoopModule> modules_of(MixerKind kind) {
    return kind == MixerKind::FullAttention ? std::span<const LoopModule>(kAttentionModules)
                                            : std::span<const LoopModule>(kGdnModules);
}

// [inputs, outputs] of a module in this model.
std::pair<std::uint64_t, std::uint64_t> widths(const TextConfig& text, const std::string& leaf) {
    const std::uint64_t h = text.hidden_size;
    const auto& g         = *text.gdn;
    const auto& a         = *text.attention;
    const auto inter      = std::get<DenseConfig>(text.ffn).intermediate_size;
    if (leaf == "linear_attn.in_proj_qkv") { return {h, 2 * g.key_width() + g.value_width()}; }
    if (leaf == "linear_attn.in_proj_a" || leaf == "linear_attn.in_proj_b") { return {h, g.linear_num_value_heads}; }
    if (leaf == "linear_attn.out_proj") { return {g.value_width(), h}; }
    if (leaf == "self_attn.q_proj") { return {h, 2 * a.query_width()}; }
    if (leaf == "self_attn.k_proj" || leaf == "self_attn.v_proj") { return {h, a.key_width()}; }
    if (leaf == "self_attn.o_proj") { return {a.query_width(), h}; }
    if (leaf == "mlp.up_proj") { return {h, inter}; }
    return {inter, h}; // mlp.down_proj
}

std::string core_prefix(const LoopConfig& loop, std::uint32_t layer) {
    return "core_steps." + std::to_string(layer - loop.core_begin) + ".";
}
std::string coda_prefix(const LoopConfig& loop, std::uint32_t layer) {
    return "coda." + std::to_string(layer - loop.core_end) + ".";
}

std::uint32_t member(const Json& value, const char* key, const std::filesystem::path& source) {
    if (!value.contains(key) || !value.at(key).is_number_integer() || value.at(key).get<std::int64_t>() < 0 ||
        value.at(key).get<std::int64_t>() > std::numeric_limits<std::uint32_t>::max()) {
        refuse(source, std::string("its loop_config has no integer '") + key + "' in [0, 4294967295]");
    }
    return static_cast<std::uint32_t>(value.at(key).get<std::int64_t>());
}

} // namespace

LoopAdapterFiles loop_adapter_files(const std::filesystem::path& path) {
    std::error_code error;
    std::filesystem::path weights = path;
    if (std::filesystem::is_directory(path, error)) {
        std::vector<std::filesystem::path> found;
        for (const auto& entry : std::filesystem::directory_iterator(path)) {
            const auto name = entry.path().filename().string();
            if (entry.is_regular_file() && name.rfind("ckpt_", 0) == 0 && entry.path().extension() == ".safetensors") {
                found.push_back(entry.path());
            }
        }
        if (found.size() != 1) {
            refuse(path, "the directory must hold exactly one ckpt_*.safetensors (it holds " +
                             std::to_string(found.size()) + "); name the file instead");
        }
        weights = found.front();
    } else if (!std::filesystem::is_regular_file(path, error)) {
        throw ArtifactError("loop adapter " + path.string() + " does not exist");
    }
    std::filesystem::path config = weights;
    config.replace_extension(".json");
    if (!std::filesystem::is_regular_file(config, error)) {
        refuse(weights.parent_path(), "its configuration " + config.string() + " is missing beside the weights");
    }
    return {weights, config};
}

LoopAdapter read_loop_adapter(const std::filesystem::path& path, const TextConfig& text, std::uint32_t passes,
                              std::uint32_t default_passes, float cd_omega) {
    const auto [weights, config_path] = loop_adapter_files(path);
    LoopAdapter out;
    out.source = weights.parent_path();
    if (text.architecture != Architecture::Qwen3_5 || !text.gdn || !text.attention ||
        !std::holds_alternative<DenseConfig>(text.ffn)) {
        refuse(out.source, "Infernix applies loop adapters to the dense Qwen3.5-family models (the 27B) only");
    }
    Json root;
    {
        std::ifstream in(config_path, std::ios::binary);
        std::stringstream body;
        body << in.rdbuf();
        try {
            root = Json::parse(body.str());
        } catch (const Json::exception& parse) {
            refuse(out.source, config_path.string() + " is not JSON (" + parse.what() + ")");
        }
    }
    if (!root.is_object() || !root.contains("loop_config") || !root.at("loop_config").is_object()) {
        refuse(out.source, config_path.string() + " has no loop_config");
    }
    const Json& c = root.at("loop_config");
    const auto mode = c.value("mode", std::string{});
    if (mode != "gated_workspace") {
        refuse(out.source, "its mode is '" + mode + "'; Infernix implements the gated_workspace loop");
    }
    if (!c.value("per_pass_conditioning", false)) {
        refuse(out.source, "it trains no per-pass conditioning (per_pass_conditioning), which Infernix requires");
    }
    if (c.value("enable_dflash_bridges", false)) {
        refuse(out.source, "it trains DFlash bridges (enable_dflash_bridges), which Infernix does not implement");
    }
    const auto targets = c.value("lora_targets", std::string{});
    if (targets != "routing_and_out") {
        refuse(out.source, "its lora_targets is '" + targets + "'; Infernix implements routing_and_out");
    }
    LoopConfig& loop    = out.config;
    loop.stored_layers  = text.num_hidden_layers;
    loop.core_begin     = member(c, "core_start", out.source);
    loop.core_end       = member(c, "core_end", out.source);
    {
        // The sum is taken wide: a wrapped end would pass for a valid layer.
        const std::uint64_t coda_end = std::uint64_t{loop.core_end} + member(c, "coda_lora_layers", out.source);
        if (coda_end > std::numeric_limits<std::uint32_t>::max()) {
            refuse(out.source, "its core_end and coda_lora_layers lie past 4294967295");
        }
        loop.coda_end = static_cast<std::uint32_t>(coda_end);
    }
    loop.lora_rank      = member(c, "lora_rank", out.source);
    loop.mixer_rank     = member(c, "mixer_rank", out.source);
    loop.entry_rank     = member(c, "entry_rank", out.source);
    loop.max_passes     = member(c, "max_passes", out.source);
    loop.gate_slots     = loop.max_passes - 1;
    loop.trained_passes = root.contains("T_max") ? member(root, "T_max", out.source) : member(c, "num_passes", out.source);
    if (loop.core_begin >= loop.core_end || loop.coda_end > loop.stored_layers) {
        refuse(out.source, "its core [" + std::to_string(loop.core_begin) + ", " + std::to_string(loop.core_end) +
                               ") and coda end " + std::to_string(loop.coda_end) + " lie outside this model's " +
                               std::to_string(loop.stored_layers) + " layers: it was trained for another base model");
    }
    if (member(c, "coda_lora_rank", out.source) != loop.lora_rank) {
        refuse(out.source, "its coda_lora_rank differs from lora_rank");
    }
    if (loop.lora_rank == 0 || loop.lora_rank > static_cast<std::uint32_t>(ops::kLoraMaxRank)) {
        refuse(out.source, "its lora_rank is " + std::to_string(loop.lora_rank));
    }
    for (const auto rank : {loop.mixer_rank, loop.entry_rank}) {
        if (rank == 0 || rank > 128 || rank % 4 != 0) {
            refuse(out.source, "its mixer and entry ranks must be multiples of four up to 128");
        }
    }
    if (loop.max_passes < 2 || loop.trained_passes < 2 || loop.trained_passes > loop.max_passes) {
        refuse(out.source, "its pass counts are inconsistent (T_max " + std::to_string(loop.trained_passes) +
                               ", max_passes " + std::to_string(loop.max_passes) + ")");
    }
    if (!c.contains("lora_alpha") || !c.at("lora_alpha").is_number() || !(c.at("lora_alpha").get<double>() > 0)) {
        refuse(out.source, "its lora_alpha is not a positive number");
    }
    {
        // The quotient is taken in double and rounded once; a scale FP32 cannot hold (infinite, past FLT_MAX, or zero
        // from a positive alpha) is refused, not clipped.
        const double scale = c.at("lora_alpha").get<double>() / static_cast<double>(loop.lora_rank);
        if (!std::isfinite(scale) || scale > static_cast<double>(std::numeric_limits<float>::max()) ||
            static_cast<float>(scale) == 0.0F) {
            refuse(out.source, "its lora_alpha " + c.at("lora_alpha").dump() + " over lora_rank " +
                                   std::to_string(loop.lora_rank) + " gives scale " + std::to_string(scale) +
                                   ", which FP32 cannot hold");
        }
        loop.lora_scale = static_cast<float>(scale);
    }
    loop.passes     = passes != 0 ? passes : kDefaultPasses;
    if (loop.passes > loop.max_passes) {
        refuse(out.source, (passes != 0 ? "--loop-passes " : "the default --loop-passes ") + std::to_string(loop.passes) +
                               " exceeds its max_passes " + std::to_string(loop.max_passes) +
                               (passes != 0 ? std::string() : ": give --loop-passes " + std::to_string(loop.max_passes) +
                                                                  " or less"));
    }
    loop.default_passes = default_passes != 0 ? default_passes : loop.passes;
    if (loop.default_passes > loop.passes) {
        refuse(out.source, "--loop-default-passes " + std::to_string(loop.default_passes) + " exceeds --loop-passes " +
                               std::to_string(loop.passes));
    }
    if (cd_omega != 0.0F && loop.passes < 2) {
        refuse(out.source, "--loop-cd-omega contrasts the last pass with the one before: it needs --loop-passes 2 or more");
    }
    loop.cd_omega = cd_omega;

    out.file = std::make_shared<const artifact::SafetensorsFile>(weights);
    // Every tensor the run reads, with its shape; nothing else may be stored.
    std::map<std::string, std::vector<std::uint64_t>> expected;
    const std::uint64_t h = text.hidden_size, slots = loop.gate_slots, r = loop.lora_rank;
    const std::string e = "workspace_entry.";
    expected[e + "norm_s.weight"] = {h};
    expected[e + "norm_a.weight"] = {h};
    expected[e + "entry_a"]       = {loop.entry_rank, 2 * h};
    expected[e + "entry_b"]       = {h, loop.entry_rank};
    for (const char* gate : {"g_state", "g_mix"}) {
        expected[e + gate + "_base"] = {h};
        expected[e + gate + "_pass"] = {slots, h};
        expected[e + gate + "_rem"]  = {slots, h};
    }
    for (std::uint32_t layer = loop.core_begin; layer < loop.coda_end; ++layer) {
        const bool core    = layer < loop.core_end;
        std::string prefix = core ? core_prefix(loop, layer) : coda_prefix(loop, layer);
        if (core) {
            const std::string m = prefix + "mixer.";
            expected[m + "norm.weight"] = {h};
            expected[m + "mix_a"]       = {loop.mixer_rank, h};
            expected[m + "mix_b"]       = {h, loop.mixer_rank};
            for (const char* base : {"delta_kappa", "gamma"}) { expected[m + base] = {h}; }
            for (const char* table : {"dkappa_pass", "dkappa_rem", "gamma_pass", "gamma_rem"}) {
                expected[m + table] = {slots, h};
            }
            prefix += "layer.";
        }
        for (const LoopModule& module : modules_of(text.layer_types.at(layer))) {
            const auto [inputs, outputs] = widths(text, module.leaf);
            const std::string p          = prefix + module.leaf + ".";
            expected[p + "lora_a"] = {r, inputs};
            expected[p + "lora_b"] = {outputs, r};
            if (core) {
                expected[p + "pass_delta"] = {slots, r};
                expected[p + "rem_delta"]  = {slots, r};
            }
        }
    }
    for (const auto& [name, shape] : expected) {
        const auto found = out.file->tensors().find(name);
        if (found == out.file->tensors().end()) {
            refuse(out.source, "it has no tensor '" + name + "': it was trained for another base model or is not a "
                               "Looped Qwen adapter");
        }
        if (found->second.shape != shape) {
            refuse(out.source, "its tensor '" + name + "' has another shape than this model needs: it was trained "
                               "for another base model");
        }
        if (found->second.dtype != "F32" && found->second.dtype != "BF16" && found->second.dtype != "F16") {
            refuse(out.source, "its tensor '" + name + "' is " + found->second.dtype);
        }
    }
    for (const auto& [name, tensor] : out.file->tensors()) {
        if (!expected.contains(name)) { refuse(out.source, "its tensor '" + name + "' has no place in the loop"); }
    }
    return out;
}

void apply_loop(TextConfig& text, const LoopAdapter& adapter) {
    LoopConfig loop = adapter.config;
    loop.visits.clear();
    if (loop.looping()) {
        for (std::uint32_t layer = 0; layer < loop.stored_layers; ++layer) {
            if (layer == loop.core_end) {
                for (std::uint32_t pass = 1; pass < loop.passes; ++pass) {
                    for (std::uint32_t core = loop.core_begin; core < loop.core_end; ++core) {
                        loop.visits.push_back({core, pass});
                    }
                }
            }
            loop.visits.push_back({layer, 0});
        }
        if (loop.core_end == loop.stored_layers) {
            for (std::uint32_t pass = 1; pass < loop.passes; ++pass) {
                for (std::uint32_t core = loop.core_begin; core < loop.core_end; ++core) {
                    loop.visits.push_back({core, pass});
                }
            }
        }
        const std::vector<MixerKind> stored = text.layer_types;
        text.num_hidden_layers              = static_cast<std::uint32_t>(loop.visits.size());
        text.full_attention_layers = text.linear_attention_layers = 0;
        text.layer_types.clear();
        text.compact_layer_indices.clear();
        for (const LoopVisit& visit : loop.visits) {
            const MixerKind kind = stored.at(visit.layer);
            text.layer_types.push_back(kind);
            text.compact_layer_indices.push_back(kind == MixerKind::FullAttention ? text.full_attention_layers++
                                                                                  : text.linear_attention_layers++);
        }
    }
    text.loop = std::move(loop);
}

namespace {

// A binding over `layers` binding layers with the adapter's factors and no modules yet.
LoraBinding loop_binding(const LoopAdapter& adapter, const LoopConfig& loop, std::size_t layers) {
    LoraBinding binding;
    binding.file        = adapter.file;
    binding.source      = adapter.source;
    // The factors' stored type for describe(): read_loop_adapter takes F32, BF16 and F16 tensor by tensor.
    for (const auto& [name, tensor] : adapter.file->tensors()) {
        if (binding.dtype.empty()) {
            binding.dtype = tensor.dtype;
        } else if (binding.dtype != tensor.dtype) {
            binding.dtype = "mixed";
            break;
        }
    }
    binding.base_model  = "Qwen/Qwen3.8-27B";
    binding.padded_rank = (loop.lora_rank + 15U) / 16U * 16U;
    binding.layers.resize(layers);
    return binding;
}

// Each core module's pass and remaining-pass gate tables, read once per binding.
using GateTables = std::map<std::string, std::pair<std::vector<float>, std::vector<float>>>;

// Binds stored layer `layer`'s updates at pass `pass` of a `depth`-pass run as binding layer `index`: a core layer's
// with that pass's gates folded into B, a coda layer's ungated.
void bind_visit(LoraBinding& binding, std::size_t index, const LoopAdapter& adapter, const TextConfig& text,
                MixerKind kind, std::uint32_t layer, std::uint32_t pass, std::uint32_t depth, GateTables& gates) {
    const LoopConfig& loop   = *text.loop;
    const bool core          = layer >= loop.core_begin && layer < loop.core_end;
    const std::string prefix = core ? core_prefix(loop, layer) + "layer." : coda_prefix(loop, layer);
    for (const LoopModule& module : modules_of(kind)) {
        const std::string p          = prefix + module.leaf + ".";
        const auto [inputs, outputs] = widths(text, module.leaf);
        artifact::PeftLoraModule m;
        m.module   = p + "pass" + std::to_string(pass) + "of" + std::to_string(depth);
        m.a_tensor = p + "lora_a";
        m.b_tensor = p + "lora_b";
        m.rank     = loop.lora_rank;
        m.in       = inputs;
        m.out      = outputs;
        m.alpha    = loop.lora_scale * static_cast<float>(loop.lora_rank);
        m.scale    = loop.lora_scale;
        std::vector<float> rank_scale;
        if (core) {
            auto [it, fresh] = gates.try_emplace(p);
            if (fresh) { it->second = {adapter.read(p + "pass_delta"), adapter.read(p + "rem_delta")}; }
            const auto& [pass_table, remaining_table] = it->second;
            const std::size_t ps = loop.pass_slot(pass), rs = loop.remaining_slot(pass, depth);
            rank_scale.resize(loop.lora_rank);
            for (std::uint32_t j = 0; j < loop.lora_rank; ++j) {
                rank_scale[j] = 1.0F + pass_table[ps * loop.lora_rank + j] + remaining_table[rs * loop.lora_rank + j];
            }
        }
        binding.layers[index].*module.slot = binding.modules.size();
        binding.modules.push_back(std::move(m));
        binding.b_rank_scales.push_back(std::move(rank_scale));
    }
}

} // namespace

LoraBinding bind_loop_lora(const LoopAdapter& adapter, const TextConfig& text) {
    const LoopConfig& loop = *text.loop;
    LoraBinding binding    = loop_binding(adapter, loop, text.num_hidden_layers);
    if (!loop.looping()) { return binding; }
    GateTables gates;
    for (std::size_t v = 0; v < loop.visits.size(); ++v) {
        const LoopVisit& visit = loop.visits[v];
        const bool core        = visit.layer >= loop.core_begin && visit.layer < loop.core_end;
        const bool coda        = visit.layer >= loop.core_end && visit.layer < loop.coda_end;
        if (!(core && visit.pass >= 1) && !coda) { continue; }
        bind_visit(binding, v, adapter, text, text.layer_types.at(v), visit.layer, visit.pass, loop.passes, gates);
    }
    return binding;
}

LoraBinding bind_loop_depth_lora(const LoopAdapter& adapter, const TextConfig& text) {
    const LoopConfig& loop                  = *text.loop;
    const std::vector<LoopVariant> variants = loop.variants();
    LoraBinding binding                     = loop_binding(adapter, loop, variants.size());
    GateTables gates;
    for (std::size_t i = 0; i < variants.size(); ++i) {
        const LoopVariant& variant = variants[i];
        if (variant.pass == 0) { continue; } // depth 1's coda: the stored layer without updates
        const MixerKind kind = text.layer_types.at(loop.visit_at(variant.layer, variant.pass));
        bind_visit(binding, i, adapter, text, kind, variant.layer, variant.pass, variant.depth, gates);
    }
    return binding;
}

std::string LoopAdapter::describe() const {
    char line[256];
    std::snprintf(line, sizeof(line),
                  "%u passes over layers %u-%u (trained up to %u), LoRA rank %u on the core and layers %u-%u, "
                  "mixer rank %u, entry rank %u",
                  config.passes, config.core_begin, config.core_end - 1, config.trained_passes, config.lora_rank,
                  config.core_end, config.coda_end - 1, config.mixer_rank, config.entry_rank);
    std::string out = line;
    if (config.default_passes != config.passes) {
        std::snprintf(line, sizeof(line), ", %u by default", config.default_passes);
        out += line;
    }
    if (config.cd_omega != 0.0F) {
        std::snprintf(line, sizeof(line), ", LoopCD-Hidden omega %g on thinking requests", config.cd_omega);
        out += line;
    }
    return out;
}

} // namespace infernix::models::qwen3_5
