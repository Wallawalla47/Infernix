#include "models/qwen4/loop.h"

#include "artifact/schema.h"
#include "models/qwen3_5/load/loop.h" // loop_adapter_files

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <limits>
#include <map>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string_view>
#include <utility>

namespace infernix::models::qwen4 {
namespace {

using artifact::ArtifactError;
using artifact::Json;

[[noreturn]] void refuse(const std::filesystem::path& source, const std::string& what) {
    throw ArtifactError("loop adapter " + source.string() + " is refused: " + what);
}

std::uint32_t member(const Json& value, const char* key, const std::filesystem::path& source) {
    if (!value.contains(key) || !value.at(key).is_number_integer() || value.at(key).get<std::int64_t>() < 0 ||
        value.at(key).get<std::int64_t>() > std::numeric_limits<std::uint32_t>::max()) {
        refuse(source, std::string("its loop_config has no integer '") + key + "' in [0, 4294967295]");
    }
    return static_cast<std::uint32_t>(value.at(key).get<std::int64_t>());
}

std::uint64_t elements(const std::vector<std::uint64_t>& shape) {
    std::uint64_t n = 1;
    for (const std::uint64_t d : shape) { n *= d; }
    return n;
}

bool ends_with(const std::string& name, const std::string& suffix) {
    return name.size() >= suffix.size() && name.compare(name.size() - suffix.size(), suffix.size(), suffix) == 0;
}

bool starts_with(const std::string& name, const std::string& prefix) { return name.rfind(prefix, 0) == 0; }

// The stored layer a low-rank update tensor belongs to, or -1 for a name of no update.
std::int64_t update_layer(const std::string& name, const LoopConfig& loop) {
    if (!(ends_with(name, ".lora_a") || ends_with(name, ".lora_b") || ends_with(name, ".pass_delta") ||
          ends_with(name, ".rem_delta"))) {
        return -1;
    }
    const auto number = [&](std::size_t from) -> std::int64_t {
        const std::size_t end = name.find('.', from);
        if (end == std::string::npos || end == from) { return -1; }
        try {
            return std::stoll(name.substr(from, end - from));
        } catch (const std::exception&) {
            return -1;
        }
    };
    if (loop.version1) { return starts_with(name, "layers.") ? number(7) : -1; }
    if (starts_with(name, "core_steps.") && name.find(".layer.") != std::string::npos) {
        const std::int64_t i = number(11);
        return i < 0 ? -1 : loop.core_begin + i;
    }
    if (starts_with(name, "coda.")) {
        const std::int64_t j = number(5);
        return j < 0 ? -1 : loop.core_end + j;
    }
    return -1;
}

// The reference's module name of each site (LoopSite order).
constexpr std::array<const char*, kLoopSites> kSiteModules = {
    "linear_attn.in_proj_qkv", "linear_attn.in_proj_z", "linear_attn.in_proj_a", "linear_attn.in_proj_b",
    "linear_attn.out_proj",    "self_attn.q_proj",      "self_attn.k_proj",      "self_attn.v_proj",
    "self_attn.o_proj",        "mlp.gate",              "mlp.shared_expert.gate_proj", "mlp.shared_expert.up_proj",
    "mlp.shared_expert.down_proj"};

// An update tensor's module (its name without the layer prefix, the leaf and version 1's router `.lora_proj`) and
// leaf (lora_a, lora_b, pass_delta, rem_delta).
std::pair<std::string, std::string> update_module(const std::string& name) {
    const std::size_t dot = name.rfind('.');
    std::string leaf      = name.substr(dot + 1);
    std::string stem      = name.substr(0, dot);
    for (const char* prefix : {"layers.", "coda."}) {
        if (starts_with(stem, prefix)) {
            const std::size_t end = stem.find('.', std::string_view(prefix).size());
            stem                  = stem.substr(end + 1);
            break;
        }
    }
    if (starts_with(stem, "core_steps.")) { stem = stem.substr(stem.find(".layer.") + 7); }
    if (ends_with(stem, ".lora_proj")) { stem.resize(stem.size() - 10); }
    return {stem, leaf};
}

} // namespace

const LoopUpdateTensors* LoopAdapter::update(std::uint32_t layer, LoopSite site) const {
    if (layer < config.core_begin || layer >= config.core_begin + updates.size()) { return nullptr; }
    const auto& found = updates[layer - config.core_begin][static_cast<std::size_t>(site)];
    return found ? &*found : nullptr;
}

std::vector<float> LoopAdapter::operand(const std::string& name) const {
    if (is_gain(name)) { return gain(name); }
    std::vector<float> values = read(name);
    if (!ends_with(name, "self_attn.q_proj.lora_b")) { return values; }
    // [N, R] rows n = head * 2d + j (query row j of the head) and head * 2d + d + j (its gate row j) into the query
    // parent's rows head * d + j, then the gate parent's.
    const std::size_t d = head_dim, heads = query_heads, rank = values.size() / (2 * heads * d);
    std::vector<float> out(values.size());
    for (std::size_t head = 0; head < heads; ++head) {
        for (std::size_t part = 0; part < 2; ++part) {
            for (std::size_t j = 0; j < d; ++j) {
                const std::size_t from = (head * 2 * d + part * d + j) * rank;
                const std::size_t to   = (part * heads * d + head * d + j) * rank;
                std::copy_n(values.begin() + static_cast<std::ptrdiff_t>(from), rank,
                            out.begin() + static_cast<std::ptrdiff_t>(to));
            }
        }
    }
    return out;
}

std::string LoopAdapter::mixer_name(std::uint32_t layer, const char* leaf) const {
    return config.version1 ? "cross_pass_mixers." + std::to_string(layer) + "." + leaf
                           : "core_steps." + std::to_string(layer - config.core_begin) + ".mixer." + leaf;
}

std::vector<float> LoopAdapter::gain(const std::string& name) const {
    std::vector<float> values = read(name);
    if (config.version1) {
        for (float& v : values) { v += 1.0F; }
    }
    return values;
}

LoopAdapter read_loop_adapter(const std::filesystem::path& path, const TextConfig& text, std::uint32_t passes,
                              std::uint32_t default_passes, float cd_omega) {
    const auto [weights, config_path] = qwen3_5::loop_adapter_files(path);
    LoopAdapter out;
    out.source = weights.parent_path();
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
    out.file      = std::make_shared<const artifact::SafetensorsFile>(weights);
    const auto& tensors = out.file->tensors();
    LoopConfig& loop    = out.config;
    loop.version1 = std::any_of(tensors.begin(), tensors.end(),
                                [](const auto& entry) { return starts_with(entry.first, "cross_pass_mixers."); });
    if (!loop.version1 && c.contains("mode") && c.at("mode") != "gated_workspace") {
        refuse(out.source, "its mode is not gated_workspace, the loop Infernix implements");
    }
    if (c.contains("mixer_source") && c.at("mixer_source") != "core_exit") {
        refuse(out.source, "its mixers read their layer's previous-pass input (mixer_source layer_tap); Infernix "
                           "implements the core exit (core_exit)");
    }
    const std::uint32_t S = text.hc.streams, H = text.hidden_size, W = S * H;
    if (c.contains("hc_count") && member(c, "hc_count", out.source) != S) {
        refuse(out.source, "its hc_count differs from this model's: it was trained for another base model");
    }
    if (c.contains("hidden_size") && member(c, "hidden_size", out.source) != H) {
        refuse(out.source, "its hidden_size differs from this model's: it was trained for another base model");
    }
    loop.stored_layers   = text.num_hidden_layers;
    loop.core_begin      = member(c, "core_start", out.source);
    loop.core_end        = member(c, "core_end", out.source);
    {
        // The sum is taken wide: a wrapped end would pass for a valid layer.
        const std::uint64_t coda_end =
            std::uint64_t{loop.core_end} + (c.contains("coda_lora_layers") ? member(c, "coda_lora_layers", out.source) : 0);
        if (coda_end > std::numeric_limits<std::uint32_t>::max()) {
            refuse(out.source, "its core_end and coda_lora_layers lie past 4294967295");
        }
        loop.coda_end = static_cast<std::uint32_t>(coda_end);
    }
    loop.entry_rank      = member(c, "entry_rank", out.source);
    loop.mixer_rank      = member(c, "mixer_rank", out.source);
    loop.max_passes      = c.contains("max_passes") ? member(c, "max_passes", out.source) : 8;
    loop.gate_slots      = loop.max_passes - 1;
    {
        // An unknown spelling would silently select the other form of the entry arithmetic (DR-810).
        std::string s_hat = loop.version1 ? "rms_match" : "mul_ref_rms";
        if (c.contains("s_hat_mode")) {
            if (!c.at("s_hat_mode").is_string()) { refuse(out.source, "its s_hat_mode is not a string"); }
            s_hat = c.at("s_hat_mode").get<std::string>();
        }
        if (s_hat != "rms_match" && s_hat != "mul_ref_rms") {
            refuse(out.source, "its s_hat_mode is '" + s_hat + "'; Infernix implements rms_match and mul_ref_rms");
        }
        loop.entry_rms_match = s_hat == "rms_match";
    }
    loop.delta_rms_match = c.value("delta_rms_match", false);
    // The trained depth as the reference reads it: max_trained_passes, else T_max, else max_passes + 1 (version 3).
    if (c.contains("max_trained_passes") && c.at("max_trained_passes").is_number_integer()) {
        loop.trained_passes = member(c, "max_trained_passes", out.source);
    } else if (root.contains("T_max") && root.at("T_max").is_number_integer()) {
        loop.trained_passes = member(root, "T_max", out.source);
    } else if (c.contains("T_max") && c.at("T_max").is_number_integer()) {
        loop.trained_passes = member(c, "T_max", out.source);
    } else {
        loop.trained_passes = loop.version1 ? 4 : loop.max_passes + 1;
    }
    if (loop.core_begin >= loop.core_end || loop.coda_end > loop.stored_layers) {
        refuse(out.source, "its core [" + std::to_string(loop.core_begin) + ", " + std::to_string(loop.core_end) +
                               ") and coda end " + std::to_string(loop.coda_end) + " lie outside this model's " +
                               std::to_string(loop.stored_layers) + " layers: it was trained for another base model");
    }
    if (text.ple.layer >= loop.core_begin) {
        refuse(out.source, "this model's PLE injection (layer " + std::to_string(text.ple.layer) +
                               ") lies inside or after its core, which the looped forward does not define");
    }
    for (const auto rank : {loop.mixer_rank, loop.entry_rank}) {
        if (rank == 0 || rank > 128 || rank % 4 != 0) {
            refuse(out.source, "its mixer and entry ranks must be multiples of four up to 128");
        }
    }
    if (loop.max_passes < 2 || loop.trained_passes < 2) {
        refuse(out.source, "its pass counts are inconsistent (max_passes " + std::to_string(loop.max_passes) +
                               ", trained " + std::to_string(loop.trained_passes) + ")");
    }
    const std::uint32_t own_passes = c.contains("num_passes") ? member(c, "num_passes", out.source) : 2;
    loop.passes                    = passes != 0 ? passes : own_passes;
    if (loop.passes == 0 || loop.passes > loop.max_passes) {
        refuse(out.source, "--loop-passes " + std::to_string(loop.passes) + " lies outside 1 .. its max_passes " +
                               std::to_string(loop.max_passes));
    }
    if (default_passes != 0 && default_passes != loop.passes) {
        refuse(out.source, "--loop-default-passes (a per-request depth) is not implemented for this model yet; every "
                           "request runs --loop-passes");
    }
    if (cd_omega != 0.0F) {
        refuse(out.source, "--loop-cd-omega (LoopCD-Hidden) is not implemented for this model yet");
    }

    // The core layers with a cross-pass mixer.
    loop.mixers.assign(loop.core_layers(), false);
    for (std::uint32_t layer = loop.core_begin; layer < loop.core_end; ++layer) {
        loop.mixers[layer - loop.core_begin] = tensors.contains(out.mixer_name(layer, "mix_a"));
    }
    if (std::none_of(loop.mixers.begin(), loop.mixers.end(), [](bool m) { return m; })) {
        refuse(out.source, "it has no cross-pass mixer in its core");
    }
    if (c.contains("mixer_layers")) {
        if (!c.at("mixer_layers").is_array()) { refuse(out.source, "its mixer_layers are not a list of layer numbers"); }
        std::set<std::uint32_t> listed;
        for (const auto& value : c.at("mixer_layers")) {
            // Each a distinct layer of the core: a duplicate or a layer outside it is a declaration the stored
            // mixers cannot match (DR-813).
            if (!value.is_number_integer() || value.get<std::int64_t>() < loop.core_begin ||
                value.get<std::int64_t>() >= loop.core_end ||
                !listed.insert(static_cast<std::uint32_t>(value.get<std::int64_t>())).second) {
                refuse(out.source, "its mixer_layers must list distinct layers of its core");
            }
        }
        for (std::uint32_t layer = loop.core_begin; layer < loop.core_end; ++layer) {
            if (listed.contains(layer) != loop.has_mixer(layer)) {
                refuse(out.source, "its mixer_layers differ from the mixers it stores");
            }
        }
    }

    // Every entry and mixer tensor with its shape (a vector [S, H] or [W], a gate table [slots, S, H] or [slots, W]).
    enum class Kind { Vector, Table, Matrix };
    struct Expected {
        Kind kind;
        std::vector<std::uint64_t> shape; // Matrix only
    };
    std::map<std::string, Expected> expected;
    const std::uint64_t slots = loop.gate_slots;
    expected[LoopAdapter::entry_name("norm_s.weight")] = {Kind::Vector, {}};
    expected[LoopAdapter::entry_name("norm_a.weight")] = {Kind::Vector, {}};
    expected[LoopAdapter::entry_name("entry_a")]       = {Kind::Matrix, {loop.entry_rank, 2ULL * W}};
    expected[LoopAdapter::entry_name("entry_b")]       = {Kind::Matrix, {W, loop.entry_rank}};
    for (const char* gate : {"g_state", "g_mix"}) {
        expected[LoopAdapter::entry_name((std::string(gate) + "_base").c_str())] = {Kind::Vector, {}};
        expected[LoopAdapter::entry_name((std::string(gate) + "_pass").c_str())] = {Kind::Table, {}};
        expected[LoopAdapter::entry_name((std::string(gate) + "_rem").c_str())]  = {Kind::Table, {}};
    }
    for (std::uint32_t layer = loop.core_begin; layer < loop.core_end; ++layer) {
        if (!loop.has_mixer(layer)) { continue; }
        expected[out.mixer_name(layer, "norm.weight")] = {Kind::Vector, {}};
        expected[out.mixer_name(layer, "mix_a")]       = {Kind::Matrix, {loop.mixer_rank, W}};
        expected[out.mixer_name(layer, "mix_b")]       = {Kind::Matrix, {W, loop.mixer_rank}};
        for (const char* base : {"delta_kappa", "gamma"}) { expected[out.mixer_name(layer, base)] = {Kind::Vector, {}}; }
        for (const char* table : {"dkappa_pass", "dkappa_rem", "gamma_pass", "gamma_rem"}) {
            expected[out.mixer_name(layer, table)] = {Kind::Table, {}};
        }
    }
    for (const auto& [name, want] : expected) {
        const auto found = tensors.find(name);
        if (found == tensors.end()) {
            refuse(out.source, "it has no tensor '" + name + "': it was trained for another base model or is not a "
                               "Looped Qwen adapter");
        }
        const auto& shape = found->second.shape;
        bool fits         = false;
        switch (want.kind) {
        case Kind::Vector: fits = (shape.size() == 1 || shape.size() == 2) && elements(shape) == W; break;
        case Kind::Table: fits = !shape.empty() && shape[0] == slots && elements(shape) == slots * W; break;
        case Kind::Matrix: fits = shape == want.shape; break;
        }
        if (!fits) {
            refuse(out.source, "its tensor '" + name + "' has another shape than this model needs: it was trained "
                               "for another base model");
        }
        if (found->second.dtype != "F32" && found->second.dtype != "BF16" && found->second.dtype != "F16") {
            refuse(out.source, "its tensor '" + name + "' is " + found->second.dtype);
        }
    }
    // The low-rank updates of the core's and the coda's projections. An update stored all zero (Looped Qwen4-35B-A3B
    // trained without them) is left out. Anything else stored is refused.
    out.updates.resize(loop.coda_end - loop.core_begin);
    out.query_heads = text.attention.heads;
    out.head_dim    = text.attention.head_dim;
    const std::uint32_t C = text.gdn.conv_channels(), VW = text.gdn.value_width(), NV = text.gdn.value_heads;
    const std::uint32_t QW = text.attention.query_width(), KW = text.attention.key_width();
    const std::uint32_t E = text.moe.experts, I = text.moe.shared_intermediate;
    // Each site's input and output widths, and the mixer kind it belongs to (Router and the shared expert: either).
    struct SiteShape {
        std::uint32_t inputs, outputs;
        int kind; // 0 GDN, 1 attention, 2 either
    };
    const std::array<SiteShape, kLoopSites> shapes = {
        SiteShape{H, C, 0},  SiteShape{H, VW, 0}, SiteShape{H, NV, 0},     SiteShape{H, NV, 0}, SiteShape{VW, H, 0},
        SiteShape{H, 2 * QW, 1}, SiteShape{H, KW, 1}, SiteShape{H, KW, 1}, SiteShape{QW, H, 1}, SiteShape{H, E, 2},
        SiteShape{H, I, 2},  SiteShape{H, I, 2},  SiteShape{I, H, 2}};
    std::set<std::string> zero; // update modules (layer prefix included) stored all zero
    for (const auto& [name, tensor] : tensors) {
        if (expected.contains(name)) { continue; }
        if (!loop.version1 && starts_with(name, "dflash_bridges.")) { continue; } // training only
        const std::int64_t layer = update_layer(name, loop);
        if (layer < static_cast<std::int64_t>(loop.core_begin) || layer >= static_cast<std::int64_t>(loop.coda_end)) {
            refuse(out.source, "its tensor '" + name + "' has no place in the loop");
        }
        const auto [module, leaf] = update_module(name);
        const auto site_at        = std::find(kSiteModules.begin(), kSiteModules.end(), module);
        if (site_at == kSiteModules.end()) {
            refuse(out.source, "its low-rank update '" + name + "' adds to a projection this model does not have");
        }
        const auto site       = static_cast<std::size_t>(site_at - kSiteModules.begin());
        const auto u          = static_cast<std::uint32_t>(layer);
        const bool core       = u < loop.core_end;
        const SiteShape shape = shapes[site];
        const bool gdn        = text.layer_types.at(u) == MixerKind::Gdn;
        if ((shape.kind == 0 && !gdn) || (shape.kind == 1 && gdn)) {
            refuse(out.source, "its low-rank update '" + name + "' adds to a mixer layer " + std::to_string(u) +
                                   " does not have: it was trained for another base model");
        }
        if (tensor.dtype != "F32" && tensor.dtype != "BF16" && tensor.dtype != "F16") {
            refuse(out.source, "its tensor '" + name + "' is " + tensor.dtype);
        }
        auto& slot = out.updates[u - loop.core_begin][site];
        if (!slot) { slot = LoopUpdateTensors{.inputs = shape.inputs, .outputs = shape.outputs}; }
        const std::string stem = name.substr(0, name.rfind('.') + 1);
        if (leaf == "lora_a") {
            slot->down = name;
        } else if (leaf == "lora_b") {
            slot->up               = name;
            const std::vector<float> b = out.read(name);
            if (std::all_of(b.begin(), b.end(), [](float v) { return v == 0.0F; })) { zero.insert(stem); }
        } else if (leaf == "pass_delta" && core) {
            slot->pass = name;
        } else if (leaf == "rem_delta" && core) {
            slot->remaining = name;
        } else {
            refuse(out.source, "its tensor '" + name + "' has no place in the loop");
        }
    }
    std::uint32_t rank = 0;
    for (std::uint32_t layer = loop.core_begin; layer < loop.coda_end; ++layer) {
        for (std::size_t site = 0; site < kLoopSites; ++site) {
            auto& slot = out.updates[layer - loop.core_begin][site];
            if (!slot) { continue; }
            const std::string where = "the low-rank update of layer " + std::to_string(layer) + "'s " + kSiteModules[site];
            if (slot->down.empty() || slot->up.empty() || slot->pass.empty() != slot->remaining.empty()) {
                refuse(out.source, where + " lacks its lora_a, lora_b or one of its gate tables");
            }
            if (zero.contains(slot->up.substr(0, slot->up.rfind('.') + 1))) {
                slot.reset();
                continue;
            }
            const auto& a = tensors.at(slot->down).shape;
            const auto& b = tensors.at(slot->up).shape;
            const std::uint64_t r = a.empty() ? 0 : a[0];
            if (a.size() != 2 || b.size() != 2 || a[1] != slot->inputs || b[0] != slot->outputs || b[1] != r) {
                refuse(out.source, where + " has another shape than this model needs: it was trained for another base "
                                   "model");
            }
            for (const std::string* table : {&slot->pass, &slot->remaining}) {
                if (!table->empty() && tensors.at(*table).shape != std::vector<std::uint64_t>{slots, r}) {
                    refuse(out.source, where + "'s gate table " + *table + " is not [" + std::to_string(slots) + ", " +
                                           std::to_string(r) + "]");
                }
            }
            if (rank != 0 && r != rank) { refuse(out.source, "its low-rank updates have more than one rank"); }
            rank = static_cast<std::uint32_t>(r);
        }
    }
    if (rank != 0) {
        // lowrank_project reads up to four downs a launch (a GDN layer's q/k/v, z, a and b) of 128 rank rows in all.
        if (rank % 4 != 0 || rank > 32) {
            refuse(out.source, "its low-rank updates' rank " + std::to_string(rank) + " is not a multiple of four up "
                               "to 32");
        }
        // The default is for an absent field only; another type is refused. The quotient is taken in double and
        // rounded once: a scale FP32 cannot hold (past FLT_MAX, or zero from a nonzero alpha) is refused, not clipped.
        if (c.contains("lora_alpha") && !c.at("lora_alpha").is_number()) {
            refuse(out.source, "its lora_alpha is " + c.at("lora_alpha").dump() + ", not a number");
        }
        const double alpha = c.contains("lora_alpha") ? c.at("lora_alpha").get<double>() : 32.0;
        const double scale = alpha / static_cast<double>(rank);
        if (!std::isfinite(scale) || std::fabs(scale) > static_cast<double>(std::numeric_limits<float>::max()) ||
            (alpha != 0.0 && static_cast<float>(scale) == 0.0F)) {
            refuse(out.source, "its lora_alpha " + c.at("lora_alpha").dump() + " over rank " + std::to_string(rank) +
                                   " gives scale " + std::to_string(scale) + ", which FP32 cannot hold");
        }
        out.lowrank_scale = static_cast<float>(scale);
        loop.lowrank_rank = rank;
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
        text.attention_layers = text.gdn_layers = 0;
        text.layer_types.clear();
        text.compact_layer_indices.clear();
        for (const LoopVisit& visit : loop.visits) {
            const MixerKind kind = stored.at(visit.layer);
            text.layer_types.push_back(kind);
            text.compact_layer_indices.push_back(kind == MixerKind::Attention ? text.attention_layers++
                                                                              : text.gdn_layers++);
        }
    }
    text.loop = std::move(loop);
}

std::vector<std::string> LoopAdapter::tensor_names() const {
    std::vector<std::string> out;
    for (const char* leaf : {"norm_s.weight", "norm_a.weight", "entry_a", "entry_b", "g_state_base", "g_state_pass",
                             "g_state_rem", "g_mix_base", "g_mix_pass", "g_mix_rem"}) {
        out.push_back(entry_name(leaf));
    }
    for (std::uint32_t layer = config.core_begin; layer < config.core_end; ++layer) {
        if (!config.has_mixer(layer)) { continue; }
        for (const char* leaf : {"norm.weight", "mix_a", "mix_b", "delta_kappa", "dkappa_pass", "dkappa_rem", "gamma",
                                 "gamma_pass", "gamma_rem"}) {
            out.push_back(mixer_name(layer, leaf));
        }
    }
    for (const auto& layer : updates) {
        for (const auto& update : layer) {
            if (!update) { continue; }
            for (const std::string* name : {&update->down, &update->up, &update->pass, &update->remaining}) {
                if (!name->empty()) { out.push_back(*name); }
            }
        }
    }
    return out;
}

bool LoopAdapter::is_gain(const std::string& name) {
    const auto ends = [&](std::string_view suffix) {
        return name.size() >= suffix.size() && name.compare(name.size() - suffix.size(), suffix.size(), suffix) == 0;
    };
    return ends(".norm_s.weight") || ends(".norm_a.weight") || ends(".norm.weight");
}

std::uint64_t LoopAdapter::device_bytes() const {
    std::uint64_t bytes = 0;
    for (const std::string& name : tensor_names()) { bytes += (file->tensors().at(name).elements() * 4 + 255) / 256 * 256; }
    return bytes + shared_split_bytes;
}

void LoopAdapter::mark_shared_split(std::uint32_t intermediate, std::uint32_t hidden) {
    shared_split_layers.clear();
    for (std::uint32_t layer = config.core_begin; layer < config.coda_end; ++layer) {
        if (update(layer, LoopSite::SharedGate) != nullptr || update(layer, LoopSite::SharedUp) != nullptr ||
            update(layer, LoopSite::SharedDown) != nullptr) {
            shared_split_layers.push_back(layer);
        }
    }
    shared_split_bytes = shared_split_layers.size() * 2 * ((rg16_matrix_bytes(intermediate, hidden) + 255) / 256 * 256);
}

std::string LoopAdapter::describe() const {
    std::uint32_t mixers = 0, sites = 0;
    for (const bool m : config.mixers) { mixers += m ? 1U : 0U; }
    for (const auto& layer : updates) {
        for (const auto& update : layer) { sites += update ? 1U : 0U; }
    }
    char updates_text[96] = "";
    if (sites != 0) {
        std::snprintf(updates_text, sizeof(updates_text), ", %u low-rank updates of rank %u (layers %u-%u)", sites,
                      config.lowrank_rank, config.core_begin, config.coda_end - 1);
    }
    char line[384];
    std::snprintf(line, sizeof(line),
                  "%u passes over layers %u-%u (trained up to %u), workspace entry rank %u, %u cross-pass mixers of "
                  "rank %u%s (%s layout)%s",
                  config.passes, config.core_begin, config.core_end - 1, config.trained_passes, config.entry_rank,
                  mixers, config.mixer_rank, updates_text, config.version1 ? "version 1" : "version 3",
                  config.prompt_split ? ", prompt split (prompts run one pass)" : "");
    return line;
}

void split_rg16_gate_up(std::span<const std::uint8_t> gate_up, std::uint32_t intermediate, std::uint32_t hidden,
                        std::span<std::uint8_t> gate, std::span<std::uint8_t> up) {
    constexpr std::size_t kUnit = 144;
    if (intermediate % 16 != 0 || hidden % 16 != 0) {
        throw std::invalid_argument("split_rg16_gate_up: the matrices must hold whole row groups and blocks");
    }
    const std::size_t blocks = hidden / 16, groups = intermediate / 16, plane = groups * blocks * kUnit;
    if (gate_up.size() < 2 * plane || gate.size() < plane || up.size() < plane) {
        throw std::invalid_argument("split_rg16_gate_up: a buffer is smaller than its matrix");
    }
    // Unit byte 32 q + 4 j + t holds row j's code (low nibble) and row 8 + j's (high nibble) at k = 4 q + t; bytes
    // 128 + r hold row r's E4M3 scale.
    const auto code = [](const std::uint8_t* unit, std::uint32_t r, std::uint32_t k) -> std::uint8_t {
        const std::uint8_t byte = unit[32 * (k / 4) + 4 * (r % 8) + k % 4];
        return r < 8 ? byte & 0x0F : byte >> 4;
    };
    std::fill(gate.begin(), gate.begin() + static_cast<std::ptrdiff_t>(plane), std::uint8_t{0});
    std::fill(up.begin(), up.begin() + static_cast<std::ptrdiff_t>(plane), std::uint8_t{0});
    for (std::size_t g = 0; g < groups; ++g) {
        for (std::size_t b = 0; b < blocks; ++b) {
            for (std::uint32_t r = 0; r < 16; ++r) {
                // Row 16 g + r of gate (up) is interleaved row 2 (16 g + r) (+ 1): group 2 g + r / 8, row 2 (r % 8) (+ 1).
                const std::uint8_t* source = gate_up.data() + ((2 * g + r / 8) * blocks + b) * kUnit;
                const std::uint32_t row    = 2 * (r % 8);
                std::uint8_t* targets[]    = {gate.data() + (g * blocks + b) * kUnit, up.data() + (g * blocks + b) * kUnit};
                for (std::uint32_t part = 0; part < 2; ++part) {
                    std::uint8_t* target = targets[part];
                    for (std::uint32_t k = 0; k < 16; ++k) {
                        const std::uint8_t c = code(source, row + part, k);
                        target[32 * (k / 4) + 4 * (r % 8) + k % 4] |= static_cast<std::uint8_t>(r < 8 ? c : c << 4);
                    }
                    target[128 + r] = source[128 + row + part];
                }
            }
        }
    }
}

} // namespace infernix::models::qwen4
