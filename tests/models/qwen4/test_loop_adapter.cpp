// --loop-adapter on Qwen4 (docs/looped-qwen.md): a Looped Qwen adapter read against a text configuration, in both
// layouts (version 1, Looped Qwen4-35B-A3B's; version 3, alesha-pro's), the gate-slot rule the reference's
// clamp_pass_slot defines, the visit expansion, the device bytes a plan counts, the low-rank updates' sites and q_proj's
// row order, the QAD shared expert's gate/up split, and every refusal. Host only, on synthetic adapters (2 streams of 8, 8 layers, core [2, 6), mixers before
// layers 3 and 5).

#include "artifact/safetensors_writer.h"
#include "artifact/schema.h"
#include "models/qwen4/loop.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <exception>
#include <functional>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

using namespace infernix;
using namespace infernix::models::qwen4;
using infernix::test::safetensors_writer::pattern;
using infernix::test::safetensors_writer::TensorSpec;
using Dir  = infernix::test::safetensors_writer::TempDir;
using Json = nlohmann::json;

namespace {

constexpr std::uint32_t kStreams = 2, kHidden = 8, kWidth = kStreams * kHidden, kLayers = 8;
constexpr std::uint32_t kCoreBegin = 2, kCoreEnd = 6, kRank = 4, kMaxPasses = 4, kSlots = kMaxPasses - 1;
constexpr std::uint32_t kHeads = 2, kHeadDim = 2;

void require(bool condition, const std::string& message) {
    if (!condition) { throw std::runtime_error(message); }
}

void rejects(const std::function<void()>& call, const std::string& needle, const std::string& label) {
    try {
        call();
    } catch (const artifact::ArtifactError& error) {
        require(std::string(error.what()).find(needle) != std::string::npos,
                label + ": refused, but the message lacks '" + needle + "': " + error.what());
        return;
    }
    throw std::runtime_error(label + ": accepted");
}

TextConfig text_config() {
    TextConfig text;
    text.hidden_size       = kHidden;
    text.hc.streams        = kStreams;
    text.num_hidden_layers = kLayers;
    text.ple.layer         = 0;
    // The low-rank sites' widths: q [2 QW = 8], k/v [KW = 2], GDN q/k/v [C = 8], z [VW = 4], a/b [NV = 2], router
    // [E = 6], shared [I = 4].
    text.attention.heads        = kHeads;
    text.attention.kv_heads     = 1;
    text.attention.head_dim     = kHeadDim;
    text.gdn.key_heads          = 1;
    text.gdn.key_head_dim       = 2;
    text.gdn.value_heads        = 2;
    text.gdn.value_head_dim     = 2;
    text.moe.experts            = 6;
    text.moe.shared_intermediate = 4;
    for (std::uint32_t layer = 0; layer < kLayers; ++layer) {
        text.layer_types.push_back(layer % 4 == 3 ? MixerKind::Attention : MixerKind::Gdn);
    }
    return text;
}

struct Fixture {
    bool version1 = true;
    std::vector<TensorSpec> tensors;
    Json config;
};

// A complete adapter: version 1 stores vectors [S, H] and tables [slots, S, H] (norm gains 1 + w); version 3 flat
// vectors [S H] and tables [slots, S H], the mixers under core_steps.
Fixture adapter(bool version1) {
    Fixture f;
    f.version1      = version1;
    int seed        = 1;
    const auto vec  = [&](const std::string& name) {
        f.tensors.push_back({name, "F32",
                             version1 ? std::vector<std::uint64_t>{kStreams, kHidden} : std::vector<std::uint64_t>{kWidth},
                             pattern(kWidth, seed++)});
    };
    const auto table = [&](const std::string& name) {
        f.tensors.push_back({name, "F32",
                             version1 ? std::vector<std::uint64_t>{kSlots, kStreams, kHidden}
                                      : std::vector<std::uint64_t>{kSlots, kWidth},
                             pattern(kSlots * kWidth, seed++)});
    };
    const auto matrix = [&](const std::string& name, std::uint64_t rows, std::uint64_t cols) {
        f.tensors.push_back({name, "F32", {rows, cols}, pattern(rows * cols, seed++)});
    };
    vec("workspace_entry.norm_s.weight");
    vec("workspace_entry.norm_a.weight");
    matrix("workspace_entry.entry_a", kRank, 2ULL * kWidth);
    matrix("workspace_entry.entry_b", kWidth, kRank);
    for (const char* gate : {"g_state", "g_mix"}) {
        vec(std::string("workspace_entry.") + gate + "_base");
        table(std::string("workspace_entry.") + gate + "_pass");
        table(std::string("workspace_entry.") + gate + "_rem");
    }
    for (const std::uint32_t layer : {3U, 5U}) {
        const std::string prefix = version1 ? "cross_pass_mixers." + std::to_string(layer) + "."
                                            : "core_steps." + std::to_string(layer - kCoreBegin) + ".mixer.";
        vec(prefix + "norm.weight");
        matrix(prefix + "mix_a", kRank, kWidth);
        matrix(prefix + "mix_b", kWidth, kRank);
        vec(prefix + "delta_kappa");
        vec(prefix + "gamma");
        for (const char* t : {"dkappa_pass", "dkappa_rem", "gamma_pass", "gamma_rem"}) { table(prefix + t); }
    }
    f.config = {{"loop_config",
                 {{"core_start", kCoreBegin}, {"core_end", kCoreEnd}, {"entry_rank", kRank}, {"mixer_rank", kRank},
                  {"max_passes", kMaxPasses}, {"max_trained_passes", 3}, {"num_passes", 3}, {"hc_count", kStreams},
                  {"hidden_size", kHidden}, {"mixer_layers", {3, 5}}, {"mixer_source", "core_exit"}}}};
    if (version1) {
        f.config["loop_config"]["s_hat_mode"]      = "rms_match";
        f.config["loop_config"]["delta_rms_match"] = true;
    } else {
        f.config["loop_config"]["mode"] = "gated_workspace";
    }
    return f;
}

// A low-rank update of a core layer's module, in the fixture's layout.
std::string update_name(const Fixture& f, std::uint32_t layer, const char* leaf) {
    return (f.version1 ? "layers." + std::to_string(layer) : "core_steps." + std::to_string(layer - kCoreBegin) + ".layer") +
           ".mlp.shared_expert.gate_proj." + leaf;
}

// A low-rank update of `module` at stored layer `layer` (core or coda): lora_a [rank, inputs], lora_b [outputs, rank]
// and, when gated, its tables [slots, rank]; lora_b from `seed` (nonzero).
void add_update(Fixture& f, std::uint32_t layer, const std::string& module, std::uint64_t outputs, std::uint64_t inputs,
                bool gated, int seed, std::uint64_t rank = kRank) {
    const std::string prefix =
        f.version1 ? "layers." + std::to_string(layer)
        : layer < kCoreEnd ? "core_steps." + std::to_string(layer - kCoreBegin) + ".layer"
                           : "coda." + std::to_string(layer - kCoreEnd);
    const std::string stem = prefix + "." + module + ".";
    f.tensors.push_back({stem + "lora_a", "F32", {rank, inputs}, pattern(rank * inputs, seed)});
    f.tensors.push_back({stem + "lora_b", "F32", {outputs, rank}, pattern(outputs * rank, seed + 1)});
    if (gated) {
        f.tensors.push_back({stem + "pass_delta", "F32", {kSlots, rank}, pattern(kSlots * rank, seed + 2)});
        f.tensors.push_back({stem + "rem_delta", "F32", {kSlots, rank}, pattern(kSlots * rank, seed + 3)});
    }
}

LoopAdapter load(const Dir& dir, const Fixture& f, std::uint32_t passes = 0, std::uint32_t default_passes = 0,
                 float cd_omega = 0.0F) {
    infernix::test::safetensors_writer::write(dir.path / "ckpt_test.safetensors", f.tensors);
    infernix::test::safetensors_writer::write_json(dir.path / "ckpt_test.json", f.config);
    return read_loop_adapter(dir.path, text_config(), passes, default_passes, cd_omega);
}

void check_layout(bool version1) {
    const std::string label = version1 ? "version 1" : "version 3";
    Dir dir("qwen4_loop_adapter");
    const Fixture f            = adapter(version1);
    const LoopAdapter a        = load(dir, f);
    const LoopConfig& c        = a.config;
    require(c.version1 == version1, label + ": layout");
    require(c.passes == 3 && c.max_passes == kMaxPasses && c.trained_passes == 3 && c.gate_slots == kSlots,
            label + ": pass counts");
    require(c.core_begin == kCoreBegin && c.core_end == kCoreEnd && c.coda_end == kCoreEnd, label + ": core");
    require(c.entry_rms_match == version1 && c.delta_rms_match == version1, label + ": entry form");
    for (std::uint32_t layer = kCoreBegin; layer < kCoreEnd; ++layer) {
        require(c.has_mixer(layer) == (layer == 3 || layer == 5), label + ": mixer of layer " + std::to_string(layer));
    }

    // Gains: 1 + w as version 1 stores them, w as version 3 does; other tensors as stored.
    const std::vector<float> stored = f.tensors[0].values, gain = a.gain("workspace_entry.norm_s.weight");
    for (std::size_t i = 0; i < stored.size(); ++i) {
        require(gain[i] == (version1 ? stored[i] + 1.0F : stored[i]), label + ": gain " + std::to_string(i));
    }
    require(a.read("workspace_entry.entry_b") == f.tensors[3].values, label + ": entry_b values");

    // The upload list holds every entry and mixer tensor once, and the plan's bytes are theirs at 256-byte offsets.
    const std::vector<std::string> names = a.tensor_names();
    require(names.size() == f.tensors.size(), label + ": " + std::to_string(names.size()) + " upload tensors, wanted " +
                                                  std::to_string(f.tensors.size()));
    std::uint64_t bytes = 0;
    for (const TensorSpec& t : f.tensors) {
        require(std::find(names.begin(), names.end(), t.name) != names.end(), label + ": upload lacks " + t.name);
        require(LoopAdapter::is_gain(t.name) == (t.name.find("norm") != std::string::npos), label + ": gain " + t.name);
        bytes += (t.values.size() * 4 + 255) / 256 * 256;
    }
    require(a.device_bytes() == bytes, label + ": device bytes " + std::to_string(a.device_bytes()) + ", wanted " +
                                           std::to_string(bytes));
}

// clamp_pass_slot (loopedqwen-next loop_math.py): pass p reads row min(p - 1, max_passes - 2, trained - 2) of the pass
// tables and min(T - 1 - p, ...) of the remaining tables.
void check_slots() {
    Dir dir("qwen4_loop_slots");
    Fixture f = adapter(true);
    const LoopConfig at4 = load(dir, f, 4).config; // trained 3: every index clamps to row 1
    require(at4.pass_slot(1) == 0 && at4.pass_slot(2) == 1 && at4.pass_slot(3) == 1, "slots T=4 pass");
    require(at4.remaining_slot(1) == 1 && at4.remaining_slot(2) == 1 && at4.remaining_slot(3) == 0, "slots T=4 rem");
    const LoopConfig at2 = load(dir, f, 2).config;
    require(at2.pass_slot(1) == 0 && at2.remaining_slot(1) == 0, "slots T=2");
    f.config["loop_config"]["max_trained_passes"] = 8; // trained deeper than the tables: max_passes - 2 = 2 binds
    const LoopConfig deep = load(dir, f, 4).config;
    require(deep.pass_slot(3) == 2 && deep.remaining_slot(1) == 2, "slots trained 8");
}

// Each core layer once per pass, the coda after the last; the compact indices count each kind in visit order.
void check_visits() {
    Dir dir("qwen4_loop_visits");
    const Fixture f   = adapter(true);
    const LoopAdapter a = load(dir, f, 3);
    TextConfig text   = text_config();
    apply_loop(text, a);
    std::vector<LoopVisit> want;
    for (std::uint32_t layer = 0; layer < kCoreEnd; ++layer) { want.push_back({layer, 0}); }
    for (std::uint32_t pass = 1; pass < 3; ++pass) {
        for (std::uint32_t layer = kCoreBegin; layer < kCoreEnd; ++layer) { want.push_back({layer, pass}); }
    }
    for (std::uint32_t layer = kCoreEnd; layer < kLayers; ++layer) { want.push_back({layer, 0}); }
    require(text.loops() && text.num_hidden_layers == want.size() && text.loop->visits.size() == want.size(),
            "visit count " + std::to_string(text.num_hidden_layers));
    std::uint32_t attention = 0, gdn = 0;
    for (std::size_t v = 0; v < want.size(); ++v) {
        const LoopVisit& got = text.loop->visits[v];
        require(got.layer == want[v].layer && got.pass == want[v].pass, "visit " + std::to_string(v));
        require(text.stored_layer(static_cast<std::uint32_t>(v)) == want[v].layer, "stored layer of visit " + std::to_string(v));
        const MixerKind kind = want[v].layer % 4 == 3 ? MixerKind::Attention : MixerKind::Gdn;
        require(text.layer_types[v] == kind, "kind of visit " + std::to_string(v));
        require(text.compact_layer_indices[v] == (kind == MixerKind::Attention ? attention++ : gdn++),
                "compact index of visit " + std::to_string(v));
    }
    require(text.attention_layers == attention && text.gdn_layers == gdn, "kind counts");
    require(text.stored_layers() == kLayers, "stored layers");
    for (std::uint32_t layer = 0; layer < kLayers; ++layer) { // the last visit of each stored layer
        const std::uint32_t v = text.visit_of(layer);
        require(text.loop->visits[v].layer == layer && (layer < kCoreBegin || layer >= kCoreEnd || text.loop->visits[v].pass == 2),
                "visit_of " + std::to_string(layer));
    }

    // One pass: the stored layers run as they are.
    TextConfig single = text_config();
    apply_loop(single, load(dir, f, 1));
    require(!single.loops() && single.num_hidden_layers == kLayers && single.layer_types.size() == kLayers &&
                single.loop && single.loop->visits.empty(),
            "one pass");
}

void check_refusals() {
    const auto refused = [](const std::function<void(Fixture&)>& edit, const std::string& needle, const std::string& label,
                            std::uint32_t passes = 0, std::uint32_t default_passes = 0, float cd_omega = 0.0F) {
        for (const bool version1 : {true, false}) {
            Dir dir("qwen4_loop_refusal");
            Fixture f = adapter(version1);
            edit(f);
            rejects([&] { (void)load(dir, f, passes, default_passes, cd_omega); }, needle,
                    label + (version1 ? " (version 1)" : " (version 3)"));
        }
    };
    const auto none = [](Fixture&) {};
    refused([](Fixture& f) { add_update(f, 3, "linear_attn.in_proj_z", 4, kHidden, true, 5); }, "adds to a mixer layer",
            "a GDN update on an attention layer");
    refused([](Fixture& f) { add_update(f, 4, "self_attn.k_proj", 2, kHidden, true, 5); }, "adds to a mixer layer",
            "an attention update on a GDN layer");
    refused([](Fixture& f) { add_update(f, 4, "linear_attn.in_proj_z", 5, kHidden, true, 5); }, "another shape",
            "an update of another width");
    refused([](Fixture& f) { add_update(f, 4, "linear_attn.in_conv", 4, kHidden, true, 5); },
            "a projection this model does not have",
            "an update of an unknown projection");
    refused(
        [](Fixture& f) {
            add_update(f, 4, "linear_attn.in_proj_z", 4, kHidden, true, 5);
            f.tensors.pop_back(); // rem_delta
        },
        "lacks", "an update with one gate table");
    refused(
        [](Fixture& f) {
            add_update(f, 4, "linear_attn.in_proj_z", 4, kHidden, true, 5);
            add_update(f, 4, "linear_attn.in_proj_a", 2, kHidden, true, 9, 8);
        },
        "more than one rank", "two ranks");
    refused([](Fixture& f) { add_update(f, 4, "linear_attn.in_proj_z", 4, kHidden, true, 5, 6); }, "multiple of four up",
            "rank 6");
    refused([](Fixture& f) { f.tensors.push_back({"lm_head.lora_b", "F32", {4}, {0, 0, 0, 0}}); }, "has no place",
            "unknown tensor");
    refused([](Fixture& f) { f.tensors.push_back({update_name(f, 7, "lora_a"), "F32", {4}, {0, 0, 0, 0}}); }, "has no place",
            "update outside the core and coda");
    refused([](Fixture& f) { f.tensors.erase(f.tensors.begin() + 2); }, "has no tensor 'workspace_entry.entry_a'",
            "missing entry_a");
    refused([](Fixture& f) { f.tensors[3].shape = {kRank, kWidth}; }, "another shape", "entry_b transposed");
    refused([](Fixture& f) { f.config["loop_config"]["mixer_layers"] = {3}; }, "mixer_layers differ", "mixer_layers");
    // DR-810, DR-813: an unknown s_hat_mode spelling and a mixer list that is not a list of distinct core layers.
    refused([](Fixture& f) { f.config["loop_config"]["s_hat_mode"] = "rms_mach"; }, "s_hat_mode", "s_hat_mode typo");
    refused([](Fixture& f) { f.config["loop_config"]["mixer_layers"] = "3"; }, "mixer_layers", "mixer_layers type");
    // The stored mixers (layers 3 and 5) listed with a duplicate, and with one more layer outside the core: both passed
    // before (the list was reduced to a set and compared over the core only).
    refused([](Fixture& f) { f.config["loop_config"]["mixer_layers"] = {3, 3, 5}; }, "distinct layers of its core",
            "mixer_layers duplicate");
    refused([](Fixture& f) { f.config["loop_config"]["mixer_layers"] = {3, 5, kLayers - 1}; }, "distinct layers of its core",
            "mixer_layers outside the core");
    // A coda end that wraps in 32 bits (core_end 6 + 4294967295) is refused, not read as layer 5.
    refused([](Fixture& f) { f.config["loop_config"]["coda_lora_layers"] = std::uint64_t{0xFFFFFFFFU}; }, "past 4294967295",
            "coda end wrapping");
    refused([](Fixture& f) { f.config["loop_config"]["hc_count"] = 4; }, "hc_count differs", "hc_count");
    refused([](Fixture& f) { f.config["loop_config"]["mixer_source"] = "layer_tap"; }, "core_exit", "layer_tap mixers");
    refused([](Fixture& f) { f.config["loop_config"]["core_end"] = kLayers + 1; }, "outside this model's", "core end");
    // Past 32 bits: a value that would truncate to a valid layer is refused, not read as that layer.
    refused([](Fixture& f) { f.config["loop_config"]["core_end"] = (std::uint64_t{1} << 32) + kCoreEnd; },
            "in [0, 4294967295]", "core end past 32 bits");
    refused([](Fixture& f) { f.config["loop_config"]["entry_rank"] = 6; }, "multiples of four", "entry rank");
    refused(none, "lies outside 1 .. its max_passes", "--loop-passes above max_passes", kMaxPasses + 1);
    refused(none, "--loop-default-passes", "per-request depth", 3, 2);
    refused(none, "--loop-cd-omega", "LoopCD", 3, 0, 0.5F);

    // An adapter whose updates are all zero (Looped Qwen4-35B-A3B's) loads: the run is the entry and the mixers.
    for (const bool version1 : {true, false}) {
        Dir dir("qwen4_loop_zero_updates");
        Fixture f = adapter(version1);
        for (const char* leaf : {"lora_a", "lora_b", "pass_delta", "rem_delta"}) {
            const bool b = std::string(leaf) == "lora_b";
            f.tensors.push_back({update_name(f, 4, leaf), "F32", {kHidden, 4},
                                 b ? std::vector<float>(32, 0.0F) : pattern(32, 3)});
        }
        const LoopAdapter a = load(dir, f);
        require(a.tensor_names().size() == adapter(version1).tensors.size(), "zero updates are not uploaded");
    }
}

// Nonzero low-rank updates (Flash-Next's adapters): their sites, gates, rank and scale, the tensors uploaded, and q_proj's
// up reordered from Hugging Face's per-head [query rows, gate rows] into the converter's query parent, then gate parent.
void check_updates() {
    for (const bool version1 : {true, false}) {
        const std::string label = version1 ? " (version 1)" : " (version 3)";
        Dir dir("qwen4_loop_updates");
        Fixture f                  = adapter(version1);
        const std::size_t base     = f.tensors.size();
        constexpr std::uint32_t QW = kHeads * kHeadDim;
        add_update(f, 3, "self_attn.q_proj", 2 * QW, kHidden, true, 11);      // attention layer 3
        add_update(f, 4, "linear_attn.in_proj_qkv", 8, kHidden, true, 21);    // GDN layer 4
        add_update(f, 4, "linear_attn.out_proj", kHidden, 4, true, 31);
        add_update(f, 6, version1 ? "mlp.gate.lora_proj" : "mlp.gate", 6, kHidden, false, 41); // the coda's router
        f.config["loop_config"]["coda_lora_layers"] = 1;
        f.config["loop_config"]["lora_alpha"]       = 8.0;
        const LoopAdapter a = load(dir, f);
        require(a.config.lowrank_rank == kRank && a.lowrank_scale == 2.0F && a.config.coda_end == kCoreEnd + 1,
                "rank, scale and coda" + label);
        require(a.update(3, LoopSite::Query) && a.update(4, LoopSite::GdnQkv) && a.update(4, LoopSite::GdnOut) &&
                    a.update(6, LoopSite::Router) && !a.update(4, LoopSite::GdnZ) && !a.update(5, LoopSite::Router),
                "sites" + label);
        require(!a.update(3, LoopSite::Query)->pass.empty() && a.update(6, LoopSite::Router)->pass.empty(),
                "the core's updates are gated, the coda's not" + label);
        require(a.tensor_names().size() == base + 3 * 4 + 2, "uploaded tensors" + label);
        require(a.describe().find("4 low-rank updates of rank 4") != std::string::npos, "description" + label);
        const std::string up      = a.update(3, LoopSite::Query)->up;
        const std::vector<float> stored = a.read(up), uploaded = a.operand(up);
        for (std::uint32_t head = 0; head < kHeads; ++head) {
            for (std::uint32_t part = 0; part < 2; ++part) {
                for (std::uint32_t j = 0; j < kHeadDim; ++j) {
                    for (std::uint32_t r = 0; r < kRank; ++r) {
                        require(uploaded[((part * kHeads + head) * kHeadDim + j) * kRank + r] ==
                                    stored[((head * 2 + part) * kHeadDim + j) * kRank + r],
                                "q_proj's up reordered" + label);
                    }
                }
            }
        }
        require(a.operand(a.update(4, LoopSite::GdnQkv)->up) == a.read(a.update(4, LoopSite::GdnQkv)->up),
                "other updates uploaded as stored" + label);
    }
}

// The updates' scale lora_alpha / rank (RX-405): the default only for an absent field, another type refused by name, and
// the quotient taken in double and rounded once to FP32 (1e39 / 4 is finite as a float, though 1e39 is not).
void check_alpha() {
    for (const bool version1 : {true, false}) {
        const std::string label = version1 ? " (version 1)" : " (version 3)";
        const auto scale_of = [&](const std::function<void(Json&)>& edit) {
            Dir dir("qwen4_loop_alpha");
            Fixture f = adapter(version1);
            add_update(f, 4, "linear_attn.out_proj", kHidden, 4, true, 31);
            edit(f.config["loop_config"]);
            return load(dir, f).lowrank_scale;
        };
        const auto refused = [&](const std::function<void(Json&)>& edit, const std::string& needle, const std::string& what) {
            rejects([&] { (void)scale_of(edit); }, needle, what + label);
        };
        require(scale_of([](Json&) {}) == 8.0F, "an absent lora_alpha takes the default 32 over rank 4" + label);
        require(scale_of([](Json& c) { c["lora_alpha"] = 8; }) == 2.0F, "alpha 8 over rank 4" + label);
        require(scale_of([](Json& c) { c["lora_alpha"] = 0; }) == 0.0F, "a zero alpha gives a zero scale" + label);
        require(scale_of([](Json& c) { c["lora_alpha"] = 1e39; }) == static_cast<float>(1e39 / 4.0),
                "alpha 1e39 over rank 4 is the finite 2.5e38" + label);
        refused([](Json& c) { c["lora_alpha"] = "8"; }, "lora_alpha is \"8\", not a number", "alpha as text");
        refused([](Json& c) { c["lora_alpha"] = nullptr; }, "lora_alpha is null, not a number", "alpha null");
        refused([](Json& c) { c["lora_alpha"] = 1e40; }, "which FP32 cannot hold", "scale past FLT_MAX");
        refused([](Json& c) { c["lora_alpha"] = std::numeric_limits<double>::denorm_min(); }, "which FP32 cannot hold",
                "scale rounding to zero");
    }
}

// split_rg16_gate_up against the layout's definition (storage-layouts.md §6): every E2M1 code and E4M3 scale word of
// interleaved row 2i (2i + 1) lands at gate (up) row i, the same block and column, on random bytes.
void check_shared_split() {
    constexpr std::uint32_t I = 48, H = 64; // three row groups, four blocks
    constexpr std::size_t kUnit = 144, blocks = H / 16;
    const auto at = [](const std::vector<std::uint8_t>& plane, std::uint32_t row, std::uint32_t k) {
        const std::uint8_t* unit = plane.data() + ((row / 16) * blocks + k / 16) * kUnit;
        const std::uint32_t r = row % 16, kk = k % 16;
        const std::uint8_t byte = unit[32 * (kk / 4) + 4 * (r % 8) + kk % 4];
        return r < 8 ? byte & 0x0F : byte >> 4;
    };
    const auto scale = [](const std::vector<std::uint8_t>& plane, std::uint32_t row, std::uint32_t b) {
        return plane[((row / 16) * blocks + b) * kUnit + 128 + row % 16];
    };
    std::vector<std::uint8_t> gate_up(2 * I / 16 * blocks * kUnit);
    std::uint32_t state = 12345;
    for (auto& byte : gate_up) {
        state = state * 1664525U + 1013904223U;
        byte  = static_cast<std::uint8_t>(state >> 24);
    }
    std::vector<std::uint8_t> gate(I / 16 * blocks * kUnit, 0xAA), up(gate.size(), 0x55);
    split_rg16_gate_up(gate_up, I, H, gate, up);
    for (std::uint32_t i = 0; i < I; ++i) {
        for (std::uint32_t k = 0; k < H; ++k) {
            require(at(gate, i, k) == at(gate_up, 2 * i, k), "gate code of row " + std::to_string(i));
            require(at(up, i, k) == at(gate_up, 2 * i + 1, k), "up code of row " + std::to_string(i));
        }
        for (std::uint32_t b = 0; b < blocks; ++b) {
            require(scale(gate, i, b) == scale(gate_up, 2 * i, b), "gate scale of row " + std::to_string(i));
            require(scale(up, i, b) == scale(gate_up, 2 * i + 1, b), "up scale of row " + std::to_string(i));
        }
    }
    const auto refused = [&](std::uint32_t intermediate, std::uint32_t hidden, const std::string& needle) {
        try {
            split_rg16_gate_up(gate_up, intermediate, hidden, gate, up);
        } catch (const std::invalid_argument& error) {
            return std::string(error.what()).find(needle) != std::string::npos;
        }
        return false;
    };
    require(refused(I, H + 8, "whole row groups"), "a partial block is refused");
    require(refused(2 * I, H, "smaller than its matrix"), "a short buffer is refused");
}

} // namespace

int main() {
    const std::pair<const char*, std::function<void()>> sections[] = {
        {"version 1 layout", [] { check_layout(true); }},
        {"version 3 layout", [] { check_layout(false); }},
        {"gate slots", check_slots},
        {"visits", check_visits},
        {"refusals", check_refusals},
        {"low-rank updates", check_updates},
        {"low-rank scale", check_alpha},
        {"shared gate/up split", check_shared_split},
    };
    int failures = 0;
    for (const auto& [name, run] : sections) {
        try {
            run();
            std::printf("PASS %s\n", name);
        } catch (const std::exception& error) {
            std::printf("FAIL %s: %s\n", name, error.what());
            ++failures;
        }
    }
    return failures == 0 ? 0 : 1;
}
