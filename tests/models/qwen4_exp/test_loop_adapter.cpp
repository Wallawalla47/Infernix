// --loop-adapter on Qwen4Exp (docs/looped-qwen.md): a Looped Qwen adapter read against a text configuration, in both
// layouts (version 1, Looped Qwen4-35B-A3B's; version 3, alesha-pro's), the gate-slot rule the reference's
// clamp_pass_slot defines, the visit expansion, the device bytes a plan counts, and every refusal. Host only, on
// synthetic adapters (2 streams of 8, 8 layers, core [2, 6), mixers before layers 3 and 5).

#include "artifact/safetensors_writer.h"
#include "artifact/schema.h"
#include "models/qwen4_exp/loop.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <exception>
#include <functional>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

using namespace infernix;
using namespace infernix::models::qwen4_exp;
using infernix::test::safetensors_writer::pattern;
using infernix::test::safetensors_writer::TensorSpec;
using Dir  = infernix::test::safetensors_writer::TempDir;
using Json = nlohmann::json;

namespace {

constexpr std::uint32_t kStreams = 2, kHidden = 8, kWidth = kStreams * kHidden, kLayers = 8;
constexpr std::uint32_t kCoreBegin = 2, kCoreEnd = 6, kRank = 4, kMaxPasses = 4, kSlots = kMaxPasses - 1;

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
    refused([](Fixture& f) { f.tensors.push_back({update_name(f, 3, "lora_b"), "F32", {kHidden, 4}, pattern(32, 9)}); },
            "is not zero", "nonzero lora_b");
    refused([](Fixture& f) { f.tensors.push_back({"lm_head.lora_b", "F32", {4}, {0, 0, 0, 0}}); }, "has no place",
            "unknown tensor");
    refused([](Fixture& f) { f.tensors.push_back({update_name(f, 7, "lora_a"), "F32", {4}, {0, 0, 0, 0}}); }, "has no place",
            "update outside the core and coda");
    refused([](Fixture& f) { f.tensors.erase(f.tensors.begin() + 2); }, "has no tensor 'workspace_entry.entry_a'",
            "missing entry_a");
    refused([](Fixture& f) { f.tensors[3].shape = {kRank, kWidth}; }, "another shape", "entry_b transposed");
    refused([](Fixture& f) { f.config["loop_config"]["mixer_layers"] = {3}; }, "mixer_layers differ", "mixer_layers");
    refused([](Fixture& f) { f.config["loop_config"]["hc_count"] = 4; }, "hc_count differs", "hc_count");
    refused([](Fixture& f) { f.config["loop_config"]["mixer_source"] = "layer_tap"; }, "core_exit", "layer_tap mixers");
    refused([](Fixture& f) { f.config["loop_config"]["core_end"] = kLayers + 1; }, "outside this model's", "core end");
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

} // namespace

int main() {
    const std::pair<const char*, std::function<void()>> sections[] = {
        {"version 1 layout", [] { check_layout(true); }},
        {"version 3 layout", [] { check_layout(false); }},
        {"gate slots", check_slots},
        {"visits", check_visits},
        {"refusals", check_refusals},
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
