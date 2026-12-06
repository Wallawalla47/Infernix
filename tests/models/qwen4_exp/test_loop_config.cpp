// --loop-adapter on qwen4_exp (models/qwen4_exp/loop.h): an alesha-v3 checkpoint's .json read into TextConfig::loop
// and its tensors checked, on a small synthetic text configuration (no GPU, no model).
//
// The model: 8 layers (GDN 0-2, attention 3, GDN 4-6, attention 7), 4 hyper-connection streams of 8. The adapter loops
// layers 2-5 (GDN, attention, GDN, GDN) with mixers before layers 3 and 5. Checked: the later passes' state slots
// after the stored layers' of each kind, the gate slots per pass clamped to the trained ones, the mixers' order, one
// pass as the base model, the device bytes, and the refusals (depths, other options, other forms, tensors).

#include "artifact/safetensors_writer.h"
#include "artifact/schema.h"
#include "models/qwen4_exp/config.h"
#include "models/qwen4_exp/loop.h"

#include <nlohmann/json.hpp>

#include <functional>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using namespace infernix;
using namespace infernix::models::qwen4_exp;
using infernix::models::LoadOptions;
namespace sw = infernix::test::safetensors_writer;
using Json   = nlohmann::json;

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

constexpr std::uint32_t kStreams = 4, kHidden = 8, kWidth = kStreams * kHidden, kRank = 4, kMaxPasses = 4;

TextConfig small_text() {
    TextConfig text;
    text.hidden_size       = kHidden;
    text.num_hidden_layers = 8;
    const MixerKind g = MixerKind::Gdn, a = MixerKind::Attention;
    text.layer_types = {g, g, g, a, g, g, g, a};
    for (const MixerKind kind : text.layer_types) {
        text.compact_layer_indices.push_back(kind == g ? text.gdn_layers++ : text.attention_layers++);
    }
    text.hc.streams = kStreams;
    return text;
}

Json loop_json() {
    return {{"loop_config",
             {{"mode", "gated_workspace"},
              {"per_pass_conditioning", true},
              {"hc_count", kStreams},
              {"hidden_size", kHidden},
              {"core_start", 2},
              {"core_end", 6},
              {"max_passes", kMaxPasses},
              {"max_trained_passes", 3},
              {"num_passes", 3},
              {"entry_rank", kRank},
              {"mixer_rank", kRank},
              {"mixer_layers", Json::array({5, 3})},
              {"s_hat_mode", "rms_match"},
              {"delta_rms_match", true},
              {"loop_cd_rms_mode", "per_stream"},
              {"loop_cd_ref", "first"}}}};
}

// The adapter's tensors (F32 zeros unless given) for loop_json's shapes, and optional extras.
std::vector<sw::TensorSpec> adapter_tensors() {
    const std::uint64_t h = kWidth, slots = kMaxPasses - 1;
    std::vector<sw::TensorSpec> out;
    const auto add = [&](const std::string& name, std::vector<std::uint64_t> shape) {
        std::uint64_t count = 1;
        for (const auto d : shape) { count *= d; }
        out.push_back({name, "F32", shape, sw::pattern(count, static_cast<int>(out.size()) + 1)});
    };
    const std::string e = "workspace_entry.";
    add(e + "norm_s.weight", {h});
    add(e + "norm_a.weight", {h});
    add(e + "entry_a", {kRank, 2 * h});
    add(e + "entry_b", {h, kRank});
    for (const std::string gate : {"g_state", "g_mix"}) {
        add(e + gate + "_base", {h});
        add(e + gate + "_pass", {slots, h});
        add(e + gate + "_rem", {slots, h});
    }
    for (const std::uint32_t step : {1U, 3U}) {
        const std::string m = "core_steps." + std::to_string(step) + ".mixer.";
        add(m + "norm.weight", {h});
        add(m + "mix_a", {kRank, h});
        add(m + "mix_b", {h, kRank});
        add(m + "delta_kappa", {h});
        add(m + "gamma", {h});
        for (const std::string table : {"dkappa_pass", "dkappa_rem", "gamma_pass", "gamma_rem"}) {
            add(m + table, {slots, h});
        }
    }
    return out;
}

// A core LoRA pair as the release stores it (lora_b zero unless `trained`).
void add_lora(std::vector<sw::TensorSpec>& tensors, const std::string& prefix, bool trained) {
    tensors.push_back({prefix + "lora_a", "F32", {2, kHidden}, sw::pattern(2 * kHidden, 7)});
    std::vector<float> b(kHidden * 2, 0.0F);
    if (trained) { b[3] = 0.5F; }
    tensors.push_back({prefix + "lora_b", "F32", {kHidden, 2}, b});
    tensors.push_back({prefix + "pass_delta", "F32", {2}, {0.0F, 0.0F}});
}

std::filesystem::path write_adapter(const sw::TempDir& dir, const Json& config,
                                    const std::vector<sw::TensorSpec>& tensors) {
    const auto weights = dir.path / "ckpt_best_alesha_v3.safetensors";
    sw::write(weights, tensors);
    sw::write_json(dir.path / "ckpt_best_alesha_v3.json", config);
    return weights;
}

TextConfig configured(const std::filesystem::path& weights, std::uint32_t passes = 0) {
    TextConfig text = small_text();
    LoadOptions options;
    options.loop_adapter = weights;
    options.loop_passes  = passes;
    apply_loop_config(text, options);
    return text;
}

void numbers_the_state_slots_and_gates() {
    sw::TempDir dir("q4loop_config");
    const auto weights    = write_adapter(dir, loop_json(), adapter_tensors());
    const TextConfig text = configured(weights);
    const LoopConfig& loop = text.loop;
    require(loop.active() && loop.passes == 3, "num_passes 3 is the default depth");
    require(loop.core_begin == 2 && loop.core_end == 6 && loop.core_layers() == 4, "the core");
    require(loop.delta_rms_match && !loop.mul_ref_rms && loop.cd_per_stream && loop.cd_reference_first, "the form");
    require((loop.mixer_steps == std::vector<std::uint32_t>{1, 3}), "mixers sorted by core step");
    require(loop.mixer_of(1) == 0 && loop.mixer_of(3) == 1 && loop.mixer_of(0) == -1, "mixer_of");
    // Per later pass: three GDN core layers and one attention layer, numbered after the stored 6 and 2.
    require(text.gdn_layers == 6 + 2 * 3 && text.attention_layers == 2 + 2 * 1, "state slots per kind");
    require(text.state_layers() == 8 + 2 * 4, "state_layers");
    require(text.state_layer_types().size() == 16 && text.state_layer_types()[9] == MixerKind::Attention,
            "state_layer_types: pass 1's layer 3 at slot 9");
    require(text.state_layer(4, 0) == 4 && text.state_layer(4, 2) == 8 + 4 + 2, "state_layer");
    require(text.state_index(3, 0) == 0 && text.state_index(3, 1) == 2 && text.state_index(3, 2) == 3,
            "attention layer 3's slots");
    require(text.state_index(2, 1) == 6 && text.state_index(4, 1) == 7 && text.state_index(5, 1) == 8 &&
                text.state_index(2, 2) == 9 && text.state_index(5, 2) == 11,
            "GDN core layers' slots");
    // Gate slots: (p - 1, T - 1 - p), clamped to max_trained_passes - 2 = 1.
    require(loop.pass_slot(1) == 0 && loop.remaining_slot(1) == 1, "pass 1's gate slots");
    require(loop.pass_slot(2) == 1 && loop.remaining_slot(2) == 0, "pass 2's gate slots");
    const TextConfig deep = configured(weights, 4);
    require(deep.loop.pass_slot(3) == 1 && deep.loop.remaining_slot(1) == 1, "slots past the trained ones clamp");
    // The device bytes: per block its norms, projections, two gate tables (base + pass and remaining slots) and the
    // per-stream Gram matrices; the entry has two norms over [s; a]; the LoopCD scalars.
    const std::uint64_t gates = 2 * (kWidth + 2 * (kMaxPasses - 1) * kWidth), gram = kRank * kRank * kStreams;
    const std::uint64_t entry = 2 * kWidth + 2 * kWidth * kRank + kRank * kWidth + gates + gram;
    const std::uint64_t mixer = kWidth + kWidth * kRank + kRank * kWidth + gates + gram;
    require(loop_device_bytes(text) == (entry + 2 * mixer + 2) * sizeof(float), "loop_device_bytes");
    // The tensors match: accepted, with the release's zero LoRA pairs too.
    auto tensors = adapter_tensors();
    add_lora(tensors, "core_steps.0.layer.linear_attn.in_proj_z.", false);
    add_lora(tensors, "core_steps.1.layer.self_attn.o_proj.", false);
    sw::TempDir with_lora("q4loop_lora");
    const auto lora_weights = write_adapter(with_lora, loop_json(), tensors);
    (void)read_loop_adapter(lora_weights, configured(lora_weights));
}

void one_pass_is_the_base_model() {
    sw::TempDir dir("q4loop_one");
    const auto weights    = write_adapter(dir, loop_json(), adapter_tensors());
    const TextConfig text = configured(weights, 1);
    const TextConfig base = small_text();
    require(!text.loop.active() && text.state_layers() == 8, "one pass adds no state slots");
    require(text.gdn_layers == base.gdn_layers && text.attention_layers == base.attention_layers, "slot counts");
    require(loop_device_bytes(text) == 0, "no device bytes");
}

void refuses() {
    sw::TempDir dir("q4loop_refuse");
    const auto weights = write_adapter(dir, loop_json(), adapter_tensors());
    rejects([&] { (void)configured(weights, 5); }, "exceeds its max_passes", "--loop-passes above max_passes");
    const auto with = [&](const std::function<void(LoadOptions&)>& edit) {
        TextConfig text = small_text();
        LoadOptions options;
        options.loop_adapter = weights;
        edit(options);
        apply_loop_config(text, options);
    };
    rejects([&] { with([](LoadOptions& o) { o.loop_default_passes = 2; }); }, "--loop-default-passes",
            "a default depth below the run's");
    rejects([&] { with([](LoadOptions& o) { o.ablate = "a.safetensors"; }); }, "--ablate", "--ablate");
    rejects([&] { with([](LoadOptions& o) { o.lossless = true; }); }, "lossless", "the lossless route");
    rejects([&] { with([](LoadOptions& o) { o.loop_passes = 1, o.loop_cd_omega = 0.15F; }); }, "--loop-cd-omega",
            "LoopCD with one pass");
    const auto config_edit = [&](const std::function<void(Json&)>& edit, const std::string& needle,
                                 const std::string& label) {
        sw::TempDir edited("q4loop_edit");
        Json config = loop_json();
        edit(config.at("loop_config"));
        const auto file = write_adapter(edited, config, adapter_tensors());
        rejects([&] { (void)configured(file); }, needle, label);
    };
    config_edit([](Json& c) { c["hc_count"] = 1; }, "streams", "another stream count");
    config_edit([](Json& c) { c["mode"] = "looped_qwen4_exp_v1"; }, "gated_workspace", "the native format");
    config_edit([](Json& c) { c["enable_dflash_bridges"] = true; }, "DFlash bridges", "DFlash bridges");
    config_edit([](Json& c) { c["per_pass_conditioning"] = false; }, "per-pass", "no per-pass conditioning");
    config_edit([](Json& c) { c["mixer_layers"] = Json::array({1}); }, "outside its core", "a mixer outside the core");
    config_edit([](Json& c) { c["mixer_source"] = "layer_tap"; }, "core_exit", "layer_tap mixers");
    config_edit([](Json& c) { c["entry_rank"] = 6; }, "ranks", "a rank not a multiple of four");
    config_edit([](Json& c) { c["core_end"] = 9; }, "lies outside", "a core past the model");
    // The tensors.
    const auto tensors_edit = [&](const std::function<void(std::vector<sw::TensorSpec>&)>& edit,
                                  const std::string& needle, const std::string& label) {
        sw::TempDir edited("q4loop_tensors");
        auto tensors = adapter_tensors();
        edit(tensors);
        const auto file = write_adapter(edited, loop_json(), tensors);
        rejects([&] { (void)read_loop_adapter(file, configured(file)); }, needle, label);
    };
    tensors_edit([](auto& t) { add_lora(t, "core_steps.2.layer.linear_attn.out_proj.", true); }, "is trained",
                 "a trained LoRA");
    tensors_edit([](auto& t) { t.push_back({"coda.0.mlp.gate.lora_a", "F32", {1}, {0.0F}}); }, "has no place",
                 "a tensor outside the loop");
    tensors_edit([](auto& t) { t.erase(t.begin()); }, "has no tensor", "a missing tensor");
    tensors_edit([](auto& t) { t[2].shape = {kRank * 2, kWidth}; }, "another shape", "a wrong shape");
}

} // namespace

int main() {
    try {
        numbers_the_state_slots_and_gates();
        one_pass_is_the_base_model();
        refuses();
    } catch (const std::exception& error) {
        std::cerr << "FAIL: " << error.what() << "\n";
        return 1;
    }
    std::cout << "qwen4_exp loop config: ok\n";
    return 0;
}
