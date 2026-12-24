// --lora on Qwen3.5 (models/qwen3_5/load/lora.h): a PEFT adapter's modules bound to a text configuration.
//
// Hugging Face's Qwen3.5 module paths ("model.language_model.layers.N" and the text-only "model.layers.N") map to
// the layer's gated attention (q_proj: each head's query rows then its output gate's, so [2 * query width, hidden]),
// its Gated DeltaNet projections (in_proj_qkv, in_proj_z, in_proj_a, in_proj_b, out_proj) or its dense MLP; ranks
// round up to the term's 16; the shapes must be this model's. Everything this route does not adapt is refused by name:
// attention on a linear-attention layer and linear attention on a full-attention one, MoE MLPs, other leaves (Qwen3-
// Next's in_proj_qkvz among them), vision/MTP/embeddings/head, a layer past the model, ranks above 128 and widths the
// shrink cannot read.

#include "artifact/safetensors_writer.h"
#include "artifact/schema.h"
#include "models/lora_pair.h"
#include "models/qwen3_5/load/lora.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <cmath>
#include <functional>
#include <iostream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace {

using namespace infernix;
using namespace infernix::models::qwen3_5;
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

// A small Qwen3.5 text model: hidden 1024, 4 heads of 256 (query width 1024), 2 KV heads, MLP 2048; layers 0-2
// Gated DeltaNet (4 key heads and 8 value heads of 128: q/k/value channels 2048, z 1024, a and b 8), layer 3 full
// attention.
TextConfig small_text(bool moe = false) {
    TextConfig text;
    text.hidden_size       = 1024;
    text.num_hidden_layers = 4;
    text.layer_types       = {MixerKind::LinearAttention, MixerKind::LinearAttention, MixerKind::LinearAttention,
                              MixerKind::FullAttention};
    text.attention         = AttentionConfig{4, 2, 256};
    text.gdn               = GdnConfig{4, 128, 8, 128, 4};
    if (moe) {
        text.ffn = MoeConfig{8, 2, 256, 256};
    } else {
        text.ffn = DenseConfig{2048};
    }
    return text;
}

struct Module {
    std::string path;
    std::uint64_t in, out;
    std::uint32_t rank = 8;
};

// Writes an adapter of these modules (F32 factors) with r = 8 and rank_pattern for the others.
void write_adapter(const std::filesystem::path& dir, const std::vector<Module>& modules, int alpha = 16,
                   int first_seed = 1) {
    std::vector<sw::TensorSpec> tensors;
    Json ranks = Json::object();
    int seed   = first_seed;
    for (const Module& m : modules) {
        tensors.push_back({"base_model.model." + m.path + ".lora_A.weight", "F32", {m.rank, m.in},
                           sw::pattern(m.rank * m.in, seed++)});
        tensors.push_back({"base_model.model." + m.path + ".lora_B.weight", "F32", {m.out, m.rank},
                           sw::pattern(m.out * m.rank, seed++)});
        if (m.rank != 8) { ranks[m.path] = m.rank; }
    }
    sw::write(dir / "adapter_model.safetensors", tensors);
    sw::write_json(dir / "adapter_config.json",
                   {{"peft_type", "LORA"}, {"r", 8}, {"lora_alpha", alpha}, {"rank_pattern", ranks}, {"bias", "none"}});
}

const std::string kL3 = "model.language_model.layers.3.";
const std::string kL0 = "model.language_model.layers.0.";

void conditional_targets() {
    sw::TempDir dir("conditional_writers");
    const TextConfig text = small_text();
    std::vector<Module> writers{{kL0 + "linear_attn.out_proj", 1024, 1024, 3},
                                {kL3 + "self_attn.o_proj", 1024, 1024, 3},
                                {kL0 + "mlp.down_proj", 2048, 1024, 3}};
    write_adapter(dir.path, writers);
    const auto dense = bind_lora(dir.path, text);
    require(dense.layers[0].down.has_value(), "dense writer");
    writers.pop_back();
    write_adapter(dir.path, writers);
    const auto moe = bind_lora(dir.path, small_text(true));
    require(moe.layers[0].gdn_output && moe.layers[3].output, "MoE mixer writers");
}

// Optional adapter directories for the 27B. The ordinary CPU suite needs no external files.
void check_27b(const char* path) {
    TextConfig text;
    text.hidden_size = 5120;
    text.num_hidden_layers = 64;
    text.attention = AttentionConfig{24, 4, 256};
    text.gdn = GdnConfig{16, 128, 48, 128, 4};
    text.ffn = DenseConfig{17408};
    for (int l = 0; l < 64; ++l) {
        text.layer_types.push_back(l % 4 == 3 ? MixerKind::FullAttention : MixerKind::LinearAttention);
    }
    const auto adapter = bind_lora(path, text);
    std::size_t zero = 0;
    const auto finite = [](float x) { return std::isfinite(x); };
    const auto nonzero = [](float x) { return x != 0; };
    for (std::size_t i = 0; i < adapter.modules.size(); ++i) {
        const auto& m = adapter.module(i);
        const auto a = adapter.read_a(i);
        const auto b = adapter.read_b(i);
        require(a.size() == m.rank * m.in && b.size() == m.rank * m.out, m.module + " factor sizes");
        require(std::all_of(a.begin(), a.end(), finite) && std::all_of(b.begin(), b.end(), finite),
                m.module + " non-finite factor");
        zero += std::none_of(a.begin(), a.end(), nonzero) || std::none_of(b.begin(), b.end(), nonzero);
    }
    require(zero < adapter.modules.size(), "all adapter sites have a zero factor");
    std::cout << path << " (" << zero << " sites with zero factors) " << adapter.describe() << '\n';
}

void binds_every_projection() {
    const TextConfig text = small_text();
    sw::TempDir dir("lora_binding");
    write_adapter(dir.path, {{kL3 + "self_attn.q_proj", 1024, 2048},
                             {kL3 + "self_attn.k_proj", 1024, 512},
                             {kL3 + "self_attn.v_proj", 1024, 512, 24},
                             {kL3 + "self_attn.o_proj", 1024, 1024},
                             {kL0 + "mlp.gate_proj", 1024, 2048},
                             {"model.layers.0.mlp.up_proj", 1024, 2048}, // the text-only path
                             {kL3 + "mlp.down_proj", 2048, 1024}});
    const LoraBinding binding = bind_lora(dir.path, text);
    require(binding.layers.size() == 4, "one LoraLayer a text layer");
    const LoraLayer& l3 = binding.layers[3];
    const LoraLayer& l0 = binding.layers[0];
    require(l3.query && l3.key && l3.value && l3.output && l3.down && !l3.gate && !l3.up, "layer 3's modules");
    require(l0.gate && l0.up && !l0.down && !l0.attention_input() && !l0.output, "layer 0's modules");
    require(!binding.layers[1].any() && !binding.layers[2].any(), "unadapted layers");
    require(binding.module(*l3.query).module == kL3 + "self_attn.q_proj", "q_proj placed in query");
    require(binding.module(*l0.up).module == "model.layers.0.mlp.up_proj", "text-only path placed");
    require(binding.padded_rank == 32, "the largest rank (24) rounds up to 32");
    require(binding.describe().find("4 attention and 3 MLP projections in 2 layers") != std::string::npos,
            "description: " + binding.describe());
}

// The Gated DeltaNet projections bind in a linear-attention layer (here beside layer 3's attention and an MLP).
void binds_gdn_projections() {
    const TextConfig text = small_text();
    sw::TempDir dir("lora_binding_gdn");
    write_adapter(dir.path, {{kL0 + "linear_attn.in_proj_qkv", 1024, 2048},
                             {kL0 + "linear_attn.in_proj_z", 1024, 1024},
                             {"model.layers.0.linear_attn.in_proj_a", 1024, 8}, // the text-only path
                             {kL0 + "linear_attn.in_proj_b", 1024, 8, 40},
                             {kL0 + "linear_attn.out_proj", 1024, 1024},
                             {kL3 + "self_attn.o_proj", 1024, 1024},
                             {kL0 + "mlp.down_proj", 2048, 1024}});
    const LoraBinding binding = bind_lora(dir.path, text);
    const LoraLayer& l0       = binding.layers[0];
    require(l0.gdn_qkv && l0.gdn_z && l0.gdn_a && l0.gdn_b && l0.gdn_output && l0.down && !l0.attention_input(),
            "layer 0's modules");
    require(l0.gdn_projection() && l0.gdn_control() && l0.gdn_input(), "layer 0's GDN sites");
    require(binding.module(*l0.gdn_a).module == "model.layers.0.linear_attn.in_proj_a", "in_proj_a placed");
    // --dynamic-lora on the reproducible route takes no adapter on the two controls, and any other.
    bool refused = false;
    try {
        require_invariant_lora(binding);
    } catch (const artifact::ArtifactError& error) { refused = std::string(error.what()).find("in_proj_a or in_proj_b") != std::string::npos; }
    require(refused, "an adapter on the controls passed for the reproducible route's dynamic LoRA");
    LoraBinding uncontrolled = binding;
    for (LoraLayer& layer : uncontrolled.layers) { layer.gdn_a.reset(), layer.gdn_b.reset(); }
    require_invariant_lora(uncontrolled);
    require(binding.module(*l0.gdn_output).module == kL0 + "linear_attn.out_proj", "out_proj placed");
    require(binding.layers[3].output && !binding.layers[3].gdn_input(), "layer 3's attention");
    require(binding.padded_rank == 48, "the largest rank (40) rounds up to 48");
    require(binding.describe().find("1 attention, 5 linear-attention and 1 MLP projections in 2 layers") !=
                std::string::npos,
            "description: " + binding.describe());
}

// Ranks past 64 (the wide kernels') up to the limit, 128, bind; the padded rank rounds the largest up to 16.
void binds_wide_ranks() {
    const TextConfig text = small_text();
    for (const auto& [rank, padded] : {std::pair<std::uint32_t, std::uint32_t>{72, 80}, {96, 96}, {128, 128}}) {
        sw::TempDir dir("lora_binding_wide");
        write_adapter(dir.path, {{kL3 + "mlp.down_proj", 2048, 1024, rank}, {kL0 + "mlp.gate_proj", 1024, 2048}});
        const LoraBinding binding = bind_lora(dir.path, text);
        require(binding.padded_rank == padded, "rank " + std::to_string(rank) + " pads to " + std::to_string(padded));
    }
}

void refuses() {
    const auto refused = [](const std::string& label, std::vector<Module> modules, const std::string& needle,
                            bool moe = false) {
        sw::TempDir dir("lora_binding_refused");
        write_adapter(dir.path, modules);
        const TextConfig text = small_text(moe);
        rejects([&] { (void)bind_lora(dir.path, text); }, needle, label);
    };
    refused("Qwen3-Next's fused leaf", {{kL0 + "linear_attn.in_proj_qkvz", 1024, 4096}},
            "Infernix adapts in_proj_qkv, in_proj_z, in_proj_a, in_proj_b and out_proj");
    refused("linear attention on a full-attention layer", {{kL3 + "linear_attn.in_proj_qkv", 1024, 2048}},
            "that layer is a full-attention layer in this model");
    refused("another model's GDN", {{kL0 + "linear_attn.in_proj_z", 1024, 2048}}, "another base model");
    refused("attention on a GDN layer", {{kL0 + "self_attn.q_proj", 1024, 2048}},
            "that layer is a linear-attention (Gated DeltaNet) layer in this model");
    refused("MoE MLP", {{kL3 + "mlp.gate_proj", 1024, 2048}}, "Infernix adapts a mixture's experts", true);
    refused("another mixture's shared expert", {{kL3 + "mlp.shared_expert.up_proj", 1024, 512}}, "another base model", true);
    refused("another mixture's experts", {{kL3 + "mlp.experts.0.up_proj", 1024, 512}}, "experts", true);
    {
        sw::TempDir dir("lora_binding_mixture");
        write_adapter(dir.path, {{kL3 + "mlp.gate", 1024, 8}, {kL3 + "mlp.shared_expert_gate", 1024, 1}, {kL0 + "mlp.shared_expert.gate_proj", 1024, 256},
                                 {kL0 + "mlp.shared_expert.up_proj", 1024, 256}, {kL0 + "mlp.shared_expert.down_proj", 256, 1024}, {kL3 + "mlp.experts.7.up_proj", 1024, 256}});
        const LoraBinding b = bind_lora(dir.path, small_text(true));
        require(b.moe && b.moe->adapts(0) && b.moe->adapts(3) && !b.moe->adapts(1) && b.experts && b.experts->adapts(3) && !b.experts->adapts(0), "a mixture's parts bind");
        const LoraBinding banked = bind_lora(dir.path, small_text(true), true);
        require(banked.moe && !banked.moe->adapts(0) && banked.experts->shared() && banked.experts->adapts(0) && banked.experts->host(0) == nullptr && banked.experts->host(3) != nullptr,
                "a shared expert in the experts' bank takes its terms with theirs");
        require(b.describe().find("router x1") != std::string::npos && b.describe().find("routed experts of 1 layers") != std::string::npos, "the log names them: " + b.describe());
    }
    refused("expert leaf", {{kL3 + "mlp.experts.0.gate_proj", 1024, 2048}}, "experts");
    refused("attention leaf", {{kL3 + "self_attn.q_norm", 256, 256}}, "Infernix adapts q_proj");
    refused("another model's head", {{"lm_head", 2048, 4096}}, "another base model");
    refused("vision", {{"model.visual.blocks.0.attn.qkv", 1024, 3072}}, "not a text layer");
    refused("MTP", {{"mtp.layers.0.mlp.gate_proj", 1024, 2048}}, "not a text layer");
    refused("layer past the model", {{"model.language_model.layers.4.mlp.gate_proj", 1024, 2048}},
            "this model has 4 layers");
    refused("layer past 64 bits", {{"model.language_model.layers.99999999999999999999.mlp.gate_proj", 1024, 2048}},
            "in layer 99999999999999999999, but this model has 4 layers");
    refused("q_proj without its gate rows", {{kL3 + "self_attn.q_proj", 1024, 1024}}, "another base model");
    refused("another model's MLP", {{kL3 + "mlp.down_proj", 4096, 1024}}, "another base model");
    // Infernix's rank limit, named as such with the adapter's rank and its module.
    refused("rank above 128", {{kL3 + "mlp.down_proj", 2048, 1024, 144}},
            "its rank is 144 (module '" + kL3 + "mlp.down_proj'), and Infernix currently supports LoRA adapters up to "
            "rank 128");
    refused("rank 129 (padded 144)", {{kL0 + "mlp.gate_proj", 1024, 2048}, {kL3 + "mlp.down_proj", 2048, 1024, 129}},
            "up to rank 128");
    // Every refusal names the adapter and says it is refused.
    refused("refusal wording", {{kL3 + "mlp.norm", 1024, 2048}}, " is refused: it adapts MLP module");
    refused("twice", {{kL3 + "mlp.down_proj", 2048, 1024}, {"model.layers.3.mlp.down_proj", 2048, 1024}}, "twice");
    // A hidden width the shrink cannot read (not a multiple of 1024).
    {
        sw::TempDir dir("lora_binding_width");
        write_adapter(dir.path, {{kL3 + "mlp.down_proj", 2048, 1536}});
        TextConfig text  = small_text();
        text.hidden_size = 1536;
        rejects([&] { (void)bind_lora(dir.path, text); }, "multiple of 1024", "hidden width");
    }
}

// merge_lora (a loop adapter's updates with a --lora adapter): here the "updates" are a second PEFT binding spread over
// six visits (layers 0-2, then layer 3 three times), with per-rank gates on one module as a loop core's carry.
void merges_with_loop_updates() {
    const TextConfig text = small_text();
    sw::TempDir loop_dir("lora_merge_loop"), user_dir("lora_merge_user");
    // The updates: rank 8 (scale 16/8 = 2) on layer 3's o_proj and down_proj and layer 0's up_proj.
    write_adapter(loop_dir.path, {{kL3 + "self_attn.o_proj", 1024, 1024}, {kL3 + "mlp.down_proj", 2048, 1024},
                                  {kL0 + "mlp.up_proj", 1024, 2048}});
    // The --lora adapter: rank 8 (scale 12/8 = 1.5) on layer 3's o_proj, rank 8 on layer 0's gate_proj.
    write_adapter(user_dir.path, {{kL3 + "self_attn.o_proj", 1024, 1024}, {kL0 + "mlp.gate_proj", 1024, 2048}}, 12,
                  101);
    LoraBinding loop        = bind_lora(loop_dir.path, text);
    const LoraBinding user  = bind_lora(user_dir.path, text);
    const LoraLayer stored3 = loop.layers[3];
    loop.layers.resize(6);
    loop.layers[3] = LoraLayer{}; // pass 0 of layer 3: no update
    loop.layers[4] = stored3;
    loop.layers[5] = stored3;
    loop.b_rank_scales.assign(loop.modules.size(), {});
    const std::size_t gated = *stored3.output;
    for (std::uint32_t j = 0; j < 8; ++j) { loop.b_rank_scales[gated].push_back(0.5F + 0.125F * static_cast<float>(j)); }
    const std::vector<std::uint32_t> layer_of{0, 1, 2, 3, 3, 3};
    const LoraBinding merged = merge_lora(loop, user, layer_of);

    require(merged.layers.size() == 6, "one layer a visit");
    // Layer 0: the update's up_proj alone (its own factors) and the adapter's gate_proj alone (its own scale).
    const LoraLayer& v0 = merged.layers[0];
    require(v0.up && v0.gate && !v0.down, "visit 0's projections");
    require(merged.read_a(*v0.up) == loop.read_a(*loop.layers[0].up) &&
                merged.read_b(*v0.up) == loop.read_b(*loop.layers[0].up),
            "an update alone keeps its factors");
    require(merged.module(*v0.gate).scale == user.module(*user.layers[0].gate).scale &&
                merged.read_a(*v0.gate) == user.read_a(*user.layers[0].gate) &&
                merged.read_b(*v0.gate) == user.read_b(*user.layers[0].gate),
            "the adapter alone keeps its factors and scale");
    // Visit 3 (layer 3's pass 0): the adapter's o_proj alone, no update.
    require(merged.layers[3].output && !merged.layers[3].down &&
                merged.read_b(*merged.layers[3].output) == user.read_b(*user.layers[3].output),
            "pass 0 takes the adapter alone");
    // Visits 4 and 5: o_proj merged (update rows 0-7, zeros 8-15, adapter rows 16-23; scale the update's 2, the
    // adapter's B times 1.5 / 2), down_proj the update alone.
    for (const std::size_t v : {std::size_t{4}, std::size_t{5}}) {
        const LoraLayer& visit = merged.layers[v];
        require(visit.output && visit.down, "visit " + std::to_string(v) + "'s projections");
        const auto& m = merged.module(*visit.output);
        require(m.rank == 24 && m.scale == 2.0F && m.in == 1024 && m.out == 1024, "merged o_proj geometry");
        const std::vector<float> a = merged.read_a(*visit.output), b = merged.read_b(*visit.output);
        const std::vector<float> la = loop.read_a(gated), lb = loop.read_b(gated);
        const std::vector<float> ua = user.read_a(*user.layers[3].output), ub = user.read_b(*user.layers[3].output);
        for (std::size_t i = 0; i < 8 * 1024; ++i) { require(a[i] == la[i], "merged A: the update's rows"); }
        for (std::size_t i = 8 * 1024; i < 16 * 1024; ++i) { require(a[i] == 0.0F, "merged A: the padding rows"); }
        for (std::size_t i = 0; i < 8 * 1024; ++i) { require(a[16 * 1024 + i] == ua[i], "merged A: the adapter's rows"); }
        for (std::size_t row = 0; row < 1024; ++row) {
            for (std::size_t j = 0; j < 8; ++j) {
                require(b[row * 24 + j] == lb[row * 8 + j], "merged B: the update's gated columns, bit for bit");
            }
            for (std::size_t j = 8; j < 16; ++j) { require(b[row * 24 + j] == 0.0F, "merged B: the padding columns"); }
            for (std::size_t j = 0; j < 8; ++j) {
                require(b[row * 24 + 16 + j] == ub[row * 8 + j] * 0.75F, "merged B: the adapter's columns times 1.5/2");
            }
        }
        require(merged.read_b(*visit.down) == loop.read_b(*stored3.down), "down_proj: the update alone");
    }
    require(merged.padded_rank == 32, "the merged rank (24) pads to 32");
    // A gated adapter joined with the --lora one (models/lora_pair.h): rank 8 on layer 3's o_proj, which all three adapt, and on layer 0's up_proj and down_proj. The
    // ranks that every request runs stand first and are those of the update and the --lora adapter without it.
    sw::TempDir gated_dir("lora_merge_gated");
    write_adapter(gated_dir.path, {{kL3 + "self_attn.o_proj", 1024, 1024}, {kL0 + "mlp.up_proj", 1024, 2048}, {kL0 + "mlp.down_proj", 2048, 1024}}, 4, 202);
    const auto open  = [&](const sw::TempDir& dir) { return std::make_shared<const artifact::PeftLoraAdapter>(dir.path, lora_parts(text)); };
    const LoraBinding pair = merge_lora(loop, bind_lora(models::join_adapters(open(user_dir), open(gated_dir), models::lora_module_key), text), layer_of);
    const auto ranks = [&](const std::optional<std::size_t>& m, std::uint32_t rank, std::uint32_t always) { return m && pair.module(*m).rank == rank && pair.module(*m).always == always; };
    require(ranks(pair.layers[0].up, 24, 16) && ranks(pair.layers[0].gate, 8, 8) && ranks(pair.layers[0].down, 8, 0), "visit 0: the update, the --lora adapter and the gated one, apart and joined");
    require(ranks(pair.layers[3].output, 16, 8) && !pair.layers[3].down, "pass 0: the two adapters without an update");
    require(ranks(pair.layers[4].output, 32, 24) && ranks(pair.layers[4].down, 8, 8), "a later pass: the update, the --lora adapter, then the gated one");
    // As a site stores them: visit 0's gate/up site has a split of 16 (up_proj's update), so gate_proj, which the update leaves alone, has its --lora rows at 16 to 23.
    const auto stored = [&](const std::optional<std::size_t>& m, std::uint32_t split) { return site_always_ranks(pair, *m, split); };
    require(stored(pair.layers[0].gate, 16) == 24 && stored(pair.layers[0].up, 16) == 16, "visit 0's gate/up site: gate_proj's --lora rows after the split, up_proj's update alone");
    require(stored(pair.layers[0].down, 0) == 0 && stored(pair.layers[3].output, 0) == 8, "sites without an update: the module's own numbering");
    require(stored(pair.layers[4].output, 16) == 24 && stored(pair.layers[4].down, 0) == 8, "a later pass: the update and the --lora adapter, the update alone");
    for (const std::size_t v : {std::size_t{3}, std::size_t{4}, std::size_t{5}}) {
        const std::size_t one = *merged.layers[v].output, both = *pair.layers[v].output, r = merged.module(one).rank, wide = pair.module(both).rank;
        const std::vector<float> a = merged.read_a(one), b = merged.read_b(one), pa = pair.read_a(both), pb = pair.read_b(both);
        bool same = pair.module(both).scale == merged.module(one).scale && std::equal(a.begin(), a.end(), pa.begin());
        for (std::size_t row = 0; row < 1024; ++row) { same = same && std::equal(b.begin() + static_cast<std::ptrdiff_t>(row * r), b.begin() + static_cast<std::ptrdiff_t>((row + 1) * r), pb.begin() + static_cast<std::ptrdiff_t>(row * wide)); }
        require(same, "visit " + std::to_string(v) + ": the first ranks are those without the gated adapter");
    }
    // A merged rank past 128: the update's 16 plus an adapter of rank 120.
    sw::TempDir wide_dir("lora_merge_wide");
    write_adapter(wide_dir.path, {{kL3 + "self_attn.o_proj", 1024, 1024, 120}});
    const LoraBinding wide = bind_lora(wide_dir.path, text);
    rejects([&] { (void)merge_lora(loop, wide, layer_of); }, "takes rank 136", "merged rank above 128");
}

} // namespace

int main(int argc, char** argv) {
    try {
        conditional_targets();
        for (int i = 1; i < argc; ++i) { check_27b(argv[i]); }
        binds_every_projection();
        binds_gdn_projections();
        refuses();
        binds_wide_ranks();
        merges_with_loop_updates();
    } catch (const std::exception& error) {
        std::cerr << "lora binding test: " << error.what() << '\n';
        return 1;
    }
    return 0;
}
