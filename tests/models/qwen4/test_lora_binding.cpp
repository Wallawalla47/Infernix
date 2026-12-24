// --lora on Qwen4-35B-A3B (models/qwen4/lora.h): a PEFT adapter's modules bound to the text configuration (host only,
// synthetic adapters on a small Qwen4MoeForCausalLM geometry).
//
// The module paths are transformers' Qwen3.5-MoE ones ("model.language_model.layers.N" and the text-only
// "model.layers.N"). Each leaf maps to its projection with its shapes: the Gated DeltaNet layers' in_proj_qkv,
// in_proj_z, in_proj_a, in_proj_b and out_proj, the attention layers' q_proj, k_proj, v_proj, indexer.index_qk_proj and
// o_proj, and the shared expert's gate_proj, up_proj, down_proj and shared_expert_gate. q_proj's lora_B rows go from
// the per-head [query | gate] order to the converter's query and gate parents (tools/convert/qwen4.py qsa_attention).
// The router's rows stand before the score's in the shared expert's input site; the routed experts bind apart (models/expert_lora_bank.h).
// Everything else is refused by name: a shared expert bank's
// modules, the embeddings and head, a layer past the model, a mixer of the other kind, a wrong shape, a module twice,
// a rank above 128.

#include "artifact/safetensors_writer.h"
#include "artifact/schema.h"
#include "models/qwen4/lora.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <cstdint>
#include <functional>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using namespace infernix;
using namespace infernix::models::qwen4;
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

// H 8; attention 2 heads of 2 with one KV head (q_proj [8 -> 8], k/v [8 -> 2], o_proj [4 -> 8]); the indexer 2 heads of
// 2 (index_qk_proj [8 -> 6]); GDN one key head of 2 and two value heads of 2 (in_proj_qkv [8 -> 8], z [8 -> 4], a/b
// [8 -> 2], out_proj [4 -> 8]); the shared expert 4 wide. Layers 0-2 Gated DeltaNet, layer 3 attention.
TextConfig text_config() {
    TextConfig text;
    text.architecture_name       = "Qwen4MoeForCausalLM";
    text.hidden_size             = 8;
    text.vocab_size              = 5000;
    text.num_hidden_layers       = 4;
    text.attention.heads         = 2;
    text.attention.kv_heads      = 1;
    text.attention.head_dim      = 2;
    text.qsa.index_heads         = 2;
    text.qsa.index_head_dim      = 2;
    text.gdn.key_heads           = 1;
    text.gdn.key_head_dim        = 2;
    text.gdn.value_heads         = 2;
    text.gdn.value_head_dim      = 2;
    text.hc                      = {.streams = 4, .rank = 4};
    text.ple.layer               = 1;
    text.ple.embed_dim           = 8;
    text.moe.experts             = 6;
    text.moe.intermediate        = 4;
    text.moe.shared_intermediate = 4;
    text.layer_types             = {MixerKind::Gdn, MixerKind::Gdn, MixerKind::Gdn, MixerKind::Attention};
    return text;
}

struct Module {
    std::string path;
    std::uint64_t in, out;
    std::uint32_t rank = 8;
};

void write_adapter(const std::filesystem::path& dir, const std::vector<Module>& modules) {
    std::vector<sw::TensorSpec> tensors;
    Json ranks = Json::object();
    int seed   = 1;
    for (const Module& m : modules) {
        tensors.push_back({"base_model.model." + m.path + ".lora_A.weight", "F32", {m.rank, m.in},
                           sw::pattern(m.rank * m.in, seed++)});
        tensors.push_back({"base_model.model." + m.path + ".lora_B.weight", "F32", {m.out, m.rank},
                           sw::pattern(m.out * m.rank, seed++)});
        if (m.rank != 8) { ranks[m.path] = m.rank; }
    }
    sw::write(dir / "adapter_model.safetensors", tensors);
    sw::write_json(dir / "adapter_config.json",
                   {{"peft_type", "LORA"}, {"r", 8}, {"lora_alpha", 16}, {"rank_pattern", ranks}, {"bias", "none"}});
}

const std::string kGdn  = "model.language_model.layers.1.";
const std::string kAttn = "model.language_model.layers.3.";
const std::string kText = "model.layers.0."; // the text-only export's path

std::uint64_t aligned(std::uint64_t bytes) { return (bytes + 255) / 256 * 256; }

void conditional_writers() {
    sw::TempDir dir("qwen4_conditional");
    std::vector<Module> modules{{kGdn + "linear_attn.out_proj", 4, 8, 2},
                                {kAttn + "self_attn.o_proj", 4, 8, 2},
                                {kGdn + "mlp.shared_expert.down_proj", 4, 8, 2}};
    write_adapter(dir.path, modules);
    auto flash = text_config();
    flash.architecture_name = "Qwen4ExpForCausalLM";
    const auto binding = bind_lora(dir.path, flash);
    require(binding.layers.size() == flash.num_hidden_layers, "Flash-Next conditional adapter");
    // The shared expert's down_proj: Qwen4-35B-A3B's 512 inputs, Flash-Next's 640 (padded to the shrink's next chunk), not a width off its 16-value steps.
    for (const std::uint32_t width : {512U, 640U}) {
        flash.moe.shared_intermediate = width;
        require_lora_widths(binding, flash);
    }
    flash.moe.shared_intermediate = 650;
    rejects([&] { require_lora_widths(binding, flash); }, "down_proj", "a shared down of 650 inputs");
    LoraBinding without = binding;
    for (auto& layer : without.layers) { layer.shared_down.reset(); }
    require_lora_widths(without, flash);
}

void binds_every_projection() {
    TextConfig text = text_config();
    sw::TempDir dir("qwen4_lora");
    const std::vector<Module> modules = {{kGdn + "linear_attn.in_proj_qkv", 8, 8},
                                         {kGdn + "linear_attn.in_proj_z", 8, 4},
                                         {kGdn + "linear_attn.in_proj_a", 8, 2},
                                         {kGdn + "linear_attn.in_proj_b", 8, 2},
                                         {kGdn + "linear_attn.out_proj", 4, 8, 6},
                                         {kAttn + "self_attn.q_proj", 8, 8},
                                         {kAttn + "self_attn.k_proj", 8, 2, 16},
                                         {kAttn + "self_attn.v_proj", 8, 2},
                                         {kAttn + "self_attn.indexer.index_qk_proj", 8, 6},
                                         {kAttn + "self_attn.o_proj", 4, 8},
                                         {kAttn + "mlp.shared_expert.gate_proj", 8, 4},
                                         {kAttn + "mlp.shared_expert.up_proj", 8, 4},
                                         {kAttn + "mlp.shared_expert.down_proj", 4, 8},
                                         {kAttn + "mlp.shared_expert_gate", 8, 1, 3},
                                         {kText + "linear_attn.in_proj_qkv", 8, 8}};
    write_adapter(dir.path, modules);
    const LoraBinding b = bind_lora(dir.path, text);
    require(b.layers.size() == 4, "one LoraLayer a stored layer");
    const LoraLayer& g = b.layers[1];
    require(g.gdn_qkv && g.gdn_z && g.gdn_a && g.gdn_b && g.gdn_out && !g.query && !g.shared_gate,
            "the GDN layer's modules");
    require(b.module(*g.gdn_b).module == kGdn + "linear_attn.in_proj_b", "in_proj_b placed");
    require(b.module(*g.gdn_out).module == kGdn + "linear_attn.out_proj", "out_proj placed");
    const LoraLayer& a = b.layers[3];
    require(a.query && a.key && a.value && a.index_qk && a.output && !a.gdn_qkv, "the attention layer's modules");
    require(b.module(*a.index_qk).module == kAttn + "self_attn.indexer.index_qk_proj", "index_qk_proj placed");
    require(a.shared_gate && a.shared_up && a.shared_down && a.shared_score, "the shared expert's modules");
    require(b.module(*a.shared_score).module == kAttn + "mlp.shared_expert_gate", "shared_expert_gate placed");
    require(b.layers[0].gdn_qkv && !b.layers[0].gdn_z, "the text-only path");
    require(!b.layers[2].any(), "an unadapted layer");
    require(b.max_rank == 16, "the largest rank");
    require(b.source() == dir.path, "the adapter's directory");
    const std::string described = b.describe();
    require(described.find("15 modules in 3 of 4 layers") != std::string::npos &&
                described.find("in_proj_qkv x2") != std::string::npos &&
                described.find("rank 3-16") != std::string::npos,
            "the description: " + described);
    // The fast routes: each site (the modules that read one input) as its stacked A [modules x R, in rounded up to 256] and, for each
    // parent projection a module of it adapts, B [the parent's rows, R] in BF16 (its modules' rows in order, each
    // rounded up to 16, zero where the adapter leaves a module out), R the site's largest rank padded to 16. The
    // lossless route: each module's A as three BF16 planes [rank padded to 4, 3 in] (ranks 3 and 6 pad to 4 and 8) and
    // B [out, padded rank] in FP32.
    struct Part {
        int module;         // -1: left out
        std::uint64_t rows; // 0: the module's out rounded up to 16
    };
    using Parent = std::vector<Part>;
    // The geometry's parents are 16 rows a module: in_proj_qkv's 8 channels, z's 4, a's and b's 2, q_proj's 8,
    // k_proj's and v_proj's 2, index_qk_proj's 6, the shared expert's 4 a half.
    const std::vector<std::vector<Parent>> sites = {
        {{{14, 16}, {-1, 16}}},                // layer 0: in_proj_qkv (its parent: z's rows too)
        {{{0, 16}, {1, 16}}, {{2, 16}, {3, 16}}}, // layer 1: in_proj_qkv and z, a and b: the layer's input
        {{{4, 0}}},                            // out_proj
        {{{5, 16}, {6, 16}, {7, 16}, {8, 16}}}, // layer 3: q_proj, k_proj, v_proj and index_qk_proj
        {{{9, 0}}},                            // o_proj
        {{{10, 16}, {11, 16}}, {{13, 0}}},     // the shared expert's gate_proj and up_proj, and shared_expert_gate
        {{{12, 0}}}};                          // the shared expert's down_proj
    std::uint64_t fast = 0, lossless = 0;
    for (const std::vector<Parent>& site : sites) {
        std::uint64_t R = 0, count = 0, in = 0;
        for (const Parent& parent : site) {
            for (const Part& part : parent) {
                if (part.module < 0) { continue; }
                const Module& m = modules[static_cast<std::size_t>(part.module)];
                R               = std::max<std::uint64_t>(R, (m.rank + 15) / 16 * 16);
                in              = (m.in + 255) / 256 * 256;
                ++count;
            }
        }
        fast += aligned(count * R * in * 2);
        for (const Parent& parent : site) {
            std::uint64_t rows = 0;
            for (const Part& part : parent) {
                rows += part.rows != 0 ? part.rows : (modules[static_cast<std::size_t>(part.module)].out + 15) / 16 * 16;
            }
            fast += aligned(rows * R * 2);
        }
    }
    for (const Module& m : modules) {
        const std::uint64_t r = (m.rank + 3) / 4 * 4;
        lossless += aligned(r * 3 * m.in * 2) + aligned(m.out * r * 4);
    }
    require(b.device_bytes() == fast, "the device bytes: " + std::to_string(b.device_bytes()) + " vs " +
                                          std::to_string(fast));
    const std::vector<LoraSiteLayout> layout = b.site_layout();
    require(layout.size() == sites.size() && layout[1].kind == LoraSiteKind::GdnInput && layout[1].modules.size() == 4 &&
                layout[3].kind == LoraSiteKind::AttentionInput && layout[3].modules.size() == 4 &&
                layout[5].kind == LoraSiteKind::SharedInput && layout[5].modules.size() == 3 &&
                layout[6].kind == LoraSiteKind::SharedDown && layout[3].rank == 16 &&
                layout[1].parent_rows == std::vector<std::uint32_t>{0, 16, 0, 16} &&
                layout[5].parent_rows == std::vector<std::uint32_t>{0, 16, 0},
            "the sites");
    text.lossless             = true;
    const LoraBinding exact   = bind_lora(dir.path, text);
    require(exact.lossless && exact.device_bytes() == lossless, "the lossless route's device bytes");
}

// q_proj's lora_B [2 heads x (2 query rows, 2 gate rows), rank 2], rows numbered: head h's query row j is HF row
// 4h + j, its gate row j is 4h + 2 + j. The converter's parents: every head's query rows, then every head's gate rows.
void reorders_query_rows() {
    std::vector<float> b;
    for (int row = 0; row < 8; ++row) {
        for (int r = 0; r < 2; ++r) { b.push_back(static_cast<float>(10 * row + r)); }
    }
    const std::vector<float> got = lora_query_rows(b, 2, 2, 2);
    const int order[]            = {0, 1, 4, 5, 2, 3, 6, 7}; // query h0, query h1, gate h0, gate h1
    for (int row = 0; row < 8; ++row) {
        for (int r = 0; r < 2; ++r) {
            require(got[static_cast<std::size_t>(row * 2 + r)] == static_cast<float>(10 * order[row] + r),
                    "q_proj's B row " + std::to_string(row) + " comes from HF row " + std::to_string(order[row]));
        }
    }
}

void refuses(const std::string& label, const TextConfig& text, const std::vector<Module>& modules,
             const std::string& needle) {
    sw::TempDir dir("qwen4_lora_refused");
    write_adapter(dir.path, modules);
    rejects([&] { (void)bind_lora(dir.path, text); }, needle, label);
}

void binds_a_mixture() {
    const TextConfig text = text_config();
    sw::TempDir dir("qwen4_lora_mixture");
    write_adapter(dir.path, {{kAttn + "mlp.gate", 8, 6, 3}, {kAttn + "mlp.shared_expert_gate", 8, 1}, {kGdn + "mlp.shared_expert_gate", 8, 1},
                             {kAttn + "mlp.experts.0.gate_proj", 8, 4}, {kAttn + "mlp.experts.5.down_proj", 4, 8}});
    const LoraBinding binding = bind_lora(dir.path, text);
    require(binding.layers[3].router && binding.layers[3].shared_score && !binding.layers[1].router, "the router binds");
    require(binding.experts && binding.experts->adapts(3) && !binding.experts->adapts(1) && binding.experts->host(3)->gate.b != nullptr && binding.experts->host(3)->up.b == nullptr &&
                binding.experts->host(3)->down(),
            "the routed experts bind");
    std::uint64_t bytes = 0;
    const auto sites    = binding.site_layout(&bytes);
    require(binding.device_bytes() == bytes + binding.experts->bytes(), "the experts' factors are counted");
    require(sites.size() == 2 && sites[0].parent_rows == std::vector<std::uint32_t>{0} && sites[1].parent_rows == std::vector<std::uint32_t>{0, 16},
            "the score's row follows the router's sixteen, and stands alone without a router");
    TextConfig exact = text;
    exact.lossless   = true;
    rejects([&] { (void)bind_lora(dir.path, exact); }, "experts", "the lossless route takes no routed experts");
    sw::TempDir router("qwen4_lora_router");
    write_adapter(router.path, {{kAttn + "mlp.gate", 8, 6}});
    rejects([&] { (void)bind_lora(router.path, exact); }, "router", "the lossless route takes no router");
}

void refuses_the_rest() {
    const TextConfig text = text_config();
    refuses("another model's experts", text, {{kAttn + "mlp.experts.0.gate_proj", 16, 4}}, "experts");
    refuses("another MLP module", text, {{kAttn + "mlp.gate_proj", 8, 4}}, "MLP module");
    TextConfig bank        = text;
    bank.moe.shared_bank   = true;
    {
        // A shared expert in the experts' bank takes its terms with theirs; a loop adapter's dense visits need them as the dense projections' too.
        const sw::TempDir dir("qwen4_lora_shared_bank");
        write_adapter(dir.path, {{kAttn + "mlp.shared_expert.up_proj", 8, 4}, {kAttn + "mlp.shared_expert.down_proj", 4, 8}});
        const LoraBinding b = bind_lora(dir.path, bank), looped = bind_lora(dir.path, bank, true);
        require(b.experts && b.experts->shared() && b.experts->gate_up() && b.experts->down() && b.experts->host(3) == nullptr && b.device_bytes() == b.experts->bytes() &&
                    b.describe().find("shared expert of 1 layers (up x1, down x1)") != std::string::npos,
                "a shared expert bank binds with the experts: " + b.describe());
        require(!b.layers[3].shared_up && looped.layers[3].shared_up && looped.layers[3].shared_down && looped.experts && looped.experts->shared(), "a loop's visits take both forms");
        bank.lossless = true;
        rejects([&] { (void)bind_lora(dir.path, bank); }, "expert bank", "the lossless route takes no terms on a shared expert bank");
    }
    {
        // The hyper-connections, the per-layer embeddings and the final mix, by their shapes in this configuration.
        const std::uint64_t W = text.residual_width(), R = text.hc.rank, S = text.hc.streams;
        const std::string ple = "model.language_model.layers." + std::to_string(text.ple.layer) + ".ple.";
        sw::TempDir dir("qwen4_lora_mixes");
        write_adapter(dir.path, {{kAttn + "attn_hyper_connection.input_mix_weight_down", W, R}, {kAttn + "attn_hyper_connection.block_inject_weight", W, S},
                                 {kAttn + "mlp_hyper_connection.input_mix_weight_up", R, W}, {"model.language_model.hyper_connection_mixer.input_mix_weight_up", R, W},
                                 {ple + "key_proj", text.ple.embed_dim, W}, {ple + "value_proj", text.ple.embed_dim, text.hidden_size}});
        const LoraBinding b = bind_lora(dir.path, text);
        std::uint64_t bytes = 0;
        const auto sites    = b.site_layout(&bytes);
        require(b.rewrites() && b.final_mixer.up && !b.final_mixer.down && b.layers[text.ple.layer].ple_key && b.layers[text.ple.layer].ple_value, "the mixes and the embeddings' projections bind");
        require(sites.size() == 1 && sites[0].kind == LoraSiteKind::Ple && sites[0].modules.size() == 2 && bytes == b.device_bytes(), "the merged modules are no site");
        require(b.describe().find("hyper-connection down x1") != std::string::npos && b.describe().find("PLE key_proj x1") != std::string::npos, "the description: " + b.describe());
        TextConfig exact = text;
        exact.lossless   = true;
        rejects([&] { (void)bind_lora(dir.path, exact); }, "--lossless does not adapt", "the lossless route takes no mix");
    }
    refuses("another mix", text, {{kAttn + "attn_hyper_connection.input_mix_weight_down", text.hidden_size, text.hc.rank}}, "another base model");
    refuses("the mixer's injection", text, {{"model.language_model.hyper_connection_mixer.block_inject_weight", text.residual_width(), text.hc.streams}}, "hyper_connection_mixer");
    refuses("an embedding adapted as a projection", text, {{"model.language_model.embed_tokens", 8, 5000}}, "embed_tokens");
    refuses("another model's head", text, {{"lm_head", 8, 16}}, "lm_head");
    {
        sw::TempDir dir("qwen4_lora_head");
        write_adapter(dir.path, {{"lm_head", 8, 5000}});
        const LoraBinding b = bind_lora(dir.path, text);
        require(b.tokens && b.tokens->adapts_head() && !b.tokens->adapts_embedding() && b.describe().find("output head") != std::string::npos, "the output head binds: " + b.describe());
        TextConfig exact = text;
        exact.lossless   = true;
        rejects([&] { (void)bind_lora(dir.path, exact); }, "lm_head", "the lossless route takes no head");
    }
    refuses("a layer past the model", text, {{"model.language_model.layers.4.self_attn.k_proj", 8, 2}},
            "this model has 4 layers");
    refuses("a layer past 64 bits", text, {{"model.language_model.layers.99999999999999999999.self_attn.k_proj", 8, 2}},
            "in layer 99999999999999999999, but this model has 4 layers");
    refuses("attention on a GDN layer", text, {{kGdn + "self_attn.k_proj", 8, 2}}, "linear-attention");
    refuses("GDN on an attention layer", text, {{kAttn + "linear_attn.in_proj_z", 8, 4}}, "full-attention");
    refuses("a wrong shape", text, {{kAttn + "self_attn.k_proj", 8, 4}}, "maps [8] to [4]");
    refuses("a module twice", text,
            {{kAttn + "self_attn.k_proj", 8, 2}, {"model.layers.3.self_attn.k_proj", 8, 2}}, "twice");
    refuses("an unknown attention leaf", text, {{kAttn + "self_attn.q_norm", 2, 2}}, "attention module");
    refuses("rank 129", text, {{kAttn + "self_attn.k_proj", 8, 2, 129}}, "up to rank 128");
}

} // namespace

int main(int argc, char** argv) {
    try {
        // Optional real output-only adapters on the 35B-A3B text geometry.
        for (int i = 1; i < argc; ++i) {
            auto text = text_config();
            text.hidden_size = 2048;
            text.num_hidden_layers = 40;
            text.attention.heads = 16;
            text.attention.kv_heads = 2;
            text.attention.head_dim = 256;
            text.gdn.value_heads = 32;
            text.gdn.value_head_dim = 128;
            text.moe.shared_intermediate = 512;
            text.layer_types.clear();
            for (int l = 0; l < 40; ++l) {
                text.layer_types.push_back(l % 4 == 3 ? MixerKind::Attention : MixerKind::Gdn);
            }
            const auto binding = bind_lora(argv[i], text);
            std::cout << binding.describe() << " (" << binding.device_bytes() << " bytes)\n";
        }
        conditional_writers();
        binds_every_projection();
        reorders_query_rows();
        binds_a_mixture();
        refuses_the_rest();
    } catch (const std::exception& error) {
        std::cerr << "FAIL: " << error.what() << "\n";
        return 1;
    }
    std::cout << "qwen4 lora binding: ok\n";
    return 0;
}
