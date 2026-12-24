// Synthetic PEFT files exercise every Nano projection, including
// packed and split outputs, without a trained adapter dependency.
#include "artifact/safetensors_writer.h"
#include "infernix/engine.h"
#include "models/mistral5/load/trunk.h"

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <stdexcept>
#include <string_view>
#include <vector>

namespace {
using namespace infernix;
using namespace infernix::models::mistral5;
namespace sw = infernix::test::safetensors_writer;
namespace fs = std::filesystem;

void check(bool ok, const char* message) {
    if (!ok) { throw std::runtime_error(message); }
}

struct Module {
    std::string name;
    unsigned in, out, rank = 4;
};

void write(const fs::path& dir, const std::vector<Module>& modules, bool zero = false) {
    std::vector<sw::TensorSpec> tensors;
    nlohmann::json ranks = nlohmann::json::object();
    for (const auto& m : modules) {
        const auto base = "base_model.model." + m.name;
        ranks[m.name] = m.rank;
        std::vector<float> a(m.in * m.rank), b(m.out * m.rank);
        for (unsigned r = 0; r < m.rank; ++r) { a[r * m.in + r] = .5F; }
        for (unsigned j = 0; j < m.out; ++j) {
            b[j * m.rank + j % m.rank] = zero ? 0.F : .25F;
        }
        tensors.push_back({base + ".lora_A.weight", "F32", {m.rank, m.in}, std::move(a)});
        tensors.push_back({base + ".lora_B.weight", "F32", {m.out, m.rank}, std::move(b)});
    }
    sw::write(dir / "adapter_model.safetensors", tensors);
    sw::write_json(dir / "adapter_config.json", {{"peft_type", "LORA"}, {"r", 4}, {"lora_alpha", 8},
                                                {"rank_pattern", ranks}, {"bias", "none"}});
}

std::vector<Module> factors(int sparse) {
    const std::string g = "layers.0.attention.", m = "layers." + std::to_string(sparse) + ".", s = m + "attention.";
    return {{g + "wq", 3072, 3072}, {g + "wk", 3072, 9216, 8}, {g + "wv", 3072, 4608},
            {g + "wo_gate", 3072, 1536, 2}, {g + "w_decay", 3072, 24}, {g + "w_beta", 3072, 72},
            {g + "wo", 1536, 3072}, {s + "wq", 3072, 4096}, {s + "wk", 3072, 256},
            {s + "wv", 3072, 256}, {s + "wo", 4096, 3072}, {s + "indexer.wq_b", 3072, 512},
            {s + "indexer.wk", 3072, 128}, {s + "indexer.weights_proj", 3072, 4},
            {m + "shared_experts.w1", 3072, 4096}, {m + "shared_experts.w2", 4096, 3072},
            {m + "routed_expert_down_proj", 3072, 768}, {m + "routed_expert_up_proj", 768, 3072}};
}

void terms(const LoraGroup& group, int k, std::initializer_list<std::pair<int,int>> segments,
           bool exact, bool split = false) {
    constexpr int columns = 9;
    int n = 0;
    for (const auto& segment : segments) { n += segment.first; }
    const int head = split ? 16896 : n;
    std::vector<std::uint16_t> input(k * columns);
    const auto bf = [](float x) { return static_cast<std::uint16_t>(std::bit_cast<std::uint32_t>(x) >> 16); };
    for (int col = 0; col < columns; ++col) {
        for (int j = 0; j < k; ++j) { input[col * k + j] = bf(float(col + j % 128 + 1)); }
    }
    DeviceBuffer x(input.size() * 2), y(n * columns * 2);
    x.copy_from_host(input.data(), x.bytes);
    y.fill();
    Tensor source(x.p, DType::BF16, {k, columns}), target(y.p, DType::BF16, {head, columns}), gate;
    if (split) {
        gate = Tensor(static_cast<std::uint16_t*>(y.p) + head * columns, DType::BF16, {n - head, columns});
    }
    check(group.count && group.k == k, "missing adapter site");
    WorkspaceArena scratch(lora_workspace_bytes(group, columns, exact));
    add_lora(group, source, target, exact, scratch, nullptr, split ? &gate : nullptr);
    std::vector<std::uint16_t> result(n * columns);
    y.copy_to_host(result.data(), y.bytes);
    int first = 0;
    for (auto [rows, rank] : segments) {
        for (int col = 0; col < columns; ++col) {
            for (int j = 0; j < rows; ++j) {
                const int index = first < head ? col * head + first + j : head * columns + col * rows + j;
                // Power-of-two factors. Each B row selects one A row,
                // which reads one feature. All intermediate values exact.
                const double value = (col + j % rank + 1) * .5 * .25 * (8. / rank);
                check(result[index] == bf(static_cast<float>(value)), "wrong adapter value, row or scale");
            }
        }
        first += rows;
    }
}

void projections() {
    TextConfig cfg;
    cfg.blocks = pattern_blocks("M-*E");
    std::vector<LayerBinding> layers(2);
    layers[1].mixer = SparseMqaBinding{};
    sw::TempDir dir("nano_lora");
    auto modules = factors(2);
    modules.push_back({"layers.1.ffn.ffn.w1", 3072, 12288});
    modules.push_back({"layers.1.ffn.ffn.w2", 12288, 3072, 128});
    write(dir.path, modules);
    for (bool exact : {false, true}) {
        const auto plan = bind_lora(cfg, layers, dir.path, exact);
        auto p = prepare_lora(plan, 2, true);
        check(p.factors.bytes == plan.bytes, "LoRA factor charge");
        const auto& a = p.layers[0];
        const auto& b = p.layers[1];
        terms(a.input, 3072, {{3072,4}, {9216,8}, {4608,4}, {1536,2}}, exact);
        if (!exact) { terms(a.input, 3072, {{3072,4}, {9216,8}, {4608,4}, {1536,2}}, false, true); }
        terms(a.gates, 3072, {{24,4}, {72,4}}, exact);
        terms(a.output, 1536, {{3072,4}}, exact);
        terms(a.ffn_up, 3072, {{12288,4}}, exact);
        terms(a.ffn_down, 12288, {{3072,128}}, exact);
        terms(b.input, 3072, {{4096,4}, {256,4}, {256,4}}, exact);
        terms(b.output, 4096, {{3072,4}}, exact);
        terms(b.index_query, 3072, {{512,4}}, exact);
        terms(b.index_key, 3072, {{128,4}, {4,4}}, exact);
        terms(b.ffn_up, 3072, {{4096,4}}, exact);
        terms(b.ffn_down, 4096, {{3072,4}}, exact);
        terms(b.latent_down, 3072, {{768,4}}, exact);
        terms(b.latent_up, 768, {{3072,4}}, exact);
        std::printf("LoRA exact=%d verified %zu modules, %zu bytes\n", exact, modules.size(), plan.bytes);
    }
    // The Transformers port's names number blocks (block 1 is this pattern's positions 2 and 3) and fuse the query, key and value rows.
    const std::string g = "model.language_model.layers.0.", s = "model.language_model.layers.1.";
    const std::vector<Module> port = {{g + "self_attn.in_proj_qkv", 3072, 16896, 8}, {g + "self_attn.in_proj_z", 3072, 1536, 2},
                                      {g + "self_attn.in_proj_a", 3072, 24}, {g + "self_attn.in_proj_b", 3072, 72},
                                      {g + "self_attn.out_proj", 1536, 3072}, {g + "mlp.up_proj", 3072, 12288}, {g + "mlp.down_proj", 12288, 3072},
                                      {s + "self_attn.q_proj", 3072, 4096}, {s + "self_attn.k_proj", 3072, 256}, {s + "self_attn.v_proj", 3072, 256},
                                      {s + "self_attn.o_proj", 4096, 3072}, {s + "self_attn.indexer.wq_b", 3072, 512},
                                      {s + "mlp.shared_experts.up_proj", 3072, 4096}, {s + "mlp.shared_experts.down_proj", 4096, 3072},
                                      {s + "mlp.fc1_latent_proj", 3072, 768}, {s + "mlp.fc2_latent_proj", 768, 3072}};
    write(dir.path, port);
    for (bool exact : {false, true}) {
        const auto p  = prepare_lora(bind_lora(cfg, layers, dir.path, exact), 2, true);
        const auto &a = p.layers[0], &b = p.layers[1];
        terms(a.input, 3072, {{16896,8}, {1536,2}}, exact);
        if (!exact) { terms(a.input, 3072, {{16896,8}, {1536,2}}, false, true); }
        terms(a.gates, 3072, {{24,4}, {72,4}}, exact);
        terms(a.output, 1536, {{3072,4}}, exact);
        terms(a.ffn_up, 3072, {{12288,4}}, exact);
        terms(a.ffn_down, 12288, {{3072,4}}, exact);
        terms(b.input, 3072, {{4096,4}, {256,4}, {256,4}}, exact);
        terms(b.output, 4096, {{3072,4}}, exact);
        terms(b.index_query, 3072, {{512,4}}, exact);
        terms(b.ffn_up, 3072, {{4096,4}}, exact);
        terms(b.ffn_down, 4096, {{3072,4}}, exact);
        terms(b.latent_down, 3072, {{768,4}}, exact);
        terms(b.latent_up, 768, {{3072,4}}, exact);
    }
    // One projection adapted twice, a block past the model, and a name of the other mixer.
    for (const std::vector<Module>& wrong : {std::vector<Module>{port[0], {g + "self_attn.q_proj", 3072, 3072}},
                                             std::vector<Module>{port[4], {g + "mixer.o_proj", 1536, 3072}},
                                             std::vector<Module>{{"model.language_model.layers.2.self_attn.q_proj", 3072, 4096}},
                                             std::vector<Module>{{s + "self_attn.in_proj_qkv", 3072, 16896}}}) {
        write(dir.path, wrong);
        bool refused = false;
        try { (void)bind_lora(cfg, layers, dir.path, false); } catch (const std::invalid_argument&) { refused = true; }
        check(refused, "a port's name that does not fit was admitted");
    }
    // The router and the routed experts: the native route's, where w1 is an expert's up projection.
    write(dir.path, {{"layers.2.gate", 3072, 512}, {"layers.2.experts.0.w1", 768, 4096}, {"layers.2.experts.0.w2", 4096, 768}});
    {
        const auto plan = bind_lora(cfg, layers, dir.path, false);
        const auto p = prepare_lora(plan, 2, true);
        const auto& f = p.layers[1].experts;
        check(plan.experts && p.factors.bytes == plan.bytes && !f.gate_rows && f.gate.b == nullptr && f.up.b != nullptr && f.down() && !p.layers[0].experts.present(), "expert factors");
        terms(p.layers[1].router, 3072, {{512,4}}, false);
        bool refused = false;
        try { (void)bind_lora(cfg, layers, dir.path, true); } catch (const std::exception&) { refused = true; }
        check(refused, "the exact route takes no expert terms");
    }
    const Module invalid[] = {{"layers.2.experts.0.w3", 768, 4096}, {"layers.0.gate", 3072, 512},
                              {"layers.1.attention.wq", 3072, 4096}, {"layers.0.attention.wq", 3072, 4096},
                              {"layers.0.attention.wo", 1536, 3072, 129}};
    for (const auto& m : invalid) {
        write(dir.path, {m});
        try { (void)bind_lora(cfg, layers, dir.path, false); }
        catch (const std::exception& e) {
            check(std::string(e.what()).find(m.name) != std::string::npos, "adapter refusal omitted target name");
            continue;
        }
        throw std::runtime_error("invalid adapter admitted");
    }
}

EngineOptions options(const char* path) {
    EngineOptions o;
    o.artifact_path = path;
    o.expert_state_off = true;
    o.max_context = 128;
    o.prefill_chunk = 8;
    // The prompt fast paths are the default with INT8 KV alone.
    o.fast_paths = std::getenv("INFERNIX_TEST_MISTRAL5_FAST") != nullptr;
    o.kv_cache = o.fast_paths ? KvCacheStorage::Int8Group64 : KvCacheStorage::BFloat16;
    o.kv_capacity = KvCapacityPolicy::automatic();
    o.context_cache.enabled = false;
    return o;
}

const std::vector<TokenId> prompt{1, 1200, 596, 34444, 121, 99};

void scoring(const char* path) {
    auto o = options(path);
    o.purpose = EnginePurpose::CausalScoring;
    sw::TempDir dir("nano_score_lora");
    const auto modules = factors(1);
    EngineHost host;
    const auto run = [&](bool reused) {
        const auto plan = Engine::plan(o);
        check(plan.fits, "LoRA plan");
        Engine engine(o, host);
        const bool applied = !o.lora_path.empty();
        const auto bytes = engine.memory_summary().adapter_bytes;
        check((bytes > 0) == applied && bytes == plan.vram.adapter_bytes.value_or(0), "adapter plan and startup");
        check(engine.load_summary().weights_reused == reused, "adapter shelf identity");
        check(engine.load_summary().lora_adapter.empty() != applied, "adapter summary");
        ScoreOptions query;
        query.logits_positions = {0, 2, 4};
        auto result = engine.score_tokens(prompt, 1, query);
        check(result.logits.size() == 3 * 262144 &&
              std::all_of(result.logits.begin(), result.logits.end(), [](auto v) { return std::isfinite(v); }),
              "invalid adapter scores");
        return std::move(result.logits);
    };
    for (int mode = 0; mode < 4; ++mode) {
        o.mistral5_weights = mode == 0 ? Mistral5Weights::Dense8 :
                             mode == 1 || mode == 3 ? Mistral5Weights::Mixed8 : Mistral5Weights::Exact;
        o.lossless = mode >= 2;
        o.reference = mode == 3;
        o.lora_path.clear();
        const auto plain = run(false);
        write(dir.path, modules, true);
        o.lora_path = dir.path;
        check(run(false) == plain, "zero adapter changed scores");
        sw::TempDir live("nano_live_lora");
        write(live.path, modules);
        o.lora_path = live.path / "adapter_model.safetensors";
        const auto changed = run(false);
        check(changed != plain && run(true) == changed, "absent or stale LoRA update");
        if (mode == 1) {
            const auto config = live.path / "adapter_config.json";
            for (const auto& file : {config, o.lora_path}) {
                auto collision = o;
                collision.purpose = EnginePurpose::Generation;
                collision.route_trace_path = file;
                try { (void)Engine::plan(collision); }
                catch (const std::invalid_argument& e) {
                    check(std::string_view(e.what()).find("overlaps the LoRA") != std::string_view::npos,
                          "unexpected collision refusal");
                    continue;
                }
                throw std::runtime_error("trace could overwrite adapter");
            }
            const auto modified = fs::last_write_time(config);
            nlohmann::json value;
            std::ifstream(config) >> value;
            value["lora_alpha"] = 4;
            sw::write_json(config, value);
            fs::last_write_time(config, modified);
            check(run(false) != changed, "file-form adapter ignored config-only change");
        }
        std::printf("PASS LoRA scoring mode %d\n", mode);
    }
}

void generation(const char* path, bool mild) {
    auto o = options(path);
    o.mistral5_weights = Mistral5Weights::Mixed8;
    o.kv_cache = KvCacheStorage::Int8Group64;
    sw::TempDir dir("nano_generation_lora");
    auto modules = factors(5);
    modules.push_back({"layers.1.ffn.ffn.w1", 3072, 12288});
    modules.push_back({"layers.1.ffn.ffn.w2", 12288, 3072});
    write(dir.path, modules);
    o.lora_path = dir.path;
    if (mild) {
        const auto config = dir.path / "adapter_config.json";
        nlohmann::json value;
        std::ifstream(config) >> value;
        value["lora_alpha"] = .03125;
        sw::write_json(config, value);
    }
    RequestOptions request;
    request.stop.include_model_defaults = false;
    request.execution.requested_output_tokens = 28;
    request.execution.sampling.temperature = 0.0F;
    request.output.raw = true;
    std::vector<TokenId> expected;
    auto input = prompt;
    {
        Engine engine(o);
        if (mild) {
            input = engine.tokenize_text("Write a Python function that merges two sorted lists.\n\ndef merge(left, right):\n");
        }
        expected = engine.generate(engine.prepare_tokens(input), request).generated_token_ids;
        check(expected.size() == 28 && engine.memory_summary().adapter_bytes, "adapted prompt");
    }
    o.speculative.backend = SpeculativeBackend::Mtp;
    o.speculative.draft_tokens = 2;
    Engine engine(o);
    const auto result = engine.generate(engine.prepare_tokens(input), request);
    check(result.generated_token_ids == expected && result.speculative.drafted_tokens, "adapted MTP target mismatch");
    std::printf("PASS adapted K2 accepted %llu/%llu\n",
                static_cast<unsigned long long>(result.speculative.accepted_tokens),
                static_cast<unsigned long long>(result.speculative.drafted_tokens));
    if (mild) {
        check(result.speculative.accepted_tokens > 0 &&
              result.speculative.accepted_tokens < result.speculative.drafted_tokens, "missing mixed MTP coverage");
    }
}

} // namespace

int main(int argc, char** argv) {
    try {
        if (argc == 1) { projections(); }
        else if (argc == 2 && std::string_view(argv[1]) == "--slice") {
            const auto* path = std::getenv("INFERNIX_TEST_MISTRAL5_ARTIFACT");
            if (!path || !*path) { return 77; }
            scoring(path);
        } else if (argc == 2 && (std::string_view(argv[1]) == "--full" || std::string_view(argv[1]) == "--mild")) {
            const auto* path = std::getenv("INFERNIX_TEST_MISTRAL5_FULL");
            if (!path || !*path) { return 77; }
            generation(path, std::string_view(argv[1]) == "--mild");
        } else { return 2; }
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "%s\n", e.what());
        return 1;
    }
}
