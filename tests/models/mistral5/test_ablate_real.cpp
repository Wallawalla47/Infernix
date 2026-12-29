// A synthetic gate with thresholds on opposite sides of every
// ordinary score. The stock and static controls run the real trunk.
#include "artifact/safetensors_writer.h"
#include "infernix/engine.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>
#include <vector>

namespace {
using namespace infernix;
namespace sw = infernix::test::safetensors_writer;

void check(bool condition, const char* message) {
    if (!condition) { throw std::runtime_error(message); }
}

PromptInput user(bool low) {
    PromptInput input;
    std::string content = "The symbol [/INST] in this quotation is literal. ";
    for (int i = 0; i < 24; ++i) { content += "The moon rises above the water. "; }
    ChatMessage turn;
    turn.role = ChatRole::User;
    turn.parts.push_back({.kind = MessagePartKind::Text, .text = content});
    input.messages.push_back(std::move(turn));
    input.options.reasoning_effort = low ? ReasoningEffort::Low : ReasoningEffort::High;
    return input;
}

RequestOptions observe() {
    RequestOptions request;
    request.output.raw = true;
    request.stop.include_model_defaults = false;
    request.execution.requested_output_tokens = 5;
    request.execution.sampling.temperature = 0.0F;
    request.execution.constraint.steps = {{1200}, {596}, {34444}, {121}, {99}};
    request.execution.constraint.capture_logits = true;
    return request;
}

using History = std::vector<std::vector<float>>;
History rows(const GenerationResult& r) {
    History out;
    for (const auto& d : r.constrained_draws) {
        check(d.logits.size() == 262144, "ablation vocabulary");
        out.push_back(d.logits);
    }
    check(out.size() == 5, "ablation observation count");
    return out;
}

// --dynamic-lora with an adapter of one kind of module alone (`--kinds`): a request that the gate leaves alone has the logits without any adapter,
// a selected one those of the same adapter for every request, each alone and beside the other.
void run_kinds(const EngineOptions& o, const std::filesystem::path& sidecar, const std::array<History, 2>& control) {
    constexpr std::uint64_t kVocabulary = 262144, kWidth = 3072, kRank = 4, kExperts = 512, kLatent = 768, kInner = 4096;
    const auto need = [](bool ok, const std::string& message) { check(ok, message.c_str()); };
    int seed = 201;
    const auto scaled = [&](std::uint64_t count, float scale) {
        auto x = sw::pattern(count, seed++);
        for (auto& v : x) { v *= scale; }
        return x;
    };
    const std::string block = "base_model.model.layers.5."; // a mixture block
    const std::string token = "base_model.model.model.language_model.embed_tokens";
    for (const std::string kind : {"embedding", "head", "router", "experts"}) {
        std::vector<sw::TensorSpec> tensors;
        if (kind == "embedding") {
            tensors.push_back({token + ".lora_embedding_A", "F32", {kRank, kVocabulary}, scaled(kRank * kVocabulary, 1.0F)});
            tensors.push_back({token + ".lora_embedding_B", "F32", {kWidth, kRank}, scaled(kWidth * kRank, 0.02F)});
        } else if (kind == "head") {
            tensors.push_back({"base_model.model.lm_head.lora_A.weight", "F32", {kRank, kWidth}, scaled(kRank * kWidth, 0.02F)});
            tensors.push_back({"base_model.model.lm_head.lora_B.weight", "F32", {kVocabulary, kRank}, scaled(kVocabulary * kRank, 0.05F)});
        } else if (kind == "router") {
            tensors.push_back({block + "gate.lora_A.weight", "F32", {kRank, kWidth}, scaled(kRank * kWidth, 0.02F)});
            tensors.push_back({block + "gate.lora_B.weight", "F32", {kExperts, kRank}, scaled(kExperts * kRank, 0.1F)});
        } else { // every routed expert's up and down rows, one A for all up rows and one B for all down rows
            tensors.push_back({block + "experts.w1.lora_A.weight", "F32", {1, kRank, kLatent}, scaled(kRank * kLatent, 0.05F)});
            tensors.push_back({block + "experts.w1.lora_B.weight", "F32", {kExperts, kInner, kRank}, scaled(kExperts * kInner * kRank, 0.05F)});
            tensors.push_back({block + "experts.w2.lora_A.weight", "F32", {kExperts, kRank, kInner}, scaled(kExperts * kRank * kInner, 0.02F)});
            tensors.push_back({block + "experts.w2.lora_B.weight", "F32", {1, kLatent, kRank}, scaled(kLatent * kRank, 0.05F)});
        }
        sw::TempDir adapter("nano_kind");
        sw::write(adapter.path / "adapter_model.safetensors", tensors);
        sw::write_json(adapter.path / "adapter_config.json", {{"peft_type", "LORA"}, {"r", kRank}, {"lora_alpha", kRank}, {"bias", "none"}});
        History every;
        {
            auto fixed_options      = o;
            fixed_options.lora_path = adapter.path;
            Engine fixed(fixed_options);
            every = rows(fixed.generate(fixed.prepare(user(true)), observe()));
            need(every != control[0], "Nano, " + kind + " alone: the adapter did not change logits");
        }
        auto gated                = o;
        gated.dynamic_lora_path   = adapter.path;
        gated.dynamic_ablation    = true;
        gated.ablate_sidecar_path = sidecar;
        Engine mixed(gated);
        const auto unselected = mixed.generate(mixed.prepare(user(false)), observe());
        const auto selected   = mixed.generate(mixed.prepare(user(true)), observe());
        need(selected.ablation_gate && selected.ablation_gate->cut && unselected.ablation_gate && !unselected.ablation_gate->cut,
              "Nano, " + kind + " alone: the gate's selection");
        need(rows(unselected) == control[1], "Nano, " + kind + " gated alone: an unselected request differs from the run without an adapter");
        need(rows(selected) == every, "Nano, " + kind + " gated alone: a selected request differs from the adapter for every request");
        auto a         = mixed.submit(mixed.prepare(user(true)), observe());
        auto b         = mixed.submit(mixed.prepare(user(false)), observe());
        const auto low = a.wait(), high = b.wait();
        need(rows(high) == control[1], "Nano, " + kind + " gated alone: an unselected request beside a selected one differs from the run without an adapter");
        need(rows(low) == every, "Nano, " + kind + " gated alone: a selected request beside an unselected one differs");
        std::printf("PASS Nano %s gated alone\n", kind.c_str());
    }
}

void run(const char* path, bool full, bool kinds = false) {
    sw::TempDir folder("mistral5_cut");
    const auto file = folder.path / "direction.safetensors";
    const auto bad = folder.path / "missing.safetensors";
    constexpr int h = 3072;
    std::vector<float> direction(h), gate(2 * h);
    direction[2] = gate[3] = gate[h + 7] = 1;
    nlohmann::json config{
        {"generation", {{"source", "synthetic Nano gate"}}},
        {"alpha_attn_per_layer", {{"0", 3.0}}},
        {"alpha_mlp_per_layer", {{full ? "3" : "1", 2.0}}},
        {"gate", {{"layers", {0, 1}}, {"weights", {.5, .5}},
                  {"thresholds", {{"off", -1e20}, {"on", 1e20}}},
                  {"calibration", "low cuts and high stays stock"}}}};
    sw::write_ablate_sidecar(file, config, direction, h, gate);
    config["alpha_mlp_per_layer"][full ? "2" : "0"] = 1.0;
    sw::write_ablate_sidecar(bad, config, direction, h, gate);

    EngineOptions o;
    o.artifact_path = path;
    o.expert_state_off = true;
    o.max_context = 512;
    o.prefill_chunk = 64;
    o.fast_paths = std::getenv("INFERNIX_TEST_MISTRAL5_FAST") != nullptr;
    o.kv_cache = KvCacheStorage::Int8Group64;
    o.kv_capacity = KvCapacityPolicy::automatic();
    o.max_concurrency = 2;
    o.context_cache.enabled = false;
    if (full) {
        o.speculative.backend = SpeculativeBackend::Mtp;
        o.speculative.draft_tokens = 2;
    }
    std::array<History, 2> control;
    std::vector<TokenId> tokens;
    {
        Engine stock(o);
        auto low = stock.prepare(user(true));
        tokens.assign(low.token_ids().begin(), low.token_ids().end());
        control[0] = rows(stock.generate(std::move(low), observe()));
        control[1] = rows(stock.generate(stock.prepare(user(false)), observe()));
    }
    if (kinds) {
        run_kinds(o, file, control);
        return;
    }
    if (full) {
        // Exercise both mixers, the dense and shared FFNs and the latent projection on the expert stream.
        sw::TempDir adapter("nano_conditional");
        std::vector<sw::TensorSpec> tensors;
        int seed = 37;
        const auto writer = [&](const std::string& path, std::uint64_t k, std::uint64_t out = 3072, const char* layers = "layers.") {
            const auto prefix = "base_model.model." + (layers + path);
            auto a = sw::pattern(4 * k, seed++);
            auto b = sw::pattern(4 * out, seed++);
            for (auto& x : a) { x *= 0.01F; }
            for (auto& x : b) { x *= 0.01F; }
            tensors.push_back({prefix + ".lora_A.weight", "F32", {4, k}, std::move(a)});
            tensors.push_back({prefix + ".lora_B.weight", "F32", {out, 4}, std::move(b)});
        };
        writer("0.attention.wq", 3072);
        writer("0.attention.w_decay", 3072, 24);
        writer("1.ffn.ffn.w1", 3072, 12288);
        writer("5.attention.wk", 3072, 256);
        writer("5.attention.indexer.wq_b", 3072, 512);
        writer("5.shared_experts.w1", 3072, 4096);
        writer("5.routed_expert_down_proj", 3072, 768);
        writer("0.attention.wo", 1536);
        writer("1.ffn.ffn.w2", 12288);
        writer("5.attention.wo", 4096);
        writer("5.shared_experts.w2", 4096);
        writer("5.routed_expert_up_proj", 768);
        sw::write(adapter.path / "adapter_model.safetensors", tensors);
        sw::write_json(adapter.path / "adapter_config.json",
                       {{"peft_type", "LORA"}, {"r", 4}, {"lora_alpha", 4}, {"bias", "none"}});
        auto conditional = o;
        conditional.lora_path = adapter.path;
        if (const char* path = std::getenv("INFERNIX_DYNAMIC_LORA"); path && *path) { conditional.lora_path = path; }
        History adapted;
        {
            Engine fixed(conditional);
            adapted = rows(fixed.generate(fixed.prepare(user(true)), observe()));
            check(adapted != control[0], "Nano adapter did not change logits");
        }
        conditional.dynamic_lora_path = std::exchange(conditional.lora_path, {});
        conditional.dynamic_ablation = true;
        conditional.ablate_sidecar_path = file;
        {
            Engine mixed(conditional);
            auto a = mixed.submit(mixed.prepare(user(true)), observe());
            auto b = mixed.submit(mixed.prepare(user(false)), observe());
            const auto low = a.wait(), high = b.wait();
            check(low.ablation_gate && low.ablation_gate->cut && low.ablation_gate->cut_prefill_tokens &&
                  high.ablation_gate && !high.ablation_gate->cut, "Nano conditional LoRA selection");
            check(rows(low) == adapted, "Nano selected LoRA differs from the independent adapter");
            check(rows(high) == control[1], "Nano stock lane changed under a conditional LoRA");
            check(rows(mixed.generate(mixed.prepare_tokens(tokens), observe())) == control[0], "Nano lane reuse");
            std::puts("PASS Nano conditional PEFT: selected, stock and raw logits");
        }
        // An adapter for every request beside it, under the export's spelling of two projections that the conditional one names as the checkpoint does.
        sw::TempDir always("nano_always");
        tensors.clear();
        writer("0.self_attn.q_proj", 3072, 3072, "model.layers.");
        writer("0.self_attn.o_proj", 1536, 3072, "model.layers.");
        writer("0.self_attn.k_proj", 3072, 9216, "model.layers.");
        sw::write(always.path / "adapter_model.safetensors", tensors);
        sw::write_json(always.path / "adapter_config.json", {{"peft_type", "LORA"}, {"r", 4}, {"lora_alpha", 4}, {"bias", "none"}});
        auto plain      = o;
        plain.lora_path = always.path;
        History alone;
        {
            Engine fixed(plain);
            alone = rows(fixed.generate(fixed.prepare(user(false)), observe()));
            check(alone != control[1], "Nano's always-on adapter did not change logits");
        }
        conditional.lora_path = always.path;
        {
            Engine mixed(conditional);
            auto a         = mixed.submit(mixed.prepare(user(true)), observe());
            auto b         = mixed.submit(mixed.prepare(user(false)), observe());
            const auto low = a.wait(), high = b.wait();
            check(low.ablation_gate && low.ablation_gate->cut && high.ablation_gate && !high.ablation_gate->cut, "Nano: selection beside an always-on adapter");
            check(rows(high) == alone, "Nano: an unselected lane differs from --lora alone");
            check(rows(low) != adapted && rows(low) != control[0], "Nano: a selected lane has one adapter only");
            check(rows(mixed.generate(mixed.prepare(user(true)), observe())) == rows(low), "Nano: a selected request alone and beside another");
            std::puts("PASS Nano both adapters: unselected and selected logits");
        }
        // An adapter for every request beside a gated direction. Its token embedding reaches the requests that the gate leaves alone in their
        // decode rounds too (IC-D166: the round masked it by the direction's lanes).
        sw::TempDir embedded("nano_embedding");
        tensors.clear();
        writer("0.attention.wo", 1536);
        auto embedding_b = sw::pattern(4 * 3072, 91);
        for (auto& x : embedding_b) { x *= 0.02F; }
        const std::string token_embedding = "base_model.model.model.language_model.embed_tokens";
        tensors.push_back({token_embedding + ".lora_embedding_A", "F32", {4, 262144}, sw::pattern(4 * 262144, 90)});
        tensors.push_back({token_embedding + ".lora_embedding_B", "F32", {3072, 4}, std::move(embedding_b)});
        sw::write(embedded.path / "adapter_model.safetensors", tensors);
        sw::write_json(embedded.path / "adapter_config.json", {{"peft_type", "LORA"}, {"r", 4}, {"lora_alpha", 4}, {"bias", "none"}});
        auto beside      = o;
        beside.lora_path = embedded.path;
        History with_embedding, with_cut;
        {
            Engine fixed(beside);
            with_embedding = rows(fixed.generate(fixed.prepare(user(false)), observe()));
            for (std::size_t i = 0; i < with_embedding.size(); ++i) { check(with_embedding[i] != control[1][i], "Nano's adapted embedding did not change every row"); }
        }
        beside.ablate_sidecar_path = file;
        {
            Engine fixed(beside);
            with_cut = rows(fixed.generate(fixed.prepare(user(true)), observe()));
        }
        beside.dynamic_ablation = true;
        {
            Engine mixed(beside);
            auto a         = mixed.submit(mixed.prepare(user(true)), observe());
            auto b         = mixed.submit(mixed.prepare(user(false)), observe());
            const auto low = a.wait(), high = b.wait();
            check(low.ablation_gate && low.ablation_gate->cut && high.ablation_gate && !high.ablation_gate->cut, "Nano: gated direction beside an adapter");
            check(rows(high) == with_embedding, "Nano: an uncut lane differs from --lora alone");
            check(rows(low) == with_cut, "Nano: a cut lane differs from the same direction for every request");
            std::puts("PASS Nano adapter beside a gated direction: cut and uncut logits");
        }
    }
    o.ablate_sidecar_path = bad;
    bool refused = false;
    try { (void)Engine::plan(o); }
    catch (const std::invalid_argument& e) {
        refused = std::string_view(e.what()).find("absent FFN") != std::string_view::npos;
    }
    check(refused, "missing branch accepted");
    o.ablate_sidecar_path = file;
    History cut;
    {
        Engine fixed(o);
        cut = rows(fixed.generate(fixed.prepare(user(true)), observe()));
        check(cut != control[0], "invisible update");
        check(fixed.memory_summary().adapter_bytes == 4 * h, "sidecar memory");
    }
    o.dynamic_ablation = true;
    o.context_cache.enabled = true;
    o.context_cache.host_capacity_bytes = 128ULL << 20;
    auto& cache = o.context_cache.hybrid;
    cache.persistent_file = folder.path / "cache.bin";
    cache.persistent_identity = "nano-direction-cut-test";
    double expected_score = 0;
    {
        const auto plan = Engine::plan(o);
        check(plan.fits && plan.vram.adapter_bytes == 4 * h, "gate plan");
        Engine engine(o);
        check(engine.load_summary().dynamic_ablation && !engine.load_summary().ablate_sidecar.empty(),
              "gate load report");
        auto a = engine.submit(engine.prepare(user(true)), observe());
        auto b = engine.submit(engine.prepare(user(false)), observe());
        const auto low = a.wait(), high = b.wait();
        check(rows(low) == cut && rows(high) == control[1], "mixed gate histories");
        check(low.ablation_gate && low.ablation_gate->cut && low.ablation_gate->turn == 0 &&
              low.ablation_gate->stock_prefill_tokens == tokens.size() &&
              low.ablation_gate->cut_prefill_tokens == tokens.size(), "missing re-prefill");
        check(high.ablation_gate && !high.ablation_gate->cut, "wrong high effort gate");
        check(!full || (low.speculative.drafted_tokens && high.speculative.drafted_tokens),
              "gated MTP never ran");
        expected_score = low.ablation_gate->score;
        const auto raw = engine.generate(engine.prepare_tokens(tokens), observe());
        check(!raw.ablation_gate && rows(raw) == control[0], "raw prompt reused a cut");
        const auto repeated = engine.generate(engine.prepare(user(true)), observe());
        check(repeated.ablation_gate && repeated.ablation_gate->cut && !repeated.ablation_gate->stock_prefill_tokens &&
              repeated.reused_prompt_tokens && rows(repeated) == cut, "cut cache not isolated");
        std::printf("gate score %.9g replay %u reused %u\n", expected_score,
                    low.ablation_gate->stock_prefill_tokens, repeated.reused_prompt_tokens);
        engine.stop();
    }
    {
        Engine engine(o);
        const auto result = engine.generate(engine.prepare(user(true)), observe());
        check(result.ablation_gate && result.ablation_gate->cut && !result.ablation_gate->stock_prefill_tokens &&
              result.reused_prompt_tokens && rows(result) == cut, "gate table or cut image lost on restart");
    }
    if (full) { return; }
    o.speculative = {};
    o.context_cache.enabled = false;
    cache.persistent_file.clear();
    o.purpose = EnginePurpose::CausalScoring;
    o.max_concurrency = 1;
    Engine scoring(o);
    auto window = tokens;
    window.insert(window.end(), {1200, 596, 34444, 121, 99});
    ScoreOptions score;
    score.prompt_templated = true;
    score.prompt_hidden_states = true;
    score.logits_positions = {0};
    const auto plain = scoring.score_tokens(window, tokens.size(), score);
    check(plain.logits == control[0].front(), "dynamic scoring applied a cut");
    score.hidden_states_at_last_user_end = true;
    const auto read = scoring.score_tokens(window, tokens.size() + 3, score);
    check(read.hidden_states.size() == 2 * h && read.hidden_states == plain.hidden_states, "wrong user-end column");
    const double value = .5 * read.hidden_states[3] + .5 * read.hidden_states[h + 7];
    check(value == expected_score, "gate score differs from scoring readout");
    try { (void)scoring.score_tokens(window, tokens.size() - 1, score); }
    catch (const std::invalid_argument&) {
        std::puts("PASS user-end scoring with a literal closing marker and a continuation");
        return;
    }
    throw std::runtime_error("accepted a continuation's user boundary");
}

// A conversation of user messages, each answered but the last.
PromptInput conversation(const std::vector<std::string>& messages) {
    PromptInput input;
    for (std::size_t i = 0; i < messages.size(); ++i) {
        for (const bool reply : {false, true}) {
            if (reply && i + 1 == messages.size()) { break; }
            ChatMessage turn;
            turn.role = reply ? ChatRole::Assistant : ChatRole::User;
            turn.parts.push_back({.kind = MessagePartKind::Text, .text = reply ? "Noted." : messages[i]});
            input.messages.push_back(std::move(turn));
        }
    }
    input.options.reasoning_effort = ReasoningEffort::High;
    return input;
}

std::string notes(const std::string& topic, int count) {
    std::string out;
    for (int i = 0; i < count; ++i) { out += "Note " + std::to_string(i) + " on " + topic + ": item " + std::to_string(i * 37 % 101) + ". "; }
    return out;
}

// A user message the gate has not read costs its own tokens, not the conversation's cached state (`--turns`): the stock pass
// resumes below it, a gate that fires there restarts the prompt without touching what others share, and a prompt dropped
// before the gate has read it keeps the snapshots it took. Every history is compared with an uncached run's, on the
// reproducible route, which alone promises one output whatever the cache held. INFERNIX_TEST_MISTRAL5_FAST=1: the same
// requests on the default route, without those comparisons.
void run_turns(const char* path) {
    sw::TempDir folder("mistral5_turns");
    constexpr int h = 3072;
    std::vector<float> direction(h), gate(2 * h);
    direction[2] = 1;
    gate[3] = gate[h + 7] = -1; // this way round the later messages score above the opening one
    const auto sidecar = [&](const std::string& name, double threshold) {
        const auto file = folder.path / name;
        const nlohmann::json config{{"generation", {{"source", "synthetic Nano gate"}}},
                                    {"alpha_attn_per_layer", {{"0", 3.0}}},
                                    {"alpha_mlp_per_layer", {{"3", 2.0}}},
                                    {"gate", {{"layers", {0, 1}}, {"weights", {.5, .5}},
                                              {"thresholds", {{"off", threshold}, {"on", threshold}}},
                                              {"calibration", "synthetic"}}}};
        sw::write_ablate_sidecar(file, config, direction, h, gate);
        return file;
    };
    EngineOptions o;
    o.artifact_path = path;
    o.expert_state_off = true;
    const bool fast = std::getenv("INFERNIX_TEST_MISTRAL5_FAST") != nullptr;
    o.fast_paths = fast;
    o.max_context = 8192;
    o.prefill_chunk = 128;
    o.kv_cache = KvCacheStorage::Int8Group64;
    o.kv_capacity = KvCapacityPolicy::automatic();
    o.max_concurrency = 2;
    o.speculative.backend = SpeculativeBackend::Mtp;
    o.speculative.draft_tokens = 2;
    o.context_cache.enabled = false;

    const std::string first = notes("the tides", 24), dropped = notes("harbour charts", 560);
    const std::vector<std::string> further{"And the moon?", "Write a poem about rain.", "List three prime numbers.", "Why is the sky blue?",
                                           "Name a sea bird.", "Summarise the notes."};
    std::vector<History> stock, cut;
    const auto same = [&](const GenerationResult& r, const History& alone) { return fast || rows(r) == alone; };
    const auto references = [&](std::vector<History>& out) {
        Engine engine(o);
        for (const auto& next : further) { out.push_back(rows(engine.generate(engine.prepare(conversation({first, next})), observe()))); }
        out.push_back(rows(engine.generate(engine.prepare(conversation({dropped})), observe())));
    };
    references(stock);
    if (fast) { // no gate: what the default route's cached state alone does to these bits
        auto cached = o;
        cached.context_cache.enabled = true;
        cached.context_cache.host_capacity_bytes = 1ULL << 30;
        Engine engine(cached);
        (void)engine.generate(engine.prepare(conversation({first})), observe());
        int equal = 0;
        for (std::size_t i = 0; i < further.size(); ++i) {
            equal += rows(engine.generate(engine.prepare(conversation({first, further[i]})), observe())) == stock[i];
        }
        std::printf("default route, no gate: %d of %zu cached replies have the uncached bits\n", equal, further.size());
    }
    o.ablate_sidecar_path = sidecar("never.safetensors", 1e20);
    references(cut);
    o.dynamic_ablation = true;
    o.context_cache.enabled = true;
    o.context_cache.host_capacity_bytes = 1ULL << 30;

    double opening = 0;
    std::vector<double> scores;
    {
        Engine engine(o);
        const auto begun = engine.generate(engine.prepare(conversation({first})), observe());
        check(begun.ablation_gate && !begun.ablation_gate->cut, "the opening message was not read");
        opening = begun.ablation_gate->score;
        for (std::size_t i = 0; i < further.size(); ++i) {
            const auto r = engine.generate(engine.prepare(conversation({first, further[i]})), observe());
            check(r.ablation_gate && !r.ablation_gate->cut, "a further message was not read");
            check(r.reused_prompt_tokens >= 128, "a further message lost the conversation's cached state");
            check(same(r, stock[i]), "a stock pass from cached state differs");
            scores.push_back(r.ablation_gate->score);
        }
        const auto before = engine.runtime_stats().computed_prefill_tokens;
        std::uint32_t kept = 0; // the first snapshot of a prompt this long: 4,096 tokens before its end (tap_planner.h)
        {
            auto prompt = engine.prepare(conversation({dropped}));
            check(prompt.summary().prompt_tokens > 4096 + 1024, "the dropped prompt is too short for a snapshot");
            kept = prompt.summary().prompt_tokens - 4096;
            const auto handle = engine.submit(std::move(prompt), observe());
            while (engine.runtime_stats().computed_prefill_tokens < before + kept + 512) { std::this_thread::sleep_for(std::chrono::milliseconds(1)); }
        } // dropped in its prompt, whose only message ends it
        const auto retried = engine.generate(engine.prepare(conversation({dropped})), observe());
        check(retried.ablation_gate && !retried.ablation_gate->cut, "the dropped prompt was not read");
        check(retried.reused_prompt_tokens + 256 >= kept, "a dropped prompt kept nothing of its pass"); // calls of 128 tokens
        check(same(retried, stock.back()), "a retry from a dropped prompt's state differs");
        std::printf("a dropped prompt's retry reused %u of %u\n", retried.reused_prompt_tokens, retried.prompt.prompt_tokens);
    }
    const auto fires = static_cast<std::size_t>(std::max_element(scores.begin(), scores.end()) - scores.begin());
    const auto stays = static_cast<std::size_t>(std::min_element(scores.begin(), scores.end()) - scores.begin());
    check(scores[fires] > opening && scores[fires] > scores[stays], "no message scores above the others: choose other texts");
    o.ablate_sidecar_path = sidecar("between.safetensors", (scores[fires] + scores[stays]) / 2);
    {
        Engine engine(o);
        (void)engine.generate(engine.prepare(conversation({first})), observe());
        // It fires, and its prompt starts over, while a long prompt runs in the other lane.
        auto prompt = engine.prepare(conversation({first, further[fires]}));
        auto lane = engine.submit(engine.prepare(conversation({dropped})), observe());
        const auto fired = engine.submit(std::move(prompt), observe()).wait();
        const auto other = lane.wait();
        check(other.ablation_gate && same(other, (other.ablation_gate->cut ? cut : stock).back()), "a lane beside a restart differs");
        check(fired.ablation_gate && fired.ablation_gate->cut && fired.ablation_gate->turn == 1, "the further message did not fire the gate");
        check(fired.reused_prompt_tokens >= 128 && fired.ablation_gate->stock_prefill_tokens < fired.prompt.prompt_tokens,
              "the pass before the gate fired reused nothing");
        check(fired.ablation_gate->cut_prefill_tokens == fired.prompt.prompt_tokens, "the cut pass is not the whole prompt");
        check(same(fired, cut[fires]), "a cut that follows cached stock state differs");
        const auto beside = engine.generate(engine.prepare(conversation({first, further[stays]})), observe());
        check(beside.ablation_gate && !beside.ablation_gate->cut && beside.reused_prompt_tokens >= 128, "the cut took the stock state others share");
        check(same(beside, stock[stays]), "the cut changed the stock state others share");
        const auto again = engine.generate(engine.prepare(conversation({first, further[fires]})), observe());
        check(again.ablation_gate && again.ablation_gate->cut && !again.ablation_gate->stock_prefill_tokens && same(again, cut[fires]),
              "a repeat of the cut prompt differs");
        check(again.reused_prompt_tokens + 64 >= fired.prompt.prompt_tokens, "the cut pass left no state of its own at its prompt's end");
        const auto later = engine.generate(engine.prepare(conversation({first, further[fires], "Thanks."})), observe());
        check(later.ablation_gate && later.ablation_gate->cut && later.reused_prompt_tokens + 64 >= fired.prompt.prompt_tokens,
              "the next turn of a cut conversation lost the cut's state");
    }
    std::printf("PASS Nano turns: opening %.6g, fired %.6g, stayed %.6g\n", opening, scores[fires], scores[stays]);
}

} // namespace

int main(int argc, char** argv) {
    const bool kinds = argc == 2 && std::string_view(argv[1]) == "--kinds"; // on the full checkpoint, one kind of module at a time
    const bool turns = argc == 2 && std::string_view(argv[1]) == "--turns"; // cached state across user messages
    const bool full  = kinds || turns || (argc == 2 && std::string_view(argv[1]) == "--full");
    if (argc != 1 && !full) { return 2; }
    const auto* path = std::getenv(full ? "INFERNIX_TEST_MISTRAL5_FULL" : "INFERNIX_TEST_MISTRAL5_ARTIFACT");
    if (!path || !*path) { return 77; }
    try { turns ? run_turns(path) : run(path, full, kinds); }
    catch (const std::exception& e) {
        std::fprintf(stderr, "%s\n", e.what());
        return 1;
    }
    return 0;
}
