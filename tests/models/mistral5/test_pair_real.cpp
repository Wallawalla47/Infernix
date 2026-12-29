// Opt-in diagnostic on the very slice the pinned reference used. The
// Engine and a block-tapped pass must agree before comparing to R1.
#include "infernix/engine.h"
#include "models/mistral5/execution/trunk.h"
#include "models/mistral5/program/state.h"
#include "real_matrix.h"

#include <nlohmann/json.hpp>

#include <cstring>
#include <filesystem>
#include <fstream>
#include <memory>
#include <numeric>

namespace {
namespace fs = std::filesystem;
using Json = nlohmann::json;
constexpr int H = 3072, V = 262144, chunk = 128;

Json read_json(const fs::path& path) {
    std::ifstream input(path);
    if (!input) { throw std::runtime_error("missing " + path.string()); }
    return Json::parse(input);
}

template<class T>
void save(const fs::path& path, const std::vector<T>& values) {
    std::ofstream file(path, std::ios::binary);
    file.exceptions(std::ios::failbit | std::ios::badbit);
    file.write(reinterpret_cast<const char*>(values.data()), values.size() * sizeof(T));
    file.close();
}

// One independent native pass, attention and GDP state carried across
// chunks. Consume only the same N+G-1 inputs as CausalScoring.
int trace(const fs::path& file, const fs::path& out, const std::vector<TokenId>& tokens,
          const std::vector<std::uint32_t>& selected, const std::vector<float>& expected,
          m::WeightSet weights, const EngineOptions& opts, int prompt = 0, bool sparse = false,
          bool full_routes = false) {
    artifact::Reader reader(file);
    DeviceContext device;
    auto model = m::load_trunk(reader, m::plan_trunk(reader, weights, {.lossless = opts.lossless,
        .reference = opts.mistral5_reference_experts, .a8 = opts.a8_activations}), &device);
    const auto layers = static_cast<int>(model.layers.size());
    check(model.head.n == V, "full vocabulary required");
    const int count = static_cast<int>(tokens.size() - 1);
    const int pages = (count + 1 + 63) / 64;
    auto layout = m::plan_state(model.config, {1, 1, static_cast<unsigned>(pages), 0,
                                              opts.kv_cache, opts.lossless && opts.kv_cache == KvCacheStorage::BFloat16});
    DeviceBuffer state(layout.bytes);
    state.fill();
    auto views = layout.bind({state.p, state.bytes});
    const auto bytes = m::trunk_workspace_bytes(model, std::min(chunk, count), count + 1, opts.kv_cache);
    WorkspaceArena main(bytes.main), expert(bytes.experts);
    CudaCompletionEvent ready(device), done(device);
    auto ids = t::to_device(tokens);
    std::vector<int> numbers(count);
    std::iota(numbers.begin(), numbers.end(), 0);
    auto index = t::to_device(numbers);
    const Tensor table(index.p, DType::I32, {pages, 1}), zero(index.p, DType::I32, {1});
    auto missing = t::to_device(std::vector<int>(512, -1));
    DeviceBuffer staging(32 * 3342336);
    std::vector<ops::MoeExpertSource> sources(model.config.ffns_of(m::Ffn::Moe));
    for (auto& source : sources) {
        source.frames = static_cast<int*>(missing.p);
        source.staging_base = static_cast<Byte*>(staging.p);
        source.staging_slots = 32;
    }
    DeviceBuffer output(H * chunk * 2), scores(V * 4), streams(3 * H * chunk * layers * 2ULL);
    const bool probe = !prompt && opts.lossless && count <= chunk &&
                       std::holds_alternative<m::GdpOperands>(model.layers.front().mixer);
    std::unique_ptr<DeviceBuffer> gdp;
    if (probe) { gdp = std::make_unique<DeviceBuffer>(2ULL * m::kGdpTraceWidth * count); }
    std::unique_ptr<DeviceBuffer> routes;
    if (full_routes) {
        check(!sparse && !prompt && layers == 40 && sources.size() == 28, "full probe geometry");
        routes = std::make_unique<DeviceBuffer>(sizeof(int) * 10ULL * count * sources.size());
        routes->fill(0xff);
    }
    if (sparse) {
        check(!prompt && opts.lossless && layers == 2 && views.attention.size() == 1 &&
              sources.size() == 1 && model.layers.back().latent.has_value(), "sparse probe geometry");
        routes = std::make_unique<DeviceBuffer>(sizeof(int) * 10ULL * count);
        routes->fill(0xff);
    }
    std::vector<Word> all(static_cast<std::size_t>(layers) * count * 3 * H);
    std::size_t next = 0;
    bool match = true;
    for (int start = 0; start < count;) {
        const bool decode = prompt && start >= prompt;
        const int n = decode ? 1 : std::min(chunk, (prompt ? prompt : count) - start);
        const Tensor pos(static_cast<int*>(index.p) + start, DType::I32, {n});
        const Tensor input(static_cast<int*>(ids.p) + start, DType::I32, {n});
        Tensor hidden(output.p, DType::BF16, {H, n});
        m::TrunkCall call{.recurrent = views.recurrent, .attention = views.attention, .residency = sources};
        call.prompt = !decode;
        if (decode) { call.source_slots = call.destination_slots = zero; }
        call.sparse = {.batch = {.block_tables = table, .table_rows = zero, .positions = pos,
                                  .batch = 1, .width = n},
                       .index_tables = table, .index_slots = pos, .blocked_slots = pos, .max_context = count + 1};
        call.block_streams = Tensor(streams.p, DType::BF16, {3 * H, n, layers});
        if (probe) { call.first_gdp_trace = Tensor(gdp->p, DType::BF16, {m::kGdpTraceWidth, count}); }
        if (routes) {
            call.route_log = static_cast<int*>(routes->p) + start * 10;
            call.route_stride = 10 * count;
        }
        m::trunk_forward(model, input, call, hidden, nullptr, main, expert, device.execution_view(),
                         {device.transfer_stream, ready, done});
        device.synchronize();
        for (int i = 0; i < layers; ++i) {
            streams.copy_to_host(all.data() + (std::size_t(i) * count + start) * 3 * H,
                                 6ULL * H * n, 6ULL * H * n * i);
        }
        while (next < selected.size() && selected[next] < static_cast<unsigned>(start + n)) {
            Tensor logits(scores.p, DType::FP32, {V, 1});
            m::vocabulary_logits(model, hidden.slice(1, static_cast<int>(selected[next]) - start, 1),
                                 logits, main, device.stream);
            device.synchronize();
            const auto values = t::from_device<float>(scores, V);
            match &= std::equal(values.begin(), values.end(), expected.begin() + next * V);
            ++next;
        }
        start += n;
    }
    check(next == selected.size(), "missing selected logits");
    save(out / (prompt ? "decode-streams.bf16" : "streams.bf16"), all);
    check(match, "tap changed logits");
    if (probe) { save(out / "gdp.bf16", t::from_device<Word>(*gdp, m::kGdpTraceWidth * count)); }
    if (sparse) {
        // This pass supplies an identity page table, one head, no
        // position offset. Flatten only positions actually appended.
        const Tensor& v = views.attention.front().layer.kv.v_pages;
        check(v.dtype == DType::BF16 && v.is_contiguous() && v.numel() >= count * 256, "probe V storage");
        std::vector<Word> values(count * 256);
        t::cuda_check(cudaMemcpy(values.data(), v.data, values.size() * sizeof(Word), cudaMemcpyDeviceToHost),
                      "copy sparse V");
        save(out / "values.bf16", values);
    }
    if (routes) {
        auto ids_log = t::from_device<int>(*routes, 10ULL * count * sources.size());
        check(std::all_of(ids_log.begin(), ids_log.end(), [](int id) { return id >= 0 && id < 512; }),
              "missing expert id");
        save(out / "routes.i32", ids_log);
    }
    return layers;
}

// Same 128 next-token distributions and histories as the full
// llama.cpp probe. Every layer tap must reproduce public scoring.
void prefix_trace(const fs::path& file, const fs::path& capture, const fs::path& out, std::string_view mode) {
    const auto meta = read_json(capture);
    check(meta.at("route") == "lossless" && meta.at("vocab") == V &&
          meta.at("load").at("mistral5").at("weights") == "exact", "wrong IQS capture");
    std::vector<TokenId> tokens;
    for (const auto& seq : meta.at("sequences")) {
        if (seq.at("index") == 24) {
            check(tokens.empty() && seq.at("domain") == "chat", "unexpected chat window");
            tokens = seq.at("tokens").get<std::vector<TokenId>>();
        }
    }
    check(tokens.size() == chunk + 1 && std::all_of(tokens.begin(), tokens.end(), [](int id) {
        return id >= 0 && id < V;
    }), "missing or invalid 129-token prefix");
    const bool exact = mode == "exact";
    const bool served = mode == "reference" || mode == "hopper";
    check(served || exact || mode == "a8" || mode == "a16", "unsupported prefix mode");
    check(fs::create_directories(out), "prefix capture needs a fresh directory");
    EngineOptions opts;
    opts.artifact_path = file;
    opts.purpose = EnginePurpose::CausalScoring;
    opts.max_context = chunk + 1;
    opts.prefill_chunk = chunk;
    opts.dense_weights = exact ? DenseWeights::Exact : DenseWeights::Mixed8;
    opts.lossless = exact || served;
    opts.reference = served;
    opts.a8_activations = opts.fast_paths = mode == "a8";
    if (served) {
        opts.mistral5_reference_experts = mode == "hopper" ? Mistral5ReferenceExperts::Bf16
                                                          : Mistral5ReferenceExperts::Mxfp8;
    }
    opts.kv_cache = exact ? KvCacheStorage::BFloat16 : KvCacheStorage::Fp8Blocked;
    opts.context_cache.enabled = opts.use_cuda_graph = false;
    ScoreOptions query;
    query.logits_positions.resize(chunk);
    std::iota(query.logits_positions.begin(), query.logits_positions.end(), 0);
    std::vector<float> logits;
    std::string signature;
    {
        Engine engine(opts);
        signature = engine.load_summary().prefill_signature;
        logits = engine.score_tokens(tokens, 1, query).logits;
        check(logits.size() == chunk * V && std::all_of(logits.begin(), logits.end(),
              [](float x) { return std::isfinite(x); }), "invalid prefix scores");
    }
    trace(file, out, tokens, query.logits_positions, logits, opts.dense_weights, opts, 0, false, true);
    save(out / "logits.f32", logits);
    std::ofstream marker(out / "engine.json");
    marker.exceptions(std::ios::failbit | std::ios::badbit);
    marker << Json{{"tokens", tokens}, {"mode", std::string(mode)}, {"signature", signature},
                   {"artifact", fs::absolute(file).string()}}.dump(2);
    marker.close();
    std::printf("PASS %s, 128 prefix logits, 40 blocks and 28 expert lists\n", signature.c_str());
}

void pair(const fs::path& file, const fs::path& reference, const fs::path& out, bool lossless, bool serving) {
    const auto report = read_json(reference / "report.json");
    const auto artifact_id = artifact::Reader(file).artifact_id();
    const auto& manifest = report.at("slice_manifest");
    const auto layout = manifest.at("layout").get<std::string>();
    const bool exact = layout == "exact";
    check(!lossless || exact, "lossless comparison requires R1-EB");
    const bool blocked = report.at("kv_cache_dtype") == "fp8_ds_mla";
    check(!serving || !exact || blocked, "use lossless for R1-EB");
    check(!blocked || (serving && !lossless && !report.value("probe_sparse", false)),
          "R1-S8 and R1-E8 require reference arithmetic without the BF16-only V probe");
    const auto weights = exact ? m::WeightSet::Exact : m::WeightSet::Mixed8;
    check((exact || layout == "served") && manifest.at("vocab") == V &&
          (blocked || report.at("kv_cache_dtype") == "bfloat16") && report.at("finite").get<bool>() &&
          report.at("comparison").contains("repeat_vs_prefill"), "need full R1-SB, R1-S8, R1-EB or R1-E8 with repeat");
    const auto prompt = read_json(reference / "ids.json").get<std::vector<TokenId>>();
    const auto generated = report.at("generated").get<std::vector<TokenId>>();
    check(!prompt.empty() && !generated.empty() && generated.size() <= 64 &&
          report.at("prompt_tokens") == prompt.size() && prompt.size() + generated.size() <= 8192, "pair extent");
    std::vector<TokenId> tokens = prompt;
    tokens.insert(tokens.end(), generated.begin(), generated.end());
    check(std::all_of(tokens.begin(), tokens.end(), [](int id) { return id >= 0 && id < V; }), "bad ID");
    check(fs::create_directories(out), "capture needs a fresh directory");
    EngineOptions opts;
    opts.artifact_path = file;
    opts.max_context = static_cast<unsigned>(tokens.size());
    opts.kv_capacity = KvCapacityPolicy::automatic();
    opts.prefill_chunk = chunk;
    opts.dense_weights = exact ? DenseWeights::Exact : DenseWeights::Mixed8;
    opts.lossless = lossless || serving;
    opts.reference = serving;
    if (serving) { opts.mistral5_reference_experts = Mistral5ReferenceExperts::Bf16; }
    opts.kv_cache = blocked ? KvCacheStorage::Fp8Blocked : KvCacheStorage::BFloat16;
    opts.fast_paths = opts.use_cuda_graph = opts.context_cache.enabled = false;
    if (!artifact::Reader(file).directory().components.contains("mtp")) {
        auto plain = opts;
        plain.kv_cache = KvCacheStorage::Int8Group64;
        plain.lossless = plain.reference = false;
        plain.mistral5_reference_experts.reset();
        plain.dense_weights = DenseWeights::Dense8;
        auto automatic = plain;
        automatic.speculative.backend_auto = automatic.speculative.draft_tokens_auto = true;
        check(Engine::plan(automatic).vram.weights_bytes == Engine::plan(plain).vram.weights_bytes,
              "automatic speculation without a component");
    }
    opts.purpose = EnginePurpose::CausalScoring;
    ScoreOptions query;
    const auto first = static_cast<std::uint32_t>(prompt.size() - 1);
    for (std::uint32_t i = 0; i + 1 < tokens.size(); ++i) {
        if (i == 0 || i == 2047 || i == 2048 || i >= first) { query.logits_positions.push_back(i); }
    }
    std::vector<float> logits;
    {
        Engine engine(opts);
        const auto& load = engine.load_summary();
        // "served" names the source slice with its scale tensors. The
        // Engine reports the selected weight set independently of that layout.
        check(load.weights_converted_at_load && load.weights_converted_at_load->weight_set == (exact ? "exact" : "mixed8") &&
              load.prefill_signature == (blocked ? "mistral5-reference-bf16-fp8-blocked" :
                                         serving ? "mistral5-reference-bf16" :
                                         lossless ? "mistral5-lossless" : "mistral5-a16"), "unexpected arithmetic");
        logits = engine.score_tokens(tokens, 1, query).logits;
        check(logits.size() == query.logits_positions.size() * V && std::all_of(logits.begin(), logits.end(),
              [](float x) { return std::isfinite(x); }), "bad scoring logits");
    }
    save(out / "logits.f32", logits);
    if (serving && !report.at("native_wide_reads").get<bool>()) {
        // Deliberately omit the expert override. This must resolve
        // to the other arithmetic, never qualify as a paired BF16 expert run.
        auto other = opts;
        other.mistral5_reference_experts.reset();
        if (blocked) {
            other.kv_cache = KvCacheStorage::Fp8E4M3Row256;
            other.kv_cache_auto = true;
        }
        std::vector<float> mx;
        for (unsigned width : {128U, 17U}) {
            other.prefill_chunk = width;
            Engine engine(other);
            check(!engine.options().kv_cache_auto && engine.options().kv_cache == opts.kv_cache &&
                  engine.options().mistral5_reference_experts == Mistral5ReferenceExperts::Mxfp8 &&
                  engine.load_summary().prefill_signature == (blocked ? "mistral5-reference-mxfp8-fp8-blocked"
                                                                    : "mistral5-reference-mxfp8"), "expert default");
            const auto result = engine.score_tokens(tokens, 1, query);
            check(result.logits.size() == logits.size() && result.logits != logits &&
                  std::all_of(result.logits.begin(), result.logits.end(), [](float v) { return std::isfinite(v); }),
                  "inactive MXFP8 expert input quantization");
            if (!mx.empty()) { check(result.logits == mx, "MXFP8 expert split mismatch"); }
            mx = result.logits;
        }
        other.reference = false;
        other.lossless = false;
        other.mistral5_reference_experts = Mistral5ReferenceExperts::Bf16;
        bool refused = false;
        try { (void)Engine::plan(other); } catch (const std::invalid_argument&) { refused = true; }
        check(refused, "expert override without reference");
    }
    const int layers = trace(file, out, tokens, query.logits_positions, logits, weights, opts, 0,
                             report.value("probe_sparse", false));
    opts.purpose = EnginePurpose::Generation;
    auto engine = std::make_unique<Engine>(opts);
    RequestOptions request;
    request.execution.sampling.temperature = 0.0F;
    request.execution.requested_output_tokens = static_cast<std::uint32_t>(generated.size());
    request.stop.include_model_defaults = false;
    request.output.raw = true;
    const auto free = engine->generate(engine->prepare_tokens(prompt), request);
    check(free.generated_token_ids.size() == generated.size(), "incomplete free decode");
    for (auto id : generated) { request.execution.constraint.steps.push_back({id}); }
    request.execution.constraint.capture_logits = true;
    const auto forced = engine->generate(engine->prepare_tokens(prompt), request);
    check(forced.generated_token_ids == generated && forced.constrained_draws.size() == generated.size(),
          "history mismatch");
    // Native Mixed8 uses wide Q8 projections for scoring and the prompt,
    // then column-invariant projections for decode (projection.h, call_policy).
    // The first draw still comes from the prompt. Every later row must
    // repeat exactly on the same schedule and match its tapped decode below.
    const bool separate_rounding = !exact && !opts.lossless;
    if (separate_rounding) {
        const auto repeat = engine->generate(engine->prepare_tokens(prompt), request);
        check(repeat.generated_token_ids == generated && repeat.constrained_draws.size() == generated.size(),
              "repeated history mismatch");
        for (std::size_t i = 0; i < generated.size(); ++i) {
            check(repeat.constrained_draws[i].logits == forced.constrained_draws[i].logits,
                  "forced decode logits changed on repeat");
        }
    }
    engine.reset();
    std::vector<float> decoded;
    bool equal = true;
    for (std::size_t i = 0; i < generated.size(); ++i) {
        const auto& row = forced.constrained_draws[i].logits;
        const auto at = logits.end() - (generated.size() - i) * V;
        check(row.size() == V && std::all_of(row.begin(), row.end(), [](float x) { return std::isfinite(x); }),
              "bad forced logits");
        decoded.insert(decoded.end(), row.begin(), row.end());
        const auto mismatch = std::mismatch(row.begin(), row.end(), at);
        if (mismatch.first != row.end()) {
            equal = false;
            int diff = 0;
            float worst = 0;
            for (int j = 0; j < V; ++j) {
                diff += row[j] != at[j];
                worst = std::max(worst, std::abs(row[j] - at[j]));
            }
            std::printf("position %u: %d differences, max %g, first at %lld: %g vs %g\n",
                        first + static_cast<unsigned>(i), diff, worst,
                        static_cast<long long>(mismatch.first - row.begin()), *mismatch.first, *mismatch.second);
        }
    }
    save(out / "decode.f32", decoded);
    std::vector<std::uint32_t> tail(generated.size());
    std::iota(tail.begin(), tail.end(), first);
    trace(file, out, tokens, tail, decoded, weights, opts, static_cast<int>(prompt.size()));
    std::vector<unsigned> identity;
    for (auto b : artifact_id) { identity.push_back(std::to_integer<unsigned>(b)); }
    Json result{{"route", layout + (blocked ? "-reference-bf16experts-fp8blockedkv" :
                                   serving ? "-reference-bf16experts-bf16kv" :
                                   lossless ? "-lossless-bf16kv" : "-a16-bf16kv")},
                {"artifact", fs::absolute(file).string()},
                {"decode_equals_scoring", equal},
                {"artifact_id", identity}, {"layers", layers},
                {"slice_manifest", manifest}, {"prompt", prompt}, {"generated", generated},
                {"free", free.generated_token_ids}, {"positions", query.logits_positions},
                {"native_wide_norm", report.value("native_wide_norm", false)},
                {"native_wide_reads", report.at("native_wide_reads")}};
    std::ofstream marker(out / "engine.json");
    marker.exceptions(std::ios::failbit | std::ios::badbit);
    marker << result.dump(2);
    marker.close();
    check(std::equal(decoded.begin(), decoded.begin() + V, logits.end() - decoded.size()),
          "first draw disagrees with prompt scoring");
    if (!separate_rounding) { check(equal, "decode disagrees with scoring"); }
    std::printf("PASS %d layers, %zu inputs, %zu vocabulary rows, %zu forced steps\n",
                layers, tokens.size() - 1, query.logits_positions.size(), generated.size());
}
// Replay the very same next-token events as the independent engine.
// Preserve scores only after the two generation modes agree on all
// reached rows, including bonuses, and every draft was a real proposal.
void native_histories(const fs::path& file, const fs::path& capture, const fs::path& out, std::string_view mode) {
    const auto meta = read_json(capture);
    // PROFILE[,kv=bf16|,kv=int8][,experts][,dense][,q8][,score]. Any
    // option scores the histories without the generation comparison.
    const auto profile = mode.substr(0, mode.find(','));
    const bool exact = profile == "exact";
    check(exact || profile == "mixed8" || profile == "dense8", "unknown native history profile");
    const bool scoring_only = profile.size() != mode.size();
    bool bf16_kv = exact, experts = false, dense = false, int8 = false;
    for (auto rest = mode.substr(profile.size()); !rest.empty();) {
        rest.remove_prefix(1);
        const auto option = rest.substr(0, rest.find(','));
        rest.remove_prefix(option.size());
        if (option == "kv=bf16") { bf16_kv = true; }
        else if (option == "kv=int8") { bf16_kv = false; }
        else if (option == "experts") { experts = true; }
        else if (option == "dense") { dense = true; }
        else if (option == "q8") { int8 = true; }
        else { check(option == "score", "unknown native history option"); }
    }
    check(meta.at("route") == "lossless" && meta.at("vocab") == V &&
          meta.at("load").at("mistral5").at("weights") == "exact", "wrong history input");
    const auto& sequences = meta.at("sequences");
    check(sequences.size() == 4, "expected the four O17 windows");
    std::vector<std::vector<TokenId>> histories;
    ScoreOptions query;
    query.logits_positions.resize(chunk);
    std::iota(query.logits_positions.begin(), query.logits_positions.end(), 0);
    for (const auto& seq : sequences) {
        auto ids = seq.at("tokens").get<std::vector<TokenId>>();
        check(seq.at("index") == 8 * histories.size() && ids.size() == chunk + 1 &&
              seq.at("positions") == Json(query.logits_positions) &&
              std::all_of(ids.begin(), ids.end(), [](int id) { return id >= 0 && id < V; }),
              "wrong O17 window or next-token positions");
        histories.push_back(std::move(ids));
    }
    check(fs::create_directories(out), "fresh native capture directory required");
    EngineOptions opts;
    opts.artifact_path = file;
    opts.dense_weights = exact ? DenseWeights::Exact : profile == "dense8" ? DenseWeights::Dense8 : DenseWeights::Mixed8;
    opts.kv_cache = bf16_kv ? KvCacheStorage::BFloat16 : KvCacheStorage::Int8Group64;
    opts.max_context = chunk + 1;
    opts.prefill_chunk = chunk;
    opts.kv_capacity = KvCapacityPolicy::automatic();
    opts.context_cache.enabled = opts.fast_paths = false;
    opts.expert_state_off = true;
    opts.purpose = EnginePurpose::CausalScoring;
    opts.use_cuda_graph = false;
    if (experts) { opts.fast_path_candidates.push_back(FastPath::Mxfp4Bf16Prompt); }
    if (dense) { opts.fast_path_candidates.push_back(FastPath::Bf16PromptMma); }
    if (int8) { opts.fast_path_candidates.push_back(FastPath::Q8DualInt8); }
    opts.fast_paths = experts || dense || int8;
    std::vector<std::vector<float>> scores;
    Json result{{"profile", std::string(mode)}, {"artifact", fs::absolute(file).string()},
                {"sequences", sequences}, {"verification", Json::array()}};
    {
        Engine engine(opts);
        result["signature"] = engine.load_summary().prefill_signature;
        for (const auto& ids : histories) {
            auto row = engine.score_tokens(ids, 1, query).logits;
            check(row.size() == chunk * V && std::all_of(row.begin(), row.end(),
                  [](float x) { return std::isfinite(x); }), "invalid native scores");
            if (scoring_only) { save(out / (std::to_string(scores.size()) + ".f32"), row); }
            scores.push_back(std::move(row));
        }
    }
    if (scoring_only) {
        std::ofstream marker(out / "engine.json");
        marker.exceptions(std::ios::failbit | std::ios::badbit);
        marker << result.dump(2);
        std::puts("PASS scores on four histories");
        return;
    }
    opts.purpose = EnginePurpose::Generation;
    opts.use_cuda_graph = true;
    for (int k : {0, 1}) {
        if (k) {
            opts.speculative.backend = SpeculativeBackend::Mtp;
            opts.speculative.draft_tokens = 1;
        }
        Engine engine(opts);
        const auto& resolved = engine.options();
        check(resolved.use_cuda_graph && resolved.dense_weights == opts.dense_weights &&
              resolved.kv_cache == opts.kv_cache && !resolved.lossless &&
              result["signature"] == engine.load_summary().prefill_signature &&
              resolved.speculative.backend == opts.speculative.backend, "native route changed");
        for (std::size_t i = 0; i < histories.size(); ++i) {
            const auto& ids = histories[i];
            RequestOptions request;
            request.output.raw = true;
            request.stop.include_model_defaults = false;
            request.execution.requested_output_tokens = chunk;
            request.execution.constraint.capture_logits = true;
            request.execution.sampling.temperature = 0.0F;
            for (int j = 1; j <= chunk; ++j) { request.execution.constraint.steps.push_back({ids[j]}); }
            const auto run = engine.generate(engine.prepare_tokens({ids.front()}), request);
            const auto& draws = run.constrained_draws;
            const auto& spec = run.speculative;
            check(draws.size() == chunk && run.generated_token_ids.size() == chunk &&
                  std::equal(run.generated_token_ids.begin(), run.generated_token_ids.end(), ids.begin() + 1),
                  "history changed");
            check(k ? spec.rounds && spec.accepted_tokens && spec.accepted_tokens < spec.drafted_tokens
                    : !spec.rounds && !spec.drafted_tokens, "missing proposal matches or corrections");
            for (int j = 0; j < chunk; ++j) {
                const auto& row = draws[j].logits;
                check(draws[j].token == ids[j + 1] && row.size() == V, "missing target observation");
                auto* gold = scores[i].data() + j * V;
                // Q8 matrices give generated tokens their own
                // summation order. Plain decode is then the reference
                // of every row after the prompt's.
                if (!exact && !k && j) { std::copy(row.begin(), row.end(), gold); }
                if (std::memcmp(gold, row.data(), V * sizeof(float)) != 0) {
                    std::fprintf(stderr, "history %zu position %d K%d\n", i, j, k);
                    throw std::runtime_error("native target scores changed in generation");
                }
            }
            std::printf("PASS history %zu K%d accepted %llu/%llu, 128 identical target distributions\n", i, k,
                        static_cast<unsigned long long>(spec.accepted_tokens),
                        static_cast<unsigned long long>(spec.drafted_tokens));
            if (k) {
                result["verification"].push_back({{"accepted", spec.accepted_tokens}, {"drafted", spec.drafted_tokens}});
                save(out / (std::to_string(i) + ".f32"), scores[i]);
            }
        }
    }
    std::ofstream marker(out / "engine.json");
    marker.exceptions(std::ios::failbit | std::ios::badbit);
    marker << result.dump(2);
    marker.close();
}
} // namespace

int main(int argc, char** argv) {
    if (argc != 1) {
        if (argc != 6) { return 2; }
        try {
            const std::string_view action = argv[1];
            if (action == "--prefix") { prefix_trace(argv[2], argv[3], argv[4], argv[5]); }
            else if (action == "--native") { native_histories(argv[2], argv[3], argv[4], argv[5]); }
            else { return 2; }
            return 0;
        } catch (const std::exception& e) {
            std::fprintf(stderr, "%s\n", e.what());
            return 1;
        }
    }
    const auto* file = std::getenv("INFERNIX_TEST_MISTRAL5_SLICE");
    const auto* reference = std::getenv("INFERNIX_TEST_MISTRAL5_R1");
    const auto* out = std::getenv("INFERNIX_TEST_MISTRAL5_TRACE");
    if (!file || !*file || !reference || !*reference || !out || !*out) { return 77; }
    try {
        const auto* mode = std::getenv("INFERNIX_TEST_MISTRAL5_LOSSLESS");
        check(!mode || std::string_view(mode) == "1", "lossless comparison flag must be 1 or unset");
        const auto* serving = std::getenv("INFERNIX_TEST_MISTRAL5_REFERENCE");
        check(!serving || std::string_view(serving) == "1", "reference flag must be 1 or unset");
        pair(file, reference, out, mode != nullptr, serving != nullptr);
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "%s\n", e.what());
        return 1;
    }
}
