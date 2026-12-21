// Explicit opt-in with a real text slice or full artifact. Also test
// constructed head sums where narrowing the FP32 logit is wrong.
#include "infernix/engine.h"
#include "infernix/ops/lossless_linear.h"
#include "models/mistral5/execution/trunk.h"
#include "real_matrix.h"

#include <bit>
#include <numeric>

namespace {
constexpr int vocab = 262144;

void midpoint() {
    // Every dot is +/- (1 + 2^-8 + e), e = 0 or +/- 2^-26.
    // All round to the same magnitude in FP32, which ties down
    // in BF16. A positive e rounds up when rounded directly.
    constexpr int k = 3072, n = 64, columns = 17;
    std::vector<Word> w(n * k), x(columns * k);
    for (int r = 0; r < n; ++r) {
        w[r * k] = 0x3f80;
        w[r * k + 1] = 0x3b80;
        w[r * k + 2] = r % 3 == 0 ? 0 : r % 3 == 1 ? 0x3280 : 0xb280;
    }
    for (int c = 0; c < columns; ++c) {
        std::fill_n(x.begin() + c * k, 3, c % 2 ? 0xbf80 : 0x3f80);
    }
    auto weights = t::to_device(w);
    auto input = t::to_device(x);
    m::TextTrunk model;
    model.lossless = true;
    auto& head = model.head;
    head.qtype = QType::BF16;
    head.layout = QuantLayout::Contiguous;
    head.ndim = 2;
    head.n = head.shape[0] = head.padded_shape[0] = n;
    head.k = head.shape[1] = head.padded_shape[1] = k;
    head.payload = head.qdata = weights.p;
    head.payload_bytes = weights.bytes;
    Tensor hidden(input.p, DType::BF16, {k, columns});
    DeviceBuffer out(n * columns * 4);
    Tensor logits(out.p, DType::FP32, {n, columns});
    WorkspaceArena work(ops::lossless_linear_workspace_bytes(head, n, 16) + n * 16 * 2 + 256);
    for (const bool narrow : {false, true}) {
        model.bf16_logits = narrow;
        m::vocabulary_logits(model, hidden, logits, work, nullptr);
        t::cuda_synchronize();
        const auto got = t::from_device<float>(out.p, n * columns);
        for (int c = 0; c < columns; ++c) {
            for (int r = 0; r < n; ++r) {
                const float magnitude = narrow ? (r % 3 == 1 ? 1.0078125F : 1.0F) : 1.00390625F;
                check(got[c * n + r] == (c % 2 ? -magnitude : magnitude), "double rounding at BF16 midpoint");
            }
        }
    }
}

std::vector<float> score(EngineOptions o, const std::vector<TokenId>& ids) {
    o.purpose = EnginePurpose::CausalScoring;
    Engine engine(o);
    ScoreOptions query;
    query.logits_positions.resize(ids.size() - 1);
    std::iota(query.logits_positions.begin(), query.logits_positions.end(), 0);
    auto result = engine.score_tokens(ids, 1, query);
    check(result.logits.size() == (ids.size() - 1) * vocab, "missing logit rows");
    const auto rank = engine.score_tokens(ids, 1, {.argmax_only = true});
    check(rank.top_ids.size() == ids.size() - 1 && rank.logprobs.empty() && rank.top_logprobs.empty() &&
          rank.logits.empty() && rank.candidate_logprobs.empty(), "unexpected argmax-only outputs");
    for (std::size_t i = 0; i < rank.top_ids.size(); ++i) {
        const auto begin = result.logits.begin() + i * vocab;
        check(rank.top_ids[i] == std::max_element(begin, begin + vocab) - begin, "argmax-only ID");
    }
    return std::move(result.logits);
}

void check_engine(const char* file) {
    EngineOptions o;
    o.artifact_path = file;
    o.max_context = 128;
    o.prefill_chunk = 32;
    o.kv_capacity = KvCapacityPolicy::automatic();
    o.kv_cache = KvCacheStorage::Int8Group64;
    o.context_cache.enabled = false;
    o.expert_state_off = true;
    o.use_cuda_graph = true;
    o.fast_paths = false;
    // Scoring and decoding give the same bits only where a matrix sums every width in one order: Q8 matrices (dense8,
    // mixed8) take other tiles for a prompt call than for a generated token, so this compares the exact set.
    o.mistral5_weights = Mistral5Weights::Exact;
    std::vector<TokenId> ids{1};
    for (int i = 0; i < 17; ++i) { ids.push_back(2999 + 7321 * i); }
    auto original = score(o, ids);
    o.logits_dtype = LogitsDtype::BF16;
    const auto expected = score(o, ids);
    std::size_t changes = 0;
    for (std::size_t i = 0; i < expected.size(); ++i) {
        const auto u = std::bit_cast<std::uint32_t>(original[i]);
        const auto rounded = (u + 0x7fffU + ((u >> 16) & 1)) & 0xffff0000U;
        check(std::isfinite(original[i]) && std::bit_cast<std::uint32_t>(expected[i]) == rounded, "BF16 logit bits");
        changes += expected[i] != original[i];
    }
    check(changes > 0, "unexercised logit cast");
    {
        Engine engine(o);
        RequestOptions r;
        r.execution.requested_output_tokens = static_cast<std::uint32_t>(ids.size() - 1);
        r.execution.sampling.temperature = 0.0F;
        r.stop.include_model_defaults = false;
        r.execution.constraint.capture_logits = true;
        r.output.raw = true;
        for (std::size_t i = 1; i < ids.size(); ++i) { r.execution.constraint.steps.push_back({ids[i]}); }
        const auto result = engine.generate(engine.prepare_tokens({ids.front()}), r);
        check(result.constrained_draws.size() + 1 == ids.size(), "missing decode rows");
        for (std::size_t i = 0; i < result.constrained_draws.size(); ++i) {
            const auto& got = result.constrained_draws[i].logits;
            if (got.size() != vocab || !std::equal(got.begin(), got.end(), expected.begin() + i * vocab)) {
                std::fprintf(stderr, "BF16 scoring vs decode: row %zu of %zu differs\n", i, result.constrained_draws.size());
            }
            check(got.size() == vocab && std::equal(got.begin(), got.end(), expected.begin() + i * vocab),
                  "BF16 scoring vs decode");
        }
        r.execution.constraint = {};
        r.execution.requested_output_tokens = 1;
        const auto greedy = engine.generate(engine.prepare_tokens({ids.front()}), r);
        const auto winner = std::max_element(expected.begin(), expected.begin() + vocab) - expected.begin();
        check(greedy.generated_token_ids.size() == 1 && greedy.generated_token_ids[0] == winner, "BF16 greedy choice");
    }
    o.lossless = true;
    o.kv_cache = KvCacheStorage::BFloat16;
    for (const bool design : {false, true}) {
        o.reference = design;
        const auto rows = score(o, ids);
        for (const float v : rows) {
            check(std::isfinite(v) && !(std::bit_cast<std::uint32_t>(v) & 65535U), "exact path ignored BF16 logits");
        }
    }
    std::printf("PASS 17 x 262144, %zu changed, scoring and graph, direct exact rounding\n", changes);
}
} // namespace

int main() {
    const auto* path = std::getenv("INFERNIX_TEST_MISTRAL5_SLICE");
    if (!path || !*path) { return 77; }
    try {
        midpoint();
        check_engine(path);
    } catch (const std::exception& e) {
        std::fprintf(stderr, "%s\n", e.what());
        return 1;
    }
}
