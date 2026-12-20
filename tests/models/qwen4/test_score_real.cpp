// Causal scoring through the public Engine (EnginePurpose::CausalScoring) on the real artifact, against
// an independent teacher-forced reference: the logits infernix_qwen4_forward_real_test --dump-logits
// writes from the Forward alone (every expert in RAM, no Program, tier, layer walk or logit tiles). Per
// position: the target's log-probability against the reference's FP64 log-softmax, top-1 agreement,
// and the top-k ids where the reference separates them. The Engine's prefill chunks may round
// attention differently from the dump's, so the criteria are statistical, not bit equality. --chunk
// must equal the dump's (both default to 256): different chunkings change a call's rounding, which
// routing near-ties amplify beyond these criteria (2026-10-20, 512 tokens, dump 256 against Engine
// 1,024: FP4-Local mean |dlogp| 0.024, Dense8 0.087; equal chunks: FP4-Local 3e-5 and 4e-5).
// Skips (77) unless INFERNIX_QWEN4_ARTIFACT names a Qwen4 artifact.
//
//   INFERNIX_QWEN4_ARTIFACT=out.infernix [INFERNIX_QWEN4_NGRAM=v.ngram] [INFERNIX_EXPERT_RAM_MIB=N]
//   infernix_qwen4_score_real_test @TOKENS REFERENCE.bin [--chunk N] [--top-k K] [--no-fast-paths]
//                                      [--fast-path NAME]... [--without-fast-path NAME]... [--reserve-fault] [--logits-rows] [--bf16-logits]
// --reserve-fault replaces the comparison with the result-reserve failure case (RX-302): see check_reserve_fault.
// --logits-rows replaces it with the selected logits rows' check against the result's own scores: see check_logits_rows.
// These two read no REFERENCE (any path holds its place).
// --fast-path runs the Forward's kernels plus the named paths alone, --without-fast-path the default route less them
// (the attribution arms of a default-route excess); the run prints the paths it ran and those that apply.
//
// TOKENS holds ids separated by commas or whitespace; REFERENCE is the dump of the same ids (int32
// vocabulary, int32 rows, then one FP32 row per position). INFERNIX_EXPERT_RAM_MIB selects the SSD tier.
// With --no-fast-paths the REFERENCE is the plain dump wherever the routed experts are (since 2026-12-20; before, a
// resident Engine ran the BF16 prompt class there). An Engine whose routed experts stay resident (Qwen4-35B-A3B without
// INFERNIX_EXPERT_RAM_MIB) still runs that class on the default route without expert-a4-residual-3
// (qwen4_35b_a3b-design.md §9.4): its REFERENCE is a dump taken with --expert-b16-prompt, since against the plain one
// the arithmetic alone reads as a defect (2026-12-14, Dense8, 352 tokens at chunk 256: mean |dlogp| 0.048, top-1 96.9 %).
// The dump runs none of the default fast paths: --no-fast-paths runs the Engine on the same kernels. These criteria
// are the reproducible route's: a fast path that changes the scores is judged by its certification against the
// stored reference (model-quality.md 6.1), not here. On the default route NVIDIA NVFP4 QAD Dense8's scoring runs
// preemption and f16-accumulate-prefill, and the latter alone moves the scores beyond these criteria (2026-11-26, 300
// tokens at chunk 256: mean |dlogp| 0.067, top-1 96 %; the default route --without-fast-path f16-accumulate-prefill
// 0.00028, 100 %, as --no-fast-paths, whose hidden states are bit-identical).
//
// With --blocks BLOCKS.bin (the forward test's --blocks of the same ids and --chunk: BF16 [position][layer][mixer in,
// mixer out, MoE in, MoE out][H]), the prompt's hidden states (ScoreOptions::prompt_hidden_states, the window's last
// token as the continuation) are checked too: against the Forward's mixer inputs of layers 1.. and the last layer's
// MoE input at the last prompt position (per layer relative L2 within 1e-2: the Program's kernels round differently,
// a wrong column or layer is off by order one); the scores identical with and without them; and the same hidden
// states, within that bound, when the continuation token changes (the capture reads the prompt's column).

#include "real_test_env.h"
#include "infernix/engine.h"
#include "models/qwen4/program/prefix/test_taps.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <fstream>
#include <iterator>
#include <limits>
#include <numeric>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

std::vector<infernix::TokenId> read_ids(const std::string& arg) {
    std::string text = arg;
    if (!text.empty() && text.front() == '@') {
        std::ifstream file(text.substr(1));
        text.assign(std::istreambuf_iterator<char>(file), {});
    }
    std::replace(text.begin(), text.end(), ',', ' ');
    std::istringstream in(text);
    std::vector<infernix::TokenId> ids;
    for (long long id = 0; in >> id;) { ids.push_back(static_cast<infernix::TokenId>(id)); }
    return ids;
}

float bf16_value(std::uint16_t bits) {
    const std::uint32_t word = std::uint32_t{bits} << 16U;
    float value              = 0;
    std::memcpy(&value, &word, sizeof(value));
    return value;
}

// The worst layer's relative L2 difference of two [layers][H] hidden-state blocks.
double worst_relative(const std::vector<float>& a, const std::vector<float>& b, std::size_t layers) {
    if (a.size() != b.size() || layers == 0 || a.size() % layers != 0) { return INFINITY; }
    const std::size_t width = a.size() / layers;
    double worst            = 0;
    for (std::size_t layer = 0; layer < layers; ++layer) {
        double diff = 0, norm = 0;
        for (std::size_t i = layer * width; i < (layer + 1) * width; ++i) {
            const double d = static_cast<double>(a[i]) - static_cast<double>(b[i]);
            diff += d * d;
            norm += static_cast<double>(b[i]) * static_cast<double>(b[i]);
        }
        worst = std::max(worst, std::sqrt(diff / std::max(norm, 1e-30)));
    }
    return worst;
}

// --blocks: the prompt's hidden states (all ids but the last; the last is the continuation) against the Forward's taps.
bool check_hidden_states(infernix::Engine& engine, const std::vector<infernix::TokenId>& ids, const std::string& path) {
    const auto first_target = static_cast<std::uint32_t>(ids.size() - 1);
    const infernix::ScoreResult plain  = engine.score_tokens(ids, first_target);
    const infernix::ScoreResult hidden = engine.score_tokens(ids, first_target, {.prompt_hidden_states = true});
    const std::size_t layers           = hidden.hidden_state_layers;
    if (layers == 0 || hidden.hidden_states.empty() || hidden.hidden_states.size() % layers != 0) {
        std::printf("FAIL: no hidden states\n");
        return false;
    }
    const std::size_t H = hidden.hidden_states.size() / layers, T = ids.size(), position = T - 2;
    std::ifstream file(path, std::ios::binary);
    std::vector<std::uint16_t> taps(T * layers * 4 * H);
    file.read(reinterpret_cast<char*>(taps.data()), static_cast<std::streamsize>(taps.size() * 2));
    if (!file || file.peek() != std::char_traits<char>::eof()) {
        std::printf("FAIL: %s is not BF16 [%zu positions][%zu layers][4][%zu]\n", path.c_str(), T, layers, H);
        return false;
    }
    // Row L: layer L + 1's mixer input (tap 0), and the last layer's MoE input (tap 2). Position-major, as the forward
    // test writes; the layer-major reading [layer][tap][position][H] is printed beside it for comparison.
    std::vector<float> forward(layers * H), layer_major(layers * H);
    for (std::size_t row = 0; row < layers; ++row) {
        const std::size_t layer = row + 1 < layers ? row + 1 : row, tap = row + 1 < layers ? 0 : 2;
        for (std::size_t h = 0; h < H; ++h) {
            forward[row * H + h]     = bf16_value(taps[((position * layers + layer) * 4 + tap) * H + h]);
            layer_major[row * H + h] = bf16_value(taps[((layer * 4 + tap) * T + position) * H + h]);
        }
    }
    const double against_forward = worst_relative(hidden.hidden_states, forward, layers);
    const double against_misread = worst_relative(hidden.hidden_states, layer_major, layers);
    std::printf("per layer (relative L2, cosine) against the Forward:");
    for (std::size_t row = 0; row < layers; ++row) {
        double diff = 0, norm = 0, dot = 0, own = 0;
        for (std::size_t h = 0; h < H; ++h) {
            const double a = hidden.hidden_states[row * H + h], b = forward[row * H + h];
            diff += (a - b) * (a - b);
            norm += b * b;
            dot += a * b;
            own += a * a;
        }
        std::printf(" %zu:%.3g/%.4f", row, std::sqrt(diff / std::max(norm, 1e-30)), dot / std::sqrt(std::max(norm * own, 1e-30)));
    }
    std::printf("\n");
    std::vector<infernix::TokenId> other = ids;
    other.back()                         = ids.back() == ids[0] ? ids[1] : ids[0];
    const infernix::ScoreResult changed  = engine.score_tokens(other, first_target, {.prompt_hidden_states = true});
    const double against_changed         = worst_relative(changed.hidden_states, hidden.hidden_states, layers);
    const bool same_scores               = plain.logprobs == hidden.logprobs && plain.hidden_states.empty();
    std::printf("hidden states (%zu layers x %zu) at position %zu: worst layer relative L2 against the Forward %.3g "
                "(the layer-major reading of the same file: %.3g); with another continuation token %.3g (%s); scores "
                "%s with and without them\n",
                layers, H, position, against_forward, against_misread, against_changed,
                changed.hidden_states == hidden.hidden_states ? "bit-identical" : "not bit-identical",
                same_scores ? "identical" : "DIFFERENT");
    const bool ok = against_forward <= 1e-2 && against_changed <= 1e-2 && same_scores;
    std::printf("%s\n", ok ? "OK hidden states" : "FAIL: the hidden states differ from the Forward's");
    return ok;
}

// --reserve-fault (RX-302): each of the four result vectors' reserves fails once with std::bad_alloc before the lane
// binds. The error reaches the caller exactly once, the Engine then scores the same window, and its scores equal a
// fresh Engine's (no lane, page or capture stays behind; the next score is not refused as busy).
bool check_reserve_fault(const infernix::EngineOptions& base, const std::vector<infernix::TokenId>& all_ids,
                         std::uint32_t top_k) {
    const std::vector<infernix::TokenId> ids(all_ids.begin(),
                                             all_ids.begin() + static_cast<std::ptrdiff_t>(std::min<std::size_t>(all_ids.size(), 64)));
    infernix::ScoreOptions score;
    score.top_k = top_k;
    infernix::ScoreResult after;
    bool ok = true;
    {
        infernix::Engine engine(base);
        for (std::uint32_t nth = 1; nth <= 4; ++nth) {
            infernix::models::qwen4::testing::set_score_reserve_fault(nth);
            int thrown = 0;
            try {
                (void)engine.score_tokens(ids, 1, score);
            } catch (const std::bad_alloc&) {
                ++thrown;
            } catch (const std::exception& error) {
                std::printf("FAIL: reserve %u: another error: %s\n", nth, error.what());
                ok = false;
            }
            infernix::models::qwen4::testing::set_score_reserve_fault(0);
            std::printf("reserve %u: bad_alloc delivered %d time(s)\n", nth, thrown);
            ok = ok && thrown == 1;
            try {
                after = engine.score_tokens(ids, 1, score);
            } catch (const std::exception& error) {
                std::printf("FAIL: reserve %u: the next score failed: %s\n", nth, error.what());
                return false;
            }
        }
    }
    infernix::Engine fresh(base);
    const infernix::ScoreResult reference = fresh.score_tokens(ids, 1, score);
    const bool same = after.logprobs == reference.logprobs && after.top_ids == reference.top_ids &&
                      after.top_logprobs == reference.top_logprobs && !after.logprobs.empty();
    std::printf("after the failures the same window scores %s a fresh Engine's\n", same ? "identically to" : "DIFFERENTLY from");
    return ok && same;
}

} // namespace

namespace {

// --logits-rows (RX-306): ScoreOptions::logits_positions' rows against the same result's own scores, on one Engine. The
// selection is sparse and adjacent around the 64-column tile edges of a window scoring every position, so it needs 70
// or more ids. Each selected row, taken from the result at its place, must give the scored token's log-probability
// (FP64 log-softmax of the row against the token the window continues with) and, where top-k is requested, name the
// top-1 token as its largest value: a row copied to the wrong place, the wrong column of a tile, or a stale word breaks
// both.
bool check_logits_rows(const infernix::EngineOptions& base, const std::vector<infernix::TokenId>& ids, std::uint32_t top_k) {
    if (ids.size() < 70) {
        std::printf("FAIL: --logits-rows needs at least 70 ids\n");
        return false;
    }
    infernix::Engine engine(base);
    infernix::ScoreOptions options;
    options.top_k = top_k;
    const std::size_t scored = ids.size() - 1;
    for (const std::uint32_t position : {0U, 1U, 2U, 5U, 62U, 63U, 64U, 65U, 66U}) {
        if (position < scored) { options.logits_positions.push_back(position); }
    }
    if (scored > 100) { options.logits_positions.push_back(static_cast<std::uint32_t>(scored - 1)); }
    const infernix::ScoreResult result = engine.score_tokens(ids, 1, options);
    const std::size_t rows = options.logits_positions.size();
    if (result.logits.empty() || result.logits.size() % rows != 0 || result.logprobs.size() != scored) {
        std::printf("FAIL: %zu selected rows came back as %zu words, %zu scored positions\n", rows, result.logits.size(),
                    result.logprobs.size());
        return false;
    }
    const std::size_t vocab = result.logits.size() / rows;
    bool ok                 = true;
    double worst            = 0.0;
    for (std::size_t j = 0; j < rows; ++j) {
        const std::size_t position = options.logits_positions[j];
        const float* row           = result.logits.data() + j * vocab;
        double maximum             = -std::numeric_limits<double>::infinity();
        std::size_t largest        = 0;
        for (std::size_t v = 0; v < vocab; ++v) {
            maximum = std::max(maximum, static_cast<double>(row[v]));
            if (row[v] > row[largest]) { largest = v; }
        }
        double sum = 0.0;
        for (std::size_t v = 0; v < vocab; ++v) { sum += std::exp(static_cast<double>(row[v]) - maximum); }
        const double lse = maximum + std::log(sum);
        // Scored position p (first_target 1) predicts ids[p + 1].
        const auto target = static_cast<std::size_t>(ids[position + 1]);
        const double diff = std::fabs(static_cast<double>(row[target]) - lse - static_cast<double>(result.logprobs[position]));
        worst             = std::max(worst, diff);
        const bool top_ok = top_k == 0 || row[static_cast<std::size_t>(result.top_ids[position * top_k])] == row[largest];
        if (diff > 1e-3 || !top_ok) {
            std::printf("FAIL: row %zu (position %zu): |logprob - (row[target] - lse)| %.3g%s\n", j, position, diff,
                        top_ok ? "" : ", the top-1 token is not the row's largest value");
            ok = false;
        }
    }
    std::printf("%zu selected rows of %zu words each, worst |dlogp| %.3g\n", rows, vocab, worst);
    return ok;
}

} // namespace

int main(int argc, char** argv) {
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    const char* artifact = ::infernix::test::test_env("INFERNIX_QWEN4_ARTIFACT");
    if (artifact == nullptr || argc < 3) {
        std::printf("SKIP: set INFERNIX_QWEN4_ARTIFACT and pass @TOKENS REFERENCE.bin\n");
        return 77;
    }
    std::uint32_t chunk = 256, top_k = 8;
    std::string blocks_path;
    bool fast_paths = true, reserve_fault = false, logits_rows = false, bf16_logits = false;
    std::vector<infernix::FastPath> alone, without;
    for (int i = 3; i < argc; ++i) {
        const std::string option = argv[i];
        if (option == "--no-fast-paths") { // the Forward's kernels: the dump runs none of the default fast paths
            fast_paths = false;
            continue;
        }
        if (option == "--reserve-fault") { // RX-302 only: no reference comparison
            reserve_fault = true;
            continue;
        }
        if (option == "--bf16-logits") { // the head's logits rounded to BF16 (EngineOptions::logits_dtype)
            bf16_logits = true;
            continue;
        }
        if (option == "--logits-rows") { // RX-306 only: no reference comparison
            logits_rows = true;
            continue;
        }
        if (i + 1 >= argc) { break; }
        if (option == "--chunk") { chunk = static_cast<std::uint32_t>(std::stoul(argv[i + 1])); }
        if (option == "--top-k") { top_k = static_cast<std::uint32_t>(std::stoul(argv[i + 1])); }
        if (option == "--blocks") { blocks_path = argv[i + 1]; }
        // Attribution arms (candidates JK-41): --fast-path NAME runs the Forward's kernels plus that path alone
        // (repeatable); --without-fast-path NAME the default route less that path.
        if (option == "--fast-path" || option == "--without-fast-path") {
            const auto path = infernix::parse_fast_path(argv[i + 1]);
            if (!path) {
                std::printf("FAIL: unknown fast path %s\n", argv[i + 1]);
                return 1;
            }
            (option == "--fast-path" ? alone : without).push_back(*path);
        }
        ++i;
    }
    if (!alone.empty()) { fast_paths = false; }
    try {
        const auto ids = read_ids(argv[1]);
        if (ids.size() < 2) {
            std::printf("FAIL: fewer than two ids to score\n");
            return 1;
        }

        infernix::EngineOptions options;
        options.artifact_path = artifact;
        if (const char* ngram = ::infernix::test::test_env("INFERNIX_QWEN4_NGRAM")) { options.ngram_volume_path = ngram; }
        if (const char* mib = ::infernix::test::test_env("INFERNIX_EXPERT_RAM_MIB")) { options.expert_ram_bytes = std::stoull(mib) << 20; }
        options.purpose       = infernix::EnginePurpose::CausalScoring;
        options.max_context   = static_cast<std::uint32_t>(ids.size());
        options.prefill_chunk = chunk;
        options.kv_cache      = infernix::KvCacheStorage::Int8Group64;
        options.fast_paths    = fast_paths;
        if (bf16_logits) { options.logits_dtype = infernix::LogitsDtype::BF16; }
        options.fast_path_candidates = alone;
        options.fast_path_exclusions = without;
        if (reserve_fault) {
            const bool ok = check_reserve_fault(options, ids, top_k);
            std::printf("%s\n", ok ? "OK reserve faults" : "FAIL: a failed result reserve left the Engine changed");
            return ok ? 0 : 1;
        }
        if (logits_rows) {
            const bool ok = check_logits_rows(options, ids, top_k);
            std::printf("%s\n", ok ? "OK logits rows" : "FAIL: a selected logits row disagrees with the scored position");
            return ok ? 0 : 1;
        }
        // The comparison against the dump (the cases above read no reference).
        std::ifstream reference(argv[2], std::ios::binary);
        std::int32_t header[2] = {0, 0};
        reference.read(reinterpret_cast<char*>(header), sizeof(header));
        const std::int32_t vocab = header[0], rows = header[1];
        if (!reference || ids.size() < 2 || rows < static_cast<std::int32_t>(ids.size()) - 1) {
            std::printf("FAIL: the reference does not hold a row per scored position (%d rows, %zu ids)\n", rows,
                        ids.size());
            return 1;
        }
        infernix::Engine engine(options);
        {
            const infernix::LoadSummary load = engine.load_summary();
            const auto join = [](const std::vector<std::string>& names) {
                std::string out;
                for (const std::string& name : names) { out += (out.empty() ? "" : ", ") + name; }
                return out.empty() ? std::string("none") : out;
            };
            std::printf("fast paths: %s (applicable: %s)\n", join(load.fast_paths).c_str(),
                        join(load.fast_paths_applicable).c_str());
        }
        infernix::ScoreOptions score;
        score.top_k = top_k;
        const infernix::ScoreResult result = engine.score_tokens(ids, 1, score);

        const std::size_t positions = ids.size() - 1;
        std::vector<float> row(static_cast<std::size_t>(vocab));
        double sum_abs = 0, max_abs = 0, nll = 0, reference_nll = 0;
        std::size_t top1 = 0, topk_checked = 0, topk_equal = 0;
        for (std::size_t p = 0; p < positions; ++p) {
            reference.read(reinterpret_cast<char*>(row.data()), static_cast<std::streamsize>(row.size() * sizeof(float)));
            if (!reference) { throw std::runtime_error("the reference ends early"); }
            const double maximum = *std::max_element(row.begin(), row.end());
            double sum           = 0;
            for (const float v : row) { sum += std::exp(static_cast<double>(v) - maximum); }
            const double lse    = maximum + std::log(sum);
            const double target = static_cast<double>(row[static_cast<std::size_t>(ids[p + 1])]) - lse;
            const double diff   = std::abs(static_cast<double>(result.logprobs[p]) - target);
            sum_abs += diff;
            max_abs = std::max(max_abs, diff);
            nll -= result.logprobs[p];
            reference_nll -= target;
            std::vector<std::int32_t> order(row.size());
            std::iota(order.begin(), order.end(), 0);
            std::partial_sort(order.begin(), order.begin() + top_k + 1, order.end(),
                              [&](std::int32_t a, std::int32_t b) { return row[a] > row[b] || (row[a] == row[b] && a < b); });
            top1 += result.top_ids[p * top_k] == order[0] ? 1U : 0U;
            // Ranks the reference separates by more than a rounding (0.05 in logit) must agree.
            bool separated = true;
            for (std::uint32_t k = 0; k < top_k; ++k) { separated = separated && row[order[k]] - row[order[k + 1]] > 0.05F; }
            if (separated) {
                ++topk_checked;
                topk_equal += std::equal(order.begin(), order.begin() + top_k, result.top_ids.begin() + static_cast<std::ptrdiff_t>(p * top_k))
                                  ? 1U
                                  : 0U;
            }
        }
        const double mean_abs = sum_abs / static_cast<double>(positions);
        std::printf("scored %zu positions (chunk %u): perplexity %.4f (reference %.4f); |logprob - reference| mean %.5f "
                    "max %.4f; top-1 agreement %.2f %%; top-%u ids equal at %zu of %zu separated positions\n",
                    positions, chunk, std::exp(nll / static_cast<double>(positions)),
                    std::exp(reference_nll / static_cast<double>(positions)), mean_abs, max_abs,
                    100.0 * static_cast<double>(top1) / static_cast<double>(positions), top_k, topk_equal, topk_checked);
        const bool ok = result.logprobs.size() == positions && result.top_ids.size() == positions * top_k &&
                        mean_abs < 0.02 && 100 * top1 >= 98 * positions && topk_equal == topk_checked;
        std::printf("%s\n", ok ? "OK" : "FAIL: the Engine's scores differ from the Forward's");
        bool hidden_ok = true;
        if (!blocks_path.empty()) { hidden_ok = check_hidden_states(engine, ids, blocks_path); }
        return ok && hidden_ok ? 0 : 1;
    } catch (const std::exception& error) {
        std::printf("FAIL: %s\n", error.what());
        return 1;
    }
}
