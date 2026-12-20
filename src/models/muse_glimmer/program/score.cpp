// Muse Glimmer 1.5's causal scoring (program.h): one window at a time on lane 0, over the calls generation's prompts take.
// The head runs over a call's columns score_rows at a time; each tile's statistics stay on the device until the call's end.

#include "infernix/ops/argmax.h"
#include "infernix/ops/logits_validity.h"
#include "infernix/ops/target_logprobs.h"
#include "infernix/ops/top_logprobs.h"
#include "models/muse_glimmer/program/program.h"
#include "models/score_logits.h"

#include <algorithm>
#include <bit>
#include <span>
#include <stdexcept>

namespace infernix::models::muse_glimmer {
namespace {

constexpr int kVocab = static_cast<int>(kTargetVocabSize);

[[nodiscard]] bool valid_token(TokenId token) noexcept { return token >= 0 && token < kVocab; }

// A call's statistics: `rows` values a column, I32 ids and FP32 log-probabilities.
struct Columns {
    int rows = 0;
    DeviceBuffer ids, values;

    Columns(std::size_t values_a_column, std::uint32_t columns) : rows(static_cast<int>(values_a_column)) {
        if (rows == 0) { return; }
        ids    = DeviceBuffer(values_a_column * columns * 4);
        values = DeviceBuffer(values_a_column * columns * 4);
    }
    [[nodiscard]] Tensor tile(const DeviceBuffer& plane, DType type, std::uint32_t first, std::uint32_t count) const {
        return {static_cast<std::int32_t*>(plane.p) + static_cast<std::size_t>(first) * rows, type, {rows, static_cast<int>(count)}};
    }
};

} // namespace

ScoreResult Program::causal_score(PreparedPrompt&& prompt, std::uint32_t first, const ScoreOptions& o) {
    require_idle("a score");
    if (has_context_transaction() || std::ranges::any_of(lanes_, [](const Lane& l) { return l.active; })) {
        throw std::logic_error("Muse Glimmer: scoring needs idle lanes");
    }
    const auto data = std::move(prompt).take();
    if (!data || first == 0 || first >= data->token_ids.size() || data->token_ids.size() > plan_.spec.context ||
        !std::ranges::all_of(data->token_ids, valid_token) || !std::ranges::all_of(o.candidates, valid_token)) {
        throw std::invalid_argument("Muse Glimmer: invalid scoring tokens");
    }
    const std::vector<TokenId>& tokens = data->token_ids;
    const std::size_t scored           = tokens.size() - first;
    if (o.top_k > kMaximumScoreTopTokens || o.candidates_per_position > kMaximumScoreTopTokens ||
        o.candidates.size() != scored * o.candidates_per_position ||
        (!o.logits_positions.empty() && o.logits_positions.back() >= scored)) {
        throw std::invalid_argument("Muse Glimmer: an invalid scoring output shape");
    }
    std::uint32_t hidden_at = first - 1;
    if (o.hidden_states_at_last_user_end) {
        const auto end = ablate::last_user_end_in_prompt(std::span<const TokenId>(tokens), first, turn_tokens_, {},
                                                         [](std::uint64_t, std::uint64_t through) { return through; });
        if (!o.prompt_hidden_states || !o.prompt_templated || !end) {
            throw std::invalid_argument("hidden states at the last user message's end need a templated prompt with a user message "
                                        "and the prompt's hidden states");
        }
        hidden_at = *end;
    }
    ScoreResult r;
    if (!o.argmax_only) { r.logprobs.resize(scored); }
    r.top_ids.resize(scored * (o.argmax_only ? 1 : o.top_k));
    r.top_logprobs.resize(o.argmax_only ? 0 : scored * o.top_k);
    r.candidate_logprobs.resize(scored * o.candidates_per_position);
    r.logits.resize(score_logits_words(o.logits_positions.size(), kVocab));
    static_assert(sizeof(TokenId) == 4);
    const std::uint32_t rows = std::min(logit_rows_limit(), plan_.spec.chunk);
    const Columns targets(o.argmax_only ? 0 : 1, plan_.spec.chunk), candidates(o.candidates_per_position, plan_.spec.chunk),
        tops(o.argmax_only ? 1 : o.top_k, plan_.spec.chunk);
    const DeviceBuffer invalid(4), columns(static_cast<std::size_t>(plan_.spec.chunk) * kTargetHiddenSize * 2);
    CUDA_CHECK(cudaMemsetAsync(invalid.p, 0, 4, device_.stream));
    ScoreLogitsCursor cursor(o.logits_positions);
    std::vector<ScoreLogitsRun> selected;

    // The last token is a target only.
    const auto inputs = static_cast<std::uint32_t>(tokens.size() - 1);
    auto permit       = make_room(pages_through(inputs)) ? pool_->reserve(pages_through(inputs)) : std::nullopt;
    if (!permit) { throw runtime::RecoverableExecutionError("Muse Glimmer: no pages for the scoring window"); }
    Lane& l  = lanes_.front();
    l        = {};
    l.permit = std::move(*permit);
    l.tokens.assign(tokens.begin(), tokens.end() - 1);
    l.prompt = inputs;
    l.media  = data->media;
    l.epoch  = ++epoch_;
    l.active = true;
    const SequenceHandle s{this, 0, l.epoch};
    clear_unpackable(0);
    constexpr std::size_t kHiddenValues = std::size_t{kTargetLayers} * kTargetHiddenSize;
    DeviceBuffer hidden;
    if (o.prompt_hidden_states) { hidden = DeviceBuffer(kHiddenValues * sizeof(std::uint16_t)); }
    try {
        const std::uint32_t begin = first - 1; // the input whose logits score the first target
        while (l.processed < inputs) {
            const std::uint32_t at = l.processed;
            if (at < begin) { // context only: no head
                const std::uint32_t stop = at < hidden_at ? hidden_at : begin;
                prompt_call(s, std::min(plan_.spec.chunk, stop - at), 0, at == hidden_at ? hidden.p : nullptr);
                continue;
            }
            const std::uint32_t n = std::min(plan_.spec.chunk, inputs - at), offset = at - begin;
            const auto upload     = [&](const Columns& to, const TokenId* ids) {
                if (to.rows != 0) { upload_pinned(to.ids.p, ids, static_cast<std::size_t>(n) * to.rows * 4, device_.stream); }
            };
            upload(targets, tokens.data() + at + 1);
            upload(candidates, o.candidates.data() + static_cast<std::size_t>(offset) * o.candidates_per_position);
            prompt_call(s, n, 0, at == hidden_at ? hidden.p : nullptr, columns.p);
            for (std::uint32_t c = 0; c < n; c += rows) {
                const std::uint32_t count = std::min(rows, n - c);
                Tensor out                = logits(count);
                const Tensor from(static_cast<std::uint16_t*>(columns.p) + static_cast<std::size_t>(c) * kTargetHiddenSize, DType::BF16,
                                  {static_cast<int>(kTargetHiddenSize), static_cast<int>(count)});
                trunk_.head(from, out, plan_.workspace.bind(backing_), device_.stream);
                ops::flag_invalid_logit_columns(out, kVocab, static_cast<std::int32_t*>(invalid.p), device_.stream);
                for (const Columns* given : {&targets, &candidates}) {
                    if (given->rows == 0) { continue; }
                    Tensor values = given->tile(given->values, DType::FP32, c, count);
                    ops::target_logprobs(out, given->tile(given->ids, DType::I32, c, count), kVocab, values, device_.stream);
                }
                if (tops.rows != 0) {
                    Tensor ids = tops.tile(tops.ids, DType::I32, c, count), values = tops.tile(tops.values, DType::FP32, c, count);
                    if (o.argmax_only) {
                        Tensor row = ids.view({static_cast<int>(count)});
                        ops::argmax(out, row, kVocab, device_.stream);
                    } else {
                        ops::top_logprobs(out, kVocab, ids, values, device_.stream);
                    }
                }
                cursor.tile(offset + c, count, selected);
                if (selected.empty()) { continue; }
                sync();
                for (const auto& run : selected) {
                    CUDA_CHECK(cudaMemcpy(r.logits.data() + run.row * kVocab, static_cast<const float*>(out.data) + run.column * kVocab,
                                          run.count * kVocab * sizeof(float), cudaMemcpyDeviceToHost));
                }
            }
            sync();
            const auto read = [&](const Columns& of, const DeviceBuffer& plane, auto& into) {
                if (into.empty()) { return; }
                const std::size_t values = static_cast<std::size_t>(n) * of.rows;
                CUDA_CHECK(cudaMemcpy(into.data() + static_cast<std::size_t>(offset) * of.rows, plane.p, values * 4, cudaMemcpyDeviceToHost));
            };
            read(targets, targets.values, r.logprobs);
            read(candidates, candidates.values, r.candidate_logprobs);
            read(tops, tops.ids, r.top_ids);
            read(tops, tops.values, r.top_logprobs);
        }
        sync();
        std::int32_t refused = 0;
        invalid.copy_to_host(&refused, 4);
        if (refused != 0) { throw runtime::RecoverableExecutionError("Muse Glimmer: non-finite scoring logits"); }
        if (const auto at = unpackable_at(0)) {
            throw runtime::RecoverableExecutionError("Muse Glimmer: --kv-dtype bf16p: the K or V row at position " + std::to_string(*at) +
                                                     " has no packed form (--kv-dtype bf16 stores every row)");
        }
        if (o.prompt_hidden_states) {
            std::vector<std::uint16_t> raw(kHiddenValues);
            hidden.copy_to_host(raw.data(), raw.size() * sizeof(raw[0]));
            r.hidden_states.reserve(raw.size());
            for (const std::uint16_t v : raw) { r.hidden_states.push_back(std::bit_cast<float>(std::uint32_t{v} << 16)); }
            r.hidden_state_layers = kTargetLayers;
        }
    } catch (...) {
        (void)cudaStreamSynchronize(device_.stream);
        l = {};
        throw;
    }
    l = {};
    return r;
}

} // namespace infernix::models::muse_glimmer
