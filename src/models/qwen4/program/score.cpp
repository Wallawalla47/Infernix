// Teacher-forced causal scoring for Qwen4 (EnginePurpose::CausalScoring; infernix-perplexity): the
// prompt is prefilled on lane 0 through the generation path itself (expert cache, SSD tier, expert
// streaming and layer walks included), every call keeping its final residuals; the final mixer and the
// LM head then run over the saved residuals in tiles of kScoreTileColumns, producing each target's
// log-probability, the top_k distribution and the candidates' log-probabilities from its logits (FP32, or BF16).

#include "models/qwen4/program/program_impl.h"

#include "infernix/ops/target_logprobs.h"
#include "infernix/ops/top_logprobs.h"
#include "models/ablate/turns.h"

#include "models/qwen4/program/prefix/test_taps.h"
#include "models/score_logits.h"
#include "core/copy_batch.h"

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cstring>
#include <functional>
#include <stdexcept>
#include <utility>
#include <vector>

namespace infernix::models::qwen4 {

namespace {
std::atomic<std::uint32_t> score_reserve_countdown{0};
} // namespace

namespace testing {
void set_score_reserve_fault(std::uint32_t nth) noexcept { score_reserve_countdown.store(nth); }
bool take_score_reserve_fault() noexcept {
    std::uint32_t left = score_reserve_countdown.load(std::memory_order_relaxed);
    while (left != 0) {
        if (score_reserve_countdown.compare_exchange_weak(left, left - 1)) { return left == 1; }
    }
    return false;
}
} // namespace testing

} // namespace infernix::models::qwen4

namespace infernix::models::qwen4::detail {

std::optional<ScoreWindow> ProgramImpl::score_window(const PreparedPrompt& prompt, std::uint32_t first_target,
                                                     const ScoreOptions& options) const {
    const auto& data = qwen3_5::PreparedPromptAccess::view(prompt);
    const std::size_t n = data.token_ids.size();
    if (data.has_media() || n < 2 || n > options_.max_context || first_target == 0 || first_target >= n) { return std::nullopt; }
    ScoreWindow window{.tokens = std::span<const TokenId>(data.token_ids), .first_target = first_target, .read_at = first_target - 1U,
                       .prompt_end = score_prompt_end(first_target, options.shared_prompt)};
    if (options.hidden_states_at_last_user_end) {
        if (options_.gate_open_token < 0) { return std::nullopt; }
        const auto end = ablate::last_user_end_in_prompt(window.tokens, first_target,
                                                         {.open = options_.gate_open_token, .user = options_.gate_user_token,
                                                          .end = options_.gate_end_token, .tool = options_.gate_tool_token},
                                                         {}, [](std::uint64_t cumulative, std::uint64_t) { return cumulative; });
        if (!end) { return std::nullopt; }
        window.read_at = *end;
    }
    return window;
}

void ProgramImpl::expect_score(const PreparedPrompt& window, std::uint32_t first_target, const ScoreOptions& options,
                               const PreparedPrompt* next, std::uint32_t next_first, const ScoreOptions* next_options) {
    score_plan_.reset();
    if (!score_beginning_) { return; }
    const auto here = score_window(window, first_target, options);
    if (!here) { return; } // causal_score refuses it
    std::optional<ScoreWindow> after;
    if (next != nullptr && next_options != nullptr) { after = score_window(*next, next_first, *next_options); }
    score_plan_ = score_beginning_->begin(*here, after ? &*after : nullptr);
}

void ProgramImpl::copy_score_state(bool save) {
    const std::vector<DeviceRange> ranges = state_ranges(0, true);
    const auto padded = [](std::size_t bytes) { return (bytes + 255U) / 256U * 256U; };
    if (!score_state_) {
        std::size_t bytes = 0;
        for (const DeviceRange& range : ranges) { bytes += padded(range.bytes); }
        score_state_.emplace(bytes);
    }
    auto* host = static_cast<std::byte*>(score_state_->data());
    CopyBatch copies(device_.stream, CopyBatch::Destinations::Distinct);
    for (const DeviceRange& range : ranges) {
        if (save) {
            copies.add(host, range.data, range.bytes);
        } else {
            copies.add(range.data, host, range.bytes);
        }
        host += padded(range.bytes);
    }
    copies.flush();
}

ScoreResult ProgramImpl::causal_score(PreparedPrompt&& prompt, std::uint32_t first_target, const ScoreOptions& options) {
    const auto expected = std::exchange(score_plan_, std::nullopt);
    if (!options_.causal_scoring) { throw std::logic_error("Qwen4: the Program was not built for causal scoring"); }
    if (in_transaction() || pending_transaction_ != 0 || walk_.active ||
        std::any_of(lanes_.begin(), lanes_.end(), [](const Lane& lane) { return lane.phase != Phase::Free; })) {
        throw std::logic_error("Qwen4: causal scoring needs an idle Program");
    }
    const auto& data = qwen3_5::PreparedPromptAccess::view(prompt);
    if (data.has_media()) { throw std::invalid_argument("causal scoring accepts text tokens only"); }
    const std::size_t n = data.token_ids.size();
    if (n < 2 || n > options_.max_context) { throw std::invalid_argument("causal score token count must be in [2,max_context]"); }
    if (first_target == 0 || first_target >= n) {
        throw std::invalid_argument("causal score first_target is outside the token window");
    }
    const std::uint32_t top_k = options.top_k, per_position = options.candidates_per_position;
    const std::size_t scored  = n - first_target;
    if (top_k > kMaximumScoreTopTokens || per_position > kMaximumScoreTopTokens ||
        options.candidates.size() != scored * per_position) {
        throw std::invalid_argument("causal score distribution outputs have an invalid shape");
    }
    for (const TokenId candidate : options.candidates) {
        if (candidate < 0 || candidate >= token_domain_) {
            throw std::invalid_argument("causal score candidate is not a public token");
        }
    }
    const std::vector<TokenId> tokens(data.token_ids.begin(), data.token_ids.end());
    // ScoreOptions::hidden_states_at_last_user_end: the last user message's end inside the prompt part.
    std::int64_t hidden_position = -1;
    if (options.hidden_states_at_last_user_end) {
        if (!options.prompt_hidden_states || !options.prompt_templated) {
            throw std::invalid_argument("hidden states at the last user message's end need a templated prompt's hidden states");
        }
        // Only the prompt before first_target counts: a user turn of the continuation is no prompt message. A text window
        // has no media items.
        const ablate::TurnTokens turn_tokens{.open = options_.gate_open_token,
                                             .user = options_.gate_user_token,
                                             .end  = options_.gate_end_token,
                                             .tool = options_.gate_tool_token};
        const std::optional<std::uint32_t> end =
            options_.gate_open_token < 0
                ? std::nullopt
                : ablate::last_user_end_in_prompt(std::span<const TokenId>(data.token_ids), first_target, turn_tokens, {},
                                                  [](std::uint64_t cumulative, std::uint64_t) { return cumulative; });
        if (!end) {
            throw std::invalid_argument("hidden states at the last user message's end: the prompt has no user message");
        }
        hidden_position = *end;
    }

    // Every allocation that can fail comes before the lane binds: a throw after it must unwind through the cleanup below.
    ScoreResult output;
    const auto reserve = [](auto& vector, std::size_t count) {
        if (testing::take_score_reserve_fault()) { throw std::bad_alloc(); }
        vector.reserve(count);
    };
    reserve(output.logprobs, scored);
    reserve(output.top_ids, scored * top_k);
    reserve(output.top_logprobs, scored * top_k);
    reserve(output.candidate_logprobs, scored * per_position);
    // ScoreOptions::logits_positions' rows are sized once, with the other outputs, and written through a cursor
    // (candidates RX-306). The Engine has checked the positions; the cursor relies on that order, so a Program caller is
    // held to it too.
    const auto vocab_size = static_cast<std::size_t>(vocab_);
    if (std::ranges::adjacent_find(options.logits_positions, std::ranges::greater_equal{}) != options.logits_positions.end() ||
        (!options.logits_positions.empty() && options.logits_positions.back() >= scored)) {
        throw std::invalid_argument("causal score logits positions must be strictly ascending scored positions");
    }
    if (!options.logits_positions.empty()) {
        reserve(output.logits, score_logits_words(options.logits_positions.size(), vocab_size));
    }
    ScoreLogitsCursor logits_cursor(options.logits_positions);
    std::vector<ScoreLogitsRun> logits_runs;
    // The host memory the tile's logits copies write: it outlives the unwind's stream synchronization below.
    std::vector<std::pair<std::size_t, std::vector<std::uint16_t>>> bf16_columns; // a column each

    // The prompt binds and prefills with no generated token (candidates RX-304): a scored prompt's calls project no head
    // and its final call samples nothing; the lossless route keeps the sampled one-token prefill, whose token is
    // discarded.
    std::optional<ScoreWindow> window;
    ScoreBeginning::Plan beginning;
    if (score_beginning_) {
        window        = score_window(prompt, first_target, options).value();
        window->tokens = tokens; // the prompt moves on
        beginning     = expected ? *expected : score_beginning_->begin(*window, nullptr);
        // The pages of the beginning stay; without one the last window's go.
        score_pages_.resize(std::min(score_pages_.size(), static_cast<std::size_t>(beginning.resumed) / kPagedKVPageSize));
    }
    runtime::ResolvedExecutionOptions execution;
    execution.requested_output_tokens = 1;
    execution.allow_prefix_reuse      = false;
    RequestBasePlan base = plan_request(std::move(prompt), execution);
    const std::vector<SourceCandidate> sources = hybrid_sources(base, nullptr);
    if (sources.empty()) { throw std::logic_error("Qwen4: causal scoring has no binding source"); }
    if (!start_binding(base, runtime::LaneId{0}, sources.back(), nullptr).reserved) {
        throw std::runtime_error("Qwen4: the KV cache cannot hold the scored window");
    }
    const ContextProgress bound = poll_context(runtime::CancellationFlagView{});
    if (!bound.complete || !bound.sequence) {
        release(0);
        throw std::logic_error("Qwen4: the scored prompt did not bind");
    }
    const SequenceHandle sequence = *bound.sequence;

    std::optional<PendingBatch> pending; // only the lossless route's prefill samples (every other route is headless)
    // The bound sequence is released exactly once, on success or failure: a sampled prompt's pending token is discarded
    // with its lane, one that sampled nothing is aborted.
    bool released = false;
    // What the release reports: a lane that was not consumed, or the device failure it hit (generation reads the same
    // result at engine_core.h's release sites); the success path throws it instead of returning a result over a lane
    // in an unknown state (DR-911), the failure path keeps its own error.
    const auto release_sequence = [&]() noexcept -> std::exception_ptr {
        if (std::exchange(released, true)) { return {}; }
        const char* const unconsumed = "Qwen4: the scored sequence could not be released";
        if (pending) {
            if (discard(std::move(*pending)).status != runtime::ConsumeStatus::Consumed) {
                return std::make_exception_ptr(std::logic_error(unconsumed));
            }
            return {};
        }
        const AbortResult aborted = abort(sequence);
        if (aborted.device_error) { return aborted.device_error; }
        if (aborted.status != runtime::ConsumeStatus::Consumed) { return std::make_exception_ptr(std::logic_error(unconsumed)); }
        return {};
    };
    try {
        if (window) {
            // The calls that this window has alone, from the kept state on.
            Lane& lane = lanes_[0];
            if (beginning.resumed != 0) { copy_score_state(false); }
            lane.state_tokens = lane.counted_tokens = beginning.resumed;
            const bool cut    = window->prompt_end > beginning.resumed;
            lane.calls        = prefix::segment_ends(beginning.resumed, static_cast<std::uint32_t>(n), static_cast<std::uint32_t>(chunk_),
                                                     std::span<const std::uint32_t>(&window->prompt_end, cut ? 1U : 0U));
            lane.next_call    = 0;
        }
        scoring_ = true;
        // ScoreOptions::prompt_hidden_states: the call holding the last prompt position captures it (set_hidden_capture).
        if (options.prompt_hidden_states) {
            score_hidden_position_ = static_cast<std::int64_t>(first_target) - 1;
            if (options.hidden_states_at_last_user_end) { score_hidden_position_ = hidden_position; }
            score_hidden_rows_.assign(c_.stored_layers(), 0);
        }
        for (;;) {
            if (beginning.save != 0 && lanes_[0].state_tokens == beginning.save) {
                copy_score_state(true);
                score_beginning_->saved(beginning.save);
            }
            PrefillProgress progress = advance_prefill(sequence, nullptr);
            if (progress.complete) {
                if (progress.pending) { pending.emplace(std::move(*progress.pending)); }
                break;
            }
        }
        scoring_               = false;
        score_hidden_position_ = -1;
        check_device_error();
        if (options.prompt_hidden_states) {
            if (std::any_of(score_hidden_rows_.begin(), score_hidden_rows_.end(), [](std::uint8_t n) { return n != 1; })) {
                throw std::logic_error("Qwen4: the scored prompt's hidden states were not captured once per layer");
            }
            // A row a stored layer: a loop's core layers give their last pass's output (Forward::capture_hidden).
            const std::size_t values = static_cast<std::size_t>(c_.hidden_size) * c_.stored_layers();
            std::vector<std::uint16_t> raw(values);
            CUDA_CHECK(cudaMemcpyAsync(raw.data(), score_hidden_.p, 2 * values, cudaMemcpyDeviceToHost, device_.stream));
            device_.synchronize();
            output.hidden_states.resize(values);
            output.hidden_state_layers = c_.stored_layers();
            for (std::size_t i = 0; i < values; ++i) {
                const std::uint32_t bits = std::uint32_t{raw[i]} << 16U;
                std::memcpy(&output.hidden_states[i], &bits, sizeof(bits));
            }
        }

        // Position p's logits (p in [first_target - 1, n - 2]) predict token p + 1.
        const cudaStream_t s = device_.stream;
        constexpr auto tile  = static_cast<std::size_t>(kScoreTileColumns);
        auto* io             = static_cast<std::int32_t*>(score_io_.p);
        auto* host           = static_cast<std::int32_t*>(score_host_.data());
        // Word offsets in score_io_ / score_host_ (kScoreIoWords).
        const std::size_t targets_at = 0, logprobs_at = tile, top_ids_at = 2 * tile,
                          top_logprobs_at = top_ids_at + kMaximumScoreTopTokens * tile,
                          candidates_at   = top_logprobs_at + kMaximumScoreTopTokens * tile,
                          candidate_logprobs_at = candidates_at + kMaximumScoreTopTokens * tile;
        for (std::size_t first = first_target - 1; first + 1 < n; first += tile) {
            const auto columns = static_cast<std::int32_t>(std::min(tile, n - 1 - first));
            const std::size_t done = output.logprobs.size(); // scored positions before this tile
            std::copy_n(tokens.begin() + static_cast<std::ptrdiff_t>(first + 1), columns, host + targets_at);
            if (per_position > 0) {
                std::copy_n(options.candidates.begin() + static_cast<std::ptrdiff_t>(done * per_position),
                            static_cast<std::size_t>(columns) * per_position, host + candidates_at);
            }
            CUDA_CHECK(cudaMemcpyAsync(io, host, 4ULL * kScoreIoWords, cudaMemcpyHostToDevice, s));
            // The head's logits: FP32, or BF16 (the lossless head writes BF16 directly; elsewhere each FP32 sum
            // rounds once).
            const bool bf16 = options_.bf16_logits;
            Tensor logits   = bf16 ? Tensor(score_logits16_.p, DType::BF16, {vocab_, columns})
                                   : Tensor(score_logits_.p, DType::FP32, {vocab_, columns});
            if (bf16 && !c_.lossless) {
                Tensor wide(score_logits_.p, DType::FP32, {vocab_, columns});
                forward_->head_logits(score_residuals(static_cast<std::int32_t>(first), columns), wide);
                ops::cast_fp32_to_bf16(wide, logits, s);
            } else {
                forward_->head_logits(score_residuals(static_cast<std::int32_t>(first), columns), logits);
            }
            Tensor targets(io + targets_at, DType::I32, {1, columns});
            Tensor logprobs(io + logprobs_at, DType::FP32, {1, columns});
            ops::target_logprobs(logits, targets, token_domain_, logprobs, s);
            if (top_k > 0) {
                Tensor ids(io + top_ids_at, DType::I32, {static_cast<std::int32_t>(top_k), columns});
                Tensor values(io + top_logprobs_at, DType::FP32, {static_cast<std::int32_t>(top_k), columns});
                ops::top_logprobs(logits, token_domain_, ids, values, s);
            }
            if (per_position > 0) {
                Tensor ids(io + candidates_at, DType::I32, {static_cast<std::int32_t>(per_position), columns});
                Tensor values(io + candidate_logprobs_at, DType::FP32, {static_cast<std::int32_t>(per_position), columns});
                ops::target_logprobs(logits, ids, token_domain_, values, s);
            }
            CUDA_CHECK(cudaMemcpyAsync(host, io, score_io_.bytes, cudaMemcpyDeviceToHost, s));
            // ScoreOptions::logits_positions in this tile: the whole logits column (BF16 widened exactly).
            // The tile's selected columns, each written to the preallocated result's row where the cursor stands. BF16
            // columns copy to host first and widen exactly after the stream completes.
            const std::size_t vocab = vocab_size;
            bf16_columns.clear();
            logits_cursor.tile(done, static_cast<std::size_t>(columns), logits_runs);
            for (const ScoreLogitsRun& run : logits_runs) {
                const std::size_t base = run.row * vocab;
                if (output.logits.size() != base) { throw std::logic_error("Qwen4: the logits cursor is out of step"); }
                output.logits.resize(base + vocab); // inside the reserved capacity
                if (!bf16) {
                    CUDA_CHECK(cudaMemcpyAsync(output.logits.data() + base,
                                               static_cast<const float*>(score_logits_.p) + run.column * vocab,
                                               vocab * sizeof(float), cudaMemcpyDeviceToHost, s));
                } else {
                    bf16_columns.emplace_back(base, std::vector<std::uint16_t>(vocab));
                    CUDA_CHECK(cudaMemcpyAsync(bf16_columns.back().second.data(),
                                               static_cast<const std::uint16_t*>(score_logits16_.p) + run.column * vocab,
                                               vocab * sizeof(std::uint16_t), cudaMemcpyDeviceToHost, s));
                }
            }
            device_.synchronize();
            for (const auto& [base, raw] : bf16_columns) {
                for (std::size_t v = 0; v < vocab; ++v) {
                    const std::uint32_t bits = std::uint32_t{raw[v]} << 16U;
                    std::memcpy(&output.logits[base + v], &bits, sizeof(bits));
                }
            }
            const auto* floats = reinterpret_cast<const float*>(host);
            output.logprobs.insert(output.logprobs.end(), floats + logprobs_at, floats + logprobs_at + columns);
            output.top_ids.insert(output.top_ids.end(), host + top_ids_at,
                                  host + top_ids_at + static_cast<std::size_t>(columns) * top_k);
            output.top_logprobs.insert(output.top_logprobs.end(), floats + top_logprobs_at,
                                       floats + top_logprobs_at + static_cast<std::size_t>(columns) * top_k);
            output.candidate_logprobs.insert(output.candidate_logprobs.end(), floats + candidate_logprobs_at,
                                             floats + candidate_logprobs_at + static_cast<std::size_t>(columns) * per_position);
        }
        if (options_.kv_cache == KvCacheStorage::Bf16Packed && std::exchange(*unpackable_flag(0), 0) != 0) {
            throw std::runtime_error("a K or V row of the scored text has more values outside its exponent window than "
                                     "--kv-dtype bf16p can store exactly (--kv-dtype bf16 stores every row)");
        }
        if (window) { score_pages_ = std::exchange(lanes_[0].pages, {}); }
        if (const std::exception_ptr failure = release_sequence()) { std::rethrow_exception(failure); }
        if (window) { score_beginning_->finish(*window); }
    } catch (...) {
        score_pages_.clear();
        scoring_               = false;
        score_hidden_position_ = -1;
        // A tile's logits copies may still be in flight into the result and the staging above, which outlive this
        // block: the stream finishes (or its error is already the one thrown) before the lane goes.
        try { device_.synchronize(); } catch (...) {}
        (void)release_sequence();
        throw;
    }
    return output;
}

} // namespace infernix::models::qwen4::detail
