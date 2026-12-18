#include "models/inkling2/program/program_impl.h"
#include "models/score_logits.h"
#include "infernix/ops/logits_validity.h"

namespace infernix::models::inkling2::detail {

ScoreResult ProgramImpl::causal_score(PreparedPrompt&& prompt, std::uint32_t first_target, const ScoreOptions& options) {
    if (!o_.causal_scoring) { throw std::logic_error("Inkling 2: causal scoring needs a scoring Program"); }
    if (binding_ || pending_ || std::any_of(lanes_.begin(), lanes_.end(), [](const Lane& l) { return l.bound; })) {
        throw std::logic_error("Inkling 2: causal scoring needs an idle Program");
    }
    std::unique_ptr<PreparedPromptData> data = std::move(prompt).take();
    const std::vector<TokenId>& tokens       = data->token_ids;
    const auto n                             = static_cast<std::uint32_t>(tokens.size());
    if (n < 2 || first_target == 0 || first_target >= n || n > o_.max_context) {
        throw std::invalid_argument("Inkling 2: scoring needs 2..max_context tokens and 0 < first_target < count");
    }
    if (options.candidates.size() != static_cast<std::size_t>(options.candidates_per_position) * (n - first_target)) {
        throw std::invalid_argument("Inkling 2: candidates must hold candidates_per_position for each scored position");
    }
    // A candidate outside the vocabulary is refused before the forward, as on the other families (RX-23).
    for (const TokenId candidate : options.candidates) {
        if (candidate < 0 || candidate >= vocab_) {
            throw std::invalid_argument("causal score candidate is not a public token");
        }
    }
    std::shared_ptr<const std::vector<PromptImage>> images;
    if (!data->images.empty()) {
        check_images(data->images, n);
        images = std::make_shared<const std::vector<PromptImage>>(std::move(data->images));
    }
    ScoreResult out;
    // ScoreOptions::logits_positions' rows (the Engine has checked them) are sized once for each window pass, so
    // consume's appends never grow the result (candidates RX-306). A request that selects none allocates nothing for the field.
    const auto size_logits = [&] {
        if (!options.logits_positions.empty()) {
            out.logits.reserve(score_logits_words(options.logits_positions.size(), static_cast<std::size_t>(vocab_)));
        }
    };
    size_logits();
    std::vector<float> row(static_cast<std::size_t>(vocab_));
    std::size_t next_logits = 0;
    // Position `position`'s logits (a device row of vocab_ FP32), predicting token position + 1.
    const auto consume = [&](std::uint32_t position, const float* device_row) {
        const std::uint32_t scored = position + 1 - first_target;
        CUDA_CHECK(cudaMemcpy(row.data(), device_row, row.size() * 4, cudaMemcpyDeviceToHost));
        bool any_finite = false;
        for (const float v : row) {
            // A NaN or +infinity logit is a failed forward: the row would poison the normalizer and the ordering below
            // (a masked -infinity is fine, DR-572).
            if (std::isnan(v) || v == std::numeric_limits<float>::infinity()) {
                throw std::runtime_error("Inkling 2 scoring: the model produced a non-finite logit");
            }
            any_finite = any_finite || std::isfinite(v);
        }
        // Every entry masked: there is no distribution to normalize (its maximum, -infinity, minus itself is NaN), and
        // the row is refused as the device scoring route refuses it (RX-955).
        if (!any_finite) { throw std::runtime_error("Inkling 2 scoring: the model produced a row with no finite logit"); }
        // log1p of the sum beside the maximum: a near-certain token keeps its tiny log-probability (DR-613).
        const LogNormalizer norm = log_normalizer(row);
        out.logprobs.push_back(static_cast<float>(norm.logprob(row[static_cast<std::size_t>(tokens[position + 1])])));
        if (options.top_k != 0) {
            std::vector<std::int32_t> ids(row.size());
            for (std::size_t i = 0; i < ids.size(); ++i) { ids[i] = static_cast<std::int32_t>(i); }
            std::partial_sort(ids.begin(), ids.begin() + options.top_k, ids.end(), [&](std::int32_t a, std::int32_t b) {
                return row[a] > row[b] || (row[a] == row[b] && a < b);
            });
            for (std::uint32_t k = 0; k < options.top_k; ++k) {
                out.top_ids.push_back(ids[k]);
                out.top_logprobs.push_back(static_cast<float>(norm.logprob(row[ids[k]])));
            }
        }
        for (std::uint32_t k = 0; k < options.candidates_per_position; ++k) {
            const TokenId id = options.candidates[static_cast<std::size_t>(scored) * options.candidates_per_position + k];
            out.candidate_logprobs.push_back(static_cast<float>(norm.logprob(row[id]))); // ids checked above
        }
        if (next_logits < options.logits_positions.size() && options.logits_positions[next_logits] == scored) {
            out.logits.insert(out.logits.end(), row.begin(), row.end());
            ++next_logits;
        }
    };
    if (lossless_) {
        // The lossless route: the window's positions 0 .. n - 2 in one pass, the head a slice of rows at a time.
        if (images) { throw std::invalid_argument("Inkling 2: the lossless route scores text windows"); }
        if (options.argmax_only) { throw std::invalid_argument("Inkling 2: argmax_only is not on the lossless route"); }
        lossless_->run(std::span<const std::int32_t>(tokens.data(), n - 1), device_.stream);
        for (std::uint32_t c = first_target - 1; c < n - 1; c += LosslessForward::kHeadRows) {
            const auto count = static_cast<std::int32_t>(std::min<std::uint32_t>(LosslessForward::kHeadRows, n - 1 - c));
            lossless_->head(static_cast<std::int32_t>(c), count, device_.stream);
            CUDA_CHECK(cudaStreamSynchronize(device_.stream));
            for (std::int32_t i = 0; i < count; ++i) {
                consume(c + static_cast<std::uint32_t>(i), lossless_->logits() + static_cast<std::size_t>(i) * vocab_);
            }
        }
        return out;
    }
    // ScoreOptions::prompt_hidden_states: the call holding the last prompt position captures its column.
    if (options.prompt_hidden_states && score_hidden_.p == nullptr) {
        throw std::invalid_argument("Inkling 2: hidden states need a scoring Program off the lossless route");
    }
    // --dynamic-ablation: a templated prompt's gate reads every user message's end before the scored range, in order;
    // the window starts stock, and the first turn whose score reaches the threshold scores it again from position 0 with
    // lane 0's byte on (no scored position precedes the probe's call, so nothing read is discarded). The table is not
    // used: a scored prompt's turns are probed from the prompt itself. Its highest score, the probed turn that cut it.
    std::vector<GateTurn> gate_turns_at;
    if (gate_ != nullptr && options.prompt_templated) { gate_turns_at = gate_turns(tokens, first_target, {}, nullptr); }
    std::size_t gate_next = 0;
    double gate_max       = -std::numeric_limits<double>::infinity();
    std::optional<std::uint32_t> gate_trigger;
    std::uint32_t gate_stock = 0; // the positions the stock pass computed before the probe cut the window
    bool hidden_captured    = false;
    bool argmax_flag_zeroed = false; // ScoreOptions::argmax_only: the call's invalid-row flag is zeroed
    // A failed forward leaves no capture armed for the calls that follow (as Flash-Next's scoring).
    struct Disarm {
        Forward& forward;
        bool& cut;
        ~Disarm() {
            forward.clear_hidden_capture();
            forward.clear_gate_capture();
            cut = false;
        }
    } disarm{forward_, score_cut_};
    score_cut_ = false;
    for (bool window_done = false; !window_done;) {
    window_done     = true;
    out             = ScoreResult{};
    size_logits();
    next_logits     = 0;
    hidden_captured = false;
    argmax_flag_zeroed = false; // a cut window rescores: its discarded stock pass flags nothing
    CUDA_CHECK(cudaMemsetAsync(images_.p, 0, static_cast<std::size_t>(forward_.layout().lane_words) * 2, device_.stream));
    clear_windows(0);
    clear_unpackable(0);
    release_pages(0); // a failed window's pages, or the stock pass of a window the gate cut
    reserve_pages(0, lane_pages()); // lane 0 maps its pages as the window's calls reach them
    set_gate_byte(0, score_cut_);
    for (std::uint32_t at = 0; at < n - 1;) {
        std::uint32_t chunk = std::min<std::uint32_t>(o_.prefill_chunk, n - 1 - at);
        // A call holds at most one pending user turn's end (gate_turns_at), so it ends at the first it would pass.
        const bool turn_pending = !score_cut_ && gate_next < gate_turns_at.size();
        if (turn_pending) {
            const std::uint32_t p = gate_turns_at[gate_next].position;
            if (p >= at && p < at + chunk) { chunk = p - at + 1U; }
        }
        const std::optional<std::uint32_t> probe_at =
            turn_pending && gate_turns_at[gate_next].position >= at && gate_turns_at[gate_next].position < at + chunk
                ? std::optional<std::uint32_t>(gate_turns_at[gate_next].position)
                : std::nullopt;
        CallPlan call;
        call.first  = {0};
        call.prompt = true;
        for (std::uint32_t i = 0; i < chunk; ++i) {
            call.tokens.push_back(tokens[at + i]);
            call.lane.push_back(0);
            call.position.push_back(static_cast<std::int32_t>(at + i));
        }
        upload(call);
        // Positions at + i predict token at + i + 1; scored from first_target - 1 on.
        const std::int32_t from = at + chunk <= first_target - 1
                                      ? static_cast<std::int32_t>(chunk)
                                      : static_cast<std::int32_t>(std::max<std::int64_t>(0, std::int64_t{first_target} - 1 - at));
        const bool capture_hidden = options.prompt_hidden_states && first_target - 1 >= at && first_target - 1 < at + chunk;
        if (capture_hidden) {
            forward_.set_hidden_capture(static_cast<std::uint16_t*>(score_hidden_.p),
                                        static_cast<std::int32_t>(first_target - 1 - at));
        }
        if (probe_at) {
            forward_.set_gate_capture(gate_->layers, {{static_cast<std::int32_t>(*probe_at - at), gate_row(0)}});
        }
        // The final mix; the head runs below a slice of logits rows at a time.
        run_forward(from, 0, [&] { overlay_images(images, at, chunk); });
        forward_.clear_gate_capture();
        if (probe_at) {
            if (forward_.gate_captured() != gate_->layers.size()) {
                throw std::logic_error("Inkling 2: the gate probe's rows were not captured once per layer");
            }
            CUDA_CHECK(cudaStreamSynchronize(device_.stream));
            check_moe_error();
            const double score = gate_score(gate_row(0));
            if (std::isfinite(score)) {
                gate_max = std::max(gate_max, score);
            } else {
                warn_gate_score();
            }
            gate_trigger = static_cast<std::uint32_t>(gate_next);
            ++gate_next;
            if (gate_max >= gate_->threshold(options.prompt_thinking)) { // one turn's is enough
                forward_.clear_hidden_capture();
                score_cut_  = true;
                window_done = false;
                gate_stock  = at + chunk;
                break;
            }
            gate_trigger = std::nullopt;
        }
        if (capture_hidden) {
            forward_.clear_hidden_capture();
            const auto& counts = forward_.hidden_counts();
            if (std::any_of(counts.begin(), counts.end(), [](std::uint8_t c) { return c != 1; })) {
                throw std::logic_error("Inkling 2: the scored prompt's hidden states were not captured once per layer");
            }
            hidden_captured = true;
        }
        if (options.argmax_only) {
            // Each slice's argmax on the device; the host reads only the ids (out.top_ids never reallocates).
            // The ids, then one I32: whether a slice had a row full scoring refuses (RX-1099), zeroed once a call.
            if (score_ids_.bytes == 0) { score_ids_ = DeviceBuffer((static_cast<std::size_t>(kMaxForwardColumns) + 1) * 4); }
            auto* const invalid_rows = reinterpret_cast<std::int32_t*>(score_ids_.p) + kMaxForwardColumns;
            if (!argmax_flag_zeroed) {
                CUDA_CHECK(cudaMemsetAsync(invalid_rows, 0, 4, device_.stream));
                argmax_flag_zeroed = true;
            }
            out.top_ids.resize(n - first_target);
            for (std::int32_t c = from; c < static_cast<std::int32_t>(chunk); c += kMaxForwardColumns) {
                const std::int32_t count = std::min<std::int32_t>(kMaxForwardColumns, static_cast<std::int32_t>(chunk) - c);
                forward_.head(c, count, device_.stream);
                Tensor logits(forward_.buffers().logits, DType::FP32, {static_cast<std::int32_t>(vocab_), count});
                Tensor ids(score_ids_.p, DType::I32, {count});
                ops::argmax(logits, ids, static_cast<std::int32_t>(vocab_), device_.stream);
                ops::flag_invalid_logit_columns(logits, static_cast<std::int32_t>(vocab_), invalid_rows, device_.stream);
                CUDA_CHECK(cudaMemcpyAsync(out.top_ids.data() + (at + static_cast<std::uint32_t>(c) + 1 - first_target),
                                           score_ids_.p, static_cast<std::size_t>(count) * 4, cudaMemcpyDeviceToHost,
                                           device_.stream));
            }
            at += chunk;
            continue;
        }
        for (std::int32_t c = from; c < static_cast<std::int32_t>(chunk); ++c) {
            const std::int32_t slice = (c - from) % kMaxForwardColumns;
            if (slice == 0) {
                forward_.head(c, std::min<std::int32_t>(kMaxForwardColumns, static_cast<std::int32_t>(chunk) - c),
                              device_.stream);
                CUDA_CHECK(cudaStreamSynchronize(device_.stream));
            }
            consume(at + static_cast<std::uint32_t>(c), forward_.buffers().logits + static_cast<std::size_t>(slice) * vocab_);
        }
        at += chunk;
    }
    }
    if (gate_ != nullptr && options.prompt_templated && gate_next > 0) { // at least one turn was probed
        out.ablation_gate = AblationGateDecision{
            .score = std::isfinite(gate_max) ? gate_max : std::numeric_limits<double>::quiet_NaN(),
            .threshold = gate_->threshold(options.prompt_thinking), .cut = score_cut_,
            .cut_prefill_tokens = score_cut_ ? n - 1 : 0U, .stock_prefill_tokens = score_cut_ ? gate_stock : 0U,
            .turn = score_cut_ ? gate_trigger : std::nullopt};
    }
    CUDA_CHECK(cudaStreamSynchronize(device_.stream));
    if (argmax_flag_zeroed) {
        // The argmax-only route refuses what full scoring refuses: a NaN or +infinity logit, or a row with no finite
        // one, instead of returning whatever id argmax picked there (RX-1099).
        std::int32_t invalid = 0;
        CUDA_CHECK(cudaMemcpy(&invalid, reinterpret_cast<const std::int32_t*>(score_ids_.p) + kMaxForwardColumns, 4,
                              cudaMemcpyDeviceToHost));
        if (invalid != 0) {
            release_pages(0);
            throw std::runtime_error("Inkling 2 scoring: the model produced a non-finite logit or a row with no "
                                     "finite logit");
        }
    }
    release_pages(0);
    // A stalled MoE call (under --a16-activations the prompt route runs the waiting kernels) left wrong expert
    // output in the window: the scores fail, as a sampled call does (finish_sample).
    check_moe_error();
    if (options.prompt_hidden_states) {
        if (!hidden_captured) { throw std::logic_error("Inkling 2: the scored prompt's last position was not captured"); }
        // [layers][H], the BF16 values widened exactly.
        const std::size_t values = static_cast<std::size_t>(c_.num_hidden_layers) * c_.hidden_size;
        std::vector<std::uint16_t> raw(values);
        CUDA_CHECK(cudaMemcpy(raw.data(), score_hidden_.p, values * 2, cudaMemcpyDeviceToHost));
        out.hidden_states.resize(values);
        out.hidden_state_layers = c_.num_hidden_layers;
        for (std::size_t i = 0; i < values; ++i) {
            const std::uint32_t bits = std::uint32_t{raw[i]} << 16U;
            std::memcpy(&out.hidden_states[i], &bits, sizeof(bits));
        }
    }
    if (unpackable_.p != nullptr) {
        CUDA_CHECK(cudaMemcpy(unpackable_seen_.data(), unpackable_.p, 4, cudaMemcpyDeviceToHost));
        if (unpackable_seen_[0] != kNoPosition) {
            clear_unpackable(0);
            throw std::runtime_error("Inkling 2: --kv-dtype bf16p: the prompt has a K or V row with no packed form "
                                     "(more than 14 exponents outside its window), so its scores would not be bf16's");
        }
    }
    return out;
}

} // namespace infernix::models::inkling2::detail
