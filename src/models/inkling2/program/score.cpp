#include "core/scoped_threads.h"
#include "models/inkling2/program/program_impl.h"
#include "models/score_logits.h"
#include "infernix/ops/logits_validity.h"

namespace infernix::models::inkling2::detail {

std::optional<ScoreWindow> ProgramImpl::score_window(const PreparedPromptData& prompt, std::uint32_t first_target,
                                                     const ScoreOptions& options) const {
    const std::size_t n = prompt.token_ids.size();
    if (n < 2 || n > o_.max_context || first_target == 0 || first_target >= n || options.hidden_states_at_last_user_end) { return std::nullopt; }
    // An image's rows are not in its tokens, and the gate probes every user message of a templated prompt.
    if (!prompt.images.empty() || (gate_ != nullptr && options.prompt_templated)) { return std::nullopt; }
    return ScoreWindow{.tokens = std::span<const TokenId>(prompt.token_ids), .first_target = first_target, .read_at = first_target - 1U,
                       .prompt_end = score_prompt_end(first_target, options.shared_prompt)};
}

void ProgramImpl::expect_score(const PreparedPrompt& window, std::uint32_t first_target, const ScoreOptions& options,
                               const PreparedPrompt* next, std::uint32_t next_first, const ScoreOptions* next_options) {
    score_plan_.reset();
    if (!score_beginning_ || !window) { return; }
    const auto here = score_window(window.data(), first_target, options);
    if (!here) { return; }
    std::optional<ScoreWindow> after;
    if (next != nullptr && *next && next_options != nullptr) { after = score_window(next->data(), next_first, *next_options); }
    score_plan_ = score_beginning_->begin(*here, after ? &*after : nullptr);
}

void ProgramImpl::copy_score_state(bool save) {
    const std::array<std::pair<const DeviceBuffer*, std::size_t>, 3> parts{
        {{&images_, static_cast<std::size_t>(forward_.layout().lane_words) * 2},
         {&window_codes_, window_codes_.bytes / physical_lanes_},
         {&window_side_, window_side_.bytes / physical_lanes_}}};
    if (!score_state_) { score_state_.emplace(parts[0].second + parts[1].second + parts[2].second); }
    auto* host = static_cast<std::byte*>(score_state_->data());
    for (const auto& [part, bytes] : parts) { // lane 0's are the first
        if (bytes != 0) {
            CUDA_CHECK(cudaMemcpyAsync(save ? static_cast<void*>(host) : part->p, save ? part->p : static_cast<void*>(host), bytes,
                                       save ? cudaMemcpyDeviceToHost : cudaMemcpyHostToDevice, device_.stream));
        }
        host += bytes;
    }
}

ScoreResult ProgramImpl::causal_score(PreparedPrompt&& prompt, std::uint32_t first_target, const ScoreOptions& options) {
    const auto expected = std::exchange(score_plan_, std::nullopt);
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
    if (score_rows_ == nullptr && !options.argmax_only) {
        score_tiles_ = std::make_unique<PinnedHostBuffer>(2 * ScoreRows::kTileRows * static_cast<std::size_t>(vocab_) * sizeof(float));
        score_rows_  = std::make_unique<ScoreRows>("Inkling 2 scoring", static_cast<float*>(score_tiles_->data()),
                                                   static_cast<std::size_t>(vocab_), cpu_share(1, 1, 24));
    }
    // A window that ends early leaves no tile behind for the next one.
    struct Drop {
        ScoreRows* rows;
        ~Drop() {
            if (rows != nullptr) { rows->drop(); }
        }
    } drop{score_rows_.get()};
    // `count` positions' logits from `position` on (device rows of vocab_ FP32), each predicting the token after it.
    const auto consume = [&](std::uint32_t position, const float* device_rows, std::uint32_t count) {
        for (std::uint32_t done = 0; done < count;) {
            const auto rows = std::min<std::uint32_t>(ScoreRows::kTileRows, count - done);
            CUDA_CHECK(cudaMemcpyAsync(score_rows_->next(), device_rows + static_cast<std::size_t>(done) * vocab_,
                                       static_cast<std::size_t>(rows) * vocab_ * sizeof(float), cudaMemcpyDeviceToHost, device_.stream));
            CUDA_CHECK(cudaStreamSynchronize(device_.stream));
            score_rows_->start(position + done + 1 - first_target, std::span(tokens).subspan(position + done + 1, rows), options, out);
            done += rows;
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
            consume(c, lossless_->logits(), static_cast<std::uint32_t>(count));
        }
        score_rows_->take(out);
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
    std::optional<ScoreWindow> window;
    ScoreBeginning::Plan beginning;
    if (score_beginning_ && !images) { window = score_window(*data, first_target, options); } // the images have left `data`
    if (window) {
        beginning = expected ? *expected : score_beginning_->begin(*window, nullptr);
    } else if (score_beginning_) {
        score_beginning_->drop();
    }
    for (bool window_done = false; !window_done;) {
    window_done     = true;
    out             = ScoreResult{};
    size_logits();
    if (!options.argmax_only) { score_rows_->drop(); }
    hidden_captured = false;
    argmax_flag_zeroed = false; // a cut window rescores: its discarded stock pass flags nothing
    clear_unpackable(0);
    if (beginning.resumed != 0) {
        copy_score_state(false); // over the last window's rows, whose pages it keeps
    } else {
        CUDA_CHECK(cudaMemsetAsync(images_.p, 0, static_cast<std::size_t>(forward_.layout().lane_words) * 2, device_.stream));
        clear_windows(0);
        release_pages(0); // the last window's pages, a failed one's, or the stock pass of a window the gate cut
        reserve_pages(0, lane_pages()); // lane 0 maps its pages as the window's calls reach them
    }
    set_gate_byte(0, score_cut_);
    for (std::uint32_t at = beginning.resumed; at < n - 1;) {
        if (beginning.save != 0 && at == beginning.save) {
            copy_score_state(true);
            score_beginning_->saved(at);
        }
        std::uint32_t chunk = window ? score_beginning_->call(*window, at) : std::min<std::uint32_t>(o_.prefill_chunk, n - 1 - at);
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
        for (std::int32_t c = from; c < static_cast<std::int32_t>(chunk); c += kMaxForwardColumns) {
            const std::int32_t count = std::min<std::int32_t>(kMaxForwardColumns, static_cast<std::int32_t>(chunk) - c);
            forward_.head(c, count, device_.stream);
            consume(at + static_cast<std::uint32_t>(c), forward_.buffers().logits, static_cast<std::uint32_t>(count));
        }
        at += chunk;
    }
    }
    if (!options.argmax_only) { score_rows_->take(out); }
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
    if (!window) { release_pages(0); }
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
    if (window) { score_beginning_->finish(*window); }
    return out;
}

} // namespace infernix::models::inkling2::detail
