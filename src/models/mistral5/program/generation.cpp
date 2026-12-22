#include "models/mistral5/program/program.h"

#include "infernix/ops/sampling.h"
#include "infernix/ops/cast.h"
#include "infernix/ops/screened_head.h"
#include "infernix/ops/vocabulary_filter.h"
#include "infernix/ops/embedding.h"
#include "models/score_logits.h"
#include "runtime/contract/execution.h"
#include "runtime/contract/output_ledger.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <stdexcept>

namespace infernix::models::mistral5 {

void Program::count(int index, std::span<const TokenId> tokens) {
    const auto& s = lanes_[index].options.sampling;
    if (tokens.empty() || (s.presence_penalty == 0 && s.frequency_penalty == 0)) { return; }
    auto counts = plan_.counts.bind(backing_).slice(1, index, 1);
    auto ids = plan_.ids.bind(backing_).slice(0, 0, static_cast<int>(tokens.size()));
    upload_pinned(ids.data, tokens.data(), tokens.size_bytes(), device_.stream);
    ops::increment_token_counts(ids, counts, device_.stream);
    runtime::testing::penalty_counted().fetch_add(tokens.size(), std::memory_order_relaxed);
}

void Program::recount(int index) {
    const auto& l = lanes_[index];
    const auto& s = l.options.sampling;
    if (s.presence_penalty == 0 && s.frequency_penalty == 0) { return; }
    count(index, runtime::sampled_outputs(l.tokens, l.prompt, l.forced));
}

// Main and draft pages belong to the same lease. Every compact row
// carries its own table selector, absolute positions and physical slots.
SparseMqaCall Program::page_call(std::span<const SequenceHandle> rows, int shift, int width, bool verify,
                                 int row, int column, std::span<const PinnedUpload> beside) {
    const int batch = static_cast<int>(rows.size());
    const int n = batch * width;
    if (batch < 1 || row < 0 || row + batch > plan_.lanes || width < 1 || column < 0 || column + n > plan_.columns() ||
        (batch > 1 && n > kMaxVerifyColumns)) {
        throw std::logic_error("Mistral 5 invalid page call");
    }
    const auto stream = device_.stream;
    auto selectors = plan_.rows.bind(backing_).slice(0, row, batch);
    auto positions = plan_.locations.bind(backing_).slice(0, column, n);
    auto append = plan_.append.bind(backing_).slice(0, column, n);
    std::array<int, kMaxLanes> slots{};
    // The MTP drafter's rows. Without it nothing reads them, and a resumed lane may hold no page of its own there.
    const int drafts = verify && plan_.mtp ? width - 1 : 0;
    const auto mapped_bytes = (n + batch * drafts) * sizeof(int);
    std::array<int, 2 * kMaxVerifyColumns> absolute{};
    int bound = 0;
    // The eager single-row view moves along the resident ramp. A graph
    // always reads a fixed address.
    const bool ramp = batch == 1 && !verify && (width > 1 || graphs_.empty());
    // Prefill can cross a logical page boundary into a non-adjacent
    // physical group. KV and index writes share this exact slot list.
    std::array<int, kMaxPrefillChunk> physical;
    const auto pages = plan_.pages.bind(backing_);
    for (int i = 0; i < batch; ++i) {
        auto& l = lane(rows[i]);
        const int start = static_cast<int>(l.processed) + shift;
        if (start < 0 || start + width > plan_.context) {
            throw std::logic_error("Mistral 5 page call beyond sequence");
        }
        slots[i] = static_cast<int>(rows[i].lane);
        bound = std::max(bound, start + width);
        const auto needed = static_cast<std::size_t>((start + width + kPagedKVPageSize - 1) / kPagedKVPageSize);
        if (l.pages.size() < needed) {
            const auto old = l.pages.size();
            std::array<int, kMaxPrefillChunk / kPagedKVPageSize + 1> added;
            while (l.pages.size() < needed) {
                auto page = pool_->materialize_one(l.permit);
                added[l.pages.size() - old] = static_cast<int>(pool_->page_number(page.handle()));
                l.pages.push_back(std::move(page));
            }
            auto* row = static_cast<int*>(pages.data) + slots[i] * plan_.pages_per_lane;
            upload_pinned(row + old, added.data(), (needed - old) * sizeof(int), stream);
        }
        for (int j = 0; j < width; ++j) {
            const int logical = start + j;
            if (!ramp) { absolute[i * width + j] = logical; }
            const auto page = pool_->page_number(l.pages[logical / kPagedKVPageSize].handle());
            physical[i * width + j] = static_cast<int>(page) * kPagedKVPageSize + logical % kPagedKVPageSize;
        }
        for (int j = 0; j < drafts; ++j) {
            // Proposal j writes the predecessor of target column j.
            // Even the first pair can straddle two physical pages.
            const int t = start + j - 1;
            const int at = n + j * batch + i;
            absolute[at] = t;
            const auto page = pool_->page_number(l.pages[t / kPagedKVPageSize].handle());
            physical[at] = static_cast<int>(page) * kPagedKVPageSize + t % kPagedKVPageSize;
        }
    }
    std::array<PinnedUpload, kMaxGroupedUploads> inputs{{{selectors.data, slots.data(), selectors.bytes()},
                                                         {append.data, physical.data(), mapped_bytes},
                                                         {positions.data, absolute.data(), ramp ? 0 : mapped_bytes}}};
    if (beside.size() > inputs.size() - 3) { throw std::logic_error("too many Mistral 5 inputs beside a page map"); }
    std::copy(beside.begin(), beside.end(), inputs.begin() + 3);
    upload_pinned_group(inputs, stream);
    if (ramp) { positions = plan_.positions.bind(backing_).slice(0, bound - width, width); }
    return {.batch = {.block_tables = pages, .table_rows = selectors, .positions = positions,
                      .batch = batch, .width = width, .context_bound = bound},
            .index_tables = pages, .index_slots = append, .blocked_slots = append, .max_context = plan_.context,
            .every_key = plan_.every_key.bind(backing_)};
}

Tensor Program::image_input(SequenceHandle s, const Tensor& ids) {
    auto& l = lane(s);
    if (!l.media || l.processed >= l.prompt) { return {}; }
    Tensor result;
    const auto stream = device_.stream;
    const int first = static_cast<int>(l.processed), end = first + ids.ne[0];
    for (const auto& item : l.media->images) {
        const int begin = static_cast<int>(item.first_token);
        if (begin >= end) { break; }
        if (begin + static_cast<int>(item.tokens) <= first) { continue; }
        const auto& grid = item.image->grid;
        const int pitch = grid.cols + 1;
        const int limit = std::min(end - begin, grid.rows * pitch);
        int at = std::max(0, first - begin);
        if (at % pitch == grid.cols) { ++at; }
        if (at >= limit) {
            if (end >= begin + static_cast<int>(item.tokens)) { l.projected = nullptr; }
            continue;
        }
        if (!result.data) {
            // Keep the base embeddings of all text, row breaks and
            // image ends. Only cell positions receive a projection.
            result = plan_.embeddings.bind(backing_).slice(1, 0, ids.ne[0]);
            ops::embedding(ids, model_.embedding, result, stream);
        }
        auto cells = plan_.image_cells.bind(backing_).slice(2, static_cast<int>(s.lane), 1)
                         .slice(1, 0, static_cast<int>(grid.cells()));
        if (l.projected != &item) {
            using Cache = runtime::expert_offload::ExpertResidency;
            using Clock = std::chrono::steady_clock;
            const auto start = Clock::now();
            auto& timing = l.timings;
            const auto& tower = *model_.vision;
            const auto need = vision_workspace_bytes(tower, static_cast<int>(grid.cells()));
            Cache::LeaseHold hold;
            auto window = plan_.vision_window.bind(backing_);
            if (need > window.bytes) {
                if (!cache_) { throw std::logic_error("missing Pixtral window"); }
                // The frames never fall below what the largest image needs (start_elastic's floor). Should they all the
                // same, the running requests fail and the Engine goes on.
                if (cache_->lendable_bytes() < need) {
                    throw runtime::RecoverableExecutionError("the expert cache cannot lend the image encoder its workspace");
                }
                const auto evicted = cache_->stats().lend_evictions;
                const std::array writers{device_.transfer_stream};
                hold = Cache::LeaseHold(*cache_, cache_->lend(need, stream, writers), stream);
                window = hold.get().memory;
                if (window.bytes < need) { throw std::logic_error("short Pixtral frame loan"); }
                timing.vision_offload_evicted_bytes += (cache_->stats().lend_evictions - evicted) * cache_->frame_bytes();
                timing.vision_offload_evict_seconds += std::chrono::duration<double>(Clock::now() - start).count();
            }
            WorkspaceArena scratch(window);
            try {
                vision_forward(tower, model_.vision_rope, *item.image, cells, scratch, *vision_events_, device_);
                sync(); // image completion and measured encode duration
            } catch (...) {
                // A layer upload may not have reached its compute
                // join yet. Retire both users before releasing frames.
                (void)cudaStreamSynchronize(device_.transfer_stream);
                (void)cudaStreamSynchronize(stream);
                throw;
            }
            const auto complete = Clock::now();
            if (hold.get().valid()) {
                hold.give_back();
                timing.vision_offload_restore_seconds += std::chrono::duration<double>(Clock::now() - complete).count();
            }
            const auto elapsed = std::chrono::duration<double>(Clock::now() - start).count();
            timing.vision_seconds += elapsed;
            if (tower.offload) {
                timing.vision_offload_staged_bytes += tower.bytes;
                timing.vision_offload_window_seconds += elapsed;
            }
            vision_peak_ = std::max(vision_peak_, scratch.peak_used());
            l.projected = &item;
            std::size_t active = 0;
            for (const auto& row : lanes_) {
                if (row.active && row.projected) { active += row.projected->image->grid.cells() * result.nb[1]; }
            }
            image_peak_ = std::max(image_peak_, active);
        }
        // At most two partial rows around one pitched transfer.
        const auto bytes = result.nb[1];
        while (at < limit) {
            const int col = at % pitch, row = at / pitch;
            const int width = std::min(grid.cols - col, limit - at);
            const int rows = col ? 1 : std::max(1, (limit - at + 1) / pitch);
            CUDA_CHECK(cudaMemcpy2DAsync(result.slice(1, begin + at - first, 1).data, pitch * bytes,
                                         cells.slice(1, row * grid.cols + col, 1).data, grid.cols * bytes,
                                         width * bytes, rows, cudaMemcpyDeviceToDevice, stream));
            at += rows * pitch - col;
        }
        if (end >= begin + static_cast<int>(item.tokens)) { l.projected = nullptr; }
    }
    return result;
}

void Program::forward_body(const SparseMqaCall& sparse, std::span<GdpState> recurrent,
                           bool decode, bool head, int landing_slots, Tensor embedded, DeviceSpan borrowed, bool probe,
                           bool prompt_math, bool copied, std::span<const TrunkCall::Segment> segments,
                           bool tree, bool selected, bool stock_decode) {
    const auto stream = device_.stream;
    const auto selectors = sparse.batch.table_rows;
    const int batch = sparse.batch.batch, width = sparse.batch.width;
    const int n = batch * width;
    const bool verify = decode && width > 1;
    // With a one-row confidence cut or a copy the proposals are already
    // materialized and the selected graph verifies just their prefix.
    if (verify && !copied && !(batch == 1 && plan_.draft_min_p > 0)) { propose(sparse); }
    const auto ids = plan_.ids.bind(backing_).slice(0, 0, n);
    for (std::size_t i = 0; i < state_.attention.size(); ++i) {
        auto& layer = state_.attention[i].layer;
        if (!layer.kv.window.present()) { continue; }
        // A tree's paths read their lane's window and keep their own rows (commit_path).
        layer.kv.window.slots = tree ? plan_.path_slots.bind(backing_).slice(0, 0, batch) : selectors;
        layer.held = tree ? held_rows(i, width, batch) : PagedKVWindowView{};
    }
    TrunkCall call{.recurrent = recurrent, .attention = state_.attention, .residency = sources_};
    call.prompt = prompt_math;
    if (prompt_math) { call.prompt_experts = plan_.prompt_experts; }
    call.bf16_prompt_mma = plan_.bf16_prompt_mma && prompt_math;
    call.q8_dual_int8 = plan_.q8_dual_int8;
    auto expert_call = expert_.scope();
    if (cache_) {
        // A wider copy stages through the fixed slots in several passes.
        if (verify && stage_.verify_bytes && n * 10 > plan_.staging_slots && n <= plan_.drafts + 1) {
            borrowed = expert_.alloc_bytes(stage_.verify_bytes);
        }
        const auto staging = borrowed.data ? borrowed : plan_.staging.bind(backing_);
        for (std::size_t i = 0; i < sources_.size(); ++i) {
            auto& source = sources_[i];
            if (cpu_) { source.cpu = decode ? cpu_->channel(static_cast<int>(i)) : ops::MoeCpuChannel{}; }
            source.landing_slots = landing_slots;
            source.tail_skip_rank = decode ? plan_.tail_skip_rank : 0;
            // Decode forks only one-pass jobs. The prompt path
            // double-buffers a loan from the expert cache instead.
            source.fork_stream = decode && stage_.fork ? stage_.transfer : nullptr;
            source.overlap_stream = !decode && borrowed.data ? stage_.transfer : nullptr;
            source.staging_base = static_cast<std::uint8_t*>(staging.data);
            source.staging_slots = borrowed.data ? static_cast<int>(staging.bytes / source.frame_stride)
                : plan_.staging_slots;
        }
        call.route_log = cache_->route_log();
        call.ahead = decode ? nullptr : ahead_.get();
        call.route_stride = cache_->route_stride();
    }
    call.sparse = sparse;
    call.segments = segments;
    call.embedded = embedded;
    if (plan_.dynamic_ablation) {
        if (model_.dynamic_lora && (stock_decode || !decode)) {
            // No grouped prefill under a gate. Replays carry the same decision as the original request.
            call.stock = stock_decode || !selected;
        } else {
            call.cut_switch = static_cast<const std::uint8_t*>(plan_.cut_switch.bind(backing_).data);
        }
        if (probe) {
            call.readout = plan_.readout.bind(backing_);
            call.readout_column = width - 1;
        }
    }
    GdnReplayRecords records;
    if (verify) {
        if (flags_) {
            auto& failed = call.sparse.packed_failures;
            failed = plan_.packed_failures.bind(backing_).slice(0, 0, n).view({width, batch});
            CUDA_CHECK(cudaMemsetAsync(failed.data, 0, failed.bytes(), stream));
        }
        // A tree's rows all start from their one lane's state.
        records = records_.narrowed(width, tree ? batch : plan_.lanes);
        call.source_slots = tree ? plan_.path_slots.bind(backing_).slice(0, 0, batch) : selectors;
        call.records = &records;
    } else if (decode) { call.source_slots = call.destination_slots = selectors; }
    auto hidden = prompt_rows(PromptRows::Hidden, n);
    trunk_forward(model_, ids, call, hidden, nullptr, main_, expert_, device_.execution_view(),
                  experts_beside());
    if (head && !(decode && model_.target_screen)) {
        const int scores = verify ? n : batch;
        auto logits = plan_.logits.bind(backing_).slice(1, 0, scores);
        vocabulary_logits(model_, hidden.slice(1, n - scores, scores), logits, main_, stream);
    }
}

// Only the candidate leaves the head outside the captured trunk.
// Read the actual compact batch at each step, including any new
// constraints. Never feed estimates into a sampled distribution,
// a forced-history observation or a masked/penalized argmax.
void Program::decode_head(std::span<const SequenceHandle> rows, int width, runtime::TokenMaskProvider* masks,
                          int batch) {
    const int n = batch * width;
    const auto stream = device_.stream;
    const auto hidden = plan_.hidden.bind(backing_).slice(1, 0, n);
    auto logits = plan_.logits.bind(backing_).slice(1, 0, n);
    support_ = 0;
    bool eligible = n <= ops::kScreenedHeadMaxColumns;
    bool sampled = plan_.support.region.bytes && n <= kSupportColumns && !plan_.sampled_drafts;
    float margin = 0;
    for (std::size_t i = 0; (eligible || sampled) && i < rows.size(); ++i) {
        const auto& request = lane(rows[i]).options;
        const auto& s = request.sampling;
        const bool plain = !s.presence_penalty && !s.frequency_penalty && request.constraint.empty() &&
                           !(masks && (masks->constrained(i) || masks->reasoning_ban(i).close >= 0));
        eligible &= plain && s.temperature == 0;
        sampled &= plain && s.temperature > 0 && !s.top_k && s.top_p >= 1 && s.min_p > 0;
        // The rows min_p keeps lie within T log(1 / min_p) of the best logit. The rest is for the screen's error.
        const float wanted = sampled ? s.temperature * std::log(1 / s.min_p) + 3.0F : 0.0F;
        sampled &= wanted <= 12.0F && (!i || wanted == margin);
        margin = wanted;
    }
    if (sampled) {
        const auto& head = model_.head;
        WorkspaceArena work(plan_.sample.bind(backing_));
        auto counts = plan_.support.bind(backing_).slice(0, 0, n);
        const bool rows_bf16 = head.qtype == QType::BF16;
        const Tensor matrix = rows_bf16 ? Tensor(const_cast<void*>(head.qdata), DType::BF16, {head.k, head.n}) : Tensor{};
        ops::screened_head_support(hidden, matrix, rows_bf16 ? Weight{} : head, *model_.target_screen, head.n,
                                   {margin, kSupportRows}, logits, counts, work, stream);
        if (model_.bf16_logits) { ops::round_bf16_in_place(logits, stream); }
        support_ = n;
        return;
    }
    if (!eligible) {
        vocabulary_logits(model_, hidden, logits, main_, stream);
        return;
    }
    const auto& head = model_.head;
    WorkspaceArena work(plan_.sample.bind(backing_));
    if (head.qtype == QType::BF16) {
        const Tensor matrix(const_cast<void*>(head.qdata), DType::BF16, {head.k, head.n});
        ops::screened_head_logits(hidden, matrix, {}, *model_.target_screen, head.n, {}, logits, work, stream);
    } else {
        ops::screened_head_logits(hidden, {}, head, *model_.target_screen, head.n, {}, logits, work, stream);
    }
    if (model_.bf16_logits) { ops::round_bf16_in_place(logits, stream); }
}

void Program::whole_head(int columns) {
    support_ = 0;
    auto logits = plan_.logits.bind(backing_).slice(1, 0, columns);
    vocabulary_logits(model_, plan_.hidden.bind(backing_).slice(1, 0, columns), logits, main_, device_.stream);
}

namespace {
std::atomic<bool> prompt_loans{true};
}

void testing::set_prompt_loans(bool available) { prompt_loans = available; }

Tensor Program::prompt_rows(PromptRows which, int n) const {
    if (lent_rows_.data) {
        const auto pitch = lent_rows_.bytes / static_cast<std::size_t>(PromptRows::Count);
        if (3072ULL * 2 * n > pitch) { throw std::logic_error("Mistral 5 prompt rows beyond their loan"); }
        return Tensor(static_cast<std::byte*>(lent_rows_.data) + static_cast<std::size_t>(which) * pitch,
                      DType::BF16, {3072, n});
    }
    const auto& slot = which == PromptRows::Hidden ? plan_.hidden
                     : which == PromptRows::Previous ? plan_.previous : plan_.embeddings;
    return slot.bind(backing_).slice(1, 0, n);
}

int Program::prompt_limit() const noexcept {
    const bool lent = !plan_.prompt_required ||
                      (prompt_loans && cache_ && cache_->lendable_bytes() >= plan_.prompt_required);
    return lent ? plan_.chunk : std::min(plan_.chunk, plan_.resident_columns);
}

void Program::run(std::span<const SequenceHandle> rows, int width, bool decode, bool head, bool verify,
                  runtime::TokenMaskProvider* masks, bool copied, const DraftPaths* paths,
                  std::span<const PinnedUpload> beside) {
    const int batch = paths ? paths->count : static_cast<int>(rows.size());
    const int n = batch * width;
    if (batch < 1 || batch > (paths ? plan_.paths : plan_.lanes) || width < 1 ||
        (verify ? (!decode || !head || width < 2 || width > (paths ? plan_.tree_drafts() : copied ? plan_.ready_drafts() : plan_.drafts) + 1)
                : (width > plan_.chunk || (decode ? width != 1 : batch != 1)))) {
        throw std::logic_error("Mistral 5 generation batch");
    }
    const auto stream = device_.stream;
    auto ids = plan_.ids.bind(backing_).slice(0, 0, n);
    std::array<int, kMaxLanes> input{};
    for (int i = 0; i < static_cast<int>(rows.size()); ++i) {
        const auto& l = lane(rows[i]);
        if (l.processed + (verify ? 1 : width) > l.tokens.size()) {
            throw std::logic_error("Mistral 5 forward beyond sequence");
        }
        input[i] = l.tokens[l.processed];
    }
    // Verification already has packed anchors and proposals on device.
    const PinnedUpload tokens{ids.data, input.data(), ids.bytes()};
    if (decode && !verify) { beside = {&tokens, 1}; }
    const auto sparse = paths ? path_call(rows.front(), *paths) : page_call(rows, 0, width, verify, 0, 0, beside);
    std::array<GdpState, 32> sequence;
    std::span<GdpState> recurrent = state_.recurrent;
    if (!decode) {
        const auto& l = lane(rows.front());
        const int slot = static_cast<int>(rows.front().lane);
        upload_pinned(ids.data, l.tokens.data() + l.processed, ids.bytes(), stream);
        if (recurrent.size() > sequence.size()) { throw std::invalid_argument("too many Mistral 5 GDP layers"); }
        for (std::size_t i = 0; i < recurrent.size(); ++i) {
            sequence[i] = {recurrent[i].history.slice(2, slot, 1),
                           recurrent[i].recurrent.slice(3, slot, 1)};
        }
        recurrent = std::span(sequence).first(recurrent.size());
    }
    Tensor embedded = !decode && model_.vision ? image_input(rows.front(), ids) : Tensor{};
    if (cpu_ && decode) { cpu_->wake(); }
    using Cache = runtime::expert_offload::ExpertResidency;
    Cache::LeaseHold hold;
    // A wide prompt call runs in arenas inside the loan. They go back
    // before the loan does, on every path.
    struct Arenas {
        WorkspaceArena &main, &expert;
        DeviceSpan& rows;
        std::optional<WorkspaceArena> saved_main, saved_expert;
        void enter(DeviceSpan m, DeviceSpan e) {
            saved_main.emplace(std::exchange(main, WorkspaceArena(m)));
            saved_expert.emplace(std::exchange(expert, WorkspaceArena(e)));
        }
        void leave() noexcept {
            rows = {};
            if (saved_main) { main = std::move(*saved_main); }
            if (saved_expert) { expert = std::move(*saved_expert); }
            saved_main.reset();
            saved_expert.reset();
        }
        ~Arenas() { leave(); }
    } arenas{main_, expert_, lent_rows_, {}, {}};
    DeviceSpan staged, ring;
    // Ends the copies before the ring goes back, on every path.
    struct AheadSpan {
        runtime::expert_offload::ExpertStream* stream;
        cudaStream_t compute;
        void end() noexcept {
            if (stream && stream->active()) { stream->end(compute); }
        }
        ~AheadSpan() { end(); }
    } ahead{ahead_.get(), stream};
    const bool wide = !decode && n > plan_.resident_columns;
    if (!decode && cache_ && (wide || (stage_.transfer && n >= 512))) {
        const auto available = cache_->lendable_bytes();
        const auto pitch = cache_->lend_pitch();
        TrunkWorkspace need{};
        if (wide) {
            need = prompt_workspace_bytes(model_, n, plan_.context, plan_.state.spec.storage, plan_.prompt_experts,
                                          plan_.bf16_prompt_mma, plan_.q8_dual_int8);
        }
        const auto scratch = wide ? prompt_loan_bytes(need) + prompt_rows_bytes(n) : 0;
        std::size_t staging = 0;
        if (stage_.transfer && n >= 512) {
            // Only the full pinned bank uses this stream. All of its
            // frames have the same pitch. After an image window has
            // returned, lend before reserving any landing destinations.
            // Two 128-job buffers won at 512 and 1024 tokens,
            // two 64-job buffers at 2048 and 4096. Fall back to
            // the smaller loan, then the fixed serial buffer.
            for (int slots = n < 2048 ? 256 : 128; pitch && slots >= 128; slots /= 2) {
                if (slots * pitch + scratch > available) { continue; }
                staging = slots * pitch;
                break;
            }
        }
        const auto used = staging + scratch;
        const auto copied = ahead_bytes(n, available > used ? available - used : 0);
        if (staging + scratch + copied) {
            const std::array writers{device_.transfer_stream, stage_.transfer ? stage_.transfer : device_.transfer_stream,
                                     ahead_ ? ahead_->stream() : device_.transfer_stream};
            hold = Cache::LeaseHold(*cache_, cache_->lend(staging + scratch + copied, stream, writers), stream);
            auto* base = static_cast<std::byte*>(hold.get().memory.data);
            if (staging) { staged = {base, staging}; }
            if (copied) {
                auto at = reinterpret_cast<std::uintptr_t>(base + staging + scratch);
                const auto aligned = (at + 255) / 256 * 256;
                ring = {reinterpret_cast<void*>(aligned), copied - (aligned - at)};
            }
            if (wide) {
                auto at = reinterpret_cast<std::uintptr_t>(base + staging);
                at = (at + 255) / 256 * 256;
                lent_rows_ = {reinterpret_cast<void*>(at), prompt_rows_bytes(n)};
                at += prompt_rows_bytes(n);
                const auto expert_at = (at + need.main + 255) / 256 * 256;
                arenas.enter({reinterpret_cast<void*>(at), need.main}, {reinterpret_cast<void*>(expert_at), need.experts});
            }
        }
    }
    if (!decode && batch == 1 && plan_.mtp && !embedded.data) {
        // The trunk and the draft history read the same rows.
        embedded = prompt_rows(PromptRows::Embeddings, n);
        ops::embedding(ids, model_.embedding, embedded, stream);
    }
    if (cache_) { cache_->before_round(stream, !model_.lossless && decode); }
    if (ring.data) { copy_ahead(ring); }
    const bool stock = decode && model_.dynamic_lora && std::ranges::none_of(rows, [&](auto s) {
        return lane(s).gate.cut();
    });
    if (decode && !graphs_.empty()) {
        graph(batch, width, sparse.batch.context_bound, copied, paths != nullptr, stock).launch(stream);
    } else {
        try {
            const auto& l = lane(rows.front());
            const bool probe = !decode && !l.replay_end && l.gate.limit() == l.processed + width - 1;
            // Generated tokens were decoded on the exact route. A replay of
            // them stays on it (advance_replay splits its calls there).
            const bool prompt_math = !decode && l.processed < l.prompt;
            forward_body(sparse, recurrent, decode, head, cache_ ? static_cast<int>(cache_->reserved_per_layer()) : 0,
                         embedded, staged, probe, prompt_math, copied, {}, paths != nullptr, l.gate.cut(), stock);
        } catch (...) {
            ahead.end();
            if (hold.get().valid()) {
                // A partial launch can fail before the expert merge
                // joins both streams. The lease destructor may issue
                // new loads, so retire every writer first.
                (void)stage_.drain();
                if (ahead_) { (void)cudaStreamSynchronize(ahead_->stream()); }
                (void)cudaStreamSynchronize(device_.transfer_stream);
                (void)cudaStreamSynchronize(stream);
            }
            throw;
        }
    }
    support_ = 0;
    if (decode && head && model_.target_screen) { decode_head(rows, width, masks, batch); }
    if (plan_.drafts && !verify) {
        for (int i = 0; i < batch; ++i) { record_history(rows[i], i * width, width, false, embedded); }
    }
    // All expert branches and the draft history have joined compute. The
    // route log and actual landings are separate from staged records.
    arenas.leave();
    ahead.end();
    if (hold.get().valid()) { hold.give_back(); }
    if (cache_) {
        // The compute stream has joined the expert stream at every merge.
        // Reuse the sampler's fence for a final chunk or decode batch.
        cache_->enqueue_route_download(stream, n);
        if (trace_) {
            namespace eo = runtime::expert_offload;
            using Kind = eo::RouteTraceKind;
            const auto& first = lane(rows.front());
            trace_round_.kind = verify ? Kind::Verify : decode ? Kind::Decode :
                                first.processed >= first.prompt ? Kind::ForcedTokens : Kind::PrefillChunk;
            trace_round_.rows = batch;
            trace_round_.width = width;
            trace_round_.tokens = width;
            trace_round_.position = decode ? eo::RouteTrace::kUnknownPosition : first.processed;
            trace_round_.frames = cache_->frames();
            for (int i = 0; i < batch; ++i) { trace_lanes_[i] = static_cast<int>(rows[paths ? 0 : i].lane); }
        }
        route_columns_ = n;
        route_decode_ = decode;
    }
}

namespace {
void describe_draw(ConstrainedDraw& trace, const TokenConstraint& constraint, std::size_t step,
                   const std::vector<float>& logits, const LogNormalizer& normalizer) {
    std::vector<float> values;
    for (int id : constraint.steps.at(step)) { values.push_back(logits[id]); }
    const auto selected = log_normalizer(values);
    for (float v : values) {
        trace.probabilities.push_back(static_cast<float>(std::exp(selected.logprob(v))));
    }
    const double mass = normalizer.logprob(static_cast<float>(selected.maximum)) + selected.log1p_rest;
    trace.log_mass = static_cast<float>(mass);
    trace.mass = static_cast<float>(std::exp(mass));
    if (step < constraint.observe.size() && !constraint.observe[step].empty()) {
        trace.top_logprob = static_cast<float>(-normalizer.log1p_rest);
        for (int id : constraint.observe[step]) {
            trace.observed_logprobs.push_back(static_cast<float>(normalizer.logprob(logits[id])));
        }
    }
    if (constraint.capture_logits) { trace.logits = logits; }
}
} // namespace

void Program::trace_draw(ConstrainedDraw& draw, const TokenConstraint& constraint, std::size_t step,
                         const float* logits) {
    // The verified round is already synchronized. Do not read
    // unreachable proposals past the correction or bonus.
    host_logits_.resize(model_.head.n);
    CUDA_CHECK(cudaMemcpy(host_logits_.data(), logits, host_logits_.size() * sizeof(float), cudaMemcpyDeviceToHost));
    draw = {};
    describe_draw(draw, constraint, step, host_logits_, log_normalizer(host_logits_));
}

PendingBatch Program::draw(std::span<const SequenceHandle> rows, bool decode, runtime::TokenMaskProvider* provider,
                           PromptReadout* readout) {
    const int n = static_cast<int>(rows.size()), vocab = model_.head.n;
    const auto stream = device_.stream;
    auto logits = plan_.logits.bind(backing_).slice(1, 0, n);
    auto out = plan_.sampled.bind(backing_).slice(0, 0, n);
    auto faults = plan_.nonfinite.bind(backing_);
    auto positions = plan_.slots.bind(backing_).slice(0, 0, n);
    auto* configs = static_cast<ops::SamplingConfig*>(plan_.configs.bind(backing_).data);
    CUDA_CHECK(cudaMemsetAsync(faults.data, 0, faults.bytes(), stream));
    PendingBatch result;
    std::array<ops::SamplingConfig, kMaxLanes> params{};
    std::array<int, kMaxLanes> position{}, failed{};
    const int stride = (vocab + 31) / 32;
    bool full = false;
    for (int i = 0; i < n; ++i) {
        auto& l = lane(rows[i]);
        const auto& s = l.options.sampling;
        position[i] = decode ? static_cast<int>(l.tokens.size()) - 1 : static_cast<int>(l.processed);
        auto& cfg = params[i];
        cfg.temperature = s.temperature;
        cfg.top_k = s.top_k;
        cfg.top_p = s.top_p;
        cfg.min_p = s.min_p;
        cfg.presence_penalty = s.presence_penalty;
        cfg.frequency_penalty = s.frequency_penalty;
        cfg.seed = s.seed;
        cfg.gumbel_max = true;
        cfg.full_vocabulary = s.top_k == 0 && s.temperature > 0;
        full = full || cfg.full_vocabulary;
        cfg.nonfinite = static_cast<int*>(faults.data) + i;
        if (s.presence_penalty != 0 || s.frequency_penalty != 0) {
            cfg.token_counts = static_cast<int*>(plan_.counts.bind(backing_).data) + rows[i].lane * vocab;
        }
        auto mask = std::span(masks_).subspan(i * stride, stride);
        bool constrained = provider && provider->constrained(i);
        if (provider) {
            const auto ban = provider->reasoning_ban(i);
            cfg.reasoning_close = ban.close;
            cfg.reasoning_ends[0] = ban.ends[0];
            cfg.reasoning_ends[1] = ban.ends[1];
            cfg.reasoning_withheld = ban.withheld;
            if (constrained) {
                const auto fill = provider->fill(i, {}, mask, {});
                if (fill.dead) { result.failures_[i] = runtime::PendingRowFailure::ConstraintDeadEnd; }
                provider->uploaded(i, mask.size_bytes());
            }
        }
        const auto& constraint = l.options.constraint;
        draws_[i] = {};
        if (!constraint.empty() || readout) {
            host_logits_.resize(vocab);
            sync();
            CUDA_CHECK(cudaMemcpy(host_logits_.data(), static_cast<const float*>(logits.data) + i * vocab,
                                  vocab * sizeof(float), cudaMemcpyDeviceToHost));
            const auto normalizer = log_normalizer(host_logits_);
            if (readout) {
                readout->top_token = static_cast<TokenId>(std::max_element(host_logits_.begin(), host_logits_.end()) -
                                                         host_logits_.begin());
                readout->top_logprob = static_cast<float>(normalizer.logprob(host_logits_[readout->top_token]));
                for (int id : l.options.readout_tokens) {
                    readout->logprobs.push_back(static_cast<float>(normalizer.logprob(host_logits_[id])));
                }
            }
            if (!constraint.empty()) {
                const auto step = l.tokens.size() - l.prompt;
                const auto& allowed = constraint.steps.at(step);
                std::fill(mask.begin(), mask.end(), 0);
                for (int id : allowed) { mask[id / 32] |= 1U << (id % 32); }
                constrained = true;
                describe_draw(draws_[i], constraint, step, host_logits_, normalizer);
            }
        }
        if (constrained) {
            auto* dst = static_cast<std::uint32_t*>(plan_.masks.bind(backing_).data) + i * stride;
            upload_pinned(dst, mask.data(), mask.size_bytes(), stream);
            cfg.mask = {dst, stride};
        }
        // Readouts and constraint diagnostics above see original logits.
        // The draw sees its adjusted, filtered support exactly once.
        if (cfg.full_vocabulary && (cfg.top_p < 1 || cfg.min_p > 0)) {
            WorkspaceArena filter(plan_.sample.bind(backing_));
            auto values = logits.slice(1, i, 1);
            ops::vocabulary_filter(values, cfg, nullptr, filter, stream);
            cfg.presence_penalty = cfg.frequency_penalty = cfg.min_p = 0;
            cfg.reasoning_close = -1;
            cfg.top_p = 1;
            cfg.mask = {};
        }
    }
    upload_pinned_group(std::array<PinnedUpload, 2>{{{configs, params.data(), sizeof(params[0]) * n},
                                                     {positions.data, position.data(), positions.bytes()}}}, stream);
    WorkspaceArena workspace(plan_.sample.bind(backing_));
    ops::sample(logits, out, vocab, configs, positions, decode ? ops::kSamplePurposeDecode : ops::kSamplePurposePrefill,
                workspace, stream, full);
    auto* drawn = static_cast<int*>(results_->data());
    const std::array<PinnedResult, 3> told{{{drawn, out.data, n * sizeof(int)}, {drawn + n, faults.data, n * sizeof(int)},
                                            {drawn + 2 * n, support_ ? plan_.support.bind(backing_).data : nullptr,
                                             support_ * sizeof(int)}}};
    read_results(told);
    if (support_ && std::any_of(drawn + 2 * n, drawn + 3 * n, [](int kept) { return kept >= kSupportRows; })) {
        // A support may have been cut: the round draws again from the whole head.
        whole_head(n);
        return draw(rows, decode, provider, readout);
    }
    std::copy_n(drawn, n, result.tokens_.begin());
    std::copy_n(drawn + n, n, failed.begin());
    for (int i = 0; i < n; ++i) {
        current_[i] = rows[i];
        result.licensed_[i] = 1;
        if (failed[i] || runtime::testing::take_nonfinite_fault()) {
            result.failures_[i] = runtime::PendingRowFailure::NonFiniteLogits;
        }
        if (flags_ && static_cast<int*>(flags_->data())[rows[i].lane]) {
            result.failures_[i] = runtime::PendingRowFailure::UnpackableKv;
        }
    }
    result.owner_ = this;
    result.serial_ = pending_ = ++serial_;
    result.rows_ = n;
    return result;
}

} // namespace infernix::models::mistral5
