#include "models/mistral5/program/program.h"
#include "core/plan_exceeded.h"

#include "infernix/ops/sampling.h"
#include "infernix/ops/rows.h"
#include "infernix/ops/cast.h"
#include "infernix/ops/certified_head.h"
#include "infernix/ops/argmax.h"
#include "infernix/ops/readout_logits.h"
#include "infernix/ops/screened_head.h"
#include "infernix/ops/vocabulary_filter.h"
#include "infernix/ops/embedding.h"
#include "models/score_logits.h"
#include "runtime/contract/execution.h"
#include "runtime/contract/output_ledger.h"

#include <algorithm>
#include <atomic>
#include <bit>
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
                                 int row, int column, std::span<const PinnedUpload> beside, bool staged) {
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
    const bool close = width == 2 && plan_.captures_close() && lane(rows.front()).processed >= lane(rows.front()).prompt;
    static_assert(kLastPromptGraph <= 2 * kMaxVerifyColumns);
    const bool prompt = width >= kFirstPromptGraph && width <= kLastPromptGraph &&
                        plan_.captures_close() && prompt_graphs(plan_.context, plan_.chunk);
    const bool tap = width + 1 >= kFirstTapGraph && width + 1 <= kLastTapGraph && captures_taps();
    const bool ramp = batch == 1 && !verify && ((width > 1 && !close && !prompt && !tap) || graphs_.empty());
    // Prefill can cross a logical page boundary into a non-adjacent
    // physical group. KV and index writes share this exact slot list.
    std::array<int, kMaxPrefillChunk> physical;
    const auto pages = plan_.pages.bind(backing_);
    for (int i = 0; i < batch; ++i) {
        auto& l = lane(rows[i]);
        const int start = static_cast<int>(l.processed) + shift;
        if (!within_plan(start >= 0 && start + width <= plan_.context)) {
            throw PlanExceeded("Mistral 5 page call beyond sequence");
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
    std::array<PinnedUpload, kMaxGroupedUploads> inputs{{{selectors.data, slots.data(), staged ? 0 : selectors.bytes()},
                                                         {append.data, physical.data(), staged ? 0 : mapped_bytes},
                                                         {positions.data, absolute.data(), ramp || staged ? 0 : mapped_bytes}}};
    if (beside.size() > inputs.size() - 3) { throw std::logic_error("too many Mistral 5 inputs beside a page map"); }
    std::copy(beside.begin(), beside.end(), inputs.begin() + 3);
    upload_pinned_group(inputs, stream);
    if (ramp) { positions = plan_.positions.bind(backing_).slice(0, bound - width, width); }
    return {.batch = {.block_tables = pages, .table_rows = selectors, .positions = positions,
                      .batch = batch, .width = width, .context_bound = bound},
            .index_tables = pages, .index_slots = append, .blocked_slots = append, .max_context = plan_.context,
            .every_key = plan_.every_key.bind(backing_)};
}

Tensor Program::image_store(std::uint32_t slot) {
    return plan_.image_cells.bind(backing_).slice(2, static_cast<int>(slot), 1);
}

struct Program::ImageEncoder {
    Program& program;
    std::uint32_t slot;
    const std::vector<PromptImage>& prompt;

    void begin(const ImageSlice& slice, cudaStream_t) const {
        auto& images    = program.lanes_[slot].images;
        images.image    = prompt[slice.item].image;
        images.progress = {};
    }
    [[nodiscard]] bool advance(bool whole, cudaStream_t) const { return program.encode_image(slot, whole); }
    [[nodiscard]] std::byte* rows() const { return static_cast<std::byte*>(program.image_store(slot).data); }
    [[nodiscard]] static std::size_t row_bytes() noexcept { return 3072 * sizeof(std::uint16_t); }
};

namespace {

// An image's tokens are its cells by row, each row ended by a break or the image's end: the cells before token `at`.
int cells_before(const ImageGrid& grid, int at) {
    const int pitch = grid.cols + 1;
    return at / pitch * grid.cols + std::min(at % pitch, grid.cols);
}

} // namespace

std::vector<Program::ImageSlice> Program::image_slices(const std::vector<PromptImage>& images, int first, int end) {
    std::vector<ImageSlice> out;
    for (std::size_t i = 0; i < images.size(); ++i) {
        const int begin = static_cast<int>(images[i].first_token), tokens = static_cast<int>(images[i].tokens);
        if (begin >= end) { break; }
        if (begin + tokens <= first) { continue; }
        const auto& grid = images[i].image->grid;
        const auto row   = static_cast<std::size_t>(cells_before(grid, std::max(0, first - begin)));
        const auto until = static_cast<std::size_t>(cells_before(grid, std::min(end - begin, tokens)));
        if (row < until) { out.push_back({.item = i, .rows = static_cast<std::size_t>(grid.cells()), .row = row, .until = until}); }
    }
    return out;
}

bool Program::encode_image(std::uint32_t slot, bool whole) {
    using Cache = runtime::expert_offload::ExpertResidency;
    using Clock = std::chrono::steady_clock;
    const auto start  = Clock::now();
    const auto stream = device_.stream;
    auto& l           = lanes_[slot];
    const auto image  = l.images.image;
    auto& timing      = l.timings;
    const auto& tower = *model_.vision;
    const auto count  = image->grid.cells();
    auto cells        = image_store(slot).slice(1, 0, static_cast<int>(count));
    const auto need   = vision_workspace_bytes(tower, static_cast<int>(count));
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
        if (!within_plan(window.bytes >= need)) { throw PlanExceeded("short Pixtral frame loan"); }
        timing.vision_offload_evicted_bytes += (cache_->stats().lend_evictions - evicted) * cache_->frame_bytes();
        timing.vision_offload_evict_seconds += std::chrono::duration<double>(Clock::now() - start).count();
    }
    WorkspaceArena scratch(window);
    bool done = false;
    try {
        done = vision_step(tower, model_.vision_rope, *image, cells, scratch, *vision_events_, device_, l.images.progress,
                           whole ? kPixtralLayers : vision_step_blocks(count));
        sync(); // the step's completion and measured duration; its rows are in host memory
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
    if (tower.offload) { timing.vision_offload_window_seconds += elapsed; }
    vision_peak_ = std::max(vision_peak_, scratch.peak_used());
    if (done) {
        if (tower.offload) { timing.vision_offload_staged_bytes += tower.bytes; }
        l.images.image    = nullptr;
        l.images.progress = {};
    }
    return done;
}

bool Program::encode_ahead(SequenceHandle s, std::uint32_t count) {
    auto& l            = lane(s);
    const auto writing = [&](const Lane& other) { return &other != &l && other.active && !other.replay_end && other.processed >= other.prompt; };
    if (!l.media || std::none_of(lanes_.begin(), lanes_.end(), writing)) { return false; }
    const std::shared_ptr<const std::vector<PromptImage>> prompt(l.media, &l.media->images);
    const auto slices = image_slices(*prompt, static_cast<int>(l.processed), static_cast<int>(l.processed + count));
    return !l.images.runs.prepare(ImageEncoder{*this, s.lane, *prompt}, prompt, slices, device_.stream);
}

Tensor Program::image_input(SequenceHandle s, const Tensor& ids) {
    auto& l = lane(s);
    if (!l.media || l.processed >= l.prompt) { return {}; }
    const auto stream = device_.stream;
    const int first = static_cast<int>(l.processed), end = first + ids.ne[0];
    const std::shared_ptr<const std::vector<PromptImage>> prompt(l.media, &l.media->images);
    const auto slices = image_slices(*prompt, first, end);
    if (slices.empty()) { return {}; }
    // Keep the base embeddings of all text, row breaks and
    // image ends. Only cell positions receive a projection.
    Tensor result = plan_.embeddings.bind(backing_).slice(1, 0, ids.ne[0]);
    const ops::LoraLaneMask every;
    embed_tokens(model_, ids, result, main_, stream, adapts_prompt(l) ? &every : nullptr);
    const auto store = image_store(s.lane);
    const auto bytes = result.nb[1];
    const auto copy  = [&](const ImageSlice& slice) {
        const auto& item = (*prompt)[slice.item];
        const auto& grid = item.image->grid;
        const int begin = static_cast<int>(item.first_token), pitch = grid.cols + 1;
        const int limit = std::min(end - begin, grid.rows * pitch);
        int at = std::max(0, first - begin);
        if (at % pitch == grid.cols) { ++at; }
        // At most two partial rows around one pitched transfer.
        while (at < limit) {
            const int col = at % pitch, row = at / pitch;
            const int width = std::min(grid.cols - col, limit - at);
            const int rows = col ? 1 : std::max(1, (limit - at + 1) / pitch);
            CUDA_CHECK(cudaMemcpy2DAsync(result.slice(1, begin + at - first, 1).data, pitch * bytes,
                                         store.slice(1, row * grid.cols + col, 1).data, grid.cols * bytes,
                                         width * bytes, rows, cudaMemcpyDeviceToDevice, stream));
            at += rows * pitch - col;
        }
        std::size_t active = 0;
        for (const auto& row : lanes_) {
            if (row.active) { active += row.images.runs.held_rows() * bytes; }
        }
        image_peak_ = std::max(image_peak_, active);
    };
    l.images.runs.read(ImageEncoder{*this, s.lane, *prompt}, prompt, slices, copy, stream);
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
    if (verify && !copied && !(batch == 1 && plan_.draft_min_p > 0)) {
        propose(sparse);
        tell_proposals(batch, width - 1);
    }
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
    // Grouped lanes and adjacent boundaries agree on expert arithmetic.
    // A single-lane server's paired call leads with a full 16K chunk.
    const int unit = segments.empty() ? n : segments.front().columns;
    if (prompt_math) { call.prompt_experts = prompt_experts(unit); }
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
            const bool shared = cpu_ && !decode && unit <= cpu_prompt_columns_ && n <= ops::offloaded_moe::kMaxCpuWideCallColumns &&
                                (call.prompt_experts == PromptExperts::A16 || call.prompt_experts == PromptExperts::Mixed);
            if (cpu_) {
                source.cpu = decode ? cpu_->channel(static_cast<int>(i)) : shared ? prompt_channel(i, n, call.prompt_experts) : ops::MoeCpuChannel{};
            }
            source.plan_cost_params = shared ? prompt_prices(n) : nullptr;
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
        call.guess = !decode && guess_ ? &*guess_ : nullptr;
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
    // Not the experts' second stream: a block's staged pass is submitted before its mixer.
    const ExpertStream gates{stage_.gates, gates_ready_, gates_done_};
    if (decode && stage_.gates) { call.gates = &gates; }
    if (decode && plan_.exchange.bytes) { call.exchange = plan_.exchange.bind(backing_).data; }
    auto hidden = prompt_rows(PromptRows::Hidden, n);
    trunk_forward(model_, ids, call, hidden, nullptr, main_, expert_, device_.execution_view(),
                  experts_beside());
    if (head && !(decode && model_.split_head)) { // a decode round's follows its graph (decode_head)
        const int scores = verify ? n : batch;
        auto logits = plan_.logits.bind(backing_).slice(1, 0, scores);
        const auto lanes = decode ? head_lanes(selectors, scores / batch) : ops::LoraLaneMask{}; // a prompt's lane is decided eagerly
        const bool adapted = !model_.dynamic_lora || (decode ? !stock_decode : selected);
        vocabulary_logits(model_, hidden.slice(1, n - scores, scores), logits, main_, stream, adapted ? &lanes : nullptr);
    }
}

// Every row must read only the best of its logits: a greedy one its argmax, a drawn one its best top_k; neither a token constraint, whose
// observed logits are any, nor a draw from the whole vocabulary. A presence penalty moves a token by its own size, which decode_head allows
// for; a frequency penalty grows with a token's count.
bool Program::certified_round(std::span<const SequenceHandle> rows, int columns) {
    if (!model_.split_head || columns > ops::kCertifiedHeadMaxColumns || plan_.sampled_drafts) { return false; }
    return std::ranges::all_of(rows, [&](auto s) {
        const auto& request = lane(s).options;
        const auto& d = request.sampling;
        return request.constraint.empty() && !(d.temperature > 0 && d.top_k == 0) && d.frequency_penalty == 0;
    });
}

// The head of a decode round, behind its graph: which kernels it takes follows from what the round's rows draw. `masked`: a
// verification's columns with a grammar, whose tokens are on the device by now, or none.
void Program::decode_head(std::span<const SequenceHandle> rows, int columns, std::span<const std::uint8_t> masked) {
    const auto stream = device_.stream;
    const auto hidden = plan_.hidden.bind(backing_).slice(1, 0, columns);
    auto logits = plan_.logits.bind(backing_).slice(1, 0, columns);
    if (!certified_round(rows, columns)) {
        vocabulary_logits(model_, hidden, logits, main_, stream);
        return;
    }
    // Every column gets the most that a row needs. An open reasoning bans up to three of the best tokens behind the head, and one is spare.
    constexpr int kBanned = 4, kDrawn = 20; // kDrawn: the most a draw with top_k reads
    int ranks = 1;
    float slack = 0;
    for (const auto s : rows) {
        const auto& d = lane(s).options.sampling;
        ranks = std::max(ranks, d.temperature > 0 ? std::min(static_cast<int>(d.top_k), kDrawn) : 1);
        slack = std::max(slack, std::abs(d.presence_penalty));
    }
    HeadInputs own;
    own.ranks.fill(ranks + kBanned);
    own.slack.fill(slack);
    for (int c = 0; c < ops::kCertifiedHeadMaxColumns; ++c) { own.masks[c] = c < static_cast<int>(masked.size()) && masked[c] ? c : -1; }
    if (head_inputs_ != own) {
        head_inputs_.reset();
        upload_pinned_group(std::array<PinnedUpload, 3>{{{plan_.head_ranks.bind(backing_).data, own.ranks.data(), sizeof(own.ranks)},
                                                         {plan_.head_slack.bind(backing_).data, own.slack.data(), sizeof(own.slack)},
                                                         {plan_.head_masks.bind(backing_).data, own.masks.data(), sizeof(own.masks)}}}, stream);
        head_inputs_ = own;
    }
    const auto needs = plan_.head_ranks.bind(backing_).slice(0, 0, columns), lead = plan_.head_slack.bind(backing_).slice(0, 0, columns),
               legal = plan_.head_masks.bind(backing_).slice(0, 0, columns);
    const ops::CertifiedHeadRows allowed{plan_.masks.bind(backing_).slice(1, 0, columns), legal};
    WorkspaceArena work(plan_.sample.bind(backing_));
    ops::certified_head_logits(hidden, model_.split_head, model_.head.n, needs, lead, logits, work, stream,
                               masked.empty() ? nullptr : &allowed);
    if (model_.bf16_logits) { ops::round_bf16_in_place(logits, stream); }
}

// The round's proposals for the host, in proposed_ids(), and the event behind them: a grammar's masks are filled beside the verification.
void Program::tell_proposals(int batch, int drafts) {
    const auto offered = batch == 1 ? plan_.ids.bind(backing_).slice(0, 1, drafts) : plan_.draft_ids.bind(backing_).slice(0, 0, batch * drafts);
    const PinnedResult ids{proposed_ids(), offered.data, offered.bytes()};
    store_pinned_group({&ids, 1}, device_.stream);
    cudaStreamCaptureStatus capture = cudaStreamCaptureStatusNone;
    CUDA_CHECK(cudaStreamIsCapturing(device_.stream, &capture));
    if (capture == cudaStreamCaptureStatusNone) {
        proposed_told_.record(device_.stream);
    } else {
        proposed_told_.record_external(device_.stream);
    }
}

bool Program::gated_round(std::span<const SequenceHandle> rows) {
    return !model_.dynamic_lora || std::ranges::any_of(rows, [&](auto s) { return lane(s).gate.cut(); });
}

ops::LoraLaneMask Program::head_lanes(const Tensor& selectors, int width) const {
    if (!model_.dynamic_lora) { return {}; }
    return {static_cast<const std::uint8_t*>(plan_.cut_switch.bind(backing_).data), static_cast<const int*>(selectors.data), width};
}

namespace {
std::atomic<bool> prompt_loans{true};
std::atomic<std::uint64_t> inside_calls{0};
}

std::uint64_t testing::snapshots_inside_calls() noexcept { return inside_calls.load(); }

void testing::set_prompt_loans(bool available) { prompt_loans = available; }

Tensor Program::prompt_rows(PromptRows which, int n) const {
    if (lent_rows_.data) {
        const auto pitch = lent_rows_.bytes / static_cast<std::size_t>(PromptRows::Count);
        if (!within_plan(3072ULL * 2 * n <= pitch)) { throw PlanExceeded("Mistral 5 prompt rows beyond their loan"); }
        return Tensor(static_cast<std::byte*>(lent_rows_.data) + static_cast<std::size_t>(which) * pitch,
                      DType::BF16, {3072, n});
    }
    const auto& slot = which == PromptRows::Hidden ? plan_.hidden
                     : which == PromptRows::Previous ? plan_.previous : plan_.embeddings;
    return slot.bind(backing_).slice(1, 0, n);
}

int Program::prompt_limit() const noexcept {
    const std::uint64_t lendable = prompt_loans && cache_ ? cache_->lendable_bytes() : 0;
    // Beside lanes that decode a prompt takes its whole chunk too: they wait once for 16,384 columns, not four times for
    // 4,096, and each of those four calls would bring most of the experts over PCIe again.
    if (!plan_.prompt_required || lendable >= plan_.prompt_required) { return plan_.chunk; }
    if (plan_.fallback_columns && lendable >= plan_.fallback_required) { return plan_.fallback_columns; }
    return std::min(plan_.chunk, plan_.resident_columns);
}

int Program::pair_limit(const Lane& l) const noexcept {
    const bool fits = plan_.pair_columns && !l.media && !l.gate.limit() && prompt_loans && cache_ &&
                      cache_->lendable_bytes() >= plan_.pair_required;
    return fits ? plan_.pair_columns : 0;
}

void Program::run(std::span<const SequenceHandle> rows, int width, bool decode, bool head, bool verify,
                  runtime::TokenMaskProvider* masks, bool copied, const DraftPaths* paths,
                  std::span<const PinnedUpload> beside, int tap) {
    const int batch = paths ? paths->count : static_cast<int>(rows.size());
    const int n = batch * width;
    if (batch < 1 || width < 1 || (verify ? !decode || !head || width < 2 : decode ? width != 1 : batch != 1)) {
        throw std::logic_error("Mistral 5 generation batch");
    }
    if (!within_plan(batch <= (paths ? plan_.paths : plan_.lanes) &&
                     width <= (verify ? (paths ? plan_.tree_drafts() : copied ? plan_.ready_drafts() : plan_.drafts) + 1 : plan_.prompt_step()))) {
        throw PlanExceeded("Mistral 5: a call wider than planned");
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
    const int lead = decode ? width : tap ? tap : std::min(width, plan_.chunk); // a pair's first chunk, the tokens before a snapshot, or the whole call
    const bool sent = std::exchange(staged_columns_, false) && verify && batch == 1 && !paths;
    auto sparse = paths ? path_call(rows.front(), *paths) : page_call(rows, 0, lead, verify, 0, 0, beside, sent);
    std::array<GdpState, 32> sequence;
    std::span<GdpState> recurrent = state_.recurrent;
    if (!decode) {
        const auto& l = lane(rows.front());
        const int slot = static_cast<int>(rows.front().lane);
        upload_pinned(ids.data, l.tokens.data() + l.processed, ids.bytes(), stream);
        recurrent = prompt_state(slot, sequence);
    }
    // The state behind a snapshot is built beside the lane's, which keeps the snapshot's until it is on its way.
    std::array<GdpState, 32> tail;
    std::span<GdpState> behind;
    if (tap) { behind = tail_views(recurrent, tail); }
    std::array<TrunkCall::Segment, 2> pair;
    if (lead < width) {
        // In each layer the second chunk starts from the state and the KV the first one leaves.
        pair[0] = {.first = 0, .columns = lead, .recurrent = recurrent, .sparse = sparse};
        pair[1] = {.first = lead, .columns = width - lead, .recurrent = tap ? behind : recurrent,
                   .sparse = page_call(rows, lead, width - lead, false, 0, lead),
                   .initial = tap ? std::span<const GdpState>(recurrent) : std::span<const GdpState>{}};
        sparse.batch.width = width;
        sparse.batch.context_bound = pair[1].sparse.batch.context_bound;
    }
    const auto segments = std::span<const TrunkCall::Segment>(pair).first(lead < width ? 2 : 0);
    Tensor embedded = !decode && model_.vision ? image_input(rows.front(), ids) : Tensor{};
    run_mapped(rows, sparse, recurrent, segments, embedded, decode, head, masks, copied, paths, {}, behind);
}

std::span<GdpState> Program::tail_views(std::span<GdpState> recurrent, std::span<GdpState> tail) {
    auto* at = static_cast<std::byte*>(plan_.tail_state.bind(backing_).data);
    auto behind = tail.first(recurrent.size());
    for (std::size_t i = 0; i < recurrent.size(); ++i) {
        behind[i] = recurrent[i];
        for (Tensor* t : {&behind[i].history, &behind[i].recurrent}) {
            t->data = at;
            at += (t->bytes() + 255) / 256 * 256;
        }
    }
    return behind;
}

void Program::run_mapped(std::span<const SequenceHandle> rows, const SparseMqaCall& sparse, std::span<GdpState> recurrent,
                         std::span<const TrunkCall::Segment> segments, Tensor embedded, bool decode, bool head,
                         runtime::TokenMaskProvider* masks, bool copied, const DraftPaths* paths, Tensor midpoint_carry,
                         std::span<const GdpState> behind) {
    const auto stream = device_.stream;
    const int batch = sparse.batch.batch, width = sparse.batch.width, n = batch * width;
    const bool verify = decode && width > 1;
    const bool grouped = !decode && rows.size() > 1;
    const int unit = grouped ? segments.front().columns : n;
    if (cpu_ && (decode || unit <= cpu_prompt_columns_)) { cpu_->wake(); }
    using Cache = runtime::expert_offload::ExpertResidency;
    if (quarantined_ring_.valid()) { throw std::runtime_error("Nano: unretired expert ring"); }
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
        Cache::LeaseHold& hold;
        Cache::FrameLease& quarantined;
        void end() noexcept {
            if (stream && stream->active() && !stream->end(compute) && hold.get().valid()) {
                quarantined = hold.release(); // the destructor must not refill these frames
            }
        }
        ~AheadSpan() { end(); }
    } ahead{ahead_.get(), stream, hold, quarantined_ring_};
    const bool wide = !decode && n > plan_.resident_columns;
    // A wide call can route to more experts than the fixed slots hold. Use two buffers,
    // one filling while the other computes.
    if (!decode && cache_ && (wide || (stage_.transfer && n > kResidentPromptColumns))) {
        const auto available = cache_->lendable_bytes();
        const auto pitch = cache_->lend_pitch();
        TrunkWorkspace need{};
        if (wide) {
            int widest = 0;
            for (const auto& part : segments) { widest = std::max(widest, part.columns); }
            need = prompt_workspace_bytes(model_, n, plan_.context, plan_.state.spec.storage, prompt_experts(unit),
                                          plan_.bf16_prompt_mma, plan_.q8_dual_int8, widest);
        }
        const auto scratch = wide ? prompt_loan_bytes(need) + prompt_rows_bytes(n) : 0;
        std::size_t staging = 0;
        if (stage_.transfer && n > kResidentPromptColumns) {
            // Only the full pinned bank uses this stream. All of its
            // frames have the same pitch. After an image window has
            // returned, lend before reserving any landing destinations.
            // Two 128-job buffers won at 512 and 1024 tokens,
            // two 64-job buffers at 2048 and 4096. Fall back to
            // the smaller loan, then the fixed serial buffer.
            for (int slots = n >= 512 && n < 2048 ? 256 : 128; pitch && slots >= 128; slots /= 2) {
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
        const ops::LoraLaneMask every;
        const auto ids = plan_.ids.bind(backing_).slice(0, 0, n);
        embed_tokens(model_, ids, embedded, main_, stream, adapts_prompt(lane(rows.front())) ? &every : nullptr);
    }
    if (cache_) { cache_->before_round(stream, !model_.lossless && decode); }
    guess_.reset();
    if (ring.data) { copy_ahead(ring, n); }
    const bool stock = decode && !gated_round(rows);
    // Only calls with the same backing and prompt arithmetic as capture.
    // The graph family ends with the tap, ordinary and close shapes in order.
    // Unlike the paged KV selectors, a prompt's recurrent views
    // are fixed at capture. Only the first lane uses these graphs.
    const bool fixed_prompt = !decode && head && !grouped && rows.front().lane == 0 && !paired_ && !wide && !graphs_.empty() &&
                              plan_.captures_close() && sparse.batch.context_bound <= 2048 &&
                              lane(rows.front()).processed < lane(rows.front()).prompt && !ring.data && !guess_ &&
                              (!cache_ || !cache_->reserved_per_layer()) &&
                              embedded.data == prompt_rows(PromptRows::Embeddings, width).data;
    if (decode && !graphs_.empty()) {
        graph(batch, width, sparse.batch.context_bound, copied, paths != nullptr, stock).launch(stream);
    } else if (!decode && head && width == 2 && !grouped && rows.front().lane == 0 && plan_.captures_close() && !graphs_.empty() &&
               segments.empty() && lane(rows.front()).processed >= lane(rows.front()).prompt &&
               sparse.batch.context_bound <= 2048) {
        graphs_.back().launch(stream);
    } else if (fixed_prompt && segments.empty() && width == 1 && prompt_graphs(plan_.context, plan_.chunk)) {
        graphs_[graphs_.size() - 2].launch(stream);
    } else if (fixed_prompt && segments.empty() && width >= kFirstPromptGraph && width <= kLastPromptGraph &&
               prompt_graphs(plan_.context, plan_.chunk)) {
        graphs_[graphs_.size() - 1 - kPromptGraphs + width - kFirstPromptGraph].launch(stream);
    } else if (fixed_prompt && !behind.empty() && segments.size() == 2 && segments.front().columns == width - 1 &&
               width >= kFirstTapGraph && width <= kLastTapGraph && captures_taps()) {
        graphs_[graphs_.size() - 1 - kPromptGraphs - kTapGraphs + width - kFirstTapGraph].launch(stream);
    } else {
        try {
            const auto& l = lane(rows.front());
            const bool probe = !decode && !l.replay_end && l.gate.limit() == l.processed + width - 1;
            // Generated tokens were decoded on the exact route. A replay of
            // them stays on it (advance_replay splits its calls there).
            const bool prompt_math = !decode && l.processed < l.prompt;
            forward_body(sparse, recurrent, decode, head && !grouped, cache_ ? static_cast<int>(cache_->reserved_per_layer()) : 0,
                         embedded, staged, probe, prompt_math, copied, segments, paths != nullptr, l.gate.cut(), stock);
            if (grouped && head) {
                // The logits of each independent prompt come from its own last column.
                const int count = static_cast<int>(segments.size());
                std::array<std::int32_t, kMaxLanes> last{};
                for (int i = 0; i < count; ++i) { last[i] = segments[i].first + segments[i].columns - 1; }
                auto scope = main_.scope();
                auto ends = main_.alloc(DType::BF16, {3072, count});
                ops::gather_listed_columns(prompt_rows(PromptRows::Hidden, n), std::span(last).first(count), ends, stream);
                auto logits = plan_.logits.bind(backing_).slice(1, 0, count);
                const ops::LoraLaneMask every;
                vocabulary_logits(model_, ends, logits, main_, stream, &every);
            }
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
    if (decode && head && model_.split_head) {
        bool masked = false;
        for (std::size_t i = 0; masks && i < rows.size(); ++i) { masked |= masks->constrained(i); }
        const bool certified = certified_round(rows, n);
        if (masked && certified && verify) {
            // The grammar advances over the round's drafts, so its masks come first (speculate).
        } else if (masked && certified) {
            // A plain round's masks are filled with its draw (draw).
            auto logits = plan_.logits.bind(backing_).slice(1, 0, n);
            vocabulary_logits(model_, plan_.hidden.bind(backing_).slice(1, 0, n), logits, main_, stream);
        } else {
            decode_head(rows, n, {});
        }
    }
    const auto snapshot = [&] {
        auto& l = lane(rows.front());
        const auto slot = rows.front().lane;
        l.processed += static_cast<std::uint32_t>(segments.front().columns);
        capture_prefix(l, slot);
        l.processed -= static_cast<std::uint32_t>(segments.front().columns);
        prefix_->order_lane_reuse(slot);
        for (std::size_t i = 0; i < recurrent.size(); ++i) {
            for (const auto& [to, from] : {std::pair{&recurrent[i].history, &behind[i].history}, std::pair{&recurrent[i].recurrent, &behind[i].recurrent}}) {
                CUDA_CHECK(cudaMemcpyAsync(to->data, from->data, to->bytes(), cudaMemcpyDeviceToDevice, stream));
            }
        }
        inside_calls.fetch_add(1, std::memory_order_relaxed);
    };
    if (!behind.empty() && !plan_.drafts) { snapshot(); }
    if (plan_.drafts && !verify && !segments.empty()) {
        for (std::size_t i = 0; i < segments.size(); ++i) {
            const auto& part = segments[i];
            record_history(rows[grouped ? i : 0], part.first, part.columns, false,
                           embedded.data ? embedded.slice(1, part.first, part.columns) : Tensor{}, grouped ? 0 : part.first);
            if (i == 0 && midpoint_carry.data) {
                const auto carry = plan_.carry.bind(backing_).slice(1, rows.front().lane, 1);
                CUDA_CHECK(cudaMemcpyAsync(midpoint_carry.data, carry.data, carry.bytes(), cudaMemcpyDeviceToDevice, stream));
            }
            if (i == 0 && !behind.empty()) { snapshot(); }
        }
    } else if (plan_.drafts && !verify) {
        for (int i = 0; i < batch; ++i) { record_history(rows[i], i * width, width, false, embedded); }
    }
    // All expert branches and the draft history have joined compute. The
    // route log and actual landings are separate from staged records.
    arenas.leave();
    ahead.end();
    if (ahead_) { ahead_->require_retired(); }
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
            trace_round_.position = decode || grouped ? eo::RouteTrace::kUnknownPosition : first.processed;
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
    // One prompt's readout, of the logits as the head wrote them: its record lands with the draw below. The lossless
    // route's, and one beside a step's record, come from the host's copy of the row.
    const std::span<const TokenId> asked = readout ? std::span<const TokenId>(lane(rows[0]).options.readout_tokens)
                                                   : std::span<const TokenId>{};
    const bool read_on_device = readout && lane(rows[0]).options.constraint.empty() && !model_.lossless &&
                                asked.size() <= static_cast<std::size_t>(ops::kReadoutIds);
    if (read_on_device) {
        const auto ids = plan_.read_ids.bind(backing_), count = plan_.read_count.bind(backing_);
        auto work = plan_.read_work.bind(backing_), record = plan_.read_record.bind(backing_);
        const int tokens = static_cast<int>(asked.size());
        upload_pinned_group(std::array<PinnedUpload, 2>{{{ids.data, asked.data(), asked.size_bytes()},
                                                         {count.data, &tokens, sizeof(tokens)}}}, stream);
        ops::readout_logits(logits.slice(1, 0, 1), ids, count, vocab, work, record, stream);
        CUDA_CHECK(cudaMemcpyAsync(read_back_->data(), record.data, (2 + asked.size()) * sizeof(float),
                                   cudaMemcpyDeviceToHost, stream));
    }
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
                const auto fill = provider->fill(i, {}, {}, mask, {});
                if (fill.dead) { result.failures_[i] = runtime::PendingRowFailure::ConstraintDeadEnd; }
                provider->uploaded(i, mask.size_bytes());
            }
        }
        const auto& constraint = l.options.constraint;
        draws_[i] = {};
        if (!constraint.empty() || (readout && !read_on_device)) {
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
    if (!decode) { // while the device computes the prompts' last call and draws
        for (const auto& s : rows) { index_copies(s.lane, lane(s).processed); }
    }
    auto* drawn = static_cast<int*>(results_->data());
    const std::array<PinnedResult, 2> told{{{drawn, out.data, n * sizeof(int)}, {drawn + n, faults.data, n * sizeof(int)}}};
    read_results(told);
    if (read_on_device) {
        const auto* const record = static_cast<const float*>(read_back_->data());
        readout->top_logprob = record[0];
        readout->top_token = static_cast<TokenId>(record[1]);
        readout->logprobs.assign(record + 2, record + 2 + asked.size());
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
