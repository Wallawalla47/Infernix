// The Program side of Qwen4's Vision encode window (docs/maintainer/qwen3_8-flash-next-design.md
// §19.3.2): admission plans the window, reserve keeps the media, the binding lends the window's
// expert frames (or defers or refuses the request), progress runs the layer-major pass in steps,
// prefill calls scatter the handoff's embeddings, and the handoff returns to the expert cache once the
// prompt's last call is enqueued (or the lane is released).

#include "models/qwen4/program/program_impl.h"
#include "core/plan_exceeded.h"

#include <algorithm>
#include <stdexcept>

namespace infernix::models::qwen4::detail {

namespace vx = qwen3_5::execution;

std::shared_ptr<const VisionAdmission> ProgramImpl::plan_vision(const qwen3_5::PreparedPromptData& prompt,
                                                                std::uint32_t reused) const {
    if (!parameters_.vision || !parameters_.model.config().vision) {
        throw std::invalid_argument("Qwen4: images and video need an engine started with --vision");
    }
    const qwen3_5::VisionConfig& config = *parameters_.model.config().vision;
    auto out     = std::make_shared<VisionAdmission>();
    out->control = qwen3_5::plan_vision_control(prompt, config);
    std::vector<VisionWindowItem> items;
    items.reserve(out->control.items.size());
    for (std::size_t i = 0; i < out->control.items.size(); ++i) {
        const auto& plan = out->control.items[i];
        // The tower attends within each temporal group (a still is one group of its h x w patches).
        const auto& grid = prompt.vision_items[i].grid;
        items.push_back({.token_begin     = plan.token_begin,
                         .token_end       = plan.token_end,
                         .patches         = static_cast<std::uint32_t>(prompt.vision_items[i].patch_count),
                         .merged          = static_cast<std::uint32_t>(plan.merged_count),
                         .attention_pairs = vision_attention_pairs(static_cast<std::uint64_t>(grid.temporal),
                                                                   static_cast<std::uint64_t>(grid.height) *
                                                                       static_cast<std::uint64_t>(grid.width))});
    }
    // The pass encodes only the items ending past the reused prefix.
    std::vector<std::size_t> patches;
    for (const auto& item : items) {
        if (item.token_end > reused) { patches.push_back(item.patches); }
    }
    const std::size_t pass_bytes = patches.empty() ? 0 : vx::plan_vision_pass(config, *parameters_.vision, patches).bytes;
    const auto& overlay          = parameters_.model.overlay_vision();
    const std::size_t staging    = overlay ? vx::vision_staging_align(overlay->layout.staging_bytes) : 0;
    // The window's frame unit: the expert cache's lending pitch, or (the resident mode's own window) 256 bytes.
    const std::uint64_t unit = options_.resident_experts ? 256U : residency_->lend_pitch();
    out->window = plan_vision_window(items, reused, pass_bytes, staging, work_capacity_, unit,
                                     static_cast<std::uint32_t>(parameters_.vision->merger_fc2.weight.n),
                                     config.hidden_size, config.depth);
    return out;
}

void ProgramImpl::vision_reserve(Lane& lane, std::shared_ptr<const VisionAdmission> admission,
                                 const qwen3_5::PreparedPromptData& prompt) {
    auto vision        = std::make_unique<LaneVision>();
    const auto& window = admission->window;
    if (window.items.empty()) {
        vision->encoded = true; // every item lies in the reused prefix
    } else {
        // The encoded items are a suffix of the prompt's items (those ending past the reused prefix).
        const std::uint32_t first = window.items.front();
        vision->control           = qwen3_5::build_vision_control(prompt, admission->control, first);
        for (std::size_t k = 0; k < vision->control.items.size(); ++k) {
            const auto& payload = prompt.media_payloads.at(first + k);
            const auto& control = vision->control.items[k];
            if (!payload || payload->patch_count() != control.patch_count) {
                throw std::invalid_argument("Qwen4: a Vision item's patches do not match its grid");
            }
            vision->payloads.push_back(payload);
            for (const std::int32_t token : control.scatter_indices) {
                vision->visual.push_back(static_cast<std::uint32_t>(token));
            }
        }
        if (!std::is_sorted(vision->visual.begin(), vision->visual.end()) ||
            vision->visual.size() != window.encoded_tokens) {
            throw std::logic_error("Qwen4: the encoded visual tokens disagree with the window plan");
        }
    }
    vision->admission = std::move(admission);
    lane.vision       = std::move(vision);
}

std::uint64_t ProgramImpl::vision_lendable() const noexcept {
    const std::uint64_t limit = testing::vision_lend_limit();
    const std::uint64_t bytes = options_.resident_experts ? (vision_window_held_ ? 0U : vision_window_.bytes)
                                : residency_->frames() > 0 ? residency_->lendable_bytes()
                                                           : 0U;
    return limit != 0 ? std::min(bytes, limit) : bytes;
}

std::uint64_t ProgramImpl::vision_lend_capacity() const noexcept {
    const std::uint64_t limit = testing::vision_lend_limit();
    const std::uint64_t bytes = options_.resident_experts       ? vision_window_.bytes
                                : residency_->frames() > 0 ? residency_->lend_capacity_bytes()
                                                           : 0U;
    return limit != 0 ? std::min(bytes, limit) : bytes;
}

void ProgramImpl::vision_make_room(const VisionAdmission* vision) {
    if (vision == nullptr || vision->window.items.empty() || !kv_elastic_ ||
        vision->window.lease_bytes <= vision_lend_capacity()) {
        return;
    }
    if (std::any_of(lanes_.begin(), lanes_.end(), [](const Lane& lane) { return lane.phase != Phase::Free; })) {
        return;
    }
    // Nothing is lent with every lane idle, so the frames grow by what the pool gives back. The
    // blocks evicted keep their Host copies (a later match restores them).
    shrink_kv(true);
}

bool ProgramImpl::vision_divide(LaneVision& vision, std::uint64_t limit) const {
    const auto& overlay       = parameters_.model.overlay_vision();
    const std::size_t staging = overlay ? vx::vision_staging_align(overlay->layout.staging_bytes) : 0;
    std::vector<std::size_t> patches;
    for (const auto& item : vision.control.items) { patches.push_back(item.patch_count); }
    auto divided = divide_vision_window(
        vision.admission->window, limit, staging, options_.resident_experts ? 256U : residency_->lend_pitch(),
        [&](std::size_t first, std::size_t count) {
            return vx::plan_vision_pass(*parameters_.model.config().vision, *parameters_.vision, std::span(patches).subspan(first, count)).bytes;
        });
    if (!divided) { return false; }
    diagnostic("the request's " + std::to_string(patches.size()) + " images and videos are encoded in " + std::to_string(divided->passes.size()) +
                   " passes: one would take " + std::to_string(vision.admission->window.lease_bytes >> 20) + " MiB",
               DiagnosticLevel::Debug);
    auto admission    = std::make_shared<VisionAdmission>(*vision.admission);
    admission->window = std::move(*divided);
    vision.admission  = std::move(admission);
    return true;
}

std::optional<BindingReservation> ProgramImpl::vision_lend(Lane& lane, std::uint32_t index) {
    LaneVision& v = *lane.vision;
    if (v.admission->window.items.empty()) { return std::nullopt; } // every item lies in the reused prefix
    const std::uint64_t need = v.admission->window.lease_bytes;
    if (options_.resident_experts) {
        // The resident window: one lane holds it from its binding to its release (its handoff lives until the
        // prompt's last prefill call), so another lane's binding waits while it runs.
        if (need <= vision_lendable()) {
            v.lease = ExpertResidency::FrameLease{.pool = 0, .first = 0, .count = 1,
                                                  .memory = DeviceSpan{vision_window_.p, static_cast<std::size_t>(need)}};
            vision_window_held_ = true;
            return std::nullopt;
        }
        // No pages short: a fresh request waits while the holder runs; for a resumed one, which holds the turn, no other
        // lane runs, so the Engine pauses a resident (reclaim_cache: the cache has nothing to give).
        BindingReservation wait{.reclaim_cache = false};
        if (need <= vision_lend_capacity() && vision_window_held_) { return wait; }
        if (need > vision_lend_capacity() && vision_divide(v, vision_lend_capacity())) { return vision_lend(lane, index); }
        wait.capacity_possible = false;
        wait.refusal           = std::make_exception_ptr(RequestError(
            RequestErrorKind::MediaBudgetExceeded,
            "the request's images and videos need " + std::to_string((need + (1U << 20) - 1) >> 20) +
                " MiB for their Vision encode, and the encode window holds " +
                std::to_string(vision_lend_capacity() >> 20) + " MiB; send fewer or smaller images"));
        return wait;
    }
    // Another prompt's stream ring, wide arena and walk area, and the wide workspace, go back between
    // its calls (its next streamed call lends again, design §19.3.8 F3), but not inside a layer walk's
    // span or a wide call. For a window that does not fit they go back only when they hold every lent
    // frame, so the window then fits: a window that waits leaves them alone.
    if (need > vision_lendable() && !walk_.active && !wide_active_ && need <= vision_lend_capacity()) {
        if (residency_->stats().lent_frames == returnable_frames()) {
            return_stream_lease();
            return_wide_work();
        }
    }
    if (need <= vision_lendable()) {
        return_stream_lease(); // a prefill ring is lent again by the next streamed chunk
        // Promotions still landing in the run are waited for by compute and the weight stream's
        // transfer stream.
        const cudaStream_t writers[] = {device_.transfer_stream};
        v.lease = residency_->lend(need, device_.stream, writers);
        return std::nullopt;
    }
    // No pages short: a fresh request waits while other lanes run. A resumed one holds the turn, in which no other lane
    // runs and gives its frames back, so the Engine pauses a resident for it (reclaim_cache: the cache has nothing to give).
    BindingReservation out{.reclaim_cache = false};
    for (std::uint32_t i = 0; i < options_.max_concurrency; ++i) {
        if (i != index && lanes_[i].phase != Phase::Free) { return out; }
    }
    if (vision_divide(v, vision_lendable())) { return vision_lend(lane, index); }
    out.capacity_possible = false;
    out.refusal           = std::make_exception_ptr(RequestError(
        RequestErrorKind::MediaBudgetExceeded,
        "the request's images and videos need " + std::to_string((need + (1U << 20) - 1) >> 20) +
            " MiB of expert-cache frames for their Vision encode, and the cache can lend " +
            std::to_string(vision_lendable() >> 20) +
            " MiB with the request's context reserved; send fewer or smaller images, or a shorter "
            "conversation"));
    return out;
}

void ProgramImpl::vision_step(Lane& lane) {
    LaneVision& v                        = *lane.vision;
    const VisionWindowPlan& window       = v.admission->window;
    const qwen3_5::VisionConfig& config  = *parameters_.model.config().vision;
    const cudaStream_t s                 = device_.stream;
    const auto out                       = parameters_.vision->merger_fc2.weight.n;
    if (!v.pass) {
        // The binding lent the handoff (W) or handoff and window (L) (vision_lend).
        if (!v.lease.valid()) { throw std::logic_error("Qwen4: a Vision window runs without its lease"); }
        v.handoff = Tensor(v.lease.memory.data, DType::BF16, {out, static_cast<std::int32_t>(window.encoded_tokens)});
        DeviceSpan memory;
        if (window.lease) {
            const std::size_t at = align(window.handoff_bytes);
            memory = {static_cast<std::byte*>(v.lease.memory.data) + at, v.lease.memory.bytes - at};
        } else {
            // Placement W: the whole pass runs in this call from the prefill workspace, idle between
            // units and stream-ordered on compute.
            work_->reset();
            memory = work_->alloc_bytes(window.window_bytes);
        }
        const vx::VisionParameters* weights = &*parameters_.vision;
        std::size_t staging                 = 0;
        if (const auto& overlay = parameters_.model.overlay_vision()) {
            staging   = vx::vision_staging_align(overlay->layout.staging_bytes);
            v.stream  = std::make_unique<vx::VisionWeightStream>(device_, *overlay, static_cast<std::byte*>(memory.data));
            v.weights = v.stream->window_weights(*parameters_.vision);
            weights   = &*v.weights;
        }
        const DeviceSpan arena{static_cast<std::byte*>(memory.data) + staging, memory.bytes - staging};
        std::vector<std::size_t> patches;
        std::vector<vx::VisionTowerItem> items;
        std::size_t column     = v.pass_column;
        const std::size_t past = v.pass_item + window.passes.at(v.pass_index);
        for (std::size_t k = v.pass_item; k < past; ++k) {
            const auto& control = v.control.items[k];
            patches.push_back(control.patch_count);
            const Tensor output(static_cast<std::byte*>(v.handoff.data) + 2ULL * out * column, DType::BF16,
                                {out, static_cast<std::int32_t>(control.merged_count)});
            items.push_back({.patches = v.payloads[k]->data(), .control = &control, .output = output});
            column += control.merged_count;
        }
        v.layout = std::make_unique<vx::VisionPassLayout>(vx::plan_vision_pass(config, *parameters_.vision, patches));
        if (!within_plan(v.layout->bytes <= arena.bytes)) { throw PlanExceeded("Qwen4: the Vision pass exceeds its window"); }
        if (v.pass_index == 0) {
            v.timer.emplace();
            lane.tower_wait = {.started = Clock::now(), .ahead = {}};
        }
        v.pass_item   = past;
        v.pass_column = column;
        v.pass = std::make_unique<vx::VisionTowerPass>(device_, config, *weights, std::move(items), arena, *v.layout,
                                                       v.stream.get());
    }
    // Placement W: every stage now. L: `layers_per_step` layers per call; the embedding rides with the
    // first step and the merger with the last.
    const std::uint32_t stages = vx::VisionTowerPass::stages(config.depth);
    std::uint32_t end          = stages;
    if (window.lease) {
        const std::uint32_t next = v.pass->next_stage();
        end                      = (next == 0 ? 1 : next) + window.layers_per_step;
        if (end > config.depth) { end = stages; }
    }
    // Each step is timed alone: between steps the stream runs other lanes' work (RX-341).
    v.timer->time([&] { return CudaEventTimer(device_); }, [&] { v.pass->advance(end); });
    if (!v.pass->done()) { return; }
    if (v.stream) { v.stream->finish(s); }
    if (++v.pass_index < window.passes.size()) { // the next items', from the next step on, in the same window
        v.pass.reset();
        v.layout.reset();
        v.weights.reset();
        v.stream.reset();
        return;
    }
    if (window.lease && !options_.resident_experts) {
        // Only the handoff stays lent; the window's frames go back once compute reaches here. (The resident window
        // stays whole until the lane releases it.)
        auto tail = residency_->split(v.lease, align(window.handoff_bytes));
        residency_->give_back(tail, s);
    }
    v.pass.reset();
    v.layout.reset();
    v.weights.reset();
    v.stream.reset();
    v.payloads.clear(); // the media payloads are not needed again
    v.encoded = true;
}

void ProgramImpl::vision_release(Lane& lane) noexcept {
    LaneVision& v        = *lane.vision;
    const cudaStream_t s = device_.stream;
    // The window goes back after the uploads are proven done: finish orders compute after them (a failure there falls
    // back to waiting for the transfer stream on the host), and a failure of any step is reported, never allowed to
    // skip the return (RX-347).
    release_vision_window(
        [&] { if (v.stream) { v.stream->finish(s); } },
        [&] { CUDA_CHECK(cudaStreamSynchronize(device_.transfer_stream)); },
        [&] {
            // Release follows the last prefill call's enqueue, so the tower's stop may still be in
            // flight: its time is read once it has completed (vision_seconds_of) and waited for when the
            // request ends or pauses (settled_vision_seconds), never here.
            if (v.encoded && v.timer) {
                if (const auto ms = v.timer->try_elapsed_ms()) {
                    lane.vision_seconds = *ms * 1e-3;
                } else {
                    lane.vision_timer = std::move(v.timer);
                }
            }
            v.pass.reset();
            v.layout.reset();
            v.weights.reset();
            v.stream.reset();
        },
        [&] {
            if (!v.lease.valid()) { return; }
            if (options_.resident_experts) {
                // The next holder's work runs on the same compute stream after this lane's, and an offloaded
                // tower's first upload waits for that stream (VisionWeightStream), so the window is free here.
                v.lease             = {};
                vision_window_held_ = false;
            } else {
                residency_->give_back(v.lease, s);
            }
        },
        [&](const char* what) {
            diagnostic(std::string("Qwen4: a Vision window's release failed while ") + what, DiagnosticLevel::Warning);
        });
    lane.vision.reset();
}

const execution::VisionInput* ProgramImpl::stage_vision(Lane& lane, std::uint32_t begin, std::int32_t width) {
    if (!lane.vision || lane.vision->visual.empty()) { return nullptr; }
    const LaneVision& v = *lane.vision;
    auto* words         = reinterpret_cast<std::int32_t*>(host_io() + io_layout_.vision_columns);
    const VisualSlice slice =
        visual_slice(v.visual, begin, begin + static_cast<std::uint32_t>(width), begin,
                     std::span<std::int32_t>(words, static_cast<std::size_t>(columns_)));
    if (slice.count == 0) { return nullptr; }
    const std::int32_t out = v.handoff.ne[0];
    auto* base             = static_cast<std::byte*>(io_device_.p);
    vision_input_          = {Tensor(static_cast<std::byte*>(v.handoff.data) + 2ULL * out * slice.first, DType::BF16,
                                     {out, static_cast<std::int32_t>(slice.count)}),
                              Tensor(base + io_layout_.vision_columns, DType::I32, {static_cast<std::int32_t>(slice.count)})};
    return &vision_input_;
}

const execution::VisionInput* ProgramImpl::stage_mtp_vision(Lane& lane, std::uint32_t first, std::int32_t cells,
                                                            std::int32_t subchunks) {
    if (!lane.vision || lane.vision->visual.empty() || cells <= 0) { return nullptr; }
    const LaneVision& v    = *lane.vision;
    const std::int32_t out = v.handoff.ne[0];
    auto* words            = reinterpret_cast<std::int32_t*>(host_io() + io_layout_.mtp_vision_columns);
    auto* base             = static_cast<std::byte*>(io_device_.p);
    mtp_vision_inputs_.assign(static_cast<std::size_t>(subchunks), execution::VisionInput{});
    for (std::int32_t k = 0; k < subchunks; ++k) {
        // Cell c of sub-chunk k sits at first + 512k + c and takes token first + 512k + c + 1.
        const std::int32_t n    = std::min(execution::kMtpChunkColumns, cells - k * execution::kMtpChunkColumns);
        const std::uint32_t lo  = first + static_cast<std::uint32_t>(k * execution::kMtpChunkColumns) + 1U;
        const std::size_t at    = static_cast<std::size_t>(k) * execution::kMtpChunkColumns;
        const VisualSlice slice = visual_slice(v.visual, lo, lo + static_cast<std::uint32_t>(n), lo,
                                               std::span<std::int32_t>(words + at, static_cast<std::size_t>(n)));
        if (slice.count == 0) { continue; }
        mtp_vision_inputs_[static_cast<std::size_t>(k)] = {
            Tensor(static_cast<std::byte*>(v.handoff.data) + 2ULL * out * slice.first, DType::BF16,
                   {out, static_cast<std::int32_t>(slice.count)}),
            Tensor(base + io_layout_.mtp_vision_columns + 4ULL * at, DType::I32, {static_cast<std::int32_t>(slice.count)})};
    }
    return mtp_vision_inputs_.data();
}

} // namespace infernix::models::qwen4::detail
