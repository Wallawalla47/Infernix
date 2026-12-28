#include "models/qwen3_5/program/internal.h"
#include "models/qwen3_5/execution/vision.h"
#include "models/qwen3_5/execution/vision_overlay.h"
#include "models/qwen3_5/execution/vision_tower.h"

#include "core/device.h"
#include "core/layout.h"
#include "core/nvtx.h"
#include "models/qwen3_5/program/vision_control.h"
#include "infernix/ops/linear.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <utility>

namespace infernix::models::qwen3_5::execution {
namespace {

std::size_t checked_mul(std::size_t a, std::size_t b, const char* label) {
    if (b != 0 && a > std::numeric_limits<std::size_t>::max() / b) {
        throw std::overflow_error(std::string("Vision ") + label + " overflows size_t");
    }
    return a * b;
}

std::size_t checked_add(std::size_t a, std::size_t b, const char* label) {
    if (b > std::numeric_limits<std::size_t>::max() - a) {
        throw std::overflow_error(std::string("Vision ") + label + " overflows size_t");
    }
    return a + b;
}

std::size_t align_up(std::size_t value, std::size_t alignment, const char* label) {
    if (alignment == 0 || (alignment & (alignment - 1)) != 0) {
        throw std::invalid_argument(std::string("Vision ") + label +
                                    " alignment must be a power of two");
    }
    return checked_add(value, alignment - 1, label) & ~(alignment - 1);
}

constexpr std::size_t kWorkspaceAlignment = 256;

struct VisionWorkspaceLayout {
    TensorRegion position_ids;
    TensorRegion pos_indices;
    TensorRegion pos_weights;
    TensorRegion x;
    TensorRegion patch_bf16;
    TensorRegion qkv;
    TensorRegion attention_norm;
    TensorRegion mlp_up;
    TensorRegion mlp_norm;
    TensorRegion normalized;
    TensorRegion merger_hidden;
    LayoutRegion patch_scratch, qkv_scratch, projection_scratch;
    LayoutRegion up_scratch, down_scratch, merger_first_scratch, merger_second_scratch;
    std::size_t bytes = 0;
};

TensorRegion alias_tensor(const TensorRegion& storage, DType dtype,
                          std::initializer_list<std::int32_t> shape, const char* label) {
    Tensor tensor(nullptr, dtype, shape);
    if (tensor.bytes() > storage.region.bytes) {
        throw std::logic_error(std::string("Vision ") + label +
                               " does not fit its aliased storage");
    }
    TensorRegion out;
    out.region = LayoutRegion{storage.region.offset, tensor.bytes(), storage.region.alignment};
    out.dtype  = dtype;
    std::copy(shape.begin(), shape.end(), out.shape.begin());
    return out;
}

VisionWorkspaceLayout build_workspace_layout(const VisionConfig& config,
                                             const VisionParameters& parameters,
                                             std::size_t patches64, std::size_t tokens64,
                                             std::size_t handoff_offset_bytes,
                                             std::size_t* encode_extent = nullptr) {
    if (patches64 == 0 || tokens64 == 0 ||
        patches64 != checked_mul(tokens64,
                                 dimension(std::uint64_t(config.spatial_merge_size) *
                                           config.spatial_merge_size),
                                 "patch/token relation")) {
        throw std::invalid_argument(
            "Vision workspace requires the configured positive patch/token ratio");
    }
    if (patches64 > static_cast<std::size_t>(std::numeric_limits<std::int32_t>::max()) ||
        tokens64 > static_cast<std::size_t>(std::numeric_limits<std::int32_t>::max())) {
        throw std::overflow_error("Vision request dimensions exceed int32");
    }
    const auto patches = static_cast<std::int32_t>(patches64);
    const auto tokens  = static_cast<std::int32_t>(tokens64);

    const auto capacity = [](const LinearParameters& p, std::int32_t first, std::int32_t last) {
        return ops::linear_workspace_capacity_bytes(p.weight.qtype, p.weight.n, p.weight.k,
                                                    p.policy, first, last);
    };
    const auto minimum_patches =
        dimension(std::uint64_t(config.spatial_merge_size) * config.spatial_merge_size);
    std::size_t qkv_bytes = 0, projection_bytes = 0, up_bytes = 0, down_bytes = 0;
    for (const auto& layer : parameters.layers) {
        qkv_bytes = std::max(qkv_bytes, capacity(layer.qkv, minimum_patches, patches));
        projection_bytes =
            std::max(projection_bytes, capacity(layer.output, minimum_patches, patches));
        up_bytes   = std::max(up_bytes, capacity(layer.fc1, minimum_patches, patches));
        down_bytes = std::max(down_bytes, capacity(layer.fc2, minimum_patches, patches));
    }
    LayoutBuilder builder;
    const auto scratch = [&](std::size_t bytes, const char* label) {
        auto scope = builder.scope();
        // A borrowed WorkspaceArena needs backing even when this Op uses no scratch.
        return builder.add(std::max(std::size_t{1}, bytes), kWorkspaceAlignment, label);
    };
    VisionWorkspaceLayout out;
    const auto add = [&](DType dtype, std::initializer_list<std::int32_t> shape,
                         const char* label) {
        return builder.add_tensor(dtype, shape, kWorkspaceAlignment, label);
    };
    out.x = add(DType::BF16, {dimension(config.hidden_size), patches}, "vision residual");
    {
        auto position_lifetime = builder.scope();
        out.position_ids       = add(DType::I32, {patches, 2}, "vision position ids");
        {
            auto patch_scope = builder.scope();
            out.patch_bf16 =
                add(DType::BF16, {dimension(config.patch_width()), patches}, "vision BF16 patches");
            out.patch_scratch =
                scratch(capacity(parameters.patch_embedding, minimum_patches, patches),
                        "patch projection scratch");
        }
        {
            auto position_scope = builder.scope();
            out.pos_indices     = add(DType::I32, {4, patches}, "vision position indices");
            out.pos_weights     = add(DType::FP32, {4, patches}, "vision position weights");
        }
        {
            auto attention_scope = builder.scope();
            out.qkv = add(DType::BF16, {3 * dimension(config.hidden_size), patches}, "vision QKV");
            out.attention_norm     = add(DType::BF16, {dimension(config.hidden_size), patches},
                                         "vision attention norm/attended");
            out.qkv_scratch        = scratch(qkv_bytes, "QKV scratch");
            out.projection_scratch = scratch(projection_bytes, "attention output scratch");
        }
        {
            auto mlp_scope = builder.scope();
            out.mlp_up =
                add(DType::BF16, {dimension(config.intermediate_size), patches}, "vision MLP up");
            out.mlp_norm =
                add(DType::BF16, {dimension(config.hidden_size), patches}, "vision MLP norm/down");
            out.up_scratch   = scratch(up_bytes, "MLP up scratch");
            out.down_scratch = scratch(down_bytes, "MLP down scratch");
        }
    }
    {
        auto merger_scope = builder.scope();
        out.normalized =
            add(DType::BF16, {dimension(config.hidden_size), patches}, "vision merger norm");
        out.merger_first_scratch =
            scratch(capacity(parameters.merger_fc1, 1, tokens), "merger first scratch");
        out.merger_hidden = alias_tensor(
            out.x, DType::BF16, {dimension(config.merger_width()), tokens}, "merger hidden");
    }
    out.bytes                = builder.finish(1, "vision workspace");
    if (encode_extent != nullptr) { *encode_extent = out.bytes; }
    const auto final_scratch = std::max(std::size_t{1}, capacity(parameters.merger_fc2, 1, tokens));
    {
        LayoutBuilder finish;
        (void)finish.add(handoff_offset_bytes, kWorkspaceAlignment, "handoff start");
        (void)finish.add(
            checked_mul(checked_mul(parameters.merger_fc2.weight.n, tokens64, "output elements"), 2,
                        "output bytes"),
            1, "handoff");
        out.merger_second_scratch =
            finish.add(final_scratch, kWorkspaceAlignment, "merger second scratch");
        out.bytes = std::max(out.bytes, finish.finish(1, "merger call"));
    }
    return out;
}

std::size_t output_handoff_bytes(std::int32_t output_hidden, std::size_t merged_tokens) {
    if (merged_tokens == 0 ||
        merged_tokens > static_cast<std::size_t>(std::numeric_limits<std::int32_t>::max())) {
        throw std::invalid_argument("Vision output handoff extent must fit positive int32");
    }
    LayoutBuilder layout;
    (void)layout.add_tensor(DType::BF16, {output_hidden, static_cast<std::int32_t>(merged_tokens)},
                            kWorkspaceAlignment, "Vision item output handoff");
    return layout.finish(kWorkspaceAlignment, "Vision item output handoff layout");
}

std::size_t merger_hidden_bytes(const VisionConfig& config, std::size_t merged_tokens) {
    if (merged_tokens == 0 ||
        merged_tokens > static_cast<std::size_t>(std::numeric_limits<std::int32_t>::max())) {
        throw std::invalid_argument("Vision merger hidden extent must fit positive int32");
    }
    Tensor tensor(nullptr, DType::BF16,
                  {dimension(config.merger_width()), static_cast<std::int32_t>(merged_tokens)});
    return tensor.bytes();
}

} // namespace

VisionContext::VisionContext(DeviceContext& ctx, const Parameters& parameters)
    : ctx_(ctx), config_(parameters.model.config().vision.value()),
      parameters_(parameters.vision.value()) {}

VisionContext::VisionContext(DeviceContext& ctx, const VisionConfig& config,
                             const VisionParameters& parameters)
    : ctx_(ctx), config_(config), parameters_(parameters) {}

std::size_t VisionContext::workspace_bytes(const VisionConfig& config,
                                           const VisionParameters& parameters, std::size_t patches,
                                           std::size_t merged_tokens,
                                           const VisionWorkspacePlan& plan) {
    return build_workspace_layout(config, parameters, patches, merged_tokens,
                                  plan.handoff_offset_bytes)
        .bytes;
}

VisionWorkspacePlan VisionContext::plan_workspace(const VisionConfig& config,
                                                  const VisionParameters& parameters,
                                                  std::uint32_t max_merged_tokens,
                                                  std::size_t general_capacity_bytes) {
    if (max_merged_tokens == 0 || general_capacity_bytes == 0) {
        throw std::invalid_argument("Vision workspace extents must be positive");
    }
    VisionWorkspacePlan out;
    out.output_hidden          = parameters.merger_fc2.weight.n;
    out.max_merged_tokens      = max_merged_tokens;
    out.general_capacity_bytes = general_capacity_bytes;
    out.handoff_offset_bytes =
        align_up(std::max(general_capacity_bytes, merger_hidden_bytes(config, max_merged_tokens)),
                 kWorkspaceAlignment, "handoff offset");
    out.handoff_capacity_bytes = output_handoff_bytes(out.output_hidden, max_merged_tokens);
    out.encode_peak_bytes =
        build_workspace_layout(
            config, parameters,
            checked_mul(max_merged_tokens,
                        std::uint64_t(config.spatial_merge_size) * config.spatial_merge_size,
                        "capacity patch count"),
            max_merged_tokens, out.handoff_offset_bytes)
            .bytes;
    out.capacity_bytes = std::max(
        out.encode_peak_bytes,
        checked_add(out.handoff_offset_bytes, out.handoff_capacity_bytes, "workspace capacity"));
    return out;
}

VisionWorkspacePlan VisionContext::plan_overlay_window(const VisionConfig& config,
                                                       const VisionParameters& parameters,
                                                       std::size_t max_patches,
                                                       std::uint32_t max_merged_tokens) {
    if (max_merged_tokens == 0 || max_patches == 0) {
        throw std::invalid_argument("Vision overlay window extents must be positive");
    }
    // Place the output handoff after the encode tensors so the borrowed lease never aliases
    // live activations; there is no general reservation in an overlay window.
    std::size_t encode_extent = 0;
    // A zero handoff offset is rejected, and the encode extent is captured before the handoff
    // region is laid out, so measure the encode tensors with an aligned placeholder offset.
    (void)build_workspace_layout(config, parameters, max_patches, max_merged_tokens,
                                 kWorkspaceAlignment, &encode_extent);
    const std::size_t handoff_offset = align_up(encode_extent, kWorkspaceAlignment,
                                                "overlay handoff offset");
    const auto layout =
        build_workspace_layout(config, parameters, max_patches, max_merged_tokens, handoff_offset);
    VisionWorkspacePlan out;
    out.output_hidden          = parameters.merger_fc2.weight.n;
    out.max_merged_tokens      = max_merged_tokens;
    out.general_capacity_bytes = 0;
    out.handoff_offset_bytes   = handoff_offset;
    out.handoff_capacity_bytes = output_handoff_bytes(out.output_hidden, max_merged_tokens);
    out.encode_peak_bytes      = layout.bytes;
    out.capacity_bytes         = std::max(
        out.encode_peak_bytes,
        checked_add(out.handoff_offset_bytes, out.handoff_capacity_bytes, "window capacity"));
    return out;
}

Tensor VisionContext::bind_output(DeviceSpan backing, const VisionWorkspacePlan& plan,
                                  std::size_t merged_tokens) {
    if (backing.data == nullptr || backing.bytes < plan.capacity_bytes || merged_tokens == 0 ||
        merged_tokens > plan.max_merged_tokens) {
        throw std::invalid_argument("Vision output binding exceeds its workspace plan");
    }
    const std::size_t bytes = output_handoff_bytes(plan.output_hidden, merged_tokens);
    if (bytes > plan.handoff_capacity_bytes) {
        throw std::logic_error("Vision output binding exceeds its handoff region");
    }
    TensorRegion region;
    region.region = LayoutRegion{plan.handoff_offset_bytes, bytes, kWorkspaceAlignment};
    region.dtype  = DType::BF16;
    region.shape  = {plan.output_hidden, static_cast<std::int32_t>(merged_tokens), 1, 1};
    return region.bind(backing);
}

void VisionContext::encode(const VisionItemView& item, Tensor& output, DeviceSpan backing,
                           const VisionWorkspacePlan& plan, VisionWeightStream* weight_stream) const {
    VisionProgress whole;
    (void)run(item, output, backing, plan, weight_stream, whole, parameters_.layers.size());
}

bool VisionContext::step(const VisionItemView& item, Tensor& output, DeviceSpan backing, const VisionWorkspacePlan& plan,
                         VisionProgress& progress, std::size_t layers) const {
    return run(item, output, backing, plan, nullptr, progress, layers);
}

std::size_t VisionContext::step_layers(const qwen3_5::VisionItemControl& control) const noexcept {
    // Over P patches in frames of S a layer's attention is 4 H P S operations, its projections and MLP some 24 H^2 P.
    const auto work = [&](double patches, double frame) { return patches * (frame + 6.0 * static_cast<double>(config_.hidden_size)); };
    const double patches = static_cast<double>(control.patch_count), most = static_cast<double>(kStepPatches);
    return static_cast<std::size_t>(std::max(1.0, 2.0 * work(most, most) / work(patches, static_cast<double>(control.segment_length))));
}

bool VisionContext::run(const VisionItemView& item, Tensor& output, DeviceSpan backing, const VisionWorkspacePlan& plan,
                        VisionWeightStream* weight_stream, VisionProgress& progress, std::size_t layers) const {
    if (item.control == nullptr) { throw std::invalid_argument("Vision item control is null"); }
    const qwen3_5::VisionItemControl& control = *item.control;
    const EncodedSegments encoded(control, item.patches);
    const auto patches64 = static_cast<std::size_t>(encoded.patches), tokens64 = static_cast<std::size_t>(encoded.tokens);
    nvtx::ScopedRange encode_range(nvtx::Name::VisionEncode, nvtx::Category::Vision,
                                   static_cast<std::uint64_t>(patches64));
    if (item.patches.patch_count() != control.patch_count) {
        throw std::invalid_argument("Vision processor patch buffer has invalid shape");
    }
    if (output.dtype != DType::BF16 || output.ne[0] != parameters_.merger_fc2.weight.n ||
        output.ne[1] != static_cast<std::int32_t>(control.merged_count) || output.ne[2] != 1 ||
        output.ne[3] != 1 || !output.is_contiguous() || output.data == nullptr) {
        throw std::invalid_argument("Vision output must be contiguous BF16 [H,V]");
    }
    const Tensor planned_output = bind_output(backing, plan, control.merged_count);
    if (output.data != planned_output.data || output.bytes() != planned_output.bytes()) {
        throw std::invalid_argument("Vision output does not name the planned handoff region");
    }
    const VisionWorkspaceLayout layout = build_workspace_layout(
        config_, parameters_, patches64, tokens64, plan.handoff_offset_bytes);
    if (layout.bytes > plan.encode_peak_bytes || backing.bytes < plan.capacity_bytes) {
        throw std::invalid_argument("Vision workspace capacity is too small for request");
    }
    cudaStream_t stream = ctx_.stream;
    // The shared tower stages (vision_tower.h) over this plan's buffers.
    Tensor x = layout.x.bind(backing);
    const VisionEmbedBuffers embed{.position_ids  = layout.position_ids.bind(backing),
                                   .patches       = layout.patch_bf16.bind(backing),
                                   .pos_indices   = layout.pos_indices.bind(backing),
                                   .pos_weights   = layout.pos_weights.bind(backing),
                                   .patch_scratch = layout.patch_scratch.bind(backing)};
    const std::size_t begin = progress.layers, end = std::min(parameters_.layers.size(), begin + layers);
    if (begin == 0) {
        vision_embed(stream, config_, parameters_, control, item.patches, encoded, embed, x, weight_stream);
    } else {
        const auto* saved = static_cast<const std::byte*>(progress.rows.value().data());
        CUDA_CHECK(cudaMemcpyAsync(x.data, saved, x.bytes(), cudaMemcpyHostToDevice, stream));
        CUDA_CHECK(cudaMemcpyAsync(embed.position_ids.data, saved + x.bytes(), embed.position_ids.bytes(), cudaMemcpyHostToDevice, stream));
    }
    const VisionLayerBuffers buffers{.qkv                = layout.qkv.bind(backing),
                                     .attention_norm     = layout.attention_norm.bind(backing),
                                     .mlp_up             = layout.mlp_up.bind(backing),
                                     .mlp_norm           = layout.mlp_norm.bind(backing),
                                     .qkv_scratch        = layout.qkv_scratch.bind(backing),
                                     .projection_scratch = layout.projection_scratch.bind(backing),
                                     .up_scratch         = layout.up_scratch.bind(backing),
                                     .down_scratch       = layout.down_scratch.bind(backing)};
    for (std::size_t layer = begin; layer < end; ++layer) {
        nvtx::ScopedRange layer_range(nvtx::Name::VisionLayer, nvtx::Category::Vision,
                                      static_cast<std::uint64_t>(layer));
        if (weight_stream != nullptr) {
            weight_stream->arrive(static_cast<std::uint32_t>(layer), stream);
        }
        vision_layer(ctx_.execution_view().on_stream(stream), config_, parameters_.layers[layer], embed.position_ids,
                     control.segment_length, buffers, x);
    }
    progress.layers = end;
    if (end < parameters_.layers.size()) {
        const std::size_t bytes = x.bytes() + embed.position_ids.bytes();
        if (!progress.rows || progress.rows->size() < bytes) { progress.rows.emplace(bytes); }
        auto* saved = static_cast<std::byte*>(progress.rows->data());
        CUDA_CHECK(cudaMemcpyAsync(saved, x.data, x.bytes(), cudaMemcpyDeviceToHost, stream));
        CUDA_CHECK(cudaMemcpyAsync(saved + x.bytes(), embed.position_ids.data, embed.position_ids.bytes(), cudaMemcpyDeviceToHost, stream));
        return false;
    }
    if (weight_stream != nullptr) { weight_stream->merger_ready(stream); }
    const VisionMergerBuffers merger{.normalized     = layout.normalized.bind(backing),
                                     .hidden         = layout.merger_hidden.bind(backing),
                                     .first_scratch  = layout.merger_first_scratch.bind(backing),
                                     .second_scratch = layout.merger_second_scratch.bind(backing)};
    Tensor rows(output.data, output.dtype, {output.ne[0], encoded.tokens});
    vision_merge(stream, config_, parameters_, x, merger, rows);
    expand_segments(stream, encoded, output);
    return true;
}

VisionPrefillSession::VisionPrefillSession(
    DeviceContext& device, const execution::Parameters& parameters, DeviceSpan workspace,
    const VisionWorkspacePlan& workspace_plan, const qwen3_5::PreparedPromptData& prompt,
    const VisionPrefillPlan& plan, VisionHandoffState& handoff, std::size_t& handoff_peak_bytes)
    : device_(device), workspace_(workspace), workspace_plan_(workspace_plan), prompt_(prompt),
      plan_(plan), handoff_(handoff), handoff_peak_bytes_(handoff_peak_bytes),
      context_(device, parameters) {
    if (plan_.control == nullptr || plan_.control->items.empty() || plan_.uses.empty()) {
        throw std::invalid_argument("Vision prefill plan has no suffix item spans");
    }
    if (workspace_.data == nullptr || workspace_.bytes < workspace_plan_.capacity_bytes ||
        plan_.max_merged_count == 0 || plan_.max_merged_count > workspace_plan_.max_merged_tokens) {
        throw std::invalid_argument("Vision prefill workspace plan is invalid");
    }
    std::uint32_t previous_end = 0;
    std::optional<std::uint32_t> previous_item;
    for (const VisionUseSpan& use : plan_.uses) {
        if (use.begin >= use.end || use.begin < previous_end ||
            use.end > prompt_.token_ids.size()) {
            throw std::invalid_argument("Vision suffix item spans are invalid or unordered");
        }
        if (use.control_index >= plan_.control->items.size() ||
            use.prepared_item_index >= prompt_.vision_items.size() ||
            use.prepared_item_index >= prompt_.media_payloads.size() ||
            plan_.control->prepared_item_begin + use.control_index != use.prepared_item_index ||
            (previous_item && use.prepared_item_index <= *previous_item)) {
            throw std::invalid_argument("Vision suffix item indices are invalid or unordered");
        }
        const qwen3_5::VisionItemControl& control = plan_.control->items[use.control_index];
        const qwen3_5::VisionItem& source         = prompt_.vision_items[use.prepared_item_index];
        if (control.scatter_indices.empty() ||
            use.end != static_cast<std::uint32_t>(control.scatter_indices.back()) + 1U ||
            (use.begin != static_cast<std::uint32_t>(control.scatter_indices.front()) &&
             use.begin + 1U != static_cast<std::uint32_t>(control.scatter_indices.front())) ||
            source.modality != control.modality || source.grid.temporal != control.grid.temporal ||
            source.grid.height != control.grid.height || source.grid.width != control.grid.width ||
            source.patch_begin != control.patch_begin ||
            source.patch_count != control.patch_count) {
            throw std::invalid_argument("Vision suffix plan does not describe the prepared item");
        }
        if (control.merged_count > plan_.max_merged_count) {
            throw std::invalid_argument("Vision suffix item exceeds its request workspace extent");
        }
        const Tensor output =
            VisionContext::bind_output(workspace_, workspace_plan_, control.merged_count);
        const auto& payload = prompt_.media_payloads[use.prepared_item_index];
        if (output.bytes() > workspace_plan_.handoff_capacity_bytes || !payload ||
            payload->patch_count() != control.patch_count) {
            throw std::invalid_argument("Vision suffix item storage has an invalid shape");
        }
        previous_end  = use.end;
        previous_item = use.prepared_item_index;
    }
    if (plan_.max_merged_count != 0 &&
        std::none_of(plan_.control->items.begin(), plan_.control->items.end(),
                     [&](const qwen3_5::VisionItemControl& item) {
                         return item.merged_count == plan_.max_merged_count;
                     })) {
        throw std::invalid_argument("Vision request workspace extent has no matching suffix item");
    }
    timers_.reserve(plan_.uses.size());
}

VisionPrefillSession::~VisionPrefillSession() {
    if (progress_.rows || parked_) { (void)cudaStreamSynchronize(device_.stream); } // copies into and out of host memory
    retire_handoff();
}

std::span<const VisionUseSpan>::iterator VisionPrefillSession::use_behind(std::uint32_t position) const noexcept {
    const std::span<const VisionUseSpan> uses(plan_.uses);
    return std::lower_bound(uses.begin(), uses.end(), position,
                            [](const VisionUseSpan& use, std::uint32_t at) { return use.end <= at; });
}

bool VisionPrefillSession::encode(const VisionUseSpan& use, std::size_t layers) {
    if (handoff_.generation_ == std::numeric_limits<std::uint64_t>::max()) {
        throw std::overflow_error("Vision handoff generation exhausted");
    }
    const qwen3_5::VisionItemControl& control = plan_.control->items[use.control_index];
    const auto& payload                       = prompt_.media_payloads[use.prepared_item_index];
    if (!payload) { throw std::logic_error("Vision replay lost its prepared media payload"); }
    Tensor output = VisionContext::bind_output(workspace_, workspace_plan_, control.merged_count);
    if (std::exchange(encoding_, std::nullopt) != use.prepared_item_index) { progress_.layers = 0; } // a failed step begins again
    timers_.emplace_back(device_);
    timers_.back().start();
    // Encoding scratch can overwrite the prior handoff before the final projection.
    // Revoke that binding before enqueueing any work, including a failed encode.
    displace();
    const bool whole = context_.step(VisionItemView{payload->data(), &control}, output, workspace_, workspace_plan_, progress_, layers);
    timers_.back().record_stop();
    if (whole) {
        progress_.layers = 0;
        take_handoff(use, 1, output.bytes());
    } else {
        encoding_ = use.prepared_item_index;
    }
    return whole;
}

void VisionPrefillSession::displace() {
    if (handoff_.owner_ != nullptr && handoff_.owner_ != this) { handoff_.owner_->park(); }
    handoff_.owner_ = nullptr;
    ++handoff_.generation_;
}

void VisionPrefillSession::park() {
    if (!owns_handoff() || !preencoded_.empty() || !active_item_ || parked_item_ == active_item_) { return; }
    if (parked_ && parked_->size() < active_handoff_bytes_) {
        CUDA_CHECK(cudaStreamSynchronize(device_.stream)); // its last copies
        parked_.reset();
    }
    parked_item_.reset();
    if (!parked_) { parked_.emplace(active_handoff_bytes_); }
    const Tensor rows = VisionContext::bind_output(workspace_, workspace_plan_, plan_.control->items[*active_item_ - plan_.control->prepared_item_begin].merged_count);
    CUDA_CHECK(cudaMemcpyAsync(parked_->data(), rows.data, active_handoff_bytes_, cudaMemcpyDeviceToHost, device_.stream));
    parked_item_ = active_item_;
}

// Pinned and read by the SMs, so another request's image never waits on the copy engine behind expert transfers (W7).
void VisionPrefillSession::upload(const HostRows& rows, void* to) {
    if (rows.page_locked()) {
        upload_pinned(to, rows.data(), rows.size(), device_.stream);
    } else {
        CUDA_CHECK(cudaMemcpyAsync(to, rows.data(), rows.size(), cudaMemcpyHostToDevice, device_.stream));
    }
}

void VisionPrefillSession::take_handoff(const VisionUseSpan& first, std::size_t count, std::size_t bytes) noexcept {
    handoff_.owner_       = this;
    active_generation_    = handoff_.generation_;
    active_item_          = first.prepared_item_index;
    active_items_         = count;
    active_end_           = (&first)[count - 1].end;
    active_handoff_bytes_ = bytes;
    handoff_peak_bytes_   = std::max(handoff_peak_bytes_, active_handoff_bytes_);
}

bool VisionPrefillSession::encode_ahead(std::uint32_t begin, std::uint32_t nominal_length) {
    const auto use = use_behind(begin);
    if (use == std::span<const VisionUseSpan>(plan_.uses).end() || use->begin >= std::uint64_t{begin} + nominal_length || holds(*use) ||
        parked_item_ == use->prepared_item_index || !preencoded_.empty() || (handoff_.owner_ != nullptr && handoff_.owner_ != this)) {
        return false;
    }
    (void)encode(*use, context_.step_layers(plan_.control->items[use->control_index]));
    return true;
}

VisionChunk VisionPrefillSession::prepare_chunk(std::uint32_t begin, std::uint32_t nominal_length) {
    if (nominal_length == 0 || begin >= prompt_.token_ids.size()) {
        throw std::invalid_argument("Vision chunk range is empty or outside the prompt");
    }
    const std::uint64_t nominal_end64 =
        static_cast<std::uint64_t>(begin) + static_cast<std::uint64_t>(nominal_length);
    std::uint32_t end = static_cast<std::uint32_t>(
        std::min<std::uint64_t>(nominal_end64, prompt_.token_ids.size()));

    // Replay can revisit an earlier item, including after the last item was consumed.
    const auto next_use         = use_behind(begin);
    const auto last_use         = std::span<const VisionUseSpan>(plan_.uses).end();
    const VisionUseSpan* active = nullptr;
    std::size_t items = 0, merged = 0; // the pass's, and their rows
    if (next_use != last_use && next_use->begin < end) {
        active = &*next_use;
        auto use = next_use;
        for (; use != last_use && use->begin < end && (items == 0 || !preencoded_.empty()); ++use, ++items) {
            const std::size_t rows = plan_.control->items[use->control_index].merged_count;
            if (items != 0 && merged + rows > workspace_plan_.max_merged_tokens) { break; }
            merged += rows;
        }
        if (use != last_use) { end = std::min(end, use->begin); }
    }
    if (end <= begin) { throw std::logic_error("Vision chunk cap made no forward progress"); }
    if (active == nullptr) {
        return VisionChunk{static_cast<std::int32_t>(end - begin), nullptr, {}};
    }
    const qwen3_5::VisionItemControl* control = &plan_.control->items[active->control_index];
    Tensor output = VisionContext::bind_output(workspace_, workspace_plan_, merged);
    if (items > 1) {
        joined_.scatter_indices.clear();
        joined_.merged_count = merged;
        for (std::size_t i = 0; i < items; ++i) {
            const auto& scatter = plan_.control->items[active[i].control_index].scatter_indices;
            joined_.scatter_indices.insert(joined_.scatter_indices.end(), scatter.begin(), scatter.end());
        }
        control = &joined_;
    }

    if (!holds(*active, items)) {
        if (handoff_.generation_ == std::numeric_limits<std::uint64_t>::max()) {
            throw std::overflow_error("Vision handoff generation exhausted");
        }
        if (!preencoded_.empty()) {
            for (std::size_t i = 0; i < items; ++i) {
                if (active[i].prepared_item_index >= preencoded_.size()) {
                    throw std::logic_error("Vision item has no preencoded overlay embeddings");
                }
                const std::optional<HostRows>& ready = preencoded_[active[i].prepared_item_index];
                if (!ready || ready->size() != plan_.control->items[active[i].control_index].merged_count * static_cast<std::size_t>(output.nb[1])) {
                    throw std::logic_error("preencoded vision embeddings do not match the item");
                }
            }
            displace();
            std::size_t at = 0;
            for (std::size_t i = 0; i < items; ++i) {
                const HostRows& ready = *preencoded_[active[i].prepared_item_index];
                upload(ready, static_cast<std::byte*>(output.data) + at);
                at += ready.size();
            }
            take_handoff(*active, items, output.bytes());
        } else if (parked_item_ == active->prepared_item_index) {
            displace();
            if (parked_->page_locked()) {
                upload_pinned(output.data, parked_->data(), output.bytes(), device_.stream);
            } else {
                CUDA_CHECK(cudaMemcpyAsync(output.data, parked_->data(), output.bytes(), cudaMemcpyHostToDevice, device_.stream));
            }
            take_handoff(*active, 1, output.bytes());
        } else {
            (void)encode(*active, context_.layers());
        }
    }
    return VisionChunk{static_cast<std::int32_t>(end - begin), control, output};
}

void VisionPrefillSession::retire_handoff() noexcept {
    if (owns_handoff()) { handoff_.owner_ = nullptr; }
    active_item_.reset();
    active_items_         = 0;
    active_generation_    = 0;
    active_handoff_bytes_ = 0;
}

void VisionPrefillSession::set_preencoded(std::vector<std::optional<HostRows>> results,
                                          const VisionOverlayWindowStats& stats) {
    const std::size_t expected = plan_.control->prepared_item_begin + plan_.control->items.size();
    if (results.size() != expected) {
        throw std::invalid_argument("preencoded results must cover every prepared vision item");
    }
    preencoded_    = std::move(results);
    overlay_stats_ = stats;
}

double VisionPrefillSession::elapsed_seconds() const {
    double milliseconds = 0.0;
    for (const CudaEventTimer& timer : timers_) { milliseconds += timer.elapsed_ms(); }
    return milliseconds / 1000.0 + (overlay_stats_ ? overlay_stats_->window_seconds : 0.0);
}

} // namespace infernix::models::qwen3_5::execution
