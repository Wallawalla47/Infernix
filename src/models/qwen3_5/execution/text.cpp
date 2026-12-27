#include "models/qwen3_5/execution/lora_parameters.h"
#include "models/qwen3_5/program/internal.h"
#include "core/pinned_upload.h"
#include "models/qwen3_5/execution/text.h"
#include "models/qwen3_5/execution/attention.h"
#include "models/qwen3_5/execution/gdn.h"
#include "models/qwen3_5/execution/lossless.h"
#include "models/qwen3_5/execution/ffn.h"
#include "models/qwen3_5/execution/mtp.h"
#include "models/qwen3_5/execution/workspace.h"

#include "core/nvtx.h"
#include "core/plan_exceeded.h"
#include "runtime/contract/execution.h"
#include "models/qwen3_5/execution/visual_scatter.h"
#include "models/qwen3_5/execution/vision.h"
#include "models/qwen3_5/program/vision_control.h"
#include "infernix/ops/loop.h"
#include "infernix/ops/argmax.h"
#include "infernix/ops/target_logprobs.h"
#include "infernix/ops/top_logprobs.h"
#include "infernix/ops/attn_input_proj.h"
#include "infernix/ops/causal_conv1d_silu.h"
#include "infernix/ops/direction_cut.h"
#include "infernix/ops/embedding.h"
#include "infernix/ops/gated_delta_net.h"
#include "infernix/ops/gated_rmsnorm.h"
#include "infernix/ops/gdn_gating.h"
#include "infernix/ops/gdn_gating_proj.h"
#include "infernix/ops/gdn_input_proj.h"
#include "infernix/ops/linear.h"
#include "infernix/ops/kv_cache_append.h"
#include "infernix/ops/speculative_round.h"
#include "infernix/ops/linear_add.h"
#include "infernix/ops/linear_pair.h"
#include "infernix/ops/linear_swiglu.h"
#include "infernix/ops/mtp_pack.h"
#include "infernix/ops/position.h"
#include "infernix/ops/q8_encode.h"
#include "infernix/ops/residual_add.h"
#include "infernix/ops/rmsnorm.h"
#include "infernix/ops/rope.h"
#include "infernix/ops/sparse_moe.h"
#include "infernix/ops/scatter.h"
#include "infernix/ops/scalar.h"
#include "infernix/ops/sigmoid_mul.h"
#include "infernix/ops/silu_mul.h"
#include "infernix/ops/softmax_attention.h"

#include <array>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <initializer_list>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace infernix::models::qwen3_5::execution {
namespace {

void project(const Tensor& x, const LinearParameters& parameters, Tensor& out,
             WorkspaceArena& workspace, cudaStream_t stream) {
    ops::linear(x, parameters.weight, out, parameters.policy, workspace, stream);
}

void copy_i32(const std::int32_t* source, Tensor& destination, cudaStream_t stream) {
    if (source == nullptr || destination.dtype != DType::I32 || !destination.is_contiguous() ||
        destination.data == nullptr) {
        throw std::invalid_argument("copy_i32: invalid host source or I32 destination");
    }
    // A prompt call's ids and positions: not behind the blocks the call before it writes to the Host (IC-48).
    upload_pinned(destination.data, source, destination.bytes(), stream);
}

void require_tensor_shape(const Tensor& t, DType dtype, std::initializer_list<std::int32_t> shape,
                          const char* label) {
    if (t.dtype != dtype) { throw std::invalid_argument(std::string(label) + " dtype mismatch"); }
    int i = 0;
    for (const std::int32_t dim : shape) {
        if (t.ne[i] != dim) { throw std::invalid_argument(std::string(label) + " shape mismatch"); }
        ++i;
    }
    for (; i < 4; ++i) {
        if (t.ne[i] != 1) { throw std::invalid_argument(std::string(label) + " shape mismatch"); }
    }
    if (!t.is_contiguous()) {
        throw std::invalid_argument(std::string(label) + " must be contiguous");
    }
    if (t.data == nullptr) { throw std::invalid_argument(std::string(label) + " data is null"); }
}

void require_tensor_window(const Tensor& t, DType dtype, std::int32_t rows, std::int32_t cols,
                           const char* label) {
    if (cols <= 0) { throw std::invalid_argument(std::string(label) + " cols must be positive"); }
    if (t.dtype != dtype) { throw std::invalid_argument(std::string(label) + " dtype mismatch"); }
    if (t.ne[0] != rows || t.ne[1] < cols || t.ne[2] != 1 || t.ne[3] != 1) {
        throw std::invalid_argument(std::string(label) + " shape mismatch");
    }
    if (!t.is_contiguous()) {
        throw std::invalid_argument(std::string(label) + " must be contiguous");
    }
    if (t.data == nullptr) { throw std::invalid_argument(std::string(label) + " data is null"); }
}

Tensor matrix_window(Tensor& t, std::int32_t cols) {
    if (cols <= 0) { throw std::invalid_argument("matrix_window cols must be positive"); }
    if (t.ne[1] < cols || t.ne[2] != 1 || t.ne[3] != 1) {
        throw std::invalid_argument("matrix_window shape mismatch");
    }
    return t.slice(1, 0, cols);
}

class ScopedPositions {
public:
    ScopedPositions(const Tensor*& slot, const Tensor& positions) : slot_(slot) {
        slot_ = &positions;
    }

    ScopedPositions(const ScopedPositions&)            = delete;
    ScopedPositions& operator=(const ScopedPositions&) = delete;

    ~ScopedPositions() { slot_ = nullptr; }

private:
    const Tensor*& slot_;
};

class ScopedEnvelope {
public:
    ScopedEnvelope(const ops::CausalAttentionExecutionEnvelope*& slot,
                   const ops::CausalAttentionExecutionEnvelope& envelope)
        : slot_(slot) {
        slot_ = &envelope;
    }

    ScopedEnvelope(const ScopedEnvelope&)            = delete;
    ScopedEnvelope& operator=(const ScopedEnvelope&) = delete;

    ~ScopedEnvelope() { slot_ = nullptr; }

private:
    const ops::CausalAttentionExecutionEnvelope*& slot_;
};

template <class T>
class ScopedValue {
public:
    ScopedValue(T& slot, T value) : slot_(slot), previous_(slot) { slot_ = value; }

    ScopedValue(const ScopedValue&)            = delete;
    ScopedValue& operator=(const ScopedValue&) = delete;

    ~ScopedValue() { slot_ = previous_; }

private:
    T& slot_;
    T previous_;
};

} // namespace

void DFlashFeatureSink::begin(const Tensor& value) {
    const bool prefill = features != nullptr && positions != nullptr && batch_features == nullptr;
    const bool batch   = batch_features != nullptr && batch_lanes != nullptr &&
                       batch_valid_columns != nullptr && batch_width > 0 && batch_size > 0;
    if ((!prefill && !batch) || layers.empty()) {
        throw std::logic_error("DFlash feature sink is incomplete");
    }
    captured_mask = 0;
    active_tokens = batch ? batch_width * batch_size : value.ne[1];
    if (value.ne[1] != active_tokens) {
        throw std::logic_error("DFlash batch feature source has an invalid width");
    }
}

void HiddenStateSink::capture_layer(int visit, const Tensor& value, cudaStream_t stream) {
    if (position < window_first || position >= window_first + window_columns) { return; }
    if (!row_of.empty() && (visit < 0 || static_cast<std::size_t>(visit) >= row_of.size())) {
        throw std::logic_error("the hidden-state capture got a visit past the model's");
    }
    const int layer = row_of.empty() ? visit : row_of[static_cast<std::size_t>(visit)];
    if (layer < 0) { return; }
    const std::int64_t column = position - window_first;
    if (rows == nullptr || out.dtype != DType::BF16 || value.dtype != DType::BF16 || value.ne[0] != out.ne[0] ||
        layer < 0 || layer >= out.ne[1] || rows->size() != static_cast<std::size_t>(out.ne[1]) ||
        column >= value.ne[1]) {
        throw std::logic_error("the hidden-state capture does not match the prefill window");
    }
    const std::size_t column_bytes = 2ULL * static_cast<std::size_t>(out.ne[0]);
    CUDA_CHECK(cudaMemcpyAsync(static_cast<std::byte*>(out.data) + static_cast<std::size_t>(layer) * column_bytes,
                               static_cast<const std::byte*>(value.data) + static_cast<std::size_t>(column) * column_bytes,
                               column_bytes, cudaMemcpyDeviceToDevice, stream));
    ++(*rows)[static_cast<std::size_t>(layer)];
}

void GateProbeTap::capture_layer(int layer, const Tensor& value, cudaStream_t stream) {
    if (dflash != nullptr) { dflash->capture_layer(layer, value, stream); }
    const auto it = std::find(layers.begin(), layers.end(), static_cast<std::uint32_t>(layer));
    if (it == layers.end()) { return; }
    const auto index = static_cast<std::size_t>(it - layers.begin());
    const auto G     = static_cast<std::int64_t>(layers.size());
    const auto n     = static_cast<std::int64_t>(columns.size());
    if (rows == nullptr || rows->size() != layers.size() || out.dtype != DType::BF16 || value.dtype != DType::BF16 ||
        value.ne[0] != out.ne[0] || out.ne[1] < G * n) {
        throw std::logic_error("the gate probe does not match the prefill window");
    }
    const std::size_t column_bytes = 2ULL * static_cast<std::size_t>(out.ne[0]);
    for (std::int64_t c = 0; c < n; ++c) {
        const std::int32_t column = columns[static_cast<std::size_t>(c)];
        if (column >= window_columns) { break; } // ascending: the rest are a later pass's
        if (column < 0 || column >= value.ne[1] || (layer == trimmed_layer && column < trimmed_first)) {
            throw std::logic_error("a gate probe column lies outside the prefill window");
        }
        CUDA_CHECK(cudaMemcpyAsync(static_cast<std::byte*>(out.data) +
                                       static_cast<std::size_t>(c * G + static_cast<std::int64_t>(index)) * column_bytes,
                                   static_cast<const std::byte*>(value.data) + static_cast<std::size_t>(column) * column_bytes,
                                   column_bytes, cudaMemcpyDeviceToDevice, stream));
    }
    ++(*rows)[index];
}

void DFlashFeatureSink::capture_layer(int layer, const Tensor& value, cudaStream_t stream) {
    const auto it = std::find(layers.begin(), layers.end(), layer);
    if (it == layers.end()) { return; }
    const std::size_t index = static_cast<std::size_t>(it - layers.begin());
    Tensor* destination     = batch_features != nullptr ? batch_features : features;
    if (layers.size() > 32 || active_tokens <= 0 || value.dtype != DType::BF16 ||
        destination == nullptr ||
        value.ne[0] * static_cast<std::int32_t>(layers.size()) != destination->ne[0] ||
        value.ne[1] != active_tokens) {
        throw std::logic_error("DFlash feature capture shape is invalid");
    }
    if (batch_features != nullptr) {
        Tensor source = value.view({value.ne[0], batch_width, batch_size});
        Tensor target =
            batch_features->slice(0, static_cast<std::int32_t>(index) * value.ne[0], value.ne[0]);
        // pending_features is lane-owned at the frame's native width; a narrower round fills
        // the leading columns of each lane through the parent strides.
        if (target.ne[1] != batch_width) { target = target.slice(1, 0, batch_width); }
        ops::scatter_bf16_batch(source, *batch_lanes, *batch_valid_columns, target, stream);
        captured_mask |= 1U << index;
        return;
    }
    if (!within_plan(active_tokens <= features->ne[1])) {
        throw PlanExceeded("DFlash prefill feature capture exceeds its buffer");
    }
    const std::size_t element_bytes = dtype_size(DType::BF16);
    const std::size_t width_bytes   = static_cast<std::size_t>(value.ne[0]) * element_bytes;
    const std::size_t source_pitch  = static_cast<std::size_t>(value.nb[1]);
    const std::size_t target_pitch  = static_cast<std::size_t>(features->nb[1]);
    auto* target                    = static_cast<std::byte*>(features->data) + index * width_bytes;
    CUDA_CHECK(cudaMemcpy2DAsync(target, target_pitch, value.data, source_pitch, width_bytes,
                                 static_cast<std::size_t>(active_tokens), cudaMemcpyDeviceToDevice,
                                 stream));
    captured_mask |= 1U << index;
}

void DFlashFeatureSink::capture_positions(const Tensor& source, cudaStream_t stream) {
    const std::uint32_t complete_mask = layers.size() == 32 ? ~0U : ((1U << layers.size()) - 1U);
    if (captured_mask != complete_mask) {
        throw std::logic_error("DFlash target call did not publish every feature layer");
    }
    if (batch_features != nullptr) {
        if (source.dtype != DType::I32 || source.ne[0] != batch_width ||
            source.ne[1] != batch_size) {
            throw std::logic_error("DFlash batch feature positions are invalid");
        }
        return;
    }
    if (active_tokens <= 0 || source.dtype != DType::I32 || source.ne[0] != active_tokens ||
        positions == nullptr || active_tokens > positions->ne[0]) {
        throw std::logic_error("DFlash feature positions are invalid");
    }
    CUDA_CHECK(cudaMemcpyAsync(positions->data, source.data,
                               static_cast<std::size_t>(active_tokens) * sizeof(std::int32_t),
                               cudaMemcpyDeviceToDevice, stream));
}

void DFlashFeatureSink::consume_prefill_columns(std::int32_t first, std::int32_t count) {
    if (!consume_prefill || first < 0 || count <= 0 || first + count > active_tokens) {
        throw std::logic_error("DFlash prefill feature consumer is unavailable");
    }
    Tensor feature_window  = features->slice(1, first, count);
    Tensor position_window = positions->slice(0, first, count);
    consume_prefill(feature_window, position_window, first);
}

TextContext::TextContext(DeviceContext& ctx, const execution::Parameters& weights,
                         WorkspaceArena& work, qwen3_5::PagedKVCacheView kv,
                         qwen3_5::StateImageDevicePool& state, qwen3_5::RoundState& io,
                         Tensor& prefill_hidden, std::uint32_t prefill_chunk,
                         std::uint32_t text_kv_base, qwen3_5::PagedKVCacheView mtp_kv,
                         const qwen3_5::PagedKVCache* batch_text_kv,
                         const qwen3_5::PagedKVCache* batch_mtp_kv)
    : ctx_(ctx), parameters_(weights), config_(weights.model.config().text), work_(work), kv_(kv),
      mtp_kv_(mtp_kv), state_images_(state), state_(state.linear()), io_(io),
      prefill_hidden_(prefill_hidden),
      prefill_chunk_(prefill_chunk), text_kv_base_(text_kv_base), batch_text_kv_(batch_text_kv),
      batch_mtp_kv_(batch_mtp_kv) {
    if (prefill_chunk_ == 0 ||
        prefill_chunk_ > static_cast<std::uint32_t>(std::numeric_limits<std::int32_t>::max())) {
        throw std::invalid_argument("TextContext effective prefill chunk must fit positive int32");
    }
    if (mtp_enabled() && !io_.mtp_decode && !io_.mtp) {
        throw std::invalid_argument("MTP TextContext requires MTP round state");
    }
    set_linear_state_slots(0, 0);
    // Offloaded experts: decode and verification rounds take their graphed route; a prefill pass sets
    // its own (set_offloaded_experts).
    offloaded_experts_ = io_.offloaded_experts;
    ahead_ = io_.weights_ahead;
    embed_      = &parameters_.text.token_embedding;
    final_norm_ = &parameters_.text.final_norm;
    lm_head_    = &parameters_.text.output_head;
    mtp_        = parameters_.mtp ? &*parameters_.mtp : nullptr;
    if (mtp_enabled() && mtp_ == nullptr) {
        throw std::invalid_argument("MTP state requires selected MTP parameters");
    }
    if (parameters_.proposal) {
        const auto& p = *parameters_.proposal;
        set_proposal_head(
            &p.head, p.token_ids ? static_cast<const std::int32_t*>(p.token_ids->data) : nullptr,
            dimension(p.rows));
    }
}

TextContext::~TextContext() = default;

void TextContext::set_linear_state_slots(std::int32_t source_slot, std::int32_t destination_slot) {
    if (source_slot < 0 || source_slot >= state_.slot_count() || destination_slot < 0 ||
        destination_slot >= state_.slot_count()) {
        throw std::invalid_argument("TextContext Linear Attention slots are invalid");
    }
    linear_state_source_slot_      = source_slot;
    linear_state_destination_slot_ = destination_slot;
}

void TextContext::set_verification_tree(const Tensor* tree_rows, const Tensor* ancestor_masks) {
    if ((tree_rows == nullptr) != (ancestor_masks == nullptr)) {
        throw std::logic_error("verification tree rows and masks go together");
    }
    verification_tree_   = tree_rows;
    tree_ancestor_masks_ = ancestor_masks;
}

PagedKVWindowView TextContext::kv_window(std::uint32_t window_layer) const {
    if (!state_images_.has_kv_window()) { return {}; }
    if (active_sequence_batch_ == 0) {
        return state_images_.kv_window_slot_view(window_layer, linear_state_destination_slot_);
    }
    if (active_linear_state_destination_slots_ == nullptr) {
        throw std::logic_error("batched KV window access has no destination state slots");
    }
    PagedKVWindowView window = state_images_.kv_window_view(window_layer);
    window.slots             = *active_linear_state_destination_slots_;
    return window;
}

PagedKVBatchLayerView TextContext::text_kv_layer(std::uint32_t layer) const {
    PagedKVBatchLayerView view = batch_text_kv_->batch_layer_view(layer);
    view.window                = kv_window(layer);
    return view;
}

PagedKVBatchLayerView TextContext::mtp_kv_batch_layer() const {
    PagedKVBatchLayerView view = batch_mtp_kv_->batch_layer_view(0);
    view.window                = kv_window(config_.full_attention_layers);
    return view;
}

PagedKVLayerView TextContext::mtp_kv_layer() const {
    PagedKVLayerView view = mtp_kv_.layer_view(0);
    view.window           = kv_window(config_.full_attention_layers);
    return view;
}

void TextContext::compact_tree_kv(const Tensor& verify_positions, const Tensor& kv_table_rows,
                                  const Tensor& state_destination_slots,
                                  const Tensor& accepted_path, const Tensor& accepted_drafts) {
    if (batch_text_kv_ == nullptr) {
        throw std::logic_error("tree KV compaction requires the batched Text KV cache");
    }
    ScopedValue<const Tensor*> destination_binding(active_linear_state_destination_slots_,
                                                   &state_destination_slots);
    ScopedValue<std::int32_t> batch_binding(active_sequence_batch_, kv_table_rows.ne[0]);
    std::vector<PagedKVBatchLayerView> layers;
    layers.reserve(batch_text_kv_->layers());
    for (std::uint32_t layer = 0; layer < batch_text_kv_->layers(); ++layer) {
        layers.push_back(text_kv_layer(layer));
    }
    ops::speculative_tree_compact_kv(layers.data(), static_cast<std::int32_t>(layers.size()),
                                     verify_positions, kv_table_rows, accepted_path,
                                     accepted_drafts, ctx_.stream);
}

void TextContext::set_gdn_state_action(GdnStateAction action,
                                       const GdnReplayRecords* replay_records) {
    if ((action == GdnStateAction::RecordForReplay) != (replay_records != nullptr)) {
        throw std::invalid_argument("TextContext GDN state action has inconsistent records");
    }
    gdn_state_action_ = action;
    replay_records_   = replay_records;
}

void TextContext::mtp_forward_stem(const Tensor& ids, const Tensor& hidden,
                                   const Tensor* input_embeddings, Tensor& x, Tensor& ah) {
    cudaStream_t s     = ctx_.stream;
    const int T        = ids.ne[0] * ids.ne[1];
    Tensor flat_ids    = ids.view({T});
    Tensor flat_hidden = hidden.view({dimension(config_.hidden_size), T});

    auto roots = workspace::mtp_stem(work_, config_, T, input_embeddings == nullptr);
    Tensor emb;
    if (input_embeddings != nullptr) {
        if (input_embeddings->dtype != DType::BF16 ||
            input_embeddings->ne[0] != dimension(config_.hidden_size) ||
            input_embeddings->numel() !=
                static_cast<std::int64_t>(dimension(config_.hidden_size)) * T ||
            !input_embeddings->is_contiguous() || input_embeddings->data == nullptr) {
            throw std::invalid_argument("MTP input embeddings shape mismatch");
        }
        emb = input_embeddings->view({dimension(config_.hidden_size), T});
    } else {
        emb = roots.embedding;
        ops::embedding(flat_ids, *embed_, emb, s);
    }

    Tensor e = roots.normalized_embedding;
    Tensor h = roots.normalized_hidden;
    ops::rmsnorm(emb, mtp_->embedding_norm, config_.rms_norm_eps, true, e, s);
    ops::rmsnorm(flat_hidden, mtp_->hidden_norm, config_.rms_norm_eps, true, h, s);

    Tensor fc_in = roots.packed_input;
    ops::mtp_pack_fc_input(e, h, fc_in, s);

    x = roots.residual;
    project(fc_in, mtp_->input_projection, x, work_, s);

    ah = roots.attention_hidden;
    ops::rmsnorm(x, mtp_->input_norm, config_.rms_norm_eps, true, ah, s);
}

const OffloadedMoeContext* TextContext::drafter_pool(OffloadedMoeContext& storage) const {
    if (parameters_.model.config().mtp_expert_slots == 0) { return nullptr; }
    // The pooled drafter's bank is pinned in RAM: a call without the Program's pool would read host memory.
    if (io_.offloaded_experts == nullptr || io_.offloaded_experts->drafter_slots == 0) {
        throw std::logic_error("Qwen3.5: the MTP drafter's experts are pooled, but the Program's pool is not set");
    }
    storage.experts = io_.offloaded_experts;
    return &storage;
}

void TextContext::mtp_forward_tail(Tensor& x, const Tensor& ah, const Tensor& positions,
                                   const Tensor& rope_positions,
                                   ops::CausalAttentionExecutionEnvelope envelope,
                                   Tensor& mtp_hidden) {
    cudaStream_t s = ctx_.stream;
    const int T    = x.ne[1];

    const auto projection = workspace::mtp_attention_projection(work_, config_, T);
    Tensor q              = projection.query.view({dimension(config_.attention->head_dim),
                                                   dimension(config_.attention->num_attention_heads), T});
    Tensor k              = projection.key.view({dimension(config_.attention->head_dim),
                                                 dimension(config_.attention->num_key_value_heads), T});
    Tensor gate           = projection.gate.view({dimension(config_.attention->head_dim),
                                                  dimension(config_.attention->num_attention_heads), T});
    Tensor v              = projection.value.view({dimension(config_.attention->head_dim),
                                                   dimension(config_.attention->num_key_value_heads), T});
    Tensor q_flat         = q.view({dimension(config_.attention->query_width()), T});
    Tensor gate_flat      = gate.view({dimension(config_.attention->query_width()), T});
    Tensor k_flat         = k.view({dimension(config_.attention->key_width()), T});
    Tensor v_flat         = v.view({dimension(config_.attention->key_width()), T});
    mtp_projection(ah, mtp_->projection, *config_.attention, q_flat, gate_flat, k_flat, v_flat,
                   work_, s);

    const auto results = workspace::mtp_attention_results(work_, config_, T);
    Tensor qn =
        results.normalized_query.view({dimension(config_.attention->head_dim),
                                       dimension(config_.attention->num_attention_heads), T});
    Tensor kn = results.normalized_key.view({dimension(config_.attention->head_dim),
                                             dimension(config_.attention->num_key_value_heads), T});

    Tensor rope_for_op = active_sequence_batch_ != 0 ? rope_positions.view({T}) : rope_positions;
    text_qk_norm_rope(rope_for_op, *config_.rope_parameters, *config_.attention,
                      config_.rms_norm_eps, mtp_->query_norm, mtp_->key_norm,
                      *parameters_.text.rope, q, k, qn, kn, ctx_.execution_view());

    Tensor a = results.attention.view({dimension(config_.attention->head_dim),
                                       dimension(config_.attention->num_attention_heads), T});
    if (active_sequence_batch_ != 0) {
        const std::int32_t width = active_sequence_width_;
        if (width <= 0 || width * active_sequence_batch_ != T ||
            active_backend_kv_table_rows_ == nullptr || active_valid_columns_ == nullptr) {
            throw std::logic_error("MTP sequence batch binding is incomplete");
        }
        Tensor q_batch        = qn.view({dimension(config_.attention->head_dim),
                                         dimension(config_.attention->num_attention_heads), width,
                                         active_sequence_batch_});
        Tensor k_batch        = kn.view({dimension(config_.attention->head_dim),
                                         dimension(config_.attention->num_key_value_heads), width,
                                         active_sequence_batch_});
        Tensor v_batch        = v.view({dimension(config_.attention->head_dim),
                                        dimension(config_.attention->num_key_value_heads), width,
                                        active_sequence_batch_});
        Tensor a_batch        = a.view({dimension(config_.attention->head_dim),
                                        dimension(config_.attention->num_attention_heads), width,
                                        active_sequence_batch_});
        Tensor position_batch = positions.view({width, active_sequence_batch_});
        ops::causal_softmax_attention(
            q_batch, k_batch, v_batch, position_batch, *active_valid_columns_,
            *active_backend_kv_table_rows_,
            {dimension(config_.attention->head_dim),
             dimension(config_.attention->num_attention_heads),
             dimension(config_.attention->num_key_value_heads)},
            static_cast<float>(1.0 / std::sqrt(static_cast<double>(config_.attention->head_dim))),
            mtp_kv_batch_layer(), execution_schedule_.apply(envelope), work_, a_batch,
            ctx_.execution_view());
    } else {
        ops::causal_softmax_attention(
            qn, kn, v, positions, Tensor{}, io_.backend_kv_table_row,
            {dimension(config_.attention->head_dim),
             dimension(config_.attention->num_attention_heads),
             dimension(config_.attention->num_key_value_heads)},
            static_cast<float>(1.0 / std::sqrt(static_cast<double>(config_.attention->head_dim))),
            mtp_kv_batch_layer(), execution_schedule_.apply(envelope), work_, a,
            ctx_.execution_view());
    }
    ops::sigmoid_mul(gate, a, s);

    const auto post = workspace::mtp_post_attention(work_, config_, T);
    Tensor o        = post.output;
    project(a.view({dimension(config_.attention->query_width()), T}), mtp_->output, o, work_, s);
    ops::residual_add(o, x, s);

    Tensor mh = post.post_mixer_hidden;
    ops::rmsnorm(x, mtp_->post_attention_norm, config_.rms_norm_eps, true, mh, s);

    {
        auto post_mixer_scope = work_.scope();
        OffloadedMoeContext drafter;
        ffn(mh, mtp_->ffn, x, {}, work_, ctx_.execution_view(), true, false, ops::LinearRoutes::Exact,
            ops::LinearRoutes::Exact, drafter_pool(drafter));
    }

    Tensor flat_mtp_hidden = mtp_hidden.view({dimension(config_.hidden_size), T});
    ops::rmsnorm(x, mtp_->final_norm, config_.rms_norm_eps, true, flat_mtp_hidden, s);
}

void TextContext::mtp_forward_core(const Tensor& ids, const Tensor& hidden, const Tensor& positions,
                                   const Tensor& rope_positions,
                                   ops::CausalAttentionExecutionEnvelope envelope,
                                   Tensor& mtp_hidden, const Tensor* input_embeddings) {
    if (batch_mtp_kv_ == nullptr) { throw std::runtime_error("MTP forward is not enabled"); }
    nvtx::ScopedRange forward_range(nvtx::Name::MtpForward, nvtx::Category::Mtp,
                                    static_cast<std::uint64_t>(ids.numel()));
    auto scratch_scope = work_.scope();
    Tensor x;
    Tensor ah;
    mtp_forward_stem(ids, hidden, input_embeddings, x, ah);
    mtp_forward_tail(x, ah, positions, rope_positions, envelope, mtp_hidden);
}

void TextContext::mtp_prefill_chunk(const Tensor& ids, const Tensor& hidden,
                                    const Tensor* input_embeddings, const Tensor& positions,
                                    const Tensor& rope_positions,
                                    ops::CausalAttentionExecutionEnvelope envelope,
                                    bool final_chunk, Tensor* final_hidden, Tensor* logits,
                                    Tensor* draft_token) {
    if (!mtp_kv_.valid()) { throw std::runtime_error("MTP prefill is not enabled"); }
    const int T = ids.ne[0];
    if (T <= 0 || static_cast<std::uint32_t>(T) > prefill_chunk_) {
        throw std::invalid_argument("MTP prefill chunk T must be in [1,prefill_chunk]");
    }
    nvtx::ScopedRange mtp_prefill_range(nvtx::Name::PrefillMtpChunk, nvtx::Category::Mtp,
                                        static_cast<std::uint64_t>(T));
    require_tensor_shape(ids, DType::I32, {T}, "MTP prefill ids");
    require_tensor_shape(hidden, DType::BF16, {dimension(config_.hidden_size), T},
                         "MTP prefill hidden");
    require_tensor_shape(positions, DType::I32, {T}, "MTP prefill positions");
    if (rope_positions.dtype != DType::I32 || rope_positions.ne[0] != T ||
        (rope_positions.ne[1] != 1 && rope_positions.ne[1] != 3) || rope_positions.ne[2] != 1 ||
        rope_positions.ne[3] != 1 || !rope_positions.is_contiguous() ||
        rope_positions.data == nullptr) {
        throw std::invalid_argument("MTP prefill rope positions must be [T] or [T,3]");
    }
    if (final_chunk) {
        if (final_hidden == nullptr || logits == nullptr || draft_token == nullptr) {
            throw std::invalid_argument("MTP final prefill outputs are required");
        }
        require_tensor_shape(*final_hidden, DType::BF16, {dimension(config_.hidden_size), 1},
                             "MTP final prefill hidden");
        require_tensor_shape(*logits, DType::BF16, {dimension(config_.vocab_size), 1},
                             "MTP final prefill logits");
        require_tensor_shape(*draft_token, DType::I32, {1}, "MTP final prefill draft token");
    }

    cudaStream_t s     = ctx_.stream;
    auto scratch_scope = work_.scope();
    Tensor x_last;
    Tensor ah_last;
    if (final_chunk) {
        x_last  = work_.alloc(DType::BF16, {dimension(config_.hidden_size), 1});
        ah_last = work_.alloc(DType::BF16, {dimension(config_.hidden_size), 1});
    }

    {
        auto bulk_scope = work_.scope();
        Tensor x;
        Tensor ah;
        mtp_forward_stem(ids, hidden, input_embeddings, x, ah);

        Tensor k_flat = work_.alloc(DType::BF16, {dimension(config_.attention->key_width()), T});
        Tensor v_flat = work_.alloc(DType::BF16, {dimension(config_.attention->key_width()), T});
        mtp_kv_projection(ah, mtp_->projection, *config_.attention, k_flat, v_flat, work_, s);
        Tensor k = k_flat.view({dimension(config_.attention->head_dim),
                                dimension(config_.attention->num_key_value_heads), T});
        Tensor v = v_flat.view({dimension(config_.attention->head_dim),
                                dimension(config_.attention->num_key_value_heads), T});
        Tensor kn =
            work_.alloc(DType::BF16, {dimension(config_.attention->head_dim),
                                      dimension(config_.attention->num_key_value_heads), T});
        ops::rmsnorm(k, mtp_->key_norm, config_.rms_norm_eps, true, kn, s);
        text_rope(rope_positions, *config_.rope_parameters, *parameters_.text.rope, kn,
                  ctx_.execution_view());
        ops::kv_cache_append(kn, v, positions, mtp_kv_layer(), s);

        if (final_chunk) {
            const std::size_t column_bytes =
                static_cast<std::size_t>(dimension(config_.hidden_size)) * dtype_size(DType::BF16);
            const auto* x_src = static_cast<const unsigned char*>(x.data) +
                                static_cast<std::size_t>(T - 1) * column_bytes;
            const auto* ah_src = static_cast<const unsigned char*>(ah.data) +
                                 static_cast<std::size_t>(T - 1) * column_bytes;
            CUDA_CHECK(
                cudaMemcpyAsync(x_last.data, x_src, column_bytes, cudaMemcpyDeviceToDevice, s));
            CUDA_CHECK(
                cudaMemcpyAsync(ah_last.data, ah_src, column_bytes, cudaMemcpyDeviceToDevice, s));
        }
    }

    if (final_chunk) {
        Tensor q_flat = work_.alloc(DType::BF16, {dimension(config_.attention->query_width()), 1});
        Tensor gate_flat =
            work_.alloc(DType::BF16, {dimension(config_.attention->query_width()), 1});
        mtp_query_gate_projection(ah_last, mtp_->projection, *config_.attention, q_flat, gate_flat,
                                  work_, s);
        Tensor q    = q_flat.view({dimension(config_.attention->head_dim),
                                   dimension(config_.attention->num_attention_heads), 1});
        Tensor gate = gate_flat.view({dimension(config_.attention->head_dim),
                                      dimension(config_.attention->num_attention_heads), 1});
        Tensor qn =
            work_.alloc(DType::BF16, {dimension(config_.attention->head_dim),
                                      dimension(config_.attention->num_attention_heads), 1});
        ops::rmsnorm(q, mtp_->query_norm, config_.rms_norm_eps, true, qn, s);
        Tensor last_position = positions.slice(0, T - 1, 1);
        Tensor last_rope_position;
        if (rope_positions.ne[1] == 1) {
            last_rope_position = rope_positions.slice(0, T - 1, 1);
        } else {
            last_rope_position = work_.alloc(DType::I32, {1, 3});
            for (int axis = 0; axis < 3; ++axis) {
                const auto* src = static_cast<const std::int32_t*>(rope_positions.data) +
                                  static_cast<std::size_t>(axis) * T + (T - 1);
                auto* dst = static_cast<std::int32_t*>(last_rope_position.data) + axis;
                CUDA_CHECK(
                    cudaMemcpyAsync(dst, src, sizeof(std::int32_t), cudaMemcpyDeviceToDevice, s));
            }
        }
        text_rope(last_rope_position, *config_.rope_parameters, *parameters_.text.rope, qn,
                  ctx_.execution_view());

        Tensor a = work_.alloc(DType::BF16, {dimension(config_.attention->head_dim),
                                             dimension(config_.attention->num_attention_heads), 1});
        ops::causal_softmax_attention_cached(
            qn, last_position,
            {dimension(config_.attention->head_dim),
             dimension(config_.attention->num_attention_heads),
             dimension(config_.attention->num_key_value_heads)},
            static_cast<float>(1.0 / std::sqrt(static_cast<double>(config_.attention->head_dim))),
            mtp_kv_layer(), execution_schedule_.apply(envelope), work_, a, ctx_.execution_view());
        ops::sigmoid_mul(gate, a, s);

        Tensor o = work_.alloc(DType::BF16, {dimension(config_.hidden_size), 1});
        project(a.view({dimension(config_.attention->query_width()), 1}), mtp_->output, o, work_,
                s);
        ops::residual_add(o, x_last, s);

        Tensor mh = work_.alloc(DType::BF16, {dimension(config_.hidden_size), 1});
        ops::rmsnorm(x_last, mtp_->post_attention_norm, config_.rms_norm_eps, true, mh, s);
        {
            auto post_mixer_scope = work_.scope();
            OffloadedMoeContext drafter;
            ffn(mh, mtp_->ffn, x_last, {}, work_, ctx_.execution_view(), true, false, ops::LinearRoutes::Exact,
                ops::LinearRoutes::Exact, drafter_pool(drafter));
        }
        ops::rmsnorm(x_last, mtp_->final_norm, config_.rms_norm_eps, true, *final_hidden, s);
        proposal_argmax(*final_hidden, *logits, *draft_token);
    }
}

void TextContext::proposal_argmax(const Tensor& hidden, Tensor& logits, Tensor& proposal_tokens,
                                  Tensor* probabilities, const SampledDraftStep* sampled,
                                  const CoupledDraftStep* coupled) {
    auto proposal_scope = work_.scope();
    const int T         = hidden.ne[1];
    require_tensor_shape(hidden, DType::BF16, {dimension(config_.hidden_size), T},
                         "proposal hidden");
    require_tensor_shape(proposal_tokens, DType::I32, {T}, "proposal tokens");
    require_tensor_window(logits, DType::BF16, dimension(config_.vocab_size), T, "proposal logits");
    if (probabilities != nullptr) { require_tensor_shape(*probabilities, DType::FP32, {T}, "proposal probabilities"); }
    if (sampled != nullptr && probabilities != nullptr) {
        throw std::logic_error("sampled MTP drafts carry their sparse proposal, not a probability");
    }
    if (sampled != nullptr && sampled->scores.data != nullptr) {
        require_tensor_shape(sampled->scores, DType::FP32, {kMtpSampledDraftRanks, T},
                             "sampled MTP draft scores");
    }
    nvtx::ScopedRange proposal_range(nvtx::Name::MtpProposal, nvtx::Category::Mtp,
                                     static_cast<std::uint64_t>(T));
    // The head's logits over its rows (a shortlist head: its own rows, mapped to token ids last).
    Tensor head_logits;
    std::int32_t valid_rows = dimension(parameters_.model.resources().public_token_count);
    if (proposal_head_ != nullptr) {
        head_logits = work_.alloc(DType::BF16, {proposal_head_n_, T});
        project(hidden, *proposal_head_, head_logits, work_, ctx_.stream);
        if (proposal_head_ids_ != nullptr) { valid_rows = proposal_head_n_; }
    } else {
        head_logits = matrix_window(logits, T);
        project(hidden, mtp_->output_head, head_logits, work_, ctx_.stream);
    }
    if (sampled != nullptr) {
        // sampled-mtp-drafts: each row draws from the head's top ranks under its sampler (rank 0,
        // the argmax, with a one-hot proposal at temperature 0); the Op maps rows to token ids.
        Tensor ranks     = work_.alloc(DType::I32, {kMtpSampledDraftRanks, T});
        Tensor logprobs  = sampled->scores.data != nullptr
                               ? sampled->scores
                               : work_.alloc(DType::FP32, {kMtpSampledDraftRanks, T});
        Tensor candidates = sampled->candidates;
        Tensor q          = sampled->q;
        Tensor no_confidence;
        ops::top_logprobs(head_logits, valid_rows, ranks, logprobs, ctx_.stream);
        ops::speculative_sample_sparse_drafts(ranks, logprobs, proposal_head_ids_, sampled->configs,
                                              sampled->positions, sampled->draw, proposal_tokens, candidates, q,
                                              no_confidence, ctx_.stream);
        return;
    }
    // The drafter's probability of each selected row comes from the argmax's own pass, over the
    // head's rows, before the row ids map to token ids.
    if (probabilities != nullptr) {
        ops::argmax_with_probability(head_logits, proposal_tokens, *probabilities, valid_rows, work_, ctx_.stream);
    } else {
        ops::argmax(head_logits, proposal_tokens, valid_rows, ctx_.stream);
    }
    if (coupled != nullptr) {
        // QK-04: a Gumbel-max row's draft is its law's Gumbel winner under the verifying column's key
        // (head rows, before the remap below; the key takes the token id).
        Tensor no_probability;
        ops::speculative_couple_drafts(head_logits, valid_rows,
                                       proposal_head_ != nullptr ? proposal_head_ids_ : nullptr, coupled->configs,
                                       coupled->frontiers, coupled->column + 1, proposal_tokens,
                                       probabilities != nullptr ? *probabilities : no_probability, work_,
                                       ctx_.stream);
    }
    if (proposal_head_ != nullptr && proposal_head_ids_ != nullptr) {
        ops::proposal_remap_token_ids(proposal_tokens, proposal_head_ids_, proposal_head_n_, ctx_.stream);
    }
}

void TextContext::mtp_forward_batch(const Tensor& ids, const Tensor& hidden,
                                    const Tensor& positions,
                                    ops::CausalAttentionExecutionEnvelope envelope,
                                    Tensor& mtp_hidden, int logits_column, Tensor* logits,
                                    Tensor* draft_token, const Tensor* explicit_rope_positions,
                                    const Tensor* input_embeddings) {
    if (batch_mtp_kv_ == nullptr) { throw std::runtime_error("MTP forward is not enabled"); }
    const int T = ids.ne[0];
    if (T <= 0 || static_cast<std::uint32_t>(T) > prefill_chunk_) {
        throw std::invalid_argument("MTP batch T must be in [1,prefill_chunk]");
    }
    require_tensor_shape(ids, DType::I32, {T}, "MTP ids");
    require_tensor_shape(positions, DType::I32, {T}, "MTP positions");
    require_tensor_shape(hidden, DType::BF16, {dimension(config_.hidden_size), T}, "MTP hidden");
    require_tensor_shape(mtp_hidden, DType::BF16, {dimension(config_.hidden_size), T},
                         "MTP output hidden");
    if (logits_column >= T) { throw std::invalid_argument("MTP logits column out of range"); }
    if (logits_column >= 0) {
        if (logits == nullptr || draft_token == nullptr) {
            throw std::invalid_argument("MTP logits and draft_token outputs are required");
        }
        require_tensor_shape(*logits, DType::BF16, {dimension(config_.vocab_size), 1},
                             "MTP logits");
        require_tensor_shape(*draft_token, DType::I32, {1}, "MTP draft token");
    }

    auto position_scope = work_.scope();
    Tensor generated_rope_positions;
    const Tensor* rope_positions = explicit_rope_positions;
    if (rope_positions == nullptr) {
        generated_rope_positions = work_.alloc(DType::I32, {T});
        ops::offset_i32_positions(positions, io_.rope_delta, generated_rope_positions, ctx_.stream);
        rope_positions = &generated_rope_positions;
    } else if (rope_positions->dtype != DType::I32 || rope_positions->ne[0] != T ||
               (rope_positions->ne[1] != 1 && rope_positions->ne[1] != 3) ||
               rope_positions->ne[2] != 1 || rope_positions->ne[3] != 1 ||
               !rope_positions->is_contiguous() || rope_positions->data == nullptr) {
        throw std::invalid_argument("MTP explicit rope positions must be [T] or [T,3]");
    }
    mtp_forward_core(ids, hidden, positions, *rope_positions, envelope, mtp_hidden,
                     input_embeddings);

    if (logits_column >= 0) {
        auto logits_scope = work_.scope();
        Tensor col        = mtp_hidden.slice(1, logits_column, 1);
        proposal_argmax(col, *logits, *draft_token);
    }
}

void TextContext::mtp_forward_ar_step(const Tensor& token, const Tensor& previous_hidden,
                                      const Tensor& position,
                                      ops::CausalAttentionExecutionEnvelope envelope,
                                      Tensor& mtp_hidden, Tensor& logits, Tensor& draft_token) {
    if (batch_mtp_kv_ == nullptr) { throw std::runtime_error("MTP forward is not enabled"); }
    require_tensor_shape(token, DType::I32, {1}, "MTP AR token");
    require_tensor_shape(position, DType::I32, {1}, "MTP AR position");
    require_tensor_shape(previous_hidden, DType::BF16, {dimension(config_.hidden_size), 1},
                         "MTP AR previous hidden");
    require_tensor_shape(mtp_hidden, DType::BF16, {dimension(config_.hidden_size), 1},
                         "MTP AR output hidden");
    require_tensor_shape(logits, DType::BF16, {dimension(config_.vocab_size), 1}, "MTP AR logits");
    require_tensor_shape(draft_token, DType::I32, {1}, "MTP AR draft token");

    auto position_scope  = work_.scope();
    Tensor rope_position = work_.alloc(DType::I32, {1});
    ops::offset_i32_positions(position, io_.rope_delta, rope_position, ctx_.stream);
    mtp_forward_core(token, previous_hidden, position, rope_position, envelope, mtp_hidden,
                     nullptr);
    auto logits_scope = work_.scope();
    proposal_argmax(mtp_hidden, logits, draft_token);
}

void TextContext::ordinary_decode_batch(const Tensor& ids, const Tensor& cache_positions,
                                        const Tensor& rope_positions, const Tensor& kv_table_rows,
                                        const Tensor& linear_state_source_slots,
                                        const Tensor& linear_state_destination_slots,
                                        ops::CausalAttentionExecutionEnvelope envelope,
                                        Tensor& hidden, Tensor& logits) {
    const std::int32_t batch = ids.ne[0];
    if (batch <= 0 || batch > static_cast<std::int32_t>(kMaximumConcurrency)) {
        throw std::invalid_argument("ordinary decode batch size must be in [1,8]");
    }
    require_tensor_shape(ids, DType::I32, {batch}, "ordinary decode ids");
    require_tensor_shape(cache_positions, DType::I32, {batch}, "ordinary decode cache positions");
    require_tensor_shape(rope_positions, DType::I32, {batch}, "ordinary decode RoPE positions");
    require_tensor_shape(kv_table_rows, DType::I32, {batch}, "ordinary decode KV rows");
    require_tensor_shape(linear_state_source_slots, DType::I32, {batch},
                         "ordinary decode Linear Attention source slots");
    require_tensor_shape(linear_state_destination_slots, DType::I32, {batch},
                         "ordinary decode Linear Attention destination slots");
    require_tensor_shape(hidden, DType::BF16, {dimension(config_.hidden_size), batch},
                         "ordinary decode hidden");
    require_tensor_shape(logits, execution_schedule_.logits, {dimension(config_.vocab_size), batch},
                         "ordinary decode logits");

    cudaStream_t stream = ctx_.stream;
    work_.reset();
    if (execution_schedule_.lossless) {
        // The cache form, one column per lane; logits in the schedule's dtype.
        Tensor x = work_.alloc(DType::BF16, {dimension(config_.hidden_size), batch});
        ops::embedding(ids, *embed_, x, stream);
        const Tensor rope_table = lossless_rope_window(config_, rope_positions, work_, stream);
        LosslessCache cache{.positions         = &cache_positions,
                            .table_rows        = &kv_table_rows,
                            .source_slots      = &linear_state_source_slots,
                            .destination_slots = &linear_state_destination_slots,
                            .sequences         = batch,
                            .max_keys          = static_cast<std::int32_t>(envelope.max_visible_keys),
                            .key_capacity      = execution_schedule_.lossless_keys};
        run_lossless_layers(x, rope_table, &cache);
        lossless_final_norm(x, *final_norm_, config_, hidden, stream);
        lossless_head(hidden, lm_head_->weight, logits, work_, stream);
        work_.reset();
        return;
    }
    {
        ScopedPositions cache_binding(active_cache_positions_, cache_positions);
        ScopedPositions rope_binding(active_rope_positions_, rope_positions);
        ScopedEnvelope envelope_binding(active_causal_attention_envelope_, envelope);
        ScopedValue<const Tensor*> kv_binding(active_kv_table_rows_, &kv_table_rows);
        ScopedValue<const Tensor*> source_binding(active_linear_state_source_slots_,
                                                  &linear_state_source_slots);
        ScopedValue<const Tensor*> destination_binding(active_linear_state_destination_slots_,
                                                       &linear_state_destination_slots);
        ScopedValue<std::int32_t> batch_binding(active_sequence_batch_, batch);
        ScopedValue<std::int32_t> width_binding(active_sequence_width_, 1);

        Tensor x = work_.alloc(DType::BF16, {dimension(config_.hidden_size), batch});
        embed_text(ids, x, stream);
        NullTap tap;
        run_layers(x, Phase::Verify, tap);
        ops::rmsnorm(x, *final_norm_, config_.rms_norm_eps, true, hidden, stream);
        text_logits(hidden, phase_text(Phase::Verify, batch).output_head, logits, stream);
    }
    work_.reset();
}

template <class Tap>
void TextContext::target_verify_batch_impl(const Tensor& ids, const Tensor& cache_positions,
                                           const Tensor& rope_positions,
                                           const Tensor& valid_columns, const Tensor& kv_table_rows,
                                           const Tensor& linear_state_source_slots,
                                           const Tensor& linear_state_destination_slots,
                                           ops::CausalAttentionExecutionEnvelope envelope,
                                           Tensor& hidden, Tensor& logits, Tensor& target_tokens,
                                           Tap& tap) {
    const std::int32_t width = ids.ne[0];
    const std::int32_t batch = ids.ne[1];
    if (width <= 0 || width > static_cast<std::int32_t>(kDFlashVerifyMaximumWidth) || batch <= 0 ||
        batch > static_cast<std::int32_t>(kMaximumConcurrency)) {
        throw std::invalid_argument("target verify batch shape is outside the supported domain");
    }
    const std::int32_t columns = width * batch;
    require_tensor_shape(ids, DType::I32, {width, batch}, "target verify batch ids");
    require_tensor_shape(cache_positions, DType::I32, {width, batch},
                         "target verify batch cache positions");
    require_tensor_shape(rope_positions, DType::I32, {width, batch},
                         "target verify batch RoPE positions");
    require_tensor_shape(valid_columns, DType::I32, {batch}, "target verify batch valid columns");
    require_tensor_shape(kv_table_rows, DType::I32, {batch}, "target verify batch KV rows");
    require_tensor_shape(linear_state_source_slots, DType::I32, {batch},
                         "target verify batch Linear Attention slots");
    require_tensor_shape(linear_state_destination_slots, DType::I32, {batch},
                         "target verify batch Linear Attention destination slots");
    require_tensor_shape(hidden, DType::BF16, {dimension(config_.hidden_size), width, batch},
                         "target verify batch hidden");
    require_tensor_shape(logits, execution_schedule_.logits, {dimension(config_.vocab_size), width, batch},
                         "target verify batch logits");
    require_tensor_shape(target_tokens, DType::I32, {width, batch}, "target verify batch tokens");

    cudaStream_t stream = ctx_.stream;
    work_.reset();
    {
        ScopedPositions cache_binding(active_cache_positions_, cache_positions);
        ScopedPositions rope_binding(active_rope_positions_, rope_positions);
        ScopedEnvelope envelope_binding(active_causal_attention_envelope_, envelope);
        ScopedValue<const Tensor*> kv_binding(active_kv_table_rows_, &kv_table_rows);
        ScopedValue<const Tensor*> state_binding(active_linear_state_source_slots_,
                                                 &linear_state_source_slots);
        ScopedValue<const Tensor*> destination_binding(active_linear_state_destination_slots_,
                                                       &linear_state_destination_slots);
        ScopedValue<const Tensor*> valid_binding(active_valid_columns_, &valid_columns);
        ScopedValue<std::int32_t> batch_binding(active_sequence_batch_, batch);
        ScopedValue<std::int32_t> width_binding(active_sequence_width_, width);

        Tensor x        = work_.alloc(DType::BF16, {dimension(config_.hidden_size), columns});
        Tensor flat_ids = ids.view({columns});
        embed_text(flat_ids, x, stream);
        if constexpr (Tap::enabled) { tap.begin(x); }
        run_layers(x, Phase::Verify, tap);
        if constexpr (requires { tap.capture_positions(cache_positions, stream); }) {
            tap.capture_positions(cache_positions, stream);
        }
        Tensor flat_hidden = hidden.view({dimension(config_.hidden_size), columns});
        Tensor flat_logits = logits.view({dimension(config_.vocab_size), columns});
        Tensor flat_tokens = target_tokens.view({columns});
        ops::rmsnorm(x, *final_norm_, config_.rms_norm_eps, true, flat_hidden, stream);
        text_logits(flat_hidden, phase_text(Phase::Verify, columns).output_head, flat_logits, stream);
        ops::argmax(flat_logits, flat_tokens,
                    dimension(parameters_.model.resources().public_token_count), stream);
    }
    work_.reset();
}

void TextContext::target_verify_batch(const Tensor& ids, const Tensor& cache_positions,
                                      const Tensor& rope_positions, const Tensor& valid_columns,
                                      const Tensor& kv_table_rows,
                                      const Tensor& linear_state_source_slots,
                                      const Tensor& linear_state_destination_slots,
                                      ops::CausalAttentionExecutionEnvelope envelope,
                                      Tensor& hidden, Tensor& logits, Tensor& target_tokens) {
    NullTap tap;
    target_verify_batch_impl(ids, cache_positions, rope_positions, valid_columns, kv_table_rows,
                             linear_state_source_slots, linear_state_destination_slots, envelope,
                             hidden, logits, target_tokens, tap);
}

void TextContext::target_verify_batch(const Tensor& ids, const Tensor& cache_positions,
                                      const Tensor& rope_positions, const Tensor& valid_columns,
                                      const Tensor& kv_table_rows,
                                      const Tensor& linear_state_source_slots,
                                      const Tensor& linear_state_destination_slots,
                                      ops::CausalAttentionExecutionEnvelope envelope,
                                      Tensor& hidden, Tensor& logits, Tensor& target_tokens,
                                      DFlashFeatureSink& sink) {
    target_verify_batch_impl(ids, cache_positions, rope_positions, valid_columns, kv_table_rows,
                             linear_state_source_slots, linear_state_destination_slots, envelope,
                             hidden, logits, target_tokens, sink);
}

void TextContext::mtp_forward_decode_batch(const Tensor& ids, const Tensor& hidden,
                                           const Tensor& cache_positions,
                                           const Tensor& rope_positions,
                                           const Tensor& valid_columns, const Tensor& kv_table_rows,
                                           const Tensor& state_destination_slots,
                                           ops::CausalAttentionExecutionEnvelope envelope,
                                           Tensor& mtp_hidden) {
    if (batch_mtp_kv_ == nullptr) { throw std::runtime_error("MTP forward is not enabled"); }
    const std::int32_t width = ids.ne[0];
    const std::int32_t batch = ids.ne[1];
    if (width <= 0 || width > static_cast<std::int32_t>(kMtpVerifyMaximumWidth) || batch <= 0 ||
        batch > static_cast<std::int32_t>(kMaximumConcurrency)) {
        throw std::invalid_argument("MTP decode batch shape is outside the supported domain");
    }
    require_tensor_shape(ids, DType::I32, {width, batch}, "MTP decode batch ids");
    require_tensor_shape(hidden, DType::BF16, {dimension(config_.hidden_size), width, batch},
                         "MTP decode batch target hidden");
    require_tensor_shape(cache_positions, DType::I32, {width, batch},
                         "MTP decode batch cache positions");
    require_tensor_shape(rope_positions, DType::I32, {width, batch},
                         "MTP decode batch RoPE positions");
    require_tensor_shape(valid_columns, DType::I32, {batch}, "MTP decode batch valid columns");
    require_tensor_shape(kv_table_rows, DType::I32, {batch}, "MTP decode batch KV rows");
    require_tensor_shape(state_destination_slots, DType::I32, {batch},
                         "MTP decode batch destination state slots");
    require_tensor_shape(mtp_hidden, DType::BF16, {dimension(config_.hidden_size), width, batch},
                         "MTP decode batch hidden");

    ScopedValue<const Tensor*> backend_binding(active_backend_kv_table_rows_, &kv_table_rows);
    ScopedValue<const Tensor*> destination_binding(active_linear_state_destination_slots_,
                                                   &state_destination_slots);
    ScopedValue<const Tensor*> valid_binding(active_valid_columns_, &valid_columns);
    ScopedValue<std::int32_t> batch_binding(active_sequence_batch_, batch);
    ScopedValue<std::int32_t> width_binding(active_sequence_width_, width);
    ScopedValue<const MtpParameters*> drafter_binding(mtp_, batch_mtp());
    mtp_forward_core(ids, hidden, cache_positions, rope_positions, envelope, mtp_hidden, nullptr);
}

void TextContext::mtp_propose_batch(const Tensor& hidden, Tensor& logits, Tensor& draft_tokens,
                                    Tensor* probabilities, const SampledDraftStep* sampled,
                                    const CoupledDraftStep* coupled) {
    const std::int32_t batch = hidden.ne[1];
    require_tensor_shape(hidden, DType::BF16, {dimension(config_.hidden_size), batch},
                         "MTP proposal batch hidden");
    require_tensor_shape(logits, DType::BF16, {dimension(config_.vocab_size), batch},
                         "MTP proposal batch logits");
    require_tensor_shape(draft_tokens, DType::I32, {batch}, "MTP proposal batch tokens");
    ScopedValue<const MtpParameters*> drafter_binding(mtp_, batch_mtp());
    ScopedValue<const LinearParameters*> head_binding(proposal_head_, batch_proposal_head());
    proposal_argmax(hidden, logits, draft_tokens, probabilities, sampled, coupled);
}

const MtpParameters* TextContext::batch_mtp() const noexcept {
    return execution_schedule_.column_invariant_decode && parameters_.invariant_mtp
               ? &*parameters_.invariant_mtp
               : mtp_;
}

const LinearParameters* TextContext::batch_proposal_head() const noexcept {
    // Only the artifact's own proposal head has an invariant copy.
    const bool own = parameters_.proposal && proposal_head_ == &parameters_.proposal->head;
    return execution_schedule_.column_invariant_decode && own && parameters_.invariant_proposal_head
               ? &*parameters_.invariant_proposal_head
               : proposal_head_;
}

std::int32_t TextContext::trimmed_attention_columns(std::int32_t T) const noexcept {
    return active_sequence_batch_ == 0 && output_columns_ > 0 && output_columns_ < T ? output_columns_ : 0;
}

void TextContext::attn_mix(const BlockParameters& w, Tensor& x, int fidx, Phase ph, std::size_t layer) {
    const auto& p  = std::get<AttentionParameters>(w.mixer);
    cudaStream_t s = ctx_.stream;
    const int T    = x.ne[1];
    if (active_causal_attention_envelope_ == nullptr) {
        throw std::logic_error("Text GQA execution envelope is not set");
    }

    const auto projection = workspace::text_attention_projection(work_, config_, T);
    Tensor h              = projection.hidden;

    Tensor q         = projection.query.view({dimension(config_.attention->head_dim),
                                              dimension(config_.attention->num_attention_heads), T});
    Tensor gate      = projection.gate.view({dimension(config_.attention->head_dim),
                                             dimension(config_.attention->num_attention_heads), T});
    Tensor k         = projection.key.view({dimension(config_.attention->head_dim),
                                            dimension(config_.attention->num_key_value_heads), T});
    Tensor v         = projection.value.view({dimension(config_.attention->head_dim),
                                              dimension(config_.attention->num_key_value_heads), T});
    Tensor q_flat    = q.view({dimension(config_.attention->query_width()), T});
    Tensor gate_flat = gate.view({dimension(config_.attention->query_width()), T});
    Tensor k_flat    = k.view({dimension(config_.attention->key_width()), T});
    Tensor v_flat    = v.view({dimension(config_.attention->key_width()), T});
    const auto* single = std::get_if<LinearParameters>(&p.projection);
    if (single != nullptr &&
        ops::attn_input_proj_fused_rmsnorm_nvfp4_eligible(single->weight, single->policy, T)) {
        // --lora: the norm also stores h (the shrink's input) and the projection takes the term.
        ops::attn_input_proj_fused_rmsnorm_nvfp4(
            x, w.input_norm, config_.rms_norm_eps, single->weight, q_flat, gate_flat, k_flat,
            v_flat, single->policy, work_, s, p.lora_input ? &*p.lora_input : nullptr,
            p.lora_input ? &h : nullptr);
    } else {
        ops::rmsnorm(x, w.input_norm, config_.rms_norm_eps, true, h, s);
        attention_projection(h, p, q_flat, gate_flat, k_flat, v_flat, work_, s,
                             ph == Phase::Prefill ? execution_schedule_.prompt_input_routes : ops::LinearRoutes::Exact);
    }

    const auto results = workspace::text_attention_results(work_, config_, T);
    Tensor qn =
        results.normalized_query.view({dimension(config_.attention->head_dim),
                                       dimension(config_.attention->num_attention_heads), T});
    Tensor kn = results.normalized_key.view({dimension(config_.attention->head_dim),
                                             dimension(config_.attention->num_key_value_heads), T});
    const Tensor& cache_positions =
        active_cache_positions_ != nullptr ? *active_cache_positions_ : io_.pos;
    const Tensor& rope_positions =
        active_rope_positions_ != nullptr ? *active_rope_positions_ : io_.rope_pos;
    Tensor rope_for_op = active_sequence_batch_ != 0 ? rope_positions.view({T}) : rope_positions;
    text_qk_norm_rope(rope_for_op, *config_.rope_parameters, *config_.attention,
                      config_.rms_norm_eps, p.query_norm, p.key_norm, *parameters_.text.rope, q,
                      k, qn, kn, ctx_.execution_view());

    Tensor a = results.attention.view({dimension(config_.attention->head_dim),
                                       dimension(config_.attention->num_attention_heads), T});
    const Tensor& kv_table_rows =
        active_kv_table_rows_ != nullptr ? *active_kv_table_rows_ : io_.text_kv_table_row;
    if (active_sequence_batch_ != 0) {
        const std::int32_t width = active_sequence_width_;
        if (width <= 0 || width * active_sequence_batch_ != T) {
            throw std::logic_error("Text sequence batch binding does not match aggregate columns");
        }
        Tensor q_batch        = qn.view({dimension(config_.attention->head_dim),
                                         dimension(config_.attention->num_attention_heads), width,
                                         active_sequence_batch_});
        Tensor k_batch        = kn.view({dimension(config_.attention->head_dim),
                                         dimension(config_.attention->num_key_value_heads), width,
                                         active_sequence_batch_});
        Tensor v_batch        = v.view({dimension(config_.attention->head_dim),
                                        dimension(config_.attention->num_key_value_heads), width,
                                        active_sequence_batch_});
        Tensor a_batch        = a.view({dimension(config_.attention->head_dim),
                                        dimension(config_.attention->num_attention_heads), width,
                                        active_sequence_batch_});
        Tensor position_batch = cache_positions.view({width, active_sequence_batch_});
        const Tensor valid = active_valid_columns_ != nullptr ? *active_valid_columns_ : Tensor{};
        const Tensor tree_masks =
            verification_tree_ != nullptr && ph == Phase::Verify ? *tree_ancestor_masks_ : Tensor{};
        ops::causal_softmax_attention(
            q_batch, k_batch, v_batch, position_batch, valid, kv_table_rows, tree_masks,
            {dimension(config_.attention->head_dim),
             dimension(config_.attention->num_attention_heads),
             dimension(config_.attention->num_key_value_heads)},
            static_cast<float>(1.0 / std::sqrt(static_cast<double>(config_.attention->head_dim))),
            text_kv_layer(static_cast<std::uint32_t>(fidx)),
            execution_schedule_.verify(*active_causal_attention_envelope_),
            work_, a_batch, ctx_.execution_view());
    } else if (const std::int32_t kept = trimmed_attention_columns(T); kept > 0) {
        // ZC-01: past this layer only the last `kept` columns are read (YC-01's trim), so their queries are the
        // only ones attended: every column's K and V are stored first (kv_cache_append_batch, byte-identical to
        // the fused append), then the kept columns run as the call's tail would on its own, reading the stored
        // keys below them. The skipped columns' attention output is never formed.
        const std::int32_t skipped = T - kept;
        const std::int32_t head_dim = dimension(config_.attention->head_dim);
        const std::int32_t heads    = dimension(config_.attention->num_attention_heads);
        const std::int32_t kv_heads = dimension(config_.attention->num_key_value_heads);
        const Tensor positions = cache_positions.view({T});
        // The batched append finds a KV window's row through its slots (one row here, the lane's destination):
        // the one-slot view a single sequence's attention takes names none, and every generation prompt's last
        // layer failed on k4v2 from f092da2b (2026-11-12) to 2026-11-17.
        PagedKVBatchLayerView append_view = text_kv_layer(static_cast<std::uint32_t>(fidx));
        if (append_view.window.present() && active_sequence_batch_ == 0) {
            Tensor slot = work_.alloc(DType::I32, {1});
            ops::set_i32_scalar(slot, linear_state_destination_slot_, s);
            append_view.window       = state_images_.kv_window_view(static_cast<std::uint32_t>(fidx));
            append_view.window.slots = slot;
        }
        ops::kv_cache_append_batch(kn.slice(2, 0, skipped).view({head_dim, kv_heads, skipped, 1}),
                                   v.slice(2, 0, skipped).view({head_dim, kv_heads, skipped, 1}),
                                   positions.slice(0, 0, skipped).view({skipped, 1}), kv_table_rows, append_view, s);
        Tensor tail = a.slice(2, skipped, kept);
        ops::causal_softmax_attention(
            qn.slice(2, skipped, kept), kn.slice(2, skipped, kept), v.slice(2, skipped, kept),
            positions.slice(0, skipped, kept), Tensor{}, kv_table_rows, {head_dim, heads, kv_heads},
            static_cast<float>(1.0 / std::sqrt(static_cast<double>(config_.attention->head_dim))),
            text_kv_layer(static_cast<std::uint32_t>(fidx)),
            execution_schedule_.apply(*active_causal_attention_envelope_), work_, tail, ctx_.execution_view());
        ops::sigmoid_mul(gate.slice(2, skipped, kept), tail, s);
        Tensor columns       = x.slice(1, skipped, kept);
        const Tensor gated   = tail.view({dimension(config_.attention->query_width()), kept});
        const auto lora      = attention_output_lora(p, gated, work_, s);
        add_output_projection(gated, p.output.weight, columns, residual_projection_policy(p.output, false),
                              ph == Phase::Prefill ? execution_schedule_.prompt_output_routes : ops::LinearRoutes::Exact, lora ? &*lora : nullptr, layer);
        return;
    } else {
        ops::causal_softmax_attention(
            qn, kn, v, cache_positions, Tensor{}, kv_table_rows,
            {dimension(config_.attention->head_dim),
             dimension(config_.attention->num_attention_heads),
             dimension(config_.attention->num_key_value_heads)},
            static_cast<float>(1.0 / std::sqrt(static_cast<double>(config_.attention->head_dim))),
            text_kv_layer(static_cast<std::uint32_t>(fidx)),
            execution_schedule_.apply(*active_causal_attention_envelope_),
            work_, a, ctx_.execution_view());
    }
    Tensor mixed = a.view({dimension(config_.attention->query_width()), T});
    if (encoded_output_projection(p.output, p.lora_output.has_value(), ph, layer, T)) {
        // q8-dual-int8 (RX-693): the gate's sigmoid product is written as the output projection's
        // int8 planes (the bits of sigmoid_mul then q8-dual-int8's encoding), and the projection adds into the residual.
        const ops::LinearRoutes routes = execution_schedule_.prompt_output_routes;
        Tensor encoded = work_.alloc(
            DType::I32, {static_cast<std::int32_t>(ops::linear_q8_encoded_bytes(p.output.weight, T, routes) / 4)});
        ops::sigmoid_mul_q8_encoded(gate_flat, mixed, p.output.weight, routes, encoded, s);
        ops::linear_add_q8_encoded(encoded, p.output.weight, x, routes, s);
        return;
    }
    ops::sigmoid_mul(gate, a, s);

    if (output_columns_ > 0) { // YC-01: only the last columns' output is read past this layer
        Tensor columns     = x.slice(1, T - output_columns_, output_columns_);
        const Tensor gated = mixed.slice(1, T - output_columns_, output_columns_);
        const auto lora    = attention_output_lora(p, gated, work_, s);
        add_output_projection(gated, p.output.weight, columns, residual_projection_policy(p.output, false),
                              ph == Phase::Prefill ? execution_schedule_.prompt_output_routes : ops::LinearRoutes::Exact, lora ? &*lora : nullptr, layer);
        return;
    }
    const auto lora = attention_output_lora(p, mixed, work_, s);
    add_output_projection(mixed, p.output.weight, x,
                          residual_projection_policy(
                              p.output, wide_residual_verification(ph, row_width(T), row_width(T))),
                          ph == Phase::Verify ? execution_schedule_.residual_decode_routes(T, false)
                                              : execution_schedule_.prompt_output_routes,
                          lora ? &*lora : nullptr, layer);
}

bool TextContext::encoded_output_projection(const LinearParameters& output, bool adapted, Phase ph, std::size_t layer,
                                            std::int32_t columns) const {
    // A full prompt call of one sequence, no LoRA term over the BF16 input, no --ablate cut (it snapshots the residual),
    // and a projection linear_add_q8_encoded takes under the call's routes.
    if (ph != Phase::Prefill || adapted || output_columns_ > 0 ||
        active_sequence_batch_ != 0 || lane_cut(layer, models::AblateParameters::Lane::Attn, columns).active()) {
        return false;
    }
    return ops::linear_add_q8_encoded_supported(output.weight, residual_projection_policy(output, false),
                                                execution_schedule_.prompt_output_routes);
}

void TextContext::add_output_projection(const Tensor& input, const Weight& weight, Tensor& residual,
                                        ops::LinearPolicy policy, ops::LinearRoutes routes, const ops::LoraAddend* lora,
                                        std::size_t layer) {
    const cudaStream_t s = ctx_.stream;
    const ops::DirectionCut cut = lane_cut(layer, models::AblateParameters::Lane::Attn, residual.ne[1]);
    const bool separate = lora && !ops::linear_add_lora_supported(weight.qtype, weight.n, weight.k);
    const Tensor before = cut.active() ? snapshot_residual(residual) : Tensor{};
    ops::linear_add(input, weight, residual, policy, work_, s, routes, separate ? nullptr : lora);
    if (separate) { add_rounded_term(*lora, {&residual}, s); }
    if (cut.active()) { ops::residual_delta_cut(before, cut, residual, s); }
}

ops::DirectionCut TextContext::lane_cut(std::size_t layer, models::AblateParameters::Lane lane,
                                        std::int32_t columns) const {
    ops::DirectionCut cut = parameters_.ablate_cut(layer, lane);
    if (!cut.active() || ablate_cut_call_ == AblateCutCall::All) { return cut; }
    if (ablate_cut_call_ == AblateCutCall::None) { return {}; }
    if (io_.ablate_lane_on.data == nullptr) { return cut; } // --ablate: every column
    // Column t belongs to the call's sequence t / width, whose lane is its KV table row (an unbatched call: one row).
    const Tensor& rows = active_kv_table_rows_ != nullptr ? *active_kv_table_rows_ : io_.text_kv_table_row;
    cut.lane_on        = static_cast<const std::uint8_t*>(io_.ablate_lane_on.data);
    cut.slots          = static_cast<const std::int32_t*>(rows.data);
    cut.width          = row_width(columns);
    return cut;
}

Tensor TextContext::snapshot_residual(const Tensor& residual) {
    Tensor before = work_.alloc(DType::BF16, {residual.ne[0], residual.ne[1]});
    CUDA_CHECK(cudaMemcpyAsync(before.data, residual.data, before.bytes(), cudaMemcpyDeviceToDevice, ctx_.stream));
    return before;
}

void TextContext::gdn_mix(const BlockParameters& w, Tensor& x, int gidx, Phase ph, std::size_t layer) {
    const auto& p  = std::get<GdnParameters>(w.mixer);
    cudaStream_t s = ctx_.stream;
    const int T    = x.ne[1];

    const auto control = workspace::gdn_control(work_, config_, T);
    Tensor h           = control.hidden;
    Tensor g           = control.g;
    Tensor beta        = control.beta;
    // --lora: U = A h of the adapted in_proj_qkv / in_proj_z / in_proj_a / in_proj_b, held through the projection.
    std::optional<Tensor> lora_u;
    if (p.lora_input) { lora_u = work_.alloc(DType::BF16, {p.lora_input->a.rows, T}); }
    const std::optional<ops::LoraAddend> projection_lora =
        gdn_norm_control(x, w.input_norm, config_.rms_norm_eps, p, h, g, beta, lora_u ? &*lora_u : nullptr, work_,
                         ctx_.execution_view());
    const ops::LoraAddend* lora = projection_lora ? &*projection_lora : nullptr;

    const auto projection = workspace::gdn_projection(work_, config_, T);
    Tensor z  = projection.output_gate.view({dimension(config_.gdn->linear_value_head_dim),
                                             dimension(config_.gdn->linear_num_value_heads), T});
    Tensor qc = projection.query;
    Tensor kc = projection.key;
    Tensor vc = projection.value;
    if (ph == Phase::Verify) {
        if (active_sequence_batch_ == 0 || active_linear_state_source_slots_ == nullptr) {
            throw std::logic_error(
                "Verify GDN requires an explicit sequence batch and state slots");
        }
        const std::int32_t width = active_sequence_width_;
        if (width <= 0 || width * active_sequence_batch_ != T) {
            throw std::logic_error("GDN sequence batch binding does not match aggregate columns");
        }
        if (gdn_state_action_ == GdnStateAction::UpdateInPlace && width != 1) {
            throw std::logic_error("In-place batched GDN update requires width one");
        }
        Tensor projection_input =
            h.view({dimension(config_.hidden_size), width, active_sequence_batch_});
        Tensor query_output =
            qc.view({dimension(config_.gdn->key_width()), width, active_sequence_batch_});
        Tensor key_output =
            kc.view({dimension(config_.gdn->key_width()), width, active_sequence_batch_});
        Tensor value_output =
            vc.view({dimension(config_.gdn->value_width()), width, active_sequence_batch_});
        Tensor gate_output =
            z.view({dimension(config_.gdn->value_width()), width, active_sequence_batch_});
        Tensor conv_states = state_.layer_view(static_cast<std::uint32_t>(gidx)).conv;
        const Tensor valid = active_valid_columns_ != nullptr ? *active_valid_columns_ : Tensor{};
        if (gdn_state_action_ == GdnStateAction::RecordForReplay) {
            if (replay_records_ == nullptr) {
                throw std::logic_error("Replay-record GDN has no record storage");
            }
            GdnReplayRecordLayer records = replay_records_->layer(gidx, active_sequence_batch_);
            if (active_sequence_batch_ == 1) { records = records.single_row_prefix(width); }
            gdn_projection_record(projection_input, p, *config_.gdn, conv_states, valid,
                                  *active_linear_state_source_slots_, records.conv, query_output,
                                  key_output, value_output, gate_output, work_, s,
                                  verification_tree_, lora);
        } else {
            gdn_projection_snapshot(projection_input, p, *config_.gdn, conv_states, valid,
                                    *active_linear_state_source_slots_,
                                    *active_linear_state_destination_slots_, query_output,
                                    key_output, value_output, gate_output, work_, s, lora);
        }
    } else {
        Tensor z_flat = z.view({dimension(config_.gdn->value_width()), T});
        const ops::LinearRoutes input_routes = execution_schedule_.prompt_input_routes;
        Tensor conv_state_in =
            state_.conv_slot(static_cast<std::uint32_t>(gidx), linear_state_source_slot_);
        Tensor conv_state_out =
            state_.conv_slot(static_cast<std::uint32_t>(gidx), linear_state_destination_slot_);
        if (ph == Phase::Prefill && pair_column_ == 0 && lora == nullptr &&
            gdn_conv_prefill_applies(p, T, input_routes)) {
            // q8-dual-int8-input (RX-693): the dual projection's epilogue runs the causal convolution (and writes the
            // new conv state), the bits of the composed projection then causal_conv1d_silu_split, without the qkv plane.
            gdn_projection_conv_prefill(h, p, conv_state_in, conv_state_out, qc, kc, vc, z_flat, work_, s, input_routes);
        } else {
            Tensor qkv    = workspace::gdn_prefill_conv(work_, config_, T);
            gdn_projection(h, p, qkv, z_flat, work_, s, lora, input_routes);
            if (pair_column_ > 0) {
                // QK-02: the columns before the tap leave their convolution history in the tap's slot, and the rest
                // continue from it, as two passes cut at the tap compute it.
                const std::int32_t a = pair_column_, b = T - pair_column_;
                Tensor conv_state_tap = state_.conv_slot(static_cast<std::uint32_t>(gidx), prefill_pair_slot_);
                Tensor qc_a = qc.slice(1, 0, a), kc_a = kc.slice(1, 0, a), vc_a = vc.slice(1, 0, a);
                Tensor qc_b = qc.slice(1, a, b), kc_b = kc.slice(1, a, b), vc_b = vc.slice(1, a, b);
                ops::causal_conv1d_silu_split(qkv.slice(1, 0, a), p.convolution, conv_state_in, conv_state_tap, qc_a,
                                              kc_a, vc_a, s);
                ops::causal_conv1d_silu_split(qkv.slice(1, a, b), p.convolution, conv_state_tap, conv_state_out,
                                              qc_b, kc_b, vc_b, s);
            } else {
                ops::causal_conv1d_silu_split(qkv, p.convolution, conv_state_in, conv_state_out, qc, kc, vc,
                                              s);
            }
        }
    }

    Tensor q_recurrent = qc.view({dimension(config_.gdn->linear_key_head_dim),
                                  dimension(config_.gdn->linear_num_key_heads), T});
    Tensor k_recurrent = kc.view({dimension(config_.gdn->linear_key_head_dim),
                                  dimension(config_.gdn->linear_num_key_heads), T});

    Tensor vv = vc.view({dimension(config_.gdn->linear_value_head_dim),
                         dimension(config_.gdn->linear_num_value_heads), T});
    Tensor o  = workspace::gdn_recurrent_output(work_, config_, T)
                   .view({dimension(config_.gdn->linear_value_head_dim),
                          dimension(config_.gdn->linear_num_value_heads), T});
    if (ph == Phase::Verify) {
        Tensor recurrent_states  = state_.layer_view(static_cast<std::uint32_t>(gidx)).recurrent;
        const std::int32_t width = active_sequence_width_;
        Tensor q_batch           = q_recurrent.view({dimension(config_.gdn->linear_key_head_dim),
                                                     dimension(config_.gdn->linear_num_key_heads), width,
                                                     active_sequence_batch_});
        Tensor k_batch           = k_recurrent.view({dimension(config_.gdn->linear_key_head_dim),
                                                     dimension(config_.gdn->linear_num_key_heads), width,
                                                     active_sequence_batch_});
        Tensor v_batch           = vv.view({dimension(config_.gdn->linear_value_head_dim),
                                            dimension(config_.gdn->linear_num_value_heads), width,
                                            active_sequence_batch_});
        Tensor g_batch =
            g.view({dimension(config_.gdn->linear_num_value_heads), width, active_sequence_batch_});
        Tensor beta_batch = beta.view(
            {dimension(config_.gdn->linear_num_value_heads), width, active_sequence_batch_});
        Tensor out_batch =
            o.view({dimension(config_.gdn->linear_value_head_dim),
                    dimension(config_.gdn->linear_num_value_heads), width, active_sequence_batch_});
        const Tensor valid = active_valid_columns_ != nullptr ? *active_valid_columns_ : Tensor{};
        if (gdn_state_action_ == GdnStateAction::RecordForReplay) {
            GdnReplayRecordLayer records = replay_records_->layer(gidx, active_sequence_batch_);
            if (active_sequence_batch_ == 1) { records = records.single_row_prefix(width); }
            const float scale = static_cast<float>(
                1.0 / std::sqrt(static_cast<double>(config_.gdn->linear_key_head_dim)));
            if (verification_tree_ != nullptr) {
                ops::gated_delta_net_replay_record(
                    q_batch, k_batch, v_batch, g_batch, beta_batch, scale, recurrent_states, valid,
                    *active_linear_state_source_slots_, *verification_tree_, records.key,
                    records.value, records.gate, out_batch, s,
                    execution_schedule_.gdn_tree_closed_form ? ops::GdnTreeRecordRoute::ClosedForm
                                                             : ops::GdnTreeRecordRoute::Walk);
            } else {
                ops::gated_delta_net_replay_record(q_batch, k_batch, v_batch, g_batch, beta_batch,
                                                   scale, recurrent_states, valid,
                                                   *active_linear_state_source_slots_, records.key,
                                                   records.value, records.gate, out_batch, s);
            }
        } else {
            ops::gated_delta_net_batch_update(
                q_batch, k_batch, v_batch, g_batch, beta_batch,
                static_cast<float>(
                    1.0 / std::sqrt(static_cast<double>(config_.gdn->linear_key_head_dim))),
                /*normalize_qk=*/true, recurrent_states, *active_linear_state_source_slots_,
                *active_linear_state_destination_slots_, out_batch, s);
        }
    } else {
        Tensor recurrent_state_in =
            state_.recurrent_slot(static_cast<std::uint32_t>(gidx), linear_state_source_slot_);
        Tensor recurrent_state_out =
            state_.recurrent_slot(static_cast<std::uint32_t>(gidx), linear_state_destination_slot_);
        const float scale =
            static_cast<float>(1.0 / std::sqrt(static_cast<double>(config_.gdn->linear_key_head_dim)));
        if (pair_column_ > 0) {
            // QK-02: the recurrence to the tap publishes its state in the tap's slot, and the rest starts from it:
            // each call's chunk grid starts at its first column, as in two passes cut at the tap, so both states
            // are the cut's for the same inputs.
            const std::int32_t a = pair_column_, b = T - pair_column_;
            Tensor recurrent_state_tap =
                state_.recurrent_slot(static_cast<std::uint32_t>(gidx), prefill_pair_slot_);
            Tensor o_a = o.slice(2, 0, a), o_b = o.slice(2, a, b);
            ops::gated_delta_net(q_recurrent.slice(2, 0, a), k_recurrent.slice(2, 0, a), vv.slice(2, 0, a),
                                 g.slice(1, 0, a), beta.slice(1, 0, a), scale, /*normalize_qk=*/true, work_,
                                 recurrent_state_in, recurrent_state_tap, o_a, ctx_.execution_view(),
                                 execution_schedule_.gdn_arithmetic);
            ops::gated_delta_net(q_recurrent.slice(2, a, b), k_recurrent.slice(2, a, b), vv.slice(2, a, b),
                                 g.slice(1, a, b), beta.slice(1, a, b), scale, /*normalize_qk=*/true, work_,
                                 recurrent_state_tap, recurrent_state_out, o_b, ctx_.execution_view(),
                                 execution_schedule_.gdn_arithmetic);
        } else {
            ops::gated_delta_net(q_recurrent, k_recurrent, vv, g, beta, scale, /*normalize_qk=*/true, work_,
                                 recurrent_state_in, recurrent_state_out, o, ctx_.execution_view(),
                                 execution_schedule_.gdn_arithmetic);
        }
    }

    const std::int32_t value_head_dim = dimension(config_.gdn->linear_value_head_dim);
    const std::int32_t value_heads    = dimension(config_.gdn->linear_num_value_heads);
    if (value_head_dim == 128 && p.output.weight.k == value_head_dim * value_heads &&
        encoded_output_projection(p.output, p.lora_output.has_value(), ph, layer, T)) {
        // q8-dual-int8 (RX-693): the gated norm writes the output projection's int8 planes (the bits of
        // gated_rmsnorm then q8-dual-int8's encoding; no BF16 plane, no encoding launch), and the projection adds into the
        // residual.
        const ops::LinearRoutes routes = execution_schedule_.prompt_output_routes;
        Tensor encoded = work_.alloc(
            DType::I32, {static_cast<std::int32_t>(ops::linear_q8_encoded_bytes(p.output.weight, T, routes) / 4)});
        Tensor o_rows = o.view({value_head_dim, value_heads * T}), z_rows = z.view({value_head_dim, value_heads * T});
        ops::gated_rmsnorm_q8_encoded(o_rows, p.norm, z_rows, ops::RmsGate::Silu, config_.rms_norm_eps, p.output.weight,
                                      routes, encoded, s);
        ops::linear_add_q8_encoded(encoded, p.output.weight, x, routes, s);
        return;
    }
    Tensor on = workspace::gdn_normalized_output(work_, config_, T)
                    .view({dimension(config_.gdn->linear_value_head_dim),
                           dimension(config_.gdn->linear_num_value_heads), T});
    ops::gated_rmsnorm(o, p.norm, z, config_.rms_norm_eps, on, ctx_.execution_view());

    if (output_columns_ > 0) { // YC-01: only the last columns' output is read past this layer
        Tensor columns     = x.slice(1, T - output_columns_, output_columns_);
        const Tensor input = on.view({dimension(config_.gdn->value_width()), T}).slice(1, T - output_columns_, output_columns_);
        const auto out_lora = gdn_output_lora(p, input, work_, s);
        add_output_projection(input, p.output.weight, columns, residual_projection_policy(p.output, false),
                              ph == Phase::Prefill ? execution_schedule_.prompt_output_routes : ops::LinearRoutes::Exact, out_lora ? &*out_lora : nullptr, layer);
        return;
    }
    const Tensor input  = on.view({dimension(config_.gdn->value_width()), T});
    const auto out_lora = gdn_output_lora(p, input, work_, s);
    add_output_projection(input, p.output.weight, x,
                          residual_projection_policy(
                              p.output, wide_residual_verification(ph, row_width(T), row_width(T))),
                          ph == Phase::Verify ? execution_schedule_.residual_decode_routes(T, false)
                                              : execution_schedule_.prompt_output_routes,
                          out_lora ? &*out_lora : nullptr, layer);
}

ops::SparseMoeHints TextContext::next_projection_hints(int layer) const {
    const auto next = static_cast<std::size_t>(layer) + 1;
    return next < parameters_.text.layers.size() ? parameters_.text.layers[next].projection_prefetch
                                                 : ops::SparseMoeHints{};
}

void TextContext::mlp_tail(const BlockParameters& weights, Tensor& x, Phase ph,
                           const ops::SparseMoeHints& hints, std::size_t layer) {
    // --ablate: a cut MLP lane writes as an uncut one, then loses the direction's component of what it added.
    const ops::DirectionCut cut = lane_cut(layer, models::AblateParameters::Lane::Mlp, x.ne[1]);
    if (!cut.active()) {
        mlp_write(weights, x, ph, hints, layer);
        return;
    }
    const Tensor before = snapshot_residual(x);
    mlp_write(weights, x, ph, hints, layer);
    ops::residual_delta_cut(before, cut, x, ctx_.stream);
}

void TextContext::mlp_write(const BlockParameters& weights, Tensor& x, Phase ph, const ops::SparseMoeHints& hints,
                            std::size_t layer) {
    const std::int32_t width = row_width(x.ne[1]);
    // The NVFP4 MLP's A4 residual rounds: the norm and both projections in three launches, the same bits.
    if (fused_dense_mlp(x, weights.post_attention_norm, config_.rms_norm_eps, weights.ffn, work_, ctx_.stream,
                        wide_residual_verification(ph, width, width))) {
        return;
    }
    Tensor h = workspace::post_mixer_hidden(work_, config_, x.ne[1]);
    ops::rmsnorm(x, weights.post_attention_norm, config_.rms_norm_eps, true, h, ctx_.stream);
    // An offloaded MoE layer: decode and verification rounds (graphed) take the fork and the
    // landings; a prefill chunk the route the Program chose for it (streamed, split).
    OffloadedMoeContext offloaded;
    if (std::holds_alternative<OffloadedMoeParameters>(weights.ffn)) {
        const TextParameters& text = phase_text(ph, x.ne[1]);
        offloaded.experts          = offloaded_experts_;
        offloaded.call             = ph == Phase::Verify ? OffloadedCall{.graphed = true} : offloaded_prefill_;
        offloaded.next             = layer + 1 < text.layers.size() ? &text.layers[layer + 1] : nullptr;
        // ZK-05: a trimmed last layer runs its window's last columns; the layer before it copies nothing ahead
        // into it (its guess would cover every column).
        if (ph == Phase::Prefill && trim_last_columns_ > 0) {
            if (layer + 1 == text.layers.size()) {
                offloaded.call.route_skipped = trim_route_skipped_;
            } else if (layer + 2 == text.layers.size() && x.ne[1] > trim_last_columns_) {
                offloaded.call.ahead_next = false;
            }
        }
        // A verification round's padding past each row's drafts routes no expert.
        if (ph == Phase::Verify && offloaded_experts_ != nullptr && active_valid_columns_ != nullptr && active_sequence_batch_ != 0 && width > 1) {
            offloaded.call.mask = {static_cast<const std::int32_t*>(active_valid_columns_->data), width};
        }
    }
    ffn(h, weights.ffn, x, hints, work_, ctx_.execution_view(), false,
        wide_residual_verification(ph, width, width), execution_schedule_.linear_routes,
        ph == Phase::Verify ? execution_schedule_.residual_decode_routes(x.ne[1], true) : ops::LinearRoutes::Exact,
        offloaded.experts != nullptr ? &offloaded : nullptr);
}

std::optional<ops::LoraLaneMask> TextContext::lora_columns(std::int32_t columns) const {
    if (!parameters_.model.options().dynamic_lora || ablate_cut_call_ == AblateCutCall::All) { return ops::LoraLaneMask{}; }
    if (ablate_cut_call_ == AblateCutCall::None) { return std::nullopt; }
    const Tensor& slots = active_kv_table_rows_ ? *active_kv_table_rows_ : io_.text_kv_table_row;
    return ops::LoraLaneMask{static_cast<const std::uint8_t*>(io_.ablate_lane_on.data), static_cast<const std::int32_t*>(slots.data), row_width(columns)};
}

void TextContext::embed_text(const Tensor& ids, Tensor& x, cudaStream_t stream) {
    ops::embedding(ids, *embed_, x, stream);
    const auto lanes      = lora_columns(x.ne[1]);
    EmbeddingLora adapted = lanes ? parameters_.embedding_lora : parameters_.always_embedding_lora;
    if (lanes) { adapted.lanes = *lanes; }
    add_embedding_lora(adapted, ids, x, work_, stream);
}

void TextContext::text_logits(const Tensor& hidden, const LinearParameters& head, Tensor& logits, cudaStream_t stream) {
    project(hidden, head, logits, work_, stream);
    const auto lanes = lora_columns(hidden.ne[1]);
    add_head_lora(parameters_.call_head_lora(lanes.has_value()), hidden, logits, work_, stream, lanes.value_or(ops::LoraLaneMask{}));
}

std::optional<BlockParameters> TextContext::call_operands(const BlockParameters& base, bool prefill,
                                                          std::int32_t columns) const {
    if (!parameters_.model.options().dynamic_lora || ablate_cut_call_ == AblateCutCall::All) { return std::nullopt; }
    if (prefill && ablate_cut_call_ == AblateCutCall::Lanes) {
        throw std::logic_error("a prompt pass under --dynamic-lora runs with the adapter or without it");
    }
    // Only the small operand descriptors are local to a call. Never change Model data or
    // bake a request decision into a captured graph.
    BlockParameters selected = base;
    if (ablate_cut_call_ == AblateCutCall::None) {
        set_always_lora(selected, base.always_lora ? *base.always_lora : AlwaysLora{});
        return selected;
    }
    const auto select = [&](std::optional<LoraSiteParameters>& site) {
        if (!site) { return; }
        const Tensor& slots = active_kv_table_rows_ ? *active_kv_table_rows_ : io_.text_kv_table_row;
        site->a.lanes = {static_cast<const std::uint8_t*>(io_.ablate_lane_on.data),
                         static_cast<const std::int32_t*>(slots.data), row_width(columns)};
    };
    std::visit([&](auto& mixer) {
        select(mixer.lora_input);
        select(mixer.lora_output);
    }, selected.mixer);
    if (auto* dense = std::get_if<DenseParameters>(&selected.ffn)) {
        select(dense->lora_gate_up);
        select(dense->lora_down);
    }
    auto* offloaded = std::get_if<OffloadedMoeParameters>(&selected.ffn);
    auto* resident  = std::get_if<ops::SparseMoeWeights>(&selected.ffn);
    if (ops::MoeLoraTerms* const mixture = offloaded ? &offloaded->lora : resident ? &resident->lora : nullptr; mixture && mixture->any()) {
        const Tensor& slots = active_kv_table_rows_ ? *active_kv_table_rows_ : io_.text_kv_table_row;
        mixture->lanes      = {static_cast<const std::uint8_t*>(io_.ablate_lane_on.data), static_cast<const std::int32_t*>(slots.data), row_width(columns)};
        mixture->input.lanes = mixture->product.lanes = mixture->lanes;
    }
    return selected;
}

// At a layer's start, behind the experts of the one before: this layer's output projection and the next one's input projection.
// Its own input projection was asked for a layer ago. The first 8 MiB of the next one lie in the expert kernels' own hint
// (SparseMoeHints) as well.
void TextContext::weights_ahead(const TextParameters& text, std::size_t layer) {
    std::vector<ops::L2Span> spans;
    std::visit([&](const auto& mixer) { ops::append_weight(spans, mixer.output.weight); }, text.layers[layer].mixer);
    if (layer + 1 < text.layers.size()) {
        std::visit([&](const auto& mixer) {
            if (const auto* single = std::get_if<LinearParameters>(&mixer.projection)) {
                ops::append_weight(spans, single->weight);
            } else {
                const auto& pair = std::get<ops::PairedProjectionWeights>(mixer.projection);
                ops::append_weight(spans, pair.first);
                ops::append_weight(spans, pair.second);
            }
        }, text.layers[layer + 1].mixer);
    }
    ahead_->ask(spans, ctx_.stream);
}

template <class Tap>
void TextContext::run_layers(Tensor& x, Phase ph, Tap& tap) {
    const bool prefill = ph == Phase::Prefill;
    const TextParameters& text = phase_text(ph, x.ne[1]);
    // --loop-adapter (docs/looped-qwen.md): the anchor the later passes enter from (the residual before the core's
    // first pass) and the previous pass's output their entry and mixers read, held through the layers.
    const LoopParameters* const loop = text.loop ? &*text.loop : nullptr;
    Tensor loop_anchor, loop_previous;
    // A narrow call's mixer products of the current pass, computed together at its entry, and the next mixer's rows.
    Tensor loop_mix_u, loop_mix_stats;
    std::int32_t loop_mix_next = 0;
    if (loop != nullptr) {
        loop_anchor   = workspace::matrix(work_, DType::BF16, dimension(config_.hidden_size), x.ne[1]);
        loop_previous = workspace::matrix(work_, DType::BF16, dimension(config_.hidden_size), x.ne[1]);
        if (loop->pass_mixer_rank != 0 && x.ne[1] <= kLoopMixTogetherColumns) {
            loop_mix_u     = work_.alloc(DType::FP32, {loop->pass_mixer_rank, x.ne[1]});
            loop_mix_stats = work_.alloc(DType::FP32, {x.ne[1]});
        }
    }
    const auto copy_residual = [&](Tensor& destination) {
        CUDA_CHECK(cudaMemcpyAsync(destination.data, x.data, x.bytes(), cudaMemcpyDeviceToDevice, ctx_.stream));
    };
    // The loop Ops sum a call of more than kLoopMixTogetherColumns columns in another order than a narrower one. A
    // verification call's width is its round's rows together, so it runs them in slices of at most that many
    // columns: each column's bytes are a narrow call's, whatever other requests share the round. A prompt call holds
    // one request (prefill groups stay off while the adapter loops) and keeps the wide products: its width is the
    // request's own, since without free-cache-resume (the reproducible route) taps and resume frontiers lie on the
    // prefill-chunk grid (ExecutionSchedule::grid_cache), so a resumed prompt's calls are its cold prefill's.
    const std::int32_t loop_slice = prefill ? x.ne[1] : std::min(x.ne[1], kLoopMixTogetherColumns);
    const auto each_loop_slice = [&](auto&& run) {
        if (loop_slice == x.ne[1]) {
            run(0, x.ne[1]);
            return;
        }
        for (std::int32_t first = 0; first < x.ne[1]; first += loop_slice) {
            run(first, std::min(loop_slice, x.ne[1] - first));
        }
    };
    // With a loop adapter the layers are the steps of the request's depth (io_.loop_depth; 0 the deepest): each runs a
    // visit's state with the visit's operands or a depth variant's.
    const LoopDepthParameters* const schedule = loop != nullptr ? &loop->depth(io_.loop_depth) : nullptr;
    const std::size_t steps = schedule != nullptr ? schedule->steps.size() : text.layers.size();
    for (std::size_t index = 0; index < steps; ++index) {
        const LoopStep* const step = schedule != nullptr ? &schedule->steps[index] : nullptr;
        const std::size_t layer    = step != nullptr ? step->visit : index;
        const auto& base = step != nullptr ? text.block(*step) : text.layers[layer];
        const std::optional<BlockParameters> selected = call_operands(base, prefill, x.ne[1]);
        const auto& block = selected ? *selected : base;
        const bool full            = config_.layer_types[layer] == MixerKind::FullAttention;
        const auto compact         = dimension(config_.compact_layer_indices[layer]);
        // YC-01 (prefill_impl decides the width): the last layer's mixer output projection and MLP over the last
        // trim_last_columns_ columns only.
        const std::int32_t kept = trim_last_columns_;
        const bool trim = prefill && kept > 0 && index + 1 == steps && x.ne[1] > kept;
        struct ResetColumns {
            std::int32_t& columns;
            ~ResetColumns() { columns = 0; }
        } reset_columns{output_columns_};
        if (trim) { output_columns_ = kept; }
        nvtx::ScopedRange layer_range(
            full ? (prefill ? nvtx::Name::PrefillLayerFull : nvtx::Name::VerifyLayerFull)
                 : (prefill ? nvtx::Name::PrefillLayerGdn : nvtx::Name::VerifyLayerGdn),
            full ? nvtx::Category::Attention : nvtx::Category::Gdn, layer);
        try {
            if (layer < layer_ready_.size()) {
                CUDA_CHECK(cudaStreamWaitEvent(ctx_.stream, layer_ready_[layer], 0));
            }
            if (ahead_ && !prefill && step == nullptr) { weights_ahead(text, layer); }
            if (step != nullptr && step->ops.acts()) {
                const LoopVisitParameters& visit = step->ops;
                if (visit.anchor) { copy_residual(loop_anchor); }
                if (visit.entry) {
                    // The previous pass ends here: its output enters the next pass from the anchor.
                    copy_residual(loop_previous);
                    const LoopEntryParameters& entry = *visit.entry;
                    each_loop_slice([&](std::int32_t first, std::int32_t columns) {
                        auto scope         = work_.scope();
                        const Tensor anchor   = loop_anchor.slice(1, first, columns);
                        const Tensor previous = loop_previous.slice(1, first, columns);
                        Tensor out            = x.slice(1, first, columns);
                        ops::loop_entry(anchor, previous, entry.state_norm, entry.anchor_norm, entry.down, entry.up,
                                        entry.state_gate, entry.mix_gate, out, work_, ctx_.stream);
                    });
                    if (loop_mix_u.data != nullptr) {
                        ops::loop_mix_project(loop_previous, visit.pass_mixers, loop_mix_u, loop_mix_stats,
                                              ctx_.stream);
                        loop_mix_next = 0;
                    }
                }
                if (visit.mixer) {
                    const LoopMixerParameters& mixer = *visit.mixer;
                    if (loop_mix_u.data != nullptr) {
                        ops::loop_mix_apply(x, loop_mix_u, loop_mix_next, mixer.up, mixer.kappa, mixer.gamma,
                                            ctx_.stream);
                        loop_mix_next += mixer.down.ne[1];
                    } else {
                        // A prompt chunk past the narrow width, or a verification call's slices (loop_mix writes
                        // the bytes loop_mix_apply lands from a narrow product).
                        each_loop_slice([&](std::int32_t first, std::int32_t columns) {
                            auto scope            = work_.scope();
                            Tensor out            = x.slice(1, first, columns);
                            const Tensor previous = loop_previous.slice(1, first, columns);
                            ops::loop_mix(out, previous, mixer.norm, mixer.down, mixer.up, mixer.kappa, mixer.gamma,
                                          work_, ctx_.stream);
                        });
                    }
                }
            }
            if (trim && untrimmed_probe_.data != nullptr) {
                // --dynamic-ablation: the gate probes this trimmed last layer. The layer runs
                // whole over a copy of its input first (the probe reads it there: the untrimmed call's bits, as
                // CausalScoring's), then trimmed over x (the bits a run without the probe has). Its attention stores
                // every column's K and V both times, the same bytes (ZC-01); a GDN layer would advance its state twice.
                if (!full) { throw std::logic_error("the gate probes a trimmed last layer that is not attention"); }
                Tensor& whole = untrimmed_probe_;
                if (whole.ne[0] != x.ne[0] || whole.ne[1] != x.ne[1] || whole.dtype != x.dtype) {
                    throw std::logic_error("the untrimmed probe copy does not match the prefill window");
                }
                CUDA_CHECK(cudaMemcpyAsync(whole.data, x.data, 2ULL * static_cast<std::size_t>(x.ne[0] * x.ne[1]),
                                           cudaMemcpyDeviceToDevice, ctx_.stream));
                const std::int32_t trimmed = output_columns_;
                output_columns_            = 0;
                {
                    auto scope = work_.scope();
                    attn_mix(block, whole, compact, ph, layer);
                }
                output_columns_ = trimmed;
                {
                    auto scope = work_.scope();
                    mlp_tail(block, whole, ph, next_projection_hints(static_cast<int>(layer)), layer);
                }
            }
            {
                nvtx::ScopedRange mixer_range(
                    full ? (prefill ? nvtx::Name::PrefillAttention : nvtx::Name::VerifyAttention)
                         : (prefill ? nvtx::Name::PrefillGdn : nvtx::Name::VerifyGdn),
                    full ? nvtx::Category::Attention : nvtx::Category::Gdn, layer);
                auto scope = work_.scope();
                if (full) {
                    attn_mix(block, x, compact, ph, layer);
                } else {
                    gdn_mix(block, x, compact, ph, layer);
                }
                output_columns_ = 0;
            }
            {
                nvtx::ScopedRange range(prefill ? nvtx::Name::PrefillPostMixer
                                                : nvtx::Name::VerifyPostMixer,
                                        nvtx::Category::PostMixer, layer);
                auto scope = work_.scope();
                if (trim) {
                    Tensor columns = x.slice(1, x.ne[1] - kept, kept);
                    // Reset however mlp_tail leaves (a recovered exception too): a later prefill on this context
                    // must not route with this window's skip.
                    ResetColumns reset_skipped{trim_route_skipped_};
                    trim_route_skipped_ = x.ne[1] - kept;
                    mlp_tail(block, columns, ph, next_projection_hints(static_cast<int>(layer)), layer);
                } else {
                    mlp_tail(block, x, ph, next_projection_hints(static_cast<int>(layer)), layer);
                }
            }
            if (step != nullptr && step->ops.contrast) {
                // LoopCD-Hidden: the last pass's output pushed away from the previous pass's, by each lane's weight.
                const Tensor& rows =
                    active_kv_table_rows_ != nullptr ? *active_kv_table_rows_ : io_.text_kv_table_row;
                const ops::LoopLaneOmega omega{
                    .lane_omega = io_.loop_lane_omega, .rows = rows, .row_width = row_width(x.ne[1])};
                ops::loop_cd_hidden(x, loop_previous, omega, true, ctx_.stream);
            }
            if constexpr (Tap::enabled) {
                tap.capture_layer(static_cast<int>(step != nullptr ? step->tap : layer),
                                  trim && untrimmed_probe_.data != nullptr ? untrimmed_probe_ : x, ctx_.stream);
            }
        } catch (const std::exception&) {
            runtime::rethrow_with_context("text/layers/" + std::to_string(layer) + (prefill ? " prefill" : " verify") +
                                          " columns=" + std::to_string(x.ne[1]) + ": ");
        }
    }
    if (ahead_) { ahead_->join(ctx_.stream); }
    // Later passes are stream-ordered behind this one.
    layer_ready_ = {};
}

void enqueue_prompt_readout(PromptReadoutSlot& slot, const Tensor& logits, std::int32_t public_tokens,
                            WorkspaceArena& work, cudaStream_t stream) {
    if (slot.host == nullptr || slot.count == 0 || slot.count > kMaximumReadoutTokens || slot.enqueued) {
        throw std::logic_error("enqueue_prompt_readout: the slot is not armed");
    }
    const auto count = static_cast<std::int32_t>(slot.count);
    auto scope       = work.scope();
    Tensor ids         = work.alloc(DType::I32, {count, 1});
    Tensor logprobs    = work.alloc(DType::FP32, {count, 1});
    Tensor top_id      = work.alloc(DType::I32, {1, 1});
    Tensor top_logprob = work.alloc(DType::FP32, {1, 1});
    PromptReadoutHost& host = *slot.host;
    upload_pinned(ids.data, host.ids, ids.bytes(), stream);
    ops::target_logprobs(logits, ids, public_tokens, logprobs, stream);
    ops::top_logprobs(logits, public_tokens, top_id, top_logprob, stream);
    const std::array<PinnedResult, 3> results{PinnedResult{host.logprobs, logprobs.data, logprobs.bytes()},
                                              PinnedResult{&host.top_token, top_id.data, sizeof(TokenId)},
                                              PinnedResult{&host.top_logprob, top_logprob.data, sizeof(float)}};
    store_pinned_group(results, stream);
    slot.enqueued = true;
}

namespace {

// YC-01's width: the trimmed columns keep the activation precision and route family the wide call gives them. At
// twenty columns every dense projection here takes its prompt route: a 16-bit one its multi-column route; an NVFP4
// one under AllowA8 runs 16-bit at every width, under AllowA4 (the NVIDIA NVFP4 27B's MLP) its 4-bit route (from 8
// columns in linear_add, 5 in linear_swiglu); a row-scaled FP8 one under AllowA8 (the official NVFP4 27B keeps its
// last layer in FP8) its 8-bit route (from 20 columns at K = 17,408 and 17 at 6,144 in linear_add, 5 in
// linear_swiglu). The 4-bit codes use the artifact's fixed divisor and the 8-bit ones a per-token scale, so a
// column's codes are those of the wide call. One column, the first version, ran the decode routes at 16 bits: the
// official artifact's readouts then moved 0.209 logprob from CausalScoring's (the readout real test allows 0.2).
// Residual-term profiles keep the wide call (width 0). Twenty columns cost 20/1024 of one layer's tail.
constexpr std::int32_t kTrimColumns = 20;

bool sixteen_bit_at_every_width(ops::LinearPolicy policy) {
    return !ops::allows_a8(policy) && !ops::allows_residual(policy);
}

// Whether the projection keeps its prompt route's precision at kTrimColumns columns.
bool trims_at_prompt_precision(const ops::SingleProjectionWeight& projection) {
    if (sixteen_bit_at_every_width(projection.policy)) { return true; }
    const QType format = projection.weight.qtype;
    if (format == QType::NVFP4) {
        return projection.policy == ops::LinearPolicy::AllowA8 || projection.policy == ops::LinearPolicy::AllowA4;
    }
    return is_fp8_row(format) && projection.policy == ops::LinearPolicy::AllowA8;
}

// The last columns a prefill call of `columns` columns runs its last layer's tail over (0: every column).
// `router_mma`: the offloaded experts' router takes its MMA form from kRouterMmaMinColumns columns.
std::int32_t trim_columns(const BlockParameters& block, std::int32_t columns, bool router_mma) {
    const auto* attention = std::get_if<AttentionParameters>(&block.mixer);
    const auto* gdn       = std::get_if<GdnParameters>(&block.mixer);
    const LinearParameters* output = attention != nullptr ? &attention->output : gdn != nullptr ? &gdn->output : nullptr;
    if (output == nullptr || !trims_at_prompt_precision(*output)) { return 0; }
    if (const auto* dense = std::get_if<DenseParameters>(&block.ffn)) {
        return trims_at_prompt_precision(dense->gate_up) && trims_at_prompt_precision(dense->down) ? kTrimColumns : 0;
    }
    if (const auto* moe = std::get_if<ops::SparseMoeWeights>(&block.ffn)) {
        return sixteen_bit_at_every_width(moe->policy) ? kTrimColumns : 0;
    }
    if (const auto* offloaded = std::get_if<OffloadedMoeParameters>(&block.ffn)) {
        // ZK-05 (the 122B): the offloaded MoE over the kept columns too. The router keeps its form (its MMA form
        // needs kRouterMmaMinColumns columns, so a call that takes it keeps that many), and a dense shared expert its
        // prompt precision. The routed experts act column by column, but a kept column's bits follow its expert's
        // column count where a wide route takes A4 terms (expert-a4-residual): the first token can change on the
        // default route, as e4d12e67's trim on Flash-Next could; the reproducible route's experts are exact at
        // every width.
        if (offloaded->shared &&
            !(trims_at_prompt_precision(offloaded->shared->gate_up) && trims_at_prompt_precision(offloaded->shared->down))) {
            return 0;
        }
        return router_mma && columns >= kRouterMmaMinColumns ? kRouterMmaMinColumns : kTrimColumns;
    }
    return 0;
}

// Diagnostic for the layer-by-layer comparison of the lossless route with the publisher's code (IQS-2 G1,
// `python -m tools.quality.shadow.bisect`): with INFERNIX_LOSSLESS_DUMP_DIR set, every lossless prefill call
// writes the BF16 residual stream ([tokens][hidden], raw 16-bit values) after the embedding
// (chunkC_embed.bin), after each layer's mixer (chunkC_layerLL_mixer.bin) and after each layer
// (chunkC_layerLL_layer.bin), C counting the calls of the process, and a delta-net layer's intermediates
// (chunkC_layerLL_gdn_mixed, _z, _a, _b, _g_f32, _beta, _conv, _o, _on, _y).
struct ResidualDump {
    std::string directory;
    int chunk    = 0;
    int layer    = -1;
    cudaStream_t stream = nullptr;

    // The tensor's bytes as they lie ([tokens][channels], channel fastest); an FP32 tensor's name ends "_f32".
    void write(const std::string& name, const Tensor& x) const {
        CUDA_CHECK(cudaStreamSynchronize(stream));
        std::vector<char> host(x.bytes());
        CUDA_CHECK(cudaMemcpy(host.data(), x.data, host.size(), cudaMemcpyDeviceToHost));
        const std::string suffix = x.dtype == DType::FP32 ? "_f32" : "";
        std::ofstream out(directory + "/chunk" + std::to_string(chunk) + "_" + name + suffix + ".bin",
                          std::ios::binary);
        out.write(host.data(), static_cast<std::streamsize>(host.size()));
    }
    void tap(const char* tag, const Tensor& x) const {
        char name[40];
        std::snprintf(name, sizeof(name), "layer%02d_%s", layer, tag);
        write(name, x);
    }
};

int g_dump_chunks = 0;

} // namespace

void TextContext::run_lossless_layers(Tensor& x, const Tensor& rope_table, LosslessCache* cache) {
    cudaStream_t s = ctx_.stream;
    ResidualDump dump;
    if (const char* directory = std::getenv("INFERNIX_LOSSLESS_DUMP_DIR"); directory != nullptr && *directory != '\0') {
        dump.directory = directory;
        dump.chunk     = g_dump_chunks++;
        dump.stream    = s;
        dump.write("embed", x);
        set_lossless_residual_tap([&dump](const char* tag, const Tensor& t, cudaStream_t) { dump.tap(tag, t); });
    }
    struct ClearTap {
        bool active;
        ~ClearTap() {
            if (active) { set_lossless_residual_tap({}); }
        }
    } clear{!dump.directory.empty()};
    for (std::size_t layer = 0; layer < parameters_.text.layers.size(); ++layer) {
        dump.layer = static_cast<int>(layer);
        const bool full    = config_.layer_types[layer] == MixerKind::FullAttention;
        const auto compact = dimension(config_.compact_layer_indices[layer]);
        if (layer < layer_ready_.size()) { CUDA_CHECK(cudaStreamWaitEvent(s, layer_ready_[layer], 0)); }
        if (cache != nullptr) {
            if (full) {
                cache->kv = text_kv_layer(static_cast<std::uint32_t>(compact));
            } else {
                const LinearAttentionStateLayerView states = state_.layer_view(static_cast<std::uint32_t>(compact));
                cache->conv_states      = states.conv;
                cache->recurrent_states = states.recurrent;
            }
        }
        auto scope = work_.scope();
        try {
            lossless_layer(parameters_.text.layers[layer], config_, config_.layer_types[layer], rope_table, x, work_,
                           s, cache, execution_schedule_.lossless_design, offloaded_experts_,
                           &offloaded_prefill_);
        } catch (const std::exception&) {
            runtime::rethrow_with_context("text/layers/" + std::to_string(layer) +
                                          " lossless columns=" + std::to_string(x.ne[1]) + ": ");
        }
        if (!dump.directory.empty()) { dump.tap("layer", x); }
    }
    layer_ready_ = {};
}

template <class Tap>
PrefillChunkResult
TextContext::prefill_impl(std::span<const int> ids, const TextPrefill* text_prefill,
                          const MultimodalPrefill* multimodal, Tap& tap, bool finalize_at_end) {
    runtime::ExecutionTimingRecorder timing;
    if (ids.empty()) { throw std::invalid_argument("TextContext::prefill requires tokens"); }
    if (ids.size() > static_cast<std::size_t>(std::numeric_limits<std::int32_t>::max())) {
        throw std::overflow_error("TextContext::prefill token count exceeds int32");
    }
    cudaStream_t s           = ctx_.stream;
    const int T              = static_cast<int>(ids.size());
    const int chunk          = static_cast<int>(prefill_chunk_);
    const std::uint32_t base = text_kv_base_;

    if (text_prefill != nullptr) {
        if (multimodal != nullptr || base != text_prefill->begin ||
            text_prefill->token_ids.size() < static_cast<std::size_t>(base) + ids.size()) {
            throw std::invalid_argument("text prefill chunk does not match its full prompt");
        }
    }
    if (multimodal != nullptr) {
        if (base != multimodal->begin ||
            multimodal->token_ids.size() < static_cast<std::size_t>(base) + ids.size()) {
            throw std::invalid_argument("multimodal prefill suffix does not match its cache base");
        }
        if (multimodal->positions.size() != 3 * multimodal->token_ids.size()) {
            throw std::invalid_argument("multimodal positions must have shape [3,T]");
        }
        if (multimodal->vision == nullptr) {
            throw std::invalid_argument("multimodal prefill requires a Vision session");
        }
        rope_delta_ = multimodal->rope_delta;
    } else if (text_kv_base_ == 0) {
        rope_delta_ = 0;
    }
    ops::set_i32_scalar(io_.rope_delta, rope_delta_, s);

    // Prefix-append prefill continues an existing cache: positions are absolute (start at the
    // resident length) and KV/GDN state is not reset. For a reset prefill base == 0.
    if (static_cast<std::uint64_t>(base) + static_cast<std::uint64_t>(T) >
        static_cast<std::uint64_t>(std::numeric_limits<std::int32_t>::max())) {
        throw std::overflow_error("TextContext::prefill absolute position exceeds int32");
    }
    const int base_i = static_cast<int>(base);

    const std::int64_t base64    = static_cast<std::int64_t>(base);
    const std::int64_t split_abs = prefill_split_frontier_;
    const bool has_split = split_abs > base64 && split_abs <= base64 + static_cast<std::int64_t>(T);
    const int split_rel  = has_split ? static_cast<int>(split_abs - base64) : -1;
    // QK-02 (set_prefill_pair_tap): the tap's column inside the call's one window, 0 without a pair.
    const std::int64_t pair_abs = prefill_pair_frontier_;
    const int pair_rel = pair_abs > base64 && pair_abs < base64 + static_cast<std::int64_t>(T)
                             ? static_cast<int>(pair_abs - base64)
                             : 0;
    if (pair_abs >= 0 && (pair_rel == 0 || prefill_pair_slot_ < 0 || has_split || T > chunk ||
                          multimodal != nullptr || execution_schedule_.lossless)) {
        throw std::logic_error("a pair window needs one text window holding its tap, a tap slot, no split and no "
                               "lossless route");
    }
    const bool prepare_mtp_prompt = mtp_enabled() && io_.mtp.has_value();
    if (prepare_mtp_prompt &&
        !within_plan(mtp_proposal_extent_ <= static_cast<std::uint32_t>(io_.mtp->draft_tokens.ne[0]))) {
        throw PlanExceeded("MTP proposal extent exceeds the configured draft window");
    }
    int t0         = 0;
    bool probe_cut = false; // set_after_layers
    for (; t0 < T;) {
        int len = std::min(chunk, T - t0);
        if (split_rel > 0 && t0 < split_rel && t0 + len > split_rel) { len = split_rel - t0; }
        work_.reset();

        VisionChunk vision_chunk;
        const std::uint32_t prompt_t0 = base + static_cast<std::uint32_t>(t0);
        if (multimodal != nullptr) {
            if (multimodal->vision == nullptr) {
                throw std::logic_error("multimodal prefill has no Vision session");
            }
            vision_chunk =
                multimodal->vision->prepare_chunk(prompt_t0, static_cast<std::uint32_t>(len));
            len = vision_chunk.length;
        }
        // Vision has its own interval. The Program-owned pair measures this text chunk,
        // including MTP alignment or the draft feature consumer submitted below.
        if (prefill_gpu_timer_) { prefill_gpu_timer_->start(); }
        const bool is_last = finalize_at_end && (t0 + len == T);
        nvtx::ScopedRange chunk_range(nvtx::Name::PrefillChunk, nvtx::Category::Prefill,
                                      static_cast<std::uint64_t>(len));

        {
            std::vector<std::int32_t> local_scatter_indices;
            std::int32_t visual_begin = 0;
            if (vision_chunk.control != nullptr) {
                const auto scatter =
                    std::span<const std::int32_t>(vision_chunk.control->scatter_indices);
                const auto first = static_cast<std::int32_t>(prompt_t0);
                const auto begin = std::lower_bound(scatter.begin(), scatter.end(), first);
                const auto end   = std::lower_bound(begin, scatter.end(), first + len);
                const auto count = static_cast<std::int32_t>(end - begin);
                visual_begin     = static_cast<std::int32_t>(begin - scatter.begin());
                local_scatter_indices.resize(static_cast<std::size_t>(count));
                for (std::int32_t i = 0; i < count; ++i) {
                    local_scatter_indices[static_cast<std::size_t>(i)] = begin[i] - first;
                }
            }

            const std::int32_t rope_axes = multimodal != nullptr ? 3 : (rope_delta_ != 0 ? 1 : 0);
            const auto roots             = workspace::text_prefill_roots(
                work_, config_, len, rope_axes,
                static_cast<std::int32_t>(local_scatter_indices.size()));
            Tensor ids_device = roots.ids;
            copy_i32(ids.data() + t0, ids_device, s);

            Tensor positions = roots.positions;
            ops::fill_i32_positions(positions, base_i + t0, s);

            Tensor rope_positions = positions;
            std::vector<std::int32_t> rope_positions_host;
            if (multimodal != nullptr) {
                rope_positions = roots.rope_positions;
                rope_positions_host.resize(static_cast<std::size_t>(3) * len);
                const std::size_t prompt_tokens = multimodal->token_ids.size();
                for (int axis = 0; axis < 3; ++axis) {
                    const auto* src = multimodal->positions.data() +
                                      static_cast<std::size_t>(axis) * prompt_tokens + prompt_t0;
                    std::copy_n(src, len,
                                rope_positions_host.data() + static_cast<std::size_t>(axis) * len);
                }
                copy_i32(rope_positions_host.data(), rope_positions, s);
            } else if (rope_delta_ != 0) {
                rope_positions = roots.rope_positions;
                ops::offset_i32_positions(positions, io_.rope_delta, rope_positions, s);
            }
            ScopedPositions scoped_cache(active_cache_positions_, positions);
            ScopedPositions scoped_rope(active_rope_positions_, rope_positions);
            const auto visible = static_cast<std::uint32_t>(base_i + t0 + len);
            const ops::CausalAttentionExecutionEnvelope chunk_envelope =
                execution_schedule_.envelope(visible, visible);
            ScopedEnvelope scoped_envelope(active_causal_attention_envelope_, chunk_envelope);

            Tensor x = roots.residual;
            embed_text(ids_device, x, s);
            if (!local_scatter_indices.empty()) {
                Tensor indices_device = roots.scatter_indices;
                copy_i32(local_scatter_indices.data(), indices_device, s);
                Tensor embeddings = vision_chunk.embeddings.slice(
                    1, visual_begin, static_cast<std::int32_t>(local_scatter_indices.size()));
                ops::scatter(embeddings, indices_device, x, s);
            }
            Tensor xf;
            if (execution_schedule_.lossless) {
                if (multimodal != nullptr) { throw std::logic_error("the lossless route takes text prompts"); }
                const Tensor rope_table = lossless_rope_window(config_, rope_positions, work_, s);
                if (execution_schedule_.lossless_keys == 0) {
                    // The window form, one pass over the window (the planner requires the chunk to cover
                    // it): attention over its own keys, GDN and convolution from zero state.
                    if (base != 0 || len != T || prefill_hidden_.data == nullptr) {
                        throw std::logic_error("the lossless route scores a text window in one pass");
                    }
                    run_lossless_layers(x, rope_table, nullptr);
                } else {
                    // The cache form: the chunk continues the sequence from the lane's state slots.
                    Tensor slots = work_.alloc(DType::I32, {2});
                    Tensor source = slots.slice(0, 0, 1), destination = slots.slice(0, 1, 1);
                    ops::set_i32_scalar(source, linear_state_source_slot_, s);
                    ops::set_i32_scalar(destination, linear_state_destination_slot_, s);
                    const Tensor& rows =
                        active_kv_table_rows_ != nullptr ? *active_kv_table_rows_ : io_.text_kv_table_row;
                    LosslessCache cache{.positions         = &positions,
                                        .table_rows        = &rows,
                                        .source_slots      = &source,
                                        .destination_slots = &destination,
                                        .sequences         = 1,
                                        .max_keys          = base_i + t0 + len,
                                        .key_capacity      = execution_schedule_.lossless_keys};
                    run_lossless_layers(x, rope_table, &cache);
                }
                xf = prefill_hidden_.data != nullptr
                         ? matrix_window(prefill_hidden_, len)
                         : work_.alloc(DType::BF16, {dimension(config_.hidden_size), len});
                lossless_final_norm(x, *final_norm_, config_, xf, s);
            } else {
                // YC-01: past the last layer this window reads only its last column (the head, the continuation
                // hidden, a rewrite checkpoint), so the last layer's tail runs over its last trim_columns columns
                // (the narrowest width that keeps every projection's prompt precision), unless MTP prepares from
                // every column, the drafter taps the last layer, or no such width exists (trim_columns 0).
                const TextParameters& text = phase_text(Phase::Prefill, len);
                const int last_layer       = static_cast<int>(text.layers.size()) - 1;
                // A tap reading the last layer's every column (the drafter's) keeps it untrimmed; the
                // --dynamic-ablation gate's probe of it (any column, the first included) keeps the trim and runs the
                // layer untrimmed over a copy as well (below).
                bool every_column = false;
                bool probed       = false;
                if constexpr (requires { tap.probes(0, std::int32_t{}); }) {
                    every_column = tap.reads_every_column(last_layer);
                    probed       = tap.probes(last_layer, len);
                } else {
                    every_column = tap.reads_layer(last_layer);
                }
                std::int32_t kept = prefill_last_rows_only_ && !prepare_mtp_prompt && !every_column
                                        ? trim_columns(text.layers.back(), len,
                                                       offloaded_experts_ != nullptr && offloaded_experts_->router_mma)
                                        : 0;
                // A pair window also reads the final hidden at the column before its tap (the tap's continuation
                // hidden): the trimmed tail reaches back to it.
                if (kept > 0 && pair_rel > 0) { kept = std::max<std::int32_t>(kept, len - pair_rel + 1); }
                const bool trim_last       = kept > 0 && len > kept;
                // The gate probing the trimmed last layer: the layer also runs untrimmed over a copy (run_layers), so
                // the probe has CausalScoring's bits and the pass a run's without the probe (the trimmed tail's bits
                // depend on its width, inside its kept columns too).
                untrimmed_probe_ = {};
                if constexpr (requires { tap.untrimmed; }) {
                    if (trim_last && probed) {
                        if (tap.untrimmed.data == nullptr || tap.untrimmed.ne[1] < len) {
                            throw std::logic_error("the gate probes the last layer without its untrimmed copy");
                        }
                        untrimmed_probe_ = tap.untrimmed.slice(1, 0, len);
                    }
                    // capture_layer's guard (a trimmed last layer the gate does not read)
                    const bool trimmed_read = trim_last && untrimmed_probe_.data == nullptr;
                    tap.trimmed_layer       = trimmed_read ? last_layer : -1;
                    tap.trimmed_first       = trimmed_read ? len - kept : 0;
                }
                struct ResetProbe {
                    Tensor& probe;
                    ~ResetProbe() { probe = {}; }
                } reset_probe{untrimmed_probe_};
                if constexpr (Tap::enabled) { tap.begin(x); }
                if constexpr (requires { tap.begin_window(std::int64_t{}, 0); }) { tap.begin_window(base64 + t0, len); }
                trim_last_columns_ = trim_last ? kept : 0;
                pair_column_       = pair_rel;
                try {
                    run_layers(x, Phase::Prefill, tap);
                } catch (...) {
                    trim_last_columns_ = 0;
                    pair_column_       = 0;
                    throw;
                }
                trim_last_columns_ = 0;
                pair_column_       = 0;
                if constexpr (requires { tap.capture_positions(positions, s); }) {
                    tap.capture_positions(positions, s);
                }
                // --dynamic-ablation: the gate reads the probe now; a cut ends the pass (set_after_layers).
                probe_cut = after_layers_ != nullptr && *after_layers_ && (*after_layers_)();

                xf = prefill_hidden_.data != nullptr
                         ? matrix_window(prefill_hidden_, len)
                         : work_.alloc(DType::BF16, {dimension(config_.hidden_size), len});
                if (trim_last) {
                    Tensor column = xf.slice(1, len - 1, 1);
                    ops::rmsnorm(x.slice(1, len - 1, 1), *final_norm_, config_.rms_norm_eps, true, column, s);
                } else {
                    ops::rmsnorm(x, *final_norm_, config_.rms_norm_eps, true, xf, s);
                }
                if (pair_rel > 0) { // the tap's continuation hidden, as a pass ending at the tap writes it
                    Tensor tap_hidden = state_images_.continuation_hidden_slot(prefill_pair_slot_);
                    if (trim_last) {
                        ops::rmsnorm(x.slice(1, pair_rel - 1, 1), *final_norm_, config_.rms_norm_eps, true, tap_hidden,
                                     s);
                    } else {
                        const Tensor column = xf.slice(1, pair_rel - 1, 1);
                        CUDA_CHECK(cudaMemcpyAsync(tap_hidden.data, column.data, column.bytes(),
                                                   cudaMemcpyDeviceToDevice, s));
                    }
                }
            }
            // Offloaded experts: the pass's routes reach the host for the cache update the Program
            // applies after the pass's synchronization (ProgramOffload::end_prefill_pass).
            if (offloaded_experts_ != nullptr && offloaded_experts_->engine != nullptr) {
                offloaded_experts_->engine->enqueue_route_download(s, len);
            }

            if (is_last && !probe_cut) {
                Tensor last_xf = xf.slice(1, len - 1, 1);
                Tensor logits  = matrix_window(io_.logits, 1);
                if (execution_schedule_.lossless) {
                    lossless_head(last_xf, lm_head_->weight, logits, work_, s); // correctly rounded logits
                } else {
                    text_logits(last_xf, *lm_head_, logits, s);
                }
                // A prompt readout reduces these logits before the mask below writes them.
                if (prompt_readout_ != nullptr) {
                    enqueue_prompt_readout(*prompt_readout_, logits,
                                           dimension(parameters_.model.resources().public_token_count), work_, s);
                }
                // Set io_.pos to the bonus token's absolute position (base + T) before picking so
                // the sampler RNG is keyed by it (prefill purpose keeps it distinct from the first
                // decode step, which reuses the same io_.pos).
                ops::set_i32_scalar(io_.pos, base_i + T, s);
                ops::set_i32_scalar(io_.rope_pos, base_i + T + rope_delta_, s);
                // The sampling config's grammar mask, written while the pass's forward runs.
                if (before_first_sample_ != nullptr && *before_first_sample_) { (*before_first_sample_)(); }
                // A constrained request's first output token (descriptor column 0).
                qwen3_5::constrain_round_logits(
                    io_, logits, nullptr,
                    dimension(parameters_.model.resources().public_token_count), s);
                if (sampling_config_ != nullptr) {
                    ops::sample(logits, io_.token,
                                dimension(parameters_.model.resources().public_token_count),
                                sampling_config_, io_.pos, ops::kSamplePurposePrefill, work_, s);
                } else {
                    ops::argmax(logits, io_.token,
                                dimension(parameters_.model.resources().public_token_count), s);
                }
            }

            if (prepare_mtp_prompt && !probe_cut) {
                const std::uint32_t alignment_tokens =
                    multimodal != nullptr ? static_cast<std::uint32_t>(multimodal->token_ids.size())
                    : text_prefill != nullptr
                        ? static_cast<std::uint32_t>(text_prefill->token_ids.size())
                        : static_cast<std::uint32_t>(T);
                const std::uint32_t alignment_begin =
                    multimodal != nullptr || text_prefill != nullptr
                        ? prompt_t0
                        : static_cast<std::uint32_t>(t0);
                const qwen3_5::MtpAlignmentWindow mtp_window = qwen3_5::plan_mtp_alignment_window(
                    alignment_tokens, alignment_begin, static_cast<std::uint32_t>(len));
                const std::span<const int> alignment_ids =
                    multimodal != nullptr     ? multimodal->token_ids
                    : text_prefill != nullptr ? text_prefill->token_ids
                                              : ids;
                const int prompt_columns =
                    len - static_cast<int>(mtp_window.final_column_uses_generated_token);
                Tensor mtp_ids = work_.alloc(DType::I32, {len});
                if (prompt_columns != 0) {
                    Tensor prompt_mtp_ids = mtp_ids.slice(0, 0, prompt_columns);
                    copy_i32(alignment_ids.data() + mtp_window.shifted_embedding_begin,
                             prompt_mtp_ids, s);
                }
                if (mtp_window.final_column_uses_generated_token) {
                    Tensor generated_mtp_id = mtp_ids.slice(0, len - 1, 1);
                    CUDA_CHECK(cudaMemcpyAsync(generated_mtp_id.data, io_.token.data,
                                               sizeof(std::int32_t), cudaMemcpyDeviceToDevice, s));
                }

                Tensor mtp_input_embeddings;
                const Tensor* mtp_input_embeddings_ptr = nullptr;
                if (multimodal != nullptr) {
                    mtp_input_embeddings =
                        work_.alloc(DType::BF16, {dimension(config_.hidden_size), len});
                    ops::embedding(mtp_ids, *embed_, mtp_input_embeddings, s);
                    if (vision_chunk.control != nullptr) {
                        const qwen3_5::MtpVisualOverlap overlap = qwen3_5::shifted_visual_overlap(
                            vision_chunk.control->scatter_indices, alignment_tokens, mtp_window);
                        if (!overlap.empty()) {
                            Tensor shifted_indices = workspace::visual_scatter_indices(
                                work_, static_cast<std::int32_t>(overlap.size()));
                            qwen3_5::detail::scatter_shifted_visual_embeddings(
                                mtp_input_embeddings, vision_chunk.embeddings, overlap,
                                shifted_indices, s);
                        }
                    }
                    mtp_input_embeddings_ptr = &mtp_input_embeddings;
                }
                if (is_last && mtp_proposal_extent_ != 0) {
                    Tensor logits = qwen3_5::mtp_draft_logits(io_);
                    Tensor draft0 = io_.mtp->draft_tokens.slice(0, 0, 1);
                    mtp_prefill_chunk(mtp_ids, xf, mtp_input_embeddings_ptr, positions,
                                      rope_positions, chunk_envelope, true, &io_.mtp->ar_hidden,
                                      &logits, &draft0);

                    Tensor ar_position = io_.mtp->position.slice(0, 0, 1);
                    ops::set_i32_scalar(ar_position, base_i + T, s);
                    for (int i = 1; i < static_cast<int>(mtp_proposal_extent_); ++i) {
                        Tensor prev_token = io_.mtp->draft_tokens.slice(0, i - 1, 1);
                        Tensor next_token = io_.mtp->draft_tokens.slice(0, i, 1);
                        Tensor next_hidden =
                            work_.alloc(DType::BF16, {dimension(config_.hidden_size), 1});
                        const auto ar_visible = static_cast<std::uint32_t>(base_i + T + i);
                        const ops::CausalAttentionExecutionEnvelope ar_envelope{ar_visible,
                                                                                ar_visible};
                        mtp_forward_ar_step(prev_token, io_.mtp->ar_hidden, ar_position,
                                            ar_envelope, next_hidden, logits, next_token);
                        CUDA_CHECK(cudaMemcpyAsync(io_.mtp->ar_hidden.data, next_hidden.data,
                                                   io_.mtp->ar_hidden.bytes(),
                                                   cudaMemcpyDeviceToDevice, s));
                        ops::increment_i32_scalar(ar_position, s);
                    }
                } else {
                    mtp_prefill_chunk(mtp_ids, xf, mtp_input_embeddings_ptr, positions,
                                      rope_positions, chunk_envelope, false, nullptr, nullptr,
                                      nullptr);
                }
            }

            if (split_rel > 0 && t0 + len == split_rel && !probe_cut &&
                rewrite_checkpoint_hidden_output_ != nullptr) {
                require_tensor_shape(*rewrite_checkpoint_hidden_output_, DType::BF16,
                                     {dimension(config_.hidden_size), 1},
                                     "rewrite checkpoint hidden output");
                const Tensor checkpoint_hidden = xf.slice(1, len - 1, 1);
                CUDA_CHECK(cudaMemcpyAsync(rewrite_checkpoint_hidden_output_->data,
                                           checkpoint_hidden.data, checkpoint_hidden.bytes(),
                                           cudaMemcpyDeviceToDevice, s));
            }
        }

        if constexpr (!requires { tap.consume_prefill_columns(0, len); }) {
            // The exact KV window as the whole pass leaves it: its last kKVWindowRingTokens positions hold every row a
            // resume at the tap, a few tokens back, can read. With a drafter the copy below takes it.
            if (pair_rel > 0 && !probe_cut && state_images_.has_kv_window()) {
                state_images_.copy_fork_local(linear_state_destination_slot_, prefill_pair_slot_, s);
            }
        }
        if constexpr (requires { tap.consume_prefill_columns(0, len); }) {
            work_.reset();
            if (probe_cut) {
                // The cut request appends nothing: its drafter context restarts with it.
            } else if (pair_rel > 0) {
                // The drafter's local ring as the columns before the tap leave it goes to the tap's image before
                // the rest overwrite its oldest positions, and with it the KV window.
                tap.consume_prefill_columns(0, pair_rel);
                state_images_.copy_fork_local(linear_state_destination_slot_, prefill_pair_slot_, s);
                tap.consume_prefill_columns(pair_rel, len - pair_rel);
            } else {
                tap.consume_prefill_columns(0, len);
            }
        }

        t0 += len;
        break;
    }

    prefill_split_frontier_ = -1;
    prefill_pair_frontier_  = -1;
    prefill_pair_slot_      = -1;

    if (prefill_gpu_timer_) { prefill_gpu_timer_->record_stop(); }
    timing.begin_wait();
    ctx_.synchronize();
    timing.end_wait();
    if (prefill_gpu_timer_) {
        timing.include({.gpu_elapsed_ns = static_cast<std::uint64_t>(
                            static_cast<double>(prefill_gpu_timer_->elapsed_ms()) * 1.0e6 + 0.5)});
    }
    work_.reset();
    if (probe_cut) {
        return PrefillChunkResult{.processed_tokens = 0, .ablation_cut = true, .timing = timing.finish()};
    }
    return PrefillChunkResult{.processed_tokens = static_cast<std::uint32_t>(t0),
                              .finalized        = finalize_at_end && t0 == T,
                              .timing           = timing.finish()};
}

runtime::ExecutionTiming TextContext::prefill_group(std::span<const PrefillGroupLane> lanes, PrefillGroupRows& host,
                                                    const std::function<void()>* before_sample) {
    runtime::ExecutionTimingRecorder timing;
    const std::size_t N = lanes.size();
    if (N < 2 || N > kMaximumConcurrency || lanes[0].card != this) {
        throw std::logic_error("a prefill group is 2 to 8 lanes, the first of them this context");
    }
    if (execution_schedule_.lossless || mtp_enabled() || offloaded_experts_ != nullptr ||
        state_images_.has_kv_window()) {
        throw std::logic_error("a prefill group runs text passes without MTP, the lossless route, offloaded experts "
                               "or a KV window");
    }
    cudaStream_t s = ctx_.stream;
    // Each lane's columns of the call, and the bindings its mixers read (prefill_impl's, for its own pass).
    struct Window {
        std::int32_t column = 0, width = 0, base = 0, pair = 0;
        bool ends_at_split = false;
        Tensor positions, rope, features, feature_positions;
        ops::CausalAttentionExecutionEnvelope envelope{};
        DFlashFeatureSink sink;
        bool drafts = false;
    };
    std::array<Window, kMaximumConcurrency> windows{};
    std::int32_t T = 0, rows = 0;
    bool any_delta = false;
    for (std::size_t i = 0; i < N; ++i) {
        const PrefillGroupLane& lane = lanes[i];
        TextContext& c               = *lane.card;
        Window& w                    = windows[i];
        if (&c.ctx_ != &ctx_ || &c.work_ != &work_ || &c.prefill_hidden_ != &prefill_hidden_ || &c.io_ != &io_ ||
            lane.ids.empty() || c.execution_schedule_.lossless || c.mtp_enabled() || c.offloaded_experts_ != nullptr) {
            throw std::logic_error("a prefill group's lanes share one execution core, each with its tokens");
        }
        w.column = T;
        w.width  = static_cast<std::int32_t>(lane.ids.size());
        w.base   = static_cast<std::int32_t>(c.text_kv_base_);
        const std::int64_t base64 = c.text_kv_base_;
        if (w.width > static_cast<std::int32_t>(c.prefill_chunk_) ||
            base64 + w.width > static_cast<std::int64_t>(std::numeric_limits<std::int32_t>::max())) {
            throw std::logic_error("a prefill group's pass is one window of the prefill chunk");
        }
        // A split ends the pass (its rewrite checkpoint); a pair tap lies inside it (QK-02).
        if (c.prefill_split_frontier_ >= 0 && c.prefill_split_frontier_ != base64 + w.width) {
            throw std::logic_error("a prefill group's pass ends at its split");
        }
        w.ends_at_split = c.prefill_split_frontier_ >= 0;
        if (w.ends_at_split == lane.finalize) {
            throw std::logic_error("a prefill group's pass either ends its prompt or ends at its split");
        }
        if (c.prefill_pair_frontier_ >= 0) {
            if (c.prefill_pair_frontier_ <= base64 || c.prefill_pair_frontier_ >= base64 + w.width ||
                c.prefill_pair_slot_ < 0 || w.ends_at_split) {
                throw std::logic_error("a prefill group's pair window holds its tap and a tap slot");
            }
            w.pair = static_cast<std::int32_t>(c.prefill_pair_frontier_ - base64);
        }
        if (c.text_kv_base_ == 0) { c.rope_delta_ = 0; } // a text prompt from position 0 (prefill_impl)
        any_delta = any_delta || c.rope_delta_ != 0;
        T += w.width;
        rows += lane.finalize ? 1 : 0;
    }
    if (!within_plan(T <= prefill_hidden_.ne[1])) { throw PlanExceeded("a prefill group wider than the prefill hidden"); }
    // Every lane's bindings, released however the call ends.
    struct Bindings {
        std::span<const PrefillGroupLane> lanes;
        ~Bindings() {
            for (const PrefillGroupLane& lane : lanes) {
                TextContext& c                       = *lane.card;
                c.active_cache_positions_            = nullptr;
                c.active_rope_positions_             = nullptr;
                c.active_kv_table_rows_              = nullptr;
                c.active_causal_attention_envelope_  = nullptr;
                c.pair_column_                       = 0;
                c.trim_last_columns_                 = 0;
                c.output_columns_                    = 0;
                c.layer_ready_                       = {};
                c.prefill_split_frontier_            = -1;
                c.prefill_pair_frontier_             = -1;
                c.prefill_pair_slot_                 = -1;
            }
        }
    } bindings{lanes};

    if (prefill_gpu_timer_) { prefill_gpu_timer_->start(); }
    nvtx::ScopedRange chunk_range(nvtx::Name::PrefillChunk, nvtx::Category::Prefill, static_cast<std::uint64_t>(T));
    work_.reset();
    const auto roots = workspace::text_prefill_roots(work_, config_, T, any_delta ? 1 : 0, 0);
    Tensor ids       = roots.ids;
    Tensor positions = roots.positions;
    Tensor rope      = any_delta ? roots.rope_positions : roots.positions;
    Tensor x         = roots.residual;
    // Each lane's attention table row (the workspace plan holds them after the roots).
    Tensor kv_rows = work_.alloc(DType::I32, {static_cast<std::int32_t>(N)});
    upload_pinned(kv_rows.data, host.kv_table_rows.data(), sizeof(std::int32_t) * N, s);
    std::array<Tensor, kMaximumConcurrency> xs{}, lane_rows{};
    for (std::size_t i = 0; i < N; ++i) {
        const PrefillGroupLane& lane = lanes[i];
        TextContext& c               = *lane.card;
        Window& w                    = windows[i];
        lane_rows[i]                 = kv_rows.slice(0, static_cast<std::int32_t>(i), 1);
        Tensor lane_ids              = ids.slice(0, w.column, w.width);
        copy_i32(lane.ids.data(), lane_ids, s);
        w.positions = positions.slice(0, w.column, w.width);
        ops::fill_i32_positions(w.positions, w.base, s);
        w.rope = rope.slice(0, w.column, w.width);
        if (any_delta) { ops::fill_i32_positions(w.rope, w.base + c.rope_delta_, s); } // a text pass's positions + delta
        const auto visible = static_cast<std::uint32_t>(w.base + w.width);
        w.envelope         = execution_schedule_.envelope(visible, visible);
        c.active_cache_positions_           = &w.positions;
        c.active_rope_positions_            = &w.rope;
        c.active_kv_table_rows_             = &lane_rows[i];
        c.active_causal_attention_envelope_ = &w.envelope;
        c.trim_last_columns_                = 0;
        c.pair_column_                      = w.pair;
        xs[i]                               = x.slice(1, w.column, w.width);
        if (lane.sink != nullptr) {
            // The lane's capture into its own columns of the drafter's prefill planes.
            if (lane.sink->features == nullptr || lane.sink->positions == nullptr ||
                lane.sink->features->ne[1] < T || lane.sink->positions->ne[0] < T) {
                throw std::logic_error("a prefill group's drafter planes are narrower than the group");
            }
            w.features          = lane.sink->features->slice(1, w.column, w.width);
            w.feature_positions = lane.sink->positions->slice(0, w.column, w.width);
            w.sink              = *lane.sink;
            w.sink.features     = &w.features;
            w.sink.positions    = &w.feature_positions;
            w.drafts            = true;
            w.sink.begin(xs[i]);
        }
    }
    embed_text(ids, x, s);

    const TextParameters& text = parameters_.text;
    for (std::size_t layer = 0; layer < text.layers.size(); ++layer) {
        // The group's lanes share one cut call (prefill_text_group), so one set of operands.
        const std::optional<BlockParameters> selected = call_operands(text.layers[layer], true, T);
        const auto& block  = selected ? *selected : text.layers[layer];
        const bool full    = config_.layer_types[layer] == MixerKind::FullAttention;
        const auto compact = dimension(config_.compact_layer_indices[layer]);
        nvtx::ScopedRange layer_range(full ? nvtx::Name::PrefillLayerFull : nvtx::Name::PrefillLayerGdn,
                                      full ? nvtx::Category::Attention : nvtx::Category::Gdn, layer);
        try {
            for (std::size_t i = 0; i < N; ++i) {
                TextContext& c = *lanes[i].card;
                if (layer < c.layer_ready_.size()) { CUDA_CHECK(cudaStreamWaitEvent(s, c.layer_ready_[layer], 0)); }
                nvtx::ScopedRange mixer_range(full ? nvtx::Name::PrefillAttention : nvtx::Name::PrefillGdn,
                                              full ? nvtx::Category::Attention : nvtx::Category::Gdn, layer);
                auto scope = work_.scope();
                if (full) {
                    c.attn_mix(block, xs[i], compact, Phase::Prefill, layer);
                } else {
                    c.gdn_mix(block, xs[i], compact, Phase::Prefill, layer);
                }
                c.output_columns_ = 0;
            }
            {
                nvtx::ScopedRange range(nvtx::Name::PrefillPostMixer, nvtx::Category::PostMixer, layer);
                auto scope = work_.scope();
                mlp_tail(block, x, Phase::Prefill, next_projection_hints(static_cast<int>(layer)), layer);
            }
            for (std::size_t i = 0; i < N; ++i) {
                if (windows[i].drafts) { windows[i].sink.capture_layer(static_cast<int>(layer), xs[i], s); }
            }
        } catch (const std::exception&) {
            runtime::rethrow_with_context("text/layers/" + std::to_string(layer) + " prefill group of " +
                                          std::to_string(N) + " columns=" + std::to_string(T) + ": ");
        }
    }
    for (std::size_t i = 0; i < N; ++i) {
        lanes[i].card->layer_ready_ = {}; // later passes are stream-ordered behind this one
        if (windows[i].drafts) { windows[i].sink.capture_positions(windows[i].positions, s); }
    }

    Tensor xf = matrix_window(prefill_hidden_, T);
    ops::rmsnorm(x, *final_norm_, config_.rms_norm_eps, true, xf, s);
    const std::size_t column_bytes = 2ULL * static_cast<std::size_t>(config_.hidden_size);
    const auto column_of           = [&](std::int32_t column) {
        return static_cast<const std::byte*>(xf.data) + column_bytes * static_cast<std::size_t>(column);
    };
    for (std::size_t i = 0; i < N; ++i) {
        TextContext& c  = *lanes[i].card;
        const Window& w = windows[i];
        if (w.pair > 0) { // the tap's continuation hidden, as a pass ending at the tap writes it
            Tensor tap_hidden = state_images_.continuation_hidden_slot(c.prefill_pair_slot_);
            CUDA_CHECK(cudaMemcpyAsync(tap_hidden.data, column_of(w.column + w.pair - 1), column_bytes,
                                       cudaMemcpyDeviceToDevice, s));
        }
        if (w.ends_at_split && c.rewrite_checkpoint_hidden_output_ != nullptr) {
            require_tensor_shape(*c.rewrite_checkpoint_hidden_output_, DType::BF16, {dimension(config_.hidden_size), 1},
                                 "rewrite checkpoint hidden output");
            CUDA_CHECK(cudaMemcpyAsync(c.rewrite_checkpoint_hidden_output_->data, column_of(w.column + w.width - 1),
                                       column_bytes, cudaMemcpyDeviceToDevice, s));
        }
    }
    // One head over the finalizing lanes' last columns, then each row's constraints and sampler.
    if (rows > 0) {
        auto scope    = work_.scope();
        Tensor hidden = work_.alloc(DType::BF16, {dimension(config_.hidden_size), rows});
        std::int32_t row = 0;
        for (std::size_t i = 0; i < N; ++i) {
            if (!lanes[i].finalize) { continue; }
            CUDA_CHECK(cudaMemcpyAsync(static_cast<std::byte*>(hidden.data) + column_bytes * static_cast<std::size_t>(row),
                                       column_of(windows[i].column + windows[i].width - 1), column_bytes,
                                       cudaMemcpyDeviceToDevice, s));
            ++row;
        }
        Tensor logits = work_.alloc(io_.logits.dtype, {io_.logits.ne[0], rows});
        text_logits(hidden, *lm_head_, logits, s);
        // The sampling rows and constraint columns, written while the forward and head run.
        if (before_sample != nullptr && *before_sample) { (*before_sample)(); }
        const auto vocab = dimension(parameters_.model.resources().public_token_count);
        qwen3_5::constrain_round_logits(io_, logits, nullptr, vocab, s);
        Tensor configs = work_.alloc(DType::U8, {static_cast<std::int32_t>(sizeof(ops::SamplingConfig)) * rows});
        Tensor keys    = work_.alloc(DType::I32, {rows});
        Tensor tokens  = work_.alloc(DType::I32, {rows});
        const auto n   = static_cast<std::size_t>(rows);
        const std::array<PinnedUpload, 2> inputs{PinnedUpload{configs.data, host.configs.data(), sizeof(ops::SamplingConfig) * n},
                                                 PinnedUpload{keys.data, host.positions.data(), sizeof(std::int32_t) * n}};
        upload_pinned_group(inputs, s);
        ops::sample(logits, tokens, vocab, static_cast<const ops::SamplingConfig*>(configs.data), keys,
                    ops::kSamplePurposePrefill, work_, s);
        const PinnedResult sampled{host.tokens.data(), tokens.data, sizeof(TokenId) * n};
        store_pinned_group({&sampled, 1}, s);
    }
    // Each lane's drafter takes its columns (prefill_impl's consumer); the drafter's pinned ingress is one image, so a
    // lane's append waits for the one before it to have read it.
    bool consumed = false;
    for (std::size_t i = 0; i < N; ++i) {
        Window& w = windows[i];
        if (!w.drafts) { continue; }
        work_.reset();
        if (consumed) { ctx_.synchronize(); }
        consumed = true;
        if (w.pair > 0) {
            w.sink.consume_prefill_columns(0, w.pair);
            TextContext& c = *lanes[i].card;
            state_images_.copy_fork_local(c.linear_state_destination_slot_, c.prefill_pair_slot_, s);
            w.sink.consume_prefill_columns(w.pair, w.width - w.pair);
        } else {
            w.sink.consume_prefill_columns(0, w.width);
        }
    }

    if (prefill_gpu_timer_) { prefill_gpu_timer_->record_stop(); }
    timing.begin_wait();
    ctx_.synchronize();
    timing.end_wait();
    if (prefill_gpu_timer_) {
        timing.include({.gpu_elapsed_ns = static_cast<std::uint64_t>(
                            static_cast<double>(prefill_gpu_timer_->elapsed_ms()) * 1.0e6 + 0.5)});
    }
    work_.reset();
    return timing.finish();
}

PrefillChunkResult TextContext::prefill_chunk(std::span<const int> full_ids, std::uint32_t begin,
                                              std::uint32_t nominal_length, bool finalize_at_end) {
    if (begin >= full_ids.size() || nominal_length == 0 ||
        nominal_length > full_ids.size() - begin) {
        throw std::invalid_argument("text prefill chunk is outside the prompt");
    }
    const TextPrefill text_prefill{full_ids, begin};
    NullTap tap;
    return prefill_impl(full_ids.subspan(begin, nominal_length), &text_prefill, nullptr, tap,
                        finalize_at_end);
}

PrefillChunkResult TextContext::prefill_chunk(std::span<const int> full_ids, std::uint32_t begin,
                                              std::uint32_t nominal_length, bool finalize_at_end,
                                              DFlashFeatureSink& sink) {
    if (begin >= full_ids.size() || nominal_length == 0 ||
        nominal_length > full_ids.size() - begin) {
        throw std::invalid_argument("text prefill chunk is outside the prompt");
    }
    const TextPrefill text_prefill{full_ids, begin};
    return prefill_impl(full_ids.subspan(begin, nominal_length), &text_prefill, nullptr, sink,
                        finalize_at_end);
}

PrefillChunkResult TextContext::prefill_chunk(std::span<const int> full_ids, std::uint32_t begin,
                                              std::uint32_t nominal_length, bool finalize_at_end,
                                              HiddenStateSink& sink) {
    if (begin >= full_ids.size() || nominal_length == 0 ||
        nominal_length > full_ids.size() - begin) {
        throw std::invalid_argument("text prefill chunk is outside the prompt");
    }
    const TextPrefill text_prefill{full_ids, begin};
    return prefill_impl(full_ids.subspan(begin, nominal_length), &text_prefill, nullptr, sink,
                        finalize_at_end);
}

PrefillChunkResult TextContext::prefill_chunk(const qwen3_5::PreparedPromptData& input,
                                              std::uint32_t begin, std::uint32_t nominal_length,
                                              VisionPrefillSession& vision, bool finalize_at_end) {
    if (begin >= input.token_ids.size() || nominal_length == 0 ||
        nominal_length > input.token_ids.size() - begin) {
        throw std::invalid_argument("multimodal prefill chunk is outside the prompt");
    }
    const std::span<const int> tokens(input.token_ids);
    const MultimodalPrefill multimodal{tokens, input.positions, &vision, begin, input.rope_delta};
    NullTap tap;
    return prefill_impl(tokens.subspan(begin, nominal_length), nullptr, &multimodal, tap,
                        finalize_at_end);
}

PrefillChunkResult TextContext::prefill_chunk(const qwen3_5::PreparedPromptData& input,
                                              std::uint32_t begin, std::uint32_t nominal_length,
                                              VisionPrefillSession& vision, bool finalize_at_end,
                                              DFlashFeatureSink& sink) {
    if (begin >= input.token_ids.size() || nominal_length == 0 ||
        nominal_length > input.token_ids.size() - begin) {
        throw std::invalid_argument("multimodal prefill chunk is outside the prompt");
    }
    const std::span<const int> tokens(input.token_ids);
    const MultimodalPrefill multimodal{tokens, input.positions, &vision, begin, input.rope_delta};
    return prefill_impl(tokens.subspan(begin, nominal_length), nullptr, &multimodal, sink,
                        finalize_at_end);
}

PrefillChunkResult TextContext::prefill_chunk(std::span<const int> full_ids, std::uint32_t begin,
                                              std::uint32_t nominal_length, bool finalize_at_end,
                                              GateProbeTap& probe) {
    if (begin >= full_ids.size() || nominal_length == 0 || nominal_length > full_ids.size() - begin) {
        throw std::invalid_argument("text prefill chunk is outside the prompt");
    }
    const TextPrefill text_prefill{full_ids, begin};
    return prefill_impl(full_ids.subspan(begin, nominal_length), &text_prefill, nullptr, probe, finalize_at_end);
}

PrefillChunkResult TextContext::prefill_chunk(const qwen3_5::PreparedPromptData& input, std::uint32_t begin,
                                              std::uint32_t nominal_length, VisionPrefillSession& vision,
                                              bool finalize_at_end, GateProbeTap& probe) {
    if (begin >= input.token_ids.size() || nominal_length == 0 || nominal_length > input.token_ids.size() - begin) {
        throw std::invalid_argument("multimodal prefill chunk is outside the prompt");
    }
    const std::span<const int> tokens(input.token_ids);
    const MultimodalPrefill multimodal{tokens, input.positions, &vision, begin, input.rope_delta};
    return prefill_impl(tokens.subspan(begin, nominal_length), nullptr, &multimodal, probe, finalize_at_end);
}

} // namespace infernix::models::qwen3_5::execution
