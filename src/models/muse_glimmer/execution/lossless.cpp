// TextTrunk's --lossless route (docs/maintainer/lossless-route.md section 2c): every operation of Transformers'
// modeling_muse_glimmer.py correctly rounded, over the same lane state as the other routes, with V stored as its BF16 value.
// A position's keys and values are exact copies of what its own call computed, so nothing depends on how a sequence was cut.

#include "core/arena.h"
#include "core/device.h"
#include "infernix/ops/lossless_inkling2.h"
#include "infernix/ops/lossless_linear.h"
#include "infernix/ops/lossless_ops.h"
#include "infernix/ops/lossless_quantize.h"
#include "models/muse_glimmer/execution/lossless_kernels.h"
#include "models/muse_glimmer/execution/text_kernels.h"
#include "models/muse_glimmer/execution/trunk.h"

#include <algorithm>
#include <array>
#include <stdexcept>
#include <utility>

namespace infernix::models::muse_glimmer {
namespace {

constexpr int H = kTargetHiddenSize, I = kTargetIntermediate, D = kTargetHeadDim, V = kTargetVocabSize;
constexpr int Q = kTargetQueryHeads * D, KV = kTargetKvHeads * D, kPadded = 256;
constexpr std::size_t kAlignment = 256;

struct Scratch {
    std::size_t x, norm, branch;
    std::size_t query, key, value, gate, context, normed_key, padded_query, padded_out, rope, frequencies; // the attention's
    std::size_t up, down;                                                                                  // the MLP's
    std::size_t keys, values, attention, linear, linear_bytes, bytes;
};

Weight shape_of(QType type, QuantLayout layout, int n, int k) {
    Weight w;
    w.qtype             = type;
    w.layout            = layout;
    w.n                 = n;
    w.k                 = k;
    w.weight_multiplier = 1.F;
    return w;
}

std::size_t linear_bytes(int rows, bool eight_bit) {
    const auto matrix = [&](int n, int k) {
        return eight_bit ? shape_of(QType::Q8_G128_FP16, QuantLayout::RowSplit, n, k) : shape_of(QType::NVFP4, QuantLayout::BlockScaleK16M128x4, n, k);
    };
    const Weight from_hidden = matrix(2 * I, H), output = matrix(H, Q), down = matrix(H, I);
    const Weight head = eight_bit ? matrix(V, H) : shape_of(QType::NVFP4_MUL, QuantLayout::Rg16, V, H);
    const std::array<ops::LosslessProjection, 4> attention{{{&from_hidden, 0, Q, nullptr, 0},
                                                            {&from_hidden, Q, KV, nullptr, 0},
                                                            {&from_hidden, Q + KV, KV, nullptr, 0},
                                                            {&from_hidden, Q + 2 * KV, Q, nullptr, 0}}};
    const std::array<ops::LosslessProjection, 2> mlp{{{&from_hidden, 0, I, nullptr, 0}, {&from_hidden, I, I, nullptr, 0}}};
    return std::max({ops::lossless_linear_shared_workspace_bytes(attention, rows), ops::lossless_linear_shared_workspace_bytes(mlp, rows),
                     ops::lossless_linear_workspace_bytes(output, H, rows), ops::lossless_linear_workspace_bytes(down, H, rows),
                     ops::lossless_linear_workspace_bytes(head, V, rows)});
}

// `rows`: a call's, over all its lanes; `keys`: the most positions one lane's query sees; `lora`: the adapter's rank, or 0;
// `bf16_rows`: the most rows of BF16 logits, or 0.
Scratch layout(int rows, int keys, std::uint32_t lora, std::size_t bf16_rows, bool eight_bit) {
    std::size_t cursor = 0;
    const auto take    = [&](std::size_t bytes) {
        const std::size_t at = cursor;
        cursor               = (at + bytes + kAlignment - 1) / kAlignment * kAlignment;
        return at;
    };
    const auto columns = [&](int values) { return take(sizeof(std::uint16_t) * static_cast<std::size_t>(values) * rows); };
    Scratch s{};
    s.x      = columns(H);
    s.norm   = columns(H);
    s.branch = columns(H);
    const std::size_t shared = cursor;
    s.query        = columns(Q);
    s.key          = columns(KV);
    s.value        = columns(KV);
    s.gate         = columns(Q);
    s.context      = columns(Q);
    s.normed_key   = columns(KV);
    s.padded_query = columns(kTargetQueryHeads * kPadded);
    s.padded_out   = columns(kTargetQueryHeads * kPadded);
    const std::size_t attention_end = cursor;
    cursor = shared; // the MLP's rows lie over the attention's
    s.up   = columns(I);
    s.down = columns(I);
    cursor = std::max(cursor, attention_end);
    s.rope        = columns(D);
    s.frequencies = take(D / 2 * sizeof(float));
    s.keys        = take(sizeof(std::uint16_t) * kTargetKvHeads * kPadded * static_cast<std::size_t>(keys));
    s.values      = take(sizeof(std::uint16_t) * kTargetKvHeads * kPadded * static_cast<std::size_t>(keys));
    std::size_t attention = 0;
    // Few columns split their keys over more blocks, which takes more room than some wider calls.
    for (int width = 1; width <= rows; width = width < 256 ? width + 1 : std::max(width + 1, rows)) {
        attention = std::max(attention, ops::lossless_gathered_attention_workspace_bytes(kTargetQueryHeads, kTargetKvHeads, width,
                                                                                         std::max(keys, width)));
    }
    s.attention    = take(attention);
    s.linear_bytes = linear_bytes(rows, eight_bit) + bf16_rows * static_cast<std::size_t>(V) * sizeof(std::uint16_t) + kAlignment;
    if (lora != 0) { s.linear_bytes = std::max(s.linear_bytes, LosslessLoraTerms::workspace_bytes(lora, rows)); }
    s.linear       = take(s.linear_bytes + kAlignment);
    s.bytes        = cursor;
    return s;
}

} // namespace

std::size_t TextTrunk::lossless_workspace_bytes(std::uint32_t rows, std::uint32_t context, std::uint32_t lora, std::uint32_t bf16_rows,
                                                WeightPrecision weights) {
    return layout(static_cast<int>(rows), static_cast<int>(std::max(rows, context)), lora, bf16_rows, weights == WeightPrecision::Q8G128).bytes;
}

void TextTrunk::enqueue_lossless(const TrunkCall& call, const TargetStateLayout& state, DeviceSpan backing, DeviceSpan workspace,
                                 cudaStream_t stream) const {
    const int rows  = static_cast<int>(call.batch * call.width), width = static_cast<int>(call.width);
    if (call.batch == 0 || call.batch > state.lanes || width == 0 || static_cast<std::uint32_t>(rows) > call.words.capacity ||
        !call.words.base || !call.host.base || !call.tables || call.replayed || call.terms || call.a8 || call.taps != nullptr ||
        call.probe != nullptr || call.embedded != nullptr || state.kv != KvCacheStorage::BFloat16) {
        throw std::invalid_argument("Muse Glimmer: invalid lossless trunk call");
    }
    int keys = rows;
    for (std::uint32_t r = 0; r < call.batch; ++r) { keys = std::max(keys, call.host.firsts()[r] + width); }
    const std::uint32_t rank = lossless_lora_ ? lossless_lora_->rank() : 0;
    const Scratch s = layout(rows, keys, rank, route_.bf16_logits && call.logits.data ? static_cast<std::size_t>(call.logits.ne[1]) : 0, eight_bit_);
    if (!workspace.data || workspace.bytes < s.bytes || reinterpret_cast<std::uintptr_t>(workspace.data) % kAlignment != 0) {
        throw std::invalid_argument("Muse Glimmer: insufficient lossless trunk workspace");
    }
    auto* const p      = static_cast<std::byte*>(workspace.data);
    const auto columns = [&](std::size_t at, int values) { return Tensor(p + at, DType::BF16, {values, rows}); };
    Tensor x = columns(s.x, H), normed = columns(s.norm, H), branch = columns(s.branch, H);
    Tensor query = columns(s.query, Q), key = columns(s.key, KV), value = columns(s.value, KV), gate = columns(s.gate, Q);
    Tensor context = columns(s.context, Q), normed_key = columns(s.normed_key, KV), up = columns(s.up, I), down = columns(s.down, I);
    Tensor padded_query(p + s.padded_query, DType::BF16, {kPadded, kTargetQueryHeads, rows});
    Tensor padded_out(p + s.padded_out, DType::BF16, {kPadded, kTargetQueryHeads, rows});
    Tensor rope(p + s.rope, DType::BF16, {D / 2, rows, 2}), frequencies(p + s.frequencies, DType::FP32, {D / 2});
    const Tensor positions(call.words.positions(), DType::I32, {rows});
    const float eps = static_cast<float>(config_.rms_norm_eps), post_eps = static_cast<float>(config_.post_norm_eps);
    WorkspaceArena scratch(DeviceSpan{p + s.linear, s.linear_bytes + kAlignment});
    const auto adapt = [&](std::uint32_t layer, std::size_t projection, const Tensor& from, Tensor& to) {
        if (lossless_lora_) { lossless_lora_->add(layer, projection, from, to, scratch, stream); }
    };
    // What a calibrated projection multiplies: its input, or in the design reference the input's 4-bit codes, in `codes`. An 8-bit
    // text's design takes no input below 16 bits.
    const auto design = [&](const Tensor& from, const Weight& w, const Tensor& codes) {
        if (!route_.reference || eight_bit_) { return std::pair{from, ops::LosslessActivationScale{}}; }
        Tensor out = codes;
        ops::lossless_quantize_nvfp4(from, w.input_scale_divisor, out, stream);
        return std::pair{out, ops::LosslessActivationScale{.multiplier = w.input_scale}};
    };
    // The heads of every row, each a row of 128.
    const auto heads = [&](const Tensor& t, int count) { return Tensor(t.data, DType::BF16, {D, count * rows}); };

    kernels::lossless_embedding(call.words.ids(), embedding_, normed, stream);
    ops::lossless_inkling2_rmsnorm(normed, nullptr, eps, x, stream);
    ops::lossless_rope_frequencies(static_cast<float>(config_.layers[0].rope_theta), D, frequencies, stream);
    ops::lossless_rope_table(positions, frequencies, rope, stream);
    for (std::uint32_t i = 0; i < kTargetLayers; ++i) {
        const Layer& layer   = layers_[i];
        const bool global    = target_global_layer(i);
        const TargetPlanes h = state.planes(backing, i);
        ops::lossless_rmsnorm(x, layer.input_norm, eps, normed, stream);
        const std::array<ops::LosslessProjection, 4> attention{{{&layer.qkvg, 0, Q, &query, 0},
                                                                {&layer.qkvg, Q, KV, &key, 0},
                                                                {&layer.qkvg, Q + KV, KV, &value, 0},
                                                                {&layer.qkvg, Q + 2 * KV, Q, &gate, 0}}};
        ops::lossless_linear_shared(normed, attention, scratch, stream);
        Tensor* const parts[] = {&query, &key, &value, &gate}; // kLoraProjections' order
        for (std::size_t p = 0; p < 4; ++p) { adapt(i, p, normed, *parts[p]); }
        if (route_.reference) { ops::lossless_round_fp16(value, stream); }
        Tensor query_heads = heads(context, kTargetQueryHeads), key_heads = heads(normed_key, kTargetKvHeads);
        ops::lossless_inkling2_rmsnorm(heads(query, kTargetQueryHeads), nullptr, eps, query_heads, stream);
        kernels::lossless_pad_scale(context, static_cast<float>(config_.qk_scale_factor), padded_query, stream);
        ops::lossless_inkling2_rmsnorm(heads(key, kTargetKvHeads), nullptr, eps, key_heads, stream);
        if (!global) {
            ops::lossless_rope_apply(rope, padded_query, stream);
            Tensor rotated(normed_key.data, DType::BF16, {D, kTargetKvHeads, rows});
            ops::lossless_rope_apply(rope, rotated, stream);
        }
        for (std::uint32_t r = 0; r < call.batch; ++r) {
            const int first = call.host.firsts()[r], lane = call.host.lanes()[r], at = static_cast<int>(r) * width;
            kernels::KeySource from{.key = h.key, .value = h.value};
            from.count = global ? first : std::min(first, static_cast<int>(kTargetWindow) - 1);
            from.first = first - from.count;
            if (global) {
                from.table = call.tables + static_cast<std::size_t>(lane) * state.pages_per_lane;
                from.unit  = static_cast<int>(kPageTokens);
            } else {
                from.lane_row = static_cast<std::size_t>(lane) * kRingLaneRows;
                from.unit     = static_cast<int>(kTargetRingSlots);
            }
            Tensor gathered_keys(p + s.keys, DType::BF16, {kPadded, kTargetKvHeads, from.count + width});
            Tensor gathered_values(p + s.values, DType::BF16, {kPadded, kTargetKvHeads, from.count + width});
            kernels::lossless_gather_keys(from, normed_key.slice(1, at, width), value.slice(1, at, width), gathered_keys,
                                          gathered_values, stream);
            Tensor out = padded_out.slice(2, at, width);
            ops::lossless_gathered_attention(padded_query.slice(2, at, width), gathered_keys, gathered_values,
                                             global ? 0 : static_cast<int>(kTargetWindow), true, out, p + s.attention, stream);
        }
        // After the attention: a wide call's local rows overwrite some it read. Only the ring's last positions are read again.
        const int kept = global ? rows : std::min(width, static_cast<int>(kTargetRingSlots));
        const int* to  = global ? call.words.page_rows() : call.words.ring_rows();
        if (call.batch > 1 && kept != width && !global) { throw std::logic_error("Muse Glimmer: a wide call of several lanes"); }
        const int from = global || call.batch > 1 ? 0 : rows - kept;
        kernels::store_rows(normed_key.slice(1, from, rows - from), value.slice(1, from, rows - from), to + from, h.key, h.value, stream);
        kernels::lossless_unpad(padded_out, context, stream);
        ops::lossless_sigmoid_mul(context, gate, context, stream);
        ops::lossless_linear(context, layer.output, 0, H, branch, 0, scratch, stream);
        adapt(i, 4, context, branch);
        ops::lossless_rmsnorm(branch, layer.post_attention_norm, post_eps, normed, stream);
        ops::lossless_add(x, normed, x, stream);

        ops::lossless_rmsnorm(x, layer.mlp_norm, eps, normed, stream);
        const std::array<ops::LosslessProjection, 2> mlp{{{&layer.gate_up, 0, I, &down, 0}, {&layer.gate_up, I, I, &up, 0}}};
        const auto [mlp_in, in_scale] = design(normed, layer.gate_up, branch);
        ops::lossless_linear_shared(mlp_in, mlp, scratch, stream, in_scale);
        adapt(i, 5, normed, down);
        adapt(i, 6, normed, up);
        ops::lossless_silu_mul(down, up, down, stream);
        const auto [down_in, down_scale] = design(down, layer.down, up);
        ops::lossless_linear(down_in, layer.down, 0, H, branch, 0, scratch, stream, down_scale);
        adapt(i, 7, down, branch);
        ops::lossless_rmsnorm(branch, layer.post_mlp_norm, post_eps, normed, stream);
        ops::lossless_add(x, normed, x, stream);
        if (call.hidden != nullptr) {
            constexpr std::size_t kRow = H * sizeof(std::uint16_t);
            CUDA_CHECK(cudaMemcpyAsync(static_cast<std::byte*>(call.hidden) + i * kRow, x.data, kRow, cudaMemcpyDeviceToDevice, stream));
        }
    }
    if (call.columns != nullptr) {
        CUDA_CHECK(cudaMemcpyAsync(call.columns, x.data, x.bytes(), cudaMemcpyDeviceToDevice, stream));
    }
    if (call.logits.data) {
        Tensor logits = call.logits;
        const int n   = static_cast<int>(logits.ne[1]);
        Tensor last   = normed.slice(1, 0, n);
        head_lossless(x.slice(1, rows - n, n), last, logits, scratch, stream);
    }
}

void TextTrunk::head_lossless(const Tensor& columns, Tensor& normed, Tensor& logits, WorkspaceArena& scratch,
                              cudaStream_t stream) const {
    ops::lossless_inkling2_rmsnorm(columns, &final_norm_, static_cast<float>(config_.rms_norm_eps), normed, stream);
    const auto scope = scratch.scope();
    Tensor sums      = route_.bf16_logits ? scratch.alloc(DType::BF16, {V, logits.ne[1]}) : logits;
    ops::lossless_linear(normed, head_, 0, V, sums, 0, scratch, stream);
    kernels::lossless_scale(sums, static_cast<float>(config_.output_multiplier), logits, stream);
    ops::lossless_inkling2_softcap(logits, static_cast<float>(config_.final_logit_softcap), logits, stream);
}

} // namespace infernix::models::muse_glimmer
