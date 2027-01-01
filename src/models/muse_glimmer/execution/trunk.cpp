#include "models/muse_glimmer/execution/trunk.h"

#include "artifact/views.h"
#include "core/arena.h"
#include "core/device.h"
#include "infernix/ops/linear.h"
#include "infernix/ops/linear_swiglu.h"
#include "infernix/ops/rmsnorm.h"
#include "models/muse_glimmer/execution/residual_rms_fused.h"
#include "models/muse_glimmer/execution/text_kernels.h"
#include "ops/common/canonical_math.h"
#include "ops/linear/nvfp4/nvfp4_column_terms.h"
#include "ops/linear/nvfp4/nvfp4_f16.h"
#include "ops/linear/nvfp4/nvfp4_static_a4.h"
#include "ops/linear_swiglu/nvfp4/nvfp4_rounded_mlp_fused.h"

#include <algorithm>
#include <cmath>
#include <initializer_list>
#include <stdexcept>
#include <vector>

namespace infernix::models::muse_glimmer {
namespace {

constexpr int H    = kTargetHiddenSize;
constexpr int I    = kTargetIntermediate;
constexpr int Q    = kTargetQueryHeads * kTargetHeadDim;
constexpr int KV   = kTargetKvHeads * kTargetHeadDim;
constexpr int QKVG = 2 * Q + 2 * KV;
constexpr int V    = kTargetVocabSize;
constexpr std::size_t kAlignment = 256;
constexpr int kTapFirst = 1, kTapStep = 12, kTaps = 5;
// A wide call's last layer goes on with `read` rows where the others' room holds their gate, up and product.
constexpr int kBriefShare = std::max((2 * I + QKVG - 1) / QKVG, (I + Q - 1) / Q);

using Policy = ops::LinearPolicy;
using Terms  = ops::detail::Nvfp4ColumnTerms;
using Layout = ops::detail::Nvfp4ScaleLayout;

// The widest call whose attention output and MLP input the kernels that compute them encode: every decode and verification call.
constexpr int kEncodedRows = ops::detail::kRoundedMlpEncodedTokens;

// The scale of every column of the attention's output as terms: the largest power of two under which none can pass the most a
// group holds, 6 * 448. An output is a mean of the rows' values, each at most `value`, times a gate of at most 1; the factor 2
// is for the KV codecs' and the kernels' rounding. An adapter that adds at most `added` to a value leaves the scale as it is where
// that still holds with a quarter for the rounding: a zero one changes no bit.
float output_scale(float value, float added) {
    constexpr float kMost = 6.F * 448.F;
    const auto under      = [&](float bound) { return std::exp2(std::floor(std::log2(kMost / (2.F * bound)))); };
    const float stock     = under(value);
    return 1.25F * (value + added) * stock <= kMost ? stock : under(value + added);
}

// No value of a norm's output passes sqrt(H) times its largest gain, 1 + weight: one value that holds the whole column's square.
float norm_bound(const std::vector<float>& weight) {
    float most = 0.F;
    for (const float w : weight) { most = std::max(most, std::fabs(1.F + w)); }
    return std::sqrt(static_cast<float>(H)) * most;
}

// One of an 8-bit text's.
Weight checked_q8(Weight weight, const char* what) {
    if (weight.qtype != QType::Q8_G128_FP16 || weight.layout != QuantLayout::RowSplit) {
        throw artifact::ArtifactError(std::string(what) + ": Muse Glimmer's 8-bit text takes q8_g128_fp16 matrices in rows");
    }
    return weight;
}

Weight checked(Weight weight, QuantLayout layout, const char* what) {
    if (weight.layout != layout || !std::isfinite(weight.weight_multiplier) || weight.weight_multiplier <= 0.F) {
        throw artifact::ArtifactError(std::string(what) + ": Muse NVFP4 requires its stored layout and positive multiplier");
    }
    return weight;
}

Weight matrix(const artifact::MaterializedArtifact& storage, const artifact::ParameterReference& ref, QuantLayout layout) {
    return checked(device_native_weight(artifact::bind_view(ref, storage), 1.F), layout, ref.name.c_str());
}

// Parents stacked along their output rows: one packed matrix.
Weight stacked(const artifact::MaterializedArtifact& storage,
               std::initializer_list<const artifact::ParameterReference*> references, bool eight_bit) {
    WeightView joined{{0, H}, {}};
    for (const auto* ref : references) {
        auto view = artifact::bind_view(*ref, storage);
        joined.shape[0] += view.shape[0];
        joined.parts.insert(joined.parts.end(), view.parts.begin(), view.parts.end());
    }
    if (eight_bit) { return checked_q8(native_weight(joined, 1.F), "packed parent"); }
    return checked(native_weight(joined, 1.F), QuantLayout::BlockScaleK16M128x4, "packed parent");
}

Tensor norm(const artifact::MaterializedArtifact& storage, const artifact::ParameterReference& ref) {
    return weight_tensor(artifact::bind_view(ref, storage), {H});
}

std::vector<float> host_values(const Tensor& bf16) {
    std::vector<std::uint16_t> bits(static_cast<std::size_t>(bf16.ne[0]));
    CUDA_CHECK(cudaMemcpy(bits.data(), bf16.data, bits.size() * 2, cudaMemcpyDeviceToHost));
    std::vector<float> values(bits.size());
    std::ranges::transform(bits, values.begin(), ops::canon::bf16_to_f32);
    return values;
}

// The static 4-bit activation scale: ops::linear encodes with fl32(1 / s) and scales its sums by fl32(s * multiplier).
void calibrate(Weight& weight, float scale) {
    const float alpha = scale * weight.weight_multiplier;
    if (!(scale > 0.F) || !std::isfinite(1.F / scale) || !(alpha > 0.F) || !std::isfinite(alpha)) {
        throw artifact::ArtifactError("Muse Glimmer: an invalid calibrated activation scale");
    }
    weight.input_scale         = scale;
    weight.input_scale_divisor = 1.F / scale;
}

// The gated product of an 8-bit text's MLP, encoded, and of an NVFP4 one in `terms` terms.
std::size_t product_bytes(std::uint32_t rows) { return ops::q8_g128_planes_bytes(I, static_cast<int>(rows), ops::Q8G128Input::Bits16); }
std::size_t product_bytes(std::uint32_t rows, std::uint32_t terms) {
    return ops::detail::nvfp4_column_terms_bytes(static_cast<int>(rows), I, static_cast<int>(terms));
}

// On the tiles of replies the gated product is computed and read a launch's columns at a time.
static_assert(ops::detail::kNvfp4F16Tokens == ops::detail::kNvfp4TermTileTokens);
std::size_t tile_product_bytes(std::uint32_t rows, ReplyTiles tiles) {
    const int columns = std::min(static_cast<int>(rows), ops::detail::kNvfp4F16Tokens);
    return tiles == ReplyTiles::Bf16 ? ops::detail::nvfp4_f16_columns_bytes(columns, I) : ops::detail::nvfp4_term_records_bytes(columns, I);
}

residual_rms::NextPlanes f16_planes(const ops::detail::Nvfp4F16Columns& to) {
    residual_rms::NextPlanes out;
    out.form = residual_rms::NextPlanes::Form::F16;
    out.f16  = to;
    return out;
}

residual_rms::NextPlanes record_planes(const ops::detail::Nvfp4TermRecords& to) {
    residual_rms::NextPlanes out;
    out.form    = residual_rms::NextPlanes::Form::Records;
    out.records = to;
    return out;
}

residual_rms::NextPlanes fixed_planes(const ops::Q8G128Planes& planes, ops::Q8G128Input input) {
    residual_rms::NextPlanes out;
    out.form  = input == ops::Q8G128Input::Bits16 ? residual_rms::NextPlanes::Form::Fixed16 : residual_rms::NextPlanes::Form::Fixed8;
    out.fixed = planes;
    return out;
}

struct Scratch {
    std::size_t attention, attention_bytes, x, norm, branch, pack, query, key, value, context, rope, activated, join, linear, bytes;
};

std::size_t linear_bytes(int rows) {
    const auto bytes = [&](QType type, int n, int k, Policy policy) {
        return ops::linear_workspace_capacity_bytes(type, n, k, policy, 1, rows);
    };
    return std::max({bytes(QType::NVFP4, 2 * I, H, Policy::AllowA4), bytes(QType::NVFP4, H, I, Policy::AllowA4),
                     bytes(QType::NVFP4, QKVG, H, Policy::AllowA4Residual), bytes(QType::NVFP4, H, Q, Policy::AllowA4Residual),
                     bytes(QType::NVFP4_MUL, V, H, Policy::A16Only), ops::rounded_mlp_fused_nvfp4_workspace_bytes(rows),
                     ops::rg16_head_terms_workspace_bytes(rows)});
}

// An 8-bit text's: the encoded input of a matrix from the hidden or the attention's width, then the head's own.
std::size_t eight_bit_linear_bytes(int rows) {
    static_assert(H >= Q);
    return ops::q8_g128_planes_bytes(H, rows, ops::Q8G128Input::Bits16) + ops::q8_g128_head_workspace_bytes(rows) + kAlignment;
}

Scratch layout(std::uint32_t rows, std::size_t attention_bytes, bool lora, bool eight_bit, std::uint32_t mlp_terms, ReplyTiles tiles) {
    if (rows == 0 || rows > static_cast<std::uint32_t>(residual_rms::kMaxRows)) {
        throw std::invalid_argument("Muse Glimmer: a call of an unsupported width");
    }
    std::size_t cursor = 0;
    const auto take    = [&](std::size_t bytes) {
        const std::size_t at = cursor;
        cursor               = (at + bytes + kAlignment - 1) / kAlignment * kAlignment;
        return at;
    };
    const auto columns = [&](int values) { return take(sizeof(std::uint16_t) * static_cast<std::size_t>(values) * rows); };
    Scratch s{};
    s.attention_bytes = attention_bytes;
    s.attention       = take(attention_bytes);
    s.x               = columns(H);
    s.norm            = columns(H);
    s.branch          = columns(H);
    // An adapter's terms need the values between the MLP's two projections and the SwiGLU: they run as separate launches.
    s.pack            = columns(lora ? 2 * I : QKVG); // Q/K/V/gate (smaller) and gate/up are never both live
    s.query           = columns(Q);
    if (rows > kRingSpareRows) { // a wide prompt call's local keys and values, stored after the attention
        s.key   = columns(KV);
        s.value = columns(KV);
    }
    s.context   = columns(Q);
    // The gated product of an 8-bit text, encoded, or in terms, lies over the attention's rows from the packed columns on.
    const std::size_t product = std::max(eight_bit ? product_bytes(rows) : mlp_terms != 0 ? product_bytes(rows, mlp_terms) : 0,
                                         tiles != ReplyTiles::None ? tile_product_bytes(rows, tiles) : 0);
    if (product != 0) { cursor = std::max(cursor, (s.pack + product + kAlignment - 1) / kAlignment * kAlignment); }
    s.rope      = columns(kTargetHeadDim);
    s.activated = lora ? columns(I) : cursor;
    std::size_t linear = eight_bit ? eight_bit_linear_bytes(static_cast<int>(rows)) : linear_bytes(static_cast<int>(rows));
    if (mlp_terms != 0) { // and the attention projections' inputs of as many terms, which are no wider
        linear = std::max(linear, ops::detail::nvfp4_column_terms_bytes(static_cast<int>(rows), H, static_cast<int>(mlp_terms)));
    }
    if (tiles != ReplyTiles::None) { // the MLP's input; an adapted MLP's product, which a launch of its own writes
        linear = std::max({linear, tiles == ReplyTiles::Bf16 ? ops::detail::nvfp4_f16_columns_bytes(static_cast<int>(rows), H) : ops::detail::nvfp4_term_records_bytes(static_cast<int>(rows), H),
                           lora ? tile_product_bytes(rows, tiles) : 0});
    }
    s.join = take(tiles != ReplyTiles::None ? ops::detail::nvfp4_f16_parts_bytes(static_cast<int>(rows)) : 0);
    if (lora) { // an adapted embedding's term, or an adapted head's and its winners
        linear = std::max(linear, token_lora_workspace_bytes(ops::kLoraMaxRank, static_cast<int>(rows)) + kernels::softcap_winners_workspace_bytes(V, static_cast<int>(rows)));
    }
    s.linear    = take(linear + kAlignment);
    s.bytes     = cursor;
    return s;
}

} // namespace

TextTrunk::TextTrunk(const TextBindings& binding, const artifact::MaterializedArtifact& storage,
                     const LoraBinding* lora, const AblateSidecarBinding* ablate, TrunkRoute route, const LoraBinding* always_lora)
    : config_(binding.config), route_(route) {
    if ((route.lossless && ablate != nullptr) || (route.reference && !route.lossless)) {
        throw std::invalid_argument("Muse Glimmer: the lossless trunk takes no cut, and the reference is its own");
    }
    if (!route.lossless) { attention_sms_ = prepare_target_attention(); }
    const auto& w = binding.parameters;
    eight_bit_    = config_.weight_precision == WeightPrecision::Q8G128;
    const auto of = [&](const artifact::ParameterReference& ref, QuantLayout layout) {
        return eight_bit_ ? checked_q8(device_native_weight(artifact::bind_view(ref, storage), 1.F), ref.name.c_str()) : matrix(storage, ref, layout);
    };
    embedding_ = eight_bit_ ? device_native_weight(artifact::bind_view(w.token_embedding, storage), 1.F) : matrix(storage, w.token_embedding, QuantLayout::Rg16);
    head_      = of(w.output_head, QuantLayout::Rg16);
    final_norm_   = norm(storage, w.final_norm);
    for (std::size_t i = 0; i < layers_.size(); ++i) {
        Layer& layer              = layers_[i];
        const auto& ref           = w.layers[i];
        layer.input_norm          = norm(storage, ref.attention_norm);
        layer.post_attention_norm = norm(storage, ref.post_attention_norm);
        layer.mlp_norm            = norm(storage, ref.mlp_norm);
        layer.post_mlp_norm       = norm(storage, ref.post_mlp_norm);
        layer.qkvg                = stacked(storage, {&ref.query, &ref.key, &ref.value, &ref.attention_gate}, eight_bit_);
        layer.output              = of(ref.attention_output, QuantLayout::BlockScaleK16M128x4);
        layer.gate_up             = stacked(storage, {&ref.mlp_gate, &ref.mlp_up}, eight_bit_);
        layer.down                = of(ref.mlp_down, QuantLayout::BlockScaleK16M128x4);
        if (!eight_bit_) {
            calibrate(layer.gate_up, binding.mlp_calibration[i].gate_up);
            calibrate(layer.down, binding.mlp_calibration[i].down);
        }
        // A call reads the layers' 17 GB once: they leave L2 first (5 % of a round of 13 ms, 22 December 2026).
        for (Weight* weight : {&layer.qkvg, &layer.output, &layer.gate_up, &layer.down}) { weight->streamed = true; }
        if (!route.lossless && !eight_bit_) {
            const float value = kernels::projection_bound(layer.qkvg, Q + KV, KV, layer.input_norm, nullptr);
            layer.mlp_unit     = ops::detail::nvfp4_f16_bounded_unit(norm_bound(host_values(layer.mlp_norm)));
            layer.down_unit    = ops::detail::nvfp4_f16_calibrated_unit(layer.down);
            layer.output_scale = output_scale(value, lora != nullptr ? lora_value_bound(*lora, static_cast<std::uint32_t>(i), host_values(layer.input_norm)) : 0.F);
        }
    }
    if (lora != nullptr && route.lossless) { lossless_lora_.emplace(*lora); }
    if (always_lora != nullptr) { always_lora_.emplace(*always_lora); }
    if (lora != nullptr && !route.lossless) { lora_.emplace(*lora, always_lora_ ? &*always_lora_ : nullptr); }
    dynamic_lora_ = ablate && ablate->gate_only();
    if (dynamic_lora_ && !lora) { throw std::logic_error("Muse Glimmer: a standalone gate needs its LoRA"); }
    ablate_ = prepare_ablate(ablate, kTargetLayers, kTargetHiddenSize);
}

std::size_t TextTrunk::workspace_bytes(std::uint32_t rows, std::uint32_t split_rows, bool lora, WeightPrecision weights, std::uint32_t mlp_terms, ReplyTiles tiles) {
    const bool eight_bit = weights == WeightPrecision::Q8G128;
    // A prompt's last call may be as narrow as a verification: it splits its attention too.
    const std::uint32_t narrow = std::max(split_rows, 16U);
    const std::size_t tail     = target_attention_scratch_bytes(kTargetTailRows);
    return std::max({layout(rows, tail, lora, eight_bit, mlp_terms, tiles).bytes,
                     layout(narrow, target_attention_scratch_bytes(narrow), lora, eight_bit, mlp_terms, tiles).bytes});
}

void TextTrunk::enqueue(const TrunkCall& call, const TargetStateLayout& state, DeviceSpan backing, DeviceSpan workspace,
                        cudaStream_t stream) const {
    if (route_.lossless) { return enqueue_lossless(call, state, backing, workspace, stream); }
    const std::uint32_t row_count = call.batch * call.width;
    const bool wide               = call.width > kRingSpareRows; // its local rows do not fit the ring's spare unit
    if (call.batch == 0 || call.batch > CallWords::kLaneWords || call.width == 0 || row_count > call.words.capacity ||
        (wide && (call.batch != 1 || call.replayed)) || (eight_bit_ ? call.terms || call.head_terms || call.mlp_terms != 0 || call.tiles != ReplyTiles::None : call.a8) ||
        (call.tiles != ReplyTiles::None && !call.arrivals) || (call.tiles == ReplyTiles::Terms && call.mlp_terms != ops::detail::kNvfp4ColumnTerms) ||
        (call.mlp_terms != 0 && call.mlp_terms != ops::detail::kNvfp4ColumnTerms && call.mlp_terms != ops::detail::kNvfp4FineTerms) || (call.fine_terms && call.mlp_terms != ops::detail::kNvfp4FineTerms) || (call.nodes && (call.width != kNodeColumns || call.whole)) || !call.words.base || !call.tables ||
        (call.logits.data && static_cast<std::uint32_t>(call.logits.ne[1]) > row_count) || call.begin >= call.end || call.end > kTargetLayers) {
        throw std::invalid_argument("Muse Glimmer: invalid trunk call");
    }
    // The attention's scratch takes what the call's own columns leave.
    std::size_t attention_bytes = target_attention_scratch_bytes(call.width <= 16 && !call.whole ? row_count : 1);
    if (call.width > 16 && call.batch == 1 && !call.replayed) {
        const std::size_t own = layout(row_count, 0, lora_.has_value(), eight_bit_, call.mlp_terms, call.tiles).bytes;
        if (workspace.bytes > own) {
            attention_bytes = std::min(target_attention_scratch_bytes(row_count), (workspace.bytes - own) / kAlignment * kAlignment);
        }
    }
    const Scratch s = layout(row_count, attention_bytes, lora_.has_value(), eight_bit_, call.mlp_terms, call.tiles);
    if (!workspace.data || workspace.bytes < s.bytes || reinterpret_cast<std::uintptr_t>(workspace.data) % kAlignment != 0) {
        throw std::invalid_argument("Muse Glimmer: insufficient trunk workspace");
    }
    const int rows       = static_cast<int>(row_count);
    auto* const p        = static_cast<std::byte*>(workspace.data);
    const auto temporary = [&](std::size_t at, int values) { return Tensor(p + at, DType::BF16, {values, rows}); };
    // The last layer's rows of a wide prompt call after its keys and values, which every later position reads: only those the
    // head takes. A row's bits depend on no other row.
    const int read   = call.logits.data ? static_cast<int>(call.logits.ne[1]) : 0;
    const bool brief = wide && call.logit_rows == nullptr && call.hidden == nullptr && call.probe == nullptr && call.columns == nullptr &&
                       read <= rows / kBriefShare;
    Tensor x = temporary(s.x, H), normed = temporary(s.norm, H), branch = temporary(s.branch, H);
    Tensor part = temporary(s.pack, QKVG), gate_up = temporary(s.pack, 2 * I);
    Tensor query = temporary(s.query, Q), context = temporary(s.context, Q), rope = temporary(s.rope, kTargetHeadDim);
    Tensor activated = temporary(s.activated, I);
    const CallWords& w = call.words;
    const float eps    = static_cast<float>(config_.rms_norm_eps);
    WorkspaceArena scratch(DeviceSpan{p + s.linear, s.bytes - s.linear});
    const Policy dense = Policy::A16ColumnInvariant; // as fast as A16Only at every width
    const LoraTerms* const terms = call_lora(call.selection != TrunkCall::Selection::Stock);
    ops::LoraLaneMask lanes{};
    if (dynamic_lora_ && call.selection == TrunkCall::Selection::ByLane) {
        if (!call.cut_lanes || brief) { throw std::logic_error("Muse: conditional LoRA needs complete lane rows"); }
        lanes = {call.cut_lanes, w.lanes(), static_cast<std::int32_t>(call.width)};
    }
    // --lora: the adapter's terms of the projection just run.
    const auto adapt = [&](std::uint32_t layer, LoraSite site, const Tensor& from, Tensor& to) {
        if (terms != nullptr) { terms->add(layer, site, from, to, stream, lanes); }
    };
    // --ablate: what the sidecar takes out of a layer's normed branch before it joins x.
    using Lane         = AblateParameters::Lane;
    const auto cut_of = [&](std::uint32_t layer, Lane lane) {
        if (!ablate_) { return ops::DirectionCut{}; }
        ops::DirectionCut cut = ablate_->cut(layer, lane);
        if (call.cut_lanes != nullptr) {
            cut.lane_on = call.cut_lanes;
            cut.slots   = w.lanes();
            cut.width   = static_cast<std::int32_t>(call.width);
        }
        return cut;
    };
    // x <- x + post-norm(branch); normed <- the next block's norm of it, and `planes` its encoding.
    const auto residual = [&](const Tensor& post, const Tensor& next, const ops::DirectionCut& cut, const residual_rms::NextPlanes& planes) {
        if (residual_rms::try_fused(branch, post, x, next, normed, 120, stream, cut, planes).route != residual_rms::Route::Fused) {
            throw std::logic_error("Muse Glimmer: the residual norm refused its registered shape");
        }
    };
    // The attention projections' inputs as terms (AllowA4Residual), written by the kernels that compute them: the residual norm's and, of
    // a call of up to kEncodedRows columns, the attention's. The output's columns share a scale of their layer's. The planes lie at the
    // beginning of `scratch`, where nothing else is before the projection has read them.
    const auto terms_layout = [&](const Weight& w, int columns) {
        return columns > ops::detail::nvfp4_column_terms_row_major(w) ? ops::detail::kNvfp4ColumnTermsTiled : Layout::RowMajor;
    };
    const int attention_terms = call.fine_terms ? ops::detail::kNvfp4FineTerms : ops::detail::kNvfp4ColumnTerms;
    const auto terms_of = [&](int width) {
        auto scope = scratch.scope();
        return ops::detail::allocate_nvfp4_column_terms(scratch, rows, width, attention_terms);
    };
    const auto project = [&](const Tensor& from, const Weight& w, Tensor& to, float scale) { // the encoding a launch of its own
        auto scope           = scratch.scope();
        const Terms planes   = ops::detail::allocate_nvfp4_column_terms(scratch, from.ne[1], w.k, attention_terms);
        ops::detail::encode_nvfp4_column_terms(from, planes, terms_layout(w, from.ne[1]), scale, stream);
        ops::detail::linear_nvfp4_column_terms(planes, w, to, stream);
    };

    // TrunkCall::tiles: what the tiles' blocks tell each other.
    const ops::detail::Nvfp4F16Join join{reinterpret_cast<float*>(p + s.join), call.arrivals};

    // An 8-bit text's inputs: the kernels that compute a matrix's input write it encoded at the beginning of `scratch`, or, of an
    // attention that is not combined, the encoder does; the gated product goes over the attention's rows.
    const auto input     = call.a8 ? ops::Q8G128Input::Bits8 : ops::Q8G128Input::Bits16;
    const auto planes_of = [&](int width, int columns) {
        auto scope = scratch.scope();
        return ops::q8_g128_planes(scratch, width, columns, input);
    };
    const auto encoded = [&](const Tensor& from) {
        const ops::Q8G128Planes planes = planes_of(from.ne[0], from.ne[1]);
        ops::q8_g128_encode(from, planes, input, stream);
        return planes;
    };

    if (call.begin == 0) {
        if (std::uint32_t* const flags = state.unpackable_flags(backing); flags != nullptr && call.nodes) {
            CUDA_CHECK(cudaMemsetAsync(flags + state.lanes, 0xFF, row_count * sizeof(*flags), stream));
        }
        kernels::embedding(w.ids(), embedding_, normed, stream);
        if (terms != nullptr && terms->embedding().present()) {
            EmbeddingLora adapted = terms->embedding();
            adapted.lanes         = lanes;
            add_embedding_lora(adapted, Tensor(w.ids(), DType::I32, {rows}), normed, scratch, stream);
        }
        kernels::scale_free_rms(normed, x, eps, stream);
        if (call.embedded != nullptr) { (*call.embedded)(x); }
        kernels::prepare_rope_at(rope, w.positions(), static_cast<float>(config_.layers[0].rope_theta), stream);
        ops::rmsnorm(x, layers_[0].input_norm, eps, true, normed, stream);
        if (call.terms) {
            ops::detail::encode_nvfp4_column_terms(normed, terms_of(H), terms_layout(layers_[0].qkvg, rows), 0.F, stream);
        }
        if (eight_bit_) { (void)encoded(normed); }
    }
    for (std::uint32_t i = call.begin; i < call.end; ++i) {
        const Layer& layer   = layers_[i];
        const bool global    = target_global_layer(i);
        const bool trial     = wide && !global;
        const TargetPlanes h = state.planes(backing, i);
        if (eight_bit_) {
            ops::q8_g128_linear(planes_of(H, rows), input, layer.qkvg, part, stream);
        } else if (call.terms) {
            ops::detail::linear_nvfp4_column_terms(terms_of(H), layer.qkvg, part, stream);
        } else {
            ops::linear(normed, layer.qkvg, part, dense, scratch, stream);
        }
        adapt(i, LoraSite::AttentionInput, normed, part);
        // The call's keys and values go straight to their history rows, but a wide call's local ones would overwrite
        // history its first rows still read: those wait beside it.
        Tensor key = trial ? temporary(s.key, KV) : Tensor{}, value = trial ? temporary(s.value, KV) : Tensor{};
        const kernels::CacheRows to{trial ? static_cast<std::uint16_t*>(key.data) : h.key,
                                    trial ? static_cast<std::uint16_t*>(value.data) : h.value,
                                    trial ? nullptr : global ? w.page_rows() : w.ring_rows(), h.key_scales, h.value_scales};
        const ops::inkling2::KvCodec codec = global ? target_codec(state.kv) : ops::inkling2::KvCodec::Bf16;
        if (codec == ops::inkling2::KvCodec::Bf16 || codec == ops::inkling2::KvCodec::Int8G64) {
            kernels::qkv_rows(part, rope, query, to, eps, static_cast<float>(config_.qk_scale_factor), !global, stream);
        } else {
            // A node's row is its column's: whether it has a packed form counts only on the accepted path.
            std::uint32_t* const flags = state.unpackable_flags(backing);
            const kernels::PackedFlags packed = call.nodes ? kernels::PackedFlags{flags != nullptr ? flags + state.lanes : nullptr, nullptr, w.positions(), 1}
                                                           : kernels::PackedFlags{flags, w.lanes(), w.positions(), static_cast<int>(call.width)};
            kernels::coded_rows(codec, part, query, to, eps, static_cast<float>(config_.qk_scale_factor), packed, stream);
        }
        int first = 0; // of the rows that go on
        static_assert(target_global_layer(kTargetLayers - 1)); // its keys and values are in the history already
        if (brief && i + 1 == kTargetLayers) {
            if (read == 0) { return; }
            first   = rows - read;
            query   = query.slice(1, first, read);
            context = context.slice(1, first, read);
            x       = x.slice(1, first, read);
            normed  = normed.slice(1, first, read);
            branch  = branch.slice(1, first, read);
            // Narrower than the MLP's fused kernel takes: gate and up over the packed columns, their product over the attention's output.
            gate_up   = Tensor(p + s.pack, DType::BF16, {2 * I, read});
            activated = Tensor(p + s.context, DType::BF16, {I, read});
        }
        const auto live = static_cast<std::uint32_t>(rows - first);
        TargetAttentionCall attention{static_cast<const std::uint16_t*>(query.data),
                                      static_cast<std::uint16_t*>(context.data),
                                      static_cast<const std::uint16_t*>(part.data) + static_cast<std::size_t>(first) * QKVG + Q + 2 * KV,
                                      QKVG,
                                      h.key,
                                      h.value,
                                      static_cast<const std::uint16_t*>(key.data),
                                      static_cast<const std::uint16_t*>(value.data),
                                      first == 0 ? w.firsts() : w.positions() + first,
                                      call.last + static_cast<std::uint32_t>(first),
                                      call.width - static_cast<std::uint32_t>(first),
                                      !global,
                                      !global,
                                      call.replayed};
        attention.batch          = call.batch;
        attention.lanes          = global ? w.maps() : w.lanes();
        attention.tables         = global ? call.tables : nullptr;
        attention.pages_per_lane = state.pages_per_lane;
        attention.ring_slots     = kTargetRingSlots;
        attention.lane_rows      = kRingLaneRows;
        attention.whole          = call.whole;
        attention.aligned        = call.aligned;
        attention.codec          = codec;
        attention.history_ks     = h.key_scales;
        attention.history_vs     = h.value_scales;
        attention.int8_scores    = codec == ops::inkling2::KvCodec::Int8G64 && call.int8_scores;
        attention.pv8            = codec == ops::inkling2::KvCodec::Int8G64 && call.pv8;
        if (call.nodes) { attention.nodes = w.positions(), attention.lasts = w.lasts(), attention.ancestors = w.ancestors(); }
        if (call.terms && rows <= kEncodedRows) {
            attention.terms       = terms_of(Q);
            attention.terms_tiled = terms_layout(layer.output, static_cast<int>(live)) != Layout::RowMajor;
            attention.terms_scale = layer.output_scale;
        }
        if (eight_bit_) { attention.fixed = planes_of(Q, static_cast<int>(live)), attention.fixed_input = input; }
        const bool output_encoded = target_attention(attention_sms_, attention, p + s.attention, s.attention_bytes, stream);
        if (trial) { // only the ring's last positions can be read again
            const int kept = std::min(rows, static_cast<int>(kTargetRingSlots)), from = rows - kept;
            kernels::store_rows(key.slice(1, from, kept), value.slice(1, from, kept), w.ring_rows() + from, h.key, h.value,
                                stream);
        }
        if (eight_bit_) {
            ops::q8_g128_linear(output_encoded ? attention.fixed : encoded(context), input, layer.output, branch, stream);
        } else if (output_encoded) {
            ops::detail::linear_nvfp4_column_terms(attention.terms, layer.output, branch, stream);
        } else if (call.terms) {
            project(context, layer.output, branch, layer.output_scale);
        } else {
            ops::linear(context, layer.output, branch, dense, scratch, stream);
        }
        adapt(i, LoraSite::AttentionOutput, context, branch);
        {
            // A layer whose MLP the adapter leaves alone keeps the fused launches, which give the separate ones' bits.
            const bool mlp_terms = terms != nullptr && terms->adapts_mlp(i);
            const bool finer = call.tiles == ReplyTiles::None && call.mlp_terms != 0; // than the release's 4 bits
            const bool coded = !eight_bit_ && call.tiles == ReplyTiles::None && !finer && !mlp_terms && rows <= kEncodedRows;
            auto scope       = scratch.scope(); // ends before the next input's planes are placed
            residual_rms::NextPlanes codes;
            if (coded) {
                codes.form    = residual_rms::NextPlanes::Form::Codes;
                codes.codes   = ops::detail::allocate_nvfp4_a4_workspace(scratch, rows, H);
                codes.divisor = layer.gate_up.input_scale_divisor;
            }
            const int columns = static_cast<int>(live);
            if (finer) {
                codes.terms = ops::detail::allocate_nvfp4_column_terms(scratch, columns, H, static_cast<int>(call.mlp_terms));
                codes.form  = residual_rms::NextPlanes::terms_form(codes.terms.terms, terms_layout(layer.gate_up, columns) != Layout::RowMajor);
            }
            if (call.tiles == ReplyTiles::Bf16) { codes = f16_planes(ops::detail::allocate_nvfp4_f16_columns(scratch, columns, H, layer.mlp_unit)); }
            if (call.tiles == ReplyTiles::Terms) { codes = record_planes(ops::detail::allocate_nvfp4_term_records(scratch, columns, H)); }
            if (eight_bit_) { codes = fixed_planes(planes_of(H, columns), input); }
            residual(layer.post_attention_norm, layer.mlp_norm, cut_of(i, Lane::Attn), codes);
            if (eight_bit_) {
                WorkspaceArena over(DeviceSpan{p + s.pack, product_bytes(live)});
                const ops::Q8G128Planes product = ops::q8_g128_planes(over, I, static_cast<int>(live), input);
                if (!mlp_terms) {
                    ops::q8_g128_swiglu(codes.fixed, static_cast<int>(live), input, layer.gate_up, product, stream);
                } else {
                    ops::q8_g128_linear(codes.fixed, input, layer.gate_up, gate_up, stream);
                    adapt(i, LoraSite::MlpInput, normed, gate_up);
                    kernels::swiglu(gate_up, activated, stream);
                    ops::q8_g128_encode(activated, product, input, stream);
                }
                ops::q8_g128_linear(product, input, layer.down, branch, stream);
                adapt(i, LoraSite::MlpOutput, activated, branch);
            } else if (call.tiles == ReplyTiles::Bf16) {
                if (!mlp_terms) {
                    WorkspaceArena over(DeviceSpan{p + s.pack, tile_product_bytes(live, call.tiles)});
                    const auto product = ops::detail::allocate_nvfp4_f16_columns(over, std::min(columns, ops::detail::kNvfp4F16Tokens), I, layer.down_unit);
                    ops::detail::rounded_mlp_nvfp4_f16(codes.f16, layer.gate_up, layer.down, product, branch, join, stream);
                } else {
                    ops::detail::linear_nvfp4_f16(codes.f16, layer.gate_up, gate_up, join, stream);
                    adapt(i, LoraSite::MlpInput, normed, gate_up);
                    kernels::swiglu(gate_up, activated, stream);
                    for (int first = 0; first < columns; first += ops::detail::kNvfp4F16Tokens) { // its input is read: the product may take its place
                        WorkspaceArena over(DeviceSpan{p + s.linear, tile_product_bytes(live, call.tiles)});
                        const int count    = std::min(ops::detail::kNvfp4F16Tokens, columns - first);
                        const auto product = ops::detail::allocate_nvfp4_f16_columns(over, count, I, layer.down_unit);
                        Tensor out         = branch.slice(1, first, count);
                        ops::detail::encode_nvfp4_f16_columns(activated.slice(1, first, count), product, stream);
                        ops::detail::linear_nvfp4_f16(product, layer.down, out, join, stream);
                    }
                    adapt(i, LoraSite::MlpOutput, activated, branch);
                }
            } else if (call.tiles == ReplyTiles::Terms) {
                if (!mlp_terms) {
                    WorkspaceArena over(DeviceSpan{p + s.pack, tile_product_bytes(live, call.tiles)});
                    const auto product = ops::detail::allocate_nvfp4_term_records(over, std::min(columns, ops::detail::kNvfp4TermTileTokens), I);
                    ops::detail::rounded_mlp_nvfp4_term_records(codes.records, layer.gate_up, layer.down, product, branch, join, stream);
                } else {
                    ops::detail::linear_nvfp4_term_records(codes.records, layer.gate_up, gate_up, join, stream);
                    adapt(i, LoraSite::MlpInput, normed, gate_up);
                    kernels::swiglu(gate_up, activated, stream);
                    for (int first = 0; first < columns; first += ops::detail::kNvfp4TermTileTokens) { // its input is read: the product may take its place
                        WorkspaceArena over(DeviceSpan{p + s.linear, tile_product_bytes(live, call.tiles)});
                        const int count    = std::min(ops::detail::kNvfp4TermTileTokens, columns - first);
                        const auto product = ops::detail::allocate_nvfp4_term_records(over, count, I);
                        Tensor out         = branch.slice(1, first, count);
                        ops::detail::encode_nvfp4_term_records(activated.slice(1, first, count), product, ops::detail::nvfp4_static_terms_scale(layer.down), stream);
                        ops::detail::linear_nvfp4_term_records(product, layer.down, out, join, stream);
                    }
                    adapt(i, LoraSite::MlpOutput, activated, branch);
                }
            } else if (finer) {
                WorkspaceArena over(DeviceSpan{p + s.pack, product_bytes(live, call.mlp_terms)});
                const Terms product = ops::detail::allocate_nvfp4_column_terms(over, columns, I, codes.terms.terms);
                if (!mlp_terms) {
                    ops::detail::rounded_mlp_terms_nvfp4(codes.terms, layer.gate_up, layer.down, product, branch, stream);
                } else {
                    ops::detail::linear_nvfp4_column_terms(codes.terms, layer.gate_up, gate_up, stream);
                    adapt(i, LoraSite::MlpInput, normed, gate_up);
                    kernels::swiglu(gate_up, activated, stream);
                    ops::detail::encode_nvfp4_column_terms(activated, product, terms_layout(layer.down, columns), ops::detail::nvfp4_static_terms_scale(layer.down), stream, true);
                    ops::detail::linear_nvfp4_column_terms(product, layer.down, branch, stream);
                    adapt(i, LoraSite::MlpOutput, activated, branch);
                }
            } else if (coded) {
                ops::detail::rounded_mlp_fused_nvfp4_encoded(codes.codes, layer.gate_up, layer.down, branch, scratch, stream);
            } else if (!mlp_terms) {
                ops::rounded_mlp_fused_nvfp4(normed, layer.gate_up, layer.down, branch, scratch, stream);
            } else {
                ops::linear(normed, layer.gate_up, gate_up, Policy::AllowA4, scratch, stream);
                adapt(i, LoraSite::MlpInput, normed, gate_up);
                kernels::swiglu(gate_up, activated, stream);
                ops::linear(activated, layer.down, branch, Policy::AllowA4, scratch, stream);
                adapt(i, LoraSite::MlpOutput, activated, branch);
            }
        }
        const ops::DirectionCut cut = cut_of(i, Lane::Mlp);
        if (i + 1 < kTargetLayers) {
            residual_rms::NextPlanes next;
            if (call.terms) {
                next.form  = residual_rms::NextPlanes::terms_form(attention_terms, terms_layout(layers_[i + 1].qkvg, rows) != Layout::RowMajor);
                next.terms = terms_of(H);
            }
            if (eight_bit_) { next = fixed_planes(planes_of(H, rows), input); }
            residual(layer.post_mlp_norm, layers_[i + 1].input_norm, cut, next);
        } else if (cut.active()) {
            residual(layer.post_mlp_norm, final_norm_, cut, {}); // only x is read
        } else {
            ops::rmsnorm(branch, layer.post_mlp_norm, static_cast<float>(config_.post_norm_eps), true, normed, stream);
            kernels::add(x, normed, stream);
        }
        if (call.hidden != nullptr) {
            constexpr std::size_t kRow = H * sizeof(std::uint16_t);
            CUDA_CHECK(cudaMemcpyAsync(static_cast<std::byte*>(call.hidden) + i * kRow, x.data, kRow, cudaMemcpyDeviceToDevice, stream));
        }
        if (call.probe != nullptr) {
            constexpr std::size_t kRow = H * sizeof(std::uint16_t);
            const TrunkProbe& probe    = *call.probe;
            for (std::size_t g = 0; g < probe.layers.size(); ++g) {
                if (probe.layers[g] != i) { continue; }
                for (std::size_t c = 0; c < probe.columns.size(); ++c) {
                    CUDA_CHECK(cudaMemcpyAsync(static_cast<std::byte*>(probe.rows) + (c * probe.layers.size() + g) * kRow,
                                               static_cast<const std::byte*>(x.data) + probe.columns[c] * kRow, kRow,
                                               cudaMemcpyDeviceToDevice, stream));
                }
            }
        }
        if (call.taps != nullptr && i % kTapStep == kTapFirst && i / kTapStep < kTaps) {
            constexpr std::size_t kRow = H * sizeof(std::uint16_t);
            CUDA_CHECK(cudaMemcpy2DAsync(static_cast<std::byte*>(call.taps) + (i / kTapStep) * kRow, kTaps * kRow, x.data,
                                         kRow, kRow, row_count, cudaMemcpyDeviceToDevice, stream));
        }
    }
    if (call.end != kTargetLayers) { return; }
    if (call.columns != nullptr) {
        CUDA_CHECK(cudaMemcpyAsync(call.columns, x.data, x.bytes(), cudaMemcpyDeviceToDevice, stream));
    }
    if (call.logits.data) {
        Tensor logits     = call.logits;
        const int columns = logits.ne[1];
        Tensor last       = normed.slice(1, 0, columns);
        Tensor from       = x.slice(1, static_cast<int>(x.ne[1]) - columns, columns);
        if (call.logit_rows != nullptr) {
            from = branch.slice(1, 0, columns);
            kernels::take_rows(x, call.logit_rows, from, stream);
        }
        const bool adapted = terms != nullptr && terms->head().present();
        if (adapted && lanes.enabled != nullptr) {
            if (call.logit_rows != nullptr ? call.logit_slots == nullptr : columns != rows) { throw std::logic_error("Muse: conditional LoRA needs the logits' lanes"); }
            if (call.logit_rows != nullptr) { lanes = {call.cut_lanes, call.logit_slots, 1}; }
        }
        if (call.winners != nullptr && call.logit_rows == nullptr && columns == rows && writes_winners(row_count, call.head_terms)) {
            ops::rmsnorm(from, final_norm_, static_cast<float>(config_.rms_norm_eps), false, last, stream);
            if (adapted) { return adapted_head(terms->head(), last, w.head(), logits, call.winners, lanes, scratch, stream); }
            if (eight_bit_) { return eight_bit_head(last, w.head(), logits, call.winners, scratch, stream); }
            (call.head_terms ? ops::rg16_head_terms : ops::rg16_head)(last, head_, cap(), w.head(), logits, call.winners, scratch, stream);
            return;
        }
        if (adapted) {
            ops::rmsnorm(from, final_norm_, static_cast<float>(config_.rms_norm_eps), false, last, stream);
            return adapted_head(terms->head(), last, nullptr, logits, nullptr, lanes, scratch, stream);
        }
        head(from, last, logits, call.head_terms, scratch, stream);
    }
}

ops::HeadCap TextTrunk::cap() const {
    return {static_cast<float>(config_.output_multiplier), static_cast<float>(config_.final_logit_softcap), route_.bf16_logits};
}

void TextTrunk::eight_bit_head(const Tensor& normed, const ops::HeadColumn* columns, Tensor& logits, ops::HeadWinner* winners, WorkspaceArena& scratch,
                               cudaStream_t stream) const {
    auto scope        = scratch.scope();
    const auto planes = ops::q8_g128_planes(scratch, H, normed.ne[1], ops::Q8G128Input::Bits16); // a prompt's last column too
    ops::q8_g128_encode(normed, planes, ops::Q8G128Input::Bits16, stream);
    ops::q8_g128_head(planes, head_, cap(), columns, logits, winners, scratch, stream);
}

void TextTrunk::adapted_head(const HeadLora& term, const Tensor& normed, const ops::HeadColumn* columns, Tensor& logits, ops::HeadWinner* winners, const ops::LoraLaneMask& lanes, WorkspaceArena& scratch,
                             cudaStream_t stream) const {
    // The sums before their cap, which the term joins as PEFT adds it; then the cap (and the rounding of --logits-dtype bf16) once.
    if (eight_bit_) {
        auto scope        = scratch.scope();
        const auto planes = ops::q8_g128_planes(scratch, H, normed.ne[1], ops::Q8G128Input::Bits16);
        ops::q8_g128_encode(normed, planes, ops::Q8G128Input::Bits16, stream);
        ops::q8_g128_linear(planes, ops::Q8G128Input::Bits16, head_, logits, stream);
    } else {
        ops::linear(normed, head_, logits, Policy::A16Only, scratch, stream);
    }
    add_head_lora(term, normed, logits, scratch, stream, lanes);
    if (winners != nullptr) { return kernels::softcap_winners(logits, cap(), columns, winners, scratch, stream); }
    kernels::softcap_fp32(logits, cap().multiplier, cap().cap, cap().bf16, stream);
}

void TextTrunk::head(const Tensor& columns, Tensor& normed, Tensor& logits, bool terms, WorkspaceArena& scratch, cudaStream_t stream) const {
    if (route_.lossless) { return head_lossless(columns, normed, logits, scratch, stream); }
    // The final norm's gain is its stored weight; the blocks' norms use 1 + weight.
    ops::rmsnorm(columns, final_norm_, static_cast<float>(config_.rms_norm_eps), false, normed, stream);
    if (eight_bit_) { return eight_bit_head(normed, nullptr, logits, nullptr, scratch, stream); }
    if (terms) { return ops::rg16_head_terms(normed, head_, cap(), nullptr, logits, nullptr, scratch, stream); }
    ops::linear(normed, head_, logits, Policy::A16Only, scratch, stream);
    kernels::softcap_fp32(logits, cap().multiplier, cap().cap, cap().bf16, stream);
}

void TextTrunk::head(const Tensor& columns, Tensor& logits, bool terms, DeviceSpan workspace, cudaStream_t stream) const {
    const std::size_t normed_bytes = (columns.bytes() + kAlignment - 1) / kAlignment * kAlignment;
    if (!workspace.data || workspace.bytes < normed_bytes || reinterpret_cast<std::uintptr_t>(workspace.data) % kAlignment != 0 ||
        columns.ne[0] != H || logits.ne[1] != columns.ne[1]) {
        throw std::invalid_argument("Muse Glimmer: an invalid head call");
    }
    auto* const base = static_cast<std::byte*>(workspace.data);
    Tensor normed(base, DType::BF16, {H, columns.ne[1]});
    WorkspaceArena scratch(DeviceSpan{base + normed_bytes, workspace.bytes - normed_bytes}); // throws where it falls short
    if (const LoraTerms* const adapter = call_lora(false); adapter != nullptr && adapter->head().present()) { // a scored text meets no gate
        ops::rmsnorm(columns, final_norm_, static_cast<float>(config_.rms_norm_eps), false, normed, stream);
        return adapted_head(adapter->head(), normed, nullptr, logits, nullptr, {}, scratch, stream);
    }
    head(columns, normed, logits, terms, scratch, stream);
}

} // namespace infernix::models::muse_glimmer
