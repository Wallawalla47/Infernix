#include "models/muse_glimmer/vision/cuda_stage.h"

#include "artifact/views.h"
#include "models/muse_glimmer/vision/media_preparation.h"
#include "infernix/ops/gelu.h"
#include "infernix/ops/layer_norm.h"
#include "infernix/ops/linear.h"
#include "infernix/ops/residual_add.h"
#include "infernix/ops/softmax_attention.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>

namespace infernix::models::muse_glimmer::vision {
namespace {
constexpr std::uint32_t H = kCudaVisionHidden, F = 8960, adapter = 4096, llm = 6656;
constexpr std::uint32_t kMlpRows = 4096; // an MLP runs in slices, so its wide activations stay this small
constexpr std::uint32_t kTermsRows = 512; // fc1_policy()

std::int32_t dim(std::uint32_t value) {
    if (!value || value > std::numeric_limits<std::int32_t>::max()) {
        throw std::invalid_argument("invalid device vision dimension");
    }
    return static_cast<std::int32_t>(value);
}

// The MLP's first matrix takes its inputs as three 4-bit terms, 16 bits' precision; an encode of fewer rows has little to gain.
ops::LinearPolicy fc1_policy(std::uint32_t rows) {
    return rows >= kTermsRows ? ops::LinearPolicy::AllowA4Residual : ops::LinearPolicy::A16Only;
}

// The terms' planes, whose rows Linear pads to whole tiles of 128: more than `rows` of them, so only Linear can size them.
std::size_t fc1_workspace_bytes(std::uint32_t rows) {
    return ops::linear_workspace_capacity_bytes(QType::NVFP4, F, H, fc1_policy(rows), 1,
                                                dim(std::min(rows, kMlpRows)));
}

Tensor matrix(const std::uint16_t* data, std::uint32_t width, std::uint32_t rows) {
    return {const_cast<std::uint16_t*>(data), DType::BF16, {dim(width), dim(rows)}};
}

Tensor vector(const std::uint16_t* data, std::uint32_t width) {
    return {const_cast<std::uint16_t*>(data), DType::BF16, {dim(width)}};
}

const std::uint16_t* bias_or_norm(const artifact::ParameterReference& param,
    const artifact::MaterializedArtifact& store) {
    const auto view = artifact::bind_view(param, store);
    const auto slice = contiguous_weight_region(view);
    const auto& p = *slice.parent;
    if (!p.device || view.shape.size() != 1 || p.geometry.layout != QuantLayout::Contiguous ||
            p.geometry.format != QType::BF16) {
        throw artifact::ArtifactError("Muse CUDA bias and norm require device-visible BF16 vectors");
    }
    return reinterpret_cast<const std::uint16_t*>(p.device + slice.begin * 2);
}

CudaVisionNorm norm_ref(const Affine& a, const artifact::MaterializedArtifact& store) {
    return {bias_or_norm(a.weight, store), bias_or_norm(a.bias, store)};
}

CudaVisionAffine affine_ref(const Affine& a, const artifact::MaterializedArtifact& store) {
    // The W4A16 matrix keeps its stored multiplier: no activation scale to divide by.
    const auto view = artifact::bind_view(a.weight, store);
    const bool nv   = contiguous_weight_region(view).parent->geometry.format == QType::NVFP4_MUL;
    return {device_native_weight(view, nv ? 1.0F : 0.0F), bias_or_norm(a.bias, store)};
}

void norm_cuda(CudaVisionNorm n, const Tensor& input, Tensor& output, cudaStream_t stream) {
    ops::layer_norm(input, vector(n.weight, H), vector(n.bias, H), 1e-5F, output, stream);
}

bool layer_buffers(const CudaTowerLayer& l, const std::uint16_t* residual, const Tensor& segments, const CudaVisionGeometry& g) {
    return residual && segments.data && g.cosine && g.sine && l.qkv.bias && l.attention_out.bias && l.fc1.bias && l.fc2.bias &&
           l.norm1.weight && l.norm1.bias && l.norm2.weight && l.norm2.bias;
}

void launch_mx(const CudaVisionAffine& affine, const std::uint16_t* input, std::uint16_t* output,
    std::uint32_t rows, MxActivation mx, std::span<std::byte> scratch, cudaStream_t stream) {
    if (!try_packed_vision_mxfp8_sm120a(affine.matrix, input, affine.bias, output, rows, mx, scratch, stream)) {
        throw std::runtime_error("Muse Glimmer: the vision tower's MXFP8 projections need an SM120 device");
    }
}

bool bf16_site(const Weight& w, int n, int k) {
    return w.qdata && w.qtype == QType::BF16 && w.layout == QuantLayout::Contiguous &&
           w.ndim == 2 && w.n == n && w.k == k;
}

} // namespace

CudaTowerLayer bind_cuda_layer(const TowerBindings& tower, std::size_t i, const artifact::MaterializedArtifact& store) {
    const auto& l = tower.parameters.layers.at(i);
    const auto& qkv = tower.qkv.at(i);
    return {{device_native_weight(artifact::bind_view(qkv.matrix, store)), bias_or_norm(qkv.bias, store)},
            affine_ref(l.attention_output, store), affine_ref(l.fc1, store), affine_ref(l.fc2, store),
            norm_ref(l.norm1, store), norm_ref(l.norm2, store), l.full_attention};
}

CudaTowerProjector bind_cuda_projector(const TowerBindings& b, const artifact::MaterializedArtifact& store) {
    const auto& p = b.parameters;
    return {norm_ref(p.post_norm, store),
            device_native_weight(artifact::bind_view(p.adapter_fc1, store)),
            device_native_weight(artifact::bind_view(p.adapter_fc2, store)),
            device_native_weight(artifact::bind_view(p.projection, store))};
}

CudaTowerWeights bind_cuda_tower(const TowerBindings& b, const artifact::MaterializedArtifact& store) {
    const auto& p = b.parameters;
    CudaTowerWeights weights{
        .embedding = {device_native_weight(artifact::bind_view(p.patch_embedding, store)),
                      device_native_weight(artifact::bind_view(p.position_embedding, store)),
                      norm_ref(p.pre_norm, store)},
        .projector = bind_cuda_projector(b, store),
    };
    for (std::size_t i = 0; i < weights.layers.size(); ++i) { weights.layers[i] = bind_cuda_layer(b, i, store); }
    return weights;
}

CudaLayerScratchSize cuda_layer_scratch_size(const CudaTowerLayer& l, std::uint32_t rows, MxActivation mx) {
    (void)dim(rows);
    if (l.qkv.matrix.n != 3 * H || l.qkv.matrix.k != H || l.attention_out.matrix.n != H ||
            l.attention_out.matrix.k != H || l.fc1.matrix.n != F || l.fc1.matrix.k != H ||
            l.fc2.matrix.n != H || l.fc2.matrix.k != F) {
        throw std::invalid_argument("Muse CUDA vision layer projection site geometry differs from the release");
    }
    const auto cap = std::max({packed_linear_cuda_workspace(l.qkv.matrix, rows, mx),
                              packed_linear_cuda_workspace(l.attention_out.matrix, rows, mx),
                              packed_linear_cuda_workspace(l.fc2.matrix, std::min(rows, kMlpRows), mx),
                              fc1_workspace_bytes(rows)});
    return {std::size_t(rows) * (3 * H) + std::max(std::size_t(rows) * (3 * H), std::size_t(std::min(rows, kMlpRows)) * F), cap};
}

CudaLayerScratchSize cuda_tower_capacity(std::uint32_t rows, MxActivation mx) {
    const std::size_t n = rows, slice = std::min(rows, kMlpRows);
    const auto codec    = [&](std::size_t elements) { return mx == MxActivation::DynamicE4M3 ? elements + elements / 32 : 0; };
    return {std::max({n * (3 * H) + std::max(n * (3 * H), slice * F), n * (2 * H), cuda_projector_scratch_elements(rows, rows / 4)}),
            std::max({codec(n * H), codec(slice * F), fc1_workspace_bytes(rows)})};
}

std::size_t cuda_attention_workspace_bytes(std::uint32_t rows) {
    const auto n = dim(rows);
    return ops::packed_softmax_attention_workspace_capacity_bytes({kCudaVisionDim, kCudaVisionHeads, kCudaVisionHeads}, 1, n, 1,
                                                                  std::max(n / 4, 1));
}

void cuda_tower_layer(const CudaTowerLayer& l, std::uint16_t* residual, const CudaVisionGeometry& g, MxActivation mx,
    std::span<std::uint16_t> scratch, std::span<std::byte> codec, WorkspaceArena& tiles, cudaStream_t stream) {
    const std::uint32_t rows = g.rows;
    const auto budget        = cuda_layer_scratch_size(l, rows, mx);
    const Tensor& segments   = l.global ? g.global : g.window;
    if (!layer_buffers(l, residual, segments, g) || scratch.size() < budget.bf16_elements ||
            codec.size() < budget.codec_bytes || residual == scratch.data()) {
        throw std::invalid_argument("invalid Muse CUDA tower layer buffers");
    }
    const auto h = std::size_t(rows) * H;
    auto* normed = scratch.data();
    auto* qkv_or_ff = normed + h;
    auto* attended = qkv_or_ff + std::max(std::size_t(rows) * (3 * H), std::size_t(std::min(rows, kMlpRows)) * F);
    auto* out = attended + h;
    auto x = matrix(residual, H, rows), normed_t = matrix(normed, H, rows), out_t = matrix(out, H, rows);
    norm_cuda(l.norm1, x, normed_t, stream);
    launch_mx(l.qkv, normed, qkv_or_ff, rows, mx, codec, stream);
    cuda_vision_rotate(qkv_or_ff, g.cosine, g.sine, rows, stream);
    {
        constexpr auto D = static_cast<std::int32_t>(kCudaVisionDim), heads = static_cast<std::int32_t>(kCudaVisionHeads);
        const auto plane = [&](std::size_t at) { // Q, K and V of a row lie side by side
            Tensor t(qkv_or_ff + at * H, DType::BF16, {D, heads, dim(rows)});
            t.nb[2] = static_cast<std::int64_t>(3 * H * sizeof(std::uint16_t));
            return t;
        };
        Tensor heads_out(attended, DType::BF16, {D, heads, dim(rows)});
        ops::packed_softmax_attention(plane(0), plane(1), plane(2), {D, heads, heads},
                                      static_cast<float>(1.0 / std::sqrt(static_cast<double>(D))), segments, tiles, heads_out,
                                      stream);
    }
    launch_mx(l.attention_out, attended, out, rows, mx, codec, stream);
    ops::residual_add(out_t, x, stream);

    // The Q/K/V rows are done with: their place is the MLP's. The codec scratch is idle between two MXFP8 projections, so the
    // first matrix's planes go there.
    const auto policy = fc1_policy(rows);
    norm_cuda(l.norm2, x, normed_t, stream);
    for (std::uint32_t at = 0; at < rows; at += kMlpRows) {
        const auto n = std::min(kMlpRows, rows - at);
        auto mid     = matrix(qkv_or_ff, F, n);
        WorkspaceArena planes(DeviceSpan{codec.data(), codec.size()});
        ops::linear(matrix(normed + std::size_t(at) * H, H, n), l.fc1.matrix, mid, policy, planes, stream);
        cuda_vision_bias_gelu(qkv_or_ff, l.fc1.bias, n, F, stream);
        launch_mx(l.fc2, qkv_or_ff, out + std::size_t(at) * H, n, mx, codec, stream);
    }
    ops::residual_add(out_t, x, stream);
}

std::size_t cuda_projector_scratch_elements(std::uint32_t rows, std::uint32_t projected) {
    (void)dim(rows); (void)dim(projected);
    if (projected > rows / 4) { throw std::invalid_argument("Muse CUDA projection row count exceeds merge"); }
    return std::size_t(rows) * H + std::size_t(projected) * (4 * H + 2 * adapter);
}

void cuda_tower_projector(const CudaTowerProjector& p, const std::uint16_t* residual,
    const CudaPoolTaps* taps, std::uint16_t* output, std::uint32_t rows, std::uint32_t projected,
    std::span<std::uint16_t> scratch, cudaStream_t stream) {
    const auto need = cuda_projector_scratch_elements(rows, projected);
    if (!residual || !taps || !output || !p.post_norm.weight || !p.post_norm.bias || residual == output ||
            scratch.size() < need || scratch.data() == residual || scratch.data() == output ||
            !bf16_site(p.fc1, adapter, 4 * H) || !bf16_site(p.fc2, adapter, adapter) || !bf16_site(p.output, llm, adapter)) {
        throw std::invalid_argument("invalid Muse CUDA projection shape or scratch");
    }
    auto* normed = scratch.data();
    auto* merged = normed + std::size_t(rows) * H;
    auto* mid1 = merged + std::size_t(projected) * 4 * H;
    auto* mid2 = mid1 + std::size_t(projected) * adapter;
    auto n = matrix(normed, H, rows), m = matrix(merged, 4 * H, projected);
    auto a = matrix(mid1, adapter, projected), b = matrix(mid2, adapter, projected), out = matrix(output, llm, projected);
    norm_cuda(p.post_norm, matrix(residual, H, rows), n, stream);
    cuda_vision_merge(normed, taps, merged, rows, projected, stream);
    ops::linear(m, p.fc1, a, stream);
    ops::gelu(a, ops::GeluMode::Exact, stream);
    ops::linear(a, p.fc2, b, stream);
    ops::gelu(b, ops::GeluMode::Exact, stream);
    ops::linear(b, p.output, out, stream);
    cuda_perception_rms(output, projected, stream);
}

CudaLayerScratchSize cuda_tower_scratch_size(const CudaTowerWeights& weights,
    const CudaVisionGeometry& g, MxActivation mx) {
    if (!bf16_site(weights.embedding.patch, H, kPatchElements) || !bf16_site(weights.embedding.position, 1024, H)) {
        throw std::invalid_argument("Muse CUDA embedding requires the official BF16 patch and learned position tables");
    }
    CudaLayerScratchSize cap{std::max(std::size_t(g.rows) * (2 * H),
                                    cuda_projector_scratch_elements(g.rows, g.projected)), 0};
    for (std::size_t i = 0; i < weights.layers.size(); ++i) {
        if (weights.layers[i].global != (i % 4 == 3 || i == 49)) {
            throw std::invalid_argument("Muse CUDA global/window block schedule differs from release");
        }
        const auto layer = cuda_layer_scratch_size(weights.layers[i], g.rows, mx);
        cap.bf16_elements = std::max(cap.bf16_elements, layer.bf16_elements);
        cap.codec_bytes = std::max(cap.codec_bytes, layer.codec_bytes);
    }
    return cap;
}

void cuda_tower_encode(const CudaTowerWeights& weights, const CudaVisionGeometry& g, const std::uint8_t* source_patches,
    std::uint16_t* residual, std::uint16_t* output, MxActivation mx, std::span<std::uint16_t> scratch,
    std::span<std::byte> codec_scratch, WorkspaceArena& tiles, cudaStream_t stream,
    const std::function<void(std::size_t)>& before, std::size_t begin, std::size_t end) {
    if (begin >= end || end > kTowerStages) { throw std::invalid_argument("invalid Muse CUDA vision tower stages"); }
    const auto need = cuda_tower_scratch_size(weights, g, mx);
    const auto& embed = weights.embedding;
    if (!source_patches || !residual || !output || !g.global.data || !g.window.data || !g.cosine || !g.sine ||
            !g.embed_schedule || !g.merge_schedule || !embed.pre_norm.weight || !embed.pre_norm.bias ||
            residual == output || residual == scratch.data() || output == scratch.data() ||
            scratch.size() < need.bf16_elements || codec_scratch.size() < need.codec_bytes) {
        throw std::invalid_argument("invalid Muse CUDA full private vision tower buffers");
    }
    if (begin == 0) {
        auto* patch_or_sorted = scratch.data();
        auto* raster = patch_or_sorted + std::size_t(g.rows) * H;
        cuda_vision_cast_patches(source_patches, patch_or_sorted, g.rows, g.patch_bytes, stream);
        auto projected = matrix(raster, H, g.rows);
        ops::linear(matrix(patch_or_sorted, kPatchElements, g.rows), embed.patch, projected, stream);
        cuda_vision_embed_positions(raster, static_cast<const std::uint16_t*>(embed.position.qdata), g.embed_schedule,
                                   patch_or_sorted, g.rows, stream);
        auto residual_t = matrix(residual, H, g.rows);
        norm_cuda(embed.pre_norm, matrix(patch_or_sorted, H, g.rows), residual_t, stream);
    }
    for (std::size_t i = std::max<std::size_t>(begin, 1) - 1; i < std::min(end - 1, weights.layers.size()); ++i) {
        if (before) { before(i); }
        cuda_tower_layer(weights.layers[i], residual, g, mx, scratch, codec_scratch, tiles, stream);
    }
    if (end == kTowerStages) {
        cuda_tower_projector(weights.projector, residual, g.merge_schedule, output, g.rows, g.projected, scratch, stream);
    }
}

} // namespace infernix::models::muse_glimmer::vision
