#include "models/muse_glimmer/execution/dflash2_drafter.h"

#include "artifact/views.h"
#include "core/device.h"
#include "core/layout.h"
#include "core/pinned_upload.h"
#include "core/plan_exceeded.h"
#include "infernix/ops/candidate_selector.h"
#include "infernix/ops/context_kv_materialize.h"
#include "infernix/ops/linear.h"
#include "infernix/ops/linear_topk.h"
#include "infernix/ops/prepare_masked_block.h"
#include "infernix/ops/rg16_linear.h"
#include "infernix/ops/rmsnorm.h"
#include "infernix/ops/rope.h"
#include "infernix/ops/screened_head.h"
#include "infernix/ops/q8_g128.h"
#include "models/muse_glimmer/execution/text_kernels.h"

#include <algorithm>
#include <array>
#include <stdexcept>
#include <utility>

namespace infernix::models::muse_glimmer {
namespace {

constexpr int H = kTargetHiddenSize, I = kTargetIntermediate, D = kTargetHeadDim, V = kTargetVocabSize;
constexpr int F = static_cast<int>(kDraftFeatureWidth), Rank = static_cast<int>(kDraftSelectorRank);
constexpr std::size_t kSlack = 256;
constexpr int kWordStep      = 64; // words of an operand's 256-byte slot
constexpr auto kA16          = ops::LinearPolicy::A16Only;

constexpr models::dflash2::Geometry kGeometry{.hidden        = H,
                                              .heads         = static_cast<int>(kTargetQueryHeads),
                                              .kv_heads      = static_cast<int>(kDraftKvHeads),
                                              .head_dim      = D,
                                              .intermediate  = I,
                                              .conv_group    = static_cast<int>(kDraftConvGroup),
                                              .window        = kTargetWindow,
                                              .rms_norm_eps  = kDraftNormEps,
                                              .rope_theta    = kDraftRopeTheta,
                                              .mask_token_id = static_cast<int>(kDraftMaskToken),
                                              .mask          = ops::SlidingWindowMask::Symmetric,
                                              .nvfp4_gate_up = models::dflash2::Nvfp4GateUp::LinearThenSwiGlu,
                                              .projections   = QType::NVFP4,
                                              .outputs       = QType::NVFP4,
                                              .terms_from    = {.gate_up = 16, .down = 17, .attention = 17}};

Weight matrix(const artifact::MaterializedArtifact& storage, const artifact::ParameterReference& ref) {
    return device_native_weight(artifact::bind_view(ref, storage), 1.F);
}
Tensor weights(const artifact::MaterializedArtifact& storage, const artifact::ParameterReference& ref,
               std::initializer_list<int> shape) {
    return weight_tensor(artifact::bind_view(ref, storage), shape);
}

// Rows [first, first + rows) of an NVFP4 parent, whole 128-row scale tiles: what the context materializer reads.
Weight parent_rows(const Weight& parent, int first, int rows) {
    Weight out = parent;
    out.qdata  = static_cast<const std::byte*>(parent.qdata) + static_cast<std::size_t>(first) * parent.k / 2;
    out.scales = static_cast<const std::byte*>(parent.scales) + static_cast<std::size_t>(first) * parent.k / 16;
    out.n = out.shape[0] = out.padded_shape[0] = rows;
    return out;
}

// Fills of more columns project the target's features from two 4-bit terms instead of 16-bit activations: faster there,
// while 256 columns gain nothing and draft slightly worse.
constexpr int kTermsFrom = 256;

std::size_t workspace_bytes(std::uint32_t context, int lanes, std::uint32_t prompt_rows, std::uint32_t verify_width,
                            bool screened, bool trees) {
    constexpr int W = DFlash2Drafter::kWidth, K = DFlash2Drafter::kDrafts, C = DFlash2Drafter::kCandidates;
    std::size_t bytes = models::dflash2::materialize_bytes(
        kGeometry, kDraftLayers, F, static_cast<int>(std::min(prompt_rows, DFlash2Drafter::kContextColumns)), 1);
    for (int b = 1; b <= lanes; ++b) {
        const int columns = K * b;
        const std::size_t branches =
            models::dflash2::branch_bytes(kGeometry, models::dflash2::block_terms(kGeometry, W, b, context), W * b);
        const std::size_t head =
            screened ? ops::screened_head_topk_workspace_bytes(columns) + kSlack
                     : static_cast<std::size_t>(V) * columns * 4 + kSlack +
                           std::max(std::max(ops::rg16_linear_workspace_bytes(V, H, columns), ops::q8_g128_planes_bytes(H, columns, ops::Q8G128Input::Bits16)),
                                    ops::logits_topk_workspace_capacity_bytes(V, 1, columns)) + kSlack;
        const std::size_t selector =
            std::max(trees ? 0 : ops::candidate_selector_path_workspace_capacity_bytes(1, K, 1, b),
                     ops::linear_workspace_capacity_bytes(QType::BF16, Rank, H, kA16, 1, columns)) + kSlack;
        const std::size_t tail = (static_cast<std::size_t>(H) * columns * 2 + kSlack) * (trees ? 2 : 1) +
                                 (static_cast<std::size_t>(C) * columns * 4 + kSlack) +
                                 (static_cast<std::size_t>(Rank) * columns * 2 + kSlack) + std::max(head, selector);
        const std::size_t block = static_cast<std::size_t>(H) * W * b * 2 + kSlack + std::max(branches, tail);
        const int verified = static_cast<int>(DFlash2Drafter::kMaxCommitColumns / static_cast<std::uint32_t>(b)); // a prompt group's
        bytes = std::max({bytes, block, models::dflash2::materialize_bytes(kGeometry, kDraftLayers, F, verified, b)});
    }
    // A wide fill's feature projection: its output and the terms of its inputs.
    const int fill = static_cast<int>(std::min(prompt_rows, DFlash2Drafter::kContextColumns));
    if (fill > kTermsFrom) {
        bytes = std::max(bytes, static_cast<std::size_t>(H) * fill * 2 + 2 * kSlack +
                                    ops::linear_workspace_capacity_bytes(QType::NVFP4, H, F, ops::LinearPolicy::AllowA4Residual, 1, fill));
    }
    if (trees) { // a tree call's columns, and its accepted ones in rows
        constexpr int kColumns = static_cast<int>(DFlash2Drafter::kMaxCommitColumns);
        bytes = std::max(bytes, static_cast<std::size_t>(H) * kColumns * 2 + kSlack + models::dflash2::materialize_bytes(kGeometry, kDraftLayers, F, 16, kColumns / 16));
    }
    return bytes + (1ULL << 20);
}

} // namespace

struct DFlash2Drafter::Regions {
    LayoutRegion ring, words, configs, screen, workspace;
    std::size_t round = 0, commit = 0, path = 0, ids = 0, positions = 0, drafts = 0, candidates = 0, law = 0;
    std::size_t bytes = 0;
};

DFlash2Drafter::Regions DFlash2Drafter::regions(std::uint32_t context, std::uint32_t lanes, std::uint32_t prompt_rows,
                                                std::uint32_t verify_width, bool screened, bool trees, CyclicKVCacheLayout* ring) {
    if (!context || context > kTargetMaxContext || !lanes || lanes > kMaxLanes || !prompt_rows || prompt_rows > context ||
        !verify_width || verify_width > kMaxCommitColumns) {
        throw std::invalid_argument("Muse DFlash2: invalid context, lanes or prompt call width");
    }
    Regions out;
    LayoutBuilder cache;
    const auto layout = plan_cyclic_kv_cache(cache, kDraftLayers, kTargetWindow, kGeometry.kv_heads, D,
                                             static_cast<int>(lanes));
    if (ring != nullptr) { *ring = layout; }
    std::size_t words = 0;
    const auto take   = [&](std::size_t count) {
        const std::size_t at = words;
        words += (count + kWordStep - 1) / kWordStep * kWordStep;
        return at;
    };
    const std::size_t columns = static_cast<std::size_t>(kWidth) * lanes, drafts = static_cast<std::size_t>(kDrafts) * lanes;
    out.round      = take(4 * kWordStep);
    out.path       = 2 * kWordStep + std::max(std::min(prompt_rows, kContextColumns), kMaxCommitColumns);
    out.commit     = take(out.path + kMaxCommitColumns);
    out.ids        = take(columns);
    out.positions  = take(columns);
    out.drafts     = take(drafts);
    out.candidates = take(kCandidates * drafts);
    out.law        = take(kCandidates * drafts * (trees ? kCandidates : 1));
    LayoutBuilder all;
    out.ring      = all.add(cache.finish(256), 256, "Muse DFlash2 context rings");
    out.words     = all.add(words * 4, 256, "Muse DFlash2 words");
    out.configs   = all.add(sizeof(ops::SamplingConfig) * lanes, 256, "Muse DFlash2 selector configs");
    if (screened) { out.screen = all.add(ops::screened_head_screen_bytes(V, H), 256, "Muse DFlash2 head screen"); }
    out.workspace = all.add(workspace_bytes(context, static_cast<int>(lanes), prompt_rows, verify_width, screened, trees), 256, "Muse DFlash2 workspace");
    out.bytes     = all.finish(256);
    return out;
}

std::size_t DFlash2Drafter::device_bytes(std::uint32_t context, std::uint32_t lanes, std::uint32_t prompt_rows,
                                         std::uint32_t verify_width, bool screened, bool trees) {
    return regions(context, lanes, prompt_rows, verify_width, screened, trees, nullptr).bytes;
}

DFlash2Drafter::DFlash2Drafter(const DraftParameters& ref, const artifact::MaterializedArtifact& companion,
                               const artifact::MaterializedArtifact& target, std::uint32_t context, std::uint32_t lanes,
                               std::uint32_t prompt_rows, std::uint32_t verify_width, bool screened, bool trees, cudaStream_t stream)
    : context_(context), lanes_(lanes), prompt_rows_(prompt_rows), verify_width_(verify_width), embedding_(matrix(target, ref.target_embedding)),
      head_(matrix(target, ref.target_head)), memory_(device_bytes(context, lanes, prompt_rows, verify_width, screened, trees)),
      pinned_((trees ? kLawAt * (1 + kCandidates) : std::size_t{kMaxLanes} * kDrafts) * 4), trees_(trees) {
    static_assert(sizeof(TokenId) == 4 && sizeof(float) == 4);
    operands_.rope                 = ops::prepare_rope(D, kDraftRopeTheta);
    operands_.feature_projection   = matrix(companion, ref.feature_projection);
    operands_.context_norm         = weights(companion, ref.context_norm, {H});
    operands_.final_norm           = weights(companion, ref.final_norm, {H});
    operands_.selector_hidden      = matrix(companion, ref.selector_hidden);
    operands_.predecessor_codebook = weights(companion, ref.predecessor_codebook, {Rank, V});
    operands_.successor_codebook   = weights(companion, ref.successor_codebook, {Rank, V});
    for (const auto& w : ref.layers) {
        models::dflash2::LayerOperands layer;
        layer.input_norm           = weights(companion, w.input_norm, {H});
        layer.post_attention_norm  = weights(companion, w.post_attention_norm, {H});
        layer.query_key_value      = matrix(companion, w.query_key_value);
        constexpr int kKeys        = static_cast<int>(kDraftKvWidth);
        layer.context_key          = parent_rows(layer.query_key_value, static_cast<int>(kDraftQWidth), kKeys);
        layer.context_value        = parent_rows(layer.query_key_value, static_cast<int>(kDraftQWidth) + kKeys, kKeys);
        layer.query_norm           = weights(companion, w.query_norm, {D});
        layer.key_norm             = weights(companion, w.key_norm, {D});
        layer.output               = matrix(companion, w.output);
        layer.gate_up              = matrix(companion, w.gate_up);
        layer.down                 = matrix(companion, w.down);
        layer.attention_base       = weights(companion, w.attention_base, {H, 2, 2});
        layer.mlp_base             = weights(companion, w.mlp_base, {H, 2, 2});
        layer.attention_projection = matrix(companion, w.attention_projection);
        layer.mlp_projection       = matrix(companion, w.mlp_projection);
        operands_.layers.push_back(std::move(layer));
    }

    CyclicKVCacheLayout layout;
    const Regions r = regions(context, lanes, prompt_rows, verify_width, screened, trees, &layout);
    memory_.fill(0); // finite rings for every slot a block may read before its context lands
    const DeviceSpan all{memory_.p, memory_.bytes};
    ring_bytes_ = r.ring.bytes;
    ring_       = std::make_unique<CyclicKVCache>(r.ring.bind(all), layout);
    for (std::uint32_t l = 0; l < ring_->layer_count(); ++l) { layers_.push_back(ring_->layer_view(l)); }
    auto* words = static_cast<std::int32_t*>(r.words.bind(all).data);
    round_      = words + r.round;
    commit_     = words + r.commit;
    ids_        = words + r.ids;
    positions_  = words + r.positions;
    drafts_     = words + r.drafts;
    candidates_ = words + r.candidates;
    law_        = reinterpret_cast<float*>(words + r.law);
    path_words_ = r.path;
    configs_    = static_cast<ops::SamplingConfig*>(r.configs.bind(all).data);
    work_       = std::make_unique<WorkspaceArena>(r.workspace.bind(all));
    if (screened) {
        screen_ = ops::screened_head_screen(r.screen.bind(all).data, V, H);
        ops::screened_head_fit(head_, *screen_, stream);
    }
    commit_words_.resize(path_words_ + kMaxCommitColumns);
    CUDA_CHECK(cudaStreamSynchronize(stream));
}

void DFlash2Drafter::capture(const void* verified, std::span<const std::uint32_t> widths, std::span<const std::uint32_t> trees,
                             std::span<const std::uint32_t> depths, cudaStream_t stream) {
    if (std::ranges::any_of(widths, [&](std::uint32_t w) { return w == 0 || w > verify_width_; }) || trees.empty() == trees_ ||
        std::ranges::any_of(trees, [](std::uint32_t columns) { return columns == 0 || columns > kMaxCommitColumns; })) {
        throw std::invalid_argument("Muse DFlash2: an invalid verification width");
    }
    // One eager call loads every kernel of a shape; the capture then repeats its launches without running them.
    std::array<Anchor, kMaxLanes> anchors{};
    std::array<Commit, kMaxLanes> commits{};
    for (std::uint32_t l = 0; l < lanes_; ++l) { anchors[l].lane = commits[l].lane = l; }
    const auto capture_to = [&](Graph& graph, auto&& launches) {
        CUDA_CHECK(cudaStreamSynchronize(stream));
        graph.definition.capture(stream, launches);
        graph.executable.instantiate(graph.definition);
        graph.executable.upload(stream);
        CUDA_CHECK(cudaStreamSynchronize(stream));
    };
    std::vector<std::unique_ptr<Graph>> drafts; // used only once all are there: draft() below runs without them
    for (const std::uint32_t depth : depths) {
        for (std::uint32_t b = 1; b <= lanes_; ++b) {
            draft(std::span(anchors).first(b), stream, depth);
            drafts.push_back(std::make_unique<Graph>());
            capture_to(*drafts.back(), [&] { run_draft(static_cast<int>(b), static_cast<int>(depth), stream); });
        }
    }
    depths_.assign(depths.begin(), depths.end());
    draft_graphs_ = std::move(drafts);
    for (const std::uint32_t width : widths) {
        for (std::uint32_t b = 1; b <= lanes_ && b * width <= kMaxCommitColumns; ++b) {
            // No committed column: the launches change no ring row.
            const auto columns = static_cast<std::int32_t>(width);
            const int batch    = static_cast<int>(b);
            write_commit(std::span(commits).first(b), width, stream);
            materialize(verified, columns, batch, 0, width, stream);
            auto graphs   = std::make_unique<CommitGraphs>();
            graphs->rows  = b;
            graphs->width = width;
            capture_to(graphs->project, [&] { project_features(verified, columns, batch, stream); });
            capture_to(graphs->store, [&] { store_context(columns, batch, 0, width, stream); });
            commit_graphs_.push_back(std::move(graphs));
        }
    }
    for (const std::uint32_t columns : trees) {
        project_tree(verified, static_cast<std::int32_t>(columns), stream);
        auto graphs   = std::make_unique<CommitGraphs>();
        graphs->width = columns;
        capture_to(graphs->project, [&] { project_tree(verified, static_cast<std::int32_t>(columns), stream); });
        commit_graphs_.push_back(std::move(graphs));
    }
    for (std::uint32_t b = 1; b <= lanes_ && !trees.empty(); ++b) {
        write_commit(std::span(commits).first(b), kPathColumns, stream);
        write_paths(b, stream);
        store_paths(static_cast<int>(b), stream);
        path_graphs_.push_back(std::make_unique<Graph>());
        capture_to(*path_graphs_.back(), [&] { store_paths(static_cast<int>(b), stream); });
    }
    verified_ = verified;
}

// Captured: device state and words only.
void DFlash2Drafter::run_draft(std::int32_t batch, std::int32_t depth, cudaStream_t s) {
    constexpr int W = kWidth, C = kCandidates;
    const int K = depth, columns = K * batch;
    work_->reset();
    const auto words = [&](int slot) { return Tensor(round_ + slot * kWordStep, DType::I32, {batch}); };
    const Tensor anchors = words(0), frontiers = words(1), valid = words(2), slots = words(3);
    Tensor ids(ids_, DType::I32, {W, batch}), positions(positions_, DType::I32, {W, batch});
    ops::prepare_masked_block(anchors, frontiers, valid, kGeometry.mask_token_id, ids, positions, s);
    Tensor residual = work_->alloc(DType::BF16, {H, W, batch});
    Tensor embedded = residual.view({H, W * batch});
    kernels::embedding(ids_, embedding_, embedded, s);
    const Tensor block = models::dflash2::block(operands_, kGeometry, residual, positions, valid, slots, layers_,
                                                {0, context_}, *work_, s);
    // The ranked positions of each lane, one after another.
    Tensor hidden = block;
    if (K != kDrafts && batch == 1) {
        hidden = block.slice(1, 0, K);
    } else if (K != kDrafts) {
        hidden = work_->alloc(DType::BF16, {H, columns});
        constexpr std::size_t kRow = static_cast<std::size_t>(H) * 2;
        CUDA_CHECK(cudaMemcpy2DAsync(hidden.data, K * kRow, block.data, kDrafts * kRow, K * kRow, static_cast<std::size_t>(batch), cudaMemcpyDeviceToDevice, s));
    }
    Tensor candidates(candidates_, DType::I32, {C, columns});
    Tensor scores = work_->alloc(DType::FP32, {C, columns});
    // The head's own products: the target's multiplier and softcap are not the drafter's.
    if (screen_) {
        ops::screened_head_topk(hidden, head_, *screen_, V, {}, candidates, scores, *work_, s);
    } else {
        auto scope    = work_->scope();
        Tensor logits = work_->alloc(DType::FP32, {V, columns});
        if (head_.qtype == QType::Q8_G128_FP16) {
            auto encoded      = work_->scope();
            const auto planes = ops::q8_g128_planes(*work_, H, columns, ops::Q8G128Input::Bits16);
            ops::q8_g128_encode(hidden, planes, ops::Q8G128Input::Bits16, s);
            ops::q8_g128_linear(planes, ops::Q8G128Input::Bits16, head_, logits, s);
        } else {
            ops::rg16_linear(hidden, head_, logits, *work_, s);
        }
        ops::logits_topk(logits, V, candidates, scores, *work_, s);
    }
    Tensor projected = work_->alloc(DType::BF16, {Rank, columns});
    ops::linear(hidden, operands_.selector_hidden, projected, operands_.selector_policy, *work_, s);
    if (trees_) {
        Tensor law(law_, DType::FP32, {C, C, K, batch});
        ops::candidate_selector_lattice(candidates.view({C, K, batch}), scores.view({C, K, batch}), projected.view({Rank, K, batch}), anchors,
                                        operands_.predecessor_codebook, operands_.successor_codebook, frontiers, configs_, law, s);
        const PinnedResult results[] = {{pinned_.data(), candidates_, candidates.bytes()},
                                        {static_cast<float*>(pinned_.data()) + kLawAt, law_, law.bytes()}};
        store_pinned_group(results, s); // by the SMs: a snapshot on its way to the Host may hold the copy engine for milliseconds
        return;
    }
    Tensor drafts(drafts_, DType::I32, {K, batch}), law(law_, DType::FP32, {C, K, batch});
    ops::candidate_selector_path(candidates.view({C, K, batch}), scores.view({C, K, batch}), projected.view({Rank, K, batch}),
                                 anchors, operands_.predecessor_codebook, operands_.successor_codebook, frontiers, configs_,
                                 drafts, law, nullptr, *work_, s, 0.0F, true);
    const PinnedResult result{pinned_.data(), drafts_, drafts.bytes()};
    store_pinned_group({&result, 1}, s);
}

// models::dflash2::materialize in two calls, with its buffers in its order: the context behind the projection, in both.
void DFlash2Drafter::project_features(const void* features, std::int32_t width, std::int32_t batch, cudaStream_t s) {
    const int cells = width * batch;
    work_->reset();
    Tensor projected = work_->alloc(DType::BF16, {H, cells});
    Tensor context; // allocated behind the projection's own workspace
    project_into(features, projected, context, s);
}

void DFlash2Drafter::project_tree(const void* features, std::int32_t columns, cudaStream_t s) {
    work_->reset();
    // Where store_paths finds it, whatever the call's columns.
    Tensor context   = work_->alloc(DType::BF16, {H, static_cast<int>(kMaxCommitColumns)}).slice(1, 0, columns);
    Tensor projected = work_->alloc(DType::BF16, {H, columns});
    project_into(features, projected, context, s);
}

void DFlash2Drafter::project_into(const void* features, Tensor& projected, Tensor& context, cudaStream_t s) {
    const int cells = projected.ne[1];
    const Tensor columns(const_cast<void*>(features), DType::BF16, {F, cells});
    ops::linear(columns, operands_.feature_projection, projected,
                cells > kTermsFrom ? ops::LinearPolicy::AllowA4Residual : ops::LinearPolicy::A16Only, *work_, s);
    if (context.data == nullptr) { context = work_->alloc(DType::BF16, {H, cells}); }
    ops::rmsnorm(projected, operands_.context_norm, kGeometry.rms_norm_eps, false, context, s);
}

void DFlash2Drafter::store_context(std::int32_t width, std::int32_t batch, std::uint32_t min_count, std::uint32_t max_count, cudaStream_t s) {
    work_->reset();
    (void)work_->alloc(DType::BF16, {H, width * batch});
    store_rows(work_->alloc(DType::BF16, {H, width, batch}), min_count, max_count, s);
}

void DFlash2Drafter::store_paths(std::int32_t batch, cudaStream_t s) {
    work_->reset();
    const Tensor context = work_->alloc(DType::BF16, {H, static_cast<int>(kMaxCommitColumns)});
    Tensor rows          = work_->alloc(DType::BF16, {H, static_cast<int>(kPathColumns) * batch});
    kernels::take_rows(context, path_columns(), rows, s);
    store_rows(rows.view({H, static_cast<int>(kPathColumns), batch}), 0, kPathColumns, s);
}

void DFlash2Drafter::store_rows(const Tensor& context, std::uint32_t min_count, std::uint32_t max_count, cudaStream_t s) {
    const int width = context.ne[1], batch = context.ne[2];
    std::array<ops::ContextKVMaterializeLayerView, kDraftLayers> layers;
    for (std::size_t l = 0; l < layers.size(); ++l) {
        const auto& layer = operands_.layers[l];
        layers[l]         = {layer.context_key, layer.context_value, layer.key_norm, layers_[l]};
    }
    ops::context_kv_materialize(context, Tensor(commit_ + 2 * kWordStep, DType::I32, {width, batch}), Tensor(commit_, DType::I32, {batch}),
                                Tensor(commit_ + kWordStep, DType::I32, {batch}), layers, kGeometry.rope_theta, {min_count, max_count}, *work_, s,
                                kGeometry.rms_norm_eps);
}

void DFlash2Drafter::materialize(const void* features, std::int32_t width, std::int32_t batch, std::uint32_t min_count,
                                 std::uint32_t max_count, cudaStream_t s) {
    project_features(features, width, batch, s);
    store_context(width, batch, min_count, max_count, s);
}

void DFlash2Drafter::draft(std::span<const Anchor> anchors, cudaStream_t stream, std::uint32_t depth) {
    if (anchors.empty() || anchors.size() > lanes_ || depth == 0 || depth > static_cast<std::uint32_t>(kDrafts) || (!trees_ && depth != kDrafts)) {
        throw std::logic_error("Muse DFlash2: an invalid draft batch");
    }
    std::array<std::int32_t, 4 * kWordStep> words{};
    std::array<ops::SamplingConfig, kMaxLanes> configs{};
    for (std::size_t r = 0; r < anchors.size(); ++r) {
        const Anchor& a = anchors[r];
        if (a.token < 0 || a.token >= V || a.lane >= lanes_ || a.frontier >= context_) {
            throw std::logic_error("Muse DFlash2: a proposal outside its committed context");
        }
        words[r]                 = a.token;
        words[kWordStep + r]     = static_cast<std::int32_t>(a.frontier);
        words[2 * kWordStep + r] = static_cast<std::int32_t>(std::min<std::uint32_t>(kWidth, context_ - a.frontier));
        words[3 * kWordStep + r] = static_cast<std::int32_t>(a.lane);
        configs[r].temperature     = std::max(a.temperature, 0.0F);
        configs[r].seed            = a.seed;
        configs[r].full_vocabulary = a.temperature > 0.0F; // couple_draws reads the seed and the temperature
        configs[r].top_k           = a.top_k;
        configs[r].top_p           = a.top_p;
        configs[r].min_p           = a.min_p;
    }
    depth_ = depth;
    projected_ = {};
    upload_pinned(round_, words.data(), sizeof(words), stream);
    upload_pinned(configs_, configs.data(), anchors.size() * sizeof(configs[0]), stream);
    if (const auto captured = std::ranges::find(depths_, depth); captured != depths_.end()) {
        draft_graphs_[static_cast<std::size_t>(captured - depths_.begin()) * lanes_ + anchors.size() - 1]->executable.launch(stream);
    } else {
        run_draft(static_cast<std::int32_t>(anchors.size()), static_cast<std::int32_t>(depth), stream);
    }
}

void DFlash2Drafter::write_commit(std::span<const Commit> rows, std::uint32_t width, cudaStream_t stream) {
    for (std::size_t r = 0; r < rows.size(); ++r) {
        const Commit& row = rows[r];
        if (row.lane >= lanes_ || row.count > width || row.count > context_ - std::min(row.first, context_)) {
            throw std::logic_error("Muse DFlash2: committed columns outside the target's call");
        }
        commit_words_[r]             = static_cast<std::int32_t>(row.count);
        commit_words_[kWordStep + r] = static_cast<std::int32_t>(row.lane);
        for (std::uint32_t i = 0; i < width; ++i) { // the columns past the count repeat its last position
            commit_words_[2 * kWordStep + r * width + i] =
                static_cast<std::int32_t>(row.first + std::min(i, std::max(row.count, 1U) - 1));
        }
    }
    upload_pinned(commit_, commit_words_.data(), (2 * kWordStep + rows.size() * width) * 4, stream);
}

void DFlash2Drafter::write_paths(std::size_t rows, cudaStream_t stream) {
    upload_pinned(path_columns(), commit_words_.data() + path_words_, rows * kPathColumns * 4, stream);
}

void DFlash2Drafter::commit(std::span<const Commit> rows, const void* verified, std::uint32_t width, cudaStream_t stream) {
    if (rows.empty() || rows.size() > lanes_ || width == 0 || width > verify_width_ || rows.size() * width > kMaxCommitColumns) {
        throw std::logic_error("Muse DFlash2: an invalid commit batch");
    }
    write_commit(rows, width, stream);
    const Projected ahead = std::exchange(projected_, {});
    if (ahead.verified != verified || ahead.rows != rows.size() || ahead.width != width) { launch_projection(rows.size(), verified, width, stream); }
    if (CommitGraphs* const graphs = commit_graphs(rows.size(), verified, width)) {
        graphs->store.executable.launch(stream);
    } else {
        store_context(static_cast<std::int32_t>(width), static_cast<std::int32_t>(rows.size()), 0, width, stream);
    }
}

void DFlash2Drafter::commit_paths(std::span<const Path> paths, const void* verified, std::uint32_t columns, cudaStream_t stream) {
    if (paths.empty() || !trees_ || columns == 0 || columns > kMaxCommitColumns ||
        std::ranges::any_of(paths, [&](const Path& p) { return std::ranges::any_of(p.columns, [&](std::uint8_t c) { return p.base + c >= columns; }); })) {
        throw std::logic_error("Muse DFlash2: accepted columns outside their call");
    }
    const Projected ahead = std::exchange(projected_, {});
    if (ahead.verified != verified || ahead.rows != 0 || ahead.width != columns) { launch_projection(0, verified, columns, stream); }
    constexpr std::size_t kRows = kMaxCommitColumns / kPathColumns; // of a store
    std::array<Commit, kRows> rows{};
    std::size_t count  = 0;
    const auto store = [&] {
        write_commit(std::span(rows).first(count), kPathColumns, stream);
        write_paths(count, stream);
        if (count <= path_graphs_.size() && verified == verified_) {
            path_graphs_[count - 1]->executable.launch(stream);
        } else {
            store_paths(static_cast<std::int32_t>(count), stream);
        }
        count = 0;
    };
    for (const Path& path : paths) {
        for (std::size_t at = 0; at < path.columns.size(); at += kPathColumns) {
            const auto part = path.columns.subspan(at, std::min<std::size_t>(kPathColumns, path.columns.size() - at));
            for (std::size_t i = 0; i < kPathColumns; ++i) { // the columns past the count repeat its last one
                commit_words_[path_words_ + count * kPathColumns + i] = static_cast<std::int32_t>(path.base + part[std::min(i, part.size() - 1)]);
            }
            rows[count++] = {path.lane, path.first + static_cast<std::uint32_t>(at), static_cast<std::uint32_t>(part.size())};
            if (count == kRows) { store(); }
        }
    }
    if (count != 0) { store(); }
}

DFlash2Drafter::CommitGraphs* DFlash2Drafter::commit_graphs(std::size_t rows, const void* verified, std::uint32_t width) const noexcept {
    const auto captured = std::ranges::find_if(commit_graphs_, [&](const auto& g) { return g->rows == rows && g->width == width; });
    return verified != verified_ || captured == commit_graphs_.end() ? nullptr : captured->get();
}

void DFlash2Drafter::launch_projection(std::size_t rows, const void* verified, std::uint32_t width, cudaStream_t stream) {
    if (CommitGraphs* const graphs = commit_graphs(rows, verified, width)) {
        graphs->project.executable.launch(stream);
    } else if (rows == 0) {
        project_tree(verified, static_cast<std::int32_t>(width), stream);
    } else {
        project_features(verified, static_cast<std::int32_t>(width), static_cast<std::int32_t>(rows), stream);
    }
}

void DFlash2Drafter::project(std::size_t rows, const void* verified, std::uint32_t width, cudaStream_t stream) {
    if (rows == 0 || rows > lanes_ || width == 0 || rows * width > kMaxCommitColumns) {
        throw std::logic_error("Muse DFlash2: an invalid commit batch");
    }
    launch_projection(rows, verified, width, stream);
    projected_ = {verified, rows, width};
}

void DFlash2Drafter::project_paths(const void* verified, std::uint32_t columns, cudaStream_t stream) {
    if (!trees_ || columns == 0 || columns > kMaxCommitColumns) { throw std::logic_error("Muse DFlash2: an invalid tree call"); }
    launch_projection(0, verified, columns, stream);
    projected_ = {verified, 0, columns};
}

void DFlash2Drafter::append_rows(std::span<const Commit> rows, const void* features, std::uint32_t width, cudaStream_t stream) {
    if (width == 0 || width > kMaxCommitColumns) { throw std::logic_error("Muse DFlash2: an invalid prompt group"); }
    projected_             = {};
    const std::size_t most = std::min<std::size_t>(kMaxCommitColumns / width, lanes_);
    for (std::size_t first = 0; first < rows.size(); first += most) {
        const auto unit = rows.subspan(first, std::min(most, rows.size() - first));
        write_commit(unit, width, stream);
        materialize(static_cast<const std::byte*>(features) + first * width * kFeatureRowBytes, static_cast<std::int32_t>(width),
                    static_cast<std::int32_t>(unit.size()), 0, width, stream);
    }
}

void DFlash2Drafter::append(std::uint32_t lane, std::uint32_t first, std::uint32_t count, const void* features,
                            cudaStream_t stream) {
    if (count == 0) { return; }
    const std::uint32_t kept = std::min(count, kContextColumns), skipped = count - kept;
    if (!within_plan(kept <= prompt_rows_)) { throw PlanExceeded("Muse DFlash2: a prompt call wider than planned"); }
    const Commit row{lane, first + skipped, kept};
    projected_ = {};
    write_commit({&row, 1}, kept, stream);
    materialize(static_cast<const std::byte*>(features) + skipped * kFeatureRowBytes, static_cast<std::int32_t>(kept), 1, kept,
                kept, stream);
}

std::vector<DFlash2Drafter::LanePlane> DFlash2Drafter::lane_planes() const {
    std::vector<LanePlane> out;
    for (const auto& layer : layers_) {
        for (const Tensor* plane : {&layer.k, &layer.v}) {
            out.push_back({static_cast<std::byte*>(plane->data), plane->bytes() / lanes_});
        }
    }
    return out;
}

} // namespace infernix::models::muse_glimmer
