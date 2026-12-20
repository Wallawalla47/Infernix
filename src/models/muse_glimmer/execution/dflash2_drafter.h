#pragma once

// Muse Glimmer 1.5's DFlash2 drafter (--spec dflash2 --draft-model; docs/maintainer/dflash.md): the companion's five
// sliding-window layers with dynamic convolutions (models/dflash2/backbone.h, NVFP4 projections throughout) over a
// context ring a lane of K/V projected from the target's outputs of blocks 1, 13, 25, 37 and 49, drafting from the
// target's embedding and head with the conditional candidate selector.
//
// - Context: committed columns only. A verify call's columns are projected at the round's commit, each lane its accepted
//   count; a prompt call's at its own.
// - Draft: one block of 16 a lane, the anchor and 15 masks at F .. F + 15 against the ring's [F - 2047, F), the head's top
//   16 at each mask column and the selector's path, with each draft's temperature-1 probability: the greedy path, or for a
//   sampled request a draw with the Gumbel noise of the target's own draw at that position. The drafter decides only
//   proposals: verification keeps a draft only when it equals the target's own token.
// - The candidates come from a 2-bit copy of the target's head, fitted at load, with the best rows rescored exactly
//   (ops::screened_head_topk); without it (--no-head-screens), from the whole head.
//
// The host owns each lane's frontier; the drafter holds no per-request state beside the rings. With graphs, the draft and
// the commit of every batch are captured, so a round costs three launches.

#include "core/arena.h"
#include "core/cyclic_kv_cache.h"
#include "core/decode_graph.h"
#include "infernix/ops/sampling.h"
#include "infernix/ops/speculative_tree.h"
#include "models/dflash2/backbone.h"
#include "models/muse_glimmer/execution/dflash2_parameters.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <span>
#include <vector>

namespace infernix::models::muse_glimmer {

class DFlash2Drafter {
public:
    static constexpr std::int32_t kWidth           = static_cast<std::int32_t>(kDraftBlock);
    static constexpr std::int32_t kDrafts          = kWidth - 1;
    static constexpr std::int32_t kCandidates      = static_cast<std::int32_t>(kDraftSelectorTopK);
    static constexpr std::uint32_t kMaxLanes       = 8;
    static constexpr std::size_t kFeatureRowBytes  = kDraftFeatureRowBytes;
    static constexpr std::uint32_t kContextColumns = kTargetWindow; // the last committed columns a block can read

    // `prompt_rows`: the widest prompt call whose outputs enter the context. `verify_width`: the most columns a lane that a
    // verification commits from, of kMaxCommitColumns over its lanes.
    static constexpr std::uint32_t kMaxCommitColumns = 128, kMaxCommitRows = 16;
    DFlash2Drafter(const DraftParameters& parameters, const artifact::MaterializedArtifact& companion,
                   const artifact::MaterializedArtifact& target, std::uint32_t context, std::uint32_t lanes,
                   std::uint32_t prompt_rows, std::uint32_t verify_width, bool screened, bool trees, cudaStream_t stream);
    DFlash2Drafter(const DFlash2Drafter&)            = delete;
    DFlash2Drafter& operator=(const DFlash2Drafter&) = delete;

    [[nodiscard]] static std::size_t device_bytes(std::uint32_t context, std::uint32_t lanes, std::uint32_t prompt_rows,
                                                  std::uint32_t verify_width, bool screened, bool trees);

    // Captures the draft of every batch and its commit at each of `widths` the batch can take; `verified`: where every call of `width` columns
    // a lane writes its outputs (tap rows [F, width * lanes], lane by lane). `splits`: the numbers of rows over the lanes' a commit of
    // `split_width` columns a row may have besides.
    void capture(const void* verified, std::span<const std::uint32_t> widths, std::span<const std::uint32_t> splits, std::uint32_t split_width,
                 cudaStream_t stream);

    // A lane about to draft from its last committed token.
    struct Anchor {
        std::uint32_t lane     = 0;
        std::uint32_t frontier = 0; // the anchor's position: the committed columns before it are in the ring
        TokenId token          = 0;
        float temperature      = 0.0F;
        std::uint64_t seed     = 0;
    };
    // Enqueues a block for each anchor. Row r's 15 drafts are then drafts(r), on the device in stream order and on the
    // host (host_drafts, confidence) once the stream is synchronized.
    void draft(std::span<const Anchor> anchors, cudaStream_t stream);
    [[nodiscard]] Tensor drafts(std::uint32_t batch) const noexcept {
        return Tensor(drafts_, DType::I32, {kDrafts, static_cast<int>(batch)});
    }
    [[nodiscard]] std::span<const TokenId> host_drafts(std::size_t row) const noexcept {
        return {static_cast<const TokenId*>(pinned_.data()) + row * kDrafts, static_cast<std::size_t>(kDrafts)};
    }
    [[nodiscard]] std::span<const float> confidence(std::size_t row) const noexcept {
        return {static_cast<const float*>(pinned_.data()) + kMaxLanes * kDrafts + row * kDrafts,
                static_cast<std::size_t>(kDrafts)};
    }

    // With trees: enqueues the tree of the last draft's one row over its first `depth` positions: its drafts as the main chain and
    // side paths of their likeliest alternatives, `nodes` columns with the anchor and `paths` paths at most. On the host
    // (tree_row, tree_drafts: column c's token at c - 1) once the stream is synchronized.
    void build_tree(std::uint32_t depth, std::uint32_t nodes, std::uint32_t paths, cudaStream_t stream);
    [[nodiscard]] const ops::SpeculativeTreeRow& tree_row() const noexcept {
        return *reinterpret_cast<const ops::SpeculativeTreeRow*>(static_cast<const std::byte*>(pinned_.data()) + kTreeAt);
    }
    [[nodiscard]] std::span<const TokenId> tree_drafts() const noexcept {
        return {reinterpret_cast<const TokenId*>(static_cast<const std::byte*>(pinned_.data()) + kTreeAt + sizeof(ops::SpeculativeTreeRow)), kTreeDrafts};
    }

    // Row r's first `count` of its `width` columns, from position `first`, into its lane's ring. Several rows may continue one lane.
    struct Commit {
        std::uint32_t lane = 0, first = 0, count = 0;
    };
    void commit(std::span<const Commit> rows, const void* verified, std::uint32_t width, cudaStream_t stream);
    // The part of the next commit of `rows` rows that depends on no count, the projected and normalized columns: ahead of it, with
    // nothing else of the drafter's between them.
    void project(std::size_t rows, const void* verified, std::uint32_t width, cudaStream_t stream);
    // Rows of one prompt call, row r's columns from r * width of `features` on: commits of as many rows as kMaxCommitColumns holds.
    void append_rows(std::span<const Commit> rows, const void* features, std::uint32_t width, cudaStream_t stream);
    // One lane's prompt columns [first, first + count), consecutive rows of `features`; only the last kContextColumns
    // enter.
    void append(std::uint32_t lane, std::uint32_t first, std::uint32_t count, const void* features, cudaStream_t stream);

    // The rings, for a lane's state image: part p of lane l is `bytes` at device + l * bytes.
    struct LanePlane {
        std::byte* device = nullptr;
        std::size_t bytes = 0;
    };
    [[nodiscard]] std::vector<LanePlane> lane_planes() const;
    [[nodiscard]] std::size_t ring_bytes() const noexcept { return ring_bytes_; }
    [[nodiscard]] std::size_t allocated_bytes() const noexcept { return memory_.bytes; }
    [[nodiscard]] std::size_t graph_count() const noexcept { return draft_graphs_.size() + 2 * (commit_graphs_.size() + split_graphs_.size()); }

private:
    struct Regions;
    static constexpr std::size_t kTreeDrafts = static_cast<std::size_t>(ops::kSpeculativeTreeMaxNodes) - 1;
    static constexpr std::size_t kTreeAt     = kMaxLanes * kDrafts * 8; // of pinned_, past the drafts and their probabilities
    [[nodiscard]] static Regions regions(std::uint32_t context, std::uint32_t lanes, std::uint32_t prompt_rows,
                                         std::uint32_t verify_width, bool screened, bool trees,
                                         CyclicKVCacheLayout* ring);
    struct Graph {
        DecodeGraphDefinition definition;
        DecodeGraphExecutable executable;
    };
    void run_draft(std::int32_t batch, cudaStream_t stream);
    // materialize is both: the features projected and normalized, and their keys and values in the rings.
    void project_features(const void* features, std::int32_t width, std::int32_t batch, cudaStream_t stream);
    void store_context(std::int32_t width, std::int32_t batch, std::uint32_t min_count, std::uint32_t max_count, cudaStream_t stream);
    void materialize(const void* features, std::int32_t width, std::int32_t batch, std::uint32_t min_count,
                     std::uint32_t max_count, cudaStream_t stream);
    void write_commit(std::span<const Commit> rows, std::uint32_t width, cudaStream_t stream);
    // The captured calls of `rows` rows of `width` verified columns; null: they run eagerly.
    struct CommitGraphs {
        Graph project, store;
    };
    [[nodiscard]] CommitGraphs* commit_graphs(std::size_t rows, const void* verified, std::uint32_t width) const noexcept;
    void launch_projection(std::size_t rows, const void* verified, std::uint32_t width, cudaStream_t stream);
    struct Projected { // by project(), until the next commit
        const void* verified = nullptr;
        std::size_t rows     = 0;
        std::uint32_t width  = 0;
    } projected_;

    std::uint32_t context_, lanes_, prompt_rows_, verify_width_;
    models::dflash2::Operands operands_;
    Weight embedding_, head_;
    std::optional<Weight> screen_; // the head's 2-bit copy, in memory_
    DeviceBuffer memory_;
    PinnedHostBuffer pinned_; // the drafts [8][15], then their probabilities, then a tree's row and drafts
    std::size_t ring_bytes_ = 0;
    std::unique_ptr<CyclicKVCache> ring_;
    std::vector<CyclicKVCacheLayerView> layers_;
    std::unique_ptr<WorkspaceArena> work_;
    // Device words: the round's anchors, frontiers, valid columns and lanes (64 words each), the commit's counts and lanes
    // (64 each) and positions, the block's ids and positions, and the drafts, candidates, their law and confidence.
    std::int32_t *round_ = nullptr, *commit_ = nullptr, *ids_ = nullptr, *positions_ = nullptr;
    std::int32_t *drafts_ = nullptr, *candidates_ = nullptr;
    float *law_ = nullptr, *confidence_ = nullptr;
    ops::SamplingConfig* configs_ = nullptr;
    // With trees: a one-row draft's head scores [16, 15] and projections [rank, 15], and the tree op's outputs.
    struct TreeBuffers {
        void *scores = nullptr, *projected = nullptr, *extent = nullptr, *drafts = nullptr, *candidates = nullptr, *law = nullptr,
             *row = nullptr, *masks = nullptr, *valid = nullptr;
    } tree_;

    std::vector<std::unique_ptr<Graph>> draft_graphs_;         // [batch - 1]
    std::vector<std::unique_ptr<CommitGraphs>> commit_graphs_; // [width's index][batch - 1], null beyond the columns
    std::vector<std::unique_ptr<CommitGraphs>> split_graphs_;  // [split_rows_]
    std::vector<std::uint32_t> split_rows_;
    std::uint32_t split_width_ = 0;
    const void* verified_ = nullptr;
    std::vector<std::uint32_t> commit_widths_; // the captured commits'
    std::vector<std::int32_t> commit_words_;
};

} // namespace infernix::models::muse_glimmer
