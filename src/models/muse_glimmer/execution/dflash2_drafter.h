#pragma once

// Muse Glimmer 1.5's DFlash2 drafter (--spec dflash2 --draft-model; docs/maintainer/dflash.md): the companion's five
// sliding-window layers with dynamic convolutions (models/dflash2/backbone.h, NVFP4 projections throughout) over a
// context ring a lane of K/V projected from the target's outputs of blocks 1, 13, 25, 37 and 49, drafting from the
// target's embedding and head with the conditional candidate selector.
//
// - Context: committed columns only. A verify call's columns are projected at the round's commit, each lane its accepted
//   count; a prompt call's at its own.
// - Draft: one block of 16 a lane, the anchor and 15 masks at F .. F + 15 against the ring's [F - 2047, F), and the head's top
//   16 at each mask column. A drafter of trees gives the host the selector's whole lattice, the law of each candidate after each
//   of the step before (ops::candidate_selector_lattice); it may rank only the block's first positions. One of a fixed length gives
//   the selector's path: the greedy one, or for a sampled request a draw with the Gumbel noise of the target's own draw at that
//   position. The drafter decides only proposals: verification keeps a draft only when it equals the target's own token.
// - The candidates come from a 2-bit copy of the target's head, fitted at load, with the best rows rescored exactly
//   (ops::screened_head_topk); without it (--no-head-screens), from the whole head.
//
// The host owns each lane's frontier; the drafter holds no per-request state beside the rings. With graphs, the drafts and
// the commits of every shape are captured, so a round costs three launches.

#include "core/arena.h"
#include "core/cyclic_kv_cache.h"
#include "core/decode_graph.h"
#include "infernix/ops/sampling.h"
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
    // chain's verification commits from, of kMaxCommitColumns over its lanes. `trees`: it drafts for trees.
    static constexpr std::uint32_t kMaxCommitColumns = 128;
    DFlash2Drafter(const DraftParameters& parameters, const artifact::MaterializedArtifact& companion,
                   const artifact::MaterializedArtifact& target, std::uint32_t context, std::uint32_t lanes,
                   std::uint32_t prompt_rows, std::uint32_t verify_width, bool screened, bool trees, cudaStream_t stream);
    DFlash2Drafter(const DFlash2Drafter&)            = delete;
    DFlash2Drafter& operator=(const DFlash2Drafter&) = delete;

    [[nodiscard]] static std::size_t device_bytes(std::uint32_t context, std::uint32_t lanes, std::uint32_t prompt_rows,
                                                  std::uint32_t verify_width, bool screened, bool trees);

    // Captures the draft of every batch and its commit at each of `widths` the batch can take; `verified`: where every call of `width` columns
    // a lane writes its outputs (tap rows [F, width * lanes], lane by lane). `trees`: the columns of the tree calls, whose accepted ones
    // commit_paths takes; `depths`: the positions a draft for trees may rank.
    void capture(const void* verified, std::span<const std::uint32_t> widths, std::span<const std::uint32_t> trees,
                 std::span<const std::uint32_t> depths, cudaStream_t stream);

    // A lane about to draft from its last committed token.
    struct Anchor {
        std::uint32_t lane     = 0;
        std::uint32_t frontier = 0; // the anchor's position: the committed columns before it are in the ring
        TokenId token          = 0;
        float temperature      = 0.0F;
        std::uint64_t seed     = 0;
        // Of a draft for trees: the lane's limits on a sampled token.
        std::int32_t top_k = 0;
        float top_p = 1.0F, min_p = 0.0F;
    };
    // Enqueues a block for each anchor. Without trees, row r's 15 drafts are then drafts(r), on the device in stream order and on the
    // host (host_drafts) once the stream is synchronized. With them the block's first `depth` positions are ranked, and candidates(r)
    // and law(r) hold the row's lattice.
    void draft(std::span<const Anchor> anchors, cudaStream_t stream, std::uint32_t depth = kDrafts);
    [[nodiscard]] Tensor drafts(std::uint32_t batch) const noexcept {
        return Tensor(drafts_, DType::I32, {kDrafts, static_cast<int>(batch)});
    }
    [[nodiscard]] std::span<const TokenId> host_drafts(std::size_t row) const noexcept {
        return {static_cast<const TokenId*>(pinned_.data()) + row * kDrafts, static_cast<std::size_t>(kDrafts)};
    }
    // [depth][16] and [depth][16 predecessors][16].
    [[nodiscard]] const TokenId* candidates(std::size_t row) const noexcept {
        return static_cast<const TokenId*>(pinned_.data()) + row * depth_ * kCandidates;
    }
    [[nodiscard]] const float* law(std::size_t row) const noexcept {
        return static_cast<const float*>(pinned_.data()) + kLawAt + row * depth_ * kCandidates * kCandidates;
    }

    // Row r's first `count` of its `width` columns, from position `first`, into its lane's ring.
    struct Commit {
        std::uint32_t lane = 0, first = 0, count = 0;
    };
    void commit(std::span<const Commit> rows, const void* verified, std::uint32_t width, cudaStream_t stream);
    // A tree call's accepted columns: columns[i] of the call goes to position first + i of the lane.
    struct Path {
        std::uint32_t lane = 0, first = 0;
        std::uint32_t base = 0; // the lane's first column of the call
        std::span<const std::uint8_t> columns; // from there
    };
    void commit_paths(std::span<const Path> paths, const void* verified, std::uint32_t columns, cudaStream_t stream);
    // The part of the next commit that depends on no count, the projected and normalized columns: ahead of it, with nothing else of the
    // drafter's between them.
    void project(std::size_t rows, const void* verified, std::uint32_t width, cudaStream_t stream);
    void project_paths(const void* verified, std::uint32_t columns, cudaStream_t stream);
    // A round ended without its commit: what was projected ahead belongs to no later one.
    void forget_projection() noexcept { projected_ = {}; }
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
    // lane_planes()' bytes: a key and a value a position of the window, in each layer.
    static constexpr std::size_t kLaneRingBytes = std::size_t{2} * kDraftLayers * kTargetWindow * kDraftKvWidth * sizeof(std::uint16_t);
    [[nodiscard]] std::size_t ring_bytes() const noexcept { return ring_bytes_; }
    [[nodiscard]] std::size_t allocated_bytes() const noexcept { return memory_.bytes; }

private:
    struct Regions;
    static constexpr std::uint32_t kPathColumns = 16; // of a row of commit_paths' stores
    static constexpr std::size_t kLawAt = std::size_t{kMaxLanes} * kDrafts * kCandidates; // the words of pinned_ before the lattices' laws
    [[nodiscard]] static Regions regions(std::uint32_t context, std::uint32_t lanes, std::uint32_t prompt_rows,
                                         std::uint32_t verify_width, bool screened, bool trees,
                                         CyclicKVCacheLayout* ring);
    struct Graph {
        DecodeGraphDefinition definition;
        DecodeGraphExecutable executable;
    };
    void run_draft(std::int32_t batch, std::int32_t depth, cudaStream_t stream);
    // materialize is both: the features projected and normalized, and their keys and values in the rings.
    void project_features(const void* features, std::int32_t width, std::int32_t batch, cudaStream_t stream);
    void store_context(std::int32_t width, std::int32_t batch, std::uint32_t min_count, std::uint32_t max_count, cudaStream_t stream);
    void store_rows(const Tensor& context, std::uint32_t min_count, std::uint32_t max_count, cudaStream_t stream);
    // The same of a tree call: all its columns, then `batch` rows of kPathColumns, column i the projected one path_columns()[i].
    void project_tree(const void* features, std::int32_t columns, cudaStream_t stream);
    void store_paths(std::int32_t batch, cudaStream_t stream);
    void project_into(const void* features, Tensor& projected, Tensor& context, cudaStream_t stream);
    void write_paths(std::size_t rows, cudaStream_t stream);
    [[nodiscard]] std::int32_t* path_columns() const noexcept { return commit_ + path_words_; }
    void materialize(const void* features, std::int32_t width, std::int32_t batch, std::uint32_t min_count,
                     std::uint32_t max_count, cudaStream_t stream);
    void write_commit(std::span<const Commit> rows, std::uint32_t width, cudaStream_t stream);
    // The captured calls of `rows` rows of `width` verified columns; null: they run eagerly. `rows` 0: a tree call's projection.
    struct CommitGraphs {
        std::uint32_t rows = 0, width = 0;
        Graph project, store;
    };
    [[nodiscard]] CommitGraphs* commit_graphs(std::size_t rows, const void* verified, std::uint32_t width) const noexcept;
    void launch_projection(std::size_t rows, const void* verified, std::uint32_t width, cudaStream_t stream);
    struct Projected { // by project() or, with 0 rows, project_paths(), until the next commit
        const void* verified = nullptr;
        std::size_t rows     = 0;
        std::uint32_t width  = 0;
    } projected_;

    std::uint32_t context_, lanes_, prompt_rows_, verify_width_;
    models::dflash2::Operands operands_;
    Weight embedding_, head_;
    std::optional<Weight> screen_; // the head's 2-bit copy, in memory_
    DeviceBuffer memory_;
    PinnedHostBuffer pinned_; // the drafts [8][15], or the candidates and laws of the lanes' lattices
    std::size_t ring_bytes_ = 0;
    std::unique_ptr<CyclicKVCache> ring_;
    std::vector<CyclicKVCacheLayerView> layers_;
    std::unique_ptr<WorkspaceArena> work_;
    // Device words: the round's anchors, frontiers, valid columns and lanes (64 words each), the commit's counts and lanes
    // (64 each), positions and a path's columns, the block's ids and positions, and the drafts, candidates and their law.
    std::int32_t *round_ = nullptr, *commit_ = nullptr, *ids_ = nullptr, *positions_ = nullptr;
    std::int32_t *drafts_ = nullptr, *candidates_ = nullptr;
    float* law_ = nullptr;
    ops::SamplingConfig* configs_ = nullptr;
    bool trees_;
    std::uint32_t depth_    = kDrafts; // the last draft's
    std::size_t path_words_ = 0;

    std::vector<std::uint32_t> depths_;                // the captured drafts'
    std::vector<std::unique_ptr<Graph>> draft_graphs_; // [depths_][batch - 1]
    std::vector<std::unique_ptr<CommitGraphs>> commit_graphs_;
    std::vector<std::unique_ptr<Graph>> path_graphs_; // commit_paths' stores: [rows - 1]
    const void* verified_ = nullptr;
    std::vector<std::int32_t> commit_words_;
};

} // namespace infernix::models::muse_glimmer
