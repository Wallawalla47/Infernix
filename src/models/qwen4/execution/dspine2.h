#pragma once

// Tencent's DSpine2 drafter of Qwen4-35B-A3B (docs/maintainer/dspine2.md): one proposal of a lane's block of 7 drafts
// from its committed context (the last three positions' features in the Program's ring, written by materialize) and
// the target's own state at that point (its paged K/V of layers 23/27/31/35/39 at the positions its indexer selects,
// and its Gated DeltaNet states of layers 34 and 38), then the full head's candidates, rescored by the causal tail
// corrector step by step. The Program owns the ring, the features and every io word; the drafter owns no tables
// and no state (its tables of the target's head and embedding are the Parameters').
//
// It runs in the Program's DFlash2 round machinery (DFlash2ContextCall / DFlash2ProposalCall, the round geometry of
// dspine2_round_config): its drafts, candidates, laws and confidences have DFlash2's layout.

#include "core/arena.h"
#include "core/cyclic_kv_cache.h"
#include "core/device.h"
#include "core/linear_attention_state.h"
#include "core/tensor.h"
#include "infernix/ops/dspine2.h"
#include "infernix/ops/qsa.h"
#include "models/qwen4/config.h"
#include "models/qwen4/execution/dflash2.h"
#include "models/qwen4/execution/dspine2_operands.h"
#include "models/qwen4/execution/parameters.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <vector>

namespace infernix::models::qwen4::execution {

struct ForwardKV;

// A Program stream idle while the drafter proposes, and four events of the drafter's own: each bridge hop forks two
// branches onto it (fork, fork, join, join). Null stream: the hop runs in order.
struct DSpine2SideStream {
    cudaStream_t stream = nullptr;
    std::array<cudaEvent_t, 4> events{};
};

class DSpine2 {
public:
    // `ring`: the Program's one-layer feature ring (dspine2_round_config). `kv` and `gdn`: the target's paged K/V and
    // Gated DeltaNet states, whose slots and table rows are the lanes'. An anchor outside the vocabulary writes
    // kErrorTokenId to the Program's `error` word.
    DSpine2(const Parameters& parameters, const DSpine2Config& config, DeviceContext& device, WorkspaceArena& work,
            CyclicKVCacheLayerView ring, const ForwardKV& kv, const LinearAttentionStatePool& gdn,
            std::uint32_t max_context, std::uint32_t* error, DSpine2SideStream side = {});

    // Stores each row's committed columns' features in the ring (the last kRing of them).
    void materialize(const DFlash2ContextCall& call);
    // One proposal per row (call.width - 1 drafts of the block's 7; the slots are the lanes: ring, state slot and KV
    // table row alike).
    void propose(const DFlash2ProposalCall& call);
    // The same proposal in pieces, for a graph that may stop early (capture_gated_chain): everything before the tail,
    // then its steps 0, 1, ... in order, each reading the token drafted by the one before.
    void propose_block(const DFlash2ProposalCall& call);
    void propose_tail(std::int32_t step) { tail_(step); }
    // A one-row proposal's tree (DFlash2 trees' rounds): the chain and its side leaves (candidate_chain_tree).
    void build_tree(const DFlash2TreeCall& call);
    // Pass 1's candidates as token ids (the proposal head's rows mapped by its token ids; the text head's unchanged).
    void remap_candidates(Tensor& candidates, cudaStream_t stream);

    // Workspace of propose at up to max_batch rows (from the configuration alone: every projection's workspace is the
    // largest of its BF16, Q8 and NVFP4 forms').
    [[nodiscard]] static std::size_t workspace_bytes(const TextConfig& text, std::int32_t max_batch,
                                                     std::uint32_t max_context, std::uint32_t candidates);

private:
    // The head's FP32 logits of every row (the proposal head, or the text head as the target runs it unscreened).
    void pass_one(const Tensor& hidden, Tensor& logits);
    // A screened head's listed rows a column (at least `ranks` of them) and their exact logits (screened_head_rows).
    void pass_one_listed(const Tensor& hidden, std::int32_t ranks, Tensor& rows, Tensor& logits, Tensor& counts,
                         WorkspaceArena& workspace, cudaStream_t stream);
    // Pass 1's rows: the proposal head's (--lm-head-draft) or the vocabulary's.
    [[nodiscard]] std::int32_t head_rows() const;

    const Parameters& parameters_;
    const DSpine2Operands& p_;
    const DSpine2Config& config_;
    DeviceContext& device_;
    WorkspaceArena& work_;
    DSpine2SideStream side_;
    ops::DSpine2Ring ring_;
    std::vector<ops::DSpine2TargetKV> qsa_; // target layers 23, 27, 31, 35, 39 (lanes' table rows filled per call)
    std::vector<ops::QsaKVLayer> pooled_;
    Tensor block_tables_;
    std::array<ops::DSpine2TargetState, 2> states_; // target layers 34, 38 (slots filled per call)
    std::uint32_t max_context_ = 0;
    std::uint32_t* error_      = nullptr;
    std::function<void(std::int32_t)> tail_; // the last propose_block's steps (its tensors stay in the workspace)
};

} // namespace infernix::models::qwen4::execution
