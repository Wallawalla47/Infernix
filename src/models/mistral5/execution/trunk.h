#pragma once

#include "models/mistral5/load/trunk.h"
#include "runtime/expert_offload/expert_stream.h"

#include <functional>
#include <span>

namespace infernix::models::mistral5 {

// Program-owned fork/join events. Both streams use independent scratch.
// The caller drains both on submission failure before recycling buffers.
struct ExpertStream {
    cudaStream_t stream;
    CudaCompletionEvent& ready;
    CudaCompletionEvent& done;
};

// A prompt call's guess of each routed layer's experts, made a layer early: the router input of the routed layer before it, through
// its own router. It chooses which records cross PCIe while the layer before still computes, never what is computed.
struct RouteGuess {
    std::int32_t* offsets;     // pinned [experts + 1]: the guessed entries by expert, as MoeDispatch::offsets
    CudaCompletionEvent& told; // behind the kernel that writes them
    std::function<void(std::uint32_t bank, std::span<const std::int32_t> columns)> plan; // before the bank's launches
};

struct TrunkWorkspace {
    std::size_t main, experts;
};

// State views in execution order within each kind. A sequence names one
// in-place GDP slot per layer. A compact decode names the full pools and
// supplies both selectors. The caller owns the position and append tables.
// The routed experts' arithmetic in prompt and scoring calls. Decode and
// verification always take the exact A16 route.
// Mixed: A16 (the CPU's sums) for experts of at most kMixedExactColumns of the call's columns, Bf16 for the others.
enum class PromptExperts : std::uint8_t { A16, Bf16, Mixed, A4 };

// The widest call whose missing experts the CPU may take, prompts of 16-bit experts aside.
inline constexpr int kCpuSharedColumns = 64;

struct TrunkCall {
    std::span<GdpState> recurrent;
    std::span<SparseMqaCache> attention;
    std::span<const ops::MoeExpertSource> residency;
    std::int32_t* route_log = nullptr;
    std::size_t route_stride = 0;
    SparseMqaCall sparse;
    Tensor embedded; // optional BF16 [3072,T] for mixed text and image prefill
    Tensor source_slots, destination_slots;
    PromptExperts prompt_experts = PromptExperts::A16;
    bool bf16_prompt_mma = false;
    bool q8_dual_int8 = false; // with `prompt`
    bool prompt = false; // prompt or scoring, not generated tokens
    const GdnReplayRecords* records = nullptr; // verification, source slots only
    // Decode and verification: the stream and events the recurrence gates' projection takes beside the block's input
    // projection (GdpOperands::beside). Null: it follows on the call's stream.
    const ExpertStream* gates = nullptr;
    // Decode and verification: the device memory ops::latent_front keeps between calls. Null: its steps are kernels of their
    // own.
    void* exchange = nullptr;
    // Several requests' prompt columns, in column order. Each one's
    // mixers run on its own columns and state, in place of `recurrent`
    // and `sparse`. Each layer visits successive chunks in order.
    // An intermediate snapshot can use a separate output slot.
    struct Segment {
        int first = 0, columns = 0;
        std::span<GdpState> recurrent;
        SparseMqaCall sparse;
        std::span<const GdpState> initial{}; // empty for in-place updates
    };
    std::span<const Segment> segments;
    int widest_segment = 0; // workspace plan only: the mixers' most columns (0: the call's)
    // Optional BF16 [3072,layers] next-mixer features (last: final
    // readout) at one input column, for score_tokens hidden readout.
    Tensor readout;
    int readout_column = -1;
    // Qualification only. After each complete block, copy all three
    // post-write residual streams to BF16 [9216,T,layers].
    Tensor block_streams;
    Tensor first_gdp_trace; // qualification only, layer zero of a GDP-first slice
    bool stock = false; // scoring on a dynamically gated engine
    const std::uint8_t* cut_switch = nullptr;
    DeviceFault fault;
    // A wide prompt call's records copied ahead of their layers. Null
    // or inactive, every miss is staged.
    runtime::expert_offload::ExpertStream* ahead = nullptr;
    const RouteGuess* guess = nullptr; // the stream is gated: each layer's copies follow this guess
};

[[nodiscard]] TrunkWorkspace trunk_workspace_bytes(const TextTrunk& trunk, int max_columns, int max_context,
                                                    KvCacheStorage storage,
                                                    PromptExperts prompt_experts = PromptExperts::A16,
                                                    bool bf16_prompt_mma = false, bool q8_dual_int8 = false,
                                                    int widest_segment = 0);

// `adapted`: the columns that take a --lora adapter's term on the output head (no lanes named: all), null for a call without a
// request that the gate selected (TextTrunk::call_lora).
void vocabulary_logits(const TextTrunk& trunk, const Tensor& hidden, Tensor& logits,
                       WorkspaceArena& work, cudaStream_t stream, const ops::LoraLaneMask* adapted = nullptr);
// The target's embedding of `ids` (I32 [T]) in x (BF16 [3072, T]), with the adapter's term under the same rule.
void embed_tokens(const TextTrunk& trunk, const Tensor& ids, Tensor& x, WorkspaceArena& work, cudaStream_t stream,
                  const ops::LoraLaneMask* adapted, DeviceFault fault = {});

// Unpadded single-sequence or compact decode. States are prospective:
// commit lengths and publish destination slots only after success.
// BF16 hidden [3072,T], I32 token ids [T], optional FP32 logits [vocab,T].
void trunk_forward(const TextTrunk& trunk, const Tensor& ids, TrunkCall& call, Tensor& hidden, Tensor* logits,
                   WorkspaceArena& work, WorkspaceArena& expert_work, DeviceExecutionView device, ExpertStream experts);

} // namespace infernix::models::mistral5
