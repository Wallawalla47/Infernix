#pragma once

// A single-row prompt readout (RequestOptions::readout_tokens) taken from the logits the prompt's own head already
// projected for the first output token, instead of a second projection of the saved hidden row (candidates RX-60).
//
// The prompt's final pass (or the zero-suffix sample) projects the last hidden row to logits, applies the constraint
// mask in place, then samples. The readout's two reductions (target_logprobs, top_logprobs) are enqueued on those
// logits before the mask, stream-ordered ahead of it, and copy to this pinned slot with the first token; the Program
// harvests the slot after its existing completion wait. The projection is the same call on the same operands as the
// readout's own (one column, one weight, one policy; the saved hidden row is a copy of the pass's last column), so
// every field is the bits the separate projection gave. A lane that did not run the head (a group's row, an ablation
// cut) leaves the slot unenqueued and the Program reads its readout the separate way.

#include "infernix/types/basic.h"
#include "infernix/types/generation.h"
#include "infernix/types/request.h"

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <span>
#include <stdexcept>

namespace infernix::models::qwen3_5 {

// The pinned destination (in PrefillRoundHost): the request's readout ids, which the pass uploads to the device, and
// the compact results the pass downloads.
struct PromptReadoutHost {
    TokenId ids[kMaximumReadoutTokens];
    float logprobs[kMaximumReadoutTokens];
    TokenId top_token;
    float top_logprob;
};

// One step's readout: armed by the Program before the step's passes, enqueued by the pass that runs the head.
struct PromptReadoutSlot {
    PromptReadoutHost* host = nullptr;
    std::uint32_t count     = 0;
    bool enqueued           = false;
};

// Validates `tokens` as ProgramImpl::read_prompt_frontier does and arms the slot with their ids.
inline PromptReadoutSlot arm_prompt_readout(PromptReadoutHost& host, std::span<const TokenId> tokens) {
    if (tokens.empty() || tokens.size() > kMaximumReadoutTokens) {
        throw std::invalid_argument("prompt readout names an invalid token count");
    }
    std::memcpy(host.ids, tokens.data(), tokens.size() * sizeof(TokenId));
    return PromptReadoutSlot{.host = &host, .count = static_cast<std::uint32_t>(tokens.size()), .enqueued = false};
}

// The slot's results once the stream that enqueued them has completed: exactly `count` log-probabilities, bit for bit.
inline PromptReadout harvest_prompt_readout(const PromptReadoutSlot& slot) {
    if (slot.host == nullptr || !slot.enqueued || slot.count == 0 || slot.count > kMaximumReadoutTokens) {
        throw std::logic_error("prompt readout slot holds no results");
    }
    PromptReadout readout;
    readout.logprobs.assign(slot.host->logprobs, slot.host->logprobs + slot.count);
    readout.top_token   = slot.host->top_token;
    readout.top_logprob = slot.host->top_logprob;
    return readout;
}

namespace testing {

// Readouts the Program took from the first head's logits since the process started (a test proves the placement ran).
inline std::atomic<std::uint64_t>& prompt_readouts_from_head_counter() noexcept {
    static std::atomic<std::uint64_t> count{0};
    return count;
}
[[nodiscard]] inline std::uint64_t prompt_readouts_from_head() noexcept {
    return prompt_readouts_from_head_counter().load();
}

} // namespace testing

} // namespace infernix::models::qwen3_5
