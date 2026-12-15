// The prompt readout's host side (models/qwen3_5/program/prompt_readout.h; candidates RX-60): arming a slot
// validates and copies the request's ids, harvesting returns exactly the downloaded bits (NaN payloads, signed zeros,
// ties and padded rows included), and a slot the pass never enqueued refuses to harvest (the Program then reads the
// readout the separate way). Host only.

#include "models/qwen3_5/program/prompt_readout.h"

#include <cstdint>
#include <cstring>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using namespace infernix;
using namespace infernix::models::qwen3_5;

int check(bool condition, const std::string& message) {
    if (!condition) {
        std::cerr << "FAIL: " << message << '\n';
        return 1;
    }
    return 0;
}

template <class F>
bool throws(F&& body) {
    try {
        body();
    } catch (const std::exception&) { return true; }
    return false;
}

} // namespace

int main() {
    int failures = 0;
    PromptReadoutHost host{};

    // Arming: the ids are copied and counted; an empty or over-wide readout is refused with the slot untouched.
    {
        const std::vector<TokenId> ids{7, 3, 99999, 0};
        PromptReadoutSlot slot = arm_prompt_readout(host, ids);
        failures += check(slot.host == &host && slot.count == 4 && !slot.enqueued, "an armed slot holds its host and count");
        failures += check(std::memcmp(host.ids, ids.data(), ids.size() * sizeof(TokenId)) == 0, "the ids reach the pinned slot");
        failures += check(throws([&] { (void)arm_prompt_readout(host, std::vector<TokenId>{}); }), "an empty readout is refused");
        failures += check(throws([&] { (void)arm_prompt_readout(host, std::vector<TokenId>(kMaximumReadoutTokens + 1)); }),
                          "a readout over kMaximumReadoutTokens is refused");
        const std::vector<TokenId> widest(kMaximumReadoutTokens, 5);
        failures += check(arm_prompt_readout(host, widest).count == kMaximumReadoutTokens, "the widest readout arms");
    }

    // Harvest: exactly `count` entries, bit for bit, in request order; the padded tail of the pinned array is not read.
    {
        const std::vector<TokenId> ids{11, 12, 13, 14, 15};
        PromptReadoutSlot slot = arm_prompt_readout(host, ids);
        failures += check(throws([&] { (void)harvest_prompt_readout(slot); }), "a slot the pass never enqueued does not harvest");
        const float quiet_nan = std::numeric_limits<float>::quiet_NaN();
        std::uint32_t payload = 0x7FC01234U;
        float nan_with_payload;
        std::memcpy(&nan_with_payload, &payload, sizeof payload);
        const float values[] = {-0.0F, 0.0F, -1.5F, nan_with_payload, -std::numeric_limits<float>::infinity()};
        for (std::size_t i = 0; i < 5; ++i) { host.logprobs[i] = values[i]; }
        for (std::size_t i = 5; i < kMaximumReadoutTokens; ++i) { host.logprobs[i] = quiet_nan; } // padded rows
        host.top_token   = 41;
        host.top_logprob = -0.25F;
        slot.enqueued    = true;
        const PromptReadout readout = harvest_prompt_readout(slot);
        failures += check(readout.logprobs.size() == 5, "the readout holds exactly the requested count");
        failures += check(std::memcmp(readout.logprobs.data(), values, sizeof values) == 0,
                          "the log-probabilities keep every bit, in request order");
        failures += check(readout.top_token == 41 && readout.top_logprob == -0.25F, "the top token and its log-probability");
        // A tie in the top token is the reduction's lowest id: the slot carries the id it was given.
        host.top_token = 0;
        failures += check(harvest_prompt_readout(slot).top_token == 0, "a zero top id is a token, not an absence");
        // A slot re-armed for the next step starts unenqueued again.
        failures += check(!arm_prompt_readout(host, ids).enqueued, "a re-armed slot is not enqueued");
    }

    if (failures == 0) { std::cout << "OK prompt_readout\n"; }
    return failures == 0 ? 0 : 1;
}
