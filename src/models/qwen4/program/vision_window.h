#pragma once

// The Vision encode window of a Qwen4 lane (docs/maintainer/qwen3_8-flash-next-design.md
// §19.3.2, "The encode window and its memory"): the pure planning the Program and its host tests
// share. Items to encode are those ending past the reused prefix; one layer-major pass encodes
// them all into one token-ordered handoff, BF16 [out, V_encoded], which lives in lent expert
// frames until the lane's prefill ends. Placement W runs the whole pass from the prefill
// workspace in one admission step; placement L lends one run of frames for handoff and pass and
// runs the pass in steps of several layers, so other lanes keep decoding between them.

#include "models/qwen3_5/config.h"
#include "models/qwen3_5/execution/vision_tower.h"

#include <cstddef>
#include <cstdint>
#include <functional>
#include <optional>
#include <span>
#include <utility>
#include <vector>

namespace infernix::models::qwen4 {

// Design estimates until the tower is measured (VM2): tensor-core GEMM and attention rates, and the
// longest step one admission call may take (other lanes wait for it; VM7 tunes it).
inline constexpr double kVisionGemmFlops       = 1.0e14;
inline constexpr double kVisionAttentionFlops  = 6.0e13;
inline constexpr double kVisionStepSeconds     = 0.25;
inline constexpr double kVisionGemmFlopsPerPatch = 842.0e6; // 27 layers, patch embedding, merger

struct VisionWindowItem {
    std::uint32_t token_begin = 0, token_end = 0; // the item's visual tokens [begin, end) of the prompt
    std::uint32_t patches     = 0;                // P_i
    std::uint32_t merged      = 0;                // V_i = P_i / merge^2
    // Query-key pairs the tower's attention scores in each layer: it runs per temporal group, so a video of G
    // groups of S spatial patches costs G * S^2 = P * S pairs (vision_attention_pairs), a still P^2.
    std::uint64_t attention_pairs = 0;
};

// G independent temporal groups of S spatial patches: G * S^2 pairs (a still is one group).
[[nodiscard]] constexpr std::uint64_t vision_attention_pairs(std::uint64_t temporal_groups,
                                                             std::uint64_t spatial_patches) noexcept {
    return temporal_groups * spatial_patches * spatial_patches;
}

struct VisionWindowPlan {
    std::vector<std::uint32_t> items; // indices of the encoded items (token_end > reused)
    std::uint32_t encoded_tokens = 0; // V_encoded
    std::size_t handoff_bytes    = 0; // 2 * out * V_encoded
    std::size_t window_bytes     = 0; // weight staging (offload) + pass arena
    double seconds               = 0; // estimated tower time
    bool lease                   = false; // placement L
    std::size_t lease_bytes      = 0;     // bytes lent: the handoff (W) or handoff + window (L)
    std::uint32_t frames         = 0;     // lease_bytes in frames of frame_bytes
    std::uint32_t steps          = 0;     // admission steps (W: 1)
    std::uint32_t layers_per_step = 0;    // L: encoder layers per step
    std::vector<std::uint32_t> passes;    // how many of `items` each pass encodes, in order: one pass unless divided
};

// Plans the window over `items` (prompt order) past `reused` tokens. `pass_bytes` is the pass arena
// of the encoded items, `staging_bytes` the weight staging (0 when resident), `work_capacity` the
// prefill workspace, `frame_bytes` the pitch of the frames it is lent from, `out` the tower's output width,
// `hidden` its width and `depth` its layers.
[[nodiscard]] VisionWindowPlan plan_vision_window(std::span<const VisionWindowItem> items, std::uint32_t reused,
                                                  std::size_t pass_bytes, std::size_t staging_bytes,
                                                  std::size_t work_capacity, std::uint64_t frame_bytes,
                                                  std::uint32_t out, std::uint32_t hidden, std::uint32_t depth);

// `plan` for a cache that can lend no more than `limit` bytes: its items in the fewest passes, one behind the other in one
// window, so that the lease (the whole handoff, the staging and the largest pass's arena) fits. An item is encoded alone in
// either form, so the rows are the same. `pass_bytes(first, count)` is the arena of that many items from the first-th encoded
// one on. Nothing: no division fits (an item of the request, or its output, is too large by itself).
[[nodiscard]] std::optional<VisionWindowPlan> divide_vision_window(
    const VisionWindowPlan& plan, std::uint64_t limit, std::size_t staging_bytes, std::uint64_t frame_bytes,
    const std::function<std::size_t(std::size_t, std::size_t)>& pass_bytes);

// The estimated tower time of items with these patch counts and attention pairs (per layer; `depth` layers).
[[nodiscard]] double vision_seconds(std::uint64_t patches, std::uint64_t attention_pairs, std::uint32_t hidden,
                                    std::uint32_t depth);

// The largest pass arena (plan_vision_pass bytes) any prompt the frontend admits can need: items of at most
// `item_tokens` merged tokens whose sum is at most `aggregate_tokens`. Each item keeps a residual and position ids
// (each allocation aligned) for the whole pass and the largest item sizes the stage scratch, so the worst mix is one
// item of the cap beside one-token items filling the aggregate (the dearest alignment per token).
[[nodiscard]] std::size_t vision_pass_bound(const qwen3_5::VisionConfig& config,
                                            const qwen3_5::execution::VisionPassGeometry& geometry,
                                            std::uint64_t item_tokens, std::uint64_t aggregate_tokens);

// The resident encode window for that mix: the handoff of `aggregate_tokens` (256-byte aligned, `out` wide BF16
// columns), then `staging_bytes` (an offloaded tower's aligned staging) and vision_pass_bound. It covers every
// plan_vision_window lease_bytes of an admissible mix.
[[nodiscard]] std::uint64_t resident_vision_window_bound(const qwen3_5::VisionConfig& config,
                                                         const qwen3_5::execution::VisionPassGeometry& geometry,
                                                         std::uint32_t out, std::uint64_t staging_bytes,
                                                         std::uint64_t item_tokens, std::uint64_t aggregate_tokens);

// The visual tokens of a lane: every encoded item's visual token positions, ascending; handoff
// column c holds the embedding of token visual[c].
struct VisualSlice {
    std::uint32_t first = 0, count = 0; // handoff columns [first, first + count)
};

// The handoff columns of the visual tokens in [a, b), and their columns relative to `base` written
// to `columns` (count entries).
VisualSlice visual_slice(std::span<const std::uint32_t> visual, std::uint32_t a, std::uint32_t b,
                         std::uint32_t base, std::span<std::int32_t> columns);

// The tower's GPU time over a staged pass: one timed interval per encode step (the work enqueued between two steps
// is another lane's, and an interval around it would count it as vision; RX-341), summed when read. `Timer` is
// CudaEventTimer (start/record_stop/try_elapsed_ms/settled_elapsed_ms); a fake in the host tests. Reading never
// waits except settled_elapsed_ms.
template <class Timer>
class VisionStepTimes {
public:
    // Runs `step` between a fresh timer's start and stop; an interval whose step threw is dropped.
    template <class Make, class Step>
    void time(Make&& make, Step&& step) {
        Timer timer = make();
        timer.start();
        step();
        timer.record_stop();
        steps_.push_back(std::move(timer));
    }
    [[nodiscard]] std::size_t steps() const noexcept { return steps_.size(); }
    // Empty while any step's stop has not completed on the device.
    [[nodiscard]] std::optional<float> try_elapsed_ms() const {
        float total = 0.0f;
        for (const Timer& timer : steps_) {
            const auto ms = timer.try_elapsed_ms();
            if (!ms) { return std::nullopt; }
            total += *ms;
        }
        return total;
    }
    [[nodiscard]] float settled_elapsed_ms() const {
        float total = 0.0f;
        for (const Timer& timer : steps_) { total += timer.settled_elapsed_ms(); }
        return total;
    }

private:
    std::vector<Timer> steps_;
};

using VisionEncodeTimes = VisionStepTimes<CudaEventTimer>;

// A Vision window's release (vision_release), with its steps as callables so the host tests inject faults at each:
// `finish` orders compute after the uploads; when it throws, `settle` (waiting for them on the host) proves the window
// may still go back. `cleanup` (the pass, layout and stream objects, the timer) always runs. `give_back` returns the
// window (the resident window's held flag, or the borrowed frames) once the uploads are proven done; if even `settle`
// fails the window stays held and the failure is reported. `report(what)` gets every failure. Returns whether the
// window went back.
template <class Finish, class Settle, class Cleanup, class GiveBack, class Report>
bool release_vision_window(Finish&& finish, Settle&& settle, Cleanup&& cleanup, GiveBack&& give_back,
                           Report&& report) noexcept {
    bool settled = true;
    try {
        finish();
    } catch (...) {
        report("finishing the weight uploads");
        try {
            settle();
        } catch (...) {
            report("waiting for the weight uploads");
            settled = false;
        }
    }
    try {
        cleanup();
    } catch (...) { report("releasing the encode state"); }
    if (!settled) { return false; }
    try {
        give_back();
    } catch (...) {
        report("returning the encode window");
        return false;
    }
    return true;
}

namespace testing {
// Engine-level tests: a binding may lend its Vision window at most `bytes` of expert frames, now and
// with no lease out, as if the cache were that small (0: no limit). Process-wide.
void set_vision_lend_limit(std::uint64_t bytes) noexcept;
[[nodiscard]] std::uint64_t vision_lend_limit() noexcept;
} // namespace testing

} // namespace infernix::models::qwen4
