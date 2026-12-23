#pragma once

#include "core/device.h"
#include "core/gdn_replay_records.h"
#include "infernix/ops/gated_delta_product.h"
#include "infernix/ops/linear.h"

namespace infernix::models::mistral5 {

struct ExpertStream; // execution/trunk.h
struct LoraLayer;

struct GdpOperands {
    Weight input, gates, output; // QKVZ, decay/beta, Wo
    Tensor taps;                 // [16896,4] in tap-major storage
    Tensor a_log, dt_bias;       // FP32 [24]
    Tensor norm;                 // BF16 [64,24]
    float eps;
    ops::LinearPolicy policy = ops::LinearPolicy::A16Only;
    ops::LinearRoutes routes = ops::LinearRoutes::Exact; // prompt calls' Q8 route, set by the call
    ops::GdpArithmetic arithmetic = ops::GdpArithmetic::Direct; // prompt calls' recurrence, set by the call
    bool lossless = false;
    const LoraLayer* lora = nullptr;
    // A stream for the gates' 96 rows, which read the block's input alone: 5.5 us at four columns behind the input
    // projection, on the block's critical path. Batched native calls without an adapter, set by the call.
    const ExpertStream* beside = nullptr;
};

struct GdpState {
    Tensor history;   // BF16 [16896,3,slots]
    Tensor recurrent; // FP32 [128,64,24,slots]
};

// Optional qualification capture for a single prefill, stored as six
// contiguous BF16 matrices in this order (each has T columns).
inline constexpr int kGdpTraceWidth = 3072 + 18432 + 96 + 1536 + 1536 + 3072;

[[nodiscard]] std::size_t gdp_workspace_bytes(const GdpOperands& p, int columns);

// One sequence, explicit states (may be the same). State views name one slot.
void gdp_sequence(const GdpOperands& p, const Tensor& x, const GdpState& initial, GdpState& final_state,
                  Tensor& out, WorkspaceArena& work, DeviceExecutionView device, Tensor trace = {});

// One column per independent row. Destinations are distinct and never
// another row's source. Each row may update its own slot in place.
void gdp_decode(const GdpOperands& p, const Tensor& x, GdpState& pool, const Tensor& sources,
                const Tensor& destinations, Tensor& out, WorkspaceArena& work, DeviceExecutionView device);

// Speculative chain: the pool remains read-only. The convolution's
// projected inputs go directly into the replay record's history plane.
void gdp_verify(const GdpOperands& p, const Tensor& x, const GdpState& pool, const Tensor& sources,
                GdnReplayRecordLayer records, Tensor& out, WorkspaceArena& work, DeviceExecutionView device);

} // namespace infernix::models::mistral5
