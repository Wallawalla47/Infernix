#pragma once

#include "core/device.h"

#include <cuda_runtime.h>

#include <cstdint>
#include <functional>
#include <memory>
#include <stdexcept>
#include <string>

namespace infernix {

namespace gpu_steps {
class GraphTrace;
}

// Enqueues on `stream` a one-thread kernel that sets the CUDA Graph conditional `handle` to 0 when
// `*value < threshold` and to 1 otherwise (NaN included), the float widened to binary64 as a host
// comparison of a float with a double does. Only inside a graph that owns `handle`.
void launch_graph_gate(const float* value, double threshold, cudaGraphConditionalHandle handle, cudaStream_t stream);
// The same gate with a device step limit: `handle` is 1 only when the comparison passes and
// step + 1 < *limit, so a chain gated after each step j runs steps 0..*limit-1 at most.
void launch_graph_gate(const float* value, double threshold, const std::int32_t* limit, std::int32_t step,
                       cudaGraphConditionalHandle handle, cudaStream_t stream);

// A binned-product gate (Flash-Next MTP's cumulative cut, candidates §7 D8): each value maps to the
// rate of the first bin whose edge it is below (edges ascending; at or past the last edge, or NaN,
// the last rate), and a chain's steps 0..step multiply their rates in step order.
// graph_gate_product is that product on host and device alike (the same comparisons and binary32
// multiplications in the same order), so a host cut and a device gate agree on every chain.
struct GraphGateBins {
    static constexpr int kEdges = 7;
    float edges[kEdges];
    float rates[kEdges + 1];
};

__host__ __device__ inline float graph_gate_rate(float value, const GraphGateBins& bins) {
    for (int i = 0; i < GraphGateBins::kEdges; ++i) {
        if (value < bins.edges[i]) { return bins.rates[i]; }
    }
    return bins.rates[GraphGateBins::kEdges];
}

// Step i's value at values[i * stride].
__host__ __device__ inline float graph_gate_product(const float* values, std::int32_t stride, std::int32_t step,
                                                    const GraphGateBins& bins) {
    float product = 1.0F;
    for (std::int32_t i = 0; i <= step; ++i) { product = product * graph_gate_rate(values[i * stride], bins); }
    return product;
}

// `handle` is 1 when graph_gate_product(values, stride, step, bins) is not below *threshold (a device
// word), 0 otherwise.
void launch_graph_gate_product(const float* values, std::int32_t stride, std::int32_t step, const GraphGateBins& bins,
                               const float* threshold, cudaGraphConditionalHandle handle, cudaStream_t stream);

// A block drafter's length gate (Qwen4's DSpine2, whose tail drafts one token a step): whether the steps after the
// first `done` drafts may still raise the round's expected tokens per time. A draft is taken to be accepted, given the
// earlier ones, at its probability's decile's rate (runtime/speculative/draft_length.h DraftCalibration), and a draft
// not made yet at `onward`. Costs are in plain rounds: a round that ran s steps and verifies k drafts takes
// round + step s + column k.
struct GraphGateDraftLength {
    static constexpr int kBins = 10;
    float accept[kBins];
    float onward;
    float round;
    float step;
    float column;
};

// True when some length in (done, most] is expected to beat every length in [0, done]: the latter after `done` steps,
// the former after as many steps as it verifies. A NaN probability (a row without finite scores) ends the chain.
__host__ __device__ inline bool graph_gate_draft_length(const float* confidence, std::int32_t done, std::int32_t most,
                                                        const GraphGateDraftLength& g) {
    float reach = 1.0F, tokens = 1.0F;
    const float ran = g.round + g.step * static_cast<float>(done);
    float best      = tokens / ran;
    for (std::int32_t k = 1; k <= done; ++k) {
        const float p = confidence[k - 1];
        if (!(p == p)) { return false; }
        constexpr int kLast = GraphGateDraftLength::kBins - 1;
        const int decile    = static_cast<int>(p * static_cast<float>(GraphGateDraftLength::kBins));
        reach *= g.accept[decile < 0 ? 0 : decile > kLast ? kLast : decile];
        tokens += reach;
        const float score = tokens / (ran + g.column * static_cast<float>(k));
        if (score > best) { best = score; }
    }
    for (std::int32_t k = done + 1; k <= most; ++k) {
        reach *= g.onward;
        tokens += reach;
        if (tokens / (g.round + (g.step + g.column) * static_cast<float>(k)) > best) { return true; }
    }
    return false;
}

// `handle` is graph_gate_draft_length of the device's probabilities and gate. When it stops the chain, confidence[done]
// becomes NaN: the host takes the drafts before the first NaN.
void launch_graph_gate_draft_length(float* confidence, std::int32_t done, std::int32_t most,
                                    const GraphGateDraftLength* gate, cudaGraphConditionalHandle handle,
                                    cudaStream_t stream);

// A CUDA Graph executable found no device memory to instantiate or upload into. The device stays
// usable (the error is not sticky), so a caller may free memory and retry (the start retries with a
// smaller automatic KV capacity); anywhere else it is a DeviceMemoryExhausted like any other. Every
// other CUDA error of these calls aborts as CUDA_CHECK does.
class GraphMemoryExhausted : public DeviceMemoryExhausted {
public:
    using DeviceMemoryExhausted::DeviceMemoryExhausted;
};

namespace testing {
// The `after`-th later graph launch of the process is refused for lack of device memory before it is made, as the driver
// refuses one: nothing of it runs. 0 disarms.
void refuse_graph_launch(std::uint64_t after) noexcept;
// Whether the launch about to be made is that one (DecodeGraphExecutable::launch).
[[nodiscard]] bool take_refused_launch() noexcept;
} // namespace testing

class DecodeGraphDefinition {
public:
    DecodeGraphDefinition() = default;
    ~DecodeGraphDefinition();

    DecodeGraphDefinition(const DecodeGraphDefinition&)            = delete;
    DecodeGraphDefinition& operator=(const DecodeGraphDefinition&) = delete;
    DecodeGraphDefinition(DecodeGraphDefinition&& other) noexcept;
    DecodeGraphDefinition& operator=(DecodeGraphDefinition&& other) noexcept;

    void capture(cudaStream_t stream, const std::function<void()>& body);
    // Captures `steps` bodies as one chain in which body j > 0 runs only while the gates pass:
    // `gate(j, handle)` enqueues on `stream`, after body j, the kernel that sets `handle`
    // (launch_graph_gate), and body j + 1 is captured into the IF node that handle controls, so a
    // gate that clears it skips every later body. Bodies hold only what a conditional body may:
    // kernels, device copies and sets (no event, host or host-memory copy nodes). `tail`, when
    // given, is captured into the chain's own graph after the whole chain (after the first IF node,
    // which completes with every nested body), so it may hold what a body may not, such as a
    // device-to-host copy of the chain's results.
    void capture_gated_chain(cudaStream_t stream, std::int32_t steps, const std::function<void(std::int32_t)>& body,
                             const std::function<void(std::int32_t, cudaGraphConditionalHandle)>& gate,
                             const std::function<void()>& tail = {});
    [[nodiscard]] bool ready() const noexcept;
    void reset() noexcept;

private:
    friend class DecodeGraphExecutable;
    cudaGraph_t graph_ = nullptr;
    std::shared_ptr<gpu_steps::GraphTrace> trace_; // --gpu-step-trace (core/gpu_steps.h); null while it is off
};

class DecodeGraphExecutable {
public:
    DecodeGraphExecutable() = default;
    ~DecodeGraphExecutable();

    DecodeGraphExecutable(const DecodeGraphExecutable&)            = delete;
    DecodeGraphExecutable& operator=(const DecodeGraphExecutable&) = delete;
    DecodeGraphExecutable(DecodeGraphExecutable&& other) noexcept;
    DecodeGraphExecutable& operator=(DecodeGraphExecutable&& other) noexcept;

    void instantiate(const DecodeGraphDefinition& definition);
    void update(const DecodeGraphDefinition& definition);
    void upload(cudaStream_t stream);
    void launch(cudaStream_t stream);
    [[nodiscard]] bool ready() const noexcept;
    void reset() noexcept;
    // What --gpu-step-trace calls this graph ("decode 1x1"); a number otherwise. Nothing while the trace is off.
    void label_trace(const std::string& label);

private:
    cudaGraphExec_t exec_ = nullptr;
    std::shared_ptr<gpu_steps::GraphTrace> trace_; // the installed definition's
};

} // namespace infernix
