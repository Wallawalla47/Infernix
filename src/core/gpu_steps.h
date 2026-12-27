#pragma once

// The GPU step trace (--gpu-step-trace, off by default; GitHub issue 125): the GPU notes every finished step in host
// memory, which the host can read while the GPU stands still and after the driver has reset it. When unfinished work
// makes no progress for a second, a line names the steps that stand still; a CUDA error that ends the process adds the
// same lines.
//
// Captured graphs (every model): each step of a graph gets one more dependent, a one-thread kernel that counts the
// step as finished. It waits for that step and for the notes two steps back (note_links), and no edge between the
// graph's own steps changes, so kernels still launch early (core/pdl.cuh) exactly where they did. Work launched outside
// a graph is noted where the caller says (mark). While the trace is off nothing is added: no node, kernel, memory or
// thread.

#include "core/gpu_steps_report.h"

#include <cuda_runtime.h>

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace infernix::gpu_steps {

namespace detail {
inline std::atomic<bool> g_enabled{false};
}

// Turns the trace on for the process. Before the first DeviceContext that is to use it.
void enable() noexcept;
[[nodiscard]] inline bool enabled() noexcept { return detail::g_enabled.load(std::memory_order_relaxed); }

// What a graph takes of device memory with its notes, in multiples of what it takes without them: every plan that
// keeps room for graphs multiplies by it. Measured 2026-12-26 (RTX 5090): the 61 executables of Qwen3.8-27B with
// --spec auto at max concurrency 2 took 114 MiB without and 322 MiB with them, its reproducible route's 26 and 80 MiB.
// The 17 executables of Qwen4-35B-A3B with --spec auto took 164 MiB more, the largest 24 MiB instead of 4: a larger
// share, which fits because that plan keeps 4 MiB for every small graph as well. A model whose graphs take more than
// three times as much says how much (`traced`: Inkling 2).
[[nodiscard]] inline std::uint32_t graph_memory_share(std::uint32_t traced = 3U) noexcept { return enabled() ? traced : 1U; }

// A DeviceContext opens and closes: the first one allocates the counts (while the device is idle: allocating pinned
// memory waits for the device, which work spinning on a host word never lets go of) and starts the watching thread, the
// last one stops it. Nothing while the trace is off.
void context_opened();
void context_closed() noexcept;

// A traced graph definition's steps and counts.
class GraphTrace {
public:
    // `seen` as the graphs that had these counts before left them; this one's launches count from there.
    GraphTrace(std::string label, std::vector<Step> steps, const std::uint32_t* seen);

    void set_label(std::string label);
    // The next launch is about to be enqueued.
    void launched() noexcept { launches_.fetch_add(1, std::memory_order_relaxed); }
    // That launch was refused: none of its steps will run.
    void refused() noexcept { launches_.fetch_sub(1, std::memory_order_relaxed); }
    [[nodiscard]] std::uint32_t launches() const noexcept { return launches_.load(std::memory_order_relaxed); }
    // How often each step has finished, as the GPU has written it so far.
    [[nodiscard]] std::vector<std::uint32_t> seen() const;
    [[nodiscard]] const std::vector<Step>& steps() const noexcept { return steps_; }
    [[nodiscard]] const std::string& label() const noexcept { return label_; }

private:
    std::string label_; // changed only under the trace's mutex
    std::vector<Step> steps_;
    const std::uint32_t* seen_ = nullptr; // [steps]: mapped host memory of the process's lifetime
    std::vector<std::uint32_t> base_;     // [steps]: *seen_ before the first launch
    std::atomic<std::uint32_t> launches_{0};
};

// Adds the noting kernels to a captured graph that is not instantiated yet. Null while the trace is off, or once the
// counts' memory is used up (said once). A conditional part is one step: its body need not run.
[[nodiscard]] std::shared_ptr<GraphTrace> instrument(cudaGraph_t graph);

// Notes `what` as finished once the stream reaches this point. Nothing while the trace is off, or while the stream is
// being captured (the graph's steps are noted one by one).
void mark(cudaStream_t stream, std::string what);

// How many counts are in use: one for each step of the graphs that exist or still run, and one a stream with marks.
[[nodiscard]] std::size_t counts_taken();

// What stands still now, one line each; for the record of a CUDA error that ends the process.
[[nodiscard]] std::vector<std::string> unfinished() noexcept;

} // namespace infernix::gpu_steps
