#include "core/gpu_steps.h"

#include "core/cuda_diagnostics.h"
#include "core/device.h"
#include "core/graph_node_name.h"

#include <algorithm>
#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <cstdio>
#include <deque>
#include <mutex>
#include <optional>
#include <thread>
#include <unordered_map>
#include <utility>

namespace infernix::gpu_steps {
namespace {

// A graph step's note: its count goes up in device memory and to the host. A device count, because a read of mapped host
// memory would hold the note for a round trip over the link; the host store is posted.
__global__ void gpu_step_finished_kernel(std::uint32_t* count, std::uint32_t* seen) {
    const std::uint32_t finished = *count + 1U;
    *count                       = finished;
    *static_cast<volatile std::uint32_t*>(seen) = finished;
}

// An eager step's note.
__global__ void gpu_step_mark_kernel(std::uint32_t* seen, std::uint32_t number) {
    *static_cast<volatile std::uint32_t*>(seen) = number;
}

// Steps the trace can count at a time: every step of a captured graph takes one until the graph is gone and its last
// launch has finished, and every stream with marks one for good. A decode graph has 1,000 to 2,000, a drafting model up
// to some 100 graphs. 4 MiB of device and of pinned host memory.
constexpr std::size_t kCapacity = std::size_t{1} << 20;

constexpr auto kLookEvery = std::chrono::milliseconds(100);

struct Marks {
    std::uint32_t* seen  = nullptr;
    std::uint32_t issued = 0;
    std::uint32_t last   = 0; // the last finished one whose name is known
    std::string last_name;
    std::deque<std::pair<std::uint32_t, std::string>> open; // issued and not known to have finished
};

const char* type_name(cudaGraphNodeType type) {
    switch (type) {
    case cudaGraphNodeTypeKernel: return "a kernel without a name";
    case cudaGraphNodeTypeMemcpy: return "memory copy";
    case cudaGraphNodeTypeMemset: return "memory set";
    case cudaGraphNodeTypeHost: return "host function";
    case cudaGraphNodeTypeGraph: return "child graph";
    case cudaGraphNodeTypeConditional: return "conditional part";
    case cudaGraphNodeTypeWaitEvent: return "event wait";
    case cudaGraphNodeTypeEventRecord: return "event record";
    default: return "other step";
    }
}

std::uint32_t load(const std::uint32_t* word) noexcept {
    return *static_cast<const volatile std::uint32_t*>(word);
}

class Trace {
public:
    // Opening and closing have their own mutex: a CUDA error while the counts are allocated ends the process through
    // unfinished(), which takes mutex_.
    void opened() {
        const std::lock_guard opening(contexts_mutex_);
        if (contexts_ == 0) {
            if (host_ == nullptr) {
                void* host = nullptr;
                CUDA_CHECK(cudaHostAlloc(&host, kCapacity * sizeof(std::uint32_t),
                                         cudaHostAllocPortable | cudaHostAllocMapped));
                void* device = nullptr;
                CUDA_CHECK(cudaMalloc(&device, kCapacity * sizeof(std::uint32_t)));
                CUDA_CHECK(cudaMemset(device, 0, kCapacity * sizeof(std::uint32_t)));
                std::fill_n(static_cast<std::uint32_t*>(host), kCapacity, 0U);
                const std::lock_guard lock(mutex_); // both are kept for the process's lifetime
                host_   = static_cast<std::uint32_t*>(host);
                device_ = static_cast<std::uint32_t*>(device);
            }
            {
                const std::lock_guard lock(mutex_);
                stop_ = false;
            }
            watcher_ = std::thread([this] { watch(); });
            (void)publish_cuda_diagnostic(DiagnosticLevel::Info, "GPU step trace: on");
        }
        ++contexts_;
    }

    void closed() noexcept {
        const std::lock_guard closing(contexts_mutex_);
        if (contexts_ == 0 || --contexts_ > 0) { return; }
        {
            const std::lock_guard lock(mutex_);
            stop_ = true;
        }
        wake_.notify_all();
        watcher_.join();
        const std::lock_guard lock(mutex_);
        marks_.clear(); // a closed context's stream handles may be given out again
    }

    std::shared_ptr<GraphTrace> instrument(cudaGraph_t graph) {
        std::size_t node_count = 0;
        CUDA_CHECK(cudaGraphGetNodes(graph, nullptr, &node_count));
        if (node_count == 0) { return nullptr; }
        std::vector<cudaGraphNode_t> nodes(node_count);
        CUDA_CHECK(cudaGraphGetNodes(graph, nodes.data(), &node_count));

        std::size_t edge_count = 0;
        CUDA_CHECK(cudaGraphGetEdges(graph, nullptr, nullptr, nullptr, &edge_count));
        std::vector<cudaGraphNode_t> from(edge_count), to(edge_count);
        std::vector<cudaGraphEdgeData> data(edge_count);
        CUDA_CHECK(cudaGraphGetEdges(graph, from.data(), to.data(), data.data(), &edge_count));

        std::unordered_map<cudaGraphNode_t, std::uint32_t> index;
        std::vector<Step> steps(node_count);
        for (std::size_t i = 0; i < node_count; ++i) {
            index.emplace(nodes[i], static_cast<std::uint32_t>(i));
            const std::string symbol = graph_kernel_symbol(nodes[i]);
            steps[i].name            = symbol.empty() ? type_name(graph_node_type(nodes[i])) : short_kernel_name(symbol);
        }
        for (std::size_t i = 0; i < edge_count; ++i) { steps[index.at(to[i])].after.push_back(index.at(from[i])); }

        std::size_t first = 0;
        std::string label;
        {
            const std::lock_guard lock(mutex_);
            if (host_ == nullptr) { return nullptr; }
            const std::optional<std::size_t> run = take_locked(node_count);
            if (!run) { return nullptr; }
            first = *run;
            label = "CUDA graph " + std::to_string(++graphs_);
        }
        std::vector<cudaGraphNode_t> notes(node_count);
        for (std::size_t i = 0; i < node_count; ++i) {
            std::uint32_t* count = device_ + first + i;
            std::uint32_t* seen  = host_ + first + i;
            void* arguments[]    = {&count, &seen};
            cudaGraphNodeParams params{};
            params.type                  = cudaGraphNodeTypeKernel;
            params.kernel.func           = reinterpret_cast<void*>(gpu_step_finished_kernel);
            params.kernel.functionType   = cudaKernelFunctionTypeDeviceEntry;
            params.kernel.gridDim        = dim3(1);
            params.kernel.blockDim       = dim3(1);
            params.kernel.sharedMemBytes = 0;
            params.kernel.kernelParams   = arguments;
            CUDA_CHECK(cudaGraphAddNode(&notes[i], graph, &nodes[i], nullptr, 1, &params));
        }
        const std::vector<std::pair<std::uint32_t, std::uint32_t>> links = note_links(steps);
        std::vector<cudaGraphNode_t> earlier(links.size()), later(links.size());
        for (std::size_t i = 0; i < links.size(); ++i) {
            earlier[i] = notes[links[i].first];
            later[i]   = notes[links[i].second];
        }
        if (!links.empty()) {
            CUDA_CHECK(cudaGraphAddDependencies(graph, earlier.data(), later.data(), nullptr, links.size()));
        }
        auto trace = std::make_shared<GraphTrace>(std::move(label), std::move(steps), host_ + first);
        const std::lock_guard lock(mutex_);
        traces_.push_back({trace, first});
        return trace;
    }

    void relabel(std::string& label, std::string to) {
        const std::lock_guard lock(mutex_);
        label = std::move(to);
    }

    void mark(cudaStream_t stream, std::string what) {
        std::uint32_t* seen  = nullptr;
        std::uint32_t number = 0;
        {
            const std::lock_guard lock(mutex_);
            if (host_ == nullptr) { return; }
            auto it = marks_.find(stream);
            if (it == marks_.end()) {
                const auto at = take_locked(1);
                if (!at) { return; }
                try {
                    it = marks_.try_emplace(stream).first;
                } catch (...) {
                    counts_.give_back(*at, 1);
                    throw;
                }
                it->second.seen = host_ + *at;
                it->second.issued = load(it->second.seen);
                retired_ -= it->second.issued; // reused slot, no new work yet
            }
            Marks& marks = it->second;
            settle(marks);
            number = ++marks.issued;
            marks.open.emplace_back(number, std::move(what));
            seen = marks.seen;
        }
        gpu_step_mark_kernel<<<1, 1, 0, stream>>>(seen, number);
        CUDA_CHECK(cudaGetLastError());
    }

    std::size_t counts_taken() {
        const std::lock_guard lock(mutex_);
        return counts_.taken();
    }

    std::vector<std::string> unfinished() {
        // The watching thread may hold the mutex; a failing process waits for it only briefly.
        const std::unique_lock lock(mutex_, std::chrono::milliseconds(500));
        return lock.owns_lock() ? unfinished_locked() : std::vector<std::string>{};
    }

private:
    struct Traced {
        std::shared_ptr<GraphTrace> graph;
        std::size_t first = 0; // its counts: graph->steps().size() from here
    };

    std::optional<std::size_t> take_locked(std::size_t count) {
        const std::optional<std::size_t> first = counts_.take(count);
        if (!first && !std::exchange(full_said_, true)) {
            (void)publish_cuda_diagnostic(DiagnosticLevel::Warning,
                                          "GPU step trace: no room for more steps; some graphs are not traced");
        }
        return first;
    }

    static void settle(Marks& marks) {
        const std::uint32_t reached = load(marks.seen);
        while (!marks.open.empty() && finished(reached, marks.open.front().first)) {
            marks.last      = marks.open.front().first;
            marks.last_name = std::move(marks.open.front().second);
            marks.open.pop_front();
        }
    }

    std::vector<std::string> unfinished_locked() {
        std::vector<std::string> out;
        for (auto& [stream, marks] : marks_) {
            settle(marks);
            if (marks.open.empty()) { continue; }
            std::string line = "outside a graph: " + marks.open.front().second + " has not finished";
            if (marks.open.size() > 1) { line += ", " + std::to_string(marks.open.size() - 1) + " more noted behind it"; }
            if (marks.last != 0) { line += "; last finished: " + marks.last_name; }
            out.push_back(std::move(line));
        }
        for (const auto& [trace, first] : traces_) {
            const std::uint32_t launches = trace->launches();
            if (launches == 0) { continue; }
            std::string line = describe_graph(trace->label(), trace->steps(), trace->seen(), launches);
            if (!line.empty()) { out.push_back(std::move(line)); }
        }
        return out;
    }

    // A count that changes whenever a noted step finishes, and whether any has not.
    std::pair<std::uint64_t, bool> progress_locked() {
        std::uint64_t progress = retired_;
        bool pending           = false;
        for (auto& [stream, marks] : marks_) {
            settle(marks);
            progress += load(marks.seen);
            pending = pending || !marks.open.empty();
        }
        // A trace only this list still holds launches no more: once its last launch has finished it goes, and its counts
        // (device and host alike by then) are the next graph's. Whether it is held is read before its launches, so that
        // the last one, enqueued before the graph let go of it, is among them.
        std::erase_if(traces_, [&](const Traced& traced) {
            const GraphTrace& trace = *traced.graph;
            const bool gone         = traced.graph.use_count() == 1;
            std::atomic_thread_fence(std::memory_order_acquire);
            const std::uint32_t launches          = trace.launches();
            const std::vector<std::uint32_t> seen = trace.seen();
            if (all_finished(seen, launches)) {
                progress += seen.empty() ? 0U : static_cast<std::uint64_t>(seen.front()) * seen.size();
                if (gone) {
                    // Retiring a completed graph is not GPU progress.
                    if (!seen.empty()) { retired_ += static_cast<std::uint64_t>(seen.front()) * seen.size(); }
                    counts_.give_back(traced.first, seen.size());
                }
                return gone;
            }
            for (const std::uint32_t count : seen) { progress += count; }
            pending = true;
            return false;
        });
        return {progress, pending};
    }

    void watch() {
        StallWatch stall;
        const auto began = std::chrono::steady_clock::now();
        std::unique_lock lock(mutex_);
        while (!wake_.wait_for(lock, kLookEvery, [this] { return stop_; })) {
            const auto [progress, pending] = progress_locked();
            const double now = std::chrono::duration<double>(std::chrono::steady_clock::now() - began).count();
            const StallWatch::Result result = stall.observe(now, progress, pending);
            if (result.event == StallWatch::Event::None) { continue; }
            char head[128];
            std::vector<std::string> lines;
            if (result.event == StallWatch::Event::Stalled) {
                std::snprintf(head, sizeof(head), "GPU step trace: no step has finished for %.1f s", result.seconds);
                lines = unfinished_locked();
            } else {
                std::snprintf(head, sizeof(head), "GPU step trace: the GPU went on after %.1f s", result.seconds);
            }
            lock.unlock(); // the log's writer may be slow
            (void)publish_cuda_diagnostic(DiagnosticLevel::Warning, head);
            for (const std::string& line : lines) {
                (void)publish_cuda_diagnostic(DiagnosticLevel::Warning, ("GPU step trace: " + line).c_str());
            }
            lock.lock();
        }
    }

    std::mutex contexts_mutex_; // contexts_ and watcher_; taken before mutex_
    std::size_t contexts_ = 0;
    std::thread watcher_;
    std::timed_mutex mutex_; // everything below; never held across a CUDA call
    std::condition_variable_any wake_;
    std::uint32_t* host_   = nullptr; // [kCapacity]: what the host reads
    std::uint32_t* device_ = nullptr; // [kCapacity]: the graph steps' own counts
    std::vector<Traced> traces_;
    std::unordered_map<cudaStream_t, Marks> marks_;
    std::uint64_t retired_ = 0;
    CountRuns counts_{kCapacity};
    std::size_t graphs_ = 0;
    bool stop_          = false;
    bool full_said_     = false;
};

// Never destroyed: a process that ends without closing its context must not join a thread while the runtime unloads.
Trace& trace() {
    static Trace* const instance = new Trace;
    return *instance;
}

} // namespace

void enable() noexcept { detail::g_enabled.store(true, std::memory_order_relaxed); }

void context_opened() {
    if (enabled()) { trace().opened(); }
}

void context_closed() noexcept {
    if (enabled()) { trace().closed(); }
}

GraphTrace::GraphTrace(std::string label, std::vector<Step> steps, const std::uint32_t* seen)
    : label_(std::move(label)), steps_(std::move(steps)), seen_(seen), base_(steps_.size()) {
    for (std::size_t i = 0; i < base_.size(); ++i) { base_[i] = load(seen_ + i); }
}

void GraphTrace::set_label(std::string label) { trace().relabel(label_, std::move(label)); }

std::vector<std::uint32_t> GraphTrace::seen() const {
    std::vector<std::uint32_t> out(steps_.size());
    for (std::size_t i = 0; i < out.size(); ++i) { out[i] = load(seen_ + i) - base_[i]; }
    return out;
}

std::shared_ptr<GraphTrace> instrument(cudaGraph_t graph) { return enabled() ? trace().instrument(graph) : nullptr; }

void mark(cudaStream_t stream, std::string what) {
    if (!enabled()) { return; }
    cudaStreamCaptureStatus capture = cudaStreamCaptureStatusNone;
    CUDA_CHECK(cudaStreamIsCapturing(stream, &capture));
    if (capture == cudaStreamCaptureStatusNone) { trace().mark(stream, std::move(what)); }
}

std::size_t counts_taken() { return enabled() ? trace().counts_taken() : 0U; }

std::vector<std::string> unfinished() noexcept {
    try {
        return enabled() ? trace().unfinished() : std::vector<std::string>{};
    } catch (...) { return {}; }
}

} // namespace infernix::gpu_steps
