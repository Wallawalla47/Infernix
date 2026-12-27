#include "core/decode_graph.h"

#include "core/device.h"
#include "core/gpu_steps.h"
#include "core/graph_node_name.h"
#include "core/nvtx.h"
#include "core/temporary_switches.h"
#ifdef INFERNIX_PDL_SKEW
#include "core/pdl_skew.h"
#endif

#include <algorithm>
#include <atomic>
#include <cstddef>
#include <fstream>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

namespace infernix {

namespace testing {
namespace {
std::atomic<std::uint64_t> refused_launch{0};
} // namespace

void refuse_graph_launch(std::uint64_t after) noexcept { refused_launch.store(after, std::memory_order_relaxed); }

bool take_refused_launch() noexcept {
    std::uint64_t left = refused_launch.load(std::memory_order_relaxed);
    while (left != 0) [[unlikely]] {
        if (refused_launch.compare_exchange_weak(left, left - 1U, std::memory_order_relaxed)) { return left == 1U; }
    }
    return false;
}
} // namespace testing

namespace {

void destroy_graph_exec(cudaGraphExec_t& exec) noexcept {
    if (exec != nullptr) {
        report_cuda_cleanup_failure("cudaGraphExecDestroy", cudaGraphExecDestroy(exec));
        exec = nullptr;
    }
}

void destroy_graph(cudaGraph_t& graph) noexcept {
    if (graph != nullptr) {
        report_cuda_cleanup_failure("cudaGraphDestroy", cudaGraphDestroy(graph));
        graph = nullptr;
    }
}

void discard_capture(cudaStream_t stream) noexcept {
    cudaGraph_t discard = nullptr;
    report_cuda_cleanup_failure("cudaStreamEndCapture(discard)",
                                cudaStreamEndCapture(stream, &discard));
    destroy_graph(discard);
}

// TEMPORARY (the PDL edge census, candidates §57): with INFERNIX_TMP_GRAPH_EDGES=<file>, every instantiated graph's
// top-level edges are appended to that file: "graph <n> <kernel nodes> <edges>", then one "edge <type> <from> <to>"
// line an edge (type: its cudaGraphDependencyType, 0 serializing, 1 programmatic; names: the kernels' symbols, "-"
// for other nodes). Conditional nodes' bodies are not walked.
void dump_graph_edges(cudaGraph_t graph) {
    static const std::optional<std::string> path = temporary_switches::value("INFERNIX_TMP_GRAPH_EDGES");
    if (!path) { return; }
    static std::mutex mutex;
    static int graphs = 0;
    std::size_t node_count = 0;
    CUDA_CHECK(cudaGraphGetNodes(graph, nullptr, &node_count));
    std::vector<cudaGraphNode_t> nodes(node_count);
    CUDA_CHECK(cudaGraphGetNodes(graph, nodes.data(), &node_count));
    std::size_t edge_count = 0;
    CUDA_CHECK(cudaGraphGetEdges(graph, nullptr, nullptr, nullptr, &edge_count));
    std::vector<cudaGraphNode_t> from(edge_count), to(edge_count);
    std::vector<cudaGraphEdgeData> data(edge_count);
    CUDA_CHECK(cudaGraphGetEdges(graph, from.data(), to.data(), data.data(), &edge_count));
    const auto kernel = [](cudaGraphNode_t node) { return graph_node_type(node) == cudaGraphNodeTypeKernel; };
    const auto name   = [&](cudaGraphNode_t node) -> std::string {
        if (!kernel(node)) { return "-"; }
        const std::string symbol = graph_kernel_symbol(node);
        return symbol.empty() ? "?" : symbol;
    };
    std::size_t kernels = 0;
    for (cudaGraphNode_t node : nodes) { kernels += kernel(node) ? 1 : 0; }
    const auto index = [&](cudaGraphNode_t node) {
        return static_cast<long long>(std::find(nodes.begin(), nodes.end(), node) - nodes.begin());
    };
    const std::lock_guard<std::mutex> lock(mutex);
    std::ofstream out(*path, std::ios::app);
    out << "graph " << graphs++ << ' ' << kernels << ' ' << edge_count << '\n';
    for (std::size_t i = 0; i < edge_count; ++i) {
        out << "edge " << static_cast<int>(data[i].type) << ' ' << name(from[i]) << ' ' << name(to[i]) << ' '
            << index(from[i]) << ' ' << index(to[i]) << '\n';
    }
}

} // namespace

DecodeGraphDefinition::~DecodeGraphDefinition() { reset(); }

DecodeGraphDefinition::DecodeGraphDefinition(DecodeGraphDefinition&& other) noexcept
    : graph_(other.graph_), trace_(std::move(other.trace_)) {
    other.graph_ = nullptr;
}

DecodeGraphDefinition& DecodeGraphDefinition::operator=(DecodeGraphDefinition&& other) noexcept {
    if (this == &other) { return *this; }

    reset();
    graph_ = other.graph_;
    trace_ = std::move(other.trace_);

    other.graph_ = nullptr;
    return *this;
}

void DecodeGraphDefinition::capture(cudaStream_t stream, const std::function<void()>& body) {
    nvtx::ScopedRange capture_range(nvtx::Name::CudaGraphCapture, nvtx::Category::Graph);
    const detail::CudaCapture capturing;
    reset();

    // Thread-local mode: only this thread's capture-unsafe calls (synchronous copies, allocation,
    // event queries on the captured stream) invalidate the capture. Other threads of the process
    // (a Program's SSD read agent, VRAM monitor and n-gram volume reader) are not checked, so they
    // must never use the captured stream or its events; none does.
    CUDA_CHECK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));

    try {
        body();
    } catch (...) {
        discard_capture(stream);
        throw;
    }

    cudaGraph_t graph = nullptr;

    cudaError_t err = cudaStreamEndCapture(stream, &graph);
    if (err != cudaSuccess) {
        destroy_graph(graph);
        CUDA_CHECK(err);
    }
    try {
#ifdef INFERNIX_PDL_SKEW
        pdl::skew_graph(graph);
#endif
        trace_ = gpu_steps::instrument(graph);
    } catch (...) {
        destroy_graph(graph);
        throw;
    }

    graph_ = graph;
}

void DecodeGraphDefinition::capture_gated_chain(
    cudaStream_t stream, std::int32_t steps, const std::function<void(std::int32_t)>& body,
    const std::function<void(std::int32_t, cudaGraphConditionalHandle)>& gate, const std::function<void()>& tail) {
    nvtx::ScopedRange capture_range(nvtx::Name::CudaGraphCapture, nvtx::Category::Graph);
    const detail::CudaCapture capturing;
    if (steps < 1) { throw std::invalid_argument("a gated graph chain needs at least one step"); }
    reset();

    cudaGraph_t chain = nullptr;
    CUDA_CHECK(cudaGraphCreate(&chain, 0));
    // Body j is captured into `target`: the chain itself for j = 0, else the IF body that the gate
    // after body j - 1 controls (owned by its conditional node, so by the chain).
    cudaGraph_t target = chain;
    // The chain graph's first IF node (steps > 1): the tail follows it.
    cudaGraphNode_t first_conditional = nullptr;
#ifdef INFERNIX_PDL_SKEW
    // The chain's graph and each IF node's body (a graph of its own), skewed once the chain is complete.
    std::vector<cudaGraph_t> skewed{chain};
#endif
    try {
        for (std::int32_t j = 0; j < steps; ++j) {
            CUDA_CHECK(cudaStreamBeginCaptureToGraph(stream, target, nullptr, nullptr, 0,
                                                     cudaStreamCaptureModeThreadLocal));
            cudaGraph_t next = nullptr;
            try {
                body(j);
                // One step: the tail continues the same capture.
                if (steps == 1 && tail) { tail(); }
                if (j + 1 < steps) {
                    cudaGraphConditionalHandle handle{};
                    CUDA_CHECK(cudaGraphConditionalHandleCreate(&handle, target, 0, cudaGraphCondAssignDefault));
                    gate(j, handle);
                    cudaStreamCaptureStatus status   = cudaStreamCaptureStatusNone;
                    cudaGraph_t captured             = nullptr;
                    const cudaGraphNode_t* leaves    = nullptr;
                    const cudaGraphEdgeData* edges   = nullptr;
                    std::size_t count                = 0;
                    CUDA_CHECK(cudaStreamGetCaptureInfo(stream, &status, nullptr, &captured, &leaves, &edges, &count));
                    cudaGraphNodeParams params{};
                    params.type               = cudaGraphNodeTypeConditional;
                    params.conditional.handle = handle;
                    params.conditional.type   = cudaGraphCondTypeIf;
                    params.conditional.size   = 1;
                    cudaGraphNode_t node      = nullptr;
                    CUDA_CHECK(cudaGraphAddNode(&node, captured, leaves, edges, count, &params));
                    CUDA_CHECK(cudaStreamUpdateCaptureDependencies(stream, &node, nullptr, 1,
                                                                   cudaStreamSetCaptureDependencies));
                    next = params.conditional.phGraph_out[0];
#ifdef INFERNIX_PDL_SKEW
                    skewed.push_back(next);
#endif
                    if (j == 0) { first_conditional = node; }
                }
            } catch (...) {
                // The capture's graph is `target`, which the chain owns: end it without destroying it.
                cudaGraph_t ended = nullptr;
                report_cuda_cleanup_failure("cudaStreamEndCapture(discard)",
                                            cudaStreamEndCapture(stream, &ended));
                throw;
            }
            cudaGraph_t captured = nullptr;
            CUDA_CHECK(cudaStreamEndCapture(stream, &captured));
            target = next;
        }
        if (steps > 1 && tail) {
            // Back into the chain's graph behind its first IF node, which completes with every
            // nested body.
            CUDA_CHECK(cudaStreamBeginCaptureToGraph(stream, chain, &first_conditional, nullptr, 1,
                                                     cudaStreamCaptureModeThreadLocal));
            try {
                tail();
            } catch (...) {
                cudaGraph_t ended = nullptr;
                report_cuda_cleanup_failure("cudaStreamEndCapture(discard)",
                                            cudaStreamEndCapture(stream, &ended));
                throw;
            }
            cudaGraph_t captured = nullptr;
            CUDA_CHECK(cudaStreamEndCapture(stream, &captured));
        }
#ifdef INFERNIX_PDL_SKEW
        for (cudaGraph_t graph : skewed) { pdl::skew_graph(graph, true); }
#endif
        trace_ = gpu_steps::instrument(chain);
    } catch (...) {
        destroy_graph(chain);
        throw;
    }
    graph_ = chain;
}

bool DecodeGraphDefinition::ready() const noexcept { return graph_ != nullptr; }

void DecodeGraphDefinition::reset() noexcept {
    destroy_graph(graph_);
    trace_.reset();
}

DecodeGraphExecutable::~DecodeGraphExecutable() { reset(); }

DecodeGraphExecutable::DecodeGraphExecutable(DecodeGraphExecutable&& other) noexcept
    : exec_(other.exec_), trace_(std::move(other.trace_)) {
    other.exec_ = nullptr;
}

DecodeGraphExecutable& DecodeGraphExecutable::operator=(DecodeGraphExecutable&& other) noexcept {
    if (this == &other) { return *this; }

    reset();
    trace_      = std::move(other.trace_);
    exec_       = other.exec_;
    other.exec_ = nullptr;
    return *this;
}

void DecodeGraphExecutable::instantiate(const DecodeGraphDefinition& definition) {
    nvtx::ScopedRange instantiate_range(nvtx::Name::CudaGraphInstantiate, nvtx::Category::Graph);
    if (!definition.ready()) {
        throw std::logic_error("cannot instantiate an empty CUDA Graph definition");
    }
    reset();
    dump_graph_edges(definition.graph_);

    cudaGraphExec_t exec = nullptr;
    // Node priorities: the stream priorities captured into the graph keep their order inside it (Flash-Next's
    // staging, shared-expert and split streams, models/qwen4/program/program_impl.h).
    const cudaError_t err =
        cudaGraphInstantiate(&exec, definition.graph_, cudaGraphInstantiateFlagUseNodePriority);
    if (err != cudaSuccess) {
        destroy_graph_exec(exec);
        if (err == cudaErrorMemoryAllocation) {
            (void)cudaGetLastError();
            throw GraphMemoryExhausted("CUDA Graph instantiation: out of device memory");
        }
        CUDA_CHECK(err);
    }
    exec_  = exec;
    trace_ = definition.trace_;
}

void DecodeGraphExecutable::update(const DecodeGraphDefinition& definition) {
    nvtx::ScopedRange update_range(nvtx::Name::CudaGraphUpdate, nvtx::Category::Graph);
    if (!ready() || !definition.ready()) {
        throw std::logic_error("CUDA Graph update requires a definition and executable");
    }
    // The notes are nodes of the graph: one definition with them and one without cannot replace each other.
    if ((trace_ == nullptr) != (definition.trace_ == nullptr)) {
        throw std::runtime_error("--gpu-step-trace has no room for every graph of this start (it can note about a "
                                 "million steps): start without it, or with fewer lanes or a shorter --draft-tokens");
    }

    cudaGraphExecUpdateResultInfo result{};
    const cudaError_t err = cudaGraphExecUpdate(exec_, definition.graph_, &result);
    if (err == cudaErrorMemoryAllocation) {
        (void)cudaGetLastError();
        throw GraphMemoryExhausted("CUDA Graph executable update: out of device memory");
    }
    if (err != cudaSuccess || result.result != cudaGraphExecUpdateSuccess) {
        throw std::runtime_error(
            "CUDA Graph executable update failed: " + std::string(cudaGetErrorName(err)) +
            " (update result " + std::to_string(static_cast<int>(result.result)) + ")");
    }
    trace_ = definition.trace_; // the executable's kernels now count for this definition
}

void DecodeGraphExecutable::upload(cudaStream_t stream) {
    nvtx::ScopedRange upload_range(nvtx::Name::CudaGraphUpload, nvtx::Category::Graph);
    if (!ready()) { throw std::logic_error("cannot upload an empty CUDA Graph executable"); }
    const cudaError_t err = cudaGraphUpload(exec_, stream);
    if (err == cudaErrorMemoryAllocation) {
        (void)cudaGetLastError();
        throw GraphMemoryExhausted("CUDA Graph upload: out of device memory");
    }
    CUDA_CHECK(err);
}

void DecodeGraphExecutable::launch(cudaStream_t stream) {
    // This range executes for every replay; ranges in the captured body execute only at capture.
    nvtx::ScopedRange launch_range(nvtx::Name::CudaGraphLaunch, nvtx::Category::Graph);
    if (!ready()) { throw std::logic_error("cannot launch an empty CUDA Graph executable"); }
    if (trace_) { trace_->launched(); }
    if (detail::cuda_calls_at_risk.load(std::memory_order_relaxed) != 0 &&
        detail::cuda_call_lost("cudaGraphLaunch(exec_, stream)", __FILE__, __LINE__)) {
        return;
    }
    const cudaError_t launched =
        testing::take_refused_launch() ? cudaErrorMemoryAllocation : cudaGraphLaunch(exec_, stream);
    if (launched != cudaSuccess && trace_) { trace_->refused(); }
    cuda_check(launched, "cudaGraphLaunch(exec_, stream)", __FILE__, __LINE__);
}

bool DecodeGraphExecutable::ready() const noexcept { return exec_ != nullptr; }

void DecodeGraphExecutable::reset() noexcept {
    destroy_graph_exec(exec_);
    trace_.reset();
}

void DecodeGraphExecutable::label_trace(const std::string& label) {
    if (trace_) { trace_->set_label(label); }
}

} // namespace infernix
