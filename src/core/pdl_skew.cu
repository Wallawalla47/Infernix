// The PDL skew build (CMake INFERNIX_PDL_SKEW, tests only; candidates LE-12): which captured launches become
// programmatic dependents (skew_selected, core/pdl.cuh) and how the captured graphs are skewed (core/pdl_skew.h).

#include "core/pdl_skew.h"

#include "core/device.h"
#include "core/pdl.cuh"

#include <cuda.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace infernix::pdl {
namespace {

std::mutex& registry_mutex() {
    static std::mutex mutex;
    return mutex;
}

// The names of the kernels launched as dependents: their code calls the wait (the launch_consumer contract).
std::unordered_set<std::string>& waiters() {
    static std::unordered_set<std::string> names;
    return names;
}

bool switch_on(const char* name) {
    const char* value = std::getenv(name);
    return value != nullptr && std::strcmp(value, "0") != 0;
}

// The delay kernel: one more programmatic predecessor of a waiting producer. It waits for the producer's own
// predecessors and then spins, so the producer's wait returns `nanoseconds` after its inputs are ready.
__global__ void skew_delay_kernel(unsigned long long nanoseconds) {
    cudaGridDependencySynchronize();
    unsigned long long start = 0;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(start));
    for (;;) {
        unsigned long long now = 0;
        asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(now));
        if (now - start >= nanoseconds) { break; }
        __nanosleep(500);
    }
}

cudaGraphNodeType node_type(cudaGraphNode_t node) {
    cudaGraphNodeType type{};
    CUDA_CHECK(cudaGraphNodeGetType(node, &type));
    return type;
}

// A kernel node's symbol, or empty (a node of another type, or a name the driver cannot give).
std::string kernel_name(cudaGraphNode_t node) {
    if (node_type(node) != cudaGraphNodeTypeKernel) { return {}; } // params.kernel is valid for kernel nodes only
    cudaGraphNodeParams params{};
    CUDA_CHECK(cudaGraphNodeGetParams(node, &params));
    const cudaKernelNodeParamsV2& kernel = params.kernel;
    const char* symbol = nullptr;
    bool named         = false;
    switch (kernel.functionType) {
    case cudaKernelFunctionTypeKernel:
        named = cuKernelGetName(&symbol, reinterpret_cast<CUkernel>(kernel.kern)) == CUDA_SUCCESS;
        break;
    case cudaKernelFunctionTypeFunction:
        named = cuFuncGetName(&symbol, reinterpret_cast<CUfunction>(kernel.cuFunc)) == CUDA_SUCCESS;
        break;
    default: // a device entry (a __global__ function pointer), or unspecified
        named = cudaFuncGetName(&symbol, kernel.func) == cudaSuccess;
        if (!named) { (void)cudaGetLastError(); }
        break;
    }
    return named && symbol != nullptr ? std::string(symbol) : std::string();
}

} // namespace

// INFERNIX_PDL_SKEW_SELECT=k/n: only the kernels whose name's FNV-1a hash is k modulo n (unset: every kernel);
// INFERNIX_PDL_SKEW_LOG=1 prints each kernel's choice, hash and name once. The others launch serialized.
bool skew_selected(const void* kernel) {
    static std::unordered_map<const void*, bool> chosen;
    const std::lock_guard lock(registry_mutex());
    if (const auto it = chosen.find(kernel); it != chosen.end()) { return it->second; }
    const char* name = nullptr;
    if (cudaFuncGetName(&name, kernel) != cudaSuccess || name == nullptr) {
        (void)cudaGetLastError();
        name = "?";
        // Its graph node's name cannot be read either, so the skew would never delay its producers: say so.
        std::fprintf(stderr, "pdl-skew: a kernel's name cannot be read; its producers are not delayed\n");
    }
    std::uint64_t hash = 1469598103934665603ULL;
    for (const char* p = name; *p != '\0'; ++p) { hash = (hash ^ static_cast<unsigned char>(*p)) * 1099511628211ULL; }
    bool selected = true;
    if (const char* select = std::getenv("INFERNIX_PDL_SKEW_SELECT"); select != nullptr) {
        char* end          = nullptr;
        const auto bucket  = std::strtoull(select, &end, 10);
        const auto modulus = end != nullptr && *end == '/' ? std::strtoull(end + 1, nullptr, 10) : 1ULL;
        selected           = modulus == 0 || hash % modulus == bucket;
    }
    if (switch_on("INFERNIX_PDL_SKEW_LOG")) {
        std::fprintf(stderr, "pdl-skew %s %llu %s\n", selected ? "on" : "off", static_cast<unsigned long long>(hash),
                     name);
    }
    chosen.emplace(kernel, selected);
    // Selected or not, the kernel's code waits: a delay before it holds its writes back.
    waiters().emplace(name);
    return selected;
}

void skew_graph(cudaGraph_t graph, bool conditional_bodies_listed) {
    if (const char* early = std::getenv("INFERNIX_PDL_SKEW_EARLY"); early != nullptr && std::strcmp(early, "0") == 0) {
        return;
    }
    unsigned long long delay = 20000;
    if (const char* value = std::getenv("INFERNIX_PDL_SKEW_DELAY_NS"); value != nullptr) {
        delay = std::strtoull(value, nullptr, 10);
    }

    std::size_t node_count = 0;
    CUDA_CHECK(cudaGraphGetNodes(graph, nullptr, &node_count));
    std::vector<cudaGraphNode_t> nodes(node_count);
    CUDA_CHECK(cudaGraphGetNodes(graph, nodes.data(), &node_count));
    for (cudaGraphNode_t node : nodes) {
        const cudaGraphNodeType type = node_type(node);
        if (type == cudaGraphNodeTypeGraph || (type == cudaGraphNodeTypeConditional && !conditional_bodies_listed)) {
            throw std::logic_error("PDL skew: a captured graph holds a child or conditional graph whose kernels the "
                                   "skew does not reach");
        }
    }

    std::size_t edge_count = 0;
    CUDA_CHECK(cudaGraphGetEdges(graph, nullptr, nullptr, nullptr, &edge_count));
    std::vector<cudaGraphNode_t> from(edge_count);
    std::vector<cudaGraphNode_t> to(edge_count);
    std::vector<cudaGraphEdgeData> data(edge_count);
    CUDA_CHECK(cudaGraphGetEdges(graph, from.data(), to.data(), data.data(), &edge_count));

    // Early release: every programmatic edge activates once all of its producer's blocks have begun.
    std::size_t released = 0;
    std::vector<cudaGraphNode_t> producers;
    for (std::size_t i = 0; i < edge_count; ++i) {
        if (data[i].type != cudaGraphDependencyTypeProgrammatic) { continue; }
        if (data[i].from_port != cudaGraphKernelNodePortLaunchCompletion) {
            CUDA_CHECK(cudaGraphRemoveDependencies(graph, &from[i], &to[i], &data[i], 1));
            data[i].from_port = cudaGraphKernelNodePortLaunchCompletion;
            CUDA_CHECK(cudaGraphAddDependencies(graph, &from[i], &to[i], &data[i], 1));
            ++released;
        }
        if (std::find(producers.begin(), producers.end(), from[i]) == producers.end()) {
            producers.push_back(from[i]);
        }
    }

    // Late writes: a delay kernel before each producer that waits.
    std::size_t delayed    = 0;
    std::size_t not_waiting = 0;
    std::size_t unnamed     = 0; // producers whose name the driver did not give: never delayed
    if (delay > 0) {
        for (cudaGraphNode_t producer : producers) {
            bool waits             = false;
            const std::string name = kernel_name(producer);
            {
                const std::lock_guard lock(registry_mutex());
                waits = !name.empty() && waiters().contains(name);
            }
            if (!waits) {
                ++not_waiting;
                unnamed += name.empty() ? 1U : 0U;
                continue;
            }
            std::vector<cudaGraphNode_t> sources;
            std::vector<cudaGraphEdgeData> source_data;
            for (std::size_t i = 0; i < edge_count; ++i) {
                if (to[i] == producer) {
                    sources.push_back(from[i]);
                    source_data.push_back(data[i]);
                }
            }
            void* arguments[] = {&delay};
            cudaGraphNodeParams params{};
            params.type                       = cudaGraphNodeTypeKernel;
            params.kernel.func                = reinterpret_cast<void*>(skew_delay_kernel);
            params.kernel.functionType        = cudaKernelFunctionTypeDeviceEntry;
            params.kernel.gridDim             = dim3(1);
            params.kernel.blockDim            = dim3(32);
            params.kernel.sharedMemBytes      = 0;
            params.kernel.kernelParams        = arguments;
            cudaGraphNode_t delay_node        = nullptr;
            CUDA_CHECK(cudaGraphAddNode(&delay_node, graph, sources.empty() ? nullptr : sources.data(),
                                        source_data.empty() ? nullptr : source_data.data(), sources.size(), &params));
            cudaGraphEdgeData edge{};
            edge.type      = cudaGraphDependencyTypeProgrammatic;
            edge.from_port = cudaGraphKernelNodePortLaunchCompletion;
            CUDA_CHECK(cudaGraphAddDependencies(graph, &delay_node, &producer, &edge, 1));
            ++delayed;
        }
    }

    if (unnamed != 0) {
        std::fprintf(stderr, "pdl-skew graph: %zu producers' names cannot be read: they are not delayed\n", unnamed);
    }
    if (switch_on("INFERNIX_PDL_SKEW_LOG")) {
        std::fprintf(stderr,
                     "pdl-skew graph: %zu nodes, %zu programmatic edges released at launch completion, %zu producers "
                     "(%zu delayed %llu ns, %zu not known to wait)\n",
                     node_count, released, producers.size(), delayed, delay > 0 ? delay : 0ULL, not_waiting);
    }
}

} // namespace infernix::pdl
