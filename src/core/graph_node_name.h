#pragma once

#include <cuda_runtime.h>

#include <string>

namespace infernix {

[[nodiscard]] cudaGraphNodeType graph_node_type(cudaGraphNode_t node);

// A kernel node's symbol, or empty (a node of another type, or a name the driver cannot give).
[[nodiscard]] std::string graph_kernel_symbol(cudaGraphNode_t node);

} // namespace infernix
