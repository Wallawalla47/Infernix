#include "core/graph_node_name.h"

#include "core/device.h"

#include <cuda.h>

namespace infernix {

cudaGraphNodeType graph_node_type(cudaGraphNode_t node) {
    cudaGraphNodeType type{};
    CUDA_CHECK(cudaGraphNodeGetType(node, &type));
    return type;
}

std::string graph_kernel_symbol(cudaGraphNode_t node) {
    if (graph_node_type(node) != cudaGraphNodeTypeKernel) { return {}; } // params.kernel is valid for kernel nodes only
    // The generic node query (CUDA 13.5 marks the per-type cudaGraphKernelNodeGetParams for deprecation).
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

} // namespace infernix
