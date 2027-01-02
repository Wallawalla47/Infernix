#pragma once

#include "core/device.h"

#include <cstdint>
#include <stdexcept>
#include <vector>

namespace infernix::test {

template <class Run>
void check_wide_graph(std::uint16_t* output, const std::vector<std::uint16_t>& eager, Run run) {
    cudaStream_t stream{};
    cudaGraph_t graph{};
    cudaGraphExec_t executable{};
    CUDA_CHECK(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
    CUDA_CHECK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
    run(stream);
    CUDA_CHECK(cudaStreamEndCapture(stream, &graph));
    CUDA_CHECK(cudaGraphInstantiate(&executable, graph, 0));
    const auto bytes = eager.size() * sizeof(*output);
    CUDA_CHECK(cudaMemsetAsync(output, 0xff, bytes, stream));
    CUDA_CHECK(cudaGraphLaunch(executable, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));
    std::vector<std::uint16_t> replay(eager.size());
    CUDA_CHECK(cudaMemcpy(replay.data(), output, bytes, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaGraphExecDestroy(executable));
    CUDA_CHECK(cudaGraphDestroy(graph));
    CUDA_CHECK(cudaStreamDestroy(stream));
    if (replay != eager) { throw std::runtime_error("wide graph and eager outputs differ"); }
}

} // namespace infernix::test
