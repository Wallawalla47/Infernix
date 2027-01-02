#include "ops/common/dynamic_shared.cuh"

#include <cstdio>
#include <stdexcept>

namespace {
__global__ void shared_probe(int* result) {
    extern __shared__ int words[];
    words[threadIdx.x] = gridDim.x;
    __syncthreads();
    if (threadIdx.x == 0 && blockIdx.x == 0) { *result = words[31]; }
}

std::uint64_t probe(int device) {
    CUDA_CHECK(cudaSetDevice(device));
    int sms = 0;
    CUDA_CHECK(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, device));
    const auto context = infernix::launch_context();
    if (sms != context.multiprocessors) { throw std::runtime_error("wrong persistent grid size"); }
    constexpr int bytes = 68 * 1024;
    int* result = nullptr;
    CUDA_CHECK(cudaMalloc(&result, sizeof(int)));
    const int size = infernix::ops::detail::reserve_dynamic_shared<shared_probe, bytes, true>();
    cudaFuncAttributes attributes{};
    CUDA_CHECK(cudaFuncGetAttributes(&attributes, shared_probe));
    if (attributes.maxDynamicSharedSizeBytes < bytes) { throw std::runtime_error("missing shared memory opt-in"); }
    shared_probe<<<context.multiprocessors, 32, size>>>(result);
    CUDA_CHECK(cudaGetLastError());
    int actual = 0;
    CUDA_CHECK(cudaMemcpy(&actual, result, sizeof(int), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaFree(result));
    if (actual != sms) { throw std::runtime_error("grid disagrees with device"); }
    return context.id;
}
} // namespace

int main() {
    int count = 0, first = -1, tested = 0;
    CUDA_CHECK(cudaGetDeviceCount(&count));
    for (int i = 0; i < count; ++i) {
        cudaDeviceProp props{};
        CUDA_CHECK(cudaGetDeviceProperties(&props, i));
        if (props.major != 12 || props.minor != 0) { continue; }
        if (first < 0) { first = i; }
        (void)probe(i);
        ++tested;
    }
    if (first < 0) { return 77; }
    const auto before = probe(first);
    // This standalone test owns no other CUDA resources.
    CUDA_CHECK(cudaDeviceReset());
    if (before == probe(first)) { throw std::runtime_error("reset reused launch identity"); }
    std::printf("shared launch after context reset, %d eligible device(s)\n", tested);
}
