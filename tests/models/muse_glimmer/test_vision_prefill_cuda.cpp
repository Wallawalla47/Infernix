#include "models/muse_glimmer/geometry.h"
#include "models/muse_glimmer/vision/cuda_media_scatter.h"

#include <cuda_runtime_api.h>

#include <array>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <stdexcept>
#include <string_view>
#include <vector>

using namespace infernix::models::muse_glimmer;

namespace {

void check(cudaError_t status) {
    if (status != cudaSuccess) { throw std::runtime_error(cudaGetErrorString(status)); }
}

class Stream {
public:
    Stream() { check(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking)); }
    ~Stream() { (void)cudaStreamDestroy(stream); }
    Stream(const Stream&) = delete;
    Stream& operator=(const Stream&) = delete;
    cudaStream_t stream{};
};

template<class T>
class Storage {
public:
    explicit Storage(std::size_t count) {
        void* result = nullptr;
        check(cudaMalloc(&result, count * sizeof(T)));
        data = static_cast<T*>(result);
    }
    ~Storage() { (void)cudaFree(data); }
    Storage(const Storage&) = delete;
    Storage& operator=(const Storage&) = delete;
    T* data{};
};

template<class Fn>
void reject(Fn fn) {
    try { fn(); }
    catch (const std::invalid_argument&) { return; }
    throw std::runtime_error("bad GPU prefill scatter was accepted");
}

} // namespace

int main() {
    constexpr auto h = kTargetHiddenSize, token_rows = 7U, media_rows = 3U, first = 2046U;
    // These misuses must be rejected by the host wrapper before any call on a CUDA device.
    auto* invalid = reinterpret_cast<std::uint16_t*>(4096);
    auto* indices = reinterpret_cast<std::uint32_t*>(8);
    reject([&] { vision::cuda_scatter_vision_prefill(invalid, indices, invalid, 1, first, 7, nullptr); });
    reject([&] {
        vision::cuda_scatter_vision_prefill(invalid, indices, reinterpret_cast<std::uint16_t*>(262144),
                                          media_rows, kTargetMaxContext - 1, token_rows, nullptr);
    });

    int devices = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || devices == 0) { return 77; }
    int dev = 0, major = 0, minor = 0;
    check(cudaGetDevice(&dev));
    check(cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev));
    check(cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, dev));
    if (major != 12 || minor != 0) { return 77; }

    const Stream stream;
    const Storage<std::uint16_t> source(h * media_rows), destination(h * token_rows);
    const Storage<std::uint32_t> positions(media_rows);
    const std::array<std::uint32_t, media_rows> absolute{first, first + 2, first + token_rows - 1};
    std::vector<std::uint16_t> projected(h * media_rows);
    std::vector<std::uint16_t> actual(h * token_rows);
    for (std::size_t i = 0; i < projected.size(); ++i) {
        projected[i] = static_cast<std::uint16_t>(i * 127 + 3);
    }
    check(cudaMemcpyAsync(source.data, projected.data(), projected.size() * sizeof(projected.front()),
                          cudaMemcpyHostToDevice, stream.stream));
    check(cudaMemcpyAsync(positions.data, absolute.data(), sizeof(absolute), cudaMemcpyHostToDevice, stream.stream));
    check(cudaMemsetAsync(destination.data, 0x5a, actual.size() * sizeof(actual.front()), stream.stream));
    vision::cuda_scatter_vision_prefill(source.data, positions.data, destination.data,
                                      media_rows, first, token_rows, stream.stream);
    check(cudaMemcpyAsync(actual.data(), destination.data, actual.size() * sizeof(actual.front()),
                          cudaMemcpyDeviceToHost, stream.stream));
    check(cudaStreamSynchronize(stream.stream));

    std::array<std::uint16_t, h> text;
    text.fill(0x5a5a);
    std::size_t replaced = 0;
    for (std::size_t row = 0; row < token_rows; ++row) {
        const auto* oracle = text.data();
        if (replaced < media_rows && first + row == absolute[replaced]) {
            oracle = projected.data() + replaced++ * h;
        }
        if (std::memcmp(actual.data() + row * h, oracle, h * sizeof(std::uint16_t)) != 0) {
            throw std::runtime_error("projector device scatter modified the wrong row or word");
        }
    }
    if (replaced != media_rows) { throw std::runtime_error("incomplete projector device fixture"); }
    std::cout << "Muse vision prefill device scatter: 3 exact BF16 rows, 4 untouched text rows\n";
}
