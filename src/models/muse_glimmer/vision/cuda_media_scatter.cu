#include "models/muse_glimmer/vision/cuda_media_scatter.h"

#include "models/muse_glimmer/geometry.h"

#include <cuda_runtime.h>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>

namespace infernix::models::muse_glimmer::vision {
namespace {

constexpr std::uint32_t H = 6656;
constexpr std::uint32_t kBlock = 128;
constexpr std::uint32_t kPacks = H * sizeof(std::uint16_t) / sizeof(uint4);
static_assert(H * sizeof(std::uint16_t) % sizeof(uint4) == 0);

__global__ void scatter(const uint4* source, const CudaMediaScatterRow* table, uint4* destination,
                        unsigned rows, unsigned prompt_rows) {
    const auto i = std::uint64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= std::uint64_t(rows) * kPacks) { return; }
    const auto row = table[i / kPacks];
    if (row.token_position >= prompt_rows || row.flat_projector_row >= rows) { return; }
    const auto j = i % kPacks;
    destination[std::uint64_t(row.token_position) * kPacks + j] =
        source[std::uint64_t(row.flat_projector_row) * kPacks + j];
}

__global__ void scatter_prefill(const uint4* source, const std::uint32_t* positions, uint4* destination,
                                unsigned rows, unsigned first, unsigned count) {
    const auto i = std::uint64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= std::uint64_t(rows) * kPacks) { return; }
    const auto absolute = positions[i / kPacks];
    if (absolute < first || absolute - first >= count) { return; }
    const auto target = std::uint64_t(absolute - first) * kPacks + i % kPacks;
    destination[target] = source[i];
}

bool overlap(std::uintptr_t a, std::uint64_t a_bytes, std::uintptr_t b, std::uint64_t b_bytes) {
    return a <= b ? b - a < a_bytes : a - b < b_bytes;
}

} // namespace

void cuda_scatter_vision_embeddings(const std::uint16_t* projection, const CudaMediaScatterRow* rows,
    std::uint16_t* embeddings, std::uint32_t projected_rows, std::uint32_t prompt_rows, cudaStream_t stream) {
    if (projected_rows == 0) { return; }
    const auto source = reinterpret_cast<std::uintptr_t>(projection);
    const auto target = reinterpret_cast<std::uintptr_t>(embeddings);
    const auto source_bytes = std::uint64_t(projected_rows) * H * sizeof(std::uint16_t);
    const auto target_bytes = std::uint64_t(prompt_rows) * H * sizeof(std::uint16_t);
    if (!projection || !rows || !embeddings || projected_rows > prompt_rows || prompt_rows > 1048576 ||
            source % 16 != 0 || target % 16 != 0 ||
            (source <= target ? target - source < source_bytes : source - target < target_bytes)) {
        throw std::invalid_argument("invalid or overlapping Muse device scatter buffers");
    }
    const auto grid = static_cast<unsigned>((std::uint64_t(projected_rows) * kPacks + kBlock - 1) / kBlock);
    scatter<<<grid, kBlock, 0, stream>>>(reinterpret_cast<const uint4*>(projection), rows,
        reinterpret_cast<uint4*>(embeddings), projected_rows, prompt_rows);
    const auto error = cudaGetLastError();
    if (error != cudaSuccess) {
        throw std::runtime_error(std::string("Muse projected BF16 embedding scatter: ") + cudaGetErrorString(error));
    }
}

void cuda_scatter_vision_prefill(const std::uint16_t* projection, const std::uint32_t* positions,
    std::uint16_t* embeddings, std::uint32_t projected_rows, std::uint32_t first, std::uint32_t count,
    cudaStream_t stream) {
    if (projected_rows == 0) { return; }
    const auto src = reinterpret_cast<std::uintptr_t>(projection);
    const auto idx = reinterpret_cast<std::uintptr_t>(positions);
    const auto dst = reinterpret_cast<std::uintptr_t>(embeddings);
    const auto sb = std::uint64_t(projected_rows) * H * sizeof(std::uint16_t);
    const auto ib = std::uint64_t(projected_rows) * sizeof(std::uint32_t);
    const auto db = std::uint64_t(count) * H * sizeof(std::uint16_t);
    if (!src || !idx || !dst || src % 16 || dst % 16 || idx % alignof(std::uint32_t) ||
            projected_rows > count || count > kTargetWindow || first >= kTargetMaxContext ||
            count > kTargetMaxContext - first || overlap(src, sb, idx, ib) ||
            overlap(src, sb, dst, db) || overlap(idx, ib, dst, db)) {
        throw std::invalid_argument("invalid or overlapping Muse device prefill scatter buffers");
    }
    const auto grid = static_cast<unsigned>((std::uint64_t(projected_rows) * kPacks + kBlock - 1) / kBlock);
    scatter_prefill<<<grid, kBlock, 0, stream>>>(reinterpret_cast<const uint4*>(projection), positions,
                                               reinterpret_cast<uint4*>(embeddings), projected_rows, first, count);
    const auto error = cudaGetLastError();
    if (error != cudaSuccess) {
        throw std::runtime_error(std::string("Muse vision prefill scatter: ") + cudaGetErrorString(error));
    }
}

} // namespace infernix::models::muse_glimmer::vision
