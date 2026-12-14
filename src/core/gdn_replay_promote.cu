#include "core/gdn_replay_records.h"

#include "core/device.h"

#include <algorithm>
#include <stdexcept>

namespace infernix {

namespace {

struct PromotePlanes {
    unsigned char* base[4];
    std::uint64_t vectors[4]; // 16-byte vectors in one block: one layer's row of `width` columns
};
constexpr int kThreads   = 128;
constexpr int kMaxBlocks = 1024;

// Every thread owns one 16-byte offset of one plane's blocks and moves it through every layer, block l * rows + row
// onto block l * capacity (the destination rows). With capacity <= rows every destination lies below every later
// layer's source, so the layers go in increasing order; with capacity > rows above every earlier layer's source, so in
// decreasing order. A
// write therefore lands only on a source already consumed, and always by the same thread (candidates RX-106).
__global__ void __launch_bounds__(kThreads)
    promote_gdn_replay_row_kernel(const __grid_constant__ PromotePlanes planes, int layers, int rows, int capacity,
                                  int row) {
    const int plane              = static_cast<int>(blockIdx.y);
    const std::uint64_t vectors  = planes.vectors[plane];
    auto* data                   = reinterpret_cast<uint4*>(planes.base[plane]);
    const bool upward            = capacity > rows;
    const std::uint64_t step     = static_cast<std::uint64_t>(gridDim.x) * kThreads;
    for (std::uint64_t i = static_cast<std::uint64_t>(blockIdx.x) * kThreads + threadIdx.x; i < vectors; i += step) {
        for (int k = 0; k < layers; ++k) {
            const int l              = upward ? layers - 1 - k : k;
            const std::uint64_t to   = static_cast<std::uint64_t>(l) * static_cast<std::uint64_t>(capacity);
            const std::uint64_t from = static_cast<std::uint64_t>(l) * static_cast<std::uint64_t>(rows) +
                                       static_cast<std::uint64_t>(row);
            if (to != from) { data[to * vectors + i] = data[from * vectors + i]; }
        }
    }
}

} // namespace

void promote_gdn_replay_row(const GdnReplayRecords& records, std::int32_t width, std::int32_t rows, std::int32_t row,
                            std::int32_t destination_rows, cudaStream_t stream) {
    const std::int32_t capacity = destination_rows;
    if (row < 0 || row >= rows) { throw std::invalid_argument("promote_gdn_replay_row: row must be in [0, rows)"); }
    // Both views validate that their blocks fit the storage (layer l's destination block l * capacity, `width`
    // columns, lies inside the destination view's).
    (void)records.narrowed(width, capacity);
    if (row == 0 && rows == capacity) { return; }
    const GdnReplayRecords view = records.narrowed(width, rows);
    const auto layers           = static_cast<std::size_t>(records.spec.layers);
    const Tensor* list[4]       = {&view.conv, &view.key, &view.value, &view.gate};
    PromotePlanes planes{};
    std::uint64_t most = 0;
    for (int p = 0; p < 4; ++p) {
        const std::size_t run = list[p]->bytes() / (static_cast<std::size_t>(rows) * layers);
        if ((reinterpret_cast<std::uintptr_t>(list[p]->data) | run) % 16 != 0) {
            throw std::invalid_argument("promote_gdn_replay_row needs 16-byte aligned record blocks");
        }
        planes.base[p]    = static_cast<unsigned char*>(list[p]->data);
        planes.vectors[p] = run / 16;
        most              = std::max<std::uint64_t>(most, planes.vectors[p]);
    }
    if (most == 0) { return; }
    const auto blocks = static_cast<unsigned>(std::min<std::uint64_t>((most + kThreads - 1) / kThreads, kMaxBlocks));
    promote_gdn_replay_row_kernel<<<dim3(blocks, 4), kThreads, 0, stream>>>(
        planes, static_cast<int>(layers), static_cast<int>(rows), static_cast<int>(capacity), static_cast<int>(row));
    CUDA_CHECK(cudaGetLastError());
}

} // namespace infernix
