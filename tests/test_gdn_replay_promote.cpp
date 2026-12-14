// promote_gdn_replay_row: after the call every plane holds, at layer l's block l * destination of the `width`-column
// view, the bytes the snapshot held at block l * rows + row, and every other byte is the snapshot's. Cases move rows
// down (rows above the destination stride, the tree's paths) and up (rows below it), from row 0 and side rows, at full
// and narrower widths, to the storage's capacity and to a width's own stride (Qwen4's replay_rows: its storage holds
// columns, not rows of its widest width), over 30 layers; row 0 at rows = destination changes nothing; a row outside
// [0, rows) and a destination past the storage throw.
#include "core/arena.h"
#include "core/device.h"
#include "core/gdn_replay_records.h"
#include "core/layout.h"

#include <cuda_runtime.h>

#include <cstdint>
#include <cstring>
#include <iostream>
#include <stdexcept>
#include <vector>

namespace {

constexpr int kSkip = 77;

struct Case {
    std::int32_t width;
    std::int32_t rows;
    std::int32_t row;
    std::int32_t destination; // 0: the storage's record capacity
};

int check(const infernix::GdnReplayRecords& records, void* device, std::size_t bytes, const Case& c,
          cudaStream_t stream) {
    std::vector<std::uint8_t> host(bytes);
    for (std::size_t i = 0; i < bytes; ++i) {
        host[i] = static_cast<std::uint8_t>(((i + 977U * static_cast<std::size_t>(c.rows + 3 * c.row)) * 2654435761U) >> 15);
    }
    CUDA_CHECK(cudaMemcpy(device, host.data(), bytes, cudaMemcpyHostToDevice));
    const std::int32_t destination = c.destination != 0 ? c.destination : records.spec.record_capacity;
    infernix::promote_gdn_replay_row(records, c.width, c.rows, c.row, destination, stream);
    CUDA_CHECK(cudaStreamSynchronize(stream));
    std::vector<std::uint8_t> expected = host, out(bytes);
    const infernix::GdnReplayRecords view = records.narrowed(c.width, c.rows);
    const auto layers   = static_cast<std::size_t>(records.spec.layers);
    const auto capacity = static_cast<std::size_t>(destination);
    if (!(c.row == 0 && static_cast<std::size_t>(c.rows) == capacity)) {
        for (const infernix::Tensor* plane : {&view.conv, &view.key, &view.value, &view.gate}) {
            const std::size_t run    = plane->bytes() / (static_cast<std::size_t>(c.rows) * layers);
            const std::size_t offset = static_cast<std::size_t>(static_cast<const std::uint8_t*>(plane->data) -
                                                                static_cast<const std::uint8_t*>(records.conv.data));
            for (std::size_t l = 0; l < layers; ++l) {
                std::memcpy(expected.data() + offset + run * l * capacity,
                            host.data() + offset + run * (l * static_cast<std::size_t>(c.rows) + static_cast<std::size_t>(c.row)),
                            run);
            }
        }
    }
    CUDA_CHECK(cudaMemcpy(out.data(), device, bytes, cudaMemcpyDeviceToHost));
    if (out == expected) { return 0; }
    std::size_t differ = 0;
    for (std::size_t i = 0; i < bytes; ++i) { differ += out[i] != expected[i] ? 1U : 0U; }
    std::cerr << "W=" << c.width << " rows=" << c.rows << " row=" << c.row << " capacity=" << capacity << ": " << differ
              << " of " << bytes << " bytes differ from the snapshot's moves\n";
    return 1;
}

} // namespace

int main() {
    int devices = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || devices == 0) { return kSkip; }
    cudaStream_t stream = nullptr;
    CUDA_CHECK(cudaStreamCreate(&stream));
    int failures = 0;
    // Record capacities 1 (one lane), 2 and 4 (more lanes than a tree's paths), the tree's widths up to 8.
    for (const std::int32_t capacity : {1, 2, 4}) {
        const infernix::GdnReplayRecordSpec spec{
            .layers          = 30,
            .record_capacity = capacity,
            .width           = 16,
            .conv_channels   = 64,
            .qk_heads        = 2,
            .value_heads     = 4,
            .key_dim         = 16,
            .value_dim       = 16,
        };
        infernix::LayoutBuilder builder;
        const auto layout       = infernix::plan_gdn_replay_records(builder, spec);
        const std::size_t bytes = builder.finish(256);
        void* device            = nullptr;
        CUDA_CHECK(cudaMalloc(&device, bytes));
        const infernix::GdnReplayRecords records({device, bytes}, layout);
        const Case cases[] = {{8, 2, 0, 0},  {8, 2, 1, 0}, {5, 3, 2, 0}, {16, 1, 0, 0}, {8, 2, 1, 0}, {4, 4, 3, 0},
                              {2, 8, 5, 0},  {16, capacity, 0, 0},
                              {8, 2, 1, 4},  {8, 4, 0, 2}, {4, 3, 2, 8}, {2, 4, 3, 8},  {2, 8, 0, 8}, {5, 3, 1, 6},
                              {16, 2, 1, 1}};
        for (const Case& c : cases) {
            const std::int64_t room = static_cast<std::int64_t>(spec.width) * capacity;
            if (static_cast<std::int64_t>(c.width) * c.rows > room ||
                static_cast<std::int64_t>(c.width) * (c.destination != 0 ? c.destination : capacity) > room) {
                continue;
            }
            failures += check(records, device, bytes, c, stream);
        }
        try {
            infernix::promote_gdn_replay_row(records, 8, 1, 1, capacity, stream);
            std::cerr << "a row outside [0, rows) did not throw\n";
            ++failures;
        } catch (const std::invalid_argument&) {}
        try {
            infernix::promote_gdn_replay_row(records, 8, 1, 0, 2 * capacity + 1, stream);
            std::cerr << "a destination past the storage did not throw\n";
            ++failures;
        } catch (const std::invalid_argument&) {}
        CUDA_CHECK(cudaFree(device));
    }
    CUDA_CHECK(cudaStreamDestroy(stream));
    if (failures != 0) {
        std::cerr << "GDN replay promote test failed\n";
        return 1;
    }
    std::cout << "GDN replay promote test passed\n";
    return 0;
}
