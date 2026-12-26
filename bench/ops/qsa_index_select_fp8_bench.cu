// qsa_index_select_fp8 for one row of W columns at the end of a C-token history, in a graph captured at a bound that the history may stay
// far under, as a decode graph's is. Cold (after an L2 flush) and warm medians, and a digest of the selected ids to compare two builds with.
#include "infernix/ops/qsa_index_select_fp8.h"
#include "infernix_bench_common.h"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <random>
#include <sstream>
#include <string>
#include <vector>

using namespace infernix;
using namespace infernix::bench;

namespace {

std::vector<int> list(const char* text) {
    std::vector<int> values;
    std::stringstream in(text);
    for (std::string item; std::getline(in, item, ',');) {
        values.push_back(std::atoi(item.c_str()));
        if (values.back() < 1) { throw std::invalid_argument("lists take positive numbers"); }
    }
    return values;
}

template <class T>
DeviceBuffer on_device(const std::vector<T>& values) {
    DeviceBuffer out(values.size() * sizeof(T));
    upload(out.p, values.data(), out.bytes);
    return out;
}

// Finite E4M3 codes.
std::vector<std::uint8_t> codes(std::size_t n, unsigned seed) {
    std::mt19937 random(seed);
    std::vector<std::uint8_t> out(n);
    for (auto& x : out) {
        const unsigned v = random();
        x                = static_cast<std::uint8_t>((v & 128) | ((v >> 8) % 127));
    }
    return out;
}

void run(int context, int width, int bound, int warmup, int repeat, L2FlushBuffer& flush) {
    constexpr int kTop = 2048;
    const int pages    = (bound + 63) / 64;
    std::vector<int> table(pages), positions(width);
    std::iota(table.begin(), table.end(), 0);
    std::shuffle(table.begin(), table.end(), std::mt19937(5));
    std::iota(positions.begin(), positions.end(), context - width);
    std::mt19937 random(9);
    std::vector<float> factors(4 * static_cast<std::size_t>(width)), scales(64 * static_cast<std::size_t>(pages));
    for (float& x : factors) { x = (static_cast<int>(random() % 255) - 127) / 64.0F; }
    for (float& x : scales) { x = std::ldexp(1.0F, -8 + static_cast<int>(random() % 4)); }
    const DeviceBuffer dq = on_device(codes(512 * static_cast<std::size_t>(width), 1)), dk = on_device(codes(8192 * static_cast<std::size_t>(pages), 2)),
                       df = on_device(factors), ds = on_device(scales), dt = on_device(table), dp = on_device(positions), dr = make_zeros(sizeof(int));
    const auto bytes = ops::qsa_index_select_fp8_scratch_bytes(width, bound);
    const DeviceBuffer scratch(std::max<std::size_t>(bytes, 8)), ids(sizeof(int) * kTop * static_cast<std::size_t>(width)), counts(sizeof(int) * static_cast<std::size_t>(width));
    const Tensor q(dq.p, DType::FP8_E4M3FN, {128, 4, width}), f(df.p, DType::FP32, {4, width}), k(dk.p, DType::FP8_E4M3FN, {128, 64, 1, pages}),
        s(ds.p, DType::FP32, {1, 64, 1, pages});
    ops::QsaBatch batch;
    batch.batch         = 1;
    batch.width         = width;
    batch.block_tables  = Tensor(dt.p, DType::I32, {pages, 1});
    batch.table_rows    = Tensor(dr.p, DType::I32, {1});
    batch.positions     = Tensor(dp.p, DType::I32, {width});
    batch.context_bound = bound;
    Tensor selected(ids.p, DType::I32, {kTop, width}), count(counts.p, DType::I32, {width});

    cudaStream_t stream = nullptr;
    CUDA_CHECK(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
    {
        TimedGraph graph;
        graph.capture(stream, [&](cudaStream_t to) { ops::qsa_index_select_fp8(q, f, k, s, batch, bound, scratch.p, bytes, selected, count, to); });
        const ColdTiming cold = measure_cold_graph(graph, flush, stream, warmup, repeat);
        const ColdTiming warm = measure_graph(graph, stream, warmup, repeat);
        std::vector<int> out(kTop * static_cast<std::size_t>(width));
        read_back(out.data(), ids.p, ids.bytes);
        std::uint64_t digest = 1469598103934665603ULL;
        if (context - width >= kTop) {
            for (const int id : out) { digest = (digest ^ static_cast<std::uint32_t>(id)) * 1099511628211ULL; }
        }
        std::printf("context %7d width %5d bound %7d | cold_us %8.2f warm_us %8.2f p95 %8.2f | nodes %2zu scratch %6.2f MiB | ids %016llx\n", context, width, bound, cold.median_us,
                    warm.median_us, warm.p95_us, graph.nodes(), static_cast<double>(bytes) / (1 << 20), static_cast<unsigned long long>(digest));
    }
    CUDA_CHECK(cudaStreamDestroy(stream));
}

} // namespace

int main(int argc, char** argv) {
    int devices = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || devices == 0) {
        std::printf("SKIP: no usable CUDA device\n");
        return 0;
    }
    std::vector<int> contexts{2560, 6400, 20000, 62000, 160000}, widths{1, 4, 8};
    int bound = 160000, warmup = 10, repeat = 61;
    for (int i = 1; i < argc; ++i) {
        if (!std::strcmp(argv[i], "--contexts") && i + 1 < argc) {
            contexts = list(argv[++i]);
        } else if (!std::strcmp(argv[i], "--widths") && i + 1 < argc) {
            widths = list(argv[++i]);
        } else if (!std::strcmp(argv[i], "--bound") && i + 1 < argc) {
            bound = list(argv[++i]).at(0);
        } else if (!std::strcmp(argv[i], "--repeat") && i + 1 < argc) {
            repeat = list(argv[++i]).at(0);
        } else {
            std::fprintf(stderr, "usage: %s [--contexts C,...] [--widths W,...] [--bound N] [--repeat N]\n", argv[0]);
            return 2;
        }
    }
    L2FlushBuffer flush(256U << 20);
    for (const int width : widths) {
        for (const int context : contexts) {
            if (context > bound || width > context) { continue; }
            run(context, width, bound, warmup, repeat, flush);
        }
    }
    return 0;
}
