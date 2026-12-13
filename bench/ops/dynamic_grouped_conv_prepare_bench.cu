#include "core/weight.h"
#include "infernix/ops/dynamic_grouped_conv.h"
#include "ops/dynamic_grouped_conv/bf16/bf16_dynamic_grouped_conv_prepare_plan.h"

#include "direct_bf16_weight.cuh"
#include "infernix_bench_common.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>

using namespace infernix;
using namespace infernix::bench;

namespace {

constexpr std::int32_t kMaximumWidth     = 16;
constexpr std::int32_t kTaps             = 2;
constexpr std::int32_t kSides            = 2;
constexpr std::size_t kDefaultFlushBytes = 256ULL << 20;

struct Options {
    int hidden              = 5120; // Qwen3.8-27B's drafter; 2560 Qwen3.8-Flash-Next's, 3072 the third geometry
    int width               = 0;
    // The Op's plan, or the fused or split route forced at every shape (both qualified at every shape).
    ops::detail::DynamicConvPrepareChoice route = ops::detail::DynamicConvPrepareChoice::Plan;
    int batch               = 0;
    int warmup              = 8;
    int repeat              = 40;
    std::size_t flush_bytes = kDefaultFlushBytes;
};

Options parse_args(int argc, char** argv) {
    Options options;
    for (int index = 1; index < argc; ++index) {
        auto next = [&](const char* label) -> const char* {
            if (index + 1 >= argc) { throw std::invalid_argument(std::string("missing ") + label); }
            return argv[++index];
        };
        if (!std::strcmp(argv[index], "--hidden")) {
            options.hidden = std::atoi(next("hidden"));
        } else if (!std::strcmp(argv[index], "--width")) {
            options.width = std::atoi(next("width"));
        } else if (!std::strcmp(argv[index], "--batch")) {
            options.batch = std::atoi(next("batch"));
        } else if (!std::strcmp(argv[index], "--warmup")) {
            options.warmup = std::atoi(next("warmup"));
        } else if (!std::strcmp(argv[index], "--repeat")) {
            options.repeat = std::atoi(next("repeat"));
        } else if (!std::strcmp(argv[index], "--route")) {
            const std::string route = next("route");
            using ops::detail::DynamicConvPrepareChoice;
            if (route == "plan") {
                options.route = DynamicConvPrepareChoice::Plan;
            } else if (route == "fused") {
                options.route = DynamicConvPrepareChoice::Fused;
            } else if (route == "split") {
                options.route = DynamicConvPrepareChoice::Split;
            } else {
                throw std::invalid_argument("route must be plan, fused or split");
            }
        } else if (!std::strcmp(argv[index], "--flush-mib")) {
            const long mib = std::strtol(next("flush MiB"), nullptr, 10);
            if (mib <= 0) { throw std::invalid_argument("flush MiB must be positive"); }
            options.flush_bytes = static_cast<std::size_t>(mib) << 20;
        } else if (!std::strcmp(argv[index], "--help") || !std::strcmp(argv[index], "-h")) {
            std::printf(
                "usage: %s [--hidden 5120|2560|3072|2304|2048] [--width W] [--batch B] [--warmup N] [--repeat N]\n"
                "       [--route plan|fused|split] [--flush-mib N]\n",
                argv[0]);
            std::exit(0);
        } else {
            throw std::invalid_argument("unknown argument: " + std::string(argv[index]));
        }
    }
    if (options.hidden != 5120 && options.hidden != 2560 && options.hidden != 3072 && options.hidden != 2304 &&
        options.hidden != 2048) {
        throw std::invalid_argument("hidden must be 5120, 2560, 3072, 2304 or 2048");
    }
    if ((options.width != 0 && (options.width < 2 || options.width > 16)) || options.batch < 0 ||
        options.batch > 8 || options.warmup < 0 || options.repeat <= 0) {
        throw std::invalid_argument("warmup must be nonnegative and repeat positive");
    }
    return options;
}

void run_batch(int width, std::int32_t batch_size, const Options& options,
               const Tensor& norm_weight, const Tensor& base_kernel,
               const Weight& projection_weight, DeviceBuffer& residual_storage,
               DeviceBuffer& prepared_storage, DeviceBuffer& finish_storage,
               WorkspaceArena& workspace, bench::L2FlushBuffer& flush, cudaStream_t stream) {
    const std::int32_t tokens = width * batch_size;
    const std::int32_t hidden = options.hidden;
    Tensor residual(residual_storage.p, DType::BF16, {hidden, width, batch_size});
    Tensor prepared(prepared_storage.p, DType::BF16, {hidden, width, batch_size});
    Tensor finish_delta(finish_storage.p, DType::BF16, {hidden / 16, kTaps, width, batch_size});
    const auto launch = [&](cudaStream_t launch_stream) {
        workspace.reset();
        ops::detail::bf16_dynamic_grouped_conv_prepare_dispatch(options.route, residual, norm_weight, 1.0e-6F,
                                                                base_kernel, projection_weight, prepared,
                                                                finish_delta, workspace, launch_stream);
    };
    workspace.reset_peak();
    TimedGraph graph;
    graph.capture(stream, launch);
    const ColdTiming timing = measure_cold_launch([&](cudaStream_t s) { graph.launch(s); }, flush,
                                                  stream, options.warmup, options.repeat);
    const double seconds    = timing.median_us * 1.0e-6;
    const double projection_flops = 2.0 * (hidden / 4) * hidden * static_cast<double>(tokens);
    const double effective_tflops = projection_flops / seconds / 1.0e12;
    const std::size_t workspace_bytes = workspace.peak_used();
    std::printf("%d,%d,%d,%.3f,%.3f,%.3f,%.3f,%zu,%zu\n", width, batch_size, tokens,
                timing.median_us, timing.min_us, timing.p95_us, effective_tflops, workspace_bytes,
                graph.nodes());
}

} // namespace

int main(int argc, char** argv) {
    int device_count = 0;
    if (cudaGetDeviceCount(&device_count) != cudaSuccess || device_count == 0) {
        std::printf("SKIP: no usable CUDA device\n");
        return 0;
    }
    try {
        const Options options = parse_args(argc, argv);
        const std::int32_t hidden = options.hidden;
        DeviceBuffer residual =
            make_bf16(static_cast<std::size_t>(hidden) * kMaximumWidth * 8, 101U);
        DeviceBuffer norm = make_bf16(hidden, 103U, .8F, 1.2F);
        DeviceBuffer base = make_bf16(static_cast<std::size_t>(hidden) * kTaps * kSides, 105U);
        DirectBf16Weight projection = make_direct_bf16_weight(hidden / 4, hidden, 0x31U);
        DeviceBuffer prepared = make_zeros(static_cast<std::size_t>(hidden) * kMaximumWidth * 8 *
                                           sizeof(std::uint16_t));
        DeviceBuffer finish = make_zeros(static_cast<std::size_t>(hidden / 16) * kTaps * kMaximumWidth *
                                         8 * sizeof(std::uint16_t));
        bench::L2FlushBuffer flush(options.flush_bytes);
        const std::size_t workspace_bytes =
            ops::detail::bf16_dynamic_grouped_conv_prepare_workspace_capacity_bytes(options.route, hidden, 2, 16, 1, 8);
        WorkspaceArena workspace(std::max<std::size_t>(workspace_bytes, 256)); // a fused route takes none
        Tensor norm_weight(norm.p, DType::BF16, {hidden});
        Tensor base_kernel(base.p, DType::BF16, {hidden, kTaps, kSides});

        cudaStream_t stream = nullptr;
        CUDA_CHECK(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
        std::printf("# H %d, route %s\n", hidden,
                    options.route == ops::detail::DynamicConvPrepareChoice::Plan    ? "plan"
                    : options.route == ops::detail::DynamicConvPrepareChoice::Fused ? "fused"
                                                                                   : "split");
        std::printf("W,B,T,median_us,min_us,p95_us,effective_projection_tflops,workspace_bytes,"
                    "graph_nodes\n");
        for (int width = 2; width <= 16; ++width) {
            if (options.width && options.width != width) continue;
            for (std::int32_t batch_size = 1; batch_size <= 8; ++batch_size) {
                if (options.batch && options.batch != batch_size) continue;
                run_batch(width, batch_size, options, norm_weight, base_kernel, projection.weight,
                          residual, prepared, finish, workspace, flush, stream);
            }
        }
        CUDA_CHECK(cudaStreamDestroy(stream));
        return 0;
    } catch (const std::exception& error) {
        std::fprintf(stderr, "infernix_dynamic_grouped_conv_prepare_bench: %s\n", error.what());
        return 1;
    }
}
