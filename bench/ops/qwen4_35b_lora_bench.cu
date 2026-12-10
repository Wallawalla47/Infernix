// Performance bench for Qwen4-35B-A3B Dense8's adapted decode projections (--lora, docs/lora.md): each site's
// projection without a term, with its term (U given), the site's lora_shrink alone, and the shrink then the adapted
// projection (the decode chain an adapter adds to; "cost" = chain - plain). Every timing is a CUDA Graph that runs the
// call once on each of a rotation of weight, A and B copies (more bytes than L2 holds, so each call streams its
// operands from DRAM as a decode step's layers do, back to back as they run), its median replay over the copies.
//   ./infernix_qwen4_35b_lora_bench [--rank 32] [--tokens 1,2,4,8,16] [--site gdn-in|out|gate/up|down|router]
//                                   [--repeat 40]
#include "core/arena.h"
#include "core/weight.h"
#include "infernix/ops/gdn_input_proj.h"
#include "infernix/ops/linear.h"
#include "infernix/ops/linear_swiglu.h"
#include "infernix/ops/lora.h"
#include "infernix/ops/projection_fp32.h"
#include "infernix_bench_common.h"
#include "quantized_weight.cuh"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <stdexcept>
#include <string>
#include <vector>

using namespace infernix;
using namespace infernix::bench;

namespace {

// A rotation's operand bytes: four times the 5090's L2, so a copy is evicted before the next replay reads it again.
constexpr std::size_t kRotationBytes = 384ULL << 20;

std::vector<int> parse_list(const char* raw) {
    std::vector<int> result;
    const std::string text(raw);
    std::size_t begin = 0;
    while (begin < text.size()) {
        const std::size_t end = text.find(',', begin);
        const int value       = std::stoi(text.substr(begin, end == std::string::npos ? end : end - begin));
        if (value <= 0) { throw std::invalid_argument("values must be positive"); }
        result.push_back(value);
        if (end == std::string::npos) { break; }
        begin = end + 1;
    }
    if (result.empty()) { throw std::invalid_argument("the list must not be empty"); }
    return result;
}

// One copy of a site's operands: the parent's Q8 weight (or the router's BF16 rows), the stacked A and B.
struct Copy {
    PackedQuantizedWeight q;
    DeviceBuffer rows;  // router: [2048, 256] BF16
    DeviceBuffer score; // router: [2048, 1] BF16
    DeviceBuffer a;
    DeviceBuffer b;
};

using Body = std::function<void(cudaStream_t, int)>; // (stream, copy)

// Microseconds a call: the median replay of a graph that runs `body` once on each copy, over the copies.
double time_rotation(const Body& body, int copies, cudaStream_t stream, int repeat) {
    TimedGraph graph;
    graph.capture(stream, [&](cudaStream_t s) {
        for (int c = 0; c < copies; ++c) { body(s, c); }
    });
    for (int i = 0; i < 3; ++i) { graph.launch(stream); }
    CUDA_CHECK(cudaStreamSynchronize(stream));
    std::vector<double> samples;
    samples.reserve(static_cast<std::size_t>(repeat));
    for (int i = 0; i < repeat; ++i) { samples.push_back(graph.launch_timed(stream)); }
    return summarize_timings(std::move(samples)).median_us / copies;
}

struct Site {
    const char* name;
    std::int32_t shrink_rows; // the site's stacked A rows (U rows)
    std::int32_t k;           // the site's input rows
};

// One site's four timings at T columns. `project(stream, copy, term)` runs the site's projection on a copy (term null:
// none); `term_of(copy)` is the copy's addend.
void report(int t, const Site& site, int copies,
            const std::function<void(cudaStream_t, int, const ops::LoraAddend*)>& project,
            const std::function<ops::LoraAddend(int)>& term_of, const Tensor& x, const std::vector<Copy>& copy,
            Tensor& u, cudaStream_t stream, int repeat) {
    const auto shrink_on = [&](cudaStream_t s, int c) {
        ops::lora_shrink(x, {copy[static_cast<std::size_t>(c)].a.p, site.shrink_rows, site.k}, u, s);
    };
    const double plain = time_rotation([&](cudaStream_t s, int c) { project(s, c, nullptr); }, copies, stream, repeat);
    const double with  = time_rotation(
        [&](cudaStream_t s, int c) {
            const ops::LoraAddend term = term_of(c);
            project(s, c, &term);
        },
        copies, stream, repeat);
    const double shrink = time_rotation(shrink_on, copies, stream, repeat);
    const double chain  = time_rotation(
        [&](cudaStream_t s, int c) {
            shrink_on(s, c);
            const ops::LoraAddend term = term_of(c);
            project(s, c, &term);
        },
        copies, stream, repeat);
    std::printf("%-8s T=%-3d plain %7.2f us  term %7.2f (%+6.2f)  shrink [%d,%d] %6.2f  chain %7.2f  cost %+6.2f us"
                "  (%d copies)\n",
                site.name, t, plain, with, with - plain, site.shrink_rows, site.k, shrink, chain, chain - plain,
                copies);
}

int rotation_copies(std::size_t bytes) {
    return static_cast<int>(std::clamp<std::size_t>((kRotationBytes + bytes - 1) / bytes, 8, 256));
}

} // namespace

int main(int argc, char** argv) {
    int count = 0;
    if (cudaGetDeviceCount(&count) != cudaSuccess || count == 0) {
        std::printf("SKIP: no usable CUDA device\n");
        return 0;
    }
    int rank                = 32;
    int repeat              = 40;
    std::vector<int> tokens = {1, 2, 4, 8, 16};
    std::string only;
    for (int i = 1; i < argc; ++i) {
        if (!std::strcmp(argv[i], "--rank") && i + 1 < argc) {
            rank = std::atoi(argv[++i]);
        } else if (!std::strcmp(argv[i], "--tokens") && i + 1 < argc) {
            tokens = parse_list(argv[++i]);
        } else if (!std::strcmp(argv[i], "--site") && i + 1 < argc) {
            only = argv[++i];
        } else if (!std::strcmp(argv[i], "--repeat") && i + 1 < argc) {
            repeat = std::atoi(argv[++i]);
        } else {
            std::fprintf(stderr,
                         "usage: %s [--rank R (multiple of 16, <= 128)] [--tokens T[,T...] (<= 16)] "
                         "[--site gdn-in|out|gate/up|down|router] [--repeat N]\n",
                         argv[0]);
            return 2;
        }
    }
    if (rank <= 0 || rank % 16 != 0 || rank > ops::kLoraMaxRank || repeat <= 0) {
        std::fprintf(stderr, "--rank must be a multiple of 16 up to %d; --repeat positive\n", ops::kLoraMaxRank);
        return 2;
    }
    for (const int t : tokens) {
        if (t > 16) {
            std::fprintf(stderr, "--tokens: decode and verification widths (at most 16)\n");
            return 2;
        }
    }
    try {
        cudaStream_t stream = nullptr;
        CUDA_CHECK(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
        const int tmax = 16;
        const int r    = rank;
        DeviceBuffer x2048   = make_bf16(static_cast<std::size_t>(2048) * tmax, 0x71U);
        DeviceBuffer x4096   = make_bf16(static_cast<std::size_t>(4096) * tmax, 0x72U);
        DeviceBuffer x512    = make_bf16(static_cast<std::size_t>(512) * tmax, 0x73U);
        DeviceBuffer out_buf = make_zeros(static_cast<std::size_t>(12288) * tmax * 4);
        DeviceBuffer z_buf   = make_zeros(static_cast<std::size_t>(4096) * tmax * 2);
        DeviceBuffer u_buf   = make_zeros(static_cast<std::size_t>(4 * r) * tmax * 2);
        WorkspaceArena ws(64ULL << 20);
        const auto addend = [&](const void* b, int u_rows, std::initializer_list<ops::LoraSegment> segments) {
            ops::LoraAddend term;
            term.b      = b;
            term.rank   = r;
            term.u      = u_buf.p;
            term.u_rows = u_rows;
            for (const ops::LoraSegment& s : segments) { term.segment[static_cast<std::size_t>(term.segments++)] = s; }
            return term;
        };
        // A site's rotation: `q_rows` x `k` Q8 parent rows (0: the router's BF16 rows), A [a_rows, k], B [b_rows, r].
        const auto make_copies = [&](std::int32_t q_rows, std::int32_t k, std::int32_t a_rows, std::int32_t b_rows,
                                     std::uint64_t seed) {
            const std::size_t q_bytes = q_rows > 0 ? static_cast<std::size_t>(q_rows) * k * 33 / 32
                                                   : static_cast<std::size_t>(257) * 2048 * 2;
            const std::size_t bytes   = q_bytes + (static_cast<std::size_t>(a_rows) * k + b_rows * r) * 2;
            const int copies          = rotation_copies(bytes);
            std::vector<Copy> result(static_cast<std::size_t>(copies));
            for (int c = 0; c < copies; ++c) {
                Copy& copy = result[static_cast<std::size_t>(c)];
                const std::uint64_t s = seed + 0x1000U * static_cast<std::uint64_t>(c);
                if (q_rows > 0) {
                    copy.q = make_row_split_weight(QType::Q8_G32_FP16, q_rows, k, k, s);
                } else {
                    copy.rows  = make_bf16(static_cast<std::size_t>(2048) * 256, s, -0.05F, 0.05F);
                    copy.score = make_bf16(2048, s + 1, -0.05F, 0.05F);
                }
                copy.a = make_bf16(static_cast<std::size_t>(a_rows) * k, s + 2, -0.03F, 0.03F);
                copy.b = make_bf16(static_cast<std::size_t>(b_rows) * r, s + 3, -0.05F, 0.05F);
            }
            return result;
        };
        const auto want = [&](const char* name) { return only.empty() || only == name; };
        std::vector<Copy> gdn, out, gu, down, route;
        if (want("gdn-in")) { gdn = make_copies(12288, 2048, 4 * r, 12288, 0x61U); }
        if (want("out")) { out = make_copies(2048, 4096, r, 2048, 0x62U); }
        if (want("gate/up")) { gu = make_copies(1024, 2048, 2 * r, 1024, 0x63U); }
        if (want("down")) { down = make_copies(2048, 512, r, 2048, 0x64U); }
        if (want("router")) { route = make_copies(0, 2048, 3 * r, 272, 0x65U); }
        const auto n = [](const std::vector<Copy>& v) { return static_cast<int>(v.size()); };
        for (const int t : tokens) {
            Tensor x2(x2048.p, DType::BF16, {2048, t}), x4(x4096.p, DType::BF16, {4096, t}),
                x5(x512.p, DType::BF16, {512, t});
            if (want("gdn-in")) {
                Tensor qkv(out_buf.p, DType::BF16, {8192, t}), z(z_buf.p, DType::BF16, {4096, t});
                Tensor u(u_buf.p, DType::BF16, {4 * r, t});
                // qkv's rows at U slot 0, z's at slot 1 (in_proj_qkv's and in_proj_z's modules).
                report(
                    t, {"gdn-in", 4 * r, 2048}, n(gdn),
                    [&](cudaStream_t s, int c, const ops::LoraAddend* l) {
                        ops::gdn_input_proj(x2, gdn[static_cast<std::size_t>(c)].q.weight, qkv, z,
                                            ops::LinearPolicy::A16ColumnInvariant, ws, s, ops::LinearRoutes::Exact, l);
                    },
                    [&](int c) {
                        return addend(gdn[static_cast<std::size_t>(c)].b.p, 4 * r,
                                      {{8192, 0, 2.0F}, {12288, r, 2.0F}});
                    },
                    x2, gdn, u, stream, repeat);
            }
            if (want("out")) {
                Tensor y(out_buf.p, DType::BF16, {2048, t});
                Tensor u(u_buf.p, DType::BF16, {r, t});
                report(
                    t, {"out", r, 4096}, n(out),
                    [&](cudaStream_t s, int c, const ops::LoraAddend* l) {
                        ops::linear(x4, out[static_cast<std::size_t>(c)].q.weight, y, ops::LinearPolicy::A16Only, ws, s,
                                    ops::LinearRoutes::Exact, l);
                    },
                    [&](int c) { return addend(out[static_cast<std::size_t>(c)].b.p, r, {{2048, 0, 2.0F}}); }, x4, out,
                    u, stream, repeat);
            }
            if (want("gate/up")) {
                Tensor y(out_buf.p, DType::BF16, {512, t});
                Tensor u(u_buf.p, DType::BF16, {2 * r, t});
                report(
                    t, {"gate/up", 2 * r, 2048}, n(gu),
                    [&](cudaStream_t s, int c, const ops::LoraAddend* l) {
                        ops::linear_swiglu(x2, gu[static_cast<std::size_t>(c)].q.weight, y,
                                           ops::LinearPolicy::A16ColumnInvariant, ws, s, ops::LinearRoutes::Exact, l);
                    },
                    [&](int c) {
                        return addend(gu[static_cast<std::size_t>(c)].b.p, 2 * r, {{512, 0, 2.0F}, {1024, r, 2.0F}});
                    },
                    x2, gu, u, stream, repeat);
            }
            if (want("down")) {
                Tensor y(out_buf.p, DType::BF16, {2048, t});
                Tensor u(u_buf.p, DType::BF16, {r, t});
                report(
                    t, {"down", r, 512}, n(down),
                    [&](cudaStream_t s, int c, const ops::LoraAddend* l) {
                        ops::linear(x5, down[static_cast<std::size_t>(c)].q.weight, y, ops::LinearPolicy::A16Only, ws,
                                    s, ops::LinearRoutes::Exact, l);
                    },
                    [&](int c) { return addend(down[static_cast<std::size_t>(c)].b.p, r, {{2048, 0, 2.0F}}); }, x5,
                    down, u, stream, repeat);
            }
            if (want("router")) {
                // The router's 256 expert rows unadapted, the score row at U slot 2 (the shared input site's third).
                Tensor y(out_buf.p, DType::FP32, {257, t});
                Tensor u(u_buf.p, DType::BF16, {3 * r, t});
                report(
                    t, {"router", 3 * r, 2048}, n(route),
                    [&](cudaStream_t s, int c, const ops::LoraAddend* l) {
                        const Copy& copy = route[static_cast<std::size_t>(c)];
                        Tensor rw(copy.rows.p, DType::BF16, {2048, 256}), sw(copy.score.p, DType::BF16, {2048, 1});
                        const Tensor* rows[] = {&rw, &sw};
                        if (l == nullptr) {
                            ops::projection_fp32(x2, rows, y, s);
                        } else {
                            ops::projection_fp32(x2, rows, y, *l, s);
                        }
                    },
                    [&](int c) {
                        return addend(route[static_cast<std::size_t>(c)].b.p, 3 * r,
                                      {{256, -1, 0.0F}, {257, 2 * r, 2.0F}});
                    },
                    x2, route, u, stream, repeat);
            }
        }
        CUDA_CHECK(cudaStreamDestroy(stream));
    } catch (const std::exception& error) {
        std::fprintf(stderr, "qwen4_35b_lora bench: %s\n", error.what());
        return 1;
    }
    return 0;
}
