// Mistral 5's Gated DeltaProduct recurrence (gated_delta_product, gated_delta_product_batch_update) at the model's
// shape: 24 heads, keys 128, values 64, three steps a token. Cold L2 (flushed outside the timer), one CUDA Graph a
// call, the state restored before each sample. The state traffic (each sequence's 24 x 64 x 128 FP32 state read and
// written once a call) is the floor that dominates decode; the inputs are reported beside it.
#include "infernix/ops/gated_delta_product.h"
#include "infernix_bench_common.h"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

using namespace infernix;
using namespace infernix::bench;

namespace {

constexpr int kHeads = 24;
constexpr int kKey   = ops::kGdpKeyDim;
constexpr int kValue = ops::kGdpValueDim;
constexpr int kSteps = ops::kGdpSteps;

struct Options {
    int warmup = 20, repeat = 100;
    std::size_t flush = 256ULL << 20;
};

// One call's operands over C columns (tokens of one sequence, or rows of a batch update) and `sequences` states.
struct Fixture {
    int columns, sequences;
    DeviceBuffer q, k, v, g, beta, out, initial, state, slots;

    Fixture(int columns_, int sequences_)
        : columns(columns_), sequences(sequences_),
          q(make_bf16(std::size_t{kKey} * kHeads * columns_, 1, -1.0F, 1.0F)),
          k(make_bf16(std::size_t{kSteps} * kKey * kHeads * columns_, 2, -1.0F, 1.0F)),
          v(make_bf16(std::size_t{kSteps} * kValue * kHeads * columns_, 3, -1.0F, 1.0F)),
          g(make_f32(std::size_t{kHeads} * columns_, 4, -2.0F, -0.01F)),
          beta(make_f32(std::size_t{kSteps} * kHeads * columns_, 5, 0.05F, 0.95F)),
          out(std::size_t{kValue} * kHeads * columns_ * 2),
          initial(make_f32(state_elements(sequences_), 6, -0.5F, 0.5F)), state(state_elements(sequences_) * 4),
          slots(std::size_t{8} * 4) {
        std::vector<int> identity(8);
        for (int i = 0; i < 8; ++i) { identity[i] = i; }
        upload(slots.p, identity.data(), slots.bytes);
    }

    static std::size_t state_elements(int sequences) {
        return std::size_t{kKey} * kValue * kHeads * sequences;
    }

    void direct(cudaStream_t stream) {
        Tensor qt(q.p, DType::BF16, {kKey, kHeads, columns});
        Tensor kt(k.p, DType::BF16, {kSteps * kKey, kHeads, columns});
        Tensor vt(v.p, DType::BF16, {kSteps * kValue, kHeads, columns});
        Tensor gt(g.p, DType::FP32, {kHeads, columns});
        Tensor bt(beta.p, DType::FP32, {kSteps, kHeads, columns});
        Tensor ot(out.p, DType::BF16, {kValue, kHeads, columns});
        Tensor st(state.p, DType::FP32, {kKey, kValue, kHeads});
        ops::gated_delta_product(qt, kt, vt, gt, bt, 1.0F / std::sqrt(128.0F), st, st, ot, stream);
    }

    void batch_update(cudaStream_t stream) {
        Tensor qt(q.p, DType::BF16, {kKey, kHeads, 1, columns});
        Tensor kt(k.p, DType::BF16, {kSteps * kKey, kHeads, 1, columns});
        Tensor vt(v.p, DType::BF16, {kSteps * kValue, kHeads, 1, columns});
        Tensor gt(g.p, DType::FP32, {kHeads, 1, columns});
        Tensor bt(beta.p, DType::FP32, {kSteps, kHeads, 1, columns});
        Tensor ot(out.p, DType::BF16, {kValue, kHeads, 1, columns});
        Tensor st(state.p, DType::FP32, {kKey, kValue, kHeads, sequences});
        Tensor sl(slots.p, DType::I32, {columns});
        ops::gated_delta_product_batch_update(qt, kt, vt, gt, bt, 1.0F / std::sqrt(128.0F), st, sl, sl, ot, stream);
    }

    double state_bytes() const { return 2.0 * static_cast<double>(state_elements(sequences)) * 4.0; }
    double input_bytes() const {
        return static_cast<double>(q.bytes + k.bytes + v.bytes + g.bytes + beta.bytes + out.bytes);
    }
};

void run(const char* form, int columns, int sequences, bool batch, const Options& o, DeviceContext& ctx,
         L2FlushBuffer& flush) {
    Fixture f(columns, sequences);
    const auto reset = [&](cudaStream_t s) {
        CUDA_CHECK(cudaMemcpyAsync(f.state.p, f.initial.p, f.initial.bytes, cudaMemcpyDeviceToDevice, s));
    };
    const auto body = [&](cudaStream_t s) { batch ? f.batch_update(s) : f.direct(s); };
    reset(ctx.stream);
    body(ctx.stream);
    CUDA_CHECK(cudaStreamSynchronize(ctx.stream));
    // FNV-1a 64 of one call's output and state, so a change that claims the same bits can show it.
    std::vector<unsigned char> bytes_out(f.out.bytes + f.state.bytes);
    read_back(bytes_out.data(), f.out.p, f.out.bytes);
    read_back(bytes_out.data() + f.out.bytes, f.state.p, f.state.bytes);
    std::uint64_t fnv = 14695981039346656037ULL;
    for (const unsigned char byte : bytes_out) { fnv = (fnv ^ byte) * 1099511628211ULL; }
    TimedGraph graph;
    graph.capture(ctx.stream, body);
    const ColdTiming t = measure_cold_graph_prepared(reset, graph, flush, ctx.stream, o.warmup, o.repeat);
    const double bytes = f.state_bytes() + f.input_bytes();
    std::printf("%-12s %5s=%-5d median %8.2f us  min %8.2f  p95 %8.2f  state %6.2f MiB + inputs %6.2f MiB  "
                "%7.1f GB/s  fnv %016llx\n",
                form, batch ? "B" : "T", columns, t.median_us, t.min_us, t.p95_us, f.state_bytes() / (1 << 20),
                f.input_bytes() / (1 << 20), bytes / (t.median_us * 1.0e3), static_cast<unsigned long long>(fnv));
}

} // namespace

int main(int argc, char** argv) {
    try {
        Options o;
        for (int i = 1; i < argc; ++i) {
            const std::string_view a(argv[i]);
            if (a == "--help") {
                std::puts("GDP recurrence bench: batch updates B = 1, 2, 4, 8 and the direct form T = 1 .. 1024\n"
                          "  --warmup N --repeat N   defaults 20, 100");
                return 0;
            }
            if (i + 1 >= argc) { throw std::invalid_argument("missing value"); }
            if (a == "--warmup") {
                o.warmup = std::atoi(argv[++i]);
            } else if (a == "--repeat") {
                o.repeat = std::atoi(argv[++i]);
            } else {
                throw std::invalid_argument("unknown option " + std::string(a));
            }
        }
        DeviceContext ctx;
        L2FlushBuffer flush(o.flush);
        std::printf("%s; %d SMs; cold L2, graph a call; GB/s over state + inputs at the median\n", ctx.props.name,
                    ctx.props.multiProcessorCount);
        for (const int b : {1, 2, 4, 8}) { run("batch-update", b, b, true, o, ctx, flush); }
        for (const int t : {1, 2, 4, 8, 16, 64, 256, 1024}) { run("direct", t, 1, false, o, ctx, flush); }
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "GDP benchmark: %s\n", e.what());
        return 1;
    }
}
