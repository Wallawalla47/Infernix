// Mistral 5's Gated DeltaProduct recurrence (gated_delta_product, gated_delta_product_batch_update) and its gate
// preparation (gdp_gating) at the model's shape: 24 heads, keys 128, values 64, three steps a token. Cold L2 (flushed
// outside the timer), one CUDA Graph a call, the state restored before each sample. The state traffic (each
// sequence's 24 x 64 x 128 FP32 state read and written once a call) is the floor that dominates decode; the inputs
// are reported beside it. The batch update evaluates its gates from the gating projection's rows; the direct form
// reads gdp_gating's.
#include "infernix/ops/gated_delta_product.h"
#include "infernix_bench_common.h"
#include "ops/linear_attention/gated_delta_net/product.cuh"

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
constexpr int kGatingRows = kHeads + kSteps * kHeads;

enum class Form { BatchUpdate, Direct, Gating };

struct Options {
    int warmup = 20, repeat = 100;
    std::size_t flush = 256ULL << 20;
};

// One call's operands over C columns (tokens of one sequence, or rows of a batch update) and `sequences` states.
struct Fixture {
    int columns, sequences;
    DeviceBuffer q, k, v, g, beta, gating, a_log, dt_bias, out, initial, state, slots;

    Fixture(int columns_, int sequences_)
        : columns(columns_), sequences(sequences_),
          q(make_bf16(std::size_t{kKey} * kHeads * columns_, 1, -1.0F, 1.0F)),
          k(make_bf16(std::size_t{kSteps} * kKey * kHeads * columns_, 2, -1.0F, 1.0F)),
          v(make_bf16(std::size_t{kSteps} * kValue * kHeads * columns_, 3, -1.0F, 1.0F)),
          g(make_f32(std::size_t{kHeads} * columns_, 4, -2.0F, -0.01F)),
          beta(make_f32(std::size_t{kSteps} * kHeads * columns_, 5, 0.05F, 0.95F)),
          gating(make_bf16(std::size_t{kGatingRows} * columns_, 7, -3.0F, 2.0F)),
          a_log(make_f32(kHeads, 8, -0.4F, 0.4F)), dt_bias(make_f32(kHeads, 9, -0.5F, 0.5F)),
          out(std::size_t{kValue} * kHeads * columns_ * 2),
          initial(make_f32(state_elements(sequences_), 6, -0.5F, 0.5F)), state(state_elements(sequences_) * 4),
          slots(std::size_t{8} * 4) {
        std::vector<int> identity(8);
        for (int i = 0; i < 8; ++i) { identity[i] = i; }
        upload(slots.p, identity.data(), slots.bytes);
    }

    // The gating projection's [96,C] output as GdpGating's row slices (decay rows first).
    struct GatingViews {
        Tensor all, decay, logits, al, dt;
        explicit GatingViews(const Fixture& f)
            : all(f.gating.p, DType::BF16, {kGatingRows, f.columns}), decay(all.slice(0, 0, kHeads)),
              logits(all.slice(0, kHeads, kSteps * kHeads)), al(f.a_log.p, DType::FP32, {kHeads}),
              dt(f.dt_bias.p, DType::FP32, {kHeads}) {}
        ops::GdpGating gates() const { return {decay, logits, al, dt}; }
    };

    static std::size_t state_elements(int sequences) {
        return std::size_t{kKey} * kValue * kHeads * sequences;
    }

    template <int Rows, int Columns = 1>
    void tile(cudaStream_t stream) {
        namespace gd = ops::detail::gated_delta_net;
        const gd::GdpDirectAccess access{
            {static_cast<const __nv_bfloat16*>(q.p), static_cast<const __nv_bfloat16*>(k.p),
             static_cast<const __nv_bfloat16*>(v.p), static_cast<__nv_bfloat16*>(out.p),
             gd::head_map::of(kHeads, kHeads)},
            {static_cast<const float*>(g.p), static_cast<const float*>(beta.p)},
            static_cast<const float*>(state.p), static_cast<float*>(state.p), 1.0F / std::sqrt(128.0F)};
        const dim3 grid(kHeads, 1, kValue / (gd::kNumWarps * Rows));
        const dim3 block(32, gd::kNumWarps, 1);
        CUDA_CHECK(pdl::launch_consumer({grid, block, 0, stream}, gd::gdp_direct_rows_kernel<Rows, Columns>, access, columns));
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
        const GatingViews views(*this);
        Tensor ot(out.p, DType::BF16, {kValue, kHeads, 1, columns});
        Tensor st(state.p, DType::FP32, {kKey, kValue, kHeads, sequences});
        Tensor sl(slots.p, DType::I32, {columns});
        ops::gated_delta_product_batch_update(qt, kt, vt, views.gates(), 1.0F / std::sqrt(128.0F), st, sl, sl, ot,
                                              stream);
    }

    void prepare_gates(cudaStream_t stream) {
        const GatingViews views(*this);
        Tensor gt(g.p, DType::FP32, {kHeads, columns});
        Tensor bt(beta.p, DType::FP32, {kSteps, kHeads, columns});
        ops::gdp_gating(views.gates(), gt, bt, stream);
    }

    double state_bytes(Form form) const {
        return form == Form::Gating ? 0.0 : 2.0 * static_cast<double>(state_elements(sequences)) * 4.0;
    }
    double input_bytes(Form form) const {
        switch (form) {
        case Form::BatchUpdate: return static_cast<double>(q.bytes + k.bytes + v.bytes + gating.bytes + out.bytes);
        case Form::Direct: return static_cast<double>(q.bytes + k.bytes + v.bytes + g.bytes + beta.bytes + out.bytes);
        case Form::Gating: return static_cast<double>(gating.bytes + g.bytes + beta.bytes);
        }
        return 0.0;
    }
};

void run(Form form, int columns, int sequences, const Options& o, DeviceContext& ctx, L2FlushBuffer& flush,
         int rows = 4, std::vector<unsigned char>* expected = nullptr) {
    Fixture f(columns, sequences);
    const auto reset = [&](cudaStream_t s) {
        CUDA_CHECK(cudaMemcpyAsync(f.state.p, f.initial.p, f.initial.bytes, cudaMemcpyDeviceToDevice, s));
    };
    const auto body = [&](cudaStream_t s) {
        switch (form) {
        case Form::BatchUpdate: f.batch_update(s); break;
        case Form::Direct:
            if (rows == 1) { f.tile<1>(s); }
            else if (rows == 2) { f.tile<2>(s); }
            else if (rows == 12) { f.tile<1, 2>(s); }
            else if (rows == 14) { f.tile<1, 4>(s); }
            else if (rows == 22) { f.tile<2, 2>(s); }
            else if (rows == 24) { f.tile<2, 4>(s); }
            else if (rows == 28) { f.tile<2, 8>(s); }
            else { f.direct(s); }
            break;
        case Form::Gating: f.prepare_gates(s); break;
        }
    };
    reset(ctx.stream);
    body(ctx.stream);
    CUDA_CHECK(cudaStreamSynchronize(ctx.stream));
    // FNV-1a 64 of one call's results (output and state, or the gates), so a change that claims the same bits can
    // show it.
    const DeviceBuffer& first  = form == Form::Gating ? f.g : f.out;
    const DeviceBuffer& second = form == Form::Gating ? f.beta : f.state;
    std::vector<unsigned char> bytes_out(first.bytes + second.bytes);
    read_back(bytes_out.data(), first.p, first.bytes);
    read_back(bytes_out.data() + first.bytes, second.p, second.bytes);
    if (expected) {
        if (rows == 4) { *expected = bytes_out; }
        else if (*expected != bytes_out) { throw std::runtime_error("changed GDP output or state bits"); }
    }
    std::uint64_t fnv = 14695981039346656037ULL;
    for (const unsigned char byte : bytes_out) { fnv = (fnv ^ byte) * 1099511628211ULL; }
    TimedGraph graph;
    graph.capture(ctx.stream, body);
    const ColdTiming t = measure_cold_graph_prepared(reset, graph, flush, ctx.stream, o.warmup, o.repeat);
    const double bytes = f.state_bytes(form) + f.input_bytes(form);
    const char* label = form == Form::BatchUpdate ? "batch-update" : form == Form::Gating ? "gdp-gating" :
                        rows == 1 ? "direct-1" : rows == 2 ? "direct-2" : rows == 12 ? "direct-1x2" :
                        rows == 14 ? "direct-1x4" : rows == 22 ? "direct-2x2" : rows == 24 ? "direct-2x4" :
                        rows == 28 ? "direct-2x8" : "direct";
    std::printf("%-12s %5s=%-5d median %8.2f us  min %8.2f  p95 %8.2f  state %6.2f MiB + inputs %6.2f MiB  "
                "%7.1f GB/s  fnv %016llx\n",
                label, form == Form::BatchUpdate ? "B" : form == Form::Direct ? "T" : "C", columns, t.median_us,
                t.min_us, t.p95_us, f.state_bytes(form) / (1 << 20), f.input_bytes(form) / (1 << 20),
                bytes / (t.median_us * 1.0e3), static_cast<unsigned long long>(fnv));
}

} // namespace

int main(int argc, char** argv) {
    try {
        Options o;
        for (int i = 1; i < argc; ++i) {
            const std::string_view a(argv[i]);
            if (a == "--help") {
                std::puts("GDP recurrence bench: batch updates B = 1, 2, 4, 8, the direct form T = 1 .. 1024 and\n"
                          "gdp_gating C = 1, 8, 128, 1024\n"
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
        for (const int b : {1, 2, 4, 8}) { run(Form::BatchUpdate, b, b, o, ctx, flush); }
        for (const int t : {1, 2, 4, 8, 16, 17, 32, 64, 256, 1024, 4096, 16384}) {
            std::vector<unsigned char> expected;
            for (int rows : {4, 2, 1, 12, 14, 22, 24, 28}) { run(Form::Direct, t, 1, o, ctx, flush, rows, &expected); }
        }
        for (const int c : {1, 8, 128, 1024}) { run(Form::Gating, c, 1, o, ctx, flush); }
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "GDP benchmark: %s\n", e.what());
        return 1;
    }
}
