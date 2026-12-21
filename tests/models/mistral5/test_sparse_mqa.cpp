// Exercise the complete public mixer with real projection dimensions.
// Sparse weights give a closed-form FP64 oracle including top-k, softmax
// and Wo. No production codec or selection helper participates in it.
#include "models/mistral5/execution/sparse_mqa.h"
#include "core/decode_graph.h"
#include "ops/op_tester.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <numeric>
#include <stdexcept>
#include <vector>

namespace {

using namespace infernix;
namespace m = infernix::models::mistral5;
namespace t = infernix::test;
using Word = std::uint16_t;
constexpr int H = 3072, stride = 67, pages = 2 * stride;

struct Fixture {
    std::vector<DeviceBuffer> buffers;
    m::SparseMqaOperands p;

    template <class Init>
    Weight matrix(int n, int k, Init init) {
        std::vector<Word> data(n * k);
        init([&](int row, int d, float x) { data[row * k + d] = t::f32_to_bf16(x); });
        auto& mem = buffers.emplace_back(t::to_device(data));
        Weight w{};
        w.payload = w.qdata = mem.p;
        w.payload_bytes = mem.bytes;
        w.qtype = QType::BF16;
        w.layout = QuantLayout::Contiguous;
        w.ndim = 2;
        w.shape[0] = w.padded_shape[0] = w.n = n;
        w.shape[1] = w.padded_shape[1] = w.k = k;
        return w;
    }

    Tensor norm(int n, float value) {
        auto& mem = buffers.emplace_back(t::to_device(std::vector<Word>(n, t::f32_to_bf16(value))));
        return Tensor(mem.p, DType::BF16, {n});
    }

    Fixture() {
        p.qkv = matrix(4608, H, [](auto set) {
            for (int h = 0; h < 16; ++h) { set(h * 256, 0, 1); }
            set(4096, 0, 128);
            for (int d = 0; d < 256; ++d) { set(4352 + d, 1, d % 2 ? -1 : 1); }
        });
        p.output = matrix(H, 4096, [](auto set) {
            for (int d = 0; d < H; ++d) { set(d, (d * 13) % 4096, 1); }
        });
        p.index_query = matrix(512, H, [](auto set) { set(0, 0, 1); });
        p.index_key = matrix(132, H, [](auto set) {
            set(0, 0, 1);
            set(128, 2, 1);
        });
        p.query_norm = norm(H, 1);
        p.query_bias = norm(H, 0);
        p.key_norm = {norm(128, 1), norm(128, 0)};
    }
};

// Compare the exact ratio to adjacent BF16 values without an FP32
// intermediate. The products below are dyadic with at most 49 bits.
Word exact_ratio(double numerator, double denominator) {
    if (numerator == 0) { return 0; }
    int lo = 0, hi = 0x4180; // every magnitude in this fixture is below 16
    while (lo + 1 < hi) {
        const int mid = (lo + hi) / 2;
        if (t::bf16_to_f32(static_cast<Word>(mid)) * denominator <= std::abs(numerator)) { lo = mid; }
        else { hi = mid; }
    }
    const double twice_middle = t::bf16_to_f32(static_cast<Word>(lo)) + t::bf16_to_f32(static_cast<Word>(hi));
    const double halfway = twice_middle * denominator;
    const double twice = 2 * std::abs(numerator);
    const int rounded = twice > halfway || (twice == halfway && (hi % 2 == 0)) ? hi : lo;
    return static_cast<Word>(rounded | (numerator < 0 ? 0x8000 : 0));
}

void run(const m::SparseMqaOperands& p, int width, bool blocked, bool transition = false) {
    const int batch = transition ? 1 : 2, n = width * batch;
    // Row 1 has a long prefix, row 0 starts just before a page edge.
    std::vector<int> tables(pages), index(pages), rows{1, 0}, pos(n), slots(n), index_slots(n);
    if (transition) { rows[0] = 0; }
    std::iota(index.rbegin(), index.rend(), 0);
    for (int i = 0; i < pages; ++i) { tables[i] = (3 * i + 7) % pages; }
    for (int i = 0; i < n; ++i) {
        pos[i] = (transition ? 2047 : i < width ? 4094 : 62) + i % width;
        const int at = rows[i / width] * stride + pos[i] / 64;
        slots[i] = 64 * tables[at] + pos[i] % 64;
        index_slots[i] = 64 * index[at] + pos[i] % 64;
    }
    auto dt = t::to_device(tables), di = t::to_device(index), dr = t::to_device(rows);
    auto dp = t::to_device(pos), ds = t::to_device(slots), dis = t::to_device(index_slots);
    const m::SparseMqaCall call{
        .batch = {.block_tables = Tensor(dt.p, DType::I32, {stride, batch}),
                  .table_rows = Tensor(dr.p, DType::I32, {batch}), .positions = Tensor(dp.p, DType::I32, {n}),
                  .batch = batch, .width = width},
        .index_tables = Tensor(di.p, DType::I32, {stride, batch}),
        .index_slots = Tensor(dis.p, DType::I32, {n}),
        .blocked_slots = Tensor(ds.p, DType::I32, {n}), .max_context = stride * 64};
    DeviceBuffer ic(pages * 64 * 128), scales(pages * 64 * 4), kv(pages * 64 * (blocked ? 528 : 1024));
    ic.fill(); scales.fill(); kv.fill();
    m::SparseMqaCache cache;
    cache.index_codes = Tensor(ic.p, DType::FP8_E4M3FN, {128, 64, 1, pages});
    cache.index_scales = Tensor(scales.p, DType::FP32, {1, 64, 1, pages});
    if (blocked) {
        cache.blocked = Tensor(kv.p, DType::U8, {528, 64, pages});
    } else {
        auto& layer = cache.layer.kv;
        layer.k_pages = Tensor(kv.p, DType::BF16, {256, 64, 1, pages});
        layer.v_pages = Tensor(static_cast<Word*>(kv.p) + 256 * 64 * pages,
                               p.lossless ? DType::BF16 : DType::FP16, {256, 64, 1, pages});
        layer.num_kv_heads = 1;
        layer.head_dim = 256;
    }
    const auto capacity = m::sparse_mqa_workspace_bytes(p, n, stride * 64,
        blocked ? KvCacheStorage::Fp8Blocked : KvCacheStorage::BFloat16);
    t::GuardedDeviceBuffer scratch(capacity), output(n * H * 2);
    WorkspaceArena work(DeviceSpan{scratch.data(), capacity});
    DeviceBuffer dx(n * H * 2);
    Tensor x(dx.p, DType::BF16, {H, n}), y(output.data(), DType::BF16, {H, n});
    cudaStream_t stream;
    t::cuda_check(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking), "mixer stream");
    DecodeGraphDefinition def;
    DecodeGraphExecutable exec;
    def.capture(stream, [&] {
        if (!transition) {
            m::sparse_mqa(p, x, cache, call, y, work, stream);
            return;
        }
        // Two fixed calls. At position 2048 a positive query must
        // select the previous key even though it had a dense query.
        for (int i = 0; i < n; ++i) {
            auto part = call;
            part.batch.width = 1;
            part.batch.positions = call.batch.positions.slice(0, i, 1);
            part.batch.context_bound = pos[i] + 1;
            part.index_slots = call.index_slots.slice(0, i, 1);
            part.blocked_slots = call.blocked_slots.slice(0, i, 1);
            auto dst = y.slice(1, i, 1);
            m::sparse_mqa(p, x.slice(1, i, 1), cache, part, dst, work, stream);
        }
    });
    exec.instantiate(def);
    for (int sign : {1, -1}) {
        std::vector<Word> input(n * H);
        for (int i = 0; i < n; ++i) {
            input[i * H] = t::f32_to_bf16(1);
            input[i * H + 1] = t::f32_to_bf16(static_cast<float>((i % width + 1) * (i < width ? 1 : -1)));
            input[i * H + 2] = t::f32_to_bf16(static_cast<float>(sign));
        }
        dx.copy_from_host(input.data(), dx.bytes);
        scratch.fill(0xee); output.fill(0xff);
        exec.launch(stream);
        t::cuda_synchronize(stream);
        const auto got = t::from_device<Word>(output.data(), n * H);
        // The query and key norm both have strictly positive component 0.
        // Fresh keys all beat the zero prefix for +1, all lose for -1.
        // The short row is dense. All nonzero vectors are exact in both
        // cache formats, all fresh attention logits are 8.
        for (int i = 0; i < n; ++i) {
            const int fresh = i % width + 1;
            const int old = i < width ? 2048 - fresh : 62;
            const double sum = (i < width ? 1 : -1) * fresh * (fresh + 1) / 2.0;
            // At the transition negative scores leave room for the
            // first key only (earliest wins the tie for last place).
            const bool negative = i < width && sign < 0;
            const double value = negative ? (transition ? 1 : 0) : sum;
            const double weight = p.lossless ? 0x1.5fc21p-12 : std::exp(-8.0);
            const double denom = negative ? 1 + 2047 * weight : fresh + old * weight;
            const Word exact[2] = {exact_ratio(value, denom), exact_ratio(-value, denom)};
            const double answer = value / denom;
            for (int d = 0; d < H; ++d) {
                const auto want = p.lossless ? exact[d % 2] :
                    t::f32_to_bf16(static_cast<float>(d % 2 ? -answer : answer));
                if (p.lossless ? got[i * H + d] != want : t::bf16_to_f32(got[i * H + d]) != t::bf16_to_f32(want)) {
                    std::fprintf(stderr, "blocked=%d width=%d sign=%d column=%d d=%d got=%g wanted=%g\n",
                                 blocked, width, sign, i, d, t::bf16_to_f32(got[i * H + d]), t::bf16_to_f32(want));
                    throw std::runtime_error("sparse mixer oracle mismatch");
                }
            }
        }
        if (work.used() || scratch.verify_guards("mixer scratch") || output.verify_guards("mixer output")) {
            throw std::runtime_error("sparse mixer workspace");
        }
    }
    std::printf("PASS mixer width=%d batch=%d blocked=%d transition=%d peak=%zu planned=%zu\n",
                width, batch, blocked, transition, work.peak_used(), capacity);
    t::cuda_check(cudaStreamDestroy(stream), "destroy mixer stream");
}

} // namespace

int main() {
    if (t::cuda_unavailable()) { return 77; }
    Fixture fixture;
    for (int width : {1, 8, 9}) {
        if (width == 9) {
            fixture.p.index_key = fixture.matrix(128, H, [](auto set) { set(0, 0, 1); });
            fixture.p.index_weights = fixture.matrix(4, H, [](auto set) { set(0, 2, 1); });
        }
        for (bool blocked : {false, true}) {
            run(fixture.p, width, blocked);
            if (width != 8) { run(fixture.p, 2, blocked, true); }
        }
        if (width != 8) {
            auto exact = fixture.p;
            exact.lossless = true;
            std::puts("Lossless sparse mixer");
            run(exact, width, false);
            run(exact, 2, false, true);
            exact.mxfp8_inputs = true;
            run(exact, width, true);
            run(exact, 2, true, true);
        }
    }
    return 0;
}
