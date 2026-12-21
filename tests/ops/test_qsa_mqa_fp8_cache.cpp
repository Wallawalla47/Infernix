// Byte-level oracle for Mistral's sparse MQA cache. Decode an explicit
// E4M3 lattice and find the nearest two values by binary search.
#include "ops/op_family.h"
#include "infernix/ops/qsa_mqa_fp8_cache.h"
#include "core/decode_graph.h"
#include "ops/op_tester.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <numeric>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

namespace ops = infernix::ops;
namespace t = infernix::test;
using infernix::DType;
using infernix::Tensor;
using Word = std::uint16_t;
using Byte = std::uint8_t;

double decode(int code) {
    const int e = (code >> 3) & 15;
    const double magnitude = std::ldexp((e ? 8 : 0) + (code & 7), std::max(e, 1) - 10);
    return code & 128 ? -magnitude : magnitude;
}

Byte nearest(double value) {
    static const auto lattice = [] {
        std::array<double, 127> a{};
        for (int i = 0; i <= 126; ++i) { a[i] = decode(i); }
        return a;
    }();
    const double x = std::abs(value);
    int i = static_cast<int>(std::lower_bound(lattice.begin(), lattice.end(), x) - lattice.begin());
    if (i > 126) { i = 126; }
    if (i && (2 * x < lattice[i - 1] + lattice[i] ||
              ((i & 1) && 2 * x == lattice[i - 1] + lattice[i]))) { --i; }
    return static_cast<Byte>(i | (std::signbit(value) ? 128 : 0));
}

void encode(const Word* x, Byte* row, float floor) {
    for (int g = 0; g < 4; ++g) {
        double peak = static_cast<float>(448 * floor);
        for (int j = 128 * g; j < 128 * (g + 1); ++j) {
            peak = std::max(peak, std::abs(static_cast<double>(t::bf16_to_f32(x[j]))));
        }
        float scale = peak == 0 ? 0 : 0x1p-126F;
        while (448.0 * scale < peak) { scale *= 2; }
        std::memcpy(row + 512 + g * 4, &scale, 4);
        for (int j = 128 * g; j < 128 * (g + 1); ++j) {
            const double v = t::bf16_to_f32(x[j]);
            row[j] = nearest(scale ? v / scale : v);
        }
    }
}

void unpack(const Byte* src, Word* dest) {
    for (int d = 0; d < 512; ++d) {
        float scale;
        std::memcpy(&scale, src + 512 + 4 * (d / 128), 4);
        dest[d] = t::f32_to_bf16(static_cast<float>(decode(src[d]) * scale));
    }
}

template <class T>
void check(const t::GuardedDeviceBuffer& buffer, const std::vector<T>& expected, const std::string& name) {
    const auto got = t::from_device<T>(buffer.data(), expected.size());
    const auto bad = std::mismatch(got.begin(), got.end(), expected.begin());
    if (bad.first != got.end()) {
        throw std::runtime_error(name + " at " + std::to_string(bad.first - got.begin()) +
                                 " expected " + std::to_string(*bad.second) +
                                 " got " + std::to_string(*bad.first));
    }
    if (buffer.verify_guards(name)) { throw std::runtime_error(name); }
}

// T=8160 visits every finite BF16 absolute maximum, including the full
// subnormal range. Mix each with signed zeros, half-steps and smaller values.
void run(int n, float floor) {
    const int pages = (n + 63) / 64 + 2;
    const int capacity = pages * 64;
    std::vector<Word> data(n * 512), keys(n * 256), values(n * 256);
    for (int i = 0; i < n * 4; ++i) {
        auto* x = data.data() + i * 128;
        const int peak = n == 8160 ? i : (i % 5 == 0 ? 0 : 0x43e0 + (i % 7 - 3) * 128);
        for (int j = 0; j < 128; ++j) {
            x[j] = static_cast<Word>(std::max(0, peak - (j * 43) % 1521) | ((j & 1) << 15));
        }
        x[1] = 0x8000;
        if (peak == 0x43e0) {
            x[2] = t::f32_to_bf16(1.0625F);
            x[3] = t::f32_to_bf16(-1.1875F);
        }
    }
    for (int i = 0; i < n; ++i) {
        std::copy_n(data.data() + i * 512, 256, keys.data() + i * 256);
        std::copy_n(data.data() + i * 512 + 256, 256, values.data() + i * 256);
    }
    auto dk = t::to_device(keys), dv = t::to_device(values);
    infernix::DeviceBuffer writes(n * 4), reads(n * 4);
    t::GuardedDeviceBuffer storage(capacity * 528), result(n * 1024);
    Tensor k(dk.p, DType::BF16, {256, n}), v(dv.p, DType::BF16, {256, n});
    Tensor w(writes.p, DType::I32, {n}), r(reads.p, DType::I32, {n});
    Tensor cache(storage.data(), DType::U8, {528, 64, pages});
    Tensor out(result.data(), DType::BF16, {512, n});
    cudaStream_t stream;
    t::cuda_check(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking), "create FP8 stream");
    {
        infernix::DecodeGraphDefinition def;
        infernix::DecodeGraphExecutable exec;
        def.capture(stream, [&] {
            ops::qsa_mqa_fp8_write(k, v, w, cache, floor, stream);
            ops::qsa_mqa_fp8_gather(cache, r, out, stream);
        });
        exec.instantiate(def);
        for (int pass = 0; pass < 2; ++pass) {
            std::vector<int> slots(n), gather(n);
            std::vector<Byte> expected(storage.bytes(), 0x5a);
            std::vector<Word> decoded(n * 512, 0x5a5a);
            for (int i = 0; i < n; ++i) {
                slots[i] = pass && i % 5 == 1 ? -1 : (63 + 61 * pass + capacity - i) % capacity;
                if (slots[i] >= 0) {
                    encode(data.data() + i * 512, expected.data() + 528 * slots[i], floor);
                }
            }
            for (int i = 0; i < n; ++i) {
                gather[i] = slots[pass && i % 3 == 0 ? 0 : n - 1 - i];
                if (gather[i] >= 0) {
                    unpack(expected.data() + 528 * gather[i], decoded.data() + 512 * i);
                }
            }
            storage.fill(0x5a);
            result.fill(0x5a);
            writes.copy_from_host(slots.data(), writes.bytes);
            reads.copy_from_host(gather.data(), reads.bytes);
            exec.launch(stream);
            t::cuda_check(cudaStreamSynchronize(stream), "FP8 graph");
            const auto tag = std::to_string(n) + " pass " + std::to_string(pass);
            check(storage, expected, "cache " + tag);
            check(result, decoded, "gather " + tag);
            if (pass == 0 && n == 129) {
                // Replace V1's scale with K0's zero scale on the first
                // written row. Its gathered V1 must change in isolation.
                auto* row = expected.data() + slots[0] * 528;
                std::memcpy(row + 524, row + 512, 4);
                auto changed = decoded;
                unpack(row, changed.data() + (n - 1) * 512);
                if (changed == decoded) { throw std::runtime_error("insensitive V1 scale fixture"); }
                storage.copy_from_host(expected.data(), expected.size());
                ops::qsa_mqa_fp8_gather(cache, r, out, stream);
                t::cuda_check(cudaStreamSynchronize(stream), "mutated gather");
                check(result, changed, "V1 scale mutation");
            }
        }
    }
    t::cuda_check(cudaStreamDestroy(stream), "destroy FP8 stream");
}

// Generate the stored records independently, with unrelated scales on
// the four halves. The oracle uses only those bytes and the public inputs.
void attention(int width, std::vector<int> starts) {
    constexpr int D = 256, H = 16, budget = 2048;
    const int batch = static_cast<int>(starts.size()), n = width * batch;
    const int stride = (*std::max_element(starts.begin(), starts.end()) + width + 63) / 64;
    const int pages = stride * batch;
    std::mt19937 rng(285 + n);
    std::vector<int> tables(pages), rows(batch), positions(n), ids(n * budget, -1), counts(n, -1);
    std::iota(tables.begin(), tables.end(), 0);
    std::shuffle(tables.begin(), tables.end(), rng);
    std::iota(rows.rbegin(), rows.rend(), 0);
    std::vector<Byte> bytes(pages * 64 * 528);
    std::vector<float> decoded(pages * 64 * 512);
    for (int slot = 0; slot < pages * 64; ++slot) {
        Byte* row = bytes.data() + 528 * slot;
        for (int g = 0; g < 4; ++g) {
            const float scale = std::ldexp(1.0F, static_cast<int>(rng() % 5) - 9);
            std::memcpy(row + 512 + 4 * g, &scale, 4);
        }
        for (int i = 0; i < 512; ++i) {
            row[i] = static_cast<Byte>((rng() % 127) | (rng() & 128));
            float scale;
            std::memcpy(&scale, row + 512 + 4 * (i / 128), 4);
            decoded[slot * 512 + i] = static_cast<float>(decode(row[i]) * scale);
        }
    }
    std::vector<Word> q(n * H * D);
    for (auto& x : q) { x = t::f32_to_bf16((static_cast<int>(rng() % 257) - 128) / 128.0F); }
    std::vector<double> ref(q.size()), got(q.size());
    for (int t0 = 0; t0 < n; ++t0) {
        const int b = t0 / width, position = starts[b] + t0 % width;
        positions[t0] = position;
        std::vector<int> tokens(position + 1);
        std::iota(tokens.begin(), tokens.end(), 0);
        if (position >= budget) {
            std::shuffle(tokens.begin(), tokens.end(), rng);
            tokens.resize(budget);
            std::sort(tokens.begin(), tokens.end());
            std::copy(tokens.begin(), tokens.end(), ids.begin() + t0 * budget);
            counts[t0] = budget;
        }
        for (int& token : tokens) {
            token = 64 * tables[rows[b] * stride + token / 64] + token % 64;
        }
        for (int h = 0; h < H; ++h) {
            const int at = (t0 * H + h) * D;
            double query[D];
            for (int d = 0; d < D; ++d) { query[d] = t::bf16_to_f32(q[at + d]); }
            std::vector<double> scores;
            for (int slot : tokens) {
                double dot = 0;
                for (int d = 0; d < D; ++d) { dot += query[d] * decoded[slot * 512 + d]; }
                scores.push_back(dot / 16.0);
            }
            const double peak = *std::max_element(scores.begin(), scores.end());
            double sum = 0;
            for (std::size_t j = 0; j < tokens.size(); ++j) {
                const double p = std::exp(scores[j] - peak);
                sum += p;
                for (int d = 0; d < D; ++d) { ref[at + d] += p * decoded[tokens[j] * 512 + D + d]; }
            }
            for (int d = 0; d < D; ++d) { ref[at + d] /= sum; }
        }
    }

    auto table = t::to_device(tables), row = t::to_device(rows), pos = t::to_device(positions);
    auto list = t::to_device(ids), size = t::to_device(counts), dq = t::to_device(q), cache = t::to_device(bytes);
    const ops::QsaBatch call{.block_tables = Tensor(table.p, DType::I32, {stride, batch}),
                             .table_rows = Tensor(row.p, DType::I32, {batch}),
                             .positions = Tensor(pos.p, DType::I32, {n}), .batch = batch, .width = width};
    const auto capacity = ops::qsa_mqa_fp8_workspace_bytes(n);
    t::GuardedDeviceBuffer scratch(capacity), out(dq.bytes);
    const Tensor kv(cache.p, DType::U8, {528, 64, pages});
    cudaStream_t stream;
    t::cuda_check(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking), "attention stream");
    const auto launch = [&](int start, const ops::QsaBatch& b, std::size_t available) {
        const int m = b.batch * b.width;
        Tensor y(static_cast<Word*>(out.data()) + start * H * D, DType::BF16, {D, H, m});
        ops::qsa_mqa_fp8_attention(
            Tensor(static_cast<Word*>(dq.p) + start * H * D, DType::BF16, {D, H, m}),
            Tensor(static_cast<int*>(list.p) + start * budget, DType::I32, {budget, m}),
            Tensor(static_cast<int*>(size.p) + start, DType::I32, {m}), kv, b,
            scratch.data(), available, y, stream);
    };
    try {
        launch(0, call, capacity - 1);
        throw std::runtime_error("accepted short direct FP8 workspace");
    } catch (const std::invalid_argument&) {}
    infernix::DecodeGraphDefinition def;
    infernix::DecodeGraphExecutable exec;
    def.capture(stream, [&] { launch(0, call, capacity); });
    exec.instantiate(def);
    const auto replay = [&] {
        out.fill(0xff);
        scratch.fill(0xab);
        exec.launch(stream);
        t::cuda_synchronize(stream);
        return t::from_device<Word>(out.data(), q.size());
    };
    const auto result = replay();
    std::transform(result.begin(), result.end(), got.begin(), t::bf16_to_f32);
    const auto stats = t::compute_reduction_stats(got.data(), ref.data(), static_cast<std::int64_t>(ref.size()));
    const t::ReductionCriterion criterion{0.0028, 0.001, 0.0027};
    const double limit = t::gross_error_limit(stats, criterion);
    int rounded = 0;
    for (std::size_t i = 0; i < ref.size(); ++i) {
        if (std::abs(got[i] - ref[i]) <= limit) { continue; }
        int e;
        const double fraction = std::frexp(ref[i], &e);
        const double nearest_bf16 = std::ldexp(std::nearbyint(fraction * 256), e - 8);
        if (got[i] != nearest_bf16) { throw std::runtime_error("direct FP8 gross error at " + std::to_string(i)); }
        ++rounded;
    }
    std::printf("FP8 MQA W=%d B=%d L2=%.8g max=%.8g nearest=%d\n", width, batch, stats.relative_l2,
                stats.maximum_absolute_error, rounded);
    if (stats.first_non_finite >= 0 || stats.relative_l2 > criterion.relative_l2) {
        throw std::runtime_error("direct FP8 attention error");
    }
    if (positions.back() >= budget) {
        auto wrong = ids;
        std::iota(wrong.end() - budget, wrong.end(), 0);
        list.copy_from_host(wrong.data(), list.bytes);
        if (replay() == result) { throw std::runtime_error("missed prefix replacement"); }
        list.copy_from_host(ids.data(), list.bytes);
        if (replay() != result) { throw std::runtime_error("unstable graph restore"); }
    }
    auto one = call;
    one.batch = one.width = 1;
    one.positions = Tensor(static_cast<int*>(pos.p) + n - 1, DType::I32, {1});
    one.table_rows = Tensor(static_cast<int*>(row.p) + batch - 1, DType::I32, {1});
    out.fill(0xff);
    launch(n - 1, one, ops::qsa_mqa_fp8_workspace_bytes(1));
    t::cuda_synchronize(stream);
    const auto isolated = t::from_device<Word>(out.data(), q.size());
    if (!std::equal(result.end() - H * D, result.end(), isolated.end() - H * D) ||
        scratch.verify_guards("FP8 scratch") || out.verify_guards("FP8 out")) {
        throw std::runtime_error("direct FP8 column invariance or guard");
    }
    // The exact reference reads separate BF16 planes, one selected
    // sequence at a time. Decode directly from the shuffled physical
    // records above and check that unmapped tail words stay untouched.
    const int elements = stride * 64 * D;
    t::GuardedDeviceBuffer bk(elements * 2), bv(elements * 2), bt(stride * 4);
    Tensor keys(bk.data(), DType::BF16, {D, 64, 1, stride});
    Tensor values(bv.data(), DType::BF16, {D, 64, 1, stride});
    Tensor identity(bt.data(), DType::I32, {stride});
    std::vector<int> order(stride);
    std::iota(order.begin(), order.end(), 0);
    for (int b = 0; b < batch; ++b) {
        const int end = (b + 1) * width - 1;
        const auto selector = call.table_rows.slice(0, b, 1);
        const auto last = call.positions.slice(0, end, 1);
        infernix::DecodeGraphDefinition gather;
        infernix::DecodeGraphExecutable replay_gather;
        gather.capture(stream, [&] {
            ops::qsa_mqa_fp8_expand(kv, call.block_tables, selector, last, keys, values, identity, stream);
        });
        replay_gather.instantiate(gather);
        for (int pass = 0; pass < 2; ++pass) {
            const int selected = (b + pass) % batch;
            const int id = rows[selected];
            const int final = positions[(selected + 1) * width - 1];
            row.copy_from_host(&id, sizeof(id), b * sizeof(id));
            pos.copy_from_host(&final, sizeof(final), end * sizeof(final));
            bk.fill(0xab);
            bv.fill(0xcd);
            bt.fill(0xff);
            replay_gather.launch(stream);
            t::cuda_synchronize(stream);
            std::vector<Word> ref_k(elements, 0xabab), ref_v(elements, 0xcdcd);
            for (int j = 0; j <= final; ++j) {
                const int slot = tables[id * stride + j / 64] * 64 + j % 64;
                Word unpacked[512];
                unpack(bytes.data() + slot * 528, unpacked);
                std::copy_n(unpacked, D, ref_k.data() + D * j);
                std::copy_n(unpacked + D, D, ref_v.data() + D * j);
            }
            check(bk, ref_k, "reference K expansion");
            check(bv, ref_v, "reference V expansion");
            check(bt, order, "reference identity pages");
        }
    }
    t::cuda_check(cudaStreamDestroy(stream), "destroy attention stream");
}

} // namespace

INFERNIX_OP_TEST(qsa_mqa_fp8_cache) {
    if (nearest(-0.0) != 128 || nearest(1.0625) != 56 || nearest(-1.1875) != 186 ||
        decode(126) != 448 || decode(1) != 0x1p-9) {
        throw std::runtime_error("FP8 cache oracle anchors");
    }
    if (t::cuda_unavailable()) { return 77; }
    const auto reject = [](auto call) {
        try { call(); }
        catch (const std::invalid_argument&) { return; }
        throw std::runtime_error("accepted invalid FP8 cache arguments");
    };
    infernix::DeviceBuffer buf(528 * 64);
    Tensor cache(buf.p, DType::U8, {528, 64, 1}), slots(buf.p, DType::I32, {1});
    Tensor x(buf.p, DType::BF16, {256, 1});
    for (float bad : {-1.0F, std::numeric_limits<float>::infinity(),
                      std::numeric_limits<float>::quiet_NaN()}) {
        reject([&] { ops::qsa_mqa_fp8_write(x, x, slots, cache, bad, nullptr); });
    }
    reject([&] { ops::qsa_mqa_fp8_gather(cache, slots, x, nullptr); });
    reject([&] { ops::qsa_mqa_fp8_expand(cache, slots, slots, slots, x, x, slots, nullptr); });
    cache = Tensor(buf.p, DType::U8, {516, 64, 1});
    reject([&] { ops::qsa_mqa_fp8_write(x, x, slots, cache, 0, nullptr); });
    for (int n : {1, 16, 129, 8160}) { run(n, 0); }
    run(17, 0.125F);
    run(65, 0.126F);
    attention(1, {8191});
    attention(8, {0, 2044});
    attention(9, {60, 4089});
    attention(17, {2040});
    std::puts("OK qsa_mqa_fp8_cache CUDA");
    return 0;
}
