// Nano's block-scaled GEMM takes already encoded activations. Decode
// those codes and the packed weight independently for an FP64 dot.
#include "ops/op_family.h"
#include "core/decode_graph.h"
#include "infernix/ops/mxfp8_activation.h"
#include "infernix/ops/mxfp8_product.h"
#include "ops/linear/linear_test_common.h"
#include "ops/op_tester.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <random>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace {
using namespace infernix;
namespace t = infernix::test;

// Same bound as the A16 linear tests. The represented E4M3 products
// carry no further activation quantization allowance.
constexpr double u = 1.0 / 256.0;
constexpr t::ReductionCriterion bound{u, u, 2 * u};

double e4m3(unsigned code) {
    const int e = (code >> 3) & 15;
    const int m = (e ? 8 : 0) + (code & 7);
    return std::ldexp(code & 128 ? -m : m, std::max(1, e) - 10);
}

constexpr std::pair<int, int> shapes[] = {{4608, 3072}, {512, 3072}, {4096, 3072},
                                          {12288, 3072}, {3072, 4096}, {3072, 12288}};
constexpr int capacity = 16384;

void check(int n, int k, cudaStream_t stream) {
    auto packed = t::linear::make_mxfp8_weight(n, k, 101 + n + k);
    const auto storage = t::to_device(packed.payload);
    const auto weight = packed.device_weight(storage.p);
    const int groups = k / 32;
    std::mt19937 random(10009 + n);
    std::vector<std::uint8_t> x(capacity * k), ex(capacity * groups);
    for (auto& b : x) {
        const auto r = random();
        b = static_cast<std::uint8_t>((r % 127) | (r >> 24 & 128));
    }
    for (auto& e : ex) { e = static_cast<std::uint8_t>(113 + random() % 9); }
    // Include flushed groups and both zero signs.
    for (int g = 0; g < capacity * groups; g += 191) {
        ex[g] = 0;
        std::fill_n(x.begin() + g * 32, 32, g % 2 ? 0x80 : 0);
    }
    auto dx = t::to_device(x);
    auto de = t::to_device(ex);
    std::vector<std::int32_t> rows;
    for (int i = 0; i < n; ++i) {
        if (i < 32 || i >= n - 17 || i % 113 == 0) { rows.push_back(i); }
    }
    const auto w = t::quantized_weight::materialize_rows_fp32(packed, rows);
    std::vector<int> columns;
    for (int i = 0; i < capacity; ++i) {
        if (i <= 257 || i % 127 == 0 || i == 4095 || i == capacity - 1) { columns.push_back(i); }
    }
    std::vector<float> decoded(columns.size() * k);
    for (std::size_t c = 0; c < columns.size(); ++c) {
        for (int i = 0; i < k; ++i) {
            const int pos = columns[c] * k + i;
            decoded[c * k + i] = static_cast<float>(std::ldexp(e4m3(x[pos]), ex[pos / 32] - 127));
        }
    }
    std::vector<double> reference(rows.size() * columns.size());
    t::linear::cpu_linear_gemm_fp64(w.data(), decoded.data(), reference.data(),
                                    static_cast<int>(rows.size()), k, static_cast<int>(columns.size()));
    std::vector<std::uint16_t> previous;
    double worst = 0, peak = 0;
    bool caught = false;
    const auto label = "MXFP8 " + std::to_string(n) + "x" + std::to_string(k);
    for (int count : {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 31, 32, 33, 63, 64, 65,
                      127, 128, 129, 255, 256, 257, 512, 4096, capacity}) {
        t::GuardedDeviceBuffer out(2ULL * count * n);
        Tensor q(dx.p, DType::FP8_E4M3FN, {k, count}), s(de.p, DType::U8, {groups, count});
        Tensor y(out.data(), DType::BF16, {n, count});
        const auto launch = [&] { ops::mxfp8_product(q, s, weight, y, stream); };
        if (count == 1) {
            auto invalid = s.slice(0, 0, groups - 1);
            bool rejected = false;
            try { ops::mxfp8_product(q, invalid, weight, y, stream); }
            catch (const std::invalid_argument&) { rejected = true; }
            if (!rejected) { throw std::runtime_error(label + " accepted shortened scale plane"); }
        }
        out.fill(0xff);
        launch();
        t::cuda_synchronize(stream);
        auto bits = t::from_device<std::uint16_t>(out.data(), n * count);
        if (count == 1 || count == 33 || count == 256 || count == 257 || count == 512) {
            DecodeGraphDefinition def;
            DecodeGraphExecutable exec;
            def.capture(stream, launch);
            exec.instantiate(def);
            if (t::verify_repeatable(label, 4, stream, [&] { exec.launch(stream); }, {{out.data(), out.bytes()}}) ||
                bits != t::from_device<std::uint16_t>(out.data(), n * count)) {
                throw std::runtime_error(label + " graph or side-stream differences");
            }
        }
        if (out.verify_guards(label) || !std::equal(previous.begin(), previous.end(), bits.begin())) {
            throw std::runtime_error(label + " guard or column mismatch at " + std::to_string(count));
        }
        std::vector<double> actual;
        for (int col : columns) {
            if (col >= count) { break; }
            for (int row : rows) { actual.push_back(t::bf16_to_f32(bits[col * n + row])); }
        }
        const auto size = static_cast<std::int64_t>(actual.size());
        const auto stats = t::compute_reduction_stats(actual.data(), reference.data(), size);
        if (!t::reduction_passes(stats, size, bound)) {
            throw std::runtime_error(label + " FP64 bound at " + std::to_string(count) +
                                     ", relative L2 " + std::to_string(stats.relative_l2));
        }
        worst = std::max(worst, stats.relative_l2);
        peak = std::max(peak, stats.maximum_absolute_error / stats.maximum_absolute_reference);
        if (count == 33) {
            std::swap_ranges(actual.begin(), actual.begin() + rows.size(), actual.begin() + 32 * rows.size());
            caught = !t::reduction_passes(t::compute_reduction_stats(actual.data(), reference.data(), size), size, bound);
        }
        previous = std::move(bits);
    }
    if (!caught || x != t::from_device<std::uint8_t>(dx, x.size()) ||
        ex != t::from_device<std::uint8_t>(de, ex.size()) ||
        packed.payload != t::from_device<std::uint8_t>(storage, packed.payload.size())) {
        throw std::runtime_error(label + " insensitive oracle or input mutation");
    }
    std::printf("PASS %s worst relative L2 %.7g, maximum error/peak %.7g\n", label.c_str(), worst, peak);
}

// Warm CUDA graph timings include the production activation codec.
// The same weight is reused (hot cache). Alternate order each pass.
void bench(int n, int k, cudaStream_t stream) {
    const auto packed = t::linear::make_mxfp8_weight(n, k, 101 + n + k);
    auto storage = t::to_device(packed.payload);
    const auto weight = packed.device_weight(storage.p);
    std::vector<std::uint16_t> words(16384 * k);
    std::mt19937 rng(917);
    for (auto& word : words) {
        const auto r = rng();
        word = static_cast<std::uint16_t>((r & 0x8000) | (14976 + r % 1536));
    }
    auto dx = t::to_device(words);
    DeviceBuffer dc(words.size()), de(words.size() / 32), dy(2ULL * 16384 * n);
    cudaEvent_t start, end;
    t::cuda_check(cudaEventCreate(&start), "time start");
    t::cuda_check(cudaEventCreate(&end), "time end");
    for (int count : {1, 2, 8, 16, 32, 64, 256, 512, 4096, 16384}) {
        Tensor x(dx.p, DType::BF16, {k, count}), c(dc.p, DType::FP8_E4M3FN, {k, count});
        Tensor e(de.p, DType::U8, {k / 32, count}), y(dy.p, DType::BF16, {n, count});
        DecodeGraphDefinition def[2];
        DecodeGraphExecutable exec[2];
        for (int mode = 0; mode < 2; ++mode) {
            const auto launch = [&] {
                if (mode == 0) {
                    ops::linear(x, weight, y, stream);
                } else {
                    ops::mxfp8_activation(x, c, e, ops::Mxfp8ZeroScale::FlushToZero, stream);
                    ops::mxfp8_product(c, e, weight, y, stream);
                }
            };
            launch();
            t::cuda_synchronize(stream);
            def[mode].capture(stream, launch);
            exec[mode].instantiate(def[mode]);
            exec[mode].launch(stream);
        }
        const int reps = count >= 4096 ? 5 : count >= 256 ? 32 : 160;
        for (int pass = 0; pass < 5; ++pass) {
            double us[2]{};
            for (int j = 0; j < 2; ++j) {
                const int mode = j ^ (pass & 1);
                t::cuda_check(cudaEventRecord(start, stream), "start");
                for (int i = 0; i < reps; ++i) { exec[mode].launch(stream); }
                t::cuda_check(cudaEventRecord(end, stream), "end");
                t::cuda_synchronize(stream);
                float ms = 0;
                t::cuda_check(cudaEventElapsedTime(&ms, start, end), "elapsed");
                us[mode] = ms * 1000.0 / reps;
            }
            std::printf("MX bench %d %d %d %d %.4f %.4f\n", n, k, count, pass, us[0], us[1]);
        }
    }
    t::cuda_check(cudaEventDestroy(start), "destroy");
    t::cuda_check(cudaEventDestroy(end), "destroy");
}
} // namespace

INFERNIX_OP_TEST(mxfp8_product) {
    if (t::cuda_unavailable()) { return 77; }
    const bool timing = argc == 2 && std::string_view(argv[1]) == "--bench";
    if (!timing && argc != 1) { return 2; }
    cudaStream_t stream;
    t::cuda_check(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking), "product stream");
    for (const auto& [n, k] : shapes) {
        if (timing) { bench(n, k, stream); }
        else { check(n, k, stream); }
    }
    t::cuda_check(cudaStreamDestroy(stream), "destroy");
    return 0;
}
