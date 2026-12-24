// The low-rank terms of a mixture's routed experts (include/infernix/ops/expert_lora.h) at every family's expert shape.
//
// Oracles:
//   - the contract's own sequence of IEEE operations on the host (ops/expert_lora/expert_lora_math.h): every value of every entry, bit for bit, at one column and at
//     many, so the terms depend on neither the call's width nor the entry's place in it;
//   - PEFT's term in FP64 over the represented factors, within the bound of FP32 chains of these lengths and one BF16 rounding.
// Shared factors give what the same factor stored for every expert gives. A column the mask leaves out has zero gate and up terms and keeps its outputs; an expert
// with zero factors keeps its outputs' bits, a negative zero's among them. Where the first ranks are an always-on adapter's, a column left out has the terms of
// those ranks alone.

#include "infernix/ops/expert_lora.h"

#include "core/device.h"
#include "ops/expert_lora/expert_lora_math.h"
#include "ops/op_family.h"
#include "ops/op_tester.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <functional>
#include <random>
#include <string>
#include <thread>
#include <vector>

namespace {

namespace el    = infernix::ops::expert_lora;
namespace canon = infernix::ops::canon;
using infernix::DType;
using infernix::Tensor;
using infernix::ops::ExpertLoraFactors;
using infernix::ops::LoraLaneMask;
using infernix::test::cuda_check;
using Halves = std::vector<std::uint16_t>;

int g_failures = 0;

void check(bool ok, const std::string& what) {
    if (!ok) {
        std::fprintf(stderr, "FAIL: %s\n", what.c_str());
        ++g_failures;
    }
}

void parallel(int count, const std::function<void(int)>& body) {
    std::atomic<int> next{0};
    std::vector<std::thread> threads;
    for (unsigned w = 0; w < std::min(12U, std::max(1U, std::thread::hardware_concurrency())); ++w) {
        threads.emplace_back([&] {
            for (int i = next++; i < count; i = next++) { body(i); }
        });
    }
    for (auto& t : threads) { t.join(); }
}

template <class T>
struct Device {
    T* data = nullptr;
    explicit Device(const std::vector<T>& from) {
        cuda_check(cudaMalloc(&data, from.size() * sizeof(T)), "cudaMalloc");
        cuda_check(cudaMemcpy(data, from.data(), from.size() * sizeof(T), cudaMemcpyHostToDevice), "upload");
    }
    Device(const Device&)            = delete;
    Device& operator=(const Device&) = delete;
    ~Device() { (void)cudaFree(data); }
    [[nodiscard]] std::vector<T> read(std::size_t n) const {
        std::vector<T> out(n);
        cuda_check(cudaDeviceSynchronize(), "synchronize");
        cuda_check(cudaMemcpy(out.data(), data, n * sizeof(T), cudaMemcpyDeviceToHost), "download");
        return out;
    }
};

Halves random_halves(std::size_t n, unsigned seed, float size) {
    std::mt19937 rng(seed);
    std::normal_distribution<float> normal(0.0F, size);
    Halves out(n);
    for (auto& v : out) { v = canon::f32_to_bf16_rn(normal(rng)); }
    return out;
}

double value(std::uint16_t h) { return canon::bf16_to_f32(h); }

struct Shape {
    const char* name;
    int hidden, inter, top_k;
    bool gated;
};

struct Ranks {
    int gate, up, down;
    bool joint;                  // one A for the gate's and the up rows (PEFT's gate_up_proj)
    bool shared_in, shared_down; // Tinker's shared halves: A over x, B on the hidden width
    int gate_always = 0, up_always = 0, down_always = 0; // the first ranks, which a column left out keeps
};

constexpr int kExperts = 12, kEmpty = 5; // expert kEmpty has zero factors

// The factors on the host, one copy an expert, and the reference of one entry.
struct Truth {
    Shape shape;
    Ranks ranks;
    int in_rank;
    Halves in_a, gate_b, up_b, down_a, down_b;

    Truth(const Shape& s, const Ranks& r, unsigned seed) : shape(s), ranks(r), in_rank(r.joint ? std::max(r.gate, r.up) : r.gate + r.up) {
        const auto make = [&](int rank, int width, unsigned salt, bool shared) {
            Halves out = random_halves(std::size_t(kExperts) * rank * width, seed + salt, 0.02F);
            const std::size_t one = std::size_t(rank) * width;
            for (int e = 0; e < kExperts; ++e) {
                if (shared && e > 0) { std::copy_n(out.begin(), one, out.begin() + std::ptrdiff_t(e * one)); }
                if (!shared && e == kEmpty) { std::fill_n(out.begin() + std::ptrdiff_t(e * one), one, std::uint16_t{0}); }
            }
            return out;
        };
        in_a   = make(in_rank, s.hidden, 1, r.shared_in);
        gate_b = make(r.gate, s.inter, 2, false);
        up_b   = make(r.up, s.inter, 3, false);
        down_a = make(r.down, s.inter, 4, false);
        down_b = make(r.down, s.hidden, 5, r.shared_down);
    }
    [[nodiscard]] int up_first() const { return ranks.joint ? 0 : ranks.gate; }

    // Rows' terms by the reference sequence, and the FP64 value with its bound.
    void term(const Halves& a, int a_ranks, int first, const Halves& b, int rank, int in, int out, int expert, const std::uint16_t* v, std::vector<float>& c,
              std::vector<double>& exact, std::vector<double>& bound, int kept = 1 << 20) const { // the first `kept` ranks'
        std::vector<float> u(std::size_t(rank), 0.0F);
        std::vector<double> u64(u.size()), u_bound(u.size());
        constexpr double eps = 0x1p-24;
        for (int j = 0; j < std::min(rank, kept); ++j) {
            const std::uint16_t* row = a.data() + (std::size_t(expert) * a_ranks + first + j) * in;
            u[j]                     = el::row_product(row, v, in);
            double sum = 0, size = 0;
            for (int k = 0; k < in; ++k) {
                sum += value(row[k]) * value(v[k]);
                size += std::fabs(value(row[k]) * value(v[k]));
            }
            u64[j]     = sum;
            u_bound[j] = (double(in) / el::kStride + 1 + 3 + 5) * eps * 1.01 * size;
        }
        c.assign(out, 0.0F), exact.assign(out, 0.0), bound.assign(out, 0.0);
        for (int i = 0; i < out; ++i) {
            const std::uint16_t* from = b.data() + std::size_t(expert) * rank * out + i;
            c[i]                      = el::expand(from, out, u.data(), rank);
            double size = 0;
            for (int j = 0; j < rank; ++j) {
                exact[i] += value(from[std::size_t(j) * out]) * u64[j];
                size += std::fabs(value(from[std::size_t(j) * out])) * (std::fabs(u64[j]) + u_bound[j]);
                bound[i] += std::fabs(value(from[std::size_t(j) * out])) * u_bound[j];
            }
            bound[i] += rank * eps * 1.01 * size;
        }
    }
};

// A device copy of the factors; a shared one is uploaded once.
struct OnDevice {
    Device<std::uint16_t> in_a, gate_b, up_b, down_a, down_b;
    ExpertLoraFactors f;

    static Halves part(const Halves& all, bool shared) { return shared ? Halves(all.begin(), all.begin() + std::ptrdiff_t(all.size() / kExperts)) : all; }
    explicit OnDevice(const Truth& t)
        : in_a(part(t.in_a, t.ranks.shared_in)), gate_b(t.gate_b), up_b(t.up_b), down_a(t.down_a), down_b(part(t.down_b, t.ranks.shared_down)) {
        f.in_a = in_a.data, f.in_rank = t.in_rank, f.in_a_shared = t.ranks.shared_in;
        f.gate_rows = t.shape.gated;
        if (t.shape.gated && t.ranks.gate > 0) { f.gate = {gate_b.data, 0, t.ranks.gate, false}; }
        f.up     = {up_b.data, t.up_first(), t.ranks.up, false};
        f.down_a = down_a.data, f.down_b = down_b.data, f.down_rank = t.ranks.down, f.down_b_shared = t.ranks.shared_down;
        f.gate.always = t.ranks.gate_always, f.up.always = t.ranks.up_always, f.down_always = t.ranks.down_always;
    }
};

Tensor view(void* data, DType type, int rows, int columns) { return Tensor(data, type, {rows, columns}); }

void run(const Shape& s, const Ranks& r, const std::vector<int>& widths, unsigned seed) {
    const Truth truth(s, r, seed);
    const OnDevice on(truth);
    const int most = *std::max_element(widths.begin(), widths.end()), parts = s.gated ? 2 : 1;
    const Halves x = random_halves(std::size_t(most) * s.hidden, seed + 10, 1.0F), h = random_halves(std::size_t(most) * s.top_k * s.inter, seed + 11, 1.0F);
    Halves y       = random_halves(std::size_t(most) * s.top_k * s.hidden, seed + 12, 0.5F);
    for (std::size_t i = 0; i < y.size(); i += 97) { y[i] = 0x8000U; } // negative zeros keep their sign where no term is added
    std::mt19937 rng(seed);
    std::vector<std::int32_t> ids(std::size_t(most) * s.top_k);
    for (auto& e : ids) { e = std::int32_t(rng() % kExperts); }
    ids[0] = kEmpty;
    // Lanes in rows of three columns; lane 1 of every four is off.
    std::vector<std::uint8_t> enabled{1, 0, 1, 1};
    std::vector<std::int32_t> slots(std::size_t(most) / 3 + 1);
    for (std::size_t i = 0; i < slots.size(); ++i) { slots[i] = std::int32_t(i % enabled.size()); }
    const Device<std::uint16_t> dx(x), dh(h);
    const Device<std::int32_t> dids(ids), dslots(slots);
    const Device<std::uint8_t> don(enabled);
    // The reference of every entry of the widest call.
    const int all = most * s.top_k;
    std::vector<Halves> want_terms(static_cast<std::size_t>(all)), want_y(static_cast<std::size_t>(all)), out_terms(want_terms.size()), out_y(want_terms.size()); // out_: in a column left out
    std::atomic<int> outside{0};
    parallel(2 * all, [&](int item) {
        const int entry = item % all;
        const bool off  = item >= all;
        std::vector<float> c;
        std::vector<double> exact, bound;
        const int e = ids[std::size_t(entry)];
        Halves terms(std::size_t(parts) * s.inter, 0);
        for (int part = 0; part < parts; ++part) {
            const bool gate = s.gated && part == 0;
            if (gate && r.gate == 0) { continue; }
            truth.term(truth.in_a, truth.in_rank, gate ? 0 : truth.up_first(), gate ? truth.gate_b : truth.up_b, gate ? r.gate : r.up, s.hidden, s.inter, e,
                       x.data() + std::size_t(entry / s.top_k) * s.hidden, c, exact, bound, !off ? 1 << 20 : gate ? r.gate_always : r.up_always);
            for (int i = 0; i < s.inter; ++i) {
                terms[std::size_t(part) * s.inter + i] = canon::f32_to_bf16_rn(c[i]);
                if (std::fabs(value(terms[std::size_t(part) * s.inter + i]) - exact[i]) > bound[i] + 0x1p-8 * (std::fabs(exact[i]) + bound[i])) { ++outside; }
            }
        }
        (off ? out_terms : want_terms)[std::size_t(entry)] = terms;
        truth.term(truth.down_a, r.down, 0, truth.down_b, r.down, s.inter, s.hidden, e, h.data() + std::size_t(entry) * s.inter, c, exact, bound, off ? r.down_always : 1 << 20);
        Halves out(static_cast<std::size_t>(s.hidden));
        for (int i = 0; i < s.hidden; ++i) {
            const std::uint16_t before = y[std::size_t(entry) * s.hidden + i];
            out[i]                     = c[i] == 0.0F ? before : canon::f32_to_bf16_rn(canon::bf16_to_f32(before) + c[i]);
            const double sum           = value(before) + exact[i];
            if (std::fabs(value(out[i]) - sum) > bound[i] + 0x1p-8 * (std::fabs(sum) + bound[i])) { ++outside; }
        }
        (off ? out_y : want_y)[std::size_t(entry)] = out;
    });
    const std::string label = std::string(s.name) + " gate " + std::to_string(r.gate) + " up " + std::to_string(r.up) + " down " + std::to_string(r.down);
    check(outside == 0, label + ": " + std::to_string(outside) + " values outside the FP64 bound");
    for (const int width : widths) {
        for (const bool masked : {false, true}) {
            const int entries = width * s.top_k;
            const LoraLaneMask lanes = masked ? LoraLaneMask{don.data, dslots.data, 3} : LoraLaneMask{};
            const auto live = [&](int entry) { return !masked || enabled[std::size_t(slots[std::size_t(entry / s.top_k / 3)])] != 0; };
            Device<std::uint16_t> dterms(Halves(std::size_t(entries) * parts * s.inter, 0x7FC0)), dy(Halves(y.begin(), y.begin() + std::ptrdiff_t(std::size_t(entries) * s.hidden)));
            Tensor terms = view(dterms.data, DType::BF16, parts * s.inter, entries), outputs = view(dy.data, DType::BF16, s.hidden, entries);
            const Tensor tids = view(dids.data, DType::I32, s.top_k, width);
            infernix::ops::expert_lora_gate_up(view(dx.data, DType::BF16, s.hidden, width), tids, on.f, lanes, terms, nullptr);
            infernix::ops::expert_lora_down(view(dh.data, DType::BF16, s.inter, entries), tids, on.f, lanes, outputs, nullptr);
            const Halves got_terms = dterms.read(std::size_t(entries) * parts * s.inter), got_y = dy.read(std::size_t(entries) * s.hidden);
            int wrong_terms = 0, wrong_y = 0;
            for (int entry = 0; entry < entries; ++entry) {
                for (int i = 0; i < parts * s.inter; ++i) {
                    wrong_terms += got_terms[std::size_t(entry) * parts * s.inter + i] != (live(entry) ? want_terms : out_terms)[std::size_t(entry)][i];
                }
                for (int i = 0; i < s.hidden; ++i) {
                    wrong_y += got_y[std::size_t(entry) * s.hidden + i] != (live(entry) ? want_y : out_y)[std::size_t(entry)][i];
                }
            }
            check(wrong_terms == 0 && wrong_y == 0, label + ", " + std::to_string(width) + (masked ? " columns, masked: " : " columns: ") + std::to_string(wrong_terms) + " terms and " +
                                                        std::to_string(wrong_y) + " outputs differ from the reference");
        }
    }
}

// Times of both Ops at decode and prompt widths, factors of a whole layer, L2 flushed between calls.
void bench() {
    const Device<std::uint8_t> flush(std::vector<std::uint8_t>(std::size_t(192) << 20));
    for (const Shape& s : {Shape{"Flash-Next", 2560, 640, 10, true}, Shape{"Qwen4-35B", 2048, 512, 8, true}}) {
        for (const int rank : {1, 2, 4, 16, 32}) {
            const Truth truth(s, {rank, rank, rank, true, false, false}, 7);
            const OnDevice on(truth);
            for (const int width : {1, 4, 16, 2048}) {
                const int entries = width * s.top_k;
                std::vector<std::int32_t> ids(std::size_t(entries), 0);
                for (int i = 0; i < entries; ++i) { ids[std::size_t(i)] = (i * 7) % kExperts; }
                const Device<std::int32_t> dids(ids);
                const Device<std::uint16_t> dx(random_halves(std::size_t(width) * s.hidden, 1, 1.0F)), dh(random_halves(std::size_t(entries) * s.inter, 2, 1.0F)),
                    dterms(Halves(std::size_t(entries) * 2 * s.inter)), dy(Halves(std::size_t(entries) * s.hidden));
                double us[2]{};
                for (int op = 0; op < 2; ++op) {
                    std::vector<double> times;
                    for (int i = 0; i < 9; ++i) {
                        cuda_check(cudaMemset(flush.data, i, std::size_t(192) << 20), "flush");
                        cuda_check(cudaDeviceSynchronize(), "synchronize");
                        const auto began = std::chrono::steady_clock::now();
                        Tensor terms = view(dterms.data, DType::BF16, 2 * s.inter, entries), outputs = view(dy.data, DType::BF16, s.hidden, entries);
                        const Tensor tids = view(dids.data, DType::I32, s.top_k, width);
                        op == 0 ? infernix::ops::expert_lora_gate_up(view(dx.data, DType::BF16, s.hidden, width), tids, on.f, {}, terms, nullptr)
                                : infernix::ops::expert_lora_down(view(dh.data, DType::BF16, s.inter, entries), tids, on.f, {}, outputs, nullptr);
                        cuda_check(cudaDeviceSynchronize(), "synchronize");
                        times.push_back(std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - began).count());
                    }
                    std::nth_element(times.begin(), times.begin() + 4, times.end());
                    us[op] = times[4];
                }
                std::printf("%-11s rank %2d %5d columns: gate and up %8.1f us, down %8.1f us\n", s.name, rank, width, us[0], us[1]);
            }
        }
    }
}

} // namespace

INFERNIX_OP_TEST(expert_lora) {
    if (infernix::test::cuda_unavailable()) { return 77; }
    if (argc > 1 && std::string(argv[1]) == "--bench") {
        bench();
        return 0;
    }
    const std::vector<int> widths{1, 2, 7, 40};
    run({"Flash-Next", 2560, 640, 10, true}, {1, 1, 1, true, false, false}, {1, 2, 7, 130}, 1);
    run({"Flash-Next", 2560, 640, 10, true}, {8, 8, 8, true, false, false}, widths, 2);
    run({"Qwen4-35B", 2048, 512, 8, true}, {5, 32, 2, false, false, false}, widths, 3);
    run({"Qwen3.6-35B", 2048, 512, 8, true}, {32, 32, 32, false, true, true}, widths, 4);
    run({"Qwen3.5-122B", 3072, 1024, 8, true}, {0, 16, 64, false, false, false}, widths, 5);
    run({"Mistral 5 Nano", 768, 4096, 10, false}, {0, 16, 4, false, false, false}, widths, 6);
    run({"Inkling 2 Mini", 2304, 1152, 8, true}, {3, 3, 3, true, false, false}, widths, 7);
    // An always-on adapter's ranks first: of every part, of the up rows alone, of the down rows alone.
    run({"Flash-Next", 2560, 640, 10, true}, {3, 5, 4, false, false, false, 1, 3, 2}, widths, 8);
    run({"Qwen3.6-35B", 2048, 512, 8, true}, {8, 24, 4, false, true, true, 0, 8, 0}, widths, 9);
    run({"Mistral 5 Nano", 768, 4096, 10, false}, {0, 6, 9, false, false, false, 0, 0, 5}, widths, 10);
    std::printf("%s\n", g_failures == 0 ? "expert_lora: passed" : "expert_lora: FAILED");
    return g_failures == 0 ? 0 : 1;
}
