// Benchmark of the CPU expert team on MXFP4 experts (Mistral 5 Nano's CPU-served misses), as the
// miss service runs it: rounds of --jobs experts of --columns columns each, over --records records
// of 3.34 MB. Host-only.
//
//   infernix_mxfp4_team_bench [--records 256] [--workers 16] [--jobs 1,2,4,8,16] [--columns 1,3,8]
//   [--shared 0|1]
//                             [--live 0.144] [--spread 0.8] [--a8 0|1] [--ms 400] [--trials 5]
//                             [--prefetch BYTES]
//                             [--isa avxvnni] [--fixture FILE] [--phases 0|1] [--cpu N] [--tall
//                             0|1] [--pause US]
//
// The records' codes and scale words are random, a row's scales spanning at most two binades
// in 99.7 % of rows as Nano's do, with each up row leaning against the inputs' common direction so
// that on average --live of a column's 4,096 activations pass the ReLU (--spread: how unevenly that
// share falls on the neurons, the standard deviation of a neuron's threshold in units of its
// product's). The first line prints the share of zero activations and of all-zero groups of 4, 8,
// 16 and 32 consecutive ones over the bench's own columns.
// --shared 1: a round's jobs all take the same input columns (one token's experts). A small
// --records keeps the records in the caches (the arithmetic's own limit); 256 read DRAM, as decode
// does.
//
// --tall 1: the records' down matrices in the tall form (mxfp4_tall.h), as Nano's program loads
// them. The hash is the stored form's.
//
// --fixture: real experts and their real inputs in place of the random ones. A file of
// little-endian int32 "MXT1", records R, inputs J; R records; then J times int32 record, int32
// columns n and n columns of 768 BF16 values. A job takes one input's record and its first columns.
//
// --pause US: the calling thread waits that long (spinning, as the miss service does between two
// layers' requests) before each round, and the rates count the rounds alone: what a round costs
// after the memory has rested.
//
// --phases 1: one thread alone, no team: cycles a job of x's encoding, the up rows, h's encoding
// and the down rows over warm records (the least of the trials, on the thread's own cycle count, so
// a busy machine disturbs it little). Down rows run as a worker of a 16-worker team meets them:
// four row groups of one job, then of another. --cpu: the logical CPU it runs on (a P-core and an
// E-core differ).
//
// Per configuration: experts a second (median and best of --trials runs of --ms milliseconds each),
// the record bytes a second they stand for, microseconds a round, and the FNV-1a hash of one pass's
// outputs over the first 32 records (equal across builds, ISAs and worker counts: the sums are
// exact).

#include "bench_io.h"
#include "ops/common/canonical_math.h"
#include "ops/offloaded_sparse_moe/cpu/expert_team.h"
#include "ops/offloaded_sparse_moe/mxfp4_tall.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <fstream>
#include <functional>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#if defined(__x86_64__) || defined(_M_X64)
#    include <immintrin.h>
#endif

#if defined(_WIN32)
#    ifndef WIN32_LEAN_AND_MEAN
#        define WIN32_LEAN_AND_MEAN
#    endif
#    ifndef NOMINMAX
#        define NOMINMAX
#    endif
#    include <windows.h>
#else
#    include <ctime>
#    include <pthread.h>
#    include <sched.h>
#endif

namespace moe   = infernix::ops::offloaded_moe;
namespace canon = infernix::ops::canon;

namespace {

constexpr int kHidden = moe::kMistral5Shape.hidden, kIntermediate = moe::kMistral5Shape.intermediate;

std::uint64_t fnv1a(std::uint64_t h, const void* data, std::size_t bytes) {
    const auto* p = static_cast<const unsigned char*>(data);
    for (std::size_t i = 0; i < bytes; ++i) { h = (h ^ p[i]) * 1099511628211ULL; }
    return h;
}

// Cycles (Linux: nanoseconds) the calling thread has run for.
std::uint64_t thread_cycles() {
#if defined(_WIN32)
    ULONG64 cycles = 0;
    QueryThreadCycleTime(GetCurrentThread(), &cycles);
    return cycles;
#else
    timespec t{};
    clock_gettime(CLOCK_THREAD_CPUTIME_ID, &t);
    return static_cast<std::uint64_t>(t.tv_sec) * 1000000000ULL + static_cast<std::uint64_t>(t.tv_nsec);
#endif
}

void run_on_cpu(int cpu) {
#if defined(_WIN32)
    SetThreadAffinityMask(GetCurrentThread(), DWORD_PTR{1} << cpu);
#else
    cpu_set_t set;
    CPU_ZERO(&set);
    CPU_SET(cpu, &set);
    pthread_setaffinity_np(pthread_self(), sizeof set, &set);
#endif
}

std::vector<int> parse_list(const std::string& text) {
    std::vector<int> out;
    for (std::size_t at = 0; at < text.size();) {
        const std::size_t comma = text.find(',', at);
        out.push_back(std::stoi(text.substr(at, comma - at)));
        if (comma == std::string::npos) { break; }
        at = comma + 1;
    }
    return out;
}

// The standard normal quantile, by bisection on erfc.
double normal_quantile(double p) {
    double lo = -8, hi = 8;
    for (int i = 0; i < 80; ++i) {
        const double mid = (lo + hi) / 2;
        (0.5 * std::erfc(-mid / std::sqrt(2.0)) < p ? lo : hi) = mid;
    }
    return lo;
}

struct Records {
    std::vector<std::uint8_t> storage;
    std::uint8_t* base = nullptr; // 4 KiB aligned
    int count          = 0;
    [[nodiscard]] const std::uint8_t* at(int k) const {
        return base + static_cast<std::size_t>(k % count) * moe::mxfp4_record_bytes(moe::kMistral5Shape);
    }
};

// `direction[k]`: the common sign of element k of every input column.
Records make_records(int count, double live, double spread, const std::vector<int>& direction) {
    const std::size_t bytes = moe::mxfp4_record_bytes(moe::kMistral5Shape);
    Records out;
    out.count = count;
    out.storage.resize(bytes * static_cast<std::size_t>(count) + 4096);
    out.base = out.storage.data() + (4096 - reinterpret_cast<std::uintptr_t>(out.storage.data()) % 4096) % 4096;
    // A neuron of threshold z passes with probability Phi(-z); z is normal about `mean`.
    const double mean = normal_quantile(1.0 - live) * std::sqrt(1.0 + spread * spread);
    const unsigned threads = std::max(1U, std::thread::hardware_concurrency() / 2);
    std::vector<std::thread> pool;
    for (unsigned t = 0; t < threads; ++t) {
        pool.emplace_back([&, t] {
            for (int k = static_cast<int>(t); k < count; k += static_cast<int>(threads)) {
                std::mt19937_64 rng(1000 + static_cast<std::uint64_t>(k));
                std::normal_distribution<double> threshold(mean, spread), jitter(0.0, 0.7);
                std::uniform_real_distribution<double> unit(0.0, 1.0);
                std::uint8_t* record = out.base + bytes * static_cast<std::size_t>(k);
                for (std::size_t i = 0; i < bytes; i += 8) {
                    const std::uint64_t word = rng();
                    std::memcpy(record + i, &word, 8);
                }
                const auto scales = [&](std::uint8_t* units, int rgs, int blocks) {
                    for (int rg = 0; rg < rgs; ++rg) {
                        int level[16];
                        bool wide[16];
                        for (int r = 0; r < 16; ++r) {
                            level[r] = 118 + static_cast<int>(rng() % 5),
                            wide[r]  = rng() % 1000 < 3;
                        }
                        for (int b = 0; b < blocks; ++b) {
                            std::uint8_t* s = units + (static_cast<std::size_t>(rg) * blocks + b) * moe::kMxfp4UnitBytes + 256;
                            for (int r = 0; r < 16; ++r) {
                                const long step = std::clamp(std::lround(jitter(rng)), -1L, 1L);
                                s[r] = static_cast<std::uint8_t>(level[r] + step -
                                                                 (wide[r] && b % 11 == 5 ? 4 : 0));
                            }
                        }
                    }
                };
                scales(record, kIntermediate / 16, kHidden / 32);
                scales(record + moe::mxfp4_up_bytes(moe::kMistral5Shape), kHidden / 16, kIntermediate / 32);
                // Each up row against the common direction: with probability a its code's sign opposes direction[k], so its
                // product's mean is -a sum |c| |x| against a deviation of about sqrt(sum c^2 x^2).
                for (int row = 0; row < kIntermediate; ++row) {
                    const double z = threshold(rng), a = std::min(1.0, std::fabs(z) * 1.55 / std::sqrt(static_cast<double>(kHidden)));
                    for (int e = 0; e < kHidden; ++e) {
                        if (unit(rng) >= a) { continue; }
                        std::uint8_t* unit_bytes = record + (static_cast<std::size_t>(row / 16) * (kHidden / 32) + e / 32) * moe::kMxfp4UnitBytes;
                        std::uint8_t& byte = unit_bytes[32 * (e % 32 / 4) + 4 * (row % 8) + e % 4];
                        const int shift = row % 16 < 8 ? 0 : 4;
                        const bool negative = (direction[static_cast<std::size_t>(e)] > 0) == (z > 0);
                        byte = static_cast<std::uint8_t>((byte & ~(8U << shift)) | (negative ? 8U << shift : 0U));
                    }
                }
            }
        });
    }
    for (auto& thread : pool) { thread.join(); }
    return out;
}

// One job's expert and inputs: a record and `columns` columns from x[first].
struct Input {
    int record = 0, columns = 0, first = 0;
};

Records read_fixture(const std::string& name, std::vector<Input>& inputs, std::vector<std::uint16_t>& x) {
    std::ifstream in(name, std::ios::binary);
    const auto word = [&in] {
        std::int32_t v = 0;
        in.read(reinterpret_cast<char*>(&v), 4);
        return v;
    };
    if (!in || word() != 0x3154584D) { throw std::invalid_argument("--fixture: not an MXT1 file: " + name); }
    const std::size_t bytes = moe::mxfp4_record_bytes(moe::kMistral5Shape);
    Records out;
    out.count     = word();
    const int all = word();
    if (out.count < 1 || all < 1) { throw std::invalid_argument("--fixture: no experts in " + name); }
    out.storage.resize(bytes * static_cast<std::size_t>(out.count) + 4096);
    out.base = out.storage.data() + (4096 - reinterpret_cast<std::uintptr_t>(out.storage.data()) % 4096) % 4096;
    in.read(reinterpret_cast<char*>(out.base), static_cast<std::streamsize>(bytes * static_cast<std::size_t>(out.count)));
    for (int i = 0; i < all; ++i) {
        Input input;
        input.record  = word();
        input.columns = word();
        input.first   = static_cast<int>(x.size() / kHidden);
        if (!in || input.record < 0 || input.record >= out.count || input.columns < 1) {
            throw std::invalid_argument("--fixture: truncated or invalid: " + name);
        }
        x.resize(x.size() + static_cast<std::size_t>(input.columns) * kHidden);
        in.read(reinterpret_cast<char*>(&x[static_cast<std::size_t>(input.first) * kHidden]),
                static_cast<std::streamsize>(input.columns) * kHidden * 2);
        inputs.push_back(input);
    }
    if (!in) { throw std::invalid_argument("--fixture: truncated: " + name); }
    return out;
}

void spin_pause() {
#if defined(__x86_64__) || defined(_M_X64)
    _mm_pause();
#endif
}

// --phases: the least cycles a job over `trials` of each phase of `n`-column jobs, on this thread.
void phases(moe::CpuIsa isa, const Records& bank, const std::vector<Input>& inputs, const std::vector<std::uint16_t>& x, int n,
            int trials, int prefetch) {
    std::vector<Input> jobs;
    for (const auto& input : inputs) {
        if (input.columns >= n && jobs.size() < 4) { jobs.push_back(input); }
    }
    if (jobs.empty()) { return; }
    const auto count = jobs.size();
    std::vector<std::uint16_t> relu2(65536), h(count * n * kIntermediate), y(count * n * kHidden);
    moe::mxfp4_relu2_table(16.0F, relu2.data());
    std::vector<moe::A16CpuBlock> xb(count * n * kHidden / 16), hb(count * n * kIntermediate / 16);
    std::vector<std::uint8_t> xn(xb.size()), hn(hb.size());
    std::vector<int> xe(count * n), he(count * n);
    std::vector<moe::UpQuads> xq(count * n);
    const auto encode_x = [&](std::size_t j) {
        for (int c = 0; c < n; ++c) {
            const std::size_t k = j * n + c;
            xe[k] = moe::encode_a16(&x[static_cast<std::size_t>(jobs[j].first + c) * kHidden], kHidden, &xb[k * kHidden / 16],
                                    &xn[k * kHidden / 16]);
            moe::mxfp4_up_quads(isa, &xb[k * kHidden / 16], xq[k]);
        }
    };
    const auto up = [&](std::size_t j) {
        const moe::A16CpuBlock* xp[moe::kMaxColumns];
        const std::uint8_t* np[moe::kMaxColumns];
        const moe::UpQuads* qp[moe::kMaxColumns];
        std::uint16_t* hp[moe::kMaxColumns];
        for (int c = 0; c < n; ++c) {
            const std::size_t k = j * n + c;
            xp[c] = &xb[k * kHidden / 16], np[c] = &xn[k * kHidden / 16], qp[c] = &xq[k],
            hp[c] = &h[k * kIntermediate];
        }
        moe::mxfp4_up(isa, moe::kMistral5Shape, bank.at(jobs[j].record), xp, np, qp, &xe[j * n], n,
                      0, kIntermediate / 16, relu2.data(), hp, prefetch);
    };
    const auto encode_h = [&](std::size_t j) {
        for (int c = 0; c < n; ++c) {
            const std::size_t k = j * n + c;
            he[k] = moe::mxfp4_encode(&h[k * kIntermediate], kIntermediate, &hb[k * kIntermediate / 16], &hn[k * kIntermediate / 16]);
        }
    };
    const auto down = [&](std::size_t j, int item) {
        const moe::A16CpuBlock* xp[moe::kMaxColumns];
        const std::uint8_t* np[moe::kMaxColumns];
        std::uint16_t* yp[moe::kMaxColumns];
        for (int c = 0; c < n; ++c) {
            const std::size_t k = j * n + c;
            xp[c] = &hb[k * kIntermediate / 16], np[c] = &hn[k * kIntermediate / 16], yp[c] = &y[k * kHidden];
        }
        moe::mxfp4_down(isa, moe::kMistral5Shape, bank.at(jobs[j].record), xp, np, &he[j * n], n, 4 * item, 4 * item + 4, yp,
                        prefetch);
    };
    const std::array<std::function<void()>, 4> run = {
        [&] { for (std::size_t j = 0; j < count; ++j) { encode_x(j); } },
        [&] { for (std::size_t j = 0; j < count; ++j) { up(j); } },
        [&] { for (std::size_t j = 0; j < count; ++j) { encode_h(j); } },
        [&] { for (int i = 0; i < kHidden / 64; ++i) { for (std::size_t j = 0; j < count; ++j) { down(j, i); } } },
    };
    std::array<double, 4> least{};
    for (std::size_t p = 0; p < run.size(); ++p) {
        run[p]();
        for (int t = 0; t < trials; ++t) {
            const std::uint64_t begin = thread_cycles();
            run[p]();
            const double cycles = static_cast<double>(thread_cycles() - begin) / static_cast<double>(count);
            least[p] = t == 0 ? cycles : std::min(least[p], cycles);
        }
    }
    std::uint64_t hash = fnv1a(1469598103934665603ULL, h.data(), h.size() * 2);
    hash = fnv1a(hash, y.data(), y.size() * 2);
    std::printf("columns %d, kilocycles a job: x %6.1f | up %7.1f | h %6.1f | down %7.1f | all %7.1f | %016llx\n", n, least[0] / 1e3,
                least[1] / 1e3, least[2] / 1e3, least[3] / 1e3, (least[0] + least[1] + least[2] + least[3]) / 1e3,
                static_cast<unsigned long long>(hash));
    std::fflush(stdout);
}

} // namespace

int main(int argc, char** argv) {
    int records = 256, workers = 16, ms = 400, trials = 5, prefetch = moe::kDefaultPrefetchBytes, cpu = -1, pause = 0;
    bool shared = true, a8 = false, by_phase = false, tall = false;
    double live = 0.144, spread = 0.8;
    std::string isa_name, fixture;
    std::vector<int> jobs = {1, 2, 4, 8, 16}, columns = {1, 3, 8};
    try {
        const auto number = [](const std::string& key, const std::string& text, std::uint64_t minimum) {
            return static_cast<int>(bench_io::parse_count(text, key, minimum, 1U << 30));
        };
        for (int i = 1; i < argc; ++i) {
            const std::string key = argv[i];
            if (i + 1 >= argc) { throw std::invalid_argument(key + " needs a value"); }
            const std::string value = argv[++i];
            if (key == "--records") { records = number(key, value, 1); }
            else if (key == "--workers") { workers = number(key, value, 1); }
            else if (key == "--jobs") { jobs = parse_list(value); }
            else if (key == "--columns") { columns = parse_list(value); }
            else if (key == "--shared") { shared = number(key, value, 0) != 0; }
            else if (key == "--a8") { a8 = number(key, value, 0) != 0; }
            else if (key == "--live") { live = std::stod(value); }
            else if (key == "--spread") { spread = std::stod(value); }
            else if (key == "--ms") { ms = number(key, value, 1); }
            else if (key == "--trials") { trials = number(key, value, 1); }
            else if (key == "--prefetch") { prefetch = number(key, value, 0); }
            else if (key == "--isa") { isa_name = value; }
            else if (key == "--fixture") { fixture = value; }
            else if (key == "--phases") { by_phase = number(key, value, 0) != 0; }
            else if (key == "--cpu") { cpu = number(key, value, 0); }
            else if (key == "--tall") { tall = number(key, value, 0) != 0; }
            else if (key == "--pause") { pause = number(key, value, 0); }
            else { throw std::invalid_argument("unknown option " + key); }
        }
        for (const int j : jobs) { if (j < 1 || j > 16) { throw std::invalid_argument("--jobs: 1 to 16"); } }
        for (const int c : columns) { if (c < 1 || c > moe::kMaxColumns) { throw std::invalid_argument("--columns: 1 to 8"); } }
        if (live <= 0 || live >= 1) { throw std::invalid_argument("--live: a share between 0 and 1"); }
        if (tall && by_phase) { throw std::invalid_argument("--phases times the stored form alone"); }
    } catch (const std::exception& error) {
        std::fprintf(stderr, "infernix_mxfp4_team_bench: %s\n", error.what());
        return 2;
    }
    moe::CpuIsa isa = moe::best_cpu_isa();
    if (isa_name == "avx2") { isa = moe::CpuIsa::kAvx2; }
    if (isa_name == "avxvnni") { isa = moe::CpuIsa::kAvxVnni; }
    if (isa_name == "scalar") { isa = moe::CpuIsa::kScalar; }

    std::mt19937_64 rng(5);
    std::vector<int> direction(kHidden);
    for (int& d : direction) { d = (rng() & 1) != 0 ? 1 : -1; }
    std::vector<Input> inputs;
    std::vector<std::uint16_t> x;
    Records bank;
    try {
        if (!fixture.empty()) { bank = read_fixture(fixture, inputs, x); }
    } catch (const std::exception& error) {
        std::fprintf(stderr, "infernix_mxfp4_team_bench: %s\n", error.what());
        return 2;
    }
    if (fixture.empty()) {
        bank = make_records(records, live, spread, direction);
        // Distinct input columns: the common direction with normal magnitudes about 1.
        constexpr int kColumns = 128;
        x.resize(static_cast<std::size_t>(kColumns) * kHidden);
        std::normal_distribution<float> normal(0.0F, 1.0F);
        for (int c = 0; c < kColumns; ++c) {
            for (int e = 0; e < kHidden; ++e) {
                x[static_cast<std::size_t>(c) * kHidden + e] =
                    canon::f32_to_bf16_rn(std::fabs(normal(rng)) * static_cast<float>(direction[static_cast<std::size_t>(e)]));
            }
        }
        for (int k = 0; k < records; ++k) { inputs.push_back({k, moe::kMaxColumns, k % (kColumns / moe::kMaxColumns) * moe::kMaxColumns}); }
    }
    records = bank.count;
    std::vector<std::uint8_t> refs(tall ? static_cast<std::size_t>(records) * kHidden : 0);
    if (tall) {
        const std::size_t bytes = moe::mxfp4_record_bytes(moe::kMistral5Shape);
        for (std::size_t k = 0; k < static_cast<std::size_t>(records); ++k) {
            moe::tall::raise_down_matrix(moe::kMistral5Shape, bank.base + k * bytes, &refs[k * kHidden]);
        }
    }
    std::vector<std::uint16_t> y(static_cast<std::size_t>(16 * moe::kMaxColumns) * kHidden);

    moe::CpuExpertTeam team({.workers = workers, .isa = isa, .max_jobs = 16, .prefetch_bytes = prefetch,
                             .activation = moe::ExpertActivation::kA16, .mxfp4 = true, .mxfp4_clamp = 16.0F, .mxfp4_tall = tall,
                             .shape = moe::kMistral5Shape});
    { // The activations' zeros, over 64 record-column pairs.
        std::vector<std::uint16_t> relu2(65536), h(kIntermediate);
        moe::mxfp4_relu2_table(16.0F, relu2.data());
        std::vector<moe::A16CpuBlock> xb(kHidden / 16);
        std::vector<std::uint8_t> xn(kHidden / 16);
        std::size_t zero = 0, total = 0, groups[4] = {};
        for (std::size_t k = 0; k < std::min<std::size_t>(64, inputs.size()); ++k) {
            const int emax = moe::encode_a16(&x[static_cast<std::size_t>(inputs[k].first) * kHidden], kHidden, xb.data(), xn.data());
            const moe::A16CpuBlock* xp[1] = {xb.data()};
            const std::uint8_t* np[1] = {xn.data()};
            std::uint16_t* hp[1] = {h.data()};
            moe::mxfp4_up(isa, moe::kMistral5Shape, bank.at(inputs[k].record), xp, np, nullptr,
                          &emax, 1, 0, kIntermediate / 16, relu2.data(), hp);
            total += kIntermediate;
            zero += static_cast<std::size_t>(std::count(h.begin(), h.end(), 0));
            for (int g = 0; g < 4; ++g) {
                const int size = 4 << g;
                for (int i = 0; i < kIntermediate; i += size) {
                    groups[g] += std::all_of(h.begin() + i, h.begin() + i + size, [](std::uint16_t v) { return v == 0; });
                }
            }
        }
        std::printf("# %d records (%.0f MB), %d workers, zero activations %.3f; zero groups of 4: %.3f, 8: %.3f, 16: %.3f, 32: %.3f\n",
                    records, records * static_cast<double>(moe::mxfp4_record_bytes(moe::kMistral5Shape)) / 1e6, workers,
                    static_cast<double>(zero) / static_cast<double>(total), 4.0 * groups[0] / total, 8.0 * groups[1] / total,
                    16.0 * groups[2] / total, 32.0 * groups[3] / total);
    }
    if (by_phase) {
        if (cpu >= 0) { run_on_cpu(cpu); }
        for (const int n : columns) { phases(isa, bank, inputs, x, n, trials, prefetch); }
        return 0;
    }
    using Clock = std::chrono::steady_clock;
    std::vector<moe::CpuExpertJob> round(16);
    for (const int n : columns) {
        std::vector<Input> wide; // the inputs with enough columns
        for (const auto& input : inputs) { if (input.columns >= n) { wide.push_back(input); } }
        if (wide.empty()) {
            std::printf("columns %d: no input has as many\n", n);
            continue;
        }
        for (const int j : jobs) {
            const auto set = [&](int iteration) {
                for (int i = 0; i < j; ++i) {
                    auto& job  = round[static_cast<std::size_t>(i)];
                    const auto pick = [&](int k) { return wide[static_cast<std::size_t>(k) * 37 % wide.size()]; };
                    const Input own = pick(iteration * j + i), columns_of = shared ? pick(iteration * j) : own;
                    job.record = bank.at(own.record);
                    job.refs   = tall ? &refs[static_cast<std::size_t>(own.record) * kHidden] : nullptr;
                    job.ncols  = n;
                    job.a8     = a8;
                    for (int c = 0; c < n; ++c) {
                        job.x[c] = &x[static_cast<std::size_t>(columns_of.first + c) * kHidden];
                        job.y[c] = &y[(static_cast<std::size_t>(i) * moe::kMaxColumns + c) * kHidden];
                    }
                }
            };
            const auto run = [&](int iteration) {
                set(iteration);
                team.run(std::span<const moe::CpuExpertJob>(round.data(), static_cast<std::size_t>(j)));
            };
            std::uint64_t hash = 1469598103934665603ULL;
            for (int i = 0; i * j < 32; ++i) {
                run(i);
                for (int k = 0; k < j; ++k) {
                    for (int c = 0; c < n; ++c) { hash = fnv1a(hash, round[static_cast<std::size_t>(k)].y[c], kHidden * 2); }
                }
            }
            std::vector<double> rates;
            int iteration = 0;
            for (int t = 0; t < trials; ++t) {
                int rounds       = 0;
                const auto begin = Clock::now();
                double seconds   = 0;
                while (seconds * 1e3 < ms) {
                    if (pause == 0) {
                        for (int i = 0; i < 16; ++i) { run(iteration++); }
                        seconds = std::chrono::duration<double>(Clock::now() - begin).count();
                    } else {
                        for (int i = 0; i < 16; ++i) {
                            set(iteration++);
                            const auto resume = Clock::now() + std::chrono::microseconds(pause);
                            while (Clock::now() < resume) { spin_pause(); }
                            const auto start = Clock::now();
                            team.run(std::span<const moe::CpuExpertJob>(round.data(), static_cast<std::size_t>(j)));
                            seconds += std::chrono::duration<double>(Clock::now() - start).count();
                        }
                    }
                    rounds += 16;
                }
                rates.push_back(rounds * j / seconds);
            }
            std::sort(rates.begin(), rates.end());
            const double median = rates[rates.size() / 2];
            std::printf("columns %d jobs %2d | %8.0f experts/s (best %8.0f) | %6.1f GB/s of records | %7.1f us a round | %016llx\n",
                        n, j, median, rates.back(), median * static_cast<double>(moe::mxfp4_record_bytes(moe::kMistral5Shape)) / 1e9,
                        1e6 * j / median, static_cast<unsigned long long>(hash));
            std::fflush(stdout);
        }
    }
    return 0;
}
