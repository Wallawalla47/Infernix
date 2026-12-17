// The radix order of the n-gram volume's missing rows equals sorting the full (block, index) key.
#include "models/qwen4/program/miss_order.h"

#include <chrono>
#include <cstdio>
#include <iostream>
#include <stdexcept>
#include <random>
#include <string>

using infernix::models::qwen4::MissOrder;

namespace {

void require(bool condition, const std::string& message) {
    if (!condition) { throw std::runtime_error(message); }
}

// Misses as read_rows builds them: increasing output index, each with its row's block.
std::vector<std::uint64_t> misses_of(std::mt19937& random, std::size_t count, std::uint64_t blocks, int shape) {
    std::vector<std::uint64_t> out(count);
    std::uint64_t run = random() % blocks;
    for (std::size_t i = 0; i < count; ++i) {
        std::uint64_t block;
        switch (shape) {
        case 0: block = random() % blocks; break;                              // uniform
        case 1: block = random() % std::min<std::uint64_t>(blocks, 7); break;  // few blocks, many repeats
        case 2: block = i * 3 % blocks; break;                                 // ascending runs
        case 3: block = (blocks - 1) - i % blocks; break;                      // descending
        default:
            if (random() % 4 == 0) { run = random() % blocks; }                // bursts of one block
            block = run;
        }
        out[i] = (block << 32U) | i;
    }
    return out;
}

} // namespace

int main() {
    try {
        std::mt19937 random(47);
        MissOrder order;
        std::uint64_t cases = 0, radix_cases = 0;
        const std::size_t sizes[] = {0,   1,    2,    3,    63,   64,   255,  256,  257,  510,   511,  512,  513,
                                     1022, 1023, 1024, 1025, 2047, 2048, 4095, 4096, 4097, 9999,  65535, 65536, 70001};
        const std::uint64_t ranges[] = {1, 2, 4095, 4096, 4097, (1ULL << 24) - 1, 1ULL << 24, (1ULL << 24) + 1, 1ULL << 31};
        for (const std::size_t size : sizes) {
            for (const std::uint64_t blocks : ranges) {
                for (int shape = 0; shape < 5; ++shape) {
                    for (const std::size_t threshold : {std::size_t{0}, std::size_t{1}, std::size_t{1024}, std::size_t{100000}}) {
                        auto input     = misses_of(random, size, blocks, shape);
                        auto expected  = input;
                        std::sort(expected.begin(), expected.end());
                        order.sort(input, threshold);
                        require(input == expected, "radix order differs: size " + std::to_string(size) + " blocks " +
                                                       std::to_string(blocks) + " shape " + std::to_string(shape) +
                                                       " threshold " + std::to_string(threshold));
                        ++cases;
                        std::uint64_t widest = 0;
                        for (const auto miss : expected) { widest = std::max(widest, miss >> 32U); }
                        const bool fits = widest < (1ULL << 24);
                        const bool want = size >= std::max<std::size_t>(threshold, 2) && fits;
                        require(order.used_radix() == want, "route: size " + std::to_string(size) + " blocks " +
                                                                std::to_string(blocks) + " threshold " + std::to_string(threshold));
                        radix_cases += order.used_radix();
                    }
                }
            }
        }
        // One block id past 24 bits among small ones: the whole list takes the 64-bit sort.
        {
            auto input = misses_of(random, 5000, 100, 0);
            input[2500] = (std::uint64_t{1} << 56U) | 2500U;
            auto expected = input;
            std::sort(expected.begin(), expected.end());
            order.sort(input, 1024);
            require(input == expected && !order.used_radix(), "a wide block must fall back");
        }
        std::cout << "miss order: " << cases << " cases equal std::sort, " << radix_cases << " on the radix route\n";

        // Time (microbenchmark, this CPU; the doc's prototype: 2,421 -> 197 us at 65,536 cold misses).
        for (const std::size_t size : {std::size_t{1024}, std::size_t{8192}, std::size_t{65536}}) {
            const auto original = misses_of(random, size, 248320 * 8 / 25 + 1, 0);
            double sort_us = 0, radix_us = 0;
            std::vector<double> a, b;
            for (int trial = 0; trial < 21; ++trial) {
                for (const bool radix : {false, true}) {
                    auto work         = original;
                    const auto start  = std::chrono::steady_clock::now();
                    if (radix) {
                        order.sort(work, 1024);
                    } else {
                        std::sort(work.begin(), work.end());
                    }
                    const double us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - start).count();
                    (radix ? b : a).push_back(us);
                }
            }
            std::sort(a.begin(), a.end());
            std::sort(b.begin(), b.end());
            sort_us  = a[a.size() / 2];
            radix_us = b[b.size() / 2];
            std::printf("miss order %6zu misses: std::sort %9.1f us, radix %9.1f us (median of 21)\n", size, sort_us, radix_us);
        }
        std::cout << "miss order tests passed\n";
    } catch (const std::exception& error) {
        std::cerr << "FAILED: " << error.what() << '\n';
        return 1;
    }
    return 0;
}
