// NgramHash's reciprocal remainders (reciprocal_remainder: multiply-high plus one exact correction, the prime 2 by mask)
// against the 64-bit division: the remainder alone on every prime the real layers use and the extremes, at the
// boundaries and at random; then whole row ids against a division reference built from the hash's public multipliers,
// sizes and offsets (the specification's EOS rule), on random and EOS-closed histories, real and tiny shapes.
// (The Python fixture, infernix_qwen4_ngram_hash_test, checks row_ids against tools/flash_next/ngram.py.)

#include "models/qwen4/frontend/ngram_hash.h"

#include <cstdio>
#include <limits>
#include <optional>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

using namespace infernix::models::qwen4;

namespace {

int failures = 0;

void check(bool ok, const std::string& what) {
    if (!ok) {
        std::fprintf(stderr, "FAIL: %s\n", what.c_str());
        ++failures;
    }
}

// Row ids with the plain 64-bit division, from the hash's public parameters.
std::vector<std::uint32_t> division_ids(const NgramHash& hash, const NgramConfig& config,
                                        const std::vector<std::int32_t>& history, std::size_t count) {
    const std::size_t n_ctx = config.ngram_size;
    std::vector<std::uint32_t> ids;
    for (std::size_t p = history.size() - count; p < history.size(); ++p) {
        bool closed = false;
        std::vector<std::uint64_t> context(n_ctx);
        for (std::size_t s = 0; s < n_ctx; ++s) {
            if (s > 0 && history[p - s] == config.eos_token_id) { closed = true; }
            context[s] = static_cast<std::uint64_t>(closed ? config.eos_token_id : history[p - s]);
        }
        std::uint64_t mixed = context[0] * hash.multipliers()[0];
        for (std::size_t n = 2; n <= n_ctx; ++n) {
            mixed ^= context[n - 1] * hash.multipliers()[n - 1];
            const std::size_t base = (n - 2) * config.heads_per_ngram;
            for (std::size_t j = base; j < base + config.heads_per_ngram; ++j) {
                ids.push_back(static_cast<std::uint32_t>(mixed % hash.sizes()[j] + hash.offsets()[j]));
            }
        }
    }
    return ids;
}

} // namespace

int main() {
    std::mt19937_64 random(48);
    std::uint64_t compared = 0;
    const std::uint64_t max = std::numeric_limits<std::uint64_t>::max();

    // 1. The remainder alone: every prime the real layers use plus the extremes, on boundaries and random values.
    {
        std::vector<std::uint64_t> primes{2, 3, 5, 7, 10007, 4294967291ULL, 4294967279ULL, 2147483647ULL, 65521};
        for (std::uint32_t layer = 0; layer < 4; ++layer) {
            NgramConfig c{.vocab_size = 248320, .eos_token_id = 151645, .ngram_size = 3, .heads_per_ngram = 8,
                          .ngram_vocab_size_base = 20'000'000, .make_ngram_vocab_size_divisible_by = 128, .seed = 1234};
            const NgramHash hash(c, layer); // sizes() refers into it
            for (const auto p : hash.sizes()) { primes.push_back(p); }
        }
        for (const std::uint64_t d : primes) {
            const std::uint64_t m = d == 2 ? 0 : max / d;
            std::vector<std::uint64_t> values{0, 1, 2, d - 1, d, d + 1, 2 * d - 1, 2 * d, max, max - 1, max - d, max - d + 1,
                                              max / d * d, max / d * d - 1, max / d * d + 1, 1ULL << 63, (1ULL << 63) - 1,
                                              (1ULL << 63) + 1, 1ULL << 32, (1ULL << 32) - 1};
            for (std::uint64_t k = 1; k < 4096; k += 1 + k / 8) {
                values.push_back(k * d - 1);
                values.push_back(k * d);
                values.push_back(k * d + 1);
            }
            for (int i = 0; i < 20000; ++i) { values.push_back(random()); }
            for (int i = 0; i < 2000; ++i) { values.push_back(max - random() % (d * 4)); } // the extreme products
            for (const std::uint64_t x : values) {
                check(reciprocal_remainder(x, d, m) == x % d, "remainder of " + std::to_string(x) + " by " + std::to_string(d));
                ++compared;
            }
        }
    }

    // 2. Whole row ids against the division reference: random and EOS-closed histories, real and tiny shapes.
    const NgramConfig shapes[] = {
        {.vocab_size = 248320, .eos_token_id = 151645, .ngram_size = 3, .heads_per_ngram = 8, .ngram_vocab_size_base = 20'000'000,
         .make_ngram_vocab_size_divisible_by = 128, .seed = 1234},
        {.vocab_size = 248320, .eos_token_id = 151645, .ngram_size = 4, .heads_per_ngram = 3, .ngram_vocab_size_base = 1'000'003,
         .make_ngram_vocab_size_divisible_by = 8, .seed = 99},
        {.vocab_size = 7, .eos_token_id = 3, .ngram_size = 2, .heads_per_ngram = 5, .ngram_vocab_size_base = 2,
         .make_ngram_vocab_size_divisible_by = 1, .seed = 5}, // the prime 2
        {.vocab_size = 2, .eos_token_id = 1, .ngram_size = 5, .heads_per_ngram = 1, .ngram_vocab_size_base = 3,
         .make_ngram_vocab_size_divisible_by = 3, .seed = 1},
        {.vocab_size = 1000000, .eos_token_id = 0, .ngram_size = 2, .heads_per_ngram = 1, .ngram_vocab_size_base = 4294967200ULL,
         .make_ngram_vocab_size_divisible_by = 1, .seed = 7}, // primes near 2^32
    };
    for (std::size_t si = 0; si < std::size(shapes); ++si) {
        const NgramConfig& config = shapes[si];
        const std::string name    = "shape " + std::to_string(si);
        for (std::uint32_t layer = 0; layer < 3; ++layer) {
            std::optional<NgramHash> built;
            try { built.emplace(config, layer); } catch (const std::invalid_argument&) { continue; } // table past u32 rows
            const NgramHash& hash     = *built;
            const std::size_t context = config.ngram_size - 1;
            for (int trial = 0; trial < 40; ++trial) {
                const std::size_t count = 1 + random() % 200;
                std::vector<std::int32_t> history(context + count);
                const std::uint32_t eos_percent = trial % 4 == 0 ? 0 : trial % 4 == 1 ? 5 : trial % 4 == 2 ? 40 : 100;
                for (auto& t : history) {
                    t = random() % 100 < eos_percent ? config.eos_token_id : static_cast<std::int32_t>(random() % config.vocab_size);
                }
                if (trial == 3) {
                    for (auto& t : history) { t = static_cast<std::int32_t>(config.vocab_size - 1); }
                }
                std::vector<std::uint32_t> ids(count * hash.heads());
                hash.row_ids(history, count, ids.data());
                check(ids == division_ids(hash, config, history, count), name + ": row ids differ from the division");
                compared += ids.size();
            }
            // EOS at every single position of one window, all else random.
            for (std::size_t pos = 0; pos < context + 6; ++pos) {
                std::vector<std::int32_t> history(context + 6);
                for (auto& t : history) { t = static_cast<std::int32_t>(random() % config.vocab_size); }
                history[pos] = config.eos_token_id;
                std::vector<std::uint32_t> ids(6 * hash.heads());
                hash.row_ids(history, 6, ids.data());
                check(ids == division_ids(hash, config, history, 6), name + ": EOS position " + std::to_string(pos));
                compared += ids.size();
            }
        }
    }
    std::printf("%llu remainders and ids compared, %d failures\n", static_cast<unsigned long long>(compared), failures);
    std::printf(failures == 0 ? "ngram hash remainder checks passed\n" : "FAIL: %d checks failed\n", failures);
    return failures == 0 ? 0 : 1;
}
