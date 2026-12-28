#include "models/digest.h"

#include "core/scoped_threads.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <limits>
#include <mutex>
#include <stdexcept>
#include <thread>

#if defined(_M_X64) || defined(__x86_64__)
#    define INFERNIX_SHA_INSTRUCTIONS 1
#    include <immintrin.h>
#    ifdef _MSC_VER
#        include <intrin.h>
#        define INFERNIX_SHA_TARGET
#    else
#        include <cpuid.h>
#        define INFERNIX_SHA_TARGET __attribute__((target("sha,sse4.1,ssse3")))
#    endif
#endif

namespace infernix::models {
namespace {

alignas(16) constexpr std::array<std::uint32_t, 64> kRound{
    0x428a2f98U, 0x71374491U, 0xb5c0fbcfU, 0xe9b5dba5U, 0x3956c25bU, 0x59f111f1U, 0x923f82a4U,
    0xab1c5ed5U, 0xd807aa98U, 0x12835b01U, 0x243185beU, 0x550c7dc3U, 0x72be5d74U, 0x80deb1feU,
    0x9bdc06a7U, 0xc19bf174U, 0xe49b69c1U, 0xefbe4786U, 0x0fc19dc6U, 0x240ca1ccU, 0x2de92c6fU,
    0x4a7484aaU, 0x5cb0a9dcU, 0x76f988daU, 0x983e5152U, 0xa831c66dU, 0xb00327c8U, 0xbf597fc7U,
    0xc6e00bf3U, 0xd5a79147U, 0x06ca6351U, 0x14292967U, 0x27b70a85U, 0x2e1b2138U, 0x4d2c6dfcU,
    0x53380d13U, 0x650a7354U, 0x766a0abbU, 0x81c2c92eU, 0x92722c85U, 0xa2bfe8a1U, 0xa81a664bU,
    0xc24b8b70U, 0xc76c51a3U, 0xd192e819U, 0xd6990624U, 0xf40e3585U, 0x106aa070U, 0x19a4c116U,
    0x1e376c08U, 0x2748774cU, 0x34b0bcb5U, 0x391c0cb3U, 0x4ed8aa4aU, 0x5b9cca4fU, 0x682e6ff3U,
    0x748f82eeU, 0x78a5636fU, 0x84c87814U, 0x8cc70208U, 0x90befffaU, 0xa4506cebU, 0xbef9a3f7U,
    0xc67178f2U,
};

std::uint32_t load_be32(const std::uint8_t* bytes) {
    return (static_cast<std::uint32_t>(bytes[0]) << 24U) |
           (static_cast<std::uint32_t>(bytes[1]) << 16U) |
           (static_cast<std::uint32_t>(bytes[2]) << 8U) | static_cast<std::uint32_t>(bytes[3]);
}

void store_be32(std::uint32_t value, std::uint8_t* bytes) {
    bytes[0] = static_cast<std::uint8_t>(value >> 24U);
    bytes[1] = static_cast<std::uint8_t>(value >> 16U);
    bytes[2] = static_cast<std::uint8_t>(value >> 8U);
    bytes[3] = static_cast<std::uint8_t>(value);
}

void process_block(std::array<std::uint32_t, 8>& state, const std::uint8_t* block) {
    std::array<std::uint32_t, 64> words{};
    for (std::size_t i = 0; i < 16; ++i) { words[i] = load_be32(block + 4 * i); }
    for (std::size_t i = 16; i < words.size(); ++i) {
        const std::uint32_t s0 =
            std::rotr(words[i - 15], 7) ^ std::rotr(words[i - 15], 18) ^ (words[i - 15] >> 3U);
        const std::uint32_t s1 =
            std::rotr(words[i - 2], 17) ^ std::rotr(words[i - 2], 19) ^ (words[i - 2] >> 10U);
        words[i] = words[i - 16] + s0 + words[i - 7] + s1;
    }

    std::uint32_t a = state[0];
    std::uint32_t b = state[1];
    std::uint32_t c = state[2];
    std::uint32_t d = state[3];
    std::uint32_t e = state[4];
    std::uint32_t f = state[5];
    std::uint32_t g = state[6];
    std::uint32_t h = state[7];
    for (std::size_t i = 0; i < words.size(); ++i) {
        const std::uint32_t sum1     = std::rotr(e, 6) ^ std::rotr(e, 11) ^ std::rotr(e, 25);
        const std::uint32_t choose   = (e & f) ^ (~e & g);
        const std::uint32_t t1       = h + sum1 + choose + kRound[i] + words[i];
        const std::uint32_t sum0     = std::rotr(a, 2) ^ std::rotr(a, 13) ^ std::rotr(a, 22);
        const std::uint32_t majority = (a & b) ^ (a & c) ^ (b & c);
        const std::uint32_t t2       = sum0 + majority;
        h                            = g;
        g                            = f;
        f                            = e;
        e                            = d + t1;
        d                            = c;
        c                            = b;
        b                            = a;
        a                            = t1 + t2;
    }
    state[0] += a;
    state[1] += b;
    state[2] += c;
    state[3] += d;
    state[4] += e;
    state[5] += f;
    state[6] += g;
    state[7] += h;
}

#ifdef INFERNIX_SHA_INSTRUCTIONS
bool has_sha_instructions() noexcept {
#    ifdef _MSC_VER
    int r[4];
    __cpuid(r, 0);
    if (r[0] < 7) { return false; }
    __cpuid(r, 1);
    const bool sse = (r[2] & (1 << 9)) != 0 && (r[2] & (1 << 19)) != 0; // SSSE3, SSE4.1
    __cpuidex(r, 7, 0);
    return sse && (r[1] & (1 << 29)) != 0;
#    else
    unsigned a = 0, b = 0, c = 0, d = 0;
    if (__get_cpuid_max(0, nullptr) < 7) { return false; }
    __cpuid(1, a, b, c, d);
    const bool sse = (c & (1U << 9)) != 0 && (c & (1U << 19)) != 0;
    __cpuid_count(7, 0, a, b, c, d);
    return sse && (b & (1U << 29)) != 0;
#    endif
}

// The same rounds, four at a time: about 2 GB/s on a core where the plain ones do some 0.3.
INFERNIX_SHA_TARGET void process_blocks_sha(std::array<std::uint32_t, 8>& state, const std::uint8_t* block, std::size_t blocks) {
    const __m128i big_endian = _mm_set_epi64x(0x0c0d0e0f08090a0bLL, 0x0405060700010203LL);
    // The instructions take the state as ABEF and CDGH.
    __m128i cdab = _mm_shuffle_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(state.data())), 0xB1);
    __m128i efgh = _mm_shuffle_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(state.data() + 4)), 0x1B);
    __m128i abef = _mm_alignr_epi8(cdab, efgh, 8);
    __m128i cdgh = _mm_blend_epi16(efgh, cdab, 0xF0);
    for (; blocks != 0; --blocks, block += 64) {
        const __m128i before_abef = abef, before_cdgh = cdgh;
        __m128i w[4];
        for (int i = 0; i < 4; ++i) {
            w[i] = _mm_shuffle_epi8(_mm_loadu_si128(reinterpret_cast<const __m128i*>(block + 16 * i)), big_endian);
        }
        for (int r = 0; r < 16; ++r) {
            __m128i& next = w[r & 3]; // the words of four groups ago, and from r = 4 on their successors
            if (r >= 4) {
                const __m128i sum = _mm_add_epi32(_mm_sha256msg1_epu32(next, w[(r + 1) & 3]), _mm_alignr_epi8(w[(r + 3) & 3], w[(r + 2) & 3], 4));
                next              = _mm_sha256msg2_epu32(sum, w[(r + 3) & 3]);
            }
            const __m128i words = _mm_add_epi32(next, _mm_load_si128(reinterpret_cast<const __m128i*>(kRound.data() + 4 * r)));
            cdgh                = _mm_sha256rnds2_epu32(cdgh, abef, words);
            abef                = _mm_sha256rnds2_epu32(abef, cdgh, _mm_shuffle_epi32(words, 0x0E));
        }
        abef = _mm_add_epi32(abef, before_abef);
        cdgh = _mm_add_epi32(cdgh, before_cdgh);
    }
    const __m128i feba = _mm_shuffle_epi32(abef, 0x1B), dchg = _mm_shuffle_epi32(cdgh, 0xB1);
    _mm_storeu_si128(reinterpret_cast<__m128i*>(state.data()), _mm_blend_epi16(feba, dchg, 0xF0));
    _mm_storeu_si128(reinterpret_cast<__m128i*>(state.data() + 4), _mm_alignr_epi8(dchg, feba, 8));
}
#endif

std::atomic<bool> g_plain{false}; // testing::sha256_plain_rounds

void process_blocks(std::array<std::uint32_t, 8>& state, const std::uint8_t* block, std::size_t blocks) {
#ifdef INFERNIX_SHA_INSTRUCTIONS
    static const bool instructions = has_sha_instructions();
    if (instructions && !g_plain.load(std::memory_order_relaxed)) {
        process_blocks_sha(state, block, blocks);
        return;
    }
#endif
    for (; blocks != 0; --blocks, block += 64) { process_block(state, block); }
}

} // namespace

namespace testing {
void sha256_plain_rounds(bool plain) noexcept { g_plain.store(plain, std::memory_order_relaxed); }
} // namespace testing

Sha256Digest sha256(std::span<const std::uint8_t> input) { return sha256(input, {}); }

Sha256Digest sha256(std::span<const std::uint8_t> input, const std::function<void()>& checkpoint) {
    if (input.size() > std::numeric_limits<std::uint64_t>::max() / 8ULL) {
        throw std::invalid_argument("payload is too large to fingerprint");
    }
    std::array<std::uint32_t, 8> state{0x6a09e667U, 0xbb67ae85U, 0x3c6ef372U, 0xa54ff53aU,
                                       0x510e527fU, 0x9b05688cU, 0x1f83d9abU, 0x5be0cd19U};
    std::size_t offset = 0;
    while (input.size() - offset >= 64) {
        if (checkpoint) { checkpoint(); } // every MiB
        const std::size_t blocks = std::min<std::size_t>((input.size() - offset) / 64, (1ULL << 20) / 64);
        process_blocks(state, input.data() + offset, blocks);
        offset += blocks * 64;
    }

    std::array<std::uint8_t, 128> tail{};
    const std::size_t remaining = input.size() - offset;
    std::copy_n(input.data() + offset, remaining, tail.data());
    tail[remaining]             = 0x80U;
    const std::size_t tail_size = remaining < 56 ? 64 : 128;
    const std::uint64_t bits    = static_cast<std::uint64_t>(input.size()) * 8ULL;
    for (std::size_t i = 0; i < 8; ++i) {
        tail[tail_size - 1 - i] = static_cast<std::uint8_t>(bits >> (8U * i));
    }
    process_blocks(state, tail.data(), tail_size / 64);

    Sha256Digest digest{};
    for (std::size_t i = 0; i < state.size(); ++i) { store_be32(state[i], digest.data() + 4 * i); }
    return digest;
}

Sha256Digest sha256(std::string_view input) {
    return sha256(std::span<const std::uint8_t>(reinterpret_cast<const std::uint8_t*>(input.data()),
                                                input.size()));
}

std::vector<Sha256Digest> sha256_each(std::span<const std::span<const std::uint8_t>> inputs, const std::function<void()>& checkpoint) {
    std::vector<Sha256Digest> out(inputs.size());
    std::size_t bytes = 0;
    for (const auto& input : inputs) { bytes += input.size(); }
    // A thread takes about 0.1 ms to start and hashes some 200 KB in that time.
    constexpr std::size_t kSharedBytes = 4ULL << 20;
    const std::size_t workers = bytes < kSharedBytes ? 1 : std::min<std::size_t>({inputs.size(), 4, std::max(1U, std::thread::hardware_concurrency() / 4U)});
    std::atomic<std::size_t> next{0};
    std::mutex mutex;
    std::exception_ptr failure;
    const auto work = [&] {
        try {
            for (std::size_t i = next.fetch_add(1); i < inputs.size(); i = next.fetch_add(1)) { out[i] = sha256(inputs[i], checkpoint); }
        } catch (...) {
            next.store(inputs.size()); // the others end after the one they are at
            const std::lock_guard lock(mutex);
            if (!failure) { failure = std::current_exception(); }
        }
    };
    {
        ScopedThreads others;
        try {
            for (std::size_t i = 1; i < workers; ++i) { others.start(work); }
        } catch (const std::system_error&) {} // no thread to be had: this one does it all
        work();
    }
    if (failure) { std::rethrow_exception(failure); }
    return out;
}

std::string sha256_hex(const Sha256Digest& digest) {
    constexpr char hex[] = "0123456789abcdef";
    std::string result(digest.size() * 2, '\0');
    for (std::size_t i = 0; i < digest.size(); ++i) {
        result[2 * i]     = hex[digest[i] >> 4U];
        result[2 * i + 1] = hex[digest[i] & 0x0fU];
    }
    return result;
}

} // namespace infernix::models
