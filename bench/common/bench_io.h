// File helpers shared by the benchmarks and measurement tools: strict number parsing, SHA-256, files that are
// published only when complete, output/input alias checks and a worker-thread runner. Header only, standard library
// only; no Engine types. (The writer lock, which needs OS headers, is bench_lock.h.)
#pragma once

#include <atomic>
#include <cctype>
#include <cerrno>
#include <charconv>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <ios>
#include <random>
#include <stdexcept>
#include <string>
#include <string_view>
#include <system_error>
#include <thread>
#include <vector>

namespace bench_io {

namespace fs = std::filesystem;

// An unsigned integer that fills `text` (no sign, space or trailing text), or std::invalid_argument naming `what`.
[[nodiscard]] inline std::uint64_t parse_u64(std::string_view text, std::string_view what) {
    std::uint64_t value = 0;
    const char* end     = text.data() + text.size();
    const auto result   = std::from_chars(text.data(), end, value);
    if (text.empty() || result.ec != std::errc{} || result.ptr != end) {
        throw std::invalid_argument(std::string(what) + " must be a whole number, got `" + std::string(text) + "`");
    }
    return value;
}

// A whole number of at least `minimum` (and at most `maximum`) that fills `text`.
[[nodiscard]] inline std::uint64_t parse_count(std::string_view text, std::string_view what, std::uint64_t minimum = 0,
                                               std::uint64_t maximum = UINT64_MAX) {
    const std::uint64_t value = parse_u64(text, what);
    if (value < minimum || value > maximum) {
        throw std::invalid_argument(std::string(what) + " must be in " + std::to_string(minimum) + ".." +
                                    std::to_string(maximum) + ", got " + std::string(text));
    }
    return value;
}

// 64-bit FNV-1a over a byte range, continued from `seed`.
[[nodiscard]] inline std::uint64_t fnv1a64(const void* data, std::size_t bytes,
                                           std::uint64_t seed = 14695981039346656037ULL) noexcept {
    const auto* p = static_cast<const unsigned char*>(data);
    for (std::size_t i = 0; i < bytes; ++i) {
        seed ^= p[i];
        seed *= 1099511628211ULL;
    }
    return seed;
}

// A CSV field: quoted, with its quotes doubled, when it holds a comma, a quote or a line break (RFC 4180).
[[nodiscard]] inline std::string csv_field(std::string_view text) {
    if (text.find_first_of(",\"\r\n") == std::string_view::npos) { return std::string(text); }
    std::string out = "\"";
    for (const char c : text) {
        if (c == '"') { out += '"'; }
        out += c;
    }
    return out + '"';
}

// SHA-256 of `data` as lowercase hex.
[[nodiscard]] inline std::string sha256_hex(std::string_view data) {
    static constexpr std::uint32_t k[64] = {
        0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5, 0xd807aa98,
        0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174, 0xe49b69c1, 0xefbe4786,
        0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da, 0x983e5152, 0xa831c66d, 0xb00327c8,
        0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967, 0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13,
        0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85, 0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819,
        0xd6990624, 0xf40e3585, 0x106aa070, 0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a,
        0x5b9cca4f, 0x682e6ff3, 0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7,
        0xc67178f2};
    std::uint32_t h[8] = {0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19};
    std::string message(data);
    const std::uint64_t bits = static_cast<std::uint64_t>(data.size()) * 8;
    message += static_cast<char>(0x80);
    while (message.size() % 64 != 56) { message += '\0'; }
    for (int shift = 56; shift >= 0; shift -= 8) { message += static_cast<char>((bits >> shift) & 0xff); }
    const auto rotr = [](std::uint32_t x, int n) { return (x >> n) | (x << (32 - n)); };
    for (std::size_t block = 0; block < message.size(); block += 64) {
        std::uint32_t w[64];
        for (int i = 0; i < 16; ++i) {
            const auto* p = reinterpret_cast<const unsigned char*>(message.data() + block + 4 * i);
            w[i]          = (std::uint32_t{p[0]} << 24) | (std::uint32_t{p[1]} << 16) | (std::uint32_t{p[2]} << 8) | p[3];
        }
        for (int i = 16; i < 64; ++i) {
            const std::uint32_t s0 = rotr(w[i - 15], 7) ^ rotr(w[i - 15], 18) ^ (w[i - 15] >> 3);
            const std::uint32_t s1 = rotr(w[i - 2], 17) ^ rotr(w[i - 2], 19) ^ (w[i - 2] >> 10);
            w[i]                   = w[i - 16] + s0 + w[i - 7] + s1;
        }
        std::uint32_t a = h[0], b = h[1], c = h[2], d = h[3], e = h[4], f = h[5], g = h[6], hh = h[7];
        for (int i = 0; i < 64; ++i) {
            const std::uint32_t s1    = rotr(e, 6) ^ rotr(e, 11) ^ rotr(e, 25);
            const std::uint32_t ch    = (e & f) ^ (~e & g);
            const std::uint32_t temp1 = hh + s1 + ch + k[i] + w[i];
            const std::uint32_t s0    = rotr(a, 2) ^ rotr(a, 13) ^ rotr(a, 22);
            const std::uint32_t maj   = (a & b) ^ (a & c) ^ (b & c);
            const std::uint32_t temp2 = s0 + maj;
            hh = g, g = f, f = e, e = d + temp1, d = c, c = b, b = a, a = temp1 + temp2;
        }
        h[0] += a, h[1] += b, h[2] += c, h[3] += d, h[4] += e, h[5] += f, h[6] += g, h[7] += hh;
    }
    std::string out;
    char digits[9];
    for (const std::uint32_t word : h) {
        std::snprintf(digits, sizeof digits, "%08x", static_cast<unsigned>(word));
        out += digits;
    }
    return out;
}

// True when the two paths name the same file, whether or not either exists yet (case folded on Windows).
[[nodiscard]] inline bool same_file(const fs::path& a, const fs::path& b) {
    std::error_code ec;
    if (fs::exists(a, ec) && fs::exists(b, ec)) {
        const bool same = fs::equivalent(a, b, ec);
        if (!ec) { return same; }
    }
    std::string left  = fs::weakly_canonical(a, ec).generic_string();
    std::string right = fs::weakly_canonical(b, ec).generic_string();
#if defined(_WIN32)
    for (std::string* s : {&left, &right}) {
        for (char& c : *s) { c = static_cast<char>(std::tolower(static_cast<unsigned char>(c))); }
    }
#endif
    return left == right;
}

// Throws unless `output` is a different file from every `inputs` entry that is not empty.
inline void refuse_alias(const fs::path& output, const std::vector<fs::path>& inputs, std::string_view what) {
    for (const fs::path& input : inputs) {
        if (!input.empty() && same_file(output, input)) {
            throw std::invalid_argument(std::string(what) + " " + output.string() + " is also an input (" +
                                        input.string() + ")");
        }
    }
}

// An output file that appears at its final path only when the whole content was written, flushed and closed
// without error: it is written to a uniquely named sibling and renamed over the target by commit(). A failure
// anywhere leaves the previous file untouched and removes the sibling.
class StagedOutput {
public:
    explicit StagedOutput(fs::path target, std::ios::openmode mode = std::ios::binary) : target_(std::move(target)) {
        // Unique per process and per call: two runs staging the same target never share a sibling.
        static const std::uint64_t process_key = (static_cast<std::uint64_t>(std::random_device{}()) << 32) ^ std::random_device{}();
        static std::atomic<std::uint64_t> counter{0};
        temporary_ = target_;
        temporary_ += ".tmp-" + std::to_string(process_key) + "-" + std::to_string(counter.fetch_add(1));
        stream_.open(temporary_, mode | std::ios::out | std::ios::trunc);
        if (!stream_) { throw std::runtime_error("cannot write " + target_.string()); }
    }
    StagedOutput(const StagedOutput&)            = delete;
    StagedOutput& operator=(const StagedOutput&) = delete;
    ~StagedOutput() {
        if (!committed_) {
            stream_.close();
            std::error_code ec;
            fs::remove(temporary_, ec);
        }
    }

    [[nodiscard]] std::ofstream& stream() noexcept { return stream_; }

    // Flushes and closes the file, checks every write, then renames it over the target.
    void commit() {
        stream_.flush();
        stream_.close();
        if (stream_.fail()) { throw std::runtime_error("cannot write " + target_.string() + " completely"); }
        fs::rename(temporary_, target_);
        committed_ = true;
    }

private:
    fs::path target_, temporary_;
    std::ofstream stream_;
    bool committed_ = false;
};

// Writes `bytes` to `path` as one staged file.
inline void write_file_atomic(const fs::path& path, const void* data, std::size_t bytes) {
    StagedOutput out(path);
    out.stream().write(static_cast<const char*>(data), static_cast<std::streamsize>(bytes));
    out.commit();
}

struct SpawnThread {
    template <class Worker>
    std::thread operator()(Worker& worker) const {
        return std::thread(worker);
    }
};

// Runs `worker` on `count` threads and returns when all have finished. If starting one of them throws, `cancel()` is
// called (to make the already running workers stop) and they are all joined before the exception leaves: a joinable
// thread destroyed by the unwind would call std::terminate instead. `spawn` creates a thread from the worker.
template <class Worker, class Cancel, class Spawn = SpawnThread>
void run_workers(unsigned count, Worker worker, Cancel cancel, Spawn spawn = {}) {
    std::vector<std::thread> threads;
    struct Joiner {
        std::vector<std::thread>& threads;
        ~Joiner() {
            for (std::thread& thread : threads) {
                if (thread.joinable()) { thread.join(); }
            }
        }
    } joiner{threads};
    try {
        for (unsigned i = 0; i < count; ++i) { threads.push_back(spawn(worker)); }
    } catch (...) {
        cancel();
        throw;
    }
}

} // namespace bench_io
