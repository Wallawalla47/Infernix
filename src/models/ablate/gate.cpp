#include "models/ablate/gate.h"

#include "core/content_hash.h"
#include "runtime/prefix_cache/block_hash.h"

#include <cmath>
#include <cstring>
#include <iterator>

namespace infernix::models::ablate {

double gate_score(const Gate& gate, const std::uint16_t* rows, std::uint32_t hidden) noexcept {
    double score = 0.0;
    for (std::size_t i = 0; i < gate.layers.size(); ++i) {
        const float* d         = gate.direction.data() + i * hidden;
        const std::uint16_t* x = rows + i * hidden;
        double dot             = 0.0;
        for (std::uint32_t h = 0; h < hidden; ++h) {
            const std::uint32_t bits = std::uint32_t{x[h]} << 16U;
            float v                  = 0.0F;
            std::memcpy(&v, &bits, sizeof(v));
            dot += static_cast<double>(d[h]) * static_cast<double>(v);
        }
        score += gate.weights[i] * dot;
    }
    return score;
}

std::uint64_t cut_extra(std::uint64_t extra) noexcept {
    std::uint64_t z = extra ^ 0x6375742d67617465ULL; // "cut-gate"
    z = (z ^ (z >> 30U)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27U)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31U);
}

std::vector<std::uint64_t> cut_extras(std::vector<std::uint64_t> extras, std::size_t tokens) {
    extras.resize(tokens / runtime::prefix_cache::kBlockTokens, 0U);
    for (std::uint64_t& e : extras) { e = cut_extra(e); }
    return extras;
}

std::optional<double> GateTable::find(std::uint64_t key) {
    const auto it = map_.find(key);
    if (it == map_.end()) { return std::nullopt; }
    order_.splice(order_.end(), order_, it->second.order);
    return it->second.score;
}

void GateTable::put(std::uint64_t key, double score) {
    if (const auto it = map_.find(key); it != map_.end()) {
        it->second.score = score; // the same prompt through the same turn: the same value
        order_.splice(order_.end(), order_, it->second.order);
        return;
    }
    order_.push_back(key);
    try {
        map_.emplace(key, Entry{score, std::prev(order_.end())});
    } catch (...) {
        order_.pop_back();
        throw;
    }
    if (order_.size() > kEntries) {
        map_.erase(order_.front());
        order_.pop_front();
    }
}

std::uint64_t gate_digest(const Gate& gate) {
    std::vector<std::byte> bytes;
    const auto append = [&bytes](const void* data, std::size_t size) {
        const auto* first = static_cast<const std::byte*>(data);
        bytes.insert(bytes.end(), first, first + size);
    };
    append(gate.layers.data(), gate.layers.size() * sizeof(gate.layers[0]));
    append(gate.weights.data(), gate.weights.size() * sizeof(gate.weights[0]));
    append(gate.direction.data(), gate.direction.size() * sizeof(gate.direction[0]));
    return content_hash(bytes.data(), bytes.size());
}

std::vector<std::byte> save_gate_scores(const Gate& gate, const GateTable& table) {
    std::vector<std::byte> out;
    if (table.size() == 0) { return out; }
    const auto append = [&out](const auto& value) {
        const auto* bytes = reinterpret_cast<const std::byte*>(&value);
        out.insert(out.end(), bytes, bytes + sizeof(value));
    };
    append(gate_digest(gate));
    append(static_cast<std::uint64_t>(table.size()));
    table.for_each([&](std::uint64_t key, double score) {
        append(key);
        append(score);
    });
    return out;
}

std::size_t load_gate_scores(const Gate& gate, std::span<const std::byte> bytes, GateTable& table) noexcept {
    constexpr std::size_t kHead  = 2 * sizeof(std::uint64_t);
    constexpr std::size_t kEntry = 2 * sizeof(std::uint64_t);
    if (bytes.size() < kHead || (bytes.size() - kHead) % kEntry != 0) { return 0; }
    std::uint64_t digest = 0, count = 0;
    std::memcpy(&digest, bytes.data(), sizeof(digest));
    std::memcpy(&count, bytes.data() + sizeof(digest), sizeof(count));
    std::size_t taken = 0;
    try {
        if (digest != gate_digest(gate) || count != (bytes.size() - kHead) / kEntry || count > GateTable::kEntries) {
            return 0;
        }
        for (std::uint64_t i = 0; i < count; ++i) {
            std::uint64_t key = 0;
            double score      = 0.0;
            std::memcpy(&key, bytes.data() + kHead + i * kEntry, sizeof(key));
            std::memcpy(&score, bytes.data() + kHead + i * kEntry + sizeof(key), sizeof(score));
            if (std::isfinite(score)) {
                table.put(key, score);
                ++taken;
            }
        }
    } catch (...) {} // no memory for a table entry: the turns are probed again
    return taken;
}

} // namespace infernix::models::ablate
