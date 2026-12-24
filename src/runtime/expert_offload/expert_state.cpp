#include "runtime/expert_offload/expert_state.h"

#include "core/temporary_sibling.h"

#include <array>
#include <cstdint>
#include <fstream>
#include <optional>
#include <stdexcept>
#include <string>
#include <system_error>
#include <utility>
#include <vector>

namespace infernix::runtime::expert_offload::expert_cache {
namespace {

// Layout (version 1): magic, version, identity length and bytes, key count, counts[keys], ranked
// count, ranked keys, then the magic again as a footer.
constexpr std::array<char, 8> kMagic = {'N', 'I', 'N', 'F', 'Q', '4', 'E', 'S'};
constexpr std::uint32_t kVersion     = 1;

template <class T>
void put(std::ofstream& out, const T& value) {
    out.write(reinterpret_cast<const char*>(&value), sizeof(T));
}

template <class T>
bool get(std::ifstream& in, T& value) {
    in.read(reinterpret_cast<char*>(&value), sizeof(T));
    return static_cast<bool>(in);
}

} // namespace

std::string save_expert_state(const std::filesystem::path& path, std::string_view identity,
                              const SavedState& state) {
    std::optional<TemporarySibling> temporary;
    try {
        temporary.emplace(path);
    } catch (const std::exception& error) {
        return error.what();
    }
    {
        std::ofstream out(temporary->path(), std::ios::binary | std::ios::trunc);
        if (!out) { return "cannot open " + temporary->path().string(); }
        out.write(kMagic.data(), kMagic.size());
        put(out, kVersion);
        put(out, static_cast<std::uint32_t>(identity.size()));
        out.write(identity.data(), static_cast<std::streamsize>(identity.size()));
        put(out, static_cast<std::uint32_t>(state.counts.size()));
        out.write(reinterpret_cast<const char*>(state.counts.data()),
                  static_cast<std::streamsize>(state.counts.size() * sizeof(std::uint32_t)));
        put(out, static_cast<std::uint32_t>(state.ranked.size()));
        out.write(reinterpret_cast<const char*>(state.ranked.data()),
                  static_cast<std::streamsize>(state.ranked.size() * sizeof(std::uint32_t)));
        out.write(kMagic.data(), kMagic.size());
        out.close(); // the final flush happens here: its error must be seen before the file replaces the good one
        if (!out) { return "writing " + temporary->path().string() + " failed"; }
    }
    std::error_code error;
    if (!temporary->publish(error)) { return "cannot replace " + path.string() + path_length_note(path); }
    return {};
}

ExpertStateLoad load_expert_state(const std::filesystem::path& path, std::string_view identity, std::uint32_t keys) {
    ExpertStateLoad out;
    std::ifstream in(path, std::ios::binary);
    if (!in) {
        out.message = "no saved expert state at " + path.string() + " yet";
        return out;
    }
    std::array<char, 8> magic{};
    std::uint32_t version = 0, identity_bytes = 0, count_keys = 0, ranked = 0;
    in.read(magic.data(), magic.size());
    if (!in || magic != kMagic || !get(in, version) || version != kVersion) {
        out.message = "not an expert state file of this version";
        return out;
    }
    if (!get(in, identity_bytes) || identity_bytes > (1U << 16)) {
        out.message = "the expert state file is damaged";
        return out;
    }
    std::string saved(identity_bytes, '\0');
    in.read(saved.data(), identity_bytes);
    if (!in || saved != identity) {
        out.message = "the saved expert state belongs to another artifact";
        return out;
    }
    if (!get(in, count_keys) || count_keys != keys) {
        out.message = "the saved expert state has another expert count";
        return out;
    }
    SavedState state;
    state.counts.resize(keys);
    in.read(reinterpret_cast<char*>(state.counts.data()), static_cast<std::streamsize>(keys * sizeof(std::uint32_t)));
    if (!in || !get(in, ranked) || ranked > keys) {
        out.message = "the expert state file is damaged";
        return out;
    }
    state.ranked.resize(ranked);
    in.read(reinterpret_cast<char*>(state.ranked.data()), static_cast<std::streamsize>(ranked * sizeof(std::uint32_t)));
    in.read(magic.data(), magic.size());
    if (!in || magic != kMagic) {
        out.message = "the expert state file is truncated";
        return out;
    }
    std::vector<bool> seen(keys, false);
    for (const std::uint32_t key : state.ranked) {
        if (key >= keys || seen[key]) {
            out.message = "the expert state file is damaged";
            return out;
        }
        seen[key] = true;
    }
    out.state = std::move(state);
    return out;
}

SavedState calibrated_order_state(std::uint32_t layers, std::uint32_t experts,
                                  const std::function<std::uint32_t(std::uint32_t, std::uint32_t)>& expert_at) {
    SavedState out;
    out.counts.assign(static_cast<std::size_t>(layers) * experts, 0);
    out.ranked.resize(out.counts.size());
    for (std::uint32_t layer = 0; layer < layers; ++layer) {
        for (std::uint32_t rank = 0; rank < experts; ++rank) {
            const std::uint32_t expert = expert_at(layer, rank);
            const std::size_t key      = static_cast<std::size_t>(layer) * experts + expert;
            if (expert >= experts || out.counts[key] != 0) {
                throw std::invalid_argument("calibrated expert order: layer " + std::to_string(layer) +
                                            " is not a permutation of its experts");
            }
            out.counts[key] = experts - rank;
            out.ranked[static_cast<std::size_t>(rank) * layers + layer] = static_cast<std::uint32_t>(key);
        }
    }
    return out;
}

void continue_ranking(SavedState& seed, const std::vector<std::uint32_t>& fill_order) {
    if (seed.ranked.size() < fill_order.size()) { seed.ranked = fill_order; }
}

WarmStartSeed choose_warm_start(const std::filesystem::path& path, std::string_view identity, std::uint32_t keys,
                                bool seed, const SavedState* calibrated) {
    WarmStartSeed out;
    if (!path.empty()) {
        ExpertStateLoad load = load_expert_state(path, identity, keys);
        if (load.state) {
            out.source = WarmStartSource::Saved;
            out.state  = std::move(load.state);
            return out;
        }
        out.message = std::move(load.message);
    }
    if (seed && calibrated != nullptr && calibrated->counts.size() == keys) {
        out.source = WarmStartSource::Calibrated;
        out.state  = *calibrated;
    }
    return out;
}

} // namespace infernix::runtime::expert_offload::expert_cache
