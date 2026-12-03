#include "models/qwen3_5/frontend/call_framing_table.h"

#include <algorithm>
#include <string_view>

namespace infernix::models::qwen3_5::frontend {
namespace {
using Phase = CallFraming::Phase;

// The reader's side of a table reading: the answers that are not about names come with the key, and a decision on
// names ends the reading (the token is uncertain).
struct Probe {
    const CallFramingTable::Key& key;
    bool decided = false;

    [[nodiscard]] bool next_call() const noexcept { return key.parallel; }
    bool function(std::string&) noexcept {
        decided = true;
        return false;
    }
    [[nodiscard]] bool defers() const noexcept { return key.declared; }
    bool takes(const std::string&) noexcept {
        decided = true;
        return false;
    }
    bool parameter(std::string&) noexcept {
        decided = true;
        return false;
    }
    [[nodiscard]] bool json_value() const noexcept { return key.json; }
    void value_text(std::string_view) const noexcept {}
    void json_text(char) const noexcept {}
    void json_depth(int) const noexcept {}
    // The companion leaves a JSON value's validity to the grammar's matcher (the decoder checks it too).
    [[nodiscard]] bool json_end() const noexcept { return true; }
    void value_end(bool) const noexcept {}
    void call_end() const noexcept {}
};

// Which tokens an entry lists (the class comment's universes).
enum class Family : std::uint8_t { Value, Json, Name, Literal };

Family family(const CallFraming::Key& key) noexcept {
    if (key.phase == Phase::Value) { return key.json ? Family::Json : Family::Value; }
    // The call's closing lines that more text follows continue the raw value.
    if (key.phase == Phase::Opener && key.closing) { return Family::Value; }
    if (key.phase == Phase::FunctionName || key.phase == Phase::ParameterName) { return Family::Name; }
    return Family::Literal;
}
} // namespace

CallFramingTable::CallFramingTable(std::shared_ptr<const std::vector<std::string>> vocabulary,
                                   std::int32_t tool_call)
    : vocabulary_(std::move(vocabulary)), tool_call_(tool_call), first_byte_(256) {
    const std::vector<std::string>& vocab = *vocabulary_;
    for (std::size_t id = 0; id < vocab.size(); ++id) {
        const auto token = static_cast<std::int32_t>(id);
        if (token == tool_call_) { continue; }
        const std::string_view bytes = vocab[id];
        if (bytes.empty()) {
            empty_.push_back(token);
            continue;
        }
        longest_ = std::max(longest_, static_cast<int>(bytes.size()));
        if (bytes.find('>') != std::string_view::npos) { value_ends_.push_back(token); }
        if (bytes.find_first_of("}]\n") != std::string_view::npos) { json_ends_.push_back(token); }
        if (bytes.find_first_of("<>\r\n") != std::string_view::npos) { name_ends_.push_back(token); }
        first_byte_[static_cast<unsigned char>(bytes.front())].push_back(token);
    }
}

// A token lowers a JSON value's depth by at most its length, so from the longest token's length on, no token reaches
// below zero or a line break at zero.
CallFramingTable::Key CallFramingTable::normalized(Key key) const noexcept {
    key.framing.depth = std::min(key.framing.depth, longest_);
    return key;
}

std::size_t CallFramingTable::KeyHash::operator()(const Key& key) const noexcept {
    const CallFraming::Key& framing = key.framing;
    const std::size_t flags = (framing.called ? 1U : 0U) | (framing.closing ? 2U : 0U) | (framing.deferred ? 4U : 0U) |
                              (framing.json ? 8U : 0U) | (framing.quoted ? 16U : 0U) | (framing.escaped ? 32U : 0U) |
                              (key.parallel ? 64U : 0U) | (key.declared ? 128U : 0U) | (key.json ? 256U : 0U);
    std::size_t hash = static_cast<std::size_t>(framing.phase);
    hash             = hash * 64 + framing.matched;
    hash             = hash * 16 + framing.held;
    hash             = hash * 512 + flags;
    return hash * 1000003U ^ static_cast<std::size_t>(framing.depth);
}

const CallFramingTable::Entry& CallFramingTable::entry(const Key& key) const {
    const std::lock_guard lock(mutex_);
    auto found = entries_.find(key);
    if (found == entries_.end()) { found = entries_.emplace(key, make(key)).first; }
    return found->second;
}

CallFramingTable::Reading CallFramingTable::read(const Key& key, std::string_view bytes) {
    Probe probe{key};
    CallFraming framing = CallFraming::at(key.framing);
    for (const char byte : bytes) {
        framing.step(byte, false, probe);
        if (probe.decided) { return Reading::Uncertain; }
        if (framing.invalid()) { return Reading::Refused; }
    }
    return Reading::Allowed;
}

CallFramingTable::Entry CallFramingTable::make(const Key& key) const {
    Entry entry;
    std::vector<std::int32_t> literal;
    const std::vector<std::int32_t>* universe = &literal;
    switch (family(key.framing)) {
    case Family::Value: universe = &value_ends_; break;
    case Family::Json: universe = &json_ends_; break;
    case Family::Name: universe = &name_ends_; break;
    case Family::Literal:
        entry.allowed_list = true;
        for (std::size_t byte = 0; byte < first_byte_.size(); ++byte) {
            const char first = static_cast<char>(byte);
            if (first_byte_[byte].empty() || read(key, std::string_view(&first, 1)) == Reading::Refused) { continue; }
            literal.insert(literal.end(), first_byte_[byte].begin(), first_byte_[byte].end());
        }
        break;
    }
    for (const std::int32_t token : *universe) {
        const Reading reading = read(key, (*vocabulary_)[static_cast<std::size_t>(token)]);
        if (reading == Reading::Uncertain) {
            entry.uncertain.push_back(token);
        } else if ((reading == Reading::Allowed) == entry.allowed_list) {
            entry.tokens.push_back(token);
        }
    }
    std::sort(entry.tokens.begin(), entry.tokens.end());
    std::sort(entry.uncertain.begin(), entry.uncertain.end());
    return entry;
}

} // namespace infernix::models::qwen3_5::frontend
