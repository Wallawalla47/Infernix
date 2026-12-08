#include "models/qwen3_5/frontend/call_framing_table.h"

#include <algorithm>
#include <stdexcept>
#include <string_view>

namespace infernix::models::qwen3_5::frontend {
namespace {
using Phase = CallFraming::Phase;

// The reader's side of a table reading: the companion's answers that do not depend on the request's names come with
// the key. A decision on the names or parameters whose refusal makes the framing Invalid is assumed taken: a token the
// framing refuses after it is refused whatever the decision, and one it reads on is uncertain. A decision whose
// refusal reads on (takes()), or a question the key no longer answers once an assumed decision chose the call's tool
// or a parameter, ends the reading: the token is uncertain (the companion reads it with the request's state).
struct Probe {
    const CallFramingTable::Key& key;
    bool decided = false; // the reading ended at a decision
    bool assumed = false; // a decision was assumed taken
    bool chose   = false; // an assumed decision chose the call's tool or a parameter: the key's answers are stale

    bool decide() noexcept {
        decided = true;
        return false;
    }
    bool assume(bool choice) noexcept {
        assumed = true;
        chose   = chose || choice;
        return true;
    }

    [[nodiscard]] bool next_call() const noexcept { return key.parallel; }
    // A function name is checked against the request's tools; a parameter name from a finite set, or any once the
    // call's state is assumed, against its names: open names take any prefix.
    bool name(bool function, const std::string&) noexcept {
        if (function) { return assume(false); }
        if (chose) { return decide(); }
        return key.open || assume(false);
    }
    bool function(std::string&) noexcept { return assume(true); }
    bool defers() noexcept { return chose ? decide() : key.declared; }
    bool takes(const std::string&) noexcept { return decide(); }
    // Not reached: takes() decided first.
    [[nodiscard]] static bool line_text(const std::string&) noexcept { return true; }
    bool may_open() noexcept { return chose ? decide() : assume(false); }
    bool may_close() noexcept { return chose ? decide() : assume(false); }
    bool parameter(std::string&) noexcept { return chose ? decide() : assume(true); }
    bool json_value() noexcept { return chose ? decide() : key.json; }
    bool continues() noexcept { return chose ? decide() : key.plain; }
    bool quotes() noexcept { return chose ? decide() : key.plain; }
    [[nodiscard]] static bool utf8() noexcept { return true; }
    [[nodiscard]] static bool opener_bytes() noexcept { return false; }
    [[nodiscard]] static bool spelled_opener() noexcept { return false; }
    void value_text(std::string_view) const noexcept {}
    void json_text(char) const noexcept {}
    void json_depth(int) const noexcept {}
    // The companion leaves a JSON value's validity to the values grammar's matcher (the decoder checks it too).
    [[nodiscard]] bool json_end() const noexcept { return true; }
    void value_end(bool) const noexcept {}
    void call_end() const noexcept {}
};

// Which tokens an entry lists (the class comment's universes).
enum class Family : std::uint8_t { Value, Json, Name, Literal };

constexpr std::uint8_t kValueEndBit = 1;
constexpr std::uint8_t kJsonEndBit  = 2;
constexpr std::uint8_t kNameEndBit  = 4;

Family family(const CallFramingTable::Key& key) noexcept {
    const CallFraming::Key& framing = key.framing;
    if (framing.phase == Phase::Value) { return framing.json ? Family::Json : Family::Value; }
    // The call's closing lines that more text follows continue a free-text value; so does anything after a quoted
    // parameter's closer but a parameter line's name.
    if (framing.phase == Phase::Opener && framing.closing && key.plain) { return Family::Value; }
    if (framing.quote && framing.closing && framing.phase != Phase::ParameterName) { return Family::Value; }
    if (framing.phase == Phase::ParameterName) { return Family::Name; }
    return Family::Literal;
}
} // namespace

CallFramingTable::CallFramingTable(std::shared_ptr<const std::vector<std::string>> vocabulary,
                                   std::int32_t tool_call)
    : vocabulary_(std::move(vocabulary)), tool_call_(tool_call), first_byte_(256) {
    const std::vector<std::string>& vocab = *vocabulary_;
    ends_.assign(vocab.size(), 0);
    std::array<std::vector<std::int32_t>, kUtf8States> valid;
    std::array<std::vector<std::int32_t>, kUtf8States> invalid;
    for (std::size_t id = 0; id < vocab.size(); ++id) {
        const auto token = static_cast<std::int32_t>(id);
        if (token == tool_call_) { continue; }
        const std::string_view bytes = vocab[id];
        if (bytes.empty()) {
            empty_.push_back(token);
            continue;
        }
        longest_ = std::max(longest_, static_cast<int>(bytes.size()));
        if (bytes.find('>') != std::string_view::npos) {
            value_ends_.push_back(token);
            ends_[id] |= kValueEndBit;
        }
        if (bytes.find_first_of("}]\n") != std::string_view::npos) {
            json_ends_.push_back(token);
            ends_[id] |= kJsonEndBit;
        }
        if (bytes.find_first_of("<>\r\n") != std::string_view::npos) {
            name_ends_.push_back(token);
            ends_[id] |= kNameEndBit;
        }
        first_byte_[static_cast<unsigned char>(bytes.front())].push_back(token);
        sorted_.push_back(token);
        for (std::uint8_t state = 0; state < kUtf8States; ++state) {
            (utf8_after(state, bytes) == kUtf8Invalid ? invalid : valid)[state].push_back(token);
        }
    }
    for (std::uint8_t state = 0; state < kUtf8States; ++state) {
        Utf8Tokens& tokens = utf8_[state];
        tokens.allowed_list = valid[state].size() < invalid[state].size();
        tokens.tokens       = std::move(tokens.allowed_list ? valid[state] : invalid[state]);
    }
    std::sort(sorted_.begin(), sorted_.end(), [&](std::int32_t left, std::int32_t right) {
        return vocab[static_cast<std::size_t>(left)] < vocab[static_cast<std::size_t>(right)];
    });
}

// A token lowers a JSON value's depth by at most its length, so from the longest token's length on, no token reaches
// below zero or a line break at zero. Free text matters only where a raw value goes on or is opened, and open names
// only where a parameter name is read off a deferred line.
CallFramingTable::Key CallFramingTable::normalized(Key key) const noexcept {
    CallFraming::Key& framing = key.framing;
    framing.depth             = std::min(framing.depth, longest_);
    const bool raw_value      = framing.closing || framing.deferred || framing.phase == Phase::ValueStart ||
                           ((framing.phase == Phase::Value || framing.phase == Phase::ValueClose) && !framing.json);
    if (!raw_value) { key.plain = false; }
    if ((framing.phase != Phase::ParameterOpen && framing.phase != Phase::ParameterName) || framing.deferred) {
        key.open = false;
    }
    return key;
}

bool CallFramingTable::tabled(const Key& key) noexcept {
    const CallFraming::Key& framing = key.framing;
    return framing.phase != Phase::FunctionName &&
           (framing.phase != Phase::ParameterName || framing.deferred || key.open);
}

std::size_t CallFramingTable::KeyHash::operator()(const Key& key) const noexcept {
    const CallFraming::Key& framing = key.framing;
    const std::size_t flags = (framing.called ? 1U : 0U) | (framing.closing ? 2U : 0U) | (framing.deferred ? 4U : 0U) |
                              (framing.json ? 8U : 0U) | (framing.quoted ? 16U : 0U) | (framing.escaped ? 32U : 0U) |
                              (key.parallel ? 64U : 0U) | (key.declared ? 128U : 0U) | (key.json ? 256U : 0U) |
                              (key.plain ? 512U : 0U) | (key.open ? 1024U : 0U) | (framing.quote ? 2048U : 0U) |
                              (framing.quoted_parameter ? 4096U : 0U) | (framing.joined ? 8192U : 0U);
    std::size_t hash = static_cast<std::size_t>(framing.phase);
    hash             = hash * 64 + framing.matched;
    hash             = hash * 16 + framing.held;
    hash             = hash * 16384 + flags;
    hash             = hash * 256 + framing.utf8;
    hash             = hash * 16 + framing.spelled;
    hash             = hash * 32 + framing.opener;
    hash             = hash * 16 + framing.parameter_tag;
    hash             = hash * 16 + framing.parameter_close;
    hash             = hash * 16 + framing.tool_close;
    return hash * 1000003U ^ static_cast<std::size_t>(framing.depth);
}

const CallFramingTable::Entry& CallFramingTable::entry(const Key& key) const {
    if (!tabled(key)) { throw std::logic_error("the call framing table has no entry for a name read by the index"); }
    const std::lock_guard lock(mutex_);
    auto found = entries_.find(key);
    if (found == entries_.end()) { found = entries_.emplace(key, make(key)).first; }
    return found->second;
}

bool CallFramingTable::value_key(const Key& key) noexcept {
    const Phase phase = key.framing.phase;
    return (phase == Phase::ValueStart || phase == Phase::Value || phase == Phase::ValueClose) &&
           (key.json || !key.plain);
}

CallFramingTable::Reading CallFramingTable::read(const Key& key, std::string_view bytes, bool* left) {
    Probe probe{key};
    CallFraming framing = CallFraming::at(key.framing);
    for (const char byte : bytes) {
        framing.step(byte, false, probe);
        if (probe.decided) { return Reading::Uncertain; }
        if (framing.invalid()) { return Reading::Refused; }
        if (left != nullptr && framing.phase() != Phase::ValueStart && framing.phase() != Phase::Value &&
            framing.phase() != Phase::ValueClose) {
            *left = true;
        }
    }
    return probe.assumed ? Reading::Uncertain : Reading::Allowed;
}

std::span<const std::int32_t> CallFramingTable::starting(std::string_view prefix) const {
    const std::vector<std::string>& vocab = *vocabulary_;
    const auto bytes = [&](std::int32_t token) { return std::string_view(vocab[static_cast<std::size_t>(token)]); };
    const auto first = std::lower_bound(sorted_.begin(), sorted_.end(), prefix,
                                        [&](std::int32_t token, std::string_view value) { return bytes(token) < value; });
    const auto last  = std::upper_bound(first, sorted_.end(), prefix, [&](std::string_view value, std::int32_t token) {
        return value < bytes(token).substr(0, value.size());
    });
    return {first, last};
}

CallFramingTable::Entry CallFramingTable::make(const Key& key) const {
    Entry entry;
    std::vector<std::int32_t> literal;
    const std::vector<std::int32_t>* universe = &literal;
    std::uint8_t mark                         = 0;
    switch (family(key)) {
    case Family::Value:
        universe = &value_ends_;
        mark     = kValueEndBit;
        break;
    case Family::Json: universe = &json_ends_; break;
    case Family::Name:
        universe = &name_ends_;
        mark     = kNameEndBit;
        break;
    case Family::Literal:
        entry.allowed_list = true;
        for (std::size_t byte = 0; byte < first_byte_.size(); ++byte) {
            const char first = static_cast<char>(byte);
            if (first_byte_[byte].empty() || read(key, std::string_view(&first, 1)) == Reading::Refused) { continue; }
            literal.insert(literal.end(), first_byte_[byte].begin(), first_byte_[byte].end());
        }
        break;
    }
    if (mark != 0) {
        // A raw value's or name's tokens outside the universe read by their UTF-8 from the key's state.
        const Utf8Tokens& text = utf8_[key.framing.utf8];
        entry.allowed_list     = text.allowed_list;
        for (const std::int32_t token : text.tokens) {
            if ((ends_[static_cast<std::size_t>(token)] & mark) == 0) { entry.tokens.push_back(token); }
        }
    }
    const bool value = value_key(key);
    for (const std::int32_t token : *universe) {
        bool left             = false;
        const Reading reading = read(key, (*vocabulary_)[static_cast<std::size_t>(token)], value ? &left : nullptr);
        if (reading == Reading::Uncertain) {
            entry.uncertain.push_back(token);
        } else if ((reading == Reading::Allowed) == entry.allowed_list) {
            entry.tokens.push_back(token);
        }
        if (reading == Reading::Allowed && left) { entry.leaving.push_back(token); }
    }
    std::sort(entry.tokens.begin(), entry.tokens.end());
    std::sort(entry.uncertain.begin(), entry.uncertain.end());
    std::sort(entry.leaving.begin(), entry.leaving.end());
    return entry;
}

} // namespace infernix::models::qwen3_5::frontend
