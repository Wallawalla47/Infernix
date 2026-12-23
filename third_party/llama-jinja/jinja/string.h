#pragma once

#include "utils.h"
#include <cstdint>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace jinja {

namespace unicode {
enum class Case;
}

// The item number of text written for more than one tracked item (string_part::item).
inline constexpr std::uint32_t mixed_items = UINT32_MAX;

// Optional origins locate input regions. Literal bytes remain ordinary content even when a
// transformation loses that location; no property here changes Jinja string equality or text.
struct string_part {
    std::uint32_t origin = 0;
    std::string val;
    std::optional<std::size_t> source_offset = 0;
    bool literal                             = false;
    // The tracked input item the text was written for (render_state::track_items): 0 for none.
    std::uint32_t item = 0;
    // For strip() annotations, val is empty and [source_offset, collapsed_source_end]
    // is an inclusive range of source boundaries folded to this output position.
    std::optional<std::size_t> collapsed_source_end;
};

struct string {
    std::vector<string_part> parts;
    string() = default;

    string(const std::string& value, std::uint32_t origin = 0, bool literal = false)
        : parts{{origin, value, 0, literal}} {}

    string(int value) : string(std::to_string(value)) {}

    string(double value) : string(std::to_string(value)) {}

    void tag(std::uint32_t origin, bool exact = true);
    std::string str() const;
    std::size_t length() const;
    std::size_t byte_size() const;
    void hash_update(hasher& hash) const noexcept;
    // str() == other.str(), without joining either string's parts.
    bool same_text(const string& other) const noexcept;
    bool is_uppercase() const;
    bool is_lowercase() const;
    string& append(const string& other);
    // Ordinary bytes without an origin, written for `item`: append(string(text)) when it is 0.
    string& append_plain(std::string_view text, std::uint32_t item = 0);
    // The text is written for `item`: a part without an item takes it, a part written for another
    // one becomes mixed_items.
    void write_for(std::uint32_t item) noexcept;
    string cut_bytes(std::size_t begin, std::size_t end) const;
    string slice(std::optional<std::int64_t> start, std::optional<std::int64_t> stop,
                 std::int64_t step = 1) const;
    std::vector<string> split(const std::optional<std::string>& separator, int64_t maxsplit,
                              bool reverse) const;
    string uppercase() const;
    string lowercase() const;
    string capitalize() const;
    string titlecase() const;
    string strip(bool left, bool right,
                 std::optional<const std::string_view> chars = std::nullopt) const;

private:
    void append_boundary(std::uint32_t origin, std::size_t begin, std::size_t end);
    string cut_bytes(std::size_t begin, std::size_t end, bool collapse_removed) const;
    string map_case(unicode::Case mode) const;
};

} // namespace jinja
