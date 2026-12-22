#include "text/open_tool_name.h"

#include <xgrammar/xgrammar.h>
#include "grammar_builder.h"

#include <algorithm>
#include <span>
#include <string_view>

namespace infernix::text {
namespace {

constexpr std::string_view kNameBytes = "-0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ_abcdefghijklmnopqrstuvwxyz"; // ascending

class Builder {
public:
    explicit Builder(xgrammar::GrammarBuilder& builder)
        : b_(builder), more_(b_.AddRuleWithHint("open_name_more", b_.AddCharacterClassStar(bytes_but({})))) {}

    // The rest of a name after `read` bytes, which every name of `names` (sorted) begins with: none of them.
    std::int32_t rest(std::span<const std::string> names, std::size_t read) {
        std::vector<std::int32_t> choices;
        const bool declared = !names.empty() && names.front().size() == read; // the shortest sorts first
        if (read > 0 && !declared) { choices.push_back(b_.AddEmptyStr()); }
        std::string taken;
        for (std::size_t at = declared ? 1 : 0; at < names.size();) {
            const char next = names[at][read];
            std::size_t end = at;
            while (end < names.size() && names[end][read] == next) { ++end; }
            // A declared name with another byte is one no open name can spell.
            if (kNameBytes.find(next) != std::string_view::npos) {
                const std::int32_t after = rest(names.subspan(at, end - at), read + 1);
                choices.push_back(b_.AddSequence({b_.AddByteString(std::string(1, next)), b_.AddRuleRef(after)}));
                taken.push_back(next);
            }
            at = end;
        }
        if (const auto other = bytes_but(taken); !other.empty()) {
            choices.push_back(b_.AddSequence({b_.AddCharacterClass(other), b_.AddRuleRef(more_)}));
        }
        return b_.AddRuleWithHint("open_name", b_.AddChoices(choices));
    }

private:
    using Range = xgrammar::GrammarBuilder::CharacterClassElement;

    static std::vector<Range> bytes_but(std::string_view taken) {
        std::vector<Range> ranges;
        for (const char byte : kNameBytes) {
            if (taken.find(byte) != std::string_view::npos) { continue; }
            if (!ranges.empty() && ranges.back().upper + 1 == byte) {
                ranges.back().upper = byte;
            } else {
                ranges.push_back({byte, byte});
            }
        }
        return ranges;
    }

    xgrammar::GrammarBuilder& b_;
    std::int32_t more_;
};

} // namespace

std::int32_t open_tool_name(xgrammar::GrammarBuilder& builder, std::vector<std::string> declared) {
    std::sort(declared.begin(), declared.end());
    declared.erase(std::unique(declared.begin(), declared.end()), declared.end());
    std::erase(declared, std::string());
    return Builder(builder).rest(declared, 0);
}

} // namespace infernix::text
