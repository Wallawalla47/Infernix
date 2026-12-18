// The generation file infernix_decode_quality_gen writes and the judge and probe read, and the corpus's prompt
// records. Standard library only (the NInfer build of the generator uses this header too: copy it beside the source).
//
// Generation file: a header line, then one line per segment, fields separated by single spaces.
//   #decode_quality 2 max_context=N prefill_chunk=N new_tokens=N temperature=T
//   <corpus token offset> <prompt tokens> <prompt digest, 16 hex digits> <generated ids...>
// The digest (FNV-1a over the prompt's token ids as 32-bit little-endian words) lets the judge and the probe check that
// the prompt they rebuild from the corpus is the one the generator continued, not merely one of the same length.
//
// Prompt records (`prompts`): a record is the lines before a line "<<<END>>>". Lines end with LF or CRLF (the record's
// own lines are rejoined with LF) and the last delimiter may end the file without a newline.
#pragma once

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace decode_quality {

inline constexpr std::string_view kPromptEnd = "<<<END>>>";

// The lines of `text` without their LF or CRLF terminators; an unterminated last line counts.
inline std::vector<std::string> split_lines(const std::string& text) {
    std::vector<std::string> lines;
    std::size_t begin = 0;
    while (begin < text.size()) {
        std::size_t end = text.find('\n', begin);
        const bool last = end == std::string::npos;
        if (last) { end = text.size(); }
        std::size_t stop = end;
        if (stop > begin && text[stop - 1] == '\r') { --stop; }
        lines.emplace_back(text, begin, stop - begin);
        begin = end + 1;
    }
    return lines;
}

// The records of a `prompts` corpus. Text after the last delimiter that is not blank is an unterminated record: an
// error (it would otherwise be left out without a word).
inline std::vector<std::string> prompt_records(const std::string& text) {
    std::vector<std::string> records;
    std::string current;
    bool open = false; // current holds at least one line
    std::size_t line_number = 0;
    for (const std::string& line : split_lines(text)) {
        ++line_number;
        if (line == kPromptEnd) {
            records.push_back(std::move(current));
            current.clear();
            open = false;
            continue;
        }
        if (open) { current += '\n'; }
        current += line;
        open = true;
    }
    if (open && current.find_first_not_of(" \t\r\n") != std::string::npos) {
        throw std::runtime_error("the prompt file ends with a record that is not ended by a line " + std::string(kPromptEnd) +
                                 " (after line " + std::to_string(line_number) + ")");
    }
    return records;
}

// The identity of a prompt: FNV-1a 64 over its ids as little-endian 32-bit words.
template <class Id>
std::uint64_t prompt_digest(const std::vector<Id>& ids, std::size_t first, std::size_t count) {
    std::uint64_t hash = 14695981039346656037ULL;
    for (std::size_t i = first; i < first + count; ++i) {
        const auto word = static_cast<std::uint32_t>(ids[i]);
        for (int shift = 0; shift < 32; shift += 8) {
            hash ^= (word >> shift) & 0xffU;
            hash *= 1099511628211ULL;
        }
    }
    return hash;
}

inline std::string hex16(std::uint64_t value) {
    char text[17];
    std::snprintf(text, sizeof text, "%016llx", static_cast<unsigned long long>(value));
    return text;
}

struct Header {
    std::uint32_t max_context   = 0;
    std::uint32_t prefill_chunk = 0;
    std::uint32_t new_tokens    = 0;
    double temperature          = 0.0; // 0 = greedy
};

template <class Id>
struct Segment {
    std::size_t offset            = 0;
    std::uint32_t prompt_tokens   = 0;
    std::uint64_t prompt_digest   = 0;
    std::vector<Id> generated;
};

template <class Id>
struct File {
    // True for a file of the earlier format (no header line, no prompt digests): its prompts cannot be verified
    // and its generator's context is unknown (header fields are 0).
    bool legacy = false;
    Header header;
    std::vector<Segment<Id>> segments;
};

inline std::string format_header(const Header& header) {
    std::ostringstream out;
    out.precision(9);
    out << "#decode_quality 2 max_context=" << header.max_context << " prefill_chunk=" << header.prefill_chunk
        << " new_tokens=" << header.new_tokens << " temperature=" << header.temperature << '\n';
    return out.str();
}

template <class Id>
std::string format_row(const Segment<Id>& segment) {
    std::string row = std::to_string(segment.offset) + ' ' + std::to_string(segment.prompt_tokens) + ' ' +
                      hex16(segment.prompt_digest);
    for (const Id id : segment.generated) { row += ' ' + std::to_string(id); }
    row += '\n';
    return row;
}

namespace detail {

[[noreturn]] inline void bad(const std::string& path, std::size_t line, const std::string& why) {
    throw std::runtime_error(path + " line " + std::to_string(line) + ": " + why);
}

inline std::uint64_t whole_number(const std::string& path, std::size_t line, const std::string& field, int base = 10) {
    if (field.empty() || field.find_first_not_of(base == 16 ? "0123456789abcdef" : "0123456789") != std::string::npos ||
        field.size() > 20) {
        bad(path, line, "`" + field + "` is not a " + (base == 16 ? "hex" : "whole") + " number");
    }
    return std::stoull(field, nullptr, base);
}

} // namespace detail

// Reads a generation file strictly: a header, then rows whose every field is fully consumed. A malformed row is an
// error naming its line, not a shorter segment.
template <class Id>
File<Id> read_generation(const std::string& path) {
    std::ifstream in(path, std::ios::binary);
    if (!in) { throw std::runtime_error("cannot read " + path); }
    std::stringstream text;
    text << in.rdbuf();
    if (in.bad()) { throw std::runtime_error("cannot read all of " + path); }
    const std::vector<std::string> lines = split_lines(text.str());
    File<Id> file;
    // A file without the header is of the earlier format: rows "<offset> <prompt tokens> <ids...>". It is read, with
    // a warning, and judged without a prompt-identity check and under the old default context rule.
    file.legacy = lines.empty() || lines[0].rfind("#decode_quality ", 0) != 0;
    if (!file.legacy && lines[0].rfind("#decode_quality 2 ", 0) != 0) {
        throw std::runtime_error(path + ": unsupported decode-quality file version");
    }
    if (file.legacy) {
        std::cerr << "warning: " << path << " has no #decode_quality header (an earlier generator's file): its prompt "
                  << "identity cannot be verified, so a corpus that changed at the same token counts would go unnoticed\n";
    } else {
        std::istringstream fields(lines[0].substr(std::string("#decode_quality 2 ").size()));
        std::string pair;
        unsigned seen = 0; // one bit for each field of the header: each must appear exactly once
        while (fields >> pair) {
            const std::size_t eq = pair.find('=');
            if (eq == std::string::npos) { detail::bad(path, 1, "`" + pair + "` is not key=value"); }
            const std::string key = pair.substr(0, eq), value = pair.substr(eq + 1);
            const unsigned bit = key == "max_context" ? 1U : key == "prefill_chunk" ? 2U : key == "new_tokens" ? 4U : key == "temperature" ? 8U : 0U;
            if (bit != 0U && (seen & bit) != 0U) { detail::bad(path, 1, "the header field `" + key + "` appears twice"); }
            seen |= bit;
            if (key == "max_context") {
                file.header.max_context = static_cast<std::uint32_t>(detail::whole_number(path, 1, value));
            } else if (key == "prefill_chunk") {
                file.header.prefill_chunk = static_cast<std::uint32_t>(detail::whole_number(path, 1, value));
            } else if (key == "new_tokens") {
                file.header.new_tokens = static_cast<std::uint32_t>(detail::whole_number(path, 1, value));
            } else if (key == "temperature") {
                std::size_t used = 0;
                file.header.temperature = std::stod(value, &used);
                if (used != value.size() || !std::isfinite(file.header.temperature) || file.header.temperature < 0.0) {
                    detail::bad(path, 1, "bad temperature `" + value + "`");
                }
            } else {
                detail::bad(path, 1, "unknown header field `" + key + "`");
            }
        }
        if (seen != 15U) { detail::bad(path, 1, "the header needs max_context, prefill_chunk, new_tokens and temperature, each once"); }
    }
    for (std::size_t n = file.legacy ? 0 : 1; n < lines.size(); ++n) {
        const std::size_t number = n + 1;
        if (file.legacy && lines[n].empty()) { continue; }
        std::vector<std::string> fields;
        {
            // Single spaces only: an empty field (a doubled or trailing space) is malformed.
            std::size_t begin = 0;
            const std::string& row = lines[n];
            while (true) {
                const std::size_t end = row.find(' ', begin);
                fields.push_back(row.substr(begin, end == std::string::npos ? std::string::npos : end - begin));
                if (end == std::string::npos) { break; }
                begin = end + 1;
            }
        }
        if (fields.size() < (file.legacy ? 2U : 3U)) {
            detail::bad(path, number, "a row needs an offset, a prompt length and a digest");
        }
        Segment<Id> segment;
        segment.offset        = static_cast<std::size_t>(detail::whole_number(path, number, fields[0]));
        segment.prompt_tokens = static_cast<std::uint32_t>(detail::whole_number(path, number, fields[1]));
        const std::size_t first_id = file.legacy ? 2 : 3;
        if (!file.legacy) {
            if (fields[2].size() != 16) { detail::bad(path, number, "the prompt digest is not 16 hex digits"); }
            segment.prompt_digest = detail::whole_number(path, number, fields[2], 16);
        }
        for (std::size_t i = first_id; i < fields.size(); ++i) {
            const std::uint64_t id = detail::whole_number(path, number, fields[i]);
            if (id > 0x7fffffffULL) { detail::bad(path, number, "token id " + fields[i] + " is out of range"); }
            segment.generated.push_back(static_cast<Id>(id));
        }
        // The generator publishes a file only when every segment ended at its output limit: a row with fewer ids than
        // the header's new_tokens was cut (a partial write or an edit), and would otherwise be scored as a short output.
        if (!file.legacy && segment.generated.size() != file.header.new_tokens) {
            detail::bad(path, number, "the row has " + std::to_string(segment.generated.size()) + " token ids, the header says new_tokens=" +
                                          std::to_string(file.header.new_tokens));
        }
        file.segments.push_back(std::move(segment));
    }
    return file;
}

// The files of one comparison must hold the same segments: same count, and per position the same offset, prompt
// length and prompt digest. (Segments are paired by position; a missing or reordered one would otherwise pair
// unrelated prompts.)
template <class Id>
void require_same_segments(const std::string& reference_path, const File<Id>& reference, const std::string& path,
                           const File<Id>& other) {
    if (reference.segments.size() != other.segments.size()) {
        throw std::runtime_error(path + " has " + std::to_string(other.segments.size()) + " segments, " + reference_path +
                                 " has " + std::to_string(reference.segments.size()));
    }
    for (std::size_t s = 0; s < reference.segments.size(); ++s) {
        const Segment<Id>& a = reference.segments[s];
        const Segment<Id>& b = other.segments[s];
        const bool digests_comparable = !reference.legacy && !other.legacy;
        if (a.offset != b.offset || a.prompt_tokens != b.prompt_tokens ||
            (digests_comparable && a.prompt_digest != b.prompt_digest)) {
            throw std::runtime_error("segment " + std::to_string(s) + " of " + path + " is another prompt than segment " +
                                     std::to_string(s) + " of " + reference_path);
        }
    }
}

// The judge and the probe score greedy output: a sampled one picks a token other than the top by design.
template <class Id>
void require_greedy(const std::string& path, const File<Id>& file) {
    if (file.header.temperature != 0.0) {
        throw std::runtime_error(path + " was generated with temperature " + std::to_string(file.header.temperature) +
                                 ": sampled output is not judged against the greedy reference");
    }
}

} // namespace decode_quality
