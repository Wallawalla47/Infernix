#pragma once

// Drafts the next record of a reply that writes one after another: the objects of a JSON array, the rows of a table or a CSV file. A
// copy knows only what stood there before, so it ends at every counter and never begins where a list in the prompt is written in
// another form. Here the reply's text is read as records of the same fields, and each field goes on by a rule that its last records
// followed: it stays the same, counts by a fixed step (a number, or the numbers inside a text such as "user_017"), comes round again,
// or is a value of the next record of a list in the prompt. Behind the first field that follows none the draft ends.
//
// The drafts are verified like a copy's. A rule holds only where the last records bear it out, so a text that is no list gets none.

#include "infernix/types/basic.h"
#include "runtime/speculative/ngram.h"

#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace infernix::runtime::speculative {

// What the predictor needs of the tokenizer and of the prompt; shared by the requests of one prompt.
struct RecordSources {
    std::function<std::string_view(TokenId)> bytes;               // a token's text; empty for a control token
    std::function<std::vector<TokenId>(std::string_view)> encode; // a text's tokens; markers in it are text
    std::vector<std::string> texts;                               // the prompt's texts that may hold lists of records
};

// Whether a text may hold a list of objects, positional rows, key-value logs or a delimited table.
[[nodiscard]] bool may_hold_records(std::string_view text) noexcept;

class RecordPredictor {
public:
    explicit RecordPredictor(std::shared_ptr<const RecordSources> sources) : sources_(std::move(sources)) {}

    // The reply's next token.
    void append(TokenId token);

    // The next tokens, at most `most`; `matched` grows with the tokens that came as predicted in a row (to 64). No tokens where the
    // text is no list, or its next field follows no rule.
    [[nodiscard]] NgramMatch propose(std::size_t most);

    // The text behind the reply's as far as the records tell it, to the first field past `most` bytes.
    [[nodiscard]] std::string predict(std::size_t most) const;

private:
    // The text in pieces. Those of one kind stand for each other in the records; a Mark only for an equal one.
    enum class Kind : std::uint8_t {
        Mark,   // punctuation, white space and names (a key before its colon)
        Number, // digits, with a point inside and a sign before
        Text,   // words with single spaces between them
        String, // a quoted string with its quotes
        Cell,   // a table's cell without the spaces around it
        Pad,    // the spaces behind a cell
    };
    struct Piece {
        std::uint32_t begin = 0, end = 0;
        Kind kind           = Kind::Mark;
        std::uint64_t shape = 0; // equal for pieces that may stand for each other
    };
    // A list in the prompt: its records' plain values by their path, spelled as they stand there (a string without its quotes).
    struct List {
        struct Value {
            std::uint32_t field = 0;
            std::string text;
        };

        std::vector<std::vector<Value>>
            records; // each record's fields in ascending order, only those it has
        std::unordered_multimap<std::uint64_t, std::array<std::uint32_t, 2>>
            places; // a value's hash: record, field
        // The value of a record's field, or null where the record or the field is missing or empty.
        [[nodiscard]] const std::string* value(std::ptrdiff_t record, std::uint32_t field) const;
    };
    // The list's field that a column of the reply's records is made from: the piece at `at` is that of record `record`.
    enum class Projection : std::uint8_t { Direct, Filename, Stem, Join, Decimal, DayFirst, MonthFirst, Pair, Slice, Grouped, Arithmetic, Csv };
    struct Source {
        std::int32_t field = -1;
        std::uint16_t prefix = 0, suffix = 0; // fixed bytes around the field in the piece at 'at'
        std::size_t at     = 0;
        std::uint32_t record = 0; // the same index as List::places
        Projection projection = Projection::Direct;
        char separator = 0; // delimiter, infix length, operation or decimal places
        std::uint16_t other = 0; // second field of a join

        [[nodiscard]] std::optional<std::string> render(const List& list, std::ptrdiff_t row, std::string_view pattern) const;
        [[nodiscard]] bool infer(const List& list, std::ptrdiff_t row, std::ptrdiff_t step,
                                 std::string_view now, std::string_view before);
    };

    [[nodiscard]] std::string_view text(const Piece& piece) const noexcept {
        return std::string_view(text_).substr(piece.begin, piece.end - piece.begin);
    }
    void restart();
    void read_pieces();
    void begin_line();
    // The next piece's end, or nullopt: it can still grow, or change its kind, with what follows.
    [[nodiscard]] std::optional<Piece> next_piece();
    void piece_done();
    void find_period();
    [[nodiscard]] std::optional<std::string> value(std::size_t index, std::string_view draft, std::span<const std::size_t> ends) const;
    [[nodiscard]] std::optional<std::string> from_list(std::size_t index, Kind kind) const;
    void find_sources();
    void parse_lists();

    std::shared_ptr<const RecordSources> sources_;
    std::string text_;                      // the reply's
    std::vector<std::uint32_t> token_ends_; // of its tokens, in text_
    std::vector<Piece> pieces_;             // the whole ones
    std::size_t read_ = 0;                  // the text they cover
    // The lines' beginnings, and what the present one's cells are divided by (its two predecessors have as many): 0, words and marks.
    std::vector<std::uint32_t> lines_;
    char delimiter_ = 0;
    // The unfinished piece may span many tokens. Offsets survive text_ growing and a copied predictor.
    std::size_t scan_ = 0;
    bool quoted_ = false;  // inside a quoted table cell
    bool fraction_ = false; // already passed the decimal point
    bool closed_ = false;   // quoted string waiting for a possible name separator
    std::unordered_map<std::uint64_t, std::uint32_t> ends_; // the hash of what a line or an object ended with: the piece behind it
    std::size_t last_end_ = 0;                              // the piece behind the last such end
    std::size_t period_   = 0;                              // pieces a record; 0: no list
    // Tokens in a row that came as predicted: `ahead_` is the text predicted when the reply had `ahead_from_` bytes.
    std::string ahead_;
    std::size_t ahead_from_ = 0;
    std::uint32_t came_     = 0;
    bool parsed_            = false;
    std::vector<List> lists_;
    std::size_t list_    = 0; // the one the columns are made from
    std::ptrdiff_t step_ = 1; // and which way they go through it
    std::vector<Source> columns_; // by the piece's index modulo period_; empty: from no list
};

} // namespace infernix::runtime::speculative
