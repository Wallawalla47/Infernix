#include "models/qwen3_5/frontend/tool_call_rules.h"
#include "models/bounded_text.h"
#include "models/qwen3_5/frontend/call_framing.h"
#include "models/qwen3_5/frontend/call_framing_table.h"
#include "models/qwen3_5/frontend/reasoning_framing.h"
#include "models/qwen3_5/frontend/tool_call_parser.h"

#include <algorithm>
#include <numeric>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace infernix::models::qwen3_5::frontend {
namespace {
using Contract = ToolCallOutputContract;

// A tool's call as the companion reads it: its parameters in declaration order, which of them have JSON values
// (Contract::Encoding::Json, delimited lexically as the decoder reads them) and which raw ones are free text
// (Contract::Parameter::plain), whether the tool is strict (its parameters in declaration order, none required
// skipped), and whether its call names only its declared parameters (Contract::declared_names).
struct CallShape {
    std::string name;
    bool strict   = false;
    bool declared = false;
    std::vector<std::string> parameters;
    std::vector<bool> json;
    std::vector<bool> plain;
    // Which values the values grammar reads (a strict tool's JSON and constrained raw values).
    std::vector<bool> constrained;
    // Which raw values are read by their length (Contract::Parameter::bounds).
    std::vector<std::optional<TextBounds>> bounds;
    // A strict call's first required parameter from each index on (parameters.size(): none; one entry past the last
    // index), and its last required one (-1: none).
    std::vector<std::size_t> next_required;
    std::ptrdiff_t last_required = -1;

    [[nodiscard]] std::ptrdiff_t index(const std::string& parameter) const {
        const auto found = std::find(parameters.begin(), parameters.end(), parameter);
        return found == parameters.end() ? -1 : found - parameters.begin();
    }
    // The parameters a strict call may name after `previous`, [first, second): the later ones up to the first
    // required one.
    [[nodiscard]] std::pair<std::size_t, std::size_t> window(std::ptrdiff_t previous) const {
        const auto begin           = static_cast<std::size_t>(previous + 1);
        const std::size_t required = next_required[begin];
        return {begin, required < parameters.size() ? required + 1 : parameters.size()};
    }
};
using CallShapes = std::vector<CallShape>;

// A call to a name the request does not declare (Contract::open_names): any parameters.
const CallShape& undeclared_shape() {
    static const CallShape shape{.next_required = {0}};
    return shape;
}

bool test(std::span<const std::uint32_t> mask, std::int32_t token) noexcept {
    return ((mask[static_cast<std::size_t>(token) / 32] >> (static_cast<std::uint32_t>(token) % 32)) & 1U) != 0;
}

void set(std::span<std::uint32_t> mask, std::int32_t token) noexcept {
    mask[static_cast<std::size_t>(token) / 32] |= 1U << (static_cast<std::uint32_t>(token) % 32);
}

void clear(std::span<std::uint32_t> mask, std::int32_t token) noexcept {
    mask[static_cast<std::size_t>(token) / 32] &= ~(1U << (static_cast<std::uint32_t>(token) % 32));
}

// The masks the tool route starts from, one set per vocabulary (and call token, close token, the template's separator
// after it and turn's end), shared by
// every request: the output's free text and the calls' base (every token with bytes, the `<tool_call>` token among
// them, and the turn's end tokens; the other tokens without bytes are never written), the reasoning (every token with
// bytes and the close token, but the withheld `<tool_call>` token; the turn cannot end there), and from each byte of
// the separator after the close on, the tokens that spell a prefix of its rest and those that spell its whole rest and
// go on into the answer (separator_allows()). For open names, the tokens a function name may take whole, and those that
// may end one (its last bytes, the `>`, then more).
struct ToolMasks {
    std::vector<std::uint32_t> text;
    std::vector<std::uint32_t> reasoning;
    std::vector<std::vector<std::int32_t>> separator; // per byte of the separator read: its rest's prefixes
    std::vector<std::vector<std::int32_t>> crossing;  // per byte of the separator read: its rest, then more bytes
    std::vector<std::uint32_t> name;
    std::vector<std::int32_t> name_ends;
};

// Text and name masks depend only on the vocabulary and EOS set.
// A reasoning turn adds the opener ban, close token and separator.
std::shared_ptr<const ToolMasks> base_masks(const text::GrammarCompiler& compiler) {
    return compiler.derived<ToolMasks>("qwen3_5.tool_masks", [&] {
        const auto& vocabulary = *compiler.vocabulary();
        auto masks         = std::make_shared<ToolMasks>();
        const std::size_t words = (vocabulary.size() + 31) / 32;
        masks->text.assign(words, 0U);
        masks->name.assign(words, 0U);
        for (std::size_t id = 0; id < vocabulary.size(); ++id) {
            const std::string& bytes = vocabulary[id];
            const auto token         = static_cast<std::int32_t>(id);
            if (bytes.empty()) { continue; }
            set(masks->text, token);
            const auto other = std::find_if_not(bytes.begin(), bytes.end(), function_name_byte);
            if (other == bytes.end()) {
                set(masks->name, token);
            } else if (*other == '>') {
                masks->name_ends.push_back(token);
            }
        }
        masks->reasoning = masks->text;
        for (const std::int32_t token : compiler.eos()) {
            if (token >= 0 && static_cast<std::size_t>(token) < vocabulary.size()) { set(masks->text, token); }
        }
        return masks;
    });
}

std::shared_ptr<const ToolMasks> tool_masks(const text::GrammarCompiler& compiler, std::int32_t tool_call,
                                            const text::ReasoningFraming& framing) {
    // Acquire this before entering derived() for the variant.
    const auto base = base_masks(compiler);
    const auto close = framing.close_token;
    if (!close) { return base; }
    const auto separator = framing.separator;
    const auto key = "qwen3_5.tool_masks." + std::to_string(tool_call) + "." + std::to_string(*close) + "." + std::string(separator);
    return compiler.derived<ToolMasks>(key, [&] {
        const auto& vocabulary = *compiler.vocabulary();
        auto masks = std::make_shared<ToolMasks>(*base);
        set(masks->reasoning, *close);
        clear(masks->reasoning, tool_call);
        // The separator's tokens: from `matched` bytes on, a token spelling a prefix of its rest, or its whole rest and
        // the answer's first bytes.
        masks->separator.resize(separator.size());
        masks->crossing.resize(separator.size());
        for (std::size_t matched = 0; matched < separator.size(); ++matched) {
            const std::string_view rest = separator.substr(matched);
            for (std::size_t id = 0; id < vocabulary.size(); ++id) {
                const std::string_view bytes = vocabulary[id];
                if (bytes.empty()) { continue; }
                if (rest.starts_with(bytes)) {
                    masks->separator[matched].push_back(static_cast<std::int32_t>(id));
                } else if (bytes.starts_with(rest)) {
                    masks->crossing[matched].push_back(static_cast<std::int32_t>(id));
                }
            }
        }
        return masks;
    });
}


// The constrained tool route's reading of the whole output, its session's only reader (a native companion: no grammar
// matcher): the reasoning with ReasoningCursor (any token with bytes and the close token, never the `<tool_call>` token;
// then exactly the separator's bytes), the answer (free text: any token with bytes, the turn's end, or the call token;
// a required call's opening token; a JSON answer read by its own compiled grammar, beside the call token where either
// may begin) and the calls with CallFraming. In the calls it holds the decoder's decisions on names
// (call_framing.h: an unknown tool, an empty or repeated parameter, a strict tool's undeclared or out-of-order one end
// the call) and the route's rules on what the decoder reads anyway: a function name is a prefix of a tool's, or any
// where names are open (`open`); a strict call names a parameter after its last one and skips no required one, and
// closes only after every required one; a declared call (Contract::declared_names) names a declared parameter it has not given, and at a raw value's
// `\n</parameter>\n<parameter=NAME>` opens NAME only when it declares NAME and has not named it yet (any other NAME
// makes the line the value's text); raw values and names are UTF-8 text; the next call opens only with the model's
// token, which the text after a value's quoted closing lines may not spell either; only a free-text value goes on
// after those closing lines; inside a call no token without bytes is written, and the turn ends only where the calls
// may. A strict tool's JSON and constrained raw values are the values grammar's (tool_grammar.cpp): each value's
// matcher, forked from one that read `<function=T>\n<parameter=P>`, takes the value's bytes as written from the line
// break after its name through the line break after its terminator, and its mask decides the tokens that stay in the
// value. One whose schema bounds its length alone is counted here instead (BoundedText). A token this reading refuses is masked, so the decoder reads every output the masks allow; the vocabulary's
// CallFramingTable says how each token reads from the call's framing state (and which tokens leave a value), its name
// index gives a finite name set's tokens, and the tokens either leaves to the request's state are read here.
// `quotes`: in the answer's free text, a `<tool_call>` token inside Markdown code is a quoted example
// (MarkdownCodeTracker::quotes_token, as the parser reads it): the text goes on; elsewhere, straight after a fence run
// included, it opens a call. Masking the token there instead would change what the model writes. A call written after
// a token quoted by a code span that never closes is the decoder's to read (SpanCalls): its bytes are free text here, and
// so is a token in one of its values, a call that the value quotes, wherever it stands.
class ToolCallRules final : public text::GrammarStateConstraint {
public:
    ToolCallRules(std::shared_ptr<const CallFramingTable> table, std::shared_ptr<const ToolMasks> masks,
                  std::int32_t tool_call, const text::ReasoningFraming& reasoning, bool combined, bool required,
                  bool parallel, bool joined, bool quotes, bool open, std::shared_ptr<const CallShapes> shapes,
                  std::vector<std::int32_t> eos, std::shared_ptr<text::GrammarPart> values,
                  std::shared_ptr<text::GrammarPart> body, std::shared_ptr<const BoundedTextTokens> lengths)
        : table_(std::move(table)), masks_(std::move(masks)), tool_call_(tool_call),
          reasoning_close_(reasoning.close_token), separator_size_(reasoning.separator.size()),
          body_phase_(required ? Phase::Opening : combined ? Phase::Branch : Phase::Text), parallel_(parallel),
          joined_(joined), quotes_rule_(quotes), open_(open), shapes_(std::move(shapes)), eos_(std::move(eos)),
          values_(std::move(values)), body_(std::move(body)), lengths_(std::move(lengths)) {
        if (reasoning_close_ && masks_->separator.size() != separator_size_) {
            throw std::logic_error("the tool masks were built for another reasoning separator");
        }
        if (combined && !body_) { throw std::logic_error("a JSON answer beside the calls needs its grammar"); }
        cursor_.phase = reasoning_close_ ? Phase::Reasoning : body_phase_;
        // The rules never read whether the framing is canonical, so the close's line break is the default's.
        cursor_.reasoning = ReasoningCursor(reasoning_close_.has_value(), reasoning.separator, true);
        cursor_.call      = CallFraming(joined_);
        committed_        = {cursor_, names_};
        by_name_.resize(shapes_->size());
        std::iota(by_name_.begin(), by_name_.end(), 0U);
        std::ranges::stable_sort(by_name_, {}, [&](std::uint32_t at) { return std::string_view((*shapes_)[at].name); });
        starts_.resize(shapes_->size());
        for (std::size_t at = 0; at < shapes_->size(); ++at) {
            starts_[at].assign((*shapes_)[at].parameters.size(), kNoMatcher);
        }
    }

    [[nodiscard]] bool native() const noexcept override { return true; }
    [[nodiscard]] bool pending() const noexcept override {
        return (values_ && values_->pending()) || (body_ && body_->pending());
    }
    [[nodiscard]] bool slow() const noexcept override { return (values_ && values_->slow()) || (body_ && body_->slow()); }
    [[nodiscard]] std::vector<const text::GrammarPart*> parts() const override {
        std::vector<const text::GrammarPart*> out;
        if (values_) { out.push_back(values_.get()); }
        if (body_) { out.push_back(body_.get()); }
        return out;
    }
    void prepare() override {
        if (values_) { values_->prepare(); }
        if (body_) { body_->prepare(); }
    }
    [[nodiscard]] bool terminated() const noexcept override { return cursor_.ended; }
    // The reasoning's and the free text's masks are the vocabulary's (ToolMasks, shared by every request).
    [[nodiscard]] const std::uint32_t* constant() const noexcept override {
        if (cursor_.ended) { return nullptr; }
        if (cursor_.phase == Phase::Text) { return masks_->text.data(); }
        if (cursor_.phase == Phase::Reasoning && cursor_.reasoning.reasoning()) { return masks_->reasoning.data(); }
        return nullptr;
    }
    // Where the output may end: free text, a whole JSON answer, the calls where the decoder's Complete (or closing lines
    // whose call may close) lets them end, and after the turn's end.
    [[nodiscard]] bool complete() const noexcept override {
        if (cursor_.ended) { return true; }
        switch (cursor_.phase) {
        case Phase::Text: return true;
        case Phase::Body: return body_complete();
        case Phase::Call: return may_end(cursor_);
        default: return false;
        }
    }

    bool fill(std::span<std::uint32_t> mask) override {
        if (cursor_.ended) {
            std::fill(mask.begin(), mask.end(), 0U);
            return false;
        }
        switch (cursor_.phase) {
        case Phase::Reasoning:
            if (cursor_.reasoning.reasoning()) { // constant()
                std::copy(masks_->reasoning.begin(), masks_->reasoning.end(), mask.begin());
            } else {
                std::fill(mask.begin(), mask.end(), 0U);
                const std::size_t matched = cursor_.reasoning.matched();
                for (const std::int32_t token : masks_->separator[matched]) { set(mask, token); }
                for (const std::int32_t token : masks_->crossing[matched]) {
                    if (crosses(matched, token, nullptr)) { set(mask, token); }
                }
            }
            return true;
        case Phase::Opening:
            std::fill(mask.begin(), mask.end(), 0U);
            set(mask, tool_call_);
            return true;
        case Phase::Text: std::copy(masks_->text.begin(), masks_->text.end(), mask.begin()); return true;
        case Phase::Branch:
            body_matcher().fill(mask);
            set(mask, tool_call_);
            return true;
        case Phase::Body:
            body_matcher().fill(mask);
            return std::any_of(mask.begin(), mask.end(), [](std::uint32_t word) { return word != 0; });
        case Phase::Call:
            std::copy(masks_->text.begin(), masks_->text.end(), mask.begin());
            filter(mask);
            return std::any_of(mask.begin(), mask.end(), [](std::uint32_t word) { return word != 0; });
        }
        return false;
    }

    void filter(std::span<std::uint32_t> mask) override {
        // Outside a call no token is refused (step()).
        if (cursor_.phase != Phase::Call) { return; }
        // Inside a call a token without bytes is refused, but the turn's end where the calls may end.
        ends_.clear();
        if (may_end(cursor_)) {
            for (const std::int32_t token : eos_) {
                if (test(mask, token)) { ends_.push_back(token); }
            }
        }
        const bool tool_call = test(mask, tool_call_);
        // In a value the values grammar reads, its matcher decides the tokens that stay in the value; the tokens that
        // leave it (or that a decision reads) are read whole, after its mask.
        const bool value = in_value(cursor_);
        live_.clear();
        if (indexed(cursor_)) {
            filter_names(mask);
        } else {
            const CallFramingTable::Entry& entry = table_entry();
            if (entry.allowed_list) {
                // Every token with bytes but the allowed ones is refused.
                kept_.clear();
                uncertain_.clear();
                for (const std::int32_t token : entry.tokens) {
                    if (test(mask, token)) { kept_.push_back(token); }
                }
                for (const std::int32_t token : entry.uncertain) {
                    if (test(mask, token)) { uncertain_.push_back(token); }
                }
                std::fill(mask.begin(), mask.end(), 0U);
                for (const std::int32_t token : kept_) { set(mask, token); }
                for (const std::int32_t token : uncertain_) {
                    if (value) {
                        live_.push_back(token);
                    } else if (reads(token)) {
                        set(mask, token);
                    }
                }
            } else {
                for (const std::int32_t token : entry.tokens) { clear(mask, token); }
                for (const std::int32_t token : table_->empty_tokens()) { clear(mask, token); }
                for (const std::int32_t token : entry.uncertain) {
                    if (!test(mask, token)) { continue; }
                    if (value) {
                        live_.push_back(token);
                    } else if (!reads(token)) {
                        clear(mask, token);
                    }
                }
            }
            if (cursor_.text) { filter_length(mask); }
            if (value) {
                for (const std::int32_t token : entry.leaving) {
                    if (test(mask, token)) { live_.push_back(token); }
                }
                scratch_.resize(mask.size());
                matchers_[static_cast<std::size_t>(cursor_.value)]->fill(scratch_);
                for (std::size_t word = 0; word < mask.size(); ++word) { mask[word] &= scratch_[word]; }
                for (const std::int32_t token : live_) {
                    if (reads(token)) {
                        set(mask, token);
                    } else {
                        clear(mask, token);
                    }
                }
            }
        }
        for (const std::int32_t token : ends_) { set(mask, token); }
        if (tool_call && reads(tool_call_)) {
            set(mask, tool_call_);
        } else {
            clear(mask, tool_call_);
        }
    }

    [[nodiscard]] bool literal(std::int32_t token) const noexcept override { return quoted(cursor_, token); }

    bool accept(std::int32_t token) override {
        Cursor cursor = cursor_;
        Names names{&names_};
        const std::size_t mark = log_.size();
        Feed feed{&log_, false, {}};
        if (!step(cursor, names, token, feed)) {
            undo(log_, mark);
            return false;
        }
        cursor_ = cursor;
        names.apply(names_);
        return true;
    }

    void confirm() noexcept override {
        committed_ = {cursor_, names_};
        log_.clear();
        // A value's matcher outlives its value until here (a discard could return to it).
        for (std::size_t slot = 0; slot < matchers_.size(); ++slot) {
            if (forked_[slot] && matchers_[slot] && static_cast<std::int32_t>(slot) != cursor_.value) {
                release(static_cast<std::int32_t>(slot));
            }
        }
    }

    void discard() noexcept override {
        undo(log_, 0);
        cursor_ = committed_.cursor;
        names_  = committed_.names;
    }

private:
    enum class Phase : std::uint8_t {
        Reasoning, // the reasoning and the separator after its close (read by ReasoningCursor)
        Opening,   // a required call's first output token: the `<tool_call>` token
        Branch,    // a combined grammar's first output token: calls or the JSON answer
        Text,      // free text before the first call
        Body,      // the JSON answer
        Call,      // the calls, from the first `<tool_call>` token (read by CallFraming)
    };

    struct Cursor {
        Phase phase = Phase::Text;
        ReasoningCursor reasoning;
        MarkdownCodeTracker code; // the free text's Markdown code state (`quotes`)
        SpanCalls span;           // and the calls inside a code span still open, whose values keep their tokens
        CallFraming call;
        const CallShape* shape    = nullptr; // the call's tool
        std::ptrdiff_t previous   = -1;      // a strict call's last parameter index
        std::ptrdiff_t parameter  = -1;      // the parameter being read (its index, -1 when undeclared)
        bool json                 = false;   // the parameter being read has a JSON value
        bool plain                = true;    // the raw value being read is free text
        std::int32_t value        = -1;      // the matcher of the value the values grammar reads (a slot), or -1
        std::optional<BoundedText> text;     // the value read by its length, up to its terminator
        bool ended                = false;   // the turn's end token was read
    };

    // A token's or a reading's matcher work, undone in order from the end: `steps` accepted by a slot's matcher, or a
    // slot `created` (a fork, released).
    struct Step {
        std::int32_t slot;
        int steps;
        bool created;
    };

    // How a reading feeds the values grammar: where its steps go, whether it is read for a mask only (a value it starts
    // reads its start matcher, rolled back after), and the current value's bytes not fed yet.
    struct Feed {
        std::vector<Step>* log;
        bool live;
        std::string bytes;
    };

    static constexpr std::int32_t kNoMatcher = -1;
    static constexpr std::int32_t kNoValue   = -2; // the values grammar admits no value of the parameter

    // The current call's names: a token read for a mask reads the committed ones and keeps its own additions.
    struct Names {
        const std::vector<std::string>* base;
        bool cleared = false;
        std::vector<std::string> added;

        [[nodiscard]] bool contains(const std::string& name) const {
            return std::find(added.begin(), added.end(), name) != added.end() ||
                   (!cleared && std::find(base->begin(), base->end(), name) != base->end());
        }
        void clear() {
            cleared = true;
            added.clear();
        }
        void apply(std::vector<std::string>& target) {
            if (cleared) { target.clear(); }
            for (auto& name : added) { target.push_back(std::move(name)); }
        }
    };

    struct Snapshot {
        Cursor cursor;
        std::vector<std::string> names;
    };

    // CallFraming's sink: the decoder's decisions on the call's tool and names, and the route's rules; the rest only
    // reads.
    struct Reader {
        const ToolCallRules& rules;
        Cursor& cursor;
        Names& names;

        [[nodiscard]] bool next_call() const noexcept { return rules.parallel_; }
        [[nodiscard]] bool name(bool function, const std::string& prefix) const {
            const auto begins = [&](const std::string& name) { return name.starts_with(prefix); };
            if (function) {
                if (rules.open_) { return function_name_byte(prefix.back()); }
                return std::any_of(rules.shapes_->begin(), rules.shapes_->end(),
                                   [&](const CallShape& shape) { return begins(shape.name); });
            }
            return rules.next_names(cursor, names, begins);
        }
        bool function(const std::string& name) {
            cursor.shape     = rules.shape(name);
            if (cursor.shape == nullptr && rules.open_ && !name.empty()) { cursor.shape = &undeclared_shape(); }
            cursor.previous  = -1;
            cursor.parameter = -1;
            return cursor.shape != nullptr;
        }
        [[nodiscard]] bool defers() const noexcept { return cursor.shape->declared; }
        // Defined before its uses: a deduced return type cannot be used before its definition (GCC and Clang
        // refuse it).
        [[nodiscard]] auto given() const {
            return [this](const std::string& name) { return names.contains(name); };
        }
        [[nodiscard]] bool takes(const std::string& name) const {
            return takes_parameter(cursor.shape->index(name), given(), name);
        }
        // A deferred line read as the value's text names someone: an empty NAME is no such line.
        [[nodiscard]] static bool line_text(const std::string& name) noexcept { return !name.empty(); }
        [[nodiscard]] bool may_open() const {
            return rules.next_names(cursor, names, [](const std::string&) { return true; });
        }
        [[nodiscard]] bool may_close() const noexcept { return rules.may_close(cursor); }
        bool parameter(std::string& name) {
            const CallShape& shape     = *cursor.shape;
            const std::ptrdiff_t index = shape.index(name);
            // A strict or declared call names one of the parameters it may name next.
            if ((shape.strict || shape.declared) &&
                !rules.next_names(cursor, names, [&](const std::string& next) { return next == name; })) {
                return false;
            }
            if (!admits_parameter(shape.strict, index, given(), name, cursor.previous)) { return false; }
            cursor.parameter = index;
            cursor.json      = index >= 0 && shape.json[static_cast<std::size_t>(index)];
            cursor.plain     = index < 0 || shape.plain[static_cast<std::size_t>(index)];
            cursor.text.reset();
            if (index >= 0 && shape.bounds[static_cast<std::size_t>(index)]) { cursor.text.emplace(*shape.bounds[static_cast<std::size_t>(index)]); }
            names.added.push_back(std::move(name));
            return true;
        }
        [[nodiscard]] bool json_value() const noexcept { return cursor.json; }
        [[nodiscard]] bool continues() const noexcept { return cursor.plain; }
        [[nodiscard]] bool quotes() const noexcept { return cursor.plain; }
        [[nodiscard]] static bool utf8() noexcept { return true; }
        [[nodiscard]] static bool opener_bytes() noexcept { return false; }
        [[nodiscard]] static bool spelled_opener() noexcept { return false; }
        void value_text(std::string_view) const noexcept {}
        void json_text(char) const noexcept {}
        void json_depth(int) const noexcept {}
        // A JSON value's validity is the values grammar's (the decoder checks it too).
        [[nodiscard]] bool json_end() const noexcept { return true; }
        void value_end(bool) const noexcept {}
        void call_end() const noexcept {}
    };

    [[nodiscard]] const CallShape* shape(const std::string& name) const noexcept {
        const auto at = first_named(name);
        return at != by_name_.end() && (*shapes_)[*at].name == name ? &(*shapes_)[*at] : nullptr;
    }
    // The first tool, in the names' order, whose name is not before `name`: those that begin with it stand from there on.
    [[nodiscard]] std::vector<std::uint32_t>::const_iterator first_named(std::string_view name) const noexcept {
        return std::ranges::lower_bound(by_name_, name, {}, [&](std::uint32_t at) { return std::string_view((*shapes_)[at].name); });
    }

    // The parameter names the call may give next off a deferred line, when they are a finite set (a strict call's
    // window, a declared call's declared names not given), each passed to `visit` until it returns true; the result is
    // whether one did. A call whose names are open takes any name it has not given: true.
    template <class Visit> bool next_names(const Cursor& cursor, const Names& names, Visit&& visit) const {
        const CallShape& shape = *cursor.shape;
        if (shape.strict) {
            const auto [begin, end] = shape.window(cursor.previous);
            for (std::size_t at = begin; at < end; ++at) {
                if (has_value(shape, at) && visit(shape.parameters[at])) { return true; }
            }
            return false;
        }
        if (shape.declared) {
            for (const std::string& name : shape.parameters) {
                if (!names.contains(name) && visit(name)) { return true; }
            }
            return false;
        }
        return true;
    }

    // Whether a strict call's parameter can take a value. An optional one whose schema admits none (`false`, or a
    // conjunction that contradicts itself) is never named: after its name no token would be legal. A required one always
    // can (the tool's schema would admit no call, and the request is refused).
    bool has_value(const CallShape& shape, std::size_t at) const {
        if (!shape.constrained[at] || shape.next_required[at] == at) { return true; }
        return start_matcher(static_cast<std::size_t>(&shape - shapes_->data()), at) != kNoValue;
    }

    // The slot of the matcher that read `<function=T>\n<parameter=P>`, made on its first use, or kNoValue.
    std::int32_t start_matcher(std::size_t tool, std::size_t parameter) const {
        std::int32_t& start = starts_[tool][parameter];
        if (start == kNoMatcher) {
            const CallShape& shape = (*shapes_)[tool];
            auto matcher = values_->try_matcher(std::string(kFunctionOpen) + shape.name + ">\n" + std::string(kParameterOpen) +
                                                shape.parameters[parameter] + ">");
            start = matcher ? hold(std::move(matcher), false) : kNoValue;
        }
        return start;
    }

    // Whether the call may close: a strict call has given every required parameter.
    [[nodiscard]] static bool may_close(const Cursor& cursor) noexcept {
        return !cursor.shape->strict || cursor.shape->last_required <= cursor.previous;
    }

    // Whether the turn may end: after a complete call, or at the closing lines of a call that may close (no text
    // after them yet).
    [[nodiscard]] static bool may_end(const Cursor& cursor) noexcept {
        return cursor.call.between_calls() ||
               (cursor.call.closing() && cursor.call.matched() == 0 && may_close(cursor));
    }

    // Whether the call's parameter names are open.
    [[nodiscard]] static bool open_names(const Cursor& cursor) noexcept {
        return cursor.shape != nullptr && !cursor.shape->strict && !cursor.shape->declared;
    }

    // Whether the state reads a name of a finite set, whose tokens the name index gives (an open function name's are
    // ToolMasks').
    [[nodiscard]] static bool indexed(const Cursor& cursor) noexcept {
        const CallFraming::Phase phase = cursor.call.phase();
        return phase == CallFraming::Phase::FunctionName ||
               (phase == CallFraming::Phase::ParameterName && !cursor.call.deferred() && !open_names(cursor));
    }

    // A finite name set's mask: the tokens that keep the name read so far a prefix of one of the names, and those
    // that complete one with its `>` (read here: they go on past it). Every other token is refused.
    void filter_names(std::span<std::uint32_t> mask) {
        const std::vector<std::string>& vocabulary = table_->vocabulary();
        const std::string& prefix                  = cursor_.call.name();
        kept_.clear();
        uncertain_.clear();
        const bool function = cursor_.call.phase() == CallFraming::Phase::FunctionName;
        if (function && open_) {
            for (const std::int32_t token : masks_->name_ends) {
                if (test(mask, token)) { uncertain_.push_back(token); }
            }
            for (std::size_t word = 0; word < mask.size(); ++word) { mask[word] &= masks_->name[word]; }
            for (const std::int32_t token : uncertain_) {
                if (reads(token)) { set(mask, token); }
            }
            return;
        }
        const auto visit = [&](const std::string& name) {
            if (!name.starts_with(prefix)) { return false; }
            rest_.assign(name, prefix.size());
            rest_.push_back('>');
            for (std::size_t size = 1; size < rest_.size(); ++size) {
                for (const std::int32_t token : table_->starting(std::string_view(rest_).substr(0, size))) {
                    if (vocabulary[static_cast<std::size_t>(token)].size() != size) { break; }
                    if (test(mask, token)) { kept_.push_back(token); }
                }
            }
            for (const std::int32_t token : table_->starting(rest_)) {
                if (test(mask, token)) { uncertain_.push_back(token); }
            }
            return false; // every name
        };
        if (function) {
            for (auto at = first_named(prefix); at != by_name_.end() && (*shapes_)[*at].name.starts_with(prefix); ++at) { visit((*shapes_)[*at].name); }
        } else {
            const Names names{&names_};
            next_names(cursor_, names, visit);
        }
        std::sort(uncertain_.begin(), uncertain_.end());
        uncertain_.erase(std::unique(uncertain_.begin(), uncertain_.end()), uncertain_.end());
        std::fill(mask.begin(), mask.end(), 0U);
        for (const std::int32_t token : kept_) { set(mask, token); }
        for (const std::int32_t token : uncertain_) {
            if (reads(token)) { set(mask, token); }
        }
    }

    // In a value read by its length, the tokens within its bounds, among those the framing allows. Before the line break that
    // begins the value, only tokens that begin with it are allowed.
    void filter_length(std::span<std::uint32_t> mask) {
        const CallFraming::Phase phase = cursor_.call.phase();
        if (phase == CallFraming::Phase::Value) {
            lengths_->filter(*cursor_.text, mask);
        } else if (phase == CallFraming::Phase::ValueStart) {
            const std::vector<std::string>& vocabulary = table_->vocabulary();
            for (const std::int32_t token : table_->starting("\n")) {
                if (test(mask, token) &&
                    !lengths_->admits(*cursor_.text, std::string_view(vocabulary[static_cast<std::size_t>(token)]).substr(1))) {
                    clear(mask, token);
                }
            }
        }
    }

    // The table's entry for the call's framing state.
    const CallFramingTable::Entry& table_entry() {
        const CallFramingTable::Key key = table_->normalized({cursor_.call.key(), parallel_,
                                                              cursor_.shape != nullptr && cursor_.shape->declared,
                                                              cursor_.json, cursor_.plain, open_names(cursor_)});
        if (entry_ != nullptr && key == entry_key_) { return *entry_; }
        auto found = entries_.find(key);
        if (found == entries_.end()) { found = entries_.emplace(key, &table_->entry(key)).first; }
        entry_key_ = key;
        entry_     = found->second;
        return *entry_;
    }

    // Whether the current state reads `token` (the values grammar's matchers rolled back after).
    bool reads(std::int32_t token) {
        Cursor cursor = cursor_;
        Names names{&names_};
        trial_.clear();
        Feed feed{&trial_, true, {}};
        const bool read = step(cursor, names, token, feed);
        undo(trial_, 0);
        return read;
    }

    // Whether the cursor is in a value the values grammar reads (from the line break after its name on).
    [[nodiscard]] static bool in_value(const Cursor& cursor) noexcept {
        const CallFraming::Phase phase = cursor.call.phase();
        return cursor.value >= 0 && (phase == CallFraming::Phase::ValueStart || phase == CallFraming::Phase::Value ||
                                     phase == CallFraming::Phase::ValueClose);
    }

    // The parameter just opened is one the values grammar reads: its matcher reads the value. A reading for a mask
    // reads the parameter's start matcher (forked if this reading fed it already), a token read into the state forks
    // it.
    void start_value(Cursor& cursor, Feed& feed) {
        const auto tool       = static_cast<std::size_t>(cursor.shape - shapes_->data());
        const auto parameter  = static_cast<std::size_t>(cursor.parameter);
        const auto start      = start_matcher(tool, parameter);
        if (start == kNoValue) { throw std::logic_error("a tool call named a parameter that admits no value"); }
        const bool fed = feed.live && std::any_of(feed.log->begin(), feed.log->end(),
                                                  [&](const Step& step) { return step.slot == start; });
        if (feed.live && !fed) {
            cursor.value = start;
            return;
        }
        cursor.value = hold(matchers_[static_cast<std::size_t>(start)]->fork(), true);
        feed.log->push_back({cursor.value, 0, true});
    }

    // Feeds the value's bytes read so far to its matcher: false when the values grammar refuses them.
    bool feed_value(const Cursor& cursor, Feed& feed) {
        if (feed.bytes.empty()) { return true; }
        if (!matchers_[static_cast<std::size_t>(cursor.value)]->accept(feed.bytes)) { return false; }
        feed.log->push_back({cursor.value, 1, false});
        feed.bytes.clear();
        return true;
    }

    // A matcher in a free slot; `forked`: a value's own (released at confirm() once no state holds it).
    std::int32_t hold(std::unique_ptr<text::GrammarPart::Matcher> matcher, bool forked) const {
        std::size_t slot = 0;
        while (slot < matchers_.size() && matchers_[slot]) { ++slot; }
        if (slot == matchers_.size()) {
            matchers_.emplace_back();
            forked_.push_back(false);
        }
        matchers_[slot] = std::move(matcher);
        forked_[slot]   = forked;
        return static_cast<std::int32_t>(slot);
    }

    void release(std::int32_t slot) noexcept {
        matchers_[static_cast<std::size_t>(slot)].reset();
        forked_[static_cast<std::size_t>(slot)] = false;
    }

    // Undoes `log`'s steps from `mark` on, last first.
    void undo(std::vector<Step>& log, std::size_t mark) noexcept {
        while (log.size() > mark) {
            const Step step = log.back();
            log.pop_back();
            if (step.created) {
                release(step.slot);
            } else {
                matchers_[static_cast<std::size_t>(step.slot)]->rollback(step.steps);
            }
        }
    }

    bool quoted(const Cursor& cursor, std::int32_t token) const noexcept {
        return quotes_rule_ && token == tool_call_ && cursor.phase == Phase::Text && cursor.span.quotes_token(cursor.code);
    }

    // The free text's next bytes; `token`: they spell the `<tool_call>` token.
    static void read_text(Cursor& cursor, std::string_view bytes, bool token) noexcept {
        cursor.code.feed(bytes);
        if (!cursor.span.active()) { return; }
        // Outside a call's body the decoder gets a `</think>` token as a hidden close.
        if (bytes == kReasoningCloseMarker && !cursor.span.inside()) {
            cursor.span.step(kHiddenClose, false);
            return;
        }
        for (std::size_t at = 0; at < bytes.size(); ++at) { cursor.span.step(bytes[at], token && at == 0); }
    }

    [[nodiscard]] bool turn_end(std::int32_t token) const noexcept {
        return std::find(eos_.begin(), eos_.end(), token) != eos_.end();
    }

    // False (the cursor then undefined) when the output may not take `token` here.
    bool step(Cursor& cursor, Names& names, std::int32_t token, Feed& feed) {
        const std::vector<std::string>& vocabulary = table_->vocabulary();
        if (cursor.ended || token < 0 || static_cast<std::size_t>(token) >= vocabulary.size()) { return false; }
        const std::string& bytes = vocabulary[static_cast<std::size_t>(token)];
        if (cursor.phase == Phase::Reasoning) {
            if (cursor.reasoning.reasoning()) {
                // Any token with bytes and the close token, never the withheld `<tool_call>` token (a call written in
                // the reasoning never runs); the turn cannot end here. Only the close token's identity ends it.
                if (token == tool_call_ || (bytes.empty() && token != *reasoning_close_)) { return false; }
                (void)cursor.reasoning.step(token == *reasoning_close_, {});
                // A template without a separator (Qwen4's) starts the answer right after the close token.
                if (cursor.reasoning.answering()) { cursor.phase = body_phase_; }
                return true;
            }
            // Exactly the separator's bytes; the answer begins after them, in this token when its bytes go on.
            const std::size_t matched = cursor.reasoning.matched();
            const auto& prefixes      = masks_->separator[matched];
            const auto& crossing      = masks_->crossing[matched];
            const bool crosses_rest   = std::find(crossing.begin(), crossing.end(), token) != crossing.end();
            if (!crosses_rest && std::find(prefixes.begin(), prefixes.end(), token) == prefixes.end()) { return false; }
            if (crosses_rest && !crosses(matched, token, &feed)) { return false; }
            const ReasoningCursor::Step step = cursor.reasoning.step(false, bytes);
            if (!cursor.reasoning.answering()) { return true; }
            cursor.phase = body_phase_;
            if (crosses_rest) {
                const std::string_view answer = std::string_view(bytes).substr(step.separator);
                if (body_phase_ == Phase::Text) {
                    if (quotes_rule_) { cursor.code.feed(answer); }
                } else {
                    cursor.phase = Phase::Body; // crosses() fed the JSON answer's matcher
                }
            }
            return true;
        }
        if (quoted(cursor, token)) {
            (void)cursor.span.read_token(cursor.code, 0);
            read_text(cursor, kToolCallOpen, true); // text, spelled as the decoder publishes it
            return true;
        }
        if (token == tool_call_ && cursor.phase != Phase::Body) {
            // The token opens a call from free text, a required or combined grammar's first token, or after a call's
            // closing lines and the template's join (their `\n`, or none); anywhere else in a call the decoder reads its
            // bytes (a value holds its spelling, and after a quoted call's closing lines and that join it opens another
            // quoted call), as the JSON answer's grammar does (its strings may hold them).
            if (cursor.phase == Phase::Text || cursor.phase == Phase::Opening || cursor.phase == Phase::Branch) {
                cursor.phase = Phase::Call;
                cursor.call  = CallFraming(joined_);
                cursor.shape = nullptr;
                names.clear();
                return read_call(cursor, names, kToolCallOpen, true, feed);
            }
            if (cursor.phase != Phase::Call) { return false; }
            if (cursor.call.after_call() && !cursor.call.quote_closing()) {
                if (!cursor.call.opens_next(parallel_)) { return false; }
                names.clear();
            }
            return read_call(cursor, names, kToolCallOpen, true, feed);
        }
        switch (cursor.phase) {
        case Phase::Opening: return false;
        case Phase::Text:
            // Any token with bytes, or the turn's end; no other token without bytes is written.
            if (bytes.empty()) { return cursor.ended = turn_end(token); }
            if (quotes_rule_) { read_text(cursor, bytes, false); }
            return true;
        case Phase::Branch:
        case Phase::Body:
            // The JSON answer's grammar reads it (a combined grammar's first byte that is not the `<tool_call>` token
            // begins it); the turn ends after a whole answer.
            if (bytes.empty()) { return cursor.phase == Phase::Body && turn_end(token) && (cursor.ended = body_complete()); }
            if (!body_matcher().accept(bytes)) { return false; }
            feed.log->push_back({body_slot_, 1, false});
            cursor.phase = Phase::Body;
            return true;
        case Phase::Call:
            // A token without bytes: the turn's end where the calls may end; no other.
            if (bytes.empty()) { return cursor.ended = may_end(cursor) && turn_end(token); }
            return read_call(cursor, names, bytes, false, feed);
        case Phase::Reasoning: break;
        }
        return false;
    }

    // The JSON answer's matcher (made at its first use: its grammar is ready by then).
    text::GrammarPart::Matcher& body_matcher() {
        if (body_slot_ < 0) { body_slot_ = hold(body_->matcher({}), false); }
        return *matchers_[static_cast<std::size_t>(body_slot_)];
    }
    [[nodiscard]] bool body_complete() const {
        return body_slot_ >= 0 && matchers_[static_cast<std::size_t>(body_slot_)]->complete();
    }

    // Whether the answer may begin with the bytes of a token that spells the separator's rest after `matched` bytes and
    // goes on: free text takes any, a required call's opening token none, and the JSON answer what its grammar reads
    // (fed to its matcher and logged in `feed`; without one, only tried).
    bool crosses(std::size_t matched, std::int32_t token, Feed* feed) {
        switch (body_phase_) {
        case Phase::Text: return true;
        case Phase::Branch: {
            const std::string_view answer = std::string_view(table_->vocabulary()[static_cast<std::size_t>(token)])
                                                .substr(separator_size_ - matched);
            if (!body_matcher().accept(answer)) { return false; }
            if (feed != nullptr) {
                feed->log->push_back({body_slot_, 1, false});
            } else {
                body_matcher().rollback(1);
            }
            return true;
        }
        default: return false;
        }
    }

    // False when the framing, the decoder's decisions or the values grammar refuse the bytes; `token`: they spell the
    // `<tool_call>` token. A value the values grammar reads gets its bytes from the line break after its name to the
    // line break after its terminator, as written (its matcher keeps a held terminator's two readings); leaving it for
    // the parameters ends it, where its matcher must be complete (the values grammar's object may end after any value).
    bool read_call(Cursor& cursor, Names& names, std::string_view bytes, bool token, Feed& feed) {
        using Framing = CallFraming::Phase;
        Reader reader{*this, cursor, names};
        for (std::size_t at = 0; at < bytes.size(); ++at) {
            const Framing before = cursor.call.phase();
            cursor.call.step(bytes[at], token && at == 0, reader);
            if (cursor.call.invalid()) { return false; }
            const Framing after = cursor.call.phase();
            if (cursor.text && before == Framing::Value) {
                const BoundedText::Step step = cursor.text->step(bytes[at], lengths_->terminator());
                if (step == BoundedText::Step::Refused) { return false; }
                if (step == BoundedText::Step::Ended) { cursor.text.reset(); }
            }
            if (cursor.value >= 0) {
                feed.bytes.push_back(bytes[at]);
                if (before == Framing::ValueClose && after == Framing::Parameters) {
                    // The value is whole when the values grammar's object may end after it.
                    if (!feed_value(cursor, feed) || !matchers_[static_cast<std::size_t>(cursor.value)]->complete()) {
                        return false;
                    }
                    cursor.value = -1;
                }
            } else if (after == Framing::ValueStart && before != Framing::ValueStart && cursor.parameter >= 0 &&
                       cursor.shape->constrained[static_cast<std::size_t>(cursor.parameter)]) {
                start_value(cursor, feed);
            }
        }
        if (cursor.text && !cursor.text->open()) { return false; }
        return cursor.value < 0 || feed_value(cursor, feed);
    }

    std::shared_ptr<const CallFramingTable> table_;
    std::shared_ptr<const ToolMasks> masks_;
    std::int32_t tool_call_;
    std::optional<std::int32_t> reasoning_close_;
    std::size_t separator_size_; // the template's separator after the close token
    Phase body_phase_;
    bool parallel_;
    bool joined_; // the template joins calls directly (CallFraming's `joined`)
    bool quotes_rule_;
    bool open_; // a call may name a tool the request does not declare
    std::shared_ptr<const CallShapes> shapes_;
    std::vector<std::uint32_t> by_name_; // their places, sorted by name
    std::vector<std::int32_t> eos_;
    Cursor cursor_;
    std::vector<std::string> names_;
    Snapshot committed_;
    // The table's entries this request used, and the last one.
    std::unordered_map<CallFramingTable::Key, const CallFramingTable::Entry*, CallFramingTable::KeyHash> entries_;
    CallFramingTable::Key entry_key_;
    const CallFramingTable::Entry* entry_ = nullptr;
    // A mask's tokens kept, the uncertain ones to read, and the turn's end tokens kept; a name's rest with its `>`.
    std::vector<std::int32_t> kept_;
    std::vector<std::int32_t> uncertain_;
    std::vector<std::int32_t> ends_;
    std::string rest_;
    // The values grammar (null without a value it reads); its matchers in slots: per tool and parameter the one that
    // read `<function=T>\n<parameter=P>` (kNoMatcher until a name, a value or a reading needs it, kNoValue without
    // one), and each value's fork. Mutable: a reading that only asks which names may follow makes them too.
    std::shared_ptr<text::GrammarPart> values_;
    // The JSON answer's grammar beside the calls (null without one) and its matcher's slot (-1 until its first use).
    std::shared_ptr<text::GrammarPart> body_;
    std::int32_t body_slot_ = -1;
    // The vocabulary as a value read by its length reads it (null without one).
    std::shared_ptr<const BoundedTextTokens> lengths_;
    mutable std::vector<std::vector<std::int32_t>> starts_;
    mutable std::vector<std::unique_ptr<text::GrammarPart::Matcher>> matchers_;
    mutable std::vector<bool> forked_;
    // The matcher steps of the tokens accepted since the last confirm, and of the reading in progress.
    std::vector<Step> log_;
    std::vector<Step> trial_;
    // In a value: the tokens read whole after the matcher's mask, and that mask.
    std::vector<std::int32_t> live_;
    std::vector<std::uint32_t> scratch_;
};

std::shared_ptr<const CallFramingTable> framing_table(const text::GrammarCompiler& compiler, std::int32_t tool_call_token) {
    return compiler.derived<CallFramingTable>("qwen3_5.call_framing." + std::to_string(tool_call_token), [&] {
        return std::make_shared<const CallFramingTable>(compiler, tool_call_token);
    });
}
} // namespace

void warm_tool_framing(const text::GrammarCompiler& compiler, std::int32_t tool_call_token) {
    (void)framing_table(compiler, tool_call_token);
    (void)base_masks(compiler);
}

std::unique_ptr<text::GrammarStateConstraint>
make_tool_call_rules(const text::GrammarCompiler& compiler, const ToolCallOutputContract& contract,
                     std::int32_t tool_call_token, const text::ReasoningFraming& reasoning,
                     std::shared_ptr<text::GrammarPart> values, std::shared_ptr<text::GrammarPart> answer) {
    auto shapes  = std::make_shared<CallShapes>();
    bool counted = false;
    for (const auto& tool : contract.tools) {
        CallShape shape{.name = tool.name, .strict = tool.strict, .declared = contract.declared_names(tool)};
        for (const auto& parameter : tool.parameters) {
            shape.parameters.push_back(parameter.name);
            shape.json.push_back(parameter.encoding == Contract::Encoding::Json);
            shape.plain.push_back(parameter.plain);
            shape.constrained.push_back(constrained(tool, parameter));
            shape.bounds.push_back(tool.strict ? parameter.bounds : std::nullopt);
            counted = counted || shape.bounds.back();
            if (shape.constrained.back() && !values) {
                throw std::logic_error("a constrained tool value needs the values grammar");
            }
        }
        const std::size_t count = tool.parameters.size();
        shape.next_required.assign(count + 1, count);
        for (std::size_t at = count; at-- > 0;) {
            const bool required     = tool.strict && tool.parameters[at].required;
            shape.next_required[at] = required ? at : shape.next_required[at + 1];
            if (required && shape.last_required < 0) { shape.last_required = static_cast<std::ptrdiff_t>(at); }
        }
        shapes->push_back(std::move(shape));
    }
    auto table = framing_table(compiler, tool_call_token);
    auto masks = tool_masks(compiler, tool_call_token, reasoning);
    std::shared_ptr<const BoundedTextTokens> lengths;
    if (counted) {
        lengths = compiler.derived<BoundedTextTokens>("qwen3_5.bounded_text", [&] {
            return std::make_shared<const BoundedTextTokens>(compiler.vocabulary(), std::string(kValueEnd));
        });
    }
    // A JSON answer is read beside the calls only where calls are not required (otherwise the answer's grammar goes
    // unused); only a grammar with free text before its calls (an auto choice without a JSON answer) needs quotes.
    const bool combined = answer && !contract.required;
    const bool quotes   = !contract.required && !answer;
    return std::make_unique<ToolCallRules>(std::move(table), std::move(masks), tool_call_token, reasoning, combined,
                                           contract.required, contract.parallel, contract.joined_calls, quotes,
                                           contract.open_names, std::move(shapes),
                                           compiler.eos(), std::move(values),
                                           combined ? std::move(answer) : std::shared_ptr<text::GrammarPart>(),
                                           std::move(lengths));
}

bool constrained(const ToolCallOutputContract::Tool& tool, const ToolCallOutputContract::Parameter& parameter) noexcept {
    return tool.strict &&
           (parameter.encoding == ToolCallOutputContract::Encoding::Json || (!parameter.plain && !parameter.bounds));
}

} // namespace infernix::models::qwen3_5::frontend
