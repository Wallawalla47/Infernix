#pragma once

#include "infernix/types/generation.h"
#include "infernix/types/prompt.h"
#include "infernix/types/request.h"

#include <cstddef>
#include <cstdint>
#include <exception>
#include <functional>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace xgrammar {
class Grammar;
}

namespace infernix::text {

[[nodiscard]] RequestErrorKind constraint_error_kind(OutputConstraintKind kind);
[[nodiscard]] constexpr bool is_json(OutputConstraintKind kind) noexcept {
    return kind == OutputConstraintKind::JsonObject || kind == OutputConstraintKind::JsonSchema;
}

// The model's reasoning ahead of a constrained output: any tokens but the close token, then that
// token and the fixed separator bytes the output starts after. Only the close token's identity
// ends the reasoning, never its spelling in ordinary tokens. Without a close token the output
// starts at once. `withheld_token` is a token the reasoning may not write either: a Qwen tool
// grammar withholds `<tool_call>`, since a call written there never runs and the reasoning, which
// cannot end the turn, would go on to its budget.
struct ReasoningFraming {
    std::optional<std::int32_t> close_token;
    std::string_view separator;
    std::optional<std::int32_t> withheld_token;
};

// A model's turn around a content constraint when its framing is a token-level grammar (Inkling 2's blocks):
// `wrap` receives the constraint's grammar and returns the whole turn's; `key` identifies the wrap in the compile
// cache (the same key must always wrap the same way).
struct ContentFraming {
    std::string_view key;
    std::function<xgrammar::Grammar(const xgrammar::Grammar&)> wrap;
};

// A compiled grammar a companion reads part of the output with (Qwen's constrained tool values), apart from its
// session's matcher. From a deferred compile it is pending until that compile ends; prepare() waits for it.
class GrammarPart {
public:
    // One reading of the part's grammar over the bytes it is fed.
    class Matcher {
    public:
        ~Matcher();
        // Reads `bytes` as one step; false (state unchanged) when the grammar refuses them.
        [[nodiscard]] bool accept(std::string_view bytes);
        // Whether the bytes read so far are a whole sentence of the grammar.
        [[nodiscard]] bool complete() const;
        // Undoes the last `steps` accepted steps.
        void rollback(int steps);
        // The tokens the grammar admits next, one bit each over the vocabulary.
        void fill(std::span<std::uint32_t> mask);
        // An independent copy of this reading.
        [[nodiscard]] std::unique_ptr<Matcher> fork() const;

    private:
        struct Impl;
        explicit Matcher(std::unique_ptr<Impl> impl);
        std::unique_ptr<Impl> impl_;
        friend class GrammarPart;
    };

    ~GrammarPart();
    // Whether a deferred compile is still running, and (slow) not about to end (GrammarSession::slow()).
    [[nodiscard]] bool pending() const noexcept;
    [[nodiscard]] bool slow() const noexcept;
    // Waits for a deferred compile; throws its error.
    void prepare();
    // A reading at the grammar's start that has read `prefix` (the grammar must admit it).
    [[nodiscard]] std::unique_ptr<Matcher> matcher(std::string_view prefix);
    // The same, or null when the grammar does not admit `prefix`.
    [[nodiscard]] std::unique_ptr<Matcher> try_matcher(std::string_view prefix);
    // How the grammar was obtained (as ConstraintObservation::cache), and its token-mask compile's time once a
    // deferred compile was taken up (0 for a synchronous one, which is part of prepare, and for one another request
    // ran).
    [[nodiscard]] ConstraintCacheAccess cache() const noexcept;
    [[nodiscard]] double compile_seconds() const noexcept;

private:
    class Impl;
    explicit GrammarPart(std::unique_ptr<Impl> impl);
    std::unique_ptr<Impl> impl_;
    friend class GrammarCompiler;
};

// A request's companion to its grammar for rules the context-free grammar cannot express (Qwen
// tool calls: a parameter name used once per call; a call token quoted in Markdown code is text).
// It reads the tokens the matcher accepts and refuses tokens from its own state; the session keeps
// both in one transaction.
class GrammarStateConstraint {
public:
    virtual ~GrammarStateConstraint() = default;
    // A companion that reads the whole output (GrammarCompiler::native_session): its session has no matcher, so it
    // fills every mask, refuses every token the output may not take there and ends the output at the turn's end token
    // itself. A native companion's filter() and literal() are never called.
    [[nodiscard]] virtual bool native() const noexcept { return false; }
    // A native companion's mask of the tokens allowed next (every word written; the bits past the vocabulary clear);
    // false when no token is.
    virtual bool fill(std::span<std::uint32_t> mask);
    // Whether a native companion read the turn's end (nothing may follow).
    [[nodiscard]] virtual bool terminated() const noexcept { return false; }
    // A native companion's mask in the current state when it is one of the vocabulary's fixed masks (free text, the
    // reasoning): an address every request shares for the compiler's lifetime, whose words fill() would write; null
    // otherwise.
    [[nodiscard]] virtual const std::uint32_t* constant() const noexcept { return nullptr; }
    // Whether the companion still waits for a deferred compile of its own (a GrammarPart).
    [[nodiscard]] virtual bool pending() const noexcept { return false; }
    // Whether that compile is not about to end (GrammarSession::slow()).
    [[nodiscard]] virtual bool slow() const noexcept { return false; }
    // Waits for the companion's own compiles (the session's first use, or a continuation); throws their error.
    virtual void prepare() {}
    // Whether the output may end in the companion's state (with the matcher's completion, the observation's).
    [[nodiscard]] virtual bool complete() const noexcept { return true; }
    // The closing bytes the output may leave unwritten in the current state (empty: none): where the matcher admits them, the tokens
    // it admits after them are admitted here too, and stand behind them. Muse Glimmer often ends a call so.
    [[nodiscard]] virtual std::string_view implied_closing() const noexcept { return {}; }
    // The companion's own grammars: the session's observation reports their compiles with the matcher's.
    [[nodiscard]] virtual std::vector<const GrammarPart*> parts() const { return {}; }
    // Clears the bits of the tokens refused in the current state.
    virtual void filter(std::span<std::uint32_t> mask) = 0;
    // Whether `token` is text the matcher does not see in the current state: the session advances
    // only the companion with it. Only a token the matcher admits there (a token-level dispatch tag
    // of free text) may be one, so the masks stay the matcher's.
    [[nodiscard]] virtual bool literal(std::int32_t /*token*/) const noexcept { return false; }
    // Advances by one token; false (state unchanged) when the token is refused.
    [[nodiscard]] virtual bool accept(std::int32_t token) = 0;
    // The current state becomes the committed one; discard() returns to it.
    virtual void confirm() noexcept = 0;
    virtual void discard() noexcept = 0;
};

// One immutable vocabulary/compiler per model; one transactional matcher per request. A session
// from a deferred compile (GrammarCompiler::Compile::Deferred) creates its matcher at first use,
// waiting for the compile there; until the compile ends it is pending().
class GrammarSession {
public:
    ~GrammarSession();
    GrammarSession(GrammarSession&&) noexcept;
    GrammarSession& operator=(GrammarSession&&) noexcept;
    // Returns one dead-end bit per position; at most 63 drafts plus the bonus position. A deferred
    // compile that failed leaves every position dead (bit 0 set), so the request fails at its first
    // position with failure() as the reason, as for any dead end.
    [[nodiscard]] std::uint64_t masks(std::span<const std::int32_t> drafts,
                                      std::span<std::uint32_t> words);
    struct Masks {
        std::uint64_t dead    = 0; // the dead-end positions, as masks() returns them
        std::uint64_t written = 0; // the positions whose words were written
    };
    // masks() for a caller whose mask slots remember what they hold: `held[p]` is the fixed mask
    // (GrammarStateConstraint::constant()) position p's slot holds, or null. A position whose mask is that one is left
    // unwritten; every other position is written, and on return `held` names what each slot holds (null: a request's
    // own mask). A throw leaves `held` unchanged. held.size() == drafts.size() + 1.
    // `parents` (empty: one line, each draft after the one before): the drafts as a tree. Draft i leads from position
    // parents[i] <= i to position i + 1, and a position's mask is the one behind the drafts of its own path.
    [[nodiscard]] Masks masks(std::span<const std::int32_t> drafts, std::span<std::uint32_t> words,
                              std::span<const std::uint32_t*> held, std::span<const std::uint8_t> parents = {});
    // Whether a deferred compile is still running (masks() would wait for it).
    [[nodiscard]] bool pending() const noexcept;
    // Whether it runs and is not expected to end within kSoonSeconds, by the token masks it has made so far; a compile that has
    // made none yet (queued, or preparing its grammar) counts as slow until it has. A caller whose thread others need takes up
    // the masks of a slow one only once it has ended.
    [[nodiscard]] bool slow() const noexcept;
    static constexpr double kSoonSeconds = 0.25;
    // A deferred compile's error, once masks() met it; null otherwise.
    [[nodiscard]] std::exception_ptr failure() const noexcept;
    void accept(std::int32_t token);
    void accept(std::span<const std::int32_t> tokens);
    void confirm() noexcept;
    void discard();
    [[nodiscard]] std::size_t mask_words() const noexcept;
    void observe(bool timings, double prepare_seconds = 0.0) noexcept;
    void uploaded(std::size_t bytes) noexcept;
    [[nodiscard]] ConstraintObservation observation() const;

private:
    class Impl;
    explicit GrammarSession(std::unique_ptr<Impl> impl);
    std::unique_ptr<Impl> impl_;
    friend class GrammarCompiler;
};

class GrammarCompiler {
public:
    // Now: the call compiles (or takes the cached grammar) and returns a ready session. Deferred: on
    // a cache miss without continuation, the call still builds and validates the grammar, so every
    // request error is still the call's, and only the token-mask compile, the slow part, runs on
    // one of the compiler's two workers; the session waits for it at its first use. A key whose
    // deferred compile another request started (queued or running) shares it: no second build, a
    // waited access and no compile time of its own. A hit or a continuation (which must be checked
    // against the grammar now) takes the Now path, which also waits for such a shared compile.
    enum class Compile : std::uint8_t { Now, Deferred };

    // Empty entries explicitly identify forbidden/special IDs. EOS is supplied separately.
    // `reserved`: a model's protocol tokens that its own grammars name with Token() (each spelled
    // with bytes no byte-level rule can match, as Inkling 2's markers are). A request's GBNF may not
    // name them, and its ExcludeToken free text excludes them too, so a content constraint never
    // writes the model's framing.
    GrammarCompiler(std::vector<std::string> vocabulary, std::vector<std::int32_t> eos,
                    std::size_t cache_bytes, std::vector<std::int32_t> reserved = {});
    // Joins the workers after their running compiles; a queued compile fails its session.
    ~GrammarCompiler();
    // `continuation` is an assistant prefix the matcher accepts as bytes.
    [[nodiscard]] std::unique_ptr<GrammarSession> compile(const OutputConstraint& constraint,
                                                          const ReasoningFraming& reasoning,
                                                          std::string_view continuation,
                                                          Compile mode = Compile::Now);
    // The constraint inside a model's token-level framing (no continuation).
    [[nodiscard]] std::unique_ptr<GrammarSession> compile_framed(const OutputConstraint& constraint,
                                                                 const ContentFraming& framing,
                                                                 Compile mode = Compile::Now);
    // Model-owned composition, built only on a miss in the same bounded compiler cache. A model
    // grammar may hold token-level terminals, so its continuation is accepted as tokens, by the
    // companion (if any) as well.
    [[nodiscard]] std::unique_ptr<GrammarSession>
    compile_model(std::string_view identity, const std::function<xgrammar::Grammar()>& build,
                  const ReasoningFraming& reasoning, std::span<const std::int32_t> continuation,
                  std::unique_ptr<GrammarStateConstraint> companion = {},
                  Compile mode = Compile::Now);
    // A session whose native companion reads the whole output: nothing compiles here (the companion's own grammars
    // may still be pending, waited for at the first use as a deferred compile is); `continuation` is an assistant
    // prefix the companion accepts as tokens.
    [[nodiscard]] std::unique_ptr<GrammarSession> native_session(std::unique_ptr<GrammarStateConstraint> companion,
                                                                 std::span<const std::int32_t> continuation);
    // A model-owned grammar for a companion, cached as compile_model's (`build` runs only on a miss; Deferred defers
    // only the token-mask compile, as there).
    [[nodiscard]] std::shared_ptr<GrammarPart> compile_part(std::string_view identity,
                                                            const std::function<xgrammar::Grammar()>& build,
                                                            Compile mode = Compile::Now);
    // Each token's bytes (empty for special and invalid ids), shared with companions.
    [[nodiscard]] const std::shared_ptr<const std::vector<std::string>>& vocabulary() const noexcept;
    // All ids with nonempty bytes, including any spelled stop tokens, in lexicographic byte order.
    [[nodiscard]] std::vector<std::int32_t> tokens_by_spelling() const;
    // The tokens that end the output where a grammar may end.
    [[nodiscard]] const std::vector<std::int32_t>& eos() const noexcept;
    // Data a companion derives from the vocabulary, one per `key`: `make` builds it on first use, and every later
    // call (from any thread) shares it.
    template <class T, class Make>
    [[nodiscard]] std::shared_ptr<const T> derived(std::string_view key, Make&& make) const {
        return std::static_pointer_cast<const T>(
            derived_data(key, [&]() -> std::shared_ptr<const void> { return std::forward<Make>(make)(); }));
    }
    // A request check that keeps nothing (a schema checked as the request's although no grammar of it compiles):
    // `check` runs unless it already passed for `key`; it throws the request's error. The passed keys are kept up to
    // a bounded size, the oldest forgotten first (a forgotten key is checked again).
    void checked(std::string_view key, const std::function<void()>& check);
    // Reuse a successful parameter grammar before composition with other tools.
    // The key includes the format and every input affecting its language.
    [[nodiscard]] xgrammar::Grammar tool_body(std::string key, const std::function<xgrammar::Grammar()>& make);

private:
    [[nodiscard]] std::shared_ptr<const void>
    derived_data(std::string_view key, const std::function<std::shared_ptr<const void>()>& make) const;

    // Both compile() forms: the constraint's grammar, `frame` applied to it (none: as is), cached
    // under the constraint and `framing_key`.
    [[nodiscard]] std::unique_ptr<GrammarSession>
    compile_content(const OutputConstraint& constraint, std::string_view framing_key,
                    const std::function<xgrammar::Grammar(const xgrammar::Grammar&)>& frame,
                    std::string_view continuation, Compile mode);

    class Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace infernix::text

namespace infernix::testing {
// Fault injection for tests: the next deferred compile that reaches the compiler's queue throws std::bad_alloc where
// the queue grows (`enqueue`), or the next launch of a compiler worker throws std::system_error (`worker_launch`),
// as a host allocation or thread creation failing under memory pressure does; each fires once, false disarms.
void fail_next_grammar_enqueue(bool armed) noexcept;
void fail_next_grammar_worker_launch(bool armed) noexcept;
// The next deferred compile begins only after so many milliseconds; 0 disarms.
void delay_next_grammar_compile(int milliseconds) noexcept;
// Whether no compile has taken that delay yet.
[[nodiscard]] bool grammar_compile_delay_pending() noexcept;
} // namespace infernix::testing
