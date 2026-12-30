#include "text/grammar.h"
#include "text/json_schema.h"
#include "text/unicode.h"

#include <xgrammar/xgrammar.h>
#include "grammar_functor.h"
#include "grammar_impl.h"
#include "regex_converter.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <condition_variable>
#include <deque>
#include <future>
#include <atomic>
#include <mutex>
#include <new>
#include <stdexcept>
#include <system_error>
#include <thread>
#include <unordered_map>
#include <unordered_set>
#include <utility>

namespace infernix::text {
namespace {
std::atomic<bool> g_fail_enqueue{false};
std::atomic<bool> g_fail_worker{false};
std::atomic<int> g_delay_compile{0};

class WorkTimer {
public:
    WorkTimer(bool enabled, double& seconds) : seconds_(enabled ? &seconds : nullptr) {
        if (seconds_) started_ = std::chrono::steady_clock::now();
    }

    ~WorkTimer() {
        if (seconds_)
            *seconds_ +=
                std::chrono::duration<double>(std::chrono::steady_clock::now() - started_).count();
    }
private:
    double* seconds_;
    std::chrono::steady_clock::time_point started_;
};

ConstraintCacheAccess cache_access(xgrammar::CompilationCacheAccess access) {
    switch (access) {
    case xgrammar::CompilationCacheAccess::kHit:
        return ConstraintCacheAccess::Hit;
    case xgrammar::CompilationCacheAccess::kBuilt:
        return ConstraintCacheAccess::Built;
    case xgrammar::CompilationCacheAccess::kWaited:
        return ConstraintCacheAccess::Waited;
    }
    throw std::logic_error("invalid compilation cache observation");
}

void validate_utf8(std::string_view value) {
    for (std::size_t offset = 0; offset < value.size();) {
        offset += unicode_internal::utf8_codepoint_at(value, offset, "output constraint").length;
    }
}

// Text publication consumes Unicode scalar values, including in negated regex classes.
class ScalarRegex final : public xgrammar::GrammarMutator {
    int32_t VisitCharacterClass(const GrammarExpr& expression) final {
        using Range = xgrammar::GrammarBuilder::CharacterClassElement;
        std::vector<Range> ranges;
        const bool negative = expression[0] != 0;
        for (int i = 1; i < expression.size(); i += 2) {
            const int lo = expression[i], hi = expression[i + 1];
            if (negative) {
                ranges.push_back({lo, hi});
            } else {
                if (lo <= 0xd7ff) ranges.push_back({lo, std::min(hi, 0xd7ff)});
                if (hi >= 0xe000) ranges.push_back({std::max(lo, 0xe000), hi});
            }
        }
        if (negative) ranges.push_back({0xd800, 0xdfff});
        std::sort(ranges.begin(), ranges.end(),
                  [](const auto& a, const auto& b) { return a.lower < b.lower; });
        std::vector<Range> merged;
        for (const auto& range : ranges) {
            if (!merged.empty() && range.lower <= merged.back().upper + 1)
                merged.back().upper = std::max(merged.back().upper, range.upper);
            else
                merged.push_back(range);
        }
        return builder_->AddCharacterClass(merged, negative);
    }

    int32_t VisitCharacterClassStar(const GrammarExpr& expression) final {
        return builder_->AddRepeatFromExpr("scalar", VisitCharacterClass(expression), 0, -1);
    }
};

xgrammar::Grammar choice_grammar(const std::vector<std::string>& choices) {
    if (choices.empty()) throw std::invalid_argument("choice requires at least one string");
    xgrammar::GrammarBuilder builder;
    std::vector<int32_t> alternatives;
    alternatives.reserve(choices.size());
    for (const auto& value : choices) {
        validate_utf8(value);
        alternatives.push_back(builder.AddByteString(value));
    }
    return xgrammar::GrammarNormalizer::Apply(
        builder.Get(builder.AddRuleWithHint("root", builder.AddChoices(alternatives))));
}

std::string quoted(unsigned char c) {
    constexpr char hex[] = "0123456789abcdef";
    std::string result   = "\"\\x00\"";
    result[3]            = hex[c >> 4];
    result[4]            = hex[c & 15];
    return result;
}

// Free reasoning is any token but the close token (and the withheld token, if any); the close token
// then requires the separator. Its spelling in ordinary tokens stays reasoning, as in the output
// decoder. Concatenation keeps the user's rule names in their own namespace.
xgrammar::Grammar reasoning_prefix(const ReasoningFraming& framing) {
    const std::string close = std::to_string(*framing.close_token);
    std::string excluded    = close;
    if (framing.withheld_token) { excluded += ", " + std::to_string(*framing.withheld_token); }
    std::string source = "root ::= reasoning\nreasoning ::= ExcludeToken(" + excluded +
                         ") reasoning | Token(" + close + ")";
    for (unsigned char c : framing.separator) { source += " " + quoted(c); }
    return xgrammar::Grammar::FromEBNF(source + "\n");
}

// The compile-cache identity of a reasoning framing.
std::string framing_key(const ReasoningFraming& framing) {
    if (!framing.close_token) { return "-:"; }
    return std::to_string(*framing.close_token) + ":" + std::to_string(framing.separator.size()) +
           ":" + std::string(framing.separator) + ":" +
           (framing.withheld_token ? std::to_string(*framing.withheld_token) : "-");
}

// A request's GBNF free text (ExcludeToken) beside a model's reserved protocol tokens: it excludes
// them as well, so the content never writes the model's framing.
class ReservedExclusion final : public xgrammar::GrammarMutator {
public:
    explicit ReservedExclusion(const std::vector<std::int32_t>& reserved) : reserved_(reserved) {}

private:
    int32_t VisitExcludeToken(const GrammarExpr& expression) final {
        std::vector<int32_t> ids(expression.begin(), expression.end());
        for (const std::int32_t id : reserved_) {
            if (std::find(ids.begin(), ids.end(), id) == ids.end()) { ids.push_back(id); }
        }
        return builder_->AddExcludeTokenSet(ids);
    }

    const std::vector<std::int32_t>& reserved_;
};

void validate(const xgrammar::Grammar& grammar, const std::vector<std::string>& vocab,
              const std::vector<std::int32_t>& eos, const std::vector<std::int32_t>& reserved) {
    for (int i = 0; i < grammar->NumRules(); ++i) {
        const auto& rule = grammar->GetRule(i);
        if (rule.max_tokens >= 0 || rule.max_chars >= 0 || !rule.capture_name.empty() ||
            rule.is_lazy || rule.temperature || grammar->GetSuffixStopInfo(i)) {
            throw std::invalid_argument(
                "GBNF rules cannot set budgets, captures, lazy matching or temperature");
        }
    }
    using Type = xgrammar::Grammar::Impl::GrammarExprType;
    for (int i = 0; i < grammar->NumGrammarExprs(); ++i) {
        const auto expression = grammar->GetGrammarExpr(i);
        if (expression.type == Type::kTagDispatch || expression.type == Type::kTokenTagDispatch ||
            expression.type == Type::kRegex || expression.type == Type::kSubstring) {
            throw std::invalid_argument("grammar uses an extension outside the GBNF contract");
        }
        if (expression.type == Type::kToken || expression.type == Type::kExcludeToken) {
            for (int id : expression) {
                if (id < 0 || static_cast<std::size_t>(id) >= vocab.size() || vocab[id].empty() ||
                    std::find(eos.begin(), eos.end(), id) != eos.end() ||
                    std::find(reserved.begin(), reserved.end(), id) != reserved.end()) {
                    throw std::invalid_argument(
                        "GBNF token references must name ordinary vocabulary tokens");
                }
            }
        }
    }
}
} // namespace

RequestErrorKind constraint_error_kind(OutputConstraintKind kind) {
    switch (kind) {
    case OutputConstraintKind::Grammar:
        return RequestErrorKind::InvalidGrammar;
    case OutputConstraintKind::Choice:
        return RequestErrorKind::InvalidChoice;
    case OutputConstraintKind::Regex:
        return RequestErrorKind::InvalidRegex;
    case OutputConstraintKind::JsonObject:
    case OutputConstraintKind::JsonSchema:
        return RequestErrorKind::InvalidJsonSchema;
    }
    throw std::invalid_argument("unknown output constraint kind");
}

namespace {
// Threads one cold compile's token-mask pass runs on: a quarter of the hardware threads, at most 8, so a compile
// beside an offloaded model's CPU expert team takes a minority of the cores. A 20-tool Qwen tool grammar (when it
// still held its tools: since RE-01 stage 3 a tool set compiles only its strict tools' values grammar) on the
// RTX 5090 machine (32 threads): 0.78 s on one thread, 0.14 s on 8, 0.11-0.13 s on 16 (QH-01, 2026-11-16). Served
// (FP4-Local, every expert in RAM, a neighbour decoding, 20 fresh tools, 2026-12-03): 0.35 s on 8 threads against
// 2.34 s on one, the requester's first token ~1.0 s sooner; the neighbour's token gap rose 4-6.5 % while a compile
// ran (~15-25 ms of its decode a new tool set), level on one thread.
int grammar_compile_threads() {
    return static_cast<int>(std::clamp(std::thread::hardware_concurrency() / 4U, 1U, 8U));
}
} // namespace

// A deferred compile's result, made on a compiler worker.
struct DeferredGrammar {
    xgrammar::CompiledGrammar grammar;
    double seconds;
    ConstraintCacheAccess cache;
};

// Held by every session that waits for a deferred compile: when the last of them is gone (its request ended, or was
// cancelled), the compile is cancelled, which frees its worker for the next one.
struct Demand {
    std::shared_ptr<xgrammar::CompileProgress> progress;
    explicit Demand(std::shared_ptr<xgrammar::CompileProgress> of) : progress(std::move(of)) {}
    Demand(const Demand&)            = delete;
    Demand& operator=(const Demand&) = delete;
    ~Demand() { progress->cancelled.store(true, std::memory_order_relaxed); }
};

// The deferred compile a request takes: its own, or one another request's compile of the same key that is still
// queued or running, which it shares (joined: it reports waited and no compile time of its own).
struct Deferral {
    std::shared_future<DeferredGrammar> compile;
    std::shared_ptr<const xgrammar::CompileProgress> progress;
    std::shared_ptr<const Demand> demand;
    bool joined = false;
};

// Whether a running compile's masks still to make take more than GrammarSession::kSoonSeconds at the rate of those made.
bool slow_compile(const xgrammar::CompileProgress& progress) noexcept {
    const double total = progress.total.load(std::memory_order_acquire), done = progress.done.load(std::memory_order_relaxed);
    if (total == 0.0 || done == 0.0) { return true; }
    const auto now       = std::chrono::steady_clock::now().time_since_epoch() / std::chrono::nanoseconds(1);
    const double elapsed = static_cast<double>(now - progress.began_ns.load(std::memory_order_relaxed)) * 1e-9;
    return elapsed * (total - done) / done > GrammarSession::kSoonSeconds;
}

class GrammarCompiler::Impl {
public:
    // The workers deferred compiles run on: the vendored compiler admits two cold compiles at once.
    static constexpr std::size_t kWorkers = 2;

    Impl(std::vector<std::string> vocab_, std::vector<std::int32_t> eos_, std::size_t bytes,
         std::vector<std::int32_t> reserved_)
        : vocab(std::make_shared<const std::vector<std::string>>(std::move(vocab_))),
          eos(std::move(eos_)), reserved(std::move(reserved_)),
          tokenizer(*vocab, xgrammar::VocabType::RAW, static_cast<int>(vocab->size()), eos),
          compiler(tokenizer, grammar_compile_threads(), true, static_cast<std::int64_t>(bytes)) {}

    ~Impl() {
        {
            std::lock_guard lock(jobs_mutex);
            stopping = true;
            for (auto& [key, one] : running) { one.progress->cancelled.store(true, std::memory_order_relaxed); }
        }
        jobs_ready.notify_all();
        for (auto& worker : workers) { worker.join(); }
        // Compiles still queued are destroyed unrun: their sessions see a broken promise.
    }

    // A deferred compile of `key`: the one another request's compile of the key is (queued or on a worker), shared;
    // nullopt when the cache holds the key (a hit, or a synchronous compile in flight), for the caller's synchronous
    // path; else a new one of build()'s grammar, built and validated here on the caller's thread. The library's own
    // in-flight entry exists only once a worker starts the compile; `running` covers the queued wait as well, so a
    // key is never compiled twice and only its first request reports a build. One whose requests have all gone is ending
    // (Demand): a new request of its key gets a compile of its own, which begins when that one has ended. A compile error
    // the library reports becomes a RequestError of `error_kind` when one is given, as compile()'s own path reports it.
    std::optional<Deferral> defer(const std::string& key, const std::function<xgrammar::Grammar()>& build,
                                  std::optional<RequestErrorKind> error_kind) {
        {
            std::lock_guard lock(jobs_mutex);
            bool ending = false;
            if (auto shared = join(key, ending)) { return shared; }
            if (!ending && compiler.HasCachedGrammar(key)) { return std::nullopt; }
        }
        auto grammar  = build(); // outside the lock: an error leaves nothing behind
        auto progress = std::make_shared<xgrammar::CompileProgress>();
        std::packaged_task<DeferredGrammar()> job(
            [this, key, grammar = std::move(grammar), error_kind, progress]() {
                // Once the cache holds the result (or the compile failed), later requests of the key read the cache.
                struct Finished {
                    Impl& impl;
                    const std::string& key;
                    const xgrammar::CompileProgress* own;
                    ~Finished() {
                        std::lock_guard lock(impl.jobs_mutex);
                        // Not a later compile's of this key.
                        if (const auto found = impl.running.find(key); found != impl.running.end() && found->second.progress.get() == own) { impl.running.erase(found); }
                    }
                } finished{*this, key, progress.get()};
                if (const int delay = g_delay_compile.exchange(0); delay != 0) {
                    const auto until = std::chrono::steady_clock::now() + std::chrono::milliseconds(delay);
                    while (std::chrono::steady_clock::now() < until && !progress->cancelled.load(std::memory_order_relaxed)) {
                        std::this_thread::sleep_for(std::chrono::milliseconds(5));
                    }
                }
                const auto started = std::chrono::steady_clock::now();
                xgrammar::CompilationCacheAccess access;
                auto compiled = [&] {
                    for (;;) {
                        try {
                            if (progress->cancelled.load(std::memory_order_relaxed)) { throw xgrammar::CompileCancelled(); }
                            return compiler.CompileCachedGrammar(key, [&] { return grammar; }, &access, progress.get());
                        } catch (const xgrammar::LogFatalError& error) {
                            if (!error_kind) { throw; }
                            throw RequestError(*error_kind, error.what());
                        } catch (const xgrammar::CompileCancelled&) {
                            // Its own, or that of the compile of this key it joined, which was ending: then again, for itself.
                            if (progress->cancelled.load(std::memory_order_relaxed)) { throw; }
                        }
                    }
                }();
                return DeferredGrammar{
                    std::move(compiled),
                    std::chrono::duration<double>(std::chrono::steady_clock::now() - started).count(),
                    cache_access(access)};
            });
        auto result       = job.get_future().share();
        const auto demand = std::make_shared<const Demand>(progress);
        {
            std::lock_guard lock(jobs_mutex);
            if (stopping) { throw std::logic_error("grammar compiler is stopping"); }
            // Another request may have taken the key while this one built its grammar.
            bool ending = false;
            if (auto shared = join(key, ending)) { return shared; }
            if (!ending && compiler.HasCachedGrammar(key)) { return std::nullopt; }
            // The key, the queue entry and a worker to take it are one transaction: a failure leaves no key naming a
            // compile that never runs, or a queued compile no worker will take.
            if (g_fail_enqueue.exchange(false)) { throw std::bad_alloc(); }
            jobs.push_back(std::move(job));
            try {
                running.insert_or_assign(key, Running{result, progress, demand}); // in place of one that is ending
            } catch (...) {
                jobs.pop_back();
                throw;
            }
            if (workers.size() < kWorkers && jobs.size() > idle) {
                try {
                    if (g_fail_worker.exchange(false)) {
                        throw std::system_error(std::make_error_code(std::errc::resource_unavailable_try_again));
                    }
                    workers.emplace_back([this] { work(); });
                } catch (...) {
                    // An existing worker takes the queued compile; with none, nobody would.
                    if (workers.empty()) {
                        running.erase(key);
                        jobs.pop_back();
                        throw;
                    }
                }
            }
        }
        jobs_ready.notify_one();
        return Deferral{std::move(result), std::move(progress), demand, false};
    }

    // The synchronous path: `key` compiled now, waiting for the deferred compile of it another request runs if there
    // is one (waited), else through the library's cache.
    xgrammar::CompiledGrammar compile_now(const std::string& key, const std::function<xgrammar::Grammar()>& build,
                                          ConstraintCacheAccess& access) {
        std::optional<Deferral> shared;
        {
            std::lock_guard lock(jobs_mutex);
            bool ending = false;
            shared      = join(key, ending);
        }
        if (shared) {
            auto compiled = shared->compile.get().grammar;
            access        = ConstraintCacheAccess::Waited;
            return compiled;
        }
        for (;;) {
            try {
                xgrammar::CompilationCacheAccess library;
                auto compiled = compiler.CompileCachedGrammar(key, build, &library);
                access        = cache_access(library);
                return compiled;
            } catch (const xgrammar::CompileCancelled&) {} // a deferred compile of this key that was ending: again, for itself
        }
    }

    std::shared_ptr<const std::vector<std::string>> vocab;
    std::vector<std::int32_t> eos;
    std::vector<std::int32_t> reserved;
    std::mutex derived_mutex;
    std::unordered_map<std::string, std::shared_ptr<const void>> derived;
    // checked()'s passed keys, oldest first, and their bytes (bounded by kCheckedBytes).
    static constexpr std::size_t kCheckedBytes = std::size_t{4} << 20;
    std::mutex checked_mutex;
    std::unordered_set<std::string> checked;
    std::deque<std::string> checked_order;
    std::size_t checked_bytes = 0;
    struct Body {
        std::string key;
        xgrammar::Grammar grammar;
        std::size_t bytes;
    };
    std::mutex bodies_mutex;
    std::deque<Body> bodies;
    std::size_t body_bytes = 0;
    xgrammar::TokenizerInfo tokenizer;
    xgrammar::GrammarCompiler compiler;

private:
    // Under jobs_mutex: the key's deferred compile, shared with the requests that wait for it. None, with `ending` set, when
    // they have all gone.
    std::optional<Deferral> join(const std::string& key, bool& ending) {
        const auto found = running.find(key);
        if (found == running.end()) { return std::nullopt; }
        auto demand = found->second.demand.lock();
        if (!demand) {
            ending = true;
            return std::nullopt;
        }
        return Deferral{found->second.compile, found->second.progress, std::move(demand), true};
    }

    void work() {
        std::unique_lock lock(jobs_mutex);
        for (;;) {
            ++idle;
            jobs_ready.wait(lock, [&] { return stopping || !jobs.empty(); });
            --idle;
            if (stopping) { return; }
            auto job = std::move(jobs.front());
            jobs.pop_front();
            lock.unlock();
            job(); // a compile error is stored in the job's future
            lock.lock();
        }
    }

    std::mutex jobs_mutex;
    std::condition_variable jobs_ready;
    std::deque<std::packaged_task<DeferredGrammar()>> jobs;
    // The deferred compiles queued or running, by key, until the cache holds their result.
    struct Running {
        std::shared_future<DeferredGrammar> compile;
        std::shared_ptr<xgrammar::CompileProgress> progress;
        std::weak_ptr<const Demand> demand; // the waiting requests'
    };
    std::unordered_map<std::string, Running> running;
    std::size_t idle = 0;
    bool stopping    = false;
    std::vector<std::thread> workers;
};

class GrammarSession::Impl {
public:
    Impl(const xgrammar::CompiledGrammar& grammar, int vocab)
        : matcher(std::in_place, grammar), vocabulary(vocab), words((vocab + 31) / 32) {}

    Impl(Deferral compile, int vocab)
        : deferred(std::move(compile.compile)), progress(std::move(compile.progress)), demand(std::move(compile.demand)), joined(compile.joined),
          vocabulary(vocab), words((vocab + 31) / 32) {
        observed.cache = joined ? ConstraintCacheAccess::Waited : ConstraintCacheAccess::Built;
    }

    // A native session (GrammarCompiler::native_session): no matcher, the companion reads the whole output.
    Impl(std::unique_ptr<GrammarStateConstraint> reader, int vocab)
        : vocabulary(vocab), words((vocab + 31) / 32), companion(std::move(reader)), native(true) {}

    std::optional<xgrammar::GrammarMatcher> matcher;
    // A deferred compile until the matcher exists (or the compile failed).
    std::shared_future<DeferredGrammar> deferred;
    std::shared_ptr<const xgrammar::CompileProgress> progress; // of that compile
    std::shared_ptr<const Demand> demand;                      // keeps it going
    bool joined = false; // the deferred compile is another request's
    std::exception_ptr failure;
    int vocabulary;
    std::size_t words;
    int tentative = 0; // the matcher's steps since the last confirm (its rollback)
    std::vector<std::uint32_t> closed_mask; // fill()'s: the tokens after an implied closing
    std::unique_ptr<GrammarStateConstraint> companion;
    bool native   = false; // no matcher: the companion reads the whole output
    bool prepared = false; // the companion's own compiles were waited for
    ConstraintObservation observed;

    [[nodiscard]] bool compiling() const noexcept {
        return !native && !matcher && deferred.valid() && deferred.wait_for(std::chrono::seconds(0)) != std::future_status::ready;
    }
    [[nodiscard]] bool pending() const noexcept {
        return !failure && (compiling() || (companion && !prepared && companion->pending()));
    }
    [[nodiscard]] bool slow() const noexcept {
        return !failure && ((compiling() && slow_compile(*progress)) || (companion && !prepared && companion->slow()));
    }

    // Whether the session reads: its matcher made from the deferred compile at first use (waiting for it), and the
    // companion's own compiles waited for; false if a compile failed.
    bool ready() {
        if (prepared && (native || matcher)) { return true; }
        if (failure || (!native && !matcher && !deferred.valid())) { return false; }
        const auto started = std::chrono::steady_clock::now();
        const bool waits   = pending();
        try {
            if (!native && !matcher) {
                const DeferredGrammar& done = deferred.get();
                matcher.emplace(done.grammar);
                if (!joined) {
                    observed.cache = done.cache;
                    if (observed.timings_collected) { observed.compile_seconds = done.seconds; }
                }
            }
            if (companion) { companion->prepare(); }
            prepared = true;
        } catch (...) {
            failure = std::current_exception();
            matcher.reset();
        }
        if (waits && observed.timings_collected) {
            observed.wait_seconds +=
                std::chrono::duration<double>(std::chrono::steady_clock::now() - started).count();
        }
        deferred = {};
        return !failure && (native || matcher);
    }

    [[nodiscard]] bool terminated() const { return native ? companion->terminated() : matcher->IsTerminated(); }

    // The state's fixed mask (a native companion's), or null.
    [[nodiscard]] const std::uint32_t* constant() const noexcept { return native ? companion->constant() : nullptr; }

    void rollback(int steps) {
        if (!native && steps > 0) { matcher->Rollback(steps); }
    }

    // Advances by one token: the matcher, unless the companion takes the token as text, then the
    // companion (a native session: the companion alone). Refused (nothing advanced): nullopt; else
    // the matcher's steps a discard undoes (a native session's are its companion's).
    std::optional<int> advance(std::int32_t token) {
        if (native) { return companion->accept(token) ? std::optional<int>(1) : std::nullopt; }
        const bool literal = companion && companion->literal(token);
        int steps = 0;
        if (!literal) {
            if (matcher->IsTerminated()) { return std::nullopt; }
            if (matcher->AcceptToken(token)) {
                steps = 1;
            } else if (accept_closing()) {
                if (!matcher->AcceptToken(token)) {
                    matcher->Rollback(1);
                    return std::nullopt;
                }
                steps = 2;
            } else {
                return std::nullopt;
            }
        }
        if (companion && !companion->accept(token)) {
            rollback(steps);
            return std::nullopt;
        }
        return steps;
    }

    // Takes the closing bytes the output may leave out here (GrammarStateConstraint::implied_closing), one step of the matcher.
    bool accept_closing() {
        const std::string_view closing = companion ? companion->implied_closing() : std::string_view();
        return !closing.empty() && matcher->AcceptString(std::string(closing));
    }

    void fill_from_matcher(std::span<std::uint32_t> target) {
        std::int64_t shape[] = {1, static_cast<std::int64_t>(words)};
        DLTensor tensor{target.data(), {kDLCPU, 0}, 2, {kDLInt, 32, 1}, shape, nullptr, 0};
        matcher->FillNextTokenBitmask(&tensor);
        if (vocabulary % 32) { target.back() &= (1u << (vocabulary % 32)) - 1u; }
    }

    // The mask of the tokens allowed next; false when none is.
    bool fill(std::span<std::uint32_t> target) {
        if (native) { return companion->fill(target); }
        if (matcher->IsTerminated()) {
            std::fill(target.begin(), target.end(), 0);
            return false;
        }
        fill_from_matcher(target);
        if (companion) { companion->filter(target); }
        if (accept_closing()) {
            closed_mask.resize(words);
            fill_from_matcher(closed_mask);
            matcher->Rollback(1);
            for (std::size_t word = 0; word < words; ++word) { target[word] |= closed_mask[word]; }
        }
        return std::any_of(target.begin(), target.end(), [](std::uint32_t word) { return word != 0; });
    }
};

class GrammarPart::Impl {
public:
    Impl(const xgrammar::CompiledGrammar& compiled, int vocab) : grammar(compiled), vocabulary(vocab) {}
    Impl(Deferral compile, int vocab)
        : deferred(std::move(compile.compile)), progress(std::move(compile.progress)), demand(std::move(compile.demand)), joined(compile.joined),
          vocabulary(vocab), cache(joined ? ConstraintCacheAccess::Waited : ConstraintCacheAccess::Built) {}

    std::optional<xgrammar::CompiledGrammar> grammar;
    std::shared_future<DeferredGrammar> deferred; // until the deferred compile is taken up
    std::shared_ptr<const xgrammar::CompileProgress> progress;
    std::shared_ptr<const Demand> demand;         // keeps it going
    bool joined = false;                          // the deferred compile is another request's
    std::exception_ptr failure;
    int vocabulary;
    ConstraintCacheAccess cache = ConstraintCacheAccess::Hit;
    double seconds              = 0.0;

    const xgrammar::CompiledGrammar& ready() {
        if (grammar) { return *grammar; }
        if (failure) { std::rethrow_exception(failure); }
        try {
            const DeferredGrammar& done = deferred.get();
            grammar.emplace(done.grammar);
            if (!joined) {
                cache   = done.cache;
                seconds = done.seconds;
            }
        } catch (...) {
            failure  = std::current_exception();
            deferred = {};
            throw;
        }
        deferred = {};
        return *grammar;
    }
};

struct GrammarPart::Matcher::Impl {
    xgrammar::GrammarMatcher matcher;
    int vocabulary;
};

GrammarPart::GrammarPart(std::unique_ptr<Impl> impl) : impl_(std::move(impl)) {}
GrammarPart::~GrammarPart() = default;

bool GrammarPart::pending() const noexcept {
    return !impl_->grammar && !impl_->failure && impl_->deferred.valid() &&
           impl_->deferred.wait_for(std::chrono::seconds(0)) != std::future_status::ready;
}

bool GrammarPart::slow() const noexcept { return pending() && slow_compile(*impl_->progress); }

void GrammarPart::prepare() { (void)impl_->ready(); }

ConstraintCacheAccess GrammarPart::cache() const noexcept { return impl_->cache; }

double GrammarPart::compile_seconds() const noexcept { return impl_->seconds; }

std::unique_ptr<GrammarPart::Matcher> GrammarPart::try_matcher(std::string_view prefix) {
    auto impl = std::make_unique<Matcher::Impl>(Matcher::Impl{xgrammar::GrammarMatcher(impl_->ready()), impl_->vocabulary});
    if (!prefix.empty() && !impl->matcher.AcceptString(std::string(prefix))) { return nullptr; }
    return std::unique_ptr<Matcher>(new Matcher(std::move(impl)));
}

std::unique_ptr<GrammarPart::Matcher> GrammarPart::matcher(std::string_view prefix) {
    auto matcher = try_matcher(prefix);
    if (!matcher) { throw std::logic_error("a grammar part does not admit its reading's prefix"); }
    return matcher;
}

GrammarPart::Matcher::Matcher(std::unique_ptr<Impl> impl) : impl_(std::move(impl)) {}
GrammarPart::Matcher::~Matcher() = default;

bool GrammarPart::Matcher::accept(std::string_view bytes) { return impl_->matcher.AcceptString(std::string(bytes)); }

bool GrammarPart::Matcher::complete() const { return impl_->matcher.IsCompleted(); }

void GrammarPart::Matcher::rollback(int steps) {
    if (steps > 0) { impl_->matcher.Rollback(steps); }
}

void GrammarPart::Matcher::fill(std::span<std::uint32_t> mask) {
    const auto words = static_cast<std::size_t>((impl_->vocabulary + 31) / 32);
    if (mask.size() != words) { throw std::logic_error("a grammar part's mask has the wrong size"); }
    std::int64_t shape[] = {1, static_cast<std::int64_t>(words)};
    DLTensor tensor{mask.data(), {kDLCPU, 0}, 2, {kDLInt, 32, 1}, shape, nullptr, 0};
    impl_->matcher.FillNextTokenBitmask(&tensor);
    if (impl_->vocabulary % 32) { mask.back() &= (1u << (impl_->vocabulary % 32)) - 1u; }
}

std::unique_ptr<GrammarPart::Matcher> GrammarPart::Matcher::fork() const {
    return std::unique_ptr<Matcher>(new Matcher(std::make_unique<Impl>(Impl{impl_->matcher.Fork(), impl_->vocabulary})));
}

GrammarCompiler::GrammarCompiler(std::vector<std::string> vocab, std::vector<std::int32_t> eos,
                                 std::size_t bytes, std::vector<std::int32_t> reserved)
    : impl_(std::make_unique<Impl>(std::move(vocab), std::move(eos), bytes, std::move(reserved))) {
    for (const std::int32_t id : impl_->reserved) {
        if (id < 0 || static_cast<std::size_t>(id) >= impl_->vocab->size() || (*impl_->vocab)[id].empty()) {
            throw std::invalid_argument("a reserved grammar token needs a spelling in the vocabulary");
        }
    }
}

GrammarCompiler::~GrammarCompiler() = default;

const std::shared_ptr<const std::vector<std::string>>& GrammarCompiler::vocabulary() const noexcept {
    return impl_->vocab;
}

std::vector<std::int32_t> GrammarCompiler::tokens_by_spelling() const {
    // XGrammar sorted this RAW vocabulary when the compiler was built. Its index
    // omits stops, which can have ordinary bytes in a model's own framing.
    const auto& sorted = impl_->tokenizer.GetSortedDecodedVocab();
    const auto& stops  = impl_->tokenizer.GetStopTokenIds();
    const auto& vocab  = *impl_->vocab;
    std::vector<std::int32_t> ids;
    ids.reserve(sorted.size() + stops.size());
    for (const auto& item : sorted) { ids.push_back(item.first); }
    for (const auto id : stops) {
        if (!vocab[static_cast<std::size_t>(id)].empty()) { ids.push_back(id); }
    }
    if (ids.size() != sorted.size()) {
        const auto less = [&](std::int32_t a, std::int32_t b) {
            return vocab[static_cast<std::size_t>(a)] < vocab[static_cast<std::size_t>(b)];
        };
        const auto middle = ids.begin() + static_cast<std::ptrdiff_t>(sorted.size());
        std::sort(middle, ids.end(), less);
        std::inplace_merge(ids.begin(), middle, ids.end(), less);
    }
    return ids;
}

const std::vector<std::int32_t>& GrammarCompiler::eos() const noexcept { return impl_->eos; }

std::shared_ptr<const void>
GrammarCompiler::derived_data(std::string_view key, const std::function<std::shared_ptr<const void>()>& make) const {
    const std::lock_guard lock(impl_->derived_mutex);
    auto found = impl_->derived.find(std::string(key));
    if (found == impl_->derived.end()) { found = impl_->derived.emplace(std::string(key), make()).first; }
    return found->second;
}

std::unique_ptr<GrammarSession>
GrammarCompiler::compile_model(std::string_view identity,
                               const std::function<xgrammar::Grammar()>& build,
                               const ReasoningFraming& reasoning,
                               std::span<const std::int32_t> continuation,
                               std::unique_ptr<GrammarStateConstraint> companion, Compile mode) {
    const std::string key = "model:" + framing_key(reasoning) + std::string(identity);
    const auto framed     = [&] {
        auto grammar = build();
        return reasoning.close_token
                   ? xgrammar::Grammar::Concat({reasoning_prefix(reasoning), grammar})
                   : grammar;
    };
    const int vocabulary = static_cast<int>(impl_->vocab->size());
    std::unique_ptr<GrammarSession::Impl> session;
    if (mode == Compile::Deferred && continuation.empty()) {
        if (auto deferral = impl_->defer(key, framed, std::nullopt)) {
            session = std::make_unique<GrammarSession::Impl>(std::move(*deferral), vocabulary);
        }
    }
    if (!session) {
        ConstraintCacheAccess access;
        auto compiled = impl_->compile_now(key, framed, access);
        session       = std::make_unique<GrammarSession::Impl>(compiled, vocabulary);
        session->observed.cache = access;
    }
    session->companion = std::move(companion);
    // A continuation is read now, by the companion's own grammars too.
    if (session->companion && !continuation.empty()) { session->companion->prepare(); }
    for (const std::int32_t token : continuation) {
        if (!session->advance(token))
            throw RequestError(RequestErrorKind::InvalidToolConstraint,
                               "assistant continuation is not a prefix of the tool grammar");
    }
    if (session->companion) { session->companion->confirm(); }
    return std::unique_ptr<GrammarSession>(new GrammarSession(std::move(session)));
}

std::unique_ptr<GrammarSession>
GrammarCompiler::native_session(std::unique_ptr<GrammarStateConstraint> companion,
                                std::span<const std::int32_t> continuation) {
    if (!companion || !companion->native()) { throw std::logic_error("a native session needs a native companion"); }
    auto session = std::make_unique<GrammarSession::Impl>(std::move(companion), static_cast<int>(impl_->vocab->size()));
    // A continuation is read now, by the companion's own grammars too.
    if (!continuation.empty()) { session->companion->prepare(); }
    for (const std::int32_t token : continuation) {
        if (!session->advance(token))
            throw RequestError(RequestErrorKind::InvalidToolConstraint,
                               "assistant continuation is not a prefix of the tool grammar");
    }
    session->companion->confirm();
    return std::unique_ptr<GrammarSession>(new GrammarSession(std::move(session)));
}

xgrammar::Grammar GrammarCompiler::tool_body(std::string key, const std::function<xgrammar::Grammar()>& make) {
    constexpr std::size_t budget = std::size_t{4} << 20;
    if (key.size() > budget) { return make(); }
    const auto find = [&] { return std::ranges::find(impl_->bodies, key, &Impl::Body::key); };
    {
        const std::lock_guard lock(impl_->bodies_mutex);
        if (const auto it = find(); it != impl_->bodies.end()) { return it->grammar; }
    }
    // A failure belongs to this declaration. Never share it with a
    // request that names another tool or uses another source index.
    auto grammar = make();
    const auto bytes = sizeof(Impl::Body) + key.size() + MemorySize(*grammar.ImplPtr());
    if (bytes <= budget) {
        const std::lock_guard lock(impl_->bodies_mutex);
        if (find() == impl_->bodies.end()) {
            impl_->bodies.push_back({std::move(key), grammar, bytes});
            impl_->body_bytes += bytes;
            while (impl_->body_bytes > budget || impl_->bodies.size() > 64) {
                impl_->body_bytes -= impl_->bodies.front().bytes;
                impl_->bodies.pop_front();
            }
        }
    }
    return grammar;
}

void GrammarCompiler::checked(std::string_view key, const std::function<void()>& check) {
    {
        const std::lock_guard lock(impl_->checked_mutex);
        if (impl_->checked.contains(std::string(key))) { return; }
    }
    check(); // outside the lock: a request error leaves nothing behind
    const std::lock_guard lock(impl_->checked_mutex);
    // A key that alone exceeds the byte budget is never retained (DR-696); the eviction record is made before the key is
    // visible, so a failure cannot leave a visible key outside the bookkeeping.
    if (key.size() > Impl::kCheckedBytes || impl_->checked.contains(std::string(key))) { return; }
    impl_->checked_order.emplace_back(key);
    impl_->checked_bytes += key.size();
    impl_->checked.emplace(key);
    while (impl_->checked_bytes > Impl::kCheckedBytes && impl_->checked_order.size() > 1) {
        impl_->checked_bytes -= impl_->checked_order.front().size();
        impl_->checked.erase(impl_->checked_order.front());
        impl_->checked_order.pop_front();
    }
}

bool GrammarStateConstraint::fill(std::span<std::uint32_t>) {
    throw std::logic_error("only a native grammar companion fills masks");
}

std::shared_ptr<GrammarPart> GrammarCompiler::compile_part(std::string_view identity,
                                                           const std::function<xgrammar::Grammar()>& build,
                                                           Compile mode) {
    const std::string key = "part:" + std::string(identity);
    const int vocabulary  = static_cast<int>(impl_->vocab->size());
    if (mode == Compile::Deferred) {
        if (auto deferral = impl_->defer(key, build, std::nullopt)) {
            return std::shared_ptr<GrammarPart>(
                new GrammarPart(std::make_unique<GrammarPart::Impl>(std::move(*deferral), vocabulary)));
        }
    }
    ConstraintCacheAccess access;
    auto compiled = impl_->compile_now(key, build, access);
    auto part     = std::make_unique<GrammarPart::Impl>(compiled, vocabulary);
    part->cache   = access;
    return std::shared_ptr<GrammarPart>(new GrammarPart(std::move(part)));
}

std::unique_ptr<GrammarSession> GrammarCompiler::compile(const OutputConstraint& constraint,
                                                         const ReasoningFraming& reasoning,
                                                         std::string_view continuation,
                                                         Compile mode) {
    if (!reasoning.close_token) { return compile_content(constraint, framing_key(reasoning), {}, continuation, mode); }
    return compile_content(
        constraint, framing_key(reasoning),
        [&](const xgrammar::Grammar& content) {
            return xgrammar::Grammar::Concat({reasoning_prefix(reasoning), content});
        },
        continuation, mode);
}

std::unique_ptr<GrammarSession> GrammarCompiler::compile_framed(const OutputConstraint& constraint,
                                                                const ContentFraming& framing,
                                                                Compile mode) {
    if (!framing.wrap) { throw std::invalid_argument("a content framing needs its wrap"); }
    // "framed:" keeps these keys apart from the reasoning framings' ("-:" or a close token's id).
    return compile_content(constraint, "framed:" + std::string(framing.key) + ":", framing.wrap, {}, mode);
}

std::unique_ptr<GrammarSession>
GrammarCompiler::compile_content(const OutputConstraint& constraint, std::string_view framing,
                                 const std::function<xgrammar::Grammar(const xgrammar::Grammar&)>& frame,
                                 std::string_view continuation, Compile mode) {
    const auto error_kind = constraint_error_kind(constraint.kind);
    try {
        auto choices = constraint.choices;
        if (constraint.kind == OutputConstraintKind::Choice) {
            if (!constraint.source.empty())
                throw std::invalid_argument("choice uses literal alternatives, not source text");
            std::sort(choices.begin(), choices.end());
            choices.erase(std::unique(choices.begin(), choices.end()), choices.end());
        } else if (!choices.empty()) {
            throw std::invalid_argument("literal alternatives require a choice constraint");
        }
        std::string key = std::to_string(static_cast<int>(constraint.kind)) + ":" +
                          std::string(framing) + constraint.source;
        for (const auto& value : choices) key += std::to_string(value.size()) + ":" + value;
        const auto build = [&] {
            auto grammar = [&]() -> xgrammar::Grammar {
                if (constraint.kind == OutputConstraintKind::Grammar) {
                    auto parsed = xgrammar::Grammar::FromEBNF(constraint.source, "root");
                    validate(parsed, *impl_->vocab, impl_->eos, impl_->reserved);
                    if (!impl_->reserved.empty()) { parsed = ReservedExclusion(impl_->reserved).Apply(parsed); }
                    return parsed;
                } else if (constraint.kind == OutputConstraintKind::Choice) {
                    return choice_grammar(choices);
                } else if (constraint.kind == OutputConstraintKind::Regex) {
                    validate_utf8(constraint.source);
                    return xgrammar::GrammarNormalizer::Apply(
                        ScalarRegex().Apply(xgrammar::Grammar::FromRegex(
                            xgrammar::NormalizeRegexPattern(constraint.source, true))));
                } else {
                    return build_json_grammar(constraint);
                }
            }();
            return frame ? frame(grammar) : grammar;
        };
        const int vocabulary = static_cast<int>(impl_->vocab->size());
        if (mode == Compile::Deferred && continuation.empty()) {
            if (auto deferral = impl_->defer(key, build, error_kind)) {
                return std::unique_ptr<GrammarSession>(
                    new GrammarSession(std::make_unique<GrammarSession::Impl>(std::move(*deferral), vocabulary)));
            }
        }
        ConstraintCacheAccess access;
        auto compiled = impl_->compile_now(key, build, access);
        auto session  = std::make_unique<GrammarSession::Impl>(compiled, vocabulary);
        session->observed.cache = access;
        if (!continuation.empty() && !session->matcher->AcceptString(std::string(continuation))) {
            throw std::invalid_argument("assistant continuation is not a prefix of the grammar");
        }
        return std::unique_ptr<GrammarSession>(new GrammarSession(std::move(session)));
    } catch (const xgrammar::JSONSchemaCompileError& error) {
        RequestErrorKind kind = RequestErrorKind::InvalidJsonSchema;
        if (error.kind == xgrammar::SchemaErrorType::kUnsupportedSchema)
            kind = RequestErrorKind::UnsupportedJsonSchema;
        else if (error.kind == xgrammar::SchemaErrorType::kUnsatisfiableSchema)
            kind = RequestErrorKind::UnsatisfiableJsonSchema;
        throw RequestError(kind,
                           std::string(error.what()) + " at " +
                               (error.pointer.empty() ? "/" : error.pointer),
                           error.pointer);
    } catch (const xgrammar::LogFatalError& error) {
        throw RequestError(error_kind, error.what());
    } catch (const RequestError&) { throw; } catch (const std::invalid_argument& error) {
        throw RequestError(error_kind, error.what());
    }
}

GrammarSession::GrammarSession(std::unique_ptr<Impl> impl) : impl_(std::move(impl)) {}

GrammarSession::~GrammarSession()                                    = default;
GrammarSession::GrammarSession(GrammarSession&&) noexcept            = default;
GrammarSession& GrammarSession::operator=(GrammarSession&&) noexcept = default;

std::size_t GrammarSession::mask_words() const noexcept { return impl_->words; }

std::uint64_t GrammarSession::masks(std::span<const std::int32_t> drafts,
                                    std::span<std::uint32_t> words) {
    return masks(drafts, words, {}).dead;
}

GrammarSession::Masks GrammarSession::masks(std::span<const std::int32_t> drafts, std::span<std::uint32_t> words,
                                            std::span<const std::uint32_t*> held, std::span<const std::uint8_t> parents) {
    if (drafts.size() >= 64 || impl_->tentative ||
        words.size() != (drafts.size() + 1) * impl_->words ||
        (!held.empty() && held.size() != drafts.size() + 1) || (!parents.empty() && parents.size() != drafts.size())) {
        throw std::logic_error("invalid grammar lookahead transaction");
    }
    // The position each position but the first is reached from, and the positions some draft follows.
    const auto before = [&](std::size_t position) { return parents.empty() ? position - 1 : std::size_t{parents[position - 1]}; };
    std::uint64_t followed = 0;
    for (std::size_t position = 1; position <= drafts.size(); ++position) {
        if (before(position) >= position) { throw std::logic_error("a draft's parent must stand before it"); }
        followed |= std::uint64_t{1} << before(position);
    }
    const std::uint64_t every = (std::uint64_t{2} << drafts.size()) - 1U; // drafts.size() < 64
    // A deferred compile is waited for here, outside the mask work's time.
    const bool ready = impl_->ready();
    WorkTimer timer(impl_->observed.timings_collected, impl_->observed.mask_seconds);
    if (!ready) {
        // The deferred compile failed: no position has a legal token (safe nonempty device masks).
        for (std::size_t position = 0; position <= drafts.size(); ++position) {
            auto mask = words.subspan(position * impl_->words, impl_->words);
            std::fill(mask.begin(), mask.end(), 0);
            mask[0] = 1;
        }
        std::fill(held.begin(), held.end(), nullptr);
        return {1, every};
    }
    // What each slot holds once this call returns (committed to `held` only then).
    std::array<const std::uint32_t*, 64> holds{};
    // Each filled position's mask (an unwritten position's is the fixed mask its slot holds); null behind a refused draft, a
    // dead end or the output's end.
    std::array<const std::uint32_t*, 64> allowed{};
    int advanced          = 0;
    std::uint64_t dead    = 0;
    std::uint64_t written = 0;
    std::uint64_t filled  = 0;
    const auto fill       = [&](std::size_t position, bool reachable) {
        auto mask              = words.subspan(position * impl_->words, impl_->words);
        const std::uint64_t at = std::uint64_t{1} << position;
        filled |= at;
        if (reachable && !impl_->terminated()) {
            ++impl_->observed.mask_positions;
            if (const std::uint32_t* fixed = impl_->constant()) {
                // A fixed mask (never empty): written only where the slot holds another.
                holds[position]   = fixed;
                allowed[position] = fixed;
                if (held.empty() || held[position] != fixed) {
                    std::copy_n(fixed, impl_->words, mask.begin());
                    written |= at;
                }
                return;
            }
            written |= at;
            if (impl_->fill(mask)) {
                allowed[position] = mask.data();
                return;
            }
            dead |= at;
        }
        written |= at;
        std::fill(mask.begin(), mask.end(), 0);
        mask[0] = 1;
    };
    // Back to the committed state: no token was tentative on entry, so it is the one the lookahead began at.
    const auto restart = [&] {
        impl_->rollback(std::exchange(advanced, 0));
        if (impl_->companion) { impl_->companion->discard(); }
    };
    try {
        // One line after the other, each to a position no draft follows, from the last position it shares with the line before; with a
        // companion, which goes back to the committed state only, from there. A position on several lines is filled once.
        std::array<std::uint8_t, 64> line{}, standing{}; // standing: the positions the matcher has passed, the committed one first
        std::array<int, 64> steps{};                     // the matcher's of each
        std::size_t stands = 1;
        for (std::size_t last = 0; last <= drafts.size(); ++last) {
            if ((followed >> last & 1U) != 0) { continue; }
            std::size_t length = 0;
            for (std::size_t position = last;; position = before(position)) {
                line[length++] = static_cast<std::uint8_t>(position);
                if (position == 0) { break; }
            }
            std::size_t from = 1;
            if (impl_->companion) {
                restart();
            } else {
                while (from < stands && from < length && standing[from] == line[length - 1U - from]) { ++from; }
                int undone = 0;
                for (std::size_t at = from; at < stands; ++at) { undone += steps[at]; }
                impl_->rollback(undone);
                advanced -= undone;
            }
            stands         = from;
            bool reachable = true;
            for (std::size_t at = 0; at < length; ++at) {
                const std::size_t position = line[length - 1U - at];
                if (at >= from) {
                    // Rejected proposals are expected; advance only through the allowed token set.
                    const auto draft                = drafts[position - 1];
                    const std::uint32_t* const legal = allowed[before(position)];
                    std::optional<int> moved;
                    if (reachable && legal != nullptr && draft >= 0 && draft < impl_->vocabulary && (legal[draft / 32] & (1u << (draft % 32))) != 0) {
                        moved = impl_->advance(draft);
                    }
                    reachable = moved.has_value();
                    if (moved) {
                        advanced += *moved;
                        standing[stands] = static_cast<std::uint8_t>(position);
                        steps[stands++]  = *moved;
                    }
                }
                if ((filled >> position & 1U) == 0) { fill(position, reachable); }
            }
        }
        restart();
    } catch (...) {
        restart();
        throw;
    }
    std::copy_n(holds.begin(), held.size(), held.begin());
    return {dead, written};
}

void GrammarSession::accept(std::int32_t token) { accept(std::span(&token, 1)); }

void GrammarSession::accept(std::span<const std::int32_t> tokens) {
    if (!impl_->ready()) {
        throw std::logic_error("a token was selected for a grammar whose compile failed");
    }
    WorkTimer timer(impl_->observed.timings_collected, impl_->observed.matcher_seconds);
    for (const auto token : tokens) {
        const std::optional<int> moved = impl_->advance(token);
        if (!moved) throw std::logic_error("selected token violates the request grammar");
        impl_->tentative += *moved;
    }
}

void GrammarSession::observe(bool timings, double prepare_seconds) noexcept {
    impl_->observed.timings_collected = timings;
    impl_->observed.prepare_seconds   = timings ? prepare_seconds : 0.0;
}

void GrammarSession::uploaded(std::size_t bytes) noexcept {
    impl_->observed.mask_upload_bytes += bytes;
}

ConstraintObservation GrammarSession::observation() const {
    if (impl_->tentative) throw std::logic_error("cannot publish tentative grammar state");
    // A finished deferred compile is taken up without waiting; one still running (a request that
    // ended before its first token) reports nothing generated.
    const bool ready = !impl_->pending() && impl_->ready();
    auto result      = impl_->observed;
    // A companion's own grammars count as the request's too: built when one was built (else waited when one waited;
    // a native session that compiled none: a hit), and their deferred compiles, which ran beside each other on the
    // workers, as the longest.
    if (impl_->companion) {
        const auto weight = [](ConstraintCacheAccess access) {
            return access == ConstraintCacheAccess::Built ? 2 : access == ConstraintCacheAccess::Waited ? 1 : 0;
        };
        for (const GrammarPart* part : impl_->companion->parts()) {
            if (weight(part->cache()) > weight(result.cache)) { result.cache = part->cache(); }
            if (result.timings_collected) {
                result.compile_seconds = std::max(result.compile_seconds, part->compile_seconds());
            }
        }
    }
    result.terminated = ready && impl_->terminated();
    // A native session's output may end where its companion says; otherwise where the matcher and the companion both do.
    result.complete = result.terminated ||
                      (ready && (impl_->native || impl_->matcher->IsCompleted()) &&
                       (!impl_->companion || impl_->companion->complete()));
    return result;
}

bool GrammarSession::pending() const noexcept { return impl_->pending(); }

bool GrammarSession::slow() const noexcept { return impl_->slow(); }

std::exception_ptr GrammarSession::failure() const noexcept { return impl_->failure; }

void GrammarSession::confirm() noexcept {
    impl_->tentative = 0;
    if (impl_->companion) { impl_->companion->confirm(); }
}

void GrammarSession::discard() {
    WorkTimer timer(impl_->observed.timings_collected, impl_->observed.matcher_seconds);
    // Tokens are tentative only on a session that reads (a native one's are undone by its companion's discard).
    impl_->rollback(impl_->tentative);
    impl_->tentative = 0;
    if (impl_->companion) { impl_->companion->discard(); }
}
} // namespace infernix::text

namespace infernix::testing {
void fail_next_grammar_enqueue(bool armed) noexcept { text::g_fail_enqueue.store(armed); }
void fail_next_grammar_worker_launch(bool armed) noexcept { text::g_fail_worker.store(armed); }
void delay_next_grammar_compile(int milliseconds) noexcept { text::g_delay_compile.store(milliseconds); }
bool grammar_compile_delay_pending() noexcept { return text::g_delay_compile.load() != 0; }
} // namespace infernix::testing
