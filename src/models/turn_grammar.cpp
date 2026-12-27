#include "models/turn_grammar.h"

#include "runtime/contract/execution.h"
#include "text/grammar.h"

#include <stdexcept>
#include <string>

namespace infernix::models {

void TurnGrammar::accept(std::span<const TokenId> tokens) const {
    if (!session_) { return; }
    try {
        session_->accept(tokens);
    } catch (const std::exception& error) {
        session_->discard();
        throw runtime::RequestOutputError(std::string("constrained output: ") + error.what());
    } catch (...) {
        session_->discard();
        throw runtime::RequestOutputError("constrained output: the grammar refused a token");
    }
}

void TurnGrammar::confirm() const noexcept {
    if (session_) { session_->confirm(); }
}

void TurnGrammar::discard() const {
    if (session_) { session_->discard(); }
}

void TurnGrammar::observe(bool timings, double prepare_seconds) const noexcept {
    if (session_) { session_->observe(timings, prepare_seconds); }
}

void TurnGrammar::uploaded(std::size_t bytes) const noexcept {
    if (session_) { session_->uploaded(bytes); }
}

ConstraintObservation TurnGrammar::observation() const {
    if (!session_) { throw std::logic_error("constraint observation of an unconstrained turn"); }
    return session_->observation();
}

runtime::MaskFill TurnGrammar::masks(std::span<const TokenId> drafts, std::span<std::uint32_t> words,
                                     std::span<const std::uint32_t*> held, std::span<const std::uint8_t> parents) const {
    if (!session_) { throw std::logic_error("mask requested for unconstrained output"); }
    const text::GrammarSession::Masks masks = session_->masks(drafts, words, held, parents);
    return {.dead = masks.dead, .written = masks.written};
}

bool TurnGrammar::pending() const noexcept { return session_ && session_->pending(); }
bool TurnGrammar::slow() const noexcept { return session_ && session_->slow(); }

std::exception_ptr TurnGrammar::failure() const noexcept { return session_ ? session_->failure() : std::exception_ptr{}; }

} // namespace infernix::models
