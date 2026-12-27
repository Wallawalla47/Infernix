#pragma once

// A turn's grammar matcher as an output session drives it, shared by every family: it takes a round's accepted tokens
// tentatively with the round's preview, keeps them at its commit and drops them at its discard. Empty for a free turn.

#include "infernix/types/basic.h"
#include "infernix/types/generation.h"
#include "runtime/contract/request.h"

#include <cstddef>
#include <cstdint>
#include <exception>
#include <memory>
#include <span>
#include <utility>

namespace infernix::text {
class GrammarSession;
} // namespace infernix::text

namespace infernix::models {

class TurnGrammar {
public:
    // No default: a session that forgot to hand its matcher over would run every constrained turn free.
    explicit TurnGrammar(std::shared_ptr<text::GrammarSession> session) noexcept : session_(std::move(session)) {}

    [[nodiscard]] explicit operator bool() const noexcept { return session_ != nullptr; }

    // The sampler drew only legal tokens, so a refusal is a defect, never the model's choice: it fails this request alone
    // (runtime::RequestOutputError).
    void accept(std::span<const TokenId> tokens) const;
    void confirm() const noexcept;
    void discard() const;

    void observe(bool timings, double prepare_seconds) const noexcept;
    void uploaded(std::size_t bytes) const noexcept;
    [[nodiscard]] ConstraintObservation observation() const; // of a constrained turn
    [[nodiscard]] runtime::MaskFill masks(std::span<const TokenId> drafts, std::span<std::uint32_t> words,
                                          std::span<const std::uint32_t*> held, std::span<const std::uint8_t> parents = {}) const;
    [[nodiscard]] bool pending() const noexcept;
    // Whether that compile is not about to end (GrammarSession::slow()).
    [[nodiscard]] bool slow() const noexcept;
    [[nodiscard]] std::exception_ptr failure() const noexcept;

private:
    std::shared_ptr<text::GrammarSession> session_;
};

} // namespace infernix::models
