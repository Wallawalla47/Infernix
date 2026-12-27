#pragma once

// A reply driven through an output session as the Engine drives it (engine_core.h): rounds no wider than the session
// licenses, each previewed and committed, a thinking control injected when the session asks for it, and the turn's end.

#include "family.h"
#include "runtime/contract/request.h"

#include <algorithm>
#include <limits>
#include <span>

namespace infernix::test::frontend_contract {

struct Drive {
    std::uint32_t round = std::numeric_limits<std::uint32_t>::max(); // the drafts a round brings
    std::uint32_t total = 4096;                                      // the request's output budget
    std::optional<std::size_t> cancel_after;                         // cancel once this many model tokens are committed
    bool cancel_at_control = false;                                  // cancel while the control is pending
    bool discard_first     = false;                                  // preview, discard and preview again, every time
    Tokens after_control;                                            // what the model writes once the control closed its thinking
};

struct Run {
    std::string content, reasoning;
    std::vector<GeneratedToolCall> calls;
    std::vector<ToolCallDelta> steps;
    FinishReason finish            = FinishReason::None;
    std::size_t model_tokens       = 0;
    std::size_t control_at         = 0; // model tokens committed when the control was injected
    bool same_after_discard        = true;
    bool ended_for_good            = true; // no further round is taken and no control stays pending
    ThinkingBudgetStats thinking;
    ToolCallParseDiagnostics parse;
    std::optional<std::string> matched;
};

inline bool same_decision(const runtime::OutputDecision& a, const runtime::OutputDecision& b) {
    return a.accepted_tokens == b.accepted_tokens && a.finish_reason == b.finish_reason && a.continuation == b.continuation;
}

template <class Session>
Run drive(Session& session, Tokens stream, const Drive& how = {}) {
    Run run;
    std::uint32_t left = how.total;
    std::size_t at     = 0;
    const auto commit  = [&](const runtime::OutputDecision& decision) {
        auto published = session.commit_preview();
        for (const OutputDelta& delta : published) {
            (delta.channel == OutputChannel::Content ? run.content : run.reasoning) += delta.text;
        }
        run.steps.insert(run.steps.end(), published.tool_calls().begin(), published.tool_calls().end());
        left -= decision.accepted_tokens;
        run.finish = decision.finish_reason;
    };
    const auto step = [&](auto&& preview) {
        runtime::OutputDecision decision = preview();
        if (how.discard_first) {
            session.discard_preview();
            const runtime::OutputDecision again = preview();
            run.same_after_discard              = run.same_after_discard && same_decision(decision, again);
            decision                            = again;
        }
        commit(decision);
        return decision;
    };
    while (run.finish == FinishReason::None) {
        const std::span<const TokenId> pending = session.pending_control_tokens();
        const bool cancel = (how.cancel_after && run.model_tokens >= *how.cancel_after) || (how.cancel_at_control && !pending.empty());
        if (cancel || (pending.empty() && at == stream.size())) {
            const FinishReason reason = cancel ? FinishReason::Cancelled : FinishReason::OutputLimit;
            step([&] { return session.preview_terminal(reason); });
            break;
        }
        if (!pending.empty()) {
            const Tokens control(pending.begin(), pending.end());
            run.control_at = run.model_tokens;
            step([&] { return session.preview_control(control, left); });
            stream = how.after_control;
            at     = 0;
            continue;
        }
        std::size_t width = std::min<std::size_t>({how.round, stream.size() - at, session.model_token_budget_remaining(left)});
        if (how.cancel_after) { width = std::min(width, *how.cancel_after - run.model_tokens); }
        if (width == 0) { throw std::logic_error("the session licenses no token and asks for no control"); }
        const auto decision = step([&] {
            return session.preview_model(std::span<const TokenId>(stream).subspan(at, width), left, FinishReason::OutputLimit);
        });
        at += decision.accepted_tokens;
        run.model_tokens += decision.accepted_tokens;
    }
    run.ended_for_good = session.pending_control_tokens().empty();
    try {
        const TokenId token = stream.empty() ? 0 : stream.front();
        (void)session.preview_model({&token, 1}, 16, FinishReason::OutputLimit);
        run.ended_for_good = false;
    } catch (const std::logic_error&) {}
    run.calls    = session.take_tool_calls();
    run.thinking = session.thinking_stats();
    run.parse    = session.tool_call_parse_diagnostics();
    run.matched  = session.matched_stop_string();
    return run;
}

} // namespace infernix::test::frontend_contract
