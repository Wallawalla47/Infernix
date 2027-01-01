#pragma once

#include "infernix/types/basic.h"
#include "runtime/contract/execution.h"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <memory>
#include <optional>
#include <span>
#include <stdexcept>
#include <vector>

namespace infernix::runtime {

// Membership and fairness only. Native stores own every physical reservation.
template <class Request>
class Scheduler {
public:
    using RequestPtr     = std::shared_ptr<Request>;
    using SequenceHandle = typename Request::SequenceHandle;

    struct RoundMembership {
        std::array<std::uint32_t, kMaximumConcurrency> lanes{};
        std::array<SequenceHandle, kMaximumConcurrency> sequences{};
        std::array<RoundBudget, kMaximumConcurrency> budgets{};
        std::size_t size = 0;

        [[nodiscard]] bool empty() const noexcept { return size == 0; }

        [[nodiscard]] std::span<const std::uint32_t> lane_span() const noexcept {
            return {lanes.data(), size};
        }

        [[nodiscard]] std::span<const SequenceHandle> sequence_span() const noexcept {
            return {sequences.data(), size};
        }

        [[nodiscard]] std::span<const RoundBudget> budget_span() const noexcept {
            return {budgets.data(), size};
        }
    };

    struct ControlMembership {
        std::array<std::uint32_t, kMaximumConcurrency> lanes{};
        std::array<SequenceHandle, kMaximumConcurrency> sequences{};
        std::vector<TokenId> tokens;
        std::uint32_t row_stride = 0;
        std::size_t size         = 0;

        [[nodiscard]] bool empty() const noexcept { return size == 0; }

        [[nodiscard]] std::span<const std::uint32_t> lane_span() const noexcept {
            return {lanes.data(), size};
        }

        [[nodiscard]] std::span<const SequenceHandle> sequence_span() const noexcept {
            return {sequences.data(), size};
        }
    };

    template <class Slots>
    [[nodiscard]] RoundMembership build_round_membership(const Slots& slots,
                                                         std::uint32_t max_concurrency) const {
        RoundMembership membership;
        for (std::uint32_t lane = 0; lane < max_concurrency; ++lane) {
            const auto& request = slots[lane];
            if (request == nullptr || !request->is_decode_ready()) { continue; }
            if (!request->budget) {
                throw std::logic_error("decode-ready request has no generation budget");
            }
            if (!request->sequence) {
                throw std::logic_error("decode-ready request has no sequence handle");
            }
            membership.lanes[membership.size]     = lane;
            membership.sequences[membership.size] = *request->sequence;
            membership.budgets[membership.size]   = RoundBudget{
                  .generated_tokens_remaining = request->recovery_pending
                                                    ? 1U
                                                    : request->output.model_token_budget_remaining(
                                                        request->budget->remaining()),
            };
            if (membership.budgets[membership.size].generated_tokens_remaining == 0) {
                throw std::logic_error("decode-ready request has no licensed model tokens");
            }
            ++membership.size;
        }
        return membership;
    }

    // The group a unit runs among the ready rows: the next one after `last`, the group the same kind of unit ran last (in
    // key order, wrapping), so no group waits behind another for more than one unit each.
    template <class Key, class Ready, class Group>
    [[nodiscard]] static Key choose_group(Key last, std::size_t rows, Ready&& ready, Group&& group_of) {
        std::optional<Key> next, first;
        for (std::size_t row = 0; row < rows; ++row) {
            if (!ready(row)) { continue; }
            const Key group = group_of(row);
            if (!first || group < *first) { first = group; }
            if (group > last && (!next || group < *next)) { next = group; }
        }
        // Choosing is tentative. A held, cancelled or empty round has earned no service.
        return next ? *next : first.value_or(Key{});
    }

    // The control spans one unit commits: those of the rows `ready(lane)` accepts that share a round group
    // (`group_of(sequence)`) and a length. A family may close its reasoning in more than one way (Muse Glimmer's second
    // close opens the answer too), so the spans due in one cycle can differ: the rows of another group or length stay
    // control-ready, and the next cycle's unit is theirs.
    template <class Slots, class Ready, class Group>
    [[nodiscard]] ControlMembership build_control_membership(const Slots& slots, std::uint32_t max_concurrency, Ready&& ready,
                                                             Group&& group_of) {
        std::array<std::uint64_t, kMaximumConcurrency> keys{}; // the round group, then the span's length; 0: no ready row
        for (std::uint32_t lane = 0; lane < max_concurrency; ++lane) {
            const auto& request = slots[lane];
            if (request == nullptr || !request->is_control_ready()) { continue; }
            if (!request->budget || !request->sequence) {
                throw std::logic_error("control-ready request has no generation state");
            }
            const std::span<const TokenId> control = request->output.pending_control_tokens();
            if (control.empty() || control.size() > request->budget->remaining()) {
                throw std::logic_error("control-ready request has no admissible control span");
            }
            if (!ready(lane)) { continue; }
            keys[lane] = std::uint64_t{group_of(*request->sequence)} << 32U | static_cast<std::uint32_t>(control.size());
        }
        const std::uint64_t chosen = choose_group(
            last_control_key_, max_concurrency, [&](std::size_t lane) { return keys[lane] != 0; },
            [&](std::size_t lane) { return keys[lane]; });
        ControlMembership membership;
        if (chosen == 0) { return membership; }
        last_control_key_ = chosen;
        membership.row_stride = static_cast<std::uint32_t>(chosen);
        membership.tokens.reserve(static_cast<std::size_t>(membership.row_stride) * max_concurrency);
        for (std::uint32_t lane = 0; lane < max_concurrency; ++lane) {
            if (keys[lane] != chosen) { continue; }
            const std::span<const TokenId> control = slots[lane]->output.pending_control_tokens();
            membership.lanes[membership.size]     = lane;
            membership.sequences[membership.size] = *slots[lane]->sequence;
            membership.tokens.insert(membership.tokens.end(), control.begin(), control.end());
            ++membership.size;
        }
        return membership;
    }

    // Decisions (Request::is_decision) enter the fresh queue ahead of the waiting requests that are not
    // decisions, in arrival order among themselves; the others append. A place in the queue is a priority
    // to be scanned, not a bypass: placing a request charges nobody. The FIFO allowance follows arrival
    // (ids follow it): an admission charges each waiting request that arrived before it (admitted), and a
    // request may not be admitted past one whose allowance is spent (passes_spent). Only the Engine's worker
    // admits, so only it changes an allowance, and a submission cannot spend one under an admission in
    // flight. Every waiting request is admitted after at most `concurrency` requests that arrived after it
    // took a lane it could have used (resource-scheduling §5.1 and §5.4), however many decisions arrive.
    static void enqueue(std::deque<RequestPtr>& fresh, RequestPtr request, std::uint32_t /*concurrency*/) {
        if (!request->is_decision()) {
            fresh.push_back(std::move(request));
            return;
        }
        std::size_t at = fresh.size();
        while (at > 0 && !fresh[at - 1]->is_decision()) { --at; }
        fresh.insert(fresh.begin() + static_cast<std::ptrdiff_t>(at), std::move(request));
    }

    // Whether admitting `request` would pass a waiting request whose allowance is spent: one that arrived
    // before it and that `concurrency` admissions already passed. Such a request may not take a lane a
    // waiting request could use; the Engine lets a decision take a decision lane then only while no general
    // lane is free, uncharged (admitted, `charges` false).
    [[nodiscard]] static bool passes_spent(const std::deque<RequestPtr>& fresh, const Request& request,
                                           std::uint32_t concurrency) noexcept {
        return std::any_of(fresh.begin(), fresh.end(), [&](const auto& waiting) {
            return waiting->id < request.id && waiting->admission_bypasses >= concurrency;
        });
    }

    // The lane a request may bind. The last `decision_lanes` lanes take only decisions; a decision
    // tries them first, then the general lanes. `is_free(lane)` reports an unoccupied lane.
    template <class IsFree>
    [[nodiscard]] static std::optional<std::uint32_t>
    free_lane(std::uint32_t concurrency, std::uint32_t decision_lanes, bool decision,
              const IsFree& is_free) {
        const std::uint32_t general = concurrency - std::min(decision_lanes, concurrency);
        if (decision) {
            for (std::uint32_t lane = general; lane < concurrency; ++lane) {
                if (is_free(lane)) { return lane; }
            }
        }
        for (std::uint32_t lane = 0; lane < general; ++lane) {
            if (is_free(lane)) { return lane; }
        }
        return std::nullopt;
    }

    // The lane whose prefill or Replay unit runs next: the least remaining prompt first, aged
    // (engine-architecture §"Prefill order"). A lane's key is the prompt tokens it still prefills (a
    // Replay counts none: it resumes a request that already had its turn) minus half the tokens other
    // lanes prefilled while it waited (compared doubled, so a half token counts). The lane closest to its first token therefore keeps the turn
    // (its key falls by every token it prefills, a waiting lane's by half of each), so prompts that arrive
    // together reach their first tokens one after another instead of all together, and a short prompt
    // beside a long one goes first; a waiting lane outranks any newcomer once others have prefilled twice
    // its remaining prompt, which bounds its wait. Ties go to the rotation order after the last lane
    // served. Each unit keeps the request's own chunk grid: only the order of units changes. A
    // prefilling or replaying decision (the oldest one) goes ahead of that order, so a decision waits
    // at most one prefill unit of another request, unless a lane that is not a decision has waited past
    // its bound (its key below 0: other lanes, decisions included, prefilled more than twice its remaining
    // prompt while it waited, or a Replay waited at all): the aged order then serves it first, so the
    // bound holds however many decisions arrive.
    template <class Slots>
    [[nodiscard]] std::optional<std::uint32_t>
    next_prefill(const Slots& slots, std::uint32_t concurrency) const noexcept {
        std::optional<std::uint32_t> decision;
        bool overdue = false;
        for (std::uint32_t lane = 0; lane < concurrency; ++lane) {
            const auto& request = slots[lane];
            if (!request || !(request->is_prefilling() || request->is_replaying())) { continue; }
            if (!request->is_decision()) {
                overdue = overdue || prefill_key(*request, lane) < 0;
            } else if (!decision || request->id < slots[*decision]->id) {
                decision = lane;
            }
        }
        if (decision && !overdue) { return decision; }
        std::optional<std::uint32_t> best;
        std::int64_t best_key = 0;
        for (std::uint32_t offset = 0; offset < concurrency; ++offset) {
            const std::uint32_t lane = (prefill_cursor_ + offset) % concurrency;
            const auto& request      = slots[lane];
            if (!request || !(request->is_prefilling() || request->is_replaying())) { continue; }
            const std::int64_t key = prefill_key(*request, lane);
            if (!best || key < best_key) {
                best     = lane;
                best_key = key;
            }
        }
        return best;
    }

    // The lane this cycle's prefill permit goes to. `runnable` is the residents less the lanes that cannot
    // run a prefill unit now (the Program blocks their context, or they wait for their grammar while
    // another lane has work). `priority`, the service turn's owner or a protected recovery, takes the
    // permit while it prefills or replays and can run; otherwise next_prefill chooses among the lanes that
    // can. A priority lane that cannot run must not keep the permit: the lane it waits behind (another
    // lane's layer walk on Qwen3.8-Flash-Next) would never advance, and neither would it. Its turn is not
    // charged meanwhile (served counts only its own committed progress), so it still gets its whole slice
    // once it can run.
    template <class Slots>
    [[nodiscard]] std::optional<std::uint32_t>
    prefill_turn(const Slots& runnable, std::uint32_t concurrency,
                 std::optional<std::uint32_t> priority) const noexcept {
        if (priority && *priority < concurrency && runnable[*priority] &&
            (runnable[*priority]->is_prefilling() || runnable[*priority]->is_replaying())) {
            return priority;
        }
        return next_prefill(runnable, concurrency);
    }

    // Whether a cycle leaves out its decode round, so that the prompt call behind it runs at once. `begins`: that call ends a prompt, so its
    // request writes its first token a round sooner, and shares the next round with the others. They wait for the call in either order.
    // Not where a prompt or replay call ran since the last round, so a reply still pauses for one such call at most, and not during a
    // service turn.
    [[nodiscard]] bool hold_round(bool begins) noexcept {
        called_since_round_ = begins && !called_since_round_ && !progress_owner(); // a round that is not held runs now
        return called_since_round_;
    }

    // Whether a resident has finished and gives its lane and pages back at the next cycle boundary (the
    // Engine settles terminal requests there). A unit short of capacity waits for that release instead of
    // pausing a resident for it or reporting a capacity contract error: the releaser exists.
    template <class Slots>
    [[nodiscard]] bool release_pending(const Slots& slots, std::uint32_t concurrency) const noexcept {
        for (std::uint32_t lane = 0; lane < concurrency; ++lane) {
            if (slots[lane] && slots[lane]->is_model_finished()) { return true; }
        }
        return false;
    }

    // After lane `lane`'s unit prefilled or replayed `tokens`: every other lane still prefilling or
    // replaying waited that long. A decision's unit is taken out of order, so it leaves the rotation
    // where it was. `served_together` (a bit per lane) names the lanes the same grouped unit served: they did not wait
    // for it, so they are not aged by it (DR RX-1038).
    template <class Slots>
    void prefill_executed(std::uint32_t lane, std::uint32_t concurrency, const Slots& slots,
                          std::uint32_t tokens, bool decision = false, std::uint32_t served_together = 0) noexcept {
        called_since_round_ = true;
        if (!decision) { prefill_cursor_ = (lane + 1U) % concurrency; }
        for (std::uint32_t other = 0; other < concurrency; ++other) {
            const auto& request = slots[other];
            if (other == lane || ((served_together >> other) & 1U) != 0 || !request ||
                !(request->is_prefilling() || request->is_replaying())) {
                continue;
            }
            if (prefill_waiter_[other] != request->id) {
                prefill_waiter_[other] = request->id;
                prefill_waited_[other] = 0;
            }
            prefill_waited_[other] += tokens;
        }
    }

    // Queue/capacity changes start a bounded pass. Ordinary decode cycles only continue
    // an unfinished pass; they do not restart failed admission checks.
    void begin_admission_scan() noexcept { admission_scan_requested_ = true; }

    [[nodiscard]] bool admission_scan_pending() const noexcept {
        return admission_scan_requested_ || !admission_scan_remaining_.empty();
    }

    void admission_candidate_checked(std::uint64_t request_id) noexcept {
        std::erase(admission_scan_remaining_, request_id);
        if (request_id != admission_scan_head_) { scan_after_ = request_id; }
    }

    // Only a successful younger admission consumes the older request's bypass allowance.
    [[nodiscard]] std::vector<RequestPtr> fresh_candidates(const std::deque<RequestPtr>& fresh,
                                                           std::uint32_t concurrency) {
        std::vector<RequestPtr> candidates;
        if (fresh.empty()) {
            admission_scan_requested_ = false;
            admission_scan_remaining_.clear();
            return candidates;
        }
        admission_scan_head_ = fresh.front()->id;
        // The oldest waiting request whose allowance is spent: nothing that arrived after it may be admitted
        // charged (passes_spent), so the scan holds it, what arrived before it, and the decisions, which may
        // still take a decision lane uncharged while no general lane is free.
        std::optional<std::uint64_t> spent;
        for (const auto& request : fresh) {
            if (request->admission_bypasses >= concurrency && (!spent || request->id < *spent)) { spent = request->id; }
        }
        const auto eligible = [&](const Request& request) {
            return !spent || request.id <= *spent || request.is_decision();
        };
        if (admission_scan_requested_) {
            admission_scan_remaining_.clear();
            for (const auto& request : fresh) {
                if (eligible(*request)) { admission_scan_remaining_.push_back(request->id); }
            }
            admission_scan_requested_ = false;
        } else {
            // Cancellation and a newly exhausted bypass allowance can remove eligibility
            // while the pass is in progress. Keep tickets, not queue positions or iterators.
            std::erase_if(admission_scan_remaining_, [&](std::uint64_t id) {
                return std::none_of(fresh.begin(), fresh.end(),
                                    [&](const auto& request) { return request->id == id && eligible(*request); });
            });
        }
        if (admission_scan_remaining_.empty()) { return candidates; }
        const auto remaining = [&](const RequestPtr& request) {
            return std::find(admission_scan_remaining_.begin(), admission_scan_remaining_.end(), request->id) !=
                   admission_scan_remaining_.end();
        };
        candidates.push_back(fresh.front());
        // The spent request itself is always tried, ahead of the capped rest: nothing that arrived after it may
        // take a lane it could use, so leaving it out would leave a free general lane idle behind it.
        const auto spent_request = spent ? std::find_if(fresh.begin(), fresh.end(),
                                                        [&](const auto& request) { return request->id == *spent; })
                                         : fresh.end();
        if (spent_request != fresh.end() && spent_request != fresh.begin() && remaining(*spent_request)) {
            candidates.push_back(*spent_request);
        }
        // Behind the head: the decisions first, in queue order (their place is their priority, and ids no
        // longer follow it), then the other requests in the rotation after the last one checked.
        std::vector<RequestPtr> decisions, younger;
        for (std::size_t i = 1; i < fresh.size(); ++i) {
            if (fresh.begin() + static_cast<std::ptrdiff_t>(i) == spent_request) { continue; }
            if (eligible(*fresh[i]) && remaining(fresh[i])) {
                (fresh[i]->is_decision() ? decisions : younger).push_back(fresh[i]);
            }
        }
        std::sort(younger.begin(), younger.end(),
                  [](const auto& a, const auto& b) { return a->id < b->id; });
        const auto next = std::find_if(younger.begin(), younger.end(), [&](const auto& request) {
            return request->id > scan_after_;
        });
        std::rotate(younger.begin(), next, younger.end());
        decisions.insert(decisions.end(), younger.begin(), younger.end());
        const auto count = std::min<std::size_t>(concurrency, decisions.size());
        candidates.insert(candidates.end(), decisions.begin(), decisions.begin() + count);
        return candidates;
    }

    // `admitted` leaves the fresh queue and each waiting request that arrived before it is charged one
    // bypass. `charges` false (a decision bound to a decision lane while no general lane was free: it took
    // nothing a waiting request could use) charges nobody. The worker checks passes_spent before it binds,
    // and only the worker changes allowances, so a spent allowance here is a broken invariant.
    void admitted(const std::deque<RequestPtr>& fresh, const Request& admitted, std::uint32_t concurrency,
                  bool charges = true) {
        if (std::none_of(fresh.begin(), fresh.end(), [&](const auto& request) { return request->id == admitted.id; })) {
            throw std::logic_error("admitted request is absent from the fresh queue");
        }
        if (charges) {
            if (passes_spent(fresh, admitted, concurrency)) {
                throw std::logic_error("fresh admission exceeded the FIFO bypass allowance");
            }
            for (const auto& skipped : fresh) {
                if (skipped->id < admitted.id) { ++skipped->admission_bypasses; }
            }
        }
        service_order_.push_back(admitted.id);
    }

    // Bounded service under KV pressure (resource-scheduling §5.1): while admitted requests
    // contend for capacity, one of them owns each turn. The progress owner keeps the next
    // capacity hand-over across reclamation, pause, binding and Replay (no other resident takes
    // capacity released for it); turns rotate through the admitted requests in admission order.
    [[nodiscard]] std::optional<std::uint64_t> progress_owner() const noexcept {
        if (!pressure_ || service_order_.empty()) { return std::nullopt; }
        return service_order_.front();
    }

    // `request` could not obtain its unit after reclamation. Without a turn in progress it takes
    // the first; during one it only records contention (the turn then rotates instead of ending).
    void require_progress(std::uint64_t request) {
        if (std::find(short_.begin(), short_.end(), request) == short_.end()) { short_.push_back(request); }
        if (pressure_) {
            contended_ = true;
            return;
        }
        const auto owner = std::find(service_order_.begin(), service_order_.end(), request);
        if (owner == service_order_.end()) {
            throw std::logic_error("capacity waiter is absent from admitted membership");
        }
        std::rotate(service_order_.begin(), owner, service_order_.end());
        pressure_ = true;
        reset_service();
        // The owner's own shortage opened the turn: no other request has contended yet (DR RX-1303).
        contended_ = false;
    }

    // The residents are about to be offered this cycle's units: whoever is short says so again (require_progress).
    void offer_units() noexcept { short_.clear(); }

    // `request` paused itself (a model's own restart: --dynamic-ablation cut its prompt), and nothing is short. It takes
    // the turn to be restored, and that turn ends once it is resident again (restored), not after a quantum of service:
    // fresh requests are not admitted during a turn, and there is no pressure they would add to. A request that comes short
    // meanwhile, or a pause made for one, turns it into an ordinary turn. During an ordinary turn the restart waits for the
    // turns to reach it, as any paused request does.
    void require_restart(std::uint64_t request) {
        if (pressure_ && !restart_turn_) {
            contended_ = true;
            return;
        }
        if (!pressure_) {
            require_progress(request);
            restart_turn_ = true;
        }
        restarts_.push_back(request);
    }

    // A paused request is resident again.
    void restored(std::uint64_t request) noexcept { std::erase(restarts_, request); }

    // A resident was paused for another request's capacity.
    void preempted() noexcept { end_restart_turn(); }

    // An executed unit with committed new progress for `request` (Replay and waiting for a grant
    // are not service).
    void served(std::uint64_t request, std::uint64_t elapsed_ns) noexcept {
        if (progress_owner() != request) { return; }
        served_ = true;
        service_ns_ += std::min(elapsed_ns, service_quantum() - std::min(service_ns_, service_quantum()));
    }

    // Replay toward the owner's paused frontier: lengthens its turn (up to maximum_service_ns),
    // never counts as service.
    void recovery_work(std::uint64_t request, std::uint64_t elapsed_ns) noexcept {
        if (progress_owner() == request) {
            recovery_ns_ += std::min(elapsed_ns, service_quantum() - std::min(recovery_ns_, service_quantum()));
        }
    }

    // At a cycle boundary with no context transaction: ends the turn once its owner has served
    // max(service_quantum_ns, its recovery cost), never while a recovery is pending. Pressure
    // ends when nothing is paused and no other request contended during the turn; otherwise the
    // next admitted request takes the turn. Returns whether the turn ended. A restart's turn
    // (require_restart) ends with its restore: another restart takes the next, else pressure ends.
    bool advance_service(bool have_paused, bool recovering) noexcept {
        if (!pressure_ || recovering) { return false; }
        if (restart_turn_ && contended_) { end_restart_turn(); }
        if (restart_turn_ && std::find(restarts_.begin(), restarts_.end(), service_order_.front()) == restarts_.end()) {
            if (restarts_.empty()) {
                pressure_ = restart_turn_ = false;
                begin_admission_scan();
            } else {
                std::rotate(service_order_.begin(), std::find(service_order_.begin(), service_order_.end(), restarts_.front()),
                            service_order_.end());
            }
            reset_service();
            return true;
        }
        if (!served_) { return false; }
        if (service_ns_ < std::max(service_quantum(), recovery_ns_) && service_order_.size() > 1) {
            return false;
        }
        if (!have_paused && (!contended_ || service_order_.size() <= 1)) {
            pressure_ = false;
            begin_admission_scan();
        } else {
            std::rotate(service_order_.begin(), service_order_.begin() + 1, service_order_.end());
        }
        reset_service();
        contended_ = false;
        return true;
    }

    // At a cycle boundary with no context transaction and no recovery pending, before advance_service: the turn's owner has
    // ended (finished), and what it held is free. The first request in service order that is paused, or was short of its unit in the
    // last cycle, takes the turn; with none the pressure is over, and fresh requests are admitted again. Handed to the next request
    // in order instead, a turn of a resident that was short of nothing kept a paused request and every fresh one waiting for a
    // whole quantum of its service. Returns whether the turn changed.
    template <class Paused>
    bool settle_ended_turn(const Paused& paused) noexcept {
        if (!owner_ended_) { return false; }
        owner_ended_ = false;
        if (!pressure_ || restart_turn_) { return false; }
        const auto next = std::find_if(service_order_.begin(), service_order_.end(), [&](std::uint64_t id) {
            return std::find(short_.begin(), short_.end(), id) != short_.end() ||
                   std::any_of(paused.begin(), paused.end(), [&](const auto& request) { return request->id == id; });
        });
        if (next != service_order_.end()) {
            std::rotate(service_order_.begin(), next, service_order_.end());
            contended_ = false; // the ended turn's shortage: whoever is still short says so in this cycle (IC-D163)
            return true;
        }
        pressure_ = false;
        begin_admission_scan();
        return true;
    }

    // A terminal request leaves the service order; an owner's turn passes to the next request (settle_ended_turn).
    void finished(std::uint64_t request) noexcept {
        const bool owner = progress_owner() == request;
        std::erase(service_order_, request);
        std::erase(restarts_, request);
        if (owner) {
            reset_service();
            owner_ended_ = true;
        }
        if (service_order_.empty()) {
            pressure_ = false;
            end_restart_turn();
        }
        begin_admission_scan();
    }

    // Every pause costs the same (tests and callers without a Program).
    struct UniformPauseCost {
        [[nodiscard]] constexpr std::uint32_t operator()(std::uint32_t) const noexcept { return 0; }
    };

    // The resident a pressure turn pauses for its owner, among those that are not the owner, not
    // binding, not finished and not protecting a Native recovery, outside `excluded` (lanes that
    // could not pause): the one whose pause costs the fewest tokens to recompute on resume
    // (`replay(lane)`, the Program's pause_replay_tokens: none where the pause publishes the lane's
    // state at its frontier, from the deepest snapshot where it cannot, as a Qwen3.5 prefill whose
    // DFlash2 ring is not whole), the youngest among equals. None without a turn. A decision is a
    // victim only when no other resident can be one: it finishes within a few units, and pausing it
    // would cost a Replay for nothing.
    template <class Slots, class Replay = UniformPauseCost>
    [[nodiscard]] std::optional<std::uint32_t>
    preemption_victim(const Slots& slots, std::uint32_t concurrency,
                      std::span<const std::uint32_t> excluded = {},
                      const Replay& replay = {}) const noexcept {
        const auto owner = progress_owner();
        if (!owner) { return std::nullopt; }
        std::optional<std::uint32_t> chosen;
        std::uint32_t chosen_cost = 0;
        std::optional<std::uint32_t> chosen_decision;
        std::uint32_t chosen_decision_cost = 0;
        for (std::uint32_t lane = 0; lane < concurrency; ++lane) {
            const auto& request = slots[lane];
            if (!request || request->id == *owner || request->is_materializing() ||
                request->is_model_finished() || request->recovery_pending ||
                std::find(excluded.begin(), excluded.end(), lane) != excluded.end()) {
                continue;
            }
            const std::uint32_t cost = replay(lane);
            auto& pick      = request->is_decision() ? chosen_decision : chosen;
            auto& pick_cost = request->is_decision() ? chosen_decision_cost : chosen_cost;
            if (!pick || cost < pick_cost || (cost == pick_cost && request->id > slots[*pick]->id)) {
                pick      = lane;
                pick_cost = cost;
            }
        }
        return chosen ? chosen : chosen_decision;
    }

    // A turn grants 30 seconds of useful execution before it passes (the owner's choice, 2026-11-16, candidates
    // QN-01): every switch costs a pause and a resume, and with one-second turns (up to four after an expensive
    // restore) two long requests that could not both fit paused each other in turn, 4 + 4 to 9 + 9 pauses a
    // replay run. A restore's Replay no longer lengthens a turn past it.
    static constexpr std::uint64_t service_quantum_ns = 30'000'000'000;
    static constexpr std::uint64_t maximum_service_ns = service_quantum_ns;
    // The turn in force: service_quantum_ns, or an engine-level test's (testing::service_quantum_ns).
    [[nodiscard]] static std::uint64_t service_quantum() noexcept {
        const std::uint64_t test = testing::service_quantum_ns().load(std::memory_order_relaxed);
        return test != 0 ? test : service_quantum_ns;
    }

private:
    // Twice the aged key, 2 x remaining - waited: exact at odd waits, so a lane is overdue (negative) as soon as others
    // have prefilled more than twice its remaining prompt, not one token later (candidates EA-02).
    template <class R>
    [[nodiscard]] std::int64_t prefill_key(const R& request, std::uint32_t lane) const noexcept {
        const std::int64_t remaining =
            request.is_replaying() ? 0 : static_cast<std::int64_t>(request.prefill_remaining_tokens());
        const std::uint64_t waited = prefill_waiter_[lane] == request.id ? prefill_waited_[lane] : 0;
        constexpr std::uint64_t kMaximumWaited = std::uint64_t{1} << 62U;
        return 2 * remaining - static_cast<std::int64_t>(std::min(waited, kMaximumWaited));
    }

    std::uint64_t last_control_key_    = 0; // the round group and span length the last control unit ran
    std::uint32_t prefill_cursor_      = 0;
    bool called_since_round_           = false; // a prompt or replay call ran, or is about to, since the last decode round (hold_round)
    // Per lane: the request that has waited for prefill units there, and the tokens other lanes
    // prefilled meanwhile (next_prefill's ageing).
    std::array<std::uint64_t, kMaximumConcurrency> prefill_waiter_{};
    std::array<std::uint64_t, kMaximumConcurrency> prefill_waited_{};
    std::uint64_t scan_after_          = 0;
    std::uint64_t admission_scan_head_ = 0;
    std::vector<std::uint64_t> admission_scan_remaining_;
    bool admission_scan_requested_ = false;
    std::deque<std::uint64_t> service_order_;
    std::deque<std::uint64_t> restarts_; // the restarts a restart's turn has still to see restored, oldest first
    bool restart_turn_         = false;  // the turn is a restart's: nothing is short (require_restart)
    bool pressure_             = false;
    bool contended_            = false;
    bool served_               = false;
    bool owner_ended_          = false; // the turn's owner finished: settle_ended_turn decides who takes it
    std::vector<std::uint64_t> short_;  // requests short of their unit since offer_units
    std::uint64_t service_ns_  = 0;
    std::uint64_t recovery_ns_ = 0;

    void end_restart_turn() noexcept {
        restart_turn_ = false;
        restarts_.clear();
    }

    void reset_service() noexcept {
        served_      = false;
        service_ns_  = 0;
        recovery_ns_ = 0;
    }
};

} // namespace infernix::runtime
