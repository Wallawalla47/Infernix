// POST /v1/score's queue (serve/score.h, wait_for_score_turn): a request starts only if, at the moment it would start,
// it is neither past its deadline nor cancelled, whether the queue was empty when it came or it was promoted from
// behind another (candidates RX-134); a cancelled front request wakes the next one.

#include "serve/score.h"

#include <atomic>
#include <chrono>
#include <iostream>
#include <stdexcept>
#include <thread>

namespace {

using namespace infernix::serve;
using namespace std::chrono_literals;
using Clock = std::chrono::steady_clock;

int failures = 0;

void check(bool condition, const char* label) {
    if (!condition) {
        ++failures;
        std::cerr << "FAIL: " << label << '\n';
    }
}

std::size_t waiting(ScoreQueue& queue) {
    std::lock_guard lock(queue.mutex);
    return queue.waiting.size();
}

// Waits (up to 10 s) until `count` requests wait in the queue.
bool settle(ScoreQueue& queue, std::size_t count) {
    const auto until = Clock::now() + 10s;
    while (waiting(queue) != count && Clock::now() < until) { std::this_thread::sleep_for(1ms); }
    return waiting(queue) == count;
}

void empty_queue() {
    ScoreQueue queue;
    check(wait_for_score_turn(queue, Clock::now() - 1ms, {}) == ScoreAdmission::Expired,
          "a request past its deadline does not start in an empty queue");
    check(wait_for_score_turn(queue, Clock::now() + 60s, [] { return true; }) == ScoreAdmission::Cancelled,
          "a cancelled request does not start in an empty queue");
    check(waiting(queue) == 0, "neither stays in the queue");
    check(wait_for_score_turn(queue, Clock::now() + 60s, [] { return false; }) == ScoreAdmission::Admitted,
          "an in-time request starts at once");
    finish_score_turn(queue);
    check(waiting(queue) == 0, "its turn ends");
}

// B waits behind A; its client disconnects 2 ms before A finishes, so B is usually promoted already cancelled.
void cancelled_before_promotion() {
    ScoreQueue queue;
    check(wait_for_score_turn(queue, Clock::now() + 60s, {}) == ScoreAdmission::Admitted, "A starts");
    std::atomic<bool> gone{false};
    ScoreAdmission b = ScoreAdmission::Admitted;
    std::thread behind([&] { b = wait_for_score_turn(queue, Clock::now() + 60s, [&] { return gone.load(); }); });
    check(settle(queue, 2), "B waits behind A");
    gone = true;
    std::this_thread::sleep_for(2ms); // a check in flight when it flipped has ended: B waits, not at the front
    finish_score_turn(queue);
    behind.join();
    check(b == ScoreAdmission::Cancelled, "a request cancelled before its promotion does not start");
    check(waiting(queue) == 0, "it leaves the queue");
}

// B's deadline passes while A scores; A finishes 2 ms after it, usually before B's next 10 ms check. B reads its own
// deadline as it calls: taken before B's thread started, a slow start on a loaded machine spent the window, B expired
// before it ever queued and "B waits behind A" failed.
void expired_before_promotion() {
    ScoreQueue queue;
    check(wait_for_score_turn(queue, Clock::now() + 60s, {}) == ScoreAdmission::Admitted, "A starts");
    std::atomic<Clock::rep> deadline_ticks{0};
    ScoreAdmission b = ScoreAdmission::Admitted;
    std::thread behind([&] {
        const auto deadline = Clock::now() + 200ms;
        deadline_ticks      = deadline.time_since_epoch().count();
        b                   = wait_for_score_turn(queue, deadline, {});
    });
    check(settle(queue, 2), "B waits behind A");
    std::this_thread::sleep_until(Clock::time_point(Clock::duration(deadline_ticks.load())) + 2ms);
    finish_score_turn(queue);
    behind.join();
    check(b == ScoreAdmission::Expired, "a request past its deadline at its promotion does not start");
}

// A scores; B and C wait; B is cancelled and A finishes: B leaves from the front and C starts.
void cancelled_front_wakes_the_next() {
    ScoreQueue queue;
    check(wait_for_score_turn(queue, Clock::now() + 60s, {}) == ScoreAdmission::Admitted, "A starts");
    std::atomic<bool> b_gone{false};
    ScoreAdmission b = ScoreAdmission::Admitted, c = ScoreAdmission::Cancelled;
    std::thread second([&] { b = wait_for_score_turn(queue, Clock::now() + 60s, [&] { return b_gone.load(); }); });
    check(settle(queue, 2), "B waits");
    std::thread third([&] { c = wait_for_score_turn(queue, Clock::now() + 60s, [] { return false; }); });
    check(settle(queue, 3), "C waits");
    b_gone = true;
    std::this_thread::sleep_for(2ms);
    finish_score_turn(queue);
    second.join();
    third.join();
    check(b == ScoreAdmission::Cancelled && c == ScoreAdmission::Admitted, "B leaves and C, in time, starts");
    finish_score_turn(queue);
    check(waiting(queue) == 0, "the queue is empty after C");
}

// The caller polls the transport outside the lock; the lock is then taken by someone else past the deadline, so the
// request gets it back only after it expired. It must be judged at that moment, not by the clock read before.
void expiry_is_read_after_the_relock() {
    ScoreQueue queue;
    const auto deadline = Clock::now() + 150ms;
    std::atomic<bool> take{false}, held{false};
    std::thread holder([&] {
        while (!take) { std::this_thread::sleep_for(1ms); }
        std::unique_lock lock(queue.mutex);
        held = true;
        std::this_thread::sleep_until(deadline + 25ms);
    });
    const ScoreAdmission result = wait_for_score_turn(queue, deadline, [&] {
        take = true;
        while (!held) { std::this_thread::sleep_for(1ms); }
        return false; // returns long before the deadline
    });
    holder.join();
    check(result == ScoreAdmission::Expired, "a request past its deadline when it gets the lock back does not start");
    check(waiting(queue) == 0, "and leaves the queue");
}

// A cancellation check that throws leaves no ticket behind, at the front or in the middle, and the requests behind it
// are served in order.
void throwing_check_leaves_no_ticket() {
    {
        ScoreQueue queue;
        bool caught = false;
        try {
            (void)wait_for_score_turn(queue, Clock::now() + 60s, []() -> bool { throw std::runtime_error("check"); });
        } catch (const std::runtime_error&) { caught = true; }
        check(caught && waiting(queue) == 0, "a throwing check on an empty queue leaves no ticket");
        // Two seconds: a ticket left behind would hold it until that deadline (Expired), and no load on the machine
        // delays an empty queue's admission that long (30 ms failed under a parallel CTest run).
        check(wait_for_score_turn(queue, Clock::now() + 2s, {}) == ScoreAdmission::Admitted,
              "the next request starts at once, behind no ticket");
        finish_score_turn(queue);
    }
    {
        // A scores; B (ticket 1) throws once it is at the front or, in the second run, while it is in the middle; C
        // waits behind it and starts after A.
        for (const bool at_front : {false, true}) {
            ScoreQueue queue;
            check(wait_for_score_turn(queue, Clock::now() + 60s, {}) == ScoreAdmission::Admitted, "A starts");
            std::atomic<bool> boom{false};
            bool b_threw = false;
            std::thread second([&] {
                try {
                    (void)wait_for_score_turn(queue, Clock::now() + 60s, [&]() -> bool {
                        if (!boom) { return false; }
                        std::lock_guard lock(queue.mutex);
                        if (at_front && queue.waiting.front() != 1) { return false; }
                        throw std::runtime_error("check");
                    });
                } catch (const std::runtime_error&) { b_threw = true; }
            });
            check(settle(queue, 2), "B waits behind A");
            ScoreAdmission c = ScoreAdmission::Expired;
            std::thread third([&] { c = wait_for_score_turn(queue, Clock::now() + 3s, [] { return false; }); });
            check(settle(queue, 3), "C waits behind B");
            boom = true;
            if (!at_front) {
                second.join();
                check(b_threw && waiting(queue) == 2, "B in the middle leaves the queue by its throw");
            }
            finish_score_turn(queue);
            if (at_front) { second.join(); }
            third.join();
            check(b_threw, "B's check threw");
            check(c == ScoreAdmission::Admitted, "C starts after A and B's removal");
            finish_score_turn(queue);
            check(waiting(queue) == 0, "the queue is empty afterwards");
        }
    }
}

// A queued wait ends at the next cancellation poll, or at the deadline when that is nearer, so an expired waiter is
// not held a poll past it (candidates RX-429).
void wait_ends_at_the_deadline() {
    const auto now = Clock::time_point{} + 1000s;
    check(score_wait_end(now, now + 2ms) == now + 2ms, "a deadline nearer than the poll ends the wait");
    check(score_wait_end(now, now + 60s) == now + 10ms, "a far deadline leaves the poll interval");
    check(score_wait_end(now, now + 10ms) == now + 10ms, "a deadline at the poll ends the wait there");
    check(score_wait_end(now, now - 1ms) == now - 1ms, "an expired deadline ends the wait at once");
}

// RX-461: closing the queue (the server stopping) ends every waiting request and refuses a later arrival at once,
// without waiting for the running score, which is not interrupted; a front ticket promoted after the close is not
// admitted.
void close_ends_the_waiters() {
    ScoreQueue queue;
    check(wait_for_score_turn(queue, Clock::now() + 60s, {}) == ScoreAdmission::Admitted, "A starts");
    ScoreAdmission b = ScoreAdmission::Admitted, c = ScoreAdmission::Admitted;
    std::thread first([&] { b = wait_for_score_turn(queue, Clock::now() + 60s, {}); });
    check(settle(queue, 2), "B waits behind A");
    std::thread second([&] { c = wait_for_score_turn(queue, Clock::now() + 60s, {}); });
    check(settle(queue, 3), "C waits behind B");
    check(!score_queue_closed(queue), "the queue is open");
    close_score_queue(queue);
    first.join(); // returns while A still holds its turn
    second.join();
    check(b == ScoreAdmission::Closed && c == ScoreAdmission::Closed, "the waiters answer Closed with A still running");
    check(waiting(queue) == 1, "only the running score stays in the queue");
    check(wait_for_score_turn(queue, Clock::now() + 60s, {}) == ScoreAdmission::Closed,
          "an arrival after the close is refused");
    check(wait_for_score_turn(queue, Clock::now() - 1ms, [] { return true; }) == ScoreAdmission::Closed,
          "the shutdown outranks a deadline or a disconnect");
    check(waiting(queue) == 1, "refused arrivals leave no ticket");
    finish_score_turn(queue); // A, which was never interrupted, ends its own turn
    check(waiting(queue) == 0, "the queue is empty afterwards");
    close_score_queue(queue); // idempotent
    check(score_queue_closed(queue), "the queue stays closed");
}

} // namespace

int main() {
    close_ends_the_waiters();
    wait_ends_at_the_deadline();
    empty_queue();
    cancelled_before_promotion();
    expired_before_promotion();
    cancelled_front_wakes_the_next();
    expiry_is_read_after_the_relock();
    throwing_check_leaves_no_ticket();
    if (failures == 0) { std::cout << "score queue: all checks passed\n"; }
    return failures == 0 ? 0 : 1;
}
