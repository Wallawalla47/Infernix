// POST /v1/score's queue (serve/score.h, wait_for_score_turn): a request starts only if, at the moment it would start,
// it is neither past its deadline nor cancelled, whether the queue was empty when it came or it was promoted from
// behind another (candidates RX-134); a cancelled front request wakes the next one.

#include "serve/score.h"

#include <atomic>
#include <chrono>
#include <iostream>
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

// B's deadline passes while A scores; A finishes 2 ms after it, usually before B's next 10 ms check.
void expired_before_promotion() {
    ScoreQueue queue;
    check(wait_for_score_turn(queue, Clock::now() + 60s, {}) == ScoreAdmission::Admitted, "A starts");
    const auto deadline = Clock::now() + 50ms;
    ScoreAdmission b    = ScoreAdmission::Admitted;
    std::thread behind([&] { b = wait_for_score_turn(queue, deadline, {}); });
    check(settle(queue, 2), "B waits behind A");
    std::this_thread::sleep_until(deadline + 2ms);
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

} // namespace

int main() {
    empty_queue();
    cancelled_before_promotion();
    expired_before_promotion();
    cancelled_front_wakes_the_next();
    if (failures == 0) { std::cout << "score queue: all checks passed\n"; }
    return failures == 0 ? 0 : 1;
}
