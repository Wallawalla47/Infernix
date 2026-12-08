#pragma once

// Runs a callable when the scope ends, on every path (return or throw): a test clears the process-wide test switches
// it sets this way, since a real test family runs further cases in the same process (real_family.h).
//   const infernix::test::ScopeExit clear([] { testing::set_binding_hold(std::chrono::milliseconds(0)); });

#include <utility>

namespace infernix::test {

template <class F>
class ScopeExit {
public:
    explicit ScopeExit(F f) : f_(std::move(f)) {}
    ScopeExit(const ScopeExit&)            = delete;
    ScopeExit& operator=(const ScopeExit&) = delete;
    ~ScopeExit() { f_(); }

private:
    F f_;
};

} // namespace infernix::test
