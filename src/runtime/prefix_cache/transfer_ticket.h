#pragma once

#include "core/device.h"

#include <deque>
#include <new>
#include <type_traits>
#include <utility>

namespace infernix::runtime::prefix_cache {

enum class TransferKind { None, Write, Restore };

namespace testing {
// Fail just the next reservation of this kind on the calling thread.
inline thread_local TransferKind refuse_ticket = TransferKind::None;
} // namespace testing

template <class Batch>
void reserve_transfer(std::deque<Batch>& queue, TransferKind kind) {
    if (testing::refuse_ticket == kind) {
        testing::refuse_ticket = TransferKind::None;
        throw std::bad_alloc();
    }
    queue.emplace_back();
}

// One engine thread owns the queue. While the slot is provisional, the
// caller's open batch still owns all pins and any events it has recorded.
template <class Batch>
class LandingSlot {
public:
    explicit LandingSlot(std::deque<Batch>& queue) : queue_(queue) {
        reserve_transfer(queue_, TransferKind::Restore);
    }
    LandingSlot(const LandingSlot&) = delete;
    LandingSlot& operator=(const LandingSlot&) = delete;
    ~LandingSlot() {
        if (!published_) { queue_.pop_back(); }
    }
    void publish(Batch& batch) noexcept {
        static_assert(std::is_nothrow_move_assignable_v<Batch> && std::is_nothrow_default_constructible_v<Batch>);
        queue_.back() = std::move(batch);
        queue_.back().open = false;
        batch = Batch{};
        published_ = true;
    }

private:
    std::deque<Batch>& queue_;
    bool published_ = false;
};

// Only used on failed submissions. An asynchronous shortage can surface
// on the first wait. Do not roll back a fill until the queue is quiet.
inline bool settle_failed_transfer(cudaStream_t stream) noexcept {
    return cudaStreamSynchronize(stream) == cudaSuccess || settle_after_memory_exhausted();
}

} // namespace infernix::runtime::prefix_cache
