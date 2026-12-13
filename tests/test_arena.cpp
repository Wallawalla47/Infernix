#include "core/arena.h"
#include "core/device.h"

#include <cuda_runtime.h>

#include <array>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <new>
#include <stdexcept>
#include <string>
#include <utility>

namespace {

int fail(const char* message) {
    std::cerr << message << '\n';
    return 1;
}

bool cuda_unavailable(cudaError_t err) {
    return err == cudaErrorNoDevice || err == cudaErrorInsufficientDriver;
}

template <typename Exception, typename Fn>
int expect_throws(Fn&& fn, const char* label) {
    try {
        fn();
    } catch (const Exception&) { return 0; }
    std::cerr << label << " did not throw expected exception\n";
    return 1;
}

int expect_size(std::size_t actual, std::size_t expected, const char* label) {
    if (actual == expected) { return 0; }
    std::cerr << label << " expected " << expected << ", got " << actual << '\n';
    return 1;
}

int expect_ptr(void* actual, void* expected, const char* label) {
    if (actual == expected) { return 0; }
    std::cerr << label << " expected " << expected << ", got " << actual << '\n';
    return 1;
}

int expect_no_last_error(const char* label) {
    const cudaError_t err = cudaGetLastError();
    if (err == cudaSuccess) { return 0; }
    std::cerr << label << " left the runtime's last error set: " << cudaGetErrorString(err) << '\n';
    return 1;
}

} // namespace

int main() {
    int count                   = 0;
    const cudaError_t count_err = cudaGetDeviceCount(&count);
    if (cuda_unavailable(count_err)) {
        std::cout << "SKIP: no usable CUDA device\n";
        return 77;
    }
    if (count_err != cudaSuccess) {
        std::cerr << "cudaGetDeviceCount failed: " << cudaGetErrorString(count_err) << '\n';
        return 1;
    }
    if (count == 0) {
        std::cout << "SKIP: no CUDA devices\n";
        return 77;
    }

    int failures = 0;
    CUDA_CHECK(cudaSetDevice(0));

    infernix::DeviceBuffer empty;
    failures += expect_ptr(empty.p, nullptr, "empty device buffer pointer");
    failures += expect_size(empty.bytes, 0, "empty device buffer size");

    const std::array<std::uint8_t, 8> host_source{0, 1, 2, 3, 4, 5, 6, 7};
    std::array<std::uint8_t, 8> host_destination{};
    infernix::DeviceBuffer buffer(host_source.size());
    buffer.copy_from_host(host_source.data(), host_source.size());
    buffer.copy_to_host(host_destination.data(), host_destination.size());
    if (host_destination != host_source) {
        ++failures;
        std::cerr << "device buffer round trip changed payload\n";
    }
    failures += expect_throws<std::out_of_range>(
        [&] { buffer.copy_from_host(host_source.data(), 2, buffer.bytes - 1); },
        "device buffer upload range");
    infernix::DeviceBuffer moved_buffer(std::move(buffer));
    failures += expect_ptr(buffer.p, nullptr, "moved-from device buffer pointer");
    failures += expect_size(buffer.bytes, 0, "moved-from device buffer size");
    failures += expect_size(moved_buffer.bytes, host_source.size(), "moved device buffer size");

    infernix::DeviceArena arena(1024);
    failures += expect_size(arena.capacity(), 1024, "arena.capacity");
    failures += expect_size(arena.used(), 0, "arena.used initial");
    failures += expect_size(arena.peak_used(), 0, "arena.peak initial");
    if (arena.base() == nullptr) {
        ++failures;
        std::cerr << "arena base is null\n";
    }

    auto* base       = static_cast<unsigned char*>(arena.base());
    infernix::Tensor a = arena.alloc(infernix::DType::BF16, {3, 5});
    failures += expect_ptr(a.data, base, "first allocation pointer");
    failures += expect_size(a.bytes(), 30, "first allocation bytes");
    failures += expect_size(arena.used(), 30, "arena.used after first allocation");
    failures += expect_size(arena.peak_used(), 30, "arena.peak after first allocation");

    infernix::Tensor b = arena.alloc(infernix::DType::U8, {17}, 64);
    failures += expect_ptr(b.data, base + 64, "second allocation pointer");
    if (reinterpret_cast<std::uintptr_t>(b.data) % 64 != 0) {
        ++failures;
        std::cerr << "second allocation is not 64-byte aligned\n";
    }
    failures += expect_size(arena.used(), 81, "arena.used after second allocation");
    failures += expect_size(arena.peak_used(), 81, "arena.peak after second allocation");

    const std::size_t used_before_scope = arena.used();
    void* transient_ptr                 = nullptr;
    std::size_t peak_after_transient    = 0;
    {
        auto outer_scope         = arena.scope();
        infernix::Tensor transient = arena.alloc(infernix::DType::U8, {11}, 128);
        transient_ptr            = transient.data;
        const std::size_t used   = arena.used();
        if (used <= used_before_scope) {
            ++failures;
            std::cerr << "transient allocation did not advance arena cursor\n";
        }
        {
            auto inner_scope = arena.scope();
            (void)arena.alloc(infernix::DType::U8, {7}, 64);
        }
        failures += expect_size(arena.used(), used, "arena.used after nested scope");
        peak_after_transient = arena.peak_used();
    }
    failures += expect_size(arena.peak_used(), peak_after_transient, "arena.peak after scope exit");
    failures += expect_size(arena.used(), used_before_scope, "arena.used after scope exit");
    infernix::Tensor reused = arena.alloc(infernix::DType::U8, {5}, 128);
    failures += expect_ptr(reused.data, transient_ptr, "allocation after scope pointer");

    const std::size_t used_before_exception_scope = arena.used();
    failures += expect_throws<std::runtime_error>(
        [&] {
            auto exception_scope = arena.scope();
            (void)arena.alloc(infernix::DType::U8, {9}, 64);
            throw std::runtime_error("scope unwind");
        },
        "arena scope exception");
    failures +=
        expect_size(arena.used(), used_before_exception_scope, "arena.used after exception scope");

    const std::size_t used_before_failures = arena.used();
    const std::size_t peak_before_failures = arena.peak_used();
    failures += expect_throws<std::bad_alloc>(
        [&] { (void)arena.alloc(infernix::DType::FP32, {300}, 256); }, "arena oom");
    // The overflow says what it asked, where it would have started and the capacity (GitHub #115).
    try {
        (void)arena.alloc(infernix::DType::FP32, {300}, 256);
        ++failures;
        std::cerr << "arena oom did not throw ArenaExhausted\n";
    } catch (const infernix::ArenaExhausted& e) {
        failures += expect_size(e.requested(), 1200, "ArenaExhausted.requested");
        failures += expect_size(e.offset(), 256, "ArenaExhausted.offset");
        failures += expect_size(e.capacity(), 1024, "ArenaExhausted.capacity");
        const char* expected = "workspace arena exhausted: 1200 bytes asked at offset 256 of a 1024-byte arena (0.0 MiB short)";
        if (std::strcmp(e.what(), expected) != 0) {
            ++failures;
            std::cerr << "ArenaExhausted.what: \"" << e.what() << "\"\n";
        }
    }
    failures += expect_size(arena.used(), used_before_failures, "arena.used after oom");
    failures += expect_size(arena.peak_used(), peak_before_failures, "arena.peak after oom");
    // A layer's context goes before the message and the figures stay (runtime::rethrow_with_context).
    {
        const infernix::ArenaExhausted inner(1200, 256, 1024);
        const infernix::ArenaExhausted outer(inner, "qwen4/layers/39: ");
        failures += expect_size(outer.requested(), 1200, "ArenaExhausted with context: requested");
        const std::string expected = std::string("qwen4/layers/39: ") + inner.what();
        if (expected != outer.what()) {
            ++failures;
            std::cerr << "ArenaExhausted with context: \"" << outer.what() << "\"\n";
        }
    }
    // A test's injected overflow (testing::arm_arena_exhausted_here), in an arena of its own: the second allocation
    // from the arming throws although it fits, says it was injected, and leaves the arena as it was; disarmed,
    // allocations fit again.
    {
        infernix::DeviceArena injected_arena(4096);
        const std::uint64_t injected_before = infernix::testing::arena_exhausted_injections();
        infernix::testing::arm_arena_exhausted_here(2);
        (void)injected_arena.alloc(infernix::DType::U8, {4});
        const std::size_t used_before_injection = injected_arena.used();
        try {
            (void)injected_arena.alloc(infernix::DType::U8, {4});
            ++failures;
            std::cerr << "the injected overflow did not throw\n";
        } catch (const infernix::ArenaExhausted& e) {
            if (std::strstr(e.what(), "(injected by a test)") == nullptr) {
                ++failures;
                std::cerr << "injected ArenaExhausted.what: \"" << e.what() << "\"\n";
            }
        }
        failures += expect_size(injected_arena.used(), used_before_injection, "arena.used after the injected overflow");
        failures += expect_size(infernix::testing::arena_exhausted_injections() - injected_before, 1,
                                "arena_exhausted_injections after one injection");
        infernix::testing::arm_arena_exhausted_here(2);
        infernix::testing::disarm_arena_exhausted_everywhere();
        for (int i = 0; i < 3; ++i) { (void)injected_arena.alloc(infernix::DType::U8, {4}); }
        failures += expect_size(infernix::testing::arena_exhausted_injections() - injected_before, 1,
                                "no injection after disarm_arena_exhausted_everywhere");
    }

    arena.reset();
    failures += expect_size(arena.used(), 0, "arena.used after reset");
    failures += expect_size(arena.peak_used(), peak_before_failures, "arena.peak after reset");
    arena.reset_peak();
    failures += expect_size(arena.peak_used(), 0, "arena.peak after reset_peak on empty arena");
    infernix::Tensor c = arena.alloc(infernix::DType::U8, {4});
    failures += expect_ptr(c.data, base, "allocation after reset pointer");
    failures += expect_size(arena.peak_used(), 4, "arena.peak after reset allocation");

    // A scope that outlives a reset() must not rewind the next generation's live allocations.
    {
        auto stale_scope = arena.scope();
        (void)arena.alloc(infernix::DType::U8, {8});
        arena.reset();
        (void)arena.alloc(infernix::DType::U8, {64}, 64);
        (void)arena.alloc(infernix::DType::U8, {64}, 64);
    }
    failures += expect_size(arena.used(), 128, "arena.used after a scope outlived reset");
    arena.reset();
    arena.reset_peak();
    infernix::Tensor after_generation = arena.alloc(infernix::DType::U8, {4});
    failures += expect_ptr(after_generation.data, base, "allocation after generation reset");

    infernix::DeviceArena moved(std::move(arena));
    if (arena.base() != nullptr || arena.capacity() != 0 || arena.used() != 0) {
        ++failures;
        std::cerr << "move construction did not clear source arena\n";
    }
    failures += expect_size(arena.peak_used(), 0, "moved-from arena peak");
    failures += expect_size(moved.capacity(), 1024, "moved arena capacity");
    failures += expect_size(moved.peak_used(), 4, "moved arena peak");

    void* external = nullptr;
    CUDA_CHECK(cudaMalloc(&external, 512));
    {
        infernix::DeviceArena borrowed(infernix::DeviceSpan{external, 512});
        failures += expect_ptr(borrowed.base(), external, "borrowed arena base");
        failures += expect_size(borrowed.capacity(), 512, "borrowed arena capacity");
        const infernix::Tensor item = borrowed.alloc(infernix::DType::U8, {17}, 64);
        failures += expect_ptr(item.data, external, "borrowed arena allocation");
        failures += expect_size(borrowed.used(), 17, "borrowed arena used");
    }
    CUDA_CHECK(cudaMemset(external, 0, 512));
    CUDA_CHECK(cudaFree(external));

    infernix::PinnedHostBuffer pinned(128);
    if (pinned.data() == nullptr) {
        ++failures;
        std::cerr << "pinned data is null\n";
    }
    failures += expect_size(pinned.size(), 128, "pinned.size");
    std::memset(pinned.data(), 0x5a, pinned.size());

    // A failed allocation is reported once, by its exception: the runtime's last error is consumed,
    // so the next launch's error check does not abort a process that recovered from it (closed PR #46:
    // a prefill workspace that did not fit, then the next request's launch).
    constexpr std::size_t kImpossible = std::size_t{1} << 50;
    failures += expect_throws<std::runtime_error>([] { infernix::DeviceBuffer huge(kImpossible); },
                                                  "impossible device buffer");
    failures += expect_no_last_error("a failed device buffer");
    failures += expect_throws<std::runtime_error>([] { infernix::DeviceArena huge(kImpossible); },
                                                  "impossible device arena");
    failures += expect_no_last_error("a failed device arena");
    failures += expect_throws<std::runtime_error>([] { infernix::PinnedHostBuffer huge(kImpossible); },
                                                  "impossible pinned buffer");
    failures += expect_no_last_error("a failed pinned buffer");

    return failures == 0 ? 0 : fail("arena test failed");
}
