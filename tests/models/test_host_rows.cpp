// A picture's rows wait in page-locked memory where the process may lock it, and in ordinary memory where it may not: the
// refusal stopped the Engine (IC-D218, IC-D342). Except for the successful allocation test, CPU only: the adapter is replaced by testing::set_page_lock_view.
#include "core/page_lock_limit.h"
#include "models/host_rows.h"

#include <cstdint>
#include <cstring>
#include <iostream>
#include <utility>

int main(int argc, char**) {
    constexpr std::uint64_t kGiB = 1ULL << 30;
    int failures                 = 0;
    // 100 MiB of room below the limit (12 GiB less the 1 GiB margin), as beside an automatic Host tier.
    infernix::testing::set_page_lock_view([] { return std::pair<std::uint64_t, std::uint64_t>{12 * kGiB, 11 * kGiB - (100ULL << 20)}; });
    constexpr std::size_t kPhoto = std::size_t{115} << 20;
    const infernix::models::HostRows photo(kPhoto);
    if (photo.page_locked() || photo.data() == nullptr || photo.size() != kPhoto) {
        std::cerr << "FAIL: rows past the limit did not get ordinary memory\n";
        ++failures;
    } else {
        std::memset(photo.data(), 1, kPhoto);
    }
    if (argc > 1) {
        constexpr std::size_t bytes = 80ULL << 20;
        {
            const auto other = infernix::reserve_page_lock(bytes, "concurrent pin");
            if (infernix::models::HostRows(bytes).page_locked()) { ++failures; }
        }
        if (!infernix::models::HostRows(bytes).page_locked()) {
            std::cerr << "FAIL: one 80 MiB allocation charged twice\n";
            ++failures;
        }
    }
    // A small picture asks too, once the room is gone: a request may hold many of them.
    infernix::testing::set_page_lock_view([] { return std::pair<std::uint64_t, std::uint64_t>{12 * kGiB, 11 * kGiB}; });
    if (infernix::models::HostRows(1 << 20).page_locked()) {
        std::cerr << "FAIL: a small picture was page-locked past the limit\n";
        ++failures;
    }
    infernix::testing::set_page_lock_view({});
    if (failures == 0) { std::cout << "a picture's rows go to ordinary memory where no more may be page-locked\n"; }
    return failures == 0 ? 0 : 1;
}
