// A picture's encoded rows wait in page-locked memory where the process may lock it, and in ordinary memory where it may not: the
// refusal stopped the Engine (IC-D218). CPU only: the adapter is replaced by testing::set_page_lock_view.
#include "core/page_lock_limit.h"
#include "models/qwen3_5/execution/vision_overlay.h"

#include <cstdint>
#include <cstring>
#include <iostream>
#include <utility>

int main() {
    constexpr std::uint64_t kGiB = 1ULL << 30;
    // 100 MiB of room below the limit (12 GiB less the 1 GiB margin), as beside an automatic Host tier.
    infernix::testing::set_page_lock_view([] { return std::pair<std::uint64_t, std::uint64_t>{12 * kGiB, 11 * kGiB - (100ULL << 20)}; });
    int failures = 0;
    for (const std::size_t bytes : {std::size_t{115} << 20}) {
        const auto result = infernix::models::qwen3_5::execution::vision_result(bytes);
        if (result.buffer != nullptr || result.data() == nullptr || result.bytes != bytes) {
            std::cerr << "FAIL: " << bytes << " bytes past the limit did not get ordinary memory\n";
            ++failures;
        } else {
            std::memset(result.data(), 1, bytes);
        }
    }
    // A small picture asks too, once the room is gone: a request may hold many of them.
    infernix::testing::set_page_lock_view([] { return std::pair<std::uint64_t, std::uint64_t>{12 * kGiB, 11 * kGiB}; });
    if (infernix::models::qwen3_5::execution::vision_result(1 << 20).buffer != nullptr) {
        std::cerr << "FAIL: a small picture was page-locked past the limit\n";
        ++failures;
    }
    infernix::testing::set_page_lock_view({});
    if (failures == 0) { std::cout << "a picture's rows go to ordinary memory where no more may be page-locked\n"; }
    return failures == 0 ? 0 : 1;
}
