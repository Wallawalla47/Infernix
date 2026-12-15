// Inkling 2's binding capacity judgement (models/inkling2/program/admission.h): a resume that fits the pool alone
// is never judged impossible because of the pages other lanes hold now, and the matched path's pages count once.
// Pure: no GPU.

#include "models/inkling2/program/admission.h"

#include <iostream>

namespace {

using infernix::models::inkling2::detail::BindingPages;

int check(bool condition, const char* message) {
    if (condition) { return 0; }
    std::cerr << message << '\n';
    return 1;
}

} // namespace

int main() {
    int failures = 0;
    constexpr std::uint32_t kCapacity = 12; // the scratch page included
    constexpr std::uint32_t kScratch  = 1;

    // A ten-page lane resuming from a four-page prefix of which three blocks are on the Host only: it allocates six
    // own pages and three restored blocks, maps one resident block, and the pool keeps the scratch page: 11 of 12.
    const BindingPages host_backed{.through = 10, .path = 4, .host_only = 3};
    failures += check(host_backed.own() == 6 && host_backed.need() == 9, "the binding allocates its own pages and the restored blocks");
    failures += check(host_backed.footprint(kScratch) == 11, "the path's pages count once: 6 + 3 + 1 resident + 1 scratch");
    failures += check(host_backed.fits_alone(kScratch, kCapacity), "a host-backed binding that fits alone is possible");

    // The shortage now is separate: six pages free while another lane is resident do not make it impossible.
    constexpr std::uint32_t kFreeNow = 6;
    failures += check(host_backed.need() > kFreeNow && host_backed.fits_alone(kScratch, kCapacity),
                      "a temporary resident-lane shortage leaves the source eligible");

    // An exact fit, and one page more.
    const BindingPages exact{.through = 11, .path = 4, .host_only = 3};
    failures += check(exact.footprint(kScratch) == kCapacity && exact.fits_alone(kScratch, kCapacity),
                      "a binding filling the pool exactly is possible");
    const BindingPages over{.through = 12, .path = 4, .host_only = 3};
    failures += check(!over.fits_alone(kScratch, kCapacity), "a binding beyond the pool alone is impossible");

    // Tree modes reserve two shadow pages a shadow lane for good.
    failures += check(!exact.fits_alone(kScratch + 2U * 3U, kCapacity), "the shadow lanes' pages are not available to a binding");
    failures += check(!host_backed.fits_alone(kScratch + 2U, kCapacity), "11 + 2 shadow pages do not fit 12");
    const BindingPages smaller{.through = 8, .path = 4, .host_only = 3};
    failures += check(smaller.fits_alone(kScratch + 2U, kCapacity), "a binding that fits beside the shadow pages is possible");

    // A fresh request with no path.
    const BindingPages fresh{.through = 11, .path = 0, .host_only = 0};
    failures += check(fresh.need() == 11 && fresh.fits_alone(kScratch, kCapacity), "a fresh binding takes its own pages only");

    if (failures == 0) { std::cout << "inkling2 binding capacity: all checks passed\n"; }
    return failures == 0 ? 0 : 1;
}
