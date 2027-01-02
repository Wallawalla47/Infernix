#include "core/launch_context.h"
#include "runtime/expert_offload/retire_writers.h"

#include <cstdio>
#include <stdexcept>

int main() {
    using namespace infernix::runtime::expert_offload;
    infernix::LaunchSetting attribute;
    int setup = 0;
    const infernix::LaunchContext a{7, 170}, b{9, 120}, reset{10, 170};
    auto launch = [&](infernix::LaunchContext context, bool fail = false) {
        attribute.ensure(context, [&] {
            ++setup;
            if (fail) { throw std::runtime_error("refused"); }
        });
        return context.multiprocessors;
    };
    try {
        launch(a, true);
        return 1;
    } catch (const std::runtime_error&) {}
    if (launch(b) != 120 || launch(a) != 170 || launch(a) != 170 || setup != 3) { return 1; }
    if (launch(b) != 120 || launch(a) != 170 || launch(reset) != 170 || setup != 6) { return 1; }
    for (int fault = 0; fault <= 4; ++fault) {
        for (int refused = 0; refused <= 2; ++refused) {
            int calls = 0, drains = 0;
            const auto result = retire_writers(true, [&](bool) {
                if (++calls == fault || ++calls == fault) { throw std::runtime_error("record or wait"); }
            }, [&](bool expansion) noexcept {
                drains |= expansion ? 2 : 1;
                return refused != (expansion ? 2 : 1);
            });
            if (!fault && (drains || result != Retirement::Joined)) { return 1; }
            if (fault && (drains != 3 || result != (refused ? Retirement::Quarantined : Retirement::Drained))) { return 1; }
        }
    }
    std::puts("context switches, retry and expert writer retirement passed");
}
