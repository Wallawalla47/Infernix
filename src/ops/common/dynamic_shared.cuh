#pragma once

// Dynamic shared memory and carveout are context-local kernel settings.
#include "core/launch_context.h"
#include "core/device.h" // CUDA_CHECK

#include <cuda_runtime.h>

namespace infernix::ops::detail {

// Raises `Kernel`'s dynamic shared-memory limit to `Bytes` and returns `Bytes`, the launch's dynamic size.
template <auto Kernel, int Bytes, bool PreferShared = false>
int reserve_dynamic_shared() {
    static thread_local LaunchSetting setting;
    setting.ensure(launch_context(), [] {
        if constexpr (Bytes > 0) {
            CUDA_CHECK(cudaFuncSetAttribute(Kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, Bytes));
        }
        if constexpr (PreferShared) {
            CUDA_CHECK(cudaFuncSetAttribute(Kernel, cudaFuncAttributePreferredSharedMemoryCarveout,
                                            cudaSharedmemCarveoutMaxShared));
        }
    });
    return Bytes;
}

// The launch's dynamic shared-memory size for a kernel that needs `Bytes`: past 48 KiB the buffer is dynamic and the
// limit is raised (reserve_dynamic_shared); within it the size is `Bytes` for a dynamic buffer (`Dynamic`) and 0 for
// a static one.
template <int Bytes, auto Kernel, bool Dynamic = false>
int prepare_dynamic_shared() {
    static_assert(Bytes <= 99 * 1024);
    if constexpr (Bytes > 48 * 1024) {
        return reserve_dynamic_shared<Kernel, Bytes>();
    } else {
        return Dynamic ? Bytes : 0;
    }
}

} // namespace infernix::ops::detail
