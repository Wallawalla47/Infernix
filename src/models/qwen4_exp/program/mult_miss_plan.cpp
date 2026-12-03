#include "models/qwen4_exp/program/mult_miss_plan.h"

#include "core/device.h"

#include <cuda_runtime.h>

namespace infernix::models::qwen4_exp {

MultMissPlanBuffers::MultMissPlanBuffers(ops::offloaded_moe::MissCostParams initial, bool reproducible)
    : skew_(initial, reproducible) {
    void* raw = nullptr;
    CUDA_CHECK(cudaHostAlloc(&raw, sizeof(ops::offloaded_moe::MissCostParams),
                             cudaHostAllocMapped | cudaHostAllocPortable));
    params_  = static_cast<ops::offloaded_moe::MissCostParams*>(raw);
    *params_ = initial;
}

MultMissPlanBuffers::~MultMissPlanBuffers() {
    if (params_ != nullptr) {
        (void)cudaFreeHost(params_);
        params_ = nullptr;
    }
}

} // namespace infernix::models::qwen4_exp
