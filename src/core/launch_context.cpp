#include "core/launch_context.h"

#include "core/device.h"

#include <cuda.h>
#include <stdexcept>
#include <string>

namespace infernix {
namespace {

thread_local LaunchContext current{};
thread_local bool dedicated = false;

void check(CUresult result) {
    if (result == CUDA_SUCCESS) { return; }
    const char* name = nullptr;
    (void)cuGetErrorName(result, &name);
    throw std::runtime_error(std::string("CUDA launch context: ") + (name ? name : "query failed"));
}

} // namespace

LaunchContext launch_context() {
    if (dedicated) { return current; }
    CUcontext context = nullptr;
    CUresult result = cuCtxGetCurrent(&context);
    if (result == CUDA_ERROR_NOT_INITIALIZED || (result == CUDA_SUCCESS && !context)) {
        CUDA_CHECK(cudaFree(nullptr)); // first runtime use by a standalone caller
        result = cuCtxGetCurrent(&context);
    }
    check(result);
    unsigned long long id = 0;
    check(cuCtxGetId(context, &id));
    if (!current.multiprocessors || current.id != id) {
        CUdevice device{};
        int count = 0;
        check(cuCtxGetDevice(&device));
        check(cuDeviceGetAttribute(&count, CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT, device));
        current = {id, count};
    }
    return current;
}

void bind_launch_worker() {
    dedicated = false;
    current = launch_context();
    dedicated = true;
}

} // namespace infernix
