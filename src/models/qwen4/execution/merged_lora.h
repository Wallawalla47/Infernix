#pragma once

// A --lora adapter's modules merged into small matrices at load (docs/lora.md): W' = W + sum_i s_i B_i A_i, summed in FP32 from the represented W and rounded once
// into W's own class of storage. A call then runs the kernels it runs without an adapter. The hyper-connection mixes take this: two or three matrices a mix, read at
// every step of every token, where a term beside each would cost more than the matrices.

#include "artifact/peft_lora.h"
#include "core/weight.h"

#include <cstddef>
#include <cstdint>
#include <span>

namespace infernix::models::qwen4::execution {

struct MergedModule {
    const artifact::PeftLoraModule* module = nullptr;
    std::int32_t first_row                 = 0; // of the matrix: the module's rows stand at [first_row, first_row + out)
};

// The device bytes of `base` merged: BF16 rows for a BF16 matrix (packed or not), codes and scales for a Q8_G32_FP16 one. Throws std::invalid_argument for a matrix
// of another format.
[[nodiscard]] std::size_t merged_weight_bytes(const Weight& base);

// Writes the merged matrix to `device` (merged_weight_bytes(base) on a 256-byte boundary) and returns it. `base` is only read. Waits for the device.
[[nodiscard]] Weight merge_lora(const Weight& base, const artifact::PeftLoraAdapter& adapter, std::span<const MergedModule> modules, void* device);

} // namespace infernix::models::qwen4::execution
