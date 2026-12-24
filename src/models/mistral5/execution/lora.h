#pragma once

#include "core/layout.h"
#include "infernix/ops/expert_lora_factors.h"
#include "infernix/ops/lora.h"

#include <cuda_runtime.h>

#include <array>
#include <cstddef>

namespace infernix::models::mistral5 {

// All adapted row intervals of a single physical projection. A's
// rows are stacked in module order, with one padded rank per site.
// Device addresses are null on a geometry-only pass.
struct LoraTerm {
    const void* b = nullptr;
    int first = 0, rows = 0;
    float scale = 0;
};

struct LoraGroup {
    const void* a = nullptr;
    int k = 0, rank = 0, count = 0;
    std::array<LoraTerm, 4> terms{};
    ops::LoraAlwaysRows always{}; // of a joined adapter (ops::LoraShrinkWeight::always)
};

struct LoraLayer {
    LoraGroup input, gates, output;
    LoraGroup index_query, index_key, index_weights;
    LoraGroup ffn_up, ffn_down;
    LoraGroup latent_down, latent_up;
    LoraGroup router;
    ops::ExpertLoraFactors experts{};
    ops::LoraLaneMask lanes{}; // set only in the call-local view for a mixed decode batch
    bool always_only = false;  // ops::ExpertLoraHook::always_only
};

// Term scratch follows the base projection's transient workspace.
// Separate gate is the Q8 GDP kernel's split Z output.
[[nodiscard]] std::size_t lora_workspace_bytes(const LoraGroup& group, int columns, bool lossless);
void add_lora(const LoraGroup& group, const Tensor& x, Tensor& y, bool lossless, WorkspaceArena& work,
              cudaStream_t stream, Tensor* gate = nullptr, ops::LoraLaneMask lanes = {});

} // namespace infernix::models::mistral5
