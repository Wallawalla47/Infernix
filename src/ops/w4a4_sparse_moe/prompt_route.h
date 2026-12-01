#pragma once

// The parts of the prompt route (moe_experts_prompt) its two files share: wide.cu (the route and its plan) and b16.cu
// (the NVFP4 experts on BF16 activations).

#include "infernix/ops/w4a4_sparse_moe.h"

namespace infernix::ops::w4a4_moe::detail {

// The call's work tiles of `tile` entries (16, 64 or 128) in job order, each job's record and the one pass's tile range
// (ws.tiles, ws.job_records, ws.pass_tiles). Needs the call's dispatch.
void plan_prompt_tiles(int tile, const Workspace& ws, const Bank& bank, cudaStream_t stream);

// An NVFP4 bank's experts on BF16 x [columns][H] (moe_experts_prompt under A16).
void experts_prompt_b16(const std::uint16_t* x, std::int32_t columns, const Routing& routing, const Bank& bank,
                        const Workspace& ws, std::uint16_t* outputs, cudaStream_t stream);

} // namespace infernix::ops::w4a4_moe::detail
