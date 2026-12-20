#pragma once
#include "ops/linear/nvfp4/nvfp4_schedule.cuh"

namespace infernix::ops::detail {
template <int Tokens, int Warps, int Stages>
using Nvfp4SlicedInstance =
    Nvfp4A16SlicedKMmaSchedule<Warps, Tokens,
                               (Nvfp4A16SlicedKMmaSchedule<Warps, Tokens, 1, Cache::ca, Cache::cg,
                                                           Nvfp4ActivationStage::PaddedZero,
                                                           Stages>::kSharedBytes <= 99 * 1024 / 2
                                    ? 2
                                    : 1),
                               Cache::ca, Cache::cg, Nvfp4ActivationStage::PaddedZero, Stages>;
// Several row tiles a block, each row in the one-tile instance's reduction order.
template <int Tokens, int Warps, int Stages, int RowTiles, int PerSm>
using Nvfp4SlicedRowsInstance = Nvfp4A16SlicedKMmaSchedule<Warps, Tokens, PerSm, Cache::ca, Cache::cg, Nvfp4ActivationStage::PaddedZero,
                                                           Stages, RowTiles>;
} // namespace infernix::ops::detail
