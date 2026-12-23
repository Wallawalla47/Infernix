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
// RowTiles rows of 16 a block over one copy of the activations, each in the one-tile instance's reduction order. From about eight
// columns a tile reads more activations from the L2 cache than weights from the memory (at 16 columns 16 KB a K block of 512
// beside 4.6 KB), which held one-tile blocks to 0.8-1.1 TB/s; two or four tiles a block read them half or a quarter as often. Not
// for parents so short that the blocks no longer fill the SMs. WeightStages > Stages: split copies (nvfp4_schedule.cuh).
template <int Tokens, int Warps, int Stages, int RowTiles, int PerSm, int WeightStages = Stages>
using Nvfp4SlicedRowsInstance = Nvfp4A16SlicedKMmaSchedule<Warps, Tokens, PerSm, Cache::ca, Cache::cg, Nvfp4ActivationStage::PaddedZero,
                                                           Stages, RowTiles, WeightStages>;
} // namespace infernix::ops::detail
