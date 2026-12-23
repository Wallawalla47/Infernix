#pragma once
#include "ops/linear/fp8/fp8_schedule.cuh"

namespace infernix::ops::detail {
using Fp8A8T64R128K128 =
    Fp8A8MmaSchedule<64, 128, 128, 2, 4, 2, 2, Cache::cg, Cache::cg,
                     Fp8MmaFragmentPipeline::PingPong, Fp8MmaRaster::TokenFast>;
using Fp8A8T16R64K128 = Fp8A8MmaSchedule<16, 64, 128, 1, 2, 2, 4, Cache::cg, Cache::cg,
                                         Fp8MmaFragmentPipeline::PingPong, Fp8MmaRaster::TokenFast>;
using Fp8A8T16R128K128 =
    Fp8A8MmaSchedule<16, 128, 128, 1, 4, 2, 2, Cache::cg, Cache::cg,
                     Fp8MmaFragmentPipeline::PingPong, Fp8MmaRaster::TokenFast>;
using Fp8A8T32R32K128 = Fp8A8MmaSchedule<32, 32, 128, 1, 2, 3, 3, Cache::cg, Cache::cg,
                                         Fp8MmaFragmentPipeline::PingPong, Fp8MmaRaster::TokenFast>;
using Fp8A8T32R64K128 = Fp8A8MmaSchedule<32, 64, 128, 1, 2, 3, 2, Cache::cg, Cache::cg,
                                         Fp8MmaFragmentPipeline::PingPong, Fp8MmaRaster::TokenFast>;
using Fp8A8T32R128K128 =
    Fp8A8MmaSchedule<32, 128, 128, 2, 4, 2, 2, Cache::cg, Cache::cg,
                     Fp8MmaFragmentPipeline::PingPong, Fp8MmaRaster::TokenFast>;
using Fp8A8T64R64K128 = Fp8A8MmaSchedule<64, 64, 128, 2, 2, 3, 2, Cache::cg, Cache::cg,
                                         Fp8MmaFragmentPipeline::PingPong, Fp8MmaRaster::TokenFast>;
using Fp8A8T64R64K128S2 =
    Fp8A8MmaSchedule<64, 64, 128, 2, 2, 2, 3, Cache::cg, Cache::cg,
                     Fp8MmaFragmentPipeline::PingPong, Fp8MmaRaster::TokenFast>;
using Fp8A8T64R128K256 =
    Fp8A8MmaSchedule<64, 128, 256, 2, 4, 2, 1, Cache::cg, Cache::cg,
                     Fp8MmaFragmentPipeline::PingPong, Fp8MmaRaster::TokenFast>;
// The A8 residual profile's tiles: two activation planes per stage.
using Fp8A8ResidualT32R64 =
    Fp8A8MmaSchedule<32, 64, 128, 1, 2, 3, 2, Cache::cg, Cache::cg,
                     Fp8MmaFragmentPipeline::PingPong, Fp8MmaRaster::TokenFast, 1, 2>;
using Fp8A8ResidualT32R128 =
    Fp8A8MmaSchedule<32, 128, 128, 2, 4, 2, 2, Cache::cg, Cache::cg,
                     Fp8MmaFragmentPipeline::PingPong, Fp8MmaRaster::TokenFast, 1, 2>;
using Fp8A8ResidualT64R64 =
    Fp8A8MmaSchedule<64, 64, 128, 2, 2, 2, 2, Cache::cg, Cache::cg,
                     Fp8MmaFragmentPipeline::PingPong, Fp8MmaRaster::TokenFast, 1, 2>;
using Fp8A8ResidualT64R128 =
    Fp8A8MmaSchedule<64, 128, 128, 2, 4, 2, 1, Cache::cg, Cache::cg,
                     Fp8MmaFragmentPipeline::PingPong, Fp8MmaRaster::TokenFast, 1, 2>;

using Fp8A16RingT32R64   = Fp8A16RingMmaSchedule<32, 64, 1, 4, 6, 1>;
using Fp8A16RingT32R64S3 = Fp8A16RingMmaSchedule<32, 64, 1, 4, 3, 2>;
using Fp8A16RingT32R128  = Fp8A16RingMmaSchedule<32, 128, 1, 8, 4, 1>;
using Fp8A16RingT64R128  = Fp8A16RingMmaSchedule<64, 128, 2, 4, 3, 1>;
template <int Tokens, int Warps, int Stages>
using Fp8SlicedInstance = Fp8A16SlicedKMmaSchedule<
    Warps, Tokens, (Stages * (16 * Warps * 64 + Warps * Tokens * 128) > 48 * 1024 ? 1 : 2),
    Cache::ca, Cache::cg, Fp8ActivationStage::PaddedZero, Stages>;
// RowTiles rows of 16 a block over one copy of the activations, each in the one-tile instance's reduction order.
template <int Tokens, int Warps, int Stages, int RowTiles, int PerSm>
using Fp8SlicedRowsInstance = Fp8A16SlicedKMmaSchedule<Warps, Tokens, PerSm, Cache::ca, Cache::cg, Fp8ActivationStage::PaddedZero, Stages, RowTiles>;
} // namespace infernix::ops::detail
