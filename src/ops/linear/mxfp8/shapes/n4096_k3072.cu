// Mistral 5 Nano shared expert up projection (w1, ReLU² after it), MXFP8 with BF16 activations
// (W8A16). [16384, 2560]'s selection until the Phase 4 sweep; the exact route only
// (mistral5_schedules.cuh).
#include "ops/linear/mxfp8/shapes/mistral5_schedules.cuh"

namespace infernix::ops::detail {
namespace {
using Geometry = Fp8Geometry<4096, 3072>;
} // namespace

const Mxfp8LinearShape kMxfp8N4096K3072{4096, 3072, mistral5::wide_a16<Geometry>};
} // namespace infernix::ops::detail
