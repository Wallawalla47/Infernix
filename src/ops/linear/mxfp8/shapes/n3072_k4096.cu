// Mistral 5 Nano sparse-MQA output projection and shared expert down projection (w2), MXFP8 with
// BF16 activations (W8A16). [2560, 6144]'s selection until the Phase 4 sweep; the exact route only
// (mistral5_schedules.cuh).
#include "ops/linear/mxfp8/shapes/mistral5_schedules.cuh"

namespace infernix::ops::detail {
namespace {
using Geometry = Fp8Geometry<3072, 4096>;
} // namespace

const Mxfp8LinearShape kMxfp8N3072K4096{3072, 4096, mistral5::narrow_a16<Geometry>};
} // namespace infernix::ops::detail
