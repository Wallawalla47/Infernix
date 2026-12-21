// Mistral 5 Nano indexer query (wq_b: 4 heads x 128, after the indexer's LayerNorm of the normed
// input, so not in the q/k/v parent), MXFP8 with BF16 activations (W8A16). [1280, 2560]'s selection until the Phase 4 sweep; the exact route only
// (mistral5_schedules.cuh).
#include "ops/linear/mxfp8/shapes/mistral5_schedules.cuh"

namespace infernix::ops::detail {
namespace {
using Geometry = Fp8Geometry<512, 3072>;
} // namespace

const Mxfp8LinearShape kMxfp8N512K3072{512, 3072, mistral5::small_a16<Geometry>};
} // namespace infernix::ops::detail
