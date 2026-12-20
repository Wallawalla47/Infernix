// Mistral 5 drafter. The history-only KV slice of QKV must give
// the same bits as proposal forward, even across prompt chunks.
#include "ops/linear/nvfp4/nvfp4_shapes.h"
#include "ops/linear/nvfp4/nvfp4_launch.cuh"
#include "ops/linear/nvfp4/nvfp4_invariant.cuh"

namespace infernix::ops::detail {
namespace {
bool no_a4(std::int32_t, std::int32_t) { return false; }

template <int N, int K>
constexpr Nvfp4LinearShape projection{N, K, nvfp4_invariant<N, K>, nullptr, no_a4, nvfp4_invariant<N, K>};
} // namespace

const Nvfp4LinearShape kNvfp4N3072K6144 = projection<3072, 6144>;
const Nvfp4LinearShape kNvfp4N4608K3072 = projection<4608, 3072>;
const Nvfp4LinearShape kNvfp4N512K3072  = projection<512, 3072>;
const Nvfp4LinearShape kNvfp4N128K3072  = projection<128, 3072>;
const Nvfp4LinearShape kNvfp4N4096K3072 = projection<4096, 3072>;
const Nvfp4LinearShape kNvfp4N768K3072  = projection<768, 3072>;
const Nvfp4LinearShape kNvfp4N3072K768  = projection<3072, 768>;
// The DFlash2 drafter's: attention output, MLP gate/up and down, feature projection.
const Nvfp4LinearShape kNvfp4N3072K3072  = projection<3072, 3072>;
const Nvfp4LinearShape kNvfp4N24576K3072 = projection<24576, 3072>;
const Nvfp4LinearShape kNvfp4N3072K12288 = projection<3072, 12288>;
const Nvfp4LinearShape kNvfp4N3072K15360 = projection<3072, 15360>;

} // namespace infernix::ops::detail
