#include "ops/linear/q8/q8_dispatch.h"
#include "ops/linear/q8/q8_launch.h"
#include "ops/linear/q8/q8_shapes.h"

#include <algorithm>
#include <array>
#include <stdexcept>

namespace infernix::ops::detail {
namespace {
using ShapeSelector = Q8Launch (*)(std::int32_t);

struct ShapeEntry {
    std::int32_t n;
    std::int32_t k;
    ShapeSelector select;
    // The shape's fast-path routes (LinearRoutes::Q8SlicedK), or null where it has none.
    ShapeSelector fast = nullptr;
};

// Mistral 5 Nano's projections in prompt calls: MMA tiles at every width, so a column has the same bits at every T (the
// column-invariant routes are faster below 64 columns in another reduction order).
Q8Launch select_q8_mistral5(std::int32_t t) {
    if (t <= 64) return launch_q8_a16_mma_r32_t64;
    if (t <= 96) return launch_q8_a16_mma_r32_t96;
    return launch_q8_a16_mma_r32_t128;
}

template <class Geometry>
constexpr ShapeEntry shape(ShapeSelector select) {
    return {Geometry::kOutputRows, Geometry::kInputRows, select};
}

constexpr std::array kShapes{
    shape<Q8N1024K2048>(select_q8_n1024_k2048),     shape<Q8N1024K5120>(select_q8_n1024_k5120),
    shape<Q8N2048K4096>(select_q8_n2048_k4096),     shape<Q8N2048K4608>(select_q8_n2048_k4608),
    shape<Q8N2048K16384>(select_q8_n2048_k16384),   shape<Q8N4608K4608>(select_q8_n4608_k4608),
    shape<Q8N5120K4608>(select_q8_n5120_k4608),     shape<Q8N5120K6144>(select_q8_n5120_k6144),
    shape<Q8N5120K4096>(select_q8_n5120_k4096),
    shape<Q8N5120K10240>(select_q8_n5120_k10240),   shape<Q8N5120K17408>(select_q8_n5120_k17408),
    shape<Q8N5120K25600>(select_q8_n5120_k25600),   shape<Q8N6144K5120>(select_q8_n6144_k5120),
    shape<Q8N9216K2048>(select_q8_n9216_k2048),     shape<Q8N12288K2048>(select_q8_n12288_k2048),
    shape<Q8N14336K5120>(select_q8_n14336_k5120),   shape<Q8N17408K5120>(select_q8_n17408_k5120),
    shape<Q8N34816K5120>(select_q8_n34816_k5120),   shape<Q8N248320K5120>(select_q8_n248320_k5120),
    // Qwen3.8-Flash-Next (N 324 and 320 are not 16-row multiples, so they bypass the geometry type).
    ShapeEntry{16384, 2560, select_q8_n16384_k2560, select_q8_n16384_k2560_fast},
    ShapeEntry{12800, 2560, select_q8_n12800_k2560},
    ShapeEntry{13952, 2560, select_q8_n13952_k2560},
    ShapeEntry{2560, 2560, select_q8_n2560_k2560},
    ShapeEntry{1280, 2560, select_q8_n1280_k2560},
    ShapeEntry{2560, 6144, select_q8_n2560_k6144, select_q8_n2560_k6144_fast},
    ShapeEntry{324, 10240, select_q8_n324_k10240, select_q8_n324_k10240_fast},
    ShapeEntry{320, 10240, select_q8_n320_k10240, select_q8_n320_k10240_fast},
    ShapeEntry{10240, 320, select_q8_n10240_k320},
    ShapeEntry{2560, 640, select_q8_n2560_k640},
    ShapeEntry{2560, 12800, select_q8_n2560_k12800},
    ShapeEntry{2304, 9216, select_q8_n2304_k9216},
    // Qwen4-35B-A3B (N 260 is not a 16-row multiple either).
    ShapeEntry{260, 8192, select_q8_n260_k8192},
    ShapeEntry{256, 8192, select_q8_n256_k8192},
    ShapeEntry{8192, 256, select_q8_n8192_k256},
    ShapeEntry{2048, 512, select_q8_n2048_k512},
    ShapeEntry{2048, 2048, select_q8_n2048_k2048},
    shape<Q8N9856K2048>(select_q8_n9856_k2048),
    // The DSpine2 drafter's bridge (Qwen4-35B-A3B): its core head and core embedding, six columns a lane.
    shape<Q8N8192K2048>(select_q8_n8192_k2048),     shape<Q8N2048K8192>(select_q8_n2048_k8192),
    shape<Q8N2048K10240>(select_q8_n2048_k10240),
    // Mistral 5's GDP query/key/value/z parent.
    ShapeEntry{18432, 3072, select_q8_n18432_k3072},
    ShapeEntry{4608, 3072, select_q8_mistral5},     ShapeEntry{4096, 3072, select_q8_mistral5},
    ShapeEntry{512, 3072, select_q8_mistral5},      ShapeEntry{12288, 3072, select_q8_mistral5},
    ShapeEntry{3072, 4096, select_q8_mistral5},     ShapeEntry{3072, 12288, select_q8_mistral5},
    ShapeEntry{3072, 1536, select_q8_mistral5},     ShapeEntry{768, 3072, select_q8_mistral5},
    ShapeEntry{3072, 768, select_q8_mistral5},
    // NInfer's tunings for its own 2560-wide groupings.
    shape<Q8N6144K2560>(select_q8_n6144_k2560),   shape<Q8N10240K2560>(select_q8_n10240_k2560),
    shape<Q8N12288K2560>(select_q8_n12288_k2560),
};

// Shapes without a tuned entry use the runtime-shape templates: predicated SIMT for decode and
// verification widths, MMA tiles beyond, each covering any row count and any K padded to 128.
// Both SIMT widths of a schedule pair reduce a column identically, so a column's output does not
// depend on how many columns (up to 8) share the call.
Q8Launch select_q8_generic(std::int32_t n, std::int32_t k, std::int32_t t) {
    (void)n;
    (void)k;
    if (t <= 4) return launch_q8_a16_simt_r8_t4;
    if (t <= 8) return launch_q8_a16_simt_r8_t8;
    if (t <= 64) return launch_q8_a16_mma_r32_t64;
    if (t <= 96) return launch_q8_a16_mma_r32_t96;
    return launch_q8_a16_mma_r32_t128;
}

// The column-invariant route of a problem without its own: that SIMT pair at every width (the
// R8T8 launch takes wider calls eight columns at a time), so a column's bits are those of the
// call computing it alone.
Q8Launch select_q8_generic_invariant(std::int32_t t) {
    return t <= 4 ? launch_q8_a16_simt_r8_t4 : launch_q8_a16_simt_r8_t8;
}
} // namespace

bool q8_shape_registered(std::int32_t n, std::int32_t k) noexcept {
    return std::ranges::any_of(kShapes, [&](const ShapeEntry& entry) { return entry.n == n && entry.k == k; });
}

// The vocabulary head and GDP parent have their own sliced families.
// All other problems can use the runtime-shape SIMT pair.
bool q8_column_invariant_route(std::int32_t n, std::int32_t k) noexcept { return n > 0 && k > 0; }

Q8Launch select_q8_a16_launch(std::int32_t n, std::int32_t k, std::int32_t t, LinearRoutes routes) {
    if (t <= 0) throw std::invalid_argument("q8 linear: T must be positive");
    if (n <= 0 || k <= 0) throw std::invalid_argument("q8 linear: unsupported shape");
    for (const auto& entry : kShapes) {
        if (entry.n != n || entry.k != k) continue;
        if (has_route(routes, LinearRoutes::Q8SlicedK) && entry.fast != nullptr) return entry.fast(t);
        return entry.select(t);
    }
    return select_q8_generic(n, k, t);
}

Q8Launch select_q8_launch(std::int32_t n, std::int32_t k, std::int32_t t, LinearPolicy policy,
                          LinearRoutes routes) {
    if (!valid_linear_policy(policy)) throw std::invalid_argument("q8 linear: unsupported policy");
    if (column_invariant(policy)) {
        if (t <= 0) throw std::invalid_argument("q8 linear: T must be positive");
        if (n <= 0 || k <= 0) throw std::invalid_argument("q8 linear: unsupported shape");
        if (n == Q8N248320K5120::kOutputRows && k == Q8N248320K5120::kInputRows)
            return select_q8_n248320_k5120_invariant(t);
        if (n == 18432 && k == 3072) { return launch_q8_n18432_k3072_invariant; }
        if (const auto launch = select_q8_mistral5_invariant(n, k)) { return launch; }
        return select_q8_generic_invariant(t);
    }
    return select_q8_a16_launch(n, k, t, routes);
}

Q8LoraLaunch select_q8_lora_launch(std::int32_t n, std::int32_t k, std::int32_t t, LinearPolicy policy,
                                   LinearRoutes routes) noexcept {
    if (t <= 0 || !valid_linear_policy(policy) || column_invariant(policy)) return nullptr;
    // The shape's own selection: a route flag that swaps it (Q8SlicedK's fast table) has no adapter instance.
    for (const auto& entry : kShapes) {
        if (entry.n != n || entry.k != k) continue;
        if (has_route(routes, LinearRoutes::Q8SlicedK) && entry.fast != nullptr) return nullptr;
        if (n == Q8N2048K4096::kOutputRows && k == Q8N2048K4096::kInputRows) return select_q8_lora_n2048_k4096(t);
        if (n == 2048 && k == 512) return select_q8_lora_n2048_k512(t);
        return nullptr;
    }
    return nullptr;
}

namespace {
// FP32 output (a vocabulary head's logits): the [248320, 5120] head's own family, else the
// runtime-shape schedules; only those launches write FP32.
Q8Launch select_q8_fp32_launch(std::int32_t n, std::int32_t k, std::int32_t t, LinearPolicy policy) {
    if (!valid_linear_policy(policy)) throw std::invalid_argument("q8 linear: unsupported policy");
    if (t <= 0) throw std::invalid_argument("q8 linear: T must be positive");
    if (n <= 0 || k <= 0) throw std::invalid_argument("q8 linear: unsupported shape");
    const bool head = n == Q8N248320K5120::kOutputRows && k == Q8N248320K5120::kInputRows;
    if (column_invariant(policy)) {
        return head ? select_q8_n248320_k5120_invariant(t) : select_q8_generic_invariant(t);
    }
    return head ? select_q8_n248320_k5120(t) : select_q8_generic(n, k, t);
}
} // namespace

void q8_dispatch(const Tensor& x, const Weight& w, Tensor& out, LinearPolicy policy,
                 LinearRoutes routes, cudaStream_t stream) {
    if (out.dtype == DType::FP32) {
        select_q8_fp32_launch(w.n, w.k, x.ne[1], policy)(x, w, out, stream);
        return;
    }
    select_q8_launch(w.n, w.k, x.ne[1], policy, routes)(x, w, out, stream);
}

} // namespace infernix::ops::detail
