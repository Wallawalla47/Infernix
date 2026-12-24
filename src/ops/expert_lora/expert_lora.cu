#include "infernix/ops/expert_lora.h"

#include "core/device.h"
#include "core/pdl.cuh"
#include "ops/expert_lora/expert_lora.cuh"

#include <algorithm>
#include <stdexcept>
#include <string>

namespace infernix::ops {
namespace {

using expert_lora::kBlock;

constexpr int kThreads = 256;
constexpr int kWarps   = kThreads / 32;
constexpr int kBlocksMost = 1024; // blocks of a grid; each takes every kBlocksMost-th entry of a wider call

void require(bool condition, const char* message) {
    if (!condition) { throw std::invalid_argument(std::string("expert_lora: ") + message); }
}

// u[j] = the product of A's row j (of expert e) and v, for every rank: a warp a row.
__device__ __forceinline__ void shrink(const std::uint16_t* a, const std::uint16_t* v, int width, int rank, float* u) {
    const int warp = static_cast<int>(threadIdx.x) >> 5;
    for (int j = warp; j < rank; j += kWarps) {
        const float value = expert_lora::warp_product(a + static_cast<std::int64_t>(j) * width, v, width);
        if ((threadIdx.x & 31U) == 0) { u[j] = value; }
    }
}

// One entry's gate and up terms: `x` its column, `f` the factors that hold its expert, `u` the CTA's own.
__device__ __forceinline__ void gate_up_entry(const std::uint16_t* x, const ExpertLoraFactors& f, int expert, bool on, int hidden, int inter, int parts, float* u, uint4* out) {
    const bool any = f.in_a != nullptr && (on || f.gate.always + f.up.always > 0);
    if (any) {
        shrink(f.in_a + (f.in_a_shared ? 0 : static_cast<std::int64_t>(expert) * f.in_rank * hidden), x, hidden, f.in_rank, u);
        __syncthreads();
    }
    for (int v = static_cast<int>(threadIdx.x); v < parts * inter / kBlock; v += kThreads) {
        const int part                      = parts == 2 && v * kBlock < inter ? 0 : 1; // an ungated expert has the up rows alone
        const int row                       = v * kBlock - (parts == 2 && part == 1 ? inter : 0);
        const ExpertLoraFactors::Rows& rows = part == 0 ? f.gate : f.up;
        std::uint16_t values[kBlock]        = {};
        const int rank                      = on ? rows.rank : rows.always;
        if (any && rows.b != nullptr && rank > 0) {
            float c[kBlock];
            expert_lora::expand_block(rows.b + (rows.shared ? 0 : static_cast<std::int64_t>(expert) * rows.rank * inter), inter, row, u + rows.first, rank, c);
#pragma unroll
            for (int i = 0; i < kBlock; ++i) { values[i] = expert_lora::canon::f32_to_bf16_rn(c[i]); }
        }
        out[v] = expert_lora::pack(values);
    }
    __syncthreads(); // u is the next entry's
}

__global__ void __launch_bounds__(kThreads)
    gate_up_kernel(const std::uint16_t* __restrict__ x, const std::int32_t* __restrict__ ids, ExpertLoraFactors f, ExpertLoraFactors shared, LoraLaneMask lanes, int hidden,
                   int inter, int parts, int top_k, int routed, int entries, std::uint16_t* __restrict__ terms, const std::int32_t* __restrict__ columns) {
    __shared__ float u[kExpertLoraMaxRank];
    pdl::enter();
    for (int entry = static_cast<int>(blockIdx.x); entry < entries; entry += static_cast<int>(gridDim.x)) {
        auto* out = reinterpret_cast<uint4*>(terms + static_cast<std::int64_t>(entry) * parts * inter);
        if (entry < routed) {
            const int column = columns != nullptr ? columns[entry] : entry / top_k;
            gate_up_entry(x + static_cast<std::int64_t>(column) * hidden, f, ids[entry], expert_lora::column_on(lanes, column), hidden, inter, parts, u, out);
        } else {
            const int column = entry - routed;
            gate_up_entry(x + static_cast<std::int64_t>(column) * hidden, shared, 0, expert_lora::column_on(lanes, column), hidden, inter, parts, u, out);
        }
    }
}

// One entry's down term, added to `out` or (alone) written there.
__device__ __forceinline__ void down_entry(const std::uint16_t* h, const ExpertLoraFactors& f, int expert, bool on, int hidden, int inter, bool alone, float* u, uint4* out) {
    const int rank = on ? f.down_rank : f.down_always;
    if (rank == 0 || f.down_a == nullptr) {
        for (int v = static_cast<int>(threadIdx.x); alone && v < hidden / kBlock; v += kThreads) { out[v] = make_uint4(0U, 0U, 0U, 0U); }
        return;
    }
    shrink(f.down_a + (f.down_a_shared ? 0 : static_cast<std::int64_t>(expert) * f.down_rank * inter), h, inter, rank, u);
    __syncthreads();
    const std::uint16_t* b = f.down_b + (f.down_b_shared ? 0 : static_cast<std::int64_t>(expert) * f.down_rank * hidden);
    for (int v = static_cast<int>(threadIdx.x); v < hidden / kBlock; v += kThreads) {
        const uint4 before = alone ? make_uint4(0U, 0U, 0U, 0U) : out[v];
        float c[kBlock], y[kBlock];
        expert_lora::expand_block(b, hidden, v * kBlock, u, rank, c);
        expert_lora::unpack(before, y);
        std::uint16_t values[kBlock];
#pragma unroll
        for (int i = 0; i < kBlock; ++i) {
            values[i] = c[i] == 0.0F ? static_cast<std::uint16_t>(__float_as_uint(y[i]) >> 16) : expert_lora::canon::f32_to_bf16_rn(__fadd_rn(y[i], c[i]));
        }
        out[v] = expert_lora::pack(values);
    }
    __syncthreads();
}

__global__ void __launch_bounds__(kThreads)
    down_kernel(const std::uint16_t* __restrict__ h, const std::int32_t* __restrict__ ids, ExpertLoraFactors f, ExpertLoraFactors shared, LoraLaneMask lanes, int hidden,
                int inter, int top_k, int routed, int entries, std::uint16_t* __restrict__ outputs, const std::int32_t* __restrict__ columns, bool alone) {
    __shared__ float u[kExpertLoraMaxRank];
    pdl::enter();
    for (int entry = static_cast<int>(blockIdx.x); entry < entries; entry += static_cast<int>(gridDim.x)) {
        auto* out       = reinterpret_cast<uint4*>(outputs + static_cast<std::int64_t>(entry) * hidden);
        const auto* own = h + static_cast<std::int64_t>(entry) * inter;
        if (entry < routed) {
            down_entry(own, f, ids[entry], expert_lora::column_on(lanes, columns != nullptr ? columns[entry] : entry / top_k), hidden, inter, alone, u, out);
        } else {
            down_entry(own, shared, 0, expert_lora::column_on(lanes, entry - routed), hidden, inter, alone, u, out);
        }
    }
}

// A column a block.
__global__ void __launch_bounds__(kThreads) combine_ranks_kernel(CombineLora lora, int top_k, int columns, float* __restrict__ u) {
    pdl::enter();
    for (int t = static_cast<int>(blockIdx.x); t < columns; t += static_cast<int>(gridDim.x)) {
        expert_lora::combine_ranks<kWarps>(lora, t, top_k, [&](int slot, int j, float value) {
            const std::int64_t entry = slot == top_k ? static_cast<std::int64_t>(lora.entries) + t : static_cast<std::int64_t>(t) * top_k + slot;
            u[entry * kCombineLoraMaxRank + j] = value;
        });
    }
}

bool plain(const Tensor& t, DType type) { return t.data != nullptr && t.dtype == type && t.is_contiguous(); }

bool on_boundary(const void* p) { return reinterpret_cast<std::uintptr_t>(p) % 16 == 0; }

} // namespace

void expert_lora_gate_up(const Tensor& x, const Tensor& ids, const ExpertLoraFactors& f, const LoraLaneMask& lanes, Tensor& terms, cudaStream_t stream,
                         const ExpertLoraForm& form) {
    const ExpertLoraFactors shared = form.shared != nullptr ? *form.shared : ExpertLoraFactors{};
    require(plain(x, DType::BF16) && plain(ids, DType::I32) && plain(terms, DType::BF16) && (f.gate_up() || shared.gate_up()),
            "contiguous BF16 x and terms, I32 ids and factors over x are needed");
    const int hidden = x.ne[0], columns = x.ne[1], top_k = ids.ne[0], routed = top_k * columns, entries = routed + (form.shared != nullptr ? columns : 0);
    // Factors over x: their ranks, and rows to add to. An adapter without a gate part still leaves the gate's rows, zero.
    const auto fits = [&](const ExpertLoraFactors& s) {
        const auto rows = [&](const ExpertLoraFactors::Rows& r) { return r.b == nullptr || (r.rank > 0 && r.first >= 0 && r.first + r.rank <= s.in_rank && on_boundary(r.b)); };
        return !s.gate_up() || (s.in_rank > 0 && s.in_rank <= kExpertLoraMaxRank && rows(s.gate) && rows(s.up) && on_boundary(s.in_a) && (s.up.b != nullptr || s.gate.b != nullptr));
    };
    require(ids.ne[1] == columns && terms.ne[1] == entries && hidden % kBlock == 0 && fits(f) && fits(shared) && on_boundary(x.data) && on_boundary(terms.data),
            "shapes, ranks or alignment disagree");
    require(!f.gate_up() || !shared.gate_up() || f.gate_rows == shared.gate_rows, "a shared expert has the routed experts' rows");
    const bool gated = f.gate_up() ? f.gate_rows : shared.gate_rows;
    const int inter = gated ? terms.ne[0] / 2 : terms.ne[0], parts = gated ? 2 : 1;
    require(inter > 0 && inter % kBlock == 0 && parts * inter == terms.ne[0], "terms need whole blocks of rows");
    CUDA_CHECK(pdl::launch_with(form.chained ? pdl::Dependency::Programmatic : pdl::Dependency::Serialized,
                                    {dim3(static_cast<unsigned>(std::min(entries, kBlocksMost))), dim3(kThreads), 0, stream}, gate_up_kernel,
                                    static_cast<const std::uint16_t*>(x.data), static_cast<const std::int32_t*>(ids.data), f, shared, lanes, hidden, inter, parts, top_k,
                                    routed, entries, static_cast<std::uint16_t*>(terms.data), form.columns));
}

void expert_lora_combine_ranks(const CombineLora& lora, std::int32_t top_k, std::int32_t columns, Tensor& u, cudaStream_t stream) {
    const auto fits = [&](const CombineLora::Part& p) { return p.rank == 0 || (p.rank > 0 && p.rank <= kCombineLoraMaxRank && on_boundary(p.a) && p.a != nullptr); };
    require(lora.present() && plain(u, DType::FP32) && u.ne[0] == kCombineLoraMaxRank && top_k > 0 && columns > 0 && lora.entries == top_k * columns && fits(lora.routed) &&
                fits(lora.shared) && lora.routed.rank + lora.shared.rank > 0 && (lora.routed.a_shared || lora.routed.rank == 0 || lora.ids != nullptr) &&
                u.ne[1] >= lora.entries + (lora.shared.rank > 0 ? columns : 0) && lora.inter > 0 && lora.inter % kBlock == 0 && on_boundary(lora.h),
            "the combine's ranks need h, factors of at most four ranks and an FP32 plane [4, entries]");
    CUDA_CHECK(pdl::launch_with(pdl::Dependency::Serialized, {dim3(static_cast<unsigned>(std::min(columns, kBlocksMost))), dim3(kThreads), 0, stream}, combine_ranks_kernel, lora,
                                static_cast<int>(top_k), static_cast<int>(columns), static_cast<float*>(u.data)));
}

void expert_lora_down(const Tensor& h, const Tensor& ids, const ExpertLoraFactors& f, const LoraLaneMask& lanes, Tensor& outputs, cudaStream_t stream, const ExpertLoraForm& form) {
    const ExpertLoraFactors shared = form.shared != nullptr ? *form.shared : ExpertLoraFactors{};
    require(plain(h, DType::BF16) && plain(ids, DType::I32) && plain(outputs, DType::BF16) && (f.down() || shared.down()),
            "contiguous BF16 h and outputs, I32 ids and down factors are needed");
    const int inter = h.ne[0], hidden = outputs.ne[0], top_k = ids.ne[0], columns = ids.ne[1], routed = top_k * columns;
    const int entries = routed + (form.shared != nullptr ? columns : 0);
    const auto fits   = [&](const ExpertLoraFactors& s) {
        return !s.down() || (s.down_b != nullptr && s.down_rank > 0 && s.down_rank <= kExpertLoraMaxRank && on_boundary(s.down_a) && on_boundary(s.down_b));
    };
    require(h.ne[1] == entries && outputs.ne[1] >= entries && hidden % kBlock == 0 && inter % kBlock == 0 && fits(f) && fits(shared) && on_boundary(h.data) &&
                on_boundary(outputs.data),
            "shapes, ranks or alignment disagree");
    CUDA_CHECK(pdl::launch_with(form.chained ? pdl::Dependency::Programmatic : pdl::Dependency::Serialized,
                                    {dim3(static_cast<unsigned>(std::min(entries, kBlocksMost))), dim3(kThreads), 0, stream}, down_kernel,
                                    static_cast<const std::uint16_t*>(h.data), static_cast<const std::int32_t*>(ids.data), f, shared, lanes, hidden, inter, top_k, routed,
                                    entries, static_cast<std::uint16_t*>(outputs.data), form.columns, form.terms_alone));
}

} // namespace infernix::ops
