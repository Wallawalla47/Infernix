#pragma once

// CPU narrow route of offloaded_sparse_moe: one routed expert of Qwen3.8-Flash-Next computed in
// place from its host record, with the canonical W4A4 arithmetic of
// docs/maintainer/qwen3_8-flash-next-design.md §16.2. Every ISA variant returns the same bits,
// and so does the GPU narrow route.

#include "ops/common/canonical_math.h"

#include <cstddef>
#include <cstdint>

namespace infernix::ops::offloaded_moe {

// Record layout `nvfp4_expert_rg16_v1` (design §6.2).
inline constexpr int kHidden           = 2560;
inline constexpr int kIntermediate     = 640;
inline constexpr std::size_t kUnitBytes = 144;
inline constexpr int kGateUpRowGroups  = 2 * kIntermediate / 16; // 80, rows interleaved gate/up
inline constexpr int kGateUpBlocks     = kHidden / 16;           // 160
inline constexpr int kDownRowGroups    = kHidden / 16;           // 160
inline constexpr int kDownBlocks       = kIntermediate / 16;     // 40
inline constexpr int kHBlocks          = kIntermediate / 16;     // 40 units of 16 intermediates
inline constexpr std::size_t kGateUpBytes =
    static_cast<std::size_t>(kGateUpRowGroups) * kGateUpBlocks * kUnitBytes; // 1,843,200
inline constexpr std::size_t kDownBytes =
    static_cast<std::size_t>(kDownRowGroups) * kDownBlocks * kUnitBytes;     // 921,600
inline constexpr std::size_t kRecordBytes = kGateUpBytes + kDownBytes;      // 2,764,800
inline constexpr int kMaxColumns          = 8;                              // narrow route: n <= 8

// Software prefetch distance in bytes along a matrix's unit stream (0 disables it). The best value
// depends on the host's memory latency and core speed; infernix-calibrate measures it on the target
// (design §14.2). This default is only a starting point, not a tuned value.
inline constexpr int kDefaultPrefetchBytes = 2048;

static_assert(kRecordBytes == 675 * 4096);

// The expert geometries this Op computes in the `nvfp4_expert_rg16_v1` layout: Qwen3.8-Flash-Next's
// H 2560 / I 640 (every bank and arithmetic; the constants above), Qwen3.5-122B-A10B's H 3072 / I 1024 and
// Qwen4-35B-A3B's H 2048 / I 512 (W4A16 banks: the exact narrow, wide and CPU routes, the A4 residual and 8-bit
// wide routes and the reference route; Qwen4-35B-A3B's narrow jobs also take the tensor-core narrow kernels, and its
// W4A4 banks the GPU's W4A4 narrow, one-column and wide routes, not the CPU's).
// The record is the gate/up matrix (2I rows, interleaved gate/up, of H) then the down matrix
// (H rows of I), each as row-group-major 144-byte units.
template <int Hidden, int Intermediate>
struct ExpertGeometry {
    static_assert(Hidden % 64 == 0 && Intermediate % 64 == 0);
    static constexpr int kHidden          = Hidden;
    static constexpr int kIntermediate    = Intermediate;
    static constexpr int kGateUpRowGroups = 2 * Intermediate / 16;
    static constexpr int kGateUpBlocks    = Hidden / 16;
    static constexpr int kDownRowGroups   = Hidden / 16;
    static constexpr int kDownBlocks      = Intermediate / 16;
    static constexpr int kHBlocks         = Intermediate / 16;
    static constexpr std::size_t kGateUpBytes =
        static_cast<std::size_t>(kGateUpRowGroups) * kGateUpBlocks * kUnitBytes;
    static constexpr std::size_t kDownBytes =
        static_cast<std::size_t>(kDownRowGroups) * kDownBlocks * kUnitBytes;
    static constexpr std::size_t kRecordBytes = kGateUpBytes + kDownBytes;
};
using FlashNextExperts   = ExpertGeometry<kHidden, kIntermediate>;
using Qwen3_5_122BExperts = ExpertGeometry<3072, 1024>;
using Qwen4_35BExperts    = ExpertGeometry<2048, 512>;
static_assert(FlashNextExperts::kRecordBytes == kRecordBytes);
static_assert(Qwen3_5_122BExperts::kRecordBytes == 5308416);
static_assert(Qwen4_35BExperts::kRecordBytes == 1769472 && Qwen4_35BExperts::kRecordBytes % 4096 == 0);

// A bank's expert geometry at run time (MoeExpertSource::shape, the CPU engine's options).
struct ExpertShape {
    int hidden       = kHidden;
    int intermediate = kIntermediate;

    [[nodiscard]] constexpr int gate_up_row_groups() const { return 2 * intermediate / 16; }
    [[nodiscard]] constexpr int gate_up_blocks() const { return hidden / 16; }
    [[nodiscard]] constexpr int down_row_groups() const { return hidden / 16; }
    [[nodiscard]] constexpr int down_blocks() const { return intermediate / 16; }
    [[nodiscard]] constexpr int h_blocks() const { return intermediate / 16; }
    [[nodiscard]] constexpr std::size_t gate_up_bytes() const {
        return static_cast<std::size_t>(gate_up_row_groups()) * gate_up_blocks() * kUnitBytes;
    }
    [[nodiscard]] constexpr std::size_t down_bytes() const {
        return static_cast<std::size_t>(down_row_groups()) * down_blocks() * kUnitBytes;
    }
    [[nodiscard]] constexpr std::size_t record_bytes() const { return gate_up_bytes() + down_bytes(); }
    friend constexpr bool operator==(const ExpertShape&, const ExpertShape&) = default;
};

// One matrix of an `nvfp4_expert_rg16_v1` record as the CPU reads it: its row groups 0, 1, ... of `blocks` units
// each, expanded (144-byte units from `data`, row-group-major), or of a CSF record (csf_record.h: `data` the
// record, `csf` its table, the matrix's row groups from the record's row group `first_rg`).
struct Rg16Matrix {
    const std::uint8_t* data  = nullptr;
    int blocks                = 0;
    const std::uint32_t* csf  = nullptr;
    int first_rg              = 0;
};

// A record as the CPU reads it: expanded (the artifact's layout; a plain pointer converts to it), or a CSF record
// with its table.
struct Rg16Record {
    const std::uint8_t* data = nullptr;
    const std::uint32_t* csf = nullptr;

    constexpr Rg16Record() = default;
    constexpr Rg16Record(const std::uint8_t* expanded) : data(expanded) {} // NOLINT(google-explicit-constructor)
    constexpr Rg16Record(const std::uint8_t* record, const std::uint32_t* table) : data(record), csf(table) {}
};

// A record's gate/up matrix and down matrix.
[[nodiscard]] constexpr Rg16Matrix gate_up_matrix(const Rg16Record& record, const ExpertShape& shape) {
    return {record.data, shape.gate_up_blocks(), record.csf, 0};
}
[[nodiscard]] constexpr Rg16Matrix down_matrix(const Rg16Record& record, const ExpertShape& shape) {
    return record.csf != nullptr ? Rg16Matrix{record.data, shape.down_blocks(), record.csf, shape.gate_up_row_groups()}
                                 : Rg16Matrix{record.data + shape.gate_up_bytes(), shape.down_blocks(), nullptr, 0};
}

template <class Geometry>
inline constexpr ExpertShape kShapeOf{Geometry::kHidden, Geometry::kIntermediate};
inline constexpr ExpertShape kFlashNextShape    = kShapeOf<FlashNextExperts>;
inline constexpr ExpertShape kQwen3_5_122BShape = kShapeOf<Qwen3_5_122BExperts>;
inline constexpr ExpertShape kQwen4_35BShape    = kShapeOf<Qwen4_35BExperts>;
// The largest registered hidden size (host buffers sized for any bank).
inline constexpr int kMaxHidden = Qwen3_5_122BExperts::kHidden;

// Mistral 5 Nano's MXFP4 experts (mxfp4_expert_rg16_v1, ungated: the up matrix [I, H], then the down matrix [H, I], as
// 16-row groups of 272-byte units of 32 elements): the latent 768 and the intermediate 4,096. Not a registered_shape: an
// MXFP4 bank has routes of its own (cpu/mxfp4_expert.h; nvfp4_pass.cu's narrow_mxfp4.cuh), and ExpertShape's record
// methods (gate_up_row_groups, record_bytes, ...) are the gated NVFP4 record's: an MXFP4 bank uses mxfp4_*_bytes.
inline constexpr ExpertShape kMistral5Shape{768, 4096};
inline constexpr std::size_t kMxfp4UnitBytes = 272;
[[nodiscard]] constexpr int mxfp4_blocks(int elements) { return elements / 32; } // scale words a row
[[nodiscard]] constexpr std::size_t mxfp4_up_bytes(const ExpertShape& shape) {
    return static_cast<std::size_t>(shape.intermediate / 16) * (shape.hidden / 32) * kMxfp4UnitBytes;
}
[[nodiscard]] constexpr std::size_t mxfp4_down_bytes(const ExpertShape& shape) {
    return static_cast<std::size_t>(shape.hidden / 16) * (shape.intermediate / 32) * kMxfp4UnitBytes;
}
[[nodiscard]] constexpr std::size_t mxfp4_record_bytes(const ExpertShape& shape) {
    return mxfp4_up_bytes(shape) + mxfp4_down_bytes(shape);
}
static_assert(mxfp4_record_bytes(kMistral5Shape) == 3342336 && mxfp4_record_bytes(kMistral5Shape) % 4096 == 0);

[[nodiscard]] constexpr bool registered_shape(const ExpertShape& shape) {
    return shape == kFlashNextShape || shape == kQwen3_5_122BShape || shape == kQwen4_35BShape;
}

// Whether W4A16 narrow jobs of `shape` take the tensor-core narrow kernels (narrow_a16_mma.cuh, narrow_rows_a16.cuh)
// rather than Qwen3.5-122B-A10B's narrow ring. The same geometries have the GPU's W4A4 routes (the tensor-core narrow
// and one-column kernels and the wide grouped GEMM; a4_shape).
[[nodiscard]] constexpr bool nmma_shape(const ExpertShape& shape) {
    return shape == kFlashNextShape || shape == kQwen4_35BShape;
}
[[nodiscard]] constexpr bool a4_shape(const ExpertShape& shape) { return nmma_shape(shape); }
// Whether block-FP8 banks (fp8_expert_b128_v1) have their routes at `shape` (the GPU's narrow kernels, int8 tiles and
// lossless route, and the CPU route): Flash-Next's and Qwen4-35B-A3B's geometries, those with_nmma_geometry dispatches.
[[nodiscard]] constexpr bool fp8_shape(const ExpertShape& shape) { return nmma_shape(shape); }

// Whether the 16-bit experts' BF16 prompt route (WideA16::kBf16, cuda/wide_expert_b16.cu) is built for `shape`:
// Qwen4-35B-A3B's geometry.
[[nodiscard]] constexpr bool b16_shape(const ExpertShape& shape) { return shape == kQwen4_35BShape; }

// Calls f.template operator()<Geometry>() with the geometry of `shape`, which the caller has checked
// is registered (registered_shape).
template <class F>
decltype(auto) with_expert_geometry(const ExpertShape& shape, F&& f) {
    if (shape == kQwen3_5_122BShape) { return f.template operator()<Qwen3_5_122BExperts>(); }
    if (shape == kQwen4_35BShape) { return f.template operator()<Qwen4_35BExperts>(); }
    return f.template operator()<FlashNextExperts>();
}

// with_expert_geometry for the tensor-core narrow kernels' and the W4A4 routes' geometries (nmma_shape, a4_shape), and
// block-FP8 banks' (fp8_shape).
template <class F>
decltype(auto) with_nmma_geometry(const ExpertShape& shape, F&& f) {
    if (shape == kQwen4_35BShape) { return f.template operator()<Qwen4_35BExperts>(); }
    return f.template operator()<FlashNextExperts>();
}

// Per-expert scalars from the checkpoint (design §6.1). alpha = fl32(weight_scale_2 * input_scale)
// is derived once by the loader, so every route reads the same words.
struct ExpertScales {
    float input_gate;
    float input_up;
    float input_down;
    float alpha_gate;
    float alpha_up;
    float alpha_down;
};

// The activation arithmetic of a layer's experts, fixed by the artifact: W4A4 with each matrix's
// stored input scale (§16.2), or W4A16 for experts stored without activation scales (§16.2.1,
// w4a16_expert.h), whose ExpertScales hold zero input scales and the multipliers in alpha_*.
enum class ExpertActivation : std::uint8_t { kA4, kA16 };

// The wide route of 16-bit-activation experts (design §19.3.23, §19.3.29): kExact, the exact limb
// arithmetic of §16.2.1 / §16.2.2; kA4Residual (NVFP4 W4A16 banks), a fast path that rounds each x and h
// row to two NVFP4 terms (the row's NVFP4 and the NVFP4 of its remainder, one FP32 row scale) and runs
// them on the FP4 Tensor Cores, so its outputs depend on that rounding and on the tensor core's FP32
// order, not only on the weights; kA4Residual3, the same with three terms (the third encodes what two
// left: more precise, slower); kA4Residual3H2, three terms per x row with two per h row (between the two in precision
// and speed: the down GEMM's third term and its encode go; Qwen4-35B-A3B's expert-a4-residual-3h2 opt-in);
// kGgmlBf16 (GGUF banks, the ggml-bf16-prefill fast path), in calls of at least
// wide::kGgmlStageDecodeMinColumns columns BF16 tiles that decode each expert's codes per K stage, with x and h
// as stored and FP32 sums (ops/ggml/ggml_bf16_tile.cuh compute_decode); narrower calls keep the exact tiles.
// Every other bank ignores the value it does not name. kLossless (every bank, A4 banks too, GPU only)
// is the --lossless route (docs/maintainer/lossless-route.md): x as stored times each weight's exact
// value (an NVFP4 bank's multipliers in ExpertScales::alpha_*), every projection's exact sum correctly
// rounded to BF16, h = bf16(bf16(silu(y_gate)) y_up) (ops::lossless_linear_tiles). kA8 (--a8-activations at
// prefill widths, LOSSY, opt-in; GGUF banks with MoeGgmlBank::a8, NVFP4 W4A16 banks with NarrowA16::kA8, at either
// registered geometry): a call of more than nvfp4_a8::kMaxCallColumns (128) columns stays on 8-bit activations
// (ops/ggml/ggml_a8.h's codec): its jobs of at most kMaxColumns columns on the 8-bit narrow kernels, its wider jobs
// on int8 tensor-core tiles (ops/ggml/ggml_a8_tile.cuh for GGUF banks, cuda/wide_expert_a8.cuh for NVFP4 banks)
// whose FP32 sums take a fixed per-output order, so a wide job's bits depend on neither placement nor its column
// count but are not the narrow kernels'; the workspace is kExact's.
// kBf16 (NVFP4 W4A16 banks at a geometry the route is built for, wide::b16_shape: Qwen4-35B-A3B's 2048 / 512; GPU only,
// no CPU or fetch channel) is the prompt class's 16-bit arithmetic (qwen4_35b_a3b-design.md §9.4): every job of the
// call, whatever its column count, runs a grouped GEMM on BF16 tensor cores (cuda/wide_expert_b16.cu): x and h as
// stored (BF16), each weight exactly c * S in BF16, one FP32 chain per output over K's 16-element blocks in order, then
// y = bf16(acc * 2^10 * alpha). A column's bits depend on neither the call's width, its other columns nor placement,
// but are not the narrow kernels' (decode and verification keep kExact); its workspace is smaller than kExact's.
// kA8, kFp8Pair and kFp8Pair2H1 on a block-FP8 bank at Qwen4-35B-A3B's geometry (wide::fp8_shape; cuda/fp8_expert_a8.cuh): a call
// of more than kMaxColumns columns runs its jobs of more than kMaxColumns columns on block-scaled FP8 tensor-core tiles
// with each x and h value as MXFP8 terms (one under kA8, --a8-activations; two under kFp8Pair, the expert-fp8-pair
// fast path; two for x and one for h under kFp8Pair2H1, expert-fp8-pair-2h1), its narrower jobs and CPU-served misses exact; the workspace is kExact's plus the x term plane.
enum class WideA16 : std::uint8_t {
    kExact,
    kA4Residual,
    kA4Residual3,
    kGgmlBf16,
    kLossless,
    kA8,
    kBf16,
    kFp8Pair,
    kFp8Pair2H1,
    kA4Residual3H2,
    kBf16Wide // MXFP4 banks: kBf16 for experts of more than kMixedExactColumns columns, kExact (the CPU's sums) for the others
};
inline constexpr int kMixedExactColumns = 16;

// The narrow route of 16-bit-activation experts (calls of at most kMaxColumns columns per expert:
// decode and verification) and of the CPU engine: kExact, the exact limb arithmetic of §16.2.1;
// kA4Residual (NVFP4 W4A16 banks at Flash-Next's geometry, the expert-a4-residual-decode fast path),
// each x and h row as two NVFP4 terms with one FP32 row scale (canon::a4r_block_terms, the wide
// route's encoding) and the terms' products summed exactly in int64 (canon::a4r_row_output), so the
// GPU narrow kernels and the CPU engine give the same bits and an expert's output does not depend
// on where it is computed. Wide calls follow WideA16. kA8 (--a8-activations, LOSSY, opt-in; NVFP4 W4A16
// banks off the lossless route): a call of at most nvfp4_a8::kMaxCallColumns columns runs every job on the
// 8-bit activation kernels (../nvfp4_a8.h; the CPU engine's w4a8_expert.h for its misses, MissRequest::a8),
// whatever its column count; wider calls keep kExact's routes, or WideA16::kA8's. kBf16 (NVFP4 W4A16 banks at Qwen4-35B-A3B's
// geometry, every record in VRAM, WideA16::kExact): x and h as their BF16 rows on BF16 tensor cores (cuda/narrow_b16_mma.cuh), in
// calls whose every job holds at most kMaxColumns columns; no CPU form. On a block-FP8 bank of that geometry: calls of at most 16 columns
// (cuda/narrow_b16_fp8.cuh), in VRAM or not; the CPU computes its misses as kExact.
enum class NarrowA16 : std::uint8_t { kExact, kA4Residual, kA8, kBf16 };

// The design reference's routed-expert activations (kLossless only; docs/maintainer/lossless-route.md §3b):
// none (the lossless route's x as stored), or a W4A4 bank's declared A4 inputs, each column quantized with
// its expert's input scales (ExpertScales::input_*, beside the weights' multipliers in alpha_*): one x for
// the gate and up rows when every expert's two scales are equal, else one per scale (kA4SeparateUp).
enum class LosslessExpertDesign : std::uint8_t { kNone, kA4, kA4SeparateUp, kMxfp8 };

enum class CpuIsa { kScalar, kAvx2, kAvxVnni, kAvx512Vnni };

const char* cpu_isa_name(CpuIsa isa);
bool cpu_isa_supported(CpuIsa isa);
CpuIsa best_cpu_isa();

// Exact int64 row sums S[row][col] for row groups [rg_begin, rg_end) of a matrix (expanded or CSF) with
// matrix.blocks 16-element blocks per row. `acts[col]` points to matrix.blocks quantized activation blocks of
// column col. `out` has (rg_end - rg_begin) * 16 rows of `ncols` values. Both layouts give the same sums.
void rg16_row_sums(CpuIsa isa, const Rg16Matrix& matrix, int rg_begin, int rg_end, const canon::A4Block* const* acts,
                   int ncols, std::int64_t* out, int prefetch_bytes = kDefaultPrefetchBytes);

// Quantizes a BF16 vector of `n` (a multiple of 16) elements to A4 blocks: canon::quantize_a4_block
// per block, eight blocks at a time in AVX2 on the vector ISAs, bit for bit.
void quantize_a4(CpuIsa isa, const std::uint16_t* v, int n, float input_scale, canon::A4Block* out);

// h[i] = canon::swiglu_bf16(g[i], u[i]) for i < n, eight at a time in AVX2 on the vector ISAs, bit
// for bit (the SwiGLU of every CPU expert route: NVFP4, GGUF and block FP8).
void swiglu_bf16_n(CpuIsa isa, const std::uint16_t* g, const std::uint16_t* u, int n, std::uint16_t* h);

// The low-rank terms of a job's columns on its gate and up outputs (ops/expert_lora): column[col] is BF16 [I, the gate's rows, then I, the up rows'] ([I] for an
// expert without a gate), null for a column that takes none.
struct CpuExpertTerms {
    const std::uint16_t* column[kMaxColumns]{};
    int inter = 0;
};

// swiglu_bf16_n for the intermediates [first, first + n) of column `col`, n at most 16, with the column's terms added to both inputs first (`terms` null: none).
void swiglu_terms_n(CpuIsa isa, const CpuExpertTerms* terms, int col, int first, const std::uint16_t* g, const std::uint16_t* u, int n, std::uint16_t* h);

// Phase A for 16-intermediate units [unit_begin, unit_end): gate/up rows, SwiGLU, and A4 of h
// with the down input scale. `x_gate[col]` / `x_up[col]` are x quantized with the gate and up
// input scales (the same pointers when the scales are equal). Writes h_blocks[col][unit], and h itself, BF16, to h_out[col] where that is given.
void gate_up_units(CpuIsa isa, const Rg16Record& record, const ExpertScales& scales,
                   const canon::A4Block* const* x_gate, const canon::A4Block* const* x_up,
                   int ncols, int unit_begin, int unit_end, canon::A4Block* const* h_blocks,
                   int prefetch_bytes = kDefaultPrefetchBytes, const CpuExpertTerms* terms = nullptr,
                   std::uint16_t* const* h_out = nullptr);

// Phase B for down row groups [rg_begin, rg_end): writes y[col][row] in BF16 for those rows.
void down_rows(CpuIsa isa, const Rg16Record& record, const ExpertScales& scales,
               const canon::A4Block* const* h_blocks, int ncols, int rg_begin, int rg_end,
               std::uint16_t* const* y, int prefetch_bytes = kDefaultPrefetchBytes);

// Whole expert on one thread: y[col][0..2560) from x[col][0..2560), both BF16.
void expert_forward(CpuIsa isa, const Rg16Record& record, const ExpertScales& scales, int ncols,
                    const std::uint16_t* const* x, std::uint16_t* const* y,
                    int prefetch_bytes = kDefaultPrefetchBytes);

} // namespace infernix::ops::offloaded_moe
