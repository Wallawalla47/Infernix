#pragma once

#include "core/dtype.h"

#include <cstdint>

namespace infernix {

enum class QType : std::uint16_t {
    Q4_G64_FP16         = 0,
    Q5_G64_FP16         = 1,
    Q6_G64_FP16         = 2,
    Q8_G32_FP16         = 3,
    BF16                = 4,
    FP32                = 5,
    INT32               = 6,
    NVFP4               = 7,
    FP8_E4M3FN_ROW_BF16 = 8,
    // ModelOpt NVFP4: E2M1 codes, E4M3FN scale per 16, FP32 *multiplier* per matrix.
    NVFP4_MUL = 9,
    // GGUF (ggml) block formats stored verbatim (docs/maintainer/tensor-formats.md §ggml);
    // core/ggml_format.h gives their block geometry.
    GGML_Q2_0    = 10,
    GGML_Q4_K    = 11,
    GGML_Q5_K    = 12,
    GGML_Q6_K    = 13,
    GGML_IQ2_S   = 14,
    GGML_IQ3_XXS = 15,
    GGML_IQ3_S   = 16,
    GGML_IQ4_XS  = 17,
    GGML_IQ4_NL  = 18,
    // Block-scaled FP8 (Qwen's official FP8 experts): E4M3FN codes, one BF16 scale per 128 x 128
    // tile (docs/maintainer/tensor-formats.md; tools/artifact/codecs/fp8_b128.py).
    FP8_E4M3FN_B128 = 19,
    // Two-bit grouped codes {-2, -1, 0, 1}, one FP16 scale per 64 (row-split, four codes per byte):
    // draft-only weights (the Qwen4 MTP drafter's experts; tensor-formats.md).
    Q2_G64_FP16 = 20,
    // MXFP8 weights (ModelOpt's, NVIDIA Qwen3.8-Flash-Next-FP4-Local): E4M3FN codes with one UE8M0
    // power-of-two scale per 32 K elements of a row (tensor-formats.md; tools/artifact/codecs/fp8_g32.py).
    FP8_E4M3FN_G32_E8M0 = 21,
    // E4M3FN codes with one FP32 multiplier per row (row_scale_v1): ModelOpt's per-tensor FP32
    // weight_scale kept exactly, written into each row of its matrix (tensor-formats.md).
    FP8_E4M3FN_ROW_F32 = 22,
    // BF16 weights packed losslessly at load into 12 bits a weight (layout P12Rows; never stored in an
    // artifact): every weight decodes to its BF16 bits (include/infernix/ops/bf16_p12.h).
    BF16_P12 = 23,
    // GGUF Q8_0 blocks (an FP16 scale, then 32 int8 codes): the block geometry of Q8_0 PLE n-gram rows
    // (ops::ple_embed_q8_0), never a stored Weight format; Q8_0 matrices are imported as Q8_G32_FP16.
    GGML_Q8_0 = 24,
    // GGUF 2-bit grid formats of the GSQ-RCO IQ3_XXS imports' routed experts (gate/up only; core/ggml_format.h).
    GGML_IQ2_XXS = 25,
    GGML_IQ2_XS  = 26,
    // GGUF Q5_0 blocks (an FP16 scale, a word of fifth bits, 16 bytes of low nibbles; codes q - 16): the down
    // matrices of the routed experts in Unsloth's Dynamic GGUFs (down only; core/ggml_format.h).
    GGML_Q5_0 = 27,
    // MXFP4 weights (Mistral 5's routed experts): E2M1 codes, two a byte with the even element in the low nibble,
    // and one UE8M0 power-of-two scale per 32 K elements of a row, words in [3, 246] (tensor-formats.md;
    // tools/artifact/codecs/mxfp4_expert.py). Stored only in mxfp4_expert_rg16_v1 banks.
    MXFP4_E2M1_G32_E8M0 = 28,
    // Q8_G32_FP16 with one FP16 scale per 128 K elements instead of 32 (row_split_k128_v1): Muse Glimmer 1.5's 8-bit
    // text weights (include/infernix/ops/q8_g128.h).
    Q8_G128_FP16 = 29,
};

// Whether `format` is a row-scaled FP8 format (row_scale_v1: BF16 or FP32 row multipliers).
[[nodiscard]] constexpr bool is_fp8_row(QType format) noexcept {
    return format == QType::FP8_E4M3FN_ROW_BF16 || format == QType::FP8_E4M3FN_ROW_F32;
}

enum class QuantLayout : std::uint16_t {
    RowSplit            = 0,
    Contiguous          = 1,
    BlockScaleK16M128x4 = 2,
    RowScale            = 3,
    // nvfp4_expert_rg16_v1: [experts, hidden, intermediate] banks of 4 KiB-aligned expert
    // records in 144-byte row-group units, then an [experts, 3] FP32 multiplier plane.
    ExpertRg16 = 4,
    // ggml_rows_v1: [n, k] as n rows of whole ggml blocks, verbatim and contiguous.
    GgmlRows = 5,
    // ggml_expert_{iq4_nl,q2_0}_v1: [experts, hidden, intermediate] banks of 4 KiB-aligned records
    // (gate rows, up rows in the bank's format, then the down rows in the layout's format).
    GgmlExpertIq4Nl = 6,
    GgmlExpertQ2_0  = 7,
    // fp8_expert_b128_v1: [experts, hidden, intermediate] banks of 4 KiB-aligned records (gate rows,
    // up rows, down rows, one E4M3FN byte per weight, then the three matrices' BF16 tile scales).
    Fp8ExpertB128 = 8,
    // ggml_tiles16_v1: [n, k] of whole 256-element ggml blocks in tiles of 16 rows (tile i at
    // 16 i row_bytes; block b of its row r at (16 b + r) * block_bytes; the last tile padded with
    // zero blocks): ggml_rows_v1's bytes, each tile's block b one contiguous run.
    GgmlTiles16 = 9,
    // g32_scale_rows16_v1: [n, k] E4M3FN codes row-major, then (256-byte aligned) the UE8M0 group
    // scales in 16-row tiles: row r, group g at (r / 16) * (k / 32) * 16 + g * 16 + r % 16.
    G32ScaleRows16 = 10,
    // nvfp4_rg16_v1: one dense nvfp4_mul [n, k] matrix in the expert record's matrix layout (16-row
    // groups of 144-byte units, row-group major, block ascending), then (256-byte aligned) its FP32
    // multiplier: the Qwen3.5 NVFP4 output head.
    Rg16 = 11,
    // bf16_p12 (BF16_P12 only): [n, k] with k a multiple of 8, as four planes (each 256-byte aligned):
    // codes u8 [n, k] (sign << 7 | the 7 mantissa bits), nibbles u8 [n, k / 2] (weight 2j's exponent code in
    // the low nibble: c < 15 is exponent base + c, 15 an escape), row words u32 [n + 1] (row r: its first
    // escape << 8 | its base; word n: the escape count << 8), escapes u32 (column << 16 | the BF16 bits),
    // each row's in column order.
    P12Rows = 12,
    // mxfp8_expert_rg16_v1 (FP8_E4M3FN_G32_E8M0 only): [experts, hidden, intermediate] banks of 4 KiB-aligned
    // records, the gate/up rows interleaved (2i gate, 2i + 1 up) and then the down rows, as 16-row groups of
    // 528-byte units per 32-element K block (512 code bytes in m16n8k32 A-fragment order, then the 16 rows'
    // UE8M0 scales), row-group major, block ascending (tools/artifact/codecs/mxfp8_expert.py).
    Mxfp8ExpertRg16 = 13,
    // ggml_expert_q5_0_v1: ggml_expert_{iq4_nl,q2_0}_v1's records with the down rows in Q5_0.
    GgmlExpertQ5_0 = 14,
    // q8_tiles16 (Q8_G32_FP16 only; made at load, never stored: include/infernix/ops/q8_g32.h): [n, k], n a multiple
    // of 16 and k of 32, as 16-row tiles of 32-element blocks, tile-major and block ascending, a block's 512 code bytes
    // in inkling2 projections_dmma's lane order (lane 4 g + t: row 16 i + g's elements 8 t .. 8 t + 7, then row
    // 16 i + g + 8's), then (256-byte aligned) the FP16 scales in the same tile and block order, 16 a block (row
    // 16 i + g's at 2 g, row 16 i + g + 8's at 2 g + 1). The values are row_split_k128_v1's at k = padded k; whole
    // tiles of rows own k code bytes and k / 16 scale bytes a row.
    Q8Tiles16 = 15,
    // mxfp4_expert_rg16_v1 (MXFP4_E2M1_G32_E8M0 only): [experts, hidden, intermediate] banks of 4 KiB-aligned records
    // of ungated experts: the up rows [intermediate, hidden], then the down rows [hidden, intermediate], as 16-row
    // groups of 272-byte units per 32-element K block (256 code bytes as eight 32-byte quads, byte j of quad q holding
    // row j / 4 in its low nibble and row 8 + j / 4 in its high nibble at k = 32 b + 4 q + j % 4, then the 16 rows'
    // UE8M0 scales), row-group major, block ascending (tools/artifact/codecs/mxfp4_expert.py).
    Mxfp4ExpertRg16 = 16,
};

// Whether `layout` stores a matrix of GGUF blocks (ggml_rows_v1 or ggml_tiles16_v1).
[[nodiscard]] constexpr bool is_ggml_matrix_layout(QuantLayout layout) noexcept {
    return layout == QuantLayout::GgmlRows || layout == QuantLayout::GgmlTiles16;
}

// Whether `layout` stores routed-expert banks (one 4 KiB-aligned record per expert).
[[nodiscard]] constexpr bool is_expert_bank_layout(QuantLayout layout) noexcept {
    return layout == QuantLayout::ExpertRg16 || layout == QuantLayout::GgmlExpertIq4Nl ||
           layout == QuantLayout::GgmlExpertQ2_0 || layout == QuantLayout::GgmlExpertQ5_0 ||
           layout == QuantLayout::Fp8ExpertB128 || layout == QuantLayout::Mxfp8ExpertRg16 ||
           layout == QuantLayout::Mxfp4ExpertRg16;
}

struct Weight {
    const void* payload            = nullptr;
    std::uint64_t payload_bytes    = 0;
    std::uint64_t high_plane_bytes = 0;
    QType qtype                    = QType::Q4_G64_FP16;
    std::uint32_t group_size       = 0;
    std::int32_t shape[4]          = {1, 1, 1, 1};
    std::int32_t padded_shape[4]   = {1, 1, 1, 1};
    std::uint32_t ndim             = 0;

    const void* qdata          = nullptr;
    const void* qhigh          = nullptr;
    const void* scales         = nullptr;
    std::int32_t n             = 0;
    std::int32_t k             = 0;
    std::int32_t group         = 0;
    QuantLayout layout         = QuantLayout::RowSplit;
    DType scale_dtype          = DType::FP32;
    std::int32_t scale_ne[4]   = {1, 1, 1, 1};
    std::int64_t scale_nb[4]   = {0, 0, 0, 0};
    float weight_scale_divisor = 0.0F;
    float input_scale_divisor  = 0.0F;
    // nvfp4_rg16_v1, and an nvfp4_mul BlockScale parent run as QType::NVFP4 (weight_scale_divisor 0):
    // the matrix's FP32 multiplier (ModelOpt weight_scale_2), as stored.
    float weight_multiplier = 0.0F;
    // A static FP8 A8 input: its FP32 activation scale s (codes e4m3(x * fl32(1 / s))), as stored;
    // an A4 input of a multiplier-form NVFP4 matrix: its FP32 activation scale s (ModelOpt input_scale;
    // encoded with input_scale_divisor = fl32(1 / s), the output scaled by fl32(s * weight_multiplier));
    // 0 when the input has none.
    float input_scale = 0.0F;
    // bf16_p12: the parent's escape list (qdata, qhigh and scales address this matrix's first row of
    // their planes; the row words index this list from the parent's first escape).
    const void* escapes = nullptr;
    // A matrix of a chain that reads more in one call than L2 holds (a dense target's layers): its lines are of no use once
    // read and may leave L2 before what other kernels read again. A hint to the kernels that take one; no bit depends on it.
    bool streamed = false;
};

} // namespace infernix
