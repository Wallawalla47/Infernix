#include "core/weight.h"
#include "infernix/ops/linear_topk.h"

#include "infernix/ops/linear.h"
#include "infernix/ops/rg16_linear.h"
#include "ops/linear/fp8/fp8_format.h"
#include "ops/linear/nvfp4/nvfp4_format.h"
#include "ops/linear_topk/linear_topk_launch.h"
#include "ops/linear_topk/linear_topk_workspace.h"

#include <cstddef>
#include <algorithm>
#include <cstdint>
#include <stdexcept>
#include <string>

namespace infernix::ops {
namespace {

enum class HeadProfile : std::uint8_t {
    Q8Full,
    Fp8Full,
    Q4Optimized,
    Nvfp4Full,
    // Heads whose FP32 logits come from linear, then the NVFP4 head's grouped selection: Qwen3.5-122B-A10B's
    // per-row FP8 head (dealignai's Ornith-1.5-122B-UNCENSORED-NVFP4) and the 27B head NVIDIA's NVFP4-QAD
    // stores as NVFP4 (block_scale_k16_m128x4_v1, run as QType::NVFP4).
    LinearFull,
};

// The profiles whose logits are materialized before the grouped selection.
bool materialized(HeadProfile profile) {
    return profile == HeadProfile::Nvfp4Full || profile == HeadProfile::LinearFull;
}

bool aligned_to(const void* pointer, std::uintptr_t alignment) {
    return pointer != nullptr && (reinterpret_cast<std::uintptr_t>(pointer) & (alignment - 1)) == 0;
}

bool overlaps(const void* lhs, std::size_t lhs_bytes, const void* rhs, std::size_t rhs_bytes) {
    if (lhs == nullptr || rhs == nullptr || lhs_bytes == 0 || rhs_bytes == 0) { return false; }
    const auto lhs_begin = reinterpret_cast<std::uintptr_t>(lhs);
    const auto rhs_begin = reinterpret_cast<std::uintptr_t>(rhs);
    return lhs_begin < rhs_begin + rhs_bytes && rhs_begin < lhs_begin + lhs_bytes;
}

bool overlaps(const Tensor& lhs, const Tensor& rhs) {
    return overlaps(lhs.data, lhs.bytes(), rhs.data, rhs.bytes());
}

// The heads' hidden widths: Qwen3.8-27B's (5120; Q8, FP8 and Q4 heads), Qwen3.8-Flash-Next's
// (2560; Q8 and Q4 heads), Qwen3.5-122B-A10B's (3072; its NVFP4 and per-row FP8 heads) and Qwen4-35B-A3B's
// (2048; Q8 and Q4 heads).
bool registered_hidden(std::int32_t input_rows) {
    return input_rows == detail::kLinearTopKHidden || input_rows == detail::kLinearTopKFlashNextHidden ||
           input_rows == detail::kLinearTopK122BHidden || input_rows == detail::kLinearTopK35BHidden;
}

HeadProfile resolve_profile(QType qtype, std::int32_t head_rows, std::int32_t input_rows) {
    if (!registered_hidden(input_rows)) {
        throw std::invalid_argument("linear_topk: unsupported head profile");
    }
    if (head_rows == detail::kLinearTopKFullRows && qtype == QType::Q8_G32_FP16) {
        return HeadProfile::Q8Full;
    }
    if (head_rows == detail::kLinearTopKFullRows && qtype == QType::FP8_E4M3FN_ROW_BF16 &&
        input_rows == detail::kLinearTopKHidden) {
        return HeadProfile::Fp8Full;
    }
    if (head_rows == detail::kLinearTopKOptimizedRows && qtype == QType::Q4_G64_FP16) {
        return HeadProfile::Q4Optimized;
    }
    if (head_rows == detail::kLinearTopKFullRows && qtype == QType::NVFP4_MUL &&
        input_rows == detail::kLinearTopK122BHidden) {
        return HeadProfile::Nvfp4Full;
    }
    if (head_rows == detail::kLinearTopKFullRows && qtype == QType::FP8_E4M3FN_ROW_F32 &&
        input_rows == detail::kLinearTopK122BHidden) {
        return HeadProfile::LinearFull;
    }
    if (head_rows == detail::kLinearTopKFullRows && qtype == QType::NVFP4 && input_rows == detail::kLinearTopKHidden) {
        return HeadProfile::LinearFull;
    }
    throw std::invalid_argument("linear_topk: unsupported head profile");
}

struct Plan {
    int rows; // Vocabulary rows reduced by each producer CTA.
    int tile; // Zero selects K-split; otherwise this is the MMA column tile.
    int block_k = 128;
};

Plan plan_for(HeadProfile profile, int columns) {
    // The 122B heads' producers are 128-row groups of the materialized logits.
    if (materialized(profile)) return {detail::kLinearTopKGroupedRows, 0};
    if (profile == HeadProfile::Q4Optimized) {
        if (columns <= 16) return {16, 0};
        if (columns <= 32) return {64, 32};
        if (columns <= 48) return {64, 48};
    } else {
        if (columns <= 24) return {128, 0};
        if (columns <= 32) return {profile == HeadProfile::Q8Full ? 128 : 64, 32};
        if (columns <= 40) return {64, 40};
        if (columns <= 48) return {64, 48};
    }
    if (columns <= 64) return {64, 64};
    if (columns <= 80) return {64, 80};
    if (columns <= 96) return {64, 96, profile == HeadProfile::Fp8Full && columns > 88 ? 64 : 128};
    if (columns <= 112) return {64, 112, 64};
    if (columns <= 120) return {64, 120, 64};
    return {64, 128, 64};
}

void require_matrix(const Tensor& tensor, DType dtype, std::int32_t rows, std::int32_t columns,
                    const char* label, std::uintptr_t alignment = 16) {
    if (tensor.dtype != dtype || tensor.ne[0] != rows || tensor.ne[1] != columns ||
        tensor.ne[2] != 1 || tensor.ne[3] != 1 || !tensor.is_contiguous() ||
        !aligned_to(tensor.data, alignment)) {
        throw std::invalid_argument(std::string("linear_topk: invalid ") + label);
    }
}

void validate_io(const Tensor& hidden, const Tensor& candidate_ids,
                 const Tensor& candidate_scores) {
    if (hidden.dtype != DType::BF16 || !registered_hidden(hidden.ne[0]) ||
        hidden.ne[1] <= 0 || hidden.ne[2] != 1 || hidden.ne[3] != 1 || !hidden.is_contiguous() ||
        !aligned_to(hidden.data, 16)) {
        throw std::invalid_argument("linear_topk: invalid hidden");
    }
    const std::int32_t columns = hidden.ne[1];
    const auto require_output  = [&](const Tensor& tensor, DType dtype, const char* label) {
        if (tensor.dtype != dtype || tensor.ne[0] != detail::kLinearTopK ||
            tensor.ne[1] != columns || tensor.ne[2] != 1 || tensor.ne[3] != 1 ||
            !tensor.is_contiguous() || !aligned_to(tensor.data, 16)) {
            throw std::invalid_argument(std::string("linear_topk: invalid ") + label);
        }
    };
    require_output(candidate_ids, DType::I32, "candidate_ids");
    require_output(candidate_scores, DType::FP32, "candidate_scores");
    if (overlaps(hidden, candidate_ids) || overlaps(hidden, candidate_scores) ||
        overlaps(candidate_ids, candidate_scores)) {
        throw std::invalid_argument("linear_topk: input and outputs must not overlap");
    }
}

void require_q8(const Weight& head) {
    const bool common =
        head.qtype == QType::Q8_G32_FP16 && head.layout == QuantLayout::RowSplit &&
        head.scale_dtype == DType::FP16 && head.group_size == 32 && head.group == 32 &&
        head.ndim == 2 && head.n == detail::kLinearTopKFullRows &&
        registered_hidden(head.k) && head.shape[0] == head.n && head.shape[1] == head.k &&
        head.padded_shape[0] == head.n && head.padded_shape[1] == head.k && head.qhigh == nullptr &&
        head.high_plane_bytes == 0 && aligned_to(head.qdata, 16) && aligned_to(head.scales, 16);
    if (!common) { throw std::invalid_argument("linear_topk: invalid Q8 full head"); }
}

void require_q4(const Weight& head) {
    const bool common =
        head.qtype == QType::Q4_G64_FP16 && head.layout == QuantLayout::RowSplit &&
        head.scale_dtype == DType::FP16 && head.group_size == 64 && head.group == 64 &&
        head.ndim == 2 && head.n == detail::kLinearTopKOptimizedRows &&
        registered_hidden(head.k) && head.shape[0] == head.n && head.shape[1] == head.k &&
        head.padded_shape[0] == head.n && head.padded_shape[1] == head.k && head.qhigh == nullptr &&
        head.high_plane_bytes == 0 && aligned_to(head.qdata, 16) && aligned_to(head.scales, 16);
    if (!common) { throw std::invalid_argument("linear_topk: invalid Q4 optimized head"); }
}

void require_nvfp4(const Weight& head) {
    if (head.qtype != QType::NVFP4_MUL || head.layout != QuantLayout::Rg16 || head.n != detail::kLinearTopKFullRows ||
        head.k != detail::kLinearTopK122BHidden || head.payload_bytes == 0 || !aligned_to(head.qdata, 16)) {
        throw std::invalid_argument("linear_topk: invalid NVFP4 full head");
    }
}

void require_no_weight_overlap(const Weight& head, const Tensor& hidden,
                               const Tensor& candidate_ids, const Tensor& candidate_scores,
                               const Tensor* id_map, const detail::LinearTopKWorkspace& scratch) {
    // An nvfp4_rg16_v1 head keeps its scales inside its payload; a BlockScale NVFP4 head has an E4M3 word
    // per 16 values.
    const std::size_t code_bytes = head.qtype == QType::NVFP4_MUL ? static_cast<std::size_t>(head.payload_bytes)
                                   : head.qtype == QType::Q4_G64_FP16 || head.qtype == QType::NVFP4
                                       ? static_cast<std::size_t>(head.n) * head.k / 2
                                       : static_cast<std::size_t>(head.n) * head.k;
    const std::size_t scale_bytes =
        head.qtype == QType::Q8_G32_FP16
            ? static_cast<std::size_t>(head.n) * (head.k / 32) * sizeof(std::uint16_t)
        : head.qtype == QType::Q4_G64_FP16
            ? static_cast<std::size_t>(head.n) * (head.k / 64) * sizeof(std::uint16_t)
        : head.qtype == QType::NVFP4
            ? static_cast<std::size_t>(head.n) * (head.k / 16)
        : head.qtype == QType::NVFP4_MUL
            ? std::size_t{0}
        : head.qtype == QType::FP8_E4M3FN_ROW_F32
            ? static_cast<std::size_t>(head.n) * sizeof(float)
            : static_cast<std::size_t>(head.n) * sizeof(std::uint16_t);
    const Tensor* tensors[]{&hidden,
                            &candidate_ids,
                            &candidate_scores,
                            &scratch.partial_keys,
                            &scratch.slice_keys,
                            id_map};
    for (const Tensor* tensor : tensors) {
        if (tensor == nullptr) { continue; }
        if (overlaps(head.qdata, code_bytes, tensor->data, tensor->bytes()) ||
            overlaps(head.scales, scale_bytes, tensor->data, tensor->bytes())) {
            throw std::invalid_argument("linear_topk: weight plane overlaps a live tensor");
        }
    }
}

void require_scratch_nonoverlap(const Tensor& hidden, const Tensor& candidate_ids,
                                const Tensor& candidate_scores, const Tensor* id_map,
                                const detail::LinearTopKWorkspace& scratch) {
    const Tensor* live[]{&hidden, &candidate_ids, &candidate_scores, id_map};
    const Tensor* work[]{&scratch.partial_keys, &scratch.slice_keys};
    for (const Tensor* lhs : live) {
        if (lhs == nullptr) { continue; }
        for (const Tensor* rhs : work) {
            if (overlaps(*lhs, *rhs)) {
                throw std::invalid_argument("linear_topk: workspace overlaps a live tensor");
            }
        }
    }
}

Tensor column_slice(const Tensor& tensor, int first, int columns) {
    return Tensor(static_cast<std::uint8_t*>(tensor.data) +
                      static_cast<std::int64_t>(first) * tensor.nb[1],
                  tensor.dtype, {tensor.ne[0], columns});
}

void execute(const Tensor& hidden, const Weight& head, const Tensor* id_map, Tensor& ids,
             Tensor& scores, WorkspaceArena& workspace, cudaStream_t stream) {
    const auto profile = resolve_profile(head.qtype, head.n, head.k);
    for (int first = 0; first < hidden.ne[1];) {
        const int columns  = std::min(detail::kLinearTopKMaxChunkColumns, hidden.ne[1] - first);
        auto x             = column_slice(hidden, first, columns);
        auto out_ids       = column_slice(ids, first, columns);
        auto out_scores    = column_slice(scores, first, columns);
        const auto plan    = plan_for(profile, columns);
        auto scope         = workspace.scope();
        const auto scratch = detail::allocate_linear_topk_workspace(
            workspace, head.n, columns, plan.rows, plan.tile, plan.block_k);
        require_scratch_nonoverlap(hidden, ids, scores, id_map, scratch);
        require_no_weight_overlap(head, hidden, ids, scores, id_map, scratch);
        if (materialized(profile)) {
            Tensor logits = workspace.alloc(DType::FP32, {head.n, columns}, 256);
            const Tensor* live[]{&hidden, &ids, &scores};
            for (const Tensor* tensor : live) {
                if (overlaps(*tensor, logits)) { throw std::invalid_argument("linear_topk: workspace overlaps a live tensor"); }
            }
            if (profile == HeadProfile::Nvfp4Full) {
                detail::linear_topk_nvfp4_launch(x, head, detail::kLinearTopKFullValidRows, scratch, logits, workspace,
                                                 stream);
            } else {
                // The head's own A16 route: the scores are the target head's FP32 logits.
                linear(x, head, logits, LinearPolicy::A16Only, workspace, stream);
                detail::linear_topk_logits_launch(logits, detail::kLinearTopKFullValidRows, scratch, stream);
            }
        } else if (profile == HeadProfile::Q8Full)
            detail::linear_topk_q8_launch(x, head, detail::kLinearTopKFullValidRows, scratch,
                                          stream);
        else if (profile == HeadProfile::Fp8Full)
            detail::linear_topk_fp8_launch(x, head, detail::kLinearTopKFullValidRows, scratch,
                                           stream);
        else
            detail::linear_topk_q4_launch(x, head, *id_map, scratch, stream);
        detail::linear_topk_merge_launch(scratch, out_ids, out_scores, stream);
        first += columns;
    }
}
} // namespace

std::size_t linear_topk_workspace_capacity_bytes(QType qtype, std::int32_t head_rows,
                                                 std::int32_t input_rows, std::int32_t min_columns,
                                                 std::int32_t max_columns) {
    const auto profile = resolve_profile(qtype, head_rows, input_rows);
    if (min_columns < 1 || max_columns < min_columns)
        throw std::invalid_argument("linear_topk workspace: invalid column interval");
    WorkspaceLayoutBuilder layout;
    for (int columns = 1; columns <= detail::kLinearTopKMaxChunkColumns; ++columns) {
        bool reachable = columns >= min_columns && columns <= max_columns;
        if (max_columns > detail::kLinearTopKMaxChunkColumns) {
            if (columns == detail::kLinearTopKMaxChunkColumns)
                reachable = true;
            else {
                const auto first = static_cast<std::int64_t>(min_columns) +
                                   (columns - min_columns % detail::kLinearTopKMaxChunkColumns +
                                    detail::kLinearTopKMaxChunkColumns) %
                                       detail::kLinearTopKMaxChunkColumns;
                reachable |= first <= max_columns;
            }
        }
        if (!reachable) continue;
        const auto plan = plan_for(profile, columns);
        auto scope      = layout.scope();
        (void)detail::allocate_linear_topk_workspace(layout, head_rows, columns, plan.rows,
                                                     plan.tile, plan.block_k);
        if (profile == HeadProfile::Nvfp4Full) {
            (void)layout.alloc(DType::FP32, {head_rows, columns}, 256);
            (void)layout.alloc_bytes(rg16_linear_workspace_bytes(head_rows, input_rows, columns));
        } else if (profile == HeadProfile::LinearFull) {
            (void)layout.alloc(DType::FP32, {head_rows, columns}, 256);
            (void)layout.alloc_bytes(
                linear_workspace_capacity_bytes(qtype, head_rows, input_rows, LinearPolicy::A16Only, columns, columns));
        }
    }
    return layout.peak_bytes();
}

void linear_topk(const Tensor& hidden, const Weight& head, std::int32_t valid_rows,
                 Tensor& candidate_ids, Tensor& candidate_scores, WorkspaceArena& workspace,
                 cudaStream_t stream) {
    validate_io(hidden, candidate_ids, candidate_scores);
    if (head.k != hidden.ne[0]) { throw std::invalid_argument("linear_topk: head and hidden widths differ"); }
    const HeadProfile profile = resolve_profile(head.qtype, head.n, head.k);
    if (profile == HeadProfile::Q4Optimized || valid_rows != detail::kLinearTopKFullValidRows) {
        throw std::invalid_argument("linear_topk: invalid full-head profile or valid_rows");
    }
    if (profile == HeadProfile::Q8Full) {
        require_q8(head);
    } else if (profile == HeadProfile::Nvfp4Full) {
        require_nvfp4(head);
    } else if (profile == HeadProfile::LinearFull && head.qtype == QType::NVFP4) {
        (void)detail::validate_nvfp4_weight(head, "linear_topk NVFP4 full head");
    } else {
        (void)detail::validate_fp8_weight(head, "linear_topk FP8 full head");
    }

    execute(hidden, head, nullptr, candidate_ids, candidate_scores, workspace, stream);
}

void linear_topk(const Tensor& hidden, const Weight& head, const Tensor& row_to_global_ids,
                 Tensor& candidate_ids, Tensor& candidate_scores, WorkspaceArena& workspace,
                 cudaStream_t stream) {
    validate_io(hidden, candidate_ids, candidate_scores);
    if (head.k != hidden.ne[0]) { throw std::invalid_argument("linear_topk: head and hidden widths differ"); }
    if (resolve_profile(head.qtype, head.n, head.k) != HeadProfile::Q4Optimized) {
        throw std::invalid_argument("linear_topk: invalid optimized-head profile");
    }
    require_q4(head);
    require_matrix(row_to_global_ids, DType::I32, detail::kLinearTopKOptimizedRows, 1,
                   "row_to_global_ids", 4);
    if (overlaps(hidden, row_to_global_ids) || overlaps(candidate_ids, row_to_global_ids) ||
        overlaps(candidate_scores, row_to_global_ids)) {
        throw std::invalid_argument("linear_topk: id map overlaps input or output");
    }

    execute(hidden, head, &row_to_global_ids, candidate_ids, candidate_scores, workspace, stream);
}

std::size_t logits_topk_workspace_capacity_bytes(std::int32_t rows, std::int32_t min_columns, std::int32_t max_columns) {
    if (rows < detail::kLinearTopK || min_columns < 1 || max_columns < min_columns) {
        throw std::invalid_argument("logits_topk workspace: invalid rows or column interval");
    }
    // A call runs in chunks of at most kLinearTopKMaxChunkColumns columns; every chunk width up to the widest
    // reachable one is counted (the scratch grows with the width, so the widest decides).
    WorkspaceLayoutBuilder layout;
    const std::int32_t widest = std::min(max_columns, detail::kLinearTopKMaxChunkColumns);
    for (std::int32_t columns = 1; columns <= widest; ++columns) {
        auto scope = layout.scope();
        (void)detail::allocate_linear_topk_workspace(layout, rows, columns, detail::kLogitsTopKRows);
    }
    return layout.peak_bytes();
}

void logits_topk(const Tensor& logits, std::int32_t valid_rows, Tensor& candidate_ids, Tensor& candidate_scores,
                 WorkspaceArena& workspace, cudaStream_t stream) {
    if (logits.dtype != DType::FP32 || logits.ne[1] <= 0 || logits.ne[2] != 1 || logits.ne[3] != 1 ||
        !logits.is_contiguous() || valid_rows < detail::kLinearTopK || valid_rows > logits.ne[0]) {
        throw std::invalid_argument("logits_topk: invalid logits or valid_rows");
    }
    const std::int32_t total = logits.ne[1];
    const auto require_output = [&](const Tensor& tensor, DType dtype, const char* label) {
        if (tensor.dtype != dtype || tensor.ne[0] != detail::kLinearTopK || tensor.ne[1] != total ||
            tensor.ne[2] != 1 || tensor.ne[3] != 1 || !tensor.is_contiguous() || !aligned_to(tensor.data, 16)) {
            throw std::invalid_argument(std::string("logits_topk: invalid ") + label); // the merge stores float4
        }
    };
    require_output(candidate_ids, DType::I32, "candidate_ids");
    require_output(candidate_scores, DType::FP32, "candidate_scores");
    if (overlaps(logits, candidate_ids) || overlaps(logits, candidate_scores) ||
        overlaps(candidate_ids, candidate_scores)) {
        throw std::invalid_argument("logits_topk: input and outputs must not overlap");
    }
    for (std::int32_t first = 0; first < total;) {
        const std::int32_t columns = std::min(detail::kLinearTopKMaxChunkColumns, total - first);
        auto scope                 = workspace.scope();
        const auto scratch =
            detail::allocate_linear_topk_workspace(workspace, logits.ne[0], columns, detail::kLogitsTopKRows);
        require_scratch_nonoverlap(logits, candidate_ids, candidate_scores, nullptr, scratch);
        const Tensor x     = column_slice(logits, first, columns);
        Tensor out_ids     = column_slice(candidate_ids, first, columns);
        Tensor out_scores  = column_slice(candidate_scores, first, columns);
        detail::logits_topk_warp_launch(x, valid_rows, scratch, stream);
        detail::linear_topk_merge_launch(scratch, out_ids, out_scores, stream);
        first += columns;
    }
}

} // namespace infernix::ops
