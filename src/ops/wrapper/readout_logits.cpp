// infernix::ops - readout_logits wrapper: public contract validation and launcher dispatch.
#include "infernix/ops/readout_logits.h"

#include "ops/launcher/readout_logits.h"

#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>

namespace infernix::ops {
namespace {

void require(const Tensor& tensor, DType dtype, std::int32_t rows, std::int32_t columns, const char* label) {
    if (tensor.dtype != dtype) {
        throw std::invalid_argument(std::string("readout_logits: ") + label + " has a wrong dtype");
    }
    if (tensor.ne[0] != rows || tensor.ne[1] != columns || tensor.ne[2] != 1 || tensor.ne[3] != 1) {
        throw std::invalid_argument(std::string("readout_logits: ") + label + " has a wrong shape");
    }
    if (!tensor.is_contiguous() || tensor.data == nullptr) {
        throw std::invalid_argument(std::string("readout_logits: ") + label + " must be contiguous and non-null");
    }
    (void)tensor.bytes();
}

bool overlaps(const Tensor& lhs, const Tensor& rhs) {
    const auto lhs_begin = reinterpret_cast<std::uintptr_t>(lhs.data);
    const auto rhs_begin = reinterpret_cast<std::uintptr_t>(rhs.data);
    if (lhs_begin <= rhs_begin) { return rhs_begin - lhs_begin < lhs.bytes(); }
    return lhs_begin - rhs_begin < rhs.bytes();
}

} // namespace

void readout_logits(const Tensor& logits, const Tensor& ids, const Tensor& counts, std::int32_t valid_rows,
                    Tensor& workspace, Tensor& records, cudaStream_t stream) {
    if (logits.ne[0] <= 0 || logits.ne[1] <= 0) {
        throw std::invalid_argument("readout_logits: logits must have positive dimensions");
    }
    const std::int32_t columns = logits.ne[1];
    require(logits, DType::FP32, logits.ne[0], columns, "logits");
    if (valid_rows <= 0 || valid_rows > logits.ne[0]) {
        throw std::invalid_argument("readout_logits: valid_rows must be in [1, physical_rows]");
    }
    if (valid_rows > kReadoutTile * kReadoutMaximumTiles) {
        throw std::invalid_argument("readout_logits: more valid rows than the tiles cover");
    }
    require(ids, DType::I32, kReadoutIds, columns, "ids");
    require(counts, DType::I32, columns, 1, "counts");
    require(workspace, DType::FP32, kReadoutTileWords * readout_tiles(valid_rows), columns, "workspace");
    require(records, DType::FP32, kReadoutRecord, columns, "records");
    if (reinterpret_cast<std::uintptr_t>(workspace.data) % 8U != 0U) {
        throw std::invalid_argument("readout_logits: workspace must be 8-byte aligned");
    }
    const Tensor* outputs[] = {&workspace, &records};
    const Tensor* inputs[]  = {&logits, &ids, &counts};
    for (const Tensor* output : outputs) {
        for (const Tensor* other : outputs) {
            if (other != output && overlaps(*output, *other)) {
                throw std::invalid_argument("readout_logits: outputs must not overlap");
            }
        }
        for (const Tensor* input : inputs) {
            if (overlaps(*output, *input)) { throw std::invalid_argument("readout_logits: outputs must not overlap inputs"); }
        }
    }
    detail::readout_logits_launch(logits, ids, counts, valid_rows, workspace, records, stream);
}

} // namespace infernix::ops
