#pragma once

#include "core/tensor.h"

#include <cstdint>
#include <stdexcept>
#include <string>

namespace infernix::ops {

/// The columns of a packed call: its sequences hold different numbers of them, one or more each. Sequence b's lie at
/// [first[b], first[b + 1]), after sequence b - 1's, and the call's column tensors hold these columns and no others. Each Op that takes
/// one says which of its other operands it reads per sequence and which per column. A sequence's results are those of a call of that
/// sequence alone. The division is read on the device, so a captured call serves every division of its columns.
struct PackedRows {
    Tensor first; // I32 [sequences + 1]: ascending from 0 to `columns`
    Tensor row;   // I32 [columns]: each column's sequence
    std::int32_t sequences = 0;
    std::int32_t columns   = 0;
};

inline void require_packed_rows(const PackedRows& rows, std::int32_t columns, std::int32_t most_sequences, const char* op) {
    const auto words = [](const Tensor& t, std::int32_t n) {
        return t.data != nullptr && t.dtype == DType::I32 && t.is_contiguous() && t.numel() == n;
    };
    if (rows.sequences < 1 || rows.sequences > most_sequences || rows.columns != columns || columns < rows.sequences ||
        !words(rows.first, rows.sequences + 1) || !words(rows.row, columns)) {
        throw std::invalid_argument(std::string(op) + ": packed rows are I32 [sequences + 1] first columns and the I32 [columns] "
                                                      "sequence of each column, one column or more a sequence");
    }
}

} // namespace infernix::ops
