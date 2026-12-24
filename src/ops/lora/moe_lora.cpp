#include "infernix/ops/moe_lora.h"

#include "infernix/ops/lora_term_add.h"

#include <cstddef>
#include <cstdint>

namespace infernix::ops {

void add_lora_term(const LoraAddend& addend, const Tensor& out, cudaStream_t stream) {
    const bool fp32         = out.dtype == DType::FP32;
    const std::int64_t size = fp32 ? 4 : 2;
    LoraTermArgs args{};
    args.columns = out.ne[1], args.rank = addend.rank, args.fp32_out = fp32;
    std::int32_t row = 0;
    for (std::int32_t i = 0; i < addend.segments; ++i) {
        const LoraSegment& s = addend.segment[static_cast<std::size_t>(i)];
        if (s.u_offset >= 0) {
            args.targets[args.count++] = {.b        = static_cast<const std::uint16_t*>(addend.b) + static_cast<std::int64_t>(row) * addend.rank,
                                          .u        = static_cast<const std::uint16_t*>(addend.u) + s.u_offset,
                                          .y        = static_cast<std::uint8_t*>(out.data) + row * size,
                                          .rows     = s.row_end - row,
                                          .y_stride = static_cast<std::int32_t>(out.nb[1] / size),
                                          .scale    = s.scale,
                                          .u_stride = addend.u_rows};
        }
        row = s.row_end;
    }
    if (args.count > 0) { lora_term_add(args, stream); }
}

} // namespace infernix::ops
