#pragma once

#include <cuda_runtime_api.h>

#include <cstdint>

namespace infernix::ops {

/**
 * Op: encode a contiguous tile of BF16 weight rows into final device code and scale planes.
 *
 * source[n,k] holds BF16 words, 16-byte aligned. n and k are positive, k a multiple of 32 up to
 * 65535 * 1024. All pointers are disjoint device buffers. Codes are 16-byte aligned, other buffers
 * naturally aligned. One call covers whole rows. Advance each plane by its own row stride between
 * calls.
 *
 * q8_g32_canonical_v1: RowSplit, P = align_up(k,128). Each group of 32 uses
 * s = fp16(fp32(max(abs(x))/127)), positive underflow clamped to 2^-24. Signed codes
 * are clamp(rne(fp32(x * fp32(1/s))), -127, 127). Zero groups and padding have zero codes
 * and scales. codes[n,P] and scales[n,P/32] (FP16 words) are row-major.
 *
 * mxfp8_stored_v1: n a multiple of 16. stored[n,k/32] is row-major BF16, exactly 2^(e-127),
 * 3 <= e <= 246. codes[n,k] = E4M3FN(x / stored), nearest even, saturate finite, signed zero.
 * Write the original exponents to scales[n/16,k/32,16] (G32ScaleRows16).
 *
 * No workspace or synchronization. Invalid geometry throws before launch. Caller zeros the
 * device error word before the first tile. Non-finite inputs, invalid stored scales and Q8 scale
 * overflow set it to 1 (sticky). Check after stream completion before publishing any output.
 * On error the output planes are unspecified.
 */
void q8_g32_canonical_v1(const std::uint16_t* source, int n, int k, std::int8_t* codes,
                         std::uint16_t* scales, std::uint32_t* error, cudaStream_t stream);

void mxfp8_stored_v1(const std::uint16_t* source, const std::uint16_t* stored, int n, int k,
                     std::uint8_t* codes, std::uint8_t* scales, std::uint32_t* error,
                     cudaStream_t stream);

} // namespace infernix::ops
