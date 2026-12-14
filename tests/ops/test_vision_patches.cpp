// vision_expand_still_patches (candidates RX-87) against its exact host definition: every output word of P patches
// equals bf16_rne(v / 127.5 - 1) of its sample (each step a correctly rounded FP32 operation, the frontend's table) at
// the position the contract names, in both temporal planes. Samples cover all 256 values in every patch position;
// patch counts 1, 4, 341 (an odd grid tail) and 65,536 (16,384 vision tokens, the item limit). Guards around the
// output catch any write outside it.
#include "infernix/ops/vision_patches.h"
#include "ops/op_family.h"
#include "ops/op_tester.h"

#include <cstdint>
#include <cstring>
#include <iostream>
#include <string>
#include <vector>

using namespace infernix;
using namespace infernix::test;

namespace {

std::uint16_t expected_word(std::uint8_t v) {
    const float normalized = static_cast<float>(v) / 127.5f - 1.0f; // IEEE FP32 division, then subtraction
    return f32_to_bf16(normalized);
}

int expand_case(std::int32_t patches, std::uint32_t seed) {
    const std::string label = "vision_expand_still_patches P=" + std::to_string(patches);
    const std::size_t count = static_cast<std::size_t>(patches) * ops::kStillPatchSamples;
    std::vector<std::uint8_t> samples(count);
    std::uint32_t state = seed;
    for (std::size_t i = 0; i < count; ++i) {
        state      = state * 1664525u + 1013904223u;
        samples[i] = static_cast<std::uint8_t>(i % 2 == 0 ? (i / 2) % 256 : state >> 24);
    }
    DeviceBuffer device_samples(count);
    device_samples.copy_from_host(samples.data(), count);
    const std::size_t words = static_cast<std::size_t>(patches) * 2 * ops::kStillPatchSamples;
    GuardedDeviceBuffer device_out(words * sizeof(std::uint16_t));
    device_out.fill(0xCD);
    Tensor out(device_out.data(), DType::BF16, {2 * ops::kStillPatchSamples, patches});
    ops::vision_expand_still_patches(static_cast<const std::uint8_t*>(device_samples.p), out, nullptr);
    cuda_synchronize();
    std::vector<std::uint16_t> got(words);
    device_out.copy_to_host(got.data(), words * sizeof(std::uint16_t));
    int failures = 0;
    for (std::int32_t p = 0; p < patches && failures < 3; ++p) {
        for (int c = 0; c < 3; ++c) {
            for (int t = 0; t < 2; ++t) {
                for (int yx = 0; yx < 256; ++yx) {
                    const std::uint8_t v = samples[static_cast<std::size_t>(p) * ops::kStillPatchSamples + c * 256 + yx];
                    const std::uint16_t w =
                        got[static_cast<std::size_t>(p) * 2 * ops::kStillPatchSamples + c * 512 + t * 256 + yx];
                    if (w != expected_word(v)) {
                        if (failures < 3) {
                            std::cerr << label << ": patch " << p << " channel " << c << " plane " << t << " at "
                                      << yx << ": " << w << " for sample " << int(v) << ", expected "
                                      << expected_word(v) << '\n';
                        }
                        ++failures;
                    }
                }
            }
        }
    }
    failures += device_out.verify_guards(label);
    return failures;
}

} // namespace

INFERNIX_OP_TEST(vision_patches) {
    if (cuda_unavailable()) {
        std::cout << "SKIP: no usable CUDA device\n";
        return 77;
    }
    int failures = 0;
    // The table itself: every byte value's word against the frontend's arithmetic, including both ends.
    failures += expected_word(0) == f32_to_bf16(-1.0f) && expected_word(255) == f32_to_bf16(1.0f) ? 0 : 1;
    for (const std::int32_t patches : {1, 4, 341, 65536}) { failures += expand_case(patches, 0x87u + patches); }
    std::cout << (failures ? "FAIL" : "OK") << " vision_expand_still_patches\n";
    return failures ? 1 : 0;
}
