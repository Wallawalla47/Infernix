// flag_invalid_logit_columns against an exact host oracle (RX-1099): a column is invalid when one of its valid rows
// is a NaN or +infinity, or none is finite; padding rows past valid_rows never count; the flag only ever becomes 1.
#include "infernix/ops/logits_validity.h"
#include "ops/op_family.h"
#include "ops/op_tester.h"
#include "core/device.h"

#include <cmath>
#include <cstdint>
#include <iostream>
#include <limits>
#include <string>
#include <vector>

using namespace infernix;
using namespace infernix::test;

namespace {

bool oracle(const std::vector<float>& logits, std::int32_t physical_rows, std::int32_t columns,
            std::int32_t valid_rows) {
    for (std::int32_t c = 0; c < columns; ++c) {
        bool finite = false;
        for (std::int32_t r = 0; r < valid_rows; ++r) {
            const float v = logits[static_cast<std::size_t>(c) * physical_rows + r];
            if (std::isnan(v) || v == std::numeric_limits<float>::infinity()) { return true; }
            finite = finite || std::isfinite(v);
        }
        if (!finite) { return true; }
    }
    return false;
}

int run(const std::string& label, std::vector<float> logits, std::int32_t physical_rows, std::int32_t columns,
        std::int32_t valid_rows, std::int32_t initial = 0) {
    float* device_logits        = nullptr;
    std::int32_t* device_flag   = nullptr;
    CUDA_CHECK(cudaMalloc(&device_logits, logits.size() * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&device_flag, sizeof(std::int32_t)));
    CUDA_CHECK(cudaMemcpy(device_logits, logits.data(), logits.size() * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(device_flag, &initial, sizeof(initial), cudaMemcpyHostToDevice));
    const Tensor tensor(device_logits, DType::FP32, {physical_rows, columns});
    ops::flag_invalid_logit_columns(tensor, valid_rows, device_flag, nullptr);
    std::int32_t flag = -1;
    CUDA_CHECK(cudaMemcpy(&flag, device_flag, sizeof(flag), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaFree(device_logits));
    CUDA_CHECK(cudaFree(device_flag));
    const std::int32_t expected = initial != 0 || oracle(logits, physical_rows, columns, valid_rows) ? 1 : 0;
    if (flag != expected) {
        std::cerr << "FAIL " << label << ": flag " << flag << ", expected " << expected << "\n";
        return 1;
    }
    return 0;
}

} // namespace

INFERNIX_OP_TEST(logits_validity) {
    if (cuda_unavailable()) {
        std::cout << "SKIP: no usable CUDA device\n";
        return 77;
    }
    const float nan  = std::numeric_limits<float>::quiet_NaN();
    const float inf  = std::numeric_limits<float>::infinity();
    int failures     = 0;
    // The Inkling scoring head's shape (200,064 physical rows) and a small one; 1 to 17 columns.
    for (const std::int32_t rows : {7, 200064}) {
        const std::int32_t valid = rows == 7 ? 5 : 200058;
        for (const std::int32_t columns : {1, 3, 17}) {
            std::vector<float> base(static_cast<std::size_t>(rows) * columns);
            for (std::size_t i = 0; i < base.size(); ++i) { base[i] = static_cast<float>(i % 97) * 0.25F - 9.0F; }
            const std::string shape = std::to_string(rows) + "x" + std::to_string(columns);
            failures += run(shape + " finite", base, rows, columns, valid);
            const std::size_t last  = static_cast<std::size_t>(columns - 1) * rows;
            for (const auto& [name, value] : {std::pair<const char*, float>{"nan", nan}, {"+inf", inf}}) {
                auto bad                     = base;
                bad[last + valid - 1]        = value; // the last valid row of the last column
                failures += run(shape + " " + name, bad, rows, columns, valid);
                auto padding                 = base;
                padding[last + valid]        = value; // a padding row: not counted
                if (valid < rows) { failures += run(shape + " padding " + name, padding, rows, columns, valid); }
            }
            auto masked = base; // one -inf entry is a masked token, fine
            masked[last] = -inf;
            failures += run(shape + " one -inf", masked, rows, columns, valid);
            auto empty = base; // every valid entry -inf: no distribution
            for (std::int32_t r = 0; r < valid; ++r) { empty[last + r] = -inf; }
            failures += run(shape + " all -inf", empty, rows, columns, valid);
            failures += run(shape + " flag kept", base, rows, columns, valid, 1);
        }
    }
    std::cout << (failures == 0 ? "logits_validity: ok\n" : "logits_validity: FAILED\n");
    return failures == 0 ? 0 : 1;
}
