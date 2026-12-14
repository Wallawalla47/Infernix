#include "infernix/ops/rows.h"
#include "core/dtype.h"
#include "ops/op_family.h"
#include "ops/op_tester.h"

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <string>
#include <vector>

using namespace infernix;
using namespace infernix::test;

namespace {

std::vector<std::uint16_t> bit_pattern(std::size_t count, std::uint32_t seed) {
    std::vector<std::uint16_t> values(count);
    std::uint32_t state = seed;
    for (std::size_t i = 0; i < count; ++i) {
        state     = state * 1664525u + 1013904223u;
        values[i] = static_cast<std::uint16_t>((state >> 16) ^ static_cast<std::uint32_t>(i));
    }
    return values;
}

// split_rows of a [sum(widths), T] matrix into outputs of `widths` rows, each placed `shift`
// elements into its buffer (a nonzero shift misaligns the outputs: the element-wise route).
int split_case(const std::vector<std::int32_t>& widths, std::int32_t tokens, std::int32_t shift) {
    std::int32_t rows = 0;
    for (const auto w : widths) { rows += w; }
    const auto input = bit_pattern(static_cast<std::size_t>(rows) * tokens, 0x2468'1357u + rows + tokens);
    GuardedDeviceBuffer device_input(input.size() * sizeof(std::uint16_t));
    device_input.copy_from_host(input.data(), input.size() * sizeof(std::uint16_t));
    std::vector<GuardedDeviceBuffer> device_outputs;
    device_outputs.reserve(widths.size());
    std::vector<Tensor> tensors;
    tensors.reserve(widths.size());
    for (const auto w : widths) {
        device_outputs.emplace_back((static_cast<std::size_t>(w) * tokens + shift) * sizeof(std::uint16_t));
        device_outputs.back().fill(0xcd);
        tensors.push_back(Tensor(static_cast<std::uint16_t*>(device_outputs.back().data()) + shift, DType::BF16,
                                 {w, tokens}));
    }
    std::vector<Tensor*> outputs;
    for (auto& t : tensors) { outputs.push_back(&t); }
    ops::split_rows(Tensor(device_input.data(), DType::BF16, {rows, tokens}), outputs, nullptr);
    cuda_synchronize();

    std::string label = "split_rows T=" + std::to_string(tokens) + " shift=" + std::to_string(shift) + " widths";
    for (const auto w : widths) { label += " " + std::to_string(w); }
    int failures    = 0;
    std::int32_t at = 0;
    for (std::size_t i = 0; i < widths.size(); ++i) {
        const std::int32_t w = widths[i];
        std::vector<std::uint16_t> expected(static_cast<std::size_t>(w) * tokens + shift, 0xcdcd);
        for (std::int32_t t = 0; t < tokens; ++t) {
            for (std::int32_t r = 0; r < w; ++r) {
                expected[static_cast<std::size_t>(shift) + static_cast<std::size_t>(t) * w + r] =
                    input[static_cast<std::size_t>(t) * rows + at + r];
            }
        }
        at += w;
        const std::string part = label + " output " + std::to_string(i);
        failures += verify_exact(part.c_str(), from_device<std::uint16_t>(device_outputs[i].data(), expected.size()),
                                 expected);
        failures += device_outputs[i].verify_guards(part.c_str());
    }
    failures += verify_exact((label + " preserves input").c_str(),
                             from_device<std::uint16_t>(device_input.data(), input.size()), input);
    failures += device_input.verify_guards((label + " input").c_str());
    return failures;
}

// gather_listed_columns (candidates RX-105) of an [rows, T] matrix of `element_bytes`-byte words (bit patterns: the copy
// is exact whatever they encode) into [rows, N], the output placed `shift` elements into its buffer (a nonzero shift
// misaligns it: the element-wise route). Every output word against the host copy, and the guards around the output.
int listed_case(DType dtype, std::int32_t rows, std::int32_t tokens, const std::vector<std::int32_t>& columns,
                std::int32_t shift) {
    const std::size_t element = dtype_size(dtype);
    const std::string label   = std::string("gather_listed_columns ") + (dtype == DType::FP32 ? "fp32" : "bf16") + " " +
                              std::to_string(rows) + "x" + std::to_string(tokens) + " n=" + std::to_string(columns.size()) +
                              " shift=" + std::to_string(shift);
    const std::size_t words_in = static_cast<std::size_t>(rows) * tokens * element / 2;
    const auto input           = bit_pattern(words_in, 0x5EEDu + static_cast<std::uint32_t>(rows));
    GuardedDeviceBuffer device_input(words_in * 2);
    device_input.copy_from_host(input.data(), words_in * 2);
    const auto n                = static_cast<std::int32_t>(columns.size());
    const std::size_t out_bytes = static_cast<std::size_t>(rows) * n * element;
    GuardedDeviceBuffer device_output(out_bytes + static_cast<std::size_t>(shift) * element);
    device_output.fill(0xCD);
    const Tensor in(device_input.data(), dtype, {rows, tokens});
    Tensor out(static_cast<std::uint8_t*>(device_output.data()) + static_cast<std::size_t>(shift) * element, dtype, {rows, n});
    ops::gather_listed_columns(in, columns, out, nullptr);
    cuda_synchronize();
    std::vector<std::uint8_t> got(out_bytes);
    device_output.copy_to_host(got.data(), out_bytes, static_cast<std::size_t>(shift) * element);
    const auto* source       = reinterpret_cast<const std::uint8_t*>(input.data());
    const std::size_t column = static_cast<std::size_t>(rows) * element;
    int failures             = 0;
    for (std::int32_t i = 0; i < n && failures == 0; ++i) {
        if (std::memcmp(got.data() + static_cast<std::size_t>(i) * column,
                        source + static_cast<std::size_t>(columns[static_cast<std::size_t>(i)]) * column, column) != 0) {
            std::cerr << label << ": output column " << i << " is not input column " << columns[static_cast<std::size_t>(i)]
                      << '\n';
            ++failures;
        }
    }
    failures += device_output.verify_guards(label + " output");
    failures += device_input.verify_guards(label + " input");
    return failures;
}

} // namespace

INFERNIX_OP_TEST(rows) {
    if (cuda_unavailable()) {
        std::cout << "SKIP: no usable CUDA device\n";
        return 77;
    }
    int failures = 0;
    // Qwen4's QSA projection split (q, gate, k, v, index q, index k) and GDN qkv/z split, at a
    // decode width, a verification width and a prefill chunk; the 16-byte route.
    for (const std::int32_t tokens : {1, 5, 4096}) {
        failures += split_case({6144, 6144, 512, 512, 512, 128}, tokens, 0);
        failures += split_case({8192, 4096}, tokens, 0);
    }
    // The element-wise route: a boundary off the eight-row grid, an odd total, misaligned outputs.
    failures += split_case({12, 20, 8}, 33, 0);
    failures += split_case({7, 9}, 17, 0);
    failures += split_case({64, 64}, 9, 1);
    failures += split_case({5}, 3, 0);
    // Calls wider than a grid's 65,535 rows (core/grid_rows.h), on both routes.
    failures += split_case({8, 16}, 70000, 0);
    failures += split_case({7, 9}, 70000, 0);
    std::cout << (failures ? "FAIL" : "OK") << " split_rows\n";
    // gather_listed_columns: a tree's 15 nodes from 2 x 8 columns (repeats, out of order) and 32 nodes from 3 x 16 at
    // the vocabulary's 248,320 rows, both types (the 16-byte route); one and two columns; the element-wise routes (an
    // odd BF16 row count, a misaligned output).
    const std::vector<std::int32_t> tree15{0, 1, 2, 3, 4, 5, 6, 7, 9, 10, 11, 12, 13, 14, 15};
    std::vector<std::int32_t> tree32;
    for (std::int32_t i = 0; i < 32; ++i) { tree32.push_back((i * 7) % 48); }
    for (const DType dtype : {DType::FP32, DType::BF16}) {
        failures += listed_case(dtype, 248320, 16, tree15, 0);
        failures += listed_case(dtype, 248320, 48, tree32, 0);
        failures += listed_case(dtype, 248320, 16, {15, 0, 15, 3}, 0);
        failures += listed_case(dtype, 4096, 3, {2}, 0);
        failures += listed_case(dtype, 1000, 5, {4, 4}, 1);
    }
    failures += listed_case(DType::BF16, 1001, 4, {3, 1, 0}, 0);
    std::cout << (failures ? "FAIL" : "OK") << " split_rows, gather_listed_columns\n";
    return failures ? 1 : 0;
}
