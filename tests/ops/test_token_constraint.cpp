#include "infernix/ops/token_constraint.h"
#include "ops/op_family.h"
#include "ops/op_tester.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

using namespace infernix;
using namespace infernix::test;

namespace {

constexpr ReductionCriterion kRecordCriterion{
    /*relative_l2=*/2.0e-5,
    /*gross_absolute=*/2.0e-5,
    /*gross_relative_to_max_reference=*/0.0,
};

// Log-probabilities: the FP32 full-vocabulary log-sum-exp is good to about 1e-6 nat.
constexpr ReductionCriterion kObservedCriterion{
    /*relative_l2=*/1.0e-6,
    /*gross_absolute=*/2.0e-5,
    /*gross_relative_to_max_reference=*/0.0,
};

constexpr std::int32_t kChoices = ops::kTokenConstraintChoices;
constexpr std::int32_t kRecord  = ops::kTokenConstraintRecord;
constexpr std::int32_t kObserve = ops::kTokenObserveTokens;
constexpr std::int32_t kObserved = ops::kTokenObserveRecord;
const std::uint16_t kNegativeInfinity = 0xff80;

std::vector<std::uint16_t> random_logits(std::int32_t physical_rows, std::int32_t valid_rows,
                                         std::int32_t columns, std::uint32_t seed) {
    std::vector<std::uint16_t> logits(static_cast<std::size_t>(physical_rows) * columns);
    for (std::int32_t column = 0; column < columns; ++column) {
        for (std::int32_t row = 0; row < physical_rows; ++row) {
            const std::uint32_t mixed = static_cast<std::uint32_t>(row) * 1664525u +
                                        static_cast<std::uint32_t>(column + seed) * 1013904223u;
            const float value =
                row < valid_rows ? -24.0f + static_cast<float>(mixed % 6144u) * (1.0f / 128.0f)
                                 : 96.0f;
            logits[static_cast<std::size_t>(column) * physical_rows + row] = f32_to_bf16(value);
        }
    }
    return logits;
}

struct Expected {
    std::vector<std::uint16_t> logits;
    std::vector<double> records;
    std::vector<std::int32_t> argmax;
    // NaN where the Op leaves the observation untouched.
    std::vector<double> observed;
};

// Independent FP64 evaluation of the contract from the represented BF16 inputs.
Expected oracle(const std::vector<std::uint16_t>& logits, std::int32_t physical_rows,
                std::int32_t valid_rows, const std::vector<std::int32_t>& descriptors,
                const std::vector<std::int32_t>& choices, const std::vector<std::int32_t>& counts,
                const std::vector<std::int32_t>& observe, std::int32_t untouched_argmax,
                double untouched_record) {
    Expected expected{logits,
                      std::vector<double>(descriptors.size() * kRecord, untouched_record),
                      std::vector<std::int32_t>(descriptors.size(), untouched_argmax),
                      std::vector<double>(descriptors.size() * kObserved,
                                          std::numeric_limits<double>::quiet_NaN())};
    for (std::size_t column = 0; column < descriptors.size(); ++column) {
        const std::int32_t descriptor = descriptors[column];
        if (descriptor == -1) { continue; }
        std::vector<std::int32_t> permitted;
        if (descriptor >= 0) {
            if (descriptor >= static_cast<std::int32_t>(counts.size())) { continue; }
            for (std::int32_t i = 0; i < counts[descriptor]; ++i) {
                permitted.push_back(choices[descriptor * kChoices + i]);
            }
        } else {
            permitted.push_back(-(descriptor + 2));
        }
        auto sorted = permitted;
        std::sort(sorted.begin(), sorted.end());
        if (std::adjacent_find(sorted.begin(), sorted.end()) != sorted.end()) { continue; }
        // A set naming a token outside the valid rows leaves its column untouched.
        if (std::any_of(permitted.begin(), permitted.end(),
                        [&](std::int32_t token) { return token < 0 || token >= valid_rows; })) {
            continue;
        }
        const std::size_t base = column * static_cast<std::size_t>(physical_rows);
        const auto value       = [&](std::int32_t row) {
            return static_cast<double>(bf16_to_f32(logits[base + row]));
        };
        double full = 0.0;
        double top  = -std::numeric_limits<double>::infinity();
        for (std::int32_t row = 0; row < valid_rows; ++row) { top = std::max(top, value(row)); }
        for (std::int32_t row = 0; row < valid_rows; ++row) { full += std::exp(value(row) - top); }
        double restricted = 0.0;
        std::int32_t best = permitted.front();
        for (const std::int32_t token : permitted) {
            restricted += std::exp(value(token) - top);
            if (value(token) > value(best) || (value(token) == value(best) && token < best)) {
                best = token;
            }
        }
        for (std::int32_t i = 0; i < kChoices; ++i) {
            expected.records[column * kRecord + i] =
                i < static_cast<std::int32_t>(permitted.size())
                    ? std::exp(value(permitted[i]) - top) / restricted
                    : 0.0;
        }
        expected.records[column * kRecord + kChoices] = restricted / full;
        // The log of the mass, in the log domain about the permitted set's own maximum: finite however small the
        // mass (an FP64 quotient underflows too, below about e^-745).
        double permitted_top = -std::numeric_limits<double>::infinity();
        for (const std::int32_t token : permitted) { permitted_top = std::max(permitted_top, value(token)); }
        double permitted_sum = 0.0;
        for (const std::int32_t token : permitted) { permitted_sum += std::exp(value(token) - permitted_top); }
        expected.records[column * kRecord + kChoices + 1] =
            std::min(0.0, permitted_top + std::log(permitted_sum) - (top + std::log(full)));
        expected.argmax[column]                       = best;
        if (!observe.empty()) {
            const double log_full = top + std::log(full);
            for (std::int32_t i = 0; i < kObserve; ++i) {
                const std::int32_t token = observe[column * kObserve + i];
                if (token >= 0 && token < valid_rows) {
                    expected.observed[column * kObserved + i] = value(token) - log_full;
                }
            }
            expected.observed[column * kObserved + kObserve] = top - log_full;
        }
        for (std::int32_t row = 0; row < valid_rows; ++row) {
            if (std::find(permitted.begin(), permitted.end(), row) == permitted.end()) {
                expected.logits[base + row] = kNegativeInfinity;
            }
        }
    }
    return expected;
}

int run_case(const std::string& label, std::int32_t physical_rows, std::int32_t valid_rows,
             const std::vector<std::uint16_t>& logits, const std::vector<std::int32_t>& descriptors,
             const std::vector<std::int32_t>& choices, const std::vector<std::int32_t>& counts,
             bool with_argmax, const std::vector<std::int32_t>& observe = {}) {
    const auto columns = static_cast<std::int32_t>(descriptors.size());
    const auto sets    = static_cast<std::int32_t>(counts.size());
    // Unwritten outputs keep the 0xcd fill: argmax 0xcdcdcdcd, records the float of that pattern.
    constexpr std::int32_t kFilledI32 = static_cast<std::int32_t>(0xcdcdcdcdu);
    const float filled_f32            = [] {
        float value         = 0.0f;
        const std::uint32_t bits = 0xcdcdcdcdu;
        static_assert(sizeof(value) == sizeof(bits));
        std::memcpy(&value, &bits, sizeof(value));
        return value;
    }();
    const Expected expected = oracle(logits, physical_rows, valid_rows, descriptors, choices,
                                     counts, observe, kFilledI32, static_cast<double>(filled_f32));
    const bool observing = !observe.empty();

    GuardedDeviceBuffer device_logits(logits.size() * sizeof(std::uint16_t));
    GuardedDeviceBuffer device_descriptors(descriptors.size() * sizeof(std::int32_t));
    GuardedDeviceBuffer device_choices(choices.size() * sizeof(std::int32_t));
    GuardedDeviceBuffer device_counts(counts.size() * sizeof(std::int32_t));
    GuardedDeviceBuffer device_argmax(descriptors.size() * sizeof(std::int32_t));
    GuardedDeviceBuffer device_records(descriptors.size() * kRecord * sizeof(float));
    GuardedDeviceBuffer device_observe(descriptors.size() * kObserve * sizeof(std::int32_t));
    GuardedDeviceBuffer device_observed(descriptors.size() * kObserved * sizeof(float));
    if (observing) { device_observe.copy_from_host(observe.data(), device_observe.bytes()); }
    device_observed.fill(0xcd);
    device_logits.copy_from_host(logits.data(), device_logits.bytes());
    device_descriptors.copy_from_host(descriptors.data(), device_descriptors.bytes());
    device_choices.copy_from_host(choices.data(), device_choices.bytes());
    device_counts.copy_from_host(counts.data(), device_counts.bytes());
    device_argmax.fill(0xcd);
    device_records.fill(0xcd);

    Tensor logits_tensor(device_logits.data(), DType::BF16, {physical_rows, columns});
    Tensor descriptor_tensor(device_descriptors.data(), DType::I32, {columns});
    Tensor choice_tensor(device_choices.data(), DType::I32, {kChoices, sets});
    Tensor count_tensor(device_counts.data(), DType::I32, {sets});
    Tensor argmax_tensor(device_argmax.data(), DType::I32, {columns});
    Tensor record_tensor(device_records.data(), DType::FP32, {kRecord, columns});
    Tensor observe_tensor(device_observe.data(), DType::I32, {kObserve, columns});
    Tensor observed_tensor(device_observed.data(), DType::FP32, {kObserved, columns});
    ops::constrain_logits(logits_tensor, with_argmax ? &argmax_tensor : nullptr, descriptor_tensor,
                          choice_tensor, count_tensor, valid_rows, record_tensor,
                          observing ? &observe_tensor : nullptr,
                          observing ? &observed_tensor : nullptr, nullptr);
    cuda_synchronize();

    const auto records = from_device<float>(device_records.data(), expected.records.size());
    std::vector<double> constrained_records;
    std::vector<double> constrained_expected;
    std::vector<double> log_masses;
    std::vector<double> log_masses_expected;
    std::vector<std::uint32_t> untouched_bits;
    for (std::size_t column = 0; column < descriptors.size(); ++column) {
        for (std::int32_t i = 0; i < kRecord; ++i) {
            const std::size_t index = column * kRecord + static_cast<std::size_t>(i);
            if (expected.argmax[column] == kFilledI32) {
                std::uint32_t bits = 0;
                std::memcpy(&bits, &records[index], sizeof(bits));
                untouched_bits.push_back(bits);
            } else if (i == kChoices + 1) {
                log_masses.push_back(records[index]);
                log_masses_expected.push_back(expected.records[index]);
            } else {
                constrained_records.push_back(records[index]);
                constrained_expected.push_back(expected.records[index]);
            }
        }
    }
    int failures = 0;
    if (!constrained_records.empty()) {
        failures += verify_reduction(label + " records", constrained_records, constrained_expected,
                                     kRecordCriterion);
    }
    // The log of the mass is a log-probability: the observations' criterion (DR-329).
    if (!log_masses.empty()) {
        failures += verify_reduction(label + " log masses", log_masses, log_masses_expected,
                                     kObservedCriterion);
    }
    failures += verify_exact((label + " leaves unconstrained records").c_str(), untouched_bits,
                             std::vector<std::uint32_t>(untouched_bits.size(), 0xcdcdcdcdu));
    failures += verify_exact((label + " masked logits").c_str(),
                             from_device<std::uint16_t>(device_logits.data(), logits.size()),
                             expected.logits);
    if (with_argmax) {
        failures += verify_exact((label + " argmax").c_str(),
                                 from_device<std::int32_t>(device_argmax.data(), descriptors.size()),
                                 expected.argmax);
    }
    failures += verify_exact((label + " preserves descriptors").c_str(),
                             from_device<std::int32_t>(device_descriptors.data(), descriptors.size()),
                             descriptors);
    // Observations: written exactly where the oracle defines them, the 0xcd fill elsewhere.
    const auto observed = from_device<float>(device_observed.data(), expected.observed.size());
    std::vector<double> observed_values;
    std::vector<double> observed_expected;
    std::vector<std::uint32_t> unobserved_bits;
    for (std::size_t index = 0; index < observed.size(); ++index) {
        if (std::isnan(expected.observed[index])) {
            std::uint32_t bits = 0;
            std::memcpy(&bits, &observed[index], sizeof(bits));
            unobserved_bits.push_back(bits);
        } else {
            observed_values.push_back(observed[index]);
            observed_expected.push_back(expected.observed[index]);
        }
    }
    if (!observed_values.empty()) {
        failures += verify_reduction(label + " observed log-probabilities", observed_values,
                                     observed_expected, kObservedCriterion);
    }
    failures += verify_exact((label + " leaves unobserved entries").c_str(), unobserved_bits,
                             std::vector<std::uint32_t>(unobserved_bits.size(), 0xcdcdcdcdu));
    failures += device_logits.verify_guards(label + " logits guards");
    failures += device_argmax.verify_guards(label + " argmax guards");
    failures += device_records.verify_guards(label + " record guards");
    failures += device_observed.verify_guards(label + " observed guards");
    return failures;
}

// Observe lists for `columns` columns: column c names `count(c)` tokens spread over the valid rows
// (including row 0 and the last valid row), then -1; `stray` (if not -1) replaces one entry.
std::vector<std::int32_t> observe_lists(std::int32_t columns, std::int32_t valid_rows,
                                        std::int32_t stray) {
    std::vector<std::int32_t> observe(static_cast<std::size_t>(columns) * kObserve, -1);
    for (std::int32_t column = 0; column < columns; ++column) {
        const std::int32_t count = column % 3 == 0 ? kObserve : (column % 3 == 1 ? 1 : 17);
        for (std::int32_t i = 0; i < count; ++i) {
            const std::int64_t spread = static_cast<std::int64_t>(i) * (valid_rows - 1) /
                                        std::max(1, kObserve - 1);
            observe[column * kObserve + i] =
                i == count - 1 && count > 1 ? valid_rows - 1 : static_cast<std::int32_t>(spread);
        }
    }
    if (stray != -1) { observe[kObserve + 3] = stray; }
    return observe;
}

template <class Function>
int expect_invalid(const char* label, Function&& function) {
    try {
        function();
    } catch (const std::invalid_argument&) { return 0; } catch (const std::exception& error) {
        std::cerr << label << ": expected invalid_argument, got " << error.what() << '\n';
        return 1;
    }
    std::cerr << label << ": expected invalid_argument\n";
    return 1;
}

int run_validation_cases() {
    DeviceBuffer logits_data(8 * 3 * sizeof(std::uint16_t));
    DeviceBuffer descriptor_data(3 * sizeof(std::int32_t));
    DeviceBuffer choice_data(kChoices * 2 * sizeof(std::int32_t));
    DeviceBuffer count_data(2 * sizeof(std::int32_t));
    DeviceBuffer record_data(kRecord * 3 * sizeof(float));
    Tensor logits(logits_data.p, DType::BF16, {8, 3});
    Tensor descriptors(descriptor_data.p, DType::I32, {3});
    Tensor choices(choice_data.p, DType::I32, {kChoices, 2});
    Tensor counts(count_data.p, DType::I32, {2});
    Tensor records(record_data.p, DType::FP32, {kRecord, 3});

    int failures = 0;
    failures += expect_invalid("constrain_logits rejects valid_rows=0", [&] {
        ops::constrain_logits(logits, nullptr, descriptors, choices, counts, 0, records,
                              nullptr, nullptr, nullptr);
    });
    failures += expect_invalid("constrain_logits rejects a descriptor count mismatch", [&] {
        Tensor wrong(descriptor_data.p, DType::I32, {2});
        ops::constrain_logits(logits, nullptr, wrong, choices, counts, 8, records,
                              nullptr, nullptr, nullptr);
    });
    failures += expect_invalid("constrain_logits rejects a choice table of the wrong width", [&] {
        Tensor wrong(choice_data.p, DType::I32, {kChoices - 1, 2});
        ops::constrain_logits(logits, nullptr, descriptors, wrong, counts, 8, records,
                              nullptr, nullptr, nullptr);
    });
    failures += expect_invalid("constrain_logits rejects a short record", [&] {
        Tensor wrong(record_data.p, DType::FP32, {kChoices, 3});
        ops::constrain_logits(logits, nullptr, descriptors, choices, counts, 8, wrong,
                              nullptr, nullptr, nullptr);
    });
    failures += expect_invalid("constrain_logits rejects one descriptor for two outputs", [&] {
        ops::constrain_logits(records, nullptr, descriptors, choices, counts, 8, records, nullptr, nullptr, nullptr);
    });
    failures += expect_invalid("constrain_logits rejects overlapping output slices", [&] {
        Tensor slice(static_cast<float*>(record_data.p) + 1, DType::FP32, {kRecord, 3});
        ops::constrain_logits(records, nullptr, descriptors, choices, counts, 8, slice, nullptr, nullptr, nullptr);
    });
    failures += expect_invalid("constrain_logits rejects records aliasing logits", [&] {
        Tensor alias(logits_data.p, DType::FP32, {kRecord, 3});
        ops::constrain_logits(logits, nullptr, descriptors, choices, counts, 8, alias,
                              nullptr, nullptr, nullptr);
    });
    DeviceBuffer observe_data(kObserve * 3 * sizeof(std::int32_t));
    DeviceBuffer observed_data(kObserved * 3 * sizeof(float));
    Tensor observe(observe_data.p, DType::I32, {kObserve, 3});
    Tensor observed(observed_data.p, DType::FP32, {kObserved, 3});
    failures += expect_invalid("constrain_logits rejects observe without observed", [&] {
        ops::constrain_logits(logits, nullptr, descriptors, choices, counts, 8, records, &observe,
                              nullptr, nullptr);
    });
    failures += expect_invalid("constrain_logits rejects a short observation record", [&] {
        Tensor wrong(observed_data.p, DType::FP32, {kObserve, 3});
        ops::constrain_logits(logits, nullptr, descriptors, choices, counts, 8, records, &observe,
                              &wrong, nullptr);
    });
    failures += expect_invalid("constrain_logits rejects observed aliasing records", [&] {
        Tensor alias(record_data.p, DType::FP32, {kObserved, 3});
        ops::constrain_logits(logits, nullptr, descriptors, choices, counts, 8, records, &observe,
                              &alias, nullptr);
    });
    return failures;
}

} // namespace

INFERNIX_OP_TEST(token_constraint) {
    if (cuda_unavailable()) {
        std::cout << "SKIP: no usable CUDA device\n";
        return 77;
    }

    // Set 0: ten "digits"; set 1: digits plus three structural tokens; set 2: one distinct id.
    std::vector<std::int32_t> choices(3 * kChoices, 0);
    std::vector<std::int32_t> counts{10, 13, 1};
    for (std::int32_t i = 0; i < 10; ++i) { choices[0 * kChoices + i] = 15 + i; }
    for (std::int32_t i = 0; i < 10; ++i) { choices[1 * kChoices + i] = 15 + i; }
    choices[1 * kChoices + 10] = 13;
    choices[1 * kChoices + 11] = 92;
    choices[1 * kChoices + 12] = 248000;
    choices[2 * kChoices]      = 7;

    int failures = 0;
    {
        std::vector<std::int32_t> ids(kChoices);
        for (int i = 0; i < kChoices; ++i) { ids[i] = i; }
        for (float offset : {1073741824.0F, -1073741824.0F}) {
            failures += run_case("large offset", 8, 4, std::vector<std::uint16_t>(8, f32_to_bf16(offset)),
                                 {0}, ids, {2}, true);
            DeviceBuffer x(8 * sizeof(float)), desc(sizeof(int)), table(kChoices * sizeof(int)), size(sizeof(int)),
                         record(kRecord * sizeof(float));
            const int index = 0, count = 2;
            x.copy_from_host(std::vector<float>(8, offset).data(), 8 * sizeof(float));
            desc.copy_from_host(&index, sizeof(int));
            table.copy_from_host(ids.data(), kChoices * sizeof(int));
            size.copy_from_host(&count, sizeof(int));
            Tensor logits(x.p, DType::FP32, {8}), receipt(record.p, DType::FP32, {kRecord});
            ops::constrain_logits(logits, nullptr, Tensor(desc.p, DType::I32, {1}), Tensor(table.p, DType::I32, {kChoices}),
                                  Tensor(size.p, DType::I32, {1}), 4, receipt, nullptr, nullptr, nullptr);
            const auto got = from_device<float>(record.p, kRecord);
            if (std::abs(got[kChoices] - 0.5F) > 1e-6F || std::abs(got[kChoices + 1] + std::log(2.0)) > 1e-6) {
                std::cerr << "offset changed constrained mass\n";
                ++failures;
            }
        }
        ids.back() = ids.front();
        failures += run_case("duplicate last token", 19, 18, random_logits(19, 18, 2, 8), {0, -3}, ids,
                             {kChoices}, true, std::vector<std::int32_t>(2 * kObserve, 0));
    }
    // Production vocabulary: unconstrained, both sets, forced and an untouched invalid set index.
    const std::vector<std::int32_t> mixed{-1, 0, 1, -2 - 92, 0, -1, 3, 2};
    failures += run_case("constrain_logits full vocabulary", 248320, 248077,
                         random_logits(248320, 248077, 8, 1), mixed, choices, counts, true);
    failures += run_case("constrain_logits without argmax", 248320, 248077,
                         random_logits(248320, 248077, 8, 5), mixed, choices, counts, false);
    // Equal logits: the smallest permitted id wins, and the set is uniform.
    std::vector<std::uint16_t> flat(523 * 4, f32_to_bf16(2.5f));
    const std::vector<std::int32_t> small_choices = [] {
        std::vector<std::int32_t> table(kChoices, 0);
        const std::int32_t ids[] = {400, 31, 202, 7};
        std::copy(std::begin(ids), std::end(ids), table.begin());
        return table;
    }();
    failures += run_case("constrain_logits ties go to the smallest id", 523, 509, flat,
                         {0, -1, 0, -2 - 508}, small_choices, {4}, true);
    // Every column unconstrained: nothing is written.
    failures += run_case("constrain_logits all unconstrained", 523, 509, random_logits(523, 509, 5, 9),
                         {-1, -1, -1, -1, -1}, small_choices, {4}, true);
    // A forced token outside the valid rows and a set naming one are left untouched.
    std::vector<std::int32_t> bad_choices = small_choices;
    bad_choices[1]                        = 515;
    failures += run_case("constrain_logits ignores tokens beyond the valid rows", 523, 509,
                         random_logits(523, 509, 3, 3), {-2 - 515, 0, -1}, bad_choices, {4}, true);
    // Observations at the production vocabulary: full, single and partial lists, on constrained
    // columns only, one entry beyond the valid rows (left untouched).
    failures += run_case("constrain_logits observes a full vocabulary", 248320, 248077,
                         random_logits(248320, 248077, 8, 11), mixed, choices, counts, true,
                         observe_lists(8, 248077, 248100));
    // Equal logits: every observed token and the maximum share one log-probability, -log(V).
    failures += run_case("constrain_logits observes equal logits", 523, 509, flat, {0, -1, 0, -2 - 508},
                         small_choices, {4}, true, observe_lists(4, 509, -1));
    // DR-329: a forced token about e^-136 of the distribution. Its mass underflows FP32 to 0; its log stays exact.
    {
        std::vector<std::uint16_t> improbable = random_logits(523, 509, 2, 13);
        improbable[100]                       = f32_to_bf16(-100.0f);
        failures += run_case("constrain_logits keeps an underflowing mass's log", 523, 509, improbable,
                             {-2 - 100, -1}, small_choices, {4}, true);
    }
    failures += run_validation_cases();
    if (failures == 0) { std::cout << "constrain_logits tests passed\n"; }
    return failures == 0 ? 0 : 1;
}
