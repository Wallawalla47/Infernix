// ops::readout_logits against an independent FP64 evaluation of its contract on represented FP32 logits: the
// log-probability of the largest logit, its lowest row and the requested rows' log-probabilities.
// Cases: random rows, near ties and ties across tile boundaries, flat tails, softcap extremes, padding rows past the
// valid rows, tile-boundary vocabularies, mixed counts (0, 2, 256, skipped), out-of-range ids, tiny answer mass and
// near-certain rows (the top log-probability's relative accuracy), and column invariance: a column's record is the same
// bits alone, beside other columns, with another id count, and on a repeated call.
#include "infernix/ops/readout_logits.h"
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

// Log-probabilities: the FP32 result rounds an FP64 value (half an ulp, 1.9e-6 at 60) and the tiles' FP32 sums add
// about 1e-7.
constexpr ReductionCriterion kLogprob{
    /*relative_l2=*/1.0e-6,
    /*gross_absolute=*/6.0e-6,
    /*gross_relative_to_max_reference=*/0.0,
};
// A near-certain row's top log-probability is a tiny number (-log1p of the others' mass): it keeps its relative accuracy.
constexpr ReductionCriterion kCertain{
    /*relative_l2=*/1.0e-5,
    /*gross_absolute=*/1.0e-9,
    /*gross_relative_to_max_reference=*/0.0,
};

constexpr std::int32_t kVocabulary = 200058; // Inkling 2's public tokens (97 full tiles and a partial one)
constexpr std::int32_t kRecord     = ops::kReadoutRecord;
constexpr std::int32_t kIds        = ops::kReadoutIds;
constexpr float kPad               = 1000.0f; // physical rows past the valid rows
constexpr std::uint32_t kFilled    = 0xcdcdcdcdu;

std::uint32_t mix(std::uint32_t x) {
    x ^= x >> 16;
    x *= 0x7feb352du;
    x ^= x >> 15;
    x *= 0x846ca68bu;
    x ^= x >> 16;
    return x;
}

std::vector<float> uniform_row(std::int32_t rows, std::uint32_t seed, float lo, float hi) {
    std::vector<float> row(static_cast<std::size_t>(rows));
    for (std::int32_t i = 0; i < rows; ++i) {
        const float unit = static_cast<float>(mix(seed * 2654435761u + static_cast<std::uint32_t>(i)) >> 8) * (1.0f / 16777216.0f);
        row[static_cast<std::size_t>(i)] = lo + (hi - lo) * unit;
    }
    return row;
}

struct Column {
    std::vector<float> row;
    std::int32_t count = 0; // -1: skipped
    std::vector<std::int32_t> ids;
    bool certain = false; // the top log-probability is checked for relative accuracy
};

Column make(std::vector<float> row, std::vector<std::int32_t> ids, bool certain = false) {
    Column c;
    c.row   = std::move(row);
    c.count = static_cast<std::int32_t>(ids.size());
    c.ids   = std::move(ids);
    c.certain = certain;
    return c;
}

std::vector<std::int32_t> spread(std::int32_t count, std::int32_t rows, std::int32_t stride, std::int32_t offset) {
    std::vector<std::int32_t> ids;
    for (std::int32_t i = 0; i < count; ++i) { ids.push_back((offset + i * stride) % rows); }
    return ids;
}

struct Truth {
    double maximum = 0.0, log_tail = 0.0;
    std::int32_t top = 0;
};

// Naive FP64: the largest value, its lowest row, and log1p of every other row's exp(l - maximum).
Truth oracle(const std::vector<float>& row) {
    Truth t;
    t.maximum = -std::numeric_limits<double>::infinity();
    for (std::size_t r = 0; r < row.size(); ++r) {
        if (static_cast<double>(row[r]) > t.maximum) {
            t.maximum = row[r];
            t.top     = static_cast<std::int32_t>(r);
        }
    }
    double tail = 0.0;
    for (std::size_t r = 0; r < row.size(); ++r) {
        if (static_cast<std::int32_t>(r) != t.top) { tail += std::exp(static_cast<double>(row[r]) - t.maximum); }
    }
    t.log_tail = std::log1p(tail);
    return t;
}

// One call: C columns of `rows` valid rows (physical rows `physical`, the padding kPad). Returns the records.
std::vector<float> launch(const std::string& label, std::int32_t rows, std::int32_t physical,
                          const std::vector<const Column*>& columns, int& failures) {
    const auto C       = static_cast<std::int32_t>(columns.size());
    const std::int32_t tiles = ops::readout_tiles(rows);
    std::vector<float> logits(static_cast<std::size_t>(physical) * C, kPad);
    std::vector<std::int32_t> ids(static_cast<std::size_t>(kIds) * C, -7), counts(static_cast<std::size_t>(C));
    for (std::int32_t c = 0; c < C; ++c) {
        std::copy(columns[c]->row.begin(), columns[c]->row.end(), logits.begin() + static_cast<std::ptrdiff_t>(c) * physical);
        counts[c] = columns[c]->count;
        for (std::int32_t i = 0; i < columns[c]->count; ++i) { ids[static_cast<std::size_t>(c) * kIds + i] = columns[c]->ids[i]; }
    }
    GuardedDeviceBuffer d_logits(logits.size() * 4), d_ids(ids.size() * 4), d_counts(counts.size() * 4);
    GuardedDeviceBuffer d_work(static_cast<std::size_t>(ops::kReadoutTileWords) * tiles * C * 4);
    GuardedDeviceBuffer d_records(static_cast<std::size_t>(kRecord) * C * 4);
    d_logits.copy_from_host(logits.data(), d_logits.bytes());
    d_ids.copy_from_host(ids.data(), d_ids.bytes());
    d_counts.copy_from_host(counts.data(), d_counts.bytes());
    d_records.fill(0xcd);
    d_work.fill(0xee);
    const Tensor t_logits(d_logits.data(), DType::FP32, {physical, C});
    const Tensor t_ids(d_ids.data(), DType::I32, {kIds, C});
    const Tensor t_counts(d_counts.data(), DType::I32, {C});
    Tensor t_work(d_work.data(), DType::FP32, {ops::kReadoutTileWords * tiles, C});
    Tensor t_records(d_records.data(), DType::FP32, {kRecord, C});
    ops::readout_logits(t_logits, t_ids, t_counts, rows, t_work, t_records, nullptr);
    cuda_synchronize();
    failures += d_records.verify_guards(label + " records guards");
    failures += d_work.verify_guards(label + " workspace guards");
    failures += verify_exact((label + " preserves logits").c_str(), from_device<float>(d_logits.data(), logits.size()), logits);
    failures += verify_exact((label + " preserves ids").c_str(), from_device<std::int32_t>(d_ids.data(), ids.size()), ids);
    return from_device<float>(d_records.data(), static_cast<std::size_t>(kRecord) * C);
}

std::uint32_t bits(float v) {
    std::uint32_t b = 0;
    std::memcpy(&b, &v, sizeof(b));
    return b;
}

// The records against the oracle: tokens exactly, log-probabilities by criterion, untouched words exactly.
int check(const std::string& label, const std::vector<const Column*>& columns, const std::vector<float>& records) {
    int failures = 0;
    std::vector<double> got, want;
    std::vector<std::int32_t> got_top, want_top;
    std::vector<std::uint32_t> untouched;
    std::size_t nan_ids = 0, nan_expected = 0;
    for (std::size_t c = 0; c < columns.size(); ++c) {
        const float* record = records.data() + c * kRecord;
        const Column& col   = *columns[c];
        if (col.count < 0) {
            for (std::int32_t i = 0; i < kRecord; ++i) { untouched.push_back(bits(record[i])); }
            continue;
        }
        const Truth t = oracle(col.row);
        got_top.push_back(static_cast<std::int32_t>(record[1]));
        want_top.push_back(t.top);
        if (col.certain) {
            const std::vector<double> one{record[0]}, ref{-t.log_tail};
            failures += verify_reduction(label + " near-certain top log-probability", one, ref, kCertain);
        } else {
            got.push_back(record[0]);
            want.push_back(-t.log_tail);
        }
        const auto rows = static_cast<std::int32_t>(col.row.size());
        for (std::int32_t i = 0; i < col.count; ++i) {
            const std::int32_t id = col.ids[static_cast<std::size_t>(i)];
            if (id < 0 || id >= rows) {
                ++nan_expected;
                nan_ids += std::isnan(record[2 + i]) ? 1 : 0;
                continue;
            }
            got.push_back(record[2 + i]);
            want.push_back((static_cast<double>(col.row[static_cast<std::size_t>(id)]) - t.maximum) - t.log_tail);
        }
        for (std::int32_t i = 2 + col.count; i < kRecord; ++i) { untouched.push_back(bits(record[i])); }
    }
    if (!got.empty()) { failures += verify_reduction(label + " log-probabilities", got, want, kLogprob); }
    failures += verify_exact((label + " top tokens").c_str(), got_top, want_top);
    failures += verify_exact((label + " untouched words").c_str(), untouched,
                             std::vector<std::uint32_t>(untouched.size(), kFilled));
    if (nan_ids != nan_expected) {
        std::cerr << label << ": ids outside the valid rows must report NaN\n";
        ++failures;
    }
    return failures;
}

int run_case(const std::string& label, std::int32_t rows, const std::vector<const Column*>& columns) {
    int failures = 0;
    const std::vector<float> records = launch(label, rows, rows + 6, columns, failures);
    return failures + check(label, columns, records);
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
    DeviceBuffer logits_data(64 * 3 * 4), ids_data(kIds * 3 * 4), counts_data(3 * 4), work_data(4 * 3 * 4 + 8);
    DeviceBuffer records_data(kRecord * 3 * 4);
    const Tensor logits(logits_data.p, DType::FP32, {64, 3});
    const Tensor ids(ids_data.p, DType::I32, {kIds, 3});
    const Tensor counts(counts_data.p, DType::I32, {3});
    Tensor work(work_data.p, DType::FP32, {4, 3});
    Tensor records(records_data.p, DType::FP32, {kRecord, 3});
    int failures = 0;
    failures += expect_invalid("readout_logits rejects valid_rows=0", [&] {
        ops::readout_logits(logits, ids, counts, 0, work, records, nullptr);
    });
    failures += expect_invalid("readout_logits rejects valid_rows past the rows", [&] {
        ops::readout_logits(logits, ids, counts, 65, work, records, nullptr);
    });
    failures += expect_invalid("readout_logits rejects a BF16 logits tensor", [&] {
        const Tensor wrong(logits_data.p, DType::BF16, {64, 3});
        ops::readout_logits(wrong, ids, counts, 64, work, records, nullptr);
    });
    failures += expect_invalid("readout_logits rejects short ids", [&] {
        const Tensor wrong(ids_data.p, DType::I32, {kIds - 1, 3});
        ops::readout_logits(logits, wrong, counts, 64, work, records, nullptr);
    });
    failures += expect_invalid("readout_logits rejects a counts mismatch", [&] {
        const Tensor wrong(counts_data.p, DType::I32, {2});
        ops::readout_logits(logits, ids, wrong, 64, work, records, nullptr);
    });
    failures += expect_invalid("readout_logits rejects a short workspace", [&] {
        Tensor wrong(work_data.p, DType::FP32, {3, 3});
        ops::readout_logits(logits, ids, counts, 64, wrong, records, nullptr);
    });
    failures += expect_invalid("readout_logits rejects a short record", [&] {
        Tensor wrong(records_data.p, DType::FP32, {kRecord - 1, 3});
        ops::readout_logits(logits, ids, counts, 64, work, wrong, nullptr);
    });
    failures += expect_invalid("readout_logits rejects records aliasing logits", [&] {
        Tensor alias(logits_data.p, DType::FP32, {kRecord, 3});
        ops::readout_logits(logits, ids, counts, 64, work, alias, nullptr);
    });
    failures += expect_invalid("readout_logits rejects more rows than the tiles cover", [&] {
        const Tensor wide(logits_data.p, DType::FP32, {ops::kReadoutTile * ops::kReadoutMaximumTiles + 1, 1});
        ops::readout_logits(wide, ids, counts, ops::kReadoutTile * ops::kReadoutMaximumTiles + 1, work, records, nullptr);
    });
    return failures;
}

} // namespace

INFERNIX_OP_TEST(readout_logits) {
    if (cuda_unavailable()) {
        std::cout << "SKIP: no usable CUDA device\n";
        return 77;
    }
    int failures = 0;
    constexpr std::int32_t V = kVocabulary;

    // Eight columns covering the cases: random, a 256-id request, ties across tile boundaries, a flat tail, softcap
    // extremes, a near-certain row, a tiny answer mass and a skipped column.
    std::vector<Column> set;
    set.push_back(make(uniform_row(V, 1, -20.0f, 20.0f), {37, 74}));
    set.push_back(make(uniform_row(V, 2, -20.0f, 20.0f), spread(kIds, V, 781, 3)));
    {
        std::vector<float> row = uniform_row(V, 3, -10.0f, 10.0f);
        for (const std::int32_t at : {2047, 2048, V - 1, 5000}) { row[static_cast<std::size_t>(at)] = 12.0f; }
        set.push_back(make(std::move(row), {2048, 2047, V - 1}));
    }
    set.push_back(make(std::vector<float>(static_cast<std::size_t>(V), 3.25f), {0, V - 1}));
    {
        std::vector<float> row = uniform_row(V, 4, -60.0f, 60.0f);
        for (float& v : row) { v = 30.0f * std::tanh(v / 30.0f * 4.0f); } // saturates at the cap: many rows tie at +-30
        set.push_back(make(std::move(row), spread(kIds, V, 997, 11)));
    }
    {
        std::vector<float> row = uniform_row(V, 5, -5.0f, 5.0f);
        row[123456]            = 35.0f;
        set.push_back(make(std::move(row), {123456, 7}, true));
    }
    {
        std::vector<float> row = uniform_row(V, 6, -1.0f, 1.0f);
        row[99999]             = 60.0f;
        row[6]                 = -60.0f; // an answer 120 below the top
        set.push_back(make(std::move(row), {99999, 5, 6}, true));
    }
    {
        Column skipped = make(uniform_row(V, 7, -20.0f, 20.0f), {});
        skipped.count  = -1;
        set.push_back(std::move(skipped));
    }
    std::vector<const Column*> all;
    for (const Column& c : set) { all.push_back(&c); }
    failures += run_case("readout_logits mixed columns", V, all);

    // Near ties: a row one ulp above a lower row wins, equal maxima go to the lowest row, in the last partial tile too.
    {
        std::vector<Column> ties;
        std::vector<float> a = uniform_row(V, 11, -8.0f, 8.0f);
        a[9000]              = 10.0f;
        a[150000]            = std::nextafter(10.0f, 20.0f);
        ties.push_back(make(std::move(a), {9000, 150000}));
        std::vector<float> b = uniform_row(V, 12, -8.0f, 8.0f);
        b[3000] = b[4000] = b[V - 1] = 9.5f;
        ties.push_back(make(std::move(b), {3000, V - 1}));
        std::vector<float> c = uniform_row(V, 13, -8.0f, 8.0f);
        c[V - 1]             = 9.5f;
        c[V - 2]             = 9.5f;
        ties.push_back(make(std::move(c), {V - 2}));
        std::vector<float> d(static_cast<std::size_t>(V), -30.0f); // a flat tail under two cap-high rows in different tiles
        d[70000] = d[199000] = 30.0f;
        ties.push_back(make(std::move(d), {70000, 199000, 0}));
        std::vector<float> e(static_cast<std::size_t>(V), 30.0f); // a lone low answer
        e[4321] = -30.0f;
        ties.push_back(make(std::move(e), {4321, 0}));
        std::vector<const Column*> pointers;
        for (const Column& c2 : ties) { pointers.push_back(&c2); }
        failures += run_case("readout_logits near ties, flat tails and cap extremes", V, pointers);
    }

    // Ids outside the valid rows report NaN; a column with no ids still reports its top.
    {
        Column bad     = make(uniform_row(V, 21, -9.0f, 9.0f), {-1, V, V + 5, 10});
        Column none    = make(uniform_row(V, 22, -9.0f, 9.0f), {});
        none.count     = 0;
        failures += run_case("readout_logits ids outside the domain and no ids", V, {&bad, &none});
    }

    // Tile boundaries: vocabularies of one row up to a tile and a half beyond, the padding rows past them +1000.
    for (const std::int32_t rows : {1, 2, 2047, 2048, 2049, 4096, 4097, 3 * ops::kReadoutTile - 1}) {
        Column a = make(uniform_row(rows, static_cast<std::uint32_t>(rows), -12.0f, 12.0f), {0, rows - 1});
        Column b = make(std::vector<float>(static_cast<std::size_t>(rows), -2.0f), {rows - 1});
        failures += run_case("readout_logits " + std::to_string(rows) + " valid rows", rows, {&a, &b});
    }

    // The widest vocabulary the tiles cover.
    {
        constexpr std::int32_t widest = ops::kReadoutTile * ops::kReadoutMaximumTiles;
        Column a = make(uniform_row(widest, 31, -15.0f, 15.0f), {0, widest - 1, 12345});
        failures += run_case("readout_logits widest vocabulary", widest, {&a});
    }

    // Column invariance: every column alone, beside others (2 and 4 columns, other positions) and with another id
    // count is bit for bit its column of the 8-column call; a repeated call gives the same bits.
    {
        int invariance = 0;
        const std::vector<float> base = launch("readout_logits invariance base", V, V + 6, all, invariance);
        const std::vector<float> again = launch("readout_logits invariance repeat", V, V + 6, all, invariance);
        invariance += verify_exact("readout_logits repeated call", std::vector<std::uint32_t>(
                          reinterpret_cast<const std::uint32_t*>(again.data()),
                          reinterpret_cast<const std::uint32_t*>(again.data()) + again.size()),
                      std::vector<std::uint32_t>(reinterpret_cast<const std::uint32_t*>(base.data()),
                                                  reinterpret_cast<const std::uint32_t*>(base.data()) + base.size()));
        const auto same = [&](const std::string& label, const float* got, std::size_t column) {
            const Column& col = set[column];
            if (col.count < 0) { return; }
            const float* want = base.data() + column * kRecord;
            for (std::int32_t i = 0; i < 2 + col.count; ++i) {
                if (bits(got[i]) != bits(want[i])) {
                    std::cerr << label << ": column " << column << " word " << i << " differs from the 8-column call\n";
                    ++invariance;
                    return;
                }
            }
        };
        for (std::size_t j = 0; j < set.size(); ++j) {
            const std::vector<float> alone = launch("readout_logits alone", V, V + 6, {&set[j]}, invariance);
            same("alone", alone.data(), j);
            const std::size_t k = (j + 3) % set.size();
            const std::vector<float> pair = launch("readout_logits pair", V, V + 6, {&set[k], &set[j]}, invariance);
            same("pair", pair.data() + kRecord, j);
            std::vector<const Column*> four{&set[(j + 1) % 8], &set[(j + 5) % 8], &set[(j + 6) % 8], &set[j]};
            const std::vector<float> quad = launch("readout_logits four", V, V + 6, four, invariance);
            same("four", quad.data() + 3 * kRecord, j);
        }
        // The first two ids of the 256-id column, requested alone as two: the same bits.
        Column two      = set[1];
        two.count       = 2;
        two.ids.resize(2);
        const std::vector<float> fewer = launch("readout_logits two of 256", V, V + 6, {&two}, invariance);
        for (std::int32_t i = 0; i < 4; ++i) {
            if (bits(fewer[static_cast<std::size_t>(i)]) != bits(base[static_cast<std::size_t>(kRecord) + static_cast<std::size_t>(i)])) {
                std::cerr << "readout_logits: a column's record depends on its id count\n";
                ++invariance;
                break;
            }
        }
        failures += invariance;
    }

    failures += run_validation_cases();
    if (failures == 0) { std::cout << "readout_logits tests passed\n"; }
    return failures == 0 ? 0 : 1;
}
