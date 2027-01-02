// ExpertStream's gated chunks with copy-ahead (runtime/expert_offload/expert_stream.h, candidates BX-09):
// plan_ahead fills the start of a layer's half from a guess, plan_layer keeps those slots and copies only
// the rest after them, mask_ahead hides the copied-ahead experts from the CPU split, and every slot the
// table names holds that expert's record bytes. A chunk abandoned part-way orders compute after the stream's last
// write. The speed effect is a measurement (the copy-ahead ABBA). With CSF
// banks (set_csf), and with the SSD tier's compressed slots beside expanded ones (set_tier_csf), every slot holds its
// expert's expanded record, in ungated and gated chunks.

#include "core/arena.h"
#include "core/device.h"
#include "ops/offloaded_sparse_moe/csf_record.h"
#include "runtime/contract/execution.h"
#include "runtime/expert_offload/expert_bank.h"
#include "runtime/expert_offload/expert_stream.h"

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <initializer_list>
#include <iostream>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>
#include <vector>

namespace {

using infernix::runtime::expert_offload::ExpertStream;

int failures = 0;

void check(bool condition, const std::string& message) {
    if (condition) { return; }
    std::cerr << "FAIL: " << message << '\n';
    ++failures;
}

constexpr std::uint32_t kLayers = 4, kExperts = 16, kHalf = 8;
constexpr std::uint64_t kStride = 256;

// Every record's bytes name its layer and expert.
std::uint8_t record_byte(std::uint32_t layer, std::uint32_t expert, std::uint64_t i) {
    return static_cast<std::uint8_t>(layer * 31 + expert * 7 + i);
}

struct Rig {
    infernix::PinnedHostBuffer records{kLayers * kExperts * kStride};
    std::vector<std::int32_t> residency = std::vector<std::int32_t>(kLayers * kExperts, -1);
    infernix::DeviceBuffer ring;
    cudaStream_t compute = nullptr;
    ExpertStream stream;

    Rig()
        : stream(kLayers, kExperts, kStride,
                 [this](std::uint32_t l, std::uint32_t e) {
                     return static_cast<const std::uint8_t*>(records.data()) + (static_cast<std::size_t>(l) * kExperts + e) * kStride;
                 },
                 /*one_allocation=*/true) {
        auto* bytes = static_cast<std::uint8_t*>(records.data());
        for (std::uint32_t l = 0; l < kLayers; ++l) {
            for (std::uint32_t e = 0; e < kExperts; ++e) {
                for (std::uint64_t i = 0; i < kStride; ++i) { bytes[(static_cast<std::size_t>(l) * kExperts + e) * kStride + i] = record_byte(l, e, i); }
                residency[static_cast<std::size_t>(l) * kExperts + e] = e < 4 ? static_cast<std::int32_t>(e) : -1; // 0..3 resident
            }
        }
        // The slot tables (rounded to 256 bytes) and two halves of kHalf records.
        const std::size_t tables = (kLayers * kExperts * sizeof(std::int32_t) + 255) / 256 * 256;
        ring = infernix::DeviceBuffer(tables + 2 * kHalf * kStride);
        CUDA_CHECK(cudaStreamCreateWithFlags(&compute, cudaStreamNonBlocking));
    }
    ~Rig() {
        if (compute != nullptr) {
            (void)cudaStreamSynchronize(compute);
            (void)cudaStreamDestroy(compute);
        }
    }

    infernix::DeviceSpan span() const { return {ring.p, ring.bytes}; }

    // The layer's slot table and, for every expert it names, whether the slot holds its record.
    std::vector<std::int32_t> table(std::uint32_t layer, bool& bytes_ok) {
        CUDA_CHECK(cudaStreamSynchronize(compute));
        std::vector<std::int32_t> row(kExperts);
        CUDA_CHECK(cudaMemcpy(row.data(), stream.slots(layer), kExperts * sizeof(std::int32_t), cudaMemcpyDeviceToHost));
        bytes_ok = true;
        std::vector<std::uint8_t> slot(kStride);
        for (std::uint32_t e = 0; e < kExperts; ++e) {
            if (row[e] < 0) { continue; }
            CUDA_CHECK(cudaMemcpy(slot.data(), stream.base() + static_cast<std::size_t>(row[e]) * stream.pitch(), kStride,
                                  cudaMemcpyDeviceToHost));
            for (std::uint64_t i = 0; i < kStride; ++i) {
                if (slot[i] != record_byte(layer, e, i)) {
                    bytes_ok = false;
                    break;
                }
            }
        }
        return row;
    }
};

std::vector<std::int32_t> columns_of(std::initializer_list<std::pair<std::uint32_t, std::int32_t>> routed) {
    std::vector<std::int32_t> columns(kExperts, 0);
    for (const auto& [e, n] : routed) { columns[e] = n; }
    return columns;
}

void gated_chunk() {
    Rig rig;
    ExpertStream& s = rig.stream;
    s.begin(rig.span(), rig.residency.data(), rig.compute, /*gated=*/true);
    std::vector<std::uint8_t> no_cpu(kExperts, 0);

    // Layer 0: no guess, the plain gated plan (routed, non-resident: 4, 5, 9).
    const auto c0 = columns_of({{1, 30}, {4, 12}, {5, 1}, {9, 3}});
    check(s.plan_layer(0, c0, no_cpu) == 3, "layer 0 copies its three routed non-resident experts");
    s.before_experts(0, rig.compute);
    bool ok = false;
    auto row = rig.table(0, ok);
    check(ok, "layer 0's slots hold their records");
    check(row[1] == -1 && row[4] == 0 && row[5] == 1 && row[9] == 2 && row[6] == -1, "layer 0's table");
    s.after_experts(0, rig.compute);

    // Layer 1's guess: 5 (10), 6 (3), 12 (5) pass rows > 2; 7 (1) does not; 2 is resident.
    const auto g1 = columns_of({{2, 9}, {5, 10}, {6, 3}, {7, 1}, {12, 5}});
    check(s.plan_ahead(1, g1, /*rows=*/2, /*most=*/0) == 3, "layer 1 copies three guessed experts ahead");
    try {
        (void)s.plan_ahead(1, g1, 2, 0);
        check(false, "a second plan_ahead of one layer was accepted");
    } catch (const std::logic_error&) {}
    // Its true routing: 5 (7) and 6 (3) were guessed; 12 was not routed; 8 (4) is late; 9 (1) goes to the CPU.
    auto c1 = columns_of({{5, 7}, {6, 3}, {8, 4}, {9, 1}});
    auto priced = c1;
    s.mask_ahead(1, priced);
    check(priced[5] == 0 && priced[6] == 0 && priced[8] == 4 && priced[9] == 1, "mask_ahead hides only the experts copied ahead");
    std::vector<std::uint8_t> cpu1(kExperts, 0);
    cpu1[9] = 1;
    check(s.plan_layer(1, c1, cpu1) == 1, "layer 1 copies only its one late expert");
    s.before_experts(1, rig.compute);
    row = rig.table(1, ok);
    check(ok, "layer 1's slots (ahead and late) hold their records");
    // Half 1 starts at slot 8: the ahead set in ascending ids, then the late copy.
    check(row[5] == 8 && row[6] == 9 && row[12] == 10 && row[8] == 11 && row[9] == -1 && row[7] == -1 && row[2] == -1,
          "layer 1's table keeps the ahead slots and puts the late copy after them");
    s.after_experts(1, rig.compute);

    // Layer 2 reuses half 0 (after layer 0's experts): at most two ahead, the heaviest guesses.
    const auto g2 = columns_of({{4, 1}, {10, 9}, {11, 5}, {13, 7}});
    check(s.plan_ahead(2, g2, /*rows=*/0, /*most=*/2) == 2, "layer 2 copies its two heaviest guesses ahead");
    const auto c2 = columns_of({{10, 2}, {11, 6}});
    check(s.plan_layer(2, c2, no_cpu) == 1, "layer 2 copies its unguessed routed expert late");
    s.before_experts(2, rig.compute);
    row = rig.table(2, ok);
    check(ok, "layer 2's slots hold their records");
    check(row[10] == 0 && row[13] == 1 && row[11] == 2 && row[4] == -1, "layer 2's table (cap of two)");
    s.after_experts(2, rig.compute);

    // Layer 3 has no guess: its row is planned whole, whatever an earlier chunk left in it.
    const auto c3 = columns_of({{15, 2}});
    check(s.plan_layer(3, c3, no_cpu) == 1, "layer 3 copies its routed expert");
    s.before_experts(3, rig.compute);
    row = rig.table(3, ok);
    check(ok && row[15] == 8 && row[5] == -1, "layer 3's table");
    s.after_experts(3, rig.compute);
    s.end(rig.compute);

    // Layer 1 (rows > 2): ahead 5, 6, 12; routed 5, 6; heavy 5, 6 (ahead) and 8 (late). Layer 2 (rows > 0):
    // ahead 10, 13; routed 10; heavy 10 (ahead) and 11 (late).
    const auto& st = s.stats();
    check(st.ahead == 5, "five records copied ahead");
    check(st.ahead_used == 3, "three of them routed");
    check(st.heavy == 5 && st.heavy_ahead == 3, "five heavy experts in the guessed layers, three of them ahead");
    check(st.late == 2, "two late copies in the guessed layers");
    check(st.streamed == 3 + 3 + 1 + 2 + 1 + 1, "every copied record is counted once");
}

void ungated_refuses() {
    Rig rig;
    rig.stream.begin(rig.span(), rig.residency.data(), rig.compute, /*gated=*/false);
    try {
        (void)rig.stream.plan_ahead(1, std::vector<std::int32_t>(kExperts, 9), 2, 0);
        check(false, "plan_ahead was accepted in an ungated chunk");
    } catch (const std::logic_error&) {}
    std::vector<std::int32_t> columns(kExperts, 5);
    rig.stream.mask_ahead(1, columns); // a no-op outside a gated chunk
    check(columns[7] == 5, "mask_ahead changed an ungated chunk's columns");
    for (std::uint32_t l = 0; l < kLayers; ++l) {
        rig.stream.before_experts(l, rig.compute);
        rig.stream.after_experts(l, rig.compute);
    }
    rig.stream.end(rig.compute);
}

void CUDART_CB hold_200ms(void*) { std::this_thread::sleep_for(std::chrono::milliseconds(200)); }

// A chunk abandoned part-way (a cancelled prompt's layer walk): layer 0's experts were enqueued, so layer 2's copies
// are queued, and the later layers never run. end(compute) orders compute after everything the stream issued, so the
// ring's return (ordered after compute) follows the last write into it: the stream's copy stream is held 200 ms,
// then writes a flag; compute reads the flag after end() and must see it.
void abandoned_chunk() {
    Rig rig;
    rig.stream.begin(rig.span(), rig.residency.data(), rig.compute, /*gated=*/false);
    rig.stream.before_experts(0, rig.compute);
    rig.stream.after_experts(0, rig.compute); // queues layer 2's copies
    infernix::DeviceBuffer flag(sizeof(std::uint32_t));
    CUDA_CHECK(cudaMemsetAsync(flag.p, 0, sizeof(std::uint32_t), rig.compute));
    CUDA_CHECK(cudaStreamSynchronize(rig.compute));
    CUDA_CHECK(cudaLaunchHostFunc(rig.stream.stream(), hold_200ms, nullptr));
    CUDA_CHECK(cudaMemsetAsync(flag.p, 0x01, sizeof(std::uint32_t), rig.stream.stream()));
    rig.stream.end(rig.compute);
    std::uint32_t seen = 0;
    CUDA_CHECK(cudaMemcpyAsync(&seen, flag.p, sizeof(seen), cudaMemcpyDeviceToHost, rig.compute));
    CUDA_CHECK(cudaStreamSynchronize(rig.compute));
    check(seen == 0x01010101U, "work on compute after end() ran before the stream's last write (an abandoned chunk)");
}

// CSF banks (ExpertStream::set_csf), and the tier's slots (set_tier_csf: odd records compressed in their slots, even
// ones expanded): records of Flash-Next's geometry; every slot an ungated
// chunk (copies two layers ahead) and a gated one (copies ahead, then late) names holds its expert's expanded record,
// bit for bit, once the layer's MoE may start.
void csf_chunks() {
    namespace moe = infernix::ops::offloaded_moe;
    namespace csf = infernix::ops::offloaded_moe::csf;
    constexpr std::uint32_t kL = 3, kE = 6;
    const moe::ExpertShape shape = moe::kFlashNextShape;
    const std::uint64_t stride   = shape.record_bytes();
    const auto words             = static_cast<std::size_t>(csf::Geometry::of(shape).table_words());
    const csf::Geometry g        = csf::Geometry::of(shape);
    // The expanded records (scale codes near a centre per row, a few outliers) and the bank of their CSF form.
    std::vector<std::vector<std::uint8_t>> expanded(kL * kE);
    std::uint32_t seed = 7;
    const auto next    = [&] { return seed = seed * 1664525U + 1013904223U; };
    infernix::PinnedHostBuffer bank(kL * kE * stride);
    infernix::PinnedHostBuffer tables(kL * kE * words * sizeof(std::uint32_t));
    for (std::uint32_t r = 0; r < kL * kE; ++r) {
        auto& rec = expanded[r];
        rec.resize(stride);
        for (auto& b : rec) { b = static_cast<std::uint8_t>(next() >> 24); }
        for (int rg = 0; rg < g.rgs(); ++rg) {
            for (int row = 0; row < 16; ++row) {
                const int centre = 30 + static_cast<int>(next() % 60);
                for (int b = 0; b < g.blocks(rg); ++b) {
                    rec[g.expanded_offset(rg) + static_cast<std::size_t>(b) * moe::kUnitBytes + 128 + row] =
                        static_cast<std::uint8_t>(centre + static_cast<int>(next() % 9) - 4 + (next() % 40 == 0 ? 25 : 0));
                }
            }
        }
        auto* at = static_cast<std::uint8_t*>(bank.data()) + r * stride;
        std::copy(rec.begin(), rec.end(), at);
        (void)csf::compress_record(shape, at, at, static_cast<std::uint32_t*>(tables.data()) + r * words);
    }
    std::uint32_t* device_tables = nullptr;
    CUDA_CHECK(cudaHostGetDevicePointer(reinterpret_cast<void**>(&device_tables), tables.data(), 0));
    // The SSD tier's slots of the same records (set_tier_csf): odd records compressed in their slots, their tables in
    // the slots' tails (csf::compress_slot), even ones expanded.
    infernix::PinnedHostBuffer slots(kL * kE * stride);
    std::vector<std::uint8_t> compressed(kL * kE, 0);
    for (std::uint32_t r = 0; r < kL * kE; ++r) {
        auto* at = static_cast<std::uint8_t*>(slots.data()) + r * stride;
        std::copy(expanded[r].begin(), expanded[r].end(), at);
        compressed[r] = r % 2 == 1 && csf::compress_slot(shape, at, stride) ? 1 : 0;
    }
    const auto slot_of = [&](std::uint32_t l, std::uint32_t e) {
        return static_cast<const std::uint8_t*>(slots.data()) + (static_cast<std::size_t>(l) * kE + e) * stride;
    };
    for (const int mode : {0, 1, 2, 3}) {
        const bool gated = mode % 2 == 1, tier = mode >= 2;
        ExpertStream stream(kL, kE, stride, [&](std::uint32_t l, std::uint32_t e) {
            return tier ? slot_of(l, e) : static_cast<const std::uint8_t*>(bank.data()) + (static_cast<std::size_t>(l) * kE + e) * stride;
        }, /*one_allocation=*/!tier);
        if (tier) {
            stream.set_tier_csf([&](std::uint32_t l, std::uint32_t e) -> const std::uint32_t* {
                if (compressed[l * kE + e] == 0) { return nullptr; }
                return reinterpret_cast<const std::uint32_t*>(slot_of(l, e) + csf::slot_table_offset(static_cast<int>(words), stride));
            }, shape);
        } else {
            std::vector<csf::BankTables> banks;
            for (std::uint32_t l = 0; l < kL; ++l) {
                banks.push_back({static_cast<const std::uint32_t*>(tables.data()) + l * kE * words, device_tables + l * kE * words});
            }
            stream.set_csf(banks, shape);
        }
        std::vector<std::int32_t> residency(kL * kE, -1);
        residency[1] = 0; // layer 0's expert 1 is resident
        const std::size_t table_bytes = (kL * kE * sizeof(std::int32_t) + 255) / 256 * 256;
        infernix::DeviceBuffer ring(table_bytes + 2 * 4 * stride); // two halves of four slots
        cudaStream_t compute = nullptr;
        CUDA_CHECK(cudaStreamCreateWithFlags(&compute, cudaStreamNonBlocking));
        if (!gated) {
            // Cancel before either layer is reached. Exercise both tail
            // records and both waits, including a half-installed join.
            for (int step = 1; step <= 4; ++step) {
                stream.begin({ring.p, ring.bytes}, residency.data(), compute, gated);
                const auto faults = infernix::testing::memory_exhausted_injections();
                infernix::testing::arm_memory_exhausted_here(step, infernix::testing::MemoryFault::Before);
                const bool retired = stream.end(compute);
                infernix::testing::disarm_memory_exhausted_everywhere();
                check(retired && !stream.active() && infernix::testing::memory_exhausted_injections() == faults + 1,
                      "cancelled compressed stream drains both writers on a failed join");
                CUDA_CHECK(cudaMemsetAsync(ring.p, 0, ring.bytes, compute));
            }
        }
        stream.begin({ring.p, ring.bytes}, residency.data(), compute, gated);
        std::vector<std::uint8_t> slot(stride);
        for (std::uint32_t l = 0; l < kL; ++l) {
            if (gated) {
                // Experts 2 and 3 guessed ahead; 2, 4 and 5 routed (4 and 5 copied late).
                std::vector<std::int32_t> guess(kE, 0), columns(kE, 0);
                guess[2] = guess[3] = 9;
                columns[2] = columns[4] = columns[5] = 3;
                (void)stream.plan_ahead(l, guess, 2, 0);
                (void)stream.plan_layer(l, columns, std::vector<std::uint8_t>(kE, 0));
            }
            stream.before_experts(l, compute);
            CUDA_CHECK(cudaStreamSynchronize(compute));
            std::vector<std::int32_t> row(kE);
            CUDA_CHECK(cudaMemcpy(row.data(), stream.slots(l), kE * sizeof(std::int32_t), cudaMemcpyDeviceToHost));
            int named = 0;
            for (std::uint32_t e = 0; e < kE; ++e) {
                if (row[e] < 0) { continue; }
                ++named;
                CUDA_CHECK(cudaMemcpy(slot.data(), stream.base() + static_cast<std::size_t>(row[e]) * stream.pitch(), stride,
                                      cudaMemcpyDeviceToHost));
                check(slot == expanded[l * kE + e], std::string(gated ? "gated" : "ungated") + (tier ? " tier" : "") +
                                                        " CSF chunk: layer " + std::to_string(l) + " expert " +
                                                        std::to_string(e) + "'s slot does not hold its expanded record");
            }
            // Ungated: the half's four slots, the lowest non-resident ids; gated: two ahead and two late.
            check(named == 4, std::string(gated ? "gated" : "ungated") + (tier ? " tier" : "") + " CSF chunk: layer " +
                                  std::to_string(l) + " names " + std::to_string(named) + " slots, not 4");
            stream.after_experts(l, compute);
        }
        stream.end(compute);
        CUDA_CHECK(cudaStreamSynchronize(compute));
        CUDA_CHECK(cudaStreamDestroy(compute));
    }
}

// A slow read holds up no other record: expert 1's read of layer 0 lands only once expert 3's, behind it, has been taken, and every
// slot holds its record.
void slow_read_waits_alone() {
    infernix::PinnedHostBuffer records{kLayers * kExperts * kStride};
    auto* const bytes = static_cast<std::uint8_t*>(records.data());
    for (std::uint32_t e = 0; e < kExperts; ++e) {
        for (std::uint64_t i = 0; i < kStride; ++i) { bytes[e * kStride + i] = record_byte(0, e, i); }
    }
    std::vector<std::uint32_t> read; // by slot: the expert
    bool other_taken = false, gave_up = false;
    const auto here  = [&](std::int32_t slot) { return read[static_cast<std::size_t>(slot)] != 1 || other_taken; };
    ExpertStream::SsdReads ssd{
        .read      = [&](std::uint32_t, std::uint32_t e) { read.push_back(e); return static_cast<std::int32_t>(read.size() - 1); },
        .wait      = [&](std::int32_t slot) -> const std::uint8_t* {
            gave_up     = gave_up || !here(slot); // a queue that waits in order would stand here for ever
            other_taken = other_taken || read[static_cast<std::size_t>(slot)] == 3;
            return bytes + read[static_cast<std::size_t>(slot)] * kStride;
        },
        .release   = [](std::int32_t) {},
        .landed    = here,
        .layer_cap = [](std::uint32_t) { return 4U; }};
    ExpertStream stream(
        kLayers, kExperts, kStride,
        [&](std::uint32_t l, std::uint32_t e) -> const std::uint8_t* { return l == 0 && (e == 1 || e == 3) ? nullptr : bytes + e * kStride; },
        /*one_allocation=*/true, {}, {}, ssd);
    std::vector<std::int32_t> residency(kLayers * kExperts, 0);
    for (std::uint32_t e = 0; e < 4; ++e) { residency[e] = -1; }
    const std::size_t tables = (kLayers * kExperts * sizeof(std::int32_t) + 255) / 256 * 256;
    infernix::DeviceBuffer ring(tables + 2 * kHalf * kStride);
    cudaStream_t compute = nullptr;
    CUDA_CHECK(cudaStreamCreateWithFlags(&compute, cudaStreamNonBlocking));
    stream.begin({ring.p, ring.bytes}, residency.data(), compute, /*gated=*/false, /*ssd=*/true);
    stream.before_experts(0, compute);
    CUDA_CHECK(cudaStreamSynchronize(compute));
    check(!gave_up, "slow read: a record behind it waited");
    std::vector<std::int32_t> row(kExperts);
    CUDA_CHECK(cudaMemcpy(row.data(), stream.slots(0), kExperts * sizeof(std::int32_t), cudaMemcpyDeviceToHost));
    std::vector<std::uint8_t> slot(kStride);
    for (std::uint32_t e = 0; e < 4; ++e) {
        check(row[e] >= 0, "slow read: expert " + std::to_string(e) + " has no slot");
        if (row[e] < 0) { continue; }
        CUDA_CHECK(cudaMemcpy(slot.data(), stream.base() + static_cast<std::size_t>(row[e]) * stream.pitch(), kStride, cudaMemcpyDeviceToHost));
        check(std::memcmp(slot.data(), bytes + e * kStride, kStride) == 0, "slow read: expert " + std::to_string(e) + "'s slot holds another record");
    }
    for (std::uint32_t l = 0; l < kLayers; ++l) { stream.after_experts(l, compute); }
    stream.end(compute);
    CUDA_CHECK(cudaStreamSynchronize(compute));
    CUDA_CHECK(cudaStreamDestroy(compute));
}

// An ungated chunk whose first enqueue fails (layer 0's SSD-only expert 5, whose stream read fails) throws the
// recoverable read error and ends the chunk itself: the stream is not left streaming, every read slot it took
// goes back, and the next chunk begins and streams the record.
void failed_first_enqueue() {
    infernix::PinnedHostBuffer records{kLayers * kExperts * kStride};
    std::vector<std::uint8_t> landed(kStride);
    for (std::uint64_t i = 0; i < kStride; ++i) { landed[i] = record_byte(0, 5, i); }
    bool read_fails = true;
    int reads = 0, releases = 0;
    ExpertStream::SsdReads ssd{
        .read      = [&](std::uint32_t, std::uint32_t) { return static_cast<std::int32_t>(reads++); },
        .wait      = [&](std::int32_t) -> const std::uint8_t* { return read_fails ? nullptr : landed.data(); },
        .release   = [&](std::int32_t) { ++releases; },
        .layer_cap = [](std::uint32_t) { return 4U; }};
    ExpertStream stream(
        kLayers, kExperts, kStride,
        [&](std::uint32_t l, std::uint32_t e) -> const std::uint8_t* {
            if (l == 0 && e == 5) { return nullptr; } // SSD-only
            return static_cast<const std::uint8_t*>(records.data()) + (static_cast<std::size_t>(l) * kExperts + e) * kStride;
        },
        /*one_allocation=*/true, {}, {}, ssd);
    std::vector<std::int32_t> residency(kLayers * kExperts, 0); // every expert resident but layer 0's expert 5
    residency[5] = -1;
    const std::size_t tables = (kLayers * kExperts * sizeof(std::int32_t) + 255) / 256 * 256;
    infernix::DeviceBuffer ring(tables + 2 * kHalf * kStride);
    cudaStream_t compute = nullptr;
    CUDA_CHECK(cudaStreamCreateWithFlags(&compute, cudaStreamNonBlocking));
    bool threw = false;
    try {
        stream.begin({ring.p, ring.bytes}, residency.data(), compute, /*gated=*/false, /*ssd=*/true);
    } catch (const infernix::runtime::RecoverableExecutionError&) { threw = true; }
    check(threw, "failed first enqueue: the failed stream read did not throw the recoverable read error");
    check(!stream.active(), "failed first enqueue: the stream is left streaming");
    check(reads == 1 && releases == reads,
          "failed first enqueue: " + std::to_string(releases) + " of " + std::to_string(reads) + " read slots released");
    read_fails = false;
    try {
        stream.begin({ring.p, ring.bytes}, residency.data(), compute, /*gated=*/false, /*ssd=*/true);
        stream.before_experts(0, compute);
        CUDA_CHECK(cudaStreamSynchronize(compute));
        std::vector<std::int32_t> row(kExperts);
        CUDA_CHECK(cudaMemcpy(row.data(), stream.slots(0), kExperts * sizeof(std::int32_t), cudaMemcpyDeviceToHost));
        std::vector<std::uint8_t> slot(kStride);
        if (row[5] >= 0) {
            CUDA_CHECK(cudaMemcpy(slot.data(), stream.base() + static_cast<std::size_t>(row[5]) * stream.pitch(), kStride,
                                  cudaMemcpyDeviceToHost));
        }
        check(row[5] >= 0 && slot == landed, "failed first enqueue: the next chunk did not stream the record");
        for (std::uint32_t l = 0; l < kLayers; ++l) { stream.after_experts(l, compute); }
        stream.end(compute);
    } catch (const std::exception& error) {
        check(false, std::string("failed first enqueue: the next chunk did not begin: ") + error.what());
        stream.end(compute);
    }
    CUDA_CHECK(cudaStreamSynchronize(compute));
    CUDA_CHECK(cudaStreamDestroy(compute));
}

} // namespace

// compress_banks with two layers bound to one parent (RX-1074): the shared records are compressed once and both banks
// take one table, so each record still expands to the stored bytes, equal to an unaliased bank's of the same records;
// a bank whose records overlap another's without being that bank is refused before any record is written.
void csf_aliases() {
    namespace moe = infernix::ops::offloaded_moe;
    namespace csf = infernix::ops::offloaded_moe::csf;
    using infernix::runtime::expert_offload::ExpertBank;
    constexpr std::uint32_t kE = 4;
    const moe::ExpertShape shape = moe::kFlashNextShape;
    const std::uint64_t stride   = shape.record_bytes();
    const csf::Geometry g        = csf::Geometry::of(shape);
    const auto words             = static_cast<std::size_t>(g.table_words());
    std::vector<std::uint8_t> stored(kE * stride);
    std::uint32_t seed = 11;
    const auto next    = [&] { return seed = seed * 1664525U + 1013904223U; };
    for (auto& b : stored) { b = static_cast<std::uint8_t>(next() >> 24); }
    for (std::uint32_t e = 0; e < kE; ++e) {
        for (int rg = 0; rg < g.rgs(); ++rg) {
            for (int row = 0; row < 16; ++row) {
                const int centre = 30 + static_cast<int>(next() % 60);
                for (int b = 0; b < g.blocks(rg); ++b) {
                    stored[e * stride + g.expanded_offset(rg) + static_cast<std::size_t>(b) * moe::kUnitBytes + 128 + row] =
                        static_cast<std::uint8_t>(centre + static_cast<int>(next() % 9) - 4);
                }
            }
        }
    }
    const auto bank_of = [&](std::vector<std::uint8_t>& records, std::uint32_t experts, std::uint64_t at) {
        ExpertBank bank;
        bank.planes.records       = reinterpret_cast<const std::byte*>(records.data() + at);
        bank.planes.record_bytes  = stride;
        bank.planes.record_stride = stride;
        bank.planes.experts       = experts;
        bank.planes.hidden        = static_cast<std::uint32_t>(shape.hidden);
        bank.planes.intermediate  = static_cast<std::uint32_t>(shape.intermediate);
        return bank;
    };
    // Expanded again from a compressed record and its table: the stored bytes.
    const auto expands_to_stored = [&](const ExpertBank& bank) {
        if (!bank.csf) { return false; }
        for (std::uint32_t e = 0; e < kE; ++e) {
            std::vector<std::uint8_t> out(stride, 0);
            const auto* record = reinterpret_cast<const std::uint8_t*>(bank.planes.records) + e * stride;
            csf::expand_record(shape, record, bank.csf.host + e * words, out.data());
            if (!std::equal(out.begin(), out.end(), stored.begin() + static_cast<std::ptrdiff_t>(e * stride))) { return false; }
        }
        return true;
    };
    {
        std::vector<std::uint8_t> shared = stored, own = stored;
        std::vector<ExpertBank> banks;
        banks.push_back(bank_of(shared, kE, 0));
        banks.push_back(bank_of(shared, kE, 0)); // a second layer bound to the same parent
        banks.push_back(bank_of(own, kE, 0));    // the unaliased control
        const auto tables = infernix::runtime::expert_offload::compress_banks(banks);
        check(banks[0].csf.host == banks[1].csf.host, "CSF aliases: the aliased layers share one table");
        check(expands_to_stored(banks[0]) && expands_to_stored(banks[1]) && expands_to_stored(banks[2]),
              "CSF aliases: every layer's records expand to the stored bytes");
        check(shared == own, "CSF aliases: the shared records are compressed once, as the control's");
    }
    {
        std::vector<std::uint8_t> records = stored;
        std::vector<ExpertBank> banks;
        banks.push_back(bank_of(records, kE, 0));
        banks.push_back(bank_of(records, kE - 1, stride)); // overlaps the first bank's last three records
        bool refused = false;
        try {
            (void)infernix::runtime::expert_offload::compress_banks(banks);
        } catch (const std::invalid_argument&) { refused = true; }
        check(refused && records == stored, "CSF aliases: an overlapping bank is refused before any record is written");
    }
}

int main() {
    int count = 0;
    if (cudaGetDeviceCount(&count) != cudaSuccess || count == 0) {
        std::cout << "SKIP: no usable CUDA device\n";
        return 77;
    }
    CUDA_CHECK(cudaSetDevice(0));
    gated_chunk();
    ungated_refuses();
    abandoned_chunk();
    csf_chunks();
    failed_first_enqueue();
    slow_read_waits_alone();
    csf_aliases();
    CUDA_CHECK(cudaDeviceSynchronize());
    std::cout << (failures == 0 ? "expert stream checks passed\n" : "expert stream checks failed\n");
    return failures == 0 ? 0 : 1;
}
