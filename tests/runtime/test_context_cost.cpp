#include "runtime/engine/context_cache/context_cost.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <array>
#include <chrono>
#include <future>
#include <latch>
#include <thread>
#include <vector>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <iterator>
#include <limits>
#include <stdexcept>
#include <string>

#ifdef _WIN32
#include <process.h>
#else
#include <unistd.h>
#endif

namespace {

using Json = nlohmann::json;

long long test_process_id() {
#ifdef _WIN32
    return _getpid();
#else
    return ::getpid();
#endif
}

int failures = 0;

void expect(bool condition, const char* message) {
    if (condition) { return; }
    ++failures;
    std::cerr << "FAIL: " << message << '\n';
}

template <class Function>
void expect_throw(Function&& function, const char* message) {
    try {
        function();
    } catch (const std::exception&) { return; }
    expect(false, message);
}

std::array<infernix::runtime::ContextTransferCost, 3> transfer(std::uint64_t batch_ns = 10) {
    std::array<infernix::runtime::ContextTransferCost, 3> result;
    for (auto& direction : result) {
        direction = {.batch_ns        = batch_ns,
                     .operation_ns    = 3,
                     .ns_per_byte_q32 = infernix::runtime::kContextCostQ32One / 2};
    }
    return result;
}

infernix::runtime::ContextPrefillCost prefill(std::uint64_t chunk_ns = 3) {
    return {
        .chunk_ns              = chunk_ns,
        .token_ns_q32          = infernix::runtime::kContextCostQ32One / 2,
        .attention_pair_ns_q32 = infernix::runtime::kContextCostQ32One / 4,
        .vision_item_ns        = 5,
        .vision_patch_ns_q32   = 2 * infernix::runtime::kContextCostQ32One,
    };
}

Json direction_json(const infernix::runtime::ContextTransferCost& value) {
    return Json{{"batch_ns", value.batch_ns},
                {"operation_ns", value.operation_ns},
                {"ns_per_byte_q32", value.ns_per_byte_q32}};
}

Json transfer_json(const std::array<infernix::runtime::ContextTransferCost, 3>& value) {
    return Json{{"d2h", direction_json(value[0])},
                {"h2d", direction_json(value[1])},
                {"d2d", direction_json(value[2])}};
}

Json prefill_json(const infernix::runtime::ContextPrefillCost& value) {
    return Json{{"chunk_ns", value.chunk_ns},
                {"token_ns_q32", value.token_ns_q32},
                {"attention_pair_ns_q32", value.attention_pair_ns_q32},
                {"vision_item_ns", value.vision_item_ns},
                {"vision_patch_ns_q32", value.vision_patch_ns_q32}};
}

Json document(Json machines) {
    return Json{{"schema_version", 3},
                {"artifact_type", "ninfer_context_cost_presets"},
                {"machines", std::move(machines)}};
}

Json machine(std::string hardware, Json transfer_value, Json prefill_values) {
    return Json{{"hardware_class", std::move(hardware)},
                {"transfer", std::move(transfer_value)},
                {"prefill", std::move(prefill_values)}};
}

Json prefill_entry(std::string signature, const infernix::runtime::ContextPrefillCost& value) {
    return Json{{"prefill_signature", std::move(signature)}, {"coefficients", prefill_json(value)}};
}

std::string read_file(const std::filesystem::path& path) {
    std::ifstream input(path, std::ios::binary);
    return std::string(std::istreambuf_iterator<char>(input), std::istreambuf_iterator<char>());
}

void test_hardware_class() {
    expect(infernix::runtime::context_cost_hardware_class("NVIDIA GeForce RTX 5090", 12, 0) ==
               "nvidia-geforce-rtx-5090-sm120",
           "hardware class duplicated or lost the NVIDIA vendor");
    expect(infernix::runtime::context_cost_hardware_class("Example Accelerator", 9, 0) ==
               "nvidia-example-accelerator-sm90",
           "hardware class did not canonicalize a vendorless CUDA device name");
}

// RX-1282: the same GPU on different host links is a different class; the compiled defaults (keyed by the GPU, measured
// on the reference link) still serve a link-qualified start, and the qualified class names what was asked for.
void test_host_link_class() {
    using infernix::runtime::context_cost_hardware_class;
    const std::string x8  = context_cost_hardware_class("NVIDIA GeForce RTX 5090", 12, 0, 5, 8);
    const std::string x16 = context_cost_hardware_class("NVIDIA GeForce RTX 5090", 12, 0, 5, 16);
    expect(x8 == "nvidia-geforce-rtx-5090-sm120-pcie5x8" && x16 != x8, "the host link is part of the hardware class");
    expect(context_cost_hardware_class("NVIDIA GeForce RTX 5090", 12, 0, 5, 0) == "nvidia-geforce-rtx-5090-sm120",
           "an unknown link width leaves the class as the GPU's");
    const auto resolved = infernix::runtime::resolve_context_machine_cost(
        {.hardware_class = x8, .prefill_signature = "unmeasured-config-and-formats"});
    expect(resolved.summary.transfer_source == infernix::ContextCostPresetSource::CompiledDefault &&
               resolved.summary.hardware_class == x8,
           "a link-qualified start did not use the GPU's compiled transfer default");
    const auto other_gpu = infernix::runtime::resolve_context_machine_cost(
        {.hardware_class = "unmeasured-machine-pcie5x8", .prefill_signature = "unmeasured-config-and-formats"});
    expect(other_gpu.summary.transfer_source == infernix::ContextCostPresetSource::GenericDefault,
           "another GPU's link-qualified class matched a compiled default");
}

void test_schema_validation() {
    Json entries = Json::array();
    entries.push_back(prefill_entry("config-and-formats", prefill()));
    const Json valid =
        document(Json::array({machine("machine", transfer_json(transfer()), entries)}));
    const auto parsed = infernix::runtime::parse_context_cost_presets(valid.dump(), "test");
    expect(parsed.size() == 1 && parsed[0].transfer == transfer() &&
               parsed[0].prefill.size() == 1 && parsed[0].prefill[0].cost == prefill(),
           "valid layered preset did not parse");

    Json duplicate_machine = valid;
    duplicate_machine["machines"].push_back(duplicate_machine["machines"][0]);
    expect_throw(
        [&] {
            (void)infernix::runtime::parse_context_cost_presets(duplicate_machine.dump(),
                                                              "duplicate-machine");
        },
        "duplicate hardware entry was accepted");

    Json duplicate_prefill = valid;
    duplicate_prefill["machines"][0]["prefill"].push_back(
        duplicate_prefill["machines"][0]["prefill"][0]);
    expect_throw(
        [&] {
            (void)infernix::runtime::parse_context_cost_presets(duplicate_prefill.dump(),
                                                              "duplicate-prefill");
        },
        "duplicate model prefill entry was accepted");

    Json invalid                                              = valid;
    invalid["machines"][0]["transfer"]["d2h"]["operation_ns"] = -1;
    expect_throw(
        [&] { (void)infernix::runtime::parse_context_cost_presets(invalid.dump(), "negative"); },
        "negative transfer coefficient was accepted");

    Json prefill_only                       = valid;
    prefill_only["machines"][0]["transfer"] = nullptr;
    expect(
        infernix::runtime::parse_context_cost_presets(prefill_only.dump(), "prefill-only").size() ==
            1,
        "independent prefill-only machine entry was rejected");
    prefill_only["machines"][0]["prefill"] = Json::array();
    expect_throw(
        [&] { (void)infernix::runtime::parse_context_cost_presets(prefill_only.dump(), "empty"); },
        "empty machine cost entry was accepted");
}

void test_resolution_and_atomic_upserts() {
    const std::filesystem::path directory =
        std::filesystem::temp_directory_path() /
        ("infernix-context-cost-test-" + std::to_string(test_process_id()));
    std::filesystem::create_directories(directory);
    const std::filesystem::path path = directory / "presets.json";
    try {
        const infernix::runtime::ContextCostIdentity compiled_identity{
            .hardware_class    = "nvidia-geforce-rtx-5090-sm120",
            .prefill_signature = "unmeasured-config-and-formats",
        };
        const auto compiled = infernix::runtime::resolve_context_machine_cost(compiled_identity);
        expect(
            compiled.summary.transfer_source == infernix::ContextCostPresetSource::CompiledDefault &&
                compiled.summary.prefill_source == infernix::ContextCostPresetSource::GenericDefault,
            "compiled transfer and prefill defaults did not resolve independently");

        const auto measured = infernix::runtime::resolve_context_machine_cost({
            .hardware_class    = compiled_identity.hardware_class,
            .prefill_signature = "e6eae48276e11c15c932cb90d258b51b81e144dc13fb461e7ffa202d2caa440a",
        });
        expect(measured.summary.prefill_source ==
                       infernix::ContextCostPresetSource::CompiledDefault &&
                   measured.model.prefill.token_ns_q32 == 375'800'765'711'778,
               "measured bindings did not select their compiled prefill cost");

        const infernix::runtime::ContextCostIdentity unknown{
            .hardware_class    = "unmeasured-machine",
            .prefill_signature = "unmeasured-config-and-formats",
        };
        const auto generic = infernix::runtime::resolve_context_machine_cost(unknown);
        expect(
            generic.summary.transfer_source == infernix::ContextCostPresetSource::GenericDefault &&
                generic.summary.prefill_source == infernix::ContextCostPresetSource::GenericDefault &&
                generic.model.transfer[0].ns_per_byte_q32 > 0 &&
                generic.model.prefill.token_ns_q32 > 0,
            "unknown identity did not retain a numerical cost model");

        infernix::runtime::upsert_context_transfer_cost_atomic(path, unknown.hardware_class,
                                                             transfer(77), R"({"run":1})");
        auto resolved = infernix::runtime::resolve_context_machine_cost(unknown, path);
        expect(resolved.model.transfer[0].batch_ns == 77 &&
                   resolved.summary.transfer_source == infernix::ContextCostPresetSource::External &&
                   resolved.summary.prefill_source ==
                       infernix::ContextCostPresetSource::GenericDefault,
               "external transfer did not layer over generic prefill");

        infernix::runtime::upsert_context_prefill_cost_atomic(path, unknown, prefill(91),
                                                            R"({"run":2})");
        resolved = infernix::runtime::resolve_context_machine_cost(unknown, path);
        expect(resolved.model.transfer[0].batch_ns == 77 && resolved.model.prefill.chunk_ns == 91 &&
                   resolved.summary.transfer_source == infernix::ContextCostPresetSource::External &&
                   resolved.summary.prefill_source == infernix::ContextCostPresetSource::External,
               "independent external transfer/prefill entries did not compose");

        const infernix::runtime::ContextCostIdentity other_model{
            .hardware_class    = unknown.hardware_class,
            .prefill_signature = "other-config-and-formats",
        };
        const auto layered_miss = infernix::runtime::resolve_context_machine_cost(other_model, path);
        expect(layered_miss.summary.transfer_source == infernix::ContextCostPresetSource::External &&
                   layered_miss.summary.prefill_source ==
                       infernix::ContextCostPresetSource::GenericDefault,
               "external model miss incorrectly discarded the matching machine transfer");

        infernix::runtime::upsert_context_transfer_cost_atomic(path, unknown.hardware_class,
                                                             transfer(123), R"({"run":3})");
        const auto parsed = infernix::runtime::parse_context_cost_presets(read_file(path), "file");
        expect(parsed.size() == 1 && parsed[0].transfer->at(0).batch_ns == 123 &&
                   parsed[0].prefill.size() == 1 && parsed[0].prefill[0].cost.chunk_ns == 91,
               "transfer replacement did not preserve the model prefill list");

        const std::string before = read_file(path);
        expect_throw(
            [&] {
                infernix::runtime::upsert_context_prefill_cost_atomic(path, unknown, prefill(),
                                                                    "not-json");
            },
            "invalid provenance was accepted");
        expect(read_file(path) == before, "failed upsert modified the preset file");
    } catch (...) {
        std::filesystem::remove_all(directory);
        throw;
    }
    std::filesystem::remove_all(directory);
}

// Independent calibrations of one registry must all survive (RX-410): each upsert is a read-merge-replace of the
// whole file, so without exclusion the later replace drops the earlier writer's row.
void test_concurrent_upserts() {
    const std::filesystem::path directory =
        std::filesystem::temp_directory_path() /
        ("infernix-context-cost-race-" + std::to_string(test_process_id()));
    std::filesystem::remove_all(directory);
    std::filesystem::create_directories(directory);
    try {
        // A writer that starts while another holds the registry's lock does not run its read until the lock is
        // released: the forced interleaving where both would otherwise read the same bytes.
        {
            const std::filesystem::path path = directory / "held.json";
            const infernix::runtime::ContextCostIdentity first{.hardware_class    = "machine",
                                                               .prefill_signature = "first"};
            infernix::runtime::upsert_context_prefill_cost_atomic(path, first, prefill(11), R"({"w":0})");
            std::future<void> second;
            {
                const infernix::runtime::ContextCostRegistryLock held(path);
                second = std::async(std::launch::async, [&] {
                    infernix::runtime::upsert_context_prefill_cost_atomic(
                        path, {.hardware_class = "machine", .prefill_signature = "second"}, prefill(22),
                        R"({"w":1})");
                });
                expect(second.wait_for(std::chrono::milliseconds(300)) == std::future_status::timeout,
                       "an upsert ran while another writer held the registry lock");
                const std::string bytes = read_file(path);
                expect(infernix::runtime::parse_context_cost_presets(bytes, "held")[0].prefill.size() == 1,
                       "the waiting upsert changed the registry before the lock was released");
            }
            second.get();
            const auto parsed = infernix::runtime::parse_context_cost_presets(read_file(path), "held");
            expect(parsed.size() == 1 && parsed[0].prefill.size() == 2, "a queued upsert lost a row");
        }

        // Twelve writers released together, for several rounds: distinct prefill signatures, plus the transfer curve
        // written beside them. Every successful call's row must be in the final file.
        for (int round = 0; round < 6; ++round) {
            const std::filesystem::path path = directory / ("race-" + std::to_string(round) + ".json");
            constexpr int kWriters           = 12;
            std::latch start(kWriters);
            std::vector<std::thread> threads;
            std::vector<int> failed(kWriters, 0);
            for (int writer = 0; writer < kWriters; ++writer) {
                threads.emplace_back([&, writer] {
                    start.arrive_and_wait();
                    try {
                        if (writer == 0) {
                            infernix::runtime::upsert_context_transfer_cost_atomic(
                                path, "machine", transfer(500), R"({"suite":"transfer"})");
                        } else {
                            infernix::runtime::upsert_context_prefill_cost_atomic(
                                path,
                                {.hardware_class    = "machine",
                                 .prefill_signature = "sig-" + std::to_string(writer)},
                                prefill(100 + static_cast<std::uint64_t>(writer)), R"({"suite":"prefill"})");
                        }
                    } catch (const std::exception&) { failed[static_cast<std::size_t>(writer)] = 1; }
                });
            }
            for (std::thread& thread : threads) { thread.join(); }
            expect(std::all_of(failed.begin(), failed.end(), [](int value) { return value == 0; }),
                   "a concurrent upsert threw");
            const auto parsed = infernix::runtime::parse_context_cost_presets(read_file(path), "race");
            expect(parsed.size() == 1 && parsed[0].transfer.has_value() &&
                       parsed[0].transfer->at(0).batch_ns == 500 && parsed[0].prefill.size() == kWriters - 1,
                   "concurrent upserts of distinct rows lost an update");
        }

        // A refused update leaves the prior registry intact and releases the lock for the next writer.
        const std::filesystem::path path = directory / "failed.json";
        infernix::runtime::upsert_context_transfer_cost_atomic(path, "machine", transfer(5), R"({"run":1})");
        const std::string before = read_file(path);
        expect_throw(
            [&] {
                infernix::runtime::upsert_context_prefill_cost_atomic(
                    path, {.hardware_class = "machine", .prefill_signature = "sig"}, prefill(), "not-json");
            },
            "invalid provenance was accepted under the lock");
        expect(read_file(path) == before, "a failed upsert changed the registry");
        infernix::runtime::upsert_context_transfer_cost_atomic(path, "machine", transfer(6), R"({"run":2})");
        expect(infernix::runtime::parse_context_cost_presets(read_file(path), "failed")[0].transfer->at(0).batch_ns == 6,
               "an upsert after a failed one did not run");
    } catch (...) {
        std::filesystem::remove_all(directory);
        throw;
    }
    std::filesystem::remove_all(directory);
}

// A member name given twice in one object is refused with the file, the object and the key (RX-463): the DOM
// parse would keep the last value, and the next upsert would rewrite the file without the other.
void test_duplicate_members() {
    const auto coefficients = [](const std::string& chunk) {
        return R"({"schema_version":3,"artifact_type":"ninfer_context_cost_presets","machines":[{)"
               R"("hardware_class":"m","transfer":null,"prefill":[{"prefill_signature":"s","coefficients":{)" +
               chunk +
               R"("token_ns_q32":1,"attention_pair_ns_q32":1,"vision_item_ns":1,"vision_patch_ns_q32":1}}]}]})";
    };
    const std::string duplicated = coefficients(R"("chunk_ns":14,"chunk_ns":21,)");
    std::string message;
    try {
        (void)infernix::runtime::parse_context_cost_presets(duplicated, "hand-edited.json");
    } catch (const std::exception& error) { message = error.what(); }
    expect(message.find("hand-edited.json.machines[0].prefill[0].coefficients") != std::string::npos &&
               message.find("'chunk_ns'") != std::string::npos,
           "a repeated coefficient was not refused with its file, object and key");
    // The same names in distinct objects (and a single chunk_ns) remain valid.
    expect(infernix::runtime::parse_context_cost_presets(coefficients(R"("chunk_ns":14,)"), "ok.json")
                   .at(0)
                   .prefill.at(0)
                   .cost.chunk_ns == 14,
           "a registry without a repeated member was refused");

    const std::filesystem::path directory =
        std::filesystem::temp_directory_path() /
        ("infernix-context-cost-dup-" + std::to_string(test_process_id()));
    std::filesystem::remove_all(directory);
    std::filesystem::create_directories(directory);
    try {
        const std::filesystem::path path = directory / "dup.json";
        {
            std::ofstream out(path, std::ios::binary);
            out << duplicated;
        }
        expect_throw(
            [&] {
                infernix::runtime::upsert_context_prefill_cost_atomic(
                    path, {.hardware_class = "m", .prefill_signature = "other"}, prefill(), R"({"run":1})");
            },
            "an upsert accepted a registry with a repeated member");
        expect(read_file(path) == duplicated, "an upsert rewrote a registry with a repeated member");
    } catch (...) {
        std::filesystem::remove_all(directory);
        throw;
    }
    std::filesystem::remove_all(directory);
}

// A close that fails after the buffered write succeeded must not publish: the last good registry stays byte for
// byte, no temporary is left, and the next upsert runs (RX-464).
void test_close_failure_keeps_registry() {
    const std::filesystem::path directory =
        std::filesystem::temp_directory_path() /
        ("infernix-context-cost-close-" + std::to_string(test_process_id()));
    std::filesystem::remove_all(directory);
    std::filesystem::create_directories(directory);
    try {
        const std::filesystem::path path = directory / "registry.json";
        infernix::runtime::upsert_context_transfer_cost_atomic(path, "machine", transfer(5), R"({"run":1})");
        const std::string before = read_file(path);
        infernix::runtime::fail_next_context_cost_close_for_test();
        expect_throw(
            [&] {
                infernix::runtime::upsert_context_transfer_cost_atomic(path, "machine", transfer(9),
                                                                       R"({"run":2})");
            },
            "an upsert reported success after its close failed");
        expect(read_file(path) == before, "a failed close replaced the last good registry");
        std::size_t files = 0;
        for (const auto& entry : std::filesystem::directory_iterator(directory)) {
            (void)entry;
            ++files;
        }
        expect(files == 2, "a failed close left a temporary file beside the registry"); // registry + .lock
        infernix::runtime::upsert_context_transfer_cost_atomic(path, "machine", transfer(6), R"({"run":3})");
        expect(infernix::runtime::parse_context_cost_presets(read_file(path), "after")[0].transfer->at(0).batch_ns == 6,
               "an upsert after a failed close did not run");
    } catch (...) {
        std::filesystem::remove_all(directory);
        throw;
    }
    std::filesystem::remove_all(directory);
}

} // namespace

int main() {
    test_duplicate_members();
    test_close_failure_keeps_registry();
    test_hardware_class();
    test_host_link_class();
    test_schema_validation();
    test_resolution_and_atomic_upserts();
    test_concurrent_upserts();
    if (failures == 0) { std::cout << "ok\n"; }
    return failures == 0 ? 0 : 1;
}
