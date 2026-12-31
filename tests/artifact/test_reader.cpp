#include "artifact/binder.h"
#include "artifact/formats.h"
#include "artifact/reader.h"
#include "artifact/fixture.h"
#include "artifact/materializer.h"
#include "core/direct_read_queue.h"
#include "core/weight_view.h"

#include <algorithm>
#include <array>
#include <bit>
#include <chrono>
#include <iostream>
#include <string>
#include <string_view>
#include <utility>

namespace {

using namespace infernix;
using namespace infernix::artifact;
using namespace infernix::test::artifact_fixture;

void file_set_and_bindings() {
    Fixture fixture;
    fixture.write(true);
    Reader reader(fixture.entry);
    const auto bytes = reader.read_object(reader.find("q5"));
    require(bytes.size() == 528 &&
                std::equal(bytes.begin(), bytes.end(), fixture.payload.begin() + 256),
            "cross-file parent bytes changed");
    require(reader.read_range(1344, 0).empty(), "empty terminal range failed");
    rejects([&] { (void)reader.read_range(1344, 1); }, "out-of-range read accepted");
    rejects([&] { (void)reader.geometry(reader.find("unused")); },
            "unknown selected encoding accepted");
    rejects([&] { (void)reader.read_range(1280, 64); }, "required missing part accepted");

    Binder binder(reader);
    const auto full = binder.parameter("matrix", {2, 130});
    const auto row  = binder.parameter("row", {1, 130});
    require(full.binding.parts[0].object == row.binding.parts[0].object, "shared parent lost");
    rejects([&] { (void)binder.parameter("matrix", {1, 260}); },
            "whole-object shape was silently reshaped");
    const auto reshaped = binder.parameter("row", {130});
    require(reshaped.binding.elements == 130, "Part reshape changed logical elements");
    const auto context =
        binder.values(binder.use("row", "context").auxiliaries.at("input_divisor"));
    const auto query = binder.values(binder.use("row", "query").auxiliaries.at("input_divisor"));
    require(std::bit_cast<std::uint32_t>(query.scalar_f32()) == 0x40000000 &&
                std::bit_cast<std::uint32_t>(context.scalar_f32()) == 0x40400000,
            "Use values were mixed");
    require(binder.use("row", "query").activation_policy == ActivationPolicy::AllowA4 &&
                binder.use("row", "context").activation_policy == ActivationPolicy::AllowA8,
            "Use policy changed");
    (void)binder.resource("text", "tokenizer.json");
    auto plan = std::move(binder).finish();
    require(plan.device_objects.size() == 1 && plan.device_capacity_bytes == 528 &&
                plan.host_objects.size() == 1,
            "selected parent deduplication or residency failed");
}

void geometry_and_views() {
    const std::array<std::uint16_t, 12> direct_words{
        0, 0x8000, 0x3f80, 0x4000, 0x4040, 0x4080, 0x40a0, 0x40c0, 0x40e0, 0x4100, 0x4110, 0x4120};
    const auto* direct_bytes = reinterpret_cast<const std::byte*>(direct_words.data());
    const WeightParent direct_parent{weight_geometry(QType::BF16, QuantLayout::Contiguous,
                                                     std::array<std::uint64_t, 3>{2, 2, 3}),
                                     direct_bytes};
    const WeightView direct_view{{2, 3}, {{&direct_parent, 3, 6}, {&direct_parent, 6, 9}}};
    const auto direct = native_weight(direct_view);
    require(direct.n == 2 && direct.k == 3 && direct.padded_shape[1] == 3 &&
                direct.qdata == direct_bytes + 6 && direct.payload == direct_bytes &&
                direct.payload_bytes == sizeof(direct_words),
            "Direct reshape lost its logical shape, element offset or owning parent");
    Fixture fixture;
    WeightParent parent{weight_geometry(QType::Q5_G64_FP16, QuantLayout::RowSplit,
                                        std::array<std::uint64_t, 2>{2, 130}),
                        fixture.payload.data() + 256};
    const WeightView row{{1, 130}, {{&parent, 130, 260}}};
    const auto planes = weight_row_planes(row.parts.front());
    require(parent.geometry.bytes == 528 && planes.codes == parent.data + 128 &&
                planes.high == parent.data + 288 && planes.scales == parent.data + 520,
            "Q5 view was interpreted as a standalone payload");
    const auto weight = native_weight(row);
    rejects<std::invalid_argument>([&] { (void)native_weight(WeightView{{2, 65}, row.parts}); },
                                   "quantized view changed K without preserving encoding groups");
    require(weight.qdata == planes.codes && weight.qhigh == planes.high &&
                weight.scales == planes.scales,
            "native RowSplit view lost its planes");
    require(std::to_integer<int>(planes.codes[0]) == 0x52 &&
                std::to_integer<int>(planes.scales[1]) == 0x40,
            "row view selected the wrong represented values");

    // RX-977: a ggml_tiles16_v1 matrix (Q4_K, 256-element blocks of 144 bytes; 48 rows of one block) is addressed
    // from its first tile, so a native Weight starts on a 16-row tile: rows 16-31 are tile 1, rows 1-16 are refused.
    std::vector<std::byte> tiled(48 * 144);
    const WeightParent tiled_parent{weight_geometry(QType::GGML_Q4_K, QuantLayout::GgmlTiles16,
                                                    std::array<std::uint64_t, 2>{48, 256}),
                                    tiled.data()};
    const auto tile_one = native_weight(WeightView{{16, 256}, {{&tiled_parent, 16 * 256, 32 * 256}}});
    require(tile_one.n == 16 && tile_one.qdata == tiled.data() + 16 * 144, "a tile-aligned tiled view starts at its tile");
    rejects<std::invalid_argument>(
        [&] { (void)native_weight(WeightView{{16, 256}, {{&tiled_parent, 1 * 256, 17 * 256}}}); },
        "a tiled ggml view starting inside a tile was accepted");

    std::vector<std::byte> fp8(16896);
    WeightParent fp8_parent{weight_geometry(QType::FP8_E4M3FN_ROW_BF16, QuantLayout::RowScale,
                                            std::array<std::uint64_t, 2>{256, 64}),
                            fp8.data()};
    WeightView fp8_rows{{128, 64}, {{&fp8_parent, 0, 128 * 64}}};
    require(weight_row_planes(fp8_rows.parts.front()).scales == fp8.data() + 16384,
            "FP8 view recomputed the parent scale base");
    rejects<std::invalid_argument>([&] { (void)native_weight(fp8_rows); },
                                   "complete-parent ABI accepted an FP8 submatrix");

    const auto mx = weight_geometry(QType::FP8_E4M3FN_G32_E8M0, QuantLayout::G32ScaleRows16,
                                    std::array<std::uint64_t, 2>{32, 64});
    for (unsigned r = 0; r < 32; ++r) {
        for (unsigned g = 0; g < 2; ++g) {
            require(weight_scale_offset(mx, r, g) == 2048 + (r / 16 * 2 + g) * 16 + r % 16, "MXFP8 tile scale");
        }
    }
    std::vector<std::byte> nvfp4(4612);
    WeightParent nv_parent{weight_geometry(QType::NVFP4, QuantLayout::BlockScaleK16M128x4,
                                           std::array<std::uint64_t, 2>{128, 64}),
                           nvfp4.data(), 2.0F};
    require(weight_scale_offset(nv_parent.geometry, 31, 0) == 4096 + 496 &&
                weight_scale_offset(nv_parent.geometry, 32, 0) == 4096 + 4,
            "NVFP4 parent swizzle origin was lost");
    const auto nv_rows = weight_row_planes({&nv_parent, 31 * 64, 33 * 64});
    require(nv_rows.swizzled_scales && nv_rows.row_begin == 31 &&
                nv_rows.scales == nvfp4.data() + 4096,
            "NVFP4 submatrix lost its parent coordinates");
    const WeightView complete{{128, 64}, {{&nv_parent, 0, 128 * 64}}};
    const auto query   = native_weight(complete, 3.0F);
    const auto context = native_weight(complete, 4.0F);
    require(query.weight_scale_divisor == 2 && query.input_scale_divisor == 3 &&
                context.input_scale_divisor == 4 && nv_parent.weight_scale_divisor == 2,
            "per-use native parameters changed the parent");
    std::vector<std::byte> kv_words(3 * 4608 + 4);
    WeightParent kv_parent{weight_geometry(QType::NVFP4, QuantLayout::BlockScaleK16M128x4,
                                           std::array<std::uint64_t, 2>{384, 64}), kv_words.data(), 5.0F};
    const auto kv = native_weight(WeightView{{256, 64}, {{&kv_parent, 128 * 64, 384 * 64}}}, 1.0F);
    require(kv.qdata == kv_words.data() + 4096 && kv.scales == kv_words.data() + 3 * 4096 + 512 &&
                kv.weight_scale_divisor == 5.0F && kv.n == 256 && kv.k == 64, "NVFP4 aligned KV slice");
    rejects<std::invalid_argument>([&] {
        (void)native_weight(WeightView{{128, 64}, {{&kv_parent, 64 * 64, 192 * 64}}});
    }, "NVFP4 slice started in a scale tile");
    rejects<std::invalid_argument>([&] {
        (void)native_weight(WeightView{{192, 64}, {{&kv_parent, 128 * 64, 320 * 64}}});
    }, "NVFP4 slice ended in a scale tile");

    // Flash-Next expert banks: sizes equal tools/artifact/layouts.py's.
    const auto bank = weight_geometry(QType::NVFP4_MUL, QuantLayout::ExpertRg16,
                                      std::array<std::uint64_t, 3>{3, 64, 32});
    require(bank.record_bytes == 3456 && bank.record_stride == 4096 && bank.scale_offset == 12288 &&
                bank.bytes == 12324 && bank.alignment == 4096,
            "expert bank geometry differs from the Python layout");
    const auto full = weight_geometry(QType::NVFP4_MUL, QuantLayout::ExpertRg16,
                                      std::array<std::uint64_t, 3>{512, 2560, 640});
    require(full.record_bytes == 2764800 && full.record_stride == 2764800 && full.bytes == 1415583744,
            "Flash-Next expert bank size differs from the Python layout");
    std::vector<std::byte> bank_bytes(bank.bytes);
    const WeightParent bank_parent{bank, bank_bytes.data()};
    const auto bank_planes = expert_bank_planes(bank_parent);
    require(bank_planes.experts == 3 && bank_planes.hidden == 64 && bank_planes.intermediate == 32 &&
                bank_planes.gate_up_bytes == 2304 &&
                reinterpret_cast<const std::byte*>(bank_planes.multipliers) == bank_bytes.data() + 12288,
            "expert bank planes lost their geometry");
    rejects<std::invalid_argument>(
        [&] { (void)weight_geometry(QType::NVFP4, QuantLayout::ExpertRg16, std::array<std::uint64_t, 3>{3, 64, 32}); },
        "expert bank layout accepted the divisor nvfp4 format");
    rejects<std::invalid_argument>(
        [&] { (void)weight_geometry(QType::NVFP4_MUL, QuantLayout::ExpertRg16, std::array<std::uint64_t, 3>{3, 64, 40}); },
        "expert bank layout accepted an intermediate size that is not a multiple of 16");

    // ggml expert banks take the gate/up formats the expert kernels decode (layouts.py GGML_EXPERT_GATE_UP_FORMATS):
    // an IQ3_S bank with IQ4_NL downs equals ggml_expert_geometry's record; the K-quants and the down formats as
    // gate/up are refused.
    const auto ggml_bank = weight_geometry(QType::GGML_IQ3_S, QuantLayout::GgmlExpertIq4Nl,
                                           std::array<std::uint64_t, 3>{2, 256, 256});
    require(ggml_bank.record_bytes == 2 * 256 * 110 + 256 * 8 * 18 && ggml_bank.record_stride == 94208,
            "ggml expert bank geometry differs from the Python layout");
    for (const QType gate_up : {QType::GGML_Q4_K, QType::GGML_Q5_K, QType::GGML_Q6_K, QType::GGML_Q8_0,
                                QType::GGML_IQ4_NL, QType::GGML_Q2_0, QType::GGML_Q5_0}) {
        rejects<std::invalid_argument>(
            [&] {
                (void)weight_geometry(gate_up, QuantLayout::GgmlExpertIq4Nl, std::array<std::uint64_t, 3>{2, 256, 256});
            },
            "ggml expert bank accepted a gate/up format the expert kernels do not decode");
    }

    // Block-FP8 banks (fp8_expert_b128_v1): the official Qwen3.8-Flash-Next-FP8 experts, sizes equal
    // tools/artifact/layouts.py's fp8_expert_geometry.
    const auto fp8_bank = weight_geometry(QType::FP8_E4M3FN_B128, QuantLayout::Fp8ExpertB128,
                                     std::array<std::uint64_t, 3>{512, 2560, 640});
    require(fp8_bank.record_bytes == 4915800 && fp8_bank.record_stride == 4919296 && fp8_bank.bytes == 512ULL * 4919296 &&
                fp8_bank.alignment == 4096 && fp8_bank.scale_bytes == 0,
            "block-FP8 expert bank size differs from the Python layout");
    const auto fp8_small = weight_geometry(QType::FP8_E4M3FN_B128, QuantLayout::Fp8ExpertB128,
                                           std::array<std::uint64_t, 3>{2, 256, 128});
    std::vector<std::byte> fp8_bytes(fp8_small.bytes);
    const auto fp8_planes = expert_bank_planes(WeightParent{fp8_small, fp8_bytes.data()});
    require(fp8_planes.record_bytes == 3 * 256 * 128 + 12 && fp8_planes.record_stride == 102400 &&
                fp8_planes.gate_row_bytes == 256 && fp8_planes.down_row_bytes == 128 &&
                fp8_planes.gate_up_bytes == 2 * 128 * 256 && fp8_planes.multipliers == nullptr &&
                fp8_planes.gate_up_format == QType::FP8_E4M3FN_B128 && fp8_planes.down_format == QType::FP8_E4M3FN_B128,
            "block-FP8 expert bank planes lost their geometry");
    rejects<std::invalid_argument>(
        [&] { (void)weight_geometry(QType::FP8_E4M3FN_B128, QuantLayout::Fp8ExpertB128, std::array<std::uint64_t, 3>{2, 256, 64}); },
        "block-FP8 expert bank accepted a partial 128 x 128 tile");
    rejects<std::invalid_argument>(
        [&] { (void)weight_geometry(QType::NVFP4_MUL, QuantLayout::Fp8ExpertB128, std::array<std::uint64_t, 3>{2, 256, 128}); },
        "block-FP8 expert bank layout accepted another format");

    // MXFP8 banks (mxfp8_expert_rg16_v1): Inkling 2 Mini's layers 20-23, sizes equal tools/artifact/layouts.py's
    // mxfp8_expert_geometry.
    const auto mx_bank = weight_geometry(QType::FP8_E4M3FN_G32_E8M0, QuantLayout::Mxfp8ExpertRg16,
                                         std::array<std::uint64_t, 3>{128, 2304, 1152});
    require(mx_bank.record_bytes == 8211456 && mx_bank.record_stride == 8212480 && mx_bank.bytes == 128ULL * 8212480 &&
                mx_bank.alignment == 4096 && mx_bank.scale_bytes == 0,
            "MXFP8 expert bank size differs from the Python layout");
    std::vector<std::byte> mx_bytes(mx_bank.bytes);
    const auto mx_planes = expert_bank_planes(WeightParent{mx_bank, mx_bytes.data()});
    require(mx_planes.experts == 128 && mx_planes.hidden == 2304 && mx_planes.intermediate == 1152 &&
                mx_planes.gate_up_bytes == 5474304 && mx_planes.record_stride == 8212480 &&
                mx_planes.multipliers == nullptr && mx_planes.gate_up_format == QType::FP8_E4M3FN_G32_E8M0 &&
                mx_planes.down_format == QType::FP8_E4M3FN_G32_E8M0,
            "MXFP8 expert bank planes lost their geometry");
    rejects<std::invalid_argument>(
        [&] { (void)weight_geometry(QType::FP8_E4M3FN_G32_E8M0, QuantLayout::Mxfp8ExpertRg16, std::array<std::uint64_t, 3>{2, 256, 48}); },
        "MXFP8 expert bank accepted a partial 32-element block");
    rejects<std::invalid_argument>(
        [&] { (void)weight_geometry(QType::FP8_E4M3FN_B128, QuantLayout::Mxfp8ExpertRg16, std::array<std::uint64_t, 3>{2, 256, 128}); },
        "MXFP8 expert bank layout accepted another format");

    // MXFP4 banks (mxfp4_expert_rg16_v1): Mistral 5's ungated latent experts, sizes equal tools/artifact/layouts.py's
    // mxfp4_expert_geometry (tests/artifact/test_mxfp4_expert.py: 3,342,336-byte records, already 4 KiB multiples),
    // and a small bank whose record is padded.
    const auto fp4_bank = weight_geometry(QType::MXFP4_E2M1_G32_E8M0, QuantLayout::Mxfp4ExpertRg16,
                                          std::array<std::uint64_t, 3>{512, 768, 4096});
    require(fp4_bank.record_bytes == 3342336 && fp4_bank.record_stride == 3342336 &&
                fp4_bank.bytes == 512ULL * 3342336 && fp4_bank.alignment == 4096 && fp4_bank.scale_bytes == 0 &&
                fp4_bank.group_size == 32,
            "MXFP4 expert bank size differs from the Python layout");
    const auto small_fp4 = weight_geometry(QType::MXFP4_E2M1_G32_E8M0, QuantLayout::Mxfp4ExpertRg16,
                                           std::array<std::uint64_t, 3>{3, 64, 96});
    require(small_fp4.record_bytes == 6528 && small_fp4.record_stride == 8192 && small_fp4.bytes == 3ULL * 8192,
            "a padded MXFP4 expert record differs from the Python layout");
    std::vector<std::byte> fp4_bytes(fp4_bank.bytes);
    const auto fp4_planes = expert_bank_planes(WeightParent{fp4_bank, fp4_bytes.data()});
    require(fp4_planes.experts == 512 && fp4_planes.hidden == 768 && fp4_planes.intermediate == 4096 &&
                fp4_planes.gate_up_bytes == 1671168 && fp4_planes.record_stride == 3342336 &&
                fp4_planes.multipliers == nullptr && fp4_planes.gate_up_format == QType::MXFP4_E2M1_G32_E8M0 &&
                fp4_planes.down_format == QType::MXFP4_E2M1_G32_E8M0,
            "MXFP4 expert bank planes lost their geometry");
    rejects<std::invalid_argument>(
        [&] { (void)weight_geometry(QType::MXFP4_E2M1_G32_E8M0, QuantLayout::Mxfp4ExpertRg16, std::array<std::uint64_t, 3>{2, 48, 64}); },
        "MXFP4 expert bank accepted a partial 32-element block");
    rejects<std::invalid_argument>(
        [&] { (void)weight_geometry(QType::FP8_E4M3FN_G32_E8M0, QuantLayout::Mxfp4ExpertRg16, std::array<std::uint64_t, 3>{2, 256, 128}); },
        "MXFP4 expert bank layout accepted another format");
}

void invalid_directories() {
    Fixture fixture;
    const auto bad = [&](auto mutate) {
        Json root = fixture.root;
        mutate(root);
        rejects([&] { (void)parse_directory(root, "model.ninfer"); }, "invalid directory accepted");
    };
    bad([](Json& root) { root["bindings"]["row"]["parts"][0]["range"] = {129, 261}; });
    bad([](Json& root) { root["uses"].push_back(root["uses"][0]); });
    bad([](Json& root) { root["objects"][1]["offset"] = 4; });
    bad([](Json& root) { root["objects"][2]["id"] = "q5"; });
    bad([](Json& root) { root["files"][1]["path"] = "../other"; });
#ifdef _WIN32
    bad([](Json& root) { root["files"][1]["path"] = "C:other"; }); // the C: drive's current folder, not the entry's
#endif
    bad([](Json& root) { root["files"][1]["payload_bytes"] = 1.5; });
    bad([](Json& root) { root["components"]["text"]["resources"]["tokenizer.json"] = "q5"; });
    rejects([] { (void)parse_json("{\"a\":{\"x\":1,\"x\":2}}", "duplicate"); },
            "duplicate JSON key accepted");
    rejects([] { (void)parse_json("{\"x\":[1],\"y\":{},\"x\":2}", "duplicate"); },
            "duplicate top-level JSON key accepted");
    rejects([] { (void)parse_json("{\"x\":1,", "truncated"); }, "truncated JSON accepted");
    {
        // A name may repeat across objects, only not within one.
        const Json siblings = parse_json("[{\"x\":1},{\"x\":2,\"y\":{\"x\":3}}]", "siblings");
        require(siblings[1]["y"]["x"] == 3, "a member name repeated across objects was refused");
    }
    {
        // Linear in the object count: a directory's bindings are siblings (32,713 in the 35B-A3B
        // artifact), and a quadratic duplicate check took 8.8 s on that one.
        std::string many = "[";
        for (int i = 0; i < 100000; ++i) many += (i ? ",{\"id\":" : "{\"id\":") + std::to_string(i) + ",\"parts\":[]}";
        many += "]";
        const auto start  = std::chrono::steady_clock::now();
        const Json parsed = parse_json(many, "many objects");
        const double seconds =
            std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
        require(parsed.size() == 100000 && seconds < 10.0, "100,000 sibling objects did not parse within 10 s");
    }
    fixture.write();
    {
        std::fstream file(fixture.entry, std::ios::binary | std::ios::in | std::ios::out);
        file.seekp(7);
        file.put(2);
    }
    rejects([&] { Reader reader(fixture.entry); }, "v2 magic accepted");
    fixture.write();
    {
        std::fstream file(fixture.directory / "weights-second.bin",
                          std::ios::binary | std::ios::in | std::ios::out);
        file.seekp(16);
        file.put(0);
    }
    // A mapped file cannot be truncated or resized while its section is open (Windows returns
    // ERROR_USER_MAPPED_FILE), so every rewrite happens with no Reader alive.
    {
        Reader wrong_part(fixture.entry);
        rejects([&] { (void)wrong_part.read_object(wrong_part.find("q5")); },
                "foreign continuation accepted");
    }
    fixture.write();
#ifdef _WIN32
    std::filesystem::resize_file(fixture.entry, std::filesystem::file_size(fixture.entry) - 1);
    rejects([&] {
        Reader shortened(fixture.entry);
        (void)shortened.read_range(499, 1);
    }, "truncated entry was accepted");
#else
    // POSIX permits resizing under an open mapping, so the read-time EOF check runs there.
    Reader shortened(fixture.entry);
    std::filesystem::resize_file(fixture.entry, std::filesystem::file_size(fixture.entry) - 1);
    rejects([&] { (void)shortened.read_range(499, 1); }, "premature EOF accepted");
#endif
}

// Load-time forms (Mistral 5 design §6.3), as tools/artifact/schema.py's load_forms reads them: distinct known
// forms of a parameter bound here to BF16 words in whole 32-element groups; mxfp8_stored_v1 binds one BF16 scale word
// a 32 weights as its weight_scale auxiliary.
void load_forms() {
    const auto tensor = [](const char* id, Json shape, const char* format, std::uint64_t offset, std::uint64_t bytes) {
        return Json{{"id", id},         {"kind", "tensor"}, {"shape", std::move(shape)}, {"format", format},
                    {"layout", "contiguous_le_v1"}, {"offset", offset}, {"bytes", bytes}};
    };
    const Json base = {
        {"components", {{"text", {{"config", Json::object()}}}}},
        {"objects", Json::array({tensor("w", {2, 64}, "bf16", 0, 256), tensor("w_scale", {2, 2}, "bf16", 256, 8),
                                 tensor("f", {2, 64}, "fp32", 512, 512)})},
        {"bindings",
         {{"weight", {{"object", "w"}}},
          {"float", {{"object", "f"}}},
          {"half", {{"parts", Json::array({{{"object", "w"}, {"range", {64, 128}}}})}}}}},
        {"uses", Json::array({{{"parameter", "weight"},
                               {"input", "input"},
                               {"load_forms", {"q8_g32_canonical_v1", "mxfp8_stored_v1"}},
                               {"auxiliaries", {{"weight_scale", {{"object", "w_scale"}}}}}}})},
        {"files", Json::array({{{"path", nullptr}, {"payload_bytes", 1024}}})}};
    const auto directory = parse_directory(base, "model.infernix");
    const auto& use      = directory.uses.at({"weight", "input"});
    require(use.load_forms == std::vector{LoadForm::Q8G32Canonical, LoadForm::Mxfp8Stored},
            "load forms were not read in order");
    {
        Json root = base;
        root["uses"].push_back({{"parameter", "half"}, {"input", "input"}, {"load_forms", {"q8_g32_canonical_v1"}}});
        require(parse_directory(root, "model.infernix").uses.at({"half", "input"}).load_forms ==
                    std::vector{LoadForm::Q8G32Canonical},
                "whole groups inside a BF16 object were refused");
        // A second Use of the parameter (a head read by two inputs) must declare the same forms.
        root["uses"].push_back({{"parameter", "half"}, {"input", "mtp"}, {"load_forms", {"q8_g32_canonical_v1"}}});
        (void)parse_directory(root, "model.infernix");
        root["uses"].back().erase("load_forms");
        rejects([&] { (void)parse_directory(root, "model.infernix"); }, "Uses of one parameter with different forms");
    }
    const auto bad = [&](const char* what, auto mutate) {
        Json root = base;
        mutate(root["uses"][0], root);
        rejects([&] { (void)parse_directory(root, "model.infernix"); }, what);
    };
    bad("an unknown load form", [](Json& u, Json&) { u["load_forms"] = {"q4_g64"}; });
    bad("empty load forms", [](Json& u, Json&) { u["load_forms"] = Json::array(); });
    bad("a duplicate load form", [](Json& u, Json&) { u["load_forms"] = {"mxfp8_stored_v1", "mxfp8_stored_v1"}; });
    bad("mxfp8_stored_v1 without scales", [](Json& u, Json&) { u.erase("auxiliaries"); });
    bad("a scale count that would wrap to the right size", [](Json&, Json& root) {
        root["objects"][1]["shape"] = {(1ULL << 59) + 4};
    });
    bad("a scale plane of the wrong size", [](Json& u, Json&) {
        u["auxiliaries"]["weight_scale"] = {{"parts", Json::array({{{"object", "w_scale"}, {"range", {0, 3}}}})}};
    });
    bad("load forms on FP32 words", [](Json& u, Json&) { u["parameter"] = "float"; });
    bad("a part that splits a group", [](Json& u, Json& root) {
        u["parameter"]   = "half";
        u["load_forms"]  = {"q8_g32_canonical_v1"};
        root["bindings"]["half"]["parts"][0]["range"] = {48, 112};
    });
}

// RX-385: the identity a Reader records for each file comes from the handle it validated, and it is what the streamed
// expert tier compares when it opens the same path again: unchanged files open, a continuation replaced after the
// Reader validated it (a new file renamed over the path) is refused naming the file.
// RX-1031: a continuation named outside ASCII (Han characters and an emoji, UTF-8 in the directory) is found by its
// UTF-8 name, not through the narrow code page.
void utf8_continuation_names() {
    Fixture fixture;
    fixture.root["files"][1]["path"] = "\xE6\xAC\x8A\xE9\x87\x8D-\xF0\x9F\x98\x80.bin"; // 權重-😀.bin
    fixture.write();
    Reader reader(fixture.entry);
    const auto bytes = reader.read_object(reader.find("q5"));
    require(!bytes.empty(), "a continuation named in UTF-8 was not read");
    require(reader.file_path(1).filename().u8string() == u8"權重-\U0001F600.bin",
            "a continuation named in UTF-8 resolved to another file name");
}

void replaced_continuation_is_detected() {
    Fixture fixture;
    fixture.write(true);
    const auto part = fixture.directory / "weights-second.bin";
    std::vector<FileIdentity> validated;
    {
        Reader reader(fixture.entry);
        (void)reader.read_object(reader.find("q5")); // opens the entry and the continuation
        validated = {reader.identity(0), reader.identity(1)};
    }
    {
        Reader again(fixture.entry);
        (void)again.read_object(again.find("q5"));
        require(again.identity(0) == validated[0] && again.identity(1) == validated[1], "an unchanged file changed identity");
    }
    {
        DirectReadQueue queue;
        (void)queue.open(fixture.entry, validated[0]);
        (void)queue.open(part, validated[1]); // unchanged files open
    }
    const auto replacement = fixture.directory / "weights-second.bin.new";
    std::filesystem::copy_file(part, replacement);
    std::filesystem::rename(replacement, part);
    DirectReadQueue queue;
    rejects<std::runtime_error>([&] { (void)queue.open(part, validated[1]); },
                                "a continuation replaced after validation was opened by the streamed reader");
    (void)queue.open(fixture.entry, validated[0]); // the entry was not replaced
    Reader replaced(fixture.entry);
    (void)replaced.read_object(replaced.find("q5"));
    require(replaced.identity(1) != validated[1], "a replaced continuation kept its identity in a new Reader");
}

} // namespace

// RX-1097: pins that come only after the load (no pinned weights, a packed embedding's pinned block later) meet the
// reserve check as the load's own do; nothing pinned at all needs no check.
void later_pins_meet_the_reserve() {
    constexpr std::uint64_t gib = std::uint64_t{1} << 30;
    MaterializationPlan plan;
    plan.host_reserve_bytes = 4 * gib;
    require(pinned_shortfall(plan, 1 * gib).empty(), "nothing pinned needs no check");
    plan.later_pinned_bytes = 10 * gib;
    require(!pinned_shortfall(plan, 12 * gib).empty(), "later pins alone past the reserve were not refused");
    require(pinned_shortfall(plan, 14 * gib).empty(), "later pins exactly within the reserve were refused");
    plan.host_reserve_bytes = UINT64_MAX;
    require(!pinned_shortfall(plan, 14 * gib).empty(), "overflowing reserve was accepted");
}

int main(int argc, char** argv) {
    // --ggml-expert-geometry LAYOUT FORMAT ...: the C++ geometry of a (2, 256, 256) bank for each pair, one line each
    // ("LAYOUT FORMAT record_bytes record_stride", or "LAYOUT FORMAT refused"), for ggml_expert_interop.py to compare
    // with tools/artifact/layouts.py.
    if (argc >= 2 && std::string_view{argv[1]} == "--ggml-expert-geometry") {
        for (int i = 2; i + 1 < argc; i += 2) {
            std::cout << argv[i] << ' ' << argv[i + 1] << ' ';
            try {
                const auto geometry = weight_geometry(parse_format(argv[i + 1]), parse_layout(argv[i]),
                                                      std::array<std::uint64_t, 3>{2, 256, 256});
                std::cout << geometry.record_bytes << ' ' << geometry.record_stride << '\n';
            } catch (const std::exception&) { std::cout << "refused\n"; }
        }
        return 0;
    }
    try {
        file_set_and_bindings();
        geometry_and_views();
        invalid_directories();
        load_forms();
        replaced_continuation_is_detected();
        utf8_continuation_names();
        later_pins_meet_the_reserve();
        // Optional production-writer fixture or explicitly selected real artifact.
        if (argc == 2) {
            Reader reader(argv[1]);
            std::uint64_t bytes = 0;
            for (std::size_t i = 0; i < reader.directory().objects.size(); ++i) {
                reader.validate_object({i});
                bytes =
                    checked_add(bytes, object_bytes(reader.directory().objects[i]), "object bytes");
            }
            std::cout << "v3 objects=" << reader.directory().objects.size() << " bytes=" << bytes
                      << '\n';
        }
        std::cout << "artifact reader and binding checks passed\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
