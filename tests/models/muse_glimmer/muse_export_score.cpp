#include "artifact/reader.h"
#include "artifact/schema.h"
#include "runtime/engine/muse_glimmer_instance.h"
#include "core/device.h"

#include <algorithm>
#include <bit>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <iterator>
#include <limits>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace {
using namespace infernix;
using namespace infernix::runtime;
using namespace infernix::models::muse_glimmer;
using Json = artifact::Json;
using Clock = std::chrono::steady_clock;
namespace fs = std::filesystem;

constexpr std::uint32_t kContext = 4096;
constexpr std::string_view kBatch = "muse-native-score-batch.v1";

[[nodiscard]] std::vector<std::uint32_t> numbers(const Json& v, std::uint32_t max_count,
                                                std::uint32_t exclusive, const char* label) {
    if (!v.is_array() || v.empty() || v.size() > max_count) { throw std::invalid_argument(label); }
    std::vector<std::uint32_t> out;
    out.reserve(v.size());
    for (const auto& value : v) {
        if (!value.is_number_integer()) { throw std::invalid_argument(label); }
        const auto n = artifact::require_u64(value, label);
        if (n >= exclusive) { throw std::invalid_argument(label); }
        out.push_back(static_cast<std::uint32_t>(n));
    }
    return out;
}

struct Fixture {
    std::string name;
    std::vector<std::uint32_t> ids, q;
};

[[nodiscard]] bool alnum(char c) {
    return (c >= 'a' && c <= 'z') || (c >= '0' && c <= '9');
}

[[nodiscard]] bool safe_name(std::string_view n) {
    if (n.empty() || n.size() > 64 || !alnum(n.front()) ||
        !std::ranges::all_of(n, [](char c) { return alnum(c) || c == '_' || c == '-'; })) {
        return false;
    }
    // Windows device names are not files even with a suffix.
    if (n == "con" || n == "prn" || n == "aux" || n == "nul") { return false; }
    return n.size() != 4 || (!n.starts_with("com") && !n.starts_with("lpt")) || n.back() < '1' || n.back() > '9';
}

[[nodiscard]] Fixture fixture_from(const Json& x, bool batch) {
    if (batch) { artifact::require_members(x, {"name","token_ids","query_positions"}, {}, "batch score case"); }
    else { artifact::require_members(x, {"token_ids","query_positions","candidates","top_k"}, {}, "score case"); }
    Fixture f;
    if (batch) {
        f.name = x.at("name").get<std::string>();
        if (!safe_name(f.name)) { throw std::invalid_argument("batch score case name is not a safe basename"); }
    }
    f.ids = numbers(x.at("token_ids"), kContext, kTargetVocabSize, "invalid prompt tokens");
    if (f.ids.size() < 2 || std::ranges::any_of(f.ids, [](auto id) { return id == 200091 || id == 200092; })) {
        throw std::invalid_argument("teacher-forced scoring requires text-only input and at least two tokens");
    }
    f.q = numbers(x.at("query_positions"), 48, static_cast<std::uint32_t>(f.ids.size() - 1),
                  "invalid query position: a query needs the existing token at position q+1");
    if (!std::ranges::is_sorted(f.q) || std::adjacent_find(f.q.begin(), f.q.end()) != f.q.end()) {
        throw std::invalid_argument("query positions must increase");
    }
    return f;
}

[[nodiscard]] Json read_fixture(const fs::path& path, std::uintmax_t max_bytes) {
    if (fs::file_size(path) > max_bytes) { throw std::invalid_argument("score fixture must be bounded"); }
    std::ifstream input(path, std::ios::binary);
    if (!input) { throw std::runtime_error("cannot open scoring fixture"); }
    const std::string json((std::istreambuf_iterator<char>(input)), std::istreambuf_iterator<char>());
    if (input.bad() || json.size() > max_bytes) { throw std::runtime_error("score fixture read failed"); }
    return artifact::parse_json(json, "Muse score parity fixture");
}

[[nodiscard]] std::string hex_id(const artifact::ArtifactId& id) {
    constexpr char hex[] = "0123456789abcdef";
    std::string out;
    for (auto b : id) {
        const auto x = std::to_integer<unsigned>(b);
        out.push_back(hex[x >> 4]);
        out.push_back(hex[x & 15]);
    }
    return out;
}

[[nodiscard]] double seconds(Clock::time_point from) {
    return std::chrono::duration<double>(Clock::now() - from).count();
}

[[nodiscard]] EngineOptions score_options(const fs::path& path, std::uint32_t chunk) {
    EngineOptions options;
    options.artifact_path = path;
    options.max_context = kContext;
    options.prefill_chunk = chunk;
    options.kv_capacity = KvCapacityPolicy::explicit_capacity(options.max_context);
    options.purpose = EnginePurpose::CausalScoring;
    return options;
}

void write_receipt(const fs::path& p, const Json& j) {
    std::ofstream receipt(p, std::ios::binary);
    receipt.exceptions(std::ios::failbit | std::ios::badbit);
    receipt << j.dump() << '\n';
    receipt.close();
}

[[nodiscard]] Json capture_case(ConstructedMuseGlimmer& loaded, const DeviceContext& device, const Fixture& f,
                                const fs::path& output) {
    const auto started = Clock::now();
    auto& instance = *loaded.instance;
    const std::vector<TokenId> tokens(f.ids.begin(), f.ids.end());
    ScoreOptions score;
    // This still exports the same full logits. The batch's independent FP64 gate computes NLL for measured rows.
    if (!f.name.empty()) { score.argmax_only = true; }
    for (const auto row : f.q) { score.logits_positions.push_back(row - f.q.front()); }
    // Causal scoring resets both the target logical cache and sequence frontier on entry and every exit.
    const auto result = instance.program->causal_score(instance.frontend.prepare_tokens(tokens), f.q.front() + 1, score);
    const double scoring_seconds = seconds(started);
    if (result.logits.size() != f.q.size() * kTargetVocabSize) {
        throw std::runtime_error("unexpected Infernix scoring row shape");
    }
    Json receipt = {
        {"architecture", loaded.load.architecture},
        {"projection_signature", loaded.load.prefill_signature},
        {"score_stage", "post_softcap_logits"}, {"dtype", "f32_le"}, {"vocab_size", kTargetVocabSize},
        {"query_positions", f.q}, {"prompt_token_count", f.ids.size()}, {"absolute_raw_ids", true},
        {"local_window", kTargetWindow}, {"prefill_chunk", loaded.load.prefill_chunk},
        {"max_context", loaded.options.max_context}, {"cuda_device", device.props.name},
        {"backend", "cuda"}, {"compute_capability", device.compute_capability()},
        {"scoring_seconds", scoring_seconds}
    };
    std::ofstream file(output, std::ios::binary);
    file.exceptions(std::ios::failbit | std::ios::badbit);
    file.write(reinterpret_cast<const char*>(result.logits.data()),
               static_cast<std::streamsize>(result.logits.size() * sizeof(float)));
    file.close();
    receipt["case_wall_seconds"] = seconds(started);
    return receipt;
}

int run_batch(const fs::path& target, const fs::path& input, const fs::path& output) {
    const auto batch = read_fixture(input, 4U << 20);
    artifact::require_members(batch, {"schema", "cases", "prefill_chunk"},
                              {"artifact_container_id", "projection_signature", "backend", "compute_capability", "cuda_device",
                               "prefill_attention_backend"},
                              "batch score input");
    const auto has_string = [](const Json& value, std::string_view expected) {
        return value.is_string() && std::string_view(value.get_ref<const std::string&>()) == expected;
    };
    if (!has_string(batch.at("schema"), kBatch)) { throw std::invalid_argument("unknown Muse quality batch protocol"); }
    const auto chunk = artifact::require_u64(batch.at("prefill_chunk"), "prefill chunk");
    if (chunk < 1 || chunk > kTargetWindow) { throw std::invalid_argument("unsupported prefill chunk"); }
    const auto& cases = batch.at("cases");
    if (!cases.is_array() || cases.empty() || cases.size() > 64) {
        throw std::invalid_argument("Muse quality batch needs 1..64 cases");
    }
    std::size_t row_count = 0;
    std::vector<Fixture> work;
    std::vector<std::string> names;
    work.reserve(cases.size());
    for (const auto& x : cases) {
        auto f = fixture_from(x, true);
        if (std::ranges::find(names, f.name) != names.end()) { throw std::invalid_argument("duplicate batch case name"); }
        row_count += f.q.size();
        names.push_back(f.name);
        work.push_back(std::move(f));
    }
    if (row_count > 1024) { throw std::invalid_argument("Muse quality batch exceeds 1024 full rows"); }
    const artifact::Reader reader(target);
    const auto id = hex_id(reader.artifact_id());
    if (batch.contains("artifact_container_id") && batch.at("artifact_container_id") != id) { throw std::invalid_argument("wrong Muse target artifact container ID"); }
    for (std::size_t i = 0; i < reader.directory().files.size(); ++i) { (void)reader.identity(i); }
    const auto started = Clock::now();
    const auto options = score_options(target, static_cast<std::uint32_t>(chunk));
    DeviceContext device(options.device);
    if (!fs::create_directory(output)) { throw std::invalid_argument("batch output directory must not already exist"); }
    auto loaded = construct_muse_glimmer(options, device);
    device.synchronize();
    const auto load_seconds = seconds(started);
    std::cerr << "Muse native batch: resident target ready, " << work.size() << " cases, " << row_count << " rows\n" << std::flush;
    for (std::size_t i = 0; i < work.size(); ++i) {
        const auto& f = work[i];
        auto receipt = capture_case(loaded, device, f, output / (f.name + ".f32"));
        receipt["case"] = f.name;
        receipt["ordinal"] = i;
        receipt["artifact_container_id"] = id;
        receipt["token_ids"] = f.ids;
        receipt["full_rows"] = f.q.size();
        write_receipt(output / (f.name + ".receipt.json"),receipt);
        std::cerr << "Muse native batch: " << (i+1) << '/' << work.size() << ' ' << f.name << " scored in "
                  << receipt.at("scoring_seconds") << " s\n" << std::flush;
    }
    const artifact::Reader after(target);
    if (after.artifact_id() != reader.artifact_id() || after.directory().files.size() != reader.directory().files.size()) {
        throw std::runtime_error("Muse artifact changed during capture");
    }
    for (std::size_t i = 0; i < reader.directory().files.size(); ++i) {
        if (!(after.identity(i) == reader.identity(i))) { throw std::runtime_error("Muse artifact file changed"); }
    }
    const Json finished = {{"schema", "muse-native-score-batch-result.v1"}, {"status", "complete"},
                           {"cases", names}, {"full_rows", row_count}, {"resident_model_loads", 1},
                           {"artifact_container_id", id},
                           {"projection_signature", loaded.load.prefill_signature}, {"backend", "cuda"},
                           {"compute_capability", device.compute_capability()}, {"cuda_device", device.props.name},
                           {"prefill_chunk", loaded.load.prefill_chunk},
                           {"startup_seconds", load_seconds}, {"wall_seconds", seconds(started)}};
    write_receipt(output / "batch.receipt.json",finished);
    std::cout << finished.dump() << '\n';
    return 0;
}
} // namespace

int main(int argc, char** argv) {
    using namespace infernix;
    using namespace infernix::runtime;
    try {
        static_assert(std::endian::native == std::endian::little && sizeof(float) == 4 &&
                      std::numeric_limits<float>::is_iec559);
        if (argc == 3 && std::string_view(argv[1]) == "--validate-fixture") {
            // Parse the same input contract, without selecting or initializing CUDA.
            const auto f = fixture_from(read_fixture(argv[2],1U<<20),false);
            const Json status = {{"schema","muse-native-score-fixture-validation.v1"},
                                 {"prompt_token_count",f.ids.size()}, {"query_positions",f.q},
                                 {"device_started",false}};
            std::cout << status.dump() << '\n';
            return 0;
        }
        if (argc == 5 && std::string_view(argv[1]) == "--batch") { return run_batch(argv[2], argv[3], argv[4]); }
        throw std::invalid_argument("usage: muse_export_score --batch <target.infernix> <batch.json> <new-output-directory>\n"
                                    "       muse_export_score --validate-fixture <case.json>");
    } catch (const std::exception& error) {
        std::cerr << "Muse scoring capture: " << error.what() << '\n';
        return 1;
    }
}
