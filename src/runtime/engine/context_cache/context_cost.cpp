#include "runtime/engine/context_cache/context_cost.h"

#include <nlohmann/json.hpp>

#include "core/temporary_sibling.h"

#include <algorithm>
#include <atomic>
#include <cctype>
#include <fstream>
#include <iterator>
#include <limits>
#include <stdexcept>
#include <system_error>
#include <unordered_set>
#include <utility>

#ifdef _WIN32
#    ifndef NOMINMAX
#        define NOMINMAX
#    endif
#    ifndef WIN32_LEAN_AND_MEAN
#        define WIN32_LEAN_AND_MEAN
#    endif
#    include <windows.h>
#else
#    include <fcntl.h>
#    include <sys/file.h>
#    include <unistd.h>
#endif

namespace infernix::runtime {

const std::array<ContextTransferCost, 3>& generic_context_transfer_cost();
const ContextPrefillCost& generic_context_prefill_cost();
const std::vector<ContextCostMachinePreset>& compiled_context_cost_defaults();

namespace {

using Json = nlohmann::json;

// Test seam: makes the next registry write report a close failure after its buffered write succeeded.
std::atomic<bool> g_fail_next_close{false};

void require_object(const Json& value, std::string_view context) {
    if (!value.is_object()) {
        throw std::invalid_argument(std::string(context) + " must be an object");
    }
}

void require_exact_members(const Json& value, std::initializer_list<std::string_view> required,
                           std::initializer_list<std::string_view> optional,
                           std::string_view context) {
    require_object(value, context);
    for (const std::string_view member : required) {
        if (!value.contains(std::string(member))) {
            throw std::invalid_argument(std::string(context) + " is missing '" +
                                        std::string(member) + "'");
        }
    }
    for (auto it = value.begin(); it != value.end(); ++it) {
        const std::string_view member = it.key();
        const bool known = std::find(required.begin(), required.end(), member) != required.end() ||
                           std::find(optional.begin(), optional.end(), member) != optional.end();
        if (!known) {
            throw std::invalid_argument(std::string(context) + " contains unknown member '" +
                                        std::string(member) + "'");
        }
    }
}

std::uint64_t require_u64(const Json& value, std::string_view context) {
    if (value.is_number_unsigned()) { return value.get<std::uint64_t>(); }
    if (value.is_number_integer()) {
        const std::int64_t parsed = value.get<std::int64_t>();
        if (parsed >= 0) { return static_cast<std::uint64_t>(parsed); }
    }
    throw std::invalid_argument(std::string(context) + " must be an unsigned integer");
}

std::string require_nonempty_string(const Json& value, std::string_view context) {
    if (!value.is_string() || value.get_ref<const std::string&>().empty()) {
        throw std::invalid_argument(std::string(context) + " must be a nonempty string");
    }
    return value.get<std::string>();
}

void validate_transfer(const std::array<ContextTransferCost, 3>& transfer,
                       std::string_view context) {
    for (std::size_t index = 0; index < transfer.size(); ++index) {
        const ContextTransferCost& value = transfer[index];
        if (value.batch_ns == 0 && value.operation_ns == 0 && value.ns_per_byte_q32 == 0) {
            throw std::invalid_argument(std::string(context) + "[" + std::to_string(index) +
                                        "] has no measurable cost");
        }
    }
}

void validate_prefill(const ContextPrefillCost& prefill, std::string_view context) {
    if (prefill.chunk_ns == 0 && prefill.token_ns_q32 == 0 && prefill.attention_pair_ns_q32 == 0) {
        throw std::invalid_argument(std::string(context) + " has no text cost");
    }
    if (prefill.vision_item_ns == 0 && prefill.vision_patch_ns_q32 == 0) {
        throw std::invalid_argument(std::string(context) + " has no Vision cost");
    }
}

ContextTransferCost parse_transfer_direction(const Json& value, std::string_view context) {
    require_exact_members(value, {"batch_ns", "operation_ns", "ns_per_byte_q32"}, {}, context);
    ContextTransferCost result{
        .batch_ns = require_u64(value.at("batch_ns"), std::string(context) + ".batch_ns"),
        .operation_ns =
            require_u64(value.at("operation_ns"), std::string(context) + ".operation_ns"),
        .ns_per_byte_q32 =
            require_u64(value.at("ns_per_byte_q32"), std::string(context) + ".ns_per_byte_q32"),
    };
    if (result.batch_ns == 0 && result.operation_ns == 0 && result.ns_per_byte_q32 == 0) {
        throw std::invalid_argument(std::string(context) + " has no measurable cost");
    }
    return result;
}

std::array<ContextTransferCost, 3> parse_transfer(const Json& value, std::string_view context) {
    require_exact_members(value, {"d2h", "h2d", "d2d"}, {}, context);
    return {
        parse_transfer_direction(value.at("d2h"), std::string(context) + ".d2h"),
        parse_transfer_direction(value.at("h2d"), std::string(context) + ".h2d"),
        parse_transfer_direction(value.at("d2d"), std::string(context) + ".d2d"),
    };
}

ContextPrefillCost parse_prefill(const Json& value, std::string_view context) {
    require_exact_members(value,
                          {"chunk_ns", "token_ns_q32", "attention_pair_ns_q32", "vision_item_ns",
                           "vision_patch_ns_q32"},
                          {}, context);
    ContextPrefillCost result{
        .chunk_ns = require_u64(value.at("chunk_ns"), std::string(context) + ".chunk_ns"),
        .token_ns_q32 =
            require_u64(value.at("token_ns_q32"), std::string(context) + ".token_ns_q32"),
        .attention_pair_ns_q32 = require_u64(value.at("attention_pair_ns_q32"),
                                             std::string(context) + ".attention_pair_ns_q32"),
        .vision_item_ns =
            require_u64(value.at("vision_item_ns"), std::string(context) + ".vision_item_ns"),
        .vision_patch_ns_q32 = require_u64(value.at("vision_patch_ns_q32"),
                                           std::string(context) + ".vision_patch_ns_q32"),
    };
    validate_prefill(result, context);
    return result;
}

Json transfer_direction_json(const ContextTransferCost& value) {
    return Json{{"batch_ns", value.batch_ns},
                {"operation_ns", value.operation_ns},
                {"ns_per_byte_q32", value.ns_per_byte_q32}};
}

Json transfer_json(const std::array<ContextTransferCost, 3>& value) {
    return Json{{"d2h", transfer_direction_json(value[0])},
                {"h2d", transfer_direction_json(value[1])},
                {"d2d", transfer_direction_json(value[2])}};
}

Json prefill_json(const ContextPrefillCost& value) {
    return Json{{"chunk_ns", value.chunk_ns},
                {"token_ns_q32", value.token_ns_q32},
                {"attention_pair_ns_q32", value.attention_pair_ns_q32},
                {"vision_item_ns", value.vision_item_ns},
                {"vision_patch_ns_q32", value.vision_patch_ns_q32}};
}

std::string read_text_file(const std::filesystem::path& path) {
    std::ifstream input(path, std::ios::binary);
    if (!input) {
        throw std::runtime_error("failed to open context-cost preset file: " + path.string());
    }
    return std::string(std::istreambuf_iterator<char>(input), std::istreambuf_iterator<char>());
}

// Refuses a member name repeated within one object, in one pass over the text. The DOM parse keeps
// only the last of the repeated values, so a hand-edited coefficient given twice would silently
// take the later one and the next calibration upsert would rewrite the file without the other. Each
// object is its own scope: the same name in distinct objects is ordinary.
class DuplicateMemberCheck {
  public:
    explicit DuplicateMemberCheck(std::string_view source_name) : source_(source_name) {}

    bool null() { return value(); }
    bool boolean(bool) { return value(); }
    bool number_integer(Json::number_integer_t) { return value(); }
    bool number_unsigned(Json::number_unsigned_t) { return value(); }
    bool number_float(Json::number_float_t, const Json::string_t&) { return value(); }
    bool string(Json::string_t&) { return value(); }
    bool binary(Json::binary_t&) { return value(); }
    bool start_object(std::size_t) {
        frames_.push_back(Frame{.is_array = false, .path = next_path()});
        return true;
    }
    bool key(Json::string_t& name) {
        Frame& frame = frames_.back();
        if (!frame.keys.insert(name).second) {
            throw std::invalid_argument("invalid context-cost preset JSON in " + source_ + ": " +
                                        frame.path + " repeats member '" + name + "'");
        }
        frame.current = name;
        return true;
    }
    bool end_object() { return end(); }
    bool start_array(std::size_t) {
        frames_.push_back(Frame{.is_array = true, .path = next_path()});
        return true;
    }
    bool end_array() { return end(); }
    // The DOM parse that follows reports a syntax error with its position.
    bool parse_error(std::size_t, const std::string&, const nlohmann::detail::exception&) {
        return false;
    }

  private:
    struct Frame {
        bool is_array = false;
        std::string path;
        std::unordered_set<std::string> keys;
        std::string current;
        std::size_t index = 0;
    };

    // The path of the value that starts now, and the parent's position moved past it.
    std::string next_path() {
        if (frames_.empty()) { return source_; }
        Frame& parent = frames_.back();
        return parent.is_array ? parent.path + "[" + std::to_string(parent.index++) + "]"
                               : parent.path + "." + parent.current;
    }
    bool value() {
        if (!frames_.empty() && frames_.back().is_array) { ++frames_.back().index; }
        return true;
    }
    bool end() {
        frames_.pop_back();
        return true;
    }

    std::string source_;
    std::vector<Frame> frames_;
};

Json parse_document(std::string_view text, std::string_view source_name) {
    try {
        DuplicateMemberCheck check(source_name);
        (void)Json::sax_parse(text.begin(), text.end(), &check);
        return Json::parse(text.begin(), text.end());
    } catch (const Json::exception& error) {
        throw std::invalid_argument("invalid context-cost preset JSON in " +
                                    std::string(source_name) + ": " + error.what());
    }
}

const ContextCostMachinePreset* find_machine(const std::vector<ContextCostMachinePreset>& presets,
                                             std::string_view hardware_class) noexcept {
    const auto found = std::find_if(presets.begin(), presets.end(), [&](const auto& preset) {
        return preset.hardware_class == hardware_class;
    });
    return found == presets.end() ? nullptr : &*found;
}

const ContextPrefillPreset* find_prefill(const ContextCostMachinePreset& machine,
                                         std::string_view prefill_signature) noexcept {
    const auto found =
        std::find_if(machine.prefill.begin(), machine.prefill.end(), [&](const auto& preset) {
            return preset.prefill_signature == prefill_signature;
        });
    return found == machine.prefill.end() ? nullptr : &*found;
}

void validate_presets(const std::vector<ContextCostMachinePreset>& presets,
                      std::string_view context) {
    for (std::size_t machine_index = 0; machine_index < presets.size(); ++machine_index) {
        const ContextCostMachinePreset& machine = presets[machine_index];
        const std::string machine_context =
            std::string(context) + ".machines[" + std::to_string(machine_index) + "]";
        if (machine.hardware_class.empty()) {
            throw std::invalid_argument(machine_context + ".hardware_class is empty");
        }
        if (machine.transfer) {
            validate_transfer(*machine.transfer, machine_context + ".transfer");
        }
        if (!machine.transfer && machine.prefill.empty()) {
            throw std::invalid_argument(machine_context + " contains no cost data");
        }
        for (std::size_t prior = 0; prior < machine_index; ++prior) {
            if (presets[prior].hardware_class == machine.hardware_class) {
                throw std::invalid_argument("duplicate context-cost hardware_class: " +
                                            machine.hardware_class);
            }
        }
        for (std::size_t prefill_index = 0; prefill_index < machine.prefill.size();
             ++prefill_index) {
            const ContextPrefillPreset& prefill = machine.prefill[prefill_index];
            if (prefill.prefill_signature.empty()) {
                throw std::invalid_argument(machine_context + ".prefill has an empty identity");
            }
            validate_prefill(prefill.cost, machine_context + ".prefill[" +
                                               std::to_string(prefill_index) + "].coefficients");
            for (std::size_t prior = 0; prior < prefill_index; ++prior) {
                if (machine.prefill[prior].prefill_signature == prefill.prefill_signature) {
                    throw std::invalid_argument(
                        "duplicate context-cost prefill identity: " + machine.hardware_class + "/" +
                        prefill.prefill_signature);
                }
            }
        }
    }
}

Json parse_provenance(std::string_view provenance_json) {
    Json provenance;
    try {
        provenance = Json::parse(provenance_json.begin(), provenance_json.end());
    } catch (const Json::exception& error) {
        throw std::invalid_argument(std::string("invalid context-cost provenance JSON: ") +
                                    error.what());
    }
    if (!provenance.is_object()) {
        throw std::invalid_argument("context-cost provenance must be an object");
    }
    return provenance;
}

Json load_or_create_document(const std::filesystem::path& path) {
    if (!std::filesystem::exists(path)) {
        return Json{{"schema_version", 3},
                    {"artifact_type", "ninfer_context_cost_presets"},
                    {"machines", Json::array()}};
    }
    const std::string text = read_text_file(path);
    (void)parse_context_cost_presets(text, path.string());
    return parse_document(text, path.string());
}

Json& find_or_append_machine(Json& document, std::string_view hardware_class) {
    for (Json& machine : document.at("machines")) {
        if (machine.at("hardware_class").get_ref<const std::string&>() == hardware_class) {
            return machine;
        }
    }
    document.at("machines")
        .push_back(Json{
            {"hardware_class", hardware_class}, {"transfer", nullptr}, {"prefill", Json::array()}});
    return document.at("machines").back();
}

void write_document_atomic(const std::filesystem::path& path, const Json& document) {
    const std::string serialized = document.dump(2) + '\n';
    (void)parse_context_cost_presets(serialized, "generated context-cost presets");
    if (!path.parent_path().empty()) { std::filesystem::create_directories(path.parent_path()); }

    // The temporary is removed by its destructor unless the rename published it.
    TemporarySibling temporary(path);
    {
        std::ofstream output(temporary.path(), std::ios::binary | std::ios::trunc);
        if (!output) {
            throw std::runtime_error("failed to open temporary context-cost preset: " +
                                     temporary.path().string());
        }
        output.write(serialized.data(), static_cast<std::streamsize>(serialized.size()));
        // Closed and checked before the rename: a flush or close that fails after a successful
        // buffered write would otherwise publish a short file over the last good registry (RX-132
        // is the same failure class in the prefix cache's saves).
        output.close();
        if (output.fail() || g_fail_next_close.exchange(false)) {
            throw std::runtime_error("failed to write temporary context-cost preset: " +
                                     temporary.path().string());
        }
    }
    temporary.publish();
}

} // namespace

void fail_next_context_cost_close_for_test() noexcept { g_fail_next_close.store(true); }

ContextCostRegistryLock::ContextCostRegistryLock(const std::filesystem::path& registry_path) {
    if (registry_path.empty()) { throw std::invalid_argument("context-cost preset output is empty"); }
    if (!registry_path.parent_path().empty()) {
        std::filesystem::create_directories(registry_path.parent_path());
    }
    std::filesystem::path lock_path = registry_path;
    lock_path += ".lock";
#ifdef _WIN32
    const HANDLE file = ::CreateFileW(lock_path.c_str(), GENERIC_READ | GENERIC_WRITE,
                                      FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE, nullptr,
                                      OPEN_ALWAYS, FILE_ATTRIBUTE_NORMAL, nullptr);
    if (file == INVALID_HANDLE_VALUE) {
        throw std::runtime_error("failed to open context-cost registry lock: " + lock_path.string());
    }
    OVERLAPPED range{};
    if (::LockFileEx(file, LOCKFILE_EXCLUSIVE_LOCK, 0, 1, 0, &range) == 0) {
        ::CloseHandle(file);
        throw std::runtime_error("failed to lock context-cost registry: " + lock_path.string());
    }
    handle_ = reinterpret_cast<std::intptr_t>(file);
#else
    const int file = ::open(lock_path.c_str(), O_RDWR | O_CREAT | O_CLOEXEC, 0644);
    if (file < 0) {
        throw std::runtime_error("failed to open context-cost registry lock: " + lock_path.string());
    }
    if (::flock(file, LOCK_EX) != 0) {
        ::close(file);
        throw std::runtime_error("failed to lock context-cost registry: " + lock_path.string());
    }
    handle_ = file;
#endif
}

ContextCostRegistryLock::~ContextCostRegistryLock() {
#ifdef _WIN32
    const HANDLE file = reinterpret_cast<HANDLE>(handle_);
    OVERLAPPED range{};
    ::UnlockFileEx(file, 0, 1, 0, &range);
    ::CloseHandle(file);
#else
    ::flock(static_cast<int>(handle_), LOCK_UN);
    ::close(static_cast<int>(handle_));
#endif
}

std::string context_cost_hardware_class(std::string_view gpu_name, int major, int minor,
                                        std::uint32_t link_generation, std::uint32_t link_width) {
    std::string slug;
    slug.reserve(gpu_name.size() + 20);
    for (const unsigned char character : gpu_name) {
        if (std::isalnum(character)) {
            slug.push_back(static_cast<char>(std::tolower(character)));
        } else if (!slug.empty() && slug.back() != '-') {
            slug.push_back('-');
        }
    }
    while (!slug.empty() && slug.back() == '-') { slug.pop_back(); }
    if (slug.empty()) { slug = "gpu"; }
    if (slug != "nvidia" && !slug.starts_with("nvidia-")) { slug.insert(0, "nvidia-"); }
    slug += "-sm" + std::to_string(major) + std::to_string(minor);
    if (link_generation != 0 && link_width != 0) {
        slug += "-pcie" + std::to_string(link_generation) + "x" + std::to_string(link_width);
    }
    return slug;
}

ContextMachineCostModel generic_context_machine_cost_model() {
    return ContextMachineCostModel{.transfer = generic_context_transfer_cost(),
                                   .prefill  = generic_context_prefill_cost()};
}

std::vector<ContextCostMachinePreset> parse_context_cost_presets(std::string_view json,
                                                                 std::string_view source_name) {
    const Json document = parse_document(json, source_name);
    require_exact_members(document, {"schema_version", "artifact_type", "machines"}, {},
                          source_name);
    if (require_u64(document.at("schema_version"), std::string(source_name) + ".schema_version") !=
        3) {
        throw std::invalid_argument("unsupported context-cost preset schema_version in " +
                                    std::string(source_name));
    }
    if (require_nonempty_string(document.at("artifact_type"),
                                std::string(source_name) + ".artifact_type") !=
        "ninfer_context_cost_presets") {
        throw std::invalid_argument("invalid context-cost artifact_type in " +
                                    std::string(source_name));
    }
    const Json& machines = document.at("machines");
    if (!machines.is_array()) {
        throw std::invalid_argument(std::string(source_name) + ".machines must be an array");
    }

    std::vector<ContextCostMachinePreset> result;
    result.reserve(machines.size());
    for (std::size_t machine_index = 0; machine_index < machines.size(); ++machine_index) {
        const Json& machine = machines[machine_index];
        const std::string context =
            std::string(source_name) + ".machines[" + std::to_string(machine_index) + "]";
        require_exact_members(machine, {"hardware_class", "transfer", "prefill"},
                              {"transfer_provenance"}, context);
        if (machine.contains("transfer_provenance") &&
            !machine.at("transfer_provenance").is_object()) {
            throw std::invalid_argument(context + ".transfer_provenance must be an object");
        }
        ContextCostMachinePreset parsed{
            .hardware_class =
                require_nonempty_string(machine.at("hardware_class"), context + ".hardware_class"),
        };
        if (!machine.at("transfer").is_null()) {
            parsed.transfer = parse_transfer(machine.at("transfer"), context + ".transfer");
        }
        const Json& prefill = machine.at("prefill");
        if (!prefill.is_array()) {
            throw std::invalid_argument(context + ".prefill must be an array");
        }
        parsed.prefill.reserve(prefill.size());
        for (std::size_t prefill_index = 0; prefill_index < prefill.size(); ++prefill_index) {
            const Json& value = prefill[prefill_index];
            const std::string prefill_context =
                context + ".prefill[" + std::to_string(prefill_index) + "]";
            require_exact_members(value, {"prefill_signature", "coefficients"}, {"provenance"},
                                  prefill_context);
            if (value.contains("provenance") && !value.at("provenance").is_object()) {
                throw std::invalid_argument(prefill_context + ".provenance must be an object");
            }
            parsed.prefill.push_back(ContextPrefillPreset{
                .prefill_signature = require_nonempty_string(
                    value.at("prefill_signature"), prefill_context + ".prefill_signature"),
                .cost = parse_prefill(value.at("coefficients"), prefill_context + ".coefficients"),
            });
        }
        result.push_back(std::move(parsed));
    }
    validate_presets(result, source_name);
    return result;
}

ResolvedContextMachineCost
resolve_context_machine_cost(const ContextCostIdentity& identity,
                             const std::filesystem::path& external_preset_path) {
    if (identity.hardware_class.empty() || identity.prefill_signature.empty()) {
        throw std::invalid_argument("context-cost identity contains an empty component");
    }

    ContextMachineCostModel model{.transfer = generic_context_transfer_cost(),
                                  .prefill  = generic_context_prefill_cost()};
    ContextCostPresetSource transfer_source = ContextCostPresetSource::GenericDefault;
    ContextCostPresetSource prefill_source  = ContextCostPresetSource::GenericDefault;

    const auto& compiled = compiled_context_cost_defaults();
    validate_presets(compiled, "compiled context-cost defaults");
    // The compiled defaults were measured on the project's reference link and are keyed by the GPU alone: a start whose
    // link is known uses them for its GPU (the summary names the class that was asked for). External presets are
    // the machine's own calibrations and match the link-qualified class only.
    std::string_view compiled_class = identity.hardware_class;
    if (const auto link = compiled_class.rfind("-pcie"); link != std::string_view::npos) {
        if (find_machine(compiled, compiled_class) == nullptr) { compiled_class = compiled_class.substr(0, link); }
    }
    if (const ContextCostMachinePreset* machine = find_machine(compiled, compiled_class)) {
        if (machine->transfer) {
            model.transfer  = *machine->transfer;
            transfer_source = ContextCostPresetSource::CompiledDefault;
        }
        if (const ContextPrefillPreset* prefill =
                find_prefill(*machine, identity.prefill_signature)) {
            model.prefill  = prefill->cost;
            prefill_source = ContextCostPresetSource::CompiledDefault;
        }
    }

    if (!external_preset_path.empty()) {
        const auto external = parse_context_cost_presets(read_text_file(external_preset_path),
                                                         external_preset_path.string());
        if (const ContextCostMachinePreset* machine =
                find_machine(external, identity.hardware_class)) {
            if (machine->transfer) {
                model.transfer  = *machine->transfer;
                transfer_source = ContextCostPresetSource::External;
            }
            if (const ContextPrefillPreset* prefill =
                    find_prefill(*machine, identity.prefill_signature)) {
                model.prefill  = prefill->cost;
                prefill_source = ContextCostPresetSource::External;
            }
        }
    }

    return ResolvedContextMachineCost{
        .model = model,
        .summary =
            {
                .transfer_source   = transfer_source,
                .prefill_source    = prefill_source,
                .hardware_class    = identity.hardware_class,
                .prefill_signature = identity.prefill_signature,
                .preset_path       = external_preset_path,
            },
    };
}

void upsert_context_transfer_cost_atomic(const std::filesystem::path& path,
                                         std::string_view hardware_class,
                                         const std::array<ContextTransferCost, 3>& transfer,
                                         std::string_view provenance_json) {
    if (path.empty()) { throw std::invalid_argument("context-cost preset output is empty"); }
    if (hardware_class.empty()) {
        throw std::invalid_argument("context-cost hardware_class is empty");
    }
    validate_transfer(transfer, "context-cost transfer");
    const ContextCostRegistryLock lock(path);
    Json document                  = load_or_create_document(path);
    Json& machine                  = find_or_append_machine(document, hardware_class);
    machine["transfer"]            = transfer_json(transfer);
    machine["transfer_provenance"] = parse_provenance(provenance_json);
    write_document_atomic(path, document);
}

void upsert_context_prefill_cost_atomic(const std::filesystem::path& path,
                                        const ContextCostIdentity& identity,
                                        const ContextPrefillCost& prefill,
                                        std::string_view provenance_json) {
    if (path.empty()) { throw std::invalid_argument("context-cost preset output is empty"); }
    if (identity.hardware_class.empty() || identity.prefill_signature.empty()) {
        throw std::invalid_argument("context-cost identity contains an empty component");
    }
    validate_prefill(prefill, "context-cost prefill");
    const ContextCostRegistryLock lock(path);
    Json document = load_or_create_document(path);
    Json& machine = find_or_append_machine(document, identity.hardware_class);
    Json replacement{{"prefill_signature", identity.prefill_signature},
                     {"coefficients", prefill_json(prefill)},
                     {"provenance", parse_provenance(provenance_json)}};
    Json& entries    = machine.at("prefill");
    const auto found = std::find_if(entries.begin(), entries.end(), [&](const Json& value) {
        return value.at("prefill_signature").get_ref<const std::string&>() ==
               identity.prefill_signature;
    });
    if (found == entries.end()) {
        entries.push_back(std::move(replacement));
    } else {
        *found = std::move(replacement);
    }
    write_document_atomic(path, document);
}

} // namespace infernix::runtime
