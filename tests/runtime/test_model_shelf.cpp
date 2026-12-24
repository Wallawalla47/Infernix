// The EngineHost model shelf (runtime/engine/model_shelf.h), in two modes.
//
// `--key PRIMARY [COMPANION] [--lora PATH --lora-weights W --lora-config C]`, driven by model_shelf_interop.py, which
// writes the artifacts with the production writer: prints the key model_key gives a Qwen4 start of PRIMARY (with
// COMPANION as its --draft-model, and a --lora adapter PATH whose files the loader resolved to W and C): a line per file
// stamp and per artifact ID, and the adapter configuration's digest. The driver compares the keys before and after it
// rewrites files, so a rewrite the key does not see is a test failure.
//
// `--self`: the shelf's lease and give-back contracts, which need no Model (a Model is a device object):
// - LeaseGate: while a start holds the kept Model for its plan, a release (EngineHost::release, another key's start)
//   waits for the lease's end, and no second lease is issued, so no credit is claimed that the Model cannot back
//   (candidates RX-320);
// - ShelfGiveBack hands its key to the shelf without allocating, so a failing start under allocation pressure still
//   returns its error (candidates RX-319).

#include "artifact/reader.h"
#include "runtime/engine/instance_common.h"
#include "runtime/engine/model_shelf.h"

#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <exception>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <iterator>
#include <memory>
#include <new>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>

namespace {

// Every allocation fails while this is set (a start under allocation pressure).
std::atomic<bool> g_fail_allocations{false};

} // namespace

void* operator new(std::size_t size) {
    if (g_fail_allocations.load()) { throw std::bad_alloc(); }
    if (void* p = std::malloc(size == 0 ? 1 : size)) { return p; }
    throw std::bad_alloc();
}
void operator delete(void* p) noexcept { std::free(p); }
void operator delete(void* p, std::size_t) noexcept { std::free(p); }

namespace {

using infernix::runtime::LeaseGate;
using infernix::runtime::ModelKey;
using infernix::runtime::ShelfGiveBack;

int failures = 0;

void check(bool ok, const char* what) {
    if (!ok) {
        std::cerr << "FAIL " << what << '\n';
        ++failures;
    }
}

struct FakeModel {};

// What a ModelShelf is to the guard: keep() is noexcept and takes the key by value.
struct FakeShelf {
    bool kept = false;
    ModelKey key;
    void keep(ModelKey owned, std::unique_ptr<FakeModel>) noexcept {
        kept = true;
        key  = std::move(owned);
    }
};

void test_lease_gate() {
    LeaseGate gate;
    const std::uint64_t first = gate.begin();
    check(first != 0 && gate.held(), "a lease on a free shelf is issued");
    check(gate.begin() == 0, "no second lease while one is held");
    check(!gate.request_release() && gate.held(), "a release during a lease waits");
    check(!gate.end(0) && !gate.end(first + 1) && gate.held(), "ending nothing or another lease changes nothing");
    check(gate.end(first), "the lease's end reports the release that waited");
    check(!gate.held(), "the lease ended");
    const std::uint64_t second = gate.begin();
    check(second != 0 && second != first, "a new lease has its own id");
    check(!gate.end(second), "a lease that saw no release ends with nothing to free");
    check(gate.request_release(), "a release with no lease frees at once");
}

void test_give_back_without_allocation() {
    auto shelf = std::make_shared<FakeShelf>();
    std::optional<ModelKey> key(std::in_place);
    for (int i = 0; i < 4; ++i) {
        key->files.push_back({std::string(200, static_cast<char>('a' + i)), 1000U + i, 5 + i});
        key->artifacts.emplace_back();
    }
    key->lora_config_sha256 = std::string(64, 'f');
    key->load.draft_model   = std::filesystem::path(std::string(200, 'd'));
    const ModelKey original = *key;
    auto model              = std::make_unique<FakeModel>();
    {
        // A start that fails while the guard owns the model: the guard runs during unwinding, under allocation pressure.
        const ShelfGiveBack<FakeModel, FakeShelf> guard{shelf, key, model};
        g_fail_allocations = true;
    }
    g_fail_allocations = false;
    check(shelf->kept, "a failed start gives the model back");
    check(shelf->key == original, "it gives it back under its own key");
    check(model == nullptr && !key, "the guard owns neither afterwards");
}

} // namespace

int main(int argc, char** argv) {
    try {
        if (argc == 2 && std::string_view(argv[1]) == "--self") {
            test_lease_gate();
            test_give_back_without_allocation();
            if (failures == 0) { std::cout << "model shelf: lease gate and allocation-free give-back hold\n"; }
            return failures == 0 ? 0 : 1;
        }
        if (argc == 4 && std::string_view(argv[1]) == "--cwd-read") {
            // DR RX-935: a reader opened by a relative path reads a continuation part after the working directory
            // changed (argv[2] names the entry relative to the current directory, argv[3] the directory to move to).
            const infernix::artifact::Reader reader(argv[2]);
            std::filesystem::current_path(argv[3]);
            const auto bytes = reader.read_range(0, reader.directory().payload_bytes);
            std::cout << "read " << bytes.size() << '\n';
            return bytes.size() == reader.directory().payload_bytes ? 0 : 1;
        }
        if (argc == 3 && std::string_view(argv[1]) == "--beside") {
            // DR RX-1160: the artifacts the companion search offers beside argv[2] (it accepts every directory here).
            for (const auto& path : infernix::runtime::artifacts_beside(argv[2], [](const infernix::artifact::Directory&) {
                     return true;
                 })) {
                std::cout << path.filename().string() << '\n';
            }
            return 0;
        }
        if (argc < 3 || std::string_view(argv[1]) != "--key") {
            std::cerr << "usage: infernix_model_shelf_test --key PRIMARY [COMPANION] [--lora PATH --lora-weights W "
                         "--lora-config C] | --self (run by model_shelf_interop.py)\n";
            return 2;
        }
        const infernix::artifact::Reader reader(argv[2]);
        infernix::models::LoadOptions load;
        infernix::runtime::LoraFiles lora;
        for (int i = 3; i < argc; ++i) {
            const std::string_view arg(argv[i]);
            const auto value = [&]() -> const char* {
                if (i + 1 >= argc) { throw std::invalid_argument(std::string(arg) + " needs a value"); }
                return argv[++i];
            };
            if (arg == "--lora") {
                load.lora = value();
            } else if (arg == "--lora-weights") {
                lora.files.emplace_back(value());
            } else if (arg == "--lora-config") {
                std::ifstream in(lora.files.emplace_back(value()), std::ios::binary);
                lora.config_text.assign(std::istreambuf_iterator<char>(in), {}); // as the binding read it
            } else {
                load.draft_model = arg;
            }
        }
        const infernix::runtime::ModelKey key =
            infernix::runtime::model_key(infernix::models::Architecture::Qwen4, infernix::EngineOptions{}, load, reader, lora);
        for (const auto& file : key.files) {
            std::cout << "file " << file.path << ' ' << file.size << ' ' << file.mtime << '\n';
        }
        for (const auto& id : key.artifacts) {
            std::cout << "artifact ";
            for (const std::byte b : id) { std::printf("%02x", static_cast<unsigned>(b)); }
            std::fflush(stdout);
            std::cout << '\n';
        }
        std::cout << "draft_model " << key.load.draft_model.string() << '\n'; // DR RX-1158: spelling-independent
        std::cout << "lora_config_sha256 " << key.lora_config_sha256 << '\n';
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "FAIL " << error.what() << '\n';
        return 1;
    }
}
