// The EngineHost model shelf's reuse key (runtime/engine/model_shelf.h), driven by model_shelf_interop.py, which writes
// the artifacts with the production writer: `--key PRIMARY [COMPANION]` prints the key model_key gives a Qwen4 start
// of PRIMARY (with COMPANION as its --draft-model): a line per file stamp and per artifact ID. The driver compares the
// keys before and after it rewrites files, so a rewrite the key does not see is a test failure.

#include "artifact/reader.h"
#include "runtime/engine/model_shelf.h"

#include <cstdio>
#include <exception>
#include <iostream>
#include <string_view>

int main(int argc, char** argv) {
    try {
        if (argc < 3 || argc > 4 || std::string_view(argv[1]) != "--key") {
            std::cerr << "usage: infernix_model_shelf_test --key PRIMARY [COMPANION] (run by model_shelf_interop.py)\n";
            return 2;
        }
        const infernix::artifact::Reader reader(argv[2]);
        infernix::models::LoadOptions load;
        if (argc == 4) { load.draft_model = argv[3]; }
        const infernix::runtime::ModelKey key =
            infernix::runtime::model_key(infernix::models::Architecture::Qwen4, infernix::EngineOptions{}, load, reader);
        for (const auto& file : key.files) {
            std::cout << "file " << file.path << ' ' << file.size << ' ' << file.mtime << '\n';
        }
        for (const auto& id : key.artifacts) {
            std::cout << "artifact ";
            for (const std::byte b : id) { std::printf("%02x", static_cast<unsigned>(b)); }
            std::fflush(stdout);
            std::cout << '\n';
        }
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "FAIL " << error.what() << '\n';
        return 1;
    }
}
