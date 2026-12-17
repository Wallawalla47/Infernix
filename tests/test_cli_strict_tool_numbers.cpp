// DR-744: a strict tool's schema in the CLI's messages JSON keeps its numbers exactly; a non-strict tool's need not.
#include "strict_tool_numbers.h"

#include "test_temp_path.h"

#include <filesystem>
#include <fstream>
#include <iostream>
#include <string>

namespace {

int failures = 0;

void check(bool condition, const char* message) {
    if (condition) { return; }
    std::cerr << message << '\n';
    ++failures;
}

bool rejects(const std::filesystem::path& file, const std::string& text) {
    { std::ofstream(file, std::ios::binary) << text; }
    try {
        infernix::cli::require_exact_strict_tool_numbers(file.string());
    } catch (const std::invalid_argument&) { return true; }
    return false;
}

} // namespace

int main() {
    const std::filesystem::path file = infernix::test::unique_temp_path("strict-tool-numbers.json");
    const auto tool                  = [](const std::string& strict, const std::string& minimum) {
        return R"({"tools":[{"type":"function","function":{"name":"p","strict":)" + strict +
               R"(,"parameters":{"type":"object","properties":{"x":{"type":"number","minimum":)" + minimum +
               R"(}}}}}],"messages":[{"role":"user","content":"go"}]})";
    };
    check(rejects(file, tool("true", "0.10000000000000001")), "a strict tool's rounded number was accepted");
    check(!rejects(file, tool("true", "0.1")), "a strict tool's exact number was refused");
    check(!rejects(file, tool("false", "0.10000000000000001")), "a non-strict tool's rounded number was refused");
    check(!rejects(file, R"([{"role":"user","content":"go"}])"), "a messages array without tools was refused");
    std::error_code ignored;
    std::filesystem::remove(file, ignored);
    if (failures != 0) { return 1; }
    std::cout << "ok\n";
    return 0;
}
