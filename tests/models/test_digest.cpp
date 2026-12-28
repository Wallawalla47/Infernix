// SHA-256 (models/digest.h), by which the media and prefix caches know a picture: published vectors, the CPU's SHA instructions
// against the plain rounds at every length around a block, and several inputs side by side.
#include "models/digest.h"

#include <chrono>
#include <cstdint>
#include <iostream>
#include <random>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

using namespace infernix::models;

namespace {
int failures = 0;
void check(bool condition, const std::string& what) {
    if (!condition) {
        std::cerr << "FAIL: " << what << '\n';
        ++failures;
    }
}
} // namespace

int main() {
    for (const bool plain : {true, false}) {
        testing::sha256_plain_rounds(plain);
        check(sha256_hex(sha256(std::string_view())) == "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855", "the empty text");
        check(sha256_hex(sha256(std::string_view("abc"))) == "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad", "abc");
        check(sha256_hex(sha256(std::string_view("abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq"))) == "248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1", "two blocks");
        check(sha256_hex(sha256(std::string(1'000'000, 'a'))) == "cdc76e5c9914fb9281a1c7e284d73e67f1809a48a497200e046d39ccc7112cd0", "a million a");
    }
    std::mt19937 random(5);
    std::vector<std::uint8_t> bytes(5'000'000);
    for (auto& byte : bytes) { byte = static_cast<std::uint8_t>(random()); }
    const std::span<const std::uint8_t> all(bytes);
    bool equal = true;
    for (std::size_t length = 0; length < 400; ++length) {
        testing::sha256_plain_rounds(true);
        const auto expected = sha256(all.subspan(length, length));
        testing::sha256_plain_rounds(false);
        equal = equal && sha256(all.subspan(length, length)) == expected;
    }
    check(equal, "the CPU's instructions give the plain rounds' digest at every length and alignment");
    for (const bool plain : {true, false}) {
        testing::sha256_plain_rounds(plain);
        const auto began = std::chrono::steady_clock::now();
        (void)sha256(all);
        std::cout << (plain ? "plain rounds: " : "this CPU's: ")
                  << 5e6 / 1e9 / std::chrono::duration<double>(std::chrono::steady_clock::now() - began).count() << " GB/s\n";
    }

    // Side by side: the same digests in order, whatever the sizes; a checkpoint that throws ends them.
    std::vector<std::span<const std::uint8_t>> inputs;
    for (std::size_t i = 0; i < 20; ++i) { inputs.push_back(all.subspan(i * 1000, 1 + i * 200'000)); }
    const auto digests = sha256_each(inputs, {});
    bool same          = digests.size() == inputs.size();
    for (std::size_t i = 0; same && i < inputs.size(); ++i) { same = digests[i] == sha256(inputs[i]); }
    check(same && sha256_each({}, {}).empty(), "several inputs side by side");
    bool thrown = false;
    try {
        (void)sha256_each(inputs, [] { throw std::runtime_error("cancelled"); });
    } catch (const std::runtime_error&) { thrown = true; }
    check(thrown, "a cancel ends the hashing");
    if (failures == 0) { std::cout << "digest: ok\n"; }
    return failures == 0 ? 0 : 1;
}
