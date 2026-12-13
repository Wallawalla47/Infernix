// The startup capture of Qwen3.8-Flash-Next's CUDA graph set (candidates §23 NU-04; design §19.3.37) against
// capture at first use, through the public Engine on the real artifact.
// Per drafter (arguments plain, mtp, dflash2), two Engines run the same two prompts, one capturing each graph at
// its first use and one capturing the set at startup (models::qwen4::testing::set_startup_capture):
// - the reproducible route (fast paths off), the prompts one at a time and then one request a lane together (the
//   prompts in turn): the generated ids must be equal, since a startup-captured graph holds the same kernels over
//   the same addresses, and each request's must equal its prompt's alone (the route is request-invariant);
// - the default route, the same runs on the startup-capture Engine alone (two rows together take pair rounds there):
//   every graph the rounds launched must come from the startup set (no "captured at its first use" warning). No
//   first-use Engine runs there: its ids could not be required equal (the drafter pool's swaps and pair rounds make
//   its drafts, and so its verified widths, depend on timing), and the reproducible route checks the first-use arm.
// INFERNIX_QWEN4_LANES (2 to 8, default 2) sets the lanes: from three, rounds of three or more rows decode plain
// beside verification records sized for two rows (candidates VM-02).
// Each Engine's construction time, the startup line and free VRAM after construction are printed (the set's cost).
// Skips (77) without INFERNIX_QWEN4_ARTIFACT; dflash2 skips without INFERNIX_QWEN4_DFLASH2.
//
//   INFERNIX_QWEN4_ARTIFACT=out.infernix [INFERNIX_QWEN4_NGRAM=out.ngram] [INFERNIX_QWEN4_DFLASH2=drafter.infernix]
//   [INFERNIX_QWEN4_KV=int8] [INFERNIX_QWEN4_LANES=4] infernix_qwen4_startup_capture_real_test plain mtp dflash2

#include "real_test_env.h"
#include "real_family.h"
#include "kv_cache_storage.h"
#include "models/qwen4/program/graph_set.h"
#include "dflash2_drafter.h"
#include "models/engine_host.h"
#include "infernix/engine.h"

#include <cuda_runtime.h>

#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <exception>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace {

struct Setup {
    const char* artifact = nullptr;
    const char* ngram    = nullptr;
    const char* drafter  = nullptr;
    std::uint32_t lanes  = 2;
};

// A code prompt whose answer repeats its own structure (n-gram copies reach the widest verifications) and a prose
// prompt (short drafts).
const char* const kPrompts[] = {
    "Write a C++ function `int classify(int code)` that returns 1 for each of the codes 100, 101, 102, 103, 104, 105, "
    "106, 107, 108 and 109 and 0 otherwise, as a switch statement with one case line per code. Then write the same "
    "function again for the codes 200 to 209.",
    "In two short paragraphs, explain why lighthouses were built on headlands and how their lights were kept burning "
    "before electricity.",
};
constexpr std::uint32_t kMaxTokens = 160;

infernix::EngineOptions engine_options(const Setup& setup, std::string_view drafter, bool fast_paths) {
    infernix::EngineOptions options;
    options.artifact_path = setup.artifact;
    if (setup.ngram != nullptr) { options.ngram_volume_path = setup.ngram; }
    options.max_context           = 4096;
    options.kv_capacity           = infernix::KvCapacityPolicy::explicit_capacity(4096);
    const char* kv                = ::infernix::test::test_env("INFERNIX_QWEN4_KV");
    options.kv_cache              = kv != nullptr ? infernix::test::parse_kv_cache_storage(kv)
                                                  : infernix::KvCacheStorage::Int8Group64;
    options.max_concurrency       = setup.lanes;
    options.max_pending_requests  = setup.lanes;
    options.prefill_chunk         = 512;
    options.context_cache.enabled = false; // every run prefills its whole prompt
    options.fast_paths            = fast_paths;
    if (drafter == "mtp") {
        options.speculative.backend      = infernix::SpeculativeBackend::Mtp;
        options.speculative.draft_tokens = 3;
    } else if (drafter == "dflash2") {
        options.speculative.backend      = infernix::SpeculativeBackend::DFlash2;
        options.speculative.draft_tokens = 7;
        options.speculative.draft_model  = infernix::test::dflash2_draft_model(setup.drafter);
    } else if (drafter != "plain") {
        throw std::invalid_argument("the drafter must be plain, mtp or dflash2");
    }
    return options;
}

infernix::PromptInput prompt_input(const char* text) {
    infernix::PromptInput input;
    infernix::ChatMessage message;
    message.role = infernix::ChatRole::User;
    message.parts.push_back({.kind = infernix::MessagePartKind::Text, .text = text});
    input.messages.push_back(std::move(message));
    input.options.enable_thinking = false;
    return input;
}

infernix::RequestOptions request_options() {
    infernix::RequestOptions request;
    request.execution.requested_output_tokens = kMaxTokens;
    request.execution.sampling.temperature    = 0.0F;
    request.execution.allow_prefix_reuse      = false;
    return request;
}

std::size_t free_vram() {
    std::size_t free_bytes = 0, total_bytes = 0;
    if (cudaMemGetInfo(&free_bytes, &total_bytes) != cudaSuccess) { return 0; }
    return free_bytes;
}

struct Arm {
    // The prompts one at a time, then one request a lane submitted together (request i: prompt i mod 2).
    std::vector<std::vector<infernix::TokenId>> alone, together;
    std::uint32_t late_captures = 0;
    std::string startup_line;
};

Arm run_arm(const Setup& setup, std::string_view drafter, bool fast_paths, bool startup_capture) {
    // The switch holds for this arm's Engine and is cleared on every path, a throw included.
    struct CaptureSwitch {
        explicit CaptureSwitch(bool on) { infernix::models::qwen4::testing::set_startup_capture(on); }
        ~CaptureSwitch() { infernix::models::qwen4::testing::set_startup_capture(std::nullopt); }
        CaptureSwitch(const CaptureSwitch&)            = delete;
        CaptureSwitch& operator=(const CaptureSwitch&) = delete;
    } capture_switch(startup_capture);
    Arm arm;
    std::mutex mutex;
    auto options = engine_options(setup, drafter, fast_paths);
    options.diagnostic_observer.callback = [&](const infernix::Diagnostic& d) {
        const std::lock_guard<std::mutex> lock(mutex);
        if (d.message.find("captured at its first use") != std::string::npos) {
            ++arm.late_captures;
            std::printf("  %s\n", d.message.c_str());
        }
        if (d.message.rfind("CUDA graphs: captured", 0) == 0) { arm.startup_line = d.message; }
    };
    const char* label = startup_capture ? "startup capture" : "first-use capture";
    const auto began  = std::chrono::steady_clock::now();
    {
        infernix::Engine engine(options, infernix::test::engine_host());
        const double seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - began).count();
        std::printf("%s %s, %s: Engine constructed in %.2f s, %zu MiB VRAM free%s%s\n", std::string(drafter).c_str(),
                    fast_paths ? "default route" : "reproducible route", label, seconds, free_vram() >> 20,
                    arm.startup_line.empty() ? "" : "; ", arm.startup_line.c_str());
        for (const char* text : kPrompts) {
            const auto t0 = std::chrono::steady_clock::now();
            arm.alone.push_back(engine.generate(engine.prepare(prompt_input(text)), request_options()).generated_token_ids);
            std::printf("  alone: %zu tokens in %.2f s\n", arm.alone.back().size(),
                        std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
        }
        std::vector<infernix::GenerationHandle> handles;
        for (std::uint32_t i = 0; i < setup.lanes; ++i) {
            handles.push_back(engine.submit(engine.prepare(prompt_input(kPrompts[i % 2])), request_options()));
        }
        for (auto& handle : handles) { arm.together.push_back(handle.wait().generated_token_ids); }
    }
    std::fflush(stdout);
    return arm;
}

std::size_t first_difference(const std::vector<infernix::TokenId>& a, const std::vector<infernix::TokenId>& b) {
    std::size_t i = 0;
    while (i < a.size() && i < b.size() && a[i] == b[i]) { ++i; }
    return i;
}

int run(const Setup& setup, std::string_view drafter, bool fast_paths) {
    const std::string name = std::string(drafter) + (fast_paths ? " default route" : " reproducible route");
    // The first-use arm on the reproducible route only, where its ids must equal the startup arm's.
    const Arm first   = fast_paths ? Arm{} : run_arm(setup, drafter, fast_paths, false);
    const Arm startup = run_arm(setup, drafter, fast_paths, true);
    int failures      = 0;
    const auto check  = [&](bool condition, const std::string& what) {
        if (!condition) {
            std::fprintf(stderr, "FAIL %s: %s\n", name.c_str(), what.c_str());
            ++failures;
        }
    };
    check(!startup.startup_line.empty(), "the startup-capture Engine logged no startup capture");
    check(startup.late_captures == 0,
          std::to_string(startup.late_captures) + " graphs were captured at first use after the startup capture");
    if (fast_paths) { return failures; }
    check(first.startup_line.empty(), "the first-use Engine captured at startup");
    for (const bool together : {false, true}) {
        const auto& a = together ? first.together : first.alone;
        const auto& b = together ? startup.together : startup.alone;
        for (std::size_t p = 0; p < a.size() && p < b.size(); ++p) {
            const bool equal = a[p] == b[p];
            const std::string what = std::string(together ? "together" : "alone") + " prompt " + std::to_string(p) +
                                     ": " + std::to_string(a[p].size()) + " / " + std::to_string(b[p].size()) +
                                     " tokens, first difference at " + std::to_string(first_difference(a[p], b[p]));
            check(equal, "ids differ, " + what);
        }
    }
    // The reproducible route is request-invariant: every request together gives its prompt's ids alone.
    for (const Arm* arm : {&first, &startup}) {
        for (std::size_t i = 0; i < arm->together.size() && arm->alone.size() == 2; ++i) {
            const auto& alone = arm->alone[i % 2];
            check(arm->together[i] == alone,
                  std::string(arm == &first ? "first-use" : "startup") + " request " + std::to_string(i) +
                      " together differs from its prompt alone: " + std::to_string(arm->together[i].size()) + " / " +
                      std::to_string(alone.size()) + " tokens, first difference at " +
                      std::to_string(first_difference(arm->together[i], alone)));
        }
    }
    return failures;
}

} // namespace

INFERNIX_REAL_TEST(startup_capture) {
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    Setup setup;
    setup.artifact = ::infernix::test::test_env("INFERNIX_QWEN4_ARTIFACT");
    setup.ngram    = ::infernix::test::test_env("INFERNIX_QWEN4_NGRAM");
    setup.drafter  = ::infernix::test::test_env("INFERNIX_QWEN4_DFLASH2");
    if (const char* lanes = ::infernix::test::test_env("INFERNIX_QWEN4_LANES"); lanes != nullptr && *lanes != '\0') {
        setup.lanes = static_cast<std::uint32_t>(std::strtoul(lanes, nullptr, 10));
        if (setup.lanes < 2 || setup.lanes > 8) {
            std::fprintf(stderr, "FAIL: INFERNIX_QWEN4_LANES must be 2 to 8\n");
            return 1;
        }
    }
    if (setup.artifact == nullptr || *setup.artifact == '\0') {
        std::printf("SKIP: set INFERNIX_QWEN4_ARTIFACT\n");
        return 77;
    }
    if (argc < 2) {
        // No case named: report it instead of passing with nothing checked.
        std::fprintf(stderr, "FAIL: usage: infernix_qwen4_startup_capture_real_test plain|mtp|dflash2...\n");
        return 2;
    }
    try {
        int failures = 0;
        int cases    = 0;
        for (int i = 1; i < argc; ++i) {
            const std::string_view drafter = argv[i];
            if (drafter == "dflash2" && (setup.drafter == nullptr || *setup.drafter == '\0')) {
                std::printf("skip dflash2: INFERNIX_QWEN4_DFLASH2 is not set\n");
                continue;
            }
            for (const bool fast_paths : {false, true}) {
                failures += run(setup, drafter, fast_paths);
                ++cases;
            }
        }
        if (cases == 0) {
            std::printf("SKIP: every named case was skipped\n");
            return 77;
        }
        std::printf(failures == 0 ? "startup capture against first-use capture passed (%d cases)\n"
                                  : "FAIL: %d checks failed\n",
                    failures == 0 ? cases : failures);
        return failures == 0 ? 0 : 1;
    } catch (const std::exception& error) {
        std::fprintf(stderr, "FAIL: %s\n", error.what());
        return 1;
    }
}
