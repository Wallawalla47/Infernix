#include "core/device.h"
#include "models/load_options.h"
#include "models/qwen3_5/program/internal.h"
#include "models/qwen3_5/load.h"
#include "models/qwen3_5/program/planning/graph_profiles.h"
#include "models/qwen3_5/program/program.h"

#include <algorithm>
#include <array>
#include <cstdlib>
#include <iostream>
#include <map>
#include <set>
#include <stdexcept>
#include <string_view>

namespace {
namespace qwen = infernix::models::qwen3_5;
using qwen::detail::mtp_graph_profiles;

void require(bool value, const char* message) {
    if (!value) { throw std::runtime_error(message); }
}

void verify_profiles() {
    for (const unsigned capacity : {2U, 128U, 4090U, 4096U, 8192U, 32768U, 262144U}) {
        for (unsigned neural = 1; neural <= 5; ++neural) {
            for (unsigned width = 1; width <= 63; ++width) {
                const auto profiles = mtp_graph_profiles(capacity, width, neural);
                require(!profiles.empty(), "valid verification width needs graph profiles");
                unsigned frontier = 0;
                std::map<unsigned, unsigned> classes;
                for (const auto& profile : profiles) {
                    require(profile.min == frontier && profile.max >= profile.min &&
                                profile.max < capacity,
                            "graph profile coverage has a gap");
                    frontier = profile.max + 1;
                    if (width != neural) {
                        require(classes.emplace(profile.topology_class, 1).second,
                                "mixed-width MTP graphs cannot alias");
                    }
                }
                require(frontier == capacity, "graph profiles must cover full capacity");
            }
        }
        for (const auto backend :
             {infernix::SpeculativeBackend::DFlash, infernix::SpeculativeBackend::DFlash2}) {
            for (unsigned width = 1; width <= 63; ++width) {
                const auto profiles =
                    qwen::detail::dflash_graph_profiles(backend, capacity, width);
                unsigned frontier = 0;
                for (const auto& profile : profiles) {
                    require(profile.min == frontier && profile.max >= profile.min,
                            "masked draft profiles must be contiguous");
                    frontier = profile.max + 1;
                }
                require(frontier == capacity, "masked draft profiles must cover full capacity");
            }
        }
    }
    for (const auto phase : {qwen::TextPhase::Prefill, qwen::TextPhase::Verify}) {
        for (int first : {1, 6, 16, 17, 21, 22, 24, 25, 31, 32, 33, 48, 63, 64, 65, 96}) {
            for (int last : {first, 64, 65}) {
                const bool expected = phase == qwen::TextPhase::Verify && first >= 17 &&
                                      first <= last && last <= 64;
                require(qwen::wide_residual_verification(phase, first, last) == expected,
                        "wide residual precision escaped its phase/width domain");
            }
        }
    }
    for (auto type :
         {infernix::QType::FP8_E4M3FN_ROW_BF16, infernix::QType::NVFP4, infernix::QType::Q8_G32_FP16}) {
        for (auto policy : {infernix::ops::LinearPolicy::A16Only, infernix::ops::LinearPolicy::AllowA8,
                            infernix::ops::LinearPolicy::AllowA4}) {
            qwen::execution::LinearParameters p;
            p.weight.qtype = type;
            p.policy       = policy;
            require(qwen::execution::residual_projection_policy(p, false) == policy,
                    "ordinary residual policy must remain unchanged");
            require(qwen::execution::residual_projection_policy(p, true) ==
                        (type == infernix::QType::FP8_E4M3FN_ROW_BF16
                             ? infernix::ops::LinearPolicy::A16Only
                             : policy),
                    "wide residual precision must be scoped to FP8");
        }
    }
}

// One executable per topology class of one captured family.
std::size_t family_executables(unsigned capacity, unsigned verify, unsigned neural) {
    std::set<std::uint32_t> classes;
    for (const auto& profile : mtp_graph_profiles(capacity, verify, neural)) {
        classes.insert(profile.topology_class);
    }
    return classes.size();
}

// The CUDA Graph allowance at max concurrency 1: a fixed driver share plus a fixed share for each
// executable. MTP captures its neural family at the neural window and, with ngram drafting, copy
// families at 7, 15 and 31 drafts strictly between the two windows and at the ngram window; every
// round drafts at the neural depth. Each family is a Forward/Finish pair whose Finish keeps the
// Forward profiles, so every class counts twice.
std::size_t expected_allowance(unsigned capacity, unsigned neural, unsigned ngram) {
    std::size_t executables = family_executables(capacity, neural, neural);
    if (ngram != 0) {
        for (const unsigned narrow : {7U, 15U, 31U}) {
            if (narrow > neural && narrow < ngram) {
                executables += family_executables(capacity, narrow, neural);
            }
        }
        executables += family_executables(capacity, ngram, neural);
    }
    // the planner's 16 MiB plus 2 MiB and 64 KiB an executable (no adapter, no cut lanes: none of its terms apply)
    return (16ULL << 20) + 2 * executables * ((2ULL << 20) + (64ULL << 10));
}

void verify_real_plan(const char* artifact) {
    infernix::DeviceContext device;
    infernix::EngineOptions base;
    base.max_concurrency                       = 1;
    base.prefill_chunk                         = 1024;
    base.enable_vision                         = false;
    base.kv_cache                              = infernix::KvCacheStorage::Nvfp4Group16;
    base.speculative.backend                   = infernix::SpeculativeBackend::Mtp;
    base.speculative.proposal_head             = infernix::ProposalHead::Optimized;
    base.context_cache.hybrid.device_snapshot_slots = 1;
    // The planner refuses options whose components differ from the loaded ones.
    auto model = qwen::load_model(
        artifact, infernix::models::load_options(base, infernix::models::Architecture::Qwen3_5), device);
    const qwen::execution::Parameters parameters(*model);
    unsigned cases = 0;
    for (unsigned capacity : {128U, 4090U, 4096U, 8192U, 32768U, 262144U}) {
        for (unsigned neural : {1U, 2U, 3U, 4U, 5U}) {
            for (unsigned ngram : {0U, 1U, 2U, 3U, 4U, 5U, 15U, 31U, 32U, 33U, 47U, 63U}) {
                std::array<std::size_t, 2> bytes{};
                for (unsigned graphs = 0; graphs < 2; ++graphs) {
                    infernix::EngineOptions options = base;
                    options.max_context             = capacity;
                    options.kv_capacity             = infernix::KvCapacityPolicy::explicit_capacity(capacity);
                    options.speculative.draft_tokens       = neural;
                    options.speculative.ngram_draft_tokens = ngram;
                    options.use_cuda_graph                 = graphs != 0;
                    auto planner     = qwen::make_sequence_planner(parameters, device, options);
                    const auto pages = planner.capacity_curve().minimum_main_page_groups;
                    bytes[graphs] = std::move(planner).finalize(pages).device_reservation_bytes();
                }
                const auto expected = expected_allowance(capacity, neural, ngram);
                require(bytes[1] >= bytes[0] && bytes[1] - bytes[0] == expected,
                        "planned graph allowance does not cover the MTP round families");
                ++cases;
            }
        }
    }
    std::cout << "Graph planning: " << cases << " real-parameter cases passed\n";
}
} // namespace

int main(int argc, char** argv) {
    try {
        if (argc == 1) {
            verify_profiles();
            std::cout << "Ngram graph coverage and residual policy passed\n";
            return 0;
        }
        require(argc == 2 && std::string_view(argv[1]) == "--real", "expected optional --real");
        const char* artifact = std::getenv("INFERNIX_TEST_ARTIFACT");
        if (!artifact || !*artifact) { return 77; }
        verify_real_plan(artifact);
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
