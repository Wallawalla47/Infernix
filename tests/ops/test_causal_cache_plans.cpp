// The grouped causal-cache planners of the quantized KV formats (FP8, INT8, K8V4, NVFP4) pinned to their current
// plans (CU-06): every plan field and workspace size over the registered head counts, widths, batches, visible-key
// windows, envelope flags and SM counts, as one digest per format, head count and SM count. A change of any plan
// changes its digest. INFERNIX_UPDATE_GOLDEN=1 rewrites tests/fixtures/causal_cache_plans.golden.txt.

#include "ops/softmax_attention/dense/causal_cache/fp8/plan.h"
#include "ops/softmax_attention/dense/causal_cache/int8/plan.h"
#include "ops/softmax_attention/dense/causal_cache/k8v4/plan.h"
#include "ops/softmax_attention/dense/causal_cache/nvfp4/plan.h"

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#ifndef INFERNIX_SOURCE_DIR
#error "INFERNIX_SOURCE_DIR must name the source tree"
#endif

namespace {

using namespace infernix;
using namespace infernix::ops;
using namespace infernix::ops::detail;

struct Digest {
    std::uint64_t value = 1469598103934665603ULL;
    std::uint64_t count = 0;
    void add(std::uint64_t word) {
        for (int i = 0; i < 8; ++i) {
            value ^= (word >> (8 * i)) & 0xFF;
            value *= 1099511628211ULL;
        }
    }
    void add_partition(const CausalKvPartition& p) {
        for (const int field : {p.capacity, p.target, p.key_shift, p.balance_shift, p.balance_limit, p.multiprocessors,
                                p.proportional}) {
            add(static_cast<std::uint64_t>(static_cast<std::int64_t>(field)));
        }
        ++count;
    }
};

std::vector<CausalAttentionExecutionEnvelope> envelopes() {
    const std::pair<std::uint32_t, std::uint32_t> windows[] = {{1, 1},          {1, 64},         {1, 700},
                                                               {512, 4096},     {1, 32768},      {30000, 65536},
                                                               {1, 262144},     {1, kCausalAttentionMaximumVisibleKeys}};
    std::vector<CausalAttentionExecutionEnvelope> out;
    for (const auto& [low, high] : windows) {
        for (int flags = 0; flags < 8; ++flags) { // column_invariant reaches none of these planners
            for (const std::size_t split_workspace : {std::size_t{0}, kCausalPromptSplitWorkspaceDefaultBytes}) {
                CausalAttentionExecutionEnvelope envelope;
                envelope.min_visible_keys             = low;
                envelope.max_visible_keys             = high;
                envelope.row_invariant_partition      = (flags & 1) != 0;
                envelope.decode_split64               = (flags & 2) != 0;
                envelope.fast_prompt_kernel           = (flags & 4) != 0;
                envelope.prompt_split_workspace_bytes = split_workspace;
                out.push_back(envelope);
            }
        }
    }
    return out;
}

std::vector<int> widths() {
    std::vector<int> out;
    for (int w = 1; w <= 320; ++w) { out.push_back(w); }
    for (const int w : {384, 512, 1000, 1024, 2048, 4096}) { out.push_back(w); }
    return out;
}

template <class Plan>
void add_plan(Digest& digest, const Plan& plan) {
    digest.add(static_cast<std::uint64_t>(plan.family));
    digest.add(static_cast<std::uint64_t>(plan.query_heads));
    digest.add(static_cast<std::uint64_t>(plan.width));
    digest.add(static_cast<std::uint64_t>(plan.batch));
    if constexpr (requires { plan.query_tile; }) { digest.add(static_cast<std::uint64_t>(plan.query_tile)); }
    digest.add_partition(plan.partition);
}

// One format's lines: a plan digest and a workspace digest per head count and SM count, then its refusals.
template <class MakePlan, class Workspace>
std::string format_lines(const char* name, MakePlan make_plan, Workspace workspace) {
    std::ostringstream out;
    const std::vector<CausalAttentionExecutionEnvelope> all = envelopes();
    const std::vector<int> all_widths                        = widths();
    for (const int heads : {16, 24, 32}) {
        for (const int sms : {170, 84}) {
            Digest plans, spaces;
            for (const CausalAttentionExecutionEnvelope& envelope : all) {
                for (const int batch : {1, 2, 3, 4, 8}) {
                    for (const int width : all_widths) { add_plan(plans, make_plan(heads, width, batch, envelope, sms)); }
                }
                for (const int batch : {1, 2, 8}) {
                    for (const int low : {1, 9, 81, 257}) {
                        for (const int high : {1, 8, 80, 192, 256, 320, 600}) {
                            if (high < low) { continue; }
                            spaces.add(static_cast<std::uint64_t>(workspace(heads, batch, low, high, envelope, sms)));
                            ++spaces.count;
                        }
                    }
                }
            }
            char line[160];
            std::snprintf(line, sizeof(line), "%s heads=%d sms=%d plans=%llu:%016llx workspaces=%llu:%016llx\n", name,
                          heads, sms, static_cast<unsigned long long>(plans.count),
                          static_cast<unsigned long long>(plans.value), static_cast<unsigned long long>(spaces.count),
                          static_cast<unsigned long long>(spaces.value));
            out << line;
        }
    }
    // Inputs a planner refuses, by their message.
    CausalAttentionExecutionEnvelope valid;
    valid.min_visible_keys = 1;
    valid.max_visible_keys = 4096;
    const auto refusal     = [&](int heads, int width, int batch, CausalAttentionExecutionEnvelope envelope, int sms) {
        try {
            (void)make_plan(heads, width, batch, envelope, sms);
        } catch (const std::invalid_argument& error) { return std::string(error.what()); }
        return std::string("accepted");
    };
    CausalAttentionExecutionEnvelope empty = valid;
    empty.min_visible_keys                 = 0;
    CausalAttentionExecutionEnvelope reversed = valid;
    reversed.min_visible_keys                 = 5000;
    CausalAttentionExecutionEnvelope beyond = valid;
    beyond.max_visible_keys                 = kCausalAttentionMaximumVisibleKeys + 1;
    out << name << " refuses: " << refusal(20, 1, 1, valid, 170) << " | " << refusal(24, 0, 1, valid, 170) << " | "
        << refusal(24, 1, 9, valid, 170) << " | " << refusal(24, 1, 1, empty, 170) << " | "
        << refusal(24, 1, 1, reversed, 170) << " | " << refusal(24, 1, 1, beyond, 170) << " | "
        << refusal(24, 1, 1, valid, 0) << '\n';
    return out.str();
}

} // namespace

int main() {
    std::string now;
    now += format_lines("fp8", make_fp8_kv_causal_plan, fp8_kv_workspace_bytes);
    now += format_lines("int8", make_int8_kv_causal_plan, int8_kv_workspace_bytes);
    now += format_lines("k8v4", make_k8v4_kv_causal_plan,
                        [](int heads, int batch, int low, int high, CausalAttentionExecutionEnvelope envelope, int sms) {
                            return k8v4_kv_workspace_bytes(heads, heads == 24 ? 4 : 2, batch, low, high, envelope, sms);
                        });
    now += format_lines("nvfp4", make_nvfp4_kv_causal_plan,
                        [](int heads, int batch, int low, int high, CausalAttentionExecutionEnvelope envelope, int sms) {
                            return nvfp4_kv_workspace_bytes(heads, heads == 24 ? 4 : 2, batch, low, high, envelope, sms);
                        });
    const std::filesystem::path golden =
        std::filesystem::path(INFERNIX_SOURCE_DIR) / "tests" / "fixtures" / "causal_cache_plans.golden.txt";
    if (const char* update = std::getenv("INFERNIX_UPDATE_GOLDEN"); update != nullptr && *update == '1') {
        std::ofstream(golden, std::ios::binary) << now;
        std::cout << "wrote " << golden.string() << '\n';
        return 0;
    }
    std::ifstream in(golden, std::ios::binary);
    std::stringstream read;
    read << in.rdbuf();
    std::string text = read.str();
    std::erase(text, '\r'); // a checkout may give the golden CRLF line ends
    if (text == now) {
        std::cout << "causal-cache plans match their golden\n";
        return 0;
    }
    std::cerr << "FAIL: the causal-cache plans differ from " << golden.string() << "\nnow:\n" << now;
    return 1;
}
