#include "product/launch_model_limits.h"
#include "runtime/contract/sampling.h"

#include <iostream>
#include <stdexcept>
#include <string_view>
#include <utility>

using namespace infernix::product;

int main() {
    try {
        constexpr auto muse = launch_model_limits("MuseGlimmerForConditionalGeneration");
        constexpr auto old = launch_model_limits("Qwen3_5ForCausalLM");
        constexpr auto unknown = launch_model_limits("");
        static_assert(!muse.allows_implicit_expert_state() && old.allows_implicit_expert_state());
        static_assert(muse.maximum_top_k() == 64 && old.maximum_top_k() == 20 && unknown.maximum_top_k() == 20);
        static_assert(old.maximum_top_k() == infernix::runtime::kTopKLimit, "the launch limits are the Engine's");
        static_assert(muse.server_reports_settled_options() && !old.server_reports_settled_options());
        static_assert(muse.valid_prefill_chunk(0) && muse.valid_prefill_chunk(1) &&
                      muse.valid_prefill_chunk(2048) && !muse.valid_prefill_chunk(2049));
        static_assert(old.valid_prefill_chunk(0) && !old.valid_prefill_chunk(64) && old.valid_prefill_chunk(128));
        validate_launch_prefill(muse, 16);
        validate_launch_top_k(muse, 64);
        validate_launch_top_k(old, 20);
        for (const auto& [limit, forbidden] : {std::pair{muse, 65}, std::pair{old, 21}, std::pair{unknown, 64}}) {
            bool rejected = false;
            try { validate_launch_top_k(limit, forbidden); }
            catch (const std::invalid_argument&) { rejected = true; }
            if (!rejected) { throw std::runtime_error("explicit top-k over the route's domain was accepted"); }
        }
        std::cout << "PASS: Muse model-aware launch limits; other architectures unchanged\n";
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "FAIL: " << e.what() << '\n';
        return 1;
    }
}
