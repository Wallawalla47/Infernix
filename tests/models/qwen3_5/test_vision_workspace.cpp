#include "core/device.h"
#include "core/page_lock_limit.h"
#include "models/load_options.h"
#include "models/qwen3_5/load.h"
#include "models/qwen3_5/execution/parameters.h"
#include "models/qwen3_5/execution/vision.h"
#include "models/qwen3_5/program/program.h"
#include <cstdlib>

#include "models/host_rows.h"
#include "models/qwen3_5/frontend/prepared_prompt.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <memory>
#include <optional>
#include <stdexcept>
#include <utility>
#include <vector>

namespace {

namespace qwen = infernix::models::qwen3_5;

void require(bool condition, const char* message) {
    if (!condition) { throw std::runtime_error(message); }
}

void test_handoff_lifetime(infernix::DeviceContext& device,
                           const qwen::execution::Parameters& parameters) {
    const auto& config     = parameters.model.config().vision.value();
    const auto merge       = static_cast<std::int32_t>(config.spatial_merge_size);
    const auto patches     = static_cast<std::size_t>(merge) * merge;
    const auto make_prompt = [&](std::uint32_t seed) {
        qwen::PreparedPromptData prompt;
        prompt.token_ids.resize(5);
        prompt.token_types         = {0, static_cast<std::uint8_t>(qwen::PromptModality::Image), 0,
                                      static_cast<std::uint8_t>(qwen::PromptModality::Image), 0};
        prompt.prepare.media_items = 2;
        prompt.prepare.raw_patches = 2 * patches;
        prompt.prepare.vision_tokens = 2;
        for (std::size_t item = 0; item != 2; ++item) {
            prompt.vision_items.push_back(qwen::VisionItem{
                .modality    = qwen::PromptModality::Image,
                .grid        = {.temporal = 1, .height = merge, .width = merge},
                .patch_begin = item * patches,
                .patch_count = patches,
                .token_spans = {{.begin = 2 * item + 1, .count = 1}},
            });
            auto payload            = std::make_shared<qwen::PreparedMediaPayload>();
            payload->patch_elements = patches * config.patch_width();
            payload->patches        = std::make_unique<std::uint16_t[]>(payload->patch_elements);
            for (auto& value : payload->mutable_span()) {
                seed  = seed * 1664525U + 1013904223U;
                value = static_cast<std::uint16_t>(0x3f00U | ((seed >> 24) & 0x7fU) |
                                                   ((seed >> 16) & 0x8000U));
            }
            prompt.media_payloads.push_back(std::move(payload));
        }
        return prompt;
    };
    auto prompt_a = make_prompt(1);
    auto prompt_b = make_prompt(3);
    qwen::detail::VisionPrefillPlan plan;
    plan.control_plan =
        std::make_shared<qwen::VisionControlPlan>(qwen::plan_vision_control(prompt_a, config));
    plan.control = std::make_shared<qwen::VisionControl>(
        qwen::build_vision_control(prompt_a, *plan.control_plan, 0));
    plan.uses             = {{.begin = 0, .end = 2, .prepared_item_index = 0, .control_index = 0},
                             {.begin = 2, .end = 4, .prepared_item_index = 1, .control_index = 1}};
    plan.max_merged_count = 1;
    const auto workspace_plan =
        qwen::execution::VisionContext::plan_workspace(config, *parameters.vision, 1, 256);
    infernix::DeviceBuffer workspace(workspace_plan.capacity_bytes);
    const infernix::DeviceSpan backing{workspace.p, workspace.bytes};
    qwen::detail::VisionHandoffState handoff;
    std::size_t peak_bytes  = 0;
    const auto make_session = [&](const qwen::PreparedPromptData& prompt) {
        return std::make_unique<qwen::execution::VisionPrefillSession>(
            device, parameters, backing, workspace_plan, prompt, plan, handoff, peak_bytes);
    };
    const auto read = [&](const qwen::execution::VisionChunk& chunk) {
        require(chunk.control != nullptr, "Vision replay omitted its item");
        std::vector<std::uint16_t> output(chunk.embeddings.bytes() / sizeof(std::uint16_t));
        CUDA_CHECK(cudaMemcpyAsync(output.data(), chunk.embeddings.data, chunk.embeddings.bytes(),
                                   cudaMemcpyDeviceToHost, device.stream));
        device.synchronize();
        return output;
    };
    auto session_a      = make_session(prompt_a);
    auto session_b      = make_session(prompt_b);
    const auto original = read(session_a->prepare_chunk(0, 2));
    require(read(session_a->prepare_chunk(2, 2)) != original,
            "Vision handoff fixture needs distinguishable items");
    require(read(session_a->prepare_chunk(0, 2)) == original,
            "Vision replay failed to revisit an earlier item");
    require(session_a->prepare_chunk(4, 1).control == nullptr,
            "text after the last Vision item retained a scatter binding");
    require(read(session_a->prepare_chunk(0, 2)) == original,
            "Vision replay failed after all item spans were consumed");
    const auto other = read(session_b->prepare_chunk(0, 2));
    require(other != original, "Vision handoff fixture needs distinguishable requests");
    require(session_a->active_handoff_bytes() == 0 && session_b->active_handoff_bytes() != 0,
            "Vision handoff remained owned by an overwritten session");
    require(read(session_a->prepare_chunk(1, 1)) == original,
            "Vision request failed to reconstruct an overwritten handoff");
    session_b->retire_handoff();
    require(session_a->active_handoff_bytes() != 0,
            "retiring an overwritten session released the current Vision handoff");

    // Text/decode may replace all general scratch while a Vision item remains live.
    CUDA_CHECK(
        cudaMemsetAsync(workspace.p, 0xa5, workspace_plan.general_capacity_bytes, device.stream));
    require(read(session_a->prepare_chunk(1, 1)) == original,
            "general workspace use changed the live Vision handoff");
    { auto unused_session = make_session(prompt_b); }
    require(session_a->active_handoff_bytes() != 0,
            "destroying an unused session released another Vision handoff");
    require(read(session_b->prepare_chunk(0, 2)) == other,
            "retired Vision request could not reconstruct its handoff");
    session_a.reset();
    require(session_b->active_handoff_bytes() != 0,
            "destroying an overwritten session released the current Vision handoff");
    require(prompt_a.media_payloads[0] && prompt_a.media_payloads[1] &&
                prompt_b.media_payloads[0] && prompt_b.media_payloads[1],
            "Vision execution released durable prepared media");

    // An overlay window's rows wait in host memory: a pass takes as many items as the handoff has room for (candidates IC-210).
    std::vector<std::vector<std::uint16_t>> own;
    session_a = make_session(prompt_a);
    for (const std::uint32_t begin : {0U, 2U}) { own.push_back(read(session_a->prepare_chunk(begin, 2))); }
    session_a.reset();
    session_b.reset();
    const auto encoded = [&] {
        std::vector<std::optional<infernix::models::HostRows>> out(2);
        for (std::size_t i = 0; i < 2; ++i) { std::memcpy(out[i].emplace(own[i].size() * 2).data(), own[i].data(), own[i].size() * 2); }
        return out;
    };
    for (const std::size_t room : {std::size_t{1}, std::size_t{2}}) {
        const auto wide = qwen::execution::VisionContext::plan_workspace(config, *parameters.vision, room, 256);
        infernix::DeviceBuffer area(wide.capacity_bytes);
        qwen::detail::VisionHandoffState taken;
        qwen::execution::VisionPrefillSession session(device, parameters, infernix::DeviceSpan{area.p, area.bytes}, wide, prompt_a, plan, taken, peak_bytes);
        session.set_preencoded(encoded(), {});
        const auto pass = session.prepare_chunk(0, 5);
        require(pass.length == (room == 2 ? 5 : 2) && pass.control != nullptr && pass.control->scatter_indices.size() == room,
                "a pass over two encoded items reads them as the handoff has room");
        auto expected = own[0];
        if (room == 2) { expected.insert(expected.end(), own[1].begin(), own[1].end()); }
        require(read(pass) == expected, "a pass over two items mixes up their rows");
        require(read(session.prepare_chunk(2, 3)) == own[1], "a pass that begins at the second item has another's rows");
        require(session.prepare_chunk(4, 1).control == nullptr, "text behind the items has rows");
        require(session.prepare_chunk(0, 2).control->scatter_indices.size() == 1, "a pass that ends before the second item reads it");
    }
}

// A video of six pairs of frames of which two are distinct, encoded with and without its equal pairs named: the rows of the pairs that
// are computed are those of a video of these alone, each repeated pair has its first one's, and nothing past the video's rows is written.
void test_equal_groups(infernix::DeviceContext& device, const qwen::execution::Parameters& parameters) {
    const auto& config            = parameters.model.config().vision.value();
    constexpr std::int32_t kSide  = 16;
    const std::size_t segment     = std::size_t{kSide} * kSide;
    const std::uint32_t per       = static_cast<std::uint32_t>(segment / (config.spatial_merge_size * config.spatial_merge_size));
    const auto encode = [&](const std::vector<int>& pictures, std::vector<std::int32_t> equal) {
        const auto groups          = static_cast<std::uint32_t>(pictures.size());
        const std::uint32_t tokens = groups * (per + 1) + 1;
        qwen::PreparedPromptData prompt;
        prompt.token_ids.resize(tokens);
        prompt.token_types.assign(tokens, static_cast<std::uint8_t>(qwen::PromptModality::Video));
        prompt.prepare.media_items   = 1;
        prompt.prepare.raw_patches   = groups * segment;
        prompt.prepare.vision_tokens = groups * per;
        qwen::VisionItem item{.modality = qwen::PromptModality::Video, .grid = {.temporal = static_cast<std::int32_t>(groups), .height = kSide, .width = kSide},
                              .patch_begin = 0, .patch_count = groups * segment, .token_spans = {}};
        for (std::uint32_t g = 0; g < groups; ++g) {
            prompt.token_types[g * (per + 1)] = 0;
            item.token_spans.push_back({.begin = g * (per + 1) + 1, .count = per});
        }
        prompt.token_types.back() = 0;
        prompt.vision_items.push_back(std::move(item));
        auto payload            = std::make_shared<qwen::PreparedMediaPayload>();
        payload->patch_elements = groups * segment * config.patch_width();
        payload->patches        = std::make_unique<std::uint16_t[]>(payload->patch_elements);
        payload->equal_groups   = std::move(equal);
        for (std::uint32_t g = 0; g < groups; ++g) {
            std::uint32_t seed = 11U + static_cast<std::uint32_t>(pictures[g]);
            for (auto& value : payload->mutable_span().subspan(g * segment * config.patch_width(), segment * config.patch_width())) {
                seed  = seed * 1664525U + 1013904223U;
                value = static_cast<std::uint16_t>(0x3f00U | ((seed >> 24) & 0x7fU) | ((seed >> 16) & 0x8000U));
            }
        }
        prompt.media_payloads.push_back(std::move(payload));
        qwen::detail::VisionPrefillPlan plan;
        plan.control_plan     = std::make_shared<qwen::VisionControlPlan>(qwen::plan_vision_control(prompt, config));
        plan.control          = std::make_shared<qwen::VisionControl>(qwen::build_vision_control(prompt, *plan.control_plan, 0));
        plan.uses             = {{.begin = 0, .end = tokens - 1, .prepared_item_index = 0, .control_index = 0}};
        plan.max_merged_count = groups * per;
        const auto room       = qwen::execution::VisionContext::plan_workspace(config, *parameters.vision, groups * per, 256);
        infernix::DeviceBuffer workspace(room.capacity_bytes + 4096);
        CUDA_CHECK(cudaMemsetAsync(workspace.p, 0x5a, workspace.bytes, device.stream));
        qwen::detail::VisionHandoffState handoff;
        std::size_t peak = 0;
        qwen::execution::VisionPrefillSession session(device, parameters, infernix::DeviceSpan{workspace.p, room.capacity_bytes}, room, prompt, plan,
                                                      handoff, peak);
        const auto chunk = session.prepare_chunk(0, tokens - 1);
        std::vector<std::uint16_t> rows(chunk.embeddings.bytes() / sizeof(std::uint16_t));
        std::vector<std::uint8_t> behind(4096);
        CUDA_CHECK(cudaMemcpyAsync(rows.data(), chunk.embeddings.data, chunk.embeddings.bytes(), cudaMemcpyDeviceToHost, device.stream));
        CUDA_CHECK(cudaMemcpyAsync(behind.data(), static_cast<std::byte*>(workspace.p) + room.capacity_bytes, behind.size(), cudaMemcpyDeviceToHost, device.stream));
        device.synchronize();
        require(std::all_of(behind.begin(), behind.end(), [](std::uint8_t b) { return b == 0x5a; }), "a video's encode wrote past its workspace");
        std::vector<std::vector<std::uint16_t>> out;
        for (std::uint32_t g = 0; g < groups; ++g) {
            const auto begin = rows.begin() + static_cast<std::ptrdiff_t>(rows.size() / groups * g);
            out.emplace_back(begin, begin + static_cast<std::ptrdiff_t>(rows.size() / groups));
        }
        return out;
    };
    const auto pair  = encode({1, 2}, {});
    const auto video = encode({1, 1, 2, 1, 2, 2}, {0, 0, 2, 0, 2, 2});
    require(pair[0] != pair[1], "the video fixture needs distinct pictures");
    require(video.size() == 6 && video[0] == pair[0] && video[2] == pair[1], "a video's distinct pairs of frames have other rows than alone");
    require(video[1] == video[0] && video[3] == video[0] && video[4] == video[2] && video[5] == video[2], "a repeated pair of frames has other rows");
    const auto still = encode({2, 2, 2}, {0, 0, 0});
    require(still[0] == still[1] && still[1] == still[2], "a still video's rows");
    bool refused = false;
    try {
        (void)encode({1, 1}, {1, 1});
    } catch (const std::invalid_argument&) { refused = true; }
    require(refused, "a pair of frames that names a later one was taken");
}

// Steps of an encode (VisionPrefillSession::encode_ahead): the item's rows are those of an encode in one go, with the whole
// workspace overwritten between two steps and another request's item part way at the same time. Where that one holds the
// handoff, prepare_chunk encodes what is left, and neither request keeps the other from its rows.
void test_steps(infernix::DeviceContext& device, const qwen::execution::Parameters& parameters) {
    const auto& config           = parameters.model.config().vision.value();
    constexpr std::int32_t kSide = 64; // patches: 4,096, more than one step's layers take
    const std::size_t patches    = std::size_t{kSide} * kSide;
    const std::uint32_t merged   = static_cast<std::uint32_t>(patches / (config.spatial_merge_size * config.spatial_merge_size));
    const std::uint32_t tokens   = merged + 2;
    const auto make_prompt = [&](std::uint32_t seed) {
        qwen::PreparedPromptData prompt;
        prompt.token_ids.resize(tokens);
        prompt.token_types.assign(tokens, static_cast<std::uint8_t>(qwen::PromptModality::Image));
        prompt.token_types.front() = prompt.token_types.back() = 0;
        prompt.prepare.media_items   = 1;
        prompt.prepare.raw_patches   = patches;
        prompt.prepare.vision_tokens = merged;
        prompt.vision_items.push_back(qwen::VisionItem{.modality    = qwen::PromptModality::Image,
                                                       .grid        = {.temporal = 1, .height = kSide, .width = kSide},
                                                       .patch_begin = 0,
                                                       .patch_count = patches,
                                                       .token_spans = {{.begin = 1, .count = merged}}});
        auto payload            = std::make_shared<qwen::PreparedMediaPayload>();
        payload->patch_elements = patches * config.patch_width();
        payload->patches        = std::make_unique<std::uint16_t[]>(payload->patch_elements);
        for (auto& value : payload->mutable_span()) {
            seed  = seed * 1664525U + 1013904223U;
            value = static_cast<std::uint16_t>(0x3f00U | ((seed >> 24) & 0x7fU) | ((seed >> 16) & 0x8000U));
        }
        prompt.media_payloads.push_back(std::move(payload));
        return prompt;
    };
    auto prompt_a = make_prompt(5), prompt_b = make_prompt(7);
    qwen::detail::VisionPrefillPlan plan;
    plan.control_plan     = std::make_shared<qwen::VisionControlPlan>(qwen::plan_vision_control(prompt_a, config));
    plan.control          = std::make_shared<qwen::VisionControl>(qwen::build_vision_control(prompt_a, *plan.control_plan, 0));
    plan.uses             = {{.begin = 0, .end = 1 + merged, .prepared_item_index = 0, .control_index = 0}};
    plan.max_merged_count = merged;
    const auto workspace_plan = qwen::execution::VisionContext::plan_workspace(config, *parameters.vision, merged, 256);
    infernix::DeviceBuffer workspace(workspace_plan.capacity_bytes);
    qwen::detail::VisionHandoffState handoff;
    std::size_t peak_bytes  = 0;
    const auto make_session = [&](const qwen::PreparedPromptData& prompt) {
        return std::make_unique<qwen::execution::VisionPrefillSession>(device, parameters, infernix::DeviceSpan{workspace.p, workspace.bytes},
                                                                       workspace_plan, prompt, plan, handoff, peak_bytes);
    };
    const auto rows = [&](qwen::execution::VisionPrefillSession& session) {
        const auto chunk = session.prepare_chunk(0, tokens);
        std::vector<std::uint16_t> out(chunk.embeddings.bytes() / sizeof(std::uint16_t));
        CUDA_CHECK(cudaMemcpyAsync(out.data(), chunk.embeddings.data, chunk.embeddings.bytes(), cudaMemcpyDeviceToHost, device.stream));
        device.synchronize();
        return out;
    };
    const auto overwrite = [&] { CUDA_CHECK(cudaMemsetAsync(workspace.p, 0xa5, workspace.bytes, device.stream)); };
    const auto whole_a = rows(*make_session(prompt_a)), whole_b = rows(*make_session(prompt_b));
    require(whole_a != whole_b, "Vision step fixture needs distinguishable requests");

    auto a = make_session(prompt_a), b = make_session(prompt_b);
    int steps = 0;
    require(b->encode_ahead(0, tokens), "an item no one holds was not begun");
    overwrite();
    while (a->encode_ahead(0, tokens)) {
        ++steps;
        if (a->active_handoff_bytes() == 0) { overwrite(); }
    }
    require(steps > 1, "the fixture's item is one step");
    require(a->active_handoff_bytes() != 0 && !b->encode_ahead(0, tokens), "a step took the handoff from a request that has not read it");
    require(rows(*a) == whole_a, "an item encoded in steps has other rows");
    require(rows(*b) == whole_b, "an item finished behind its first step has other rows");
    // Without its pixels, so not by encoding again: its rows waited in host memory (candidates IC-273).
    const auto pixels = std::exchange(prompt_a.media_payloads[0], nullptr);
    require(!a->encode_ahead(0, tokens) && rows(*a) == whole_a, "a request did not get its overwritten item back");
    prompt_a.media_payloads[0] = pixels;
    // A request that has read its item leaves the handoff, not before.
    a->release_read(merged);
    require(a->active_handoff_bytes() != 0, "an item was given up before its last token");
    a->release_read(merged + 1);
    require(a->active_handoff_bytes() == 0, "an item read to its end kept the handoff");
    // An item left part way, its session gone.
    b = make_session(prompt_b);
    require(b->encode_ahead(0, tokens), "an item no one holds was not begun");
    b.reset();
    require(!a->encode_ahead(0, tokens) && rows(*a) == whole_a, "an item left part way changed one that waits in host memory");
    a = make_session(prompt_a); // without rows there
    require(a->encode_ahead(0, tokens) && rows(*a) == whole_a, "an item left part way changed another's");
}

} // namespace

int main() {
    namespace qwen       = infernix::models::qwen3_5;
    const char* artifact = std::getenv("INFERNIX_TEST_ARTIFACT");
    if (!artifact || !*artifact) { return 77; }
    static_assert(infernix::models::qwen3_5::kMaximumVisionItemTokens == 16384);
    // The current Vision route fits below 827 MiB, including arena alignment and empty-scratch
    // backing. The context growth check below protects the single-item lifetime bound.
    constexpr std::size_t kWorkspaceCeiling = 827ULL << 20;
    try {
        int devices       = 0;
        const auto status = cudaGetDeviceCount(&devices);
        if (status == cudaErrorNoDevice || status == cudaErrorInsufficientDriver ||
            (status == cudaSuccess && devices == 0)) {
            return 77;
        }
        CUDA_CHECK(status);
        infernix::DeviceContext device;
        infernix::EngineOptions base;
        base.prefill_chunk                         = 1024;
        base.kv_cache                              = infernix::KvCacheStorage::Fp8E4M3Row256;
        base.speculative.backend                   = infernix::SpeculativeBackend::Mtp;
        base.speculative.draft_tokens              = 3;
        base.speculative.proposal_head             = infernix::ProposalHead::Optimized;
        base.enable_vision                         = true;
        base.use_cuda_graph                        = false;
        base.context_cache.hybrid.device_snapshot_slots = 1;
        // The planner refuses options whose components differ from the loaded ones.
        const auto capacity = [&](const qwen::execution::Parameters& parameters, const infernix::EngineOptions& loaded,
                                  std::uint32_t max_context) {
            infernix::EngineOptions options = loaded;
            options.max_context             = max_context;
            options.kv_capacity             = infernix::KvCapacityPolicy::explicit_capacity(max_context);
            auto planner     = qwen::make_sequence_planner(parameters, device, options);
            const auto pages = planner.capacity_curve().minimum_main_page_groups;
            return std::move(planner).finalize(pages).workspace_capacity_bytes();
        };
        std::size_t at_item_limit = 0;
        {
            auto model = qwen::load_model(
                artifact, infernix::models::load_options(base, infernix::models::Architecture::Qwen3_5), device);
            const qwen::execution::Parameters parameters(*model);
            // Increasing total context cannot exceed the single Vision item's 16K workspace.
            at_item_limit                  = capacity(parameters, base, 16384);
            const auto above_item_limit    = capacity(parameters, base, 131072);
            if (at_item_limit == 0 || at_item_limit > kWorkspaceCeiling ||
                above_item_limit != at_item_limit) {
                throw std::runtime_error("Vision workspace exceeded the single-item bound: at=" +
                                         std::to_string(at_item_limit) +
                                         " above=" + std::to_string(above_item_limit));
            }
            test_handoff_lifetime(device, parameters);
            test_equal_groups(device, parameters);
            test_steps(device, parameters);
            // The rows wait in ordinary memory where nothing more may be page-locked (IC-D342).
            infernix::testing::set_page_lock_view([] { return std::pair<std::uint64_t, std::uint64_t>{12ULL << 30, 11ULL << 30}; });
            test_steps(device, parameters);
            infernix::testing::set_page_lock_view({});
        }
        std::cout << "Vision workspace remains bounded for long text context\n";
        std::cout << "Vision handoff survives request rotation and replay\n";
        std::cout << "Vision items in steps have the rows of whole encodes\n";
        // Candidates RX-89: EngineOptions::vision_max_merged_tokens 0 leaves the compiled item limit. The planner took
        // the zero as the item's size and refused it ("Vision workspace extents must be positive") before a weight was
        // read; it now plans what the default (32,768, over the compiled 16,384) plans, and an explicit 64 plans less.
        const auto capacity_with_limit = [&](std::uint32_t limit) {
            infernix::EngineOptions options   = base;
            options.vision_max_merged_tokens = limit;
            auto model                        = qwen::load_model(
                artifact, infernix::models::load_options(options, infernix::models::Architecture::Qwen3_5), device);
            const qwen::execution::Parameters parameters(*model);
            return capacity(parameters, options, 16384);
        };
        const std::size_t zero  = capacity_with_limit(0);
        const std::size_t small = capacity_with_limit(64);
        if (zero != at_item_limit || small == 0 || small >= at_item_limit) {
            throw std::runtime_error("a zero Vision item limit plans " + std::to_string(zero) + " bytes and 64 plans " +
                                     std::to_string(small) + "; the default plans " + std::to_string(at_item_limit));
        }
        std::cout << "a zero Vision item limit plans the default's workspace, 64 a smaller one\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
