#pragma once

#include "models/qwen3_5/execution/vision_tower.h"
#include "core/weight.h"
#include "models/qwen4/model.h"

#include <filesystem>
#include <memory>
#include <optional>
#include <vector>

namespace infernix::artifact {
class Reader;
}

namespace infernix::models::qwen4 {

// Cold load plan; it borrows its Reader until materialization.
class LoadPlan {
public:
    ~LoadPlan();
    LoadPlan(LoadPlan&&) noexcept;
    LoadPlan& operator=(LoadPlan&&) noexcept;
    LoadPlan(const LoadPlan&)            = delete;
    LoadPlan& operator=(const LoadPlan&) = delete;

    [[nodiscard]] const Config& config() const;
    // The tokenizer and chat template the Model will hold (Engine::plan compiles its frontend from them).
    [[nodiscard]] const FrontendResources& resources() const;
    [[nodiscard]] const artifact::MaterializationPlan& materialization() const;
    // Pinned bytes of the expert banks and of the model's other pinned weights (token embedding).
    [[nodiscard]] std::uint64_t pinned_expert_bytes() const;
    [[nodiscard]] std::uint64_t pinned_other_bytes() const;
    // Of the latter, the MTP drafter's routed banks behind the drafter pool (0 without one): device bytes where the
    // experts are resident.
    [[nodiscard]] std::uint64_t pinned_drafter_bytes() const;
    // Device bytes of the dense weights, and the tokenizer's public token count.
    [[nodiscard]] std::uint64_t device_bytes() const;
    // The same bytes as the load allocates them, each apart: the artifact's device arena, the matrices --weights dense8
    // converts, the packed bf16_p12 block (an upper bound: its escapes depend on the weights) and the DFlash2 companion's
    // arena (absent ones omitted).
    [[nodiscard]] std::vector<std::uint64_t> device_allocations() const;
    // Device bytes of the attention parents' 8-bit copies the load makes beside the weights (LoadOptions::
    // parent_q8 on an artifact with Q8 GDN projections: execution::Parameters' parent_q8), so a plan counts them.
    [[nodiscard]] std::uint64_t parent_q8_bytes() const;
    // What --weights dense8 converts at load (LoadOptions::dense8), its time unset; none without the option or on a Dense8 artifact.
    [[nodiscard]] std::optional<WeightConversionSummary> dense8_conversion() const;
    [[nodiscard]] std::uint32_t public_token_count() const;
    // Whether the LM head has its 2-bit screen: bound from the artifact (LoadOptions::lm_head_screen, screened_lm_head)
    // or fitted at load (fits_head_screen).
    [[nodiscard]] bool has_output_head_screen() const;
    // Whether the LM head has its screen or is one the load fits a screen for when asked (fits_head_screen with
    // LoadOptions::fit_lm_head_screen): select_fast_paths' `output_head_screen`, so a --no-fast-path screened-lm-head
    // that leaves the fit out still names a path the configuration selects.
    [[nodiscard]] bool head_screen_available() const;
    // Device bytes of the screen the load fits (execution::Parameters, beside the weights' arena); 0 when none.
    [[nodiscard]] std::uint64_t fitted_head_screen_bytes() const;
    // Device bytes of the DSpine2 drafter's tables of the target's head and embedding (execution::Parameters, beside
    // the weights; execution::dspine2_table_bytes); 0 without the drafter.
    [[nodiscard]] std::uint64_t dspine2_table_bytes() const;
    // Whether the load packs the token embedding to bf16_p12 rows in pinned host memory (LoadOptions::pack_bf16 on a
    // BF16 embedding; a GGUF import's or q8_g32_fp16 rows stay as stored).
    [[nodiscard]] bool packed_embedding() const;
    // LoadOptions::ablate: the sidecar read at planning (null without --ablate), so a plan counts its direction.
    [[nodiscard]] const AblateSidecarBinding* ablate() const;
    // LoadOptions::loop_adapter: the adapter read at planning (null without --loop-adapter), so a plan counts its
    // entry and mixers.
    [[nodiscard]] const LoopAdapter* loop() const;
    // LoadOptions::lora: the adapter bound at planning (null without --lora), so a plan counts its factors.
    [[nodiscard]] const LoraBinding* lora() const;
    [[nodiscard]] const LoraBinding* always_lora() const; // Model::always_lora
    // The second copies of the hyper-connection matrices and routers that the adapter changes (Parameters::merge_lora_matrices),
    // beside LoraBinding::device_bytes. 0 without one that does.
    [[nodiscard]] std::uint64_t merged_lora_bytes() const;
    // The vision linears as they will run (stored format, a load-time bf16_p12 packing included; fused QKV rows;
    // policy), so a resident Program plans its Vision encode window before the weights load (design §15B); none
    // without the vision tower. And an offloaded tower's staging bytes (0 when the tower is device-resident).
    [[nodiscard]] std::optional<qwen3_5::execution::VisionPassGeometry> vision_pass_geometry() const;
    [[nodiscard]] std::uint64_t vision_staging_bytes() const;
    // The Host memory the pinned block must leave free at materialization, and the pins the
    // caller makes after it (both checked before anything is read).
    void set_host_reserve(std::uint64_t reserve_bytes, std::uint64_t later_pinned_bytes);

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
    explicit LoadPlan(std::unique_ptr<Impl> impl);
    friend LoadPlan plan_load(const artifact::Reader&, LoadOptions);
    friend std::unique_ptr<Model> materialize_model(LoadPlan&&, DeviceContext&,
                                                    const StartupObserver*);
};

// True when the artifact's text component is Qwen4.
[[nodiscard]] bool is_qwen4(const artifact::Reader& reader);

// The load fits the LM head's 2-bit screen (ops::screened_head_fit, 2.25 bits a weight: 178.8 MB on Flash-Next's
// 248,320 x 2,560 head) for the screened-lm-head fast path: LoadOptions::fit_lm_head_screen, Generation, no stored
// screen/output_head, and a row-split q8_g32_fp16 head [vocab, hidden] at a width the screen kernels are built for
// with vocab a multiple of 16 (Flash-Next Dense8, recipe C). A BF16 head (recipe A, the FP8 import, FP4-Local) is not
// in the fit's domain: those need a converted screen (--screen-heads).
[[nodiscard]] bool fits_head_screen(const LoadOptions& options, bool stored_screen, QType head, QuantLayout layout,
                                    std::uint32_t vocab, std::uint32_t hidden) noexcept;

[[nodiscard]] LoadPlan plan_load(const artifact::Reader& reader, LoadOptions options = {});
[[nodiscard]] std::unique_ptr<Model> materialize_model(LoadPlan&& plan, DeviceContext& device,
                                                       const StartupObserver* observer = nullptr);
[[nodiscard]] std::unique_ptr<Model> load_model(const std::filesystem::path& path,
                                                LoadOptions options, DeviceContext& device,
                                                const StartupObserver* observer = nullptr);

} // namespace infernix::models::qwen4
