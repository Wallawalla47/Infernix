#pragma once

#include "artifact/safetensors.h"
#include "models/qwen3_5/config.h"
#include "models/qwen3_5/load/lora.h"

#include <cstdint>
#include <filesystem>
#include <memory>
#include <string>

namespace infernix::models::qwen3_5 {

// A recurrent-depth loop adapter (--loop-adapter, docs/looped-qwen.md) as its authors publish it: the Looped
// Qwen3.8-27B adapter's `ckpt_*.safetensors` (FP32, MLX module paths) with its `ckpt_*.json` (`loop_config`, `T_max`)
// beside it. The adapter is read beside the artifact at load, never converted into it.
//
// Tensors (core step i = stored layer core_begin + i, coda j = stored layer core_end + j):
// - `workspace_entry.{norm_s,norm_a}.weight` [H], `entry_a` [R_e, 2H], `entry_b` [H, R_e],
//   `g_state_{base,pass,rem}`, `g_mix_{base,pass,rem}` ([H], [slots, H], [slots, H]);
// - `core_steps.i.mixer.norm.weight` [H], `mix_a` [R_m, H], `mix_b` [H, R_m], `delta_kappa`, `dkappa_{pass,rem}`,
//   `gamma`, `gamma_{pass,rem}`;
// - `core_steps.i.layer.<module>.{lora_a,lora_b,pass_delta,rem_delta}` and `coda.j.<module>.{lora_a,lora_b}` for the
//   modules linear_attn.{in_proj_qkv,in_proj_a,in_proj_b,out_proj} (Gated DeltaNet layers) or
//   self_attn.{q_proj,k_proj,v_proj,o_proj} (full-attention layers), and mlp.{up_proj,down_proj}.
struct LoopAdapter {
    std::shared_ptr<const artifact::SafetensorsFile> file;
    std::filesystem::path source; // the adapter's directory (log, summary)
    LoopConfig config;            // without visits (apply_loop adds them)
    // The depth variants' updates (bind_loop_depth_lora), bound at load after apply_loop; empty without a loop.
    LoraBinding depth_lora;
    // A --lora adapter run beside the loop (bound to the stored layers; merge_lora put its modules into the Model's
    // binding and depth_lora): kept for the startup log and summary.
    std::optional<LoraBinding> user_lora;
    // Under --dynamic-lora depth_lora and user_lora are a selected request's (Model::lora), and these every other request's (Model::always_lora): the loop's
    // updates with the --lora adapter, if there is one.
    LoraBinding always_depth_lora;
    std::optional<LoraBinding> always_user_lora;

    [[nodiscard]] std::vector<float> read(const std::string& name) const { return file->read_f32(name); }
    // A one-line description for the startup log.
    [[nodiscard]] std::string describe() const;
};

// The adapter's files at `path`: its directory (which must hold exactly one ckpt_*.safetensors) or that file, and
// the .json of the same name beside it. Refuses a path without them.
struct LoopAdapterFiles {
    std::filesystem::path weights;
    std::filesystem::path config;
};
[[nodiscard]] LoopAdapterFiles loop_adapter_files(const std::filesystem::path& path);

// Reads and checks the adapter at `path` (its directory, or its .safetensors with the .json beside it) against the
// stored text configuration: every tensor present with its shape, none left over. `passes` 0 takes the release
// default (3); a count above the adapter's max_passes is refused. `default_passes` (0: `passes`) is the depth of a
// request that names none (LoopConfig::default_passes). A nonzero `cd_omega` runs LoopCD-Hidden on the last pass
// (LoopConfig::cd_omega; two passes at least).
[[nodiscard]] LoopAdapter read_loop_adapter(const std::filesystem::path& path, const TextConfig& text,
                                            std::uint32_t passes, std::uint32_t default_passes, float cd_omega);

// Records the adapter's run in `text.loop`; with two or more passes the text layers become its visits (each core
// layer once per pass, the coda after the last pass).
void apply_loop(TextConfig& text, const LoopAdapter& adapter);

// The adapter's low-rank updates as a LoRA binding over the visits of `text` (after apply_loop): a later pass's core
// visit takes its stored layer's updates with the pass's gates folded into B (b_rank_scales), a coda visit its
// ungated updates, every other visit none. Pass 0 and the coda of a single pass are the base model.
[[nodiscard]] LoraBinding bind_loop_lora(const LoopAdapter& adapter, const TextConfig& text);

// The updates of the depth variants (LoopConfig::variants, in that order): a core layer's at its pass with the gates of
// its depth, depth 1's coda without any. Requests shallower than the visits run them (execution::LoopParameters).
[[nodiscard]] LoraBinding bind_loop_depth_lora(const LoopAdapter& adapter, const TextConfig& text);

} // namespace infernix::models::qwen3_5
