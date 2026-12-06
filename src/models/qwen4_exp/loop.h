#pragma once

#include "artifact/safetensors.h"
#include "models/qwen4_exp/config.h"

#include <cstdint>
#include <filesystem>
#include <memory>
#include <string>
#include <vector>

namespace infernix::models::qwen4_exp {

// A recurrent-depth loop adapter for Qwen3.8-Flash-Next or Qwen4-35B-A3B (--loop-adapter, docs/looped-qwen.md) as its
// authors publish it: `ckpt_*.safetensors` (FP32) with its `ckpt_*.json` (`loop_config`) beside it, in either layout
// of jasontitus/loopedqwen-next's looped forward:
//
// - version 1 (sliderforthewin/Looped-Qwen4-35B-A3B): `workspace_entry.{norm_s,norm_a}.weight` [S, H] (gains 1 + w),
//   `entry_a` [R_e, 2 S H], `entry_b` [S H, R_e], `g_{state,mix}_base` [S, H], `g_{state,mix}_{pass,rem}` [slots, S, H];
//   `cross_pass_mixers.L.{norm.weight, mix_a, mix_b, delta_kappa, dkappa_{pass,rem}, gamma, gamma_{pass,rem}}` for the
//   core layers L that have a mixer; the low-rank updates `layers.L.<module>.{lora_a, lora_b, pass_delta, rem_delta}`.
// - version 3 (alesha-pro/Looped-Qwen3.8-Flash-Next and its continuations): the same with flat [S H] vectors and gains
//   as stored, the mixers as `core_steps.i.mixer.*` (core layer core_begin + i), the updates as
//   `core_steps.i.layer.<module>.*` and `coda.j.<module>.*`, and training-only `dflash_bridges.*` (not read).
//
// The adapter is read beside the artifact at load, never converted into it.
struct LoopAdapter {
    std::shared_ptr<const artifact::SafetensorsFile> file;
    std::filesystem::path source; // the adapter's directory (log, summary)
    LoopConfig config;            // without visits (apply_loop adds them)

    [[nodiscard]] std::vector<float> read(const std::string& name) const { return file->read_f32(name); }
    // The entry's and a mixer's tensor names.
    [[nodiscard]] static std::string entry_name(const char* leaf) { return std::string("workspace_entry.") + leaf; }
    [[nodiscard]] std::string mixer_name(std::uint32_t layer, const char* leaf) const;
    // A norm's gain as the stack Ops read it (FP32 [S H]): 1 + w for version 1, w as stored for version 3.
    [[nodiscard]] std::vector<float> gain(const std::string& name) const;
    // A one-line description for the startup log.
    [[nodiscard]] std::string describe() const;
    // The entry's and the mixers' tensors in upload order (the entry's, then each mixer's by layer), and whether a name
    // is a norm's gain (read through gain()).
    [[nodiscard]] std::vector<std::string> tensor_names() const;
    [[nodiscard]] static bool is_gain(const std::string& name);
    // The device bytes those tensors take as the Program's parameters upload them (FP32, each at a 256-byte offset), so
    // a plan counts them beside the weights.
    [[nodiscard]] std::uint64_t device_bytes() const;
};

// Reads and checks the adapter at `path` (its directory holding one ckpt_*.safetensors, or that file, with the .json of
// the same name beside it) against the stored text configuration: every entry and mixer tensor present with its shape,
// nothing unknown stored. `passes` 0 takes the adapter's own num_passes; more than its max_passes is refused.
//
// Implemented: the workspace entry and the cross-pass mixers at a fixed depth. Refused until implemented: an adapter
// whose low-rank updates are not all zero (every lora_b), a per-request depth (`default_passes` other than 0 or
// `passes`) and LoopCD-Hidden (`cd_omega`).
[[nodiscard]] LoopAdapter read_loop_adapter(const std::filesystem::path& path, const TextConfig& text,
                                            std::uint32_t passes, std::uint32_t default_passes, float cd_omega);

// Records the adapter's run in `text.loop`; with two or more passes the text layers become its visits (each core
// layer once per pass, the coda after the last pass).
void apply_loop(TextConfig& text, const LoopAdapter& adapter);

} // namespace infernix::models::qwen4_exp
