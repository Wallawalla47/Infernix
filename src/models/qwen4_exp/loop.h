#pragma once

#include "artifact/safetensors.h"
#include "models/qwen4_exp/config.h"

#include <filesystem>
#include <memory>
#include <string>
#include <vector>

namespace infernix::models::qwen4_exp {

// A recurrent-depth loop adapter for a qwen4_exp model (--loop-adapter; docs/looped-qwen.md, "Looped Qwen4-35B-A3B") as its
// authors publish it: an `alesha-v3` checkpoint (`ckpt_*.safetensors`, FP32) with its `.json` beside it, trained on the
// 4-stream hyper-connection residual (sliderforthewin/Looped-Qwen4-35B-A3B). apply_loop_config reads the .json at
// parse_config; read_loop_adapter reads and checks the tensors at load. Per stream of the 4 x H residual:
//
// - `workspace_entry.{norm_s,norm_a}.weight` [4H], `entry_a` [R_e, 8H], `entry_b` [4H, R_e],
//   `g_{state,mix}_base` [4H], `g_{state,mix}_{pass,rem}` [slots, 4H];
// - `core_steps.i.mixer.{norm.weight, delta_kappa, gamma}` [4H], `mix_a` [R_m, 4H], `mix_b` [4H, R_m],
//   `{dkappa,gamma}_{pass,rem}` [slots, 4H], for the core steps with a mixer (LoopConfig::mixer_steps);
// - LoRA pairs `core_steps.i.layer.<module>.{lora_a,lora_b,pass_delta,rem_delta}` and `coda.j.<module>.{lora_a,lora_b}`,
//   which Infernix runs only when every lora_b is zero (the released 35B adapter's are: its runners strip them);
//   an adapter with a trained LoRA is refused.
struct LoopAdapter {
    std::shared_ptr<const artifact::SafetensorsFile> file;
    std::filesystem::path source; // the adapter's directory (log, summary)

    [[nodiscard]] std::vector<float> read(const std::string& name) const { return file->read_f32(name); }
    // A one-line description for the startup log.
    [[nodiscard]] std::string describe(const LoopConfig& loop) const;
};

// The adapter's run tensors in host memory, FP32, as execution::LoopParameters uploads them (read_loop_tensors).
struct LoopGateTensors {
    std::vector<float> base, pass, remaining; // [W], [slots, W], [slots, W]
};
struct LoopBlockTensors {
    std::vector<float> norm; // [W] (the entry: norm_s then norm_a, [2W])
    std::vector<float> down; // entry_a [R, 2W] / mix_a [R, W]
    std::vector<float> up;   // entry_b / mix_b [W, R]
    LoopGateTensors first;   // g_state / delta_kappa
    LoopGateTensors second;  // g_mix / gamma
};
struct LoopTensors {
    LoopBlockTensors entry;
    std::vector<LoopBlockTensors> mixers; // in LoopConfig::mixer_steps order
};
[[nodiscard]] LoopTensors read_loop_tensors(const LoopAdapter& adapter, const LoopConfig& loop);

// `core_steps.<step>.mixer.` and `workspace_entry.`: the tensor name prefixes of a mixer and of the entry.
[[nodiscard]] std::string loop_mixer_prefix(std::uint32_t step);
inline constexpr const char* kLoopEntryPrefix = "workspace_entry.";

// The device bytes the run's parameters take (execution::LoopParameters; 0 when text.loop does not loop).
[[nodiscard]] std::uint64_t loop_device_bytes(const TextConfig& text);

// Reads and checks the tensors of the adapter text.loop was configured from (apply_loop_config): every tensor of the
// run present with its shape, the LoRA pairs zero, nothing else stored.
[[nodiscard]] LoopAdapter read_loop_adapter(const std::filesystem::path& path, const TextConfig& text);

} // namespace infernix::models::qwen4_exp
