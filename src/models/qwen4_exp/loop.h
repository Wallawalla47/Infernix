#pragma once

#include "artifact/safetensors.h"
#include "models/qwen4_exp/config.h"

#include <array>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <optional>
#include <span>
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
//
// The projections a low-rank update adds to (the reference's modules), in a layer's order.
enum class LoopSite : std::uint8_t {
    GdnQkv,     // linear_attn.in_proj_qkv: the q/k/v rows of the GDN input projection
    GdnZ,       // linear_attn.in_proj_z
    GdnA,       // linear_attn.in_proj_a
    GdnB,       // linear_attn.in_proj_b
    GdnOut,     // linear_attn.out_proj
    Query,      // self_attn.q_proj: its query and gate rows (the converter's two parents)
    Key,        // self_attn.k_proj
    Value,      // self_attn.v_proj
    Output,     // self_attn.o_proj
    Router,     // mlp.gate: the router's expert logits
    SharedGate, // mlp.shared_expert.gate_proj
    SharedUp,   // mlp.shared_expert.up_proj
    SharedDown, // mlp.shared_expert.down_proj
};
inline constexpr std::size_t kLoopSites = 13;

// One stored low-rank update: lora_a [R, K] and lora_b [N, R] (FP32 as stored), and in the core its per-pass gate
// tables pass_delta and rem_delta [slots, R]; empty names where the coda has none.
struct LoopUpdateTensors {
    std::string down, up, pass, remaining;
    std::uint32_t inputs = 0, outputs = 0;
};

struct LoopAdapter {
    std::shared_ptr<const artifact::SafetensorsFile> file;
    std::filesystem::path source; // the adapter's directory (log, summary)
    LoopConfig config;            // without visits (apply_loop adds them)
    // The low-rank updates the run applies, per stored layer of [core_begin, coda_end) and site (updates stored all
    // zero are left out), and their scale lora_alpha / rank.
    std::vector<std::array<std::optional<LoopUpdateTensors>, kLoopSites>> updates;
    float lowrank_scale = 0.0F;
    // The attention's query heads and head dim: q_proj's lora_b holds each head's query rows, then its gate rows
    // (operand() reorders them into the converter's query parent, then its gate parent).
    std::uint32_t query_heads = 0, head_dim = 0;
    // An artifact that stores the shared expert in its expert bank (the NVFP4-QAD artifacts, MoeConfig::shared_bank):
    // the stored layers whose shared expert takes low-rank updates, whose gate and up the Program splits into dense
    // nvfp4_rg16_v1 planes (split_rg16_gate_up) for its adapted visits, and those planes' device bytes. Set by the
    // loader (mark_shared_split); empty otherwise.
    std::vector<std::uint32_t> shared_split_layers;
    std::uint64_t shared_split_bytes = 0;

    [[nodiscard]] std::vector<float> read(const std::string& name) const { return file->read_f32(name); }
    // A stored layer's update at `site`, or null.
    [[nodiscard]] const LoopUpdateTensors* update(std::uint32_t layer, LoopSite site) const;
    // The FP32 values the Program uploads for tensor `name`: a norm's gain(), q_proj's lora_b in the converter's row
    // order, else the tensor as stored.
    [[nodiscard]] std::vector<float> operand(const std::string& name) const;
    // The entry's and a mixer's tensor names.
    [[nodiscard]] static std::string entry_name(const char* leaf) { return std::string("workspace_entry.") + leaf; }
    [[nodiscard]] std::string mixer_name(std::uint32_t layer, const char* leaf) const;
    // A norm's gain as the stack Ops read it (FP32 [S H]): 1 + w for version 1, w as stored for version 3.
    [[nodiscard]] std::vector<float> gain(const std::string& name) const;
    // A one-line description for the startup log.
    [[nodiscard]] std::string describe() const;
    // The entry's, the mixers' and the low-rank updates' tensors in upload order (the entry's, each mixer's by layer,
    // then each update's by layer and site), and whether a name is a norm's gain (read through gain()).
    [[nodiscard]] std::vector<std::string> tensor_names() const;
    [[nodiscard]] static bool is_gain(const std::string& name);
    // The device bytes those tensors take as the Program's parameters upload them (FP32, each at a 256-byte offset), and
    // the shared expert's split planes (shared_split_bytes), so a plan counts them beside the weights.
    [[nodiscard]] std::uint64_t device_bytes() const;
    // Records the stored layers whose shared expert takes updates and their split planes' bytes (two planes of
    // [intermediate, hidden] a layer, each at a 256-byte offset): an artifact with MoeConfig::shared_bank.
    void mark_shared_split(std::uint32_t intermediate, std::uint32_t hidden);
};

// The bytes of one nvfp4_rg16_v1 matrix [rows, k]: a 144-byte unit per 16 rows and 16 inputs.
[[nodiscard]] constexpr std::uint64_t rg16_matrix_bytes(std::uint32_t rows, std::uint32_t k) {
    return static_cast<std::uint64_t>(rows / 16) * (k / 16) * 144;
}

// Reads and checks the adapter at `path` (its directory holding one ckpt_*.safetensors, or that file, with the .json of
// the same name beside it) against the stored text configuration: every entry and mixer tensor present with its shape,
// nothing unknown stored. `passes` 0 takes the adapter's own num_passes; more than its max_passes is refused.
//
// Implemented: the workspace entry, the cross-pass mixers and the low-rank updates (rank a multiple of four up to 32,
// one rank for all) at a fixed depth. Refused until implemented: a per-request depth (`default_passes` other than 0 or
// `passes`) and LoopCD-Hidden (`cd_omega`).
[[nodiscard]] LoopAdapter read_loop_adapter(const std::filesystem::path& path, const TextConfig& text,
                                            std::uint32_t passes, std::uint32_t default_passes, float cd_omega);

// Records the adapter's run in `text.loop`; with two or more passes the text layers become its visits (each core
// layer once per pass, the coda after the last pass).
void apply_loop(TextConfig& text, const LoopAdapter& adapter);

// An nvfp4_expert_rg16_v1 record's gate/up matrix (rows interleaved: 2i gate row i, 2i + 1 up row i; 16-row groups of
// 144-byte units, docs/maintainer/storage-layouts.md §6) split into two nvfp4_rg16_v1 unit planes [intermediate,
// hidden], gate and up: the same E2M1 codes and E4M3 scale words, each row moved to its own matrix. The NVFP4-QAD
// artifacts' shared expert runs as dense projections on a loop visit with low-rank updates (whose gate and up take
// their updates before SiLU(gate) * up); each plane takes its own multiplier.
void split_rg16_gate_up(std::span<const std::uint8_t> gate_up, std::uint32_t intermediate, std::uint32_t hidden,
                        std::span<std::uint8_t> gate, std::span<std::uint8_t> up);

} // namespace infernix::models::qwen4_exp
