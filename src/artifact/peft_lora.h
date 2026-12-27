#pragma once

#include "artifact/safetensors.h"

#include <cstdint>
#include <filesystem>
#include <functional>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

namespace infernix::artifact {

// A factor value as the BF16 the fast routes upload: round to nearest, ties to even (torch's float32 -> bfloat16 cast);
// NaN stays NaN. A finite value that rounds to infinity (|x| above the largest finite BF16 plus half an ulp) would poison
// every output of the adapter while it reads as loaded: it throws std::runtime_error instead.
[[nodiscard]] std::uint16_t peft_factor_to_bf16(float value);

// One adapted module of a Hugging Face PEFT LoRA adapter: W x becomes W x + scale * B (A x), with A [rank, in] and
// B [out, rank] stored as the tensors named here.
struct PeftLoraModule {
    std::string module;   // the module's path without PEFT's "base_model.model." prefix, e.g.
                          // "model.language_model.layers.3.self_attn.q_proj"
    std::string a_tensor; // "<prefix><module>.lora_A.weight"
    std::string b_tensor; // "<prefix><module>.lora_B.weight"
    std::uint32_t rank  = 0;
    std::uint64_t in    = 0; // A's columns
    std::uint64_t out   = 0; // B's rows
    double alpha        = 0; // as configured (reported only; it may lie outside FP32's range where scale does not)
    float scale         = 0; // alpha / rank, or alpha / sqrt(rank) with rsLoRA (PEFT's `scaling`)
    // Of two adapters joined (the constructor from two): the first ranks, which are the always-on adapter's. 0 otherwise.
    std::uint32_t always = 0;
};

// The two factors of a module that PeftLoraModule does not describe (a mixture's routed experts: PeftExperts, artifact/peft_experts.h).
struct PeftFactorPair {
    std::string module; // the path without PEFT's prefix, up to ".lora_A.weight"
    std::string a_tensor, b_tensor;
};

// An adapted token embedding: row t becomes W[t] + scale * B A[:, t], with A [rank, vocabulary] and B [width, rank].
struct PeftEmbedding {
    std::string module, a_tensor, b_tensor;
    std::uint32_t rank       = 0;
    std::uint64_t vocabulary = 0, width = 0;
    float scale = 0;
};

// A module's weight that the adapter replaces whole (modules_to_save): `tensor` [out, in].
struct PeftWholeWeight {
    std::string module, tensor;
    std::uint64_t in = 0, out = 0;
};

// The parts beyond plain LoRA on projections that a model takes. A part it does not take is refused by name.
struct PeftParts {
    bool experts   = false; // routed experts: target_parameters, one module an expert, stacked factors
    bool embedding = false; // lora_embedding_A / lora_embedding_B
    bool whole     = false; // modules_to_save: PeftWholeWeight, for the model to check
};

// The two files an adapter path names: its directory's, or the file itself and the adapter_config.json beside it. Reads
// no content and checks nothing (the adapter's constructor does).
struct PeftLoraFiles {
    std::filesystem::path weights;
    std::filesystem::path config;
};
[[nodiscard]] PeftLoraFiles peft_lora_files(const std::filesystem::path& path);

// A PEFT LoRA adapter as Hugging Face stores it: `adapter_model.safetensors` with `adapter_config.json` beside it.
// The constructor validates the configuration and pairs the tensors; it refuses every feature that is not plain LoRA
// on linear weights (DoRA, LoRA biases, modules_to_save, trainable tokens, layer replication, fan_in_fan_out,
// aLoRA, QALoRA, ...) and every tensor it cannot place, naming it; and the parts of `parts` that the model does not take. Tensor data is read
// on request.
class PeftLoraAdapter {
public:
    // `path`: the adapter's directory, or its .safetensors file (adapter_config.json must lie beside it). A GGUF
    // adapter (llama.cpp's export) is refused by name.
    explicit PeftLoraAdapter(const std::filesystem::path& path, const PeftParts& parts = {});
    // What a request runs that both adapters apply to: W x + s_a B_a (A_a x) + s_g B_g (A_g x). A projection that both adapt is one module of both ranks, the
    // always-on adapter's first (PeftLoraModule::always of them) with its own factors and scale, the gated one's B multiplied by s_g / s_a; any other module is
    // the one adapter's. `key` gives a module path's name in the model, so that two spellings of one projection meet; an always-on module it gives none for is
    // left out (what that adapter changes in the weights themselves, for every request). Whole weights are left out alike. The routed experts' pairs and the
    // embeddings are not joined here: ExpertLoraBank and TokenLora read them from always_on() and gated(), and embedding() says only that there is one.
    PeftLoraAdapter(std::shared_ptr<const PeftLoraAdapter> always_on, std::shared_ptr<const PeftLoraAdapter> gated,
                    const std::function<std::string(const std::string&)>& key);
    ~PeftLoraAdapter();
    PeftLoraAdapter(const PeftLoraAdapter&)            = delete;
    PeftLoraAdapter& operator=(const PeftLoraAdapter&) = delete;

    [[nodiscard]] const std::filesystem::path& weights_path() const noexcept { return file_->path(); }
    [[nodiscard]] const std::filesystem::path& config_path() const noexcept { return config_path_; }
    // adapter_config.json as this adapter parsed it: what names its binding (a later read of the path may find another
    // generation of the file).
    [[nodiscard]] const std::string& config_text() const noexcept { return config_text_; }
    [[nodiscard]] const SafetensorsFile& file() const noexcept { return *file_; }
    [[nodiscard]] const std::vector<PeftLoraModule>& modules() const noexcept { return modules_; }
    // With PeftParts: the routed experts' factor pairs in path order, the adapted embedding, the replaced weights.
    [[nodiscard]] const std::vector<PeftFactorPair>& expert_pairs() const noexcept { return expert_pairs_; }
    [[nodiscard]] const std::optional<PeftEmbedding>& embedding() const noexcept { return embedding_; }
    [[nodiscard]] const std::vector<PeftWholeWeight>& whole_weights() const noexcept { return whole_; }
    // Modules whose untouched base weight the file also holds (PEFT's save_embedding_layers): left out.
    [[nodiscard]] const std::vector<std::string>& base_copies() const noexcept { return base_copies_; }
    // The configured alpha of the module at `path` and its scale at `rank`: alpha / rank, or alpha / sqrt(rank) with rsLoRA. Refuses a rank that the
    // configuration contradicts, and a scale FP32 cannot hold.
    [[nodiscard]] std::pair<double, float> scaling(const std::string& path, std::uint64_t rank) const;
    [[nodiscard]] const std::string& base_model() const noexcept { return base_model_; }
    [[nodiscard]] const std::string& peft_version() const noexcept { return peft_version_; }
    [[nodiscard]] bool rslora() const noexcept { return rslora_; }
    // The weights file's size and last-write time (seconds since the epoch), which name its contents for the saved
    // prefix cache's fingerprint as the artifact's do.
    [[nodiscard]] std::uint64_t weights_bytes() const noexcept;
    [[nodiscard]] std::int64_t weights_mtime() const noexcept { return weights_mtime_; }
    // The sum of the A and B elements of the modules, the expert pairs and the embedding.
    [[nodiscard]] std::uint64_t parameter_count() const noexcept;
    // The stored element type of the factors ("F32", "BF16" or "F16"; one type for every factor).
    // The factors' stored type, or each of them ("BF16 and F32").
    [[nodiscard]] const std::string& dtype() const noexcept { return dtype_; }
    // The two adapters this one joins; null for one read from a file.
    [[nodiscard]] const std::shared_ptr<const PeftLoraAdapter>& always_on() const noexcept { return always_on_; }
    [[nodiscard]] const std::shared_ptr<const PeftLoraAdapter>& gated() const noexcept { return gated_; }

private:
    std::filesystem::path config_path_;
    std::string config_text_;
    std::unique_ptr<SafetensorsFile> file_;
    std::vector<PeftLoraModule> modules_;
    std::vector<PeftFactorPair> expert_pairs_;
    std::optional<PeftEmbedding> embedding_;
    std::vector<PeftWholeWeight> whole_;
    std::vector<std::string> base_copies_;
    // rank_pattern's and alpha_pattern's keys in file order, and the defaults.
    std::vector<std::pair<std::string, std::uint64_t>> rank_pattern_;
    std::vector<std::pair<std::string, double>> alpha_pattern_;
    std::uint64_t default_rank_ = 8;
    double default_alpha_       = 8.0;
    std::string base_model_, peft_version_, dtype_;
    bool rslora_                = false;
    std::int64_t weights_mtime_ = 0;
    std::shared_ptr<const PeftLoraAdapter> always_on_, gated_;
};

} // namespace infernix::artifact
