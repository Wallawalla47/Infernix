#pragma once

// A --lora adapter's terms on the token embedding and the output head (docs/lora.md), for every model family. Packed once in host memory and uploaded as it is.
//
// The head: logits[:, t] += scale B (A h[:, t]), h the head's own input, over the FP32 or BF16 logits of every row (a screened head's approximate rows would rank
// without the term, so an adapted call computes the whole head). The embedding, as PEFT applies lora_embedding_A and _B: the token's row += scale B A[:, token],
// before the model does anything else with it.

#include "artifact/peft_lora.h"
#include "core/arena.h"
#include "core/tensor.h"
#include "core/weight.h"
#include "infernix/ops/lora.h"

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <functional>
#include <optional>
#include <string>
#include <vector>

namespace infernix::models {

struct HeadLora {
    ops::LoraShrinkWeight a{};
    const std::uint16_t* b = nullptr; // BF16 [rows rounded up to 16][rank]
    std::int32_t rows = 0, rank = 0;
    float scale = 0;

    [[nodiscard]] bool present() const noexcept { return b != nullptr; }
};

struct EmbeddingLora {
    // The term of an always-on adapter beside a gated one: every column takes it, before the gated adapter's own (which may be absent).
    struct Always {
        Weight a{};
        const std::uint16_t* b = nullptr;
        std::int32_t rank      = 0;
        float scale            = 0;
    } always;
    Weight a{};                       // BF16 [vocabulary, rank]: a token's row
    const std::uint16_t* b = nullptr; // BF16 [width rounded up to 16][rank]
    std::int32_t width = 0, rank = 0;
    float scale = 0;
    ops::LoraLaneMask lanes{};        // --dynamic-lora: the columns that take the term (none named: all)

    [[nodiscard]] bool present() const noexcept { return b != nullptr || always.b != nullptr; }
};

class TokenLora {
public:
    // `head`: the adapter's module on the output head, if any; its embedding from adapter.embedding(). `vocabulary` and `width` are the model's: an adapter for
    // another base model is refused (artifact::ArtifactError), naming the module. A checkpoint may pad its vocabulary: the rows past the model's are left out. Of a
    // joined adapter (PeftLoraAdapter::always_on) the head holds both adapters' ranks and the embedding a term of each.
    TokenLora(const artifact::PeftLoraAdapter& adapter, std::optional<std::size_t> head, std::uint64_t vocabulary, std::uint64_t width);

    // The adapter's module on the output head: Hugging Face's lm_head, or a checkpoint's own name.
    [[nodiscard]] static bool names_head(const std::string& module);

    [[nodiscard]] bool empty() const noexcept { return data_.empty(); }
    [[nodiscard]] bool adapts_head() const noexcept { return head_rank_ > 0; }
    [[nodiscard]] bool adapts_embedding() const noexcept { return embedding_.rank > 0 || embedding_always_.rank > 0; }
    [[nodiscard]] std::uint64_t bytes() const noexcept { return data_.size() * sizeof(std::uint16_t); } // of a device copy
    void upload(const std::function<void(std::uint64_t, const void*, std::size_t)>& write) const { if (!empty()) { write(0, data_.data(), bytes()); } }
    [[nodiscard]] HeadLora head(const void* base) const;
    [[nodiscard]] EmbeddingLora embedding(const void* base) const;
    // Workspace of the two terms over `columns` columns (the larger: they never run in one scope).
    [[nodiscard]] std::size_t workspace_bytes(std::int32_t columns) const;
    [[nodiscard]] std::string describe() const; // "output head, rank 16", "token embedding, rank 8"

private:
    std::vector<std::uint16_t> data_;
    struct Embedding {
        std::size_t a = 0, b = 0; // values
        std::int32_t rank   = 0;  // padded
        std::uint32_t ranks = 0;  // the adapter's
        float scale         = 0;
    };
    std::size_t head_a_ = 0, head_b_ = 0; // values
    std::int32_t head_rank_ = 0, head_always_ = 0; // padded; of them an always-on adapter's
    std::int32_t vocabulary_ = 0, width_ = 0;
    std::uint32_t head_ranks_ = 0; // the adapter's
    float head_scale_ = 0;
    Embedding embedding_, embedding_always_;
};

// BF16 rows [rows, width] as an embedding table.
[[nodiscard]] Weight bf16_table(const std::uint16_t* values, std::int32_t rows, std::int32_t width);
[[nodiscard]] std::size_t token_lora_workspace_bytes(std::int32_t rank, std::int32_t columns);
// logits (FP32 or BF16 [rows, T]) += the head's term of its input x (BF16 [width, T]); `lanes`: --dynamic-lora's columns.
void add_head_lora(const HeadLora& head, const Tensor& x, Tensor& logits, WorkspaceArena& workspace, cudaStream_t stream, const ops::LoraLaneMask& lanes = {});
// terms (FP32 [rows or more, T]) = the head's term alone, zero past its rows: what a screened head adds to its scores (ops::screened_head_logits).
void head_lora_terms(const HeadLora& head, const Tensor& x, Tensor& terms, WorkspaceArena& workspace, cudaStream_t stream, const ops::LoraLaneMask& lanes = {});
// rows (BF16 [width, T], an embedding's output of `ids`, I32 [T] on the device) += the embedding's term.
void add_embedding_lora(const EmbeddingLora& embedding, const Tensor& ids, Tensor& rows, WorkspaceArena& workspace, cudaStream_t stream);

} // namespace infernix::models
