#include "models/token_lora.h"

#include "artifact/schema.h"
#include "core/device.h"
#include "infernix/ops/embedding.h"
#include "infernix/ops/lora_term_add.h"

#include <algorithm>
#include <stdexcept>

namespace infernix::models {
namespace {

constexpr std::size_t kBoundary = 128; // values: 256 bytes

constexpr std::uint64_t kPaddedRows = 4096; // the most rows a checkpoint pads its vocabulary by

std::int32_t up16(std::uint64_t n) { return static_cast<std::int32_t>((n + 15) / 16 * 16); }

} // namespace

bool TokenLora::names_head(const std::string& module) {
    return module == "lm_head" || module == "model.lm_head" || module == "model.language_model.lm_head" || module == "model.unembed_tokens" || module == "output" ||
           module == "model.llm.unembed";
}

TokenLora::TokenLora(const artifact::PeftLoraAdapter& adapter, std::optional<std::size_t> head, std::uint64_t vocabulary, std::uint64_t width)
    : vocabulary_(static_cast<std::int32_t>(vocabulary)), width_(static_cast<std::int32_t>(width)) {
    const auto refuse = [&](const std::string& what) {
        throw artifact::ArtifactError("LoRA adapter " + adapter.weights_path().parent_path().string() + " is refused: " + what);
    };
    const auto padded_vocabulary = [&](std::uint64_t rows) { return rows >= vocabulary && rows - vocabulary < kPaddedRows; };
    const auto shape = [&](const std::string& module, std::uint64_t in, std::uint64_t out, std::uint64_t want_in, std::uint64_t want_out, bool fits) {
        if (!fits) {
            refuse("its module '" + module + "' maps [" + std::to_string(in) + "] to [" + std::to_string(out) + "], but this model's maps [" + std::to_string(want_in) + "] to [" +
                   std::to_string(want_out) + "]: the adapter was trained for another base model" + (adapter.base_model().empty() ? "" : " (it names " + adapter.base_model() + ")"));
        }
    };
    const auto padded = [&](const std::string& module, std::uint32_t rank) {
        if (up16(rank) > ops::kLoraMaxRank) {
            refuse("its rank is " + std::to_string(rank) + " (module '" + module + "'), and Infernix currently supports LoRA adapters up to rank " + std::to_string(ops::kLoraMaxRank));
        }
        return up16(rank);
    };
    const auto reserve = [&](std::size_t values) {
        const std::size_t at = data_.size();
        data_.resize(at + (values + kBoundary - 1) / kBoundary * kBoundary, 0);
        return at;
    };
    const auto put_b = [&](std::size_t at, const std::vector<float>& b, std::uint64_t rows, std::uint32_t rank, std::int32_t stride) {
        for (std::uint64_t i = 0; i < rows; ++i) {
            for (std::uint32_t j = 0; j < rank; ++j) { data_[at + i * static_cast<std::size_t>(stride) + j] = artifact::peft_factor_to_bf16(b[i * rank + j]); }
        }
    };
    if (head) {
        const artifact::PeftLoraModule& m = adapter.modules().at(*head);
        shape(m.module, m.in, m.out, width, vocabulary, m.in == width && padded_vocabulary(m.out));
        head_rank_ = padded(m.module, m.rank), head_ranks_ = m.rank, head_scale_ = m.scale;
        head_a_    = reserve(static_cast<std::size_t>(head_rank_) * width);
        head_b_    = reserve(static_cast<std::size_t>(up16(vocabulary)) * head_rank_);
        const std::vector<float> a = adapter.file().read_f32(m.a_tensor);
        std::transform(a.begin(), a.end(), data_.begin() + static_cast<std::ptrdiff_t>(head_a_), artifact::peft_factor_to_bf16);
        put_b(head_b_, adapter.file().read_f32(m.b_tensor), vocabulary, m.rank, head_rank_);
    }
    if (const auto& e = adapter.embedding()) {
        if (!e->module.ends_with("embed_tokens") && !e->module.ends_with("tok_embeddings") && !e->module.ends_with("llm.embed")) {
            refuse("it adapts the embedding '" + e->module + "', which is not the token embedding");
        }
        shape(e->module, e->vocabulary, e->width, vocabulary, width, e->width == width && padded_vocabulary(e->vocabulary));
        embedding_rank_ = padded(e->module, e->rank), embedding_ranks_ = e->rank, embedding_scale_ = e->scale;
        embedding_a_    = reserve(static_cast<std::size_t>(vocabulary) * embedding_rank_);
        embedding_b_    = reserve(static_cast<std::size_t>(up16(width)) * embedding_rank_);
        const std::vector<float> a = adapter.file().read_f32(e->a_tensor); // [rank, vocabulary]: a token's ranks stand together here
        for (std::uint64_t t = 0; t < vocabulary; ++t) {
            for (std::uint32_t j = 0; j < e->rank; ++j) { data_[embedding_a_ + t * static_cast<std::size_t>(embedding_rank_) + j] = artifact::peft_factor_to_bf16(a[j * e->vocabulary + t]); }
        }
        put_b(embedding_b_, adapter.file().read_f32(e->b_tensor), width, e->rank, embedding_rank_);
    }
}

HeadLora TokenLora::head(const void* base) const {
    if (!adapts_head()) { return {}; }
    const auto* at = static_cast<const std::uint16_t*>(base);
    return {.a = {at + head_a_, head_rank_, width_, {}}, .b = at + head_b_, .rows = vocabulary_, .rank = head_rank_, .scale = head_scale_};
}

EmbeddingLora TokenLora::embedding(const void* base) const {
    if (!adapts_embedding()) { return {}; }
    const auto* at = static_cast<const std::uint16_t*>(base);
    return {.a = bf16_table(at + embedding_a_, vocabulary_, embedding_rank_), .b = at + embedding_b_, .width = width_, .rank = embedding_rank_,
            .scale = embedding_scale_};
}

std::size_t TokenLora::workspace_bytes(std::int32_t columns) const { return token_lora_workspace_bytes(std::max(head_rank_, embedding_rank_), columns); }

std::string TokenLora::describe() const {
    std::string out;
    if (adapts_head()) { out = "output head, rank " + std::to_string(head_ranks_); }
    if (adapts_embedding()) { out += (out.empty() ? "" : "; ") + std::string("token embedding, rank ") + std::to_string(embedding_ranks_); }
    return out;
}

Weight bf16_table(const std::uint16_t* values, std::int32_t rows, std::int32_t width) {
    Weight table{};
    table.qtype = QType::BF16, table.layout = QuantLayout::Contiguous, table.ndim = 2;
    table.n = table.shape[0] = table.padded_shape[0] = rows;
    table.k = table.shape[1] = table.padded_shape[1] = width;
    table.qdata = table.payload = values;
    table.payload_bytes         = static_cast<std::uint64_t>(rows) * width * sizeof(std::uint16_t);
    return table;
}

std::size_t token_lora_workspace_bytes(std::int32_t rank, std::int32_t columns) {
    return rank == 0 ? 0 : (static_cast<std::size_t>(rank) * static_cast<std::size_t>(columns) * 2 + 255) / 256 * 256 + 256;
}

namespace {

void head_term(const HeadLora& head, const Tensor& x, Tensor& logits, WorkspaceArena& workspace, cudaStream_t stream, const ops::LoraLaneMask& lanes, bool alone) {
    const bool fp32         = logits.dtype == DType::FP32;
    const std::int64_t size = fp32 ? 4 : 2;
    if ((!fp32 && logits.dtype != DType::BF16) || logits.ne[0] < head.rows || logits.ne[1] != x.ne[1]) { throw std::logic_error("the output head's LoRA term: logits of another shape"); }
    auto scope                = workspace.scope();
    Tensor u                  = workspace.alloc(DType::BF16, {head.rank, x.ne[1]});
    ops::LoraShrinkWeight own = head.a;
    own.lanes                 = lanes;
    ops::lora_shrink(x, own, u, stream);
    ops::LoraTermArgs args{};
    args.columns = x.ne[1], args.rank = head.rank, args.fp32_out = fp32, args.alone = alone;
    args.targets[0] = {.b = head.b, .u = static_cast<const std::uint16_t*>(u.data), .y = logits.data, .rows = head.rows, .y_stride = static_cast<std::int32_t>(logits.nb[1] / size),
                       .scale = head.scale, .u_stride = head.rank};
    args.count = 1;
    ops::lora_term_add(args, stream);
}

} // namespace

void add_head_lora(const HeadLora& head, const Tensor& x, Tensor& logits, WorkspaceArena& workspace, cudaStream_t stream, const ops::LoraLaneMask& lanes) {
    if (head.present()) { head_term(head, x, logits, workspace, stream, lanes, false); }
}

void head_lora_terms(const HeadLora& head, const Tensor& x, Tensor& terms, WorkspaceArena& workspace, cudaStream_t stream, const ops::LoraLaneMask& lanes) {
    if (!head.present() || terms.dtype != DType::FP32) { throw std::logic_error("the output head's LoRA terms: an adapted head and an FP32 plane are needed"); }
    if (terms.ne[0] > head.rows) { CUDA_CHECK(cudaMemsetAsync(terms.data, 0, terms.bytes(), stream)); }
    head_term(head, x, terms, workspace, stream, lanes, true); // a column `lanes` leaves out has a zero U
}

void add_embedding_lora(const EmbeddingLora& e, const Tensor& ids, Tensor& rows, WorkspaceArena& workspace, cudaStream_t stream) {
    if (!e.present()) { return; }
    const auto columns = static_cast<std::int32_t>(ids.numel());
    if (rows.dtype != DType::BF16 || rows.ne[0] != e.width || rows.ne[1] != columns) { throw std::logic_error("the embedding's LoRA term: rows of another shape"); }
    auto scope = workspace.scope();
    Tensor u   = workspace.alloc(DType::BF16, {e.rank, columns});
    ops::embedding(ids.view({columns}), e.a, u, stream); // the token's ranks, bit for bit
    ops::LoraTermArgs args{};
    args.columns = columns, args.rank = e.rank;
    args.targets[0] = {.b = e.b, .u = static_cast<const std::uint16_t*>(u.data), .y = rows.data, .rows = e.width, .y_stride = static_cast<std::int32_t>(rows.nb[1] / 2), .scale = e.scale,
                       .u_stride = e.rank};
    args.count = 1;
    if (e.lanes.enabled != nullptr) {
        args.enabled = e.lanes.enabled, args.slots = e.lanes.slots, args.width = std::max(e.lanes.width, 1);
    }
    ops::lora_term_add(args, stream);
}

} // namespace infernix::models
