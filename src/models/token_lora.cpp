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
        head_rank_ = padded(m.module, m.rank), head_ranks_ = m.rank, head_scale_ = m.scale, head_always_ = static_cast<std::int32_t>(m.always);
        head_a_    = reserve(static_cast<std::size_t>(head_rank_) * width);
        head_b_    = reserve(static_cast<std::size_t>(up16(vocabulary)) * head_rank_);
        const std::vector<float> a = adapter.file().read_f32(m.a_tensor);
        std::transform(a.begin(), a.end(), data_.begin() + static_cast<std::ptrdiff_t>(head_a_), artifact::peft_factor_to_bf16);
        put_b(head_b_, adapter.file().read_f32(m.b_tensor), vocabulary, m.rank, head_rank_);
    }
    const auto embed = [&](const artifact::PeftLoraAdapter& of, Embedding& to) {
        const auto& e = of.embedding();
        if (!e) { return; }
        if (!e->module.ends_with("embed_tokens") && !e->module.ends_with("tok_embeddings") && !e->module.ends_with("llm.embed")) {
            refuse("it adapts the embedding '" + e->module + "', which is not the token embedding");
        }
        shape(e->module, e->vocabulary, e->width, vocabulary, width, e->width == width && padded_vocabulary(e->vocabulary));
        to.rank = padded(e->module, e->rank), to.ranks = e->rank, to.scale = e->scale;
        to.a    = reserve(static_cast<std::size_t>(vocabulary) * to.rank);
        to.b    = reserve(static_cast<std::size_t>(up16(width)) * to.rank);
        const std::vector<float> a = of.file().read_f32(e->a_tensor); // [rank, vocabulary]: a token's ranks stand together here
        for (std::uint64_t t = 0; t < vocabulary; ++t) {
            for (std::uint32_t j = 0; j < e->rank; ++j) { data_[to.a + t * static_cast<std::size_t>(to.rank) + j] = artifact::peft_factor_to_bf16(a[j * e->vocabulary + t]); }
        }
        put_b(to.b, of.file().read_f32(e->b_tensor), width, e->rank, to.rank);
    };
    if (adapter.gated() != nullptr) {
        embed(*adapter.always_on(), embedding_always_);
        embed(*adapter.gated(), embedding_);
    } else {
        embed(adapter, embedding_);
    }
}

HeadLora TokenLora::head(const void* base) const {
    if (!adapts_head()) { return {}; }
    const auto* at = static_cast<const std::uint16_t*>(base);
    return {.a = {at + head_a_, head_rank_, width_, {}, {0, {head_always_}}}, .b = at + head_b_, .rows = vocabulary_, .rank = head_rank_, .scale = head_scale_};
}

EmbeddingLora TokenLora::embedding(const void* base) const {
    if (!adapts_embedding()) { return {}; }
    const auto* at = static_cast<const std::uint16_t*>(base);
    EmbeddingLora out{.width = width_};
    if (embedding_.rank > 0) {
        out.a = bf16_table(at + embedding_.a, vocabulary_, embedding_.rank), out.b = at + embedding_.b, out.rank = embedding_.rank, out.scale = embedding_.scale;
    }
    if (const Embedding& e = embedding_always_; e.rank > 0) { out.always = {bf16_table(at + e.a, vocabulary_, e.rank), at + e.b, e.rank, e.scale}; }
    return out;
}

std::size_t TokenLora::workspace_bytes(std::int32_t columns) const { return token_lora_workspace_bytes(std::max({head_rank_, embedding_.rank, embedding_always_.rank}), columns); }

std::string TokenLora::describe() const {
    std::string out;
    if (adapts_head()) { out = "output head, rank " + std::to_string(head_ranks_); }
    if (adapts_embedding()) { out += (out.empty() ? "" : "; ") + std::string("token embedding, rank ") + std::to_string(embedding_.ranks + embedding_always_.ranks); }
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
    const auto add = [&](const Weight& a, const std::uint16_t* b, std::int32_t rank, float scale, const ops::LoraLaneMask& lanes) {
        if (b == nullptr) { return; }
        auto scope = workspace.scope();
        Tensor u   = workspace.alloc(DType::BF16, {rank, columns});
        ops::embedding(ids.view({columns}), a, u, stream); // the token's ranks, bit for bit
        ops::LoraTermArgs args{};
        args.columns = columns, args.rank = rank;
        args.targets[0] = {.b = b, .u = static_cast<const std::uint16_t*>(u.data), .y = rows.data, .rows = e.width, .y_stride = static_cast<std::int32_t>(rows.nb[1] / 2), .scale = scale,
                           .u_stride = rank};
        args.count = 1;
        if (lanes.enabled != nullptr) { args.enabled = lanes.enabled, args.slots = lanes.slots, args.width = std::max(lanes.width, 1); }
        ops::lora_term_add(args, stream);
    };
    add(e.always.a, e.always.b, e.always.rank, e.always.scale, {});
    add(e.a, e.b, e.rank, e.scale, e.lanes);
}

} // namespace infernix::models
