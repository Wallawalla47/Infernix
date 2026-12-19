#include "models/mistral5/load/mtp.h"

#include "artifact/views.h"
#include "models/mistral5/config.h"

namespace infernix::models::mistral5 {

MtpBinding bind_mtp_attention(artifact::Binder& binder, LoadMatrixPlan& plan) {
    const auto& components = binder.reader().directory().components;
    const auto& text = components.at("text").config;
    const auto cfg = parse_mtp_config(components.at("mtp").config, text);
    if (cfg.fp8_kv_cache || cfg.topk != 2048 || cfg.index_heads != 4 || cfg.index_head_dim != 128 ||
        cfg.index_norm_eps != 1e-6F || parse_text_config(text).norm_eps != 1e-5F) {
        throw artifact::ArtifactError("unsupported Mistral 5 MTP attention");
    }
    const auto norm = [&](const char* name) {
        return binder.parameter(name, {3072}, artifact::Residency::Device, QType::BF16);
    };
    return {norm("mtp/embedding_norm"), norm("mtp/hidden_norm"), norm("mtp/attention_norm"),
            projection(binder, plan, {{"mtp/stem", 3072}}, 6144, "mtp/stem_input", ProjectionForm::Draft),
            bind_sparse_mqa(binder, plan, std::nullopt, WeightSet::Default)};
}

MtpOperands mtp_operands(const MtpBinding& b, const artifact::MaterializedArtifact& backing,
                          const LoadedMatrices& converted) {
    const auto norm = [&](const artifact::ParameterReference& ref) {
        return weight_tensor(artifact::bind_view(ref, backing), {3072});
    };
    // The validated QKV parent is Q (4096), K (256), V (256).
    // Slice the native parent so codes and all scale planes advance together.
    const auto rows = [&](artifact::ObjectHandle object, std::uint64_t start, std::uint64_t count) {
        const auto& parent = backing.device_parent(object);
        return native_weight({{count, 3072}, {{&parent, start * 3072, (start + count) * 3072}}});
    };
    MtpOperands p{norm(b.embedding_norm), norm(b.hidden_norm), norm(b.attention_norm),
                  projection_weight(b.stem, backing, converted), rows(b.attention.qkv, 4096, 512),
                  rows(b.attention.key, 0, 128), sparse_mqa_operands(b.attention, backing, converted)};
    p.attention.policy = ops::LinearPolicy::A16ColumnInvariant;
    return p;
}

bool has_q2_draft(const artifact::Reader& reader) {
    const auto& directory = reader.directory();
    if (!directory.components.contains("mtp")) { return false; }
    for (const char* name : {"mtp/moe/experts/0/up", "mtp/moe/experts/0/down"}) {
        const auto it = directory.bindings.find(name);
        if (it == directory.bindings.end() || it->second.parts.empty() ||
            reader.geometry(it->second.parts.front().object).format != QType::Q2_G64_FP16) {
            return false;
        }
    }
    return true;
}

DraftBinding bind_draft(artifact::Binder& binder, LoadMatrixPlan& plan, const TextConfig& cfg, bool indexed) {
    const auto bank = [&](bool up) {
        artifact::ObjectHandle handle;
        const std::uint64_t rows = up ? 4096 : 768, k = up ? 768 : 4096;
        std::uint64_t cursor = 0;
        for (int i = 0; i < 512; ++i) {
            const auto prefix = "mtp/moe/experts/" + std::to_string(i) + "/";
            const auto ref = binder.parameter(prefix + (up ? "up" : "down"), {rows, k});
            if (!binder.use(ref.name, up ? "mtp/moe/latent_input" : prefix + "activated").activation_policy) {
                throw artifact::ArtifactError(ref.name + ": missing activation policy");
            }
            for (const auto& part : ref.binding.parts) {
                if (!cursor) { handle = part.object; }
                if (part.object != handle || part.begin != cursor) {
                    throw artifact::ArtifactError(ref.name + ": draft bank row order");
                }
                cursor = part.end;
            }
        }
        const auto& g = binder.reader().geometry(handle);
        if (g.shape != artifact::Shape{512 * rows, k} || g.elements != cursor ||
            (g.format != QType::Q2_G64_FP16 && g.format != QType::Q4_G64_FP16 && g.format != QType::BF16)) {
            throw artifact::ArtifactError("MTP bank format or extent");
        }
        return handle;
    };
    const auto norm = [&](const char* name) {
        return binder.parameter(name, {3072}, artifact::Residency::Device, QType::BF16);
    };
    DraftBinding b{bind_mtp_attention(binder, plan),
                   bind_latent(binder, plan, std::nullopt, WeightSet::Default, cfg),
                   bind_ffn(binder, plan, std::nullopt, WeightSet::Default, cfg.relu2_clamp),
                   bank(true), bank(false), norm("mtp/moe/pre_norm"), norm("mtp/ffn_norm"), norm("mtp/final_norm")};
    if (binder.reader().geometry(b.up).format != binder.reader().geometry(b.down).format) {
        throw artifact::ArtifactError("MTP expert banks disagree on format");
    }
    if (indexed) {
        const auto& spec = binder.reader().directory().component("text").proposal;
        if (!spec || !spec->indexed || !spec->rows || spec->rows > cfg.vocab_size) {
            throw artifact::ArtifactError("Nano --lm-head-draft needs an indexed --proposal head");
        }
        auto head = binder.parameter("proposal/head", {spec->rows, cfg.hidden},
                                     artifact::Residency::Device, QType::Q4_G64_FP16);
        if (!binder.use(head.name, "mtp/final_hidden").activation_policy) {
            throw artifact::ArtifactError("Nano proposal head has no MTP activation policy");
        }
        auto ids = binder.parameter("proposal/token_ids", {spec->rows}, artifact::Residency::Device, QType::INT32);
        const auto map = binder.values(ids.binding, QType::INT32).integers();
        std::vector<bool> seen(cfg.vocab_size);
        for (auto id : map) {
            if (id < 0 || static_cast<std::size_t>(id) >= seen.size() || seen[id]) {
                throw artifact::ArtifactError("Nano proposal token ids must be distinct vocabulary ids");
            }
            seen[id] = true;
        }
        b.proposal = ProposalBinding{std::move(head), std::move(ids), static_cast<int>(spec->rows)};
    }
    return b;
}

DraftBlock draft_operands(const DraftBinding& b, const artifact::MaterializedArtifact& backing,
                           const LoadedMatrices& converted) {
    const auto norm = [&](const artifact::ParameterReference& ref) {
        return weight_tensor(artifact::bind_view(ref, backing), {3072});
    };
    DraftBlock draft{mtp_operands(b.stem, backing, converted), latent_operands(b.latent, backing, converted),
                     ffn_operands(b.shared, backing, converted), projection_weight(b.up, backing, converted),
                     projection_weight(b.down, backing, converted), norm(b.shortcut_norm), norm(b.ffn_norm),
                     norm(b.final_norm)};
    draft.latent.policy = draft.shared.policy = ops::LinearPolicy::A16ColumnInvariant;
    if (b.proposal) {
        const auto& p = *b.proposal;
        draft.proposal = IndexedHead{native_weight(artifact::bind_view(p.head, backing)),
                                     weight_tensor(artifact::bind_view(p.ids, backing), {p.rows})};
    }
    return draft;
}

} // namespace infernix::models::mistral5
