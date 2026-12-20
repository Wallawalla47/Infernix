#include "models/mistral5/load/dflash2.h"

#include "artifact/views.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <bit>

namespace infernix::models::mistral5 {
namespace {

using artifact::ArtifactError;
using Json = nlohmann::json;

constexpr std::uint64_t kHidden = 3072, kQuery = 3072, kKv = 1024, kIntermediate = 12288, kRank = 256;
constexpr std::uint64_t kTaps = 4, kGroup = 16, kKernelRows = 2 * kTaps * kHidden / kGroup;

std::string layer_name(std::size_t layer) { return "dflash2/layers/" + std::to_string(layer) + "/"; }

} // namespace

std::uint32_t BlockDraftConfig::ring(std::size_t layer, int context) const {
    // The Ops take rings of 2,048 slots and more, in powers of two.
    const auto whole = std::bit_ceil(static_cast<std::uint32_t>(std::max(context, 2048)));
    return std::min(windows.at(layer), whole);
}

BlockDraftConfig parse_block_draft(const Json& component, const TextConfig& text) {
    try {
        const auto is = [&](const Json& scope, const char* key, const Json& wanted) {
            if (scope.at(key) != wanted) { throw ArtifactError(std::string("unsupported DFlash2 drafter: ") + key); }
        };
        is(component, "architectures", Json::array({"DFlash2DraftModel"}));
        for (const auto& [key, wanted] : std::initializer_list<std::pair<const char*, int>>{
                 {"intermediate_size", 12288}, {"num_attention_heads", 24}, {"num_key_value_heads", 8}, {"head_dim", 128},
                 {"num_hidden_layers", 5}, {"sliding_window", 4096}, {"block_size", 16}, {"full_attention_window", 16384}}) {
            is(component, key, wanted);
        }
        is(component, "layer_types", Json::array({"sliding_attention", "sliding_attention", "sliding_attention",
                                                  "sliding_attention", "full_attention"}));
        is(component, "no_rope_layers", Json::array({4}));
        const auto& d = component.at("dflash_config");
        for (const auto& [key, wanted] : std::initializer_list<std::pair<const char*, int>>{
                 {"conv_kernel_size", 4}, {"conv_group_size", 16}, {"selector_rank", 256}}) {
            is(d, key, wanted);
        }
        BlockDraftConfig out;
        out.block = 16;
        out.rank = 256;
        out.candidates = d.at("selector_top_k").get<int>();
        if (out.candidates != 16 && out.candidates != 32) { throw ArtifactError("unsupported DFlash2 drafter: selector_top_k"); }
        out.taps = d.at("target_layer_ids").get<std::vector<int>>();
        if (out.taps.size() != 5 || !std::is_sorted(out.taps.begin(), out.taps.end()) ||
            std::adjacent_find(out.taps.begin(), out.taps.end()) != out.taps.end() || out.taps.front() < 0 ||
            out.taps.back() >= static_cast<int>(text.blocks.size())) {
            throw ArtifactError("DFlash2 target layers must be five ascending trunk blocks");
        }
        const int mask = d.at("mask_token_id").get<int>();
        if (mask < 0 || static_cast<std::uint64_t>(mask) >= text.vocab_size) { throw ArtifactError("DFlash2 mask token"); }
        out.windows = {4096, 4096, 4096, 4096, 16384};
        out.rotated = {true, true, true, true, false};
        out.geometry = {.hidden = 3072, .heads = 24, .kv_heads = 8, .head_dim = 128, .intermediate = 12288, .conv_group = 16,
                        .window = 16384, .conv_taps = 4,
                        .rms_norm_eps = component.at("rms_norm_eps").get<float>(),
                        .rope_theta = component.at("rope_parameters").at("rope_theta").get<float>(), .mask_token_id = mask,
                        .nvfp4_gate_up = dflash2::Nvfp4GateUp::LinearThenSwiGlu, .q8_mlp = false,
                        .feature_format = QType::NVFP4, .output_format = QType::NVFP4};
        if (out.geometry.rms_norm_eps != 1e-6F || out.geometry.rope_theta != 1e4F) {
            throw ArtifactError("unsupported DFlash2 drafter: epsilon or theta");
        }
        return out;
    } catch (const Json::exception& error) {
        throw ArtifactError(std::string("malformed DFlash2 config: ") + error.what());
    }
}

BlockDraftBinding bind_block_draft(artifact::Binder& binder, LoadMatrixPlan& plan, const TextConfig& text, bool indexed,
                                   bool screen) {
    BlockDraftBinding b;
    b.config = parse_block_draft(binder.reader().directory().component("dflash2").config, text);
    const auto direct = [&](const std::string& name, artifact::Shape shape) {
        return binder.parameter(name, std::move(shape), artifact::Residency::Device, QType::BF16);
    };
    const auto matrix = [&](std::initializer_list<Member> group, std::uint64_t k, const std::string& input, QType format) {
        const auto object = projection(binder, plan, group, k, input, ProjectionForm::Draft);
        if (binder.reader().geometry(object).format != format) {
            throw ArtifactError(group.begin()->name + ": not the form the DFlash2 drafter runs");
        }
        return object;
    };
    const std::string root = "dflash2/", selector = root + "candidate_selector/";
    b.features = matrix({{root + "feature_projection", kHidden}}, b.config.taps.size() * kHidden, root + "target_features",
                        QType::NVFP4);
    b.context_norm = direct(root + "context_norm", {kHidden});
    b.final_norm = direct(root + "final_norm", {kHidden});
    for (std::size_t i = 0; i < b.config.windows.size(); ++i) {
        const auto p = layer_name(i), a = p + "attention/";
        auto& l = b.layers.emplace_back();
        l.input_norm = direct(p + "input_norm", {kHidden});
        l.post_attention_norm = direct(p + "post_attention_norm", {kHidden});
        l.query_norm = direct(a + "query_norm", {128});
        l.key_norm = direct(a + "key_norm", {128});
        l.qkv = matrix({{a + "query", kQuery}, {a + "key", kKv}, {a + "value", kKv}}, kHidden, p + "query_projection_input",
                       QType::Q8_G32_FP16);
        // The context reads the block's own K and V words.
        std::uint64_t begin = kQuery;
        for (const char* role : {"context_key", "context_value"}) {
            const auto ref = binder.parameter(a + role, {kKv, kHidden});
            const auto& part = ref.binding.parts.front();
            if (!binder.use(ref.name, root + "context_input").activation_policy || ref.binding.parts.size() != 1 ||
                part.object != l.qkv || part.begin != begin * kHidden || part.end != (begin + kKv) * kHidden) {
                throw ArtifactError(a + role + ": expected the query block's own rows");
            }
            begin += kKv;
        }
        l.output = matrix({{a + "output", kHidden}}, kQuery, p + "attention_output", QType::NVFP4);
        l.gate_up = matrix({{p + "mlp/gate", kIntermediate}, {p + "mlp/up", kIntermediate}}, kHidden, p + "mlp_input",
                           QType::NVFP4);
        l.down = matrix({{p + "mlp/down", kHidden}}, kIntermediate, p + "mlp_product", QType::NVFP4);
        const auto conv = [&](const std::string& branch, artifact::ParameterReference& base, artifact::ObjectHandle& kernel) {
            base = direct(p + branch + "/base_kernel", {2, kTaps, kHidden});
            kernel = matrix({{p + branch + "/kernel_projection", kKernelRows}}, kHidden, p + branch + "_input", QType::BF16);
        };
        conv("attention_conv", l.attention_base, l.attention_projection);
        conv("mlp_conv", l.mlp_base, l.mlp_projection);
    }
    b.selector = matrix({{selector + "hidden_projection", kRank}}, kHidden, root + "final_hidden", QType::BF16);
    b.predecessor = direct(selector + "predecessor_codebook", {text.vocab_size, kRank});
    b.successor = direct(selector + "successor_codebook", {text.vocab_size, kRank});
    if (indexed) {
        b.proposal = bind_proposal(binder, text, "dflash2/final_hidden", screen);
    } else if (!binder.use("text/output_head", root + "final_hidden").activation_policy) {
        throw ArtifactError("the DFlash2 drafter has no use of the output head");
    }
    return b;
}

BlockDraft block_draft_operands(const BlockDraftBinding& b, const artifact::MaterializedArtifact& backing,
                                const LoadedMatrices& converted) {
    const auto tensor = [&](const artifact::ParameterReference& ref, std::initializer_list<std::int32_t> shape) {
        return weight_tensor(artifact::bind_view(ref, backing), shape);
    };
    const auto matrix = [&](artifact::ObjectHandle object) { return projection_weight(object, backing, converted); };
    const auto vocab = static_cast<std::int32_t>(b.predecessor.shape[0]);
    BlockDraft out{b.config, {}, {}};
    if (b.proposal) { out.proposal = indexed_head(*b.proposal, backing); }
    auto& p = out.operands;
    p.rope = ops::prepare_rope(128, b.config.geometry.rope_theta);
    p.feature_projection = matrix(b.features);
    p.context_norm = tensor(b.context_norm, {3072});
    p.final_norm = tensor(b.final_norm, {3072});
    p.selector_hidden = matrix(b.selector);
    p.predecessor_codebook = tensor(b.predecessor, {256, vocab});
    p.successor_codebook = tensor(b.successor, {256, vocab});
    for (std::size_t i = 0; i < b.layers.size(); ++i) {
        const auto& from = b.layers[i];
        const auto rows = [&](std::uint64_t start) {
            const auto& parent = backing.device_parent(from.qkv);
            return native_weight({{kKv, kHidden}, {{&parent, start * kHidden, (start + kKv) * kHidden}}});
        };
        p.layers.push_back({.input_norm = tensor(from.input_norm, {3072}),
                            .post_attention_norm = tensor(from.post_attention_norm, {3072}),
                            .query_key_value = matrix(from.qkv),
                            .context_key = rows(kQuery),
                            .context_value = rows(kQuery + kKv),
                            .query_norm = tensor(from.query_norm, {128}),
                            .key_norm = tensor(from.key_norm, {128}),
                            .output = matrix(from.output),
                            .gate_up = matrix(from.gate_up),
                            .down = matrix(from.down),
                            .attention_base = tensor(from.attention_base, {3072, 4, 2}),
                            .mlp_base = tensor(from.mlp_base, {3072, 4, 2}),
                            .attention_projection = matrix(from.attention_projection),
                            .mlp_projection = matrix(from.mlp_projection),
                            .rotate = b.config.rotated[i]});
    }
    return out;
}

} // namespace infernix::models::mistral5
