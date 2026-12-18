#include "models/mistral5/load/sparse_mqa.h"

#include "artifact/views.h"

#include <string>

namespace infernix::models::mistral5 {
namespace {

using artifact::ArtifactError;
using artifact::ObjectHandle;
using artifact::Residency;

struct Member {
    std::string name;
    std::uint64_t rows;
};

// Resolve physical parents from logical bindings. Neither the order of
// objects in the file nor physical IDs are part of the model contract.
ObjectHandle projection(artifact::Binder& binder, LoadMatrixPlan& plan, std::initializer_list<Member> group,
                        std::uint64_t k, const std::string& input, bool draft, bool scaled, WeightSet set) {
    const bool convert = !draft && scaled && set != WeightSet::Exact;
    std::vector<const artifact::Use*> uses;
    ObjectHandle handle;
    std::uint64_t rows = 0, cursor = 0;
    for (const auto& m : group) {
        const auto& use = binder.use(m.name, input);
        if (!use.activation_policy) { throw ArtifactError(m.name + ": missing activation policy"); }
        uses.push_back(&use);
        const auto ref = binder.parameter(m.name, {m.rows, k}, convert ? Residency::Values : Residency::Device);
        for (const auto& part : ref.binding.parts) {
            if (!cursor) { handle = part.object; }
            if (handle != part.object || part.begin != cursor) {
                throw ArtifactError(m.name + ": incompatible sparse projection parent order");
            }
            cursor = part.end;
        }
        rows += m.rows;
    }
    const auto& g = binder.reader().geometry(handle);
    if (g.shape != artifact::Shape{rows, k} || cursor != g.elements || (!draft && g.format != QType::BF16)) {
        throw ArtifactError(input + ": incompatible sparse projection geometry or format");
    }
    if (convert) { plan.add(binder.reader(), uses, artifact::LoadForm::Mxfp8Stored); }
    return handle;
}

} // namespace

SparseMqaBinding bind_sparse_mqa(artifact::Binder& binder, LoadMatrixPlan& plan,
                                  std::optional<std::uint32_t> block, WeightSet set) {
    const std::string prefix = block ? "text/blocks/" + std::to_string(*block) + "/" : "mtp/";
    const auto a = prefix + "attention/", i = a + "indexer/", x = prefix + "mixer_input";
    const auto matrix = [&](std::initializer_list<Member> members, std::uint64_t k,
                            const std::string& input, bool scaled) {
        return projection(binder, plan, members, k, input, !block, scaled, set);
    };
    SparseMqaBinding result;
    result.qkv = matrix({{a + "query", 4096}, {a + "key", 256}, {a + "value", 256}}, 3072, x, true);
    result.output = matrix({{a + "output", 3072}}, 4096, a + "attended", true);
    result.index_query = matrix({{i + "query", 512}}, 3072, i + "query_input", true);
    // Q8 drafter keys can have an independent four-row BF16 matrix.
    const auto key = binder.parameter(i + "key", {128, 3072});
    const auto weights = binder.parameter(i + "weights", {4, 3072}, Residency::Device, QType::BF16);
    if (key.binding.parts.front().object == weights.binding.parts.front().object) {
        result.key = matrix({{i + "key", 128}, {i + "weights", 4}}, 3072, x, false);
    } else {
        result.key = matrix({{i + "key", 128}}, 3072, x, false);
        result.weights = matrix({{i + "weights", 4}}, 3072, x, false);
    }
    const auto norm = [&](std::string name, std::uint64_t n) {
        return binder.parameter(i + name, {n}, Residency::Device, QType::BF16);
    };
    result.query_norm = norm("query_norm", 3072);
    result.query_bias = norm("query_norm_bias", 3072);
    result.key_norm = norm("key_norm", 128);
    result.key_bias = norm("key_norm_bias", 128);
    return result;
}

SparseMqaOperands sparse_mqa_operands(const SparseMqaBinding& b, const artifact::MaterializedArtifact& backing,
                                      const LoadedMatrices& converted) {
    const auto weight = [&](ObjectHandle object) {
        const auto it = converted.parents.find(object.index);
        const auto& parent = it == converted.parents.end() ? backing.device_parent(object) : it->second;
        return native_weight({parent.geometry.shape, {{&parent, 0, parent.geometry.elements}}});
    };
    const auto norm = [&](const artifact::ParameterReference& ref) {
        const auto region = contiguous_weight_region(artifact::bind_view(ref, backing));
        auto* words = reinterpret_cast<const std::uint16_t*>(region.parent->device);
        return Tensor(const_cast<std::uint16_t*>(words + region.begin), DType::BF16,
                      {static_cast<int>(region.end - region.begin)});
    };
    return {.qkv = weight(b.qkv), .output = weight(b.output), .index_query = weight(b.index_query),
            .index_key = weight(b.key), .index_weights = b.weights ? weight(*b.weights) : Weight{},
            .query_norm = norm(b.query_norm), .query_bias = norm(b.query_bias),
            .key_norm = {norm(b.key_norm), norm(b.key_bias)}};
}

} // namespace infernix::models::mistral5
