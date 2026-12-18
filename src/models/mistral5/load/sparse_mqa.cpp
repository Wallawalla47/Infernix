#include "models/mistral5/load/sparse_mqa.h"

#include "artifact/views.h"

#include <string>

namespace infernix::models::mistral5 {

using artifact::ObjectHandle;
using artifact::Residency;

SparseMqaBinding bind_sparse_mqa(artifact::Binder& binder, LoadMatrixPlan& plan,
                                  std::optional<std::uint32_t> block, WeightSet set, bool reference) {
    const std::string prefix = block ? "text/blocks/" + std::to_string(*block) + "/" : "mtp/";
    const auto a = prefix + "attention/", i = a + "indexer/", x = prefix + "mixer_input";
    const auto matrix = [&](std::initializer_list<Member> members, std::uint64_t k,
                            const std::string& input, bool scaled) {
        const auto mx = reference ? ProjectionForm::Mxfp8Reference : ProjectionForm::Mxfp8;
        const auto form = !block ? ProjectionForm::Draft : scaled && set != WeightSet::Exact ? mx : ProjectionForm::Stored;
        return projection(binder, plan, members, k, input, form);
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
        return projection_weight(object, backing, converted);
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
