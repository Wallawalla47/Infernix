#include "models/mistral5/load/ffn.h"

namespace infernix::models::mistral5 {

FfnBinding bind_ffn(artifact::Binder& binder, LoadMatrixPlan& plan, const std::optional<Block>& block,
                     WeightSet set, float clamp, bool reference) {
    if ((block && block->ffn == Ffn::None) || clamp != 16.0F) {
        throw artifact::ArtifactError("Mistral 5 FFN requires a dense or shared expert with clamp 16");
    }
    const std::string prefix = block ? "text/blocks/" + std::to_string(block->index) + "/" : "mtp/";
    const bool dense = block && block->ffn == Ffn::Dense;
    const auto a = prefix + (dense ? "ffn/" : "moe/shared/");
    const std::uint64_t width = dense ? 12288 : 4096;
    const auto mode = !block ? ProjectionForm::Draft
                             : set == WeightSet::Exact ? ProjectionForm::Stored
                             : reference ? ProjectionForm::Mxfp8Reference : ProjectionForm::Mxfp8;
    return {projection(binder, plan, {{a + "up", width}}, 3072, prefix + "ffn_input", mode),
            projection(binder, plan, {{a + "down", 3072}}, width, a + "activated", mode)};
}

FfnOperands ffn_operands(const FfnBinding& b, const artifact::MaterializedArtifact& backing,
                         const LoadedMatrices& converted) {
    return {projection_weight(b.up, backing, converted), projection_weight(b.down, backing, converted)};
}

} // namespace infernix::models::mistral5
