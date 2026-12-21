#include "models/mistral5/load/projection.h"

#include "artifact/views.h"

namespace infernix::models::mistral5 {

using artifact::ArtifactError;
using artifact::ObjectHandle;
using artifact::Residency;

ProjectionForm scaled_form(bool mxfp8_inputs) {
    return mxfp8_inputs ? ProjectionForm::Mxfp8A8 : ProjectionForm::Q8;
}

// Resolve physical parents from logical bindings. Neither the order of
// objects in the file nor physical IDs are part of the model contract.
ObjectHandle projection(artifact::Binder& binder, LoadMatrixPlan& plan, std::initializer_list<Member> group,
                        std::uint64_t k, const std::string& input, ProjectionForm form) {
    const bool convert = form == ProjectionForm::Q8 || form == ProjectionForm::Mxfp8A8;
    std::vector<const artifact::Use*> uses;
    ObjectHandle handle;
    std::uint64_t rows = 0, cursor = 0;
    for (const auto& m : group) {
        const auto& use = binder.use(m.name, input);
        if (!use.activation_policy) { throw ArtifactError(m.name + ": missing activation policy"); }
        if (form == ProjectionForm::Mxfp8A8 && use.activation_policy != artifact::ActivationPolicy::AllowA8) {
            throw ArtifactError(m.name + ": MXFP8 inputs require an AllowA8 use");
        }
        uses.push_back(&use);
        const auto ref = binder.parameter(m.name, {m.rows, k}, convert ? Residency::Values : Residency::Device);
        for (const auto& part : ref.binding.parts) {
            if (!cursor) { handle = part.object; }
            if (handle != part.object || part.begin != cursor) {
                throw ArtifactError(m.name + ": incompatible projection parent order");
            }
            cursor = part.end;
        }
        rows += m.rows;
    }
    const auto& g = binder.reader().geometry(handle);
    if (g.shape != artifact::Shape{rows, k} || cursor != g.elements || (form != ProjectionForm::Draft && g.format != QType::BF16)) {
        throw ArtifactError(input + ": incompatible projection geometry or format");
    }
    if (convert) {
        const auto target = form == ProjectionForm::Q8 ? artifact::LoadForm::Q8G32Canonical
                                                       : artifact::LoadForm::Mxfp8Stored;
        plan.add(binder.reader(), uses, target);
    }
    return handle;
}

Weight projection_weight(ObjectHandle object, const artifact::MaterializedArtifact& backing,
                         const LoadedMatrices& converted) {
    const auto it = converted.parents.find(object.index);
    const auto& parent = it == converted.parents.end() ? backing.device_parent(object) : it->second;
    // A16-only NVFP4 projections have no activation rescaling.
    return native_weight({parent.geometry.shape, {{&parent, 0, parent.geometry.elements}}},
                         parent.geometry.format == QType::NVFP4 ? 1.0F : 0.0F);
}

} // namespace infernix::models::mistral5
