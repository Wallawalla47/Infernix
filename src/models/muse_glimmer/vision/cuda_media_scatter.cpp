#include "models/muse_glimmer/vision/cuda_media_scatter.h"

#include <stdexcept>

namespace infernix::models::muse_glimmer::vision {

CudaMediaScatter make_cuda_media_scatter(const AssociatedMediaPrompt& p, std::span<const std::uint32_t> counts) {
    if (p.ids.size() > 1048576 || counts.size() > p.ids.size()) {
        throw std::invalid_argument("invalid Muse device scatter row budget");
    }
    CudaMediaScatter out{.rows = {}, .prompt_rows = static_cast<std::uint32_t>(p.ids.size())};
    std::vector<std::uint32_t> media_begin;
    std::vector<std::uint32_t> used(counts.size());
    media_begin.reserve(counts.size());
    for (const auto n : counts) {
        if (!n || n > out.prompt_rows - out.projector_rows) {
            throw std::invalid_argument("invalid Muse device projector row count");
        }
        media_begin.push_back(out.projector_rows);
        out.projector_rows += n;
    }
    if (out.projector_rows != p.projected.size()) {
        throw std::invalid_argument("Muse device projector row count disagrees with prompt associations");
    }
    out.rows.reserve(out.projector_rows);
    for (std::size_t i = 0; i < p.ids.size(); ++i) {
        if (p.ids[i] != kImagePatch && p.ids[i] != kVideoPatch) { continue; }
        if (out.rows.size() >= p.projected.size()) {
            throw std::invalid_argument("Muse device scatter has unassigned media patch position");
        }
        const auto& slot = p.projected[out.rows.size()];
        if (slot.token_position != i || slot.input_media >= counts.size() ||
                slot.projector_row != used[slot.input_media] || slot.projector_row >= counts[slot.input_media]) {
            throw std::invalid_argument("Muse device scatter media source or token position is invalid");
        }
        const auto linear = media_begin[slot.input_media] + slot.projector_row;
        if (linear != out.rows.size()) {
            throw std::invalid_argument("Muse device projector entries must preserve source media order");
        }
        out.rows.push_back({slot.token_position, linear});
        ++used[slot.input_media];
    }
    if (out.rows.size() != out.projector_rows) {
        throw std::invalid_argument("Muse device scatter lost projector rows");
    }
    return out;
}

} // namespace infernix::models::muse_glimmer::vision
