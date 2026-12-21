#include "models/mistral5/load/wide.h"

#include "artifact/views.h"

#include <array>
#include <bit>
#include <cmath>
#include <cstring>

namespace infernix::models::mistral5 {
namespace {

using artifact::Residency;

std::array<float, 3> logits(artifact::Binder& binder, const std::string& name) {
    const auto ref = binder.parameter(name, {3}, Residency::Values, QType::BF16);
    const auto words = binder.values(ref.binding, QType::BF16);
    std::array<float, 3> v;
    for (int i = 0; i < 3; ++i) {
        std::uint16_t word;
        std::memcpy(&word, words.data.data() + 2 * i, 2);
        v[i] = std::bit_cast<float>(static_cast<std::uint32_t>(word) << 16);
        if (!std::isfinite(v[i])) { throw artifact::ArtifactError(name + ": non-finite residual logit"); }
    }
    return v;
}

std::uint16_t coefficient(float x) {
    const auto bits = std::bit_cast<std::uint32_t>(x);
    return static_cast<std::uint16_t>((bits + 0x7fff + ((bits >> 16) & 1)) >> 16);
}

float sigmoid(float x) { return 1.0F / (1.0F + std::exp(-x)); }

WideReadBinding read_binding(artifact::Binder& binder, const std::string& reader, const std::string& norm) {
    WideReadBinding b;
    const auto r = logits(binder, reader);
    for (int i = 0; i < 3; ++i) { b.mix[i] = coefficient(sigmoid(r[i])); }
    b.norm = binder.parameter(norm, {3072}, Residency::Device, QType::BF16);
    return b;
}

} // namespace

WideBlockBinding bind_wide_block(artifact::Binder& binder, const Block& block, const TextConfig& config) {
    if (config.hidden != 3072 || config.residual_streams != 3 || config.norm_eps != 1e-5F) {
        throw artifact::ArtifactError("Mistral 5 wide residual requires three streams, 3072 channels and epsilon 1e-5");
    }
    const auto p = "text/blocks/" + std::to_string(block.index) + "/";
    const auto connection = [&](const std::string& name) {
        const auto path = p + name + "_connection/";
        const auto w = logits(binder, path + "write");
        const auto f = logits(binder, path + "retention");
        WideConnectionBinding b;
        b.read = read_binding(binder, path + "read", p + name + "_norm");
        for (int i = 0; i < 3; ++i) {
            b.write.scale[i] = coefficient(2 * sigmoid(w[i]));
            b.write.retention[i] = coefficient(1 - config.max_forget * sigmoid(-f[i]));
        }
        return b;
    };
    WideBlockBinding b;
    b.attention = connection("attention");
    if (block.ffn != Ffn::None) { b.ffn = connection("ffn"); }
    if (block.ffn == Ffn::Moe) { b.shortcut = read_binding(binder, p + "moe/reader", p + "moe/pre_norm"); }
    return b;
}

WideReadBinding bind_readout(artifact::Binder& binder) {
    return read_binding(binder, "text/readout", "text/final_norm");
}

WideRead wide_read(const WideReadBinding& b, const artifact::MaterializedArtifact& backing) {
    const auto r = contiguous_weight_region(artifact::bind_view(b.norm, backing));
    const auto* data = r.parent->device + 2 * r.begin;
    return {{b.mix[0], b.mix[1], b.mix[2]}, Tensor(const_cast<std::byte*>(data), DType::BF16, {3072})};
}

WideBlock wide_block(const WideBlockBinding& b, const artifact::MaterializedArtifact& backing) {
    WideBlock result;
    result.attention = {wide_read(b.attention.read, backing), b.attention.write};
    if (b.ffn) { result.ffn = WideConnection{wide_read(b.ffn->read, backing), b.ffn->write}; }
    if (b.shortcut) { result.shortcut = wide_read(*b.shortcut, backing); }
    return result;
}

} // namespace infernix::models::mistral5
