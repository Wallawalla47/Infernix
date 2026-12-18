#pragma once

#include "infernix/ops/wide_residual.h"
#include "models/mistral5/config.h"
#include "artifact/binder.h"

namespace infernix::models::mistral5 {

// A read has no mutable target until its Program supplies a column buffer.
struct WideRead {
    std::uint16_t mix[3];
    Tensor norm;

    [[nodiscard]] ops::WideResidualRead into(Tensor output) const {
        return {{mix[0], mix[1], mix[2]}, norm, output};
    }
};

struct WideConnection {
    WideRead read;
    ops::WideResidualWrite write;
};

struct WideBlock {
    WideConnection attention;
    std::optional<WideRead> shortcut;
    std::optional<WideConnection> ffn;
};

struct WideReadBinding {
    std::uint16_t mix[3];
    artifact::ParameterReference norm;
};

struct WideConnectionBinding {
    WideReadBinding read;
    ops::WideResidualWrite write;
};

struct WideBlockBinding {
    WideConnectionBinding attention;
    std::optional<WideReadBinding> shortcut;
    std::optional<WideConnectionBinding> ffn;
};

[[nodiscard]] WideBlockBinding bind_wide_block(artifact::Binder& binder, const Block& block,
                                                const TextConfig& config);
[[nodiscard]] WideReadBinding bind_readout(artifact::Binder& binder);
[[nodiscard]] WideRead wide_read(const WideReadBinding& b, const artifact::MaterializedArtifact& backing);
[[nodiscard]] WideBlock wide_block(const WideBlockBinding& b, const artifact::MaterializedArtifact& backing);

} // namespace infernix::models::mistral5
