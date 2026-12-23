#pragma once

#include "models/muse_glimmer/geometry.h"

#include <array>
#include <cstdint>
#include <string_view>

namespace infernix::artifact {
struct Directory;
}

namespace infernix::models::muse_glimmer {

inline constexpr std::string_view kTextArchitecture = "MuseGlimmerForConditionalGeneration";
inline constexpr std::string_view kTextModelType    = "muse_glimmer_text";
inline constexpr std::string_view kBf16Revision    = "4bc2b4050e6e7ea0d989131dbe55d7eb5b1a72aa";

inline constexpr std::string_view kNvfp4Revision = "10be8b0abc62ea899ac715f7d9ad29517b203604";

// The text matrices' stored form: Meta's NVFP4 release, or its BF16 release quantized to Q8_G128_FP16 by the converter.
enum class WeightPrecision : std::uint8_t { Nvfp4ModelOpt, Q8G128 };

enum class AttentionKind : std::uint8_t { Local, Global };

struct LayerConfig {
    AttentionKind attention = AttentionKind::Local;
    double rope_theta       = 0;
};

// Geometry is validated against geometry.h; parameters that affect arithmetic are retained with
// the precision of the artifact config. The execution route must select its own cast boundaries.
struct TextConfig {
    WeightPrecision weight_precision = WeightPrecision::Nvfp4ModelOpt;
    std::array<LayerConfig, kTargetLayers> layers;
    double rms_norm_eps = 0;
    double post_norm_eps = 0;
    double qk_scale_factor = 0;
    double output_multiplier = 0;
    double final_logit_softcap = 0;
    std::uint32_t bos_token_id = 0;
    std::uint32_t eos_token_id = 0;
    std::uint32_t pad_token_id = 0;
};

// Whether the artifact is a target's: its own file, with a text component and at most a vision and a drafter (dflash2) one.
[[nodiscard]] bool holds_target_components(const artifact::Directory& directory);

// Validates the text component's v1 contract for either precision. This does not bind weights or verify resources.
[[nodiscard]] TextConfig parse_text_config(const artifact::Directory& directory);

} // namespace infernix::models::muse_glimmer
