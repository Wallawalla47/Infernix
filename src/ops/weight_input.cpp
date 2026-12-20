#include "infernix/ops/weight_input.h"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <limits>
#include <stdexcept>

namespace infernix::ops {
namespace {

void require(bool condition, const char* message) {
    if (!condition) { throw std::invalid_argument(message); }
}

const std::vector<std::uint64_t>& matrix(const WeightInput& input) {
    require(input.weight.shape.size() == 2, "projection weight must be a matrix");
    const auto elements = weight_element_count(input.weight.shape);
    require(!input.weight.parts.empty(), "projection weight has no parent regions");
    std::uint64_t covered = 0;
    for (const auto& part : input.weight.parts) {
        require(part.parent && part.begin < part.end &&
                    part.end <= part.parent->geometry.elements &&
                    part.end - part.begin <= elements - covered,
                "projection region exceeds its parent or logical matrix");
        covered += part.end - part.begin;
    }
    require(covered == elements, "projection regions do not cover its logical matrix");
    return input.weight.shape;
}

WeightView concatenate_rows(std::span<const WeightInput> inputs) {
    require(!inputs.empty(), "projection bank is empty");
    const auto columns = matrix(inputs.front())[1];
    WeightView out{{0, columns}, {}};
    for (const auto& input : inputs) {
        const auto& shape = matrix(input);
        require(shape[1] == columns &&
                    shape[0] <= std::numeric_limits<std::uint64_t>::max() - out.shape[0],
                "projection bank has inconsistent columns or overflowing rows");
        out.shape[0] += shape[0];
        out.parts.insert(out.parts.end(), input.weight.parts.begin(), input.weight.parts.end());
    }
    return out;
}

bool contiguous(const WeightView& view) {
    if (view.parts.empty()) { return false; }
    const auto* parent = view.parts.front().parent;
    auto end           = view.parts.front().begin;
    for (const auto& part : view.parts) {
        if (!parent || part.parent != parent || part.begin != end || part.end <= part.begin) {
            return false;
        }
        end = part.end;
    }
    return true;
}

LinearPolicy common_policy(std::span<const WeightInput> inputs) {
    // `--a8-activations`' A8Only replaces every input's permission of a parent alike.
    const auto a8_only_inputs = std::count_if(inputs.begin(), inputs.end(),
                                              [](const WeightInput& input) { return a8_only(input.policy); });
    if (a8_only_inputs != 0) {
        if (a8_only_inputs != static_cast<std::ptrdiff_t>(inputs.size())) {
            throw std::invalid_argument("a shared projection input mixes A8Only with other activation policies");
        }
        return LinearPolicy::A8Only;
    }
    auto result = LinearPolicy::AllowA4;
    for (const auto& input : inputs) {
        switch (input.policy) {
        case LinearPolicy::A16Only:
            result = LinearPolicy::A16Only;
            break;
        case LinearPolicy::AllowA8:
            if (result == LinearPolicy::AllowA4) { result = LinearPolicy::AllowA8; }
            break;
        case LinearPolicy::AllowA4:
            break;
        default:
            throw std::invalid_argument("invalid projection activation policy");
        }
    }
    return result;
}

SingleProjectionWeight single(std::span<const WeightInput> inputs) {
    auto view         = concatenate_rows(inputs);
    const auto region = contiguous_weight_region(view);
    const auto policy = common_policy(inputs);
    float divisor     = 0;
    float nvfp4_scale = 0;
    if (region.parent->geometry.format == QType::NVFP4_MUL &&
        region.parent->geometry.layout == QuantLayout::BlockScaleK16M128x4) {
        // ModelOpt's multiplier form: the weight's FP32 weight_scale_2 and, for A4, the inputs' one FP32
        // input_scale s as stored. The activations encode with fl32(1 / s), vLLM's input_scale_inv, and the
        // kernels scale the products by fl32(s * weight_scale_2), vLLM's alpha.
        require(std::isfinite(region.parent->weight_multiplier) && region.parent->weight_multiplier > 0,
                "an nvfp4_mul parent requires a positive multiplier");
        for (const auto& input : inputs) {
            if (!input.activation_input_scale) {
                require(!allows_a4(policy), "an nvfp4_mul A4 input requires its activation scale");
                continue;
            }
            require(std::isfinite(*input.activation_input_scale) && *input.activation_input_scale > 0,
                    "an nvfp4_mul input requires a positive activation scale");
            require(nvfp4_scale == 0 || std::bit_cast<std::uint32_t>(nvfp4_scale) ==
                                            std::bit_cast<std::uint32_t>(*input.activation_input_scale),
                    "a shared nvfp4_mul input requires identical activation scales");
            nvfp4_scale = *input.activation_input_scale;
        }
        // A16 reads neither; the native ABI validates a positive divisor.
        divisor = nvfp4_scale > 0 ? 1.0F / nvfp4_scale : 1.0F;
    } else if (region.parent->geometry.format == QType::NVFP4) {
        require(std::isfinite(region.parent->weight_scale_divisor) &&
                    region.parent->weight_scale_divisor > 0,
                "NVFP4 parent requires a positive weight divisor");
        for (const auto& input : inputs) {
            if (!input.activation_input_divisor) {
                require(!allows_a4(policy), "NVFP4 A4 native input requires an activation divisor");
                continue;
            }
            require(std::isfinite(*input.activation_input_divisor) &&
                        *input.activation_input_divisor > 0,
                    "NVFP4 native input requires a positive activation divisor");
            if (divisor == 0) {
                // A16 does not read this auxiliary; retain a stored positive value for the ABI.
                divisor = *input.activation_input_divisor;
            } else if (allows_a4(policy)) {
                // Current NVFP4 consumers use A16 for AllowA8 as well. Only their A4 route
                // quantizes the shared activation and therefore requires a common divisor.
                require(std::bit_cast<std::uint32_t>(divisor) ==
                            std::bit_cast<std::uint32_t>(*input.activation_input_divisor),
                        "shared NVFP4 native input requires identical activation divisors");
            }
        }
        // The legacy native ABI validates this field even on A16, where it is never read.
        // Keep that ABI detail out of the artifact's optional Use auxiliaries.
        if (divisor == 0) { divisor = 1.0F; }
    }
    auto weight = native_weight(view, divisor);
    weight.input_scale = nvfp4_scale;
    if (region.parent->geometry.format == QType::FP8_E4M3FN_ROW_F32) {
        // A static A8 parent's inputs share one activation encoding, so one calibrated scale. A parent
        // whose inputs carry none (ModelOpt FP8_PER_CHANNEL_PER_TOKEN) encodes each activation column
        // with its own scale (input_scale 0); a parent may not mix the two.
        float scale         = 0;
        bool per_token_input = false;
        for (const auto& input : inputs) {
            if (!input.activation_input_scale) {
                per_token_input = per_token_input || allows_a8(input.policy);
                continue;
            }
            require(std::isfinite(*input.activation_input_scale) && *input.activation_input_scale > 0,
                    "static FP8 input requires a positive activation scale");
            if (scale == 0) {
                scale = *input.activation_input_scale;
            } else {
                require(std::bit_cast<std::uint32_t>(scale) ==
                            std::bit_cast<std::uint32_t>(*input.activation_input_scale),
                        "fused static FP8 inputs require identical activation scales");
            }
        }
        require(!(per_token_input && scale != 0), "fused FP8 inputs mix static and per-token activation scales");
        weight.input_scale = scale;
    }
    return {weight, policy};
}

ProjectionWeights input_projection(std::span<const WeightInput, 4> inputs, bool attention) {
    const auto& q      = matrix(inputs[0]);
    const auto& k      = matrix(inputs[1]);
    const auto& third  = matrix(inputs[2]);
    const auto& fourth = matrix(inputs[3]);
    const bool dense =
        attention ? q == std::vector<std::uint64_t>{6144, 5120} &&
                        k == std::vector<std::uint64_t>{1024, 5120} && third == q && fourth == k
                  : q == std::vector<std::uint64_t>{2048, 5120} && k == q &&
                        third == std::vector<std::uint64_t>{6144, 5120} && fourth == third;
    const bool moe =
        attention ? q == std::vector<std::uint64_t>{4096, 2048} &&
                        k == std::vector<std::uint64_t>{512, 2048} && third == q && fourth == k
                  : q == std::vector<std::uint64_t>{2048, 2048} && k == q &&
                        third == std::vector<std::uint64_t>{4096, 2048} && fourth == third;
    // Qwen3.5-122B-A10B: 32 query / 2 key-value heads of 256, 16 key / 64 value GDN heads of 128.
    const bool moe_122b =
        attention ? q == std::vector<std::uint64_t>{8192, 3072} &&
                        k == std::vector<std::uint64_t>{512, 3072} && third == q && fourth == k
                  : q == std::vector<std::uint64_t>{2048, 3072} && k == q &&
                        third == std::vector<std::uint64_t>{8192, 3072} && fourth == third;
    require(dense || moe || moe_122b, "input projection: unsupported logical projection geometry");
    const auto joined = concatenate_rows(inputs);
    if (contiguous(joined)) {
        auto result       = single(inputs);
        const auto format = result.weight.qtype;
        const bool supported =
            (moe && format == QType::Q8_G32_FP16) ||
            (moe_122b && format == QType::FP8_E4M3FN_ROW_F32) ||
            (dense && (format == QType::NVFP4 || is_fp8_row(format) || (attention && format == QType::BF16)));
        require(supported, "input projection: unsupported single-parent format");
        return result;
    }
    require(dense, "input projection: unsupported multi-parent geometry");
    const auto first  = single(inputs.first<2>());
    const auto second = single(inputs.last<2>());
    require(first.weight.qtype == QType::Q4_G64_FP16 && second.weight.qtype == QType::Q5_G64_FP16,
            "input projection: paired native form requires Q4 and Q5");
    return PairedProjectionWeights{first.weight, second.weight};
}

} // namespace

SingleProjectionWeight prepare_linear_weight(const WeightInput& input) {
    return single({&input, 1});
}

SingleProjectionWeight prepare_linear_weight(std::span<const WeightInput> rows) {
    return single(rows);
}

SingleProjectionWeight prepare_attn_input_proj_weights(const WeightInput& query,
                                                       const WeightInput& key,
                                                       const WeightInput& value) {
    const auto& q = matrix(query);
    // The 35B-A3B DFlash drafter (H 2048), Qwen3.8-27B's, Qwen3.8-Flash-Next's, Qwen3.5-122B-A10B's and Inkling 2
    // Mini's DFlash2 drafters (H 5120, 2560, 3072 and 2304): 32 query and 8 KV heads of 128. Qwen4-35B-A3B's DFlash2
    // drafter (H 2048): 16 query and 2 KV heads of 128. Mistral 5 Nano's (H 3072): 24 and 8.
    const bool wide   = (q == std::vector<std::uint64_t>{4096, 2048} || q == std::vector<std::uint64_t>{4096, 2560} ||
                       q == std::vector<std::uint64_t>{4096, 5120} || q == std::vector<std::uint64_t>{4096, 3072} ||
                       q == std::vector<std::uint64_t>{4096, 2304}) &&
                      matrix(key) == std::vector<std::uint64_t>{1024, q[1]};
    const bool narrow = q == std::vector<std::uint64_t>{2048, 2048} &&
                        matrix(key) == std::vector<std::uint64_t>{256, 2048};
    const bool nano = q == std::vector<std::uint64_t>{3072, 3072} &&
                      matrix(key) == std::vector<std::uint64_t>{1024, 3072};
    require((wide || narrow || nano) && matrix(value) == matrix(key), "QKV input projection: unsupported logical geometry");
    const std::array inputs{query, key, value};
    auto result = single(inputs);
    require(result.weight.qtype == QType::Q8_G32_FP16,
            "QKV input projection: native form requires Q8");
    return result;
}

ProjectionWeights prepare_attn_input_proj_weights(const WeightInput& query, const WeightInput& key,
                                                  const WeightInput& gate,
                                                  const WeightInput& value) {
    const std::array inputs{query, key, gate, value};
    return input_projection(inputs, true);
}

ProjectionWeights prepare_gdn_input_proj_weights(const WeightInput& query, const WeightInput& key,
                                                 const WeightInput& value, const WeightInput& z) {
    const std::array inputs{query, key, value, z};
    return input_projection(inputs, false);
}

ProjectionWeights prepare_gdn_gating_proj_weights(const WeightInput& a, const WeightInput& b) {
    const auto& shape = matrix(a);
    require(shape == matrix(b) && (shape == std::vector<std::uint64_t>{48, 5120} ||
                                   shape == std::vector<std::uint64_t>{32, 2048} ||
                                   shape == std::vector<std::uint64_t>{64, 3072}),
            "GDN control: unsupported A/B geometry");
    const std::array inputs{a, b};
    if (contiguous(concatenate_rows(inputs))) {
        auto result = single(inputs);
        require(result.weight.qtype == QType::BF16, "GDN control requires BF16 weights");
        return result;
    }
    require(shape[0] == 48, "GDN control: this geometry requires a combined parent");
    const auto first  = prepare_linear_weight(a);
    const auto second = prepare_linear_weight(b);
    require(first.weight.qtype == QType::BF16 && second.weight.qtype == QType::BF16,
            "GDN control requires BF16 weights");
    return PairedProjectionWeights{first.weight, second.weight};
}

SingleProjectionWeight prepare_linear_swiglu_weight(const WeightInput& gate,
                                                    const WeightInput& up) {
    require(matrix(gate) == matrix(up), "SwiGLU gate and up geometry differs");
    const std::array inputs{gate, up};
    return single(inputs);
}

SparseMoeWeights
prepare_sparse_moe_weights(const WeightInput& router, const WeightInput& shared_score,
                           std::span<const WeightInput> expert_gate_up,
                           std::span<const WeightInput> expert_down, const WeightInput& shared_gate,
                           const WeightInput& shared_up, const WeightInput& shared_down) {
    require(expert_gate_up.size() == 512 && expert_down.size() == 256,
            "SparseMoe native input requires 256 experts");
    require(matrix(router) == std::vector<std::uint64_t>{256, 2048} &&
                matrix(shared_score) == std::vector<std::uint64_t>{1, 2048},
            "SparseMoe router geometry differs");
    for (const auto& input : expert_gate_up) {
        require(matrix(input) == std::vector<std::uint64_t>{512, 2048},
                "SparseMoe gate/up geometry differs");
    }
    for (const auto& input : expert_down) {
        require(matrix(input) == std::vector<std::uint64_t>{2048, 512},
                "SparseMoe down geometry differs");
    }
    require(matrix(shared_gate) == std::vector<std::uint64_t>{512, 2048} &&
                matrix(shared_up) == matrix(shared_gate) &&
                matrix(shared_down) == std::vector<std::uint64_t>{2048, 512},
            "SparseMoe shared expert geometry differs");
    const std::array router_inputs{router, shared_score};
    const auto router_bank  = single(router_inputs);
    const auto gate_up_bank = single(expert_gate_up);
    const auto down_bank    = single(expert_down);
    const auto shared       = prepare_linear_swiglu_weight(shared_gate, shared_up);
    const auto down         = prepare_linear_weight(shared_down);
    const auto gate_format  = gate_up_bank.weight.qtype;
    const auto down_format  = down_bank.weight.qtype;
    require(router_bank.weight.qtype == QType::BF16 && shared.weight.qtype == QType::Q8_G32_FP16 &&
                down.weight.qtype == QType::Q8_G32_FP16 &&
                ((gate_format == QType::Q4_G64_FP16 &&
                  (down_format == QType::Q5_G64_FP16 || down_format == QType::Q6_G64_FP16)) ||
                 (gate_format == QType::Q8_G32_FP16 && down_format == QType::Q8_G32_FP16)),
            "SparseMoe native bank formats are unsupported");
    return {router_bank.weight, gate_up_bank.weight, down_bank.weight, shared.weight, down.weight};
}

SparseMoeWeights
prepare_resident_moe_weights(const WeightInput& router, const WeightInput& shared_score,
                             std::span<const WeightInput> expert_gate_up,
                             std::span<const WeightInput> expert_down, const WeightInput& shared_gate,
                             const WeightInput& shared_up, const WeightInput& shared_down) {
    require(!expert_down.empty() && expert_gate_up.size() == 2 * expert_down.size(),
            "resident MoE input pairs every expert's gate and up with its down");
    const auto& r = matrix(router);
    require(r.size() == 2 && matrix(shared_score) == std::vector<std::uint64_t>{1, r[1]} &&
                r[0] == expert_down.size(),
            "resident MoE router geometry differs");
    const std::uint64_t h = r[1];
    const std::uint64_t i = matrix(expert_down.front())[1];
    for (const auto& input : expert_gate_up) {
        require(matrix(input) == std::vector<std::uint64_t>{i, h}, "resident MoE gate/up geometry differs");
    }
    for (const auto& input : expert_down) {
        require(matrix(input) == std::vector<std::uint64_t>{h, i}, "resident MoE down geometry differs");
    }
    require(matrix(shared_up) == matrix(shared_gate) && matrix(shared_gate)[1] == h &&
                matrix(shared_down) == std::vector<std::uint64_t>{h, matrix(shared_gate)[0]},
            "resident MoE shared expert geometry differs");
    const std::array router_inputs{router, shared_score};
    const auto router_bank  = single(router_inputs);
    const auto gate_up_bank = single(expert_gate_up);
    const auto down_bank    = single(expert_down);
    const auto shared       = single(std::array{shared_gate, shared_up});
    const auto down         = prepare_linear_weight(shared_down);
    const auto codec        = gate_up_bank.weight.qtype;
    require(router_bank.weight.qtype == QType::BF16 && down_bank.weight.qtype == codec &&
                gate_up_bank.weight.layout == QuantLayout::RowSplit &&
                down_bank.weight.layout == QuantLayout::RowSplit &&
                (codec == QType::Q2_G64_FP16 || codec == QType::Q4_G64_FP16 || codec == QType::Q8_G32_FP16),
            "resident MoE banks must share one row-split Q2_G64_FP16, Q4_G64_FP16 or Q8_G32_FP16 codec");
    return {router_bank.weight, gate_up_bank.weight, down_bank.weight, shared.weight, down.weight};
}

} // namespace infernix::ops
