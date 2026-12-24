#pragma once

// A routed expert's low-rank terms on the CPU expert engine (infernix/ops/expert_lora.h): the operations of expert_lora_math.h, eight at a time in AVX2 where
// `vector` says so (an ISA above the scalar one), so a CPU-served expert keeps the bits the GPU gives it. The factors' pointers are host memory here.

#include "infernix/ops/expert_lora_factors.h"

#include <cstdint>

namespace infernix::ops::expert_lora {

// The terms of expert `expert` on input x [hidden]: BF16 [inter, the gate's rows where the experts have a gate, then the up rows], zero on rows without a factor.
// `always_only`: of the always-on ranks alone (ExpertLoraFactors::Rows::always).
void cpu_gate_up_terms(bool vector, const ExpertLoraFactors& factors, int expert, const std::uint16_t* x, int hidden, int inter, std::uint16_t* terms, bool always_only = false);

// y [hidden] = bf16(y + Bd (Ad h)), h [inter].
void cpu_add_down(bool vector, const ExpertLoraFactors& factors, int expert, const std::uint16_t* h, int hidden, int inter, std::uint16_t* y, bool always_only = false);

// values[i] = adapted(values[i], terms[i]) into out.
void cpu_adapt(bool vector, const std::uint16_t* values, const std::uint16_t* terms, int n, std::uint16_t* out);

} // namespace infernix::ops::expert_lora
