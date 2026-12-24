#pragma once

#include "core/arena.h"
#include "models/qwen3_5/execution/parameters.h"

#include <cstdint>

namespace infernix::models::qwen3_5::execution {

// --lora: reads the adapter's factors (Model::lora) from its file, rounds them to BF16 and uploads them into one
// allocation (`factors`) laid out for the kernels:
// - per input site, A stacked over the adapters that read it (attention input: q_proj, k_proj, v_proj; MLP input:
//   gate_proj, up_proj), each padded to the site's rank (the largest of its modules' ranks, rounded up to 16);
// - per parent, B [parent rows, site rank] in the parent's physical row order: the attention input's single-parent
//   order query, key, gate, value (q_proj's rows split per head into query and gate), gate/up's gate then up.
// --loop-adapter: the same for the visits' updates (with a --lora adapter, merged into them) and the depth variants'
// (LoopAdapter::depth_lora, the sites of text.loop_blocks). A region equal to one already laid out (a visit's A on
// every pass and in the variants, a site the variants adapt like a visit) is shared, not copied.
// It sets the LoraSiteParameters. A plan-only model (Engine::plan) reads and allocates nothing: the return value is
// then the bytes a start would allocate (0 otherwise).
// `alone`: a copy of the blocks for Model::always_lora's sites, in the same allocation (null without one).
[[nodiscard]] std::uint64_t prepare_lora(const Model& model, TextParameters& text, TextParameters* alone, DeviceBuffer& factors);

// --lora on a mixture's own parts (LoraBinding::moe and ::experts): one allocation of both, and each layer's operands. The return value is prepare_lora's.
[[nodiscard]] std::uint64_t prepare_moe_lora(const Model& model, const LoraBinding* binding, TextParameters& text, DeviceBuffer& factors);

// A layer's sites as one value, and the same put in place of a layer's own (`always`'s expert terms then ExpertLoraHook::always_only).
[[nodiscard]] AlwaysLora always_lora_of(const BlockParameters& block);
void set_always_lora(BlockParameters& block, const AlwaysLora& always);

// --loop-adapter: turns `text.layers` (the stored layers) into one copy per visit and uploads the workspace entry and
// mixers' FP32 parameters into `storage`, setting text.loop. Without a looping adapter it does nothing. A plan-only
// model reads and allocates nothing: the return value is then the bytes a start would allocate (0 otherwise).
[[nodiscard]] std::uint64_t prepare_loop(const Model& model, TextParameters& text, DeviceBuffer& storage);

} // namespace infernix::models::qwen3_5::execution
