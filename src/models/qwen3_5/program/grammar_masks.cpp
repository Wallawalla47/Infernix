#include "models/qwen3_5/program/program_impl.h"
#include "core/device.h"

namespace infernix::models::qwen3_5::detail {

ops::SamplingMask ProgramImpl::bind_grammar_mask(runtime::TokenMaskProvider* provider,
                                                 std::size_t row) {
    grammar_dead_positions[row] = 0;
    if (!provider || !provider->constrained(row)) { return {}; }
    const auto words = grammar_masks_device.ne[0];
    return {static_cast<const std::uint32_t*>(grammar_masks_device.data) +
                row * (draft_window + 1) * words,
            words};
}

void ProgramImpl::bind_reasoning_ban(runtime::TokenMaskProvider* provider, std::size_t row,
                                     ops::SamplingConfig& config) const noexcept {
    const runtime::ReasoningBan ban = provider ? provider->reasoning_ban(row) : runtime::ReasoningBan{};
    config.reasoning_close   = ban.close;
    config.reasoning_ends[0] = ban.ends[0];
    config.reasoning_ends[1] = ban.ends[1];
    config.reasoning_withheld = ban.withheld;
}

ops::SamplingMask ProgramImpl::fill_grammar_mask(runtime::TokenMaskProvider* provider,
                                                 std::size_t row, std::span<const TokenId> drafts) {
    grammar_dead_positions[row] = 0;
    if (!provider || !provider->constrained(row)) { return {}; }
    const auto words     = static_cast<std::size_t>(grammar_masks_device.ne[0]);
    const auto offset    = row * (draft_window + 1) * words;
    const auto positions = drafts.size() + 1;
    std::span<std::uint32_t> host(static_cast<std::uint32_t*>(grammar_masks_host->data()) + offset, positions * words);
    // The slots keep a fixed mask (free text, the reasoning) across rounds: only the positions whose mask changed are
    // written and uploaded.
    const std::span<const std::uint32_t*> held(grammar_held.data() + row * (draft_window + 1), positions);
    const runtime::MaskFill fill = provider->fill(row, drafts, {}, host, held);
    grammar_dead_positions[row]  = fill.dead;
    auto* device_words           = static_cast<std::uint32_t*>(grammar_masks_device.data) + offset;
    std::size_t uploaded         = 0;
    for (std::size_t first = 0; first < positions;) {
        if (((fill.written >> first) & 1U) == 0) {
            ++first;
            continue;
        }
        std::size_t end = first + 1;
        while (end < positions && ((fill.written >> end) & 1U) != 0) { ++end; }
        // Pinned and read by the SMs, so it never waits on the copy engine (W7).
        const std::size_t bytes = (end - first) * words * sizeof(std::uint32_t);
        upload_pinned(device_words + first * words, host.data() + first * words, bytes, device.stream);
        uploaded += bytes;
        first = end;
    }
    provider->uploaded(row, uploaded);
    return {device_words, static_cast<std::int32_t>(words)};
}

} // namespace infernix::models::qwen3_5::detail
