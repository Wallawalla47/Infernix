#include "models/mistral5/program/program.h"

#include "core/kv_window_rows.h"
#include "infernix/ops/argmax.h"
#include "infernix/ops/latent_moe.h"
#include "infernix/ops/screened_head.h"
#include "infernix/ops/logits_validity.h"
#include "infernix/ops/readout_logits.h"
#include "infernix/ops/sampling.h"
#include "infernix/ops/vocabulary_filter.h"
#include "infernix/ops/vocabulary_rejection.h"
#include "infernix/ops/speculative_round.h"
#include "infernix/ops/target_logprobs.h"
#include "infernix/ops/top_logprobs.h"
#include "models/score_logits.h"

#include <algorithm>
#include <bit>
#include <numeric>
#include <stdexcept>

namespace infernix::models::mistral5 {
namespace {

constexpr int kTile = 16;
constexpr int kWidth = 3072;
constexpr int kMaximumK = kMaximumScoreTopTokens;
// The shortest shared beginning that scoring keeps for the next window.
constexpr int kSharedWindow = 1024;

void download(void* dest, const void* src, std::size_t words, cudaStream_t stream) {
    CUDA_CHECK(cudaMemcpyAsync(dest, src, words * sizeof(float), cudaMemcpyDeviceToHost, stream));
}

// The last fed position whose hidden states a window returns.
int readout_position(const PreparedPrompt& prompt, std::uint32_t first, const ScoreOptions& options) {
    if (!options.hidden_states_at_last_user_end) { return static_cast<int>(first) - 1; }
    if (!options.prompt_templated || !options.prompt_hidden_states) {
        throw std::invalid_argument("last_user_end needs a templated prompt and hidden states");
    }
    const auto ends = prompt.data().user_ends(first);
    if (ends.empty()) { throw std::invalid_argument("last_user_end requires a complete user message"); }
    return static_cast<int>(ends.back());
}

// How many of `tokens` a window can take from an earlier one that fed `before` (never its last token), in whole pages:
// every scored and returned position is still computed.
int shared_limit(std::span<const TokenId> tokens, std::uint32_t first, int read_at, std::span<const TokenId> before) {
    const auto fed = before.first(before.empty() ? 0 : before.size() - 1);
    const auto n = std::min(tokens.size(), fed.size());
    const auto shared = std::mismatch(tokens.begin(), tokens.begin() + static_cast<std::ptrdiff_t>(n), fed.begin()).first - tokens.begin();
    return std::min({static_cast<int>(shared), static_cast<int>(first) - 1, read_at}) / 64 * 64;
}

} // namespace

TrunkWorkspace prompt_workspace_bytes(const TextTrunk& trunk, int columns, int context, KvCacheStorage storage,
                                      PromptExperts prompt, bool bf16_prompt_mma, bool q8_dual_int8, int widest_segment) {
    // Replayed tokens run decode's kernels, the prompt's own its wide ones.
    auto bytes = trunk_workspace_bytes(trunk, columns, context, storage, prompt, false, q8_dual_int8, widest_segment);
    if (bf16_prompt_mma) {
        const auto wide = trunk_workspace_bytes(trunk, columns, context, storage, prompt, true, q8_dual_int8, widest_segment);
        bytes = {std::max(bytes.main, wide.main), std::max(bytes.experts, wide.experts)};
    }
    if (trunk.draft) {
        const int history = widest_segment ? std::min(columns, widest_segment) : columns;
        bytes.main = std::max(bytes.main, mtp_history_workspace_bytes(trunk.draft->stem, history));
    }
    return bytes;
}

std::size_t prompt_loan_bytes(const TrunkWorkspace& need) noexcept {
    // Both arenas start on a 256-byte boundary inside the loan.
    return (need.main + 255) / 256 * 256 + need.experts + 256;
}

ProgramLayout plan_program(const TextTrunk& trunk, const EngineOptions& options, std::uint32_t physical_pages,
                           WorkspaceLoans loans, bool elastic_pages) {
    ProgramLayout plan;
    plan.context = static_cast<int>(options.max_context);
    plan.chunk = static_cast<int>(options.prefill_chunk);
    if (plan.context < 2 || plan.context > trunk.config.max_position_embeddings ||
        plan.chunk < 1 || plan.chunk > kMaxPrefillChunk || plan.chunk > plan.context) {
        throw std::invalid_argument("Mistral 5 context or chunk exceeds its bounds");
    }
    plan.generation = options.purpose == EnginePurpose::Generation;
    plan.dynamic_ablation = options.dynamic_ablation;
    plan.tail_skip_rank = static_cast<int>(options.expert_tail_skip);
    plan.lanes = static_cast<int>(options.max_concurrency);
    plan.pages_per_lane = (plan.context + 63) / 64;
    // A gate probe, the correctly rounded route and A4 or 8-bit experts (whose
    // kernels go by the call's width) keep a request alone.
    const auto& asked = options.fast_path_candidates;
    plan.prefill_groups = plan.generation && options.prefill_groups && plan.lanes > 1 && !plan.dynamic_ablation &&
                          !trunk.lossless && !options.expert_a4_activations && !options.a8_activations &&
                          std::find(asked.begin(), asked.end(), FastPath::PrefillGroups) != asked.end();
    if (trunk.draft) {
        plan.mtp = trunk.draft.has_value();
        plan.auto_drafts = options.speculative.draft_tokens_auto;
        plan.drafts = static_cast<int>(options.speculative.draft_tokens);
        if (plan.drafts < 1 || plan.drafts > kMaxDrafts || plan.lanes < 1 || plan.lanes > kMaxLanes || !plan.generation) {
            throw std::invalid_argument("invalid Mistral 5 chain layout");
        }
    }
    if (plan.generation && options.speculative.ngram_draft_tokens) {
        plan.copies = static_cast<int>(options.speculative.ngram_draft_tokens);
        plan.copy_match = options.speculative.ngram_min_match;
        if (plan.copies > kMaxCopies || plan.lanes < 1 || plan.lanes > kMaxLanes || trunk.lossless) {
            throw std::invalid_argument("invalid Mistral 5 copy layout");
        }
    }
    const auto& spec = options.speculative;
    plan.copy_nodes = plan.copies ? static_cast<int>(spec.ngram_tree_nodes) : 0;
    plan.draft_nodes = plan.drafts ? static_cast<int>(spec.draft_tree_nodes[0]) : 0;
    if (plan.copy_nodes || plan.draft_nodes) {
        plan.paths = std::clamp(static_cast<int>(spec.draft_tree_paths), 2, kMaxPaths);
        physical_pages += static_cast<std::uint32_t>(plan.shadow_pages());
    }
    const int columns = plan.columns();
    plan.state = plan_state(trunk.config, {plan.lanes, plan.lanes, physical_pages,
                                           plan.mtp ? physical_pages : 0, options.kv_cache,
                                           trunk.lossless && options.kv_cache == KvCacheStorage::BFloat16,
                                           elastic_pages});
    if (elastic_pages) {
        // Each lane backs 16K tokens at first, all of them at most one context. The other pages are expert frames until a
        // request needs them.
        const int first = std::min(plan.pages_per_lane, 256 * plan.lanes);
        plan.kv_base_pages = std::min(physical_pages, static_cast<std::uint32_t>(first + plan.shadow_pages()));
    }
    LayoutBuilder b;
    (void)b.add(plan.state.bytes, 256, "Mistral 5 state");
    const auto fast = [&](FastPath path) {
        const auto& all = options.fast_path_candidates;
        return std::find(all.begin(), all.end(), path) != all.end();
    };
    plan.prompt_experts = options.expert_a4_activations          ? PromptExperts::A4
                          : fast(FastPath::Mxfp4Bf16Prompt) ? PromptExperts::Bf16
                                                            : PromptExperts::A16;
    if (fast(FastPath::Mxfp4Bf16ShortPrompt)) {
        plan.exact_prompt_columns = kResidentPromptColumns;
        plan.mixed_scoring        = !plan.generation && plan.prompt_experts == PromptExperts::Bf16;
    }
    if (plan.prompt_experts == PromptExperts::Bf16 && plan.lanes <= kMixedPromptLanes) { plan.shared_prompt_columns = kMixedPromptColumns; }
    plan.bf16_prompt_mma = fast(FastPath::Bf16PromptMma);
    plan.free_resume = fast(FastPath::FreeCacheResume);
    plan.q8_dual_int8 = fast(FastPath::Q8DualInt8);
    const auto record = ops::offloaded_moe::mxfp4_record_bytes(ops::offloaded_moe::kMistral5Shape);
    plan.resident_columns = columns;
    if (loans.prompt) {
        plan.resident_columns = std::min(columns, std::max(kResidentPromptColumns, plan.decode_columns()));
    }
    const int resident = plan.resident_columns;
    std::size_t narrow = 0;
    auto scratch = trunk_workspace_bytes(trunk, resident, plan.context, options.kv_cache, plan.prompt_experts,
                                         plan.bf16_prompt_mma, plan.q8_dual_int8);
    if (plan.mixed_scoring) {
        const auto mixed = trunk_workspace_bytes(trunk, std::min(resident, kMixedPromptColumns), plan.context, options.kv_cache,
                                                 PromptExperts::Mixed, plan.bf16_prompt_mma, plan.q8_dual_int8);
        scratch = {std::max(scratch.main, mixed.main), std::max(scratch.experts, mixed.experts)};
    }
    if (plan.generation && plan.bf16_prompt_mma) {
        // Generated tokens replay (and forced ones run) on the exact route in calls of up to generated_limit() columns,
        // whose recurrent input projection takes a buffer the prompt's in-place form does not.
        const auto replay = trunk_workspace_bytes(trunk, std::min(resident, kResidentPromptColumns), plan.context, options.kv_cache,
                                                  plan.prompt_experts, false, plan.q8_dual_int8);
        scratch = {std::max(scratch.main, replay.main), std::max(scratch.experts, replay.experts)};
    }
    if (resident < columns) {
        const auto loan = [&](int width) {
            const auto scratch_of = [&](int n, PromptExperts experts) {
                return prompt_loan_bytes(prompt_workspace_bytes(trunk, n, plan.context, options.kv_cache, experts,
                                                                plan.bf16_prompt_mma, plan.q8_dual_int8));
            };
            auto bytes = scratch_of(width, plan.prompt_experts);
            if (plan.prompt_experts == PromptExperts::Bf16) { // a call the CPU shares has the exact sums' planes too
                bytes = std::max(bytes, scratch_of(std::min(width, plan.shared_prompt_columns), PromptExperts::Mixed));
            }
            return bytes + prompt_rows_bytes(width) + kPromptStagingSlots * record;
        };
        plan.prompt_required = loan(plan.chunk);
        if (plan.chunk > kFallbackPromptColumns) {
            plan.fallback_columns  = kFallbackPromptColumns;
            plan.fallback_required = loan(kFallbackPromptColumns);
        }
        // A4 experts' kernels go by the call's width, and a gate probe ends a call of its own.
        if (plan.generation && plan.lanes == 1 && plan.chunk == kMaxPrefillChunk && plan.context > plan.chunk &&
            !plan.dynamic_ablation && plan.prompt_experts != PromptExperts::A4) {
            plan.pair_columns  = std::min(2 * plan.chunk, plan.context);
            plan.pair_required = prompt_loan_bytes(prompt_workspace_bytes(trunk, plan.pair_columns, plan.context,
                                                                          options.kv_cache, plan.prompt_experts,
                                                                          plan.bf16_prompt_mma, plan.q8_dual_int8,
                                                                          plan.chunk)) +
                                 prompt_rows_bytes(plan.pair_columns) + kPromptStagingSlots * record;
        }
        narrow = scratch.experts;
        if (plan.lanes == 1 && plan.drafts >= 3) {
            // A verification this wide stages its records beside
            // its own scratch (Program::start_expert_history).
            const auto verify = trunk_workspace_bytes(trunk, plan.drafts + 1, plan.context, options.kv_cache);
            scratch.experts = std::max(scratch.experts, (verify.experts + 255) / 256 * 256 +
                                                            record * 10 * (plan.drafts + 1));
        }
    }
    if (plan.generation && plan.prompt_experts != PromptExperts::A16) {
        // The A16 workspace of a narrow call can exceed the prompt
        // layout. Include every verification column and a replay of
        // generated tokens (Program::advance_replay).
        const int exact = std::max(plan.decode_columns(), std::min(columns, kResidentPromptColumns));
        const auto decode = trunk_workspace_bytes(trunk, exact, plan.context, options.kv_cache);
        scratch.experts = std::max(scratch.experts, decode.experts);
        narrow = std::max(narrow, decode.experts);
    }
    // A compact batch routes ten experts per column. Cover one full pass through eight columns,
    // including one-draft verification. Longer speculative rounds can still stage in several passes.
    const bool batch = plan.generation && plan.lanes > 1 && !trunk.expert_store && cpu_assist_requested(options) &&
                       options.kv_cache == KvCacheStorage::Int8Group64 && options.dense_weights == DenseWeights::Dense8 &&
                       !options.a8_activations && !options.expert_a4_activations && plan.chunk >= 512;
    const int staged = batch ? std::min(8, plan.lanes * (plan.drafts ? 2 : 1)) : 0;
    plan.staging_slots = std::min(std::max(32, 10 * staged), 10 * columns);
    const std::size_t fixed = record * static_cast<std::size_t>(plan.staging_slots);
    // A verification that stages beside its scratch leaves room for the
    // fixed slots of every narrower call, one of which runs at a time.
    plan.shared_staging = resident < columns && plan.lanes == 1 && plan.drafts >= 3;
    if (plan.shared_staging) {
        scratch.experts = std::max(scratch.experts, (narrow + 255) / 256 * 256 + fixed + 256);
    }
    auto main = scratch.main;
    if (trunk.vision) {
        // One prefill runs at a time, but a chunk can end inside
        // an image on every lane. Keep only that image per lane.
        const int cells = static_cast<int>(std::min({3025U, options.vision_max_merged_tokens, options.max_context}));
        plan.vision_required = vision_workspace_bytes(*trunk.vision, cells);
        if (!loans.vision && plan.vision_required > scratch.experts) {
            main = std::max(main, plan.vision_required - scratch.experts);
        }
        plan.image_cells = b.add_tensor(DType::BF16, {kWidth, cells, plan.lanes}, 256, "image cells");
    }
    if (trunk.draft) {
        main = std::max({main, mtp_history_workspace_bytes(trunk.draft->stem, resident),
                         draft_workspace_bytes(*trunk.draft, plan.lanes, plan.context)});
    }
    plan.main = b.add(main, 256, "main workspace");
    plan.experts = b.add(scratch.experts, 256, "expert workspace");
    if (trunk.vision) {
        plan.vision_window = {plan.main.offset, plan.experts.offset + plan.experts.bytes - plan.main.offset, 256};
    }
    if (plan.shared_staging) {
        plan.staging = {plan.experts.offset + (plan.experts.bytes - fixed) / 256 * 256, fixed, 256};
    } else {
        plan.staging = b.add(fixed, 256, "MXFP4 staging");
    }
    plan.ids = b.add_tensor(DType::I32, {std::max(columns, plan.context)}, 256, "tokens");
    plan.positions = b.add_tensor(DType::I32, {plan.context}, 256, "positions");
    plan.every_key = b.add_tensor(DType::I32, {std::max(2048, plan.decode_columns())}, 256, "every key visible");
    plan.pages = b.add_tensor(DType::I32, {plan.pages_per_lane, plan.lanes + std::max(0, plan.paths - 1)}, 256, "main and index table");
    plan.missing = b.add_tensor(DType::I32, {512}, 256, "nonresident frames");
    plan.hidden = b.add_tensor(DType::BF16, {kWidth, resident}, 256, "hidden");
    if (plan.generation) {
        const int lanes = plan.lanes, vocab = trunk.head.n, batch = plan.batch_rows();
        plan.rows = b.add_tensor(DType::I32, {batch}, 256, "execution rows");
        if (!trunk.lossless) { plan.exchange = b.add(ops::latent_front_exchange_bytes(), 256, "expert front exchange"); }
        if (plan.paths) { plan.path_slots = b.add_tensor(DType::I32, {plan.paths}, 256, "paths' state slot"); }
        if (plan.paths && !plan.state.windows.empty()) {
            plan.held_bytes = kv_window_rows_bytes(plan.paths * (plan.tree_drafts() + 1), 1);
            plan.held = b.add(plan.held_bytes * plan.state.windows.size(), 256, "paths' exact rows");
        }
        plan.slots = b.add_tensor(DType::I32, {lanes}, 256, "state slots");
        // A verification call also carries a step-major draft map.
        const auto mapped = std::max({plan.columns(), lanes * (2 * plan.drafts + 1), 2 * plan.copies + 1,
                                      2 * (2 * plan.pair_drafts() + 1), plan.decode_columns()});
        plan.locations = b.add_tensor(DType::I32, {mapped}, 256, "positions");
        plan.append = b.add_tensor(DType::I32, {mapped}, 256, "append slots");
        const auto outputs = plan.decode_columns();
        plan.logits = b.add_tensor(DType::FP32, {vocab, outputs}, 256, "logits");
        const int draws = std::max(batch, plan.window() + 1);
        plan.configs = b.add_tensor(DType::U8, {static_cast<int>(sizeof(ops::SamplingConfig)), draws}, 256, "draws");
        plan.sampled = b.add_tensor(DType::I32, {outputs}, 256, "sampled tokens");
        plan.counts = b.add_tensor(DType::I32, {vocab, lanes}, 256, "generated token counts");
        plan.masks = b.add_tensor(DType::I32, {(vocab + 31) / 32, outputs}, 256, "legal tokens");
        plan.nonfinite = b.add_tensor(DType::I32, {batch}, 256, "non-finite flags");
        plan.read_ids = b.add_tensor(DType::I32, {ops::kReadoutIds, 1}, 256, "readout tokens");
        plan.read_count = b.add_tensor(DType::I32, {1}, 256, "readout count");
        plan.read_work = b.add_tensor(DType::FP32, {ops::kReadoutTileWords * ops::readout_tiles(vocab), 1}, 256, "readout tiles");
        plan.read_record = b.add_tensor(DType::FP32, {ops::kReadoutRecord, 1}, 256, "readout record");
        if (plan.window() && plan.state.flag_bytes) {
            plan.packed_failures = b.add_tensor(DType::I32, {outputs}, 256, "verification KV failures");
        }
        if (plan.dynamic_ablation) {
            plan.cut_switch = b.add_tensor(DType::U8, {lanes}, 256, "active cut by lane");
            plan.readout = b.add_tensor(DType::BF16, {kWidth, static_cast<int>(trunk.layers.size())},
                                        256, "stock features at user boundary");
        }
        auto sample = std::max(ops::sampling_workspace_capacity_bytes(vocab, 1, draws),
                               ops::vocabulary_filter_workspace_bytes(vocab));
        if (trunk.split_head) {
            constexpr int most = ops::kCertifiedHeadMaxColumns;
            plan.head_ranks = b.add_tensor(DType::I32, {most}, 256, "best rows a draw reads");
            plan.head_slack = b.add_tensor(DType::FP32, {most}, 256, "slack of a presence penalty");
            plan.head_masks = b.add_tensor(DType::I32, {most}, 256, "columns' legal tokens");
            sample = std::max(sample, ops::certified_head_workspace_bytes(trunk.head.k, std::min(outputs, most)));
        }
        if (plan.auto_drafts) {
            plan.confidence = b.add_tensor(DType::FP32, {4, plan.drafts}, 256, "one row's draft confidence");
        }
        if (trunk.draft || trunk.vision) {
            // Image input is written before a prompt's loan is taken.
            plan.embeddings = b.add_tensor(DType::BF16, {kWidth, trunk.vision ? columns : resident}, 256,
                                           "input embeddings");
        }
        if (trunk.draft) {
            plan.draft_min_p = options.speculative.draft_min_p.value_or(0.0F);
            if (const auto& head = trunk.draft->proposal; head && head->screen) {
                sample = std::max(sample, ops::screened_head_workspace_bytes(head->weight.n, lanes));
            }
            if (plan.draft_min_p > 0) {
                plan.confidence = b.add_tensor(DType::FP32, {1}, 256, "one-row MTP head confidence");
            }
            if (plan.draft_min_p > 0 || plan.auto_drafts) {
                const int rows = trunk.draft->proposal ? trunk.draft->proposal->weight.n : vocab;
                sample = std::max(sample, ops::argmax_with_probability_workspace_bytes(DType::FP32, rows, rows, 1));
            }
            if (plan.draft_nodes) {
                plan.runner_ids = b.add_tensor(DType::I32, {4, plan.drafts}, 256, "proposals with their runners-up");
                plan.runner_scores = b.add_tensor(DType::FP32, {4, plan.drafts}, 256, "their scores");
            }
            const auto& paths = options.fast_path_candidates;
            plan.sampled_drafts = std::find(paths.begin(), paths.end(), FastPath::SampledMtpDrafts) != paths.end();
            if (plan.sampled_drafts) {
                // One trailing column per row for the packed draw before
                // scattering each step into a multi-lane verification.
                const int ranks = ops::kSparseSpeculativeCandidates;
                plan.draft_candidates = b.add_tensor(DType::I32, {ranks, outputs}, 256, "proposal support");
                plan.draft_q = b.add_tensor(DType::FP32, {ranks, outputs}, 256, "proposal probabilities");
                sample = std::max(sample, ops::vocabulary_rejection_workspace_bytes(vocab));
                sample = std::max(sample, ops::speculative_accept_sparse_drafts_workspace_capacity_bytes(
                    vocab, {}, 1, plan.drafts, 1, lanes));
            }
            plan.carry = b.add_tensor(DType::BF16, {kWidth, lanes}, 256, "last verified trunk hidden");
            plan.previous = b.add_tensor(DType::BF16, {kWidth, resident}, 256, "history predecessor rows");
            plan.draft_hidden = b.add_tensor(DType::BF16, {kWidth, 2 * lanes}, 256, "proposal features");
        }
        if (const int window = plan.window()) {
            // Only the active rows and the current depth are packed,
            // without padding to the configured depth. A lone copy reads
            // its drafts from the input IDs.
            if (const int packed = std::max({plan.drafts * lanes, plan.tree_drafts() * plan.paths, 2 * plan.pair_drafts()})) {
                plan.draft_ids = b.add_tensor(DType::I32, {packed}, 256, "proposal IDs");
            }
            plan.winners = b.add_tensor(DType::I32, {outputs}, 256, "target tokens");
            plan.acceptance = b.add_tensor(DType::I32, {5 * batch}, 256, "extent, length, anchor, licensed, accepted");
            plan.counts_copy = b.add_tensor(DType::I32, {vocab, batch}, 256, "provisional token counts");
            const auto gdp = static_cast<int>(trunk.config.blocks_of(Mixer::Gdp));
            plan.replay = plan_gdn_replay_records(b, {gdp, batch, window + 1, 16896, 24, 24, 128, 64, 3});
            sample = std::max(sample, ops::speculative_accept_greedy_drafts_workspace_capacity_bytes(
                vocab, 1, window, 1, batch));
        }
        plan.sample = b.add(sample, 256, "sampler");
        if (options.context_cache.enabled && plan.state.windows.empty()) {
            plan.capture_stage = b.add(plan.prefix_image_bytes(), 256, "snapshot on its way to the Host");
            if (!plan.dynamic_ablation && plan.prompt_experts != PromptExperts::A4) { // Program::tail_tap
                std::size_t one = 0;
                for (const auto* planes : {&plan.state.recurrent.conv, &plan.state.recurrent.recurrent}) {
                    for (const auto& p : *planes) { one += (p.bytes / static_cast<std::size_t>(plan.lanes) + 255) / 256 * 256; }
                }
                plan.tail_state = b.add(one, 256, "recurrent state behind a snapshot");
            }
        }
        plan.bytes = b.finish(256);
        return plan;
    }
    // Not where the KV format has an exact recent-key window: that is a ring, whose slots for the keys before the shared
    // beginning's end an earlier window's later tokens have taken, so a continued window would read those keys' codes. Nor where an
    // expert's arithmetic depends on the call's width.
    if (!kv_storage_has_exact_window(options.kv_cache) && !plan.mixed_scoring) {
        std::size_t kept = 0;
        for (const auto* planes : {&plan.state.recurrent.conv, &plan.state.recurrent.recurrent}) {
            for (const auto& p : *planes) { kept += (p.bytes + 255) / 256 * 256; }
        }
        plan.kept_state = b.add(kept, 256, "kept scoring state");
    }
    plan.readout = b.add_tensor(DType::BF16, {kWidth, static_cast<int>(trunk.layers.size())}, 256, "layer features");
    plan.invalid = b.add_tensor(DType::I32, {1}, 256, "invalid logits");
    const int tile = std::min(kTile, plan.chunk);
    plan.logits = b.add_tensor(DType::FP32, {trunk.head.n, tile}, 256, "logits");
    plan.logprobs = b.add_tensor(DType::FP32, {1, tile}, 256, "target scores");
    plan.top_ids = b.add_tensor(DType::I32, {kMaximumK, tile}, 256, "top ids");
    plan.top_values = b.add_tensor(DType::FP32, {kMaximumK, tile}, 256, "top scores");
    plan.candidates = b.add_tensor(DType::I32, {kMaximumK, tile}, 256, "candidates");
    plan.candidate_values = b.add_tensor(DType::FP32, {kMaximumK, tile}, 256, "candidate scores");
    plan.bytes = b.finish(256);
    return plan;
}

std::size_t ProgramLayout::device_bytes() const {
    namespace eo = runtime::expert_offload;
    return bytes + (state.page_bytes ? eo::kv_chunk_bytes(eo::kv_chunks(state.page_bundle(), state.page_bytes, kv_base_pages)) : 0);
}

Program::Program(const TextTrunk& trunk, ProgramLayout plan, DeviceContext& device)
    : model_(trunk), plan_(std::move(plan)), device_(device), arena_(plan_.bytes),
      backing_{arena_.p, arena_.bytes}, main_(plan_.main.bind(backing_)), expert_(plan_.experts.bind(backing_)),
      ready_(device), done_(device), gates_ready_(device), gates_done_(device), proposed_told_(device) {
    if (trunk.vision) { vision_events_.emplace(device); }
    if (plan_.dynamic_ablation && plan_.generation) {
        if (!trunk.gate) { throw std::logic_error("missing Nano ablation gate"); }
        gate_rows_.resize(kWidth * trunk.gate->layers.size());
    }
    std::vector<int> sequence(std::max(plan_.context, plan_.lanes * plan_.pages_per_lane));
    std::iota(sequence.begin(), sequence.end(), 0);
    arena_.copy_from_host(sequence.data(), plan_.positions.region.bytes, plan_.positions.region.offset);
    const std::vector<std::byte> ones(plan_.every_key.region.bytes, std::byte{0xff});
    arena_.copy_from_host(ones.data(), ones.size(), plan_.every_key.region.offset);
    if (plan_.exchange.bytes) {
        const std::vector<std::byte> missing(plan_.exchange.bytes, std::byte{0xff});
        arena_.copy_from_host(missing.data(), missing.size(), plan_.exchange.offset);
    }
    if (!plan_.generation) {
        arena_.copy_from_host(sequence.data(), plan_.pages.region.bytes, plan_.pages.region.offset);
    }
    const std::vector<int> frames(512, -1);
    arena_.copy_from_host(frames.data(), plan_.missing.region.bytes, plan_.missing.region.offset);
    std::span<std::int32_t> flags;
    if (plan_.state.flag_bytes) {
        flags_ = std::make_unique<PinnedHostBuffer>(plan_.state.flag_bytes);
        void* ptr = nullptr;
        CUDA_CHECK(cudaHostGetDevicePointer(&ptr, flags_->data(), 0));
        flags = {static_cast<int*>(ptr), static_cast<std::size_t>(plan_.lanes)};
    }
    const auto zero = plan_.positions.bind(backing_).slice(0, 0, 1);
    if (plan_.state.page_bytes) {
        kv_ = std::make_unique<runtime::expert_offload::ElasticKv>(
            device.device, plan_.state.page_bundle(), plan_.state.page_bytes, plan_.kv_base_pages, device.stream,
            [this](const std::string& text, DiagnosticLevel level) { expert_diagnostic(level, text); });
    }
    const auto pages = kv_ ? kv_->span() : backing_;
    state_ = plan_.state.bind(backing_, zero, flags, pages);
    if (plan_.window()) {
        records_ = GdnReplayRecords(backing_, plan_.replay);
        for (int k = 1; k <= plan_.window(); ++k) {
            folds_.emplace_back(records_.narrowed(k + 1, plan_.lanes), state_.all_layers);
        }
    }
    if (plan_.generation) {
        pool_.emplace(pages, plan_.state.page_bundle());
        if (kv_) { pool_->set_backed_pages(kv_->base_pages()); }
        results_ = std::make_unique<PinnedHostBuffer>(
            (plan_.result_words() + kMaxLanes * kMaxDrafts) * sizeof(int));
        read_back_ = std::make_unique<PinnedHostBuffer>(ops::kReadoutRecord * sizeof(float));
        if (const auto shadows = static_cast<std::uint32_t>(plan_.shadow_pages())) {
            auto permit = pool_->reserve(shadows);
            if (!permit) { throw std::logic_error("no pages for Mistral 5 side paths"); }
            for (std::uint32_t i = 0; i < shadows; ++i) { shadow_pages_.push_back(pool_->materialize_one(*permit)); }
        }
        lanes_.resize(plan_.lanes);
        masks_.resize(plan_.masks.region.bytes / 4);
        if (plan_.copies) {
            copy_pressure_ = {std::min(plan_.copies, kMaxDrafts), plan_.copies};
            // Each index holds a whole context, up to 2^20 tokens, and takes the memory that its histories reach.
            const auto tokens = std::min(std::size_t{1} << 20, std::bit_ceil(static_cast<std::size_t>(plan_.context) + 64));
            for (int i = 0; i < plan_.lanes; ++i) {
                proposers_.push_back(std::make_unique<runtime::speculative::NgramProposer>(tokens, tokens / 2, /*lazy_storage=*/true));
            }
        }
    }
    sources_.resize(trunk.config.ffns_of(Ffn::Moe));
    for (auto& src : sources_) {
        src.frames = static_cast<int*>(plan_.missing.bind(backing_).data);
        src.staging_slots = plan_.staging_slots;
        src.staging_base = static_cast<std::uint8_t*>(plan_.staging.bind(backing_).data);
    }
    // The front of a decode call reports a value that never came (latent_front), whoever computes the experts.
    if (plan_.exchange.bytes) { start_expert_status(); }
}

MemorySummary Program::memory_summary() const {
    MemorySummary m;
    m.device = device_.device;
    m.max_context = plan_.context;
    m.kv_capacity = plan_.kv_pages() * kPagedKVPageSize;
    m.kv_cache = plan_.state.spec.storage;
    m.kv_payload_bytes = plan_.state.main.payload_bytes();
    m.cuda_graph_allowance_bytes = graph_allowance_;
    m.cuda_graph_measured_bytes = graph_bytes_;
    const auto weights = model_.backing.stats().device_capacity_bytes + model_.converted.storage.bytes +
                         model_.packed.storage.bytes + model_.constants.bytes;
    m.weights = {weights, weights, weights};
    m.adapter_bytes = model_.adapter_bytes();
    m.sequence = {plan_.state.bytes, plan_.state.bytes, plan_.state.bytes};
    const auto workspace = plan_.bytes - plan_.state.bytes;
    const auto fixed = workspace - plan_.main.bytes - plan_.experts.bytes;
    m.workspace_logical_peak_bytes = fixed + std::max(main_.peak_used() + expert_.peak_used(),
                                                       std::min(vision_peak_, plan_.vision_window.bytes));
    if (model_.vision) {
        const auto& handoff = plan_.image_cells.region;
        std::size_t active = 0;
        for (const auto& l : lanes_) {
            if (l.active) { active += l.images.runs.held_rows() * kWidth * 2; }
        }
        m.vision_workspace = VisionWorkspaceMemorySummary{
            .aggregate_prompt_tokens = static_cast<std::uint32_t>(plan_.context),
            .max_item_tokens = static_cast<std::uint32_t>(plan_.image_cells.shape[1]),
            .general_capacity_bytes = std::max(plan_.vision_required, plan_.vision_window.bytes),
            .encode_peak_bytes = vision_peak_, .handoff_offset_bytes = handoff.offset,
            .handoff_capacity_bytes = handoff.bytes, .handoff_active_bytes = active,
            .handoff_peak_bytes = image_peak_};
    }
    m.workspace = {workspace, fixed, m.workspace_logical_peak_bytes};
    if (cache_) {
        m.expert_cache = ExpertCacheMemorySummary{
            .frames = cache_->frames(),
            .startup_frames = elastic_ ? elastic_->startup_frames() : cache_->frames(),
            .routed_experts = sources_.size() * 512, .frame_bytes = cache_->frame_bytes(),
            .staging_bytes = plan_.staging.bytes + cache_->pinned_bytes() +
                             (cpu_ ? sizeof(std::uint32_t) : 0) + (fetch_ ? sizeof(std::uint32_t) : 0),
            .ssd_tier = static_cast<bool>(tier_), .host_ram_bytes = host_expert_bytes()};
        if (kv_) {
            m.expert_cache->kv_backed_pages = pool_->backed_pages();
            m.expert_cache->kv_capacity_pages = pool_->capacity_pages();
            m.expert_cache->kv_backed_bytes = kv_->mapped_bytes();
        }
    }
    return m;
}

void Program::reset_memory_peaks() noexcept {
    vision_peak_ = image_peak_ = 0;
    main_.reset_peak();
    expert_.reset_peak();
}

void Program::expect_score(const PreparedPrompt& window, std::uint32_t, const ScoreOptions&, const PreparedPrompt* next,
                           std::uint32_t next_first, const ScoreOptions* next_options) {
    next_shares_.reset();
    if (!plan_.kept_state.bytes || !next || !next_options || !next_first) { return; }
    try {
        next_shares_ = shared_limit(next->token_ids(), next_first, readout_position(*next, next_first, *next_options),
                                    window.token_ids());
    } catch (const std::invalid_argument&) {} // the next window is refused in its own turn
}

ScoreResult Program::causal_score(PreparedPrompt&& prompt, std::uint32_t first, const ScoreOptions& options) {
    const auto next_shares = std::exchange(next_shares_, std::nullopt);
    if (plan_.generation) { throw std::logic_error("scoring on a generation Program"); }
    const auto tokens = prompt.token_ids();
    const int n = static_cast<int>(tokens.size()), vocab = model_.head.n;
    if (n < 2 || n > plan_.context || first == 0 || first >= tokens.size() || !prompt.data().images.empty()) {
        throw std::invalid_argument("Mistral 5 scoring needs a text window and 0 < first_target < count");
    }
    const int top = static_cast<int>(options.top_k), per = static_cast<int>(options.candidates_per_position);
    const auto count = tokens.size() - first;
    if (options.top_k > std::min<std::uint32_t>(kMaximumK, vocab) || options.candidates_per_position > kMaximumK ||
        options.candidates.size() != per * count ||
        std::any_of(options.candidates.begin(), options.candidates.end(), [=](int id) { return id < 0 || id >= vocab; })) {
        throw std::invalid_argument("Mistral 5 scoring candidate or top-k outside vocabulary");
    }
    ScoreResult result;
    if (!options.argmax_only) { result.logprobs.resize(count); }
    result.top_ids.resize(options.argmax_only ? count : count * top);
    result.top_logprobs.resize(count * top);
    result.candidate_logprobs.resize(count * per);
    result.logits.resize(score_logits_words(options.logits_positions.size(), vocab));
    ScoreLogitsCursor requested(options.logits_positions);
    std::vector<ScoreLogitsRun> runs;
    std::vector<std::uint16_t> features;
    if (options.prompt_hidden_states) { features.resize(plan_.readout.region.bytes / 2); }
    const int read_at = readout_position(prompt, first, options);

    // Windows with the same long beginning (an agent's system prompt and tools) compute it once. The recurrent state at
    // its end is kept on the device: where the window that already waits parts from this one, or where a later window was
    // found to share, or at the ends of a first window's calls. The last token of a window was never fed.
    const bool keep = plan_.kept_state.bytes != 0;
    const int limit = keep ? shared_limit(tokens, first, read_at, scored_) : 0;
    scored_.clear(); // a failure leaves nothing to continue from
    if (saved_at_ > limit) { saved_at_ = 0; }
    const int resumed = saved_at_;
    // With the next window in sight its own shared beginning is kept, and nothing if it has none.
    const int wanted = keep && next_shares ? std::min(*next_shares, (n - 2) / 64 * 64) : limit;
    const int split = wanted - resumed >= kSharedWindow ? wanted : 0;
    const bool at_ends = keep && !next_shares && !split && !resumed;

    const auto stream = device_.stream;
    // Every recurrent tensor and its place in the kept copy, on a 256-byte boundary.
    const auto each_state = [&](auto&& visit) {
        auto* kept = keep ? static_cast<std::byte*>(plan_.kept_state.bind(backing_).data) : nullptr;
        for (auto& r : state_.recurrent) {
            for (Tensor* t : {&r.history, &r.recurrent}) {
                visit(*t, kept);
                if (keep) { kept += (t->bytes() + 255) / 256 * 256; }
            }
        }
    };
    auto token_ids = plan_.ids.bind(backing_);
    auto positions = plan_.positions.bind(backing_);
    const auto pages = plan_.pages.bind(backing_);
    const auto table_row = positions.slice(0, 0, 1);
    auto* invalid = static_cast<int*>(plan_.invalid.bind(backing_).data);
    int failed = 0;
    if (flags_) { *static_cast<int*>(flags_->data()) = 0; }
    try {
        // All valid KV and index rows are overwritten by ascending absolute
        // positions. Recurrent state and VQ hashes must not survive a job.
        each_state([&](Tensor& t, const std::byte* kept) {
            if (resumed) {
                CUDA_CHECK(cudaMemcpyAsync(t.data, kept, t.bytes(), cudaMemcpyDeviceToDevice, stream));
            } else {
                CUDA_CHECK(cudaMemsetAsync(t.data, 0, t.bytes(), stream));
            }
        });
        for (auto& a : state_.attention) {
            auto& tags = a.layer.kv.window.tags;
            if (tags.data) { CUDA_CHECK(cudaMemsetAsync(tags.data, 0, tags.bytes(), stream)); }
        }
        CUDA_CHECK(cudaMemsetAsync(invalid, 0, sizeof(int), stream));
        CUDA_CHECK(cudaMemcpyAsync(token_ids.data, tokens.data(), tokens.size_bytes(), cudaMemcpyHostToDevice, stream));
        const int begin = static_cast<int>(first) - 1;
        for (int start = resumed, width = 0; start < n - 1; start += width) {
            if (start > resumed && (start == split || (at_ends && start >= kSharedWindow && start <= std::min(begin, read_at)))) {
                // The copy runs in the window's own stream. A failed window leaves scored_ empty, which voids it.
                each_state([&](const Tensor& t, std::byte* kept) {
                    CUDA_CHECK(cudaMemcpyAsync(kept, t.data, t.bytes(), cudaMemcpyDeviceToDevice, stream));
                });
                saved_at_ = start;
            }
            width = std::min((start < split ? split : n - 1) - start, plan_.chunk);
            const auto pos = positions.slice(0, start, width);
            TrunkCall call{.recurrent = state_.recurrent, .attention = state_.attention, .residency = sources_};
            call.stock = plan_.dynamic_ablation;
            call.prompt_experts = plan_.mixed_scoring && width > plan_.exact_prompt_columns ? plan_.prompt_route(width, kMixedPromptColumns)
                                                                                            : plan_.prompt_experts;
            call.bf16_prompt_mma = plan_.bf16_prompt_mma;
            call.q8_dual_int8 = plan_.q8_dual_int8;
            call.prompt = true;
            call.sparse = {.batch = {.block_tables = pages, .table_rows = table_row, .positions = pos,
                                      .batch = 1, .width = width, .context_bound = start + width},
                           .index_tables = pages, .index_slots = pos, .blocked_slots = pos, .max_context = plan_.context,
            .every_key = plan_.every_key.bind(backing_)};
            if (!features.empty() && start <= read_at && read_at < start + width) {
                call.readout = plan_.readout.bind(backing_);
                call.readout_column = read_at - start;
            }
            Tensor hidden = plan_.hidden.bind(backing_).slice(1, 0, width);
            if (tier_) {
                cache_->before_round(stream, false);
                call.route_log = cache_->route_log();
                call.route_stride = cache_->route_stride();
            }
            trunk_forward(model_, token_ids.slice(0, start, width), call, hidden, nullptr, main_, expert_,
                          device_.execution_view(), {device_.transfer_stream, ready_, done_});
            if (tier_) {
                // Scoring has no resident frames. Retire one chunk's
                // fetch tickets before the same banks are called again.
                cache_->enqueue_route_download(stream, width);
                sync();
                cache_->after_round(stream, width, 0);
            }
            for (int at = std::max(start, begin); at < start + width; at += kTile) {
                const int columns = std::min(kTile, start + width - at);
                const std::size_t offset = at - begin;
                auto logits = plan_.logits.bind(backing_).slice(1, 0, columns);
                const ops::LoraLaneMask every;
                vocabulary_logits(model_, hidden.slice(1, at - start, columns), logits, main_, stream, model_.dynamic_lora ? nullptr : &every);
                ops::flag_invalid_logit_columns(logits, vocab, invalid, stream);
                if (options.argmax_only) {
                    // Ranking needs just the winning IDs. Reuse the
                    // top-k tile and avoid normalizing the vocabulary.
                    Tensor ids(plan_.top_ids.bind(backing_).data, DType::I32, {columns});
                    ops::argmax(logits, ids, vocab, stream);
                    download(result.top_ids.data() + offset, ids.data, columns, stream);
                    continue;
                }
                auto targets = token_ids.slice(0, at + 1, columns).view({1, columns});
                auto values = plan_.logprobs.bind(backing_).slice(1, 0, columns);
                ops::target_logprobs(logits, targets, vocab, values, stream);
                download(result.logprobs.data() + offset, values.data, columns, stream);
                if (top) {
                    Tensor ids(plan_.top_ids.bind(backing_).data, DType::I32, {top, columns});
                    Tensor scores(plan_.top_values.bind(backing_).data, DType::FP32, {top, columns});
                    ops::top_logprobs(logits, vocab, ids, scores, stream);
                    download(result.top_ids.data() + offset * top, ids.data, columns * top, stream);
                    download(result.top_logprobs.data() + offset * top, scores.data, columns * top, stream);
                }
                if (per) {
                    Tensor ids(plan_.candidates.bind(backing_).data, DType::I32, {per, columns});
                    Tensor scores(plan_.candidate_values.bind(backing_).data, DType::FP32, {per, columns});
                    CUDA_CHECK(cudaMemcpyAsync(ids.data, options.candidates.data() + offset * per, ids.bytes(),
                                               cudaMemcpyHostToDevice, stream));
                    ops::target_logprobs(logits, ids, vocab, scores, stream);
                    download(result.candidate_logprobs.data() + offset * per, scores.data, columns * per, stream);
                }
                requested.tile(offset, columns, runs);
                for (const auto& run : runs) {
                    download(result.logits.data() + run.row * vocab,
                             static_cast<const float*>(logits.data) + run.column * vocab, vocab, stream);
                }
            }
        }
        if (!features.empty()) {
            CUDA_CHECK(cudaMemcpyAsync(features.data(), plan_.readout.bind(backing_).data, plan_.readout.region.bytes,
                                       cudaMemcpyDeviceToHost, stream));
        }
        download(&failed, invalid, 1, stream);
        device_.synchronize();
    } catch (...) {
        // A failure may interrupt the fork before its join.
        (void)cudaStreamSynchronize(device_.transfer_stream);
        (void)cudaStreamSynchronize(stream);
        close_tier_round();
        throw;
    }
    if (failed) { throw std::runtime_error("Mistral 5 produced invalid logits"); }
    if (flags_ && *static_cast<int*>(flags_->data())) {
        throw std::runtime_error("Mistral 5 key or value is outside packed BF16 range");
    }
    scored_.assign(tokens.begin(), tokens.end());
    if (!features.empty()) {
        result.hidden_state_layers = static_cast<std::uint32_t>(model_.layers.size());
        result.hidden_states.reserve(features.size());
        for (auto word : features) {
            result.hidden_states.push_back(std::bit_cast<float>(static_cast<std::uint32_t>(word) << 16));
        }
    }
    return result;
}

} // namespace infernix::models::mistral5
