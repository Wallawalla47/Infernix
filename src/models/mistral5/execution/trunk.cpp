#include "models/mistral5/execution/trunk.h"

#include "core/layout.h"
#include "core/pinned_upload.h"
#include "infernix/ops/cast.h"
#include "infernix/ops/embedding.h"
#include "infernix/ops/l2_prefetch.h"
#include "infernix/ops/mxfp8_activation.h"
#include "infernix/ops/projection_fp32.h"
#include "models/mistral5/execution/block.h"
#include "models/mistral5/execution/projection.h"

#include <algorithm>
#include <array>
#include <functional>
#include <stdexcept>
#include <type_traits>
#include <vector>

namespace infernix::models::mistral5 {
namespace {

namespace moe = ops::offloaded_moe;
constexpr int kExperts = 512, kTop = 10, kLatent = 768;
constexpr auto kPolicy = ops::LinearPolicy::A16ColumnInvariant;

// A prompt call's recurrence in chunks of 16 delta steps, beside a fast prompt route alone: a token's bits then depend on where its
// call starts, modulo 16 tokens, which the reproducible route does not allow.
bool chunked_recurrence(const TrunkCall& call) { return call.prompt && (call.bf16_prompt_mma || call.q8_dual_int8); }

template <class Arena>
void routed_branch(const LayerParameters& layer, const std::uint16_t* table, const ops::MoeExpertSource* residency,
                   int n, const Tensor& shortcut, Tensor& routed, Arena& work, cudaStream_t stream,
                   PromptExperts prompt, bool prompt_mma, std::int32_t* route_log = nullptr,
                   runtime::expert_offload::ExpertStream* ahead = nullptr, std::uint32_t index = 0,
                   const LoraLayer* adapter = nullptr, void* exchange = nullptr, const RouteGuess* guess = nullptr,
                   const LatentOperands* next = nullptr) {
    constexpr bool run = std::is_same_v<Arena, WorkspaceArena>;
    auto p = *layer.latent;
    if constexpr (run) { p.lora = adapter; }
    p.policy = prompt_mma ? ops::LinearPolicy::A16Only : kPolicy;
    const int entries = n * kTop, jobs = std::min(kExperts, entries);
    // Under --a8-activations the CPU sums exactly what it rounded to MXFP8. In the calls it may share the GPU does as well: a token's
    // bits then depend neither on where its experts are nor on the columns beside it.
    const bool eight = layer.mxfp8_experts && !p.lossless, shared8 = eight && n <= kCpuSharedColumns;
    const auto arithmetic = p.lossless ? moe::WideA16::kLossless :
                            shared8 ? moe::WideA16::kExact :
                            layer.mxfp8_experts ? moe::WideA16::kA8 :
                            prompt == PromptExperts::Bf16 ? moe::WideA16::kBf16 :
                            prompt == PromptExperts::Mixed ? moe::WideA16::kBf16Wide : moe::WideA16::kExact;
    const auto activation = prompt == PromptExperts::A4 ? moe::ExpertActivation::kA4 : moe::ExpertActivation::kA16;
    auto frame = work.scope();
    ops::MoeRouting routing{work.alloc(DType::I32, {kTop, n}), work.alloc(DType::FP32, {kTop, n}),
                            work.alloc(DType::FP32, {n}), {}};
    auto results = work.alloc(DType::BF16, {kLatent, entries});
    {
        auto experts = work.scope();
        auto input = work.alloc(DType::BF16, {kLatent, n});
        [[maybe_unused]] ops::MoeExpertSource source;
        [[maybe_unused]] bool front = false; // one kernel takes the call to its experts
        if constexpr (run) {
            const auto& bank = *layer.bank;
            source = *residency;
            source.host_records = reinterpret_cast<const std::uint8_t*>(bank.device_records);
            source.record_stride = bank.record_stride;
            source.activation = activation;
            source.shape = moe::kMistral5Shape;
            source.wide_a16 = arithmetic;
            if (p.lossless && layer.mxfp8_experts) { source.lossless_design = moe::LosslessExpertDesign::kMxfp8; }
            source.ggml = {.gate_up_format = bank.gate_up_format, .down_format = bank.down_format,
                           .record_bytes = bank.record_bytes, .relu2 = table, .mxfp8_inputs = shared8,
                           .tall_down = bank.tall_refs != nullptr};
            // The one kernel makes no term: a layer whose router, latent input or experts are adapted takes the separate launches.
            const bool terms_inside = p.lora && (p.lora->router.count || p.lora->latent_down.count || p.lora->experts.present());
            front = exchange && !terms_inside && !p.lossless && !ahead && ops::latent_front_admits(p.router, p.down, source, n);
            if (!front) { latent_route(p, shortcut, routing, input, work, stream); }
            if (shared8) { ops::mxfp8_round(input, stream); }
        } else {
            auto route = work.scope();
            (void)work.alloc_bytes(latent_workspace_bytes(p, n));
        }
        // A --lora adapter's terms on the routed experts and their h; a call without the adapter leaves them unused.
        const ops::ExpertLoraFactors factors = layer.latent->lora ? layer.latent->lora->experts : ops::ExpertLoraFactors{};
        const ops::ExpertLoraFactors called = run && p.lora ? p.lora->experts : ops::ExpertLoraFactors{};
        const auto terms = factors.gate_up() ? work.alloc(DType::BF16, {moe::kMistral5Shape.intermediate, entries}) : Tensor{};
        const auto acts = factors.down() ? work.alloc(DType::BF16, {moe::kMistral5Shape.intermediate, entries}) : Tensor{};
        [[maybe_unused]] ops::MoeExpertLora expert_lora{.factors = called, .ids = static_cast<const std::int32_t*>(routing.ids.data)};
        if constexpr (run) {
            if (called.present()) {
                source.lora = {.terms = called.gate_up() ? static_cast<const std::uint16_t*>(terms.data) : nullptr,
                               .h = called.down() ? static_cast<std::uint16_t*>(acts.data) : nullptr,
                               .entries = entries, .inter = moe::kMistral5Shape.intermediate, .lanes = p.lora->lanes, .always_only = p.lora->always_only};
                source.lora_call = &expert_lora;
            }
        } else {
            (void)terms, (void)acts;
        }
        const auto dispatch = work.alloc_bytes(ops::moe_dispatch_bytes(kExperts, entries));
        auto scratch_bytes = ops::moe_experts_workspace_bytes(moe::kMistral5Shape, jobs, entries, n, activation, arithmetic);
        if constexpr (!run) {
            if (eight && !shared8) { // a shorter call in this workspace takes the other route, which keeps more a column
                constexpr int kEntries = kCpuSharedColumns * kTop;
                scratch_bytes = std::max(scratch_bytes, ops::moe_experts_workspace_bytes(moe::kMistral5Shape, std::min(kExperts, kEntries), kEntries,
                                                                                         kCpuSharedColumns, activation, moe::WideA16::kExact));
            }
        }
        const auto scratch = work.alloc_bytes(scratch_bytes);
        if constexpr (run) {
            auto batch = ops::carve_moe_dispatch(dispatch.data, kExperts, entries);
            if (front) {
                ops::latent_front(shortcut, p.router, p.down, p.bias, p.scale, exchange, routing, batch, route_log, input, source, jobs,
                                  scratch.data, results, stream);
            } else {
                ops::moe_dispatch(routing, kExperts, batch, route_log, stream);
                if (guess && next) {
                    WorkspaceArena early({scratch.data, scratch.bytes}); // the experts write it behind these kernels
                    auto logits = early.alloc(DType::FP32, {kExperts, n});
                    ops::MoeRouting routes{early.alloc(DType::I32, {kTop, n}), early.alloc(DType::FP32, {kTop, n}),
                                           early.alloc(DType::FP32, {n}), {}};
                    auto guessed = ops::carve_moe_dispatch(early.alloc_bytes(ops::moe_dispatch_bytes(kExperts, entries)).data, kExperts, entries);
                    const Tensor router(const_cast<void*>(next->router.qdata), DType::BF16, {3072, kExperts});
                    const Tensor* rows[] = {&router};
                    ops::projection_fp32_router_mma(shortcut, rows, logits, stream);
                    ops::moe_route_sigmoid(logits, next->bias, next->scale, routes, stream);
                    ops::moe_dispatch(routes, kExperts, guessed, nullptr, stream);
                    const PinnedResult told{guess->offsets, guessed.offsets, (kExperts + 1) * sizeof(std::int32_t)};
                    store_pinned_group({&told, 1}, stream);
                    guess->told.record(stream);
                }
            }
            const bool copied = ahead && ahead->active();
            if (copied) {
                source.prefetched = ahead->slots(index);
                source.prefetch_base = ahead->base();
                source.prefetch_stride = ahead->pitch();
                ahead->before_experts(index, stream);
            }
            ops::moe_experts(input, batch, source, kTop, jobs, scratch.data, results, stream, true, front, front);
            if (copied) { ahead->after_experts(index, stream); }
        }
    }
    if constexpr (run) {
        latent_output(p, results, routing, routed, work, stream);
    } else {
        (void)work.alloc_bytes(latent_workspace_bytes(p, n));
    }
}

template <class Arena>
void forward(const TextTrunk& trunk, int n, int context, KvCacheStorage storage, const Tensor& ids,
             TrunkCall& call, Tensor& hidden, Arena& work, Arena& expert_work,
             DeviceExecutionView device, const ExpertStream* experts) {
    constexpr bool run = std::is_same_v<Arena, WorkspaceArena>;
    const auto stream = device.stream;
    if (n <= 0 || n > 2147483647 / kTop || trunk.layers.empty()) {
        throw std::invalid_argument("invalid Mistral 5 trunk width or depth");
    }
    auto frame = work.scope();
    Tensor streams = work.alloc(DType::BF16, {9216, n});
    Tensor x = work.alloc(DType::BF16, {3072, n});
    Tensor shortcut = work.alloc(DType::BF16, {3072, n});
    Tensor update = work.alloc(DType::BF16, {3072, n});
    const auto reads = [&](std::size_t i) -> BlockReads {
        if (i == trunk.layers.size()) { return {trunk.readout.into(hidden), std::nullopt}; }
        const auto& w = trunk.layers[i].wide;
        return block_reads(w, x, w.shortcut ? shortcut : Tensor{});
    };
    if constexpr (run) {
        if (!call.embedded.data) {
            // Only the gated adapter goes by lane: beside --ablate's gate, --lora's embedding term is every request's, as the layers' and the head's are.
            const ops::LoraLaneMask lanes = trunk.dynamic_lora && call.cut_switch
                ? ops::LoraLaneMask{call.cut_switch, static_cast<const int*>(call.sparse.batch.table_rows.data), call.sparse.batch.width}
                : ops::LoraLaneMask{};
            embed_tokens(trunk, ids, update, work, stream, trunk.dynamic_lora && call.stock ? nullptr : &lanes, call.fault);
        }
        expand_streams(call.embedded.data ? call.embedded : update, streams, reads(0), stream, trunk.lossless);
    } else if (const int rank = std::max({trunk.lora.head.rank, trunk.lora.embedding.rank, trunk.lora.embedding.always.rank})) {
        auto terms = work.scope();
        (void)work.alloc_bytes(token_lora_workspace_bytes(rank, n));
    }
    std::size_t recurrent = 0, attention = 0, bank = 0;
    // Both BF16 schedules use zero workspace. Prompt calls of every
    // width share one reduction order. Decode and verification have
    // their own.
    const bool prompt_mma = call.bf16_prompt_mma;
    [[maybe_unused]] const int mixed = call.widest_segment ? std::min(n, call.widest_segment) : n;
    const auto q8_routes = call.prompt && call.q8_dual_int8 ? ops::LinearRoutes::Q8DualInt8 : ops::LinearRoutes::Exact;
    for (std::size_t i = 0; i < trunk.layers.size(); ++i) {
        const auto& layer = trunk.layers[i];
        auto block = work.scope();
        // The same output-only adapter covers the mixer, shared FFN and routed branch.
        // Both streams see the lane map after the expert-ready event. Plans size the full adapter.
        const LoraLayer* adapter = trunk.lora.layers.empty() ? nullptr : &trunk.lora.layers[i];
        std::optional<LoraLayer> switched;
        if constexpr (run) {
            if (trunk.dynamic_lora && call.stock) { adapter = trunk.always_lora.layers.empty() ? nullptr : &trunk.always_lora.layers[i]; }
            if (trunk.dynamic_lora && !call.stock && adapter && call.cut_switch) {
                switched.emplace(*adapter);
                switched->lanes = {call.cut_switch, static_cast<const int*>(call.sparse.batch.table_rows.data),
                                   call.sparse.batch.width};
                adapter = &*switched;
            }
        }
        Tensor routed;
        if (layer.latent) {
            routed = work.alloc(DType::BF16, {3072, n});
            if constexpr (run) {
                experts->ready.record(stream);
                experts->ready.wait(experts->stream);
                const LatentOperands* next = nullptr;
                if (call.guess) {
                    for (std::size_t j = i + 1; j < trunk.layers.size() && !next; ++j) {
                        if (trunk.layers[j].latent) { next = &*trunk.layers[j].latent; }
                    }
                    std::array<std::int32_t, kExperts> columns{};
                    if (bank) {
                        call.guess->told.synchronize();
                        for (int e = 0; e < kExperts; ++e) { columns[e] = call.guess->offsets[e + 1] - call.guess->offsets[e]; }
                    }
                    call.guess->plan(static_cast<std::uint32_t>(bank), columns);
                }
                auto* log = call.route_log ? call.route_log + bank * call.route_stride : nullptr;
                routed_branch(layer, trunk.expert_activation, &call.residency[bank], n, shortcut, routed,
                              expert_work, experts->stream, call.prompt_experts, prompt_mma, log, call.ahead,
                              static_cast<std::uint32_t>(bank), adapter, call.exchange, call.guess, next);
                ++bank;
                experts->done.record(experts->stream);
            } else {
                routed_branch(layer, trunk.expert_activation, nullptr, n, shortcut, routed, expert_work, nullptr,
                              call.prompt_experts, prompt_mma);
            }
        }
        if (const auto* gdp = std::get_if<GdpOperands>(&layer.mixer)) {
            auto p = *gdp;
            if (trunk.dynamic_lora) { p.lora = adapter; }
            p.policy = prompt_mma ? ops::LinearPolicy::A16Only : kPolicy;
            p.routes = q8_routes;
            p.arithmetic = chunked_recurrence(call) ? ops::GdpArithmetic::Chunked : ops::GdpArithmetic::Direct;
            p.beside = call.gates;
            if constexpr (run) {
                auto& state = call.recurrent[recurrent++];
                if (!call.segments.empty()) {
                    for (const auto& part : call.segments) {
                        auto out = update.slice(1, part.first, part.columns);
                        auto& own = part.recurrent[recurrent - 1];
                        const auto& initial = part.initial.empty() ? own : part.initial[recurrent - 1];
                        gdp_sequence(p, x.slice(1, part.first, part.columns), initial, own, out, work, device, {});
                    }
                } else if (call.records) {
                    const auto r = call.records->layer(static_cast<int>(recurrent - 1), call.sparse.batch.batch);
                    gdp_verify(p, x, state, call.source_slots, r, update, work, device);
                } else if (call.source_slots.data) {
                    gdp_decode(p, x, state, call.source_slots, call.destination_slots, update, work, device);
                } else {
                    gdp_sequence(p, x, state, state, update, work, device, i == 0 ? call.first_gdp_trace : Tensor{});
                }
            } else {
                auto scope = work.scope();
                (void)work.alloc_bytes(gdp_workspace_bytes(p, mixed));
            }
        } else {
            auto p = std::get<SparseMqaOperands>(layer.mixer);
            if (trunk.dynamic_lora) { p.lora = adapter; }
            p.policy = kPolicy;
            p.prompt = call.prompt;
            p.bf16_mma = prompt_mma && trunk.exact;
            p.routes = q8_routes;
            if constexpr (run) {
                auto& cache = call.attention[attention++];
                for (const auto& part : call.segments) {
                    auto own = cache;
                    if (own.layer.kv.window.present()) { own.layer.kv.window.slots = part.sparse.batch.table_rows; }
                    auto out = update.slice(1, part.first, part.columns);
                    sparse_mqa(p, x.slice(1, part.first, part.columns), own, part.sparse, out, work, stream);
                }
                if (call.segments.empty()) { sparse_mqa(p, x, cache, call.sparse, update, work, stream); }
            } else {
                auto scope = work.scope();
                (void)work.alloc_bytes(sparse_mqa_workspace_bytes(p, mixed, context, storage));
            }
        }
        auto branch = layer.ffn;
        if (branch) {
            if (trunk.dynamic_lora) { branch->lora = adapter; }
            branch->policy = kPolicy;
            branch->prompt = call.prompt;
            branch->bf16_mma = prompt_mma && trunk.exact;
            branch->routes = q8_routes;
        }
        const auto* ffn = branch ? &*branch : nullptr;
        if constexpr (run) {
            const auto cut = [&](AblateParameters::Lane lane) {
                if (call.stock || !trunk.ablate) { return ops::DirectionCut{}; }
                auto selected = trunk.ablate->cut(static_cast<std::uint32_t>(i), lane);
                if (call.cut_switch) {
                    selected.lane_on = call.cut_switch;
                    selected.slots = static_cast<const int*>(call.sparse.batch.table_rows.data);
                    selected.width = call.sparse.batch.width;
                }
                return selected;
            };
            finish_block(layer.wide, ffn, streams, update, layer.latent ? &routed : nullptr, reads(i + 1), work,
                         stream, layer.latent ? &experts->done : nullptr, trunk.lossless,
                         cut(AblateParameters::Lane::Attn), cut(AblateParameters::Lane::Mlp));
            if (call.block_streams.data) {
                auto* dst = static_cast<std::byte*>(call.block_streams.data) + i * streams.bytes();
                CUDA_CHECK(cudaMemcpyAsync(dst, streams.data, streams.bytes(), cudaMemcpyDeviceToDevice, stream));
            }
            if (call.readout.data) {
                const auto& from = i + 1 == trunk.layers.size() ? hidden : x;
                CUDA_CHECK(cudaMemcpyAsync(static_cast<std::uint16_t*>(call.readout.data) + i * 3072,
                                           static_cast<const std::uint16_t*>(from.data) + call.readout_column * 3072,
                                           3072 * 2, cudaMemcpyDeviceToDevice, stream));
            }
        } else if (ffn) {
            (void)work.alloc_bytes(finish_block_workspace_bytes(ffn, n));
        }
    }
}

} // namespace

void embed_tokens(const TextTrunk& trunk, const Tensor& ids, Tensor& x, WorkspaceArena& work, cudaStream_t stream,
                  const ops::LoraLaneMask* adapted, DeviceFault fault) {
    ops::embedding(ids, trunk.embedding, x, stream, fault);
    auto terms = trunk.call_lora(adapted != nullptr).embedding;
    if (adapted) { terms.lanes = *adapted; }
    add_embedding_lora(terms, ids, x, work, stream);
}

void vocabulary_logits(const TextTrunk& trunk, const Tensor& hidden, Tensor& logits,
                       WorkspaceArena& work, cudaStream_t stream, const ops::LoraLaneMask* adapted) {
    const auto& head = trunk.head;
    // The adapter's term joins the FP32 sums, before the one rounding of BF16 logits.
    const auto finish = [&] {
        add_head_lora(trunk.call_lora(adapted != nullptr).head, hidden, logits, work, stream, adapted ? *adapted : ops::LoraLaneMask{});
        if (trunk.bf16_logits) { ops::round_bf16_in_place(logits, stream); }
    };
    if (trunk.lossless) {
        for (int start = 0; start < hidden.ne[1]; start += 16) {
            const int n = std::min(16, hidden.ne[1] - start);
            auto out = logits.slice(1, start, n);
            // Round the exact accumulator directly to the requested
            // precision. Rounding an FP32 intermediary can change a tie.
            if (trunk.bf16_logits) {
                auto scope = work.scope();
                auto narrow = work.alloc(DType::BF16, {head.n, n});
                project_columns(hidden.slice(1, start, n), head, narrow, n, kPolicy, true, work, stream);
                ops::cast_bf16_to_fp32(narrow, out, stream);
            } else {
                project_columns(hidden.slice(1, start, n), head, out, n, kPolicy, true, work, stream);
            }
        }
        return;
    }
    if (trunk.split_head) {
        ops::split_head_logits(hidden, trunk.split_head, logits, stream);
        finish();
        return;
    }
    if (head.qtype != QType::BF16) {
        ops::projection_fp32(hidden, head, logits, stream);
        finish();
        return;
    }
    // The BF16 head's tensor-core reduction order is fixed at widths
    // 1..16. Wider calls use that same order on consecutive tiles.
    const Tensor rows(const_cast<void*>(head.qdata), DType::BF16, {head.k, head.n});
    const Tensor* weights[] = {&rows};
    for (int start = 0; start < hidden.ne[1]; start += 16) {
        const int n = std::min(16, hidden.ne[1] - start);
        auto out = logits.slice(1, start, n);
        ops::projection_fp32(hidden.slice(1, start, n), weights, out, stream);
    }
    finish();
}

TrunkWorkspace trunk_workspace_bytes(const TextTrunk& trunk, int max_columns, int max_context, KvCacheStorage storage,
                                     PromptExperts prompt_experts,
                                     bool bf16_prompt_mma, bool q8_dual_int8, int widest_segment) {
    WorkspaceLayoutBuilder plan, experts;
    Tensor hidden;
    TrunkCall call;
    call.bf16_prompt_mma = bf16_prompt_mma;
    call.prompt = call.q8_dual_int8 = q8_dual_int8;
    call.prompt_experts = prompt_experts;
    call.widest_segment = widest_segment;
    forward(trunk, max_columns, max_context, storage, {}, call, hidden, plan, experts, {}, nullptr);
    if (trunk.lossless) {
        const int n = std::min(16, max_columns);
        if (trunk.bf16_logits) { (void)plan.alloc(DType::BF16, {trunk.head.n, n}); }
        (void)plan.alloc_bytes(projection_scratch(trunk.head, n, kPolicy, true));
    }
    return {plan.peak_bytes(), experts.peak_bytes()};
}

void trunk_forward(const TextTrunk& trunk, const Tensor& ids, TrunkCall& call, Tensor& hidden, Tensor* logits,
                   WorkspaceArena& work, WorkspaceArena& expert_work, DeviceExecutionView device, ExpertStream experts) {
    const auto& cfg = trunk.config;
    const auto& batch = call.sparse.batch;
    const int n = ids.ne[0];
    const auto& capture = call.block_streams;
    if (capture.data && (capture.dtype != DType::BF16 || !capture.is_contiguous() || capture.ne[0] != 9216 ||
                         capture.ne[1] != n || capture.ne[2] != static_cast<int>(trunk.layers.size()) ||
                         capture.ne[3] != 1)) {
        throw std::invalid_argument("Mistral 5 block stream capture geometry");
    }
    if (call.readout.data && (call.readout_column < 0 || call.readout_column >= n ||
        call.readout.dtype != DType::BF16 || !call.readout.is_contiguous() || call.readout.ne[0] != 3072 ||
        call.readout.ne[1] != static_cast<int>(trunk.layers.size()))) {
        throw std::invalid_argument("invalid Mistral 5 readout");
    }
    if (call.embedded.data && (batch.batch != 1 || call.records ||
        call.embedded.dtype != DType::BF16 || !call.embedded.is_contiguous() ||
        call.embedded.ne[0] != 3072 || call.embedded.ne[1] != n || call.embedded.numel() != 3072LL * n)) {
        throw std::invalid_argument("invalid Mistral 5 input embeddings");
    }
    if (call.prompt_experts != PromptExperts::A16 && (call.source_slots.data || call.records || batch.batch != 1 || trunk.lossless)) {
        throw std::invalid_argument("Mistral 5 BF16 and A4 experts are limited to prompt and scoring calls");
    }
    if (trunk.backing.geometry_only() || call.recurrent.size() != cfg.blocks_of(Mixer::Gdp) ||
        call.attention.size() != cfg.blocks_of(Mixer::SparseMqa) || call.residency.size() != cfg.ffns_of(Ffn::Moe) ||
        batch.batch <= 0 || batch.width <= 0 || std::int64_t(batch.batch) * batch.width != n ||
        batch.batch > 8) {
        throw std::invalid_argument("Mistral 5 trunk state or batch mismatch");
    }
    if (!call.segments.empty()) {
        int next = 0;
        for (const auto& part : call.segments) {
            if (part.first != next || part.columns < 1 || part.recurrent.size() != call.recurrent.size() ||
                (!part.initial.empty() && part.initial.size() != part.recurrent.size()) ||
                part.sparse.batch.batch != 1 || part.sparse.batch.width != part.columns) {
                throw std::invalid_argument("Mistral 5 prompt group geometry");
            }
            next += part.columns;
        }
        if (next != n || batch.batch != 1 || !call.prompt || call.records || call.source_slots.data ||
            call.readout.data || call.cut_switch) {
            throw std::invalid_argument("Mistral 5 prompt group mismatch");
        }
    }
    if (call.records) {
        const auto& spec = call.records->spec;
        if (!call.source_slots.data || call.destination_slots.data || spec.width != batch.width ||
            spec.layers != static_cast<int>(call.recurrent.size()) || spec.record_capacity < batch.batch ||
            spec.steps != 3 || batch.width < 2 || batch.width > (batch.batch == 1 ? 64 : 16)) {
            throw std::invalid_argument("Mistral 5 trunk verification mismatch");
        }
    } else if (bool(call.destination_slots.data) != bool(call.source_slots.data) ||
               (call.source_slots.data ? batch.width != 1 : batch.batch != 1)) {
        throw std::invalid_argument("Mistral 5 trunk sequence or decode mismatch");
    }
    forward(trunk, n, call.sparse.max_context, KvCacheStorage::BFloat16, ids, call, hidden, work,
            expert_work, device, &experts);
    if (logits) { vocabulary_logits(trunk, hidden, *logits, work, device.stream); }
}

} // namespace infernix::models::mistral5
