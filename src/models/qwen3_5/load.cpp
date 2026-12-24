#include "models/qwen3_5/load.h"

#include "artifact/formats.h"
#include "artifact/layouts.h"
#include "artifact/reader.h"
#include "core/weight_view.h"
#include "models/lora_pair.h"
#include "models/qwen3_5/load/bindings.h"
#include "models/qwen3_5/load/vision_overlay.h"

#include <algorithm>
#include <cstddef>
#include <optional>
#include <span>
#include <stdexcept>
#include <string_view>
#include <utility>
#include <variant>
#include <vector>

namespace infernix::models::qwen3_5 {

// Evictable ranks: higher ranks sit closer to the arena end and are evicted first, so the
// low-traffic endpoints (MTP, draft head, embedding, LM head) form the borrowable tail that
// an overlay vision window streams the vision tower through.
constexpr std::uint32_t kEvictRankMtp        = 400;
constexpr std::uint32_t kEvictRankDraftHead  = 500;
constexpr std::uint32_t kEvictRankEmbedding  = 600;
constexpr std::uint32_t kEvictRankLmHead     = 700;

std::uint32_t overlay_evict_rank(std::string_view name) {
    if (name == "text/token_embedding") { return kEvictRankEmbedding; }
    if (name == "text/output_head") { return kEvictRankLmHead; }
    if (name == "proposal/head") { return kEvictRankDraftHead; }
    if (name.rfind("mtp/", 0) == 0) { return kEvictRankMtp; }
    return 0;
}

struct LoadPlan::Impl {
    Config config;
    LoadOptions options;
    ModelWeights weights;
    std::vector<loading::PendingWeight> pending;
    artifact::MaterializationPlan materialization;
    std::optional<VisionOverlayLayout> vision_overlay;
    FrontendResources resources;
    InstanceInfo info;
    std::uint64_t embedding_bytes = 0; // offloaded experts: the token embedding's stored bytes (pinned)
    std::uint64_t mtp_expert_pinned = 0; // the MTP drafter's routed experts' stored bytes, pinned behind the drafter pool
    std::optional<LoraBinding> lora, always_lora; // Model::lora, Model::always_lora
    std::optional<AblateSidecarBinding> ablate; // LoadOptions::ablate, read at planning so a broken one fails early
    std::optional<LoopAdapter> loop;            // LoadOptions::loop_adapter
    // --spec dspine: the standalone drafter artifact, its own materialization, and the index of its first
    // weight in `pending` (its weights follow the main artifact's).
    std::unique_ptr<artifact::Reader> draft_reader;
    std::optional<artifact::MaterializationPlan> draft_materialization;
    std::size_t draft_first = 0;
};

LoadPlan::LoadPlan(std::unique_ptr<Impl> impl) : impl_(std::move(impl)) {}

LoadPlan::~LoadPlan()                              = default;
LoadPlan::LoadPlan(LoadPlan&&) noexcept            = default;
LoadPlan& LoadPlan::operator=(LoadPlan&&) noexcept = default;

const Config& LoadPlan::config() const { return impl_->config; }

const ModelWeights& LoadPlan::weights() const { return impl_->weights; }

const FrontendResources& LoadPlan::resources() const { return impl_->resources; }

void LoadPlan::set_host_reserve(std::uint64_t reserve_bytes, std::uint64_t later_pinned_bytes) {
    impl_->materialization.host_reserve_bytes = reserve_bytes;
    impl_->materialization.later_pinned_bytes = later_pinned_bytes;
}

bool LoadPlan::offloaded_experts() const { return impl_->config.text.offloaded_experts; }

std::uint64_t LoadPlan::pinned_other_bytes() const {
    std::uint64_t bytes = impl_->embedding_bytes + impl_->mtp_expert_pinned;
    if (impl_->vision_overlay) {
        const auto& v = *impl_->vision_overlay;
        bytes += v.prelude.bytes + v.merger.bytes;
        for (const auto& layer : v.layers) { bytes += layer.bytes; }
    }
    return bytes;
}

std::uint64_t LoadPlan::pinned_expert_bytes() const {
    const std::uint64_t pinned = impl_->materialization.pinned_capacity_bytes;
    const std::uint64_t other  = pinned_other_bytes();
    return pinned > other ? pinned - other : 0;
}

const artifact::MaterializationPlan& LoadPlan::materialization() const {
    return impl_->materialization;
}

std::uint64_t LoadPlan::draft_device_bytes() const {
    return impl_->draft_materialization ? impl_->draft_materialization->device_capacity_bytes : 0;
}

const std::optional<VisionOverlayLayout>& LoadPlan::vision_overlay_layout() const {
    return impl_->vision_overlay;
}

const artifact::ParameterReference& LoadPlan::parameter(WeightId id) const {
    return impl_->pending.at(id.index).reference;
}

std::span<const WeightUse> LoadPlan::uses(WeightId id) const {
    return impl_->pending.at(id.index).uses;
}

std::size_t LoadPlan::weight_count() const { return impl_->pending.size(); }

std::vector<WeightGeometry> LoadPlan::stored_geometries(WeightId id) const {
    std::vector<WeightGeometry> out;
    if (id.index >= impl_->pending.size()) { return out; } // an unbound id (a model without that projection)
    const artifact::Directory& directory = impl_->materialization.source->directory();
    for (const auto& part : impl_->pending[id.index].reference.binding.parts) {
        const auto& tensor = directory.tensor(part.object);
        out.push_back(artifact::describe_tensor(tensor));
    }
    return out;
}

namespace {

// Both initial loading and retained-model adoption must select the same intervention.
AblateSidecarBinding bind_intervention(const LoadOptions& options, const TextConfig& text,
                                       const std::optional<LoraBinding>& adapter, const std::optional<LoraBinding>& always) {
    const auto layers = static_cast<std::uint32_t>(text.num_hidden_layers);
    const auto hidden = static_cast<std::uint32_t>(text.hidden_size);
    if (!options.dynamic_lora) { return bind_ablate(options.ablate, layers, hidden); }
    if (options.dynamic_lora_invariant) { require_invariant_lora(adapter.value(), always ? &*always : nullptr); }
    return bind_gate(options.ablate, layers, hidden);
}

BoundLoras<LoraBinding> bind_adapters(const LoadOptions& options, const TextConfig& text, bool shared_bank) {
    return bind_loras(options.lora, options.gated_lora, lora_parts(text), lora_module_key, [&](auto adapter) { return bind_lora(std::move(adapter), text, shared_bank); });
}

} // namespace

void adopt_options(Model& model, const LoadOptions& options) {
    if (!options.loop_adapter.empty() || model.loop_) {
        throw std::logic_error("a Model with a loop adapter is not kept between Engines");
    }
    model.ablate_.reset();
    BoundLoras<LoraBinding> bound = bind_adapters(options, model.config_.text, !model.shared_expert_banks().empty());
    model.lora_                   = std::move(bound.lora);
    model.always_lora_            = std::move(bound.always);
    if (!options.ablate.empty()) {
        model.ablate_ = bind_intervention(options, model.config_.text, model.lora_, model.always_lora_);
    }
    model.options_ = options;
}

LoadPlan plan_load(const artifact::Reader& reader, LoadOptions options) {
    auto out     = std::make_unique<LoadPlan::Impl>();
    out->options = options;
    out->config  = parse_config(reader.directory(), options);
    if (options.dspine()) {
        // The standalone drafter artifact beside the model (its layers and bridge; the token embedding and
        // head stay the model's).
        out->draft_reader = std::make_unique<artifact::Reader>(options.draft_model);
        out->config.draft = parse_dspine_config(out->draft_reader->directory(), out->config.text);
    }
    artifact::Binder binder(reader);
    out->resources = loading::bind_resources(binder, out->config);
    // The lossless route binds every Use A16Only; the design reference keeps the declared permissions.
    // --a16-activations binds every Use A16Only too: the artifact's 4- and 8-bit permissions go unused.
    loading::Bindings bindings(binder, (options.lossless && !options.reference) || options.a16_activations,
                               options.a8_dense && !options.lossless);
    const auto& text  = out->config.text;
    out->weights.text = loading::bind_text(bindings, text, options);
    // Offloaded experts are all or nothing: every text block binds the bank form, or none does.
    {
        std::size_t offloaded = 0;
        for (const auto& layer : out->weights.text.layers) {
            offloaded += std::holds_alternative<OffloadedMoeWeights>(layer.ffn) ? 1 : 0;
        }
        if (offloaded != 0 && offloaded != out->weights.text.layers.size()) {
            throw artifact::ArtifactError("Qwen3.5: every text MoE layer must store its experts as one bank, or none");
        }
        out->config.text.offloaded_experts = offloaded != 0;
        if (offloaded != 0) {
            // The embedding is pinned beside the banks (bind_text): a term of the RAM ledger.
            std::vector<artifact::ObjectHandle> objects;
            for (const auto& part : bindings.weights.at(out->weights.text.token_embedding.index).reference.binding.parts) {
                if (std::find(objects.begin(), objects.end(), part.object) == objects.end()) {
                    objects.push_back(part.object);
                }
            }
            for (const auto object : objects) {
                out->embedding_bytes += artifact::object_bytes(reader.directory().object(object));
            }
        }
    }
    if (out->config.vision) {
        out->weights.vision = loading::bind_vision(bindings, *out->config.vision, text, options);
    }
    if (out->config.mtp) {
        // LoadOptions::mtp_expert_pool: with offloaded experts, the drafter's routed experts pinned in RAM behind a pool
        // of device slots, 64 as measured best on the 122B (2026-10-27, MTP decode, ABBA: one request +4.6 %, 128
        // +3.9 %), at least top_k + 2. Two requests with distinct prompts (TensorFold review TF-01, ABBA 4 pairs): the
        // pool off measured 1.0037x median, worst 0.9971x, within the control's own spread (0.9956x).
        constexpr std::uint32_t kPoolSlots = 64;
        const auto* moe = std::get_if<MoeConfig>(&text.ffn);
        if (moe != nullptr && text.offloaded_experts && options.mtp_expert_pool && kPoolSlots < moe->num_experts) {
            out->config.mtp_expert_slots = std::min(moe->num_experts - 1,
                                                    std::max(kPoolSlots, moe->num_experts_per_tok + 2U));
        }
        const bool pooled = out->config.mtp_expert_slots > 0;
        out->weights.mtp  = loading::bind_mtp(bindings, text, out->weights.text,
                                              pooled ? artifact::Residency::HostPinned : artifact::Residency::Device);
        if (pooled) {
            // One expert's rows (the pool's slot) and the pinned bytes, a term of the RAM ledger.
            const auto& experts = std::get<MoeWeights>(out->weights.mtp->layer.ffn).experts;
            std::vector<artifact::ObjectHandle> objects;
            const auto row_bytes = [&](WeightId id) {
                const auto& tensor = reader.directory().tensor(bindings.at(id).reference.binding.parts.front().object);
                const auto g = weight_geometry(artifact::parse_format(tensor.format), artifact::parse_layout(tensor.layout),
                                               tensor.shape);
                if (g.layout != QuantLayout::RowSplit || g.high_bytes_per_row != 0) {
                    throw artifact::ArtifactError("the drafter pool needs the MTP drafter's "
                                                  "experts as row-split Q2/Q4/Q8 banks");
                }
                return g.code_bytes_per_row + g.scale_bytes_per_row;
            };
            for (const auto& expert : experts) {
                for (const WeightId id : {expert.gate, expert.up, expert.down}) {
                    for (const auto& part : bindings.at(id).reference.binding.parts) {
                        if (std::find(objects.begin(), objects.end(), part.object) == objects.end()) {
                            objects.push_back(part.object);
                        }
                    }
                }
            }
            out->config.mtp_expert_bytes = 2ULL * moe->moe_intermediate_size * row_bytes(experts.front().gate) +
                                           text.hidden_size * row_bytes(experts.front().down);
            for (const auto object : objects) {
                out->mtp_expert_pinned += artifact::object_bytes(reader.directory().object(object));
            }
        }
    }
    // A DSpine drafter's weights bind from its own artifact, after every main weight (below).
    if (out->config.draft && !out->draft_reader) {
        out->weights.draft =
            loading::bind_draft(bindings, *out->config.draft, text, out->weights.text,
                                std::string(options.speculative_component()));
    }
    if (options.proposal_enabled()) {
        const auto& proposal = reader.directory().component("text").proposal;
        if (!proposal) {
            throw artifact::ArtifactError("selected proposal head is absent from artifact");
        }
        out->weights.proposal = loading::bind_proposal(bindings, *proposal, text, options,
                                                       out->resources.public_token_count);
        if (out->config.draft && out->config.draft->dflash2) {
            const auto domain =
                proposal->indexed ? proposal->rows : out->resources.public_token_count;
            if (out->config.draft->dflash2->selector_top_k > domain) {
                throw artifact::ArtifactError(
                    "proposal domain is smaller than DFlash2 selector_top_k");
            }
        }
        if (out->weights.mtp) { out->weights.mtp->output_head = out->weights.proposal->head; }
        if (out->weights.draft) { out->weights.draft->output_head = out->weights.proposal->head; }
    }
    out->weights.text.output_head_use =
        bindings.use(out->weights.text.output_head, "text/final_hidden");
    if (out->weights.mtp) {
        out->weights.mtp->output_head_use =
            bindings.use(out->weights.mtp->output_head, "mtp/final_hidden");
    }
    if (out->weights.draft) {
        out->weights.draft->output_head_use =
            bindings.use(out->weights.draft->output_head,
                         std::string(options.speculative_component()) + "/final_hidden");
    }
    std::vector<loading::PendingWeight> draft_pending;
    if (out->draft_reader) {
        out->draft_first = bindings.weights.size();
        artifact::Binder draft_binder(*out->draft_reader);
        loading::Bindings draft(draft_binder, options.lossless && !options.reference, /*a8_only=*/false,
                                out->draft_first);
        out->weights.draft = loading::bind_draft(draft, *out->config.draft, text, out->weights.text, "dspine");
        out->weights.draft->output_head_use =
            bindings.use(out->weights.text.output_head, loading::dspine_head_input(reader.directory()));
        draft_pending              = std::move(draft.weights);
        out->draft_materialization = std::move(draft_binder).finish();
    }
    out->pending = std::move(bindings.weights);
    for (auto& weight : draft_pending) { out->pending.push_back(std::move(weight)); }
    // The overlay window borrows the evictable tail of the device weights, or with offloaded experts
    // expert frames (design D8), which needs no ladder.
    const bool ladder = options.overlay_vision() && !out->config.text.offloaded_experts;
    if (ladder) {
        for (auto& pending : out->pending) {
            const auto rank = overlay_evict_rank(pending.reference.name);
            if (rank == 0) { continue; }
            // --embedding-host keeps the token embedding in pinned host memory: nothing to evict.
            if (rank == kEvictRankEmbedding && options.embedding_host) { continue; }
            for (const auto& part : pending.reference.binding.parts) {
                binder.mark_device_evictable(part.object, rank);
            }
        }
    }
    out->materialization = std::move(binder).finish(ladder ? EvictableWeightPool::kChunkBytes : 1);
    if (options.overlay_vision()) {
        out->vision_overlay =
            compute_vision_overlay_layout(out->weights, out->pending, out->materialization);
    }
    if (!options.loop_adapter.empty()) {
        // The loop adapter (docs/looped-qwen.md): the layers above stay bound as stored; from here on the text
        // configuration's layers are the visits, each with its own KV or Gated DeltaNet state, and its low-rank
        // updates are a LoRA binding over the visits.
        const auto refused = [&](const std::string& why) {
            throw artifact::ArtifactError("loop adapter " + options.loop_adapter.string() + " is refused: " + why);
        };
        if (options.lossless || options.reference) { refused("the lossless and reference routes take no loop adapter"); }
        if (options.loop_prompt_split) { refused("--loop-prompt-split is implemented for Qwen4-35B-A3B only"); }
        // A --lora adapter and an ablation sidecar name the stored layers: bound against them before the visits replace
        // them, then spread over every visit of their layer (the adapter's modules merged with the loop's updates).
        BoundLoras<LoraBinding> user = bind_adapters(options, out->config.text, false);
        const auto stored_layers = static_cast<std::uint32_t>(out->config.text.num_hidden_layers);
        LoopAdapter adapter = read_loop_adapter(options.loop_adapter, out->config.text, options.loop_passes,
                                                     options.loop_default_passes, options.loop_cd_omega);
        apply_loop(out->config.text, adapter);
        // A drafter taps stored layers' outputs: with a looping core they leave the residual at their last visit.
        if (out->config.draft) {
            for (std::uint32_t& tap : out->config.draft->target_layer_ids) { tap = out->config.text.visit_of(tap); }
        }
        const LoopConfig& loop = *out->config.text.loop;
        out->lora              = bind_loop_lora(adapter, out->config.text);
        adapter.depth_lora     = bind_loop_depth_lora(adapter, out->config.text);
        if (options.dynamic_lora) {
            out->always_lora          = out->lora;
            adapter.always_depth_lora = adapter.depth_lora;
        }
        if (user.lora) {
            // Binding layer -> stored layer: the visits' (or, at one pass, the stored layers themselves) and the depth
            // variants'. Every visit and variant takes its layer's --lora modules, those the loop leaves unadapted too.
            std::vector<std::uint32_t> visit_layers(out->lora->layers.size());
            for (std::size_t v = 0; v < visit_layers.size(); ++v) {
                visit_layers[v] = loop.looping() ? loop.visits.at(v).layer : static_cast<std::uint32_t>(v);
            }
            std::vector<std::uint32_t> variant_layers;
            for (const LoopVariant& variant : loop.variants()) { variant_layers.push_back(variant.layer); }
            if (user.always) {
                out->always_lora          = merge_lora(*out->lora, *user.always, visit_layers);
                adapter.always_depth_lora = merge_lora(adapter.depth_lora, *user.always, variant_layers);
                adapter.always_user_lora  = std::move(user.always);
            }
            out->lora          = merge_lora(*out->lora, *user.lora, visit_layers);
            adapter.depth_lora = merge_lora(adapter.depth_lora, *user.lora, variant_layers);
            adapter.user_lora  = std::move(user.lora);
        }
        if (options.dynamic_lora && options.dynamic_lora_invariant) {
            require_invariant_lora(*out->lora, &*out->always_lora);
            require_invariant_lora(adapter.depth_lora, &adapter.always_depth_lora);
        }
        if (!options.ablate.empty()) {
            // A number cuts every pass of a looped layer, a list gives each pass its alpha (models/ablate/binding.h).
            std::vector<std::uint32_t> passes;
            if (loop.looping()) {
                passes.assign(stored_layers, 0U);
                for (const LoopVisit& visit : loop.visits) { ++passes.at(visit.layer); }
            }
            const auto hidden = static_cast<std::uint32_t>(out->config.text.hidden_size);
            out->ablate       = options.dynamic_lora ? bind_gate(options.ablate, stored_layers, hidden) : bind_ablate(options.ablate, stored_layers, hidden, passes);
        }
        out->loop = std::move(adapter);
    } else if (!options.lora.empty() || !options.gated_lora.empty()) {
        // The adapter adapts a dense model's text projections on every route (the lossless route in PEFT's FP32
        // arithmetic, lossless-route.md §2).
        const auto banked = [](const auto& layer) {
            const auto* mixture = std::get_if<OffloadedMoeWeights>(&layer.ffn);
            return mixture != nullptr && mixture->shared_expert.has_value();
        };
        BoundLoras<LoraBinding> bound = bind_adapters(options, out->config.text, std::ranges::any_of(out->weights.text.layers, banked));
        out->lora                     = std::move(bound.lora);
        out->always_lora              = std::move(bound.always);
        if ((options.lossless || options.reference) && (out->lora->moe || out->lora->experts || out->lora->tokens)) {
            throw artifact::ArtifactError("LoRA adapter " + out->lora->source.string() + " is refused: --lossless does not adapt the output head, the token embedding or a mixture's router, "
                                          "shared expert or routed experts");
        }
    }
    if (!options.ablate.empty() && options.loop_adapter.empty()) {
        out->ablate = bind_intervention(options, out->config.text, out->lora, out->always_lora);
    }
    out->info.name = reader.directory().metadata.value(
        "name", std::string(architecture_name(text.architecture)));
    out->info.metadata_json   = reader.directory().metadata.dump();
    out->info.provenance_json = reader.directory().provenance.dump();
    out->info.artifact_id     = reader.artifact_id();
    if (out->draft_reader) { out->info.draft_artifact_id = out->draft_reader->artifact_id(); }
    return LoadPlan(std::move(out));
}

namespace {

// The weights bound to their materialized (or plan-only) parents, and the offloaded layers' expert
// banks over them: what a Model holds beside its plan's configuration and resources.
struct BoundModel {
    std::vector<BoundWeight> bound;
    std::vector<runtime::expert_offload::ExpertBank> banks, shared_banks;
    std::vector<std::vector<float>> shared_multipliers;
    std::optional<runtime::expert_offload::ExpertStore> store;
};

BoundModel bind_model(const Config& config, const LoadOptions& options, const ModelWeights& weights,
                      std::vector<loading::PendingWeight>&& pending, const artifact::MaterializedArtifact& backing,
                      const artifact::Reader& reader, const artifact::MaterializedArtifact* draft_backing = nullptr,
                      std::size_t draft_first = 0) {
    // Streamed banks (the SSD tier, LoadOptions::stream_experts): their objects, before the pending
    // weights resolve.
    const bool streamed = config.text.offloaded_experts && options.stream_experts;
    std::vector<artifact::ObjectHandle> bank_objects, shared_objects;
    if (config.text.offloaded_experts) {
        for (const auto& layer : weights.text.layers) {
            const auto& w = std::get<OffloadedMoeWeights>(layer.ffn);
            if (streamed) {
                bank_objects.push_back(pending.at(w.experts.index).reference.binding.parts.front().object);
            }
            if (w.shared_expert) {
                shared_objects.push_back(pending.at(w.shared_expert->index).reference.binding.parts.front().object);
            }
        }
    }
    BoundModel out;
    if (draft_backing != nullptr) {
        // A DSpine drafter's weights (from draft_first on) resolve against its own artifact's parents.
        std::vector<loading::PendingWeight> drafter(
            std::make_move_iterator(pending.begin() + static_cast<std::ptrdiff_t>(draft_first)),
            std::make_move_iterator(pending.end()));
        pending.erase(pending.begin() + static_cast<std::ptrdiff_t>(draft_first), pending.end());
        out.bound = loading::resolve_weights(std::move(pending), backing);
        for (auto& weight : loading::resolve_weights(std::move(drafter), *draft_backing)) {
            out.bound.push_back(std::move(weight));
        }
    } else {
        out.bound = loading::resolve_weights(std::move(pending), backing);
    }
    // Offloaded MoE layers: the banks' planes and scalars. A pinned routed bank's multipliers (its scale
    // tail) are read in place; a streamed bank's records stay in the artifact and a shared expert's are in
    // device memory only, so their scale tails are read from the artifact into Model memory.
    std::vector<std::uint64_t> bank_strides;
    std::vector<std::vector<float>> multipliers;
    const auto read_scale_tail = [&](const artifact::ObjectHandle& object, const WeightView& view) {
        const auto& geometry = view.parts.front().parent->geometry;
        std::vector<float> words(geometry.scale_bytes / sizeof(float));
        reader.read_into(artifact::object_offset(reader.directory().object(object)) + geometry.scale_offset,
                         std::as_writable_bytes(std::span(words)));
        return words;
    };
    if (config.text.offloaded_experts) {
        const auto& moe = std::get<MoeConfig>(config.text.ffn);
        for (std::size_t i = 0; i < weights.text.layers.size(); ++i) {
            const auto& w      = std::get<OffloadedMoeWeights>(weights.text.layers[i].ffn);
            const auto& routed = out.bound.at(w.experts.index);
            try {
                if (streamed) {
                    std::vector<float> words = read_scale_tail(bank_objects[i], routed.view);
                    out.banks.push_back(runtime::expert_offload::a16_nvfp4_streamed_bank(
                        routed.view, words.data(), moe.num_experts, config.text.hidden_size,
                        moe.moe_intermediate_size, routed.name));
                    bank_strides.push_back(out.banks.back().planes.record_stride);
                    multipliers.push_back(std::move(words)); // the buffer moves: the planes' pointer holds
                } else {
                    out.banks.push_back(runtime::expert_offload::a16_nvfp4_bank(
                        routed.view, moe.num_experts, config.text.hidden_size,
                        moe.moe_intermediate_size, routed.name));
                }
                // A dense shared expert (an FP8 checkpoint's) binds as ordinary device projections.
                if (w.shared_expert) {
                    const auto& shared = out.bound.at(w.shared_expert->index);
                    std::vector<float> words = read_scale_tail(shared_objects[out.shared_banks.size()], shared.view);
                    out.shared_banks.push_back(runtime::expert_offload::a16_nvfp4_device_bank(
                        shared.view, words.data(), 1, config.text.hidden_size,
                        moe.shared_expert_intermediate_size, shared.name));
                    out.shared_multipliers.push_back(std::move(words));
                }
            } catch (const std::invalid_argument& error) {
                throw artifact::ArtifactError(error.what());
            }
        }
    }
    if (streamed) {
        out.store.emplace(backing.stream_source(), bank_objects, std::move(bank_strides),
                          std::get<MoeConfig>(config.text.ffn).num_experts, std::move(multipliers));
    }
    return out;
}

} // namespace

std::unique_ptr<Model> plan_model(LoadPlan&& plan) {
    if (!plan.impl_) { throw artifact::ArtifactError("load plan was already consumed"); }
    auto data = std::move(plan.impl_);
    if (data->config.text.offloaded_experts && !data->options.stream_experts) {
        throw std::logic_error("a plan-only model reads offloaded experts' scales from the artifact: plan the load "
                               "with stream_experts");
    }
    const artifact::Reader& reader = *data->materialization.source;
    auto backing = artifact::materialize_geometry(reader, std::move(data->materialization));
    std::optional<artifact::MaterializedArtifact> draft_backing;
    if (data->draft_reader) {
        draft_backing = artifact::materialize_geometry(*data->draft_reader, std::move(*data->draft_materialization));
    }
    BoundModel parts = bind_model(data->config, data->options, data->weights, std::move(data->pending), backing,
                                  reader, draft_backing ? &*draft_backing : nullptr, data->draft_first);
    auto model = std::unique_ptr<Model>(new Model(
        std::move(data->config), data->options, std::move(data->weights), std::move(parts.bound),
        std::move(data->resources), std::move(data->info), std::nullopt, std::move(backing), std::move(parts.banks),
        std::move(parts.shared_banks), std::move(parts.shared_multipliers), std::move(parts.store),
        runtime::expert_offload::CsfTables{}, std::move(data->lora), std::move(draft_backing)));
    model->ablate_ = std::move(data->ablate);
    model->loop_   = std::move(data->loop);
    model->always_lora_ = std::move(data->always_lora);
    return model;
}

std::unique_ptr<Model> materialize_model(LoadPlan&& plan, DeviceContext& device,
                                         const StartupObserver* observer) {
    if (!plan.impl_) { throw artifact::ArtifactError("load plan was already consumed"); }
    auto data = std::move(plan.impl_);
    std::unique_ptr<EvictableWeightPool> pool;
    const bool ladder = data->options.overlay_vision() && !data->config.text.offloaded_experts;
    if (ladder) {
        const auto& layout = *data->vision_overlay;
        if (layout.staging_bytes == 0) {
            throw std::logic_error("overlay vision requires a staged overlay window");
        }
        if (data->materialization.evictable_tail_bytes == 0) {
            throw std::logic_error("overlay vision requires an evictable weight ladder");
        }
        if (!EvictableWeightPool::supported(device.device)) {
            throw std::invalid_argument(
                "this device does not support virtual memory management, so "
                "--vision-offload on cannot be used; select off");
        }
        pool = std::make_unique<EvictableWeightPool>(EvictableWeightPool::Config{
            .arena_bytes          = data->materialization.device_capacity_bytes,
            .evictable_tail_bytes = data->materialization.evictable_tail_bytes,
            .overlay_bytes        = layout.staging_bytes,
            .device               = device.device});
    }
    const artifact::Reader& reader = *data->materialization.source;
    auto backing = artifact::materialize(reader, std::move(data->materialization), device, observer,
                                         std::move(pool));
    std::optional<VisionOverlayAssets> overlay;
    if (data->options.overlay_vision() && !ladder) {
        if (data->vision_overlay->staging_bytes == 0) {
            throw std::logic_error("overlay vision requires a staged overlay window");
        }
        const auto pinned = backing.pinned_bytes_range();
        if (pinned.empty()) { throw std::logic_error("overlay vision requires a pinned materialization"); }
        overlay = VisionOverlayAssets{.pool         = nullptr,
                                      .pinned_block = pinned.data(),
                                      .pinned_bytes = pinned.size(),
                                      .ladder_bytes = 0,
                                      .layout       = std::move(*data->vision_overlay)};
    } else if (data->options.overlay_vision()) {
        EvictableWeightPool* eviction = backing.eviction_pool();
        if (eviction == nullptr) {
            throw std::logic_error("overlay vision lost its evictable pool");
        }
        eviction->capture_tail_mirror(device.transfer_stream);
        const auto pinned = backing.pinned_bytes_range();
        if (pinned.empty()) {
            throw std::logic_error("overlay vision requires a pinned materialization");
        }
        overlay = VisionOverlayAssets{
            .pool         = eviction,
            .pinned_block = pinned.data(),
            .pinned_bytes = pinned.size(),
            .ladder_bytes = eviction->evictable_tail_bytes(),
            .layout       = std::move(*data->vision_overlay)};
    }
    // A DSpine drafter's weights, on the same device beside the model's.
    std::optional<artifact::MaterializedArtifact> draft_backing;
    if (data->draft_reader) {
        draft_backing =
            artifact::materialize(*data->draft_reader, std::move(*data->draft_materialization), device, observer);
    }
    BoundModel parts = bind_model(data->config, data->options, data->weights, std::move(data->pending), backing,
                                  reader, draft_backing ? &*draft_backing : nullptr, data->draft_first);
    // With LoadOptions::expert_csf the pinned routed banks' records become CSF records (runtime::expert_offload::
    // compress_banks): every reader takes their tables, so each host-to-device copy and CPU walk of a record reads ~5 %
    // fewer bytes.
    runtime::expert_offload::CsfTables csf_tables = data->options.expert_csf
                                                        ? runtime::expert_offload::compress_banks(parts.banks)
                                                        : runtime::expert_offload::CsfTables{};
    if (data->lora && data->lora->experts) { // the CPU expert engine's factors, which the Model's binding owns
        for (std::size_t layer = 0; layer < parts.banks.size(); ++layer) { parts.banks[layer].lora = data->lora->experts->host(layer); }
    }
    auto model = std::unique_ptr<Model>(new Model(
        std::move(data->config), data->options, std::move(data->weights), std::move(parts.bound),
        std::move(data->resources), std::move(data->info), std::move(overlay),
        std::move(backing), std::move(parts.banks), std::move(parts.shared_banks),
        std::move(parts.shared_multipliers), std::move(parts.store), std::move(csf_tables), std::move(data->lora),
        std::move(draft_backing)));
    model->ablate_ = std::move(data->ablate);
    model->loop_   = std::move(data->loop);
    model->always_lora_ = std::move(data->always_lora);
    return model;
}

std::unique_ptr<Model> load_model(const std::filesystem::path& path, LoadOptions options,
                                  DeviceContext& device, const StartupObserver* observer) {
    artifact::Reader reader(path);
    return materialize_model(plan_load(reader, options), device, observer);
}

} // namespace infernix::models::qwen3_5
