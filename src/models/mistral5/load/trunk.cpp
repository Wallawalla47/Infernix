#include "models/mistral5/load/trunk.h"

#include "artifact/views.h"
#include "core/temporary_switches.h"
#include "infernix/ops/vision_rope.h"
#include "models/lora_pair.h"
#include "ops/offloaded_sparse_moe/cpu/mxfp4_expert.h"
#include "runtime/expert_offload/expert_bank.h"

#include <algorithm>
#include <chrono>
#include <stdexcept>

namespace infernix::models::mistral5 {
namespace {

constexpr std::size_t kReluWords = 65536;

artifact::ObjectHandle expert_bank(artifact::Binder& binder, const Block& block, bool mx, bool a4, bool stream) {
    const auto a = "text/blocks/" + std::to_string(block.index) + "/moe/";
    const auto location = stream ? artifact::Residency::Streamed : artifact::Residency::HostPinned;
    const auto ref = binder.parameter(a + "experts", {512, 768, 4096}, location, QType::MXFP4_E2M1_G32_E8M0);
    const auto& use = binder.use(ref.name, a + "latent_input");
    const bool permits_a4 = use.activation_policy == artifact::ActivationPolicy::AllowA4;
    if (a4 && !permits_a4) {
        throw artifact::ArtifactError(a + "MXFP4 expert inputs require an AllowA4 use");
    }
    if (mx && !permits_a4 && use.activation_policy != artifact::ActivationPolicy::AllowA8) {
        throw artifact::ArtifactError(a + "MXFP8 expert inputs require an AllowA8 or AllowA4 use");
    }
    const auto& part = ref.binding.parts.front();
    const auto& g = binder.reader().geometry(part.object);
    if (!use.activation_policy || ref.binding.parts.size() != 1 || part.begin || part.end != g.elements ||
        g.layout != QuantLayout::Mxfp4ExpertRg16 || g.shape != ref.shape) {
        throw artifact::ArtifactError(a + "expected one complete MXFP4 bank");
    }
    return part.object;
}

} // namespace

std::size_t TrunkPlan::constant_bytes() const {
    return constants.size() * sizeof(GdpConstants) + kReluWords * sizeof(std::uint16_t) +
           (vision ? sizeof(ops::VisionRopeTable) : 0);
}

std::size_t TrunkPlan::device_bytes() const {
    return direct.device_capacity_bytes + converted.bytes + packed_bytes + constant_bytes() + split_head_bytes + lora_bytes() + cut_bytes();
}

TrunkPlan plan_trunk(const artifact::Reader& reader, WeightSet set, TrunkOptions options) {
    const auto& [lossless, reference, a8, a4_prompt, vision, stream_experts, draft, indexed, screen,
                 split, lora_path, ablate_path, gated_lora_path] = options;
    if (a4_prompt && (lossless || a8)) { throw std::invalid_argument("invalid Mistral 5 A4 combination"); }
    if (a8 && lossless) { throw std::invalid_argument("native A8 and lossless execution are exclusive"); }
    if (set == WeightSet::Automatic) { throw std::invalid_argument("Mistral 5 weight set must be resolved"); }
    if ((lossless && ((!reference && set != WeightSet::Exact) || draft)) || (reference && !lossless)) {
        throw std::invalid_argument("invalid Mistral 5 exact arithmetic configuration");
    }
    artifact::Binder binder(reader);
    TrunkPlan plan;
    plan.lossless = lossless;
    plan.exact = set == WeightSet::Exact;
    plan.stream_experts = stream_experts;
    plan.mxfp8_inputs = a8 || reference.has_value();
    plan.mxfp8_experts = a8 || reference == Mistral5ReferenceExperts::Mxfp8;
    // The routed experts' down matrices by hidden unit, which the exact 16-bit and BF16 routes read. The SSD tier reads its
    // records as the artifact stores them.
    plan.tall_experts = !lossless && !reference && !a8 && !a4_prompt && !stream_experts;
    auto& cfg = plan.config;
    cfg = parse_text_config(reader.directory().components.at("text").config);
    if (cfg.hidden != 3072 || cfg.blocks.empty() || cfg.dense_intermediate != 12288 ||
        cfg.gdp.qk_heads != 24 || cfg.gdp.v_heads != 24 || cfg.gdp.qk_head_dim != 128 ||
        cfg.gdp.v_head_dim != 64 || cfg.gdp.householder != 3 || cfg.gdp.conv_kernel != 4 ||
        cfg.mqa.heads != 16 || cfg.mqa.head_dim != 256 || cfg.mqa.topk != 2048 ||
        cfg.mqa.index_heads != 4 || cfg.mqa.index_head_dim != 128 || cfg.mqa.index_norm_eps != 1e-6F) {
        throw artifact::ArtifactError("unsupported Mistral 5 trunk geometry");
    }
    plan.embedding = binder.parameter("text/token_embedding", {cfg.vocab_size, cfg.hidden},
                                       artifact::Residency::HostPinned, QType::BF16);
    plan.readout = bind_readout(binder);
    plan.constants.reserve(cfg.blocks_of(Mixer::Gdp));
    for (const auto& block : cfg.blocks) {
        auto& layer = plan.layers.emplace_back();
        layer.wide = bind_wide_block(binder, block, cfg);
        if (block.mixer == Mixer::Gdp) {
            layer.mixer = bind_gdp(binder, plan.converted, block.index, set, cfg.norm_eps,
                                   plan.constants.emplace_back());
        } else {
            layer.mixer = bind_sparse_mqa(binder, plan.converted, block.index, set, plan.mxfp8_inputs);
        }
        if (block.ffn != Ffn::None) {
            layer.ffn = bind_ffn(binder, plan.converted, block, set, cfg.relu2_clamp, plan.mxfp8_inputs);
        }
        if (block.ffn == Ffn::Moe) {
            layer.latent = bind_latent(binder, plan.converted, block.index, set, cfg);
            layer.bank = expert_bank(binder, block, plan.mxfp8_experts, a4_prompt, stream_experts);
        }
    }
    if (draft) {
        if (!reader.directory().components.contains("mtp")) {
            throw artifact::ArtifactError("Mistral 5 --spec mtp requires an artifact with the mtp component");
        }
        plan.draft = bind_draft(binder, plan.converted, cfg, indexed, screen);
    }
    if (vision) {
        if (lossless) { throw std::invalid_argument("Mistral 5 exact arithmetic takes text only"); }
        plan.vision = bind_vision(binder, cfg, *vision != VisionOffload::Off);
    }
    BoundLoras<LoraBinding> bound = bind_loras(lora_path, gated_lora_path, lora_parts(lossless), [&cfg](const std::string& module) { return lora_key(cfg, module); },
                                               [&](auto adapter) { return bind_lora(cfg, plan.layers, std::move(adapter), lossless); });
    if (bound.lora) { plan.lora = std::move(*bound.lora); }
    if (bound.always) { plan.always_lora = std::move(*bound.always); }
    // Behind the adapters: one that changes the head keeps the row-split form, whose sums its terms join.
    const bool by_bits = split && !lossless && set == WeightSet::Dense8 && !plan.lora.tokens && !plan.always_lora.tokens;
    plan.head = projection(binder, by_bits ? plan.head_source : plan.converted, {{"text/output_head", cfg.vocab_size}}, cfg.hidden, "text/final_hidden",
                           set == WeightSet::Dense8 ? ProjectionForm::Q8 : ProjectionForm::Stored);
    if (by_bits) { plan.split_head_bytes = ops::split_head_bytes(static_cast<std::int32_t>(cfg.vocab_size), static_cast<std::int32_t>(cfg.hidden)); }
    if (!gated_lora_path.empty()) {
        if (lossless) { throw std::invalid_argument("Nano conditional LoRA requires native execution"); }
        plan.ablate = bind_gate(ablate_path, static_cast<std::uint32_t>(cfg.blocks.size()), cfg.hidden);
    } else if (!ablate_path.empty()) {
        if (lossless) { throw std::invalid_argument("Mistral 5 ablation requires native execution"); }
        plan.ablate = bind_ablate(ablate_path, static_cast<std::uint32_t>(cfg.blocks.size()), cfg.hidden);
        for (const auto& block : cfg.blocks) {
            if (block.ffn == Ffn::None &&
                plan.ablate->sidecar.lane_cut(block.index, AblateParameters::Lane::Mlp)) {
                throw std::invalid_argument("Mistral 5 ablation targets an absent FFN at block " +
                                            std::to_string(block.index));
            }
        }
    }
    // Lossless 12-bit rows for the GDP input matrices and the head.
    // Their readers take both forms. The stored rows leave the device
    // before the KV pages and expert frames are allocated.
    const auto pack = !lossless && set != WeightSet::Dense8
                          ? temporary_switches::integer("INFERNIX_TMP_MISTRAL5_P12", 2, 0, 2) : 0;
    const auto add_packed = [&](artifact::ObjectHandle object) {
        // A direct reader (e.g. a norm bound to a slice of the same parent)
        // still needs the original. Leave shared matrices in their stored form.
        if (binder.device_shared(object)) { return; }
        if (std::ranges::find(plan.packed_objects, object) != plan.packed_objects.end()) { return; }
        binder.mark_device_transient(object);
        plan.packed_objects.push_back(object);
        plan.packed_bytes += packed_estimate(reader.geometry(object));
    };
    for (const auto& layer : plan.layers) {
        const auto* gdp = std::get_if<GdpBinding>(&layer.mixer);
        if (pack && gdp) { add_packed(gdp->input); }
        // The exact set holds the checkpoint-scaled matrices as BF16
        // too. Its largest ones are packed alike.
        if (pack && set == WeightSet::Exact) {
            if (const auto* mqa = std::get_if<SparseMqaBinding>(&layer.mixer)) { add_packed(mqa->qkv); }
            if (layer.ffn) {
                add_packed(layer.ffn->up);
                add_packed(layer.ffn->down);
            }
        }
    }
    if (pack == 2) { add_packed(plan.head); }
    // One shared expert holds 23 times the escapes the others do.
    if (pack && set == WeightSet::Exact) { plan.packed_bytes += 32ULL << 20; }
    plan.direct = std::move(binder).finish();
    if (draft) {
        std::vector<bool> selected(plan.direct.object_count);
        for (const auto& [name, binding] : reader.directory().bindings) {
            if (!name.starts_with("mtp/") && !(indexed && name.starts_with("proposal/")) &&
                name != "screen/proposal_head") { continue; }
            for (const auto& part : binding.parts) { selected.at(part.object.index) = true; }
        }
        for (const auto& item : plan.direct.device_objects) {
            if (selected.at(item.object.index)) { plan.draft_weight_bytes += item.bytes; }
        }
    }
    plan.direct.later_pinned_bytes += 2 * std::max(plan.converted.slot_bytes, plan.head_source.slot_bytes); // one load after the other
    return plan;
}

TextTrunk load_trunk(const artifact::Reader& reader, TrunkPlan&& plan, DeviceContext* device, std::stop_token stop) {
    if (plan.direct.source != &reader) { throw std::invalid_argument("trunk plan belongs to a different reader"); }
    if (stop.stop_requested()) { throw std::runtime_error("trunk load cancelled"); }
    TextTrunk trunk;
    trunk.lossless = plan.lossless;
    trunk.exact = plan.exact;
    trunk.bf16_logits = plan.bf16_logits;
    trunk.config = std::move(plan.config);
    trunk.draft_weight_bytes = plan.draft_weight_bytes;
    trunk.backing = device ? artifact::materialize(reader, std::move(plan.direct), *device)
                           : artifact::materialize_geometry(reader, std::move(plan.direct));
    const auto start = std::chrono::steady_clock::now();
    trunk.converted = load_matrices(reader, plan.converted, device, stop);
    if (device && !plan.converted.matrices.empty()) {
        trunk.conversion_seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
    }
    if (device) { trunk.packed = pack_bf16_objects(trunk.backing, plan.packed_objects, {}, *device); }
    for (const auto object : plan.packed_objects) {
        const auto& stored = trunk.backing.device_parent(object);
        WeightParent parent;
        if (device) {
            parent = *trunk.packed.replaced.at(&stored);
        } else {
            // Geometry only. The addresses are never read.
            const auto& g = stored.geometry;
            parent.geometry = bf16_p12_geometry(g.shape[0], g.shape[1], g.elements / 1024);
            parent.data = stored.data;
            parent.device = stored.device;
        }
        trunk.converted.parents.emplace(object.index, parent);
    }
    if (device && !plan.packed_objects.empty()) {
        if (trunk.packed.storage.bytes > plan.packed_bytes) {
            throw artifact::ArtifactError("packed matrices exceed their planned device bytes");
        }
        trunk.packed.replaced.clear();
        trunk.backing.release_transient();
    }
    const auto constants_size = plan.constants.size() * sizeof(GdpConstants);
    if (device) {
        trunk.constants = DeviceBuffer(plan.constant_bytes());
        if (constants_size) { trunk.constants.copy_from_host(plan.constants.data(), constants_size); }
        std::vector<std::uint16_t> table(kReluWords);
        ops::offloaded_moe::mxfp4_relu2_table(trunk.config.relu2_clamp, table.data());
        trunk.constants.copy_from_host(table.data(), table.size() * sizeof(table[0]), constants_size);
    } else {
        trunk.reservation = std::make_unique<AddressReservation>(plan.constant_bytes());
    }
    auto* base = device ? static_cast<std::byte*>(trunk.constants.p) : trunk.reservation->data();
    trunk.expert_activation = reinterpret_cast<const std::uint16_t*>(base + constants_size);
    if (plan.vision) {
        const auto offset = constants_size + kReluWords * sizeof(std::uint16_t);
        trunk.vision = load_vision(*plan.vision, trunk.backing);
        trunk.vision_rope = Tensor(base + offset, DType::FP32, {2, 64, ops::kVisionRopeExtent});
        if (device) {
            const auto freqs = ops::prepare_vision_rope();
            trunk.constants.copy_from_host(freqs.data(), sizeof(freqs), offset);
        }
    }
    trunk.embedding = device_native_weight(artifact::bind_view(plan.embedding, trunk.backing));
    if (plan.split_head_bytes) {
        const auto rows = load_matrices(reader, plan.head_source, device, stop);
        trunk.head = projection_weight(plan.head, trunk.backing, rows);
        const void* stored = trunk.head.qdata; // a geometry's
        if (device) {
            if (!ops::split_head_supported(trunk.head)) { throw std::logic_error("Mistral 5 output head has no form by bits"); }
            trunk.split_storage = DeviceBuffer(plan.split_head_bytes);
            ops::split_head_pack(trunk.head, trunk.split_storage.p, nullptr);
            stored = trunk.split_storage.p;
            trunk.head.qdata = trunk.head.scales = trunk.head.payload = nullptr; // `rows` ends here
        }
        trunk.split_head = ops::split_head(stored, trunk.head.n, trunk.head.k);
    } else {
        trunk.head = projection_weight(plan.head, trunk.backing, trunk.converted);
    }
    trunk.readout = wide_read(plan.readout, trunk.backing);
    if (plan.draft) { trunk.draft = draft_operands(*plan.draft, trunk.backing, trunk.converted); }
    std::size_t i = 0;
    std::vector<artifact::ObjectHandle> banks;
    std::vector<std::uint64_t> strides;
    trunk.lora = prepare_lora(plan.lora, plan.layers.size(), device != nullptr);
    trunk.always_lora = prepare_lora(plan.always_lora, plan.layers.size(), device != nullptr);
    for (LoraLayer& layer : trunk.always_lora.layers) { layer.always_only = true; }
    trunk.dynamic_lora = plan.ablate && plan.ablate->gate_only();
    if (device && plan.ablate) {
        trunk.ablate = prepare_ablate(&*plan.ablate, static_cast<std::uint32_t>(plan.layers.size()), trunk.config.hidden);
        trunk.gate = std::move(plan.ablate->sidecar.gate);
    }
    for (const auto& binding : plan.layers) {
        const auto* adapter = trunk.lora.layers.empty() ? nullptr : &trunk.lora.layers[trunk.layers.size()];
        auto& layer = trunk.layers.emplace_back();
        layer.wide = wide_block(binding.wide, trunk.backing);
        if (const auto* g = std::get_if<GdpBinding>(&binding.mixer)) {
            layer.mixer = gdp_operands(*g, trunk.backing, trunk.converted,
                                       reinterpret_cast<GdpConstants*>(base) + i++);
        } else {
            layer.mixer = sparse_mqa_operands(std::get<SparseMqaBinding>(binding.mixer), trunk.backing, trunk.converted);
        }
        std::visit([&](auto& p) {
            p.lossless = trunk.lossless;
            p.lora = adapter;
        }, layer.mixer);
        if (auto* sparse = std::get_if<SparseMqaOperands>(&layer.mixer)) {
            sparse->mxfp8_inputs = plan.mxfp8_inputs;
        }
        if (binding.ffn) {
            layer.ffn = ffn_operands(*binding.ffn, trunk.backing, trunk.converted);
            layer.ffn->lossless = trunk.lossless;
            layer.ffn->lora = adapter;
            trunk.prompt_tiles |= layer.ffn->up.qtype == QType::Q8_G32_FP16;
            layer.ffn->mxfp8_inputs = plan.mxfp8_inputs;
        }
        if (binding.latent) {
            layer.latent = latent_operands(*binding.latent, trunk.backing, trunk.converted);
            layer.latent->lossless = trunk.lossless;
            layer.latent->lora = adapter;
            layer.mxfp8_experts = plan.mxfp8_experts;
            if (plan.stream_experts) {
                // MXFP4 carries all exponents in the record itself.
                const auto& parent = trunk.backing.streamed_parent(*binding.bank);
                layer.bank = expert_bank_layout(parent.geometry, nullptr);
                banks.push_back(*binding.bank);
                strides.push_back(layer.bank->record_stride);
            } else {
                layer.bank = expert_bank_planes(trunk.backing.pinned_parent(*binding.bank));
            }
        }
    }
    if (device && plan.tall_experts) {
        const auto began = std::chrono::steady_clock::now();
        std::vector<ExpertBankPlanes*> raised;
        for (auto& layer : trunk.layers) {
            if (layer.bank) { raised.push_back(&*layer.bank); }
        }
        trunk.expert_refs   = runtime::expert_offload::raise_down_matrices(raised);
        trunk.raise_seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - began).count();
    }
    if (plan.stream_experts) {
        namespace eo = runtime::expert_offload;
        trunk.expert_store.emplace(trunk.backing.stream_source(), banks, std::move(strides), 512,
                                   std::vector<std::vector<float>>(banks.size()));
        if (!plan.expert_stripe.empty()) {
            const auto stripe = eo::read_expert_stripe(plan.expert_stripe);
            trunk.expert_store = eo::with_stripe(*trunk.expert_store, stripe, reader.artifact_id());
        }
    }
    if (stop.stop_requested()) { throw std::runtime_error("trunk load cancelled"); }
    return trunk;
}

} // namespace infernix::models::mistral5
