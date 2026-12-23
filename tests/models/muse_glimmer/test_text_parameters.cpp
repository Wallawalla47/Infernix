#include "models/muse_glimmer/text_parameters.h"

#include <algorithm>
#include <cstdint>
#include <iostream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>

namespace {

using namespace infernix::artifact;
namespace muse = infernix::models::muse_glimmer;

// The fixture describes every required released tensor, but stores no weight payloads.
// The literal dimensions/order below are the pinned checkpoint's independent text census.
constexpr std::uint64_t h = 6656;
constexpr std::uint64_t vocab = 202048;
constexpr std::uint64_t ff = 19968;
constexpr std::uint64_t expected_tensor_bytes = 55'709'561'856;
constexpr std::string_view layer0 = "text/layers/0/";

void require(bool condition, const char* reason) {
    if (!condition) { throw std::runtime_error(reason); }
}

struct Fixture {
    Directory directory;
    std::uint64_t extent = 0;
    std::uint64_t tensor_bytes = 0;

    ObjectHandle tensor(Shape shape) {
        const ObjectHandle id{directory.objects.size()};
        std::uint64_t bytes = 2;
        for (const auto dim : shape) { bytes *= dim; }
        const auto offset = extent;
        extent += bytes;
        tensor_bytes += bytes;
        directory.objects.emplace_back(
            TensorObject{std::to_string(id.index), std::move(shape), "bf16", "contiguous_le_v1", offset, bytes});
        return id;
    }

    void use(const std::string& parameter, const std::string& input) {
        if (!input.empty()) {
            directory.uses.emplace(std::pair{parameter, input},
                                   Use{parameter, input, ActivationPolicy::A16Only, {}});
        }
    }

    void whole(const std::string& name, Shape shape, const std::string& input = {}) {
        const auto o = tensor(std::move(shape));
        const auto count = std::get<TensorObject>(directory.objects[o.index]).bytes / 2;
        directory.bindings.emplace(name, Binding{true, {{o, 0, count}}, count});
        use(name, input);
    }

    void slice(const std::string& name, ObjectHandle parent, std::uint64_t first,
               std::uint64_t last, const std::string& input) {
        directory.bindings.emplace(name, Binding{false, {{parent, first * h, last * h}}, (last - first) * h});
        use(name, input);
    }

    Fixture() {
        auto& component = directory.components["text"];
        whole("text/token_embedding", {vocab, h});
        whole("text/final_norm", {h});
        whole("text/output_head", {vocab, h}, "text/final_hidden");
        for (int i = 0; i < 52; ++i) {
            const auto p = "text/layers/" + std::to_string(i) + "/";
            whole(p + "attention_norm", {h});
            whole(p + "post_attention_norm", {h});
            whole(p + "mlp_norm", {h});
            whole(p + "post_mlp_norm", {h});
            const auto qkvg = tensor({8704, h});
            slice(p + "attention/query", qkvg, 0, 4096, p + "attention_input");
            slice(p + "attention/key", qkvg, 4096, 4352, p + "attention_input");
            slice(p + "attention/value", qkvg, 4352, 4608, p + "attention_input");
            slice(p + "attention/gate", qkvg, 4608, 8704, p + "attention_input");
            whole(p + "attention/output", {h, 4096}, p + "attention_context");
            const auto gate_up = tensor({39936, h});
            slice(p + "mlp/gate", gate_up, 0, ff, p + "mlp_input");
            slice(p + "mlp/up", gate_up, ff, 39936, p + "mlp_input");
            whole(p + "mlp/down", {h, ff}, p + "mlp_activated");
        }
        for (const auto role : {"tokenizer.json", "tokenizer_config.json", "chat_template.jinja",
                                "generation_config.json"}) {
            const ObjectHandle o{directory.objects.size()};
            directory.objects.emplace_back(ResourceObject{role, "raw_bytes_v1", extent++, 1});
            component.resources.emplace(role, o);
        }
    }
};

template <class Mutate>
void rejects(const Directory& good, Mutate mutate, std::string_view expected, bool nvfp4 = false) {
    using muse::WeightPrecision;
    auto copy = good;
    mutate(copy);
    try {
        (void)muse::inspect_text_parameters(copy, nvfp4 ? WeightPrecision::Nvfp4ModelOpt : WeightPrecision::Q8G128);
    } catch (const ArtifactError& error) {
        require(std::string_view(error.what()).find(expected) != std::string_view::npos,
                "Muse directory rejected for a different reason");
        return;
    }
    throw std::runtime_error("invalid Muse directory was accepted");
}

// The 8-bit text: every matrix but the embedding in Q8_G128_FP16, and 8-bit activations permitted.
Directory eight_bit(Directory d) {
    const auto embedding = d.bindings.at("text/token_embedding").parts.front().object;
    std::uint64_t extent = 0;
    for (std::size_t i = 0; i < d.objects.size(); ++i) {
        extent = (extent + 255) / 256 * 256;
        if (auto* tensor = std::get_if<TensorObject>(&d.objects[i])) {
            if (tensor->shape.size() == 2 && i != embedding.index) {
                tensor->format = "q8_g128_fp16";
                tensor->layout = "row_split_k128_v1";
                tensor->bytes  = tensor->shape[0] * (tensor->shape[1] + tensor->shape[1] / 128 * 2); // codes, then FP16 scales
            }
            tensor->offset = extent;
            extent += tensor->bytes;
        } else {
            auto& resource  = std::get<ResourceObject>(d.objects[i]);
            resource.offset = extent;
            extent += resource.bytes;
        }
    }
    for (auto& [key, use] : d.uses) { use.activation_policy = ActivationPolicy::AllowA8; }
    return d;
}

void test_metadata() {
    const Fixture fixture;
    const auto d = eight_bit(fixture.directory);
    require(fixture.tensor_bytes == expected_tensor_bytes, "pinned text tensor byte census");
    require(d.bindings.size() == 627 && d.uses.size() == 417 && d.objects.size() == 423,
            "exact standalone text directory census");
    const auto w = muse::inspect_text_parameters(d, muse::WeightPrecision::Q8G128);
    require(w.token_embedding.shape == Shape{vocab, h} && w.output_head.shape == Shape{vocab, h},
            "untied embedding and head logical shape");
    require(w.token_embedding.binding.parts.front().object != w.output_head.binding.parts.front().object,
            "untied embedding and head storage");
    const auto& l = w.layers[51];
    require(l.attention_gate.shape == Shape{4096, h} &&
                l.attention_gate.binding.parts.front().object == l.query.binding.parts.front().object &&
                l.attention_gate.binding.parts.front().begin == 4608 * h &&
                l.attention_gate.binding.parts.front().end == 8704 * h,
            "Q/K/V/gate parent order and last-layer row extent");
    require(l.mlp_up.shape == Shape{ff, h} && l.mlp_up.binding.parts.front().begin == ff * h &&
                l.mlp_up.binding.parts.front().object == l.mlp_gate.binding.parts.front().object,
            "gate/up parent order and extent");
    require(l.mlp_down.shape == Shape{h, ff} && l.attention_output.shape == Shape{h, 4096},
            "separate down/output matrix shape");
    const auto p = std::string(layer0);
    rejects(d, [&](Directory& x) { x.bindings.erase(p + "mlp/down"); }, "missing Muse Glimmer parameter");
    rejects(d, [&](Directory& x) {
        std::swap(x.bindings.at(p + "attention/key"), x.bindings.at(p + "attention/value"));
    }, "flattened row coverage");
    rejects(d, [&](Directory& x) {
        x.bindings.at(p + "mlp/up").parts.front().object =
            x.bindings.at("text/layers/1/mlp/up").parts.front().object;
    }, "wrong parent");
    rejects(d, [&](Directory& x) {
        auto& o = std::get<TensorObject>(x.objects.at(x.bindings.at(p + "attention/query").parts.front().object.index));
        o.shape = {6656, 8704}; // same element count; wrong physical order
    }, "parent shape");
    rejects(d, [&](Directory& x) {
        auto& o = std::get<TensorObject>(x.objects.at(x.bindings.at("text/final_norm").parts.front().object.index));
        o.format = "fp32";
    }, "contiguous_le_v1 bf16");
    rejects(d, [&](Directory& x) {
        auto& o = std::get<TensorObject>(x.objects.at(x.bindings.at(p + "mlp/down").parts.front().object.index));
        o.format = "q8_g32_fp16";
    }, "row_split_k128_v1 q8_g128_fp16");
    rejects(d, [&](Directory& x) {
        auto& o = std::get<TensorObject>(x.objects.at(x.bindings.at("text/final_norm").parts.front().object.index));
        o.bytes -= 2;
    }, "encoded size");
    rejects(d, [&](Directory& x) {
        x.bindings.at("text/output_head") = x.bindings.at("text/token_embedding");
    }, "aliases");
    rejects(d, [&](Directory& x) {
        x.uses.at({p + "attention/query", p + "attention_input"}).activation_policy = ActivationPolicy::A16Only;
    }, "AllowA8");
    rejects(d, [&](Directory& x) {
        auto& r = x.components.at("text").resources;
        r.at("tokenizer_config.json") = r.at("tokenizer.json");
    }, "aliases");
    rejects(d, [&](Directory& x) {
        x.bindings.emplace("text/extra", x.bindings.at("text/final_norm"));
    }, "unexpected bindings");
    rejects(d, [&](Directory& x) { x.components.emplace("mtp", Component{}); }, "at most a vision and a dflash2 one");
}

void test_nvfp4_metadata() {
    using infernix::QType;
    using infernix::QuantLayout;
    auto d = Fixture{}.directory;
    const auto embedding = d.bindings.at("text/token_embedding").parts.front().object;
    const auto head = d.bindings.at("text/output_head").parts.front().object;
    std::uint64_t extent = 0;
    for (std::size_t i = 0; i < d.objects.size(); ++i) {
        if (auto* tensor = std::get_if<TensorObject>(&d.objects[i])) {
            if (tensor->shape.size() == 2) {
                const bool rg16 = i == embedding.index || i == head.index;
                tensor->format = "nvfp4_mul";
                tensor->layout = rg16 ? "nvfp4_rg16_v1" : "block_scale_k16_m128x4_v1";
                tensor->bytes = infernix::weight_geometry(QType::NVFP4_MUL,
                    rg16 ? QuantLayout::Rg16 : QuantLayout::BlockScaleK16M128x4, tensor->shape).bytes;
            }
            extent = (extent + 255) / 256 * 256;
            tensor->offset = extent;
            extent += tensor->bytes;
        } else {
            auto& resource = std::get<ResourceObject>(d.objects[i]);
            resource.offset = extent;
            extent += resource.bytes;
        }
    }
    for (auto& [key, use] : d.uses) {
        if (!key.second.ends_with("/mlp_input") && !key.second.ends_with("/mlp_activated")) { continue; }
        use.activation_policy = ActivationPolicy::AllowA4;
        const ObjectHandle scalar{d.objects.size()};
        extent = (extent + 255) / 256 * 256;
        d.objects.emplace_back(TensorObject{std::to_string(scalar.index), {}, "fp32", "contiguous_le_v1", extent, 4});
        extent += 4;
        use.auxiliaries.emplace("activation_input_scale", Binding{true, {{scalar, 0, 1}}, 1});
    }
    require(d.objects.size() == 423 + 3 * 52, "NVFP4 has one distinct activation scalar per calibrated Use");
    const auto w = muse::inspect_text_parameters(d, muse::WeightPrecision::Nvfp4ModelOpt);
    require(w.token_embedding.binding.parts.front().object == embedding &&
            w.output_head.binding.parts.front().object == head,
            "RG16 embedding and head preserve separate objects");
    require(w.layers.back().mlp_gate.binding.parts.front().object == w.layers.back().mlp_up.binding.parts.front().object,
            "NVFP4 gate/up share a complete packed parent");
    const auto p = std::string(layer0);
    const auto gate = std::pair{p + "mlp/gate", p + "mlp_input"};
    const auto up = std::pair{p + "mlp/up", p + "mlp_input"};
    rejects(d, [&](Directory& x) {
        x.uses.at(gate).auxiliaries.clear();
    }, "calibrated static W4A4", true);
    rejects(d, [&](Directory& x) {
        x.uses.at(gate).activation_policy = ActivationPolicy::A16Only;
    }, "calibrated static W4A4", true);
    rejects(d, [&](Directory& x) {
        auto& aux = x.uses.at(gate).auxiliaries.at("activation_input_scale");
        aux.whole_object = false;
    }, "standalone FP32 scalar", true);
    rejects(d, [&](Directory& x) {
        const auto& aux = x.uses.at(gate).auxiliaries.at("activation_input_scale");
        std::get<TensorObject>(x.objects.at(aux.parts.front().object.index)).shape = {1};
    }, "invalid activation_input_scale", true);
    rejects(d, [&](Directory& x) {
        x.uses.at(up).auxiliaries = x.uses.at(gate).auxiliaries;
    }, "aliases", true);
    rejects(d, [&](Directory& x) {
        x.uses.at({p + "attention/query", p + "attention_input"}).auxiliaries = x.uses.at(gate).auxiliaries;
    }, "A16Only", true);
    rejects(d, [&](Directory& x) {
        std::get<TensorObject>(x.objects.at(head.index)).layout = "block_scale_k16_m128x4_v1";
    }, "nvfp4_rg16_v1", true);
    rejects(d, [&](Directory& x) {
        const auto o = x.bindings.at(p + "mlp/down").parts.front().object;
        std::get<TensorObject>(x.objects.at(o.index)).layout = "nvfp4_rg16_v1";
    }, "block_scale_k16_m128x4_v1", true);
}

} // namespace

int main(int argc, char** argv) {
    try {
        test_metadata();
        test_nvfp4_metadata();
        if (argc == 2) {
            const Reader reader(argv[1]);
            Binder binder(reader);
            const auto config = muse::parse_text_config(reader.directory());
            const bool nvfp4 = config.weight_precision == muse::WeightPrecision::Nvfp4ModelOpt;
            (void)muse::bind_text(binder);
            const auto plan = std::move(binder).finish();

            const auto& resources = reader.directory().component("text").resources;
            require(resources.size() == 4 && plan.host_objects.size() == resources.size(),
                    "materialization must retain exactly the four frontend resources");
            std::uint64_t retained = 0;
            for (const auto& [role, handle] : resources) {
                const auto& resource = std::get<ResourceObject>(reader.directory().object(handle));
                const auto found = std::ranges::find(plan.host_objects, handle, &HostPlacement::object);
                require(found != plan.host_objects.end() && found->data.size() == resource.bytes,
                        "frontend resource is missing or truncated in the host plan");
                retained += resource.bytes;
            }
            const auto calibration_bytes = nvfp4 ? 3 * 52 * sizeof(float) : 0;
            require(plan.device_objects.size() == 419 && plan.prior_read_bytes == retained + calibration_bytes,
                    "materialization plan reads only frontend bytes and NVFP4 calibration words");
        } else {
            require(argc == 1, "usage: infernix_muse_glimmer_text_parameters_test [artifact]");
        }
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}