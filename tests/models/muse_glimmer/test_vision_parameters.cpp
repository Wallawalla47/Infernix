#include "models/muse_glimmer/vision/tower_bindings.h"

#include "artifact/formats.h"
#include "core/weight_view.h"

#include <cstdlib>
#include <iostream>
#include <stdexcept>
#include <string>
#include <utility>

namespace {

using namespace infernix;
using namespace infernix::artifact;
namespace v = infernix::models::muse_glimmer::vision;

constexpr std::string_view revision = "10be8b0abc62ea899ac715f7d9ad29517b203604";
constexpr auto bf = QType::BF16, mx = QType::FP8_E4M3FN_G32_E8M0, fp4 = QType::NVFP4_MUL;
constexpr std::uint64_t hidden = 1536, ff = 8960;

void require(bool good, const char* why) {
    if (!good) { throw std::runtime_error(why); }
}

template<class F>
void rejects(F action, const char* why) {
    try { action(); } catch (const ArtifactError&) { return; }
    require(false, why);
}

struct Fixture {
    Directory directory;
    std::uint64_t next = 0;

    static Json text_config() {
        return {{"architectures", {"MuseGlimmerForConditionalGeneration"}}, {"model_type", "muse_glimmer_text"},
                {"weight_precision", "nvfp4_modelopt"}, {"schema_version", 1}, {"hidden_size", 6656},
                {"source_revision", revision}};
    }

    ObjectHandle tensor(Shape shape, QType format) {
        const auto layout = format == mx ? QuantLayout::G32ScaleRows16 :
                            format == fp4 ? QuantLayout::BlockScaleK16M128x4 : QuantLayout::Contiguous;
        const auto g = weight_geometry(format, layout, shape);
        next = align_up(next, g.alignment, "vision fixture");
        const ObjectHandle id{directory.objects.size()};
        directory.objects.emplace_back(TensorObject{std::to_string(id.index), std::move(shape),
            std::string(format_name(format)), std::string(layout_name(layout)), next, g.bytes});
        next += g.bytes;
        return id;
    }

    void bind(std::string name, ObjectHandle id, std::uint64_t begin, std::uint64_t end,
              bool whole, std::string input = {}) {
        directory.bindings.emplace(name, Binding{whole, {{id, begin, end}}, end - begin});
        if (!input.empty()) {
            directory.uses.emplace(std::pair{name, input}, Use{name, input, ActivationPolicy::A16Only, {}});
        }
    }

    void entire(std::string name, Shape shape, QType format = bf, std::string input = {}) {
        const auto n = weight_element_count(shape);
        bind(std::move(name), tensor(std::move(shape), format), 0, n, true, std::move(input));
    }

    void affine(std::string name, Shape shape, QType format, std::string input = {}) {
        const auto n = shape.front();
        entire(name + "/weight", std::move(shape), format, std::move(input));
        entire(name + "/bias", {n});
    }

    Fixture() {
        directory.components["text"].config = text_config();
        auto& c = directory.components["vision"];
        c.target = "text";
        auto& cfg = c.config;
        cfg = {{"architectures", {"MuseGlimmerForConditionalGeneration"}}, {"schema_version", 1},
               {"model_type", "muse_glimmer_vision"}, {"source_revision", revision},
               {"weight_precision", "modelopt_mixed_nvfp4_mxfp8"}, {"target_config", text_config()},
               {"hidden_size", 1536}, {"intermediate_size", 8960}, {"num_attention_heads", 16},
               {"num_hidden_layers", 50}, {"max_position_embeddings", 1024}, {"hidden_act", "gelu"},
               {"projector_hidden_act", "gelu"}, {"patch_size", 14}, {"patch_temporal", 2},
               {"pos_emb_height", 32}, {"pos_emb_width", 32}, {"use_ij_pos_encoding", true}, {"merge_size", 2},
               {"video_compression_ratio", 4}, {"image_token_id", 200092}, {"video_token_id", 200091},
               {"projector_hidden_size", 4096}, {"out_hidden_size", 6144}, {"layer_norm_eps", 1e-5},
               {"rope_parameters", {{"rope_theta", 10000.0}, {"rope_type", "default"}}},
               {"layer_types", Json::array()}};
        entire("vision/patch_embedding/weight", {hidden, 1176}, bf, "vision/media_patches");
        entire("vision/position_embedding/weight", {1024, hidden});
        affine("vision/pre_norm", {hidden}, bf);
        affine("vision/post_norm", {hidden}, bf);
        entire("vision/adapter/fc1/weight", {4096, 6144}, bf, "vision/adapter_input");
        entire("vision/adapter/fc2/weight", {4096, 4096}, bf, "vision/adapter_activation");
        entire("vision/projection/weight", {6656, 4096}, bf, "vision/features");
        for (std::uint32_t i = 0; i < 50; ++i) {
            cfg["layer_types"].push_back(i % 4 == 3 || i == 49 ? "full_attention" : "window_attention");
            const auto p = "vision/layers/" + std::to_string(i) + "/";
            const auto weights = tensor({3 * hidden, hidden}, mx), biases = tensor({3 * hidden}, bf);
            std::uint64_t n = 0;
            for (const auto part : {"query", "key", "value"}) {
                const auto role = p + "attention/" + part;
                bind(role + "/weight", weights, n * hidden * hidden, (n + 1) * hidden * hidden, false,
                     p + "attention_input");
                bind(role + "/bias", biases, n * hidden, (n + 1) * hidden, false);
                ++n;
            }
            affine(p + "attention/output", {hidden, hidden}, mx, p + "attention_context");
            affine(p + "mlp/fc1", {ff, hidden}, fp4, p + "mlp_input");
            affine(p + "mlp/fc2", {hidden, ff}, mx, p + "mlp_activated");
            affine(p + "norm1", {hidden}, bf);
            affine(p + "norm2", {hidden}, bf);
        }
        c.resources.emplace("processor_config.json", ObjectHandle{directory.objects.size()});
        directory.objects.emplace_back(ResourceObject{"processor_resource", std::string(kRawBytesEncoding), next, 1});
    }
};

} // namespace

int main() {
    try {
        Fixture f;
        const auto checked = v::inspect_parameters(f.directory);
        const auto grouped = v::prepare_tower_bindings(f.directory);
        require(grouped.qkv[0].matrix.shape == Shape{4608, 1536} &&
                grouped.qkv[0].bias.shape == Shape{4608} && grouped.qkv[0].matrix.binding.whole_object &&
                grouped.qkv[0].matrix.binding.parts.front().object ==
                    checked.layers[0].value.weight.binding.parts[0].object,
                "native MXFP8 request did not bind the original whole QKV parent");
        const auto& layer = checked.layers.front();
        require(layer.query.weight.binding.parts[0].object == layer.value.weight.binding.parts[0].object &&
                layer.value.weight.binding.parts[0].begin == 2 * hidden * hidden, "MXFP8 QKV rows");
        require(layer.value.bias.binding.parts[0].begin == 2 * hidden && checked.layers.back().full_attention &&
                !layer.full_attention, "BF16 packed biases or vision attention schedule");
        require(f.directory.uses.size() == 304 && f.directory.objects.size() == 610, "fixture object/Uses census");

        const std::string key = "vision/layers/0/attention/key/weight";
        const std::string fc1 = "vision/layers/0/mlp/fc1/weight";
        auto mutant = f.directory;
        auto& binding = mutant.bindings.at(key);
        binding.parts[0].begin = 0;
        rejects([&] { (void)v::inspect_parameters(mutant); }, "wrong QKV weight row accepted");
        mutant = f.directory;
        const auto parent = mutant.bindings.at(fc1).parts[0].object;
        auto& weight = std::get<TensorObject>(mutant.objects[parent.index]);
        weight.layout = "g32_scale_rows16_v1";
        rejects([&] { (void)v::inspect_parameters(mutant); }, "substituted FC1 scale layout accepted");
        mutant = f.directory;
        mutant.uses.at({key, "vision/layers/0/attention_input"}).activation_policy = ActivationPolicy::AllowA8;
        rejects([&] { (void)v::inspect_parameters(mutant); }, "unqualified dynamic precision accepted");
        mutant = f.directory;
        mutant.components.at("vision").config["video_compression_ratio"] = 16;
        rejects([&] { (void)v::inspect_parameters(mutant); }, "wrong video compression accepted");

        mutant = f.directory;
        mutant.components.at("text").config["source_revision"] = "4bc2b4050e6e7ea0d989131dbe55d7eb5b1a72aa";
        rejects([&] { (void)v::inspect_parameters(mutant); }, "a tower beside another checkpoint's text accepted");
        // The same tower beside text quantized to 8 bits from the BF16 release, each naming that text.
        mutant = f.directory;
        for (auto* config : {&mutant.components.at("text").config, &mutant.components.at("vision").config["target_config"]}) {
            (*config)["weight_precision"] = "q8_g128_fp16", (*config)["source_revision"] = "4bc2b4050e6e7ea0d989131dbe55d7eb5b1a72aa";
        }
        (void)v::inspect_parameters(mutant);
        mutant.components.at("vision").config["target_config"] = f.directory.components.at("vision").config.at("target_config");
        rejects([&] { (void)v::inspect_parameters(mutant); }, "a tower that names another text accepted");
        mutant = f.directory;
        mutant.components.erase("text");
        rejects([&] { (void)v::inspect_parameters(mutant); }, "a tower without its text accepted");
        mutant = f.directory;
        mutant.bindings.emplace("vision/unknown", mutant.bindings.at(key));
        rejects([&] { (void)v::inspect_parameters(mutant); }, "an unexpected tower binding accepted");

        if (const auto* path = std::getenv("INFERNIX_TEST_MUSE_VISION_ARTIFACT"); path && *path) {
            const Reader real(path);
            (void)v::inspect_parameters(real.directory());
            std::cout << "Official Muse NVFP4 vision artifact directory accepted\n";
        }
        std::cout << "Muse mixed NVFP4 and MXFP8 vision binding checks passed\n";
        return 0;
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
