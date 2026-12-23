#include "models/muse_glimmer/execution/dflash2_parameters.h"
#include "models/muse_glimmer/config.h"
#include "artifact/formats.h"

#include <filesystem>
#include <fstream>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <utility>
#include <vector>

namespace {
using namespace infernix;
using namespace infernix::artifact;
using namespace infernix::models::muse_glimmer;

void require(bool condition, const char* message) {
    if (!condition) { throw std::runtime_error(message); }
}

template <class Error, class F>
void rejects(F fn, std::string_view expected) {
    try { fn(); }
    catch (const Error& e) {
        if (std::string_view(e.what()).find(expected) == std::string_view::npos) { throw; }
        return;
    }
    throw std::runtime_error("invalid Muse DFlash2 input was accepted: " + std::string(expected));
}

struct LayoutFixture {
    Directory target, companion;

    static void use(Directory& d, const std::string& name, const std::string& input) {
        if (!input.empty()) { d.uses.emplace(std::pair{name, input}, Use{name, input, ActivationPolicy::A16Only, {}}); }
    }
    static ObjectHandle object(Directory& d, const Shape& shape, QType type, QuantLayout layout) {
        const ObjectHandle id{d.objects.size()};
        d.objects.emplace_back(TensorObject{std::to_string(id.index), shape, std::string(format_name(type)),
                              std::string(layout_name(layout)), 0, weight_geometry(type, layout, shape).bytes});
        return id;
    }
    static void whole(Directory& d, const std::string& name, const Shape& shape, const std::string& input = {},
                      QType type = QType::BF16, QuantLayout layout = QuantLayout::Contiguous) {
        const auto id = object(d, shape, type, layout);
        const auto size = weight_element_count(shape);
        d.bindings.emplace(name, Binding{true, {{id, 0, size}}, size});
        use(d, name, input);
    }
    void slice(const std::string& name, const std::string& input,
               ObjectHandle id, std::uint64_t begin, std::uint64_t end) {
        constexpr auto h = 6656ULL;
        companion.bindings.emplace(name, Binding{false, {{id, begin * h, end * h}}, (end - begin) * h});
        use(companion, name, input);
    }
    void load_configs(const Json& fixture) {
        companion.companion = true;
        companion.components["dflash2"].target = "text";
        companion.components["dflash2"].config = fixture.at("dflash2_config");
        target.components["text"].config = fixture.at("target_config");
        companion.provenance = fixture.at("companion_provenance");
        target.provenance = fixture.at("target_provenance");
    }
    explicit LayoutFixture(const Json& fixture) {
        load_configs(fixture);
        constexpr auto c = QType::NVFP4_MUL;
        constexpr auto block = QuantLayout::BlockScaleK16M128x4;
        whole(target, "text/token_embedding", {202048, 6656}, "", c, QuantLayout::Rg16);
        whole(target, "text/output_head", {202048, 6656}, "text/final_hidden", c, QuantLayout::Rg16);
        use(companion, "text/output_head", "dflash2/final_hidden");
        whole(companion, "dflash2/feature_projection", {6656, 33280}, "dflash2/target_features", c, block);
        for (auto name : {"dflash2/context_norm", "dflash2/final_norm"}) { whole(companion, name, {6656}); }
        for (int i = 0; i < 5; ++i) {
            const auto p = "dflash2/layers/" + std::to_string(i) + "/";
            const auto a = p + "attention/";
            for (auto name : {"input_norm", "post_attention_norm"}) { whole(companion, p + name, {6656}); }
            for (auto name : {"query_norm", "key_norm"}) { whole(companion, a + name, {128}); }
            auto q = object(companion, {6144, 6656}, c, block);
            slice(a + "query", p + "query_projection_input", q, 0, 4096);
            slice(a + "key", p + "query_projection_input", q, 4096, 5120);
            slice(a + "value", p + "query_projection_input", q, 5120, 6144);
            slice(a + "context_key", "dflash2/context_input", q, 4096, 5120);
            slice(a + "context_value", "dflash2/context_input", q, 5120, 6144);
            whole(companion, a + "output", {6656, 4096}, p + "attention_output", c, block);
            const auto m = object(companion, {39936, 6656}, c, block);
            slice(p + "mlp/gate", p + "mlp_input", m, 0, 19968);
            slice(p + "mlp/up", p + "mlp_input", m, 19968, 39936);
            whole(companion, p + "mlp/down", {6656, 19968}, p + "mlp_product", c, block);
            for (auto name : {"attention_conv", "mlp_conv"}) {
                whole(companion, p + name + "/base_kernel", {2, 2, 6656});
                whole(companion, p + name + "/kernel_projection", {1664, 6656}, p + name + "_input");
            }
        }
        whole(companion, "dflash2/candidate_selector/hidden_projection", {256, 6656}, "dflash2/final_hidden");
        whole(companion, "dflash2/candidate_selector/predecessor_codebook", {202048, 256});
        whole(companion, "dflash2/candidate_selector/successor_codebook", {202048, 256});
    }
};

void binding(const Json& fixture) {
    const LayoutFixture f(fixture);
    const auto plan = inspect_dflash2(f.companion, f.target);
    require(plan.layers.back().context_value.binding.parts.front().begin == 5120ULL * 6656 &&
            plan.layers.back().context_value.binding.parts.front().object ==
                plan.layers.back().query_key_value.binding.parts.front().object &&
            plan.target_head.shape == Shape{202048, 6656} && plan.selector_hidden.shape == Shape{256, 6656},
            "bound shared context rows, external target head, and rank-256 selector");
    const auto bad = [&](auto mutate, std::string_view message) {
        auto c = f.companion, t = f.target;
        mutate(c, t);
        rejects<ArtifactError>([&] { (void)inspect_dflash2(c, t); }, message);
    };
    bad([](auto& c, auto&) {
        c.components.at("dflash2").config["dflash_config"]["target_layer_ids"] = {2, 14, 26, 38, 50};
    }, "dflash_config");
    bad([](auto& c, auto&) {
        c.components.at("dflash2").config["dflash_config"]["target_layer_ids"][0] = 1.F;
    }, "dflash_config");
    bad([](auto& c, auto&) {
        c.provenance["sources"]["dflash2"]["source_kv_quant_algo"] = "FP8";
    }, "source_kv_quant_algo");
    bad([](auto& c, auto&) {
        c.uses.at({"dflash2/feature_projection", "dflash2/target_features"}).activation_policy = ActivationPolicy::AllowA4;
    }, "A16Only");
    bad([](auto& c, auto&) {
        c.components.at("dflash2").config["external_weight_lineage"]["descriptor"]["source_shard"]["name"] = "forged";
    }, "external_weight_lineage");
    bad([](auto&, auto& t) {
        t.provenance["sources"]["base"]["files"]["model-00001-of-00005.safetensors"]["sha256"] = "wrong";
    }, "target source shard");
    bad([](auto&, auto& t) { t.components["other"] = {}; }, "target artifact");
    {
        auto seeing = f.target;
        seeing.components["vision"] = {};
        (void)inspect_dflash2(f.companion, seeing); // the target may hold its vision tower too
    }
    {   // The drafter beside the text in one artifact: the same parameters, and the text's own are not its extras.
        Directory whole = f.target;
        const std::size_t first = whole.objects.size();
        whole.components["dflash2"]           = f.companion.components.at("dflash2");
        whole.provenance["sources"]["dflash2"] = f.companion.provenance.at("sources").at("dflash2");
        whole.objects.insert(whole.objects.end(), f.companion.objects.begin(), f.companion.objects.end());
        for (auto [name, binding] : f.companion.bindings) {
            for (auto& part : binding.parts) { part.object.index += first; }
            whole.bindings.emplace(name, binding);
        }
        whole.uses.insert(f.companion.uses.begin(), f.companion.uses.end());
        const auto bundled = inspect_dflash2(whole, whole);
        require(bundled.feature_projection.binding.parts.front().object.index ==
                        plan.feature_projection.binding.parts.front().object.index + first &&
                    bundled.target_head.binding.parts.front().object == plan.target_head.binding.parts.front().object,
                "bound the drafter inside the target's artifact");
        auto extra = whole;
        extra.bindings.emplace("dflash2/other", whole.bindings.at("dflash2/final_norm"));
        rejects<ArtifactError>([&] { (void)inspect_dflash2(extra, extra); }, "unexpected bindings");

        // Beside 8-bit text it borrows that text's BF16 embedding and Q8_G128_FP16 head, and names no source for them.
        auto eight = whole;
        const auto as = [&](const char* name, QType type, QuantLayout layout) {
            auto& object  = std::get<TensorObject>(eight.objects.at(eight.bindings.at(name).parts.front().object.index));
            object.format = format_name(type), object.layout = layout_name(layout), object.bytes = weight_geometry(type, layout, object.shape).bytes;
        };
        as("text/token_embedding", QType::BF16, QuantLayout::Contiguous);
        as("text/output_head", QType::Q8_G128_FP16, QuantLayout::RowSplit);
        for (const char* input : {"text/final_hidden", "dflash2/final_hidden"}) {
            eight.uses.at({"text/output_head", input}).activation_policy = ActivationPolicy::AllowA8;
        }
        for (auto* config : {&eight.components.at("text").config, &eight.components.at("dflash2").config["target_config"]}) {
            (*config)["weight_precision"] = "q8_g128_fp16", (*config)["source_revision"] = kBf16Revision;
        }
        eight.components.at("dflash2").config.erase("external_weight_lineage");
        eight.provenance["sources"].erase("base");
        require(inspect_dflash2(eight, eight).target_head.binding.parts.front().object == plan.target_head.binding.parts.front().object,
                "bound the drafter beside 8-bit text");
        auto sourced = eight;
        sourced.components.at("dflash2").config["external_weight_lineage"] = whole.components.at("dflash2").config.at("external_weight_lineage");
        rejects<ArtifactError>([&] { (void)inspect_dflash2(sourced, sourced); }, "unexpected fields");
        rejects<ArtifactError>([&] { (void)inspect_dflash2(f.companion, eight); }, "not a companion file");
        rejects<ArtifactError>([&] { (void)inspect_dflash2(whole, eight); }, "unexpected fields");
        auto other = whole; // a drafter of the 4-bit artifact without the source it names there
        other.components.at("dflash2").config.erase("external_weight_lineage");
        rejects<ArtifactError>([&] { (void)inspect_dflash2(other, eight); }, "companion.target_config");
    }
    bad([](auto&, auto& t) {
        t.components.at("text").config["num_hidden_layers"] = 51;
    }, "target.num_hidden_layers");
    bad([](auto& c, auto&) {
        ++c.bindings.at("dflash2/layers/4/attention/context_value").parts.front().begin;
    }, "exact row coverage");
}
} // namespace

int main(int argc, char** argv) {
    try {
        if (argc != 2) { throw std::runtime_error("expected Infernix source directory"); }
        const auto path = std::filesystem::path(argv[1]) / "tests/models/muse_glimmer/fixtures/dflash2_native_metadata.json";
        std::ifstream in(path);
        if (!in) { throw std::runtime_error("missing DFlash2 metadata fixture: " + path.string()); }
        // Exact config fields come from the production Python converters on the pinned small files.
        // The fixture retains only runtime-relevant conversion provenance; no payload is represented.
        Json fixture;
        in >> fixture;
        binding(fixture);
        std::cout << "PASS: Muse NVFP4 companion binder\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "FAIL: " << error.what() << '\n';
        return 1;
    }
}
