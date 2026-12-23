// The fixture is the pinned HF BF16 text config projected into our v1 artifact component:
// initializer_range removed; architectures, schema_version, weight_precision and source_revision added.
#include "artifact/schema.h"
#include "models/muse_glimmer/config.h"

#include <cmath>
#include <fstream>
#include <iostream>
#include <iterator>
#include <string>
#include <string_view>
#include <utility>

namespace {

using infernix::artifact::ArtifactError;
using infernix::artifact::Directory;
using infernix::artifact::Json;
using namespace infernix::models::muse_glimmer;

int failures = 0;

void check(bool value, std::string_view label) {
    if (!value) {
        std::cerr << "FAIL: " << label << '\n';
        ++failures;
    }
}

Json fixture() {
    constexpr auto path = INFERNIX_SOURCE_DIR "/tests/fixtures/muse_glimmer/text_config.json";
    std::ifstream in(path, std::ios::binary);
    if (!in) { throw std::runtime_error(std::string("cannot read ") + path); }
    const std::string bytes{std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>()};
    return infernix::artifact::parse_json(bytes, path);
}

template<class Change>
void rejected_directory(Directory candidate, Change change, std::string_view why) {
    change(candidate);
    try {
        (void)parse_text_config(candidate);
    } catch (const ArtifactError& error) {
        if (std::string_view(error.what()).find(why) == std::string_view::npos) {
            std::cerr << "FAIL: expected rejection naming " << why << ", got " << error.what() << '\n';
            ++failures;
        }
        return;
    }
    std::cerr << "FAIL: accepted wrong " << why << '\n';
    ++failures;
}

template<class Change>
void rejected(const Directory& source, Change change, std::string_view why) {
    rejected_directory(source, [&](Directory& candidate) { change(candidate.components.at("text").config); }, why);
}

} // namespace

int main() {
    try {
        Directory base;
        base.components["text"].config = fixture();
        const auto text = parse_text_config(base);
        check(text.weight_precision == WeightPrecision::Q8G128, "8-bit text from the exact BF16 release");
        auto quantized = base;
        auto& quantized_config = quantized.components.at("text").config;
        quantized_config["weight_precision"] = "nvfp4_modelopt";
        quantized_config["source_revision"] = kNvfp4Revision;
        const auto nvfp4 = parse_text_config(quantized);
        check(nvfp4.weight_precision == WeightPrecision::Nvfp4ModelOpt, "exact official NVFP4");
        check(nvfp4.layers[51].attention == AttentionKind::Global && nvfp4.qk_scale_factor == text.qk_scale_factor,
              "the two exact source packages share geometry and score scaling");
        rejected(base, [](Json& c) { c["source_revision"] = kNvfp4Revision; }, "source_revision");
        rejected(quantized, [](Json& c) { c["source_revision"] = kBf16Revision; }, "source_revision");
        rejected(quantized, [](Json& c) { c["weight_precision"] = "q8_g128_fp16"; }, "source_revision");
        rejected(base, [](Json& c) { c["weight_precision"] = "bf16"; }, "muse_glimmer_1_5_int8");
        rejected(quantized, [](Json& c) { c["weight_precision"] = 4; }, "weight_precision");
        check(text.layers.size() == 52, "52 layers");
        unsigned local = 0, global = 0;
        for (std::size_t i = 0; i < text.layers.size(); ++i) {
            const bool full = text.layers[i].attention == AttentionKind::Global;
            if (full) {
                ++global;
                check(text.layers[i].rope_theta == 0, "global layer is not rotary");
            } else {
                ++local;
                check(text.layers[i].rope_theta == 500000, "local layer theta");
            }
            check(full == (i == 3 || i == 7 || i == 11 || i == 15 || i == 19 || i == 23 || i == 27 ||
                           i == 31 || i == 35 || i == 39 || i == 43 || i == 47 || i == 51),
                  "exact zero-based full-attention layer");
        }
        check(local == 39 && global == 13, "39 local, 13 global");
        check(text.rms_norm_eps == 1e-5 && text.post_norm_eps == 1e-8 && text.qk_scale_factor == 3.87 &&
              text.output_multiplier == 0.19611613513818404 && text.final_logit_softcap == 20,
              "reference scalars");
        check(text.bos_token_id == 200000 && text.eos_token_id == 200001 && text.pad_token_id == 200018,
              "token identities");

        rejected(base, [](Json& c) { c.erase("post_norm_eps"); }, "post_norm_eps");
        rejected(base, [](Json& c) { c["initializer_range"] = 0.02; }, "unknown member initializer_range");
        rejected(base, [](Json& c) { c["architectures"].push_back("Other"); }, "architectures");
        rejected(base, [](Json& c) { c["model_type"] = "muse_glimmer"; }, "model_type");
        rejected(base, [](Json& c) { c["source_revision"] = "main"; }, "source_revision");
        rejected(base, [](Json& c) { c["weight_precision"] = "int4"; }, "weight_precision");
        rejected(base, [](Json& c) { c["schema_version"] = 2; }, "schema_version");
        rejected(base, [](Json& c) { c["hidden_size"] = 6656.0; }, "hidden_size");
        rejected(base, [](Json& c) { c["head_dim"] = 4294967424ULL; }, "head_dim");
        rejected(base, [](Json& c) { c["num_key_value_heads"] = 8; }, "num_key_value_heads");
        rejected(base, [](Json& c) { c["sliding_window"] = 2047; }, "sliding_window");
        rejected(base, [](Json& c) { c["attention_bias"] = 0; }, "attention_bias");
        rejected(base, [](Json& c) { c["tie_word_embeddings"] = true; }, "tie_word_embeddings");
        rejected(base, [](Json& c) { c["hidden_activation"] = "gelu"; }, "hidden_activation");
        rejected(base, [](Json& c) { c["layer_types"].erase(51); }, "layer_types");
        rejected(base, [](Json& c) { std::swap(c["layer_types"][2], c["layer_types"][3]); }, "layer_types[2]");
        rejected(base, [](Json& c) { c["layer_rope_theta"][51] = 500000; }, "layer_rope_theta[51]");
        rejected(base, [](Json& c) { c["layer_rope_theta"][0] = false; }, "layer_rope_theta[0]");
        rejected(base, [](Json& c) { c["rope_parameters"]["factor"] = 2; }, "rope_parameters");
        rejected(base, [](Json& c) { c["qk_scale_factor"] = std::nextafter(3.87, 4.0); }, "qk_scale_factor");
        rejected(base, [](Json& c) { c["post_norm_eps"] = 1e-5; }, "post_norm_eps");
        rejected(base, [](Json& c) { c["eos_token_id"] = -1; }, "eos_token_id");
        rejected_directory(base, [](Directory& d) { d.companion = true; }, "at most a vision and a dflash2 one");
        rejected_directory(base, [](Directory& d) { d.components["mtp"] = {}; }, "at most a vision and a dflash2 one");
        auto seeing = base;
        seeing.components["vision"] = {}; // its own binder checks it
        (void)parse_text_config(seeing);
        rejected_directory(base, [](Directory& d) { d.components.at("text").target = "other"; }, "target");
        rejected_directory(base, [](Directory& d) { d.components.at("text").proposal.emplace(); }, "proposal");
    } catch (const std::exception& error) {
        std::cerr << "FAIL: " << error.what() << '\n';
        return 1;
    }
    if (failures) { return 1; }
    std::cout << "PASS\n";
}
