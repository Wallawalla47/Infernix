#include "lora_fixture.h"
#include "models/muse_glimmer/execution/lora.h"
#include "artifact/schema.h"
#include <iostream>

namespace {
using namespace infernix;
using namespace infernix::models::muse_glimmer;
using namespace infernix::test::muse_lora;

void binds_and_refuses() {
    sw::TempDir dir("muse_lora");
    (void)write_adapter(dir.path, modules());
    const LoraBinding bound = bind_lora(dir.path);
    require(bound.rank == 48, "the largest rank (40) pads to 48");
    require(bound.site_rank(3, LoraSite::AttentionInput) == 32 && bound.site_rank(3, LoraSite::AttentionOutput) == 16 &&
                bound.site_rank(3, LoraSite::MlpInput) == 48 && bound.site_rank(5, LoraSite::AttentionOutput) == 0 &&
                bound.site_rank(4, LoraSite::MlpInput) == 0,
            "a site runs at its own modules' rank");
    require(bound.describe().find("6 attention and 4 MLP projections in 2 layers, rank 40 (from 8)") != std::string::npos,
            "the description counts: " + bound.describe());

    {
        sw::TempDir other("muse_lora_head");
        (void)write_adapter(other.path, {{"lm_head", 6656, 202048, 24}});
        const LoraBinding head = bind_lora(other.path);
        require(head.tokens && head.tokens->adapts_head() && !head.tokens->adapts_embedding() && head.device_bytes() >= head.tokens->bytes(), "the output head binds");
        require(head.describe().find("output head, rank 24") == 0, "the description names it: " + head.describe());
        bool refused = false;
        try { (void)bind_lora(other.path, true); } catch (const artifact::ArtifactError&) { refused = true; }
        require(refused, "a lossless route takes no head term");
    }

    const auto refused = [](const Module& m, const std::string& needle) {
        sw::TempDir other("muse_lora_refusal");
        (void)write_adapter(other.path, {m});
        try {
            (void)bind_lora(other.path);
        } catch (const artifact::ArtifactError& error) {
            require(std::string(error.what()).find(needle) != std::string::npos,
                    m.path + ": refused, but the message lacks '" + needle + "': " + error.what());
            return;
        }
        throw std::runtime_error(m.path + ": accepted");
    };
    refused({"lm_head", 6656, 1024}, "another base model");
    refused({"model.language_model.norm", 6656, 6656}, "Infernix adapts Muse Glimmer 1.5's text projections");
    refused({"model.vision_tower.layers.3.attn.q_proj", 1024, 1024}, "the vision tower");
    refused({kWhole + "mlp.experts", 6656, 6656}, "Infernix adapts");
    refused({"model.layers.52.mlp.up_proj", 6656, 19968}, "this model has 52 layers");
    refused({"model.layers.99999999999999999999.mlp.up_proj", 6656, 19968}, "this model has 52 layers");
    refused({kWhole + "self_attn.k_proj", 6656, 512}, "another base model");
    refused({kWhole + "self_attn.q_proj", 6656, 4096, 136}, "up to rank 128");
}

} // namespace

int main(int argc, char** argv) {
    try {
        binds_and_refuses();
        for (int i = 1; i < argc; ++i) {
            const auto adapter = bind_lora(argv[i]);
            std::cout << adapter.describe() << " (" << adapter.device_bytes() << " bytes)\n";
        }
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
    return 0;
}
