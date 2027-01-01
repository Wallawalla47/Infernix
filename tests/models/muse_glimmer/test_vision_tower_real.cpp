// The vision tower on the real weights (INFERNIX_TEST_MUSE_VISION_ARTIFACT, an artifact with the vision component), from
// patch bytes to the rows laid over the text embeddings:
//   - every block from the CPU reference's own input to it: what the block adds to the stream, against the reference's, which
//     decodes the stored words itself and computes every step in FP32 with the checkpoint's BF16 casts;
//   - the projected rows end to end. Fifty blocks multiply any rounding, so their distance from the reference is held to the
//     distance the reference moves by itself when the last bit of its first block's input changes;
//   - an image wider than one attention window, and a video encoded in more than one run of frame groups;
//   - a prompt's rows have the same bits however its calls cut them, and the rows beside them keep theirs;
//   - pictures whose rows the MLP's 4-bit terms pad, in a tower with room for no more than the picture.

#include "models/muse_glimmer/geometry.h"
#include "models/muse_glimmer/vision/tower.h"

#include "artifact/binder.h"
#include "artifact/reader.h"
#include "core/arena.h"
#include "core/device.h"

#include <algorithm>
#include <array>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <span>
#include <string>
#include <vector>

namespace {
using namespace infernix;
using namespace infernix::models::muse_glimmer;
namespace v = infernix::models::muse_glimmer::vision;

// The largest relative distance of a block's update from the reference's, over an item's rows together.
constexpr double kBlockLimit = 0.05;
// The end-to-end distance over the reference's own sensitivity.
constexpr double kSensitivityLimit = 3.0;
constexpr std::uint16_t kUntouched = 0x3F80;

void require(bool good, const std::string& why) {
    if (!good) { throw std::runtime_error(why); }
}

float bf16(std::uint16_t word) { return std::bit_cast<float>(std::uint32_t{word} << 16); }

// A picture with edges, gradients and some noise, so the patches differ.
PromptMedia item(v::Kind kind, std::uint32_t height, std::uint32_t width, std::uint32_t frames, std::uint32_t first) {
    PromptMedia out;
    out.layout = v::plan(kind, height, width, frames);
    const auto& l = out.layout;
    require(l.target_height == height && l.target_width == width, "the test's size is not the processor's own");
    std::vector<std::vector<std::uint8_t>> pixels(frames);
    std::uint32_t noise = 12345;
    for (std::uint32_t f = 0; f < frames; ++f) {
        for (std::uint32_t y = 0; y < height; ++y) {
            for (std::uint32_t x = 0; x < width; ++x) {
                for (std::uint32_t c = 0; c < 3; ++c) {
                    noise = noise * 1664525U + 1013904223U;
                    const bool edge = ((x + 7 * f) / 23 + y / 17) % 2 != 0;
                    pixels[f].push_back(static_cast<std::uint8_t>((edge ? 150 : 20) + (x * (c + 1) + y * 2) % 80 + (noise >> 28)));
                }
            }
        }
    }
    const std::vector<std::span<const std::uint8_t>> views(pixels.begin(), pixels.end());
    std::vector<std::uint8_t> patches(l.packed_bytes());
    v::pack_resized_rgb24(l, views, patches);
    out.patches = std::make_shared<const std::vector<std::uint8_t>>(std::move(patches));
    // As in a prompt: a frame group's rows are adjacent, with a few text tokens between groups.
    for (std::uint32_t row = 0; row < l.projected_tokens(); ++row) {
        out.positions.push_back(first + row + row / l.tokens_per_group * 5);
    }
    return out;
}

// The patches with both of their frames.
std::vector<std::uint8_t> paired(const PromptMedia& media) {
    const std::size_t held = media.layout.patch_bytes();
    std::vector<std::uint8_t> out;
    for (std::size_t p = 0; p < media.layout.patch_rows(); ++p) {
        const auto at = media.patches->begin() + static_cast<std::ptrdiff_t>(p * held);
        for (std::size_t n = 0; n < v::kPatchElements; n += held) { out.insert(out.end(), at, at + static_cast<std::ptrdiff_t>(held)); }
    }
    return out;
}

struct Reference {
    v::TowerPlan plan;
    std::vector<std::vector<float>> stream; // [i]: block i's input; the last, its output
    std::vector<float> projected;
};

// `nudge`: the first block's input with every value one BF16 step up or down, as a noise of its own rounding.
Reference reference(const v::TowerBindings& tower, const artifact::MaterializedArtifact& store, const PromptMedia& media,
                    bool nudge) {
    const auto& l             = media.layout;
    const v::HostParent host  = [&](artifact::ObjectHandle object) -> const WeightParent& { return store.host_parent(object); };
    const v::TowerGrid grid{l.grid_t, l.grid_h, l.grid_w};
    const std::uint32_t pool  = l.kind == v::Kind::Video ? v::kVideoPoolEdge : 1;
    Reference out{.plan = v::make_tower_plan({&grid, 1}), .stream = {}, .projected = {}};
    const auto bytes = paired(media);
    std::vector<float> patches(bytes.size());
    std::ranges::transform(bytes, patches.begin(), v::patch_value);
    auto hidden = v::embed_host(v::bind_host_embed(tower, host), out.plan, patches);
    if (nudge) {
        std::uint32_t coin = 2463534242U;
        for (float& x : hidden) {
            coin ^= coin << 13, coin ^= coin >> 17, coin ^= coin << 5;
            const auto word = std::bit_cast<std::uint32_t>(x);
            if ((word & 0x7FFF0000U) != 0) { x = std::bit_cast<float>((coin & 1U) != 0 ? word + 0x10000U : word - 0x10000U); }
        }
    }
    for (std::size_t i = 0; i < v::kTowerLayers; ++i) {
        out.stream.push_back(hidden);
        v::layer_host(v::bind_host_layer(tower, i, host), out.plan, hidden, v::kCudaVisionHeads,
                      tower.parameters.layers[i].full_attention, v::MxActivation::DynamicE4M3);
    }
    out.stream.push_back(hidden);
    out.projected = v::project_media_host(v::bind_host_projector(tower, host), out.plan, {&grid, 1}, {&pool, 1}, hidden);
    return out;
}

double relative_distance(std::span<const float> got, std::span<const float> want, std::span<const float> from = {}) {
    double difference = 0, size = 0;
    for (std::size_t i = 0; i < want.size(); ++i) {
        const double base = from.empty() ? 0.0 : from[i];
        difference += (double(got[i]) - want[i]) * (double(got[i]) - want[i]);
        size += (want[i] - base) * (want[i] - base);
    }
    return std::sqrt(difference / size);
}

// Every block alone on the device, from the reference's input: whether each adds what the reference's does.
bool blocks(const v::TowerBindings& tower, const artifact::MaterializedArtifact& store, const Reference& want,
            DeviceContext& device) {
    const auto weights = v::bind_cuda_tower(tower, store);
    const auto wide = v::make_cuda_attention_schedule(want.plan, true), local = v::make_cuda_attention_schedule(want.plan, false);
    const auto rows = static_cast<std::uint32_t>(want.plan.raster.size());
    const auto need = v::cuda_tower_capacity(rows, v::MxActivation::DynamicE4M3);
    const auto upload = [](const auto& values) {
        DeviceBuffer out(values.size() * sizeof(values[0]));
        CUDA_CHECK(cudaMemcpy(out.p, values.data(), out.bytes, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaDeviceSynchronize()); // the copy returns once staged
        return out;
    };
    const DeviceBuffer wide_bounds = upload(wide.bounds), local_bounds = upload(local.bounds), cosine = upload(wide.cos),
                       sine = upload(wide.sin);
    DeviceBuffer residual(std::size_t{rows} * v::kCudaVisionHidden * 2), scratch(need.bf16_elements * 2), codec(need.codec_bytes),
        tiles(std::max<std::size_t>(v::cuda_attention_workspace_bytes(rows), 256));
    const auto segments = [](const DeviceBuffer& b) { return Tensor(b.p, DType::I32, {static_cast<std::int32_t>(b.bytes / 4)}); };
    const v::CudaVisionGeometry geometry{.embed_schedule = nullptr,
                                         .global         = segments(wide_bounds),
                                         .window         = segments(local_bounds),
                                         .cosine         = static_cast<const std::uint16_t*>(cosine.p),
                                         .sine           = static_cast<const std::uint16_t*>(sine.p),
                                         .merge_schedule = nullptr,
                                         .rows           = rows,
                                         .projected      = rows / 4};
    double worst = 0, sum = 0;
    std::size_t at = 0;
    for (std::size_t i = 0; i < v::kTowerLayers; ++i) {
        std::vector<std::uint16_t> words;
        for (const float x : want.stream[i]) { words.push_back(static_cast<std::uint16_t>(std::bit_cast<std::uint32_t>(x) >> 16)); }
        CUDA_CHECK(cudaMemcpy(residual.p, words.data(), residual.bytes, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaDeviceSynchronize()); // the copy returns once staged
        WorkspaceArena arena(DeviceSpan{tiles.p, tiles.bytes});
        v::cuda_tower_layer(weights.layers[i], static_cast<std::uint16_t*>(residual.p), geometry, v::MxActivation::DynamicE4M3,
                            {static_cast<std::uint16_t*>(scratch.p), need.bf16_elements},
                            {static_cast<std::byte*>(codec.p), need.codec_bytes}, arena, device.stream);
        CUDA_CHECK(cudaStreamSynchronize(device.stream));
        CUDA_CHECK(cudaMemcpy(words.data(), residual.p, residual.bytes, cudaMemcpyDeviceToHost));
        std::vector<float> got;
        for (const std::uint16_t w : words) { got.push_back(bf16(w)); }
        const double d = relative_distance(got, want.stream[i + 1], want.stream[i]);
        sum += d;
        if (!(d <= worst)) {
            worst = d;
            at    = i;
        }
    }
    std::cout << "  blocks alone: distance of an update from the reference's, mean " << sum / v::kTowerLayers << ", worst " << worst
              << " at block " << at << " (limit " << kBlockLimit << ")\n";
    return worst < kBlockLimit;
}

// For tools/muse_glimmer/reference/vision_tower_parity.py: the grid, the patches, every block's input, both towers' rows.
void dump(const std::string& directory, const PromptMedia& media, const Reference& want, std::span<const float> got) {
    const bool video = media.layout.kind == v::Kind::Video;
    std::ofstream out(directory + (video ? "/video.bin" : "/image.bin"), std::ios::binary);
    const auto write = [&](const auto& values) {
        out.write(reinterpret_cast<const char*>(values.data()), static_cast<std::streamsize>(values.size() * sizeof(values[0])));
    };
    write(std::array<std::uint32_t, 5>{media.layout.grid_t, media.layout.grid_h, media.layout.grid_w,
                                       video ? v::kVideoPoolEdge : 1U, static_cast<std::uint32_t>(v::kTowerLayers)});
    write(paired(media));
    for (const auto& input : want.stream) { write(input); }
    write(want.projected);
    write(got);
    require(out.good(), "cannot write the dump");
}

// The prompt's embeddings after its calls of `width` tokens.
std::vector<std::uint16_t> overlaid(VisionTower& tower, const std::shared_ptr<const std::vector<PromptMedia>>& media,
                                    std::uint32_t tokens, std::uint32_t width, DeviceContext& device) {
    std::vector<std::uint16_t> out(std::size_t{tokens} * kTargetHiddenSize, kUntouched);
    DeviceBuffer rows(out.size() * sizeof(std::uint16_t));
    auto* const data = static_cast<std::uint16_t*>(rows.p);
    CUDA_CHECK(cudaMemcpy(data, out.data(), out.size() * sizeof(std::uint16_t), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaDeviceSynchronize()); // the copy returns once staged
    for (std::uint32_t first = 0; first < tokens; first += width) {
        tower.overlay(media, first, std::min(width, tokens - first), data + std::size_t{first} * kTargetHiddenSize, device.stream);
    }
    CUDA_CHECK(cudaStreamSynchronize(device.stream));
    CUDA_CHECK(cudaMemcpy(out.data(), data, out.size() * sizeof(std::uint16_t), cudaMemcpyDeviceToHost));
    return out;
}

} // namespace

int main() {
    const char* path = std::getenv("INFERNIX_TEST_MUSE_VISION_ARTIFACT");
    if (path == nullptr || *path == '\0') {
        std::cout << "SKIP: set INFERNIX_TEST_MUSE_VISION_ARTIFACT\n";
        return 77;
    }
    try {
        DeviceContext device(0);
        const artifact::Reader reader{std::string(path)};
        artifact::Binder binder(reader);
        const auto bindings = v::request_tower_device(binder);
        for (const auto& [name, binding] : reader.directory().bindings) {
            if (!name.starts_with("vision/")) { continue; }
            for (const auto& part : binding.parts) { (void)binder.host_object(part.object); }
        }
        const auto store = artifact::materialize(reader, std::move(binder).finish(), device);

        // 2 x 34 patches, two windows side by side; three frame groups of 8 x 8 patches.
        auto media = std::make_shared<std::vector<PromptMedia>>();
        media->push_back(item(v::Kind::Image, 28, 476, 1, 3));
        const std::uint32_t second = media->front().positions.back() + 6;
        media->push_back(item(v::Kind::Video, 112, 112, 6, second));
        const std::uint32_t tokens = media->back().positions.back() + 4;

        bool ok = true;
        // Room for the image, and for two of the video's three groups.
        VisionTower tower(bindings, store, 128);
        const auto whole = overlaid(tower, media, tokens, tokens, device);
        for (const auto& m : *media) {
            const auto expected = reference(bindings, store, m, false), nudged = reference(bindings, store, m, true);
            std::vector<float> got;
            for (const std::uint32_t at : m.positions) {
                for (std::size_t j = 0; j < kTargetHiddenSize; ++j) { got.push_back(bf16(whole[at * std::size_t{kTargetHiddenSize} + j])); }
            }
            const double end = relative_distance(got, expected.projected), own = relative_distance(nudged.projected, expected.projected);
            std::cout << (m.layout.kind == v::Kind::Image ? "image " : "video ") << m.layout.grid_t << " x " << m.layout.grid_h
                      << " x " << m.layout.grid_w << ": projected rows' distance from the reference " << end
                      << "; the reference's own after a last-bit change " << own << " (limit " << kSensitivityLimit << " times)\n";
            if (const char* to = std::getenv("INFERNIX_TEST_MUSE_VISION_DUMP")) { dump(to, m, expected, got); }
            if (!blocks(bindings, store, expected, device)) {
                std::cerr << "FAILED: a block differs from the reference\n";
                ok = false;
            }
            if (!(end < kSensitivityLimit * own)) {
                std::cerr << "FAILED: the tower's rows are further from the reference than its rounding explains\n";
                ok = false;
            }
        }
        // The text rows stay; the media rows are the positions named.
        std::vector<bool> mine(tokens);
        for (const auto& m : *media) {
            for (const std::uint32_t at : m.positions) { mine[at] = true; }
        }
        for (std::uint32_t t = 0; t < tokens; ++t) {
            const auto row = std::span(whole).subspan(std::size_t{t} * kTargetHiddenSize, kTargetHiddenSize);
            if (std::ranges::all_of(row, [](std::uint16_t w) { return w == kUntouched; }) == mine[t]) {
                std::cerr << "FAILED: token " << t << (mine[t] ? " has no media row\n" : " is text and was written\n");
                ok = false;
            }
        }
        for (const std::uint32_t width : {1U, 7U, 64U}) {
            if (overlaid(tower, media, tokens, width, device) != whole) {
                std::cerr << "FAILED: calls of " << width << " tokens change a media row\n";
                ok = false;
            }
        }
        { // Prompts whose calls alternate: no run is encoded twice, and each prompt's rows are its own.
            const auto other = std::make_shared<std::vector<PromptMedia>>();
            other->push_back(item(v::Kind::Image, 112, 224, 1, 2));
            const std::uint32_t others = other->back().positions.back() + 3;
            const auto alone           = overlaid(tower, other, others, others, device);
            const std::uint64_t before = tower.encoded_runs();
            (void)overlaid(tower, media, tokens, 7, device), (void)overlaid(tower, other, others, 7, device);
            const std::uint64_t needed = tower.encoded_runs() - before;
            const auto prompts         = std::array{std::make_shared<std::vector<PromptMedia>>(*media), std::make_shared<std::vector<PromptMedia>>(*other)};
            const std::array lengths{tokens, others};
            std::array<DeviceBuffer, 2> rows{DeviceBuffer(whole.size() * 2), DeviceBuffer(alone.size() * 2)};
            for (std::size_t p = 0; p < 2; ++p) { CUDA_CHECK(cudaMemcpy(rows[p].p, std::vector<std::uint16_t>(rows[p].bytes / 2, kUntouched).data(), rows[p].bytes, cudaMemcpyHostToDevice)); }
            CUDA_CHECK(cudaDeviceSynchronize());
            for (std::uint32_t first = 0; first < std::max(tokens, others); first += 5) {
                for (std::size_t p = 0; p < 2; ++p) {
                    if (first >= lengths[p]) { continue; }
                    tower.overlay(prompts[p], first, std::min(5U, lengths[p] - first), static_cast<std::uint16_t*>(rows[p].p) + std::size_t{first} * kTargetHiddenSize, device.stream);
                }
            }
            CUDA_CHECK(cudaStreamSynchronize(device.stream));
            for (std::size_t p = 0; p < 2; ++p) {
                std::vector<std::uint16_t> got(rows[p].bytes / 2);
                CUDA_CHECK(cudaMemcpy(got.data(), rows[p].p, rows[p].bytes, cudaMemcpyDeviceToHost));
                if (got != (p == 0 ? whole : alone)) {
                    std::cerr << "FAILED: alternating prompts change a media row\n";
                    ok = false;
                }
            }
            const std::uint64_t encoded = tower.encoded_runs() - before - needed;
            std::cout << "alternating prompts: " << encoded << " runs encoded, " << needed << " needed\n";
            ok = ok && encoded == needed;
            // The second prompt (one image, one run) computed again from its first token while the device holds only the end
            // of its run: the first prompt's rows lie before it (RX-1449).
            const std::shared_ptr<const std::vector<PromptMedia>> again = std::make_shared<std::vector<PromptMedia>>(*other);
            const auto& at            = again->back().positions;
            const std::uint32_t split = at[at.size() - 2]; // all but the run's last two rows, then one of them
            DeviceBuffer rewound(alone.size() * 2);
            CUDA_CHECK(cudaMemcpy(rewound.p, std::vector<std::uint16_t>(alone.size(), kUntouched).data(), rewound.bytes, cudaMemcpyHostToDevice));
            const auto read = [&](const std::shared_ptr<const std::vector<PromptMedia>>& of, std::uint32_t from, std::uint32_t until, DeviceBuffer& into) {
                tower.overlay(of, from, until - from, static_cast<std::uint16_t*>(into.p) + std::size_t{from} * kTargetHiddenSize, device.stream);
            };
            read(again, 0, split, rewound);
            read(prompts[0], 0, tokens, rows[0]);
            read(again, split, split + 1, rewound);
            read(again, 0, others, rewound);
            CUDA_CHECK(cudaStreamSynchronize(device.stream));
            std::vector<std::uint16_t> got(alone.size());
            CUDA_CHECK(cudaMemcpy(got.data(), rewound.p, rewound.bytes, cudaMemcpyDeviceToHost));
            if (got != alone) {
                std::cerr << "FAILED: a prompt computed again from further back takes another prompt's media rows\n";
                ok = false;
            }
        }
        // Runs encoded in steps ahead of their calls (prepare), two prompts taking turns after every step, one of them gone
        // halfway through a third's: the same rows, no run encoded twice.
        const auto stepped = [&](VisionTower& steps, const std::string& what) {
            const auto other = std::make_shared<std::vector<PromptMedia>>();
            other->push_back(item(v::Kind::Image, 112, 224, 1, 2));
            const std::uint32_t others = other->back().positions.back() + 3;
            const auto alone           = overlaid(steps, other, others, others, device);
            const std::uint64_t start  = steps.encoded_runs();
            (void)overlaid(steps, std::make_shared<std::vector<PromptMedia>>(*media), tokens, 7, device);
            const std::uint64_t needed = steps.encoded_runs() - start + 1;
            const std::array<std::shared_ptr<const std::vector<PromptMedia>>, 2> prompts{std::make_shared<std::vector<PromptMedia>>(*media),
                                                                                        std::make_shared<std::vector<PromptMedia>>(*other)};
            const std::array lengths{tokens, others};
            const std::array wanted{&whole, &alone};
            const std::uint64_t before = steps.encoded_runs();
            std::array<std::uint32_t, 2> at{};
            std::array<std::size_t, 2> units{};
            std::array<DeviceBuffer, 2> rows{DeviceBuffer(whole.size() * 2), DeviceBuffer(alone.size() * 2)};
            for (std::size_t p = 0; p < 2; ++p) { CUDA_CHECK(cudaMemcpy(rows[p].p, std::vector<std::uint16_t>(rows[p].bytes / 2, kUntouched).data(), rows[p].bytes, cudaMemcpyHostToDevice)); }
            while (at[0] < lengths[0] || at[1] < lengths[1]) {
                for (std::size_t p = 0; p < 2; ++p) {
                    if (at[p] >= lengths[p]) { continue; }
                    const std::uint32_t count = std::min(7U, lengths[p] - at[p]);
                    if (++units[p] > 100000) { throw std::runtime_error(what + ": the steps never end"); }
                    if (!steps.prepare(prompts[p], at[p], count, 1, device.stream)) { continue; }
                    steps.overlay(prompts[p], at[p], count, static_cast<std::uint16_t*>(rows[p].p) + std::size_t{at[p]} * kTargetHiddenSize, device.stream);
                    at[p] += count;
                }
            }
            CUDA_CHECK(cudaStreamSynchronize(device.stream));
            for (std::size_t p = 0; p < 2; ++p) {
                std::vector<std::uint16_t> got(rows[p].bytes / 2);
                CUDA_CHECK(cudaMemcpy(got.data(), rows[p].p, rows[p].bytes, cudaMemcpyDeviceToHost));
                if (got != *wanted[p]) {
                    std::cerr << "FAILED: " << what << ": runs in steps give other rows to prompt " << p << '\n';
                    ok = false;
                }
            }
            const std::uint64_t encoded = steps.encoded_runs() - before;
            std::cout << what << ": " << encoded << " runs in steps, " << needed << " needed, " << units[0] << " and " << units[1] << " units\n";
            ok = ok && encoded == needed && units[0] > v::kTowerStages;
            auto gone = std::make_shared<std::vector<PromptMedia>>(*media);
            for (int i = 0; i < 3; ++i) { (void)steps.prepare(gone, 0, tokens, 1, device.stream); }
            gone.reset();
            if (overlaid(steps, std::make_shared<std::vector<PromptMedia>>(*other), others, others, device) != alone) {
                std::cerr << "FAILED: " << what << ": a run left halfway changes the next one\n";
                ok = false;
            }
        };
        stepped(tower, "resident tower");
        // Weights streamed from pinned RAM give the same rows.
        artifact::Binder pinned_binder(reader);
        const auto pinned_bindings = v::request_tower_device(pinned_binder, artifact::Residency::HostPinned);
        const auto pinned_store    = artifact::materialize(reader, std::move(pinned_binder).finish(), device);
        {
            VisionTower streamed(pinned_bindings, pinned_store, 128, device.transfer_stream);
            stepped(streamed, "streamed tower");
            for (int run = 0; run < 2; ++run) {
                if (overlaid(streamed, media, tokens, run == 0 ? tokens : 7U, device) != whole) {
                    std::cerr << "FAILED: a tower streamed from RAM gives other rows\n";
                    ok = false;
                }
            }
        }
        // From 512 patch rows the MLP's first matrix takes its inputs as 4-bit terms, whose planes are padded to whole tiles of 128
        // rows. 520 and 648 rows lie just past a tile, so the padded planes outgrow a buffer sized by the rows; 560 rows do not.
        for (const auto& [height, width, rows] : {std::array{280U, 364U, 520U}, std::array{504U, 252U, 648U}, std::array{280U, 392U, 560U}}) {
            const auto label = std::to_string(width) + " x " + std::to_string(height) + " image, " + std::to_string(rows) + " patch rows";
            try {
                const auto image = std::make_shared<std::vector<PromptMedia>>();
                image->push_back(item(v::Kind::Image, height, width, 1, 3));
                const PromptMedia& picture = image->front();
                require(picture.layout.patch_rows() == rows, "the test's size has other patch rows");
                const std::uint32_t length = picture.positions.back() + 4;
                VisionTower resident(bindings, store, rows);
                const auto got = overlaid(resident, image, length, length, device);
                for (const std::uint32_t at : picture.positions) {
                    const auto row = std::span(got).subspan(std::size_t{at} * kTargetHiddenSize, kTargetHiddenSize);
                    require(std::ranges::all_of(row, [](std::uint16_t w) { return std::isfinite(bf16(w)); }) &&
                                std::ranges::any_of(row, [](std::uint16_t w) { return w != kUntouched; }),
                            "an image row is missing or not finite");
                }
                VisionTower streamed(pinned_bindings, pinned_store, rows, device.transfer_stream);
                require(overlaid(streamed, image, length, length, device) == got, "a tower streamed from RAM gives other rows");
                // The terms against the reference, which multiplies the unrounded BF16 inputs. One size: the reference is slow.
                if (rows == 520) {
                    const auto began = std::chrono::steady_clock::now();
                    const auto want  = reference(bindings, store, picture, false);
                    std::cout << label << ": reference in "
                              << std::chrono::duration<double>(std::chrono::steady_clock::now() - began).count() << " s\n";
                    require(blocks(bindings, store, want, device), "a block differs from the reference");
                }
                std::cout << label << ": encoded, tower buffers " << VisionTower::device_bytes(rows) << " bytes\n";
            } catch (const std::exception& error) {
                std::cerr << "FAILED: " << label << ": " << error.what() << '\n';
                ok = false;
            }
        }
        // The largest image, four encodes; the first also loads kernels. Reported, not checked.
        for (const bool from_ram : {false, true}) {
            VisionTower large(from_ram ? pinned_bindings : bindings, from_ram ? pinned_store : store, kVisionPatchRows, device.transfer_stream);
            DeviceBuffer rows(std::size_t{1024} * kTargetHiddenSize * sizeof(std::uint16_t));
            for (int run = 0; run < 4; ++run) {
                const auto one = std::make_shared<std::vector<PromptMedia>>();
                one->push_back(item(v::Kind::Image, 1792, 1792, 1, 0));
                const std::shared_ptr<const std::vector<PromptMedia>> prompt = one;
                CUDA_CHECK(cudaStreamSynchronize(device.stream));
                const auto began = std::chrono::steady_clock::now();
                large.overlay(prompt, 0, 1024, static_cast<std::uint16_t*>(rows.p), device.stream);
                CUDA_CHECK(cudaStreamSynchronize(device.stream));
                const double wall = std::chrono::duration<double>(std::chrono::steady_clock::now() - began).count();
                const double told = large.take_encode_seconds();
                std::cout << "4,096-token image, " << (from_ram ? "streamed" : "resident") << " weights, encode " << run + 1 << ": " << wall * 1e3
                          << " ms, " << told * 1e3 << " ms of it the tower's\n";
                // The image's rows are copied behind the encode, so the tower's own time is most of the wait and never more.
                if (told < 0.5 * wall || told > wall || large.take_encode_seconds() != 0.0) {
                    std::cout << "FAIL the tower's time\n";
                    ok = false;
                }
            }
            std::cout << "tower buffers " << VisionTower::device_bytes(kVisionPatchRows) / 1048576 << " MiB, "
                      << (from_ram ? VisionTower::streamed_bytes(bindings, reader) : store.stats().device_capacity_bytes) / 1048576
                      << " MiB of weights on the device\n";
        }
        std::cout << (ok ? "OK" : "FAIL") << " Muse vision tower\n";
        return ok ? 0 : 1;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
