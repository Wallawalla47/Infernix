#include "models/mistral5/execution/vision.h"

#include "core/layout.h"
#include "infernix/ops/gelu.h"
#include "infernix/ops/residual_add.h"
#include "infernix/ops/silu_mul.h"
#include "infernix/ops/softmax_attention.h"
#include "infernix/ops/vision_patches.h"
#include "infernix/ops/vision_rope.h"
#include "models/mistral5/execution/projection.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <type_traits>

namespace infernix::models::mistral5 {
namespace {

constexpr int H = 2048, F = 6144, D = 128, N = 16, E = 3072;
constexpr float eps = 1e-5F;

Weight at(Weight matrix, void* address) {
    matrix.payload = matrix.qdata = address;
    return matrix;
}

// Only the layer transfers run on the side stream. A weight is
// consumed on compute after loaded, and overwritten after slot_free.
template<class Arena>
VisionLayer stage(Arena& work, const VisionLayer& layer, cudaStream_t stream) {
    const auto copy = [&](const void* src, std::size_t bytes) {
        auto region = work.alloc_bytes(bytes);
        if constexpr (std::is_same_v<Arena, WorkspaceArena>) {
            CUDA_CHECK(cudaMemcpyAsync(region.data, src, bytes, cudaMemcpyHostToDevice, stream));
        }
        return region.data;
    };
    const auto norm = [&](Tensor tensor) {
        tensor.data = copy(tensor.data, tensor.bytes());
        return tensor;
    };
    const auto weight = [&](const Weight& w) { return at(w, copy(w.qdata, w.payload_bytes)); };
    return {norm(layer.attention_norm), weight(layer.qkv), weight(layer.output),
            norm(layer.ffn_norm), weight(layer.gate_up), weight(layer.down)};
}

// Blocks [progress->blocks, end), after the patch embedding or the rows a step before left, and with the last one the projector.
template<class Arena>
void encode(const VisionTower& tower, int cells, const Tensor& rope, const ProcessedImage* image,
            Tensor& out, Arena& work, VisionEvents* events, DeviceContext* device, VisionProgress* progress, int end,
            Tensor trace = {}) {
    constexpr bool run = std::is_same_v<Arena, WorkspaceArena>;
    const auto stream = device ? device->stream : nullptr;
    const int n = cells * 4;
    const auto tap = [&](int i, const Tensor& t) {
        if (trace.data) {
            CUDA_CHECK(cudaMemcpyAsync(trace.slice(2, i, 1).data, t.data, t.bytes(), cudaMemcpyDeviceToDevice, stream));
        }
    };
    auto frame = work.scope();
    Tensor positions = work.alloc(DType::I32, {2, n});
    Tensor x = work.alloc(DType::BF16, {H, n});
    const int first = progress ? progress->blocks : 0;
    const auto project = [&](const Tensor& input, const Weight& w, Tensor& output, int count) {
        project_columns(input, w, output, count, ops::LinearPolicy::A16Only, false, work, stream);
    };
    const auto norm = [&](const Tensor& input, Tensor weights, float epsilon, Tensor& output) {
        auto local = work.scope();
        if (tower.offload) {
            auto staged = work.alloc(DType::BF16, {H});
            if constexpr (run) {
                CUDA_CHECK(cudaMemcpyAsync(staged.data, weights.data, H * 2, cudaMemcpyHostToDevice, stream));
            }
            weights = staged;
        }
        if constexpr (run) { ops::pixtral_rmsnorm(input, weights, epsilon, output, stream); }
    };
    if (first) {
        if constexpr (run) {
            const auto* saved = static_cast<const std::byte*>(progress->rows.value().data());
            CUDA_CHECK(cudaMemcpyAsync(x.data, saved, x.bytes(), cudaMemcpyHostToDevice, stream));
            CUDA_CHECK(cudaMemcpyAsync(positions.data, saved + x.bytes(), positions.bytes(), cudaMemcpyHostToDevice, stream));
        }
    } else {
        auto patch = work.scope();
        Tensor patches = work.alloc(DType::BF16, {640, n});
        {
            auto upload = work.scope();
            Tensor pixels = work.alloc(DType::FP32, {588, n});
            if constexpr (run) {
                const auto& grid = image->grid;
                pixels = pixels.view({grid.width(), grid.height(), 3});
                CUDA_CHECK(cudaMemcpyAsync(pixels.data, image->pixels.data(), pixels.bytes(),
                                           cudaMemcpyHostToDevice, stream));
                ops::pixtral_patches(pixels, patches, positions, stream);
            }
        }
        // Only pad the row pitch. The artifact's logical matrix
        // stays BF16 [2048,588] and every padding product is zero.
        auto padded = work.alloc(DType::BF16, {640, H});
        auto matrix = at(tower.patch, padded.data);
        matrix.shape[1] = matrix.padded_shape[1] = matrix.k = 640;
        matrix.payload_bytes = H * 640 * 2;
        if constexpr (run) {
            CUDA_CHECK(cudaMemsetAsync(padded.data, 0, padded.bytes(), stream));
            CUDA_CHECK(cudaMemcpy2DAsync(padded.data, 640 * 2, tower.patch.qdata, 588 * 2, 588 * 2, H,
                                         tower.offload ? cudaMemcpyHostToDevice : cudaMemcpyDeviceToDevice, stream));
        }
        Tensor embedded = work.alloc(DType::BF16, {H, n});
        project(patches, matrix, embedded, n);
        tap(0, embedded);
        norm(embedded, tower.pre_norm, eps, x);
        tap(1, x);
    }
    {
        auto tower_scope = work.scope();
        DeviceSpan banks[2]{};
        if (tower.offload) {
            WorkspaceLayoutBuilder spec;
            (void)stage(spec, tower.layers.front(), nullptr);
            for (auto& bank : banks) { bank = work.alloc_bytes(spec.peak_bytes()); }
            if constexpr (run) {
                events->even_free.record(stream);
                events->odd_free.record(stream);
            }
        }
        for (int i = first; i < (run ? end : 1); ++i) {
            auto body = work.scope();
            auto layer = tower.layers[i];
            CudaCompletionEvent* released = nullptr;
            if constexpr (run) {
                if (tower.offload) {
                    released = i % 2 ? &events->odd_free : &events->even_free;
                    const auto copy = device->transfer_stream;
                    released->wait(copy);
                    WorkspaceArena slot(banks[i % 2]);
                    layer = stage(slot, layer, copy);
                    events->loaded.record(copy);
                    events->loaded.wait(stream);
                }
            }
            Tensor z = work.alloc(DType::BF16, {H, n});
            Tensor delta = work.alloc(DType::BF16, {H, n});
            {
                auto attention = work.scope();
                if constexpr (run) { ops::pixtral_rmsnorm(x, layer.attention_norm, eps, z, stream); }
                Tensor qkv = work.alloc(DType::BF16, {3 * H, n});
                project(z, layer.qkv, qkv, n);
                Tensor joined = work.alloc(DType::BF16, {H, n});
                if constexpr (run) {
                    const auto part = [&](int j) {
                        Tensor t(static_cast<std::uint16_t*>(qkv.data) + j * H, DType::BF16, {D, N, n});
                        t.nb[2] = 3 * H * 2;
                        return t;
                    };
                    auto q = part(0), k = part(1), v = part(2);
                    if (!i) {
                        tap(2, z);
                        tap(3, qkv);
                    }
                    ops::vision_rope(q, k, positions, rope, stream);
                    if (!i) { tap(6, qkv); }
                    Tensor attended = joined.view({D, N, n});
                    ops::softmax_attention(q, k, v, {D, N, N}, static_cast<float>(1.0 / std::sqrt(double(D))),
                                           work, attended, stream);
                }
                project(joined, layer.output, delta, n);
                if constexpr (run) { ops::residual_add(delta, x, stream); }
                if (!i) {
                    tap(9, joined);
                    tap(10, x);
                }
            }
            if constexpr (run) { ops::pixtral_rmsnorm(x, layer.ffn_norm, eps, z, stream); }
            Tensor active = work.alloc(DType::BF16, {F, n});
            {
                auto gate = work.scope();
                Tensor pair = work.alloc(DType::BF16, {2 * F, n});
                project(z, layer.gate_up, pair, n);
                if constexpr (run) {
                    ops::silu_mul(pair.slice(0, 0, F), pair.slice(0, F, F), active, stream);
                }
            }
            project(active, layer.down, delta, n);
            if constexpr (run) {
                if (released) { released->record(stream); }
                ops::residual_add(delta, x, stream);
                tap(11 + i, x);
            }
        }
    }
    if constexpr (run) {
        progress->blocks = end;
        if (end < kPixtralLayers) {
            if (!progress->rows) { progress->rows.emplace(x.bytes() + positions.bytes()); }
            auto* saved = static_cast<std::byte*>(progress->rows->data());
            CUDA_CHECK(cudaMemcpyAsync(saved, x.data, x.bytes(), cudaMemcpyDeviceToHost, stream));
            CUDA_CHECK(cudaMemcpyAsync(saved + x.bytes(), positions.data, positions.bytes(), cudaMemcpyDeviceToHost, stream));
            return;
        }
    }
    Tensor hidden = work.alloc(DType::BF16, {H, cells});
    const auto adapter = [&](const Tensor& input, Weight matrix, Tensor& result) {
        auto local = work.scope();
        if (tower.offload) {
            const auto region = work.alloc_bytes(matrix.payload_bytes);
            if constexpr (run) {
                CUDA_CHECK(cudaMemcpyAsync(region.data, matrix.qdata, matrix.payload_bytes,
                                           cudaMemcpyHostToDevice, stream));
            }
            matrix = at(matrix, region.data);
        }
        project(input, matrix, result, cells);
    };
    {
        auto merger = work.scope();
        Tensor merged = work.alloc(DType::BF16, {4 * H, cells});
        {
            auto local = work.scope();
            Tensor normalized = work.alloc(DType::BF16, {H, n});
            norm(x, tower.merge_norm, tower.projector_eps, normalized);
            if constexpr (run) {
                const auto& g = image->grid;
                tap(41, normalized);
                auto packed = merged.view({4 * H, g.cols, g.rows});
                ops::pixtral_merge(normalized.view({H, 2 * g.cols, 2 * g.rows}), packed, stream);
                tap(42, merged);
            }
        }
        adapter(merged, tower.merge, hidden);
    }
    Tensor projected = work.alloc(DType::BF16, {E, cells});
    adapter(hidden, tower.adapter_in, projected);
    if constexpr (run) { ops::gelu(projected, ops::GeluMode::Tanh, stream); }
    adapter(projected, tower.adapter_out, out);
}

} // namespace

std::size_t vision_workspace_bytes(const VisionTower& tower, int max_cells) {
    if (max_cells < 1 || max_cells > 55 * 55) { throw std::invalid_argument("Pixtral grid capacity"); }
    WorkspaceLayoutBuilder plan;
    Tensor out;
    encode(tower, max_cells, {}, nullptr, out, plan, nullptr, nullptr, nullptr, kPixtralLayers);
    return plan.peak_bytes();
}

int vision_step_blocks(std::int64_t cells) noexcept {
    // Over T patches a block's attention is 4 H T^2 operations, its projections 26 H^2 T.
    const auto work = [](double patches) { return patches * (patches + 6.5 * H); };
    return static_cast<int>(std::max(1.0, work(4.0 * 55 * 55) / work(4.0 * static_cast<double>(cells))));
}

void vision_forward(const VisionTower& tower, const Tensor& rope, const ProcessedImage& image, Tensor& out,
                    WorkspaceArena& work, VisionEvents& events, DeviceContext& device, Tensor trace) {
    VisionProgress whole;
    (void)vision_step(tower, rope, image, out, work, events, device, whole, kPixtralLayers, trace);
}

bool vision_step(const VisionTower& tower, const Tensor& rope, const ProcessedImage& image, Tensor& out, WorkspaceArena& work,
                 VisionEvents& events, DeviceContext& device, VisionProgress& progress, int blocks, Tensor trace) {
    const auto& grid = image.grid;
    if (grid.rows < 1 || grid.rows > 55 || grid.cols < 1 || grid.cols > 55 || grid.cell != 28 ||
        image.pixels.size() != 3ULL * grid.width() * grid.height() || out.dtype != DType::BF16 ||
        out.ne[0] != E || out.ne[1] != grid.cells() || out.ne[2] != 1 || out.ne[3] != 1 || !out.is_contiguous()) {
        throw std::invalid_argument("Pixtral image or feature extent");
    }
    if (trace.data && (trace.dtype != DType::BF16 || trace.ne[0] != H || trace.ne[1] != 4 * grid.cells() ||
                       trace.ne[2] != 43 || trace.ne[3] != 1 || !trace.is_contiguous())) {
        throw std::invalid_argument("Pixtral trace extent");
    }
    if (progress.blocks < 0 || progress.blocks >= kPixtralLayers || blocks < 1) { throw std::invalid_argument("Pixtral step"); }
    const int end = std::min(kPixtralLayers, progress.blocks + blocks);
    encode(tower, static_cast<int>(grid.cells()), rope, &image, out, work, &events, &device, &progress, end, trace);
    return end == kPixtralLayers;
}

} // namespace infernix::models::mistral5
