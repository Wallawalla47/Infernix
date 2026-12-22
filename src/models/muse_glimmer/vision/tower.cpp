#include "models/muse_glimmer/vision/tower.h"

#include "core/device.h"
#include "models/muse_glimmer/geometry.h"
#include "models/muse_glimmer/vision/cuda_media_scatter.h"

#include <algorithm>
#include <array>
#include <functional>
#include <stdexcept>
#include <type_traits>

namespace infernix::models::muse_glimmer {
namespace {

using namespace vision;

constexpr std::size_t kAlignment = 256;
constexpr MxActivation kActivation = MxActivation::DynamicE4M3; // the checkpoint's: MXFP8 activations in groups of 32

struct Parts {
    std::size_t patches, residual, projected, positions, embed, wide, local, cosine, sine, merge, scratch, codec, tiles;
    std::size_t scratch_elements, codec_bytes, tile_bytes, bytes;
};

Parts plan_parts(std::uint32_t rows) {
    if (rows == 0 || rows % 4 != 0) { throw std::invalid_argument("Muse Glimmer: invalid vision tower capacity"); }
    std::size_t cursor = 0;
    const auto take    = [&](std::size_t bytes) {
        const std::size_t at = cursor;
        cursor               = (at + bytes + kAlignment - 1) / kAlignment * kAlignment;
        return at;
    };
    const std::size_t n = rows;
    const auto need     = cuda_tower_capacity(rows, kActivation);
    Parts p{};
    p.patches          = take(n * kPatchElements);
    p.residual         = take(n * kCudaVisionHidden * sizeof(std::uint16_t));
    p.projected        = take(n / 4 * kTargetHiddenSize * sizeof(std::uint16_t));
    p.positions        = take(kTargetWindow * sizeof(std::uint32_t));
    p.embed            = take(n * sizeof(CudaEmbedRow));
    p.wide             = take((n / 4 + 1) * sizeof(std::int32_t)); // a segment holds one 2 x 2 cell or more
    p.local            = take((n / 4 + 1) * sizeof(std::int32_t));
    p.cosine           = take(n * kCudaVisionDim / 2 * sizeof(std::uint16_t));
    p.sine             = take(n * kCudaVisionDim / 2 * sizeof(std::uint16_t));
    p.merge            = take(n * sizeof(CudaPoolTaps));
    p.scratch_elements = need.bf16_elements;
    p.codec_bytes      = need.codec_bytes;
    p.scratch          = take(p.scratch_elements * sizeof(std::uint16_t));
    p.codec            = take(p.codec_bytes);
    p.tile_bytes       = cuda_attention_workspace_bytes(rows);
    p.tiles            = take(p.tile_bytes);
    p.bytes            = cursor;
    return p;
}

} // namespace

// A tower's weights in pinned RAM. Groups: one a block, then everything outside the blocks, which stays on the device. Block i
// goes through slot i % 2.
class VisionTower::Stream {
public:
    Stream(const TowerBindings& tower, const artifact::MaterializedArtifact& store, cudaStream_t transfer) : transfer_(transfer) {
        if (transfer == nullptr) { throw std::invalid_argument("Muse Glimmer: a streamed vision tower needs a transfer stream"); }
        for (std::size_t g = 0; g <= kTowerLayers; ++g) {
            std::size_t at = 0;
            for (const artifact::ObjectHandle object : objects(tower, g)) {
                const WeightParent& parent = store.pinned_parent(object);
                groups_[g].push_back({parent.data, parent.device, static_cast<std::size_t>(parent.geometry.bytes), at});
                at = aligned(at + groups_[g].back().bytes);
            }
            (g == kTowerLayers ? rest_ : slot_) = std::max(g == kTowerLayers ? rest_ : slot_, at);
        }
        memory_ = DeviceBuffer(rest_ + 2 * slot_);
        for (cudaEvent_t* event : {&landed_[0], &landed_[1], &read_}) {
            CUDA_CHECK(cudaEventCreateWithFlags(event, cudaEventDisableTiming));
        }
        copy(kTowerLayers);
        CUDA_CHECK(cudaStreamSynchronize(transfer_));
    }
    ~Stream() {
        (void)cudaStreamSynchronize(transfer_); // no copy still lands in the slots
        for (const cudaEvent_t event : {landed_[0], landed_[1], read_}) {
            if (event != nullptr) { (void)cudaEventDestroy(event); }
        }
    }
    Stream(const Stream&)            = delete;
    Stream& operator=(const Stream&) = delete;

    // The weights at their places on the device.
    void place(CudaTowerWeights& w) const {
        const auto norm   = [&](CudaVisionNorm& n, std::size_t g) { move(n.weight, g), move(n.bias, g); };
        const auto affine = [&](CudaVisionAffine& a, std::size_t g) { move(a.matrix, g), move(a.bias, g); };
        for (std::size_t i = 0; i < kTowerLayers; ++i) {
            CudaTowerLayer& l = w.layers[i];
            for (CudaVisionAffine* a : {&l.qkv, &l.attention_out, &l.fc1, &l.fc2}) { affine(*a, i); }
            norm(l.norm1, i);
            norm(l.norm2, i);
        }
        for (Weight* m : {&w.embedding.patch, &w.embedding.position, &w.projector.fc1, &w.projector.fc2, &w.projector.output}) {
            move(*m, kTowerLayers);
        }
        norm(w.embedding.pre_norm, kTowerLayers);
        norm(w.projector.post_norm, kTowerLayers);
    }

    // Before block `i` is enqueued on `stream`, i ascending from 0.
    void before(std::size_t i, cudaStream_t stream) {
        if (i == 0) { // past the last encode's blocks
            after(stream);
            upload(0);
            upload(1);
        } else if (i + 1 < kTowerLayers) {
            after(stream); // past block i - 1, its slot's reader
            upload(i + 1);
        }
        CUDA_CHECK(cudaStreamWaitEvent(stream, landed_[i % 2], 0));
    }

    static std::vector<artifact::ObjectHandle> objects(const TowerBindings& tower, std::size_t group) {
        std::vector<artifact::ObjectHandle> out;
        const auto take = [&](const artifact::ParameterReference& p) {
            for (const auto& part : p.binding.parts) {
                if (std::ranges::none_of(out, [&](auto o) { return o.index == part.object.index; })) { out.push_back(part.object); }
            }
        };
        const auto affine = [&](const Affine& a) { take(a.weight), take(a.bias); };
        const Parameters& p = tower.parameters;
        if (group == kTowerLayers) {
            for (const auto* matrix : {&p.patch_embedding, &p.position_embedding, &p.adapter_fc1, &p.adapter_fc2, &p.projection}) {
                take(*matrix);
            }
            affine(p.pre_norm);
            affine(p.post_norm);
            return out;
        }
        const TowerLayer& l = p.layers.at(group);
        take(tower.qkv.at(group).matrix);
        take(tower.qkv.at(group).bias);
        for (const Affine* a : {&l.attention_output, &l.fc1, &l.fc2, &l.norm1, &l.norm2}) { affine(*a); }
        return out;
    }
    static std::size_t aligned(std::size_t bytes) { return (bytes + kAlignment - 1) / kAlignment * kAlignment; }

private:
    struct Object {
        const std::byte *host, *mapped; // its bytes in pinned RAM, and where the device would read them
        std::size_t bytes, at;          // in its group's region
    };
    [[nodiscard]] std::byte* region(std::size_t group) const {
        auto* const base = static_cast<std::byte*>(memory_.p);
        return group == kTowerLayers ? base : base + rest_ + group % 2 * slot_;
    }
    template <class T>
    void move(const T*& p, std::size_t group) const {
        if (p == nullptr) { return; }
        const auto address = reinterpret_cast<std::uintptr_t>(p);
        for (const Object& o : groups_[group]) {
            const auto first = reinterpret_cast<std::uintptr_t>(o.mapped);
            if (address >= first && address < first + o.bytes) {
                p = reinterpret_cast<const T*>(region(group) + o.at + (address - first));
                return;
            }
        }
        throw std::logic_error("Muse Glimmer: a vision weight outside its group");
    }
    void move(Weight& w, std::size_t group) const {
        const auto field = [&](auto& p) {
            const auto* bytes = static_cast<const std::byte*>(static_cast<const void*>(p));
            move(bytes, group);
            p = static_cast<std::remove_reference_t<decltype(p)>>(const_cast<void*>(static_cast<const void*>(bytes)));
        };
        field(w.payload), field(w.qdata), field(w.qhigh), field(w.scales), field(w.escapes);
    }
    void copy(std::size_t group) {
        for (const Object& o : groups_[group]) {
            CUDA_CHECK(cudaMemcpyAsync(region(group) + o.at, o.host, o.bytes, cudaMemcpyHostToDevice, transfer_));
        }
    }
    void after(cudaStream_t stream) {
        CUDA_CHECK(cudaEventRecord(read_, stream));
        CUDA_CHECK(cudaStreamWaitEvent(transfer_, read_, 0));
    }
    void upload(std::size_t block) {
        copy(block);
        CUDA_CHECK(cudaEventRecord(landed_[block % 2], transfer_));
    }

    cudaStream_t transfer_;
    std::array<std::vector<Object>, kTowerLayers + 1> groups_;
    std::size_t slot_ = 0, rest_ = 0;
    DeviceBuffer memory_;
    cudaEvent_t landed_[2] = {}, read_ = nullptr; // a slot's block has landed; the slot's reader is past
};

std::size_t VisionTower::device_bytes(std::uint32_t max_patch_rows) { return plan_parts(max_patch_rows).bytes; }

std::size_t VisionTower::streamed_bytes(const TowerBindings& tower, const artifact::Reader& reader) {
    std::size_t slot = 0, rest = 0;
    for (std::size_t g = 0; g <= kTowerLayers; ++g) {
        std::size_t bytes = 0;
        for (const artifact::ObjectHandle object : Stream::objects(tower, g)) {
            bytes = Stream::aligned(bytes + static_cast<std::size_t>(reader.geometry(object).bytes));
        }
        (g == kTowerLayers ? rest : slot) = std::max(g == kTowerLayers ? rest : slot, bytes);
    }
    return rest + 2 * slot;
}

VisionTower::~VisionTower() = default;

VisionTower::VisionTower(const TowerBindings& tower, const artifact::MaterializedArtifact& store, std::uint32_t max_patch_rows,
                         cudaStream_t transfer)
    : weights_(bind_cuda_tower(tower, store)), max_rows_(max_patch_rows), buffer_(plan_parts(max_patch_rows).bytes) {
    if (tower.qkv.front().matrix.residency == artifact::Residency::HostPinned) {
        streamed_ = std::make_unique<Stream>(tower, store, transfer);
        streamed_->place(weights_);
    }
    const Parts p    = plan_parts(max_patch_rows);
    auto* const base = static_cast<std::byte*>(buffer_.p);
    patches_         = reinterpret_cast<std::uint8_t*>(base + p.patches);
    residual_        = reinterpret_cast<std::uint16_t*>(base + p.residual);
    projected_       = reinterpret_cast<std::uint16_t*>(base + p.projected);
    positions_       = reinterpret_cast<std::uint32_t*>(base + p.positions);
    embed_           = reinterpret_cast<CudaEmbedRow*>(base + p.embed);
    wide_            = reinterpret_cast<std::int32_t*>(base + p.wide);
    local_           = reinterpret_cast<std::int32_t*>(base + p.local);
    cosine_          = reinterpret_cast<std::uint16_t*>(base + p.cosine);
    sine_            = reinterpret_cast<std::uint16_t*>(base + p.sine);
    merge_           = reinterpret_cast<CudaPoolTaps*>(base + p.merge);
    scratch_         = {reinterpret_cast<std::uint16_t*>(base + p.scratch), p.scratch_elements};
    codec_           = {base + p.codec, p.codec_bytes};
    tiles_           = {base + p.tiles, p.tile_bytes};
}

void VisionTower::encode(const PromptMedia& item, std::uint32_t first_group, std::uint32_t groups, cudaStream_t stream) {
    const Layout& layout     = item.layout;
    const std::size_t group  = std::size_t{layout.grid_h} * layout.grid_w, n = group * groups;
    const TowerGrid grid{groups, layout.grid_h, layout.grid_w};
    ++encoded_;
    const std::uint32_t pool = layout.kind == Kind::Video ? kVideoPoolEdge : 1;
    const TowerPlan plan     = make_tower_plan({&grid, 1});
    const auto embed         = make_cuda_embed_schedule(plan);
    const auto wide          = make_cuda_attention_schedule(plan, true);
    const auto local         = make_cuda_attention_schedule(plan, false);
    const auto merge         = make_cuda_merge_schedule(plan, {&grid, 1}, {&pool, 1});
    const auto upload        = [&](auto* to, const auto& from) { upload_pinned(to, from.data(), from.size() * sizeof(from[0]), stream); };
    upload_pinned(patches_, item.patches->data() + first_group * group * layout.patch_bytes(), n * layout.patch_bytes(), stream);
    upload(embed_, embed);
    upload(wide_, wide.bounds);
    upload(local_, local.bounds);
    upload(cosine_, local.cos); // both schedules share the rows' rotation
    upload(sine_, local.sin);
    upload(merge_, merge.taps);
    const auto segments = [](std::int32_t* at, const auto& schedule) {
        return Tensor(at, DType::I32, {static_cast<std::int32_t>(schedule.bounds.size())});
    };
    const CudaVisionGeometry geometry{.embed_schedule = embed_,
                                      .global         = segments(wide_, wide),
                                      .window         = segments(local_, local),
                                      .cosine         = cosine_,
                                      .sine           = sine_,
                                      .merge_schedule = merge_,
                                      .rows           = static_cast<std::uint32_t>(n),
                                      .patch_bytes    = layout.patch_bytes(),
                                      .projected      = merge.projected_rows};
    WorkspaceArena tiles(DeviceSpan{tiles_.data(), tiles_.size()});
    std::function<void(std::size_t)> before;
    if (streamed_) { before = [&](std::size_t block) { streamed_->before(block, stream); }; }
    cuda_tower_encode(weights_, geometry, patches_, residual_, projected_, kActivation, scratch_, codec_, tiles, stream, before);
}

void VisionTower::park(cudaStream_t stream) {
    const auto dropped = [](const ParkedRun& p) { return p.run.media.expired(); };
    if (std::ranges::any_of(parked_, dropped)) {
        CUDA_CHECK(cudaStreamSynchronize(stream)); // the copies of their rows
        std::erase_if(parked_, dropped);
    }
    if (held_.media.expired() || held_.next >= held_.rows) { return; }
    const std::size_t bytes = (held_.rows - held_.next) * kTargetHiddenSize * sizeof(*projected_);
    ParkedRun& to           = parked_.emplace_back(ParkedRun{held_, PinnedHostBuffer(bytes)});
    CUDA_CHECK(cudaMemcpyAsync(to.rows.data(), projected_ + held_.next * kTargetHiddenSize, bytes, cudaMemcpyDeviceToHost, stream));
}

bool VisionTower::unpark(const std::shared_ptr<const std::vector<PromptMedia>>& media, std::size_t index, std::uint32_t group,
                         std::size_t row, cudaStream_t stream) {
    const auto at = std::ranges::find_if(parked_, [&](const ParkedRun& p) {
        return p.run.media.lock() == media && p.run.index == index && p.run.group == group;
    });
    if (at == parked_.end()) { return false; }
    const bool holds = row >= at->run.next; // a prompt computed again from further back encodes again
    if (holds) {
        const std::size_t bytes = (at->run.rows - at->run.next) * kTargetHiddenSize * sizeof(*projected_);
        CUDA_CHECK(cudaMemcpyAsync(projected_ + at->run.next * kTargetHiddenSize, at->rows.data(), bytes, cudaMemcpyHostToDevice, stream));
        held_      = at->run;
        held_.from = held_.next;
    }
    CUDA_CHECK(cudaStreamSynchronize(stream)); // the copies of the rows being dropped
    parked_.erase(at);
    return holds;
}

void VisionTower::overlay(const std::shared_ptr<const std::vector<PromptMedia>>& media, std::uint32_t first, std::uint32_t count,
                          std::uint16_t* embeddings, cudaStream_t stream) {
    if (!media) { return; }
    for (std::size_t i = 0; i < media->size(); ++i) {
        const PromptMedia& item = (*media)[i];
        const Layout& layout    = item.layout;
        const auto& at          = item.positions;
        const auto begin = static_cast<std::size_t>(std::ranges::lower_bound(at, first) - at.begin());
        const auto end   = static_cast<std::size_t>(std::ranges::lower_bound(at, first + count) - at.begin());
        if (begin == end) { continue; }
        const std::size_t group = std::size_t{layout.grid_h} * layout.grid_w;
        if (group == 0 || group > max_rows_ || layout.tokens_per_group == 0 || !item.patches ||
            item.patches->size() != layout.packed_bytes() || at.size() != layout.projected_tokens()) {
            throw std::invalid_argument("Muse Glimmer: a prompt's media disagree with its tokens");
        }
        // Runs lie on a fixed grid of groups, whatever the calls that read them.
        const std::uint32_t run_groups = std::max(1U, static_cast<std::uint32_t>(max_rows_ / group));
        const std::size_t run_tokens   = std::size_t{run_groups} * layout.tokens_per_group;
        for (std::size_t row = begin; row < end;) {
            const auto run          = static_cast<std::uint32_t>(row / run_tokens) * run_groups;
            const std::size_t base  = std::size_t{run} * layout.tokens_per_group;
            const std::size_t until = std::min(end, base + run_tokens);
            // A prompt computed again from further back may want rows the held run came back without.
            if (held_.media.lock() != media || held_.index != i || held_.group != run || row - base < held_.from) {
                park(stream);
                held_ = {}; // a failed encode holds nothing
                const std::uint32_t groups = std::min(run_groups, layout.grid_t - run);
                if (!unpark(media, i, run, row - base, stream)) {
                    encode(item, run, groups, stream);
                    held_ = {media, i, run, 0, std::size_t{groups} * layout.tokens_per_group};
                }
            }
            const auto rows = static_cast<std::uint32_t>(until - row);
            upload_pinned(positions_, at.data() + row, rows * sizeof(std::uint32_t), stream);
            cuda_scatter_vision_prefill(projected_ + (row - base) * kTargetHiddenSize, positions_, embeddings, rows, first, count,
                                        stream);
            held_.next = until - base;
            row = until;
        }
    }
}

} // namespace infernix::models::muse_glimmer
