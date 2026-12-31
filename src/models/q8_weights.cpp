#include "models/q8_weights.h"

#include "core/device.h"
#include "infernix/ops/load_weight.h"
#include "infernix/ops/q8_g32.h"

#include <array>
#include <algorithm>
#include <limits>
#include <chrono>
#include <stdexcept>
#include <utility>

namespace infernix::models {
namespace {

std::uint64_t align_256(std::uint64_t bytes) { return (bytes + 255) / 256 * 256; }

WeightGeometry q8_geometry(const WeightGeometry& source, Q8Order order) {
    const std::array<std::uint64_t, 2> shape{source.shape[0], source.shape[1]};
    return weight_geometry(QType::Q8_G32_FP16, order == Q8Order::Tiles16 ? QuantLayout::Q8Tiles16 : QuantLayout::RowSplit,
                           shape);
}

} // namespace

std::uint64_t q8_bytes(const WeightGeometry& geometry, Q8Order order) {
    return align_256(q8_geometry(geometry, order).bytes);
}

Q8Weights quantize_q8_objects(const artifact::MaterializedArtifact& backing, const std::vector<Q8Object>& objects,
                              DeviceContext& device) {
    Q8Weights out;
    if (objects.empty()) { return out; }
    const auto start = std::chrono::steady_clock::now();
    struct Item {
        const WeightParent* source;
        WeightGeometry geometry;
        std::uint64_t offset;
        Q8Order order;
    };
    std::vector<Item> items;
    std::uint64_t total = 0;
    for (const auto& object : objects) {
        const WeightParent& parent = backing.device_parent(object.handle);
        const WeightGeometry& g    = parent.geometry;
        if (g.format != QType::BF16 || g.layout != QuantLayout::Contiguous || g.shape.size() != 2 || g.shape[1] % 32 != 0 ||
            parent.device == nullptr || (object.order == Q8Order::Tiles16 && g.shape[0] % 16 != 0)) {
            throw std::invalid_argument("q8 weights: a device-resident contiguous BF16 [n, k] matrix (k a multiple of 32; "
                                        "n of 16 in q8_tiles16 order) is needed");
        }
        items.push_back({&parent, q8_geometry(g, object.order), total, object.order});
        total += align_256(items.back().geometry.bytes);
        out.source_bytes += g.bytes;
    }
    out.storage = DeviceBuffer(total);
    DeviceBuffer invalid(sizeof(std::uint32_t)); // shared by all three orders: nonfinite values and FP16 scale overflow
    invalid.fill();
    for (const auto& item : items) {
        const WeightGeometry& g = item.source->geometry;
        Weight source;
        source.qdata  = item.source->device;
        source.qtype  = QType::BF16;
        source.layout = QuantLayout::Contiguous;
        source.ndim   = 2;
        source.n = source.shape[0] = source.padded_shape[0] = static_cast<std::int32_t>(g.shape[0]);
        source.k = source.shape[1] = source.padded_shape[1] = static_cast<std::int32_t>(g.shape[1]);
        auto* at = static_cast<std::byte*>(out.storage.p) + item.offset;
        if (item.order == Q8Order::ConverterRows) {
            ops::q8_g32_canonical_v1(static_cast<const std::uint16_t*>(source.qdata), source.n, source.k,
                                     reinterpret_cast<std::int8_t*>(at),
                                     reinterpret_cast<std::uint16_t*>(at + item.geometry.scale_offset),
                                     static_cast<std::uint32_t*>(invalid.p), device.stream);
        } else if (item.order == Q8Order::Tiles16) {
            (void)ops::quantize_bf16_q8_g32_tiles16(source, at, at + item.geometry.scale_offset, device.stream, static_cast<std::uint32_t*>(invalid.p));
        } else {
            (void)ops::quantize_bf16_q8_g32(source, at, at + item.geometry.scale_offset, device.stream, static_cast<std::uint32_t*>(invalid.p));
        }
        auto parent      = std::make_unique<WeightParent>();
        parent->geometry = item.geometry;
        parent->data     = at;
        parent->device   = at;
        out.replaced.emplace(item.source, parent.get());
        out.parents.push_back(std::move(parent));
    }
    CUDA_CHECK(cudaStreamSynchronize(device.stream));
    std::uint32_t error = 0;
    invalid.copy_to_host(&error, sizeof(error));
    if (error != 0) { throw artifact::ArtifactError("8-bit weights: a matrix holds values that do not convert"); }
    out.seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
    return out;
}

void repoint(WeightView& view, const Q8Weights& q8) {
    for (auto& part : view.parts) {
        if (const auto found = q8.replaced.find(part.parent); found != q8.replaced.end()) { part.parent = found->second; }
    }
}

namespace {

constexpr std::size_t kTileLimit = 16U << 20;

std::size_t rows_per_tile(const WeightGeometry& g) {
    const auto stride = g.shape[1] * 2 + (g.format == QType::FP8_E4M3FN_G32_E8M0 ? g.shape[1] / 16 : 0);
    const std::size_t rows = (kTileLimit / stride) & ~std::size_t{15};
    if (!rows) { throw artifact::ArtifactError("load form: one row group exceeds the staging slot"); }
    return std::min<std::size_t>(g.shape[0], rows);
}

void read_scales(const artifact::Reader& reader, const std::vector<artifact::Part>& parts,
                 std::uint64_t skip, std::span<std::byte> out) {
    for (const auto& part : parts) {
        const auto count = part.end - part.begin;
        if (skip >= count) {
            skip -= count;
            continue;
        }
        const auto& tensor = reader.directory().tensor(part.object);
        const auto n = std::min<std::size_t>(out.size(), 2 * (count - skip));
        reader.read_into(tensor.offset + 2 * (part.begin + skip), out.first(n));
        out = out.subspan(n);
        if (out.empty()) { return; }
        skip = 0;
    }
    throw artifact::ArtifactError("load form: missing scale words");
}

struct LoadSlot {
    PinnedHostBuffer host;
    DeviceBuffer device;
    CudaCompletionEvent done;
    bool busy = false;

    static constexpr std::size_t kPage = 4096;
    LoadSlot(std::size_t bytes, DeviceContext& ctx) : host(bytes + 3 * kPage), device(bytes), done(ctx) {}

    // Reads `bytes` at the artifact's `offset` into the pinned buffer and returns where they begin there. Objects begin at multiples of
    // 256 bytes: the pages that cover them are read, straight from the drive and with many blocks in flight.
    std::byte* read(const artifact::Reader& reader, std::uint64_t offset, std::size_t bytes) {
        const auto base     = reinterpret_cast<std::uintptr_t>(host.data());
        auto* const at      = static_cast<std::byte*>(host.data()) + (kPage - base % kPage) % kPage;
        const auto segments = reader.segments(offset, bytes);
        if (segments.size() != 1) { // across two files
            reader.read_into(offset, {at, bytes});
            return at;
        }
        const std::uint64_t first = segments[0].file_offset / kPage * kPage;
        const auto skip           = static_cast<std::size_t>(segments[0].file_offset - first);
        if (reader.read_direct(segments[0].file_index, first, {at, (skip + bytes + kPage - 1) / kPage * kPage}) < skip + bytes) {
            throw artifact::ArtifactError("a weight's bytes end before their file does");
        }
        return at + skip;
    }
};

} // namespace

void LoadMatrixPlan::add(const artifact::Reader& reader, std::span<const artifact::Use* const> uses,
                         artifact::LoadForm form, const artifact::Use* bf16_prefix) {
    LoadMatrix item;
    std::uint64_t cursor = 0;
    const bool mx = form == artifact::LoadForm::Mxfp8Stored;
    const auto append = [&](const artifact::Use& use) {
        const auto& binding = reader.directory().bindings.at(use.parameter);
        for (const auto& part : binding.parts) {
            if (!cursor) { item.object = part.object; }
            if (item.object != part.object || cursor != part.begin) {
                throw artifact::ArtifactError(use.parameter + ": expected consecutive rows of one parent");
            }
            cursor = part.end;
        }
    };
    if (bf16_prefix) { append(*bf16_prefix); }
    const auto prefix = cursor;
    for (const auto* use : uses) {
        if (!use || std::find(use->load_forms.begin(), use->load_forms.end(), form) == use->load_forms.end()) {
            throw artifact::ArtifactError("load form not declared for every projection");
        }
        append(*use);
        if (mx) {
            const auto& aux = use->auxiliaries.at(std::string(artifact::kLoadFormScaleRole));
            for (const auto& part : aux.parts) {
                (void)reader.geometry(part.object);
                item.scales.push_back(part);
            }
        }
    }
    if (cursor == prefix) { throw artifact::ArtifactError("load form: empty matrix"); }
    const auto& g = reader.geometry(item.object);
    if (g.format != QType::BF16 || g.layout != QuantLayout::Contiguous || g.shape.size() != 2 ||
        cursor != g.elements || g.shape[1] % 32 || g.shape[1] > std::numeric_limits<int>::max()) {
        throw artifact::ArtifactError("load form: expected a complete group-aligned BF16 parent");
    }
    if (prefix % g.shape[1]) { throw artifact::ArtifactError("load form: partial prefix row"); }
    item.prefix_bytes = 2 * prefix;
    const std::array<std::uint64_t, 2> shape{(cursor - prefix) / g.shape[1], g.shape[1]};
    item.geometry = mx ? weight_geometry(QType::FP8_E4M3FN_G32_E8M0, QuantLayout::G32ScaleRows16, shape)
                       : weight_geometry(QType::Q8_G32_FP16, QuantLayout::RowSplit, shape);
    for (const auto& existing : matrices) {
        if (existing.object == item.object) { throw artifact::ArtifactError("duplicate load-form parent"); }
    }
    const auto rows = rows_per_tile(item.geometry);
    const auto need = rows * (2 * g.shape[1] + (mx ? g.shape[1] / 16 : 0));
    const auto before = align_256(item.prefix_bytes);
    const auto size = align_256(item.geometry.bytes);
    const auto limit = std::numeric_limits<std::size_t>::max();
    if (before < item.prefix_bytes || size < item.geometry.bytes || bytes > limit - before ||
        bytes + before > limit - size) {
        throw artifact::ArtifactError("load form: allocation overflow");
    }
    item.offset = bytes + before;
    matrices.push_back(std::move(item));
    bytes += before + size;
    slot_bytes = std::max<std::size_t>(slot_bytes, need);
}

LoadedMatrices load_matrices(const artifact::Reader& reader, const LoadMatrixPlan& plan,
                             DeviceContext* device, std::stop_token stop) {
    LoadedMatrices out;
    if (plan.matrices.empty()) { return out; }
    const auto check_stop = [&] {
        if (stop.stop_requested()) { throw std::runtime_error("weight conversion cancelled"); }
    };
    check_stop();
    if (device) { out.storage = DeviceBuffer(plan.bytes); }
    else { out.reservation = std::make_unique<AddressReservation>(plan.bytes); }
    auto* base = device ? static_cast<std::byte*>(out.storage.p) : out.reservation->data();
    for (const auto& item : plan.matrices) {
        auto& parent = out.parents[item.object.index];
        parent.geometry = item.geometry;
        parent.data = parent.device = base + item.offset;
        if (item.prefix_bytes) {
            auto& prefix = out.prefixes[item.object.index];
            const auto k = item.geometry.shape[1];
            const std::array<std::uint64_t, 2> shape{item.prefix_bytes / 2 / k, k};
            prefix.geometry = weight_geometry(QType::BF16, QuantLayout::Contiguous, shape);
            prefix.data = prefix.device = parent.data - align_256(item.prefix_bytes);
        }
    }
    if (!device) { return out; }

    LoadSlot slots[] = {{plan.slot_bytes, *device}, {plan.slot_bytes, *device}};
    DeviceBuffer status(sizeof(std::uint32_t));
    status.fill();
    auto stream = device->stream;
    int next = 0;
    const auto acquire = [&]() -> LoadSlot& {
        check_stop();
        auto& slot = slots[next];
        next ^= 1;
        if (slot.busy) { slot.done.synchronize(); }
        return slot;
    };
    try {
        for (const auto& item : plan.matrices) {
            const auto& source = reader.directory().tensor(item.object);
            const auto& g = item.geometry;
            const int k = static_cast<int>(g.shape[1]);
            const bool mx = g.format == QType::FP8_E4M3FN_G32_E8M0;
            const auto step = rows_per_tile(g);
            for (std::size_t at = 0; at < item.prefix_bytes; at += plan.slot_bytes) {
                auto& slot = acquire();
                const auto count = std::min<std::size_t>(plan.slot_bytes, item.prefix_bytes - at);
                auto* host = slot.read(reader, source.offset + at, count);
                upload_pinned(base + item.offset - align_256(item.prefix_bytes) + at, host, count, stream);
                slot.done.record(stream);
                slot.busy = true;
            }
            for (std::size_t row = 0; row < g.shape[0]; row += step) {
                auto& slot = acquire();
                const auto n = std::min<std::size_t>(step, g.shape[0] - row);
                const auto bytes = 2 * n * k;
                const auto scales = mx ? bytes / 32 : 0;
                auto* host = slot.read(reader, source.offset + item.prefix_bytes + row * k * 2, bytes);
                if (mx) { read_scales(reader, item.scales, row * k / 32, {host + bytes, scales}); }
                upload_pinned(slot.device.p, host, bytes + scales, stream);
                const auto* src = static_cast<const std::uint16_t*>(slot.device.p);
                auto* codes = base + item.offset + row * g.code_bytes_per_row;
                auto* scale = base + item.offset + g.scale_offset + row * g.scale_bytes_per_row;
                auto* error = static_cast<std::uint32_t*>(status.p);
                if (mx) {
                    ops::mxfp8_stored_v1(src, src + n * k, static_cast<int>(n), k,
                                          reinterpret_cast<std::uint8_t*>(codes),
                                          reinterpret_cast<std::uint8_t*>(scale), error, stream);
                } else {
                    ops::q8_g32_canonical_v1(src, static_cast<int>(n), k, reinterpret_cast<std::int8_t*>(codes),
                                             reinterpret_cast<std::uint16_t*>(scale), error, stream);
                }
                slot.done.record(stream);
                slot.busy = true;
            }
        }
        device->synchronize();
    } catch (...) {
        // Even when a read or launch fails, queued uploads can still
        // reference a slot. Drain before releasing either ring or result.
        device->synchronize();
        throw;
    }
    std::uint32_t error = 0;
    status.copy_to_host(&error, sizeof(error));
    if (error) { throw artifact::ArtifactError("invalid weights or scales in load-time conversion"); }
    check_stop();
    return out;
}

} // namespace infernix::models
