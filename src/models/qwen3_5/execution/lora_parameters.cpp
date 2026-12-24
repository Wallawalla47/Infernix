#include "models/qwen3_5/execution/lora_parameters.h"

#include "infernix/ops/attn_input_proj.h"
#include "infernix/ops/gdn_input_proj.h"
#include "infernix/ops/linear_add.h"
#include "infernix/ops/linear_swiglu.h"
#include "artifact/peft_lora.h"
#include "infernix/ops/lossless_lora.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <initializer_list>
#include <map>
#include <stdexcept>
#include <span>
#include <string>
#include <utility>
#include <vector>

namespace infernix::models::qwen3_5::execution {
namespace {

// Round to the nearest BF16, ties to even; a finite value that overflows to infinity is refused (RX-943).
std::uint16_t bf16_rn(float value) { return artifact::peft_factor_to_bf16(value); }

// One site's factor regions in the device buffer, in elements: A at `a` ([a_rows, K]), B at `b` ([parent rows,
// rank]); `rank` is the site's padded rank (the largest of its modules', rounded up to 16) and each stacked module's
// U rows start at a multiple of it. A region marked fresh is the first of its contents: that site uploads it.
// A site whose modules hold both a loop update's and a --lora adapter's parts has a two-part B
// (ops::LoraAddend::split): the update's columns [0, split) at `b` ([parent rows, split]), the adapter's at `b2`
// ([parent rows, rank - split]), which the visits of one stored layer share (the adapter's A rows from row `split` of
// each module's block).
struct SiteLayout {
    std::uint64_t a = 0, b = 0, b2 = 0; // element offsets
    std::int32_t a_rows = 0, rank = 0, split = 0;
    bool a_fresh = false, b_fresh = false, b2_fresh = false;
};

// The factor buffer's layout. A region is reserved under a key naming what fills it (the site's form and rank, and
// per stacked module the tensors its A or B is read from with B's folded scales), so equal factors share one region
// and one upload: a loop visit's A on every pass and in the depth variants, and a site two bindings adapt alike.
class Packer {
public:
    struct Region {
        std::uint64_t at = 0;
        bool fresh       = false;
    };

    Region reserve(const std::string& key, std::uint64_t elements) {
        const auto [it, inserted] = regions_.try_emplace(key, size_);
        if (inserted) { size_ += (elements + 127) / 128 * 128; } // keep every region 256-byte aligned
        return {it->second, inserted};
    }

    std::uint64_t size() const noexcept { return size_; }

private:
    std::map<std::string, std::uint64_t> regions_;
    std::uint64_t size_ = 0;
};

// One part of a module's factors (LoraPart): a module read from its binding's file alone is one part, the loop
// update's (lora false) with the binding's rank scales.
struct FactorPart {
    const artifact::SafetensorsFile* file = nullptr;
    const std::string* a_tensor           = nullptr;
    const std::string* b_tensor           = nullptr;
    std::uint32_t rank = 0, offset = 0;
    const std::vector<float>* scales = nullptr;
    float factor                     = 1.0F;
    bool lora                        = false;
};

std::vector<FactorPart> parts_of(const LoraBinding& binding, std::size_t index) {
    static const std::vector<float> none;
    std::vector<FactorPart> out;
    if (index < binding.parts.size() && !binding.parts[index].empty()) {
        for (const LoraPart& part : binding.parts[index]) {
            out.push_back({part.file.get(), &part.a_tensor, &part.b_tensor, part.rank, part.offset, &part.b_rank_scale,
                           part.b_factor, part.lora});
        }
    } else {
        const auto& m = binding.module(index);
        out.push_back({binding.file.get(), &m.a_tensor, &m.b_tensor, m.rank, 0,
                       index < binding.b_rank_scales.size() ? &binding.b_rank_scales[index] : &none, 1.0F, false});
    }
    return out;
}

// The rank positions a region holds: B in one array (every part at its offset), or a two-part B's first array (the
// loop update's parts) or second (the --lora adapter's), each part from position 0 of its array.
enum class Parts { All, Loop, Lora };

[[nodiscard]] bool holds(Parts which, const FactorPart& part) {
    return which == Parts::All || (which == Parts::Lora) == part.lora;
}

// Writes `binding`'s module `index`'s A ([rank, in]) as rows `row0 ..` of the [*, in] region at `region`, the padded
// rows staying zero: its rows [0, rank) (split 0), or in a two-part B's site the loop update's part from row0 and the
// --lora adapter's from row0 + split.
void put_a(std::uint16_t* region, std::uint64_t row0, const LoraBinding& binding, std::size_t index,
           std::uint32_t split = 0) {
    const auto& m = binding.module(index);
    if (split == 0) {
        const std::vector<float> a = binding.read_a(index);
        std::uint16_t* out         = region + row0 * m.in;
        for (std::uint64_t i = 0; i < static_cast<std::uint64_t>(m.rank) * m.in; ++i) { out[i] = bf16_rn(a[i]); }
        return;
    }
    for (const FactorPart& part : parts_of(binding, index)) {
        const std::vector<float> rows = part.file->read_f32(*part.a_tensor);
        if (rows.size() != static_cast<std::size_t>(part.rank) * m.in) {
            throw std::logic_error("--lora: a part's lora_A does not fit module " + m.module);
        }
        std::uint16_t* out = region + (row0 + (part.lora ? split : 0)) * m.in;
        for (std::size_t i = 0; i < rows.size(); ++i) { out[i] = bf16_rn(rows[i]); }
    }
}

// Writes `binding`'s module `index`'s B rows: destination row dst(src) of the [*, r] region at `region` for each source
// row, with the rank positions `which` names (a part's B column j multiplied by its scale j and its factor in FP32
// before the BF16 rounding, as LoraBinding::read_b).
template <class Map>
void put_b(std::uint16_t* region, std::uint32_t r, Parts which, const LoraBinding& binding, std::size_t index,
           Map dst) {
    const auto& m = binding.module(index);
    if (which == Parts::All) {
        const std::vector<float> b = binding.read_b(index);
        for (std::uint64_t row = 0; row < m.out; ++row) {
            std::uint16_t* out = region + dst(row) * r;
            for (std::uint32_t j = 0; j < m.rank; ++j) { out[j] = bf16_rn(b[row * m.rank + j]); }
        }
        return;
    }
    for (const FactorPart& part : parts_of(binding, index)) {
        if (!holds(which, part)) { continue; }
        const std::vector<float> columns = part.file->read_f32(*part.b_tensor);
        const std::vector<float>& scales = *part.scales;
        if (columns.size() != m.out * part.rank || (!scales.empty() && scales.size() != part.rank)) {
            throw std::logic_error("--lora: a part's lora_B does not fit module " + m.module);
        }
        for (std::uint64_t row = 0; row < m.out; ++row) {
            std::uint16_t* out = region + dst(row) * r;
            for (std::uint32_t j = 0; j < part.rank; ++j) {
                float value = columns[row * part.rank + j];
                if (!scales.empty()) { value *= scales[j]; }
                out[j] = bf16_rn(value * part.factor);
            }
        }
    }
}

template <class T>
void append_value(std::string& key, const T& value) {
    key.append(reinterpret_cast<const char*>(&value), sizeof(value));
}

// A part's source into a region key: its file, tensor, rank and offset, and for B its folded scales.
void append_part(std::string& key, const FactorPart& part, std::uint32_t offset, bool b) {
    append_value(key, static_cast<const void*>(part.file));
    key += b ? *part.b_tensor : *part.a_tensor;
    key += '\0';
    append_value(key, part.rank);
    append_value(key, offset);
    if (b) {
        append_value(key, part.scales->size());
        key.append(reinterpret_cast<const char*>(part.scales->data()), part.scales->size() * sizeof(float));
        append_value(key, part.factor);
    }
}

// What `binding`'s module `index`'s A (or B, with its folded scales) holds, into a region key: its rank and shape,
// then per part (those `which` names) its source. A module of a merged binding and the same module alone in another
// give the same key, and so does a two-part B's --lora array and the adapter's module alone (each part from offset 0).
void append_factor(std::string& key, const LoraBinding& binding, std::size_t index, bool b, Parts which = Parts::All) {
    const auto& m = binding.module(index);
    const std::vector<FactorPart> parts = parts_of(binding, index);
    std::uint32_t rank = which == Parts::All ? m.rank : 0;
    for (const FactorPart& part : parts) {
        if (which != Parts::All && holds(which, part)) { rank = std::max(rank, part.rank); }
    }
    append_value(key, rank);
    append_value(key, m.in);
    append_value(key, m.out);
    for (const FactorPart& part : parts) {
        if (holds(which, part)) { append_part(key, part, which == Parts::All ? part.offset : 0, b); }
    }
}

ops::LoraSegment segment(std::int32_t end, std::int32_t u_offset, float scale) {
    return ops::LoraSegment{end, u_offset, u_offset >= 0 ? scale : 0.0F};
}

std::string format_name(QType qtype) {
    switch (qtype) {
    case QType::BF16: return "bf16";
    case QType::NVFP4: return "nvfp4";
    case QType::FP8_E4M3FN_ROW_BF16: return "fp8_e4m3fn_row_bf16";
    case QType::FP8_E4M3FN_ROW_F32: return "fp8_e4m3fn_row_f32";
    case QType::Q4_G64_FP16: return "q4_g64_fp16";
    case QType::Q5_G64_FP16: return "q5_g64_fp16";
    case QType::Q6_G64_FP16: return "q6_g64_fp16";
    case QType::Q8_G32_FP16: return "q8_g32_fp16";
    default: return "format " + std::to_string(static_cast<int>(qtype));
    }
}

// --lossless (docs/maintainer/lossless-route.md §2, LoRA adapter): the factors PEFT computes with, FP32. Each site's
// A as its three exact BF16 planes (ops::lossless_lora_split3: rows [a_rows, 3 K]), each adapted parent's B in FP32
// in the term's row order (as prepare_lora's BF16 layout). A factor the split cannot represent exactly (a nonzero
// value below 2^-110) is refused by name.
std::uint64_t prepare_lossless_lora(const Model& model, TextParameters& text, DeviceBuffer& factors) {
    const LoraBinding& binding = *model.lora();
    const TextConfig& config   = model.config().text;
    const auto h               = static_cast<std::int32_t>(config.hidden_size);
    const auto r               = static_cast<std::int32_t>(binding.padded_rank);
    // A site's byte offsets: A's planes at `a`, B at `b`, its span [a, end) (both regions, one after the other).
    struct Site {
        std::uint64_t a = 0, b = 0, end = 0;
        std::int32_t a_rows = 0, k = 0;
    };
    struct LayerLayout {
        Site input, output, gate_up, down, gdn_input, gdn_output;
        std::int32_t q = -1, k = -1, v = -1, gate = -1, up = -1;
        std::int32_t gqkv = -1, gz = -1, ga = -1, gb = -1;
    };
    // The Gated DeltaNet input site's B rows: the q/k/value channels (C), z (VW), a (Hv), b (Hv).
    const std::int32_t gdn_c  = config.gdn ? static_cast<std::int32_t>(2 * config.gdn->key_width() + config.gdn->value_width()) : 0;
    const std::int32_t gdn_vw = config.gdn ? static_cast<std::int32_t>(config.gdn->value_width()) : 0;
    const std::int32_t gdn_hv = config.gdn ? static_cast<std::int32_t>(config.gdn->linear_num_value_heads) : 0;
    std::uint64_t size   = 0;
    const auto reserve   = [&](std::uint64_t bytes) {
        const std::uint64_t at = size;
        size += (bytes + 255) / 256 * 256;
        return at;
    };
    const auto a_bytes = [](std::int32_t rows, std::int32_t k) { return static_cast<std::uint64_t>(rows) * 3 * k * 2; };
    const auto b_bytes = [&](std::uint64_t rows) { return rows * static_cast<std::uint64_t>(r) * 4; };
    const auto make_site = [&](std::int32_t rows, std::int32_t k, std::uint64_t b_rows) {
        Site site;
        site.a      = reserve(a_bytes(rows, k));
        site.b      = reserve(b_bytes(b_rows));
        site.end    = size;
        site.a_rows = rows;
        site.k      = k;
        return site;
    };
    std::vector<LayerLayout> layout(binding.layers.size());
    for (std::size_t i = 0; i < binding.layers.size(); ++i) {
        const LoraLayer& layer = binding.layers[i];
        LayerLayout& l         = layout[i];
        if (layer.attention_input()) {
            const auto& a     = *config.attention;
            std::int32_t rows = 0;
            if (layer.query) { l.q = rows; rows += r; }
            if (layer.key) { l.k = rows; rows += r; }
            if (layer.value) { l.v = rows; rows += r; }
            l.input = make_site(rows, h, 2 * a.query_width() + 2 * a.key_width());
        }
        if (layer.output) {
            l.output = make_site(r, static_cast<std::int32_t>(config.attention->query_width()), static_cast<std::uint64_t>(h));
        }
        if (layer.mlp_input() || layer.down) {
            const auto inter = static_cast<std::int32_t>(std::get<DenseConfig>(config.ffn).intermediate_size);
            if (layer.mlp_input()) {
                std::int32_t rows = 0;
                if (layer.gate) { l.gate = rows; rows += r; }
                if (layer.up) { l.up = rows; rows += r; }
                l.gate_up = make_site(rows, h, 2ULL * inter);
            }
            if (layer.down) { l.down = make_site(r, inter, static_cast<std::uint64_t>(h)); }
        }
        if (layer.gdn_input()) {
            std::int32_t rows = 0;
            if (layer.gdn_qkv) { l.gqkv = rows; rows += r; }
            if (layer.gdn_z) { l.gz = rows; rows += r; }
            if (layer.gdn_a) { l.ga = rows; rows += r; }
            if (layer.gdn_b) { l.gb = rows; rows += r; }
            l.gdn_input = make_site(rows, h, static_cast<std::uint64_t>(gdn_c + gdn_vw + 2 * gdn_hv));
        }
        if (layer.gdn_output) { l.gdn_output = make_site(r, gdn_vw, static_cast<std::uint64_t>(h)); }
    }
    const bool resident = model.weights_resident();
    // One site at a time (as prepare_lora): each site's span is staged in RAM and uploaded.
    const std::uint8_t* base = nullptr;
    if (resident) {
        factors = DeviceBuffer(size);
        factors.fill(0);
        base = static_cast<const std::uint8_t*>(factors.p);
    }
    std::vector<std::uint8_t> stage;
    const Site* staged = nullptr;
    const auto refuse_split = [&](const artifact::PeftLoraModule& m, const char* factor) {
        throw std::invalid_argument("--lora --lossless: " + m.module + "'s " + factor +
                                    " holds a nonzero value below 2^-110, which the lossless route cannot split exactly");
    };
    // Module `index`'s A rows as rows `row0 ..` of the staged site's planes (rows past its rank stay zero).
    const auto put_a = [&](std::int32_t row0, std::size_t index) {
        const auto& m              = binding.module(index);
        const std::vector<float> a = binding.read_a(index);
        std::vector<std::uint16_t> planes;
        if (!ops::lossless_lora_split3(a.data(), m.rank, static_cast<std::int64_t>(m.in), planes)) { refuse_split(m, "lora_A"); }
        // The site's span starts at its A planes.
        std::memcpy(stage.data() + static_cast<std::uint64_t>(row0) * 3 * m.in * 2, planes.data(), planes.size() * 2);
    };
    // Module `index`'s B rows: destination row dst(row) of the staged site's FP32 [*, r] region.
    const auto put_b = [&](std::size_t index, auto dst) {
        const auto& m              = binding.module(index);
        const std::vector<float> b = binding.read_b(index);
        std::vector<std::uint16_t> check;
        if (!ops::lossless_lora_split3(b.data(), static_cast<std::int64_t>(m.out), m.rank, check)) { refuse_split(m, "lora_B"); }
        auto* out = reinterpret_cast<float*>(stage.data() + (staged->b - staged->a));
        for (std::uint64_t row = 0; row < m.out; ++row) {
            std::memcpy(out + dst(row) * r, b.data() + row * m.rank, static_cast<std::size_t>(m.rank) * 4);
        }
    };
    const auto upload = [&](const Site& site, const auto& fill) {
        staged = &site;
        stage.assign(site.end - site.a, 0);
        fill();
        factors.copy_from_host(stage.data(), stage.size(), site.a);
    };
    for (std::size_t i = 0; resident && i < binding.layers.size(); ++i) {
        const LoraLayer& layer = binding.layers[i];
        const LayerLayout& l   = layout[i];
        if (layer.attention_input()) {
            const auto& a        = *config.attention;
            const std::uint64_t d = a.head_dim, qw = a.query_width(), kw = a.key_width();
            upload(l.input, [&] {
                if (layer.query) {
                    put_a(l.q, *layer.query);
                    put_b(*layer.query, [&](std::uint64_t row) {
                        const std::uint64_t head = row / (2 * d), within = row % (2 * d);
                        return within < d ? head * d + within : qw + kw + head * d + (within - d);
                    });
                }
                if (layer.key) {
                    put_a(l.k, *layer.key);
                    put_b(*layer.key, [&](std::uint64_t row) { return qw + row; });
                }
                if (layer.value) {
                    put_a(l.v, *layer.value);
                    put_b(*layer.value, [&](std::uint64_t row) { return 2 * qw + kw + row; });
                }
            });
        }
        if (layer.output) {
            upload(l.output, [&] {
                put_a(0, *layer.output);
                put_b(*layer.output, [](std::uint64_t row) { return row; });
            });
        }
        if (layer.mlp_input()) {
            const std::uint64_t inter = std::get<DenseConfig>(config.ffn).intermediate_size;
            upload(l.gate_up, [&] {
                if (layer.gate) {
                    put_a(l.gate, *layer.gate);
                    put_b(*layer.gate, [](std::uint64_t row) { return row; });
                }
                if (layer.up) {
                    put_a(l.up, *layer.up);
                    put_b(*layer.up, [&](std::uint64_t row) { return inter + row; });
                }
            });
        }
        if (layer.down) {
            upload(l.down, [&] {
                put_a(0, *layer.down);
                put_b(*layer.down, [](std::uint64_t row) { return row; });
            });
        }
        if (layer.gdn_input()) {
            const auto c = static_cast<std::uint64_t>(gdn_c), vw = static_cast<std::uint64_t>(gdn_vw),
                       hv = static_cast<std::uint64_t>(gdn_hv);
            upload(l.gdn_input, [&] {
                if (layer.gdn_qkv) {
                    put_a(l.gqkv, *layer.gdn_qkv);
                    put_b(*layer.gdn_qkv, [](std::uint64_t row) { return row; });
                }
                if (layer.gdn_z) {
                    put_a(l.gz, *layer.gdn_z);
                    put_b(*layer.gdn_z, [&](std::uint64_t row) { return c + row; });
                }
                if (layer.gdn_a) {
                    put_a(l.ga, *layer.gdn_a);
                    put_b(*layer.gdn_a, [&](std::uint64_t row) { return c + vw + row; });
                }
                if (layer.gdn_b) {
                    put_a(l.gb, *layer.gdn_b);
                    put_b(*layer.gdn_b, [&](std::uint64_t row) { return c + vw + hv + row; });
                }
            });
        }
        if (layer.gdn_output) {
            upload(l.gdn_output, [&] {
                put_a(0, *layer.gdn_output);
                put_b(*layer.gdn_output, [](std::uint64_t row) { return row; });
            });
        }
    }
    stage = {};
    const auto scale = [&](const std::optional<std::size_t>& m) { return m ? binding.module(*m).scale : 0.0F; };
    const auto site_of = [&](const Site& s, std::initializer_list<ops::LoraSegment> segments) {
        LosslessLoraSite out;
        out.a3     = base == nullptr ? nullptr : base + s.a;
        out.a_rows = s.a_rows;
        out.k      = s.k;
        out.b      = base == nullptr ? nullptr : reinterpret_cast<const float*>(base + s.b);
        out.rank   = r;
        for (const ops::LoraSegment& seg : segments) { out.segment[out.segments++] = seg; }
        return out;
    };
    for (std::size_t i = 0; i < binding.layers.size(); ++i) {
        const LoraLayer& layer = binding.layers[i];
        const LayerLayout& l   = layout[i];
        BlockParameters& block = text.layers.at(i);
        if (layer.attention_input() || layer.output) {
            auto* attention = std::get_if<AttentionParameters>(&block.mixer);
            if (attention == nullptr) { throw std::logic_error("--lora: attention modules on a non-attention layer"); }
            const auto qw = static_cast<std::int32_t>(config.attention->query_width());
            const auto kw = static_cast<std::int32_t>(config.attention->key_width());
            if (layer.attention_input()) {
                attention->lossless_lora_input = site_of(
                    l.input, {segment(qw, l.q, scale(layer.query)), segment(qw + kw, l.k, scale(layer.key)),
                              segment(2 * qw + kw, l.q, scale(layer.query)), segment(2 * qw + 2 * kw, l.v, scale(layer.value))});
            }
            if (layer.output) { attention->lossless_lora_output = site_of(l.output, {segment(h, 0, scale(layer.output))}); }
        }
        if (layer.mlp_input() || layer.down) {
            auto* dense = std::get_if<DenseParameters>(&block.ffn);
            if (dense == nullptr) { throw std::logic_error("--lora: MLP modules on a non-dense layer"); }
            const auto inter = static_cast<std::int32_t>(std::get<DenseConfig>(config.ffn).intermediate_size);
            if (layer.mlp_input()) {
                dense->lossless_lora_gate_up =
                    site_of(l.gate_up, {segment(inter, l.gate, scale(layer.gate)), segment(2 * inter, l.up, scale(layer.up))});
            }
            if (layer.down) { dense->lossless_lora_down = site_of(l.down, {segment(h, 0, scale(layer.down))}); }
        }
        if (layer.gdn_input() || layer.gdn_output) {
            auto* gdn = std::get_if<GdnParameters>(&block.mixer);
            if (gdn == nullptr) { throw std::logic_error("--lora: linear-attention modules on a non-linear-attention layer"); }
            if (layer.gdn_input()) {
                gdn->lossless_lora_input =
                    site_of(l.gdn_input, {segment(gdn_c, l.gqkv, scale(layer.gdn_qkv)),
                                          segment(gdn_c + gdn_vw, l.gz, scale(layer.gdn_z)),
                                          segment(gdn_c + gdn_vw + gdn_hv, l.ga, scale(layer.gdn_a)),
                                          segment(gdn_c + gdn_vw + 2 * gdn_hv, l.gb, scale(layer.gdn_b))});
            }
            if (layer.gdn_output) {
                gdn->lossless_lora_output = site_of(l.gdn_output, {segment(h, 0, scale(layer.gdn_output))});
            }
        }
    }
    return resident ? 0 : size;
}

} // namespace

namespace {

// One binding whose layers' sites prepare_lora_blocks sets: Model::lora() over the text layers, a loop adapter's
// depth variants (LoopAdapter::depth_lora) over TextParameters::loop_blocks.
struct LoraTarget {
    const LoraBinding* binding = nullptr;
    std::vector<BlockParameters>* blocks = nullptr;
};

// The factors of every target's layers into `factors` (one allocation, equal regions shared across the targets) and
// the sites of their blocks (one per binding layer); a plan-only model allocates nothing and returns the bytes.
std::uint64_t prepare_lora_blocks(const Model& model, std::span<const LoraTarget> targets, DeviceBuffer& factors) {
    const TextConfig& config = model.config().text;
    const auto h             = static_cast<std::int32_t>(config.hidden_size);
    Packer packer;

    // Pass 1: the layout (offsets only), so the device buffer is one allocation.
    struct LayerLayout {
        SiteLayout input, output, gate_up, down, gdn_input, gdn_output;
        std::int32_t q = -1, k = -1, v = -1, gate = -1, up = -1; // U offsets of the stacked blocks
        std::int32_t gqkv = -1, gz = -1, ga = -1, gb = -1, unstacked = -1;
    };
    // The Gated DeltaNet input site's B: the projection parent's rows (q/k/value channels C, then z VW), then the
    // control's (a's Hv, then b's Hv).
    const std::int64_t gdn_c  = config.gdn ? static_cast<std::int64_t>(2 * config.gdn->key_width() + config.gdn->value_width()) : 0;
    const std::int64_t gdn_vw = config.gdn ? static_cast<std::int64_t>(config.gdn->value_width()) : 0;
    const std::int64_t gdn_hv = config.gdn ? static_cast<std::int64_t>(config.gdn->linear_num_value_heads) : 0;
    using Stacked = std::pair<const std::optional<std::size_t>*, std::int32_t*>;
    // One site of `binding`: its modules stacked in U order (each present one's U offset set), over an input of `k`
    // values into a parent of `parent_rows` rows, under the site form `kind`. A site holding both a loop update's and a
    // --lora adapter's parts has a two-part B: the update's columns padded to `split`, the adapter's after them.
    const auto plan_site = [&](const LoraBinding& binding, char kind, std::initializer_list<Stacked> stacked,
                               std::uint64_t k, std::uint64_t parent_rows) {
        std::uint32_t rank = 0, loop_rank = 0, lora_rank = 0;
        for (const auto& [module, offset] : stacked) {
            if (!*module) { continue; }
            rank = std::max(rank, (binding.module(**module).rank + 15U) / 16U * 16U);
            for (const FactorPart& part : parts_of(binding, **module)) {
                (part.lora ? lora_rank : loop_rank) = std::max(part.lora ? lora_rank : loop_rank, part.rank);
            }
        }
        const bool two_part = loop_rank > 0 && lora_rank > 0;
        const std::uint32_t split = two_part ? (loop_rank + 15U) / 16U * 16U : 0;
        if (two_part) { rank = split + (lora_rank + 15U) / 16U * 16U; }
        std::string a_key{'A', kind}, b_key{'B', kind}, b2_key{'B', kind};
        append_value(a_key, rank);
        append_value(a_key, split);
        append_value(b_key, two_part ? split : rank);
        append_value(b2_key, rank - split);
        std::int32_t rows = 0;
        char position     = '0';
        for (const auto& [module, offset] : stacked) {
            ++position;
            if (!*module) { continue; }
            *offset = rows;
            rows += static_cast<std::int32_t>(rank);
            a_key += position;
            append_factor(a_key, binding, **module, false);
            b_key += position;
            append_factor(b_key, binding, **module, true, two_part ? Parts::Loop : Parts::All);
            b2_key += position;
            append_factor(b2_key, binding, **module, true, Parts::Lora);
        }
        SiteLayout site;
        site.rank              = static_cast<std::int32_t>(rank);
        site.split             = static_cast<std::int32_t>(split);
        site.a_rows            = rows;
        const Packer::Region a = packer.reserve(a_key, static_cast<std::uint64_t>(rows) * k);
        const Packer::Region b = packer.reserve(b_key, parent_rows * (two_part ? split : rank));
        site.a                 = a.at;
        site.a_fresh           = a.fresh;
        site.b                 = b.at;
        site.b_fresh           = b.fresh;
        if (two_part) {
            const Packer::Region b2 = packer.reserve(b2_key, parent_rows * (rank - split));
            site.b2                 = b2.at;
            site.b2_fresh           = b2.fresh;
        }
        return site;
    };
    std::vector<std::vector<LayerLayout>> layouts(targets.size());
    for (std::size_t t = 0; t < targets.size(); ++t) {
        const LoraBinding& binding = *targets[t].binding;
        layouts[t].resize(binding.layers.size());
        for (std::size_t i = 0; i < binding.layers.size(); ++i) {
            const LoraLayer& layer = binding.layers[i];
            LayerLayout& l         = layouts[t][i];
            if (layer.gdn_input()) {
                l.gdn_input = plan_site(binding, 'G',
                                        {{&layer.gdn_qkv, &l.gqkv}, {&layer.gdn_z, &l.gz}, {&layer.gdn_a, &l.ga},
                                         {&layer.gdn_b, &l.gb}},
                                        h, static_cast<std::uint64_t>(gdn_c + gdn_vw + 2 * gdn_hv));
            }
            if (layer.gdn_output) {
                l.gdn_output = plan_site(binding, 'O', {{&layer.gdn_output, &l.unstacked}}, gdn_vw, h);
            }
            if (layer.attention_input()) {
                const auto& a = *config.attention;
                l.input = plan_site(binding, 'i', {{&layer.query, &l.q}, {&layer.key, &l.k}, {&layer.value, &l.v}}, h,
                                    2 * a.query_width() + 2 * a.key_width());
            }
            if (layer.output) {
                l.output = plan_site(binding, 'o', {{&layer.output, &l.unstacked}}, config.attention->query_width(), h);
            }
            if (layer.mlp_input() || layer.down) {
                const std::uint64_t inter = std::get<DenseConfig>(config.ffn).intermediate_size;
                if (layer.mlp_input()) {
                    l.gate_up = plan_site(binding, 'g', {{&layer.gate, &l.gate}, {&layer.up, &l.up}}, h, 2 * inter);
                }
                if (layer.down) { l.down = plan_site(binding, 'd', {{&layer.down, &l.unstacked}}, inter, h); }
            }
        }
    }
    const std::uint64_t bytes = packer.size() * 2;
    // Engine::plan's model reads and allocates nothing; its operands keep their shapes (workspace sizing reads them)
    // with null addresses.
    const bool resident = model.weights_resident();

    // Pass 2: the factors, rounded to BF16, one fresh region at a time: each is staged in RAM and uploaded, so the
    // load's RAM peak is one region (7.8 MB for the 27B's gate/up B at rank 112) and one module's FP32 factor, not the
    // whole buffer. A shared region is uploaded by its first site only.
    const std::uint16_t* base = nullptr;
    if (resident) {
        factors = DeviceBuffer(bytes);
        factors.fill(0);
        base = static_cast<const std::uint16_t*>(factors.p);
    }
    std::vector<std::uint16_t> stage;
    const auto upload = [&](std::uint64_t at, std::uint64_t elements, const auto& fill) {
        stage.assign(elements, 0);
        fill(stage.data());
        factors.copy_from_host(stage.data(), stage.size() * 2, at * 2);
    };
    // A region of a site: its stacked modules' A rows, or their B rows in the parent's order (dst per module).
    const auto upload_a = [&](const LoraBinding& binding, const SiteLayout& site, std::uint64_t k,
                              std::initializer_list<std::pair<const std::optional<std::size_t>*, std::int32_t>> stacked) {
        if (!site.a_fresh) { return; }
        upload(site.a, static_cast<std::uint64_t>(site.a_rows) * k, [&](std::uint16_t* region) {
            for (const auto& [module, offset] : stacked) {
                if (*module) {
                    put_a(region, static_cast<std::uint64_t>(offset), binding, **module,
                          static_cast<std::uint32_t>(site.split));
                }
            }
        });
    };
    for (std::size_t t = 0; resident && t < targets.size(); ++t) {
        const LoraBinding& binding = *targets[t].binding;
        for (std::size_t i = 0; i < binding.layers.size(); ++i) {
            const LoraLayer& layer = binding.layers[i];
            const LayerLayout& l   = layouts[t][i];
            // fill(region, r, which): the site's B rows of the positions `which` names into a [*, r] region; a
            // two-part B fills its two arrays.
            const auto upload_b = [&](const SiteLayout& site, std::uint64_t parent_rows, const auto& fill) {
                const auto r     = static_cast<std::uint32_t>(site.rank);
                const auto split = static_cast<std::uint32_t>(site.split);
                if (site.b_fresh) {
                    upload(site.b, parent_rows * (split > 0 ? split : r), [&](std::uint16_t* region) {
                        fill(region, split > 0 ? split : r, split > 0 ? Parts::Loop : Parts::All);
                    });
                }
                if (split > 0 && site.b2_fresh) {
                    upload(site.b2, parent_rows * (r - split),
                           [&](std::uint16_t* region) { fill(region, r - split, Parts::Lora); });
                }
            };
            if (layer.attention_input()) {
                const auto& a        = *config.attention;
                const std::uint64_t d = a.head_dim, qw = a.query_width(), kw = a.key_width();
                upload_a(binding, l.input, h, {{&layer.query, l.q}, {&layer.key, l.k}, {&layer.value, l.v}});
                // The single parent's rows: query [0, qw), key [qw, qw + kw), gate [qw + kw, 2 qw + kw), value after.
                upload_b(l.input, 2 * qw + 2 * kw, [&](std::uint16_t* region, std::uint32_t r, Parts which) {
                    if (layer.query) {
                        // q_proj's rows are each head's query (d rows) then its output gate (d rows).
                        put_b(region, r, which, binding, *layer.query, [&](std::uint64_t row) {
                            const std::uint64_t head = row / (2 * d), within = row % (2 * d);
                            return within < d ? head * d + within : qw + kw + head * d + (within - d);
                        });
                    }
                    if (layer.key) {
                        put_b(region, r, which, binding, *layer.key, [&](std::uint64_t row) { return qw + row; });
                    }
                    if (layer.value) {
                        put_b(region, r, which, binding, *layer.value,
                              [&](std::uint64_t row) { return 2 * qw + kw + row; });
                    }
                });
            }
            if (layer.output) {
                upload_a(binding, l.output, config.attention->query_width(), {{&layer.output, 0}});
                upload_b(l.output, h, [&](std::uint16_t* region, std::uint32_t r, Parts which) {
                    put_b(region, r, which, binding, *layer.output,
                          [](std::uint64_t row) { return row; });
                });
            }
            if (layer.mlp_input()) {
                const std::uint64_t inter = std::get<DenseConfig>(config.ffn).intermediate_size;
                upload_a(binding, l.gate_up, h, {{&layer.gate, l.gate}, {&layer.up, l.up}});
                upload_b(l.gate_up, 2 * inter, [&](std::uint16_t* region, std::uint32_t r, Parts which) {
                    if (layer.gate) {
                        put_b(region, r, which, binding, *layer.gate, [](std::uint64_t row) { return row; });
                    }
                    if (layer.up) {
                        put_b(region, r, which, binding, *layer.up, [&](std::uint64_t row) { return inter + row; });
                    }
                });
            }
            if (layer.down) {
                upload_a(binding, l.down, std::get<DenseConfig>(config.ffn).intermediate_size, {{&layer.down, 0}});
                upload_b(l.down, h, [&](std::uint16_t* region, std::uint32_t r, Parts which) {
                    put_b(region, r, which, binding, *layer.down,
                          [](std::uint64_t row) { return row; });
                });
            }
            if (layer.gdn_input()) {
                // in_proj_qkv's rows are the projection parent's q/k/value channels in order, in_proj_z's its z rows;
                // in_proj_a's and in_proj_b's the control's a and b rows.
                const auto c = static_cast<std::uint64_t>(gdn_c), vw = static_cast<std::uint64_t>(gdn_vw),
                           hv = static_cast<std::uint64_t>(gdn_hv);
                upload_a(binding, l.gdn_input, h,
                         {{&layer.gdn_qkv, l.gqkv}, {&layer.gdn_z, l.gz}, {&layer.gdn_a, l.ga}, {&layer.gdn_b, l.gb}});
                upload_b(l.gdn_input, c + vw + 2 * hv, [&](std::uint16_t* region, std::uint32_t r, Parts which) {
                    if (layer.gdn_qkv) {
                        put_b(region, r, which, binding, *layer.gdn_qkv, [](std::uint64_t row) { return row; });
                    }
                    if (layer.gdn_z) {
                        put_b(region, r, which, binding, *layer.gdn_z, [&](std::uint64_t row) { return c + row; });
                    }
                    if (layer.gdn_a) {
                        put_b(region, r, which, binding, *layer.gdn_a,
                              [&](std::uint64_t row) { return c + vw + row; });
                    }
                    if (layer.gdn_b) {
                        put_b(region, r, which, binding, *layer.gdn_b,
                              [&](std::uint64_t row) { return c + vw + hv + row; });
                    }
                });
            }
            if (layer.gdn_output) {
                upload_a(binding, l.gdn_output, static_cast<std::uint64_t>(gdn_vw), {{&layer.gdn_output, 0}});
                upload_b(l.gdn_output, h, [&](std::uint16_t* region, std::uint32_t r, Parts which) {
                    put_b(region, r, which, binding, *layer.gdn_output,
                          [](std::uint64_t row) { return row; });
                });
            }
        }
    }
    stage = {};
    const auto at = [&](std::uint64_t offset) -> const void* { return base == nullptr ? nullptr : base + offset; };
    // A two-part B's second array.
    const auto second_part = [&](ops::LoraAddend& addend, const SiteLayout& site) {
        if (site.split == 0) { return; }
        addend.b2    = at(site.b2);
        addend.split = site.split;
    };

    // Pass 3: the operands. Every adapted parent must have the term in its Op's kernels for its format.
    const auto refuse = [&](std::size_t layer, const char* role, const Weight& weight) {
        throw std::invalid_argument("--lora: text layer " + std::to_string(layer) + "'s " + role + " is stored as " +
                                    format_name(weight.qtype) + " [" + std::to_string(weight.n) + "," +
                                    std::to_string(weight.k) + "], whose projection takes no LoRA term yet");
    };
    for (std::size_t t = 0; t < targets.size(); ++t) {
        const LoraBinding& binding = *targets[t].binding;
        const auto scale           = [&](const std::optional<std::size_t>& m) {
            return m ? binding.module(*m).scale : 0.0F;
        };
        // A site's always-on rows (PeftLoraModule::always): each module's, at its U offset (negative: not adapted).
        const auto always_rows = [&](ops::LoraAlwaysRows& to, const SiteLayout& site, std::initializer_list<std::pair<const std::optional<std::size_t>*, std::int32_t>> modules) {
            to.module_rows = site.rank;
            for (const auto& [m, offset] : modules) {
                if (m->has_value()) { to.always[offset / site.rank] = static_cast<std::int32_t>(site_always_ranks(binding, **m, static_cast<std::uint32_t>(site.split))); }
            }
        };
        for (std::size_t i = 0; i < binding.layers.size(); ++i) {
            const LoraLayer& layer = binding.layers[i];
            const LayerLayout& l   = layouts[t][i];
            BlockParameters& block = targets[t].blocks->at(i);
            if (layer.attention_input() || layer.output) {
                auto* attention = std::get_if<AttentionParameters>(&block.mixer);
                if (attention == nullptr) { throw std::logic_error("--lora: attention modules on a non-attention layer"); }
                const auto& a = *config.attention;
                const auto qw = static_cast<std::int32_t>(a.query_width());
                const auto kw = static_cast<std::int32_t>(a.key_width());
                if (layer.attention_input()) {
                    // The paired Q4/Q5 projection takes the same term: its parents' rows are the single parent's
                    // query/key and gate/value halves (attn_input_proj's paired form).
                    if (const auto* single = std::get_if<LinearParameters>(&attention->projection)) {
                        if (!std::holds_alternative<MoeConfig>(config.ffn) && !ops::attn_input_proj_lora_supported(single->weight.qtype, single->weight.n,
                                                                 single->weight.k)) {
                            refuse(i, "attention input projection", single->weight);
                        }
                    }
                    LoraSiteParameters site;
                    site.a               = {at(l.input.a), l.input.a_rows, h};
                    always_rows(site.a.always, l.input, {{&layer.query, l.q}, {&layer.key, l.k}, {&layer.value, l.v}});
                    site.addend.b        = at(l.input.b);
                    second_part(site.addend, l.input);
                    site.addend.rank     = l.input.rank;
                    site.addend.u_rows   = l.input.a_rows;
                    site.addend.segments = 4;
                    site.addend.segment  = {segment(qw, l.q, scale(layer.query)), segment(qw + kw, l.k, scale(layer.key)),
                                            segment(2 * qw + kw, l.q, scale(layer.query)),
                                            segment(2 * qw + 2 * kw, l.v, scale(layer.value))};
                    attention->lora_input = site;
                }
                if (layer.output) {
                    if (!std::holds_alternative<MoeConfig>(config.ffn) && !ops::linear_add_lora_supported(attention->output.weight.qtype, attention->output.weight.n,
                                                        attention->output.weight.k)) {
                        refuse(i, "attention output projection", attention->output.weight);
                    }
                    LoraSiteParameters site;
                    site.a               = {at(l.output.a), l.output.rank, qw};
                    always_rows(site.a.always, l.output, {{&layer.output, 0}});
                    site.addend.b        = at(l.output.b);
                    second_part(site.addend, l.output);
                    site.addend.rank     = l.output.rank;
                    site.addend.u_rows   = l.output.rank;
                    site.addend.segments = 1;
                    site.addend.segment  = {segment(h, 0, scale(layer.output)), {}, {}, {}};
                    attention->lora_output = site;
                }
            }
            if (layer.mlp_input() || layer.down) {
                auto* dense = std::get_if<DenseParameters>(&block.ffn);
                if (dense == nullptr) { throw std::logic_error("--lora: MLP modules on a non-dense layer"); }
                const auto inter = static_cast<std::int32_t>(std::get<DenseConfig>(config.ffn).intermediate_size);
                if (layer.mlp_input()) {
                    if (!ops::linear_swiglu_lora_supported(dense->gate_up.weight.qtype, dense->gate_up.weight.n,
                                                           dense->gate_up.weight.k, dense->gate_up.policy)) {
                        refuse(i, "MLP gate/up projection", dense->gate_up.weight);
                    }
                    LoraSiteParameters site;
                    site.a               = {at(l.gate_up.a), l.gate_up.a_rows, h};
                    always_rows(site.a.always, l.gate_up, {{&layer.gate, l.gate}, {&layer.up, l.up}});
                    site.addend.b        = at(l.gate_up.b);
                    second_part(site.addend, l.gate_up);
                    site.addend.rank     = l.gate_up.rank;
                    site.addend.u_rows   = l.gate_up.a_rows;
                    site.addend.segments = 2;
                    site.addend.segment  = {segment(inter, l.gate, scale(layer.gate)),
                                            segment(2 * inter, l.up, scale(layer.up)), {}, {}};
                    dense->lora_gate_up = site;
                }
                if (layer.down) {
                    if (!ops::linear_add_lora_supported(dense->down.weight.qtype, dense->down.weight.n,
                                                        dense->down.weight.k)) {
                        refuse(i, "MLP down projection", dense->down.weight);
                    }
                    LoraSiteParameters site;
                    site.a               = {at(l.down.a), l.down.rank, inter};
                    always_rows(site.a.always, l.down, {{&layer.down, 0}});
                    site.addend.b        = at(l.down.b);
                    second_part(site.addend, l.down);
                    site.addend.rank     = l.down.rank;
                    site.addend.u_rows   = l.down.rank;
                    site.addend.segments = 1;
                    site.addend.segment  = {segment(h, 0, scale(layer.down)), {}, {}, {}};
                    dense->lora_down = site;
                }
            }
            if (layer.gdn_input() || layer.gdn_output) {
                auto* gdn = std::get_if<GdnParameters>(&block.mixer);
                if (gdn == nullptr) {
                    throw std::logic_error("--lora: linear-attention modules on a non-linear-attention layer");
                }
                const auto c = static_cast<std::int32_t>(gdn_c), vw = static_cast<std::int32_t>(gdn_vw),
                           hv = static_cast<std::int32_t>(gdn_hv);
                if (layer.gdn_input()) {
                    const std::int32_t r = l.gdn_input.rank;
                    if (layer.gdn_projection()) {
                        if (const auto* single = std::get_if<LinearParameters>(&gdn->projection)) {
                            if (!ops::gdn_input_proj_lora_supported(single->weight.qtype, single->weight.n,
                                                                    single->weight.k)) {
                                refuse(i, "linear-attention input projection", single->weight);
                            }
                        }
                    }
                    if (layer.gdn_control()) {
                        // gdn_gating_proj's LoRA form: the BF16 control of 48 heads over 5120 inputs.
                        const auto* single = std::get_if<LinearParameters>(&gdn->control);
                        const Weight& w    = single != nullptr ? single->weight
                                                               : std::get<ops::PairedProjectionWeights>(gdn->control).first;
                        if (w.qtype != QType::BF16 || w.k != 5120 || hv != 48 || w.n != (single != nullptr ? 2 * hv : hv)) {
                            refuse(i, "linear-attention control projection", w);
                        }
                    }
                    LoraSiteParameters site;
                    site.a = {at(l.gdn_input.a), l.gdn_input.a_rows, h};
                    always_rows(site.a.always, l.gdn_input, {{&layer.gdn_qkv, l.gqkv}, {&layer.gdn_z, l.gz}, {&layer.gdn_a, l.ga}, {&layer.gdn_b, l.gb}});
                    if (layer.gdn_projection()) {
                        site.addend.b        = at(l.gdn_input.b);
                        second_part(site.addend, l.gdn_input);
                        site.addend.rank     = r;
                        site.addend.u_rows   = l.gdn_input.a_rows;
                        site.addend.segments = 2;
                        site.addend.segment  = {segment(c, l.gqkv, scale(layer.gdn_qkv)),
                                                segment(c + vw, l.gz, scale(layer.gdn_z)), {}, {}};
                    }
                    gdn->lora_input = site;
                    if (layer.gdn_control()) {
                        // The control's rows follow the projection's in each part of B.
                        const SiteLayout& s = l.gdn_input;
                        ops::LoraAddend control;
                        control.b = at(s.b + static_cast<std::uint64_t>(c + vw) * (s.split > 0 ? s.split : r));
                        if (s.split > 0) {
                            control.b2    = at(s.b2 + static_cast<std::uint64_t>(c + vw) * (r - s.split));
                            control.split = s.split;
                        }
                        control.rank     = r;
                        control.u_rows   = l.gdn_input.a_rows;
                        control.segments = 2;
                        control.segment  = {segment(hv, l.ga, scale(layer.gdn_a)),
                                            segment(2 * hv, l.gb, scale(layer.gdn_b)), {}, {}};
                        gdn->lora_control = control;
                    }
                }
                if (layer.gdn_output) {
                    if (!std::holds_alternative<MoeConfig>(config.ffn) && !ops::linear_add_lora_supported(gdn->output.weight.qtype, gdn->output.weight.n,
                                                        gdn->output.weight.k)) {
                        refuse(i, "linear-attention output projection", gdn->output.weight);
                    }
                    LoraSiteParameters site;
                    site.a               = {at(l.gdn_output.a), l.gdn_output.rank, vw};
                    always_rows(site.a.always, l.gdn_output, {{&layer.gdn_output, 0}});
                    site.addend.b        = at(l.gdn_output.b);
                    second_part(site.addend, l.gdn_output);
                    site.addend.rank     = l.gdn_output.rank;
                    site.addend.u_rows   = l.gdn_output.rank;
                    site.addend.segments = 1;
                    site.addend.segment  = {segment(h, 0, scale(layer.gdn_output)), {}, {}, {}};
                    gdn->lora_output = site;
                }
            }
        }
    }
    return resident ? 0 : bytes;
}

} // namespace

namespace {

ops::MoeLoraTerms* mixture_terms(FfnParameters& ffn) {
    if (auto* offloaded = std::get_if<OffloadedMoeParameters>(&ffn)) { return &offloaded->lora; }
    auto* resident = std::get_if<ops::SparseMoeWeights>(&ffn);
    return resident != nullptr ? &resident->lora : nullptr;
}

} // namespace

AlwaysLora always_lora_of(const BlockParameters& block) {
    AlwaysLora out;
    std::visit([&](const auto& mixer) { out.input = mixer.lora_input, out.output = mixer.lora_output; }, block.mixer);
    if (const auto* gdn = std::get_if<GdnParameters>(&block.mixer)) { out.control = gdn->lora_control; }
    if (const auto* dense = std::get_if<DenseParameters>(&block.ffn)) { out.gate_up = dense->lora_gate_up, out.down = dense->lora_down; }
    FfnParameters ffn = block.ffn;
    if (const ops::MoeLoraTerms* terms = mixture_terms(ffn)) { out.moe = *terms; }
    out.moe.always_only = true;
    return out;
}

void set_always_lora(BlockParameters& block, const AlwaysLora& always) {
    std::visit([&](auto& mixer) { mixer.lora_input = always.input, mixer.lora_output = always.output; }, block.mixer);
    if (auto* gdn = std::get_if<GdnParameters>(&block.mixer)) { gdn->lora_control = always.control; }
    if (auto* dense = std::get_if<DenseParameters>(&block.ffn)) { dense->lora_gate_up = always.gate_up, dense->lora_down = always.down; }
    if (ops::MoeLoraTerms* terms = mixture_terms(block.ffn)) { *terms = always.moe; }
}

std::uint64_t prepare_moe_lora(const Model& model, const LoraBinding* binding, TextParameters& text, DeviceBuffer& factors) {
    if (binding == nullptr || (!binding->moe && !binding->experts)) { return 0; }
    const std::uint64_t own = binding->moe ? binding->moe->bytes() : 0, bytes = own + (binding->experts ? binding->experts->bytes() : 0);
    // A plan-only model's operands keep their shapes at addresses no call reads.
    const std::uint8_t* base = reinterpret_cast<const std::uint8_t*>(std::uintptr_t{256});
    if (model.weights_resident()) {
        factors = DeviceBuffer(bytes);
        base    = static_cast<const std::uint8_t*>(factors.p);
        if (binding->moe) {
            binding->moe->upload([&](std::uint64_t at, const void* data, std::size_t n) { factors.copy_from_host(data, n, at); });
        }
        if (binding->experts) {
            binding->experts->upload([&](std::uint64_t at, const void* data, std::size_t n) { factors.copy_from_host(data, n, own + at); });
        }
    }
    for (std::size_t i = 0; i < text.layers.size(); ++i) {
        ops::MoeLoraTerms layer = binding->moe && binding->moe->adapts(i) ? binding->moe->device(i, base) : ops::MoeLoraTerms{};
        if (binding->experts && binding->experts->adapts(i)) {
            layer.experts    = binding->experts->device(i, base + own);
            layer.shared_job = binding->experts->device_shared(i, base + own);
        }
        if (!layer.any()) { continue; }
        if (auto* resident = std::get_if<ops::SparseMoeWeights>(&text.layers[i].ffn)) {
            if (!ops::sparse_moe_geometry(*resident)) { throw std::invalid_argument("--lora: a resident mixture of another shape than Qwen3.6-35B-A3B's takes no adapter on its experts"); }
            resident->lora = layer;
            continue;
        }
        auto* offloaded = std::get_if<OffloadedMoeParameters>(&text.layers[i].ffn);
        if (offloaded == nullptr) { throw std::logic_error("--lora: a mixture's terms on a dense layer"); }
        if (offloaded->shared ? layer.shared_job.present() : layer.gate_up.present() || layer.down.present()) {
            throw std::logic_error("--lora: the shared expert's terms were bound for the other kind of storage");
        }
        offloaded->lora = layer;
    }
    return model.weights_resident() ? 0 : bytes;
}

std::uint64_t prepare_lora(const Model& model, TextParameters& text, TextParameters* alone, DeviceBuffer& factors) {
    const LoraBinding* binding = model.lora();
    if (binding != nullptr && model.options().lossless) { return prepare_lossless_lora(model, text, factors); }
    std::vector<LoraTarget> targets;
    if (binding != nullptr) { targets.push_back({binding, &text.layers}); }
    // A loop's depth variants (requests shallower than the visits) in the same buffer: their sites share the visits'
    // equal regions (A on every pass, sites without the loop's updates).
    const LoopAdapter* adapter = model.loop();
    if (adapter != nullptr && !text.loop_blocks.empty() && !adapter->depth_lora.modules.empty()) {
        targets.push_back({&adapter->depth_lora, &text.loop_blocks});
    }
    // The sites of a call without a request that the gate selected: a region that both have (a projection that only the --lora adapter or the loop adapts) stands once.
    if (alone != nullptr) {
        targets.push_back({model.always_lora(), &alone->layers});
        if (adapter != nullptr && !alone->loop_blocks.empty() && !adapter->always_depth_lora.modules.empty()) { targets.push_back({&adapter->always_depth_lora, &alone->loop_blocks}); }
    }
    if (targets.empty()) { return 0; }
    return prepare_lora_blocks(model, targets, factors);
}

std::uint64_t prepare_loop(const Model& model, TextParameters& text, DeviceBuffer& storage) {
    const LoopAdapter* adapter = model.loop();
    const TextConfig& config   = model.config().text;
    if (adapter == nullptr || !config.loop || !config.loop->looping()) { return 0; }
    const LoopConfig& loop = *config.loop;
    if (text.layers.size() != loop.stored_layers) {
        throw std::logic_error("--loop-adapter: the text layers are not the stored layers");
    }
    // Each visit runs a copy of its stored layer's operands; prepare_lora then sets the visit's own sites.
    std::vector<BlockParameters> stored = std::move(text.layers);
    text.layers.clear();
    text.layers.reserve(loop.visits.size());
    for (const LoopVisit& visit : loop.visits) { text.layers.push_back(stored.at(visit.layer)); }

    // The FP32 parameters the entry and mixers read, one region each (256-byte aligned), in a fixed order.
    const auto h = static_cast<std::int32_t>(config.hidden_size);
    struct Region {
        std::string name;
        std::uint64_t offset = 0; // bytes
        std::uint64_t elements = 0;
    };
    std::vector<Region> regions;
    std::map<std::string, std::size_t> index;
    std::uint64_t size = 0;
    const auto add = [&](const std::string& name) {
        const std::uint64_t elements = adapter->file->tensor(name).elements();
        index[name]                  = regions.size();
        regions.push_back({name, size, elements});
        size += (elements * 4 + 255) / 256 * 256;
    };
    const std::string e = "workspace_entry.";
    for (const char* name : {"norm_s.weight", "norm_a.weight", "entry_a", "entry_b", "g_state_base", "g_state_pass",
                             "g_state_rem", "g_mix_base", "g_mix_pass", "g_mix_rem"}) {
        add(e + name);
    }
    const auto mixer_prefix = [&](std::uint32_t layer) {
        return "core_steps." + std::to_string(layer - loop.core_begin) + ".mixer.";
    };
    for (std::uint32_t layer = loop.core_begin; layer < loop.core_end; ++layer) {
        for (const char* name : {"norm.weight", "mix_a", "mix_b", "delta_kappa", "dkappa_pass", "dkappa_rem", "gamma",
                                 "gamma_pass", "gamma_rem"}) {
            add(mixer_prefix(layer) + name);
        }
    }
    const bool resident = model.weights_resident();
    if (resident) {
        storage = DeviceBuffer(size);
        for (const Region& region : regions) {
            const std::vector<float> values = adapter->read(region.name);
            storage.copy_from_host(values.data(), values.size() * sizeof(float), region.offset);
        }
    }
    auto* base = static_cast<std::uint8_t*>(storage.p);
    // A view of a region from element `first` (null data on a plan-only model): [d0] or [d0, d1].
    const auto view = [&](const std::string& name, std::int32_t d0, std::int32_t d1 = 0, std::uint64_t first = 0) {
        const Region& region = regions.at(index.at(name));
        void* data = base != nullptr ? base + region.offset + first * sizeof(float) : nullptr;
        return d1 != 0 ? Tensor(data, DType::FP32, {d0, d1}) : Tensor(data, DType::FP32, {d0});
    };
    const auto gate = [&](const std::string& prefix, const std::string& pass_name, const std::string& rem_name,
                          const std::string& base_name, std::uint32_t pass, std::uint32_t depth) {
        return ops::LoopGateRow{
            view(prefix + base_name, h),
            view(prefix + pass_name, h, 0, static_cast<std::uint64_t>(loop.pass_slot(pass)) * h),
            view(prefix + rem_name, h, 0, static_cast<std::uint64_t>(loop.remaining_slot(pass, depth)) * h)};
    };
    // The operands of a later pass's first core visit (the entry) and every later core visit (its mixer) in a run of
    // `depth` passes, with the gates of that run.
    const auto entry_at = [&](std::uint32_t pass, std::uint32_t depth) {
        return LoopEntryParameters{view(e + "norm_s.weight", h),
                                   view(e + "norm_a.weight", h),
                                   view(e + "entry_a", 2 * h, static_cast<std::int32_t>(loop.entry_rank)),
                                   view(e + "entry_b", static_cast<std::int32_t>(loop.entry_rank), h),
                                   gate(e, "g_state_pass", "g_state_rem", "g_state_base", pass, depth),
                                   gate(e, "g_mix_pass", "g_mix_rem", "g_mix_base", pass, depth)};
    };
    const auto mixer_at = [&](std::uint32_t layer, std::uint32_t pass, std::uint32_t depth) {
        const std::string m = mixer_prefix(layer);
        return LoopMixerParameters{view(m + "norm.weight", h),
                                   view(m + "mix_a", h, static_cast<std::int32_t>(loop.mixer_rank)),
                                   view(m + "mix_b", static_cast<std::int32_t>(loop.mixer_rank), h),
                                   gate(m, "dkappa_pass", "dkappa_rem", "delta_kappa", pass, depth),
                                   gate(m, "gamma_pass", "gamma_rem", "gamma", pass, depth)};
    };
    const std::vector<LoopVariant> variants = loop.variants();
    const auto variant_of = [&](std::uint32_t layer, std::uint32_t pass, std::uint32_t depth) {
        for (std::size_t i = 0; i < variants.size(); ++i) {
            if (variants[i].layer == layer && variants[i].pass == pass && variants[i].depth == depth) {
                return static_cast<std::int32_t>(i);
            }
        }
        throw std::logic_error("--loop-adapter: a shallower request's layer has no depth variant");
    };
    LoopParameters out;
    for (std::uint32_t depth = 1; depth <= loop.passes; ++depth) {
        LoopDepthParameters& schedule = out.depths.emplace_back();
        const bool full               = depth == loop.passes;
        // The prelude, the core's passes in turn (each over every core layer), the coda.
        std::vector<std::pair<std::uint32_t, std::uint32_t>> order; // (stored layer, pass)
        for (std::uint32_t layer = 0; layer < loop.core_begin; ++layer) { order.emplace_back(layer, 0U); }
        for (std::uint32_t pass = 0; pass < depth; ++pass) {
            for (std::uint32_t layer = loop.core_begin; layer < loop.core_end; ++layer) { order.emplace_back(layer, pass); }
        }
        for (std::uint32_t layer = loop.core_end; layer < loop.stored_layers; ++layer) { order.emplace_back(layer, 0U); }
        for (const auto [layer, pass] : order) {
            const bool core = layer >= loop.core_begin && layer < loop.core_end;
            {
                LoopStep step;
                step.visit = loop.visit_at(layer, pass);
                // A drafter taps a core layer's output at its last pass: the full depth's last-pass visit names it.
                step.tap = core && pass + 1 == depth ? loop.visit_of(layer) : step.visit;
                if (!full && ((core && pass >= 1) || (depth == 1 && layer >= loop.core_end && layer < loop.coda_end))) {
                    step.variant = variant_of(layer, pass, depth);
                }
                if (core) {
                    if (pass == 0) {
                        step.ops.anchor = layer == loop.core_begin;
                    } else {
                        if (layer == loop.core_begin) { step.ops.entry = entry_at(pass, depth); }
                        step.ops.mixer = mixer_at(layer, pass, depth);
                    }
                    // LoopCD-Hidden on the last pass's output, against the previous pass's (still in the mixers'
                    // operand).
                    step.ops.contrast = loop.contrasts() && depth >= 2 && pass + 1 == depth && layer + 1 == loop.core_end;
                }
                schedule.steps.push_back(std::move(step));
            }
        }
        // Each later pass's mixers, gathered at its entry step (their products together: ops::loop_mix_project).
        for (std::size_t v = 0; v < schedule.steps.size(); ++v) {
            LoopVisitParameters& entry = schedule.steps[v].ops;
            if (!entry.entry) { continue; }
            std::int32_t rank = 0;
            for (std::size_t w = v; w < schedule.steps.size() && schedule.steps[w].ops.mixer &&
                                    (w == v || !schedule.steps[w].ops.entry);
                 ++w) {
                entry.pass_mixers.push_back({schedule.steps[w].ops.mixer->norm, schedule.steps[w].ops.mixer->down});
                rank += schedule.steps[w].ops.mixer->down.ne[1];
            }
            out.pass_mixer_rank = std::max(out.pass_mixer_rank, rank);
        }
    }
    // The depth variants' operands: copies of their stored layers (prepare_lora sets their own sites).
    text.loop_blocks.clear();
    text.loop_blocks.reserve(variants.size());
    for (const LoopVariant& variant : variants) { text.loop_blocks.push_back(stored.at(variant.layer)); }
    text.loop = std::move(out);
    return resident ? 0 : size;
}

} // namespace infernix::models::qwen3_5::execution
