#include "serve/documents.h"

#include "core/content_hash.h"
#include "media/decode/decode.h"
#include "text/unicode.h"

#include <algorithm>
#include <chrono>
#include <unordered_map>
#include <utility>

namespace infernix::serve {
namespace {

[[noreturn]] void document_error(std::string message, std::string code) {
    ApiError error;
    error.status  = 400;
    error.param   = "messages";
    error.code    = std::move(code);
    error.message = std::move(message);
    throw ApiException(std::move(error));
}

[[noreturn]] void pdf_error(const media::pdf::Error& error) {
    switch (error.kind()) {
    case media::pdf::ErrorKind::Unavailable:
        document_error(error.what(), "documents_not_supported");
    case media::pdf::ErrorKind::Invalid:
        document_error(std::string("invalid PDF document: ") + error.what(), "invalid_pdf");
    case media::pdf::ErrorKind::Encrypted:
        document_error(std::string(error.what()) + "; encrypted PDFs are not supported", "pdf_encrypted");
    case media::pdf::ErrorKind::TextLimit:
        document_error(error.what(), "pdf_text_limit");
    case media::pdf::ErrorKind::TooManyPages:
        document_error(error.what(), "pdf_too_many_pages");
    }
    document_error(error.what(), "invalid_pdf");
}

// The turn is a tool's result. An agent sends its whole history again: a PDF in it that the server cannot read would refuse every later
// turn as well, so there a note says why instead (as omit_tool_result_media's for pictures without vision). One the user attached is refused.
bool notes_unread(const ChatTurn& turn) noexcept { return turn.role == ChatRole::Tool; }

media::pdf::Error too_many_pages(std::size_t count, std::uint32_t max_pages) {
    return media::pdf::Error(media::pdf::ErrorKind::TooManyPages,
                             "the PDF has " + std::to_string(count) + " pages, more than the " +
                                 std::to_string(max_pages) + " a document may hold");
}

std::uint64_t hash_bytes(std::span<const std::uint8_t> bytes) noexcept {
    return content_hash(reinterpret_cast<const std::byte*>(bytes.data()), bytes.size());
}

// Whether `text` holds nothing but whitespace, Unicode whitespace (a no-break or ideographic space) included: an
// OCR layer of such spaces reads as no text.
bool is_blank(std::string_view text) noexcept {
    for (std::size_t offset = 0; offset < text.size();) {
        const auto lead = static_cast<unsigned char>(text[offset]);
        if (lead < 0x80U) {
            if (!(lead == ' ' || (lead >= '\t' && lead <= '\r'))) { return false; }
            ++offset;
            continue;
        }
        std::size_t length = lead >= 0xF0U ? 4U : lead >= 0xE0U ? 3U : lead >= 0xC0U ? 2U : 0U;
        if (length == 0 || offset + length > text.size()) { return false; }
        std::int32_t value = lead & (0xFFU >> (length + 1U));
        for (std::size_t i = 1; i < length; ++i) {
            value = (value << 6) | (static_cast<unsigned char>(text[offset + i]) & 0x3F);
        }
        if (!infernix::text::unicode_internal::is_whitespace(value)) { return false; }
        offset += length;
    }
    return true;
}

bool same_request(const media::pdf::RenderRequest& a, const media::pdf::RenderRequest& b) noexcept {
    return a.number == b.number && a.size == b.size;
}

ContentPart text_part(std::string text) {
    ContentPart part;
    part.kind     = ContentKind::Text;
    part.type_raw = "text";
    part.text     = std::move(text);
    return part;
}

// One document's parts: text accumulates until a page image interrupts it.
struct PartWriter {
    std::vector<ContentPart>& parts;
    std::string text;

    void image(const std::vector<std::uint8_t>& bytes) {
        flush();
        ContentPart part;
        part.kind              = ContentKind::Image;
        part.type_raw          = "document";
        part.source.kind       = product::media_acquire::SourceKind::Bytes;
        part.source.media_type = std::string(kPdfPageImageMediaType);
        part.source.bytes      = bytes;
        part.derived           = true;
        parts.push_back(std::move(part));
    }

    void flush() {
        if (text.empty()) { return; }
        parts.push_back(text_part(std::move(text)));
        text.clear();
    }
};

// A PDF of the request: its bytes, text layer and the images its pages get.
struct PdfInput {
    std::vector<std::uint8_t> bytes;
    std::shared_ptr<const std::vector<media::pdf::PageText>> text;
    std::vector<media::pdf::RenderSize> sizes; // per page, 0 x 0 for a page without an image
    std::vector<PdfPageImage> images;          // per page, null for a page without an image
    std::size_t media_before = 0;              // the images and videos ahead of it in the request
    std::uint64_t uses       = 1;              // the parts that hold it
    bool noted               = false;          // only tool results hold it (notes_unread)
    std::string unmade;                        // why its page images could not be made
};

void append_header(std::string& text, const DocumentSource& document, std::string_view title) {
    if (document.kind == DocumentSource::Kind::SearchResult) {
        text += "<search_result>\n<source>" + document.source + "</source>\n<title>" + document.title + "</title>\n";
        return;
    }
    text += "<document>\n";
    if (!title.empty()) { text += "<title>" + std::string(title) + "</title>\n"; }
    if (!document.context.empty()) { text += "<context>" + document.context + "</context>\n"; }
}

// Sentences of `text` after their IDs (with citations, as source `source_position`) or `text` as it is, adding the
// chunks to `citable`. `page` is a PDF page's number; 0 for plain text, whose chunks record code-point offsets.
void append_sentences(std::string& out, std::string_view text, CitableSource* citable, std::size_t source_position,
                      std::uint32_t page) {
    if (citable == nullptr) {
        out += text;
        return;
    }
    for (const SentenceSpan& span : split_sentences(text)) {
        CitationChunk chunk;
        chunk.text  = std::string(text.substr(span.byte_begin, span.byte_end - span.byte_begin));
        chunk.start = page == 0 ? span.point_begin : 0;
        chunk.end   = page == 0 ? span.point_end : 0;
        chunk.page  = page;
        out += chunk_marker(source_position, citable->chunks.size());
        out += chunk.text;
        citable->chunks.push_back(std::move(chunk));
    }
}

void append_blocks(std::string& out, const std::vector<std::string>& blocks, CitableSource* citable,
                   std::size_t source_position) {
    for (std::size_t index = 0; index < blocks.size(); ++index) {
        if (index != 0) { out += "\n\n"; }
        if (citable != nullptr) {
            out += chunk_marker(source_position, index);
            citable->chunks.push_back(CitationChunk{.text = blocks[index], .start = index, .end = index + 1U, .page = 0});
        }
        out += blocks[index];
    }
}

// The page-image budget, spent in request order (documents.h).
class PageImageBudget {
public:
    // `limit`: the most the pages may take together, whatever stands before them.
    explicit PageImageBudget(const DocumentResolveOptions& options,
                             std::uint64_t limit = std::numeric_limits<std::uint64_t>::max())
        : vision_(options.vision), limit_(limit) {
        if (vision_.prompt_tokens == 0 || vision_.token_edge == 0) { return; }
        token_pixels_ = std::uint64_t{vision_.token_edge} * vision_.token_edge;
        min_tokens_   = std::max<std::uint64_t>(1, (vision_.min_pixels + token_pixels_ - 1U) / token_pixels_);
        remaining_    = vision_.prompt_tokens;
        if (options.max_context != 0) { remaining_ = std::min(remaining_, options.max_context / 4U); }
    }

    // An image or video before the next PDF: its typical share.
    void other_media() noexcept { remaining_ -= std::min(remaining_, kPdfPageVisionTokens); }

    // Each page's render size (0 x 0: none), spending the budget.
    std::vector<media::pdf::RenderSize> allocate(const std::vector<media::pdf::PageText>& pages) {
        std::vector<media::pdf::RenderSize> sizes(pages.size());
        if (token_pixels_ == 0 || pages.empty()) { return sizes; }
        std::uint64_t remaining = std::min(remaining_, limit_);
        std::vector<std::size_t> chosen(pages.size());
        for (std::size_t page = 0; page < pages.size(); ++page) { chosen[page] = page; }
        std::size_t page_quota = chosen.size(); // pages that may be rendered, counted as they are accepted
        std::uint64_t tokens = std::min(kPdfPageVisionTokens, remaining / pages.size());
        if (tokens < min_tokens_) {
            // Too little for every page: the pages without a text layer first, the others none.
            chosen.erase(std::remove_if(chosen.begin(), chosen.end(),
                                        [&](std::size_t page) { return !is_blank(pages[page].text); }),
                         chosen.end());
            if (chosen.empty()) { return sizes; }
            tokens = std::min(kPdfPageVisionTokens, remaining / chosen.size());
            if (tokens < min_tokens_) {
                // Only so many pages fit at the least size; they are the first that can be rendered at all, so
                // a page whose geometry gives no size does not spend a place.
                page_quota = remaining / min_tokens_;
                tokens     = min_tokens_;
            }
        }
        if (vision_.max_pixels != 0) { tokens = std::min(tokens, vision_.max_pixels / token_pixels_); }
        if (tokens < min_tokens_) { return sizes; }
        std::size_t accepted = 0;
        for (const std::size_t page : chosen) {
            if (accepted >= page_quota) { break; }
            const media::pdf::RenderSize size = page_size(pages[page], tokens);
            const std::uint64_t used          = tokens_of(size);
            if (size.width == 0 || used > remaining) { continue; }
            sizes[page] = size;
            remaining -= used;
            remaining_ -= used;
            limit_ -= used;
            ++accepted;
        }
        return sizes;
    }

    // The least size a page can have, 0 x 0 when its shape allows none.
    [[nodiscard]] media::pdf::RenderSize smallest(const media::pdf::PageText& page) const {
        return page_size(page, min_tokens_);
    }

    [[nodiscard]] std::uint64_t tokens_of(const media::pdf::RenderSize& size) const noexcept {
        if (token_pixels_ == 0) { return 0; }
        return (static_cast<std::uint64_t>(size.width) * static_cast<std::uint64_t>(size.height)) / token_pixels_;
    }

private:
    [[nodiscard]] media::pdf::RenderSize page_size(const media::pdf::PageText& page, std::uint64_t tokens) const {
        const media::pdf::RenderPolicy policy{.max_pixels       = tokens * token_pixels_,
                                              .min_pixels       = vision_.min_pixels,
                                              .edge_multiple    = vision_.token_edge,
                                              .max_points_scale = 2.0};
        return media::pdf::render_size(page.width_points, page.height_points, policy);
    }

    VisionImageBudget vision_;
    std::uint64_t limit_        = 0; // what is left of the limit
    std::uint64_t token_pixels_ = 0;
    std::uint64_t min_tokens_   = 0;
    std::uint64_t remaining_    = 0;
};

// Shrinks the page images of `pdfs` (in request order) where they and the request's other images and videos `others`
// do not fit the prompt's vision tokens together (documents.h). Gives the media's bytes, in request order.
std::vector<std::vector<std::uint8_t>> fit_pages_beside_media(const std::vector<PdfInput*>& pdfs,
                                                              const std::vector<const ContentPart*>& others,
                                                              const DocumentResolveOptions& options,
                                                              bool& unsized_media) {
    const VisionImageBudget& vision = options.vision;
    std::vector<std::vector<std::uint8_t>> bytes;
    bytes.reserve(others.size());
    std::uint64_t media_tokens = 0;
    for (const ContentPart* part : others) {
        if (options.checkpoint) { options.checkpoint(); }
        bytes.push_back(options.acquire(part->source));
        const std::optional<media::decode::ImageInfo> size =
            part->kind == ContentKind::Image ? media::decode::read_image_size(bytes.back()) : std::nullopt;
        if (size) {
            media_tokens += vision.image_tokens(vision, size->width, size->height, part->image_max_long_side);
        } else {
            unsized_media = true;
        }
    }

    using Sizes = std::vector<std::vector<media::pdf::RenderSize>>; // per PDF, per page
    const PageImageBudget geometry(options);
    const auto total = [&](const Sizes& sizes) {
        std::uint64_t tokens = 0;
        for (std::size_t pdf = 0; pdf < sizes.size(); ++pdf) {
            for (const media::pdf::RenderSize& size : sizes[pdf]) { tokens += pdfs[pdf]->uses * geometry.tokens_of(size); }
        }
        return tokens;
    };
    Sizes current;
    for (const PdfInput* pdf : pdfs) { current.push_back(pdf->sizes); }
    const std::uint64_t limit =
        std::min(options.page_token_limit, vision.prompt_tokens - std::min(vision.prompt_tokens, media_tokens));
    if (total(current) <= limit) { return bytes; }

    // The PDFs' share cut to a whole step, as their pages divide it alone.
    Sizes shared;
    PageImageBudget budget(options, limit / kPageTokenStep * kPageTokenStep);
    std::size_t media_seen = 0;
    for (const PdfInput* pdf : pdfs) {
        for (; media_seen < pdf->media_before; ++media_seen) { budget.other_media(); }
        shared.push_back(budget.allocate(*pdf->text));
    }
    Sizes smallest = current;
    for (std::size_t pdf = 0; pdf < pdfs.size(); ++pdf) {
        for (std::size_t page = 0; page < smallest[pdf].size(); ++page) {
            if (smallest[pdf][page].width != 0) { smallest[pdf][page] = geometry.smallest((*pdfs[pdf]->text)[page]); }
        }
    }
    const auto keeps_every_image = [&](const Sizes& sizes) {
        for (std::size_t pdf = 0; pdf < sizes.size(); ++pdf) {
            for (std::size_t page = 0; page < sizes[pdf].size(); ++page) {
                if (current[pdf][page].width != 0 && sizes[pdf][page].width == 0) { return false; }
            }
        }
        return true;
    };
    for (const Sizes* sizes : {&shared, &smallest}) {
        if (!keeps_every_image(*sizes) || total(*sizes) > limit) { continue; }
        for (std::size_t pdf = 0; pdf < pdfs.size(); ++pdf) { pdfs[pdf]->sizes = (*sizes)[pdf]; }
        break;
    }
    return bytes;
}

} // namespace

PdfCache::Entry* PdfCache::find(std::uint64_t hash, std::span<const std::uint8_t> bytes) {
    for (auto entry = entries_.begin(); entry != entries_.end(); ++entry) {
        if (entry->hash == hash && entry->bytes.size() == bytes.size() &&
            std::equal(bytes.begin(), bytes.end(), entry->bytes.begin())) {
            entries_.splice(entries_.begin(), entries_, entry);
            return &entries_.front();
        }
    }
    return nullptr;
}

PdfCache::Turn::Turn(PdfCache& cache, std::uint64_t hash, const std::function<void()>& checkpoint) : cache_(cache), hash_(hash) {
    std::unique_lock lock(cache_.mutex_);
    while (cache_.being_read_.contains(hash_)) {
        cache_.turn_over_.wait_for(lock, std::chrono::milliseconds(50));
        if (!checkpoint) { continue; }
        lock.unlock();
        checkpoint(); // throws for a request that has ended
        lock.lock();
    }
    cache_.being_read_.insert(hash_);
}

PdfCache::Turn::~Turn() {
    {
        const std::lock_guard lock(cache_.mutex_);
        cache_.being_read_.erase(hash_);
    }
    cache_.turn_over_.notify_all();
}

void PdfCache::trim() {
    while (bytes_ > capacity_bytes_ && !entries_.empty()) {
        bytes_ -= entries_.back().cost;
        entries_.pop_back();
    }
}

std::shared_ptr<const std::vector<media::pdf::PageText>>
PdfCache::text(std::span<const std::uint8_t> bytes, std::uint32_t max_pages, const std::function<void()>& checkpoint, std::size_t text_limit) {
    const std::uint64_t hash = hash_bytes(bytes);
    const auto kept          = [&]() -> std::shared_ptr<const std::vector<media::pdf::PageText>> {
        const std::lock_guard lock(mutex_);
        const Entry* entry = find(hash, bytes);
        if (entry == nullptr) { return nullptr; }
        if (entry->text->size() > max_pages) { throw too_many_pages(entry->text->size(), max_pages); }
        return entry->text;
    };
    if (auto text = kept()) { return text; }
    std::optional<Turn> turn;
    if (bytes.size() <= capacity_bytes_ / 2U) { // a larger one is not kept: nothing to wait for
        turn.emplace(*this, hash, checkpoint);
        if (auto text = kept()) { return text; }
    }
    auto text = std::make_shared<const std::vector<media::pdf::PageText>>(
        media::pdf::read_text(bytes, max_pages, checkpoint, text_limit));
    std::size_t cost = bytes.size();
    for (const media::pdf::PageText& page : *text) { cost += page.text.size() + sizeof(page); }
    if (cost > capacity_bytes_ / 2U) { return text; }
    const std::lock_guard lock(mutex_);
    if (const Entry* entry = find(hash, bytes)) { return entry->text; } // another request read it meanwhile (same count)
    entries_.push_front(Entry{.hash   = hash,
                              .bytes  = std::vector<std::uint8_t>(bytes.begin(), bytes.end()),
                              .text   = text,
                              .images = {},
                              .cost   = cost});
    bytes_ += cost;
    trim();
    return text;
}

std::vector<PdfPageImage> PdfCache::cached_images(std::uint64_t hash, std::span<const std::uint8_t> bytes,
                                                  std::span<const media::pdf::RenderRequest> pages, std::vector<std::size_t>& missing) {
    std::vector<PdfPageImage> out(pages.size());
    missing.clear();
    const std::lock_guard lock(mutex_);
    const Entry* entry = find(hash, bytes);
    for (std::size_t position = 0; position < pages.size(); ++position) {
        if (entry != nullptr) {
            const auto cached = std::find_if(entry->images.begin(), entry->images.end(), [&](const auto& image) {
                return same_request(image.first, pages[position]);
            });
            if (cached != entry->images.end()) {
                out[position] = cached->second;
                continue;
            }
        }
        missing.push_back(position);
    }
    return out;
}

std::vector<PdfPageImage> PdfCache::images(std::span<const std::uint8_t> bytes,
                                           std::span<const media::pdf::RenderRequest> pages,
                                           const std::function<void()>& checkpoint) {
    const std::uint64_t hash = hash_bytes(bytes);
    std::vector<std::size_t> missing_positions;
    std::vector<PdfPageImage> out = cached_images(hash, bytes, pages, missing_positions);
    if (missing_positions.empty()) { return out; }
    const auto known = [&] {
        const std::lock_guard lock(mutex_);
        return find(hash, bytes) != nullptr;
    };
    std::optional<Turn> turn;
    if (known()) { // the images of a PDF the cache does not have are not kept: nothing to wait for
        turn.emplace(*this, hash, checkpoint);
        out = cached_images(hash, bytes, pages, missing_positions);
        if (missing_positions.empty()) { return out; }
    }
    std::vector<media::pdf::RenderRequest> missing;
    missing.reserve(missing_positions.size());
    for (const std::size_t position : missing_positions) { missing.push_back(pages[position]); }
    std::vector<media::pdf::RenderedPage> rendered = media::pdf::render(bytes, missing, checkpoint);
    for (std::size_t index = 0; index < rendered.size(); ++index) {
        media::pdf::RenderedPage& page = rendered[index];
        out[missing_positions[index]]  = std::make_shared<const std::vector<std::uint8_t>>(
            media::decode::encode_raw_rgb(page.width, page.height, page.rgb));
    }
    const std::lock_guard lock(mutex_);
    Entry* entry = find(hash, bytes);
    if (entry == nullptr) { return out; }
    // A concurrent request may have cached some of the same (page, size) renders meanwhile: only the others are
    // added, and only their bytes are counted (audit 2026-11-18 F-16: duplicates inflated the cost and the cache
    // evicted early).
    std::size_t kept = 0;
    std::vector<std::size_t> fresh;
    fresh.reserve(missing.size());
    for (std::size_t index = 0; index < missing.size(); ++index) {
        const bool cached = std::any_of(entry->images.begin(), entry->images.end(), [&](const auto& image) {
            return same_request(image.first, missing[index]);
        });
        if (cached) { continue; }
        fresh.push_back(index);
        kept += out[missing_positions[index]]->size(); // what all of them would take
    }
    if (fresh.empty()) { return out; }
    // One PDF may fill the cache. Where its pages were asked for in another size before (another picture joined the
    // conversation), the images nobody asked for now go first: the next turn asks for these again.
    if (entry->cost + kept > capacity_bytes_) {
        std::size_t freed = 0;
        std::erase_if(entry->images, [&](const auto& image) {
            const bool asked = std::any_of(pages.begin(), pages.end(), [&](const auto& page) { return same_request(image.first, page); });
            if (!asked) { freed += image.second->size(); }
            return !asked;
        });
        entry->cost -= freed;
        bytes_ -= freed;
    }
    // Room first, so no insertion below can fail part-way and leave pages cached that the cost never counted. Of a document
    // that is larger than the cache the first pages stay, and only the others are drawn again.
    entry->images.reserve(entry->images.size() + fresh.size());
    for (const std::size_t index : fresh) {
        const PdfPageImage& image = out[missing_positions[index]];
        if (entry->cost + image->size() > capacity_bytes_) { break; }
        entry->images.emplace_back(missing[index], image);
        entry->cost += image->size();
        bytes_ += image->size();
    }
    trim();
    return out;
}

bool has_documents(const GenerationRequest& request) noexcept {
    for (const ChatTurn& turn : request.messages) {
        for (const ContentPart& part : turn.content) {
            if (part.kind == ContentKind::Document || !part.citations.empty()) { return true; }
        }
    }
    return false;
}

std::vector<infernix::MediaGeometry> submitted_media(const GenerationRequest& resolved,
                                                     std::vector<infernix::MediaGeometry> media) {
    std::vector<bool> page_images; // per media item of the request
    for (const ChatTurn& turn : resolved.messages) {
        for (const ContentPart& part : turn.content) {
            if (part.kind == ContentKind::Image || part.kind == ContentKind::Video) { page_images.push_back(part.derived); }
        }
    }
    if (std::find(page_images.begin(), page_images.end(), true) == page_images.end()) { return media; }
    if (page_images.size() != media.size()) { return {}; }
    std::vector<infernix::MediaGeometry> submitted;
    for (std::size_t index = 0; index < media.size(); ++index) {
        if (!page_images[index]) { submitted.push_back(media[index]); }
    }
    return submitted;
}

DocumentResolution resolve_documents(const GenerationRequest& request, const DocumentResolveOptions& options) {
    DocumentResolution resolution;
    if (!has_documents(request)) { return resolution; }
    PdfCache uncached(0);
    PdfCache& cache = options.cache != nullptr ? *options.cache : uncached;

    // The PDFs in request order: their bytes and text, then their page images from the budget as it stands there.
    std::unordered_map<const DocumentSource*, PdfInput> pdfs;
    std::vector<PdfInput*> pdf_order;
    std::vector<const ContentPart*> other_media;
    std::unordered_map<const DocumentSource*, std::string> unread; // why, for those of tool results that cannot be read
    PageImageBudget budget(options);
    std::size_t text_left = media::pdf::kRequestTextUnits;
    const auto charge = [&](const auto& pages) {
        for (const auto& page : pages) {
            if (page.extracted_units > text_left) { document_error("PDF extracted text exceeds the request limit", "pdf_text_limit"); }
            text_left -= page.extracted_units;
        }
    };
    std::uint32_t total_pages = 0;
    for (const ChatTurn& turn : request.messages) {
        for (const ContentPart& part : turn.content) {
            if (part.kind == ContentKind::Image || part.kind == ContentKind::Video) {
                budget.other_media();
                other_media.push_back(&part);
            }
            if (part.kind != ContentKind::Document || part.document->format != DocumentSource::Format::Pdf) { continue; }
            if (const auto read = pdfs.find(part.document.get()); read != pdfs.end()) {
                charge(*read->second.text);
                ++read->second.uses;
                read->second.noted = read->second.noted && notes_unread(turn);
                continue;
            }
            if (unread.contains(part.document.get())) { continue; }
            const auto refuse = [&](std::string message, std::string code) {
                if (!notes_unread(turn)) { document_error(std::move(message), std::move(code)); }
                unread.emplace(part.document.get(), std::move(message));
            };
            if (!media::pdf::available()) {
                refuse("PDF documents need PDFium, and this build of Infernix has none", "documents_not_supported");
                continue;
            }
            PdfInput input;
            input.bytes = options.acquire(part.document->pdf);
            try {
                // A PDF may hold only the pages the request has left, checked before any of its pages is read.
                try {
                    input.text = cache.text(input.bytes, kPdfMaximumPages - total_pages, options.checkpoint, text_left);
                } catch (const media::pdf::Error& error) {
                    if (error.kind() != media::pdf::ErrorKind::TooManyPages || total_pages == 0) { throw; }
                    refuse(std::string(error.what()) + "; the request's PDFs may hold " +
                               std::to_string(kPdfMaximumPages) + " pages together (" +
                               std::to_string(total_pages) + " already read)",
                           "pdf_too_many_pages");
                    continue;
                }
                charge(*input.text);
                total_pages += static_cast<std::uint32_t>(input.text->size());
            } catch (const media::pdf::Error& error) {
                if (!notes_unread(turn)) { pdf_error(error); }
                unread.emplace(part.document.get(), error.what());
                continue;
            }
            input.sizes        = budget.allocate(*input.text);
            input.media_before = other_media.size();
            input.noted        = notes_unread(turn);
            const bool has_text = std::any_of(input.text->begin(), input.text->end(),
                                              [](const media::pdf::PageText& page) { return !is_blank(page.text); });
            const bool has_images = std::any_of(input.sizes.begin(), input.sizes.end(),
                                                [](const media::pdf::RenderSize& size) { return size.width != 0; });
            if (!has_text && !has_images) {
                refuse(options.vision.prompt_tokens == 0
                                   ? "the PDF has no text layer (a scanned document?), and this server has no vision "
                                     "input to read its pages as images (start it with --vision)"
                               : std::ranges::none_of(*input.text, [&](const media::pdf::PageText& page) { return budget.smallest(page).width != 0; })
                                   ? "the PDF has no text layer, and its pages are too small for the model to read as images"
                                   : "the PDF has no text layer (a scanned document?), and no room is left in the "
                                     "request's vision budget for its pages as images",
                               "pdf_no_text");
                continue;
            }
            pdf_order.push_back(&pdfs.emplace(part.document.get(), std::move(input)).first->second);
        }
    }
    const auto page_tokens = [&] {
        std::uint64_t tokens = 0;
        for (const PdfInput* pdf : pdf_order) {
            for (const media::pdf::RenderSize& size : pdf->sizes) { tokens += pdf->uses * budget.tokens_of(size); }
        }
        return tokens;
    };
    resolution.page_tokens = page_tokens();
    // The other media's bytes, in request order, once read; empty where the pages need not make room for them.
    std::vector<std::vector<std::uint8_t>> media_bytes;
    if (options.vision.image_tokens != nullptr && !other_media.empty() && resolution.page_tokens != 0) {
        media_bytes            = fit_pages_beside_media(pdf_order, other_media, options, resolution.unsized_media);
        resolution.page_tokens = page_tokens();
    }
    for (PdfInput* pdf : pdf_order) {
        std::vector<media::pdf::RenderRequest> requests;
        for (std::size_t page = 0; page < pdf->sizes.size(); ++page) {
            if (pdf->sizes[page].width != 0) {
                requests.push_back(
                    media::pdf::RenderRequest{.number = (*pdf->text)[page].number, .size = pdf->sizes[page]});
            }
        }
        pdf->images.resize(pdf->sizes.size());
        if (requests.empty()) { continue; }
        try {
            const std::vector<PdfPageImage> images = cache.images(pdf->bytes, requests, options.checkpoint);
            for (std::size_t index = 0; index < requests.size(); ++index) {
                pdf->images[requests[index].number - 1U] = images[index];
            }
        } catch (const media::pdf::Error& error) {
            if (!pdf->noted) { pdf_error(error); }
            pdf->unmade = error.what();
        }
    }

    auto registry = std::make_shared<CitationRegistry>();
    GenerationRequest out = request;
    std::size_t document_index = 0;
    std::size_t search_index   = 0;
    std::size_t media_index    = 0;
    bool instructed            = false;
    for (ChatTurn& turn : out.messages) {
        std::vector<ContentPart> parts;
        parts.reserve(turn.content.size());
        for (ContentPart& part : turn.content) {
            if (part.kind != ContentKind::Document) {
                if (!part.citations.empty()) {
                    // A cited block of the history renders as the tag the model wrote.
                    std::vector<CitationId> ids;
                    for (const CitationLocation& location : part.citations) {
                        for (const CitationId id : registry->ids_for(location)) {
                            if (std::find(ids.begin(), ids.end(), id) == ids.end()) { ids.push_back(id); }
                        }
                    }
                    if (!ids.empty()) { part.text = cite_open_tag(ids) + part.text + std::string(kCiteCloseTag); }
                    part.citations.clear();
                }
                if (!media_bytes.empty() && (part.kind == ContentKind::Image || part.kind == ContentKind::Video)) {
                    // Read once: the translation takes these bytes. A URL or path stays as the source's name.
                    if (part.source.kind == product::media_acquire::SourceKind::Data) { part.source.value.clear(); }
                    part.source.kind  = product::media_acquire::SourceKind::Bytes;
                    part.source.bytes = std::move(media_bytes[media_index++]);
                    part.charged      = true;
                }
                parts.push_back(std::move(part));
                continue;
            }
            const DocumentSource& document = *part.document;
            const bool search_result       = document.kind == DocumentSource::Kind::SearchResult;
            const std::size_t place        = search_result ? search_index++ : document_index++;
            const std::size_t index        = part.document_place.value_or(place);
            const std::string title =
                document.format == DocumentSource::Format::Pdf && document.title.empty() ? document.filename
                                                                                          : document.title;
            std::optional<CitableSource> citable;
            if (document.citations) {
                citable.emplace();
                citable->kind   = document.kind;
                citable->format = document.format;
                citable->index  = index;
                if (search_result || !title.empty()) { citable->title = title; }
                citable->source = document.source;
            }
            CitableSource* chunks          = citable ? &*citable : nullptr;
            const std::size_t position     = registry->sources().size();
            const std::size_t first_part   = parts.size();
            PartWriter writer{parts, {}};
            append_header(writer.text, document, title);
            switch (document.format) {
            case DocumentSource::Format::Text:
                append_sentences(writer.text, document.text, chunks, position, 0);
                writer.text += "\n</document>\n";
                break;
            case DocumentSource::Format::Content:
                append_blocks(writer.text, document.blocks, chunks, position);
                writer.text += search_result ? "\n</search_result>\n" : "\n</document>\n";
                break;
            case DocumentSource::Format::Pdf: {
                if (const auto reason = unread.find(&document); reason != unread.end()) {
                    writer.text += "[This PDF could not be read: " + reason->second + ".]\n</document>\n";
                    citable.reset();
                    break;
                }
                const PdfInput& pdf = pdfs.at(&document);
                for (std::size_t page = 0; page < pdf.text->size(); ++page) {
                    const media::pdf::PageText& text = (*pdf.text)[page];
                    writer.text += "<page number=\"" + std::to_string(text.number) + "\">\n";
                    if (pdf.images[page] != nullptr) {
                        writer.image(*pdf.images[page]);
                    } else if (!pdf.unmade.empty() && pdf.sizes[page].width != 0) {
                        writer.text += "[The image of this page could not be made: " + pdf.unmade + ".]\n";
                    } else if (is_blank(text.text)) {
                        // The model would otherwise see an empty page and not know it went unread.
                        writer.text += options.vision.prompt_tokens == 0 ? kPdfPageUnreadWithoutVision
                                                                         : kPdfPageUnreadOverBudget;
                    }
                    append_sentences(writer.text, text.text, chunks, position, text.number);
                    if (!writer.text.empty() && writer.text.back() != '\n') { writer.text += '\n'; }
                    writer.text += "</page>\n";
                }
                writer.text += "</document>\n";
                break;
            }
            }
            if (citable) {
                registry->add(std::move(*citable));
                if (!instructed) {
                    writer.text += citation_instruction() + "\n";
                    instructed = true;
                }
            }
            writer.flush();
            if (part.cache_boundary_after && parts.size() > first_part) {
                parts.back().cache_boundary_after = part.cache_boundary_after;
            }
        }
        turn.content = std::move(parts);
    }
    resolution.request = std::move(out);
    if (!registry->empty()) { resolution.citations = std::move(registry); }
    return resolution;
}

} // namespace infernix::serve
