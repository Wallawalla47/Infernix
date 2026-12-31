#pragma once

// Resolution of a request's documents (ContentKind::Document parts) into the text and page images the model reads,
// and of its history's cited text blocks into the cite tags the model wrote. GenerationService runs it before
// translation, for generation and Count Tokens alike, so both see the same prompt.
//
// The prompt form depends on the request's own content alone, so a conversation that sends the same documents again
// renders the same tokens and keeps its prefix cache:
// - a text or custom-content document: `<document>` with its title and context, then its text;
// - a search result: `<search_result>` with its source and title, then its content blocks;
// - a PDF: `<document>` with its title and context, then per page `<page number="N">`, the page's image (with
//   vision) and its text;
// - with citations, a chunk's ID before each chunk (citations.h), and the instruction once, right after the
//   request's first citable source.
//
// Page images (with vision) spend a budget in request order, so a page's size depends only on what precedes it:
// min(the prompt's vision tokens, a quarter of the context), less kPdfPageVisionTokens for each image or video
// before it. A PDF's pages each get min(kPdfPageVisionTokens, what remains / its pages); when that falls below the
// processor's smallest image, its pages without a text layer get the remainder first and the others none. A page
// left with neither text nor an image says so in a fixed note, so the model knows the page is there unread.
//
// Those sizes stand while the page images and the request's other images and videos, wherever they stand, fit the
// prompt's vision tokens together. Where they do not (a long PDF of the history and a later turn's screenshot, on a
// model whose vision tokens are fewer than its context: IC-D1), the pages shrink to fit: the PDFs share the largest
// multiple of kPageTokenStep that leaves the other media room, so the sizes, and the prefix cache behind them, change
// only every few images; when no such share keeps every page's image, the pages take the processor's smallest size.
// When that does not fit either, the sizes stand and the processor refuses the prompt. An image's tokens come from its
// headers and the model's own rule (VisionImageBudget::image_tokens). Those of a video, or of an image of another
// format than PNG and JPEG, are known only to the processor: prepare_with_fitting_pages tries again a step smaller.
//
// What bounds a PDF is the context: its pages' text (and IDs, and images) must fit the prompt, which the Engine
// checks exactly. The request and media budgets bound encoded bytes. The page count and PDF text limits
// bound page extraction and form expansion before tokenization.

#include "infernix/types/prompt.h"
#include "media/pdf/pdf.h"
#include "product/media_acquire/source.h"
#include "serve/citations.h"
#include "serve/request.h"

#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <functional>
#include <limits>
#include <list>
#include <memory>
#include <mutex>
#include <optional>
#include <set>
#include <span>
#include <string>
#include <utility>
#include <vector>

namespace infernix::serve {

// A PDF page's image tokens at most (about a million pixels: 10-point text stays legible).
inline constexpr std::uint64_t kPdfPageVisionTokens = 1'024;
// The step of the page images' share once they must shrink beside other images and videos.
inline constexpr std::uint64_t kPageTokenStep = 4'096;
// The pages a request's PDFs may hold together.
inline constexpr std::uint32_t kPdfMaximumPages = 1'000;
// The server's cache of read PDFs (their bytes, page text and page images).
inline constexpr std::size_t kPdfCacheBytes = 256ULL << 20;
// The media type of a rendered page image (media::decode's raw RGB container).
inline constexpr std::string_view kPdfPageImageMediaType = "image/x-infernix-rgb";
// The note a page with neither text nor an image carries in the prompt.
inline constexpr std::string_view kPdfPageUnreadWithoutVision =
    "[This page has no text layer, and this server has no vision input to read it as an image.]\n";
inline constexpr std::string_view kPdfPageUnreadOverBudget =
    "[This page has no text layer, and the request's vision budget left no room for its image.]\n";

using PdfPageImage = std::shared_ptr<const std::vector<std::uint8_t>>;

// Recently read PDFs by their bytes: each one's page text, and its page images by page and size, so an agent
// conversation that sends the same PDF on every turn (and a Count Tokens before Messages) reads and renders it
// once. Thread-safe; least recently used PDFs leave first, and a file larger than half the capacity is not kept. One PDF's
// page images may take the rest of it.
class PdfCache {
public:
    explicit PdfCache(std::size_t capacity_bytes) : capacity_bytes_(capacity_bytes) {}

    // Every page's text and size, for a PDF of at most `max_pages` pages (the page count is checked before any page
    // is read, and for a cached PDF too). Throws media::pdf::Error.
    [[nodiscard]] std::shared_ptr<const std::vector<media::pdf::PageText>>
    text(std::span<const std::uint8_t> bytes, std::uint32_t max_pages = kPdfMaximumPages,
         const std::function<void()>& checkpoint = {}, std::size_t text_limit = media::pdf::kRequestTextUnits);

    // Each requested page's image as encoded media, rendering the ones not cached in one pass. Throws
    // media::pdf::Error.
    [[nodiscard]] std::vector<PdfPageImage> images(std::span<const std::uint8_t> bytes,
                                                   std::span<const media::pdf::RenderRequest> pages,
                                                   const std::function<void()>& checkpoint = {});

    // The bytes the cache counts against its capacity (the PDFs and their text and images).
    [[nodiscard]] std::size_t retained_bytes() {
        const std::lock_guard lock(mutex_);
        return bytes_;
    }

private:
    struct Entry {
        std::uint64_t hash = 0;
        std::vector<std::uint8_t> bytes;
        std::shared_ptr<const std::vector<media::pdf::PageText>> text;
        std::vector<std::pair<media::pdf::RenderRequest, PdfPageImage>> images;
        std::size_t cost = 0;
    };
    // Under mutex_: the entry for these bytes, made the most recent; nullptr when none.
    [[nodiscard]] Entry* find(std::uint64_t hash, std::span<const std::uint8_t> bytes);
    void trim(); // under mutex_
    // Out of what the cache has not yet of a PDF, one request makes its part while the others that need the same PDF wait, and find it
    // kept: agents that work side by side send one file. A request that gives up while it waits leaves by its checkpoint.
    class Turn {
    public:
        Turn(PdfCache& cache, std::uint64_t hash, const std::function<void()>& checkpoint);
        ~Turn();
        Turn(const Turn&)            = delete;
        Turn& operator=(const Turn&) = delete;

    private:
        PdfCache& cache_;
        std::uint64_t hash_;
    };
    // What the cache holds of `pages`; the others' positions in `missing`.
    [[nodiscard]] std::vector<PdfPageImage> cached_images(std::uint64_t hash, std::span<const std::uint8_t> bytes,
                                                          std::span<const media::pdf::RenderRequest> pages, std::vector<std::size_t>& missing);

    std::size_t capacity_bytes_;
    std::mutex mutex_;
    std::condition_variable turn_over_;
    std::set<std::uint64_t> being_read_; // the PDFs some request holds the turn of
    std::list<Entry> entries_; // most recent first
    std::size_t bytes_ = 0;
};

struct DocumentResolveOptions {
    // The Engine's image sizing; prompt_tokens == 0 (no vision) reads PDFs as text only.
    infernix::VisionImageBudget vision;
    // The Engine's context, which bounds the page images.
    std::uint64_t max_context = 0;
    // The most vision tokens the page images may take together (prepare_with_fitting_pages).
    std::uint64_t page_token_limit = std::numeric_limits<std::uint64_t>::max();
    // A PDF's bytes (inline data or a URL), or an image's or video's where the pages may have to shrink beside it,
    // under the request's media budget, deadline and cancellation. Throws ApiException.
    std::function<std::vector<std::uint8_t>(const infernix::product::media_acquire::Source&)> acquire;
    // Called between PDF pages: throws to stop the request.
    std::function<void()> checkpoint;
    PdfCache* cache = nullptr; // optional
};

struct DocumentResolution {
    // The request with every document resolved and every cited history block rendered as its cite tag; nullopt
    // when it holds neither (the request is used as it is).
    std::optional<GenerationRequest> request;
    // The request's citable sources, or null when it has none.
    std::shared_ptr<const CitationRegistry> citations;
    // The page images' vision tokens. Above DocumentResolveOptions::page_token_limit when no page size fits it.
    std::uint64_t page_tokens = 0;
    // The request holds an image or video beside its page images whose vision tokens only the processor knows.
    bool unsized_media = false;
};

// Throws ApiException for a PDF that cannot be read (invalid, encrypted, too many pages, a build without PDFium),
// and for a PDF with neither a text layer nor room for its page images.
[[nodiscard]] DocumentResolution resolve_documents(const GenerationRequest& request,
                                                   const DocumentResolveOptions& options);

// Whether the request holds a document part or a cited history block, so resolve_documents has work to do.
[[nodiscard]] bool has_documents(const GenerationRequest& request) noexcept;

// The display sizes of the images and videos the client sent, from those of every media item of the resolved request's
// prompt (`media`, in prompt order), which also counts the PDF pages. Empty when `media` does not match the request.
[[nodiscard]] std::vector<infernix::MediaGeometry> submitted_media(const GenerationRequest& resolved,
                                                                 std::vector<infernix::MediaGeometry> media);

// prepare(resolve(limit)), where `resolve` gives the DocumentResolution under a page_token_limit. A prompt refused for
// its vision tokens beside media only the processor can size is prepared again with the pages a step smaller, while
// they can shrink; then the refusal stands. A prompt that is accepted is prepared once.
template <typename Resolve, typename Prepare>
auto prepare_with_fitting_pages(const Resolve& resolve, const Prepare& prepare) {
    std::uint64_t limit = std::numeric_limits<std::uint64_t>::max();
    std::exception_ptr refusal;
    for (;;) {
        DocumentResolution documents = resolve(limit);
        if (refusal && documents.page_tokens > limit) { std::rethrow_exception(refusal); }
        const std::uint64_t page_tokens = documents.page_tokens;
        const bool may_shrink           = documents.unsized_media && page_tokens != 0;
        try {
            return prepare(documents);
        } catch (const infernix::RequestError& error) {
            if (!may_shrink || !error.context_length() || !error.context_length()->vision) { throw; }
            refusal = std::current_exception();
        }
        limit = page_tokens - 1U;
    }
}

} // namespace infernix::serve
