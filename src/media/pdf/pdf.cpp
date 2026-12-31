#include "media/pdf/pdf.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <functional>
#include <mutex>
#include <list>

#ifdef INFERNIX_HAVE_PDFIUM
#include <fpdf_annot.h>
#include <fpdf_formfill.h>
#include <fpdf_text.h>
#include <fpdfview.h>
#endif

namespace infernix::media::pdf {

RenderSize render_size(double width_points, double height_points, const RenderPolicy& policy) noexcept {
    if (policy.max_pixels == 0 || !(width_points > 0.0) || !(height_points > 0.0)) { return {}; }
    // The Vision processor refuses an aspect ratio past 200, and rounding to the edge multiple widens a narrow
    // page's: one past 100 stays text only.
    if (std::max(width_points, height_points) / std::min(width_points, height_points) > 100.0) { return {}; }
    const double multiple = std::max<std::uint32_t>(policy.edge_multiple, 1U);
    const double area     = width_points * height_points;
    double scale          = std::min(std::sqrt(static_cast<double>(policy.max_pixels) / area), policy.max_points_scale);
    if (policy.min_pixels != 0) { scale = std::max(scale, std::sqrt(static_cast<double>(policy.min_pixels) / area)); }
    // The scale cap is a hard bound, also against the minimum area: a page that cannot reach it renders none (RX-567).
    scale = std::min(scale, policy.max_points_scale);
    const auto fit = [&](double points) {
        return std::max(multiple, std::floor(points * scale / multiple) * multiple);
    };
    const auto max_pixels = static_cast<double>(policy.max_pixels);
    const auto min_pixels = static_cast<double>(policy.min_pixels);
    double width          = fit(width_points);
    double height         = fit(height_points);
    constexpr double kMaximumAspect = 200.0; // the Vision processor refuses a more elongated image
    const auto admissible           = [&](double w, double h) {
        return w * h <= max_pixels && w * h >= min_pixels && std::max(w, h) / std::min(w, h) <= kMaximumAspect &&
               w <= width_points * policy.max_points_scale && h <= height_points * policy.max_points_scale;
    };
    if (!admissible(width, height)) {
        // Rounding down left the size outside the bounds (a page budget near the minimum, or a narrow page whose
        // short edge rounded up to one grid step): the grid size within them whose aspect ratio is nearest the
        // page's, the larger on a tie. For each width the best height is the grid height next to width / aspect,
        // moved into the bounds that width allows.
        const double aspect = width_points / height_points;
        double best         = -1.0;
        const auto consider = [&](double w, double h) {
            if (!admissible(w, h)) { return; }
            const double error = std::abs(std::log((w / h) / aspect));
            if (best < 0.0 || error < best - 1e-12 || (std::abs(error - best) <= 1e-12 && w * h > width * height)) {
                best   = error;
                width  = w;
                height = h;
            }
        };
        for (double w = multiple; w * multiple <= max_pixels; w += multiple) {
            const double low  = std::max(multiple, std::ceil(min_pixels / w / multiple) * multiple);
            const double high = std::floor(max_pixels / w / multiple) * multiple;
            if (low > high) { continue; }
            const double ideal = w / aspect;
            consider(w, std::clamp(std::floor(ideal / multiple) * multiple, low, high));
            consider(w, std::clamp(std::ceil(ideal / multiple) * multiple, low, high));
        }
        if (best < 0.0) { return {}; }
    }
    return RenderSize{.width = static_cast<int>(width), .height = static_cast<int>(height)};
}

namespace {

void append_utf8(std::string& out, char32_t point) {
    if (point < 0x80) {
        out += static_cast<char>(point);
    } else if (point < 0x800) {
        out += static_cast<char>(0xC0 | (point >> 6));
        out += static_cast<char>(0x80 | (point & 0x3F));
    } else if (point < 0x10000) {
        out += static_cast<char>(0xE0 | (point >> 12));
        out += static_cast<char>(0x80 | ((point >> 6) & 0x3F));
        out += static_cast<char>(0x80 | (point & 0x3F));
    } else {
        out += static_cast<char>(0xF0 | (point >> 18));
        out += static_cast<char>(0x80 | ((point >> 12) & 0x3F));
        out += static_cast<char>(0x80 | ((point >> 6) & 0x3F));
        out += static_cast<char>(0x80 | (point & 0x3F));
    }
}

// A character the page text drops: a control character other than LF and tab (C0, DEL and C1), a noncharacter (U+FDD0
// to U+FDEF and the last two code points of every plane) or the byte order mark.
bool dropped_from_page_text(char32_t point) noexcept {
    if (point == '\n' || point == '\t') { return false; }
    return point < 0x20 || (point >= 0x7F && point <= 0x9F) || point == 0xFEFF || (point >= 0xFDD0 && point <= 0xFDEF) ||
           (point & 0xFFFEU) == 0xFFFEU;
}

} // namespace

std::string page_text_from_utf16(std::span<const std::uint16_t> units) {
    const std::size_t length = units.size();
    std::string out;
    out.reserve(length);
    for (std::size_t i = 0; i < length; ++i) {
        char32_t point = units[i];
        if (point >= 0xD800 && point <= 0xDBFF && i + 1U < length && units[i + 1U] >= 0xDC00 && units[i + 1U] <= 0xDFFF) {
            point = 0x10000 + ((point - 0xD800) << 10) + (units[i + 1U] - 0xDC00);
            ++i;
        } else if (point >= 0xD800 && point <= 0xDFFF) {
            point = 0xFFFD;
        }
        if (point == '\r') {
            if (i + 1U < length && units[i + 1U] == '\n') { continue; }
            point = '\n';
        }
        if (dropped_from_page_text(point)) { continue; }
        append_utf8(out, point);
    }
    return out;
}

#ifdef INFERNIX_HAVE_PDFIUM
namespace {

// PDFium allows one call at a time from any thread. Its lock is taken per page and served in arrival order, so a
// long document's pages interleave with other requests' instead of holding them for the whole document, and each
// request's checkpoint (deadline, cancellation) runs between its pages, unlocked, and while it waits for its turn: one slow
// page of another document does not hold it past its deadline.
class LibraryLock {
public:
    void lock() { lock(nullptr); }
    // Throws what the checkpoint throws, without the lock.
    void lock(const std::function<void()>* checkpoint) {
        std::unique_lock guard(mutex_);
        // Allocation precedes publication. Erasing a cancelled waiter never allocates.
        auto ticket = queue_.insert(queue_.end(), 0);
        const auto mine = [&] { return queue_.begin() == ticket; };
        try {
            if (checkpoint == nullptr || !*checkpoint) {
                turn_.wait(guard, mine);
                return;
            }
            while (!turn_.wait_for(guard, std::chrono::milliseconds(50), mine)) {
                guard.unlock();
                (*checkpoint)();
                guard.lock();
            }
        } catch (...) {
            if (!guard.owns_lock()) { guard.lock(); }
            queue_.erase(ticket);
            turn_.notify_all();
            throw;
        }
    }
    void unlock() {
        const std::lock_guard guard(mutex_);
        queue_.pop_front();
        turn_.notify_all();
    }

private:
    std::mutex mutex_;
    std::condition_variable turn_;
    std::list<int> queue_;
};

LibraryLock& library_mutex() {
    static LibraryLock lock;
    return lock;
}

// For a request's first turn: nothing is open yet, so it may leave the queue.
std::unique_lock<LibraryLock> first_turn(const std::function<void()>& checkpoint) {
    library_mutex().lock(&checkpoint);
    return std::unique_lock<LibraryLock>(library_mutex(), std::adopt_lock);
}

// Runs the checkpoint between pages with the library unlocked; the lock is held again when it returns or throws, so
// the document handles still close under it.
void between_pages(std::unique_lock<LibraryLock>& lock, const std::function<void()>& checkpoint) {
    lock.unlock();
    try {
        if (checkpoint) { checkpoint(); }
    } catch (...) {
        lock.lock();
        throw;
    }
    lock.lock();
}

// Under library_mutex(). PDFium stays initialized for the process's life.
void initialize_library() {
    static bool initialized = false;
    if (initialized) { return; }
    FPDF_LIBRARY_CONFIG config{};
    config.version = 2;
    FPDF_InitLibraryWithConfig(&config);
    initialized = true;
}

struct DocumentHandle {
    FPDF_DOCUMENT document = nullptr;
    DocumentHandle()                                 = default;
    DocumentHandle(const DocumentHandle&)            = delete;
    DocumentHandle& operator=(const DocumentHandle&) = delete;
    ~DocumentHandle() {
        if (document != nullptr) { FPDF_CloseDocument(document); }
    }
};

// The document's interactive-form environment (DR-571): a filled form field's value is no page content, so without it
// the field shows neither in the rendered page nor in the page text. Declared after the document it serves (it is
// released first); PDFium keeps a pointer to `info`, so the handle never moves.
struct FormHandle {
    FPDF_FORMFILLINFO info{};
    FPDF_FORMHANDLE form = nullptr;
    explicit FormHandle(FPDF_DOCUMENT document) {
        info.version = 1; // no XFA in this build
        form         = FPDFDOC_InitFormFillEnvironment(document, &info);
    }
    FormHandle(const FormHandle&)            = delete;
    FormHandle& operator=(const FormHandle&) = delete;
    ~FormHandle() {
        if (form != nullptr) { FPDFDOC_ExitFormFillEnvironment(form); }
    }
};

struct PageHandle {
    FPDF_PAGE page       = nullptr;
    FPDF_FORMHANDLE form = nullptr;
    PageHandle(FPDF_PAGE value, FPDF_FORMHANDLE form_handle) : page(value), form(form_handle) {
        if (page != nullptr && form != nullptr) { FORM_OnAfterLoadPage(page, form); }
    }
    PageHandle(const PageHandle&)            = delete;
    PageHandle& operator=(const PageHandle&) = delete;
    ~PageHandle() {
        if (page == nullptr) { return; }
        if (form != nullptr) { FORM_OnBeforeClosePage(page, form); }
        FPDF_ClosePage(page);
    }
};

struct AnnotationHandle {
    FPDF_ANNOTATION annotation = nullptr;
    explicit AnnotationHandle(FPDF_ANNOTATION value) : annotation(value) {}
    AnnotationHandle(const AnnotationHandle&)            = delete;
    AnnotationHandle& operator=(const AnnotationHandle&) = delete;
    ~AnnotationHandle() {
        if (annotation != nullptr) { FPDFPage_CloseAnnot(annotation); }
    }
};

struct TextPageHandle {
    FPDF_TEXTPAGE page = nullptr;
    explicit TextPageHandle(FPDF_TEXTPAGE value) : page(value) {}
    TextPageHandle(const TextPageHandle&)            = delete;
    TextPageHandle& operator=(const TextPageHandle&) = delete;
    ~TextPageHandle() {
        if (page != nullptr) { FPDFText_ClosePage(page); }
    }
};

struct BitmapHandle {
    FPDF_BITMAP bitmap = nullptr;
    explicit BitmapHandle(FPDF_BITMAP value) : bitmap(value) {}
    BitmapHandle(const BitmapHandle&)            = delete;
    BitmapHandle& operator=(const BitmapHandle&) = delete;
    ~BitmapHandle() {
        if (bitmap != nullptr) { FPDFBitmap_Destroy(bitmap); }
    }
};

// Under library_mutex().
void open(DocumentHandle& handle, std::span<const std::uint8_t> bytes) {
    initialize_library();
    if (bytes.empty()) { throw Error(ErrorKind::Invalid, "the PDF is empty"); }
    handle.document = FPDF_LoadMemDocument64(bytes.data(), bytes.size(), nullptr);
    if (handle.document != nullptr) { return; }
    switch (FPDF_GetLastError()) {
    case FPDF_ERR_PASSWORD:
        throw Error(ErrorKind::Encrypted, "the PDF is password-protected");
    case FPDF_ERR_SECURITY:
        throw Error(ErrorKind::Encrypted, "the PDF uses an unsupported security handler");
    default:
        throw Error(ErrorKind::Invalid, "the file is not a PDF that can be read");
    }
}

// PDFium's UTF-16 text of a page as UTF-8 (page_text_from_utf16).
void charge_text(std::size_t units, std::size_t& used, std::size_t& remaining) {
    if (units > kPageTextUnits - used || units > remaining) {
        throw Error(ErrorKind::TextLimit, "PDF extracted text exceeds the page or request limit");
    }
    used += units;
    remaining -= units;
}

std::string page_text(FPDF_PAGE page, std::size_t& used, std::size_t& remaining) {
    const TextPageHandle text(FPDFText_LoadPage(page));
    if (text.page == nullptr) { return {}; }
    const int count = FPDFText_CountChars(text.page);
    if (count <= 0) { return {}; }
    charge_text(static_cast<std::size_t>(count), used, remaining);
    std::vector<unsigned short> units(static_cast<std::size_t>(count) + 1U);
    const int written = FPDFText_GetText(text.page, 0, count, units.data());
    const std::size_t length = written > 0 ? static_cast<std::size_t>(written) - 1U : 0U; // without the NUL
    return page_text_from_utf16(std::span<const std::uint16_t>(units.data(), length));
}

// The visible values of the page's text, combo-box and list-box fields, one a line (DR-571). A check box's or radio
// button's value is an export name, not what the page shows, so it is left out.
std::string form_field_text(FPDF_PAGE page, FPDF_FORMHANDLE form, std::size_t& used, std::size_t& remaining) {
    std::string out;
    if (form == nullptr) { return out; }
    const int count = FPDFPage_GetAnnotCount(page);
    for (int index = 0; index < count; ++index) {
        const AnnotationHandle annotation(FPDFPage_GetAnnot(page, index));
        if (annotation.annotation == nullptr || FPDFAnnot_GetSubtype(annotation.annotation) != FPDF_ANNOT_WIDGET) {
            continue;
        }
        const int type = FPDFAnnot_GetFormFieldType(form, annotation.annotation);
        if (type != FPDF_FORMFIELD_TEXTFIELD && type != FPDF_FORMFIELD_COMBOBOX && type != FPDF_FORMFIELD_LISTBOX) {
            continue;
        }
        const unsigned long bytes = FPDFAnnot_GetFormFieldValue(form, annotation.annotation, nullptr, 0);
        if (bytes <= sizeof(unsigned short)) { continue; } // the NUL alone
        if (bytes % sizeof(unsigned short)) { throw Error(ErrorKind::Invalid, "invalid PDF form text length"); }
        charge_text(bytes / sizeof(unsigned short) - 1U, used, remaining);
        std::vector<unsigned short> units(bytes / sizeof(unsigned short));
        FPDFAnnot_GetFormFieldValue(form, annotation.annotation, units.data(), bytes);
        const std::string value =
            page_text_from_utf16(std::span<const std::uint16_t>(units.data(), units.size() - 1U));
        if (value.empty()) { continue; }
        if (!out.empty()) { out += '\n'; }
        out += value;
    }
    return out;
}

void render_page(FPDF_PAGE page, FPDF_FORMHANDLE form, const RenderSize& size, RenderedPage& out) {
    const BitmapHandle bitmap(FPDFBitmap_Create(size.width, size.height, 0));
    if (bitmap.bitmap == nullptr) { throw Error(ErrorKind::Invalid, "a PDF page could not be rendered"); }
    FPDFBitmap_FillRect(bitmap.bitmap, 0, 0, size.width, size.height, 0xFFFFFFFFU);
    FPDF_RenderPageBitmap(bitmap.bitmap, page, 0, 0, size.width, size.height, 0, FPDF_ANNOT);
    // The form fields' appearances, as a viewer draws them (a filled field without a stored appearance included).
    if (form != nullptr) { FPDF_FFLDraw(form, bitmap.bitmap, page, 0, 0, size.width, size.height, 0, FPDF_ANNOT); }
    const auto* pixels = static_cast<const std::uint8_t*>(FPDFBitmap_GetBuffer(bitmap.bitmap));
    const int stride   = FPDFBitmap_GetStride(bitmap.bitmap);
    out.width          = size.width;
    out.height         = size.height;
    out.rgb.resize(static_cast<std::size_t>(size.width) * static_cast<std::size_t>(size.height) * 3U);
    std::uint8_t* target = out.rgb.data();
    for (int y = 0; y < size.height; ++y) {
        const std::uint8_t* row = pixels + static_cast<std::ptrdiff_t>(y) * stride;
        for (int x = 0; x < size.width; ++x) {
            // BGRx
            target[0] = row[4 * x + 2];
            target[1] = row[4 * x + 1];
            target[2] = row[4 * x + 0];
            target += 3;
        }
    }
}

int checked_page_count(const DocumentHandle& document, std::uint32_t max_pages) {
    const int count = FPDF_GetPageCount(document.document);
    if (count < 0 || static_cast<std::uint32_t>(count) > max_pages) {
        throw Error(ErrorKind::TooManyPages, "the PDF has " + std::to_string(count) + " pages, more than the " +
                                                 std::to_string(max_pages) + " a document may hold");
    }
    return count;
}

} // namespace

bool available() noexcept { return true; }

std::vector<PageText> read_text(std::span<const std::uint8_t> bytes, std::uint32_t max_pages,
                                const std::function<void()>& checkpoint, std::size_t text_limit) {
    std::unique_lock lock = first_turn(checkpoint);
    DocumentHandle document;
    open(document, bytes);
    const FormHandle form(document.document);
    const int count = checked_page_count(document, max_pages);
    std::size_t remaining = std::min(text_limit, kRequestTextUnits);
    std::vector<PageText> pages(static_cast<std::size_t>(count));
    for (int index = 0; index < count; ++index) {
        between_pages(lock, checkpoint);
        const PageHandle handle(FPDF_LoadPage(document.document, index), form.form);
        if (handle.page == nullptr) {
            throw Error(ErrorKind::Invalid, "page " + std::to_string(index + 1) + " of the PDF could not be read");
        }
        PageText& page     = pages[static_cast<std::size_t>(index)];
        page.number        = static_cast<std::uint32_t>(index) + 1U;
        page.text          = page_text(handle.page, page.extracted_units, remaining);
        if (std::string fields = form_field_text(handle.page, form.form, page.extracted_units, remaining); !fields.empty()) {
            page.text += page.text.empty() ? fields : "\n" + fields;
        }
        page.width_points  = FPDF_GetPageWidthF(handle.page);
        page.height_points = FPDF_GetPageHeightF(handle.page);
    }
    return pages;
}

std::vector<RenderedPage> render(std::span<const std::uint8_t> bytes, std::span<const RenderRequest> pages,
                                 const std::function<void()>& checkpoint) {
    std::vector<RenderedPage> out;
    if (pages.empty()) { return out; }
    std::unique_lock lock = first_turn(checkpoint);
    DocumentHandle document;
    open(document, bytes);
    const FormHandle form(document.document);
    const int count = FPDF_GetPageCount(document.document);
    out.reserve(pages.size());
    for (const RenderRequest& request : pages) {
        between_pages(lock, checkpoint);
        if (request.number == 0 || request.number > static_cast<std::uint32_t>(std::max(count, 0)) ||
            request.size.width <= 0 || request.size.height <= 0) {
            throw std::invalid_argument("PDF render request names no page of the document");
        }
        const PageHandle handle(FPDF_LoadPage(document.document, static_cast<int>(request.number) - 1), form.form);
        if (handle.page == nullptr) {
            throw Error(ErrorKind::Invalid, "page " + std::to_string(request.number) + " of the PDF could not be read");
        }
        RenderedPage page;
        page.number = request.number;
        render_page(handle.page, form.form, request.size, page);
        out.push_back(std::move(page));
    }
    return out;
}

#else

bool available() noexcept { return false; }

std::vector<PageText> read_text(std::span<const std::uint8_t>, std::uint32_t, const std::function<void()>&, std::size_t) {
    throw Error(ErrorKind::Unavailable, "this build of Infernix has no PDF reader (built without PDFium)");
}

std::vector<RenderedPage> render(std::span<const std::uint8_t>, std::span<const RenderRequest>,
                                 const std::function<void()>&) {
    throw Error(ErrorKind::Unavailable, "this build of Infernix has no PDF reader (built without PDFium)");
}

#endif

} // namespace infernix::media::pdf
