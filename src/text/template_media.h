#pragma once

// Proof that a chat template emits the media placeholders of a request in the order of its media items (RX-1057).
//
// A template sees an image or video item only as {"type": "image"}: what it emits for it names no source, and the
// frontends bind the k-th placeholder to the k-th item. A custom template that renders two items of one modality in
// another order (reversed, sorted, a later message first) would hand each image another's pixels, unseen. The
// frontends render such a request a second time with a text item carrying a unique marker before each media item: in
// the input's order, placeholder k lies after marker k and before marker k + 1. A template that cannot be shown to do
// so is refused for requests with two or more items of one modality; one item, or one of each modality, binds
// unambiguously (the placeholders' modalities are checked) and is never probed.

#include <nlohmann/json.hpp>

#include <cstddef>
#include <string>
#include <string_view>
#include <vector>

namespace infernix::text {

[[nodiscard]] inline std::string media_order_marker(std::size_t index) {
    return "[[infernix-media-order-" + std::to_string(index) + "]]";
}

// Inserts before each item of a message's content array whose type is "image" or "video" a text item with the marker
// of its index among all of the messages' media items; returns how many it marked.
inline std::size_t mark_media_items(nlohmann::ordered_json& messages) {
    std::size_t count = 0;
    if (!messages.is_array()) { return 0; }
    for (auto& message : messages) {
        if (!message.is_object()) { continue; }
        const auto content = message.find("content");
        if (content == message.end() || !content->is_array()) { continue; }
        auto marked = nlohmann::ordered_json::array();
        for (auto& item : *content) {
            const auto type = item.is_object() ? item.find("type") : item.end();
            if (item.is_object() && type != item.end() && type->is_string() &&
                (*type == "image" || *type == "video")) {
                marked.push_back({{"type", "text"}, {"text", media_order_marker(count++)}});
            }
            marked.push_back(std::move(item));
        }
        *content = std::move(marked);
    }
    return count;
}

// Whether in `text` each placeholder (its byte offset, in output order) follows its own item's marker: `count` markers,
// each once, and marker k <= placeholder k < marker k + 1.
[[nodiscard]] inline bool media_in_input_order(std::string_view text, std::size_t count,
                                               const std::vector<std::size_t>& placeholders) {
    if (placeholders.size() != count) { return false; }
    std::vector<std::size_t> marks;
    marks.reserve(count);
    for (std::size_t k = 0; k < count; ++k) {
        const std::string marker = media_order_marker(k);
        const std::size_t at     = text.find(marker);
        if (at == std::string_view::npos || text.find(marker, at + 1) != std::string_view::npos) { return false; }
        marks.push_back(at);
    }
    for (std::size_t k = 0; k < count; ++k) {
        if (placeholders[k] < marks[k]) { return false; }
        if (k + 1 < count && placeholders[k] >= marks[k + 1]) { return false; }
    }
    return true;
}

[[nodiscard]] inline const char* media_order_refusal() {
    return "chat template: the order in which it renders a request's images or videos could not be shown to follow "
           "their order in the request, so they could bind to each other's placeholders; send one image or video of a "
           "kind per request, or use a template that renders media in message order";
}

} // namespace infernix::text
