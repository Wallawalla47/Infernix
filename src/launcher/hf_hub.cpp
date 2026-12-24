#include "launcher/hf_hub.h"

#include "launcher/util.h"

#include <curl/curl.h>

#include <algorithm>
#include <cctype>
#include <memory>
#include <stdexcept>

namespace infernix::launcher {
namespace {

size_t append_body(char* data, size_t size, size_t count, void* user) {
    auto* body = static_cast<std::string*>(user);
    body->append(data, size * count);
    // Bound API answers; a file listing is a few hundred kB.
    return body->size() > (64u << 20) ? 0 : size * count;
}

// Called about once a second even while nothing arrives (connecting, a stalled answer).
int cancel_progress(void* user, curl_off_t, curl_off_t, curl_off_t, curl_off_t) {
    return static_cast<const std::atomic<bool>*>(user)->load() ? 1 : 0;
}

} // namespace

HttpResult http_get(const std::string& url, const std::string& token, long timeout_seconds,
                    const std::atomic<bool>* cancel) {
    HttpResult result;
    std::unique_ptr<CURL, decltype(&curl_easy_cleanup)> curl(curl_easy_init(), &curl_easy_cleanup);
    if (!curl) {
        result.error = "cannot initialize libcurl";
        return result;
    }
    curl_slist* headers = nullptr;
    if (!token.empty()) { headers = curl_slist_append(headers, ("Authorization: Bearer " + token).c_str()); }
    headers = curl_slist_append(headers, "Accept: application/json");
    curl_easy_setopt(curl.get(), CURLOPT_URL, url.c_str());
    curl_easy_setopt(curl.get(), CURLOPT_HTTPHEADER, headers);
    curl_easy_setopt(curl.get(), CURLOPT_FOLLOWLOCATION, 1L);
    curl_easy_setopt(curl.get(), CURLOPT_MAXREDIRS, 10L);
    curl_easy_setopt(curl.get(), CURLOPT_PROTOCOLS_STR, "https,http");
    curl_easy_setopt(curl.get(), CURLOPT_REDIR_PROTOCOLS_STR, "https");
    curl_easy_setopt(curl.get(), CURLOPT_CONNECTTIMEOUT, 20L);
    curl_easy_setopt(curl.get(), CURLOPT_TIMEOUT, timeout_seconds);
    curl_easy_setopt(curl.get(), CURLOPT_NOSIGNAL, 1L);
    curl_easy_setopt(curl.get(), CURLOPT_USERAGENT, "infernix-launcher");
#ifdef _WIN32
    curl_easy_setopt(curl.get(), CURLOPT_SSL_OPTIONS, static_cast<long>(CURLSSLOPT_NATIVE_CA));
#endif
    curl_easy_setopt(curl.get(), CURLOPT_WRITEFUNCTION, append_body);
    curl_easy_setopt(curl.get(), CURLOPT_WRITEDATA, &result.body);
    if (cancel != nullptr) {
        curl_easy_setopt(curl.get(), CURLOPT_NOPROGRESS, 0L);
        curl_easy_setopt(curl.get(), CURLOPT_XFERINFOFUNCTION, cancel_progress);
        curl_easy_setopt(curl.get(), CURLOPT_XFERINFODATA, const_cast<std::atomic<bool>*>(cancel));
    }
    const CURLcode code = curl_easy_perform(curl.get());
    curl_slist_free_all(headers);
    if (code != CURLE_OK) {
        result.error = curl_easy_strerror(code);
        return result;
    }
    curl_easy_getinfo(curl.get(), CURLINFO_RESPONSE_CODE, &result.status);
    return result;
}

bool valid_repo_id(const std::string& repo) {
    const std::size_t slash = repo.find('/');
    if (slash == std::string::npos || slash == 0 || slash + 1 >= repo.size() ||
        repo.find('/', slash + 1) != std::string::npos || repo.size() > 200) {
        return false;
    }
    for (const char c : repo) {
        if (!(std::isalnum(static_cast<unsigned char>(c)) || c == '-' || c == '_' || c == '.' || c == '/')) {
            return false;
        }
    }
    return repo.find("..") == std::string::npos;
}

std::string url_encode_path(const std::string& path) {
    static constexpr char kHex[] = "0123456789ABCDEF";
    std::string out;
    for (const unsigned char c : path) {
        if (std::isalnum(c) || c == '-' || c == '_' || c == '.' || c == '~' || c == '/') {
            out.push_back(static_cast<char>(c));
        } else {
            out.push_back('%');
            out.push_back(kHex[c >> 4]);
            out.push_back(kHex[c & 15]);
        }
    }
    return out;
}

std::string hf_resolve_url(const std::string& repo, const std::string& revision, const std::string& path) {
    return "https://huggingface.co/" + repo + "/resolve/" + revision + "/" + url_encode_path(path);
}

HfListing hf_list_files(const std::string& repo, const std::string& token, const std::atomic<bool>* cancel,
                        const std::string& revision) {
    if (!valid_repo_id(repo)) { throw std::runtime_error("not a Hugging Face repository id: " + repo); }
    // `main` or a commit id: one path segment of letters, digits, '-', '_' and '.'.
    if (revision.empty() || revision.size() > 64 ||
        !std::all_of(revision.begin(), revision.end(), [](char c) {
            return std::isalnum(static_cast<unsigned char>(c)) || c == '-' || c == '_' || c == '.';
        })) {
        throw std::runtime_error("not a Hugging Face revision: " + revision);
    }
    const HttpResult result =
        http_get("https://huggingface.co/api/models/" + repo + "/revision/" + revision + "?blobs=true", token, 60, cancel);
    if (!result.error.empty()) { throw std::runtime_error("cannot reach huggingface.co: " + result.error); }
    if (result.status == 401 || result.status == 403) {
        throw std::runtime_error(repo + " is gated, private or not there (HTTP " + std::to_string(result.status) + "): " +
                                 kHfAccessHint);
    }
    if (result.status == 404) {
        // The endpoint names the revision too: a 404 is a missing repository or a missing revision of one.
        throw std::runtime_error(revision == "main" ? "no such repository: " + repo
                                                    : "no such repository, or no revision " + revision + " of it: " + repo);
    }
    if (result.status != 200) {
        throw std::runtime_error("huggingface.co answered HTTP " + std::to_string(result.status));
    }
    return parse_hf_listing(result.body, repo);
}

HfListing parse_hf_listing(const std::string& text, const std::string& repo) {
    HfListing listing;
    listing.repo = repo;
    try {
        const Json body = Json::parse(text);
        if (!body.is_object()) { throw std::runtime_error("not an object"); }
        // The commit the files are at: every transfer is pinned to it, so an answer that names none is refused
        // rather than read as the moving `main`.
        const std::string sha = json_or<std::string>(body, "sha", "");
        if (sha.empty() || sha.size() > 64 ||
            !std::all_of(sha.begin(), sha.end(), [](char c) { return std::isalnum(static_cast<unsigned char>(c)) != 0; })) {
            throw std::runtime_error("it names no commit");
        }
        listing.revision = sha;
        // An empty list is a real answer only as an array; a missing or mistyped one is not one.
        if (!body.contains("siblings") || !body["siblings"].is_array()) { throw std::runtime_error("it lists no files"); }
        for (const Json& sibling : body["siblings"]) {
            if (!sibling.is_object()) { throw std::runtime_error("a file entry is not an object"); }
            HfFile file;
            file.path = json_or<std::string>(sibling, "rfilename", "");
            if (file.path.empty()) { continue; }
            const bool sized = sibling.contains("size") && sibling["size"].is_number_unsigned();
            file.size        = sized ? sibling["size"].get<std::uint64_t>() : 0;
            file.size_known  = sized;
            if (sibling.contains("lfs") && sibling["lfs"].is_object()) {
                const Json& lfs = sibling["lfs"];
                if (lfs.contains("sha256") && lfs["sha256"].is_string()) {
                    file.sha256 = lower(lfs["sha256"].get<std::string>());
                }
                if (lfs.contains("size") && lfs["size"].is_number_unsigned()) {
                    file.size       = lfs["size"].get<std::uint64_t>();
                    file.size_known = true;
                }
            } else if (sibling.contains("blobId") && sibling["blobId"].is_string()) {
                file.git_blob = lower(sibling["blobId"].get<std::string>());
            }
            listing.files.push_back(std::move(file));
        }
    } catch (const std::exception& error) { // a Json exception is one
        throw std::runtime_error(std::string("unexpected answer from huggingface.co: ") + error.what());
    }
    return listing;
}

std::vector<HfAdapter> parse_adapter_search(const std::string& body) {
    std::vector<HfAdapter> adapters;
    try {
        const Json models = Json::parse(body);
        if (!models.is_array()) { throw std::runtime_error("unexpected answer from huggingface.co: not a list"); }
        for (const Json& model : models) {
            if (!model.is_object()) { continue; }
            bool config = false, weights = false;
            for (const Json& sibling : model.value("siblings", Json::array())) {
                const std::string path = json_or<std::string>(sibling, "rfilename", "");
                config  = config || path == "adapter_config.json";
                weights = weights || path == "adapter_model.safetensors";
            }
            // GGUF exports, merged models and folders of several adapters are not what --lora reads.
            if (!config || !weights) { continue; }
            HfAdapter adapter;
            adapter.repo = json_or<std::string>(model, "id", "");
            if (!valid_repo_id(adapter.repo)) { continue; }
            adapter.downloads     = json_or<std::uint64_t>(model, "downloads", 0);
            adapter.likes         = json_or<std::uint64_t>(model, "likes", 0);
            adapter.last_modified = json_or<std::string>(model, "lastModified", "");
            // `gated` is false, or "auto" / "manual" (how access is granted).
            const auto gated = model.find("gated");
            adapter.gated    = gated != model.end() && (gated->is_string() || (gated->is_boolean() && gated->get<bool>()));
            adapters.push_back(std::move(adapter));
        }
    } catch (const Json::exception& error) {
        throw std::runtime_error(std::string("unexpected answer from huggingface.co: ") + error.what());
    }
    return adapters;
}

std::vector<HfAdapter> hf_search_adapters(const std::string& base, const std::string& author, const std::string& search,
                                          int limit, const std::string& token, const std::atomic<bool>* cancel) {
    if (!valid_repo_id(base)) { throw std::runtime_error("not a Hugging Face repository id: " + base); }
    // `filter=peft` keeps PEFT repositories (`library=peft` is not a filter of this API); the file list tells
    // which hold the two files --lora reads.
    std::string url = "https://huggingface.co/api/models?filter=peft&filter=base_model:adapter:" + base +
                      "&sort=downloads&direction=-1&limit=" + std::to_string(std::clamp(limit, 1, 500)) +
                      "&expand%5B%5D=siblings&expand%5B%5D=downloads&expand%5B%5D=likes"
                      "&expand%5B%5D=lastModified&expand%5B%5D=gated";
    if (!author.empty()) {
        if (!valid_repo_id(author + "/x")) { throw std::runtime_error("not a Hugging Face account: " + author); }
        url += "&author=" + author;
    }
    if (!search.empty()) { url += "&search=" + url_encode_path(search); }
    const HttpResult result = http_get(url, token, 60, cancel);
    if (!result.error.empty()) { throw std::runtime_error("cannot reach huggingface.co: " + result.error); }
    if (result.status == 401 || result.status == 403) {
        throw std::runtime_error("huggingface.co refused the search (HTTP " + std::to_string(result.status) +
                                 "): check the token under Settings, Downloads");
    }
    if (result.status != 200) {
        throw std::runtime_error("huggingface.co answered HTTP " + std::to_string(result.status));
    }
    return parse_adapter_search(result.body);
}

} // namespace infernix::launcher
