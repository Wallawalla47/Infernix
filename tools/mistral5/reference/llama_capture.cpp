// Standalone comparison executable for ggml-org/llama.cpp
// 80ca635e13fe0baadbb82861e5937b0400ce7ba2. No Infernix linkage.
// Supply one frozen history (whitespace-separated IDs), including
// all but the last forced token. No chat template or implicit BOS.
#include "llama.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <memory>
#include <stdexcept>
#include <vector>

namespace {
namespace fs = std::filesystem;

std::ofstream output(const fs::path& path) {
    std::ofstream f(path, std::ios::binary);
    f.exceptions(std::ios::badbit | std::ios::failbit);
    return f;
}

void run(const char* gguf, const char* tokens, const fs::path& dir) {
    std::ifstream input(tokens);
    std::vector<llama_token> ids;
    for (int id; input >> id;) { ids.push_back(id); }
    if (!input.eof() || ids.size() < 2 || ids.size() > 4096) { throw std::runtime_error("invalid history"); }

    auto weights = llama_model_default_params();
    weights.n_gpu_layers = 0;
    std::unique_ptr<llama_model, decltype(&llama_model_free)> model(
        llama_model_load_from_file(gguf, weights), llama_model_free);
    if (!model) { throw std::runtime_error("model load"); }
    const auto* vocab = llama_model_get_vocab(model.get());
    const int n = llama_vocab_n_tokens(vocab);
    if (n != 262144 || std::any_of(ids.begin(), ids.end(), [=](int id) { return id < 0 || id >= n; })) {
        throw std::runtime_error("unexpected vocabulary or token ID");
    }
    auto options = llama_context_default_params();
    options.n_ctx = options.n_batch = options.n_ubatch = std::max(128U, static_cast<unsigned>(ids.size()));
    options.n_threads = options.n_threads_batch = 8;
    options.type_k = options.type_v = GGML_TYPE_BF16;
    options.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_DISABLED;
    std::unique_ptr<llama_context, decltype(&llama_free)> ctx(llama_init_from_model(model.get(), options), llama_free);
    if (!ctx) { throw std::runtime_error("context"); }
    if (!fs::create_directory(dir)) { throw std::runtime_error("need a fresh output directory"); }
    {
        auto f = output(dir / "pieces.bin");
        std::vector<char> buf(256);
        for (int i = 0; i < n; ++i) {
            auto len = llama_token_to_piece(vocab, i, buf.data(), static_cast<int>(buf.size()), 0, true);
            if (len < 0) {
                buf.resize(-len);
                len = llama_token_to_piece(vocab, i, buf.data(), static_cast<int>(buf.size()), 0, true);
            }
            if (len < 0) { throw std::runtime_error("vocabulary spelling"); }
            f.write(reinterpret_cast<const char*>(&len), sizeof(len));
            f.write(buf.data(), len);
        }
        f.close();
    }
    auto file = output(dir / "ids.i32");
    file.write(reinterpret_cast<const char*>(ids.data()), sizeof(llama_token) * ids.size());
    file.close();
    std::unique_ptr<llama_batch_ext, decltype(&llama_batch_ext_free)> batch(
        llama_batch_ext_init(ctx.get()), llama_batch_ext_free);
    if (!batch) { throw std::runtime_error("batch"); }
    const int count = static_cast<int>(ids.size());
    for (int width : {count, 1}) {
        llama_memory_clear(llama_get_memory(ctx.get()), true);
        auto f = output(dir / (width == 1 ? "decode.f32" : "prefill.f32"));
        for (int start = 0; start < count; start += width) {
            llama_batch_ext_clear(batch.get());
            for (int i = 0; i < width; ++i) {
                const llama_pos pos = start + i;
                if (llama_batch_ext_add_token(batch.get(), 0, ids[pos]) != i ||
                    !llama_batch_ext_set_pos(batch.get(), i, &pos) ||
                    !llama_batch_ext_set_output_logits(batch.get(), i, true)) {
                    throw std::runtime_error("batch entry");
                }
            }
            if (llama_process(ctx.get(), LLAMA_PROCESS_TYPE_DECODE, batch.get()) != 0) {
                throw std::runtime_error("decode");
            }
            for (int i = 0; i < width; ++i) {
                const auto* row = llama_get_logits_ith(ctx.get(), i);
                if (!row || !std::all_of(row, row + n, [](float x) { return std::isfinite(x); })) {
                    throw std::runtime_error("invalid logit row");
                }
                f.write(reinterpret_cast<const char*>(row), sizeof(float) * n);
            }
        }
        f.close();
        std::printf("llama.cpp CPU, width %d, rows %d, vocab %d, layers %d\n",
                    width, count, n, llama_model_n_layer(model.get()));
    }
    // Only a complete capture reports its actual linked build and resolved context.
    auto profile = output(dir / "profile.txt");
    profile << ggml_commit() << ' ' << llama_version() << ' ' << ggml_version() << '\n'
            << llama_n_ctx(ctx.get()) << ' ' << llama_n_batch(ctx.get()) << ' ' << llama_n_ubatch(ctx.get()) << ' '
            << llama_n_threads(ctx.get()) << ' ' << llama_n_threads_batch(ctx.get()) << ' ' << n << '\n'
            << weights.n_gpu_layers << ' ' << ggml_type_name(options.type_k) << ' ' << ggml_type_name(options.type_v)
            << ' ' << (options.flash_attn_type == LLAMA_FLASH_ATTN_TYPE_DISABLED) << '\n';
    profile.close();
}
} // namespace

int main(int argc, char** argv) {
    if (argc != 4) { return 2; }
    llama_backend_init();
    int status = 0;
    try { run(argv[1], argv[2], argv[3]); }
    catch (const std::exception& e) {
        std::fprintf(stderr, "%s\n", e.what());
        status = 1;
    }
    llama_backend_free();
    return status;
}
