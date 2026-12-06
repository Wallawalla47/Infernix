#include "core/read_only_file.h"

#ifndef NOMINMAX
#    define NOMINMAX
#endif
#include <windows.h>

#include <algorithm>
#include <chrono>
#include <exception>
#include <limits>
#include <stdexcept>
#include <system_error>
#include <thread>
#include <vector>

namespace infernix {
namespace {

// Unbuffered, overlapped reads are submitted as fast as ring slots allow. Windows can reject a
// submission when the volume's outstanding-I/O or locked-page budget is momentarily spent; the same
// read succeeds a few milliseconds later. These codes are transient, so retrying them is correct.
// Anything else is a real failure and stays fatal.
[[nodiscard]] bool retryable_submit_error(DWORD error) noexcept {
    return error == ERROR_NO_SYSTEM_RESOURCES || error == ERROR_NOT_ENOUGH_MEMORY ||
           error == ERROR_NOT_ENOUGH_QUOTA;
}

constexpr int kSubmitRetries       = 12;
constexpr auto kSubmitRetryBackoff = std::chrono::milliseconds(2);

void close_handle(HANDLE& handle) noexcept {
    if (handle != nullptr && handle != INVALID_HANDLE_VALUE) {
        ::CloseHandle(handle);
        handle = nullptr;
    }
}

} // namespace

struct ReadOnlyFile::Impl {
    HANDLE mapping_file   = INVALID_HANDLE_VALUE;
    HANDLE direct_file    = INVALID_HANDLE_VALUE;
    HANDLE mapping        = nullptr;
    const std::byte* data = nullptr;
    std::size_t size      = 0;

    explicit Impl(const std::filesystem::path& path, FileMapping map) {
        // A read-only consumer imposes the loosest sharing: POSIX open and unlink are always
        // permissive, so a mapped artifact must not block re-reading or replacement (for
        // example swapping in a new .ninfer while a server still has it mapped). Reads still
        // observe the live size (see current_bytes). A mapped file still cannot be truncated
        // or resized (ERROR_USER_MAPPED_FILE); callers must close the mapping first.
        mapping_file = ::CreateFileW(path.c_str(), GENERIC_READ,
                                     FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE,
                                     nullptr, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
        if (mapping_file == INVALID_HANDLE_VALUE) {
            throw std::system_error(static_cast<int>(::GetLastError()), std::system_category(),
                                    "CreateFileW " + path.string());
        }

        LARGE_INTEGER file_size{};
        if (!::GetFileSizeEx(mapping_file, &file_size)) {
            const auto error = ::GetLastError();
            close_handle(mapping_file);
            throw std::system_error(static_cast<int>(error), std::system_category(),
                                    "GetFileSizeEx " + path.string());
        }
        if (file_size.QuadPart < 0 ||
            static_cast<std::uint64_t>(file_size.QuadPart) >
                static_cast<std::uint64_t>(std::numeric_limits<std::size_t>::max())) {
            close_handle(mapping_file);
            throw std::overflow_error("file size does not fit the process address space");
        }

        size = static_cast<std::size_t>(file_size.QuadPart);
        if (map == FileMapping::None) {
            close_handle(mapping_file); // no buffered handle either: nothing caches the file's data
        } else if (size != 0) {
            mapping = ::CreateFileMappingW(mapping_file, nullptr, PAGE_READONLY, 0, 0, nullptr);
            if (mapping == nullptr) {
                const auto error = ::GetLastError();
                close_handle(mapping_file);
                throw std::system_error(static_cast<int>(error), std::system_category(),
                                        "CreateFileMappingW " + path.string());
            }
            const void* view = ::MapViewOfFile(mapping, FILE_MAP_READ, 0, 0, 0);
            if (view == nullptr) {
                const auto error = ::GetLastError();
                close_handle(mapping);
                close_handle(mapping_file);
                throw std::system_error(static_cast<int>(error), std::system_category(),
                                        "MapViewOfFile " + path.string());
            }
            data = static_cast<const std::byte*>(view);
        }

        direct_file =
            ::CreateFileW(path.c_str(), GENERIC_READ,
                          FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE, nullptr,
                          OPEN_EXISTING,
                          FILE_ATTRIBUTE_NORMAL | FILE_FLAG_NO_BUFFERING | FILE_FLAG_OVERLAPPED |
                              FILE_FLAG_SEQUENTIAL_SCAN,
                          nullptr);
        if (direct_file == INVALID_HANDLE_VALUE) {
            const auto error = ::GetLastError();
            if (data != nullptr) { ::UnmapViewOfFile(data); }
            data = nullptr;
            close_handle(mapping);
            close_handle(mapping_file);
            throw std::system_error(static_cast<int>(error), std::system_category(),
                                    "CreateFileW direct " + path.string());
        }
    }

    ~Impl() {
        if (data != nullptr) { ::UnmapViewOfFile(data); }
        close_handle(mapping);
        close_handle(direct_file);
        close_handle(mapping_file);
    }
};

ReadOnlyFile::ReadOnlyFile(const std::filesystem::path& path, FileMapping mapping)
    : impl_(std::make_unique<Impl>(path, mapping)) {}

ReadOnlyFile::~ReadOnlyFile()                                  = default;
ReadOnlyFile::ReadOnlyFile(ReadOnlyFile&&) noexcept            = default;
ReadOnlyFile& ReadOnlyFile::operator=(ReadOnlyFile&&) noexcept = default;

std::span<const std::byte> ReadOnlyFile::mapped_bytes() const noexcept {
    return {impl_->data, impl_->data != nullptr ? impl_->size : 0}; // FileMapping::None: empty
}

std::uint64_t ReadOnlyFile::current_bytes() const noexcept {
    LARGE_INTEGER size{};
    const bool buffered = impl_->mapping_file != nullptr && impl_->mapping_file != INVALID_HANDLE_VALUE;
    const HANDLE file   = buffered ? impl_->mapping_file : impl_->direct_file; // FileMapping::None: no buffered handle
    if (!::GetFileSizeEx(file, &size) || size.QuadPart < 0) {
        return impl_->size;
    }
    return static_cast<std::uint64_t>(size.QuadPart);
}

void ReadOnlyFile::read_direct_blocks(std::span<const std::uint64_t> offsets, std::size_t block_bytes,
                                      std::span<std::byte> ring,
                                      const std::function<void(std::size_t, std::span<const std::byte>)>& consume) const {
    if (block_bytes == 0 || block_bytes > std::numeric_limits<DWORD>::max() || ring.size() < block_bytes) {
        throw std::invalid_argument("direct block reads need a ring of at least one block");
    }
    const std::size_t slots = ring.size() / block_bytes;
    constexpr std::size_t kIdle = std::numeric_limits<std::size_t>::max();
    // One OVERLAPPED per ring slot and no event objects: completion is polled, which is a memory
    // read (HasOverlappedIoCompleted), not a system call.
    std::vector<OVERLAPPED> operations(slots);
    std::vector<std::size_t> reading(slots, kIdle);
    std::vector<std::size_t> idle;
    idle.reserve(slots);
    for (std::size_t s = slots; s-- > 0;) { idle.push_back(s); }
    std::size_t next = 0, in_flight = 0;
    int submit_retries = 0;
    DWORD failure      = ERROR_SUCCESS;
    bool short_read    = false;
    std::exception_ptr consume_error;
    const auto failed = [&] { return failure != ERROR_SUCCESS || short_read || consume_error; };
    while (in_flight > 0 || (next < offsets.size() && !failed())) {
        while (next < offsets.size() && !idle.empty() && !failed()) {
            const std::size_t slot = idle.back();
            OVERLAPPED& op         = operations[slot];
            op                     = OVERLAPPED{};
            op.Offset              = static_cast<DWORD>(offsets[next] & 0xffffffffULL);
            op.OffsetHigh          = static_cast<DWORD>(offsets[next] >> 32U);
            if (!::ReadFile(impl_->direct_file, ring.data() + slot * block_bytes, static_cast<DWORD>(block_bytes),
                            nullptr, &op)) {
                const DWORD error = ::GetLastError();
                if (error != ERROR_IO_PENDING) {
                    if (retryable_submit_error(error) && submit_retries < kSubmitRetries) {
                        // The slot was not taken out of `idle`, and `next` did not advance, so the
                        // outer loop re-submits this same offset after a short backoff.
                        ++submit_retries;
                        std::this_thread::sleep_for(kSubmitRetryBackoff * (1 << (submit_retries - 1)));
                        break;
                    }
                    failure = error;
                    break;
                }
            }
            idle.pop_back();
            reading[slot] = next++;
            ++in_flight;
        }
        bool progressed = false;
        for (std::size_t slot = 0; slot < slots && in_flight > 0; ++slot) {
            if (reading[slot] == kIdle || !HasOverlappedIoCompleted(&operations[slot])) { continue; }
            DWORD bytes = 0;
            if (!::GetOverlappedResult(impl_->direct_file, &operations[slot], &bytes, FALSE)) {
                if (failure == ERROR_SUCCESS) { failure = ::GetLastError(); }
            } else if (bytes != block_bytes) {
                short_read = true;
            } else if (!failed()) {
                try {
                    consume(reading[slot], std::span<const std::byte>(ring.data() + slot * block_bytes, block_bytes));
                } catch (...) { consume_error = std::current_exception(); }
            }
            reading[slot] = kIdle;
            idle.push_back(slot);
            --in_flight;
            progressed = true;
        }
        if (!progressed && in_flight > 0) { YieldProcessor(); }
    }
    if (consume_error) { std::rethrow_exception(consume_error); }
    if (failure != ERROR_SUCCESS) {
        throw std::system_error(static_cast<int>(failure), std::system_category(), "direct block read");
    }
    if (short_read) { throw std::runtime_error("direct block read: a read did not complete in full"); }
}

std::size_t ReadOnlyFile::read_direct(std::uint64_t offset,
                                      std::span<std::byte> destination) const {
    constexpr auto max_file_offset =
        static_cast<std::uint64_t>(std::numeric_limits<std::int64_t>::max());
    if (offset > max_file_offset || destination.size() > max_file_offset - offset) {
        throw std::overflow_error("direct file read exceeds platform I/O limits");
    }

    // Blocks of kBlock bytes with up to kDepth in flight: an NVMe needs the queue depth (one
    // synchronous read at a time reached 5.4-5.9 GB/s on a 990 PRO, 8 MiB x 16 in flight 7.0;
    // the expert banks load through here). A read of at most one block is a single request.
    constexpr std::size_t kBlock = 8ULL << 20;
    constexpr std::size_t kDepth = 16;
    const std::size_t blocks     = (destination.size() + kBlock - 1) / kBlock;
    const std::size_t slots      = std::min(kDepth, blocks);
    // One OVERLAPPED and one event per slot: a pass finds the finished reads (HasOverlappedIoCompleted, a
    // memory read), and when none has finished the thread sleeps until one does. These reads take
    // milliseconds each, so the wake costs nothing against them, where a spin held a core for the whole
    // read (seconds for the expert banks, while other threads zero and upload). read_direct_blocks keeps
    // its spin: its 4 KiB reads complete in tens of microseconds.
    struct Events {
        std::vector<HANDLE> handles;
        ~Events() {
            for (const HANDLE handle : handles) { ::CloseHandle(handle); }
        }
    } events;
    events.handles.reserve(slots);
    for (std::size_t s = 0; s < slots; ++s) {
        const HANDLE event = ::CreateEventW(nullptr, TRUE, FALSE, nullptr);
        if (event == nullptr) {
            throw std::system_error(static_cast<int>(::GetLastError()), std::system_category(), "direct file read: CreateEventW");
        }
        events.handles.push_back(event);
    }
    std::vector<OVERLAPPED> operations(slots);
    std::vector<std::size_t> reading(slots, blocks);
    std::vector<DWORD> landed(blocks, 0);
    std::size_t next = 0, in_flight = 0, end_block = blocks; // blocks at or past end_block are not read
    DWORD failure = ERROR_SUCCESS;
    while (in_flight > 0 || (next < end_block && failure == ERROR_SUCCESS)) {
        bool progressed = false;
        for (std::size_t s = 0; s < slots; ++s) {
            if (reading[s] != blocks) {
                if (!HasOverlappedIoCompleted(&operations[s])) { continue; }
                DWORD bytes = 0;
                if (!::GetOverlappedResult(impl_->direct_file, &operations[s], &bytes, FALSE)) {
                    const DWORD error = ::GetLastError();
                    if (error == ERROR_HANDLE_EOF) {
                        end_block = std::min(end_block, reading[s]);
                    } else if (failure == ERROR_SUCCESS) {
                        failure = error;
                    }
                } else {
                    landed[reading[s]] = bytes;
                    if (bytes != std::min(kBlock, destination.size() - reading[s] * kBlock)) {
                        end_block = std::min(end_block, reading[s] + 1); // the file ends in this block
                    }
                }
                reading[s] = blocks;
                --in_flight;
                progressed = true;
            }
            if (next < end_block && failure == ERROR_SUCCESS) {
                const std::size_t at         = next * kBlock;
                const auto amount            = static_cast<DWORD>(std::min(kBlock, destination.size() - at));
                const std::uint64_t absolute = offset + at;
                OVERLAPPED& operation        = operations[s];
                operation                    = OVERLAPPED{};
                operation.Offset             = static_cast<DWORD>(absolute & 0xffffffffULL);
                operation.OffsetHigh         = static_cast<DWORD>(absolute >> 32U);
                operation.hEvent             = events.handles[s]; // ReadFile resets it, the completion sets it
                if (!::ReadFile(impl_->direct_file, destination.data() + at, amount, nullptr, &operation)) {
                    const DWORD error = ::GetLastError();
                    if (error == ERROR_HANDLE_EOF) {
                        end_block = std::min(end_block, next);
                        continue;
                    }
                    if (error != ERROR_IO_PENDING) {
                        failure = error;
                        continue;
                    }
                }
                reading[s] = next++;
                ++in_flight;
                progressed = true;
            }
        }
        if (!progressed && in_flight > 0) {
            HANDLE waiting[kDepth];
            DWORD count = 0;
            for (std::size_t s = 0; s < slots; ++s) {
                if (reading[s] != blocks) { waiting[count++] = events.handles[s]; }
            }
            // A failed wait (it cannot time out) falls back to the next pass's poll.
            if (::WaitForMultipleObjects(count, waiting, FALSE, INFINITE) == WAIT_FAILED) { YieldProcessor(); }
        }
    }
    if (failure != ERROR_SUCCESS) {
        throw std::system_error(static_cast<int>(failure), std::system_category(), "direct file read");
    }
    // The bytes read contiguously from `offset`: whole blocks up to the first short one.
    std::size_t total = 0;
    for (std::size_t b = 0; b < end_block; ++b) {
        total += landed[b];
        if (landed[b] != std::min(kBlock, destination.size() - b * kBlock)) { break; }
    }
    return total;
}

} // namespace infernix
