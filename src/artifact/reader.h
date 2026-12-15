#pragma once

#include "artifact/framing.h"
#include "artifact/schema.h"
#include "core/file_identity.h"
#include "core/weight_view.h"

#include <filesystem>
#include <memory>
#include <span>

namespace infernix::artifact {

struct ReadSegment {
    std::size_t file_index           = 0;
    std::uint64_t file_offset        = 0;
    std::uint64_t destination_offset = 0;
    std::uint64_t bytes              = 0;
};

// Owns the cold directory and lazily opened files. Runtime views borrow materialized storage,
// never this Reader. Encodings are interpreted only for requested objects.
class Reader {
public:
    explicit Reader(const std::filesystem::path& path);
    ~Reader();
    Reader(Reader&&) noexcept;
    Reader& operator=(Reader&&) noexcept;
    Reader(const Reader&)            = delete;
    Reader& operator=(const Reader&) = delete;

    [[nodiscard]] const Directory& directory() const noexcept;
    [[nodiscard]] const ArtifactId& artifact_id() const noexcept;
    [[nodiscard]] std::uint64_t file_bytes() const noexcept;
    [[nodiscard]] ObjectHandle find(std::string_view id) const;
    [[nodiscard]] const WeightGeometry& geometry(ObjectHandle handle) const;
    void validate_object(ObjectHandle handle) const;

    [[nodiscard]] std::vector<ReadSegment> segments(std::uint64_t offset,
                                                    std::uint64_t bytes) const;
    void read_into(std::uint64_t offset, std::span<std::byte> destination) const;
    [[nodiscard]] std::vector<std::byte> read_range(std::uint64_t offset,
                                                    std::uint64_t bytes) const;
    [[nodiscard]] std::vector<std::byte> read_object(ObjectHandle handle) const;
    [[nodiscard]] std::size_t read_direct(std::size_t file_index, std::uint64_t file_offset,
                                          std::span<std::byte> destination) const;
    // The path of file `file_index` (0: the entry), after its header is validated.
    [[nodiscard]] std::filesystem::path file_path(std::size_t file_index) const;
    // The identity of file `file_index` (0: the entry) read from the handle the Reader validated.
    // A reader that reopens the path later (the streamed expert tier) compares the file it opened to this and fails the
    // load on a mismatch, so it never reads offsets validated on another file.
    [[nodiscard]] const FileIdentity& identity(std::size_t file_index) const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace infernix::artifact
