#pragma once

#include "strix/weight/admission.hpp"
#include "strix/file_snapshot.hpp"
#include "pack_integrity.hpp"
#include "weight/posix_read.hpp"

#include <memory>

#include <stdexcept>
#include <string>
#include <utility>

#include <sys/stat.h>

namespace strix::weight {

// Keep the digest tied to the descriptor used for payload reads, even across renames.
[[nodiscard]] inline FileIdentity verify_open_shard(posix_read::OpenFile file, const PackShard& shard,
                              const std::filesystem::path& canonical_root,
                              const posix_read::OpenPolicy& policy) {
    namespace fs = std::filesystem;
    const auto before = fd_identity(file.fd);
    const auto target = fs::canonical(shard.path);
    struct stat st{};
    if (::stat(target.c_str(), &st) != 0 || file_identity(st) != before)
        throw std::runtime_error("shard changed while opening: " + shard.path.string());
    const auto relative = target.lexically_relative(canonical_root);
    const auto named = fs::path(shard.name).lexically_normal();
    const bool external = named.is_absolute() || (!named.empty() && *named.begin() == "..") ||
                          relative.empty() || *relative.begin() == "..";
    if (!shard.integrity) {
        if (external) throw std::runtime_error("external shard requires shard_integrity: " + shard.name);
        return before;
    }
    constexpr std::size_t chunk = std::size_t{1} << 20U;
    void* allocation = nullptr;
    if (::posix_memalign(&allocation, posix_read::kAlign, 2 * chunk) != 0) throw std::bad_alloc();
    const std::unique_ptr<void, decltype(&std::free)> owner(allocation, &std::free);
    auto* buffer = static_cast<std::uint8_t*>(allocation);
    verify_shard_content(*shard.integrity, shard.name, before.size, {buffer, chunk},
        [&](std::uint64_t offset, std::span<std::uint8_t> bytes) {
            posix_read::read(file, bytes.data(), bytes.size(), offset, {buffer + chunk, chunk}, policy, shard.name);
        });
    if (fd_identity(file.fd) != before)
        throw std::runtime_error("shard changed while hashing: " + shard.name);
    return before;
}

inline TensorIndex index_open_safetensors(int fd, const std::string& path, std::string shard, const FileIdentity& identity) {
    std::shared_ptr<const Source> source;
    Status status = open_source(path, source, std::move(shard));
    TensorIndex index;
    if (status) status = index_safetensors(source, index);
    if (!status) throw std::runtime_error("pack " + path + ": " + status.detail);

    // Header offsets apply only to the file retained for payload reads.
    const auto key = source_file_key(*source);
    if (fd_identity(fd) != identity || identity.size != source->size() ||
        (key && *key != FileKey{identity.dev, identity.ino}))
        throw std::runtime_error("pack " + path + ": shard changed while it was opened");
    return index;
}

}  // namespace strix::weight
