#pragma once

#include "core/sha256.hpp"
#include "strix/weight/shard_integrity.hpp"

#include <algorithm>
#include <span>
#include <stdexcept>

namespace strix::weight {

// The reader must fill the entire requested interval or throw. The caller
// owns the file and checks that its identity survives the read.
template<class Read>
void verify_shard_content(const ShardIntegrity& expected, const std::string& name, std::uint64_t size,
                          std::span<std::uint8_t> buffer, Read read) {
    if (size != expected.bytes) throw std::runtime_error("shard size mismatch: " + name);
    if (buffer.empty()) throw std::logic_error("shard verification requires a read buffer");
    core::Sha256 hash;
    for (std::uint64_t offset = 0; offset < size;) {
        const auto bytes = static_cast<std::size_t>(std::min<std::uint64_t>(buffer.size(), size - offset));
        read(offset, buffer.first(bytes));
        hash.update(buffer.data(), bytes);
        offset += bytes;
    }
    if (hash.finish_hex() != expected.sha256) throw std::runtime_error("shard SHA-256 mismatch: " + name);
}

}  // namespace strix::weight
