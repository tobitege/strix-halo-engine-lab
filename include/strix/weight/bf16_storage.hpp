#pragma once

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <span>
#include <stdexcept>

namespace strix::weight {

// The compact image can widen to every original bit, including signed zero
// and representable NaN payloads. This is a storage check, with no FP operation.
inline bool bf16_storage_exact(std::span<const std::byte> f32) noexcept {
    if (f32.size() % sizeof(std::uint32_t) != 0U) return false;
    for (std::size_t i = 0; i < f32.size(); i += sizeof(std::uint32_t)) {
        std::uint32_t bits;
        std::memcpy(&bits, f32.data() + i, sizeof(bits));
        if ((bits & 0xffffU) != 0U) return false;
    }
    return true;
}

// The caller has already validated the entire source with bf16_storage_exact.
// Chunking lets a loader upload through a bounded staging buffer.
inline void copy_bf16_storage(std::span<const std::byte> exact_f32, std::span<std::uint16_t> bf16) {
    if (exact_f32.size() % sizeof(std::uint32_t) != 0U ||
        exact_f32.size() / sizeof(std::uint32_t) != bf16.size())
        throw std::invalid_argument("compact BF16 storage: source and destination sizes differ");
    for (std::size_t i = 0; i < bf16.size(); ++i) {
        std::uint32_t bits;
        std::memcpy(&bits, exact_f32.data() + i * sizeof(bits), sizeof(bits));
        bf16[i] = static_cast<std::uint16_t>(bits >> 16U);
    }
}

} // namespace strix::weight
