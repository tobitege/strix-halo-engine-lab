#pragma once
// Loads-ahead chunks of a strided sequential chain (one leaf of a CTA-wide dot product).
//
// A leaf visits features leaf, leaf + Stride, leaf + 2 Stride, ... < width and accumulates them in that order.
// When one CTA owns a row, the chain is latency bound: a plain loop waits for each load pair before its FMA. The
// chunked form issues the loads of Count consecutive visits (k < Count, at `loaded`) before the chunk's first FMA,
// then accumulates the `valid` ones in ascending k. Chunk after chunk, ascending k is the plain loop's visit order, so the
// terms and their order (and the bits of the sum) are the plain loop's. The chunk is explicit because a runtime
// unrolled loop takes the trip count modulo its factor in a serial remainder first: a leaf whose trip count is below
// the factor never reaches the unrolled body.
#include <cstdint>

namespace strix::core::ahead {

template <std::uint32_t Count, std::uint32_t Stride>
struct StridedChunks {
    static_assert(Count > 0U && Stride > 0U);
    static constexpr std::uint32_t count = Count;
    static constexpr std::uint32_t stride = Stride;
    // Distance between the first features of two chunks.
    static constexpr std::uint32_t step = Count * Stride;
    // Feature of visit k of the chunk starting at `first`.
    static constexpr std::uint32_t feature(std::uint32_t first, std::uint32_t k) noexcept { return first + k * Stride; }
    static constexpr bool valid(std::uint32_t first, std::uint32_t k, std::uint32_t width) noexcept {
        return feature(first, k) < width;
    }
    // Index a chunk loads for visit k (width > first): the feature itself when valid, otherwise the last feature, so
    // every load of a chunk is unconditional and in bounds (no branch, hence no wait, between the loads); an invalid
    // visit's value is never accumulated.
    static constexpr std::uint32_t loaded(std::uint32_t first, std::uint32_t k, std::uint32_t width) noexcept {
        return valid(first, k, width) ? feature(first, k) : width - 1U;
    }
    // Chunks a leaf takes (each costs one load round trip instead of up to Count).
    static constexpr std::uint32_t chunks(std::uint32_t width, std::uint32_t leaf) noexcept {
        return leaf >= width ? 0U : (width - leaf - 1U) / step + 1U;
    }
};

}  // namespace strix::core::ahead
