#pragma once

#include <bit>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <span>
#include <stdexcept>

#if defined(__HIPCC__) || defined(__CUDACC__)
#define STRIX_BLOCK_PARTIAL_HD __host__ __device__
#else
#define STRIX_BLOCK_PARTIAL_HD
#endif

// The rounding and the codec below are written as separate binary32 operations: a multiply, then a subtract or a
// compare. A contracted multiply-subtract rounds once instead of twice and decodes a subnormal-scale group to a
// different word (for example code 124 of i8b64 at scale word 0x000108d5: 0x00010294 plain, 0x00010293 fused), so
// the device join, the host reference and the CPU row fold would disagree. Contraction is therefore off in these
// bodies for every setting that honours source pragmas (-ffp-contract=off / on / fast-honor-pragmas, the HIP
// default). Clang (device and host): a scoped pragma, the same instructions as a contraction-off translation unit.
// GCC takes the option per function, so the attribute sits on each function.
#if defined(__clang__)
#define STRIX_BLOCK_PARTIAL_NO_CONTRACT
#define STRIX_BLOCK_PARTIAL_NO_CONTRACT_SCOPE _Pragma("clang fp contract(off)")
#elif defined(__GNUC__)
#define STRIX_BLOCK_PARTIAL_NO_CONTRACT __attribute__((optimize("fp-contract=off")))
#define STRIX_BLOCK_PARTIAL_NO_CONTRACT_SCOPE
#else
#define STRIX_BLOCK_PARTIAL_NO_CONTRACT
#define STRIX_BLOCK_PARTIAL_NO_CONTRACT_SCOPE
#endif

namespace strix::dist::block_partials {

inline constexpr unsigned kValues = 64;
inline constexpr unsigned kPacketValues = 4;
inline constexpr unsigned kPackets = kValues / kPacketValues;
inline constexpr unsigned kScaleBytes = 4;
inline constexpr std::uint32_t kInfinity = 0x7f800000U;
inline constexpr std::uint32_t kMinNormal = 0x00800000U;
// At a >= 2^-118 even 127 / a fits in a normal FP32 value.
inline constexpr std::uint32_t kMinReciprocalScale = 0x04800000U;

STRIX_BLOCK_PARTIAL_HD constexpr std::size_t blocks(std::size_t count) {
    return count / kValues + (count % kValues != 0);
}

template<unsigned Bits>
inline constexpr unsigned kPacketBytes = Bits * kPacketValues / 8;

template<unsigned Bits>
inline constexpr unsigned kBlockBytes = kScaleBytes + kPackets * kPacketBytes<Bits>;

template<unsigned Bits>
inline constexpr unsigned kMaxCode = (1U << (Bits - 1)) - 1U;

STRIX_BLOCK_PARTIAL_HD inline std::uint32_t float_word(float value) {
#if defined(__HIPCC__) || defined(__CUDACC__)
    return __builtin_bit_cast(std::uint32_t, value);
#else
    return std::bit_cast<std::uint32_t>(value);
#endif
}

STRIX_BLOCK_PARTIAL_HD inline float word_float(std::uint32_t word) {
#if defined(__HIPCC__) || defined(__CUDACC__)
    return __builtin_bit_cast(float, word);
#else
    return std::bit_cast<float>(word);
#endif
}

STRIX_BLOCK_PARTIAL_HD constexpr std::uint32_t magnitude(std::uint32_t word) { return word & 0x7fffffffU; }

STRIX_BLOCK_PARTIAL_HD STRIX_BLOCK_PARTIAL_NO_CONTRACT inline std::uint32_t round_positive(float value) {
    STRIX_BLOCK_PARTIAL_NO_CONTRACT_SCOPE
    const auto whole = static_cast<std::uint32_t>(value);
    return whole + (value - static_cast<float>(whole) >= 0.5F);
}

template<unsigned Bytes>
STRIX_BLOCK_PARTIAL_HD inline void write_word(std::byte* ptr, std::uint32_t word) {
    for (unsigned i = 0; i < Bytes; ++i) ptr[i] = static_cast<std::byte>((word >> (8U * i)) & 0xffU);
}

template<unsigned Bytes>
STRIX_BLOCK_PARTIAL_HD inline std::uint32_t read_word(const std::byte* ptr) {
    std::uint32_t word = 0;
    for (unsigned i = 0; i < Bytes; ++i) word |= static_cast<std::uint32_t>(ptr[i]) << (8U * i);
    return word;
}

// The scale word is the block maximum a, with effective step a / Q.
// The subnormal scale case uses units of 2^-149 without FP32 denormal arithmetic.
template<unsigned Bits>
STRIX_BLOCK_PARTIAL_HD STRIX_BLOCK_PARTIAL_NO_CONTRACT inline std::uint32_t encode(std::uint32_t word, std::uint32_t scale,
                                                                              float multiplier) {
    STRIX_BLOCK_PARTIAL_NO_CONTRACT_SCOPE
    const auto mag = magnitude(word);
    if (scale == 0 || mag >= kInfinity) return 0;
    constexpr unsigned q = kMaxCode<Bits>;
    const float scaled = multiplier != 0 ? word_float(mag) * multiplier
        : (scale < kMinNormal ? static_cast<float>(mag) / static_cast<float>(scale)
                              : word_float(mag) / word_float(scale)) * static_cast<float>(q);
    const auto rounded = round_positive(scaled);
    const unsigned code = rounded > q ? q : rounded;
    return ((word >> 31U) != 0 ? 0U - code : code) & ((1U << Bits) - 1U);
}

template<unsigned Bits>
STRIX_BLOCK_PARTIAL_HD STRIX_BLOCK_PARTIAL_NO_CONTRACT inline float decode(std::uint32_t code, std::uint32_t scale) {
    STRIX_BLOCK_PARTIAL_NO_CONTRACT_SCOPE
    constexpr unsigned sign = 1U << (Bits - 1U);
    const int signed_code = static_cast<int>(code ^ sign) - static_cast<int>(sign);
    const float ratio = static_cast<float>(signed_code) / static_cast<float>(kMaxCode<Bits>);
    if (scale < kMinNormal) {
        const float mag = (ratio < 0 ? -ratio : ratio) * static_cast<float>(scale);
        const auto word = round_positive(mag);
        return word_float(word | (ratio < 0 ? 0x80000000U : 0U));
    }
    return ratio * word_float(scale);
}

template<unsigned Bits>
STRIX_BLOCK_PARTIAL_HD inline void pack_packet(std::byte* dst, const std::uint32_t* words, std::uint32_t scale) {
    const float multiplier = scale >= kMinReciprocalScale ? static_cast<float>(kMaxCode<Bits>) / word_float(scale) : 0.0F;
    std::uint32_t packed = 0;
    for (unsigned i = 0; i < kPacketValues; ++i) packed |= encode<Bits>(words[i], scale, multiplier) << (Bits * i);
    write_word<kPacketBytes<Bits>>(dst, packed);
}

template<unsigned Bits>
STRIX_BLOCK_PARTIAL_HD inline void unpack_packet(const std::byte* block, unsigned packet, float* dst) {
    const auto scale = read_word<kScaleBytes>(block);
    const auto packed = read_word<kPacketBytes<Bits>>(block + kScaleBytes + packet * kPacketBytes<Bits>);
    for (unsigned i = 0; i < kPacketValues; ++i) dst[i] = decode<Bits>((packed >> (Bits * i)) & ((1U << Bits) - 1U), scale);
}

// CPU reference for the device packet body. Returns false if a nonfinite partial
// was replaced by zero. The caller must discard that exchange.
template<unsigned Bits>
inline bool pack(std::span<const float> source, std::span<std::byte> wire) {
    static_assert(Bits == 8 || Bits == 6 || Bits == 4);
    const std::size_t count = blocks(source.size());
    if (count > std::numeric_limits<std::size_t>::max() / kBlockBytes<Bits> ||
        wire.size() != count * kBlockBytes<Bits>)
        throw std::invalid_argument("block partials: pack size mismatch");
    bool valid = true;
    for (std::size_t b = 0; b < count; ++b) {
        std::uint32_t words[kValues]{}, scale = 0;
        const std::size_t first = b * kValues;
        for (unsigned i = 0; i < kValues && i < source.size() - first; ++i) {
            words[i] = float_word(source[first + i]);
            const auto mag = magnitude(words[i]);
            if (mag >= kInfinity) valid = false;
            else if (mag > scale) scale = mag;
        }
        auto* block = wire.data() + b * kBlockBytes<Bits>;
        write_word<kScaleBytes>(block, scale);
        for (unsigned p = 0; p < kPackets; ++p)
            pack_packet<Bits>(block + kScaleBytes + p * kPacketBytes<Bits>, words + p * kPacketValues, scale);
    }
    return valid;
}

template<unsigned Bits>
inline void unpack(std::span<const std::byte> wire, std::span<float> output) {
    static_assert(Bits == 8 || Bits == 6 || Bits == 4);
    const std::size_t count = blocks(output.size());
    if (count > std::numeric_limits<std::size_t>::max() / kBlockBytes<Bits> ||
        wire.size() != count * kBlockBytes<Bits>)
        throw std::invalid_argument("block partials: unpack size mismatch");
    for (std::size_t b = 0; b < count; ++b) {
        const auto* block = wire.data() + b * kBlockBytes<Bits>;
        for (unsigned p = 0; p < kPackets; ++p) {
            float values[kPacketValues];
            unpack_packet<Bits>(block, p, values);
            const std::size_t first = b * kValues + p * kPacketValues;
            for (unsigned i = 0; i < kPacketValues && first + i < output.size(); ++i)
                output[first + i] = values[i];
        }
    }
}

}  // namespace strix::dist::block_partials

#undef STRIX_BLOCK_PARTIAL_HD
#undef STRIX_BLOCK_PARTIAL_NO_CONTRACT
#undef STRIX_BLOCK_PARTIAL_NO_CONTRACT_SCOPE
