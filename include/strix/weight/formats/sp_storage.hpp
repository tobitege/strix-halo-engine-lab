#pragma once

#include <array>
#include <bit>
#include <cstdint>
#include <span>

#if defined(__HIPCC__) || defined(__CUDACC__)
#define STRIX_SP_STORAGE_HD __host__ __device__
#else
#define STRIX_SP_STORAGE_HD
#endif

// Strix pack (SP2 / SP3 / SP4): the same 128-element row superblock with sign + magnitude-index codes, one scale byte
// per 32 elements and a per-tensor table of 2^(Bits-1) integer magnitudes (no zero level: the grid is centred).
//   SP4 (68 B): bytes [0, 64) codes, element j in byte j / 2 (low nibble = even j), code = sign << 3 | index
//   SP3 (52 B): bytes [0, 32) low 2 bits of every code, element j in byte j / 4 at bit 2 * (j % 4)
//               bytes [32, 48) high bit (the sign), element j in byte 32 + j / 8 at bit j % 8
//   SP2 (36 B): bytes [0, 32) codes as the SP3 low plane, code = sign << 1 | index
//   then 4 scale bytes, one per 32 elements. Scale byte b = e << 3 | m: scale = (1 + m / 8) * 2^(e + base), with the
//   tensor's base from the header.
// Weight = (sign ? -1 : 1) * table[index] * scale. Every weight is exact in BF16 and, within the normal FP16 range,
// in FP16 (a 4-bit by 4-bit significand product). Only the unscaled signed table level is always int8.
// Per-tensor header (16 B): version u8 | bits u8 | log2 scale group u8 (5) | flags u8 | base i8 | 3 zero bytes |
// table u8 x 8 (the first 2^(Bits-1) entries strictly increasing, the rest zero).
// Flags: linear (table = 1, 3, 5, ...: the odd-integer grid), not_foldable (some table x scale product of the tensor is
// not a normal FP16 number); fp16_scale64 is reserved and refused.
namespace strix::weight::sp {

inline constexpr std::uint8_t kVersion = 1;
inline constexpr std::uint8_t kFlagLinear = 1U << 0, kFlagFp16Scale64 = 1U << 1, kFlagNotFoldable = 1U << 2;
inline constexpr unsigned kHeaderBytes = 16;
// Lowest / highest base accepted: every scale (1 + m / 8) * 2^(e + base) is then a normal FP32 number.
inline constexpr int kMinBase = -120, kMaxBase = 90;

template <unsigned Bits>
struct Storage {
    static_assert(Bits == 2U || Bits == 3U || Bits == 4U);
    static constexpr unsigned bits = Bits;
    static constexpr std::uint32_t elements = 128, group = 32, groups = elements / group;
    static constexpr unsigned levels = 1U << (Bits - 1U);
    static constexpr std::uint32_t code_bytes = elements * Bits / 8U;
    static constexpr std::uint32_t scale_offset = code_bytes;
    static constexpr std::uint32_t bytes = code_bytes + groups;
    STRIX_SP_STORAGE_HD static constexpr std::uint64_t row_bytes(std::uint64_t width) noexcept {
        return width / elements * bytes;
    }
    // Unsigned code of element j (0..127): sign << (Bits - 1) | magnitude index.
    STRIX_SP_STORAGE_HD static unsigned code(const std::uint8_t* block, unsigned j) noexcept {
        if constexpr (Bits == 4U) {
            return (block[j / 2U] >> ((j % 2U) * 4U)) & 15U;
        } else if constexpr (Bits == 2U) {
            return (block[j / 4U] >> ((j % 4U) * 2U)) & 3U;
        } else {
            const unsigned low = (block[j / 4U] >> ((j % 4U) * 2U)) & 3U;
            const unsigned high = (block[32U + j / 8U] >> (j % 8U)) & 1U;
            return low | (high << 2U);
        }
    }
    STRIX_SP_STORAGE_HD static std::uint8_t scale_byte(const std::uint8_t* block, unsigned group_index) noexcept {
        return block[scale_offset + group_index];
    }
};
using SP2Storage = Storage<2>;
using SP3Storage = Storage<3>;
using SP4Storage = Storage<4>;

// A magnitude the table may hold: an integer in [1, 31] with at most 4 significant bits.
constexpr bool representable_magnitude(unsigned t) noexcept {
    if (t < 1U || t > 31U) return false;
    while ((t & 1U) == 0U) t >>= 1U;
    return t < 16U;
}

// Default tables (fixed, not fitted): see the v1 format page.
template <unsigned Bits>
constexpr std::array<std::uint8_t, 8> default_table() noexcept {
    if constexpr (Bits == 4U) return {1, 3, 5, 8, 10, 14, 18, 24};
    else if constexpr (Bits == 3U) return {3, 10, 18, 30, 0, 0, 0, 0};
    else return {1, 3, 0, 0, 0, 0, 0, 0};
}

// By-value lookup for device code that cannot call the host std::array methods.
inline constexpr std::uint64_t kPackedDefaultSp4Table = [] {
    constexpr auto table = default_table<4>();
    std::uint64_t packed = 0;
    for (unsigned i = 0; i < table.size(); ++i) packed |= std::uint64_t{table[i]} << (8U * i);
    return packed;
}();

template <unsigned Bits>
constexpr std::array<std::uint8_t, 8> linear_table() noexcept {
    std::array<std::uint8_t, 8> t{};
    for (unsigned i = 0; i < (1U << (Bits - 1U)); ++i) t[i] = static_cast<std::uint8_t>(2U * i + 1U);
    return t;
}

struct Header {
    std::uint8_t version = kVersion, bits = 4, log2_group = 5, flags = 0;
    std::int8_t base = 0;
    std::array<std::uint8_t, 8> table{};

    [[nodiscard]] unsigned levels() const noexcept { return 1U << (bits - 1U); }
    void write(std::uint8_t* out) const noexcept {
        out[0] = version;
        out[1] = bits;
        out[2] = log2_group;
        out[3] = flags;
        out[4] = static_cast<std::uint8_t>(base);
        out[5] = out[6] = out[7] = 0;
        for (unsigned i = 0; i < 8U; ++i) out[8U + i] = table[i];
    }
    // Empty string = valid; otherwise the first violated rule.
    [[nodiscard]] const char* invalid() const noexcept {
        if (version != kVersion) return "unknown version";
        if (bits != 2U && bits != 3U && bits != 4U) return "bits must be 2, 3 or 4";
        if (log2_group != 5U) return "scale group must be 32 (log2 5)";
        if ((flags & ~(kFlagLinear | kFlagNotFoldable)) != 0U) return "unknown or unsupported flag";
        if (base < kMinBase || base > kMaxBase) return "base out of range";
        for (unsigned i = 0; i < 8U; ++i) {
            if (i >= levels()) {
                if (table[i] != 0U) return "table entry beyond the levels is not zero";
                continue;
            }
            if (!representable_magnitude(table[i])) return "table magnitude not an integer in [1, 31] with <= 4 significant bits";
            if (i > 0U && table[i] <= table[i - 1U]) return "table not strictly increasing";
            if ((flags & kFlagLinear) != 0U && table[i] != 2U * i + 1U) return "linear flag with a non-linear table";
        }
        return "";
    }
    // Parse the leading header of a tensor in the declared storage width. Leave out unchanged on failure.
    static const char* read(std::span<const std::uint8_t> in, unsigned storage_bits, Header& out) noexcept {
        if (in.size() < kHeaderBytes) return "short Strix pack header";
        if (in[5] != 0U || in[6] != 0U || in[7] != 0U) return "reserved bytes not zero";
        Header h;
        h.version = in[0];
        h.bits = in[1];
        h.log2_group = in[2];
        h.flags = in[3];
        h.base = static_cast<std::int8_t>(in[4]);
        for (unsigned i = 0; i < 8U; ++i) h.table[i] = in[8U + i];
        if (const char* why = h.invalid(); *why != '\0') return why;
        if (h.bits != storage_bits) return "Strix pack header/storage bit-width mismatch";
        out = h;
        return "";
    }
};

// Value of scale byte b for a tensor base: exact (4 significant bits, normal FP32 for every accepted base).
STRIX_SP_STORAGE_HD inline std::uint32_t scale_bits(std::uint8_t b, int base) noexcept {
    return (static_cast<std::uint32_t>(base + 127) * 8U + b) << 20U;
}
inline float scale_value(std::uint8_t b, int base) noexcept {
    return std::bit_cast<float>(scale_bits(b, base));
}

} // namespace strix::weight::sp

#undef STRIX_SP_STORAGE_HD
