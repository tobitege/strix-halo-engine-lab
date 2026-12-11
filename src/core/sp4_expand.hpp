#pragma once
// Exact expansion of fixed-table SP4 codes (strix/weight/formats/sp_storage.hpp sp::, 4 bits: sign << 3 | index) into
// 16-bit floating-point operand pairs: one op contract for every backend. The table images are split into two byte
// planes (low / high byte of the FP16 or BF16 image of each of the 8 magnitudes, 4 entries per word); four codes look
// up both planes with one byte permute each, the code signs go to bit 7 of the high bytes, and two permutes interleave
// the planes into the pairs (code 2i, code 2i + 1). Every step moves bytes, so the operand bits are the table image
// with the code sign, independent of the backend:
//   ByteSelect   byte selectors (AMD v_perm_b32; the host path emulates it),
//   NibbleSelect nibble selectors (NVIDIA prmt / __byte_perm; the host path emulates it).
// The backends differ only in how a quartet's selector is formed from the code word (bytes vs nibbles); the recipe
// (expand) and the planes are shared. Bit 7 of an image's high byte is the sign slot, so the images must be positive
// (every FP16 / BF16 image of a table magnitude is). Bound today: HIP lowbit_f16::sign_index_pairs (FP16 planes, the
// small-M WMMA operand); the CUDA SP4 MMA1 operand (BF16 planes, then the exact BF16x2 scale product) has the same
// recipe with NibbleSelect.

#include <array>
#include <cstdint>

#if defined(__HIPCC__) || defined(__CUDACC__)
#define STRIX_SP4_EXPAND_HD __host__ __device__ __forceinline__
#else
#define STRIX_SP4_EXPAND_HD inline
#endif

namespace strix::core::sp4_expand {

// Byte planes of the 16-bit images of the 8 table magnitudes: byte i of lo0 / hi0 = low / high byte of image(t[i]),
// lo1 / hi1 for t[4 + i].
struct Planes {
    std::uint32_t lo0, lo1, hi0, hi1;
};

// FP16 / BF16 bits of a positive integer m (exact when m has at most 11 / 8 significant bits).
constexpr std::uint16_t f16_image(unsigned m) {
    unsigned e = 0;
    while ((m >> (e + 1U)) != 0U) ++e;
    return static_cast<std::uint16_t>(((15U + e) << 10U) | ((m << (10U - e)) & 0x3FFU));
}
constexpr std::uint16_t bf16_image(unsigned m) {
    unsigned e = 0;
    while ((m >> (e + 1U)) != 0U) ++e;
    return static_cast<std::uint16_t>(((127U + e) << 7U) | ((m << (7U - e)) & 0x7FU));
}

template <class Image>
constexpr Planes planes(const std::array<std::uint8_t, 8>& table, Image image) {
    Planes p{};
    for (unsigned i = 0; i < 8U; ++i) {
        const unsigned bits = image(table[i]);
        auto& lo = i < 4U ? p.lo0 : p.lo1;
        auto& hi = i < 4U ? p.hi0 : p.hi1;
        lo |= std::uint32_t{bits & 0xFFU} << (8U * (i % 4U));
        hi |= std::uint32_t{(bits >> 8U) & 0xFFU} << (8U * (i % 4U));
    }
    return p;
}
// True when every image is nonzero and positive with bit 7 of its high byte clear (the sign slot).
constexpr bool valid(const Planes& p) {
    return ((p.hi0 | p.hi1) & 0x80808080U) == 0U;
}

// Byte selectors: perm(hi, lo, s) byte j = byte (s >> 8 j) & 255 of the 64-bit hi:lo (0..7; 12 gives zero).
struct ByteSelect {
    STRIX_SP4_EXPAND_HD static std::uint32_t perm(std::uint32_t hi, std::uint32_t lo, std::uint32_t s) {
#if defined(__HIP_DEVICE_COMPILE__)
        return __builtin_amdgcn_perm(hi, lo, s);
#else
        const std::uint64_t src = (std::uint64_t{hi} << 32U) | lo;
        std::uint32_t out = 0;
        for (unsigned j = 0; j < 32U; j += 8U) {
            const auto i = (s >> j) & 255U;
            if (i < 8U) out |= static_cast<std::uint32_t>((src >> (8U * i)) & 255U) << j;
        }
        return out;
#endif
    }
    // Shared work of one code word: element 2 k in the low nibble of byte k, 2 k + 1 in the high nibble.
    struct Word {
        std::uint32_t even, odd, w, w4;
    };
    STRIX_SP4_EXPAND_HD static Word prepare(std::uint32_t w) {
        return Word{w & 0x07070707U, (w >> 4U) & 0x07070707U, w, w << 4U};
    }
    // Codes 4 q .. 4 q + 3 in element order: (even, odd) bytes q2, q2 for q2 = 2 q, 2 q + 1.
    static constexpr std::uint32_t quartet(unsigned q) { return q == 0U ? 0x05010400U : 0x07030602U; }
    STRIX_SP4_EXPAND_HD static std::uint32_t index(const Word& c, unsigned q) { return perm(c.odd, c.even, quartet(q)); }
    // Bit 7 of byte i = sign of code 4 q + i (bit 3 of an even nibble moves up by the << 4).
    STRIX_SP4_EXPAND_HD static std::uint32_t signs(const Word& c, unsigned q) { return perm(c.w, c.w4, quartet(q)); }
    STRIX_SP4_EXPAND_HD static std::uint32_t lookup(std::uint32_t hi, std::uint32_t lo, std::uint32_t index) {
        return perm(hi, lo, index);
    }
    // (lo, hi) bytes 2 i and 2 i + 1 -> images of codes 2 i, 2 i + 1 of the quartet.
    STRIX_SP4_EXPAND_HD static std::uint32_t interleave(std::uint32_t hi, std::uint32_t lo, unsigned i) {
        return perm(hi, lo, i == 0U ? 0x05010400U : 0x07030602U);
    }
};

// Nibble selectors: byte_perm(x, y, s) byte j = byte (s >> 4 j) & 7 of the 64-bit y:x (prmt default mode).
struct NibbleSelect {
    STRIX_SP4_EXPAND_HD static std::uint32_t byte_perm(std::uint32_t x, std::uint32_t y, std::uint32_t s) {
#if defined(__CUDA_ARCH__)
        return __byte_perm(x, y, s);
#else
        const std::uint64_t src = (std::uint64_t{y} << 32U) | x;
        std::uint32_t out = 0;
        for (unsigned j = 0; j < 4U; ++j)
            out |= static_cast<std::uint32_t>((src >> (8U * ((s >> (4U * j)) & 7U))) & 255U) << (8U * j);
        return out;
#endif
    }
    struct Word {
        std::uint32_t w;
    };
    STRIX_SP4_EXPAND_HD static Word prepare(std::uint32_t w) { return Word{w}; }
    // Codes 4 q .. 4 q + 3 are the nibbles of bits 16 q .. 16 q + 15: their magnitudes are the selectors.
    STRIX_SP4_EXPAND_HD static std::uint32_t index(const Word& c, unsigned q) { return (c.w >> (16U * q)) & 0x7777U; }
    STRIX_SP4_EXPAND_HD static std::uint32_t signs(const Word& c, unsigned q) {
        const std::uint32_t h = c.w >> (16U * q);
        return byte_perm(h << 4U, h, 0x5140U);
    }
    STRIX_SP4_EXPAND_HD static std::uint32_t lookup(std::uint32_t hi, std::uint32_t lo, std::uint32_t index) {
        return byte_perm(lo, hi, index);
    }
    STRIX_SP4_EXPAND_HD static std::uint32_t interleave(std::uint32_t hi, std::uint32_t lo, unsigned i) {
        return byte_perm(lo, hi, i == 0U ? 0x5140U : 0x7362U);
    }
};

// out[i] = images of codes 2 i (bits 0..15) and 2 i + 1 (bits 16..31) of the eight codes of `w` (code j = nibble j),
// with the code sign in bit 15 / 31.
template <class Backend, Planes P>
STRIX_SP4_EXPAND_HD void expand(std::uint32_t w, std::uint32_t* out) {
    static_assert(valid(P), "SP4 planes need positive images (bit 7 of the high byte is the sign)");
    const auto c = Backend::prepare(w);
#if defined(__HIPCC__) || defined(__CUDACC__)
#pragma unroll
#endif
    for (unsigned q = 0; q < 2U; ++q) {
        const std::uint32_t index = Backend::index(c, q);
        const std::uint32_t lo = Backend::lookup(P.lo1, P.lo0, index);
        const std::uint32_t hi = Backend::lookup(P.hi1, P.hi0, index) | (Backend::signs(c, q) & 0x80808080U);
        out[2U * q] = Backend::interleave(hi, lo, 0U);
        out[2U * q + 1U] = Backend::interleave(hi, lo, 1U);
    }
}

}  // namespace strix::core::sp4_expand

#undef STRIX_SP4_EXPAND_HD
