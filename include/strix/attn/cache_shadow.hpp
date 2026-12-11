#pragma once
// Shared attention KV shadow contract (host / device neutral; HIP body src/attn_core/cache_shadow.hpp).
//
// A shadow is a second, reduced representation of rows that already live in an FP32 master cache (one row per token
// position, K and V planes of `width` elements each). The master stays the arithmetic reference: exact routes read only
// the master; a FAST reader may read the shadow of rows [0, mirrored) and must convert any newer row from the master
// itself with the same encode, so its values never depend on when the shadow was synchronized. Rows are converted whole,
// in place of the master's index (element i of position p at p * width + i; Int8G16 scales at p * (width / 16) + g).
//
// Forms (each a policy with encode / decode, used by the writer, by the reader's on-the-fly conversion and by the host
// reference):
//   F16      "kv-shadow-f16-v1":  half(x) round-to-nearest-even; decode float(half). An infinite or NaN image raises
//            flag_overflow.
//   Int8G16  "kv-shadow-i8g16-v1": groups of 16 consecutive features of one K or V row. amax = max |x| scanned in feature
//            order with `a > amax` (a NaN never wins); scale s = half(amax / 127) (FP32 division, RNE half), decode
//            scale float(s); code = 0 when float(s) == 0, else clamp(rint(x / float(s)), -127, 127); value = float(s) * code
//            (exact in FP32). A non-finite input raises flag_nonfinite, an infinite or NaN scale flag_overflow; a NaN
//            quotient (only in a flagged group) codes 0. Finite groups lose only bounded magnitude: a group with
//            amax < 2^-25 * 127 (about 3.8e-6) has scale 0 and codes 0, and a subnormal-half scale may saturate codes, so
//            the error of such a group is at most amax per feature (no flag: the values are below the form's resolution).
//   Int4G16  "kv-shadow-i4g16-v1": the Int8G16 steps with limit 7: scale s = half(amax / 7), code = clamp(rint(x / s),
//            -7, 7) as a two's-complement nibble, two per byte (feature 2j in the low nibble of byte j); decode float(s) * code.
//   Fp4G16   values of kv-nvfp4-g16-row-pow2-v1 (strix/kv_storage.hpp, codec strix/session/kv_row_codec.hpp) of a BF16
//            master: per (position, kv head) row of head_dim features an outer power of two from the head maximum, per 16
//            features a power-of-two group exponent, E2M1 codes (nibbles as Int4G16). The shadow keeps the codes and, per
//            group, the combined exponent as BF16 bits of 2^(e_group + e_outer - 1); decode = fp4_e2m1_times_two(code) * that
//            value (exact in FP32, the same value as the codec's E2M1 * E4M3 scale * outer). Only from a BF16 master.
// Validity of a master row (policy of the writer): Untagged (rows are valid by construction) or Tagged (position tags:
// row p is valid iff tags[p] == p; checked once per row, a mismatch raises flag_tag).
// Failure word: OR of flag_nonfinite = 1, flag_tag = 2, flag_overflow = 4. The shadow's bits are written either way; a
// pass whose failure word is nonzero must not publish the converted rows.
#include "strix/attn/kv_nvfp4_rne.hpp"
#include "strix/session/kv_row_codec.hpp"
#include "strix/numeric/f16_bits.hpp"

#include <cstddef>
#include <cstdint>

#if defined(__HIPCC__) || defined(__CUDACC__)
#define STRIX_CS_HD __host__ __device__
#else
#define STRIX_CS_HD
#endif

// Half conversions: _Float16 where the compiler has it in this pass (HIP, GCC / Clang hosts), else the software codec of
// strix/numeric/f16_bits.hpp (MSVC hosts, nvcc): the same bits for every non-NaN value (tests/cache_shadow_tests.cpp).
#if defined(__HIPCC__) || (!defined(__CUDACC__) && !defined(_MSC_VER) && defined(__FLT16_MANT_DIG__))
#define STRIX_CS_NATIVE_F16 1
#else
#define STRIX_CS_NATIVE_F16 0
#endif
// Round to nearest integer, ties to even (the default rounding mode).
#if defined(__CUDA_ARCH__)
#define STRIX_CS_RINT(x) ::rintf(x)
#elif defined(_MSC_VER) && !defined(__clang__)
#define STRIX_CS_RINT(x) ::strix::attn::cache_shadow::rint_even(x)
#else
#define STRIX_CS_RINT(x) __builtin_rintf(x)
#endif

namespace strix::attn::cache_shadow {

// Bits of half(x), round to nearest even, and the FP32 value of half bits.
STRIX_CS_HD inline std::uint16_t f16_encode(float x) {
#if STRIX_CS_NATIVE_F16
    return __builtin_bit_cast(std::uint16_t, static_cast<_Float16>(x));
#else
    return ::strix::numeric::f16_bits::f32_to_f16_bits(x);
#endif
}
STRIX_CS_HD inline float f16_decode(std::uint16_t bits) {
#if STRIX_CS_NATIVE_F16
    return float(__builtin_bit_cast(_Float16, bits));
#else
    return ::strix::numeric::f16_bits::f16_bits_to_f32(bits);
#endif
}
#if defined(_MSC_VER) && !defined(__clang__) && !defined(__CUDA_ARCH__)
// MSVC host rint: nearest integer, ties to even (|x| >= 2^23 is already integral; NaN and infinities pass through).
inline float rint_even(float x) {
    const float a = x < 0.0F ? -x : x;
    if (!(a < 8388608.0F)) return x;
    const float big = x < 0.0F ? -8388608.0F : 8388608.0F;
    volatile float t = x + big;  // FP32 add rounds to nearest even at the unit place
    return t - big;
}
#endif

inline constexpr unsigned flag_nonfinite = 1U, flag_tag = 2U, flag_overflow = 4U;
inline constexpr unsigned group = 16U;  // Int8G16 features per scale

// KV-format trait of a shadow reader (src/attn_core/shadow_kv_read.hpp): none = read the FP32 master, f16 = F16 form,
// kv8 = Int8G16, i4 = Int4G16, fp4 = Fp4G16, k8v4 = Int8G16 keys and Int4G16 values, fp4_rne = Fp4G16 with E4M3 RNE
// group scales (opt-in --kv nvfp4-rne).
enum class Form : std::uint32_t { none = 0, f16 = 1, kv8 = 2, i4 = 3, fp4 = 4, k8v4 = 5, fp4_rne = 6 };
// Identity of a shadow form (receipts, gate records).
STRIX_CS_HD constexpr const char* name(Form f) {
    return f == Form::f16 ? "kv-shadow-f16-v1" : f == Form::kv8 ? "kv-shadow-i8g16-v1" : f == Form::i4 ? "kv-shadow-i4g16-v1"
           : f == Form::fp4 ? "kv-nvfp4-g16-row-pow2-v1" : f == Form::k8v4 ? "kv-shadow-k8v4g16-v1"
           : f == Form::fp4_rne ? kv_nvfp4::rne_name : "none";
}
STRIX_CS_HD constexpr bool fp4(Form f) { return f == Form::fp4 || f == Form::fp4_rne; }
STRIX_CS_HD constexpr bool four_bit(Form f) { return f == Form::i4 || fp4(f); }
STRIX_CS_HD constexpr Form plane_form(Form f, bool value) {
    return f == Form::k8v4 ? (value ? Form::i4 : Form::kv8) : f;
}
// Read descriptor of one shadow layer. Each plane uses its own code stride and, for scaled forms,
// [admitted][width / group] scale words (half for Int8G16/Int4G16, BF16 for Fp4G16). Rows [0, mirrored) are valid.
// A reader with an on-the-fly conversion can use the same encode for newer rows.
struct ShadowRead {
    const void* k = nullptr;
    const void* v = nullptr;
    const std::uint16_t* k_scale = nullptr;
    const std::uint16_t* v_scale = nullptr;
    std::uint64_t mirrored = 0;
    std::uint32_t width = 0;
    std::uint32_t format = 0;  // Form
};
// Code bytes of one row of `width` features, using the form of that plane.
constexpr std::uint64_t code_bytes(Form f, std::uint32_t width) {
    return four_bit(f) ? width / 2U : f == Form::f16 ? 2ULL * width : width;
}
// Shadow bytes of `rows` positions of one layer (K and V planes, scales included).
constexpr std::uint64_t shadow_bytes(Form f, std::uint64_t rows, std::uint32_t width) {
    if (f == Form::k8v4) {
        const auto codes = code_bytes(plane_form(f, false), width) + code_bytes(plane_form(f, true), width);
        return rows * (codes + 4ULL * (width / group));
    }
    const std::uint64_t elements = 2ULL * rows * width;
    return f == Form::f16 ? 2ULL * elements : f == Form::kv8 ? elements + 2ULL * (elements / group)
           : four_bit(f) ? elements / 2ULL + 2ULL * (elements / group) : 0ULL;
}

// A half whose exponent field is all ones (infinity or NaN).
STRIX_CS_HD inline bool half_special(std::uint16_t bits) { return (bits & 0x7c00U) == 0x7c00U; }
STRIX_CS_HD inline bool finite(float x) { return (__builtin_bit_cast(std::uint32_t, x) & 0x7f800000U) != 0x7f800000U; }

struct F16 {
    using Code = std::uint16_t;
    STRIX_CS_HD static std::uint16_t encode(float x) { return f16_encode(x); }
    STRIX_CS_HD static float decode(std::uint16_t bits) { return f16_decode(bits); }
};

struct Int8G16 {
    using Code = std::int8_t;
    STRIX_CS_HD static float magnitude(float x) {
        return __builtin_bit_cast(float, __builtin_bit_cast(std::uint32_t, x) & 0x7fffffffU);
    }
    // One step of the group maximum (feature order; also the combine of two partial maxima).
    STRIX_CS_HD static float max_step(float amax, float a) { return a > amax ? a : amax; }
    STRIX_CS_HD static std::uint16_t scale_bits(float amax) {
        return f16_encode(amax / 127.0F);
    }
    STRIX_CS_HD static float scale_value(std::uint16_t bits) { return f16_decode(bits); }
    STRIX_CS_HD static int code(float x, float d) {
        if (d == 0.0F)
            return 0;
        float c = STRIX_CS_RINT(x / d);
        if (c != c)
            return 0; // NaN quotient: x or the scale not finite (encode_group has raised its flag); no UB conversion
        c = c > 127.0F ? 127.0F : (c < -127.0F ? -127.0F : c);
        return int(c);
    }
    // code: the int8 code widened to int (callers write int(std::int8_t(byte))).
    STRIX_CS_HD static float decode(int code, float d) { return d * float(code); }
};

struct Int4G16 {
    STRIX_CS_HD static std::uint16_t scale_bits(float amax) {
        return f16_encode(amax / 7.0F);
    }
    STRIX_CS_HD static int code(float x, float d) {
        if (d == 0.0F)
            return 0;
        float c = STRIX_CS_RINT(x / d);
        if (c != c)
            return 0;
        c = c > 7.0F ? 7.0F : (c < -7.0F ? -7.0F : c);
        return int(c);
    }
    // nibble: the 4-bit two's-complement code in bits [0, 4).
    STRIX_CS_HD static int widen(unsigned nibble) { return int((nibble & 15U) ^ 8U) - 8; }
    STRIX_CS_HD static float decode(int code, float d) { return d * float(code); }
};

// Fp4G16 group exponent value: BF16 bits of 2^k (k in [-133, 127]; below -126 a BF16 subnormal), exact.
STRIX_CS_HD inline std::uint16_t pow2_bf16(int k) {
    return k >= -126 ? std::uint16_t(unsigned(k + 127) << 7U) : std::uint16_t(1U << unsigned(k + 133));
}
STRIX_CS_HD inline float bf16_value(std::uint16_t bits) { return __builtin_bit_cast(float, std::uint32_t(bits) << 16U); }
struct Fp4G16 {
    // 2 x E2M1 magnitude of the low three bits (0, 1, 2, 3, 4, 6, 8, 12) from one 32-bit nibble table.
    static constexpr unsigned doubled_table = 0xC8643210U;
    STRIX_CS_HD static float decode(unsigned nibble, float half_scale) {
        const unsigned m = (doubled_table >> (4U * (nibble & 7U))) & 15U;
        const float v = float(m) * half_scale;
        return __builtin_bit_cast(float, __builtin_bit_cast(std::uint32_t, v) | ((nibble & 8U) << 28U));
    }
};

struct Untagged {
    static constexpr bool checked = false;
};
struct Tagged {
    static constexpr bool checked = true;
};

// Host reference of the writer for rows [from, from + rows) of K and V (master [slots][width] FP32 each). Returns the
// failure word the device writer ORs for the same rows; the shadow bits are the same either way.
template <class Tags = Untagged>
inline unsigned mirror_f16_ref(const float* k, const float* v, const std::uint64_t* tags, std::uint64_t from,
                               unsigned rows, unsigned width, std::uint16_t* hk, std::uint16_t* hv) {
    unsigned failure = 0U;
    for (std::uint64_t p = from; p < from + rows; ++p) {
        if constexpr (Tags::checked)
            if (tags[p] != p)
                failure |= flag_tag;
        for (unsigned i = 0; i < width; ++i) {
            const auto at = static_cast<std::size_t>(p) * width + i;
            hk[at] = F16::encode(k[at]);
            hv[at] = F16::encode(v[at]);
            if (half_special(hk[at]) || half_special(hv[at]))
                failure |= flag_overflow;
        }
    }
    return failure;
}

// One Int8G16 group of `x` (16 values): codes and the scale bits; returns its failure bits.
STRIX_CS_HD inline unsigned encode_group(const float* x, std::int8_t* codes, std::uint16_t& scale) {
    unsigned failure = 0U;
    float amax = 0.0F;
    for (unsigned j = 0; j < group; ++j) {
        if (!finite(x[j]))
            failure |= flag_nonfinite;
        amax = Int8G16::max_step(amax, Int8G16::magnitude(x[j]));
    }
    scale = Int8G16::scale_bits(amax);
    if (half_special(scale))
        failure |= flag_overflow;
    const float d = Int8G16::scale_value(scale);
    for (unsigned j = 0; j < group; ++j)
        codes[j] = std::int8_t(Int8G16::code(x[j], d));
    return failure;
}

template <class Tags = Untagged>
inline unsigned mirror_i8g16_ref(const float* k, const float* v, const std::uint64_t* tags, std::uint64_t from,
                                 unsigned rows, unsigned width, std::int8_t* ck, std::int8_t* cv, std::uint16_t* sk,
                                 std::uint16_t* sv) {
    unsigned failure = 0U;
    const unsigned groups = width / group;
    for (std::uint64_t p = from; p < from + rows; ++p) {
        if constexpr (Tags::checked)
            if (tags[p] != p)
                failure |= flag_tag;
        for (unsigned g = 0; g < groups; ++g) {
            const auto at = static_cast<std::size_t>(p) * width + std::size_t(g) * group;
            const auto s = static_cast<std::size_t>(p) * groups + g;
            failure |= encode_group(k + at, ck + at, sk[s]);
            failure |= encode_group(v + at, cv + at, sv[s]);
        }
    }
    return failure;
}

// One Int4G16 group of `x` (16 values): 8 code bytes and the scale bits; returns its failure bits.
STRIX_CS_HD inline unsigned encode_group4(const float* x, std::uint8_t* codes, std::uint16_t& scale) {
    unsigned failure = 0U;
    float amax = 0.0F;
    for (unsigned j = 0; j < group; ++j) {
        if (!finite(x[j]))
            failure |= flag_nonfinite;
        amax = Int8G16::max_step(amax, Int8G16::magnitude(x[j]));
    }
    scale = Int4G16::scale_bits(amax);
    if (half_special(scale))
        failure |= flag_overflow;
    const float d = F16::decode(scale);
    for (unsigned j = 0; j < group; j += 2U)
        codes[j / 2U] = std::uint8_t((unsigned(Int4G16::code(x[j], d)) & 15U) | ((unsigned(Int4G16::code(x[j + 1U], d)) & 15U) << 4U));
    return failure;
}

// The shared row-codec form whose values Fp4G16 stores (a namespace constant: MSVC flags a local one used only as a
// template argument as unused).
inline constexpr auto fp4_row_form = strix::kv::Form::nvfp4_g16_row;
// One Fp4G16 head row of `dim` BF16 values (dim % 16 == 0): dim / 2 code bytes and dim / 16 exponent words, the steps of
// strix/session/kv_row_codec.hpp for kv-nvfp4-g16-row-pow2-v1; returns flag_nonfinite for a non-finite value.
template <Form Codec = Form::fp4>
STRIX_CS_HD inline unsigned encode_fp4_head(const std::uint16_t* x, unsigned dim, std::uint8_t* codes, std::uint16_t* exps) {
    namespace rc = strix::kv::row_codec;
    static_assert(fp4(Codec));
    unsigned maximum = 0U;
    for (unsigned i = 0; i < dim; ++i) {
        const unsigned m = rc::magnitude(x[i]);
        maximum = m > maximum ? m : maximum;
    }
    const unsigned failure = rc::finite(maximum) ? 0U : flag_nonfinite;
    if constexpr (Codec == Form::fp4_rne)
        if (failure != 0U) return failure;
    const int outer = Codec == Form::fp4 ? rc::outer_exponent<fp4_row_form>(maximum)
                                        : kv_nvfp4::rne_outer_exponent(maximum);
    for (unsigned g = 0; g < dim / group; ++g) {
        const std::uint16_t* gx = x + g * group;
        unsigned gmax = 0U;
        for (unsigned j = 0; j < group; ++j) {
            const unsigned m = rc::magnitude(gx[j]);
            gmax = m > gmax ? m : gmax;
        }
        if constexpr (Codec == Form::fp4_rne) {
            const auto scale = kv_nvfp4::rne_scale_code(gmax, outer);
            exps[g] = kv_nvfp4::rne_hip_scale(scale, outer);
            const float inner = kv_nvfp4::sf::e4m3(scale);
            for (unsigned j = 0; j < group; j += 2U)
                codes[(g * group + j) / 2U] = std::uint8_t(kv_nvfp4::rne_code(gx[j], outer, inner) |
                                                          (kv_nvfp4::rne_code(gx[j + 1U], outer, inner) << 4U));
        } else {
            const int e = rc::group_exponent<fp4_row_form>(gmax, outer) + outer;
            exps[g] = pow2_bf16(e - 1);
            for (unsigned j = 0; j < group; j += 2U)
                codes[(g * group + j) / 2U] =
                    std::uint8_t(rc::code<fp4_row_form>(gx[j], e, gmax == 0U) | (rc::code<fp4_row_form>(gx[j + 1U], e, gmax == 0U) << 4U));
        }
    }
    return failure;
}

// Host reference of BF16-master writers with at least one 4-bit plane. Width = kv_heads * head_dim. Codes use each
// plane's own byte stride and scale words use [slots][width / 16].
template <Form F, class Tags = Untagged>
inline unsigned mirror_q4_bf16_ref(const std::uint16_t* k, const std::uint16_t* v, const std::uint64_t* tags,
                                   std::uint64_t from, unsigned rows, unsigned width, unsigned head_dim, std::uint8_t* ck,
                                   std::uint8_t* cv, std::uint16_t* sk, std::uint16_t* sv) {
    static_assert(four_bit(F) || F == Form::k8v4);
    unsigned failure = 0U;
    const unsigned groups = width / group;
    for (std::uint64_t p = from; p < from + rows; ++p) {
        if constexpr (Tags::checked)
            if (tags[p] != p)
                failure |= flag_tag;
        for (unsigned plane = 0; plane < 2U; ++plane) {
            const std::uint16_t* src = (plane == 0U ? k : v) + static_cast<std::size_t>(p) * width;
            const auto form = plane_form(F, plane != 0U);
            const auto stride = code_bytes(form, width);
            std::uint8_t* codes = (plane == 0U ? ck : cv) + static_cast<std::size_t>(p) * stride;
            std::uint16_t* scales = (plane == 0U ? sk : sv) + static_cast<std::size_t>(p) * groups;
            if constexpr (fp4(F)) {
                for (unsigned h = 0; h < width / head_dim; ++h)
                    failure |= encode_fp4_head<F>(src + h * head_dim, head_dim, codes + h * head_dim / 2U,
                                               scales + h * head_dim / group);
            } else {
                for (unsigned g = 0; g < groups; ++g) {
                    float x[group];
                    for (unsigned j = 0; j < group; ++j)
                        x[j] = bf16_value(src[g * group + j]);
                    if (form == Form::kv8)
                        failure |= encode_group(x, reinterpret_cast<std::int8_t*>(codes) + g * group, scales[g]);
                    else
                        failure |= encode_group4(x, codes + g * group / 2U, scales[g]);
                }
            }
        }
    }
    return failure;
}
// Decoded value of feature i of a 4-bit shadow row (codes and scale words of that row).
template <Form F>
STRIX_CS_HD inline float q4_value(const std::uint8_t* codes, const std::uint16_t* scales, unsigned i) {
    static_assert(four_bit(F));
    const unsigned nibble = (codes[i / 2U] >> (4U * (i % 2U))) & 15U;
    if constexpr (fp4(F))
        return Fp4G16::decode(nibble, bf16_value(scales[i / group]));
    else
        return Int4G16::decode(Int4G16::widen(nibble), F16::decode(scales[i / group]));
}

// Feature value of a plane in a 4-bit or mixed shadow row.
template <Form F, bool Value>
STRIX_CS_HD inline float plane_value(const std::uint8_t* codes, const std::uint16_t* scales, unsigned i) {
    constexpr Form format = plane_form(F, Value);
    if constexpr (format == Form::kv8)
        return Int8G16::decode(int(std::int8_t(codes[i])), Int8G16::scale_value(scales[i / group]));
    else
        return q4_value<format>(codes, scales, i);
}

}  // namespace strix::attn::cache_shadow
