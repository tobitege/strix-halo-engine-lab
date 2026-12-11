#pragma once
// Exchange row fold: a row operation on the two partials of one small all-reduce exchange, computed by the channel's
// progress thread (CPU) between the peer payload's arrival and the publication of the RX flag. The consumer kernel then
// reads one folded FP32 slot instead of the two partial slots. Engines only declare the operation.
//
// Bitwise contract of sum_f32: out[i] = rank0[i] + rank1[i] in IEEE-754 binary32, round to nearest even, one addition
// per element (no contraction is possible: there is no multiply). This is the same value a device kernel computes
// with `p0[i] + p1[i]` for every pair of finite or infinite inputs, signed zeros included. NaN payloads are not part of
// the contract: both engines treat a non-finite row as an error.
//
// The packed operations (sum_<format>_to_f32) fold the wire formats of xport/exchange_format.hpp:
// out[i] = widen(rank0)[i] + widen(rank1)[i], rank 0 first, the widening and the one addition of the host reference
// exchange_peer_sum() and of the device join hip::load_peer_sum(). The widening of a block format ends in a multiply,
// so every loop here is built without floating-point contraction; the vector forms equal the scalar reference bit for
// bit (tests/xport_row_fold_tests.cpp). The output is FP32 in the element order of the wire, so a split-producer
// chunk frame (two wire segments, RowFoldShape::head_elems) folds into the chunk-major layout its consumers index.
#include "exchange_format.hpp"

#include <cstddef>
#include <cstdint>
#include <cstring>

#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
#include <immintrin.h>
#define STRIX_ROW_FOLD_AVX512 1
#else
#define STRIX_ROW_FOLD_AVX512 0
#endif

namespace strix::xport {

enum class RowFold : std::uint32_t {
    none = 0,
    sum_f32 = 1,
    sum_bf16_to_f32 = 2,
    sum_f16_to_f32 = 3,
    sum_i8b64_to_f32 = 4,
    sum_i6b64_to_f32 = 5,
    sum_i4b64_to_f32 = 6,
};

// The fold of an exchange format, and the format a fold reads.
[[nodiscard]] constexpr RowFold row_fold_for(ExchangeFormat f) noexcept {
    switch (f) {
    case ExchangeFormat::f32: return RowFold::sum_f32;
    case ExchangeFormat::bf16: return RowFold::sum_bf16_to_f32;
    case ExchangeFormat::f16: return RowFold::sum_f16_to_f32;
    case ExchangeFormat::i8b64: return RowFold::sum_i8b64_to_f32;
    case ExchangeFormat::i6b64: return RowFold::sum_i6b64_to_f32;
    case ExchangeFormat::i4b64: return RowFold::sum_i4b64_to_f32;
    }
    return RowFold::none;
}
[[nodiscard]] constexpr ExchangeFormat row_fold_format(RowFold op) noexcept {
    switch (op) {
    case RowFold::sum_bf16_to_f32: return ExchangeFormat::bf16;
    case RowFold::sum_f16_to_f32: return ExchangeFormat::f16;
    case RowFold::sum_i8b64_to_f32: return ExchangeFormat::i8b64;
    case RowFold::sum_i6b64_to_f32: return ExchangeFormat::i6b64;
    case RowFold::sum_i4b64_to_f32: return ExchangeFormat::i4b64;
    default: return ExchangeFormat::f32;
    }
}

// What a fold covers: `elems` values in all; a split-producer chunk frame has its first `head_elems` values in the
// head wire segment and the rest in the tail segment (head_elems == 0: one segment).
struct RowFoldShape {
    std::size_t elems = 0, head_elems = 0;
};
// Wire bytes of a fold's message, and of its head segment.
[[nodiscard]] constexpr std::size_t row_fold_head_bytes(RowFold op, RowFoldShape shape) noexcept {
    return exchange_segment_bytes(row_fold_format(op), shape.head_elems);
}
[[nodiscard]] constexpr std::size_t row_fold_wire_bytes(RowFold op, RowFoldShape shape) noexcept {
    return row_fold_head_bytes(op, shape) + exchange_segment_bytes(row_fold_format(op), shape.elems - shape.head_elems);
}
// Values in a head segment of `head_bytes` (whole values / whole scale groups; ~0 when the bytes are neither).
[[nodiscard]] constexpr std::size_t row_fold_head_elems(RowFold op, std::size_t head_bytes) noexcept {
    const ExchangeFormat f = row_fold_format(op);
    const unsigned bits = exchange_block_bits(f);
    const std::size_t unit = bits == 0 ? (f == ExchangeFormat::f32 ? 4U : 2U)
                                       : dist::block_partials::kScaleBytes + bits * dist::block_partials::kValues / 8U;
    if (head_bytes % unit != 0) return ~std::size_t{0};
    return head_bytes / unit * (bits == 0 ? 1U : dist::block_partials::kValues);
}
// A message of `wire_bytes` with a head of `head_bytes` (0: not split) is exactly this fold's shape. The head of a
// packed fold is whole scale groups, so neither segment shares a scale with the other.
[[nodiscard]] constexpr bool row_fold_admits(RowFold op, RowFoldShape shape, std::size_t wire_bytes, std::size_t head_bytes) noexcept {
    if (op == RowFold::none || shape.elems == 0 || shape.head_elems >= shape.elems) return false;
    if (op != RowFold::sum_f32 && shape.head_elems % dist::block_partials::kValues != 0) return false;
    return row_fold_head_bytes(op, shape) == head_bytes && row_fold_wire_bytes(op, shape) == wire_bytes;
}

// The values a fold request covers, or 0 when the request is refused. `requested_elems` == 0 is the FP32 request
// without a count (the words of the message, any head: they are one run); a request with a count names a wire format
// and the message, with its head when split, must be exactly that format's segments. `fold_capacity`: bytes of a fold
// slot (FP32 sums).
[[nodiscard]] constexpr std::size_t row_fold_request_elems(RowFold op, std::size_t requested_elems, std::size_t bytes,
                                                           std::size_t head_bytes, std::size_t fold_capacity) noexcept {
    if (op == RowFold::none || bytes == 0) return 0;
    if (requested_elems == 0) {
        const bool words = op == RowFold::sum_f32 && bytes <= fold_capacity && bytes % sizeof(float) == 0;
        return words ? bytes / sizeof(float) : 0;
    }
    const std::size_t head_elems = row_fold_head_elems(op, head_bytes);
    if (head_elems == ~std::size_t{0} || requested_elems > fold_capacity / sizeof(float)) return 0;
    return row_fold_admits(op, RowFoldShape{requested_elems, head_elems}, bytes, head_bytes) ? requested_elems : 0;
}

// A split head / fold requested before a recorded round begins belongs to the round's first message. The recording
// keeps it, and when the recording ends (launched or not) the request is pending again: a replay of the round is
// admitted only with that same request pending (the head producer and its publication run outside the graph on every
// step), and a round that does not launch leaves it for the eager fallback, which then sends the split / folded frame.
struct ReplayCarry {
    std::size_t head = 0;
    RowFold fold = RowFold::none;
    std::size_t fold_elems = 0;
    [[nodiscard]] constexpr bool admits(std::size_t pending_head, RowFold pending_fold,
                                        std::size_t pending_fold_elems) const noexcept {
        return pending_head == head && pending_fold == fold &&
               (pending_fold == RowFold::none || pending_fold_elems == fold_elems);
    }
    // The end of the recording (Channel::end_replay): the carried request is pending again, whatever the recording
    // consumed, so a declined prepare or a recording that threw leaves it for the eager fallback.
    constexpr void restore(std::size_t& pending_head, RowFold& pending_fold, std::size_t& pending_fold_elems) const noexcept {
        pending_head = head;
        pending_fold = fold;
        pending_fold_elems = fold_elems;
    }
};

namespace row_fold_detail {
inline void sum_f32_generic(float* __restrict out, const float* __restrict a, const float* __restrict b, std::size_t n) {
    for (std::size_t i = 0; i < n; ++i) out[i] = a[i] + b[i];
}
#if STRIX_ROW_FOLD_AVX512
__attribute__((target("avx512f"))) inline void sum_f32_avx512(float* __restrict out, const float* __restrict a,
                                                              const float* __restrict b, std::size_t n) {
    for (std::size_t i = 0; i < n; ++i) out[i] = a[i] + b[i];
}
inline bool has_avx512() {
    static const bool yes = __builtin_cpu_supports("avx512f") != 0;
    return yes;
}
#endif

[[nodiscard]] inline std::uint16_t load_half(const std::byte* p) noexcept {
    std::uint16_t h;
    std::memcpy(&h, p, sizeof(h));
    return h;
}

// 16-bit formats: `n` values of one segment.
template<bool Bf16>
STRIX_EXCHANGE_NO_CONTRACT inline void sum_half_generic(float* out, const std::byte* a, const std::byte* b, std::size_t n) {
    STRIX_EXCHANGE_NO_CONTRACT_SCOPE
    for (std::size_t i = 0; i < n; ++i) {
        const std::uint16_t ha = load_half(a + 2U * i), hb = load_half(b + 2U * i);
        out[i] = Bf16 ? rank_order_sum(widen_exchange_bf16(ha), widen_exchange_bf16(hb))
                      : rank_order_sum(widen_exchange_f16(ha), widen_exchange_f16(hb));
    }
}

// Block formats: one scale group (kValues values) of each rank widened to FP32, the scalar decode of the format.
template<unsigned Bits>
inline void widen_block_generic(const std::byte* block, float* out) {
    using namespace dist::block_partials;
    for (unsigned p = 0; p < kPackets; ++p) unpack_packet<Bits>(block, p, out + p * kPacketValues);
}

template<unsigned Bits, class Widen>
STRIX_EXCHANGE_NO_CONTRACT inline void sum_block_groups(float* out, const std::byte* a, const std::byte* b, std::size_t n,
                                                        Widen&& widen) {
    STRIX_EXCHANGE_NO_CONTRACT_SCOPE
    using namespace dist::block_partials;
    alignas(64) float wa[kValues], wb[kValues];
    for (std::size_t first = 0; first < n; first += kValues, a += kBlockBytes<Bits>, b += kBlockBytes<Bits>) {
        widen(a, wa);
        widen(b, wb);
        const std::size_t count = n - first < kValues ? n - first : kValues;  // the last group may be padded on the wire
        for (std::size_t i = 0; i < count; ++i) out[first + i] = rank_order_sum(wa[i], wb[i]);
    }
}
template<unsigned Bits>
STRIX_EXCHANGE_NO_CONTRACT inline void sum_block_generic(float* out, const std::byte* a, const std::byte* b, std::size_t n) {
    sum_block_groups<Bits>(out, a, b, n, [](const std::byte* block, float* w) { widen_block_generic<Bits>(block, w); });
}

#if STRIX_ROW_FOLD_AVX512
#if defined(__clang__)
#define STRIX_ROW_FOLD_AVX512_FN __attribute__((target("avx512f")))
#else
#define STRIX_ROW_FOLD_AVX512_FN __attribute__((target("avx512f"), optimize("fp-contract=off")))
#endif

template<bool Bf16>
STRIX_ROW_FOLD_AVX512_FN inline __m512 widen_half_avx512(const std::byte* p) {
    const __m256i halves = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p));
    if constexpr (Bf16) return _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(halves), 16));
    else return _mm512_cvtph_ps(halves);
}
template<bool Bf16>
STRIX_ROW_FOLD_AVX512_FN inline void sum_half_avx512(float* out, const std::byte* a, const std::byte* b, std::size_t n) {
    STRIX_EXCHANGE_NO_CONTRACT_SCOPE
    std::size_t i = 0;
    for (; i + 16U <= n; i += 16U)
        _mm512_storeu_ps(out + i, _mm512_add_ps(widen_half_avx512<Bf16>(a + 2U * i), widen_half_avx512<Bf16>(b + 2U * i)));
    sum_half_generic<Bf16>(out + i, a + 2U * i, b + 2U * i, n - i);
}

// One scale group of the 8-bit and 4-bit formats: the scalar decode (code / Q, then * scale) on sixteen lanes. A
// group whose scale word is below the smallest normal uses the scalar form (its decode works in units of 2^-149).
template<unsigned Bits>
STRIX_ROW_FOLD_AVX512_FN inline void widen_block_avx512(const std::byte* block, float* out) {
    STRIX_EXCHANGE_NO_CONTRACT_SCOPE
    using namespace dist::block_partials;
    static_assert(Bits == 8 || Bits == 4);
    const std::uint32_t scale_word = read_word<kScaleBytes>(block);
    if (scale_word < kMinNormal) return widen_block_generic<Bits>(block, out);
    const __m512 scale = _mm512_set1_ps(word_float(scale_word));
    const __m512 q = _mm512_set1_ps(static_cast<float>(kMaxCode<Bits>));
    const std::byte* codes = block + kScaleBytes;
    for (unsigned k = 0; k < kValues / 16U; ++k) {
        __m512i lanes;
        if constexpr (Bits == 8) {
            lanes = _mm512_cvtepi8_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(codes + 16U * k)));
        } else {
            // Eight bytes hold sixteen codes, low nibble first: split each byte into two bytes, then widen.
            const __m128i bytes = _mm_cvtepu8_epi16(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(codes + 8U * k)));
            const __m128i low = _mm_and_si128(bytes, _mm_set1_epi16(0x000F));
            const __m128i high = _mm_slli_epi16(_mm_and_si128(bytes, _mm_set1_epi16(0x00F0)), 4);
            const __m512i nibbles = _mm512_cvtepu8_epi32(_mm_or_si128(low, high));
            const __m512i sign = _mm512_set1_epi32(8);
            lanes = _mm512_sub_epi32(_mm512_xor_si512(nibbles, sign), sign);
        }
        const __m512 ratio = _mm512_div_ps(_mm512_cvtepi32_ps(lanes), q);
        _mm512_storeu_ps(out + 16U * k, _mm512_mul_ps(ratio, scale));
    }
}
template<unsigned Bits>
STRIX_ROW_FOLD_AVX512_FN inline void sum_block_avx512(float* out, const std::byte* a, const std::byte* b, std::size_t n) {
    STRIX_EXCHANGE_NO_CONTRACT_SCOPE
    using namespace dist::block_partials;
    alignas(64) float wa[kValues], wb[kValues];
    for (std::size_t first = 0; first < n; first += kValues, a += kBlockBytes<Bits>, b += kBlockBytes<Bits>) {
        widen_block_avx512<Bits>(a, wa);
        widen_block_avx512<Bits>(b, wb);
        if (n - first >= kValues) {
            for (unsigned k = 0; k < kValues; k += 16U)
                _mm512_storeu_ps(out + first + k, _mm512_add_ps(_mm512_load_ps(wa + k), _mm512_load_ps(wb + k)));
        } else {
            for (std::size_t i = 0; i < n - first; ++i) out[first + i] = rank_order_sum(wa[i], wb[i]);
        }
    }
}
#endif

// One wire segment of `n` values.
inline void fold_segment(RowFold op, float* out, const std::byte* a, const std::byte* b, std::size_t n) {
#if STRIX_ROW_FOLD_AVX512
    if (has_avx512()) {
        switch (op) {
        case RowFold::sum_bf16_to_f32: return sum_half_avx512<true>(out, a, b, n);
        case RowFold::sum_f16_to_f32: return sum_half_avx512<false>(out, a, b, n);
        case RowFold::sum_i8b64_to_f32: return sum_block_avx512<8>(out, a, b, n);
        case RowFold::sum_i4b64_to_f32: return sum_block_avx512<4>(out, a, b, n);
        default: break;
        }
    }
#endif
    switch (op) {
    case RowFold::sum_bf16_to_f32: return sum_half_generic<true>(out, a, b, n);
    case RowFold::sum_f16_to_f32: return sum_half_generic<false>(out, a, b, n);
    case RowFold::sum_i8b64_to_f32: return sum_block_generic<8>(out, a, b, n);
    case RowFold::sum_i6b64_to_f32: return sum_block_generic<6>(out, a, b, n);
    case RowFold::sum_i4b64_to_f32: return sum_block_generic<4>(out, a, b, n);
    default: return;
    }
}
}  // namespace row_fold_detail

// out = rank0 + rank1 over `bytes` (a multiple of 4) of binary32 values. `out` must not overlap the inputs.
inline void fold_rows(RowFold op, void* out, const void* rank0, const void* rank1, std::size_t bytes) {
    if (op != RowFold::sum_f32) return;
    auto* o = static_cast<float*>(out);
    const auto* a = static_cast<const float*>(rank0);
    const auto* b = static_cast<const float*>(rank1);
    const std::size_t n = bytes / sizeof(float);
#if STRIX_ROW_FOLD_AVX512
    if (row_fold_detail::has_avx512()) return row_fold_detail::sum_f32_avx512(o, a, b, n);
#endif
    row_fold_detail::sum_f32_generic(o, a, b, n);
}

// Any fold: out[shape.elems] FP32 = widen(rank0) + widen(rank1) over a message of shape `shape` (see RowFoldShape; the
// caller admitted it with row_fold_admits). `out` must not overlap the inputs. sum_f32 is the function above: a split
// frame of FP32 values is one contiguous run of words.
inline void fold_rows(RowFold op, void* out, const void* rank0, const void* rank1, RowFoldShape shape) {
    if (op == RowFold::none) return;
    if (op == RowFold::sum_f32) return fold_rows(op, out, rank0, rank1, shape.elems * sizeof(float));
    auto* o = static_cast<float*>(out);
    const auto* a = static_cast<const std::byte*>(rank0);
    const auto* b = static_cast<const std::byte*>(rank1);
    const std::size_t head_bytes = row_fold_head_bytes(op, shape);
    if (shape.head_elems != 0) row_fold_detail::fold_segment(op, o, a, b, shape.head_elems);
    row_fold_detail::fold_segment(op, o + shape.head_elems, a + head_bytes, b + head_bytes, shape.elems - shape.head_elems);
}

}  // namespace strix::xport
