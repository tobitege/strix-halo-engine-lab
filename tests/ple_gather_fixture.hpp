#pragma once

// Shared fixture of the PLE n-gram gather for Q5_1 and Q8_0 tables.
//
// One deterministic table and id set per type, a scalar oracle written from the block formulas, and the bytes the
// converter (tools/qwen4/convert.py: ggml_ref_quant.quant_q5_1 and the base writer's quant_q8_0) stores for a fixed
// input. The host test (tests/ple_gather_fixture_tests.cpp) pins the oracle against the engine's host decode and
// FileMappedPleEmbeddingLookupBackend; the CUDA test (tests/cuda/qwen_plemtp_tests.cu) compares the device gather
// (src/cuda/core/lookup_ple.cuh) against the same oracle; tests/qwen4_convert_test.py checks that the converter still
// writes the converter bytes below. Plain C++20, no device code: it compiles under the host compiler and nvcc.
//
// Rounding contract and the stage each comparison uses:
//   F32 stage   Q8_0: float(fp16 d) * float(int8 q); Q5_1: float(fp16 d) * float(q5) + float(fp16 m). The products
//               are exact in F32 (11-bit by 8-bit and 11-bit by 5-bit significands), so the only F32 rounding is the
//               Q5_1 add; a fused multiply-add cannot change the result. The oracle, the engine host decode
//               (ggml_dequant) and the CUDA kernel all produce this F32 value. It is not compared directly.
//   BF16 stage  round to nearest, ties to even, of the F32 bits. Every comparison of this fixture is bitwise on BF16.
//               The reference forward (tools ref_forward) keeps PLE rows in F32 and is not part of this fixture.
// Status contract (kernel and oracle): bit 1 = a non-finite scale or minimum was read (the value is still written),
// bit 2 = a row id at or past the table end (the output elements of that head are 0).

#include "strix/ple_table.hpp"

#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <span>
#include <string_view>
#include <vector>

namespace strix::test::ple_gather {

inline constexpr std::uint32_t kTypeQ5_1 = 7U;
inline constexpr std::uint32_t kTypeQ8_0 = 8U;
inline constexpr std::uint32_t kStatusBadScale = 1U;
inline constexpr std::uint32_t kStatusBadRow = 2U;

inline constexpr std::uint64_t block_bytes(std::uint32_t type) noexcept {
    return ple_stored_row_bytes(type, 32U);
}

// Little-endian loads from explicit bytes: the result does not depend on the host byte order.
inline std::uint16_t load_u16_le(const std::uint8_t* p) noexcept {
    return static_cast<std::uint16_t>(p[0] | (p[1] << 8U));
}
inline std::uint32_t load_u32_le(const std::uint8_t* p) noexcept {
    return static_cast<std::uint32_t>(p[0]) | (static_cast<std::uint32_t>(p[1]) << 8U) |
        (static_cast<std::uint32_t>(p[2]) << 16U) | (static_cast<std::uint32_t>(p[3]) << 24U);
}
inline void store_u16_le(std::uint8_t* p, std::uint16_t v) noexcept {
    p[0] = static_cast<std::uint8_t>(v & 0xffU);
    p[1] = static_cast<std::uint8_t>(v >> 8U);
}

// binary16 -> F32 from the definition (every binary16 value is exact in F32).
inline float fp16_value(std::uint16_t bits) noexcept {
    const unsigned exponent = (bits >> 10U) & 31U, fraction = bits & 1023U;
    const bool negative = (bits & 0x8000U) != 0U;
    if (exponent == 31U) {
        if (fraction) return std::nanf("");
        return negative ? -INFINITY : INFINITY;
    }
    const float magnitude = exponent == 0U
        ? std::ldexp(static_cast<float>(fraction), -24)
        : std::ldexp(static_cast<float>(1024U + fraction), static_cast<int>(exponent) - 25);
    return negative ? -magnitude : magnitude;
}
inline bool fp16_finite(std::uint16_t bits) noexcept { return (bits & 0x7c00U) != 0x7c00U; }

inline std::uint32_t f32_bits(float value) noexcept {
    std::uint32_t bits;
    std::memcpy(&bits, &value, sizeof(bits));
    return bits;
}
inline std::uint16_t bf16_rne(float value) noexcept {
    const auto bits = f32_bits(value);
    return static_cast<std::uint16_t>((bits + 0x7fffU + ((bits >> 16U) & 1U)) >> 16U);
}

// F32 stage of one element of one block. The volatile product keeps a host compiler from contracting the Q5_1
// multiply-add (it is exact anyway; see the contract above).
inline float decode_element(std::uint32_t type, const std::uint8_t* block, unsigned element) noexcept {
    if (type == kTypeQ8_0)
        return fp16_value(load_u16_le(block)) * static_cast<float>(static_cast<std::int8_t>(block[2U + element]));
    const unsigned low = (block[8U + element % 16U] >> (element < 16U ? 0U : 4U)) & 15U;
    const unsigned high = (load_u32_le(block + 4U) >> element) & 1U;
    volatile float product = fp16_value(load_u16_le(block)) * static_cast<float>(low | (high << 4U));
    return product + fp16_value(load_u16_le(block + 2U));
}

inline std::uint32_t block_status(std::uint32_t type, const std::uint8_t* block) noexcept {
    const bool finite = type == kTypeQ8_0 ? fp16_finite(load_u16_le(block))
                                          : fp16_finite(load_u16_le(block)) && fp16_finite(load_u16_le(block + 2U));
    return finite ? 0U : kStatusBadScale;
}

// One head row (head_dim elements, head_dim % 32 == 0) to BF16. Returns the status bits.
inline std::uint32_t decode_row_bf16(std::uint32_t type, const std::uint8_t* row, std::uint32_t head_dim,
    std::uint16_t* out) noexcept {
    std::uint32_t status = 0;
    const auto bb = block_bytes(type);
    for (std::uint32_t b = 0; b < head_dim / 32U; ++b) {
        const auto* block = row + b * bb;
        status |= block_status(type, block);
        for (unsigned e = 0; e < 32U; ++e) out[b * 32U + e] = bf16_rne(decode_element(type, block, e));
    }
    return status;
}

struct Table {
    std::uint32_t type = 0;
    std::uint32_t head_dim = 0;
    std::uint64_t rows = 0;
    std::vector<std::uint8_t> bytes;
    [[nodiscard]] std::uint64_t row_bytes() const noexcept { return ple_stored_row_bytes(type, head_dim); }
};

// Scalar gather oracle: ids hold tokens x heads row ids; out holds tokens rows of heads x head_dim BF16 at out_stride.
// Elements past heads x head_dim in each output row are not written.
inline std::uint32_t gather(const Table& table, std::span<const std::uint64_t> ids, std::uint32_t tokens,
    std::uint32_t heads, std::uint16_t* out, std::uint64_t out_stride) {
    std::uint32_t status = 0;
    const auto rb = table.row_bytes();
    for (std::uint64_t t = 0; t < tokens; ++t)
        for (std::uint32_t h = 0; h < heads; ++h) {
            auto* dst = out + t * out_stride + static_cast<std::uint64_t>(h) * table.head_dim;
            const auto id = ids[static_cast<std::size_t>(t * heads + h)];
            if (id >= table.rows) {
                status |= kStatusBadRow;
                std::memset(dst, 0, static_cast<std::size_t>(table.head_dim) * 2U);
                continue;
            }
            status |= decode_row_bf16(table.type, table.bytes.data() + id * rb, table.head_dim, dst);
        }
    return status;
}

inline std::uint64_t splitmix64(std::uint64_t& state) noexcept {
    std::uint64_t z = (state += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30U)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27U)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31U);
}

// FNV-1a 64 over raw bytes: the host and device tests print it to show they ran the same fixture.
inline std::uint64_t fnv1a64(const void* data, std::size_t size, std::uint64_t hash = 0xcbf29ce484222325ULL) noexcept {
    const auto* p = static_cast<const std::uint8_t*>(data);
    for (std::size_t i = 0; i < size; ++i) hash = (hash ^ p[i]) * 0x100000001b3ULL;
    return hash;
}

// Row 0 holds the rounding anchors (literal BF16 bits are pinned by the host test):
//   Q8_0 block 0: d = 1 + 2^-8 (0x3c04), q[0] = 1 -> tie, even down 0x3f80; q[1] = -1 -> 0xbf80
//   Q8_0 block 1: d = 1 + 3 * 2^-8 (0x3c0c), q[0] = 1 -> tie, even up 0x3f82
//   Q8_0 block 2: d = 2^-24 (0x0001), q[0] = 127 -> subnormal-scale product 127 x 2^-24, exact: 0x36fe
//   Q5_1 block 0: d = 1, m = 1 + 2^-8, q[0] = 0 -> tie, even down 0x3f80; q[1] = 2 -> 0x4040
//   Q5_1 block 1: d = 0, m = 1 + 3 * 2^-8 -> every element is the tie 0x3f82
//   Q5_1 block 2: q[17] = 16 (only the high bit, qh bit 17) with d = 1, m = 0 -> 0x4180
// Other blocks: random bytes; scales random finite with forced 0, -0, smallest subnormal, largest finite, -largest.
inline Table make_table(std::uint32_t type, std::uint32_t head_dim, std::uint64_t rows, std::uint64_t seed) {
    Table table{type, head_dim, rows, {}};
    table.bytes.resize(static_cast<std::size_t>(rows * table.row_bytes()));
    std::uint64_t state = seed;
    for (auto& b : table.bytes) b = static_cast<std::uint8_t>(splitmix64(state));
    const auto bb = block_bytes(type);
    const auto pick_scale = [&]() {
        auto s = static_cast<std::uint16_t>(splitmix64(state));
        if (!fp16_finite(s)) s = static_cast<std::uint16_t>(s & 0xbfffU);
        switch (splitmix64(state) % 12U) {
        case 0: return std::uint16_t{0x0000};
        case 1: return std::uint16_t{0x8000};
        case 2: return std::uint16_t{0x0001};
        case 3: return std::uint16_t{0x7bff};
        case 4: return std::uint16_t{0xfbff};
        default: return s;
        }
    };
    const std::uint64_t blocks = table.bytes.size() / bb;
    for (std::uint64_t b = 0; b < blocks; ++b) {
        auto* block = table.bytes.data() + b * bb;
        store_u16_le(block, pick_scale());
        if (type == kTypeQ5_1) store_u16_le(block + 2U, pick_scale());
    }
    if (head_dim >= 96U && rows > 0) {
        auto* row = table.bytes.data();
        if (type == kTypeQ8_0) {
            store_u16_le(row, 0x3c04U); row[2] = 1U; row[3] = 0xffU;
            store_u16_le(row + bb, 0x3c0cU); row[bb + 2U] = 1U;
            store_u16_le(row + 2U * bb, 0x0001U); row[2U * bb + 2U] = 127U;
        } else {
            store_u16_le(row, 0x3c00U); store_u16_le(row + 2U, 0x3c04U);
            std::memset(row + 4U, 0, 4U);   // qh = 0: every q of this block is its low nibble
            row[8] = 0x00U;                  // q[0] = 0, q[16] = 0
            row[9] = 0x02U;                  // q[1] = 2, q[17] = 0
            store_u16_le(row + bb, 0x0000U); store_u16_le(row + bb + 2U, 0x3c0cU);
            auto* b2 = row + 2U * bb;
            store_u16_le(b2, 0x3c00U); store_u16_le(b2 + 2U, 0x0000U);
            std::memset(b2 + 4U, 0, 20U);
            b2[4U + 17U / 8U] = static_cast<std::uint8_t>(1U << (17U % 8U));   // qh bit 17: q[17] = 16
        }
    }
    return table;
}

// tokens x heads ids: random rows plus the first and last row, a repeat, and (when out_of_range) one id at the
// table end.
inline std::vector<std::uint64_t> make_ids(std::uint64_t table_rows, std::uint32_t tokens, std::uint32_t heads,
    std::uint64_t seed, bool out_of_range = false) {
    std::vector<std::uint64_t> ids(static_cast<std::size_t>(tokens) * heads);
    std::uint64_t state = seed;
    for (auto& id : ids) id = splitmix64(state) % table_rows;
    if (!ids.empty()) ids.front() = 0;
    if (ids.size() > 1) ids.back() = table_rows - 1;
    if (ids.size() > 2) ids[1] = ids.front();
    if (out_of_range && ids.size() > 3) ids[ids.size() / 2] = table_rows;
    return ids;
}

// The standard case both tests run: the Qwen PLE shape (16 heads x 160), 4099 table rows, 37 tokens.
struct Case {
    Table table;
    std::vector<std::uint64_t> ids;
    std::uint32_t tokens = 0;
    std::uint32_t heads = 0;
    std::vector<std::uint16_t> expected;   // tokens x heads x head_dim BF16 (oracle), dense
    std::uint32_t status = 0;
};
inline constexpr std::uint32_t kCaseHeads = 16U, kCaseHeadDim = 160U, kCaseTokens = 37U;
inline constexpr std::uint64_t kCaseRows = 4099U;
inline Case standard_case(std::uint32_t type) {
    Case c;
    c.table = make_table(type, kCaseHeadDim, kCaseRows, 0x5157'0036ULL + type);
    c.ids = make_ids(kCaseRows, kCaseTokens, kCaseHeads, 0x0036'5157ULL + type);
    c.tokens = kCaseTokens;
    c.heads = kCaseHeads;
    c.expected.resize(static_cast<std::size_t>(kCaseTokens) * kCaseHeads * kCaseHeadDim);
    c.status = gather(c.table, c.ids, c.tokens, c.heads, c.expected.data(), static_cast<std::uint64_t>(kCaseHeads) * kCaseHeadDim);
    return c;
}
// Digest of table bytes, ids and oracle output: the device test prints the same value for the case it ran.
inline std::uint64_t case_digest(const Case& c) noexcept {
    auto h = fnv1a64(c.table.bytes.data(), c.table.bytes.size());
    for (const auto id : c.ids)   // explicit little-endian bytes: the digest does not depend on the host byte order
        for (unsigned k = 0; k < 8U; ++k) {
            const auto byte = static_cast<std::uint8_t>(id >> (8U * k));
            h = fnv1a64(&byte, 1U, h);
        }
    for (const auto v : c.expected) {
        const std::uint8_t le[2] = {static_cast<std::uint8_t>(v & 0xffU), static_cast<std::uint8_t>(v >> 8U)};
        h = fnv1a64(le, 2U, h);
    }
    return h;
}

// Pinned digests of standard_case (tests/ple_gather_fixture_tests.cpp checks them; the CUDA test prints them).
// The values come from an independent numpy port of this file; the host test confirms them from the C++ code.
inline constexpr std::uint64_t kCaseDigestQ8_0 = 0xa8df3e5c98971877ULL;
inline constexpr std::uint64_t kCaseDigestQ5_1 = 0xf57fc5d6e3c9a6a5ULL;

// Converter bytes. Input (one row, 64 values, F32): x[i] = float((i * 7919) % 1000) / 250 - 2 for i in 0..63, then
// x[5] = 0, x[40] = 3.75, x[63] = -0.001. kConverter*Hex are the bytes tools/qwen4/convert.py stores for this row
// (Q8_0: the base writer's quant_q8_0; Q5_1: ggml_ref_quant.quant_q5_1); kConverter*Bf16 is BF16 RNE of the
// converter's own F32 dequant (ggml_ref_quant.dequant_q8_0 / dequant_q5_1) of those bytes.
inline constexpr std::string_view kConverterQ8_0Hex =
    "0824816a56412d0004efdac6b19d88725d48341f0bf6e2cdb8a48f7964503b26"
    "12fd8f27f4e9ded3c8bd392e7f180d02f7ece1d6cbc03d32271c1106fbf0e5da"
    "cfc44100";
inline constexpr std::string_view kConverterQ5_1Hex =
    "073000c07ee007fe604d1bf8c5a0704e2bf9c6a3715e2c09ec31f4bfc0011c40"
    "2917453412f0d4c2af8f6d5b391856b4";
inline constexpr std::array<std::uint16_t, 64> kConverterQ8_0Bf16{
    0xc000, 0x3fd6, 0x3fad, 0x3f83, 0x3f35, 0x0000, 0x3d81, 0xbe89, 0xbf19, 0xbf6a, 0xbf9f, 0xbfc8, 0xbff2, 0x3fe6,
    0x3fbb, 0x3f91, 0x3f52, 0x3efa, 0x3e31, 0xbe21, 0xbef2, 0xbf4e, 0xbf91, 0xbfb9, 0xbfe4, 0x3ff4, 0x3fca, 0x3fa1,
    0x3f6e, 0x3f19, 0x3e91, 0xbd42, 0xbeb5, 0xbf2e, 0xbf80, 0xbfaa, 0xbfd4, 0xbffd, 0x3fd7, 0x3fae, 0x4070, 0x3f35,
    0x3ec5, 0x3d72, 0xbe88, 0xbf17, 0xbf6a, 0xbf9f, 0xbfc8, 0xbff2, 0x3fe7, 0x3fbd, 0x3f93, 0x3f54, 0x3f00, 0x3e35,
    0xbe17, 0xbef2, 0xbf4c, 0xbf90, 0xbfb9, 0xbfe3, 0x3ff6, 0x0000};
inline constexpr std::array<std::uint16_t, 64> kConverterQ5_1Bf16{
    0xc000, 0x3fd3, 0x3fb3, 0x3f83, 0x3f25, 0x3c60, 0x3c60, 0xbe74, 0xbf1e, 0xbf5e, 0xbf9f, 0xbfd0, 0xbff0, 0x3fe3,
    0x3fc3, 0x3f93, 0x3f45, 0x3f04, 0x3e0f, 0xbde6, 0xbefb, 0xbf3e, 0xbf8f, 0xbfc0, 0xbfe0, 0x3ff3, 0x3fc3, 0x3fa3,
    0x3f65, 0x3f25, 0x3e88, 0x3c60, 0xbea5, 0xbf31, 0xbf88, 0xbfa0, 0xbfcf, 0xbffe, 0x3fdb, 0x3fac, 0x4070, 0x3f4a,
    0x3ed6, 0x3d42, 0xbea5, 0xbf02, 0xbf61, 0xbfa0, 0xbfcf, 0xbfe7, 0x3fdb, 0x3fc4, 0x3f94, 0x3f4a, 0x3ed6, 0x3e6e,
    0xbe0d, 0xbf02, 0xbf61, 0xbf88, 0xbfb7, 0xbfe7, 0x3ff3, 0x3d42};

inline std::vector<std::uint8_t> from_hex(std::string_view hex) {
    const auto nibble = [](char c) -> std::uint8_t {
        return static_cast<std::uint8_t>(c <= '9' ? c - '0' : c - 'a' + 10);
    };
    std::vector<std::uint8_t> out(hex.size() / 2U);
    for (std::size_t i = 0; i < out.size(); ++i)
        out[i] = static_cast<std::uint8_t>((nibble(hex[2U * i]) << 4U) | nibble(hex[2U * i + 1U]));
    return out;
}

}  // namespace strix::test::ple_gather
