#pragma once
// Sparse integer mapping cells of the QSA indexer projection (qsa_index::rows_body exact batch and
// qsa_index::rows_wmma_body, src/hip_qsa_prefill_index.inc), one per described model (strix/qsa_shape.hpp) and pattern.
// Host only: the HIP fixture (tests/hip_qsa_index_batch_tests.hip) and the host test
// (tests/qsa_index_mapping_cells_tests.cpp) build the same inputs and expected bytes from here, so a device mismatch
// can be told apart from an oracle error on the host. The two emulations replay the operand order of both device
// routes (256 ascending chains + in-lane / cross-lane tree; ascending K16 panels added in FP32) with BF16 stores.
//
// Pattern 0 sets four widely separated K16 planes per row (0, 16, hidden / 2, hidden - 16); pattern 1 labels every
// cell of a 16x16 tile uniquely on the last plane (powers of two per 16-row band for BF16-exact row scaling).
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <string_view>
#include <vector>

#include "strix/numeric/bf16_bits.hpp"
#include "strix/qsa_shape.hpp"

namespace strix::test::qsa_index_mapping {

inline constexpr unsigned kRows = 64U;

struct Cell {
    std::string_view model;
    unsigned pattern = 0U, width = 0U, q = 0U, outputs = 0U;
    std::array<unsigned, 4> planes{};
    std::vector<std::uint16_t> x, w;  // x: kRows x width, w: outputs x width (query rows, then key rows)
    std::vector<float> expected;      // kRows x outputs
};

inline std::uint16_t integer_bits(int value) {
    const float f = static_cast<float>(value);
    std::uint32_t u = 0U;
    std::memcpy(&u, &f, sizeof(u));
    return static_cast<std::uint16_t>(u >> 16U);
}
inline int weight_value(unsigned pattern, unsigned o, unsigned f) {
    return pattern == 0U ? static_cast<int>((o * 3U + f * 5U) % 11U) - 5
                         : static_cast<int>(16U * (o % 16U) + f % 16U + 1U) * (o / 16U % 2U == 0U ? 1 : -1);
}
inline int row_value(unsigned pattern, unsigned r) {
    return static_cast<int>(pattern == 0U ? r / 16U + 1U : 1U << (r / 16U));
}
inline bool plane_used(unsigned pattern, unsigned index) { return pattern == 0U || index == 3U; }

// Plane starts must be K16 aligned, at least 16 apart (no two planes write the same feature) and inside the width.
inline bool planes_disjoint(const std::array<unsigned, 4>& planes, unsigned width) {
    for (std::size_t i = 0; i < planes.size(); ++i) {
        if (planes[i] % 16U != 0U || planes[i] + 16U > width) return false;
        for (std::size_t j = i + 1U; j < planes.size(); ++j)
            if ((planes[i] > planes[j] ? planes[i] - planes[j] : planes[j] - planes[i]) < 16U) return false;
    }
    return true;
}

inline Cell build(unsigned pattern, std::string_view model, unsigned width, unsigned q, unsigned k) {
    Cell c;
    c.model = model; c.pattern = pattern; c.width = width; c.q = q; c.outputs = q + k;
    c.planes = {0U, 16U, width / 2U, width - 16U};
    c.x.assign(static_cast<std::size_t>(kRows) * width, 0U);
    c.w.resize(static_cast<std::size_t>(c.outputs) * width);
    for (unsigned r = 0U; r < kRows; ++r)
        for (unsigned i = 0U; i < 4U; ++i)
            if (plane_used(pattern, i)) c.x[static_cast<std::size_t>(r) * width + c.planes[i] + r % 16U] = integer_bits(row_value(pattern, r));
    for (unsigned o = 0U; o < c.outputs; ++o)
        for (unsigned f = 0U; f < width; ++f) c.w[static_cast<std::size_t>(o) * width + f] = integer_bits(weight_value(pattern, o, f));
    c.expected.assign(static_cast<std::size_t>(kRows) * c.outputs, 0.0F);
    for (unsigned r = 0U; r < kRows; ++r)
        for (unsigned o = 0U; o < c.outputs; ++o) {
            int sum = 0;
            for (unsigned i = 0U; i < 4U; ++i)
                if (plane_used(pattern, i)) sum += weight_value(pattern, o, c.planes[i] + r % 16U) * row_value(pattern, r);
            c.expected[static_cast<std::size_t>(r) * c.outputs + o] = static_cast<float>(sum);
        }
    return c;
}
inline Cell build(unsigned pattern, const ::strix::qsa_shape::Shape& s) {
    return build(pattern, s.name, s.hidden, s.index_q_width(), s.index_k_width());
}

inline float widen(std::uint16_t bits) { return ::strix::numeric::bf16_bits::bf16_to_float(bits); }

// FP64 dot of the unmodified operand bits (finite inputs only in these cells).
inline double fp64_dot(const Cell& c, unsigned r, unsigned o) {
    double sum = 0.0;
    for (unsigned f = 0U; f < c.width; ++f)
        sum += static_cast<double>(widen(c.x[static_cast<std::size_t>(r) * c.width + f])) *
            static_cast<double>(widen(c.w[static_cast<std::size_t>(o) * c.width + f]));
    return sum;
}

// rows_body order: lane l, chain j covers features k * 256 + 32 j + l (products of these integers are exact, so
// contraction does not change them); per lane v[j] += v[j + 4], v0 + v2, v1 + v3, v0 + v1; then lane 0's butterfly
// over 16, 8, 4, 2, 1. The stored value is BF16 rounded.
inline float exact_route(const Cell& c, unsigned r, unsigned o) {
    std::array<float, 32> lanes{};
    for (unsigned l = 0U; l < 32U; ++l) {
        float v[8] = {};
        for (unsigned k = 0U; k < c.width / 256U; ++k)
            for (unsigned j = 0U; j < 8U; ++j) {
                const unsigned f = k * 256U + 32U * j + l;
                v[j] += widen(c.x[static_cast<std::size_t>(r) * c.width + f]) * widen(c.w[static_cast<std::size_t>(o) * c.width + f]);
            }
        for (unsigned j = 0U; j < 4U; ++j) v[j] = v[j] + v[j + 4U];
        v[0] = v[0] + v[2]; v[1] = v[1] + v[3];
        lanes[l] = v[0] + v[1];
    }
    for (unsigned d = 16U; d >= 1U; d /= 2U) {
        std::array<float, 32> next = lanes;
        for (unsigned l = 0U; l < d; ++l) next[l] = lanes[l] + lanes[l + d];
        lanes = next;
    }
    return ::strix::numeric::bf16_bits::round_bf16(lanes[0]);
}

// rows_wmma_body order: per K16 panel an exact panel sum (C = +0), added to the FP32 accumulator in ascending K.
inline float wmma_route(const Cell& c, unsigned r, unsigned o) {
    float acc = 0.0F;
    for (unsigned k = 0U; k < c.width; k += 16U) {
        double panel = 0.0;
        for (unsigned f = k; f < k + 16U; ++f)
            panel += static_cast<double>(widen(c.x[static_cast<std::size_t>(r) * c.width + f])) *
                static_cast<double>(widen(c.w[static_cast<std::size_t>(o) * c.width + f]));
        acc += static_cast<float>(panel);
    }
    return ::strix::numeric::bf16_bits::round_bf16(acc);
}

// FNV-1a over the expected FP32 bytes: the ticket compares this digest with the device run of the same cell.
inline std::uint64_t expected_digest(const Cell& c) {
    std::uint64_t h = 1469598103934665603ULL;
    const auto* p = reinterpret_cast<const unsigned char*>(c.expected.data());
    for (std::size_t i = 0; i < c.expected.size() * sizeof(float); ++i) { h ^= p[i]; h *= 1099511628211ULL; }
    return h;
}

}  // namespace strix::test::qsa_index_mapping
