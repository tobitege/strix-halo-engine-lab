#pragma once

#include "strix/weight/formats/microscaled_matrix.hpp"
#include "strix/weight/host_lowbit.hpp"

#include <cstddef>
#include <cstdint>
#include <limits>
#include <span>
#include <stdexcept>
#include <vector>

namespace strix::moe_core::grouped_strixpack {

namespace sp3_format = weight::sp;
namespace packed = weight::microscaled;
using Sp3Storage = sp3_format::SP3Storage;

// Each expert matrix has a 16-byte SP header followed by its physical rows.
// Use the same byte plan for exclusion, staging and device address binding.
struct Sp3Site {
    std::size_t experts{}, rows{}, columns{}, matrix_bytes{}, bytes{};
    packed::RowOrder order{};

    static Sp3Site make(std::size_t experts, std::size_t rows, std::size_t cols, packed::RowOrder order) {
        constexpr auto max = static_cast<std::size_t>(std::numeric_limits<std::ptrdiff_t>::max());
        if (!experts || !rows || !cols || cols % Sp3Storage::elements || rows > max / sizeof(float) / cols ||
            !packed::detail::valid_row_order(order, rows))
            throw std::invalid_argument("SP3 expert site: invalid geometry");
        const auto stride = sp3_format::kHeaderBytes + rows * Sp3Storage::row_bytes(cols);
        if (experts > max / stride) throw std::invalid_argument("SP3 expert site: size overflow");
        return {experts, rows, cols, stride, experts * stride, order};
    }

    static Sp3Site make(const packed::ExpertSlabView& source) {
        return make(source.experts, source.rows, source.columns, source.row_order);
    }

    [[nodiscard]] packed::PackedMatrix operand(const std::uint8_t* matrix, int base) const {
        return {matrix + sp3_format::kHeaderBytes, matrix + 8U, rows, columns, static_cast<float>(base), order};
    }
};

// Input and resident rows use the same physical order.
sp3_format::Header encode_sp3_matrix(const Sp3Site&, std::span<const float>, std::span<std::uint8_t>);

struct Sp3Slab {
    Sp3Site site;
    std::vector<std::uint8_t> bytes;
    std::vector<std::int8_t> bases;
};

[[nodiscard]] Sp3Slab repack_sp3_site(const packed::ExpertSlabView&, unsigned threads = 0U);

}  // namespace strix::moe_core::grouped_strixpack
