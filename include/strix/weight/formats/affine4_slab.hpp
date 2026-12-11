#pragma once

#include <algorithm>
#include <limits>
#include <span>
#include <vector>

#include "strix/weight/formats/microscaled.hpp"
#include "strix/weight/source.hpp"

namespace strix::weight::microscaled {

inline constexpr std::string_view kAffine4PackedIdentity = "moe.experts.affine4-g16@1";

struct Affine4SlabLayout {
    std::size_t experts{}, rows{}, columns{};
    RowOrder row_order{};
    std::size_t code_stride{}, tags{}, row_scales{}, aux_stride{};

    [[nodiscard]] static Affine4SlabLayout make(std::size_t experts, std::size_t rows, std::size_t columns,
                                               RowOrder order) noexcept {
        constexpr auto max = std::numeric_limits<std::size_t>::max();
        if (experts == 0U || rows == 0U || columns == 0U || columns % kAffine4BlockColumns != 0U ||
            rows > max / columns || (order != RowOrder::contiguous &&
                                     (order != RowOrder::interleaved_halves || rows % 2U != 0U)))
            return {};
        const auto tags = rows * columns / kAffine4BlockColumns;
        const auto codes = rows * columns / 2U;
        const auto row_scales = rows * sizeof(std::uint16_t);
        const auto aux = tags + row_scales + kAffine4TableBytes;
        if (experts > max / codes || experts > max / aux) return {};
        return {experts, rows, columns, order, codes, tags, row_scales, aux};
    }

    constexpr bool operator==(const Affine4SlabLayout&) const noexcept = default;
    [[nodiscard]] bool valid() const noexcept {
        return experts != 0U && *this == make(experts, rows, columns, row_order);
    }

    [[nodiscard]] std::size_t code_bytes() const noexcept { return experts * code_stride; }
    [[nodiscard]] std::size_t aux_bytes() const noexcept { return experts * aux_stride; }

    [[nodiscard]] Status bind(std::span<const std::uint8_t> codes, std::span<const std::uint8_t> aux,
                              std::span<PackedMatrix> matrices) const {
        if (!valid() || codes.size() != code_bytes() || aux.size() != aux_bytes() || matrices.size() != experts)
            return {Error::unsupported_shape, "affine4 resident dimensions disagree with the slab"};
        for (std::size_t e = 0; e < experts; ++e)
            matrices[e] = {codes.data() + e * code_stride, aux.data() + e * aux_stride,
                           rows, columns, 1.0F, row_order};
        return {Error::ok, {}};
    }
};

struct Affine4SlabSource {
    Slice codes, tags, row_scales, table;
};

struct Affine4Slab {
    std::vector<std::uint8_t> codes, aux;
};

// The wire planes are independently contiguous. Pack each expert's auxiliary
// planes together so existing resident matrix descriptors can bind that expert.
[[nodiscard]] inline Status read_affine4_slab(const Affine4SlabLayout& layout, const Affine4SlabSource& source,
                                             Affine4Slab& output) {
    if (!layout.valid() || source.codes.range.bytes != layout.code_bytes() ||
        source.tags.range.bytes != layout.experts * layout.tags ||
        source.row_scales.range.bytes != layout.experts * layout.row_scales ||
        source.table.range.bytes != layout.experts * kAffine4TableBytes)
        return {Error::unsupported_shape, "affine4 source dimensions disagree with the slab"};
    Affine4Slab result;
    result.codes.resize(layout.code_bytes());
    result.aux.resize(layout.aux_bytes());
    if (auto status = read_slice(source.codes, std::as_writable_bytes(std::span(result.codes))); !status) return status;
    const auto read = [](const Slice& plane, std::size_t expert, std::span<std::uint8_t> out) -> Status {
        Slice part;
        if (auto status = subslice(plane, {expert * out.size(), out.size()}, part); !status) return status;
        return read_slice(part, std::as_writable_bytes(out));
    };
    for (std::size_t expert = 0; expert < layout.experts; ++expert) {
        auto aux = std::span(result.aux).subspan(expert * layout.aux_stride, layout.aux_stride);
        if (auto status = read(source.tags, expert, aux.first(layout.tags)); !status) return status;
        if (auto status = read(source.row_scales, expert, aux.subspan(layout.tags, layout.row_scales)); !status) return status;
        if (auto status = read(source.table, expert, aux.last(kAffine4TableBytes)); !status) return status;
        for (std::size_t i = layout.tags + 1U; i < aux.size(); i += sizeof(std::uint16_t))
            if ((aux[i] & 0x7cU) == 0x7cU) return {Error::malformed, "affine4 sidecar has a non-finite factor"};
    }
    output = std::move(result);
    return {Error::ok, {}};
}

} // namespace strix::weight::microscaled
