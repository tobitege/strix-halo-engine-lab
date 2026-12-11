#pragma once

#include "strix/attention_split_plan.hpp"

#include <cstddef>
#include <cstdint>
#include <limits>

#if defined(__HIPCC__) || defined(__CUDACC__)
#define STRIX_LONG_ATTN_HD __host__ __device__
#else
#define STRIX_LONG_ATTN_HD
#endif

namespace strix::attn_split {

inline constexpr unsigned kLongContextTileKeys = 16U;
inline constexpr SplitShape kLongContextDecodeShape{kUnit, 5U, true};

struct KeySpan {
    unsigned begin;
    unsigned end;
};

STRIX_LONG_ATTN_HD constexpr unsigned tile_floor(unsigned key) {
    return key / kLongContextTileKeys * kLongContextTileKeys;
}

// The caller reserves enough position range to round the exclusive end up.
STRIX_LONG_ATTN_HD constexpr unsigned tile_ceil(unsigned end) {
    return tile_floor(end + kLongContextTileKeys - 1U);
}

STRIX_LONG_ATTN_HD constexpr KeySpan decode_tile_span(const DecodeSplitPlan& plan, unsigned split) {
    return {tile_floor(plan.chunk_begin(split)), tile_ceil(plan.chunk_end(split))};
}

// The earliest query has the earliest biased key. Only complete tiles that
// precede it go to the far span. The boundary tile stays with the near span.
struct FarNearTiles {
    unsigned cut;
    unsigned end;

    STRIX_LONG_ATTN_HD constexpr KeySpan span(unsigned split) const {
        return split == 0U ? KeySpan{0U, cut} : KeySpan{cut, end};
    }
};

STRIX_LONG_ATTN_HD constexpr FarNearTiles far_near_tiles(unsigned first, unsigned last, unsigned bias_extent) {
    const unsigned near_begin = bias_extent <= first + 1U ? first + 1U - bias_extent : 0U;
    return {tile_floor(near_begin), tile_ceil(last + 1U)};
}

// Published immutable page map. Physical K and V each use
// [physical page][KV head][position in page][dim]. A table can reorder or alias
// published pages. Allocation, publication and writes belong to the cache owner.
struct KvHeadPages {
    static constexpr std::uint32_t invalid_page = ~std::uint32_t{0};
    const std::uint32_t* table = nullptr;
    unsigned logical_pages = 0;
    unsigned physical_pages = 0;
    unsigned page_keys = 0;

    STRIX_LONG_ATTN_HD constexpr bool valid(unsigned published, unsigned heads, unsigned dim) const {
        return table && published && heads && dim && physical_pages && page_keys >= kLongContextTileKeys &&
               (page_keys & (page_keys - 1U)) == 0U && (published - 1U) / page_keys < logical_pages &&
               std::numeric_limits<std::size_t>::max() / sizeof(std::uint16_t) / dim / heads / page_keys >=
                   physical_pages;
    }

    STRIX_LONG_ATTN_HD constexpr std::uint32_t page(unsigned key) const {
        const unsigned logical = key / page_keys;
        if (logical >= logical_pages) return invalid_page;
        const auto physical = table[logical];
        return physical < physical_pages ? physical : invalid_page;
    }

    STRIX_LONG_ATTN_HD constexpr std::size_t offset(std::uint32_t physical, unsigned key, unsigned head,
                                                    unsigned heads, unsigned dim) const {
        return ((std::size_t{physical} * heads + head) * page_keys + (key & (page_keys - 1U))) * dim;
    }
};

// A partial represents exp(score - maximum) mass and a numerator in the same
// frame. Merge in ascending span order at the common maximum, then apply the
// sink (zero numerator) once and apply the output gate once.
template <class Scalar>
struct LseStats {
    Scalar maximum = -std::numeric_limits<Scalar>::infinity();
    Scalar mass = Scalar{0};

    STRIX_LONG_ATTN_HD constexpr bool present() const {
        return maximum > -std::numeric_limits<Scalar>::infinity();
    }

    STRIX_LONG_ATTN_HD constexpr Scalar maximum_with(Scalar common_maximum) const {
        return maximum > common_maximum ? maximum : common_maximum;
    }

    STRIX_LONG_ATTN_HD constexpr void add_mass(Scalar weight, Scalar& total) const {
        total += weight * mass;
    }
};

}  // namespace strix::attn_split

#undef STRIX_LONG_ATTN_HD
