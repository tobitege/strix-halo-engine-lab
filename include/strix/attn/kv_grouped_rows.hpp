#pragma once

#include "strix/attn/cache_shadow.hpp"
#include "strix/attn/nvfp4_group_codec.hpp"
#include "strix/session/kv_row_codec.hpp"

#include <cstddef>
#include <cstdint>
#include <span>

// The row decode runs inside the attention tile loaders: FI keeps it inline
// (gfx1151 otherwise outlines read_piece, and a device call pins VGPRs).
#if defined(__HIPCC__) || defined(__CUDACC__)
#define STRIX_KV_GROUPED_HD __host__ __device__
#define STRIX_KV_GROUPED_FI __host__ __device__ __forceinline__
#else
#define STRIX_KV_GROUPED_HD
#define STRIX_KV_GROUPED_FI inline
#endif

namespace strix::attn::kv_grouped_rows {

// One token and one plane. All head codes precede their group scales.
// Rows are padded to 16 bytes so a visit and its next row remain aligned.
struct Fp8 {
    static constexpr bool scaled = true;
    static constexpr unsigned group = kv::row_codec::fp8_group;
    static constexpr kv::Form form = kv::Form::e4m3_e8m0_g32;
    static constexpr const char* identity = "kv-e4m3-e8m0-g32-token-rows-v1";

    unsigned width{};
    STRIX_KV_GROUPED_HD constexpr std::size_t stride() const {
        return (std::size_t{width} + width / group + 15U) & ~std::size_t{15U};
    }
    STRIX_KV_GROUPED_HD constexpr std::size_t offset(unsigned slot) const {
        return stride() * slot;
    }
    STRIX_KV_GROUPED_HD constexpr std::size_t scale_offset(unsigned column) const {
        return std::size_t{width} + column / group;
    }
    STRIX_KV_GROUPED_HD static inline std::uint16_t decode(std::uint8_t code, std::uint8_t scale) {
        namespace sf = weight::scalar_float;
        return sf::bf16_encode(sf::e4m3(code) * sf::e8m0(scale));
    }
};

// Unit-scale E4M3 rows (kv-fp8-e4m3-unit-v1): code = e4m3 round-to-nearest-even satfinite cast of the value, no scale;
// decode = e4m3 value (exact in BF16). Same 16-byte row padding as Fp8; FAST class, explicit only.
struct Fp8Unit {
    static constexpr bool scaled = false;
    static constexpr const char* identity = "kv-fp8-e4m3-unit-v1";

    unsigned width{};
    STRIX_KV_GROUPED_HD constexpr std::size_t stride() const { return (std::size_t{width} + 15U) & ~std::size_t{15U}; }
    STRIX_KV_GROUPED_HD constexpr std::size_t offset(unsigned slot) const { return stride() * slot; }
    STRIX_KV_GROUPED_HD constexpr std::size_t scale_offset(unsigned) const { return 0U; }
    STRIX_KV_GROUPED_HD static inline std::uint8_t encode(float x) { return weight::scalar_float::e4m3_encode(x); }
    STRIX_KV_GROUPED_HD static inline std::uint16_t decode(std::uint8_t code, std::uint8_t /*scale*/) {
        namespace sf = weight::scalar_float;
        return sf::bf16_encode(sf::e4m3(code));
    }
};

// A block contains row-major K and V for each visit. Each visit uses its own
// offsets into the block, while visits of equal ring geometry share the table.
inline constexpr unsigned page_rows = 128U;
inline constexpr unsigned prefix_page_rows = 16U;
STRIX_KV_GROUPED_HD constexpr unsigned page_rows_for(kv::Form form) {
    return form == kv::Form::nvfp4_g16_paged ? kv::nvfp4_page_rows : page_rows;
}
static_assert(kv::nvfp4_page_rows == prefix_page_rows, "compact NVFP4 pages use the prefix page width");

STRIX_KV_GROUPED_HD constexpr unsigned physical_slot(unsigned position, unsigned ring) {
    if (ring == 0U) return position;
    if ((ring & (ring - 1U)) == 0U) return position & (ring - 1U);
    return position % ring;
}

// A validated prefix of the device block table with affine addresses. A
// discontinuous suffix (or a step without metadata) still uses the directory.
struct PageRun {
    std::uintptr_t base{};
    unsigned stride{};
    unsigned blocks{};
};

struct Pages {
    const std::uintptr_t* blocks{};
    std::size_t key_offset{};
    std::size_t value_offset{};
    PageRun affine{};
    unsigned block_rows = page_rows;

    STRIX_KV_GROUPED_HD constexpr explicit operator bool() const { return blocks != nullptr; }
    STRIX_KV_GROUPED_HD unsigned row_index(unsigned slot) const { return slot & (block_rows - 1U); }
    STRIX_KV_GROUPED_HD std::uint8_t* block(unsigned slot) const {
        const unsigned page = block_rows == prefix_page_rows ? slot / prefix_page_rows : slot / page_rows;
        const auto address = page < affine.blocks ? affine.base + std::uintptr_t{page} * affine.stride : blocks[page];
        return reinterpret_cast<std::uint8_t*>(address);
    }
    STRIX_KV_GROUPED_HD std::uint8_t* row_in_block(std::uint8_t* page, unsigned row, bool value,
                                                  std::size_t stride) const {
        return page + (value ? value_offset : key_offset) + row * stride;
    }
    STRIX_KV_GROUPED_HD std::uint8_t* row(unsigned slot, bool value, std::size_t stride) const {
        return row_in_block(block(slot), row_index(slot), value, stride);
    }
};

// A contiguous per-visit ring ([slot][row_bytes] for K and for V, V after K) as one affine page run: every page of
// the ring is inside `affine`, so Pages::block() computes the address and never reads the directory. `blocks` is a
// non-null marker only (it is never dereferenced). The rows of `row_bytes` must fit the ring's allocation (a compact
// form inside a BF16 ring: Row<F>::bytes() <= heads x dim x 2). Empty Pages when the ring cannot be expressed.
inline Pages contiguous_ring_pages(const void* keys, const void* values, unsigned slots, std::size_t row_bytes) {
    constexpr unsigned block_rows = page_rows;
    const auto k = reinterpret_cast<std::uintptr_t>(keys), v = reinterpret_cast<std::uintptr_t>(values);
    if (keys == nullptr || values == nullptr || v <= k || slots == 0U || row_bytes == 0U ||
        std::size_t{block_rows} * row_bytes > UINT32_MAX)
        return {};
    const unsigned pages = 1U + (slots - 1U) / block_rows;
    return {reinterpret_cast<const std::uintptr_t*>(keys), 0U, static_cast<std::size_t>(v - k),
            {k, static_cast<unsigned>(std::size_t{block_rows} * row_bytes), pages}, block_rows};
}

// True when `pages` is the contiguous ring of `keys` (contiguous_ring_pages): its `blocks` marker is the K ring itself.
// A per-lane directory plane (PagedStepLanes) drops the affine run, so such a ring must not be read through lanes.
inline bool is_contiguous_ring(const Pages& pages, const void* keys) {
    return keys != nullptr && pages.blocks == reinterpret_cast<const std::uintptr_t*>(keys);
}

struct Lane {
    Pages pages;
    unsigned position;
    unsigned write_row{};
    std::uintptr_t write_page{};

    STRIX_KV_GROUPED_HD std::uint8_t* write(unsigned ring, bool value, std::size_t stride) const {
        if (write_page)
            return pages.row_in_block(reinterpret_cast<std::uint8_t*>(write_page), write_row, value, stride);
        return pages.row(physical_slot(position, ring), value, stride);
    }
};

inline constexpr unsigned lane_block_width = 64U;
struct LaneBlock {
    Lane lanes[lane_block_width];
    unsigned first_row;
    unsigned count;

    STRIX_KV_GROUPED_HD const Lane& operator[](unsigned index) const { return lanes[index]; }
};

// One visit's plane offsets bound to the step's device-resident lane table.
struct DeviceLaneBlock {
    const Lane* lanes;
    std::size_t key_offset, value_offset;
    unsigned first_row, count;

    STRIX_KV_GROUPED_HD Lane operator[](unsigned index) const {
        auto lane = lanes[first_row + index];
        lane.pages.key_offset = key_offset;
        lane.pages.value_offset = value_offset;
        return lane;
    }
};

inline LaneBlock lane_block(std::span<const Lane> lanes, unsigned first, unsigned limit = lane_block_width) {
    LaneBlock block{};
    block.first_row = first;
    if (first >= lanes.size()) return block;
    if (limit > lane_block_width) limit = lane_block_width;
    const auto count = lanes.size() - first;
    block.count = count < limit ? static_cast<unsigned>(count) : limit;
    for (unsigned i = 0; i < block.count; ++i) block.lanes[i] = lanes[first + i];
    return block;
}

// Adjacent views of the same cache can share one store only when their
// positions are consecutive and the full visible interval fits in its ring.
inline bool valid_lanes(std::span<const Lane> lanes, unsigned slots, bool wrapped, unsigned window) {
    if (lanes.empty() || lanes.size() > UINT32_MAX || slots == 0U || (wrapped && window == 0U)) return false;
    for (std::size_t first = 0; first < lanes.size();) {
        const auto cache = lanes[first].pages;
        const auto position = lanes[first].position;
        if (!cache || position == UINT32_MAX || (!wrapped && position >= slots)) return false;
        for (std::size_t prior = 0; prior < first; ++prior)
            if (lanes[prior].pages.blocks == cache.blocks) return false;
        auto end = first + 1U;
        while (end < lanes.size() && lanes[end].pages.blocks == cache.blocks) {
            const auto& lane = lanes[end];
            if (lane.position != std::uint64_t{position} + end - first || lane.position == UINT32_MAX ||
                (!wrapped && lane.position >= slots) ||
                lane.pages.key_offset != cache.key_offset || lane.pages.value_offset != cache.value_offset ||
                lane.pages.block_rows != cache.block_rows)
                return false;
            ++end;
        }
        const unsigned prior_rows = wrapped && window > 1U ?
            (position < window - 1U ? position : window - 1U) : 0U;
        if (wrapped && std::uint64_t{prior_rows} + end - first > slots) return false;
        first = end;
    }
    return true;
}

inline constexpr bool supported(kv::Form form) {
    using enum kv::Form;
    return form == bf16 || form == e4m3_e8m0_g32 || form == int8_token ||
           form == int4_g16 || form == nvfp4_g16_row || form == nvfp4_g16_paged;
}

// The paged forms the decode row split reads (attn::DecodeRowSplit tiles): its tile loader decodes every 8-column
// piece of a paged K/V row into the same BF16 shared tile, so a form here adds only its row reader. FP8 is the scaled
// E4M3 row (kv-e4m3-e8m0-g32-token-rows-v1: E8M0 scale per 32 columns, so a piece never straddles two scales); the
// unit-scale E4M3 writer is linear only and never reaches a page. One switch for the predicate and the launch.
template <class Run, class Status>
constexpr Status dispatch_row_split_paged(kv::Form form, Run run, Status unsupported) {
    switch (form) {
        case kv::Form::bf16: return run.template operator()<kv::Form::bf16>();
        case kv::Form::e4m3_e8m0_g32: return run.template operator()<kv::Form::e4m3_e8m0_g32>();
        case kv::Form::nvfp4_g16_paged: return run.template operator()<kv::Form::nvfp4_g16_paged>();
        default: return unsupported;
    }
}

inline constexpr bool row_split_paged_form(kv::Form form) {
    return dispatch_row_split_paged(form, [form]<kv::Form F>() { return F == form; }, false);
}

template <class Run, class Status>
Status dispatch(kv::Form form, Run run, Status unsupported) {
    switch (form) {
        case kv::Form::bf16: return run.template operator()<kv::Form::bf16>();
        case kv::Form::e4m3_e8m0_g32: return run.template operator()<kv::Form::e4m3_e8m0_g32>();
        case kv::Form::int8_token: return run.template operator()<kv::Form::int8_token>();
        case kv::Form::int4_g16: return run.template operator()<kv::Form::int4_g16>();
        case kv::Form::nvfp4_g16_row: return run.template operator()<kv::Form::nvfp4_g16_row>();
        case kv::Form::nvfp4_g16_paged: return run.template operator()<kv::Form::nvfp4_g16_paged>();
        default: return unsupported;
    }
}

inline constexpr std::size_t stride(kv::Form form, unsigned width, unsigned head_dim) {
    if (!supported(form) || head_dim == 0U || width == 0U || width % head_dim != 0U) return 0U;
    const auto bytes = kv::bytes_per_token(form, {width / head_dim, head_dim}) / 2U;
    return static_cast<std::size_t>(form == kv::Form::nvfp4_g16_paged ? bytes : (bytes + 15U) & ~std::uint64_t{15U});
}

template <kv::Form Form>
struct Row {
    static constexpr auto form = Form;
    static constexpr auto block_rows = page_rows_for(Form);
    // Keep the existing FP8 layout: all heads' codes followed by E8M0.
    unsigned heads;
    unsigned dim;
    using Bits = std::uint16_t;

    static constexpr unsigned group = Form == kv::Form::e4m3_e8m0_g32 ? 32U : 16U;

    STRIX_KV_GROUPED_HD constexpr std::size_t codes_per_head() const {
        if constexpr (Form == kv::Form::bf16) return std::size_t{dim} * 2U;
        if constexpr (Form == kv::Form::nvfp4_g16_row || Form == kv::Form::nvfp4_g16_paged ||
                      Form == kv::Form::int4_g16) return dim / 2U;
        return dim;
    }
    STRIX_KV_GROUPED_HD constexpr std::size_t scales_per_head() const {
        if constexpr (Form == kv::Form::bf16) return 0U;
        if constexpr (Form == kv::Form::int8_token) return sizeof(float);
        if constexpr (Form == kv::Form::int4_g16) return dim / group * sizeof(Bits);
        return dim / group;
    }
    STRIX_KV_GROUPED_HD constexpr std::size_t scales_end() const {
        return heads * (codes_per_head() + scales_per_head());
    }
    STRIX_KV_GROUPED_HD constexpr std::size_t outer_offset() const {
        return (scales_end() + 3U) & ~std::size_t{3U};
    }
    STRIX_KV_GROUPED_HD constexpr std::size_t bytes() const {
        const auto n = Form == kv::Form::nvfp4_g16_row ? outer_offset() + heads * sizeof(float) : scales_end();
        if constexpr (Form == kv::Form::nvfp4_g16_paged) return n;
        return (n + 15U) & ~std::size_t{15U};
    }
    STRIX_KV_GROUPED_HD constexpr auto* codes(auto* row, unsigned head) const {
        return row + head * codes_per_head();
    }
    STRIX_KV_GROUPED_HD constexpr auto* scales(auto* row, unsigned head) const {
        return row + heads * codes_per_head() + head * scales_per_head();
    }
    STRIX_KV_GROUPED_HD float* outer(std::uint8_t* row, unsigned head) const {
        if constexpr (Form == kv::Form::nvfp4_g16_row)
            return reinterpret_cast<float*>(row + outer_offset()) + head;
        return nullptr;
    }
    STRIX_KV_GROUPED_FI Bits read(const std::uint8_t* row, unsigned head, unsigned col) const {
        namespace sf = weight::scalar_float;
        const auto* const code = codes(row, head);
        const auto* const scale = scales(row, head);
        if constexpr (Form == kv::Form::bf16) {
            return reinterpret_cast<const Bits*>(code)[col];
        } else if constexpr (Form == kv::Form::e4m3_e8m0_g32) {
            return Fp8::decode(code[col], scale[col / group]);
        } else if constexpr (Form == kv::Form::int8_token) {
            return sf::bf16_encode(static_cast<float>(static_cast<std::int8_t>(code[col])) *
                                   *reinterpret_cast<const float*>(scale));
        } else {
            const unsigned nibble = (code[col / 2U] >> (4U * (col % 2U))) & 15U;
            if constexpr (Form == kv::Form::int4_g16) {
                using I4 = cache_shadow::Int4G16;
                return sf::bf16_encode(I4::decode(I4::widen(nibble),
                    cache_shadow::f16_decode(reinterpret_cast<const Bits*>(scale)[col / group])));
            } else if constexpr (Form == kv::Form::nvfp4_g16_paged) {
                return sf::bf16_encode(sf::e2m1(static_cast<std::uint8_t>(nibble)) * sf::e4m3(scale[col / group]));
            } else {
                const auto outer_scale = reinterpret_cast<const float*>(row + outer_offset())[head];
                // Multiply the code by the block scale first. Combined scales
                // can overflow even when a particular code decodes finitely.
                return sf::bf16_encode((sf::e2m1(static_cast<std::uint8_t>(nibble)) * sf::e4m3(scale[col / group])) * outer_scale);
            }
        }
    }
    // Eight values from an 8-column boundary of a head whose dimension is a
    // multiple of 8. They share one scale group in every compressed form, so
    // the codes load as one aligned word and the scale and outer load and
    // decode once. Each value is the product read() forms, in its order.
    STRIX_KV_GROUPED_FI void read8(const std::uint8_t* row, unsigned head, unsigned col, Bits (&out)[8]) const {
        namespace sf = weight::scalar_float;
        const auto* const code = codes(row, head);
        const auto* const scale = scales(row, head);
        if constexpr (Form == kv::Form::bf16) {
            for (unsigned i = 0; i < 8U; ++i) out[i] = reinterpret_cast<const Bits*>(code)[col + i];
        } else if constexpr (Form == kv::Form::e4m3_e8m0_g32 || Form == kv::Form::int8_token) {
            const auto word = *reinterpret_cast<const std::uint64_t*>(code + col);
            const auto byte = [&](unsigned i) { return static_cast<std::uint8_t>(word >> (8U * i)); };
            if constexpr (Form == kv::Form::e4m3_e8m0_g32) {
                const float s = sf::e8m0(scale[col / group]);
                for (unsigned i = 0; i < 8U; ++i) out[i] = sf::bf16_encode(sf::e4m3(byte(i)) * s);
            } else {
                const float s = *reinterpret_cast<const float*>(scale);
                for (unsigned i = 0; i < 8U; ++i)
                    out[i] = sf::bf16_encode(static_cast<float>(static_cast<std::int8_t>(byte(i))) * s);
            }
        } else {
            const auto word = *reinterpret_cast<const std::uint32_t*>(code + col / 2U);
            const auto nibble = [&](unsigned i) { return static_cast<unsigned>(word >> (4U * i)) & 15U; };
            if constexpr (Form == kv::Form::int4_g16) {
                using I4 = cache_shadow::Int4G16;
                const auto s = cache_shadow::f16_decode(reinterpret_cast<const Bits*>(scale)[col / group]);
                for (unsigned i = 0; i < 8U; ++i) out[i] = sf::bf16_encode(I4::decode(I4::widen(nibble(i)), s));
            } else if constexpr (Form == kv::Form::nvfp4_g16_paged) {
                const float block = nvfp4_group::unpack_scales(scale[col / group]).low;
                for (unsigned i = 0; i < 4U; ++i) {
                    const auto decoded = nvfp4_group::decode_bf16_pair(
                        static_cast<std::uint8_t>(word >> (8U * i)), block);
                    out[2U * i] = static_cast<Bits>(decoded);
                    out[2U * i + 1U] = static_cast<Bits>(decoded >> 16U);
                }
            } else {
                const float block = sf::e4m3(scale[col / group]);
                const float outer_scale = reinterpret_cast<const float*>(row + outer_offset())[head];
                for (unsigned i = 0; i < 8U; ++i)
                    out[i] = sf::bf16_encode((sf::e2m1(static_cast<std::uint8_t>(nibble(i))) * block) * outer_scale);
            }
        }
    }
};

// Decode one 16-byte BF16 load cooperatively with the consumer's existing
// tile shape. CUDA and HIP supply their shared-memory vector types. Pieces on
// an 8-column boundary take the one-word path (read8), others read per value.
template <class Vector, kv::Form F>
STRIX_KV_GROUPED_FI Vector read_piece(Row<F> layout, const std::uint8_t* row, unsigned head, unsigned col) {
    if constexpr (F == kv::Form::bf16) {
        return *reinterpret_cast<const Vector*>(layout.codes(row, head) + 2U * col);
    } else {
        typename Row<F>::Bits values[8]{};
        if (col % 8U == 0U && layout.dim % 8U == 0U) {
            layout.read8(row, head, col, values);
        } else {
            for (unsigned i = 0; i < 8U; ++i) values[i] = layout.read(row, head, col + i);
        }
        const auto pair = [&](unsigned i) { return std::uint32_t{values[i]} | std::uint32_t{values[i + 1U]} << 16U; };
        return Vector{pair(0U), pair(2U), pair(4U), pair(6U)};
    }
}

}  // namespace strix::attn::kv_grouped_rows

#undef STRIX_KV_GROUPED_HD
#undef STRIX_KV_GROUPED_FI
