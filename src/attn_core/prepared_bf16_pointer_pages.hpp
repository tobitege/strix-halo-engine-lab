#pragma once
// Prepared BF16 attention over a pointer-paged cache: every page is a separate allocation, the caller's table holds one
// pointer per page of BlockRows positions, and the K and V planes sit at element offsets inside a page
// ([page row][kv head][dim] rows, row stride kv_heads * dim). The dense flash body, the mask, the score order and the
// combine are the Base policy's (PreparedBf16Policy); only the key and value row addresses change. Masked positions
// read the zero padding row as Base does.
// Home: shared (attn_core). Engines that page their decode cache this way bind it as a policy, not a kernel copy.

#include "prepared_bf16_attention.hpp"
#include "strix/attn/decode_kv.hpp"

namespace strix::attn_core::dense {

struct PreparedBf16PointerPagedArgs : PreparedBf16Args {
    const std::uint16_t* const* blocks;  // [page] -> page base, BlockRows positions per page
    std::size_t key_plane;               // element offset of the K plane inside a page
    std::size_t value_plane;             // element offset of the V plane inside a page
};

template <class Base, unsigned BlockRows>
struct PreparedBf16PointerPagedPolicy : Base {
    static_assert(BlockRows > 0U && (BlockRows & (BlockRows - 1U)) == 0U);
    using Args = PreparedBf16PointerPagedArgs;
    static constexpr unsigned kBlockRows = BlockRows;

    __host__ __device__ static bool valid(const Args& a) {
        return a.blocks && !a.wrapped && Base::valid_geometry(a);
    }

    __device__ static const std::uint16_t* key(const Args& a, unsigned pos, unsigned head) {
        return page_row(a, a.key_plane, pos, head);
    }
    __device__ static const std::uint16_t* value(const Args& a, unsigned pos, unsigned head) {
        return page_row(a, a.value_plane, pos, head);
    }

private:
    __device__ static const std::uint16_t* page_row(const Args& a, std::size_t plane, unsigned pos, unsigned head) {
        if (pos < mask::window_lo(a.first_position, a.window) || pos >= a.first_position + a.rows)
            return a.zero_padding;
        constexpr unsigned dim = Base::Shape::dim;
        return attn::decode_kv::pointer_page_row<BlockRows>(a.blocks, plane, pos, std::size_t(a.kv_heads) * dim) +
               std::size_t(head) * dim;
    }
};

// Decode lanes over one pointer-paged sequence (launch_prepared_lane_attention): lane `row` is position
// base.first_position + row of the window, every lane continues the previous one (the packed decode kernel tiles them),
// and binds the policy's arguments with the page table. The host position form of PreparedSequenceLaneTable.
struct PreparedPointerPagedLaneTable {
    const std::uint16_t* const* blocks;
    std::size_t key_plane, value_plane;

    __device__ bool continues_window(unsigned) const { return true; }

    template <class Policy>
    __device__ typename Policy::Args bind(const PreparedBf16Args& base, unsigned row) const {
        using Shape = typename Policy::Shape;
        const auto a = prepared_bf16_lane_args(base,
            {nullptr, nullptr, base.first_position + row, base.cache_slots, base.wrapped ? 1U : 0U},
            row, base.kv_heads * Shape::group, Shape::dim);
        return {a, blocks, key_plane, value_plane};
    }
};

}  // namespace strix::attn_core::dense
