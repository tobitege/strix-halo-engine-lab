#pragma once

#include "prepared_bf16_attention.hpp"
#include "strix/hip/legacy_launch.hpp"
#include "strix/attn/long_context_plan.hpp"

namespace strix::attn_core::dense {

// These launchers consume published BF16 K/V. The cache owner appends and
// publishes rows before launch and keeps the mapping and planes live until
// readers finish. New reduction schedules require device and quality receipts
// before a model can select them.
template <class Base>
struct PreparedBf16Canonical : Base {
    static_assert(Base::kOp == tile::Operand::bf16 && Base::kValueRows &&
                  terms_of<Base>::value == 1U && !DenseRopeKey<Base>);
    static constexpr bool kCanonicalDecode = true;

    __device__ static const std::uint16_t* padding(const typename Base::Args& a) { return a.zero_padding; }
};

template <class Base>
struct PreparedBf16Paged : Base {
    static_assert(Base::kOp == tile::Operand::bf16);

    struct Args : Base::Args {
        attn_split::KvHeadPages pages;
    };

    static constexpr unsigned dim = Base::Shape::dim;

    __host__ __device__ static bool valid(const Args& a) {
        return Base::valid(a) && a.window == 0U && !a.wrapped &&
               a.pages.valid(a.cache_slots, a.kv_heads, dim);
    }

    struct Tile {
        const std::uint16_t* keys;
        const std::uint16_t* values;
        const std::uint16_t* padding;
        unsigned live;

        __device__ const std::uint16_t* key(unsigned row) const {
            return row < live ? keys + row * dim : padding;
        }
        __device__ const std::uint16_t* value(unsigned row) const {
            return row < live ? values + row * dim : padding;
        }
    };

    __device__ static Tile read_kv_tile(const Args& a, unsigned key, unsigned head, unsigned end) {
        // A tile is page-aligned within its page. One lane per wave looks up
        // the physical page; the work-group stages each K/V vector once for
        // all query heads sharing this KV head.
        const unsigned lane = threadIdx.x & 31U;
        const auto id = lane == 0U ? a.pages.page(key) : attn_split::KvHeadPages::invalid_page;
        const auto physical = __shfl(id, 0, 32);
        if (physical == attn_split::KvHeadPages::invalid_page) {
            if (threadIdx.x == 0U) atomicOr(a.failure, 2U);
            return {a.zero_padding, a.zero_padding, a.zero_padding, 0U};
        }
        const auto offset = a.pages.offset(physical, key, head, a.kv_heads, dim);
        return {a.keys + offset, a.values + offset, a.zero_padding,
                min(end - key, attn_split::kLongContextTileKeys)};
    }
};

template <class Base>
struct PreparedBf16FarNear : Base {
    static_assert(DenseProjectedBias<Base> || DenseScoreBias<Base>);
    static constexpr bool kFarNearPrefill = true;

    __host__ __device__ static unsigned bias_extent(const typename Base::Args& a) {
        if constexpr (DenseProjectedBias<Base>) return a.relative_projection.extent;
        else return a.relative_bias.extent;
    }
};

template <class Policy>
requires DenseCanonicalDecode<Policy>
hipError_t launch_prepared_bf16_canonical(const typename Policy::Args& a, hipStream_t stream,
                                          std::span<float> workspace) {
    if (!Policy::valid(a) || a.rows > kKeySplitMaxRows) return hipErrorInvalidValue;
    unsigned splits = 1U;
    for (unsigned row = 0; row < a.rows; ++row) {
        const auto plan = attn_split::decode_split_plan(a.first_position + row, a.window,
                                                       attn_split::kLongContextDecodeShape);
        splits = std::max(splits, plan.splits);
    }
    return launch_prepared_bf16<Policy>(a, stream, workspace, splits);
}

template <class Policy>
requires DenseFarNear<Policy>
hipError_t launch_prepared_bf16_far_near(const typename Policy::Args& a, hipStream_t stream,
                                         std::span<float> workspace, unsigned min_far_keys) {
    constexpr unsigned splits = 2U;
    if (a.window != 0U || !can_launch_prepared_bf16<Policy>(a, workspace.size(), splits)) return hipErrorInvalidValue;
    const unsigned extent = Policy::bias_extent(a);
    if (extent == 0U || min_far_keys == 0U ||
        attn_split::far_near_tiles(a.first_position, a.first_position, extent).cut < min_far_keys) {
        return hipErrorInvalidValue;
    }
    using Shape = typename Policy::Shape;
    const unsigned heads = a.kv_heads * Shape::group;
    const dim3 grid((a.rows + Shape::positions - 1U) / Shape::positions, a.kv_heads);
    // Separate specializations keep the projected-bias LDS and registers out
    // of the long far loop. Both use the same split records and epilogue.
    STRIX_HIP_LAUNCH_GGL(Rdna3Layout, (flash_prefill<Policy, false, true>), grid, dim3(Shape::threads), 0,
                         stream, a, workspace.data(), splits, 0U);
    if (const auto status = hipGetLastError(); status != hipSuccess) return status;
    STRIX_HIP_LAUNCH_GGL(Rdna3Layout, flash_prefill<Policy>, grid, dim3(Shape::threads), 0,
                         stream, a, workspace.data(), splits, 0U);
    if (const auto status = hipGetLastError(); status != hipSuccess) return status;
    STRIX_HIP_LAUNCH_GGL(Rdna3Layout, combine<Policy>, dim3(a.rows, heads), dim3(Shape::dim / 4U), 0, stream,
                         a, static_cast<const float*>(workspace.data()), splits);
    return hipGetLastError();
}

}  // namespace strix::attn_core::dense
