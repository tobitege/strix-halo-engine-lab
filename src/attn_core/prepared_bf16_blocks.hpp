#pragma once

#include "strix/hip/legacy_launch.hpp"
#include "prepared_bf16_attention.hpp"

namespace strix::attn_core::dense {

template <class Policy>
__host__ __device__ PreparedBf16Args bind_prepared_block(PreparedBf16Args image, unsigned index,
                                                        const attn::lanes::PreparedBf16Lane& lane) {
    const auto stride = std::size_t{image.rows} * image.kv_heads * Policy::Shape::group * Policy::Shape::dim;
    image.queries += index * stride;
    image.output += index * stride;
    image.keys = lane.keys;
    image.values = lane.values;
    image.first_position = lane.first_position;
    image.cache_slots = lane.cache_slots;
    image.wrapped = lane.wrapped != 0U;
    return image;
}

template <class Policy, bool Indirect>
__global__ __launch_bounds__(Policy::Shape::threads) __attribute__((amdgpu_waves_per_eu(waves_per_eu<Policy>())))
void flash_prepared_blocks(PreparedBf16Args image, attn::lanes::BlockLaneBlock block, unsigned tiles,
                           attn::lanes::DeviceLanePositions positions, attn::lanes::DeviceLaneCaches caches) {
    const auto lane = blockIdx.x / tiles;
    const auto index = block.first_row + lane;
    auto args = bind_prepared_block<Policy>(image, index, Indirect ? caches.resolve(index) : block.lane[lane]);
    args.first_position = positions.resolve(index, args.first_position);
    flash_body<Policy>(args, nullptr, 1U, 0U, blockIdx.x % tiles);
}

// Unsplit, bidirectional blocks. The caller enqueues K/V stores first.
// Grid x includes the lane and its original row tile. Grid y remains the
// KV head, and grid z keeps the single-split body unchanged.
template <class Policy>
hipError_t launch_prepared_bf16_blocks(PreparedBf16Args image, std::span<const attn::lanes::PreparedBf16Lane> lanes,
                                       hipStream_t stream, attn::lanes::DeviceLanePositions positions = {},
                                       attn::lanes::DeviceLaneCaches caches = {}) {
    static_assert(requires { Policy::key_range(image); });
    if (lanes.empty() || !image.queries || !image.output || image.rows == 0U || lanes.size() > UINT_MAX / image.rows ||
        image.relative_bias.logits || image.sinks.logits) return hipErrorInvalidValue;
    for (unsigned i = 0; i < lanes.size(); ++i) {
        if (!Policy::valid(bind_prepared_block<Policy>(image, i, lanes[i]))) return hipErrorInvalidValue;
    }
    constexpr auto per_block = positions_per_block<Policy>();
    const unsigned tiles = (image.rows + per_block - 1U) / per_block;
    constexpr auto band = attn::lanes::kMaxPreparedBf16BlockLanes;  // the block family's lane band
    const auto launches = attn::lanes::launch_count(lanes.size(), band);
    for (unsigned i = 0; i < launches; ++i) {
        const auto block = attn::lanes::make_block<band>(lanes, i);
        const auto grid = dim3(tiles * block.count, image.kv_heads);
        const auto threads = dim3(Policy::Shape::threads);
        if (caches.directory) {
            STRIX_HIP_LAUNCH_GGL(Rdna3Layout, (flash_prepared_blocks<Policy, true>), grid,
                                 threads, 0, stream, image, block, tiles, positions, caches);
        } else {
            STRIX_HIP_LAUNCH_GGL(Rdna3Layout, (flash_prepared_blocks<Policy, false>), grid,
                                 threads, 0, stream, image, block, tiles, positions, caches);
        }
        if (const auto status = hipGetLastError(); status != hipSuccess) return status;
    }
    return hipSuccess;
}

}  // namespace strix::attn_core::dense
