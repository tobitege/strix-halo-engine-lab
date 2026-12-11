#pragma once

#include "strix/spec/device_accept.hpp"

#include <cuda_runtime.h>

#include <cstdint>

namespace strix::cuda {

// Per-lane window: drafts at drafts[lane * stride], target selections at target[lane * stride] (count + 1),
// counts[lane] drafts. Writes ring[lane * kDeviceAcceptRing + round % kDeviceAcceptRing], next_input[lane]
// (read by the next round's draft input prep) and, when mailbox is not null, the pinned host mailbox[lane].
cudaError_t launch_spec_accept(const std::uint32_t* drafts, const std::uint32_t* target, const std::uint32_t* counts,
                               std::uint32_t stride, const std::uint32_t* stops, std::uint32_t stop_count,
                               std::uint32_t lanes, std::uint32_t round, spec::DeviceAcceptSlot* ring,
                               std::uint32_t* next_input, spec::DeviceAcceptSlot* mailbox, cudaStream_t stream);

}  // namespace strix::cuda
