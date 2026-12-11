#include "strix/cuda/spec_accept.cuh"

namespace strix::cuda {
namespace {

// One warp per lane. Row r is kept while drafts[r] == target[r] and target[r] is not a stop; the first row
// failing either test ends the prefix (same contract as spec::device_accept_prefix).
__global__ void __launch_bounds__(32) spec_accept_kernel(const std::uint32_t* __restrict__ drafts,
                                                         const std::uint32_t* __restrict__ target,
                                                         const std::uint32_t* __restrict__ counts, std::uint32_t stride,
                                                         const std::uint32_t* __restrict__ stops,
                                                         std::uint32_t stop_count, std::uint32_t round,
                                                         spec::DeviceAcceptSlot* __restrict__ ring,
                                                         std::uint32_t* __restrict__ next_input,
                                                         spec::DeviceAcceptSlot* mailbox) {
    const std::uint32_t lane = blockIdx.x;
    const std::uint32_t t = threadIdx.x;
    const std::uint32_t count = counts[lane];
    const std::uint32_t* d = drafts + static_cast<std::size_t>(lane) * stride;
    const std::uint32_t* g = target + static_cast<std::size_t>(lane) * stride;
    std::uint32_t accepted = count;
    for (std::uint32_t base = 0U; base < count; base += 32U) {
        const std::uint32_t row = base + t;
        bool ends = false;
        if (row < count) {
            const std::uint32_t sel = g[row];
            ends = d[row] != sel;
            for (std::uint32_t s = 0U; s < stop_count && !ends; ++s) ends = sel == stops[s];
        }
        const unsigned mask = __ballot_sync(0xffffffffU, ends);
        if (mask != 0U) {
            accepted = base + static_cast<std::uint32_t>(__ffs(static_cast<int>(mask)) - 1);
            break;
        }
    }
    if (t != 0U) return;
    spec::DeviceAcceptSlot slot;
    slot.accepted = accepted;
    slot.bonus = g[accepted];
    slot.next_input = slot.bonus;
    slot.round = round;
    ring[static_cast<std::size_t>(lane) * spec::kDeviceAcceptRing + round % spec::kDeviceAcceptRing] = slot;
    next_input[lane] = slot.next_input;
    if (mailbox) {
        spec::DeviceAcceptSlot* out = mailbox + lane;
        out->accepted = slot.accepted;
        out->bonus = slot.bonus;
        out->next_input = slot.next_input;
        __threadfence_system();
        *reinterpret_cast<volatile std::uint32_t*>(&out->round) = round;
    }
}

}  // namespace

cudaError_t launch_spec_accept(const std::uint32_t* drafts, const std::uint32_t* target, const std::uint32_t* counts,
                               std::uint32_t stride, const std::uint32_t* stops, std::uint32_t stop_count,
                               std::uint32_t lanes, std::uint32_t round, spec::DeviceAcceptSlot* ring,
                               std::uint32_t* next_input, spec::DeviceAcceptSlot* mailbox, cudaStream_t stream) {
    if (lanes == 0U) return cudaSuccess;
    if (!drafts || !target || !counts || !ring || !next_input || (stop_count != 0U && !stops) || round == 0U)
        return cudaErrorInvalidValue;
    spec_accept_kernel<<<lanes, 32, 0, stream>>>(drafts, target, counts, stride, stops, stop_count, round, ring,
                                                 next_input, mailbox);
    return cudaGetLastError();
}

}  // namespace strix::cuda
