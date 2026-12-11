// The one instantiation of the shared Channel for the tensor-parallel slot gathers (tp_gather_traits.hpp).
#include "tp_gather_hip.hpp"
#include "channel_impl.hip"
#include "../core/ordered_fp.hpp"

namespace strix::xport::tp_gather {
namespace {
struct OrderedAdd {
    __host__ __device__ float operator()(float left, float right) const { return core::ordered_fp::add(left, right); }
};

__global__ void fold_slots(const float* slots, std::size_t stride, std::size_t count, std::uint32_t world, float* out) {
    const auto step = std::size_t(gridDim.x) * blockDim.x;
    for (auto i = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x; i < count; i += step)
        out[i] = dist::fold_rank_order(slots + i, stride, world, OrderedAdd{});
}
}  // namespace

void HipOps::fold(Stream stream, const float* slots, std::size_t stride, std::size_t count, std::uint32_t world, float* out) {
    constexpr unsigned threads = 256U;
    const auto blocks = static_cast<unsigned>(std::min<std::size_t>(1U + (count - 1U) / threads, 65535U));
    hipLaunchKernelGGL(fold_slots, dim3(blocks), dim3(threads), 0U, stream, slots, stride, count, world, out);
    ::strix::hip_check_message(hipGetLastError(), "tp gather: ordered fold launch");
}
}  // namespace strix::xport::tp_gather

template struct strix::xport::ChannelOptions<strix::xport::tp_gather::Traits>;
template class strix::xport::Channel<strix::xport::tp_gather::Traits>;
