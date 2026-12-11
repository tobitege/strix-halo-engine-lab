#include "q8_a8_packed.cuh"

#include "strix/core/rows_plan.hpp"
#include "strix/cuda_core/dense.hpp"
#include "strix/cuda_core/norms.hpp"
#include "strix/weight/registry.hpp"

#include <limits>

namespace strix::cuda_core {

cudaError_t enqueue_rms_bf16_q8_a8_decode(const float* input, const std::uint16_t* gain, float* normalized,
                                          float epsilon, const core::rows::A8WriteView& activation,
                                          std::span<const Q8A8DecodeProjection> projections,
                                          weight::Exactness admission, cudaStream_t stream) {
    namespace packed = ::strix::cuda::core::dense;
    const auto width = activation.width;
    const std::size_t weight_pitch = std::size_t{width / core::rows::kBlockIn} * 34U;
    if (projections.empty() || projections.size() > core::rows::kMaxJobs || weight_pitch % 16U != 0U ||
        reinterpret_cast<std::uintptr_t>(activation.codes) % 16U != 0U)
        return cudaErrorInvalidValue;
    try {
        core::rows::validate_a8_consumer(activation.read(), activation.rows, width, weight::kQ8WeightStorage, admission);
    } catch (const std::invalid_argument&) {
        return cudaErrorInvalidValue;
    }
    for (const auto& [weight, output] : projections) {
        if (weight.format != WeightFormat::q8_0 || weight.in != width || weight.out == 0U ||
            weight.out > std::numeric_limits<std::uint32_t>::max() - 8U ||
            !weight.data || reinterpret_cast<std::uintptr_t>(weight.data) % 16U != 0U ||
            !output || reinterpret_cast<std::uintptr_t>(output) % alignof(float) != 0U)
            return cudaErrorInvalidValue;
    }

    const GroupedView view{activation.rows, 1U, width};
    const auto produced = rmsnorm_bf16_a8(input, view, gain, normalized, view, epsilon, activation, stream);
    if (produced != cudaSuccess) return produced;
    for (const auto& [weight, output] : projections) {
        const auto status = packed::launch_packed_q8_a8(
            {static_cast<const std::uint8_t*>(weight.data), weight_pitch, 0U, weight.out, weight.out, 0U, width,
             activation.codes, activation.deltas, activation.rows, activation.stride, output, weight.out, false},
            stream);
        if (status != cudaSuccess) return status;
    }
    return cudaSuccess;
}

}  // namespace strix::cuda_core
