#pragma once

#include "attn_core/prepared_gqa_glue.hpp"
#include "core/short_convolution.hpp"
#include "strix/attn/head_shapes.hpp"
#include "strix/device/decode_geometry.hpp"

#include <cmath>

#if defined(__CUDACC__)
#include <cuda_runtime_api.h>
#endif

namespace strix::cuda_core {

struct PreparedKvConvOperand {
    const float* input;
    const float* static_weights;
    const float* dynamic_weights;
    float* history;
    float* output;
};

struct PreparedKvConvolution {
    core::ShortConvolution plan;
    PreparedKvConvOperand keys;
    PreparedKvConvOperand values;
    attn_core::PreparedKvDestination destination;
    const std::uint32_t* device_position;
    unsigned position;
    unsigned heads;
    float epsilon;
    float key_clip;
    bool ordered_operands = true;
};

// The prepared-path users' width (strix/attn/head_shapes.hpp), shared with the prepared flash reader and split.
inline constexpr unsigned kPreparedKvHeadWidth = ::strix::attn::head_shapes::kPreparedHeadDim;

[[nodiscard]] inline device::LaunchGeometry prepared_kv_convolution_geometry(unsigned heads) {
    return device::decode_geometry::row_groups(heads, 2U);
}

[[nodiscard]] inline bool prepared_kv_convolution_admits(const PreparedKvConvolution& a) {
    const auto valid_operand = [&](const PreparedKvConvOperand& operand) {
        return operand.input && operand.static_weights && operand.history && operand.output &&
               (operand.dynamic_weights != nullptr) == (a.plan.dynamic_groups != 0U);
    };
    return a.heads != 0U && a.heads <= 65535U && a.plan.channels == std::size_t{a.heads} * kPreparedKvHeadWidth &&
           (a.plan.dynamic_groups == 0U || a.plan.dynamic_groups == a.heads) &&
           a.destination.admits(a.position) && core::valid_short_convolution_plan(a.plan) &&
           valid_operand(a.keys) && valid_operand(a.values) &&
           a.epsilon > 0.0F && std::isfinite(a.epsilon) && a.key_clip > 0.0F && std::isfinite(a.key_clip);
}

template <class Shape>
[[nodiscard]] PreparedKvConvolution bind_prepared_kv_convolution(const attn_core::PreparedGqaGlueArgs& a,
                                                                  bool ordered_operands = true) {
    static_assert(Shape::kHeadWidth == kPreparedKvHeadWidth);
    return {{Shape::kKvWidth, Shape::kConvTaps, a.full ? Shape::kKvHeads : 0U, 1.0F,
             a.full ? Shape::kFullConvDivisor : Shape::kLocalConvDivisor},
            {a.raw_keys, a.key_convolution, a.dynamic_keys, a.key_history, a.key},
            {a.raw_values, a.value_convolution, a.dynamic_values, a.value_history, a.value},
            a.kv, a.device_position, a.position, Shape::kKvHeads, a.value_rms_epsilon, Shape::kQkClip, ordered_operands};
}

#if defined(__CUDACC__)
[[nodiscard]] cudaError_t enqueue_prepared_kv_convolution(const PreparedKvConvolution& a, cudaStream_t stream);
#endif

}  // namespace strix::cuda_core
