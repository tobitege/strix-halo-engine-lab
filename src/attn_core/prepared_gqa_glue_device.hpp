#pragma once

#include "prepared_gqa_glue.hpp"

#include "core/row_transforms.hpp"
#include "ops/norm/norm_device.hpp"

namespace strix::attn_core::glue_detail {

// The clip geometry and the per-distance FMA come from the separate row
// transforms. Both backends keep their own value RMS and cache writer.
template <unsigned Width>
inline constexpr unsigned kClipLanes = device::decode_geometry::head_clip(1U, 1U, Width).threads[0];

// PreparedGqaGlueRedirectArgs: the clipped head goes to the separate output (query_out / relative_out) and the raw
// projection stays; the type selects it at compile time, so the in-place kernels keep their machine code.
template <class Shape, bool Relative, class Args>
__device__ __forceinline__ void clip_projected_head(const Args& a, unsigned row,
    unsigned position, unsigned head, float* reductions, unsigned lane) {
    constexpr auto width = Relative ? Shape::kRelativeWidth : Shape::kHeadWidth;
    constexpr auto threshold = Relative ? Shape::kRelativeClip : Shape::kQkClip;
    const auto scale = a.full ? ops::norm::LogPositionScale{position - row, Shape::kPositionFloor, Shape::kPositionAlpha}
                              : ops::norm::LogPositionScale{};
    auto* const image = Relative ? a.relative_features : a.query;
    auto* const out = [&] {
        if constexpr (requires { a.query_out; })
            return Relative ? a.relative_out : a.query_out;
        else return image;
    }();
    const auto* const gain = Relative ? a.relative_gain : a.query_gain;
    const ops::norm::Bf16HeadClipArgs clip{image, gain, out, 1U, Shape::kQueryHeads, width,
                                           Shape::kAttentionEpsilon, threshold, scale};
    ops::norm::clip_head_lanes<kClipLanes<width>>(clip, head, row, reductions, lane);
}

template <class Shape, bool Check>
__device__ __forceinline__ void round_sink(const PreparedGqaGlueArgs& a, std::size_t line) {
    namespace rt = core::row_transforms;
    if constexpr (Check) rt::CheckedBf16Round{a.sinks, a.failure}(line);
    else rt::Bf16Round{a.sinks}(line);
}

template <class Shape, bool Check, unsigned Columns, class Args>
__device__ __forceinline__ void project_relative_columns(const Args& a, std::size_t line,
                                                        const float* features) {
    constexpr unsigned count = Shape::kRelativeExtent / Columns;
    const core::row_transforms::ShortBf16Projection<Shape::kRelativeWidth, Check, Columns>
        projection{features, a.relative_bias, a.relative_logits, Shape::kRelativeExtent, a.failure};
    for (unsigned column = threadIdx.x; column < count; column += blockDim.x)
        projection(line * count + column);
}

template <class Shape, bool Check, class Args>
__device__ __forceinline__ void project_relative_head(const Args& a, std::size_t line, bool wide) {
    const float* const features = [&] {
        if constexpr (requires { a.relative_out; }) return a.relative_out;
        else return a.relative_features;
    }();
    if constexpr (Shape::kRelativeWidth % 4U == 0U) {
        if (wide) {
            project_relative_columns<Shape, Check, 4U>(a, line, features);
            return;
        }
    }
    project_relative_columns<Shape, Check, 1U>(a, line, features);
}

}  // namespace strix::attn_core::glue_detail

namespace strix::attn_core {

template <class Shape>
bool prepared_gqa_glue_wide(const PreparedGqaGlueArgs& a) {
    if constexpr (Shape::kRelativeWidth % 4U != 0U) return false;
    else {
        using Wide = core::row_transforms::ShortBf16Projection<Shape::kRelativeWidth, false, 4U>;
        return Wide::fits(a.relative_features, a.relative_bias, a.relative_logits, Shape::kRelativeExtent);
    }
}

template <class Shape>
bool prepared_gqa_glue_wide(const PreparedGqaGlueRedirectArgs& a) {
    if constexpr (Shape::kRelativeWidth % 4U != 0U) return false;
    else {
        using Wide = core::row_transforms::ShortBf16Projection<Shape::kRelativeWidth, false, 4U>;
        return Wide::fits(a.relative_out, a.relative_bias, a.relative_logits, Shape::kRelativeExtent);
    }
}

}  // namespace strix::attn_core
