#pragma once

#include "strix/device/runtime.hpp"
#include "strix/lowprec/integer_projection.hpp"
#include "strix/core/a8g32.hpp"
#include "strix/weight/formats/microscaled.hpp"

#if defined(__HIPCC__)
#include "core/lowprec_hip/gemm_q.hpp"
#include "ops/a8/a8_group_device.hpp"
#else
#include "cuda/core/lowprec/gemm_q.cuh"
#include "cuda/core/dense/a8_helpers.cuh"
#endif

#include "core/dense_row_plan.hpp"

#include <limits>
#include <span>
#include <stdexcept>

namespace strix::core::integer_projection {

namespace lp = lowprec;
namespace gpu = device::native;
namespace packed = weight::microscaled;

inline constexpr unsigned kGroup = lp::kIntegerProjectionGroup;
#if defined(__HIPCC__)
inline constexpr auto success = hipSuccess, invalid = hipErrorInvalidValue;
#else
inline constexpr auto success = cudaSuccess, invalid = cudaErrorInvalidValue;
#endif
using Status = gpu::Status;

struct Image {
    std::uint8_t* codes{};
    float* scales{};
    unsigned columns{};
    lp::Format format = lp::Format::int8;

    __host__ __device__ std::size_t row_bytes() const {
        return format == lp::Format::int4 ? columns / 2U : columns;
    }

    __host__ __device__ lp::OperandView rows(std::size_t first = 0U) const {
        const auto code_stride = row_bytes();
        const auto scale_stride = columns / kGroup;
        return {.data = codes + first * code_stride, .scales = scales + first * scale_stride,
                .row_stride_bytes = code_stride, .scale_row_stride_bytes = scale_stride * sizeof(float),
                .column_stride_bytes = format == lp::Format::int4 ? 0U : 1U};
    }
};

class Storage {
public:
    Storage(std::size_t rows, unsigned columns, lp::Format format)
        : codes_(elements(rows, format == lp::Format::int4 ? columns / 2U : columns)),
          scales_(elements(rows, columns / kGroup)), image_{codes_.data(), scales_.data(), columns, format} {}
    [[nodiscard]] Image view(unsigned columns) const { return {image_.codes, image_.scales, columns, image_.format}; }
    [[nodiscard]] Image view() const { return image_; }

private:
    static std::size_t elements(std::size_t rows, std::size_t pitch) {
        if (pitch == 0U || rows == 0U || rows > std::numeric_limits<std::size_t>::max() / pitch)
            throw std::invalid_argument("invalid integer projection image extent");
        return rows * pitch;
    }

    gpu::Buffer<std::uint8_t> codes_;
    gpu::Buffer<float> scales_;
    Image image_;
};

struct FloatRows {
    const float* data;
    unsigned stride;
    __device__ float get(unsigned row, unsigned column) const { return data[std::size_t{row} * stride + column]; }
};

struct Bf16Rows {
    const std::uint16_t* data;
    std::size_t stride;  // elements, including any resident row pitch
    __device__ float get(unsigned row, unsigned column) const {
        return weight::scalar_float::u2f(std::uint32_t{data[std::size_t{row} * stride + column]} << 16U);
    }
};

template <packed::MatrixFormat Format>
struct MicroscaledRows {
    packed::PackedOperand<Format> source;

    __device__ float get(unsigned row, unsigned column) const {
        const auto at = source.tile16_address(row, column & ~15U);
        constexpr bool nvfp4 = Format == packed::MatrixFormat::nvfp4;
        const auto pair = (column % 16U) / 2U;
        const auto bits = source.decode_pair(at.codes + (nvfp4 ? pair : 2U * pair),
                                              source.decode_scale(*at.scale_code));
        const auto bf16 = (column & 1U) ? bits >> 16U : bits & 0xffffU;
        return weight::scalar_float::u2f(bf16 << 16U);
    }
};

namespace detail {

template <class T>
__device__ T exchange(T value, unsigned delta) {
#if defined(__HIPCC__)
    return __shfl_xor(value, static_cast<int>(delta), static_cast<int>(kGroup));
#else
    return __shfl_xor_sync(0xffffffffU, value, delta, kGroup);
#endif
}

template <bool A4, class Source>
__global__ void prepare_rows(Source source, Image dest, unsigned groups_per_row, std::size_t groups,
                             const unsigned* failure) {
    if (failure && *failure) return;
    const auto group = std::size_t{blockIdx.x} * (blockDim.x / kGroup) + threadIdx.x / kGroup;
    if (group >= groups) return;
    const unsigned lane = threadIdx.x % kGroup;
    const auto row = static_cast<unsigned>(group / groups_per_row);
    const auto column = static_cast<unsigned>(group % groups_per_row) * kGroup + lane;
    const float x = source.get(row, column);
    unsigned bad = !isfinite(x);
    for (unsigned stride = 16U; stride != 0U; stride /= 2U) bad |= exchange(bad, stride);

    float scale = 1.0F;
    int code = 0;
    if (bad) {
        scale = weight::scalar_float::u2f(0x7fc00000U);
    } else if constexpr (!A4) {
#if defined(__HIPCC__)
        const auto q = ops::a8::quantize_group(x);
        code = q.code;
        scale = q.delta;
#else
        std::int32_t sum{};
        code = cuda::core::dense::detail::a8_group(x, scale, sum);
#endif
    } else {
        float maximum = fabsf(x);
        for (unsigned stride = 16U; stride != 0U; stride /= 2U) maximum = fmaxf(maximum, exchange(maximum, stride));
        const bool tiny = maximum > 0.0F && maximum < core::a8g32::tiny_below;
        scale = maximum == 0.0F || tiny ? 1.0F : maximum / 7.0F;
        code = tiny ? 0 : static_cast<int>(fminf(7.0F, fmaxf(-7.0F, rintf(x / scale))));
    }
    if (lane == 0U) dest.scales[group] = scale;
    if constexpr (A4) {
        const auto odd = exchange(code, 1U);
        if (lane % 2U == 0U)
            dest.codes[group * (kGroup / 2U) + lane / 2U] =
                static_cast<std::uint8_t>((static_cast<unsigned>(code) & 15U) | ((static_cast<unsigned>(odd) & 15U) << 4U));
    } else {
        dest.codes[group * kGroup + lane] = static_cast<std::uint8_t>(code);
    }
}

}  // namespace detail

template <class Source>
Status prepare(Source source, Image dest, unsigned rows, gpu::Stream stream, const unsigned* failure = nullptr) {
    const auto groups_per_row = dest.columns / kGroup;
    const auto groups = std::size_t{rows} * groups_per_row;
    constexpr unsigned threads = 256U, groups_per_cta = threads / kGroup;
    const auto blocks = (groups + groups_per_cta - 1U) / groups_per_cta;
    if (blocks == 0U || blocks > 0x7fffffffU || !dest.codes || !dest.scales || dest.columns % kGroup != 0U)
        return invalid;
    const dim3 grid(static_cast<unsigned>(blocks));
    if (dest.format == lp::Format::int4)
        detail::prepare_rows<true><<<grid, threads, 0U, stream>>>(source, dest, groups_per_row, groups, failure);
    else
        detail::prepare_rows<false><<<grid, threads, 0U, stream>>>(source, dest, groups_per_row, groups, failure);
#if defined(__HIPCC__)
    return hipGetLastError();
#else
    return cudaGetLastError();
#endif
}

inline lp::DeviceCaps device_caps() {
#if defined(__HIPCC__)
    const auto& active = strix::hip::arch::detail::current_device_caps();
    return active.rdna3_refusal.empty() ? lp::capabilities(lp::device_for_gfx(active.arch)) : lp::DeviceCaps{};
#else
    lp::DeviceCaps caps{};
    gpu::check(cuda::core::lowprec::gemm_q_device(caps), "read integer projection device");
    return caps;
#endif
}

inline Status project(const lp::Resolution<lp::GemmQContract>& route, const lp::GemmQArgs& args, gpu::Stream stream) {
#if defined(__HIPCC__)
    return lp::hip_backend::launch_gemm_q(route, args, stream);
#else
    return cuda::core::lowprec::gemm_q_enqueue(route, args, stream);
#endif
}


// Independent projections of one activation image. Keep contiguous runs of
// incumbent projections together and reuse the integer operands across hits.
template <class Lookup, class Incumbent, class Round>
Status project_rows(const lp::Resolution<lp::GemmQContract>& route, Image scratch, const float* input,
                    unsigned width, unsigned rows, std::span<const Bf16RowProjection> projections,
                    gpu::Stream stream, Lookup lookup, Incumbent incumbent, Round round) {
    scratch.columns = width;
    bool prepared = false;
    for (std::size_t first = 0; first < projections.size();) {
        const auto& projection = projections[first];
        if (const auto* image = lookup(projection, width)) {
            if (!lp::fits_integer_projection(rows, projection.outputs, width)) return invalid;
            if (!prepared) {
                const auto status = prepare(FloatRows{input, width}, scratch, rows, stream);
                if (status != success) return status;
                prepared = true;
            }
            auto status = project(route, {scratch.rows(), image->rows(), {projection.output},
                                           rows, projection.outputs, width}, stream);
            if (status != success) return status;
            if (projection.round_bf16) {
                status = round(projection.output, std::size_t{rows} * projection.outputs);
                if (status != success) return status;
            }
            ++first;
        } else {
            auto end = first + 1U;
            while (end < projections.size() && !lookup(projections[end], width)) ++end;
            const auto status = incumbent(projections.subspan(first, end - first));
            if (status != success) return status;
            first = end;
        }
    }
    return success;
}

}  // namespace strix::core::integer_projection
