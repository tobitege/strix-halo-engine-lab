#include <cuda_runtime.h>

#include "strix/cuda_core/chunk16_linear.hpp"
#include "strix/weight/formats/ggml_exact.hpp"

#include <limits>
#include <map>
#include <stdexcept>
#include <string>

namespace strix::cuda_core {
namespace {

constexpr unsigned kWarp = 32, kChunk = 16, kWarps = 4;

template <Chunk16Weight Format>
__device__ float coefficient(const std::uint8_t* weight, unsigned column) {
    using namespace weight::ggml_exact;
    if constexpr (Format == Chunk16Weight::f32) {
        const auto* p = weight + 4ULL * column;
        return __uint_as_float(load16(p) | (std::uint32_t(load16(p + 2)) << 16U));
    } else if constexpr (Format == Chunk16Weight::bf16) {
        return __uint_as_float(std::uint32_t(load16(weight + 2ULL * column)) << 16U);
    } else if constexpr (Format == Chunk16Weight::q8_0) {
        return q8_0_value(weight + (column / 32U) * 34ULL, column % 32U);
    } else if constexpr (Format == Chunk16Weight::q4_k) {
        return q4_k_value(weight + (column / 256U) * 144ULL, column % 256U);
    } else {
        return q6_k_value(weight + (column / 256U) * 210ULL, column % 256U);
    }
}

template <Chunk16Weight Format, unsigned Rows>
__global__ void chunk16_project(const std::uint8_t* matrix, std::size_t stride, unsigned inputs, unsigned outputs,
                                const float* x, float* y, unsigned rows) {
    const unsigned output = blockIdx.x * kWarps + threadIdx.x / kWarp;
    if (output >= outputs) return;
    const auto* weights = matrix + std::size_t(output) * stride;
    const unsigned lane = threadIdx.x % kWarp;
    float sums[Rows]{};
    for (std::size_t chunk = kChunk * lane; chunk < inputs; chunk += kChunk * kWarp) {
        for (unsigned e = 0; e < kChunk; ++e) {
            const auto column = chunk + e;
            const bool live = column < inputs;
            const float w = live ? coefficient<Format>(weights, static_cast<unsigned>(column)) : 0.0F;
            #pragma unroll
            for (unsigned row = 0; row < Rows; ++row) {
                if (row < rows) {
                    const float product = live ? __fmul_rn(w, x[std::size_t(row) * inputs + column]) : 0.0F;
                    sums[row] = __fadd_rn(sums[row], product);
                }
            }
        }
    }
    #pragma unroll
    for (unsigned row = 0; row < Rows; ++row) {
        if (row < rows) {
            auto sum = sums[row];
            for (unsigned distance = 16; distance; distance >>= 1U)
                sum = __fadd_rn(sum, __shfl_down_sync(0xffffffffU, sum, distance));
            if (lane == 0) y[std::size_t(row) * outputs + output] = sum;
        }
    }
}

template <Chunk16Weight Format>
void launch(const Chunk16Matrix& matrix, const void* weights, const void* x, void* y, unsigned rows) {
    const auto blocks = (matrix.outputs - 1U) / kWarps + 1U;
    if (rows == 1U) {
        chunk16_project<Format, 1><<<blocks, kWarps * kWarp>>>(
            static_cast<const std::uint8_t*>(weights), matrix.row_bytes, matrix.inputs, matrix.outputs,
            static_cast<const float*>(x), static_cast<float*>(y), rows);
    } else {
        chunk16_project<Format, Chunk16Linear::max_rows><<<blocks, kWarps * kWarp>>>(
            static_cast<const std::uint8_t*>(weights), matrix.row_bytes, matrix.inputs, matrix.outputs,
            static_cast<const float*>(x), static_cast<float*>(y), rows);
    }
}

void check(cudaError_t result) {
    if (result != cudaSuccess)
        throw std::runtime_error(std::string("CUDA chunk16 projection: ") + cudaGetErrorString(result));
}

struct Free {
    void operator()(void* ptr) const noexcept { (void)cudaFree(ptr); }
};
struct Allocation {
    std::unique_ptr<void, Free> device;
    std::size_t bytes = 0;

    void reserve(std::size_t needed) {
        if (bytes >= needed) return;
        void* ptr = nullptr;
        check(cudaMalloc(&ptr, needed));
        device.reset(ptr);
        bytes = needed;
    }
};

std::size_t row_bytes(Chunk16Weight format, std::uint32_t inputs) {
    switch (format) {
    case Chunk16Weight::f32: return std::size_t(inputs) * 4U;
    case Chunk16Weight::bf16: return std::size_t(inputs) * 2U;
    case Chunk16Weight::q8_0: return inputs % 32U == 0 ? std::size_t(inputs / 32U) * 34U : 0U;
    case Chunk16Weight::q4_k: return inputs % 256U == 0 ? std::size_t(inputs / 256U) * 144U : 0U;
    case Chunk16Weight::q6_k: return inputs % 256U == 0 ? std::size_t(inputs / 256U) * 210U : 0U;
        default: break;
    }
    return 0U;
}

} // namespace

struct Chunk16Linear::Impl {
    std::map<const std::uint8_t*, Allocation> weights;
    Allocation input, output;
};

Chunk16Linear::Chunk16Linear() : impl_(std::make_unique<Impl>()) {}
Chunk16Linear::~Chunk16Linear() = default;

void Chunk16Linear::project(Chunk16Matrix matrix, std::uint32_t rows, std::span<const float> input,
                            std::span<float> output) {
    const auto min_stride = row_bytes(matrix.format, matrix.inputs);
    if (!matrix.data || min_stride == 0U || matrix.row_bytes < min_stride || matrix.outputs == 0U ||
        rows == 0U || rows > max_rows || input.size() != std::size_t(rows) * matrix.inputs ||
        output.size() != std::size_t(rows) * matrix.outputs ||
        matrix.row_bytes > std::numeric_limits<std::size_t>::max() / matrix.outputs)
        throw std::invalid_argument("invalid CUDA chunk16 projection geometry");

    const auto weight_bytes = matrix.row_bytes * matrix.outputs;
    auto& resident = impl_->weights[matrix.data];
    if (resident.bytes < weight_bytes) {
        Allocation uploaded;
        uploaded.reserve(weight_bytes);
        check(cudaMemcpy(uploaded.device.get(), matrix.data, weight_bytes, cudaMemcpyHostToDevice));
        resident = std::move(uploaded);
    }
    auto& x = impl_->input;
    auto& y = impl_->output;
    x.reserve(input.size_bytes());
    y.reserve(output.size_bytes());
    check(cudaMemcpy(x.device.get(), input.data(), input.size_bytes(), cudaMemcpyHostToDevice));

    using Format = Chunk16Weight;
    switch (matrix.format) {
    case Format::f32: launch<Format::f32>(matrix, resident.device.get(), x.device.get(), y.device.get(), rows); break;
    case Format::bf16: launch<Format::bf16>(matrix, resident.device.get(), x.device.get(), y.device.get(), rows); break;
    case Format::q8_0: launch<Format::q8_0>(matrix, resident.device.get(), x.device.get(), y.device.get(), rows); break;
    case Format::q4_k: launch<Format::q4_k>(matrix, resident.device.get(), x.device.get(), y.device.get(), rows); break;
    case Format::q6_k: launch<Format::q6_k>(matrix, resident.device.get(), x.device.get(), y.device.get(), rows); break;
        default: break;
    }
    check(cudaGetLastError());
    check(cudaMemcpy(output.data(), y.device.get(), output.size_bytes(), cudaMemcpyDeviceToHost));
}

} // namespace strix::cuda_core
