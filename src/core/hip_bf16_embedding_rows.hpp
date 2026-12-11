#pragma once

#include "strix/ggml_dequant.hpp"
#include "strix/hip_embedding_launcher.hpp"
#include "strix/numeric/bf16_bits.hpp"

#if defined(__HIPCC__)
#include <hip/hip_runtime.h>
#include "strix/exec/step_lanes.hpp"
#endif

#include <cstdint>
#include <span>
#include <stdexcept>
#include <type_traits>

namespace strix::core {

// The shared gather validates host token IDs before enqueueing any row.
inline void enqueue_hip_bf16_embedding_rows(std::span<const std::uint16_t> table, unsigned vocabulary,
                                            unsigned width, std::span<const std::uint32_t> ids,
                                            std::span<float> output, void* stream) {
    if (width == 0 || table.size() / width != vocabulary || table.size() % width != 0 ||
        ids.size() > output.size() / width) {
        throw std::invalid_argument("HIP BF16 embedding rows: invalid buffer sizes");
    }
    constexpr auto ggml_bf16 = static_cast<std::uint32_t>(ggml_dequant::Type::bf16);
    launch_hip_embedding_rows({table.data(), ggml_bf16, width, vocabulary},
                              HipActivationStorage::fp32, ids, output.data(), width, stream);
}

inline void enqueue_hip_bf16_embedding_device_row(std::span<const std::uint16_t> table, unsigned vocabulary,
                                                  unsigned width, const std::uint32_t* id,
                                                  std::span<float> output, void* stream) {
    if (width == 0 || table.size() / width != vocabulary || table.size() % width != 0 || output.size() < width)
        throw std::invalid_argument("HIP BF16 embedding device row: invalid buffer sizes");
    constexpr auto ggml_bf16 = static_cast<std::uint32_t>(ggml_dequant::Type::bf16);
    launch_hip_embedding_device_row({table.data(), ggml_bf16, width, vocabulary},
                                    HipActivationStorage::fp32, id, output.data(), stream);
}

#if defined(__HIPCC__)
// Device-resident IDs, one block per (column tile, row), with optional replication
// across residual streams. The caller has already admitted the IDs.
template <unsigned Width, unsigned Streams>
static __global__ void bf16_embedding_device_rows_kernel(const std::uint16_t* table, const std::uint32_t* ids, float* out) {
    const unsigned r = blockIdx.y, d = blockIdx.x * 256 + threadIdx.x;
    if (d >= Width) return;
    const float value = numeric::bf16_bits::bf16_to_float(table[static_cast<std::size_t>(ids[r]) * Width + d]);
    for (unsigned c = 0; c < Streams; ++c) out[(static_cast<std::size_t>(r) * Streams + c) * Width + d] = value;
}

template <unsigned Width>
hipError_t enqueue_hip_bf16_embedding_device_rows(const std::uint16_t* table, const std::uint32_t* ids,
                                                 float* output, unsigned rows, hipStream_t stream) {
    bf16_embedding_device_rows_kernel<Width, 1U><<<dim3((Width + 255U) / 256U, rows), dim3(256U), 0, stream>>>(
        table, ids, output);
    return hipGetLastError();
}

template <unsigned Width, class Input>
static __global__ void bf16_embedding_step_kernel(const std::uint16_t* table, const Input* input, float* out) {
    const unsigned row = blockIdx.y, column = blockIdx.x * 256U + threadIdx.x;
    if (column >= Width) return;
    const auto token = [&] {
        if constexpr (std::is_same_v<Input, exec::StepBlock>) return input->row[row].token;
        else return input[row].token;
    }();
    out[std::size_t{row} * Width + column] = numeric::bf16_bits::bf16_to_float(table[std::size_t{token} * Width + column]);
}

template <unsigned Width, class Input>
hipError_t enqueue_hip_bf16_embedding_step(const std::uint16_t* table, const Input* input,
                                          float* output, unsigned rows, hipStream_t stream) {
    bf16_embedding_step_kernel<Width, Input><<<dim3((Width + 255U) / 256U, rows), dim3(256U), 0, stream>>>(table, input, output);
    return hipGetLastError();
}

// Row fills of the embedding gathers above as a norm prologue (ops::norm::enqueue_rms_bf16_rows_prologue): row r's
// values are the same widened BF16 table words; thread t stores the columns t + k blockDim.x. Device: the device token
// word with device_token_embedding_kernel's out-of-vocabulary row-0 rule. Step: bf16_embedding_step_kernel's token.
struct Bf16EmbeddingDeviceRowFill {
    const std::uint16_t* table;
    const std::uint32_t* id;
    unsigned vocabulary;
    __device__ void operator()(unsigned, float* y, unsigned width) const {
        const auto token = *id < vocabulary ? *id : 0U;
        for (unsigned c = threadIdx.x; c < width; c += blockDim.x)
            y[c] = numeric::bf16_bits::bf16_to_float(table[std::size_t{token} * width + c]);
    }
};
template <class Input>
struct Bf16EmbeddingStepFill {
    const std::uint16_t* table;
    const Input* input;
    __device__ void operator()(unsigned row, float* y, unsigned width) const {
        const auto token = [&] {
            if constexpr (std::is_same_v<Input, exec::StepBlock>) return input->row[row].token;
            else return input[row].token;
        }();
        for (unsigned c = threadIdx.x; c < width; c += blockDim.x)
            y[c] = numeric::bf16_bits::bf16_to_float(table[std::size_t{token} * width + c]);
    }
};
#endif

}  // namespace strix::core
