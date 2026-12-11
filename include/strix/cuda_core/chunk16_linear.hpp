#pragma once

#include "strix/weight/decoder_format.hpp"
#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>

namespace strix::cuda_core {

// The fixed 32-lane reduction with 16 consecutive products per chunk and
// separate FP32 multiply/add. Logical rows share weight reads only.
using Chunk16Weight = ::strix::weight::DecoderFormat;
struct Chunk16Matrix {
    const std::uint8_t* data;
    std::uint32_t inputs, outputs;
    std::size_t row_bytes;
    Chunk16Weight format;
};

class Chunk16Linear {
public:
    static constexpr std::uint32_t max_rows = 8;

    Chunk16Linear();
    ~Chunk16Linear();
    Chunk16Linear(const Chunk16Linear&) = delete;
    Chunk16Linear& operator=(const Chunk16Linear&) = delete;

    // Immutable matrix bytes must outlive this instance. Upload on first use.
    // Activations and results are host spans in [logical row, column] order.
    void project(Chunk16Matrix, std::uint32_t rows, std::span<const float> input, std::span<float> output);

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace strix::cuda_core
