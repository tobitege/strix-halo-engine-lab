#pragma once

#include "low_bit.hpp"
#include "gemma4/kernels/ops.hpp"
#include "gemma4/ref/target.hpp"

#include <map>

namespace strix::gemma4::prefill {

// The original matrix stays resident for decode and for prefill shapes declined by the shared kernels.
class LowBitWeights {
public:
    struct Scratch {
        gpu::Buffer codes, scales, base;
    };

    void prepare(LowBit mode, const HostWeights& weights, gpu::Queue queue);
    void reserve(Scratch& scratch, unsigned rows) const;
    [[nodiscard]] bool uses(LinearView matrix, unsigned rows) const;
    void project(LinearView matrix, const float* input, float* output, unsigned rows,
                 Scratch& scratch, gpu::Queue queue, unsigned* failure) const;
    [[nodiscard]] std::size_t bytes() const { return bytes_; }
    [[nodiscard]] unsigned count() const { return count_; }

private:
    struct Rotated {
        gpu::Buffer codes, steps;
    };
    LowBit mode_ = LowBit::off;
    std::map<const std::uint8_t*, Rotated> rotated_;
    unsigned width_ = 0U, count_ = 0U;
    std::size_t bytes_ = 0U;
};

}  // namespace strix::gemma4::prefill
