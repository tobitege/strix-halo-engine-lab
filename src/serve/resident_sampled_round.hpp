#pragma once

#include "serve/speculative_round.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <span>

namespace strix::serve {

// Publish the realized proposal IDs with the target's completion event.
// Slots may have only an anchor or a shortened prefix after a draft failure.
struct CopyResidentSampleInputs {
    const exec::CohortTableRow* table;
    std::uint32_t* tokens;

    __device__ void operator()(std::size_t row) const { tokens[row] = table[row].token; }
};

class ResidentSampleInputReply {
public:
    explicit ResidentSampleInputReply(unsigned capacity) : tokens_(capacity) {}

    void enqueue(const exec::CohortTableRow* table, std::size_t rows, device::native::Stream stream) {
        device::native::check(core::pointwise::elements(rows, CopyResidentSampleInputs{table, tokens_.device()}, stream),
                              "publish sampled resident input IDs");
    }

    void read(std::span<std::uint32_t> tokens) const {
        std::ranges::copy(tokens_.host().first(tokens.size()), tokens.begin());
    }

private:
    SpeculativeRoundHostBuffer<std::uint32_t> tokens_;
};

}  // namespace strix::serve
