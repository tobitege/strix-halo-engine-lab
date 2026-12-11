#pragma once

#include <cstdint>

namespace strix::core {

// Non-owning execution scratch view; its backend context owns the allocations.
struct DenseWideScratch {
    std::int8_t* codes = nullptr;
    float *deltas = nullptr, *g = nullptr, *u = nullptr;
};

}  // namespace strix::core
