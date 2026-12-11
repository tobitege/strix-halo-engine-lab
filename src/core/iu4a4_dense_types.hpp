#pragma once

#include <cstdint>

namespace strix::core::iu4a4_dense {

struct Act {  // codes [in/16][mp/16][16][8] bytes (pack_byte(k, m, mp)); u [in/128][mp]; base [mp]
    std::uint8_t* codes;
    std::uint32_t* u;
    float* base;
    unsigned rows, in;
};

}  // namespace strix::core::iu4a4_dense
