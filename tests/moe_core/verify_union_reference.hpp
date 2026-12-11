#pragma once

#include "moe_core/microscaled_r1.hpp"

namespace strix::test {

// Keep every serial launch's BF16 activations for comparison with the union's row-major snapshot.
template <unsigned TopK>
constexpr moe_core::microscaled_r1::Args verify_reference_row(const moe_core::microscaled_r1::Args& batch,
                                                             unsigned row) {
    namespace r1 = moe_core::microscaled_r1;
    auto args = r1::rows_chunk<TopK>(batch, row);
    args.activation += r1::row_offsets<TopK>(row, batch.hidden, batch.intermediate).activation;
    return args;
}

} // namespace strix::test
