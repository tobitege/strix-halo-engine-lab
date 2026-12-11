#pragma once

#include "grouped_policy.hpp"

namespace strix::moe_core {

// One 128-assignment CSR run with live M16 fragments. A and B each have 128
// skewed K64 rows, so stage storage consumes the entire 32 KiB LDS budget.
// The backend reads the existing CSR row/slot metadata directly for this form.
struct GroupedF16Skew128 {
    static constexpr unsigned rows = 128U, columns = 128U, k = 64U;
    static constexpr unsigned lds_bytes = (rows + columns) * k * 2U;
    using Ring = GroupedLdsRing<GroupedPrefillPolicy<true>, k + 8U>;
    static_assert(Ring::pitch == k);

    static constexpr bool admits(unsigned batch, unsigned hidden, unsigned intermediate) {
        return batch == rows && hidden != 0U && hidden % columns == 0U &&
            intermediate != 0U && intermediate % columns == 0U;
    }
};

} // namespace strix::moe_core
