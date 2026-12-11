#pragma once
// Host + device schedule of detail::tree128_w0_cols (glm_tree.hpp): which sum a 32-lane group reduces at step j.
// Kept free of HIP headers so the host test (tests/glm_tree_cols_cpu_tests.cpp) checks the same mapping the kernel uses.

namespace strix::glm::detail {

// Sum reduced by 32-lane group g (0..3) at step j (0 .. nc / 4 - 1) when nc sums share 128 participants.
constexpr unsigned tree128_cols_sum(unsigned g, unsigned j, unsigned nc) { return g * (nc / 4U) + j; }

}  // namespace strix::glm::detail
