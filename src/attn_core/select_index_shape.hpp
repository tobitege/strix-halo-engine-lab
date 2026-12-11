#pragma once
// Index geometry (heads x key dim) of the shared selected-key score forms. Each form is compiled for one shape; the
// shapes are kernel decisions of the shared core. A model binds a form by checking its own index shape (models/*.toml
// -> include/strix/model_data/*.hpp) against the member predicate in its engine adapter, and admission and dispatch
// both ask the same predicate at run time. A model whose index shape is not a member stays refused.
// tests/attn_core/flash_tile_schedule_tests.cpp checks every described index shape against the forms.
// Host-only constants (no SDK include): host tests, CUDA and HIP translation units include it.
namespace strix::attn_core::select_index {

struct Shape {
    unsigned heads, dim;
};

constexpr bool same(Shape a, Shape b) { return a.heads == b.heads && a.dim == b.dim; }

// 1/sqrt(n) to binary32 from a double Newton iteration. Every use static_asserts the literal it replaces.
constexpr double sqrt_newton(double x) {
    double r = x > 1.0 ? x : 1.0;
    for (int i = 0; i < 64; ++i) r = 0.5 * (r + x / r);
    return r;
}
constexpr float inverse_sqrt(unsigned n) { return static_cast<float>(1.0 / sqrt_newton(static_cast<double>(n))); }

// ReLU forms (relu_tree, the tiled row/shuffle schedules, the interval screen): 4 heads x 128 (the Qwen exp QSA
// indexer, src/cuda/models/qwen/qwen_qsa.cu, one shape per build).
inline constexpr Shape relu{4U, 128U};
// Weighted forms (weighted_fp4 / bf16 / bf16x3 / fp8): 32 heads x 128. Catalogued launchers; no engine launches them
// on CUDA today.
inline constexpr Shape weighted{32U, 128U};
// Block-max forms (MiniMax MSA index, src/cuda/models/minimax): heads are a runtime value, the key dim is compiled.
inline constexpr unsigned block_max_dim = 128U;

// Every score form reads keys of one compiled dim.
inline constexpr unsigned dim = relu.dim;
static_assert(weighted.dim == dim && block_max_dim == dim, "score forms share one compiled key dim");

static_assert(static_cast<float>(dim) == 128.0F, "operand of the ReLU 1/sqrt(dim) normalisation");

constexpr bool relu_member(unsigned heads, unsigned d) { return same(relu, Shape{heads, d}); }
constexpr bool weighted_member(unsigned heads, unsigned d) { return same(weighted, Shape{heads, d}); }
constexpr bool block_max_member(unsigned d) { return d == block_max_dim; }

} // namespace strix::attn_core::select_index
