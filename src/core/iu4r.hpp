#pragma once
// Contract iu4r-h256-v1: rotated IU4 g64 weights (backend-neutral rule; host reference here, device bodies live in
// the backend's shared home and must reproduce rotate256 below operation for operation).
//
//   y = W x = (W R^T)(R x),  R = (1/16) H256 D, block diagonal over consecutive blocks of 256 inputs.
//   D = diag(s_0 .. s_255), s_j = -1 when bit j of kSignWords is set (word j / 32, bit j % 32), else +1.
//   H256 = Sylvester Hadamard in natural order, applied as the unnormalised butterfly with ascending strides
//   1, 2, 4, ..., 128: for every pair (i, i + s) with (i & s) == 0, (a, b) -> (a + b, a - b) in FP32.
//   The scale 1/16 is a power of two (exact), applied after the last stride.
// R is orthogonal (R^T R = I), so the product is unchanged up to rounding. Row c of W R^T is R w_c, i.e. the weight
// rows and the activation rows take the same transform. A rotated copy holds IU4 g64 codes and FP16 scales of
// W' = W R^T (core/iu4_onfly.hpp layout); any quantiser may choose them (RTN, or the error-compensated rule of
// core/iu4_gptq.hpp with the Hessian of the rotated inputs, H' = R H R^T, i.e. LDLQ in the rotated basis). The
// consumer rotates every 256-block of its input once before the unchanged W4A16 dot.
// Why: a rotation spreads an outlier weight or input over its 256-block, so the 64-group maximum (which sets the
// IU4 step) shrinks towards the RMS and the activations seen by every group become near-isotropic.
// Inverse (for a dequantised proxy): w = R^T w' = D H256 w' / 16 (butterfly first, then the signs, then 1/16).
// Model-agnostic. Home: shared (backend-neutral contract).
#include <array>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string_view>
#include <utility>
#include <vector>

namespace strix::core::iu4r {

inline constexpr std::string_view kIdentity = "iu4r-h256-v1";
// Pack coder label prefix of a matrix coded in this basis (strix-lowbit-calib-pack --rotate h256): loaders serve such an
// entry only to a consumer that rotates its input (q6p::iu4::Layout::tiled_h256).
inline constexpr std::string_view kCoderPrefix = "h256-";
inline constexpr unsigned kBlock = 256U;
inline constexpr float kScale = 0.0625F;  // 1 / sqrt(256)
// Fixed sign pattern: the first 32 bits of the fractional parts of the square roots of the first eight primes.
inline constexpr std::array<std::uint32_t, 8> kSignWords{0x6a09e667U, 0xbb67ae85U, 0x3c6ef372U, 0xa54ff53aU,
                                                         0x510e527fU, 0x9b05688cU, 0x1f83d9abU, 0x5be0cd19U};

constexpr bool negated(unsigned j) noexcept { return ((kSignWords[(j / 32U) & 7U] >> (j % 32U)) & 1U) != 0U; }
constexpr bool admits(std::size_t k) noexcept { return k != 0U && k % kBlock == 0U; }

// Unnormalised Sylvester butterfly over one block, ascending strides (the order every backend reproduces).
template <class T> inline void butterfly256(T* v) noexcept {
    for (unsigned s = 1U; s < kBlock; s <<= 1U)
        for (unsigned i = 0; i < kBlock; ++i)
            if ((i & s) == 0U) {
                const T a = v[i], b = v[i + s];
                v[i] = a + b;
                v[i + s] = a - b;
            }
}

// v <- R v on one block.
template <class T> inline void rotate256(T* v) noexcept {
    for (unsigned j = 0; j < kBlock; ++j)
        if (negated(j)) v[j] = -v[j];
    butterfly256(v);
    for (unsigned j = 0; j < kBlock; ++j) v[j] *= static_cast<T>(kScale);
}

// v <- R^T v on one block.
template <class T> inline void unrotate256(T* v) noexcept {
    butterfly256(v);
    for (unsigned j = 0; j < kBlock; ++j) v[j] = (negated(j) ? -v[j] : v[j]) * static_cast<T>(kScale);
}

// rows x k row-major values (weights W -> W R^T, or input rows x -> R x), every 256-block in place.
template <class T> inline void rotate_rows(T* x, std::size_t rows, std::size_t k) {
    if (!admits(k)) throw std::invalid_argument("iu4r: K must be a positive multiple of 256");
    for (std::size_t r = 0; r < rows; ++r)
        for (std::size_t b = 0; b < k; b += kBlock) rotate256(x + r * k + b);
}
template <class T> inline void unrotate_rows(T* x, std::size_t rows, std::size_t k) {
    if (!admits(k)) throw std::invalid_argument("iu4r: K must be a positive multiple of 256");
    for (std::size_t r = 0; r < rows; ++r)
        for (std::size_t b = 0; b < k; b += kBlock) unrotate256(x + r * k + b);
}

// Second moments of the rotated inputs: H (k x k, row-major, the lower triangle read) -> R H R^T, full and symmetric.
// The statistics of R x without new rows: importance = its diagonal, LDLQ = error feedback through its inverse factor.
inline void rotate_moments(std::vector<double>& h, std::size_t k) {
    if (!admits(k) || h.size() != k * k) throw std::invalid_argument("iu4r: moments must be K x K with K % 256 == 0");
    for (std::size_t i = 0; i < k; ++i)
        for (std::size_t j = 0; j < i; ++j) h[j * k + i] = h[i * k + j];
    rotate_rows(h.data(), k, k);  // H R^T
    for (std::size_t i = 0; i < k; ++i)  // transpose, rotate the rows again: (R (H R^T))^T, symmetric
        for (std::size_t j = 0; j < i; ++j) std::swap(h[i * k + j], h[j * k + i]);
    rotate_rows(h.data(), k, k);
    for (std::size_t i = 0; i < k; ++i)  // exact symmetry (the two products round differently)
        for (std::size_t j = 0; j < i; ++j) h[j * k + i] = h[i * k + j] = 0.5 * (h[i * k + j] + h[j * k + i]);
}

// Backend emulation of the wave form: lane l of a 32-wide wave holds v[l * 8 + j], j = 0..7. Strides 1, 2, 4 are
// in-register (j ^ s); strides 8 .. 128 pair lane l with lane l ^ (s / 8): the lower index takes a + b, the upper
// a - b, with a the lower-index value. Every output is the same single FP32 add or subtract of the same operands as
// butterfly256, so a device body following this schedule is bitwise equal to rotate256 (host test).
inline void rotate256_wave_schedule(float* v) noexcept {
    for (unsigned j = 0; j < kBlock; ++j)
        if (negated(j)) v[j] = -v[j];
    for (unsigned s = 1U; s < 8U; s <<= 1U)          // in-register strides
        for (unsigned lane = 0; lane < 32U; ++lane)
            for (unsigned j = 0; j < 8U; ++j)
                if ((j & s) == 0U) {
                    float* p = v + lane * 8U;
                    const float a = p[j], b = p[j + s];
                    p[j] = a + b;
                    p[j + s] = a - b;
                }
    for (unsigned m = 1U; m < 32U; m <<= 1U) {        // cross-lane strides (s = 8 m)
        float next[kBlock];
        for (unsigned lane = 0; lane < 32U; ++lane)
            for (unsigned j = 0; j < 8U; ++j) {
                const float mine = v[lane * 8U + j], other = v[(lane ^ m) * 8U + j];
                next[lane * 8U + j] = (lane & m) ? other - mine : mine + other;
            }
        for (unsigned i = 0; i < kBlock; ++i) v[i] = next[i];
    }
    for (unsigned j = 0; j < kBlock; ++j) v[j] *= kScale;
}

}  // namespace strix::core::iu4r
