// gemv_tree::multi_rows_kernel<Binding, R> against rows_kernel<Binding> run once per row: every output word must be
// byte-identical (same leaves, same tree; only the weight loads are shared). BF16, F16 and F32 weights, BF16
// activations, R = 1..4, widths around the 256-lane stride, finishes with and without BF16 rounding, and inputs with
// signed zeros, denormals, infinities and NaN payloads.
#include "core/gemv_tree.hpp"

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

void check(hipError_t e, const char* what) {
    if (e != hipSuccess) throw std::runtime_error(std::string(what) + ": " + hipGetErrorString(e));
}

__device__ __forceinline__ float bf16_value(std::uint16_t v) { return __uint_as_float(static_cast<std::uint32_t>(v) << 16U); }
__device__ __forceinline__ float round_to_bf16(float x) {
    const auto b = __float_as_uint(x);
    if ((b & 0x7fffffffU) > 0x7f800000U) return x;
    return __uint_as_float((b + 0x7fffU + ((b >> 16U) & 1U)) & 0xffff0000U);
}

enum class Kind { bf16, f16, f32 };

template <Kind K, bool Round>
struct Binding {
    using Input = std::uint16_t;
    using Output = float;
    static constexpr std::uint32_t threads = 256U;
    static __device__ __forceinline__ float activation(const Input* input, std::uint32_t feature) { return bf16_value(input[feature]); }
    static __device__ __forceinline__ float weight(const void* weights, std::uint32_t width, std::uint32_t row, std::uint32_t feature) {
        const auto index = static_cast<std::uint64_t>(row) * width + feature;
        if constexpr (K == Kind::bf16) return bf16_value(static_cast<const std::uint16_t*>(weights)[index]);
        else if constexpr (K == Kind::f16) return static_cast<float>(static_cast<const __half*>(weights)[index]);
        else return static_cast<const float*>(weights)[index];
    }
    static __device__ __forceinline__ Output finish(float sum) { return Round ? round_to_bf16(sum) : sum; }
};

std::uint64_t state = 0x9e3779b97f4a7c15ULL;
std::uint32_t next() {
    state ^= state << 13U; state ^= state >> 7U; state ^= state << 17U;
    return static_cast<std::uint32_t>(state >> 11U);
}
// Mostly finite values of mixed magnitude; specials at a low rate (signed zeros, denormals, infinities, NaN payloads).
std::uint32_t special_or(std::uint32_t finite_bits, bool f32_specials) {
    const auto pick = next() % 64U;
    if (pick == 0U) return 0x80000000U;
    if (pick == 1U) return 0x00000000U;
    if (pick == 2U) return 0x00010000U | (next() & 0x8000ffffU);  // denormal
    if (f32_specials && pick == 3U) return (next() & 1U) ? 0x7f800000U : 0xff800000U;
    if (f32_specials && pick == 4U) return 0x7fc00000U | (next() & 0x803fffffU);
    return finite_bits;
}
std::uint16_t bf16_bits(bool specials) {
    const auto exponent = 0x3c000000U + ((next() % 24U) << 23U);
    const auto bits = special_or((next() & 0x807f0000U) | exponent, specials);
    return static_cast<std::uint16_t>(bits >> 16U);
}

template <class B, unsigned R>
void one(const std::uint16_t* input, std::uint32_t stride, const void* weights, std::uint32_t width, std::uint32_t outputs,
         float* single, float* multi) {
    for (unsigned r = 0; r < R; ++r)
        hipLaunchKernelGGL(HIP_KERNEL_NAME(strix::core::gemv_tree::rows_kernel<B>), dim3(outputs), dim3(B::threads), 0, nullptr,
            input + static_cast<std::uint64_t>(r) * stride, weights, width, outputs, single + static_cast<std::uint64_t>(r) * outputs);
    hipLaunchKernelGGL(HIP_KERNEL_NAME(strix::core::gemv_tree::multi_rows_kernel<B, R>), dim3(outputs), dim3(B::threads), 0, nullptr,
        input, stride, weights, width, outputs, multi, outputs);
    check(hipGetLastError(), "launch");
}

template <class B>
void rows(unsigned r, const std::uint16_t* input, std::uint32_t stride, const void* weights, std::uint32_t width,
          std::uint32_t outputs, float* single, float* multi) {
    switch (r) {
    case 1: one<B, 1U>(input, stride, weights, width, outputs, single, multi); break;
    case 2: one<B, 2U>(input, stride, weights, width, outputs, single, multi); break;
    case 3: one<B, 3U>(input, stride, weights, width, outputs, single, multi); break;
    default: one<B, 4U>(input, stride, weights, width, outputs, single, multi); break;
    }
}

template <Kind K>
unsigned kind_cases(const char* name) {
    unsigned cases = 0;
    for (const std::uint32_t width : {32U, 255U, 256U, 257U, 1000U, 2048U}) for (const std::uint32_t outputs : {1U, 7U, 64U}) {
        const std::uint32_t stride = width + 3U;
        std::vector<std::uint16_t> input(static_cast<std::size_t>(stride) * 4U);
        for (auto& v : input) v = bf16_bits(true);
        const std::size_t count = static_cast<std::size_t>(width) * outputs;
        std::vector<unsigned char> weights(count * (K == Kind::f32 ? 4U : 2U));
        for (std::size_t i = 0; i < count; ++i) {
            if constexpr (K == Kind::f32) {
                const auto bits = special_or((next() & 0x807fffffU) | (0x3c000000U + ((next() % 24U) << 23U)), true);
                std::memcpy(weights.data() + i * 4U, &bits, 4U);
            } else if constexpr (K == Kind::bf16) {
                const auto bits = bf16_bits(true);
                std::memcpy(weights.data() + i * 2U, &bits, 2U);
            } else {
                // F16: finite values with mixed exponents, signed zeros and subnormals.
                const auto pick = next() % 32U;
                const std::uint16_t bits = pick == 0U ? 0x8000U : pick == 1U ? static_cast<std::uint16_t>(next() & 0x83ffU)
                    : static_cast<std::uint16_t>((next() & 0x83ffU) | ((4U + next() % 22U) << 10U));
                std::memcpy(weights.data() + i * 2U, &bits, 2U);
            }
        }
        std::uint16_t* d_input = nullptr; void* d_weights = nullptr; float* d_single = nullptr; float* d_multi = nullptr;
        check(hipMalloc(reinterpret_cast<void**>(&d_input), input.size() * 2U), "malloc input");
        check(hipMalloc(&d_weights, weights.size()), "malloc weights");
        check(hipMalloc(reinterpret_cast<void**>(&d_single), static_cast<std::size_t>(outputs) * 4U * 4U), "malloc single");
        check(hipMalloc(reinterpret_cast<void**>(&d_multi), static_cast<std::size_t>(outputs) * 4U * 4U), "malloc multi");
        check(hipMemcpy(d_input, input.data(), input.size() * 2U, hipMemcpyHostToDevice), "copy input");
        check(hipMemcpy(d_weights, weights.data(), weights.size(), hipMemcpyHostToDevice), "copy weights");
        for (unsigned r = 1; r <= 4U; ++r) for (const bool round : {false, true}) {
            check(hipMemset(d_single, 0xa5, static_cast<std::size_t>(outputs) * 4U * 4U), "poison single");
            check(hipMemset(d_multi, 0x5a, static_cast<std::size_t>(outputs) * 4U * 4U), "poison multi");
            if (round) rows<Binding<K, true>>(r, d_input, stride, d_weights, width, outputs, d_single, d_multi);
            else rows<Binding<K, false>>(r, d_input, stride, d_weights, width, outputs, d_single, d_multi);
            std::vector<unsigned char> a(static_cast<std::size_t>(outputs) * r * 4U), b(a.size());
            check(hipMemcpy(a.data(), d_single, a.size(), hipMemcpyDeviceToHost), "read single");
            check(hipMemcpy(b.data(), d_multi, b.size(), hipMemcpyDeviceToHost), "read multi");
            if (std::memcmp(a.data(), b.data(), a.size()) != 0)
                throw std::runtime_error(std::string("multi_rows differs from rows_kernel: ") + name + " width " + std::to_string(width) +
                    " outputs " + std::to_string(outputs) + " rows " + std::to_string(r) + (round ? " round" : ""));
            ++cases;
        }
        check(hipFree(d_input), "free"); check(hipFree(d_weights), "free"); check(hipFree(d_single), "free"); check(hipFree(d_multi), "free");
    }
    return cases;
}

}  // namespace

int main() {
    try {
        const auto n = kind_cases<Kind::bf16>("bf16") + kind_cases<Kind::f16>("f16") + kind_cases<Kind::f32>("f32");
        std::printf("gemv_tree multi_rows PASS cases=%u (byte-identical to rows_kernel per row)\n", n);
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "FAIL: %s\n", e.what());
        return 1;
    }
}
