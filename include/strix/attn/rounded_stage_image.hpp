#pragma once

#include <bit>
#include <cstdint>

#if defined(__HIPCC__)
// = __forceinline__, spelled without the HIP runtime header (shared headers stay SDK-free).
#define STRIX_ROUNDED_IMAGE_HD __host__ __device__ inline __attribute__((always_inline))
#elif defined(__CUDACC__)
#define STRIX_ROUNDED_IMAGE_HD __host__ __device__ __forceinline__
#else
#define STRIX_ROUNDED_IMAGE_HD inline
#endif

namespace strix {

struct ConstRoundedStageImage {
    const void* data;
    bool compact;

    STRIX_ROUNDED_IMAGE_HD ConstRoundedStageImage(const void* p, bool c = false) : data(p), compact(c) {}
    STRIX_ROUNDED_IMAGE_HD explicit ConstRoundedStageImage(const std::uint16_t* p) : data(p), compact(true) {}

    STRIX_ROUNDED_IMAGE_HD float operator[](std::uint64_t i) const {
        if (!compact) return static_cast<const float*>(data)[i];
        const auto bits = static_cast<std::uint32_t>(static_cast<const std::uint16_t*>(data)[i]) << 16U;
#if defined(__HIPCC__) || defined(__CUDACC__)
        return __builtin_bit_cast(float, bits);
#else
        return std::bit_cast<float>(bits);
#endif
    }

    STRIX_ROUNDED_IMAGE_HD ConstRoundedStageImage operator+(std::uint64_t i) const {
        auto result = *this;
        result.data = static_cast<const unsigned char*>(data) + i * (compact ? sizeof(std::uint16_t) : sizeof(float));
        return result;
    }
};

// The caller applies the original BF16 rounding before writing the view.
struct RoundedStageImage {
    void* data = nullptr;
    bool compact = false;
    STRIX_ROUNDED_IMAGE_HD RoundedStageImage() = default;
    STRIX_ROUNDED_IMAGE_HD RoundedStageImage(void* p, bool c = false) : data(p), compact(c) {}
    STRIX_ROUNDED_IMAGE_HD explicit RoundedStageImage(std::uint16_t* p) : data(p), compact(true) {}

    struct Reference {
        void* data;
        bool compact;
        std::uint64_t index;
        STRIX_ROUNDED_IMAGE_HD operator float() const {
            return ConstRoundedStageImage{data, compact}[index];
        }
        STRIX_ROUNDED_IMAGE_HD void operator=(float value) const {
            if (compact) {
#if defined(__HIPCC__) || defined(__CUDACC__)
                const auto bits = __builtin_bit_cast(std::uint32_t, value);
#else
                const auto bits = std::bit_cast<std::uint32_t>(value);
#endif
                static_cast<std::uint16_t*>(data)[index] = static_cast<std::uint16_t>(bits >> 16U);
            } else static_cast<float*>(data)[index] = value;
        }
    };
    STRIX_ROUNDED_IMAGE_HD Reference operator[](std::uint64_t i) const { return {data, compact, i}; }
    STRIX_ROUNDED_IMAGE_HD RoundedStageImage operator+(std::uint64_t i) const {
        auto result = *this;
        result.data = static_cast<unsigned char*>(data) + i * (compact ? sizeof(std::uint16_t) : sizeof(float));
        return result;
    }
};

} // namespace strix

#undef STRIX_ROUNDED_IMAGE_HD
