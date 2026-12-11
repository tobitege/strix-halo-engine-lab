#pragma once

#include "core/q4_texture_layout.hpp"
#include "core/weight_decode.hpp"
#include "strix/hip_check.hpp"

#include <hip/hip_runtime.h>

namespace strix::core::weight_decode {

// An opt-in read-only texture image of a q4_g64 code plane. The caller owns
// the original scale-bearing rows and keeps this image alive through all reads.
class HipQ4Texture {
public:
    HipQ4Texture(Q4TextureLayout layout, std::span<const std::uint32_t> texels) {
        if (!layout.valid() || texels.size() != layout.words())
            throw std::invalid_argument("invalid Q4 texture layout");
        const auto channel = hipCreateChannelDesc<uint4>();
        hip_check(hipMallocArray(&array_, &channel, layout.width(), layout.rows, hipArrayDefault), "Q4 texture allocation");
        try {
            const auto pitch = std::size_t{layout.words_per_row()} * sizeof(std::uint32_t);
            hip_check(hipMemcpy2DToArray(array_, 0, 0, texels.data(), pitch, pitch, layout.rows, hipMemcpyHostToDevice),
                      "Q4 texture upload");
            hipResourceDesc resource{};
            resource.resType = hipResourceTypeArray;
            resource.res.array.array = array_;
            hipTextureDesc sampler{};
            sampler.addressMode[0] = sampler.addressMode[1] = sampler.addressMode[2] = hipAddressModeClamp;
            sampler.filterMode = hipFilterModePoint;
            sampler.readMode = hipReadModeElementType;
            hip_check(hipCreateTextureObject(&texture_, &resource, &sampler, nullptr), "Q4 texture object");
        } catch (...) {
            (void)hipFreeArray(array_);
            throw;
        }
    }

    ~HipQ4Texture() {
        (void)hipDestroyTextureObject(texture_);
        (void)hipFreeArray(array_);
    }
    HipQ4Texture(const HipQ4Texture&) = delete;
    HipQ4Texture& operator=(const HipQ4Texture&) = delete;

    [[nodiscard]] hipTextureObject_t get() const { return texture_; }

private:
    hipArray_t array_{};
    hipTextureObject_t texture_{};
};

template <Q4Source Source, HalfScale Scale = HalfScale::hardware>
struct ExpandedQ4Chunk {
    static_assert(Source == Q4Source::expanded_global || Source == Q4Source::expanded_texture);
    uint4 codes;
    float d;

    __device__ __forceinline__ ExpandedQ4Chunk(const std::uint8_t* packed_row, unsigned k,
                                               Q4TextureLayout layout, unsigned row, const std::uint32_t* expanded,
                                               hipTextureObject_t texture) {
        using Storage = Q4TextureLayout::Storage;
        const auto* block = packed_row + std::size_t{k / Storage::elements} * Storage::bytes;
        d = half_scale(Storage::scale_bits(block, (k % Storage::elements) / Storage::group), Scale);
        if constexpr (Source == Q4Source::expanded_texture) {
            const unsigned x = k / layout.kCodesPerTexel;
            const float tx = static_cast<float>(x) + 0.5F;
            const float ty = static_cast<float>(row) + 0.5F;
            codes = tex2D<uint4>(texture, tx, ty);
        } else {
            const auto word = (std::size_t{row} * layout.inputs + k) / layout.kCodesPerWord;
            const auto* p = expanded + word;
            codes = load_chunk_bytes(reinterpret_cast<const std::uint8_t*>(p));
        }
    }

    __device__ __forceinline__ float at(unsigned e) const {
        return d * static_cast<float>(q4_texture_code(word_of(codes, e / 4U), e % 4U));
    }
};

template <HalfScale Scale>
struct Chunk<Format::q4_g64, false, Scale, Q4Source::expanded_global>
    : ExpandedQ4Chunk<Q4Source::expanded_global, Scale> {
    using ExpandedQ4Chunk<Q4Source::expanded_global, Scale>::ExpandedQ4Chunk;
};

template <HalfScale Scale>
struct Chunk<Format::q4_g64, false, Scale, Q4Source::expanded_texture>
    : ExpandedQ4Chunk<Q4Source::expanded_texture, Scale> {
    using ExpandedQ4Chunk<Q4Source::expanded_texture, Scale>::ExpandedQ4Chunk;
};

}  // namespace strix::core::weight_decode
