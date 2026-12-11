// Device writers of the KV writer variants against their host codecs:
//   pack_head<nvfp4_g16_paged, Rule::reciprocal_scale>  == nvfp4_group::encode_4o6 bytes (kv-nvfp4-g16-paged16-mae-v2);
//   pack_e4m3_unit                              == kv_grouped_rows::Fp8Unit::encode (kv-fp8-e4m3-unit-v1);
//   both again from an FP32 source (fp32_value, the prologue form) against the host codecs of the FP32 values.
// One warp per 128-wide head, 4,096 heads of random BF16 rows. Exit 0 on 0 mismatches.
#include "attn_core/kv_pack_head.hpp"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

namespace {
namespace kp = strix::attn_core::kv_pack;
namespace g = strix::attn::nvfp4_group;
constexpr unsigned kDim = 128U, kHeads = 4096U;

struct Source {
    const std::uint16_t* p;
    __device__ std::uint16_t operator[](unsigned i) const { return p[i]; }
};

// The prologue's source: BF16 bits by operator[], the FP32 value by fp32_value.
struct F32Source {
    const float* p;
    __device__ std::uint16_t operator[](unsigned i) const { return strix::weight::scalar_float::bf16_encode(p[i]); }
    __device__ float fp32_value(unsigned i) const { return p[i]; }
};

__global__ void pack_f32(const float* in, std::uint8_t* codes, std::uint8_t* scales, std::uint8_t* unit,
                         unsigned* failure) {
    const unsigned h = blockIdx.x;
    kp::pack_head<strix::kv::Form::nvfp4_g16_paged, true, false, g::Rule::reciprocal_scale>(
        F32Source{in + h * kDim}, kDim, codes + h * kDim / 2U, scales + h * kDim / g::width, nullptr, failure);
    kp::pack_e4m3_unit<true>(F32Source{in + h * kDim}, kDim, unit + h * kDim, failure);
}

template <g::Rule Rule>
__global__ void pack_4o6(const std::uint16_t* in, std::uint8_t* codes, std::uint8_t* scales, unsigned* failure) {
    const unsigned h = blockIdx.x;
    kp::pack_head<strix::kv::Form::nvfp4_g16_paged, true, false, Rule>(
        Source{in + h * kDim}, kDim, codes + h * kDim / 2U, scales + h * kDim / g::width, nullptr, failure);
}

__global__ void pack_unit(const std::uint16_t* in, std::uint8_t* codes, unsigned* failure) {
    const unsigned h = blockIdx.x;
    kp::pack_e4m3_unit<true>(Source{in + h * kDim}, kDim, codes + h * kDim, failure);
}

float bf16(std::uint16_t b) {
    const std::uint32_t u = std::uint32_t{b} << 16U;
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}

}  // namespace

int main() {
    std::mt19937 rng(20261205U);
    std::normal_distribution<float> normal(0.0F, 1.0F);
    std::uniform_real_distribution<float> spread(-6.0F, 4.5F);
    std::vector<std::uint16_t> in(std::size_t{kHeads} * kDim);
    std::vector<float> raw(in.size());
    for (unsigned h = 0; h < kHeads; ++h) {
        const float s = std::exp2(spread(rng));
        for (unsigned i = 0; i < kDim; ++i) {
            float x = normal(rng) * s * (normal(rng) > 2.0F ? 8.0F : 1.0F);
            std::uint32_t u;
            std::memcpy(&u, &x, 4);
            raw[std::size_t{h} * kDim + i] = x;
            in[std::size_t{h} * kDim + i] = static_cast<std::uint16_t>((u + 0x7FFFU + ((u >> 16U) & 1U)) >> 16U);
        }
    }
    std::uint16_t* d_in{};
    std::uint8_t *d_codes{}, *d_scales{}, *d_unit{};
    unsigned* d_fail{};
    cudaMalloc(&d_in, in.size() * 2U);
    cudaMalloc(&d_codes, in.size() / 2U);
    cudaMalloc(&d_scales, in.size() / g::width);
    cudaMalloc(&d_unit, in.size());
    cudaMalloc(&d_fail, sizeof(unsigned));
    cudaMemset(d_fail, 0, sizeof(unsigned));
    cudaMemcpy(d_in, in.data(), in.size() * 2U, cudaMemcpyHostToDevice);
    pack_4o6<g::Rule::reciprocal_scale><<<kHeads, 32U>>>(d_in, d_codes, d_scales, d_fail);
    pack_unit<<<kHeads, 32U>>>(d_in, d_unit, d_fail);
    std::vector<std::uint8_t> codes(in.size() / 2U), scales(in.size() / g::width), unit(in.size());
    cudaMemcpy(codes.data(), d_codes, codes.size(), cudaMemcpyDeviceToHost);
    cudaMemcpy(scales.data(), d_scales, scales.size(), cudaMemcpyDeviceToHost);
    cudaMemcpy(unit.data(), d_unit, unit.size(), cudaMemcpyDeviceToHost);
    unsigned failure = 0U;
    cudaMemcpy(&failure, d_fail, sizeof(unsigned), cudaMemcpyDeviceToHost);
    if (const auto e = cudaGetLastError(); e != cudaSuccess) {
        std::fprintf(stderr, "cuda: %s\n", cudaGetErrorString(e));
        return 2;
    }
    unsigned bad4o6 = 0U, badunit = 0U;
    for (std::size_t grp = 0; grp < scales.size(); ++grp) {
        float y[16];
        for (unsigned i = 0; i < 16U; ++i) y[i] = bf16(in[grp * 16U + i]);
        std::uint8_t want[8];
        const auto s = g::encode_4o6(y, want);
        bad4o6 += (s != scales[grp] || std::memcmp(want, codes.data() + grp * 8U, 8) != 0) ? 1U : 0U;
    }
    for (std::size_t i = 0; i < in.size(); ++i)
        badunit += strix::attn::kv_grouped_rows::Fp8Unit::encode(bf16(in[i])) != unit[i] ? 1U : 0U;
    std::printf("kv-pack-variants: groups %zu 4o6 mismatches %u, unit e4m3 values %zu mismatches %u, failure %u\n",
                scales.size(), bad4o6, in.size(), badunit, failure);
    // FP32 source.
    float* d_raw{};
    cudaMalloc(&d_raw, raw.size() * sizeof(float));
    cudaMemcpy(d_raw, raw.data(), raw.size() * sizeof(float), cudaMemcpyHostToDevice);
    pack_f32<<<kHeads, 32U>>>(d_raw, d_codes, d_scales, d_unit, d_fail);
    cudaMemcpy(codes.data(), d_codes, codes.size(), cudaMemcpyDeviceToHost);
    cudaMemcpy(scales.data(), d_scales, scales.size(), cudaMemcpyDeviceToHost);
    cudaMemcpy(unit.data(), d_unit, unit.size(), cudaMemcpyDeviceToHost);
    cudaMemcpy(&failure, d_fail, sizeof(unsigned), cudaMemcpyDeviceToHost);
    unsigned bad_f32 = 0U, badunit_f32 = 0U;
    for (std::size_t grp = 0; grp < scales.size(); ++grp) {
        std::uint8_t want[8];
        const auto s = g::encode_4o6(raw.data() + grp * 16U, want);
        bad_f32 += (s != scales[grp] || std::memcmp(want, codes.data() + grp * 8U, 8) != 0) ? 1U : 0U;
    }
    for (std::size_t i = 0; i < raw.size(); ++i)
        badunit_f32 += strix::attn::kv_grouped_rows::Fp8Unit::encode(raw[i]) != unit[i] ? 1U : 0U;
    std::printf("kv-pack-variants fp32: recip mismatches %u, unit mismatches %u, failure %u\n", bad_f32, badunit_f32,
                failure);
    cudaFree(d_raw);
    return bad4o6 == 0U && badunit == 0U && bad_f32 == 0U && badunit_f32 == 0U && failure == 0U ? 0 : 1;
}
