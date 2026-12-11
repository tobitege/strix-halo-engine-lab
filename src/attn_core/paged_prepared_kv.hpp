#pragma once

#include "attn_core/kv_pack_head.hpp"
#include "attn_core/paged_kv_policy.hpp"
#include "strix/attn/cache_rows.hpp"
#include "strix/attn/kv_grouped_rows.hpp"

#if defined(__CUDACC__) && !defined(__HIPCC__)
#include <cuda/atomic>
#endif

namespace strix::attn_core::paged_kv {
namespace rows = attn::kv_grouped_rows;

struct Append {
    rows::Pages pages;
    const float* keys;
    const float* values;
    unsigned first;
    unsigned count;
    unsigned heads;
    unsigned dim;
    unsigned slots;
    bool wrapped;
    unsigned* failure;
    kv::Writer writer = kv::Writer::standard;  // nvfp4_recip selects the reciprocal-scale paged16 writer
};

struct AppendRows {
    rows::Pages pages;
    unsigned first;
    const std::uint32_t* device_position;
    unsigned first_row;
    unsigned count;

    __device__ rows::Lane operator[](unsigned index) const {
        return {pages, (device_position ? *device_position : first) + index};
    }
};

inline constexpr unsigned kBf16Block = 128U;

__device__ __forceinline__ bool store_bf16_channel(float x, std::uint16_t& dst) {
    namespace cr = attn::cache_rows;
    const auto bits = cr::encode(x);
    dst = bits;
    return cr::finite(x) && cr::finite(bits);
}

// Match the linear BF16 writer's geometry and finite check. A work-group writes
// one whole row of one plane and resolves its destination once.
template <class Lanes>
__global__ __launch_bounds__(kBf16Block) void store_bf16(Append a, Lanes lanes, unsigned first_row) {
    const unsigned index = blockIdx.x;
    if constexpr (requires { lanes.writes(index); }) {
        if (!lanes.writes(index)) return;
    }
    const auto lane = lanes[index];
    const unsigned width = a.heads * a.dim;
    const bool value = blockIdx.y != 0U;
    const auto* src = (value ? a.values : a.keys) + (std::size_t{first_row} + index) * width;
    auto* dst = reinterpret_cast<std::uint16_t*>(
        lane.write(a.wrapped ? a.slots : 0U, value, std::size_t{width} * sizeof(std::uint16_t)));
    bool finite = true;
    for (unsigned col = threadIdx.x; col < width; col += kBf16Block)
        finite = store_bf16_channel(src[col], dst[col]) && finite;
    if (!finite) atomicOr(a.failure, 1U);
}

enum class StorePass { validate, write, fused, hip_fused_4bit };

template <kv::Form Form>
inline constexpr bool can_fuse = can_fuse_store(Form);

struct Bf16Source {
    const float* data;
    __device__ std::uint16_t operator[](unsigned i) const {
        return weight::scalar_float::bf16_encode(data[i]);
    }
    __device__ float fp32_value(unsigned i) const { return data[i]; }  // FAST writers read the FP32 value
};

// Other heads can flag a rejected append while this block is running. Read
// the flag atomically and keep all 32 packer lanes on the same path.
__device__ __forceinline__ bool failed_append(unsigned* failure) {
    unsigned status = 0U;
#if defined(__HIPCC__)
    if (threadIdx.x == 0U) status = __hip_atomic_load(failure, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
    return __builtin_amdgcn_readfirstlane(__builtin_bit_cast(int, status)) != 0;
#else
    if (threadIdx.x == 0U) {
        ::cuda::atomic_ref<unsigned, ::cuda::thread_scope_device> flag(*failure);
        status = flag.load(::cuda::memory_order_relaxed);
    }
    return __shfl_sync(0xffffffffU, status, 0) != 0U;
#endif
}

#if defined(__HIPCC__)
// Wave32, 128 columns: keep the rounded source live across the head maximum
// and emit four adjacent codes per lane. Use the same FP32 scale and quotient
// as the generic writer, including halfway cases.
__device__ __forceinline__ void store_int8_head128(Bf16Source source, std::uint8_t* codes,
                                                  std::uint8_t* scales, unsigned* failure) {
    namespace codec = kv_pack::codec;
    namespace i8 = attn::kv_int8_token;
    const unsigned lane = threadIdx.x;
    std::uint16_t bits[4];
    unsigned maximum = 0U;
#pragma unroll
    for (unsigned i = 0U; i < 4U; ++i) {
        bits[i] = source[4U * lane + i];
        maximum = max(maximum, codec::magnitude(bits[i]));
    }
    maximum = kv_pack::warp_max(maximum);
    if (!codec::finite(maximum)) {
        if (lane == 0U) atomicOr(failure, 1U);
        return;
    }
    const float scale = i8::scale(codec::sf::u2f(maximum << 16U));
    if (lane == 0U) *reinterpret_cast<float*>(scales) = scale;
    std::uint32_t packet = 0U;
#pragma unroll
    for (unsigned i = 0U; i < 4U; ++i) {
        const float x = codec::sf::u2f(unsigned{bits[i]} << 16U);
        const auto code = static_cast<std::int8_t>(i8::code(x, scale));
        packet |= std::uint32_t{static_cast<std::uint8_t>(code)} << (8U * i);
    }
    reinterpret_cast<std::uint32_t*>(codes)[lane] = packet;
}

// For D128 each quad owns a G16 block. Keep four rounded inputs per lane
// across two quad shuffles and write one contiguous 16-bit code packet.
__device__ __forceinline__ void store_int4_head128(Bf16Source source, std::uint8_t* codes,
                                                  std::uint8_t* scales, unsigned* failure) {
    namespace codec = kv_pack::codec;
    namespace cs = attn::cache_shadow;
    const unsigned lane = threadIdx.x;
    std::uint16_t bits[4];
    unsigned maximum = 0U;
#pragma unroll
    for (unsigned i = 0U; i < 4U; ++i) {
        bits[i] = source[4U * lane + i];
        maximum = max(maximum, codec::magnitude(bits[i]));
    }
    maximum = max(maximum, kv_pack::exchange(maximum, 1));
    maximum = max(maximum, kv_pack::exchange(maximum, 2));
    const auto scale = cs::Int4G16::scale_bits(codec::sf::u2f(maximum << 16U));
    if (__any(!codec::finite(maximum) || cs::half_special(scale))) {
        if (lane == 0U) atomicOr(failure, 1U);
        return;
    }
    if (lane % 4U == 0U) reinterpret_cast<std::uint16_t*>(scales)[lane / 4U] = scale;
    const float d = cs::f16_decode(scale);
    unsigned packet = 0U;
#pragma unroll
    for (unsigned i = 0U; i < 4U; ++i) {
        const float x = codec::sf::u2f(unsigned{bits[i]} << 16U);
        const auto code = static_cast<unsigned>(cs::Int4G16::code(x, d)) & 15U;
        packet |= code << (4U * i);
    }
    reinterpret_cast<std::uint16_t*>(codes)[lane] = static_cast<std::uint16_t>(packet);
}

template <kv::Form Form>
__device__ __forceinline__ void store_hip_head128(Bf16Source source, std::uint8_t* codes,
                                                 std::uint8_t* scales, unsigned* failure) {
    if constexpr (Form == kv::Form::int8_token) {
        store_int8_head128(source, codes, scales, failure);
    } else if constexpr (Form == kv::Form::int4_g16) {
        store_int4_head128(source, codes, scales, failure);
    } else if constexpr (Form == kv::Form::e4m3_e8m0_g32) {
        // The separate store's own pack (the write pass of enqueue_quantized): the same codes and E8M0 scales.
        kv_pack::pack_head<Form, true>(source, 128U, codes, scales, nullptr, failure);
    } else {
        static_assert(Form == kv::Form::nvfp4_g16_paged);
        namespace codec = kv_pack::codec;
        const unsigned col = 2U * threadIdx.x;
        const auto lo0 = source[col], hi0 = source[col + 1U];
        const auto lo1 = source[col + 64U], hi1 = source[col + 65U];
        // Reject the whole head before either group of 64 writes.
        if (__any(!codec::finite(codec::magnitude(lo0)) || !codec::finite(codec::magnitude(hi0)) ||
                  !codec::finite(codec::magnitude(lo1)) || !codec::finite(codec::magnitude(hi1)))) {
            if (threadIdx.x == 0U) atomicOr(failure, 1U);
            return;
        }
        unsigned lo = unsigned{lo0} | (unsigned{lo1} << 16U);
        unsigned hi = unsigned{hi0} | (unsigned{hi1} << 16U);
#pragma unroll 1
        for (unsigned offset = 0U; offset < 128U; offset += 64U) {
            kv_pack::pack_nvfp4_pair(static_cast<std::uint16_t>(lo), static_cast<std::uint16_t>(hi),
                                     col + offset, codes, scales);
            lo >>= 16U;
            hi >>= 16U;
        }
    }
}
#endif

// A fused store is transactional at the visit owner. Validate this head before
// touching its cache row, with the same checks from the standalone pack.
template <kv::Form Form, bool HipFast = false, kv_pack::Nvfp4Rule Rule = kv_pack::Nvfp4Rule::mae_v1, class LaneOf>
__device__ __forceinline__ void store_fused_head(Bf16Source source, LaneOf lane, unsigned ring,
    bool value, unsigned heads, unsigned head, unsigned dim, unsigned* failure) {
    static_assert(Rule == kv_pack::Nvfp4Rule::mae_v1 || (Form == kv::Form::nvfp4_g16_paged && !HipFast));
    static_assert(can_fuse<Form>);
    if (failed_append(failure)) return;
    if constexpr (Form != kv::Form::int8_token && !HipFast) {
        namespace codec = kv_pack::codec;
        namespace cs = attn::cache_shadow;
        const auto maximum = kv_pack::head_max(source, dim);
        bool valid = codec::finite(maximum);
        if constexpr (Form == kv::Form::int4_g16)
            valid = valid && !cs::half_special(cs::Int4G16::scale_bits(codec::sf::u2f(maximum << 16U)));
        if (!valid) {
            if (threadIdx.x == 0U) atomicOr(failure, 1U);
            return;
        }
    }
    const rows::Row<Form> layout{heads, dim};
    auto* row = lane().write(ring, value, layout.bytes());
#if defined(__HIPCC__)
    if constexpr (HipFast || Form == kv::Form::int8_token) {
        if (HipFast || hip_packed_store(dim)) {
            store_hip_head128<Form>(source, layout.codes(row, head), layout.scales(row, head), failure);
            return;
        }
    }
#endif
    kv_pack::pack_head<Form, true, false, Rule>(source, dim, layout.codes(row, head), layout.scales(row, head),
                                               layout.outer(row, head), failure);
}

template <kv::Form Form, StorePass Pass, class Lanes, kv_pack::Nvfp4Rule Rule = kv_pack::Nvfp4Rule::mae_v1>
__global__ void store_lanes(Append a, Lanes block) {
    if constexpr (requires { block.writes(blockIdx.y); }) {
        if (!block.writes(blockIdx.y)) return;
    }
    const unsigned input_row = block.first_row + blockIdx.y;
    const unsigned head = blockIdx.x;
    const bool value = blockIdx.z != 0U;
    const auto offset = (std::size_t{input_row} * a.heads + head) * a.dim;
    const Bf16Source source{(value ? a.values : a.keys) + offset};
    if constexpr (Pass == StorePass::validate) {
        kv_pack::pack_head<Form, false>(source, a.dim, nullptr, nullptr, nullptr, a.failure);
    } else if constexpr (Pass == StorePass::fused || Pass == StorePass::hip_fused_4bit) {
        store_fused_head<Form, Pass == StorePass::hip_fused_4bit, Rule>(source, [&] { return block[blockIdx.y]; },
            a.wrapped ? a.slots : 0U, value, a.heads, head, a.dim, a.failure);
    } else {
        if (*a.failure != 0U) return;
        const rows::Row<Form> layout{a.heads, a.dim};
        auto* row = block[blockIdx.y].write(a.wrapped ? a.slots : 0U, value, layout.bytes());
        kv_pack::pack_head<Form, true, false, Rule>(source, a.dim, layout.codes(row, head), layout.scales(row, head),
                                                   layout.outer(row, head), a.failure);
    }
}

inline bool valid(Append a) {
    return a.pages && a.keys && a.values && a.failure && a.count != 0U && a.count <= 65535U &&
           a.heads != 0U && a.dim != 0U && a.dim <= 256U && a.dim % 32U == 0U &&
           a.heads <= UINT32_MAX / a.dim && a.first <= UINT32_MAX - a.count &&
           (a.wrapped ? a.slots >= a.count : a.slots >= a.first + a.count);
}

#if defined(__HIPCC__)
using Stream = hipStream_t;
using Error = hipError_t;
inline constexpr auto success = hipSuccess;
inline constexpr auto invalid = hipErrorInvalidValue;
inline auto last_error() { return hipGetLastError(); }
#else
using Stream = cudaStream_t;
using Error = cudaError_t;
inline constexpr auto success = cudaSuccess;
inline constexpr auto invalid = cudaErrorInvalidValue;
inline auto last_error() { return cudaGetLastError(); }
#endif

template <class Lanes>
Error enqueue_bf16(Append a, Lanes lanes, unsigned first_row, unsigned count, Stream stream) {
    store_bf16<<<dim3(count, 2U), kBf16Block, 0U, stream>>>(a, lanes, first_row);
    return last_error();
}

template <kv::Form Form, class Lanes>
Error enqueue_lanes(Append a, const Lanes& block, Stream stream);

template <kv::Form Form>
Error enqueue(Append a, Stream stream, const std::uint32_t* device_position = nullptr) {
    if (!valid(a)) return invalid;
    return enqueue_lanes<Form>(a, AppendRows{a.pages, a.first, device_position, 0U, a.count}, stream);
}

// The append owns writable rows. The caller must discard or restore them
// on failure, even if a different head or lane has already written its bytes.
template <kv::Form Form, class Lanes, kv_pack::Nvfp4Rule Rule = kv_pack::Nvfp4Rule::mae_v1>
Error enqueue_quantized(Append a, const Lanes& block, Stream stream, bool fused) {
#if !defined(__HIPCC__)
    // CUDA: the paged16 NVFP4 writer rule follows the bound writer variant (kv::Writer::nvfp4_recip = mae-v2).
    if constexpr (Form == kv::Form::nvfp4_g16_paged && Rule == kv_pack::Nvfp4Rule::mae_v1)
        if (a.writer == kv::Writer::nvfp4_recip)
            return enqueue_quantized<Form, Lanes, kv_pack::Nvfp4Rule::reciprocal_scale>(a, block, stream, fused);
#endif
    const dim3 grid(a.heads, block.count, 2U);
    if constexpr (can_fuse<Form>) {
        if (fused) {
            const auto launch = [&]<StorePass Pass> {
                store_lanes<Form, Pass, Lanes, Rule><<<grid, 32U, 0U, stream>>>(a, block);
                const auto status = last_error();
#if defined(__HIPCC__)
                if (status == success) note_hip_store<Form, HipStore::fused_append>();
#endif
                return status;
            };
#if defined(__HIPCC__)
            if constexpr (hip_paged_4bit(Form)) {
                if (hip_packed_store(a.dim) && hip_paged_4bit_store_enabled())
                    return launch.template operator()<StorePass::hip_fused_4bit>();
            }
#endif
            return launch.template operator()<StorePass::fused>();
        }
    }
    store_lanes<Form, StorePass::validate, Lanes, Rule><<<grid, 32U, 0U, stream>>>(a, block);
    if (const auto status = last_error(); status != success) return status;
    store_lanes<Form, StorePass::write, Lanes, Rule><<<grid, 32U, 0U, stream>>>(a, block);
    const auto status = last_error();
#if defined(__HIPCC__)
    if constexpr (can_fuse<Form>)
        if (status == success) note_hip_store<Form, HipStore::validate_write>();
#endif
    return status;
}

template <kv::Form Form, class Lanes>
Error enqueue_lanes(Append a, const Lanes& block, Stream stream) {
    if constexpr (Form == kv::Form::nvfp4_g16_paged)
        if (a.dim == 0U || a.dim % kv::nvfp4_paged_head_alignment != 0U) return invalid;
    if constexpr (Form == kv::Form::bf16) {
        return enqueue_bf16(a, block, block.first_row, block.count, stream);
    } else {
        return enqueue_quantized<Form>(a, block, stream, fused_store_enabled());
    }
}

}  // namespace strix::attn_core::paged_kv
