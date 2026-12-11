#include "internal.hpp"
#include "a8_device.hpp"
#include "attention_fast_decode.hpp"
#include "gemma4/kv/layout.hpp"
#include "attn_core/grouped_split_decode.hpp"
#include <cstdlib>
#include <stdexcept>
#include <string>
#include <string_view>
#include "strix/levers.hpp"

namespace strix::gemma4::gpu {
namespace {
namespace cs = strix::attn::cache_shadow;
namespace sd = strix::attn_core::split_decode::grouped;
static_assert(kv8_group == cs::group);
// The global layers' split-K row plan as data (strix/attn/split_decode_plan.hpp); every count below reads it.
// The head dimension is the descriptor's global_head_dim; the tile and lanes are the split body's policy.
constexpr strix::attn::SplitDecodePlan fd_plan{.dim = narrow<std::uint32_t>(toml::dims::global_head_dim), .tile = 128,
                                               .threads = sd::kThreads, .group = group, .heads = heads,
                                               .kv_heads = kv_heads, .max_positions = max_positions};
static_assert(sd::admits(fd_plan), "the global head shape is a compiled grouped split-K member");
constexpr unsigned fd_dim = fd_plan.dim, fd_tile = fd_plan.tile, fd_threads = fd_plan.threads;
// Per (row, KV head, tile): maxima[group], denominators[group], values[group][fd_dim].
constexpr unsigned fd_partial = fd_plan.partial_floats();
constexpr unsigned fd_slices = fd_dim / 32U;

__device__ inline const float* fd_kv_at(const KvRead& r, std::uint64_t p, bool value, unsigned* failure) {
    if (p >= r.frontier) {
        if (p - r.frontier >= r.candidate_rows) {
            atomicOr(failure, 2U);
            return nullptr;
        }
        return (value ? r.overlay_v : r.overlay_k) + std::size_t(p - r.frontier) * r.width;
    }
    const auto slot = r.global ? p : p % r.slots;
    if (slot >= r.slots || r.tags[slot] != p) {
        atomicOr(failure, 2U);
        return nullptr;
    }
    return (value ? r.v : r.k) + std::size_t(slot) * r.width;
}
struct FastDecodePolicy {
    using Read = KvRead;
    static constexpr auto plan = fd_plan;

    static __device__ const float* master_row(const Read& row, std::uint64_t pos, bool value, unsigned* failure) {
        return fd_kv_at(row, pos, value, failure);
    }

    static __device__ void finite_flag(float value, unsigned* failure) {
        strix::gemma4::gpu::finite_flag(value, failure);
    }

    static __device__ float wave_sum(float value) {
        return strix::gemma4::gpu::wave_sum(value);
    }
};

template <bool Quant>
struct FastDecodeOutput {
    A8Rows quant;

    __device__ void operator()(unsigned row, unsigned feature, float value) const {
        if constexpr (Quant)
            a8_quantize_lane(value, quant, row, feature);
    }
};

// The normed and rotated query, exactly as the exact chunk kernels form it (norm, then rotation): one wave per
// (row, query head), written once per layer instead of once per tile block.
__global__ void __launch_bounds__(32) fd_query_kernel(const float* q, LinearView q_norm, const std::uint64_t* positions,
                                                      const float* table, unsigned heads_count, float* queries,
                                                      bool parallel, bool bounded, bool intervals, unsigned* failure) {
    const unsigned rh = blockIdx.x, row = rh / heads_count, lane = threadIdx.x;
    float v[fd_dim / 32U];
#pragma unroll
    for (unsigned j = 0; j < fd_dim / 32U; ++j)
        v[j] = q[std::size_t(rh) * fd_dim + lane + 32U * j];
    register_head_values<fd_dim>(v, q_norm, table + std::size_t(positions[row]) * fd_dim, parallel, bounded,
                                 intervals);
#pragma unroll
    for (unsigned j = 0; j < fd_dim / 32U; ++j) {
        queries[std::size_t(rh) * fd_dim + lane + 32U * j] = v[j];
        finite_flag(v[j], failure);
    }
}
} // namespace
const char* fast_decode_attention_name(MirrorFormat format) {
    return format == MirrorFormat::f16 ? fast_decode_attention_f16 : format == MirrorFormat::kv8 ? fast_decode_attention_kv8
                                                                                                : "exact";
}
MirrorFormat fast_decode_attention_format() {
    static const MirrorFormat format = [] {
        const auto* p = ::strix::levers::raw("STRIX_G4_DECODE_ATTN");
        if (!p || !*p || std::string_view(p) == "exact" || std::string_view(p) == "0" || std::string_view(p) == "off")
            return MirrorFormat::none;
        if (std::string_view(p) == fast_decode_attention_f16)
            return MirrorFormat::f16;
        if (std::string_view(p) == fast_decode_attention_kv8)
            return MirrorFormat::kv8;
        throw std::invalid_argument(std::string("STRIX_G4_DECODE_ATTN must be exact, ") + fast_decode_attention_f16 +
                                    " or " + fast_decode_attention_kv8);
    }();
    return format;
}
// Scratch: the rows' normed queries (rows x heads x 512 floats), then the tile partials.
std::size_t fast_decode_attention_scratch_bytes(std::uint32_t rows, std::uint32_t stride) {
    return std::size_t(fd_plan.scratch_bytes(rows, stride));
}
bool fast_decode_attention(const float* q, LinearView q_norm, const std::uint64_t* positions, const float* table,
                           const KvRead* reads, const Fp16MirrorRead* mirrors, std::uint32_t rows,
                           std::uint32_t head_count, std::uint32_t dim, std::uint32_t stride, float* out,
                           float* scratch, std::size_t scratch_bytes, std::uint32_t* failure, Queue queue,
                           bool parallel, bool bounded, bool intervals, MirrorFormat format, A8Rows quant) {
    valid_rows(rows);
    if (format == MirrorFormat::none || dim != fd_dim || !head_count || head_count % group || head_count / group > kv_heads || !q_norm.data ||
        !mirrors || !scratch || !stride || stride > max_positions)
        return false;
    const unsigned tiles = (stride + fd_tile - 1U) / fd_tile;
    const std::size_t query_floats = std::size_t(rows) * head_count * fd_dim;
    if ((query_floats + std::size_t(rows) * (head_count / group) * tiles * fd_partial) * sizeof(float) > scratch_bytes)
        return false;
    float* queries = scratch;
    float* partials = scratch + query_floats;
    const bool quantize = quant.codes && quant.width == head_count * dim && dim % 256U == 0;
    const auto stream = static_cast<hipStream_t>(queue);
    hipLaunchKernelGGL(fd_query_kernel, dim3(rows * head_count), dim3(32), 0, stream, q, q_norm, positions, table,
                       head_count, queries, parallel, bounded, intervals, failure);
    launch_checked();
    if (format == MirrorFormat::f16)
        hipLaunchKernelGGL(HIP_KERNEL_NAME(sd::split_kernel<FastDecodePolicy, MirrorFormat::f16>), dim3(rows * (head_count / group), tiles),
                           dim3(fd_threads), 0, stream, queries, reads, mirrors, head_count, partials, failure);
    else
        hipLaunchKernelGGL(HIP_KERNEL_NAME(sd::split_kernel<FastDecodePolicy, MirrorFormat::kv8>), dim3(rows * (head_count / group), tiles),
                           dim3(fd_threads), 0, stream, queries, reads, mirrors, head_count, partials, failure);
    launch_checked();
    if (quantize)
        hipLaunchKernelGGL(HIP_KERNEL_NAME(sd::merge_kernel<FastDecodePolicy, FastDecodeOutput<true>>), dim3(rows * head_count, fd_slices), dim3(fd_threads), 0,
                           stream, reads, head_count, tiles, partials, out, failure, FastDecodeOutput<true>{quant});
    else
        hipLaunchKernelGGL(HIP_KERNEL_NAME(sd::merge_kernel<FastDecodePolicy, FastDecodeOutput<false>>), dim3(rows * head_count, fd_slices), dim3(fd_threads), 0,
                           stream, reads, head_count, tiles, partials, out, failure, FastDecodeOutput<false>{quant});
    launch_checked();
    return true;
}
} // namespace strix::gemma4::gpu
