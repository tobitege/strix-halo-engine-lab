#pragma once

#include "cuda_program_recipe.hpp"
#include "moe_core/device_grouped_plan.hpp"
#include "strix/decode_weight_sweep.hpp"

#if defined(__CUDACC__) && !defined(__HIPCC__)
#include "cuda/core/expert_prefetch.cuh"
#include "strix/device/runtime.hpp"

#include <cstring>
#endif

namespace strix::exec::cuda_decode {

using moe_core::device_grouped::ExpertWeights;
using weight::microscaled::MatrixFormat;

struct ExpertPrefetch {
    const ExpertWeights* matrices;
    const unsigned* predicted_ids;
    unsigned experts, top_k;
    MatrixFormat format;
    unsigned lines_per_plane;
};

inline constexpr std::size_t expert_prefetch_line_bytes = 128U;
inline constexpr unsigned expert_prefetch_planes = 4U;

[[nodiscard]] constexpr unsigned expert_prefetch_lines(unsigned top_k, std::size_t requested, std::size_t cache_bytes) {
    if (top_k == 0U) return 0U;
    const auto bytes = decode::readahead_budget(requested, cache_bytes);
    return static_cast<unsigned>(std::min<unsigned long long>(
        bytes / (expert_prefetch_line_bytes * expert_prefetch_planes * top_k), 0xffffffffULL));
}

[[nodiscard]] constexpr Grid expert_prefetch_grid(unsigned top_k) {
    return {{top_k, 1U, 1U}, {128U, 1U, 1U}, 0U};
}

#if defined(__CUDACC__) && !defined(__HIPCC__)
[[nodiscard]] inline KernelBinding bind(const ExpertPrefetch& args) {
    if (!args.matrices || !args.predicted_ids || args.top_k == 0U || args.top_k > args.experts ||
        args.lines_per_plane == 0U ||
        (args.format != MatrixFormat::nvfp4 && args.format != MatrixFormat::mxfp8))
        throw std::invalid_argument("invalid CUDA expert prefetch binding");
    KernelBinding result;
    result.fn = +[](std::span<const std::byte> bytes, const Grid& grid, void* stream) {
        if (bytes.size() != sizeof(ExpertPrefetch)) throw std::invalid_argument("invalid CUDA expert prefetch arguments");
        ExpertPrefetch a{};
        std::memcpy(&a, bytes.data(), sizeof(a));
        auto queue = static_cast<cudaStream_t>(stream);
        if (a.format == MatrixFormat::nvfp4)
            cuda_core::enqueue_expert_prefetch<MatrixFormat::nvfp4>(a.matrices, a.predicted_ids, a.experts,
                a.lines_per_plane, grid, queue);
        else
            cuda_core::enqueue_expert_prefetch<MatrixFormat::mxfp8>(a.matrices, a.predicted_ids, a.experts,
                a.lines_per_plane, grid, queue);
        device::native::check(cudaGetLastError(), "enqueue CUDA next-visit expert prefetch");
    };
    result.identity = "cuda-expert-l2-prefetch-v1";
    result.grid = expert_prefetch_grid(args.top_k);
    result.predicted.launches = 1U;
    const auto bytes = std::as_bytes(std::span(&args, 1U));
    result.args.assign(bytes.begin(), bytes.end());
    return result;
}
#endif

}  // namespace strix::exec::cuda_decode
