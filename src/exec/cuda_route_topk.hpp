#pragma once

#include "cuda_program_recipe.hpp"
#include "strix/device/decode_geometry.hpp"
#include "strix/exec/compiler.hpp"

#if defined(__CUDACC__) && !defined(__HIPCC__)
#include "cuda/core/dense/route_topk.cuh"
#include "strix/device/runtime.hpp"

#include <cstring>
#endif

namespace strix::exec::cuda_decode {

struct FusedBf16Route {
    const std::uint16_t* weight;
    const float* input;
    unsigned hidden, experts;
    float* logits;
    unsigned* arrivals;
    const float* bias;
    unsigned* ids;
    float* weights;
    unsigned* status;
};

[[nodiscard]] inline std::string route_topk_identity(std::string_view route) {
    return "cuda-bf16-fp32-route-topk/" + std::string(route) + "/v1";
}

// A route is a grid-wide reduction. Use the planner's explicit pipe rule
// rather than treating top-k as a tile-local epilogue of projection.
[[nodiscard]] inline bool plan_route_topk(std::string_view fused_key) {
    constexpr std::array stages{
        graph::StageDecl{.id = "router-projection", .op = graph::Op::linear,
            .entry = "router-projection", .in = {"hidden"}, .out = "logits"},
        graph::StageDecl{.id = "router-top-k", .op = graph::Op::route,
            .entry = "router-top-k", .in = {"logits", "bias"}, .out = "experts", .reduce = true},
    };
    constexpr std::array<std::string_view, 2> jobs{"router-projection", "router-top-k"};
    const std::array packs{graph::PlanPack{graph::Pack::pipe, fused_key, jobs}};
    const auto plan = graph::launch_plan(graph::StageGraph{.before = stages}, graph::PlanRequest{.packs = packs});
    return plan.launches.size() == 1U && plan.launches.front().entry == fused_key &&
        plan.launches.front().stages.size() == jobs.size() && plan.kernel_count() == 1U;
}

[[nodiscard]] inline bool admits(const FusedBf16Route& args) {
    return args.weight && args.input && args.hidden != 0U && args.hidden % 8U == 0U &&
        reinterpret_cast<std::uintptr_t>(args.weight) % 16U == 0U &&
        reinterpret_cast<std::uintptr_t>(args.input) % 16U == 0U &&
        args.experts != 0U && args.experts % 32U == 0U && args.experts <= 1024U &&
        args.logits && args.arrivals && args.bias && args.ids && args.weights && args.status;
}

template <class Bind>
[[nodiscard]] bool lower_route_topk(CudaProgramRecipe& recipe, const FusedBf16Route& args, const Bind& bind) {
    if (!admits(args)) return false;
    auto binding = bind(args);
    if (!plan_route_topk(binding.identity)) return false;
    recipe.kernel(std::move(binding));
    return true;
}

#if defined(__CUDACC__) && !defined(__HIPCC__)
template <class Policy, class Math, class Traits>
[[nodiscard]] KernelBinding bind_route_topk(const FusedBf16Route& args, std::string_view route) {
    if (!admits(args) || args.experts != Policy::value.experts || route.empty())
        throw std::invalid_argument("invalid CUDA fused router binding");
    KernelBinding result;
    result.fn = +[](std::span<const std::byte> bytes, const Grid&, void* stream) {
        if (bytes.size() != sizeof(FusedBf16Route)) throw std::invalid_argument("invalid CUDA fused route arguments");
        FusedBf16Route route_args{};
        std::memcpy(&route_args, bytes.data(), sizeof(route_args));
        device::native::check(cuda_core::enqueue_route_topk<Policy, Math, Traits>(
            {route_args.weight, route_args.input, route_args.hidden, route_args.logits, route_args.arrivals},
            route_args.bias, route_args.ids, route_args.weights, route_args.status, static_cast<cudaStream_t>(stream)),
            "enqueue CUDA fused router top-k");
    };
    result.identity = route_topk_identity(route);
    result.exact_identity = result.identity;
    result.grid = cuda_core::route_topk_launch<Policy>();
    result.predicted.launches = 1U;
    result.pdl.wait = PdlWait::before_step_io;
    const auto bytes = std::as_bytes(std::span(&args, 1U));
    result.args.assign(bytes.begin(), bytes.end());
    return result;
}
#endif

}  // namespace strix::exec::cuda_decode
