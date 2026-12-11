#include "cuda_expert_prefetch.hpp"
#include "cuda_route_topk.hpp"
#include "strix/moe/route_policy.hpp"

#include <bit>
#include <cmath>

#include <iostream>
#include <stdexcept>
#include <string_view>

namespace {

using namespace strix::exec;

void require(bool valid, const char* message) {
    if (!valid) throw std::runtime_error(message);
}

KernelBinding leaf(PdlWait wait, PdlOptOut reason = PdlOptOut::none) {
    KernelBinding binding;
    binding.fn = +[](std::span<const std::byte>, const Grid&, void*) {
        throw std::logic_error("planning executed a kernel thunk");
    };
    binding.identity = binding.exact_identity = "test-cuda-pdl-leaf";
    binding.grid = {{1U, 1U, 1U}, {32U, 1U, 1U}, 0U};
    binding.predicted.launches = 1U;
    binding.pdl = {wait, reason};
    return binding;
}

void expect_edge(const std::vector<CudaNodeBinding>& nodes, std::size_t index, CudaEdgeKind kind) {
    require(nodes.at(index).after == std::vector<CudaDependency>{{index - 1U, kind}},
            "unexpected CUDA PDL predecessor or edge kind");
}

void plans_default_to_pdl() {
    using enum CudaEdgeKind;
    CudaProgramRecipe recipe;
    recipe.kernel(leaf(PdlWait::before_step_io));
    recipe.kernel(leaf(PdlWait::before_step_io));
    recipe.kernel(leaf(PdlWait::absent, PdlOptOut::kernel_without_wait));
    recipe.kernel(leaf(PdlWait::before_step_io));
    recipe.kernel(leaf(PdlWait::before_step_io, PdlOptOut::legacy_schedule));
    unsigned cleared{};
    recipe.clear({&cleared, sizeof(cleared), 0});
    recipe.kernel(leaf(PdlWait::before_step_io));

    const auto compiled = recipe.compile(ProgramKey{}, CudaReadback::executor);
    const auto on = cuda_detail::capture_plan(compiled.program, compiled.binding, true);
    require(on.size() == 7 && on.front().after.empty() &&
            compiled.binding.nodes.size() == compiled.program.launches.size() &&
            on.size() == compiled.program.launches.size(), "invalid CUDA plan root or node count");
    for (const auto& node : compiled.program.launches)
        require(node.pdl.wait == PdlWait::before_step_io || node.pdl.opt_out != PdlOptOut::none,
                "planned leaf lacks its PDL contract or opt-out");
    require(compiled.program.launches[5].pdl.opt_out == PdlOptOut::native_transfer,
            "native transfer lacks its completion contract");
    expect_edge(on, 1, programmatic);
    expect_edge(on, 2, completion);
    expect_edge(on, 3, programmatic);
    expect_edge(on, 4, completion);
    expect_edge(on, 5, completion);
    expect_edge(on, 6, completion);

    const auto off = cuda_detail::capture_plan(compiled.program, compiled.binding, false);
    require(off.size() == on.size() && off.front().after.empty(), "capability fallback changed the CUDA root or size");
    for (std::size_t i = 1; i < off.size(); ++i) expect_edge(off, i, completion);

    CudaProgramRecipe tapped(true);
    tapped.kernel(leaf(PdlWait::before_step_io));
    tapped.kernel(leaf(PdlWait::before_step_io));
    ProgramKey tapped_key{};
    tapped_key.tap = true;
    const auto eager = tapped.compile(tapped_key, CudaReadback::executor);
    expect_edge(eager.binding.nodes, 1, completion);
}

void expect_rejection(auto add_leaf, std::string_view diagnostic) {
    CudaProgramRecipe recipe;
    try {
        add_leaf(recipe);
    } catch (const std::invalid_argument& error) {
        require(std::string_view(error.what()).find(diagnostic) != std::string_view::npos,
                "wrong CUDA PDL rejection diagnostic");
        return;
    }
    throw std::runtime_error("invalid CUDA PDL kernel accepted by the recipe");
}

void sidecar_waits_before_history_reuse() {
    using enum CudaEdgeKind;
    CudaProgramRecipe recipe;
    const auto waited = leaf(PdlWait::before_step_io);
    recipe.kernel(waited);
    recipe.prefetch(leaf(PdlWait::absent));
    recipe.kernel(waited);
    expect_rejection([&](auto&) { (void)recipe.compile({}, CudaReadback::executor); }, "unjoined CUDA prefetch");
    recipe.join_prefetch();
    recipe.kernel(waited);
    const auto compiled = recipe.compile({}, CudaReadback::executor);
    const auto plan = cuda_detail::capture_plan(compiled.program, compiled.binding, true);
    require(plan.size() == 4U && plan.size() == compiled.program.launches.size(), "sidecar added a hidden graph node");
    require(plan[1].after == std::vector<CudaDependency>{{0, completion}} &&
            compiled.program.launches[1].stream == 1 &&
            compiled.program.launches[1].pdl.opt_out == PdlOptOut::cache_hint, "prefetch branch lost its source");
    require(plan[2].after == std::vector<CudaDependency>{{0, programmatic}} &&
            plan[3].after == std::vector<CudaDependency>{{2, programmatic}, {1, completion}},
            "cache branch changed the main chain or lost the join");
    const auto off = cuda_detail::capture_plan(compiled.program, compiled.binding, false);
    require(off[3].after == std::vector<CudaDependency>{{2, completion}, {1, completion}},
            "PDL off dropped a cross-stream dependency");

    CudaProgramRecipe plain;
    for (unsigned i = 0; i < 3U; ++i) plain.kernel(waited);
    const auto baseline = plain.compile({}, CudaReadback::executor);
    require(compiled.program.numerical_identity &&
            compiled.program.numerical_identity == baseline.program.numerical_identity &&
            compiled.program.identity != baseline.program.identity, "cache hint changed numerical identity");

    using cuda_decode::expert_prefetch_lines;
    static_assert(expert_prefetch_lines(8U, 1U << 20U, 1U << 20U) == 64U);
    static_assert(expert_prefetch_lines(0U, 1U << 20U, 1U << 20U) == 0U);
    static_assert(expert_prefetch_lines(8U, 1024, 1U << 20U) == 0U);
}

struct RouteFixture {
    static constexpr auto value = strix::moe::route_policy_named("sigmoid", true, "float_serial",
                                                                "selection", 32, 8, true, true, 1e-20F, 8.0F);
};

struct HostMath {
    static float exp(float x) { return std::exp(x); }
};

void fused_route_matches_split() {
    using namespace strix::moe;
    require(cuda_decode::plan_route_topk(cuda_decode::route_topk_identity("fixture")), "ordered router pipe did not fuse");
    constexpr auto p = RouteFixture::value;
    alignas(16) std::array<std::uint16_t, 8U * p.experts> weights{};
    alignas(16) std::array<float, 8> input{0.25F, 0.5F, 1.0F, -0.5F, 2.0F, 0.5F, -1.0F, -0.75F};
    std::array<float, p.experts> logits{}, bias{}, scores{}, choices{};
    std::array<unsigned, p.top_k> a{}, b{};
    std::array<float, p.top_k> aw{}, bw{};
    unsigned arrivals = 0U, status = 0U;
    CudaProgramRecipe recipe;
    require(cuda_decode::lower_route_topk(recipe,
        {weights.data(), input.data(), 8U, p.experts, logits.data(), &arrivals, bias.data(), b.data(), bw.data(), &status},
        [](const auto&) {
            auto binding = leaf(PdlWait::before_step_io);
            binding.identity = cuda_decode::route_topk_identity("fixture");
            return binding;
        }), "fused router binding declined");
    const auto compiled = recipe.compile({}, CudaReadback::executor);
    require(compiled.binding.nodes.size() == 1U && compiled.program.launches.size() == 1U,
            "fused projection and selector must issue one node");

    for (unsigned pattern = 0; pattern < 3U; ++pattern) {
        for (unsigned e = 0; e < p.experts; ++e) {
            weights[e * 8U] = pattern == 0U ? std::uint16_t{0x3f80} :
                static_cast<std::uint16_t>(0x3f80U + (e * 61U) % 128U);
            bias[e] = pattern == 2U ? static_cast<float>(static_cast<int>(e % 13U) - 6) * 0.125F : 0.0F;
        }
        const auto logit = [&](unsigned e) {
            float sum = 0.0F;
            for (std::size_t i = 0; i < input.size(); ++i)
                sum += std::bit_cast<float>(static_cast<unsigned>(weights[e * input.size() + i]) << 16U) * input[i];
            return sum;
        };
        for (unsigned e = 0; e < p.experts; ++e) logits[e] = logit(e);
        for (unsigned e = 0; e < p.experts; ++e) scores[e] = sigmoid_score<HostMath>(logits[e]);
        route_select_ref(p, scores, bias, a, aw);
        // The fused arrival order is irrelevant. Selection starts after every
        // tile has published its scores and uses the same expert indices.
        for (unsigned e = p.experts; e-- > 0U;) {
            const auto pair = route_sigmoid_score_pair<HostMath>(logit(e), bias[e]);
            scores[e] = pair.unbiased;
            choices[e] = pair.biased;
        }
        route_score_planes_ref<RouteFixture>(RouteScorePlanes<1>{scores.data(), choices.data()}, b, bw);
        require(a == b, "router fusion changed top-k IDs");
        for (unsigned k = 0; k < p.top_k; ++k) {
            require(std::bit_cast<unsigned>(aw[k]) == std::bit_cast<unsigned>(bw[k]), "router fusion changed weight bits");
            if (pattern == 0U) require(b[k] == k, "router fusion did not break ties by ascending expert ID");
        }
    }
    std::cout << "PASS fused route top-k host (ties and weight bits)\n";
}

void rejects_invalid_policy() {
    expect_rejection([](auto& recipe) { recipe.kernel(leaf(PdlWait::absent)); },
                     "requires a grid dependency wait");
    expect_rejection([](auto& recipe) { recipe.kernel(leaf(PdlWait::undeclared)); },
                     "requires a grid dependency wait");
    expect_rejection([](auto& recipe) {
        recipe.kernel(leaf(PdlWait::absent, static_cast<PdlOptOut>(255U)));
    }, "invalid CUDA PDL opt-out reason");
    expect_rejection([](auto& recipe) {
        recipe.kernel(leaf(PdlWait::before_step_io, PdlOptOut::kernel_without_wait));
    }, "opt-out requires a body without");
    expect_rejection([](auto& recipe) {
        recipe.kernel(leaf(PdlWait::absent, PdlOptOut::kernel_without_wait), true);
    }, "conflicts with the kernel wait contract");
}

}  // namespace

int main() {
    try {
        plans_default_to_pdl();
        rejects_invalid_policy();
        sidecar_waits_before_history_reuse();
        fused_route_matches_split();
        std::cout << "PASS exec PDL default plan\n";
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
