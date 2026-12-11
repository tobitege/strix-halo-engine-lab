#pragma once
// Top-k values the CUDA microscaled R1 packed step (moe_microscaled_step.cu) and pipe (moe_r1_pipe.cuh) are
// instantiated for. The set is a kernel decision of the shared core; a model binds it from its engine adapter by
// checking its descriptor's moe top_k against StepTopK::admits (bound today by src/inkling2/inkling2_mini_config.hpp,
// whose kExpertsPerToken the decode lowering also checks against exec::cuda_decode::kPackedExpertsPerToken). A model
// with another top_k joins the set and gets its own instantiation and identity; any other value declines (admits()
// false), never runs as another k.
// Host only.
#include <cstddef>
#include <string_view>
#include <type_traits>

namespace strix::cuda::core::r1_bound {

template <unsigned... K>
struct TopKSet {
    static_assert(sizeof...(K) > 0U && ((K > 0U && K <= 32U) && ...));
    static constexpr bool admits(unsigned k) { return ((k == K) || ...); }
    // f(std::integral_constant<unsigned, K>) for the member equal to k; `none` when k is not a member.
    template <class R, class F>
    static R dispatch(unsigned k, R none, F&& f) {
        R result = none;
        (void)((k == K ? (result = f(std::integral_constant<unsigned, K>{}), true) : false) || ...);
        return result;
    }
};

// The instantiated top_k (one member today).
inline constexpr unsigned kStepTopK = 8U;
using StepTopK = TopKSet<kStepTopK>;

// The k of an identity token "k<digits>" delimited by '.' or '-' (for example "r1.k8.pipe",
// "...-gate-up-r1-k8-pipe-v1"); 0 when absent. Lets a fixed identity string be checked against the bound top_k.
constexpr unsigned identity_top_k(std::string_view id) {
    for (std::size_t i = 0; i + 1U < id.size(); ++i) {
        const bool start = i == 0U || id[i - 1U] == '.' || id[i - 1U] == '-';
        if (!start || id[i] != 'k' || id[i + 1U] < '0' || id[i + 1U] > '9') continue;
        unsigned k = 0U;
        std::size_t j = i + 1U;
        for (; j < id.size() && id[j] >= '0' && id[j] <= '9'; ++j) k = k * 10U + unsigned(id[j] - '0');
        if (j == id.size() || id[j] == '.' || id[j] == '-') return k;
    }
    return 0U;
}
static_assert(identity_top_k("r1.k3.pipe") == 3U && identity_top_k("down-combine-k12-x3-r") == 12U &&
              identity_top_k("r1.conv4_residual") == 0U);

}  // namespace strix::cuda::core::r1_bound
