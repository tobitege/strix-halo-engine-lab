#pragma once

#include "strix/env_flags.hpp"
#include "strix/model_data/inkling2_mini.hpp"
#include "strix/spec/block_parallel.hpp"

#include <algorithm>
#include <cstdint>
#include <vector>

namespace strix::inkling2 {

namespace mini_verify_data = model_data::inkling2_mini::drafter::policy::verify_bytes;
namespace mini_verify_dims = model_data::inkling2_mini::dims;
namespace mini_verify_loop = model_data::inkling2_mini::loop;
static_assert(mini_verify_data::moe_layers == mini_verify_dims::layers +
    (mini_verify_loop::last - mini_verify_loop::first + 1) * (mini_verify_loop::passes_native - 1));
inline constexpr spec::MoeVerifyBytes kMiniVerifyBytes{
    mini_verify_data::fixed_gb, mini_verify_data::per_row_gb, mini_verify_data::expert_gb,
    static_cast<std::uint32_t>(mini_verify_dims::experts), static_cast<std::uint32_t>(mini_verify_dims::top_k),
    static_cast<std::uint32_t>(mini_verify_data::moe_layers)
};

[[nodiscard]] inline std::vector<double> mini_verify_shape(std::uint32_t rows) {
    return rows > 1U && envcfg::flag("STRIX_SPEC_MOE_VERIFY_COST", false)
        ? spec::moe_verify_seed_shape(kMiniVerifyBytes, std::min(rows, spec::max_proposal + 1U))
        : std::vector<double>{};
}

} // namespace strix::inkling2
