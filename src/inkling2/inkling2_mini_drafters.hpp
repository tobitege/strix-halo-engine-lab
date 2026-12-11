#pragma once

// Inkling tensor validation and model asset names for the shared drafter resolver.

#include "strix/model_data/inkling2_mini.hpp"
#include "strix/spec/selector/chain_arm.hpp"
#include "strix/spec/dflash/dflash_drafter.hpp"
#include "strix/spec/draft/adaptive_draft.hpp"
#include "inkling2_mini_dspark_taps.hpp"
#include "inkling2_mini_weight_options.hpp"
#include "spec/dflash/dflash_rows.hpp"
#include "spec/dflash/resident_plan.hpp"

#include <algorithm>
#include <filesystem>
#include <functional>
#include <limits>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace strix::inkling2 {

[[nodiscard]] inline std::string mini_dflash_config_problem(const spec::dflash::Config& c) {
    if (c.hidden != kHiddenWidth) return "hidden width differs from the target";
    if (c.mask_token >= kVocabulary || c.vocab < kOutputVocabulary) return "vocabulary differs from the target";
    if (!std::ranges::equal(c.target_layers, MiniDSparkTapPlan::visits)) return "tap visits differ from the tap plan";
    try {
        (void)spec::dflash::ResidentPlan(c, kOutputVocabulary, c.block, spec::dflash::row_ops::kMaxTopK, true);
        return {};
    } catch (const std::invalid_argument& error) {
        return error.what();
    }
}

// Used by both CLI and service before allocating the drafter. Check the
// tensor schema as well as the shape so an incompatible default can decline.
[[nodiscard]] inline std::string mini_dflash_asset_problem(const std::filesystem::path& path) {
    try {
        if (std::filesystem::is_regular_file(path))
            return mini_dflash_config_problem(spec::dflash::open_asset(path).config);
        auto config = spec::dflash::load_config(path);
        if (auto problem = mini_dflash_config_problem(config); !problem.empty()) return problem;
        (void)spec::dflash::open_lookup(config, path);
        return {};
    } catch (const std::exception& error) {
        return error.what();
    }
}

[[nodiscard]] inline spec::AdaptiveDraftPolicy mini_adaptive_draft(profile::Name tier) {
    namespace data = model_data::inkling2_mini::drafter::policy::adaptive;
    const auto* setting = envcfg::text(spec::kAdaptiveDraftControl);
    const auto* table = envcfg::text(spec::kAdaptiveTableControl);  // declared (default) | verify
    return spec::resolve_adaptive_draft(setting ? setting : "", profile::includes_fast(tier),
        data::block_rows, data::sidecar_from, mini_depth_by_live(tier).rows, table ? table : "");
}

[[nodiscard]] inline std::vector<spec::ChainArm> mini_draft_arms(spec::ChainDrafter* sidecar,
    spec::ChainDrafter* block, bool block_wins_ties, bool hip) {
    const auto order = mini_arm_order(hip);
    std::vector<spec::ChainArm> arms;
    if (block && order.block_first) arms.push_back({block, "dflash2", 0.0, block_wins_ties});
    if (sidecar) arms.push_back({sidecar, "dspark", 0.0, false,
        block && order.block_first ? order.sidecar_probe_max_tokens : std::numeric_limits<double>::infinity()});
    if (block && !order.block_first) arms.push_back({block, "dflash2", 0.0, block_wins_ties});
    if (!arms.empty() && model_data::inkling2_mini::drafter::policy::lookup) arms.push_back({nullptr, "lookup"});
    for (auto& arm : arms) {
        if (arm.chain) arm.kind = arm.chain == block ? spec::DraftArmKind::block : spec::DraftArmKind::sidecar;
    }
    return arms;
}

[[nodiscard]] constexpr bool mini_resident_block_default(bool hip) noexcept {
    namespace route = model_data::inkling2_mini::drafter::policy::resident_block;
    return hip ? route::hip : route::cuda;
}

// Served cohort bindings per backend (engine data, scheduling only: the ids do not depend on them).
// HIP binds the measured cohort block route and the speculation floor in FAST/TURBO. CUDA keeps the incumbent
// served route for a named drafter (named-only served block, the price decides each width, no floor); an installed
// drafter takes the measured cohort route (resident block; as chain arm 0 it decoded C1 68.9 vs 95.5 tok/s). With
// the floor on too, zero-flag FAST lost C8 -29 % / C32 -18 % / C64 -53 % against it (RTX receipts 12-04, ids equal), the
// floor drafting unquoted wide rounds at 7.2-7.4 ms/token against plain 0.93-1.33. The command line keeps its
// singleton route. STRIX_SERVE_BLOCK_ROUTE and STRIX_SERVE_SPEC_FLOOR override either binding.
[[nodiscard]] constexpr bool mini_served_measured_cohort(bool hip) noexcept { return hip; }
// `wide_verify`: the backend serves verify passes above the verify rows graphed (HIP always; CUDA with the wide mixed
// verify graphs, the FAST/TURBO default since gap-c64spec). Without them the CUDA floor lost (receipts above).
[[nodiscard]] constexpr bool mini_served_speculation_floor(bool wide_verify, bool windows, profile::Name tier) noexcept {
    return wide_verify && windows && (tier == profile::Name::fast || tier == profile::Name::turbo);
}
// Fixed served depth band (serve::CohortConfig::fixed_depth_rows), models/inkling2-mini.toml
// [drafter.policy.fixed_depth_rows]: CUDA FAST/TURBO batched rounds with the wide verify graphs (a fixed C8 round is 64
// rows, above the verify rows). HIP keeps the price (the fixed depth lost C8 in its wide leave-one-out); EXACT never.
[[nodiscard]] constexpr std::uint32_t mini_served_fixed_depth_rows(bool hip, bool batched_wide_verify,
                                                                   profile::Name tier) noexcept {
    return !hip && batched_wide_verify && (tier == profile::Name::fast || tier == profile::Name::turbo)
        ? static_cast<std::uint32_t>(model_data::inkling2_mini::drafter::policy::fixed_depth_rows::cuda) : 0U;
}

using MiniDrafterRequest = spec::dflash::DrafterPairRequest;
using MiniDrafters = spec::dflash::DrafterPair;

inline constexpr weight::LocalCheckpointLayout kMiniCheckpointLayout{
    model_data::inkling2_mini::name, model_data::inkling2_mini::assets::checkpoint_repo,
    model_data::inkling2_mini::assets::checkpoint_shard};

[[nodiscard]] inline MiniDrafters mini_resolve_drafters(const MiniDrafterRequest& request,
    const std::filesystem::path& checkpoint, const spec::dflash::DrafterProblem& block_problem,
    const spec::dflash::DrafterProblem& sidecar_problem) {
    namespace data = model_data::inkling2_mini::drafter::policy;
    return spec::dflash::resolve_drafter_pair(request, checkpoint, data::block_drafter, data::drafter,
        kMiniCheckpointLayout.name, weight::local_assets::repo_basename(kMiniCheckpointLayout.repo), data::block_drafter_repo,
        block_problem, sidecar_problem);
}

}  // namespace strix::inkling2
