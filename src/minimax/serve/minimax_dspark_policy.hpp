#pragma once
#include "minimax/dspark/minimax_auto.hpp"
#include "strix/minimax/model_assets.hpp"
#include "strix/serve/json.hpp"
#include "strix/serve/pair_lane_spec.hpp"

#include <algorithm>
#include <string>
#include <string_view>

namespace strix::minimax::serve {
inline constexpr char kLaneSpecEnv[] = "STRIX_MM_SERVE_LANE_SPEC";

inline std::string serve_draft_dir(const std::string& model, std::string directory, bool exl3, dspark::Mode mode) {
    if (!directory.empty()) return directory;
    if (exl3) return model + "/dspark";
    if (mode == dspark::Mode::off) return {};
    return assets::discover_draft_dir(model).string();
}

struct PairDraftPolicy {
    strix::serve::PairLaneSpecSelection lanes;
    std::uint32_t inflight = 0;
    std::uint32_t cap = 0;
    const char* cap_refusal = nullptr;
};

// Both the dry-run resolver and the pair startup bind the same switches. The cap
// reaches the existing pair handshake as part of the effective context count.
template <class Env>
[[nodiscard]] PairDraftPolicy pair_draft_policy(Env env, std::uint32_t slots, dspark::Mode mode,
                                               dspark::Prior prior, bool assets_present) {
    namespace sv = strix::serve;
    const char* inflight = env("STRIX_MM_SERVE_DSPARK_INFLIGHT");
    const bool cohort = envcfg::parse_flag(env("STRIX_MM_SERVE_COHORT"), true, EnvFlagMatch::exact);
    const bool drafter_enabled = mode == dspark::Mode::on ||
        (mode == dspark::Mode::automatic && prior != dspark::Prior::unqualified_v1);
    const char* refusal = sv::pair_drafter_refusal(slots, cohort, drafter_enabled, assets_present,
                                                 !inflight || std::string_view(inflight) != "0");
    const auto lanes = sv::opt_in_pair_lane_spec(kLaneSpecEnv, env(kLaneSpecEnv), env(sv::kPairLaneSpecRegimeEnv), refusal);
    const auto configured = lanes.mode == sv::PairLaneSpec::legacy ? dspark::parse_inflight(inflight) :
        dspark::parse_inflight(inflight, sv::kPairLaneSpecSlots, slots);
    const auto cap = sv::pair_drafter_inflight_cap(env(sv::kDrafterInflightEnv));
    if (cap == 0U) return {lanes, configured};
    // An explicit plain arm owns the context policy. An explicit wide draft arm owns cohort selection.
    const char* cap_refusal = sv::pair_drafter_refusal(slots, cohort || lanes.mode == sv::PairLaneSpec::speculate,
        drafter_enabled && lanes.mode != sv::PairLaneSpec::plain, assets_present, configured != 0U);
    return {lanes, cap_refusal == nullptr ? std::min(cap, configured) : configured, cap, cap_refusal};
}

inline dspark::Mode dspark_mode_update(dspark::Mode current, const strix::serve::Json& body) {
    if (body.find("dspark") && body.find("dspark_mode"))
        throw std::invalid_argument("dspark and dspark_mode conflict");
    if (const auto* v = body.find("dspark")) {
        if (!v->is_bool()) throw std::invalid_argument("dspark: boolean required");
        return v->as_bool() ? dspark::Mode::on : dspark::Mode::off;
    }
    if (const auto* v = body.find("dspark_mode")) {
        if (!v->is_string()) throw std::invalid_argument("dspark_mode: off | auto | on");
        const auto& mode = v->as_string();
        if (mode != "off" && mode != "auto" && mode != "on")
            throw std::invalid_argument("dspark_mode: off | auto | on");
        return dspark::parse_mode(mode);
    }
    return current;
}
}  // namespace strix::minimax::serve
