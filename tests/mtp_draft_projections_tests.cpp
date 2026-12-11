// Drafter projection storage (strix/spec/mtp/mtp_draft_projections.hpp) and the registry bundle's min-p switch
// (STRIX_MTP_PROFILE_MIN_P, apps/qwen_mtp_bundle.hpp). Both change proposals only; the invariants checked here are
// that every reader resolves the same policy from the same input and that the min-p switch reaches the bundle.
#include "../apps/qwen_effective_config.hpp"
#include "strix/spec/mtp/mtp_draft_projections.hpp"

#include <algorithm>
#include <cstdlib>
#include <iostream>
#include <stdexcept>
#include <string>

using namespace strix;
using namespace strix::decode_cli;
namespace {
void require(bool v, const char* why) {
    if (!v) throw std::runtime_error(why);
}
void env(const char* key, const std::string& value) {
#ifdef _WIN32
    _putenv_s(key, value.c_str());
#else
    if (value.empty()) unsetenv(key);
    else setenv(key, value.c_str(), 1);
#endif
}
std::string option(const MtpBundleArguments& bundle, std::string_view key) {
    const auto it = std::ranges::find(bundle.argv, key);
    require(it != bundle.argv.end() && std::next(it) != bundle.argv.end(), "bundle option is present");
    return *std::next(it);
}
}  // namespace

int main() try {
    using spec::MtpDraftProjections;
    constexpr auto loaded = MtpDraftProjections::loaded, q4 = MtpDraftProjections::q4_0;
    // Parse: unset and empty keep the target's default; "0" the loaded storage; any other value the Q4_0 copies.
    static_assert(spec::parse_mtp_draft_projections(nullptr, loaded) == loaded);
    static_assert(spec::parse_mtp_draft_projections("", q4) == q4);
    static_assert(spec::parse_mtp_draft_projections("0", q4) == loaded);
    static_assert(spec::parse_mtp_draft_projections("1", loaded) == q4);
    static_assert(spec::mtp_draft_projections_name(loaded) != spec::mtp_draft_projections_name(q4));

    // Target data: Qwen4 measured the loaded Q8_0; every other drafter keeps the incumbent Q4_0 copies.
    static_assert(mtp_qwen4_35b_a3b_target.draft_projections == loaded);
    static_assert(mtp_flash_next_target.draft_projections == spec::mtp_draft_projections_incumbent);
    static_assert(spec::mtp_draft_projections_incumbent == q4);
    for (const auto& profile : mtp_draft_profiles)
        require(profile.target.draft_projections ==
                    (profile.target.architecture == mtp_qwen4_35b_a3b_target.architecture &&
                     profile.target.hidden == mtp_qwen4_35b_a3b_target.hidden ? loaded : q4),
                "each registry drafter carries its target's projection storage");

    // The binding's resolver (CLI and cohort draft chains, prefix-state cache identity): profile by sidecar
    // SHA-256 -> its target default, any other sidecar the incumbent; the environment overrides and is recorded.
    MtpCliOptions qwen4;
    qwen4.sidecar_sha256 = std::string(find_mtp_draft_profile("qwen4-1207")->sidecar_sha256);
    MtpCliOptions other;
    other.sidecar_sha256 = std::string(64, 'c');
    env(spec::mtp_draft_projections_env, "");
    require(mtp_draft_projections(qwen4) == loaded, "Qwen4 default = loaded Q8_0");
    require(mtp_draft_projections(other) == q4, "an unprofiled sidecar keeps the incumbent");
    env(spec::mtp_draft_projections_env, "1");
    require(mtp_draft_projections(qwen4) == q4, "STRIX_MTP_DRAFT_Q4_ALL=1 restores the Q4_0 copies");
    require(envcfg::describe().find("env STRIX_MTP_DRAFT_Q4_ALL 1 (set)") != std::string::npos,
            "the resolved storage is recorded for the effective config");
    env(spec::mtp_draft_projections_env, "0");
    require(mtp_draft_projections(other) == loaded, "STRIX_MTP_DRAFT_Q4_ALL=0 keeps the loaded storage");
    env(spec::mtp_draft_projections_env, "");

    // STRIX_MTP_PROFILE_MIN_P replaces the profile's HIP min-p in the registry bundle (and so its identity text).
    MtpProfileBundleInputs inputs;
    inputs.sidecar = "qwen4-35b-a3b-mtp-1207-q8_0.gguf";
    inputs.target_sha256 = std::string(64, 'a');
    inputs.target_content = std::string(64, 'b');
    const auto* profile = find_mtp_draft_profile("qwen4-1207");
    require(profile != nullptr, "the qwen4-1207 profile exists");
    env("STRIX_MTP_PROFILE_MIN_P", "");
    const auto incumbent = option(profile_mtp_bundle_arguments(*profile, inputs), "--mtp-spec-min-p");
    require(std::stof(incumbent) == profile->hip_min_probability, "unset keeps the profile min-p");
    env("STRIX_MTP_PROFILE_MIN_P", "0.25");
    require(option(profile_mtp_bundle_arguments(*profile, inputs), "--mtp-spec-min-p") == "0.25", "override reaches the bundle");
    env("STRIX_MTP_PROFILE_MIN_P", "0");
    require(option(profile_mtp_bundle_arguments(*profile, inputs), "--mtp-spec-min-p") == "0", "0 = no confidence cut");
    bool refused = false;
    env("STRIX_MTP_PROFILE_MIN_P", "1.5");
    try {
        (void)profile_mtp_bundle_arguments(*profile, inputs);
    } catch (const std::invalid_argument&) {
        refused = true;
    }
    require(refused, "a min-p outside [0, 1] is refused");
    env("STRIX_MTP_PROFILE_MIN_P", "");

    // FAST-tier min-p (MtpDraftProfile::hip_min_probability_fast): only FAST, greedy, the single-request route and no
    // STRIX_MTP_PROFILE_MIN_P; every other tier and route keeps the profile's hip_min_probability.
    using Tier = strix::qwen::profile::Name;
    const auto& q1207 = *profile;
    const auto fast = mtp_profile_tier_min_probability(q1207, Tier::fast, true, true, false);
    require(fast && *fast == q1207.hip_min_probability_fast && *fast < q1207.hip_min_probability,
            "qwen4-1207 FAST single-request greedy takes its measured FAST min-p");
    require(!mtp_profile_tier_min_probability(q1207, Tier::turbo, true, true, false) &&
                !mtp_profile_tier_min_probability(q1207, Tier::standard, true, true, false),
            "EXACT and TURBO keep the profile min-p (measured slower with the FAST value)");
    require(!mtp_profile_tier_min_probability(q1207, Tier::fast, false, true, false),
            "served cohorts keep the profile min-p (not measured there)");
    require(!mtp_profile_tier_min_probability(q1207, Tier::fast, true, false, false),
            "sampled decoding keeps the profile min-p");
    require(!mtp_profile_tier_min_probability(q1207, Tier::fast, true, true, true),
            "STRIX_MTP_PROFILE_MIN_P wins");
    require(!mtp_profile_tier_min_probability(*find_mtp_draft_profile("base"), Tier::fast, true, true, false),
            "Flash Next keeps its registered min-p");
} catch (const std::exception& error) {
    std::cerr << "mtp draft projections tests failed: " << error.what() << '\n';
    return 1;
}
