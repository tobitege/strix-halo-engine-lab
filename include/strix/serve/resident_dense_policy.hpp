#pragma once

#include "strix/engine_profile.hpp"
#include "strix/env_flags.hpp"
#include "strix/exec/cohort_limits.hpp"
#include "strix/profile/all_on_tier.hpp"
#include "strix/serve/controller_fusion.hpp"
#include "strix/serve/resident_append_kind.hpp"
#include "strix/serve/resident_arithmetic.hpp"

#include <algorithm>
#include <cstdint>
#include <span>
#include <string_view>

namespace strix::serve {

enum class ResidentDenseRows { automatic, packed, tensor, packed_window };
enum class ResidentCudaDenseBand { off, all, rows32, rows33_to64, wide, automatic };
enum class ResidentCudaRouterBand { inherit, off, all, rows32, rows33_to64, rows32_to64 };
enum class ResidentCompactWeights { incumbent, all };

[[nodiscard]] constexpr ResidentCompactWeights resident_compact_weight_pass(
    bool compact, bool bf16, ResidentCompactWeights request, bool fixed_decode,
    ResidentAppendKind kind, unsigned rows, unsigned cohort_rows, unsigned legacy_max_rows) noexcept {
    using Format = ResidentCompactWeights;
    if (fixed_decode) return kind == ResidentAppendKind::prefill ? Format::incumbent : Format::all;
    if (!compact || request == Format::incumbent) return Format::incumbent;
    if (!bf16) return Format::all;
    const bool narrow = rows >= 1U && rows <= legacy_max_rows;
    const bool admitted = cohort_rows != 0U ? narrow && cohort_rows <= legacy_max_rows :
        kind == ResidentAppendKind::verify || (kind == ResidentAppendKind::decode && narrow);
    return admitted ? Format::all : Format::incumbent;
}

[[nodiscard]] inline bool resident_block_verify_dense_enabled() {
    static const bool enabled = envcfg::flag("STRIX_SERVE_BLOCK_VERIFY_DENSE", true, EnvFlagMatch::exact);
    return enabled;
}

struct ResidentDensePolicy {
    static constexpr unsigned short_rows = 32U;
    static constexpr unsigned narrow_candidate_rows = 64U;
    static constexpr unsigned wide_rows = exec::kCohortTableMaxRows;
    static constexpr auto cuda_candidate_control = "STRIX_SERVE_WIDE_DENSE_GEMM";
    static constexpr auto candidate_control = "STRIX_SERVE_WIDE_DENSE_GEMM_CANDIDATE";
    static constexpr auto cuda_candidate_identity = "resident-wide-dense-gemm-candidate@4";
    static constexpr auto candidate_identity = "resident-wide-dense-gemm-candidate@1";
    static constexpr auto hip_candidate_identity = "resident-hip-dense-gemm-candidate@5";

    static constexpr auto cuda_router_control = "STRIX_SERVE_CUDA_ROUTER_MMA";
    static constexpr auto cuda_router_identity = "resident-cuda-router-bf16-mma3@2";

    // Wide verify dense (strixgap-wide): HIP dense projections of verify passes wider than the tight-row height take
    // the fixed WMMA placement (weights read once per 64 rows instead of once per 16). FAST/TURBO only; it does not
    // touch candidate, so attention partition and every other width-dependent route keep their binding.
    static constexpr auto wide_verify_control = "STRIX_HIP_WIDE_VERIFY_FIXED_WMMA";
    static constexpr auto wide_verify_identity = "strix-hip-wide-verify-dense/v1";
    static constexpr unsigned tight_verify_rows = 16U;  // core::gemv_rows::max_rows (static_assert in resident_dense_rows)

    bool candidate = false;
    ResidentCudaDenseBand cuda_band = ResidentCudaDenseBand::off;
    bool hip = false;
    std::span<const profile::DecodeWidthBand> cuda_receipts{};
    std::string_view receipt_device{};
    ResidentCudaRouterBand cuda_router = ResidentCudaRouterBand::off;
    ResidentCudaControllerBand cuda_controller = ResidentCudaControllerBand::off;
    ResidentArithmeticPolicy arithmetic{};
    bool wide_fixed_wmma = false;  // see wide_verify_control; set by with_wide_verify only

    void bind_arithmetic(ResidentArithmeticPolicy policy, std::ostream& out) {
        arithmetic = policy;
        if (!arithmetic.allow_width_dependent_trial(cuda_router != ResidentCudaRouterBand::off, cuda_router_control, out))
            cuda_router = ResidentCudaRouterBand::off;
        // The fixed CUDA FAST grouped image (STRIX_CUDA_FAST_GROUPED_MOE=1) promises ids that do not depend on the
        // live width: every dense tensor band switches arithmetic at a row count (32/33), so it declines there
        // (STRIX_FAST_WIDTH_TRIALS=1 keeps it for qualification). Switch off: unchanged.
        if (!hip && arithmetic.cuda_fixed_grouped &&
            !arithmetic.allow_width_dependent_trial(cuda_candidate(), cuda_candidate_control, out)) {
            cuda_band = ResidentCudaDenseBand::off;
            cuda_receipts = {};
        }
    }

    [[nodiscard]] static constexpr ResidentDensePolicy resolve(profile::all_on::Tier tier, bool hip,
                                                               bool cuda_requested, bool candidate_requested,
                                                               ResidentCudaDenseBand band = ResidentCudaDenseBand::all,
                                                               std::span<const profile::DecodeWidthBand> receipts = {},
                                                               std::string_view device = {}) {
        return resolve(tier, hip, cuda_requested, candidate_requested, band, ResidentCudaRouterBand::inherit,
                       ResidentCudaControllerBand::off, receipts, device);
    }

    // Explicit CUDA router / controller bands (rt_ctrl); the band overload above inherits the router from the
    // candidate request and leaves the controller off.
    [[nodiscard]] static constexpr ResidentDensePolicy resolve(profile::all_on::Tier tier, bool hip,
                                                               bool cuda_requested, bool candidate_requested,
                                                               ResidentCudaDenseBand band,
                                                               ResidentCudaRouterBand router,
                                                               ResidentCudaControllerBand controller,
                                                               std::span<const profile::DecodeWidthBand> receipts = {},
                                                               std::string_view device = {}) {
        const bool lossy = tier == profile::all_on::Tier::fast || tier == profile::all_on::Tier::turbo;
        const bool cuda = lossy && !hip && cuda_requested && band != ResidentCudaDenseBand::off;
        if (router == ResidentCudaRouterBand::inherit)
            router = candidate_requested ? ResidentCudaRouterBand::rows32_to64 : ResidentCudaRouterBand::off;
        ResidentDensePolicy policy{lossy && candidate_requested, cuda ? band : ResidentCudaDenseBand::off, hip};
        if (policy.cuda_band == ResidentCudaDenseBand::automatic && !device.empty()) {
            for (const auto& receipt : receipts) {
                if (!qualified_cuda_band(receipt, device)) continue;
                policy.cuda_receipts = receipts;
                policy.receipt_device = receipt.device;
                break;
            }
        }
        policy.cuda_router = lossy && !hip ? router : ResidentCudaRouterBand::off;
        policy.cuda_controller = lossy && !hip ? controller : ResidentCudaControllerBand::off;
        return policy;
    }

    [[nodiscard]] static ResidentDensePolicy from_env(profile::all_on::Tier tier, bool hip,
                                                      std::span<const profile::DecodeWidthBand> receipts = {},
                                                      std::string_view device = {}) {
        const char* raw = envcfg::text(cuda_candidate_control);
        const std::string_view value = raw ? raw : "";
        auto band = ResidentCudaDenseBand::off;
        if (value.empty() || value == "auto") band = ResidentCudaDenseBand::automatic;
        else if (value == "1") band = ResidentCudaDenseBand::all;
        else if (value == "32") band = ResidentCudaDenseBand::rows32;
        else if (value == "64") band = ResidentCudaDenseBand::rows33_to64;
        else if (value == "1024") band = ResidentCudaDenseBand::wide;
        const auto candidate = envcfg::flag(candidate_control, false, EnvFlagMatch::exact);
        if (hip || tier == profile::all_on::Tier::exact)
            return resolve(tier, hip, band != ResidentCudaDenseBand::off, candidate, band, receipts, device)
                .with_wide_verify(tier, envcfg::flag(wide_verify_control, false, EnvFlagMatch::exact));
        const auto router = static_cast<ResidentCudaRouterBand>(
            envcfg::choice(cuda_router_control, {"inherit", "0", "1", "32", "64"}, 0));
        return resolve(tier, hip, band != ResidentCudaDenseBand::off, candidate, band,
                       router, resident_cuda_controller_band(), receipts, device);
    }

    [[nodiscard]] static ResidentDensePolicy for_resident_width(profile::all_on::Tier tier, bool hip, unsigned rows,
            std::span<const profile::DecodeWidthBand> receipts = {}, std::string_view device = {}) {
        return hip || rows >= kCudaControllerMinRows ? from_env(tier, hip, receipts, device) : ResidentDensePolicy{};
    }

    // HIP binds a single WMMA reduction at load. Only the CUDA trial uses a width band.
    [[nodiscard]] constexpr bool prefers_candidate(unsigned rows) const {
        return candidate && (hip ? rows != 0U : rows > short_rows);
    }

    [[nodiscard]] constexpr bool hip_fixed_wmma() const noexcept { return hip && candidate; }

    // Binds the wide verify bit: HIP and FAST/TURBO only (refused in EXACT, ids there stay bit-exact).
    [[nodiscard]] constexpr ResidentDensePolicy with_wide_verify(profile::all_on::Tier tier, bool requested) const noexcept {
        auto policy = *this;
        policy.wide_fixed_wmma = requested && hip &&
            (tier == profile::all_on::Tier::fast || tier == profile::all_on::Tier::turbo);
        return policy;
    }
    // The policy one pass's dense projections see: the wide bit survives only in verify passes.
    [[nodiscard]] constexpr ResidentDensePolicy for_dense_pass(bool verify) const noexcept {
        auto policy = *this;
        policy.wide_fixed_wmma = wide_fixed_wmma && verify;
        return policy;
    }
    // Dense projections only: the fixed WMMA placement for this call height.
    [[nodiscard]] constexpr bool hip_dense_fixed_wmma(unsigned rows) const noexcept {
        return hip_fixed_wmma() || (hip && wide_fixed_wmma && rows > tight_verify_rows);
    }

    // A prompt row is projected in a call whose height follows the schedule (prompt pieces, tails, rows riding in a
    // mixed pass), so under the fixed identity every call height binds it: no height cutoff and no operand-image route
    // with other bits. Otherwise the same prompt row stores fixed bits in a short call and incumbent bits in a tall one,
    // and its KV (and every later token of that request) follows how the scheduler cut the prompt.
    [[nodiscard]] constexpr bool hip_fixed_rows(unsigned rows) const noexcept { return hip_fixed_wmma() && rows != 0U; }
    [[nodiscard]] constexpr bool hip_prompt_image_routes() const noexcept { return !hip_fixed_wmma(); }

    // Routed experts of decode / verify rows. The grouped expert tiles start at a row count
    // (moe_core::expert_batch_decode::admit_packed_rows, kWidePackedMinRows) and below it the rows take the one-row R1
    // launches, so a routed row's bits followed the live width (C32 trace @4: first anchored breaks between wo and the
    // next layer at widths 4|16 and 8|7). Under the fixed identity every width keeps the one-row R1 arithmetic (the rows
    // and cohort launches store each row's one-row bits); otherwise the grouped tiles stay as they are.
    [[nodiscard]] constexpr bool hip_grouped_expert_decode() const noexcept { return !hip_fixed_wmma(); }

    // Fused BF16 router + top-k (moe_core::try_enqueue_*bf16_route_topk) runs the tight per-output sweep, the same
    // bits as the separate tight router only. Under the fixed WMMA candidate the separate router runs the fixed
    // WMMA rows, so the fused entries stand down and both settings launch the same router: ids equal fused/unfused.
    [[nodiscard]] constexpr bool hip_fused_router() const noexcept { return !hip_fixed_wmma(); }

    // HIP controller rows. Packed decode/verify runs the fused tight controller at every row count up to the cohort
    // table: its per-row reduction does not depend on the live width, so the fixed WMMA dense identity keeps it too
    // (its separate launches cost 22.4 / 39.4 / 75.6 us against 15.5 / 22.3 / 32.1 fused at rows 1 / 8 / 16,
    // core/controller_block_plan.hpp). Tiled controller epilogues stay off packed decode.
    [[nodiscard]] static constexpr bool hip_controller_tiled(bool packed_decode) noexcept { return !packed_decode; }
    [[nodiscard]] static constexpr unsigned hip_controller_fused_rows(bool packed_decode, unsigned tiled_rows) noexcept {
        return hip_controller_tiled(packed_decode) ? tiled_rows : wide_rows;
    }

    [[nodiscard]] constexpr const char* candidate_name() const {
        return candidate ? (hip ? hip_candidate_identity : candidate_identity) : "off";
    }

    [[nodiscard]] constexpr bool prefers_cuda_router(unsigned rows) const {
        if (rows < short_rows || rows > wide_rows) return false;
        if (cuda_router == ResidentCudaRouterBand::all) return true;
        if (rows > narrow_candidate_rows) return false;
        return cuda_router == ResidentCudaRouterBand::rows32_to64 ||
            cuda_router == (rows == short_rows ? ResidentCudaRouterBand::rows32 : ResidentCudaRouterBand::rows33_to64);
    }

    [[nodiscard]] constexpr bool prefers_cuda_controller(ResidentAppendKind kind, unsigned rows) const {
        return kind != ResidentAppendKind::prefill && cuda_controller_band_admits(cuda_controller, rows);
    }

    [[nodiscard]] constexpr bool cuda_candidate() const {
        return cuda_band == ResidentCudaDenseBand::automatic ? !cuda_receipts.empty()
                                                           : cuda_band != ResidentCudaDenseBand::off;
    }

    [[nodiscard]] constexpr bool prefers_cuda_tensor(unsigned rows) const {
        if (rows < short_rows || rows > wide_rows) return false;
        switch (cuda_band) {
        case ResidentCudaDenseBand::off: return false;
        case ResidentCudaDenseBand::all: return true;
        case ResidentCudaDenseBand::rows32: return rows == short_rows;
        case ResidentCudaDenseBand::rows33_to64: return rows > short_rows && rows <= narrow_candidate_rows;
        case ResidentCudaDenseBand::wide: return rows > short_rows;
        case ResidentCudaDenseBand::automatic:
            return std::ranges::any_of(cuda_receipts, [&](const auto& receipt) {
                return qualified_cuda_band(receipt, receipt_device) &&
                    rows >= receipt.first_lane_count && rows <= receipt.last_lane_count;
            });
        }
        return false;
    }

    // A padded program must stay in the same numerical regime as its live rows.
    [[nodiscard]] constexpr unsigned graph_width(unsigned live_rows, unsigned width) const noexcept {
        if (width == 0U) return 0U;
        if (prefers_cuda_tensor(live_rows) != prefers_cuda_tensor(width) ||
            prefers_cuda_router(live_rows) != prefers_cuda_router(width) ||
            cuda_controller_band_admits(cuda_controller, live_rows) != cuda_controller_band_admits(cuda_controller, width))
            return live_rows;
        return width;
    }

    [[nodiscard]] constexpr bool hip_packed_decode(ResidentAppendKind kind, bool packed,
                                                      bool wide_enabled) const {
        return wide_enabled && packed && kind != ResidentAppendKind::prefill;
    }

    [[nodiscard]] constexpr ResidentDenseRows packed_route(ResidentAppendKind kind, bool packed,
                                                           unsigned rows, bool packed_window = false) const {
        if (!packed || rows <= 1U) return ResidentDenseRows::automatic;
        if (rows <= short_rows && packed_window && kind == ResidentAppendKind::verify)
            return ResidentDenseRows::packed_window;
        if (kind != ResidentAppendKind::prefill && prefers_cuda_tensor(rows)) return ResidentDenseRows::tensor;
        return rows > short_rows ? ResidentDenseRows::packed : ResidentDenseRows::automatic;
    }

private:
    [[nodiscard]] static constexpr bool qualified_cuda_band(const profile::DecodeWidthBand& receipt,
                                                           std::string_view device) {
        return receipt.qualified && receipt.device == device && receipt.image == cuda_candidate_identity &&
            receipt.first_lane_count > short_rows && receipt.first_lane_count <= receipt.last_lane_count &&
            receipt.last_lane_count <= wide_rows;
    }
};

}  // namespace strix::serve
