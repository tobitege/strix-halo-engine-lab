#pragma once

#include "strix/engine_profile.hpp"
#include "strix/env_flags.hpp"
#include "strix/lowprec/tensor_projection.hpp"
#include "strix/profile/decline.hpp"
#include "strix/serve/resident_attention_weight_policy.hpp"
#include "strix/serve/resident_head_policy.hpp"
#include "strix/weight/levers.hpp"

#include <iostream>

namespace strix::profile {

struct TensorWeights {
    lowprec::TensorWeight head = lowprec::TensorWeight::bf16;
    lowprec::TensorWeight qkvr = lowprec::TensorWeight::bf16;
    lowprec::TensorWeight wo = lowprec::TensorWeight::bf16;
    lowprec::TensorWeight drafter = lowprec::TensorWeight::bf16;
    bool activation8{};
    bool w8a8_band{};  // CUDA TURBO: rows above the W8A16 band of the 8-bit images run the row-band W8A8 body
    bool cuda_head_activation8{};
    bool wide_bf16_head{};
    bool pad_narrow_head{};
    bool cuda_head_all_rows{};
    bool cuda_head_narrow_bf16{};  // all rows = wide: the BF16 head keeps the rows <= kTensorW8A16MaxRows
    bool cuda_attention{};
    lowprec::TensorActivationPolicy head_activation{};
    lowprec::TensorActivationPolicy attention_activation{};
    bool short_int8_head{};

    [[nodiscard]] constexpr lowprec::TensorActivationPolicy head_activation_policy() const noexcept {
        return head_activation;
    }

    [[nodiscard]] constexpr serve::ResidentHeadPolicy head_policy(bool image_bound = true) const noexcept {
        return {image_bound ? head : lowprec::TensorWeight::bf16, cuda_head_activation8, cuda_head_all_rows,
                head_activation_policy(), short_int8_head, cuda_head_narrow_bf16};
    }

    [[nodiscard]] constexpr bool banded_cuda_head() const noexcept {
        return head_policy().banded_cuda();
    }

    [[nodiscard]] constexpr bool retain_bf16_head() const noexcept {
        return head_policy().retain_bf16();
    }
    [[nodiscard]] bool head_activation8() const noexcept {
        return short_int8_head || head_activation == lowprec::TensorActivationPolicy::fixed_int8 ||
            activation8 || banded_cuda_head();
    }

    [[nodiscard]] constexpr bool attention() const noexcept {
        return qkvr != lowprec::TensorWeight::bf16 || wo != lowprec::TensorWeight::bf16;
    }

    [[nodiscard]] constexpr serve::ResidentAttentionWeightPolicy attention_policy() const noexcept {
        using enum lowprec::TensorWeight;
        return {attention(), cuda_attention && (qkvr == e4m3_row || wo == e4m3_row)};
    }

    [[nodiscard]] bool target() const noexcept { return head != lowprec::TensorWeight::bf16 || attention(); }
};

// The role loader only stages the incumbent or compact pack. A selected
// tensor image owns its role and is staged independently from the checkpoint.
struct ResidentWeightRoles {
    weight::RoleStorage compact;
    bool head_replaced{}, attention_replaced{}, gate_replaced{};

    [[nodiscard]] constexpr bool has_compact() const noexcept {
        constexpr auto bf16 = weight::kBf16WeightStorage;
        return !weight::same_id(compact.head, bf16) || !weight::same_id(compact.attention, bf16) ||
               !weight::same_id(compact.gate, bf16);
    }
};

[[nodiscard]] inline ResidentWeightRoles resolve_resident_weight_roles(TensorWeights tensor, weight::RoleStorage compact,
                                                                        bool inherited_pack) {
    ResidentWeightRoles out{compact};
    const auto select = [inherited_pack](bool tensor_selected, weight::FormatId& source, std::string_view role) {
        if (!tensor_selected || weight::same_id(source, weight::kBf16WeightStorage)) return false;
        if (!inherited_pack)
            throw std::invalid_argument("conflicting explicit tensor and " + std::string(source.name) +
                                        " formats for " + std::string(role));
        source = weight::kBf16WeightStorage;
        return true;
    };
    out.head_replaced = select(tensor.head != lowprec::TensorWeight::bf16, out.compact.head, "head");
    out.attention_replaced = select(tensor.attention(), out.compact.attention, "attention projections");
    out.gate_replaced = select(tensor.qkvr != lowprec::TensorWeight::bf16, out.compact.gate, "attention output gate");
    return out;
}

struct TensorWeightLevers {
    std::string_view head, attention, drafter, activation8;
    std::string_view wide_bf16_head{};
};

[[nodiscard]] constexpr Lever tensor_weight_lever(std::string_view name, std::string_view env,
    std::string_view identity, std::span<const LadderRow> bands) {
    const auto qualified = [&](Name tier) {
        return std::ranges::any_of(bands, [&](const auto& band) {
            return band.lever == name && band.tier == tier && band.value == "1" &&
                   band.identity == identity && !band.incumbent && !band.promotion.empty() &&
                   band.speedup > 1.0 + band.noise;
        });
    };
    return {.name = name, .env = env, .option = "", .value = {"", "1", "", "1"}, .builtin = "0",
            .kind = Kind::bit_changing,
            .ready = {false, qualified(Name::fast), false, qualified(Name::turbo)},
            .runnable = {false, true, false, true}, .target = "1", .off = "0",
            .source = "Requires gate v2 and a same-device workload timing per backend",
            .omit_builtin_fingerprint = true,
            .identity = {{{"0", "v1"}, {"1", identity}}},
            .omit_builtin_ladder = true};
}

inline constexpr std::string_view kFixedInt8HeadValue = "w8a8";
inline constexpr char kCudaTensorHeadAllRows[] = "STRIX_CUDA_TENSOR_HEAD_ALL_ROWS";
// STRIX_CUDA_TENSOR_HEAD_ALL_ROWS=wide: the INT8 row band for every row above kTensorW8A16MaxRows (the wide programs),
// the BF16 head (and its screen) at and below it; the FAST fixed shaped round binds it (serve::FixedSpecRound).
inline constexpr std::string_view kCudaTensorHeadWideRows = "wide";
inline constexpr std::string_view kShortInt8HeadValue = "w8a8-short";

// The W8A8 activation lever. Its TURBO column names the row-band tensor-core body (lossy against FAST: the attention
// rows above the W8A16 band leave the split-K FP8 producer); FAST keeps value 1. Pending until the TURBO gate v2 and a
// same-device timing receipt; the explicit value runs on CUDA under TURBO.
[[nodiscard]] constexpr Lever tensor_w8a8_lever(std::string_view name, std::string_view env,
    std::string_view identity, std::span<const LadderRow> bands) {
    auto lever = tensor_weight_lever(name, env, identity, bands);
    lever.value[static_cast<unsigned>(Name::turbo)] = lowprec::kTensorW8A8BandValue;
    lever.ready[static_cast<unsigned>(Name::turbo)] = false;
    lever.target = "";
    lever.source = "Requires gate v2 and a same-device workload timing per backend; TURBO band: the CUDA row-band "
                   "W8A8 body awaits the TURBO gate v2 and timing receipt";
    lever.identity[2] = {lowprec::kTensorW8A8BandValue, lowprec::kTensorW8A8BandIdentity};
    return lever;
}

[[nodiscard]] constexpr Lever tensor_head_lever(std::string_view name, std::string_view env,
    std::string_view identity, std::string_view fixed_int8_identity, std::span<const LadderRow> bands) {
    auto lever = tensor_weight_lever(name, env, identity, bands);
    lever.identity[2] = {kFixedInt8HeadValue, fixed_int8_identity};
    lever.identity[3] = {kShortInt8HeadValue, serve::kResidentShortInt8HeadIdentity};
    return lever;
}

[[nodiscard]] inline TensorWeights resolve_tensor_weights(const Resolution& tier, TensorWeightLevers levers,
    TensorWeights formats, bool hip, const Lookup& source = {}) {
    using enum lowprec::TensorWeight;
    const bool lossy = tier.profile == Name::fast || tier.profile == Name::turbo;
    const auto selected = [&](std::string_view name) {
        const auto* entry = tier.find(name);
        if (!entry || entry->value == "0" || entry->value == "off") return false;
        if (entry->value != "1" || !lossy)
            throw std::invalid_argument(std::string(name) + " requires value 1 under FAST or TURBO");
        return true;
    };
    TensorWeights out;
    const bool cuda_fast = !hip && tier.profile == Name::fast;
    using enum lowprec::TensorActivationPolicy;
    const auto* head = tier.find(levers.head);
    const bool explicit_w8a8 = head && head->value == kFixedInt8HeadValue;
    out.short_int8_head = head && head->value == kShortInt8HeadValue;
    if ((explicit_w8a8 || out.short_int8_head) && (hip || !lossy || formats.head != int8_row))
        throw std::invalid_argument("the W8A8 head requires CUDA INT8 weights under FAST or TURBO");
    if (explicit_w8a8 || out.short_int8_head || selected(levers.head)) out.head = formats.head;
    // CUDA all-rows INT8 head (W8A16 up to 16 rows, per-row W8A8 above): TURBO default in its "wide" form; FAST opt-in
    // until gate v2 passes. STRIX_CUDA_TENSOR_HEAD_ALL_ROWS=0/1/wide wins. Under FAST it replaces the fixed A16 head.
    // TURBO's default is "wide": the INT8 band for the rows above kTensorW8A16MaxRows and the BF16 head with its screen
    // at and below them (RTX PRO, TURBO wide C1: median solo round 19.66 -> 18.69 ms, 4/4 loads; rows > 16 unchanged).
    // "1" keeps the INT8 head on every row (the previous TURBO default), "0" turns the all-rows head off.
    const auto* head_all_rows_text = hip ? nullptr : environment(source, kCudaTensorHeadAllRows);
    const bool head_all_rows_unset = head_all_rows_text == nullptr || *head_all_rows_text == '\0';
    const bool head_wide_rows = head_all_rows_unset ? !hip && tier.profile == Name::turbo
                                                    : head_all_rows_text == kCudaTensorHeadWideRows;
    const bool head_all_rows = !hip && (head_wide_rows ||
        envcfg::parse_flag(head_all_rows_text, tier.profile == Name::turbo, EnvFlagMatch::exact));
    if (!hip) envcfg::record(kCudaTensorHeadAllRows, envcfg::lookup_unrecorded(kCudaTensorHeadAllRows),
                            head_wide_rows ? kCudaTensorHeadWideRows.data() : head_all_rows ? "1" : "0");
    if (out.head == int8_row)
        out.head_activation = explicit_w8a8 ? fixed_int8 : cuda_fast && !head_all_rows ? fixed_bf16 : by_rows;
    if (selected(levers.attention)) {
        out.qkvr = formats.qkvr;
        out.wo = formats.wo;
        out.cuda_attention = !hip;
        if (cuda_fast) out.attention_activation = fixed_bf16;
    }
    if (selected(levers.drafter)) out.drafter = formats.drafter;
    // The W8A8 lever's TURBO value binds the row-band tensor-core body for the wide rows of the same 8-bit images.
    const auto* activation8 = tier.find(levers.activation8);
    out.w8a8_band = activation8 && activation8->value == lowprec::kTensorW8A8BandValue;
    if (out.w8a8_band && tier.profile != Name::turbo)
        throw std::invalid_argument(std::string(levers.activation8) + "=" +
                                    std::string(lowprec::kTensorW8A8BandValue) + " requires TURBO");
    if (out.w8a8_band && hip) {
        // HIP has no row-band body: the column keeps the HIP W8A8 images of value 1.
        record_decline({std::string(levers.activation8), activation8->value, "1", DeclineOrigin::conflict, "HIP",
            "the row-band W8A8 body is CUDA-only"}, std::cerr);
        out.w8a8_band = false;
        out.activation8 = true;
    } else {
        out.activation8 = out.w8a8_band || selected(levers.activation8);
    }
    if (cuda_fast && out.activation8) {
        const auto* entry = tier.find(levers.activation8);
        record_decline({std::string(levers.activation8), entry->value, "0", DeclineOrigin::conflict,
            "CUDA FAST", "activation formats are fixed per role; select " +
                std::string(head && head->lever ? head->lever->env : levers.head) + "=w8a8 for the INT8 head"},
            std::cerr);
        out.activation8 = false;
    }
    out.cuda_head_activation8 = !hip && out.head == int8_row && out.head_activation == by_rows;
    // The row-banded INT8 head serves every row count (no FP32-reduction BF16 head above 32 rows, the wide verify
    // passes of C8..C64 speculation).
    out.cuda_head_all_rows = out.cuda_head_activation8 && head_all_rows;
    out.cuda_head_narrow_bf16 = out.cuda_head_all_rows && head_wide_rows;
    out.wide_bf16_head = selected(levers.wide_bf16_head) && !hip;
    // One read for the CLI and the server: the padded MMA head for narrow widths (pad columns are never picked).
    out.pad_narrow_head = lossy && !hip &&
        envcfg::flag(std::string(serve::kResidentPadNarrowHeadEnv).c_str(), false, EnvFlagMatch::exact);
    if (out.activation8 && !out.target())
        throw std::invalid_argument(std::string(levers.activation8) + " requires a tensor head or attention image");
    // The existing explicit W8A8 combination on a backend with only native INT8 activation uses INT8 images.
    if (out.activation8 && hip) {
        if (out.head != bf16) out.head = int8_row;
        if (out.qkvr != bf16) out.qkvr = int8_row;
        if (out.wo != bf16) out.wo = int8_row;
    }
    return out;
}

} // namespace strix::profile
