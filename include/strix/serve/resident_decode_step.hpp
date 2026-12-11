#pragma once

#include "strix/engine_profile.hpp"
#include "strix/exec/cohort_programs.hpp"
#include "strix/lowprec/expert_batch_decode.hpp"
#include "strix/profile/tensor_weights.hpp"
#include "strix/serve/resident_head_policy.hpp"
#include "strix/serve/controller_fusion.hpp"
#include "strix/session/kv_precision.hpp"

#include <array>
#include <ostream>
#include <stdexcept>
#include <string_view>
#include <utility>

namespace strix::serve {

// This plan is selected at startup. Existing profiles keep their own
// defaults unless the complete plan is requested.
inline constexpr auto kResidentDecodeStepControl = "STRIX_RESIDENT_DECODE_STEP";
inline constexpr std::string_view kResidentDecodeStepIdentity = "resident-cuda-batched-step@2";

inline constexpr std::string_view kResidentDecodeStepReceipt = "strix-resident-decode-step/v2";
inline constexpr std::array<profile::Lever, 1> kResidentDecodeStepLevers{{
    {.name = "serve-resident-decode-step", .env = kResidentDecodeStepControl, .option = "",
     .value = {"", "1", "", "1"}, .builtin = "0", .kind = profile::Kind::bit_changing,
     .ready = {}, .runnable = {false, true, false, true}, .target = "1", .off = "0",
     .source = "requires Gate v2 and first-wave and steady-wave timing on CUDA SM120",
     .omit_builtin_fingerprint = true,
     .identity = {{{"0", "resident-step-incumbent@1"}, {"1", kResidentDecodeStepIdentity}}},
     .env_flag_match = EnvFlagMatch::exact, .omit_builtin_ladder = true},
}};
inline constexpr profile::Engine kResidentDecodeStepProfile{
    "serve-resident-decode-step", "", kResidentDecodeStepLevers, false, "resident-decode-step-v2",
};

struct ResidentDecodeStepMembers {
    profile::TensorWeights tensors;
    kv::Form kv_form;
    std::string_view scan;
    std::string_view expert_bank;
    ResidentCudaControllerBand controller;
    bool paged, host_tail, packed, block_scaled;
    lowprec::ExpertBatchDecodeCapability grouped_moe;
    bool graphs, async, drafter;
    std::string_view block_scaled_body{};
};

struct ResidentDecodeStepSettings {
    std::string_view grouped_moe;
    std::string_view block_scaled_moe;
    std::string_view coda;
    std::string_view head;
    std::string_view attention;
    std::string_view drafter;
    std::string_view pack_queries;
    std::string_view split_attention;
};

struct ResidentDecodeStepPlan {
    bool enabled{};
    bool turbo{};
    bool moe{};
    bool head{};
    bool attention{};
    bool controller{};
    bool kv{};
    bool graphs{};
    bool async{};
    bool draft{};
    // STRIX_SERVE_FIXED_ROUND=1 composed this plan: the step's own W8A8 head defaults off (it
    // failed the FAST gate by one window) and the model's fixed A16 tensor head is bound instead, unless set explicitly.
    bool fixed_round_head{};

    // Wide verification needs every width-dependent route fixed. The head is
    // fixed either by the step's own W8A8 binding or by a separately bound
    // fixed tensor head (W8A8 or A16: one arithmetic for any row count).
    [[nodiscard]] constexpr bool wide_verify_identity(bool fixed_tensor_head = false) const noexcept {
        return enabled && moe && (head || fixed_tensor_head) && attention && graphs && draft;
    }

    // The shaped round binds its own target, attention and continuation.
    // A separately enabled step may still explicitly disable graphs or drafting.
    [[nodiscard]] constexpr bool allows_shaped_round() const noexcept {
        return !enabled || (graphs && draft);
    }

    [[nodiscard]] constexpr bool block_scaled() const noexcept { return moe && turbo; }
    [[nodiscard]] constexpr bool packed_decode(bool incumbent) const noexcept { return incumbent || moe; }

    // `implied`: the composed default of STRIX_SERVE_FIXED_ROUND=1 for this process. The
    // unset control reads "1" and the unset step head reads "0". An explicit value of either still wins.
    [[nodiscard]] static ResidentDecodeStepPlan resolve(profile::Name tier, bool cuda,
                                                          const profile::Lookup& source = {}, bool implied = false) {
        if (!cuda || (tier != profile::Name::fast && tier != profile::Name::turbo)) return {};
        const auto flag = [&](const char* key, bool fallback) {
            return envcfg::parse_flag(profile::environment(source, key), fallback, EnvFlagMatch::exact);
        };
        if (!flag(kResidentDecodeStepControl, implied)) return {};
        profile::Inputs inputs;
        inputs.profile = tier;
        inputs.env = [&source, implied](const char* key) -> const char* {
            const char* value = profile::environment(source, key);
            return !value && implied && std::string_view(key) == kResidentDecodeStepControl ? "1" : value;
        };
        const auto candidate = profile::resolve(kResidentDecodeStepProfile, inputs);
        const auto* entry = candidate.find(kResidentDecodeStepLevers.front().name);
        if (!entry || entry->value != "1") return {};
        ResidentDecodeStepPlan plan{true, tier == profile::Name::turbo,
            flag("STRIX_RESIDENT_DECODE_STEP_MOE", true),
            flag("STRIX_RESIDENT_DECODE_STEP_HEAD", !implied),
            flag("STRIX_RESIDENT_DECODE_STEP_ATTENTION", true),
            flag("STRIX_RESIDENT_DECODE_STEP_CONTROLLER", true),
            flag("STRIX_RESIDENT_DECODE_STEP_KV", true),
            flag("STRIX_RESIDENT_DECODE_STEP_GRAPHS", true),
            flag("STRIX_RESIDENT_DECODE_STEP_ASYNC", true),
            flag("STRIX_RESIDENT_DECODE_STEP_DRAFT", true)};
        plan.fixed_round_head = implied && !plan.head;
        return plan;
    }

    // Roles are model bindings. The selected values go through the ordinary
    // profile resolver so admission and its configuration receipt agree.
    [[nodiscard]] profile::Lookup bind(profile::Lookup source, ResidentDecodeStepSettings settings,
                                       std::ostream* receipt = nullptr) const {
        if (!enabled) return source;
        const std::array bindings{
            // MoE off (STRIX_RESIDENT_DECODE_STEP_MOE=0, the packed control) binds "0": no profile default or process
            // switch (STRIX_CUDA_FAST_GROUPED_MOE) may turn the control grouped.
            std::pair{settings.grouped_moe, moe && !block_scaled() ? "all" : "0"},
            std::pair{settings.block_scaled_moe, moe ? (block_scaled() ? "1" : "0") : nullptr},
            std::pair{settings.coda, block_scaled() ? "optimal21" : nullptr},
            // fixed W8A8 head in FAST and TURBO (shared served head policy); under the fixed round the fixed A16 head
            // ("1" on CUDA FAST/TURBO: profile::tensor_weights head_activation fixed_bf16) unless the head is explicit.
            std::pair{settings.head, head ? "w8a8"
                : fixed_round_head && !profile::environment(source, settings.head) ? "1" : nullptr},
            std::pair{settings.attention, attention ? "1" : nullptr},
            std::pair{settings.pack_queries, attention ? "1" : nullptr},
            std::pair{settings.split_attention, attention ? "1" : nullptr},
            std::pair{settings.drafter, draft ? "1" : "0"},
        };
        const auto decline_conflict = [&](std::string_view name, const char* effective) {
            if (name.empty() || !effective) return;
            if (const auto* requested = profile::environment(source, name); requested && std::string_view(requested) != effective)
                profile::process_declines().record({std::string(name), requested, effective, profile::DeclineOrigin::conflict,
                    "CUDA resident step", "the resident decode step binds this setting for the process"}, receipt);
        };
        for (const auto& [name, value] : bindings) decline_conflict(name, value);
        if (controller) decline_conflict(kCudaControllerControl, "1");
        if (graphs) {
            decline_conflict("STRIX_COHORT_WIDTHS", "classes");
            decline_conflict("STRIX_COHORT_GRAPH_OUTPUT", "1");
        }
        return [source = std::move(source), bindings](const char* key) -> const char* {
            for (const auto& [name, value] : bindings)
                if (value && name == key) return value;
            return profile::environment(source, key);
        };
    }

    [[nodiscard]] constexpr bool target_graphs(bool allowed) const noexcept {
        return allowed && (!enabled || graphs);
    }

    [[nodiscard]] constexpr bool async_output(bool allowed) const noexcept {
        return allowed && (!enabled || async);
    }

    void require_native(bool native) const {
        if (enabled && !native) throw std::invalid_argument("the resident decode step requires CUDA SM120");
    }

    void report(std::ostream& out, const ResidentDecodeStepMembers& members, std::string_view phase) const {
        if (!enabled) return;
        using namespace std::string_view_literals;
        const auto image = [](lowprec::TensorWeight format) {
            switch (format) {
            case lowprec::TensorWeight::bf16: return "bf16"sv;
            case lowprec::TensorWeight::int8_row: return "int8-row"sv;
            case lowprec::TensorWeight::e4m3_row: return "e4m3-row"sv;
            case lowprec::TensorWeight::w6_group32: return "w6-group32"sv;
            case lowprec::TensorWeight::w8_group32: return "w8-group32"sv;
            default: break;  // TensorWeight is the shared DecoderFormat key; other keys never reach a resident tensor.
            }
            return "unknown"sv;
        };
        const auto activation = [](lowprec::TensorActivationPolicy policy) {
            switch (policy) {
            case lowprec::TensorActivationPolicy::fixed_bf16: return "bf16"sv;
            case lowprec::TensorActivationPolicy::fixed_int8: return "int8-row"sv;
            case lowprec::TensorActivationPolicy::by_rows: return "by-rows"sv;
            }
            return "unknown"sv;
        };
        constexpr std::array controller_bands{"off"sv, "17..128"sv, "17..32"sv, "33..64"sv, "65..128"sv, "17..512"sv};
        const auto grouped = members.grouped_moe.min_rows == 0U ? "off"sv : members.grouped_moe.identity();
        const auto& tensors = members.tensors;
        // INT8 row heads name their activation policy; a BF16 head names wide / pad-narrow / incumbent.
        const auto head_id = tensors.head == lowprec::TensorWeight::int8_row
            ? resident_head_identity(tensors.head, tensors.head_activation, tensors.wide_bf16_head, tensors.short_int8_head,
                tensors.cuda_head_narrow_bf16)
            : resident_bf16_head_identity(tensors.wide_bf16_head, tensors.pad_narrow_head);
        const auto fields = std::to_array<std::pair<std::string_view, std::string_view>>({
            {"tier", turbo ? "turbo"sv : "fast"sv},
            {"moe", members.block_scaled
                ? (members.block_scaled_body.empty() ? lowprec::kBlockScaledDecodeIdentity : members.block_scaled_body) :
                grouped != "off" ? grouped : members.packed ? "packed-r1"sv : "incumbent-grouped"sv},
            {"expert_bank", members.expert_bank},
            {"moe_tiles", block_scaled() && members.block_scaled ? "narrow"sv : "incumbent"sv},
            {"head", head_id}, {"head_weight", image(tensors.head)},
            {"head_activation", tensors.head == lowprec::TensorWeight::bf16
                ? "bf16"sv : tensors.short_int8_head ? "w8a8-short"sv : activation(tensors.head_activation_policy())},
            {"attention_qkvr_weight", image(tensors.qkvr)}, {"attention_o_weight", image(tensors.wo)},
            {"attention_activation", tensors.attention() ? activation(tensors.attention_activation) : "bf16"sv},
            {"attention_projection", !tensors.attention() ? "bf16"sv :
                tensors.attention_policy().retain_bf16() ? "tensor-decode-verify/bf16-prefill"sv : "tensor-all-phases"sv},
            {"attention_scan", members.scan},
            {"controller", members.controller == ResidentCudaControllerBand::off ? "incumbent"sv : kCudaControllerIdentity},
            {"controller_rows", controller_bands[static_cast<std::size_t>(members.controller)]},
            {"kv", kv::name(members.kv_form)}, {"kv_layout", members.paged ? "paged"sv : "linear"sv},
            {"kv_placement", members.host_tail ? "device+host-tail"sv : "device"sv},
            {"graphs", members.graphs ? "power-of-two-buckets"sv : "off"sv},
            {"async", members.async ? "decode-advance"sv : "off"sv},
            {"draft", members.drafter ? image(tensors.drafter) : "off"sv},
        });
        auto hash = host_fnv::field(host_fnv::offset64, kResidentDecodeStepIdentity);
        for (const auto& [name, value] : fields) hash = host_fnv::field(host_fnv::field(hash, name), value);
        out << kResidentDecodeStepReceipt << " plan=" << kResidentDecodeStepIdentity
            << " digest=" << profile::hex_identity(hash) << " phase=" << phase;
        for (const auto& [name, value] : fields) out << ' ' << name << '=' << value;
        out << '\n';
    }

    [[nodiscard]] constexpr exec::CohortProgramPolicy programs(exec::CohortProgramPolicy current) const noexcept {
        if (!enabled) return current;
        if (!graphs) {
            current.enabled = false;
            return current;
        }
        current.widths = exec::CohortWidthMode::classes;
        current.capture_output = true;
        current.capture_padded_output = head;
        current.power_of_two_widths = true;
        current.stable_decode_epilogue = true;
        return current;
    }

    [[nodiscard]] constexpr ResidentCudaControllerBand controller_band(ResidentCudaControllerBand current) const noexcept {
        return controller ? ResidentCudaControllerBand::all : current;
    }

    // The CUDA quantized-paged fault guard remains authoritative. Select its
    // compact codec only for the already explicit NVFP4 request under TURBO.
    [[nodiscard]] constexpr bool paged_default(const session::kv_precision::Request& request) const noexcept {
        return kv && (!request.value || request.native || request.value == session::kv_precision::Precision::bf16 ||
                      (turbo && request.value == session::kv_precision::Precision::nvfp4));
    }

    [[nodiscard]] constexpr bool compact_kv(const session::kv_precision::Resolution& resolved, bool paged) const noexcept {
        using namespace session::kv_precision;
        return kv && turbo && paged && resolved.precision == Precision::nvfp4 &&
            resolved.source == Source::explicit_option;
    }

    void bind_kv(session::kv_precision::Resolution& resolved, bool paged) const {
        if (kv && !turbo && (resolved.precision == session::kv_precision::Precision::nvfp4 ||
                            resolved.precision == session::kv_precision::Precision::nvfp4_rne))
            throw session::kv_precision::RequestError("NVFP4 KV requires TURBO for the resident decode step");
        // The paged16 default stays the x / s writer (mae-v1); an explicit variant word (--kv nvfp4-recip, mae-v2)
        // keeps its own identity.
        if (compact_kv(resolved, paged) && resolved.form != ::strix::kv::kNvfp4PagedRecipName)
            resolved.form = ::strix::kv::name(::strix::kv::Form::nvfp4_g16_paged);
    }
};

}  // namespace strix::serve
