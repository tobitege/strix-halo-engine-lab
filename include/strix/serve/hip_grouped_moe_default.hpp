#pragma once

// Load-time FAST default for the HIP grouped BF16 expert decode and its sparse pretile image.
//
// Measured basis (private receipts): gate v2 WM (grouped BF16 expert decode, identity
// grouped-bf16-expert-decode-v2) FAST PASS strict, replay + free, 36 windows, 0 failing; the sparse
// pretile image computes the same ids as the grouped decode it re-lays out (B2 rows, ids == W2 every
// cell, EXACT unchanged) and costs one resident copy of the NVFP4 expert banks (12.81 GiB on Inkling).
//
// One decision per process, taken once at load from the device, the backend and the memory left for the
// KV/slot plan; never per width or per live lane. Order: grouped + pretile when memory admits it,
// otherwise grouped without pretile, otherwise the packed R1 incumbent. Each decline is printed with its
// reason. An explicit setting (environment or CLI) always wins over the profile default; EXACT never
// reaches this resolver (the profile row has no default column there).

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <limits>
#include <iostream>
#include <ostream>
#include <stdexcept>
#include <string>
#include <string_view>

#include "strix/lowprec/expert_batch_decode.hpp"
#include "strix/profile/decline.hpp"
#include "strix/serve/row_budget.hpp"

namespace strix::serve {

inline constexpr std::string_view kHipPretileSwitch = "STRIX_HIP_MOE_SPARSE_PRETILE";
inline constexpr std::string_view kHipWideGroupedSwitch = "STRIX_INK_WIDE_GROUPED_MOE";

struct HipGroupedMoeInputs {
    bool profile_default = false;   // the FAST column asked for it (no explicit setting)
    std::string_view backend{};     // "hip" / "cuda"
    bool grouped_device = false;    // the device has the grouped BF16 decode target (RDNA3/3.5)
    bool packed_route = false;      // the served route is packed decode (the grouped target replaces it)
    int explicit_pretile = -1;      // -1 unset, 0 forced off, 1 forced on
    std::uint64_t pretile_bytes = 0;  // resident bytes the pretile image needs (0: unknown / not eligible)
    std::uint64_t free_bytes = 0;     // free device bytes when the image would be allocated
    std::uint64_t reserve_bytes = 0;  // bytes the KV/slot plan still needs after the image
    // CUDA: ResidentArithmeticPolicy::binds_cuda_fixed_grouped("") (STRIX_CUDA_FAST_GROUPED_MOE=1 under FAST): the
    // default binds the width-independent image; grouped_device is then the SM120 target and packed_route means
    // no MoE route override (route prune, grouped decode flag, integer MoE decode).
    bool cuda_fixed = false;
    bool lazy_budget = false;         // STRIX_SERVE_KV_LAZY: serving headroom, explicit on is budgeted too
};

struct HipGroupedMoeDecision {
    bool grouped = false;
    bool pretile = false;
    std::string identity;  // one load-time identity for the whole server
    std::string decline;   // empty: nothing declined
};

// Grouped half: decided before the decoder exists (backend, device, route).
[[nodiscard]] inline HipGroupedMoeDecision resolve_hip_grouped_moe(const HipGroupedMoeInputs& in) {
    HipGroupedMoeDecision out;
    if (!in.profile_default) return out;
    if (in.backend == "cuda" && in.cuda_fixed) {
        if (!in.grouped_device) out.decline = "device has no grouped BF16 decode target";
        else if (!in.packed_route) out.decline = "served route has a MoE override (route prune, grouped or integer decode)";
        out.grouped = out.decline.empty();
        out.identity = out.grouped ? std::string(lowprec::kCudaFixedGroupedBf16DecodeIdentity) : "packed-r1";
        return out;
    }
    if (in.backend != "hip") out.decline = "fast default is HIP-only (no CUDA gate v2 receipt)";
    else if (!in.grouped_device) out.decline = "device has no grouped BF16 decode target";
    else if (!in.packed_route) out.decline = "served route is not packed decode";
    out.grouped = out.decline.empty();
    out.identity = out.grouped ? "grouped-bf16" : "packed-r1";
    return out;
}

// Pretile half: decided once the expert banks are resident and the KV/slot need is known.
[[nodiscard]] inline HipGroupedMoeDecision resolve_hip_pretile(const HipGroupedMoeInputs& in,
                                                               HipGroupedMoeDecision grouped) {
    grouped.pretile = false;
    if (!grouped.grouped && in.explicit_pretile != 1) return grouped;
    const auto usable = in.free_bytes - resident_memory_headroom(in.free_bytes);
    const auto reserve = in.explicit_pretile == 1 ? 0U : in.reserve_bytes;
    if (in.explicit_pretile == 0) {
        grouped.decline = "pretile forced off";
    } else if (!in.lazy_budget && in.explicit_pretile == 1) {
        grouped.pretile = true;  // eager incumbent: explicit on is not budgeted
    } else if (in.pretile_bytes == 0U) {
        grouped.decline = "pretile image not eligible (no NVFP4 expert bank)";
    } else if (!in.lazy_budget) {
        // Eager incumbent (def3g): the whole free figure, no serving headroom.
        if (in.free_bytes < in.pretile_bytes || in.free_bytes - in.pretile_bytes < in.reserve_bytes)
            grouped.decline = "pretile needs " + std::to_string(in.pretile_bytes) + " B, free " +
                std::to_string(in.free_bytes) + " B, KV/slot reserve " + std::to_string(in.reserve_bytes) + " B";
        else
            grouped.pretile = true;
    } else if (usable < in.pretile_bytes || usable - in.pretile_bytes < reserve) {
        grouped.decline = "pretile needs " + std::to_string(in.pretile_bytes) + " B, usable " +
            std::to_string(usable) + " B after headroom, slot reserve " + std::to_string(reserve) + " B";
    } else {
        grouped.pretile = true;
    }
    if (grouped.pretile) grouped.identity += "+pretile";
    return grouped;
}

// Process-wide load-time pretile decision read by the HIP kernels' selector. Set once before the first read;
// later calls with a different value are refused (one identity for the whole server).
namespace hip_pretile_load {
inline std::atomic<int>& state() {
    static std::atomic<int> value{-1};
    return value;
}
inline bool bind(bool on) {
    int expected = -1;
    if (state().compare_exchange_strong(expected, on ? 1 : 0)) return true;
    return expected == (on ? 1 : 0);
}
[[nodiscard]] inline bool enabled() { return state().load() == 1; }
// A later decoder (chunk-ladder retry) re-resolves memory. `agrees` is false when its decision differs from the
// process identity the kernels read; the caller then declines (and aborts the candidate whose image is bound but no
// longer admitted) instead of running on the first decoder's memory verdict.
struct Rebind {
    bool bound = false;   // the process identity after the call
    bool agrees = true;   // this decoder's decision equals it
};
[[nodiscard]] inline Rebind rebind(bool on) {
    int expected = -1;
    if (state().compare_exchange_strong(expected, on ? 1 : 0)) return {on, true};
    return {expected == 1, expected == (on ? 1 : 0)};
}
}  // namespace hip_pretile_load

// A refused image is never allocated, even if an earlier load candidate
// enabled pretile or the caller requested the arm explicitly. `rebound` carries the process identity: when it is
// bound on but this candidate's memory verdict is off (on->off), the caller must refuse the candidate as a device
// allocation failure (the kernels read the bound image); off->on simply declines here.
struct HipPretileBinding {
    HipGroupedMoeDecision decision;
    hip_pretile_load::Rebind rebound;
    [[nodiscard]] bool bound_image_refused() const { return !rebound.agrees && rebound.bound; }
};
[[nodiscard]] inline HipPretileBinding bind_hip_pretile_budget(const HipGroupedMoeInputs& in) {
    HipPretileBinding out{resolve_hip_pretile(in, {.grouped = true, .identity = "grouped-bf16", .decline = {}}), {}};
    auto& decision = out.decision;
    out.rebound = hip_pretile_load::rebind(decision.pretile);
    if (!out.rebound.agrees) {
        profile::record_decline({std::string{kHipPretileSwitch}, decision.pretile ? "1" : "0",
            out.rebound.bound ? "1" : "0", profile::DeclineOrigin::memory, "load",
            "process-pretile-identity-bound-earlier"}, std::cerr);
        if (decision.pretile) {
            decision.pretile = false;
            decision.identity = "grouped-bf16";
            decision.decline = "an earlier load candidate declined pretile";
        }
    }
    if (in.lazy_budget && in.explicit_pretile != 0 && !decision.decline.empty())
        profile::record_decline({std::string{kHipPretileSwitch}, in.explicit_pretile == 1 ? "1" : "auto",
            "off", profile::DeclineOrigin::memory, "resident MoE memory budget", decision.decline}, std::cerr);
    return out;
}

[[nodiscard]] inline int explicit_switch(const char* text) {
    if (text == nullptr || *text == '\0') return -1;
    return std::string_view{text} == "1" ? 1 : 0;  // EnvFlagMatch::exact: only "1" is on
}

// The grouped switch as both front ends (strix-serve and the HIP command line) read it. `wide`: the profile resolution
// engaged the lever (explicit 1/wmma, or the FAST column); `explicit_text`: the raw STRIX_INK_WIDE_GROUPED_MOE text.
// An explicit 1 stays grouped (the caller refuses a device or route that cannot run it); wmma is the register arm;
// an unset switch is the FAST profile default and goes through resolve_hip_grouped_moe.
[[nodiscard]] inline HipGroupedMoeDecision resolve_hip_grouped_switch(bool wide, const char* explicit_text,
                                                                      HipGroupedMoeInputs in) {
    HipGroupedMoeDecision out;
    if (!wide) {
        out.identity = "packed-r1";
        return out;
    }
    const std::string_view text = explicit_text ? std::string_view{explicit_text} : std::string_view{};
    if (text == "wmma") return {.grouped = true, .pretile = false, .identity = "register-wmma", .decline = {}};
    if (!text.empty()) return {.grouped = true, .pretile = false, .identity = "grouped-bf16", .decline = {}};
    in.profile_default = true;
    return resolve_hip_grouped_moe(in);
}

// KV/slot bytes the slot plan still needs after the pretile image: the promise of `slots` slots minus what the free
// snapshot already holds (slot zero's resident part), capped by an explicit KV budget (`kv_limit`, 0: none).
[[nodiscard]] inline std::uint64_t hip_pretile_kv_reserve(ResidentSlotFootprint footprint,
                                                          std::uint32_t slots, std::uint64_t kv_limit) {
    const auto promise = footprint.reserved_bytes(slots);
    const auto admitted = kv_limit == 0U ? promise : std::min(promise, kv_limit);
    return admitted - std::min(admitted, footprint.first_resident);
}

[[nodiscard]] inline std::uint64_t hip_pretile_kv_reserve(std::uint64_t slot_bytes, std::uint64_t first_resident,
                                                          std::uint32_t slots, std::uint64_t kv_limit) {
    return hip_pretile_kv_reserve({slot_bytes, first_resident}, slots, kv_limit);
}

// What actually runs after the decoder bound its grouped decode: one strict receipt line per load.
struct HipGroupedMoeReceipt {
    bool grouped = false;             // grouped decode capability bound (min_rows != 0)
    bool register_wmma = false;       // the register WMMA arm (no pretile image by construction)
    bool pretile_decided = false;     // the load-time pretile decision (hip_pretile_load)
    std::uint64_t pretile_bytes = 0;  // bytes the built pretile image holds (0: no bank)

    [[nodiscard]] bool bank_active() const { return pretile_bytes != 0U; }
    [[nodiscard]] std::string identity() const {
        if (!grouped) return "packed-r1";
        if (register_wmma) return "register-wmma";
        return bank_active() ? "grouped-bf16+pretile" : "grouped-bf16";
    }
    [[nodiscard]] std::string line() const {
        return "strix-hip-moe-receipt/v1 identity=" + identity() + " pretile_bytes=" + std::to_string(pretile_bytes) +
               " bank=" + (bank_active() ? "active" : "inactive") +
               " decided=" + (pretile_decided ? "1" : "0");
    }
};

// Refuses a load whose explicitly requested arm (wide 1/wmma, pretile 1/0) is not the one that runs. The profile
// default is never refused: its receipt names what runs (decided=1 bank=inactive: the image was admitted by memory but
// the decoder declined it, e.g. request-resident weights). Returns the receipt line.
[[nodiscard]] inline std::string require_hip_moe_arm(const HipGroupedMoeReceipt& r, const char* wide_text,
                                                     int explicit_pretile) {
    const std::string_view wide = wide_text ? std::string_view{wide_text} : std::string_view{};
    const auto refuse = [&](std::string_view what) {
        throw std::runtime_error(std::string(what) + " requested but not active (" + r.line() + ")");
    };
    if (wide == "wmma" && !(r.grouped && r.register_wmma)) refuse("STRIX_INK_WIDE_GROUPED_MOE=wmma");
    if (wide == "1" && !(r.grouped && !r.register_wmma)) refuse("STRIX_INK_WIDE_GROUPED_MOE=1");
    if (explicit_pretile == 1 && !r.bank_active()) refuse("STRIX_HIP_MOE_SPARSE_PRETILE=1");
    if (explicit_pretile == 0 && r.bank_active()) refuse("STRIX_HIP_MOE_SPARSE_PRETILE=0");
    return r.line();
}

// The grouped switch's load line, as every front end prints it (strix-serve HIP/CUDA, HIP command line), plus the
// strix-decline/v1 record when the FAST default (or an explicit request) does not run.
inline void report_hip_grouped_decision(const HipGroupedMoeDecision& decision, std::ostream& out) {
    out << "strix-hip-moe-default identity=" << decision.identity << " decline=" << decision.decline << '\n';
    if (!decision.decline.empty())
        profile::record_decline({std::string{kHipWideGroupedSwitch}, "1", decision.identity,
                                 profile::DeclineOrigin::load, {}, decision.decline}, out);
}

// The load-time receipt line of a grouped/pretile decision ("strix-hip-moe-default identity=..."); a declined default is
// also recorded in the strix-decline/v1 form (process log, /v1/capabilities). `lever`: the switch the decision gates;
// `requested`: what asked for it (the FAST column or the explicit setting text); `detail`: extra key=value fields.
inline void report_hip_moe_default(const HipGroupedMoeDecision& d, std::string_view lever, std::string_view requested,
                                   profile::DeclineOrigin origin, std::ostream& out, std::string_view detail = {}) {
    out << "strix-hip-moe-default identity=" << d.identity;
    if (!detail.empty()) out << ' ' << detail;
    if (!d.decline.empty()) out << " decline=" << d.decline;
    out << '\n';
    if (!d.decline.empty())
        profile::record_decline({.lever = std::string(lever), .requested = std::string(requested),
                                 .effective = d.identity, .origin = origin, .regime = {}, .reason = d.decline},
                                out);
}

}  // namespace strix::serve
