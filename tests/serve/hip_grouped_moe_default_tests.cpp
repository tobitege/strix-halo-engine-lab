// Host test: shared FAST default resolver for the HIP grouped BF16 MoE decode and its pretile image.
#include "strix/serve/hip_grouped_moe_default.hpp"

#include <cstdio>
#include <cstdlib>
#include <sstream>
#include <stdexcept>
#include <string>

namespace {
void require(bool ok, const char* what) {
    if (!ok) { std::fprintf(stderr, "FAIL %s\n", what); std::exit(1); }
}
bool refused(const strix::serve::HipGroupedMoeReceipt& r, const char* wide, int pretile) {
    try {
        (void)strix::serve::require_hip_moe_arm(r, wide, pretile);
    } catch (const std::runtime_error&) {
        return true;
    }
    return false;
}
}  // namespace

int main() {
    using namespace strix::serve;
    constexpr std::uint64_t GiB = 1ULL << 30;
    // Not a profile default (explicit or EXACT): the resolver leaves everything alone.
    auto d = resolve_hip_grouped_moe({});
    require(!d.grouped && d.decline.empty(), "no default outside FAST");
    // CUDA, non-RDNA3, non-packed routes decline to packed R1 with a reason.
    d = resolve_hip_grouped_moe({.profile_default = true, .backend = "cuda", .grouped_device = true, .packed_route = true});
    require(!d.grouped && d.identity == "packed-r1" && !d.decline.empty(), "CUDA declines");
    // CUDA FAST with STRIX_CUDA_FAST_GROUPED_MOE=1: the width-independent image, or packed R1 with a reason.
    d = resolve_hip_grouped_moe({.profile_default = true, .backend = "cuda", .grouped_device = true, .packed_route = true,
                                 .cuda_fixed = true});
    require(d.grouped && d.decline.empty() && d.identity == "grouped-bf16-expert-decode-cuda-all-target@1",
            "CUDA fixed default binds the all-target image");
    d = resolve_hip_grouped_moe({.profile_default = true, .backend = "cuda", .grouped_device = false, .packed_route = true,
                                 .cuda_fixed = true});
    require(!d.grouped && d.identity == "packed-r1" && !d.decline.empty(), "CUDA fixed default needs SM120");
    d = resolve_hip_grouped_moe({.profile_default = true, .backend = "cuda", .grouped_device = true, .cuda_fixed = true});
    require(!d.grouped && d.decline.find("MoE override") != std::string::npos, "CUDA fixed default refuses route overrides");
    d = resolve_hip_grouped_moe({.profile_default = true, .backend = "hip", .grouped_device = true, .packed_route = true,
                                 .cuda_fixed = true});
    require(d.grouped && d.identity == "grouped-bf16", "the CUDA input never changes the HIP decision");
    d = resolve_hip_grouped_moe({.profile_default = true, .backend = "hip", .grouped_device = false, .packed_route = true});
    require(!d.grouped && !d.decline.empty(), "device declines");
    d = resolve_hip_grouped_moe({.profile_default = true, .backend = "hip", .grouped_device = true, .packed_route = false});
    require(!d.grouped && !d.decline.empty(), "route declines");
    HipGroupedMoeInputs in{.profile_default = true, .backend = "hip", .grouped_device = true, .packed_route = true};
    d = resolve_hip_grouped_moe(in);
    require(d.grouped && d.identity == "grouped-bf16" && d.decline.empty(), "HIP FAST grouped");
    // Pretile admitted when free memory covers the image plus the KV/slot reserve.
    in.pretile_bytes = 13759414272ULL;  // Inkling B2 receipt
    in.free_bytes = 100 * GiB;
    in.reserve_bytes = 60 * GiB;
    auto p = resolve_hip_pretile(in, d);
    require(p.pretile && p.identity == "grouped-bf16+pretile", "pretile admitted");
    in.free_bytes = 70 * GiB;  // 70 - 12.8 < 60
    p = resolve_hip_pretile(in, d);
    require(!p.pretile && p.grouped && p.identity == "grouped-bf16" && !p.decline.empty(), "low memory: grouped only");
    in.free_bytes = 10 * GiB; in.reserve_bytes = 0;  // image larger than free
    p = resolve_hip_pretile(in, d);
    require(!p.pretile, "image larger than free memory");
    in.free_bytes = 100 * GiB; in.explicit_pretile = 0;
    p = resolve_hip_pretile(in, d);
    require(!p.pretile && p.decline == "pretile forced off", "explicit off wins");
    in.explicit_pretile = 1; in.free_bytes = 0;
    p = resolve_hip_pretile(in, d);
    require(p.pretile && p.decline.empty(), "lazy OFF: explicit on is the eager incumbent (not budgeted)");
    in.lazy_budget = true;
    p = resolve_hip_pretile(in, d);
    require(!p.pretile && !p.decline.empty(), "explicit on retains physical headroom");
    in.free_bytes = 24 * GiB;
    in.reserve_bytes = 60 * GiB;
    p = resolve_hip_pretile(in, d);
    require(p.pretile, "explicit on can trade slot capacity for a fitted image");
    // Headroom only under the lazy budget: 14 GiB free holds the 12.8 GiB image without it, not after 1/8.
    in.explicit_pretile = -1; in.free_bytes = 14 * GiB; in.reserve_bytes = 0;
    require(!resolve_hip_pretile(in, d).pretile, "lazy budget keeps the serving headroom");
    in.lazy_budget = false;
    require(resolve_hip_pretile(in, d).pretile, "lazy OFF reads the whole free figure (def3g)");
    in.explicit_pretile = -1; in.pretile_bytes = 0;
    p = resolve_hip_pretile(in, d);
    require(!p.pretile && !p.decline.empty(), "no NVFP4 bank");
    // The speculation-window tapes are part of the slot promise BEFORE the pretile decision (slot_footprint with the
    // requested windows): memory that fits the image plus plain slots but not plus the tapes declines the image with a
    // printed strix-decline/v1 line; the windows are never silently dropped after the image took their bytes.
    {
        HipGroupedMoeInputs w{.profile_default = true, .backend = "hip", .grouped_device = true, .packed_route = true};
        w.pretile_bytes = 13759414272ULL;
        w.free_bytes = 30 * GiB;
        const std::uint64_t plain_slot = 2 * GiB, window_slot = 3 * GiB;
        w.reserve_bytes = hip_pretile_kv_reserve(plain_slot, plain_slot, 8U, 0U);
        require(resolve_hip_pretile(w, d).pretile, "image fits beside plain slots");
        w.reserve_bytes = hip_pretile_kv_reserve(window_slot, window_slot, 8U, 0U);
        require(w.reserve_bytes > hip_pretile_kv_reserve(plain_slot, plain_slot, 8U, 0U), "tapes grow the promise");
        const auto tapes = resolve_hip_pretile(w, d);
        require(!tapes.pretile && tapes.grouped && tapes.decline.find("KV/slot reserve") != std::string::npos,
                "window tapes decline the pretile image");
        std::ostringstream line;
        report_hip_grouped_decision(tapes, line);
        require(line.str().find("strix-decline/v1") != std::string::npos, "pretile decline is printed");
    }
    // Switch parsing matches EnvFlagMatch::exact.
    require(explicit_switch(nullptr) == -1 && explicit_switch("") == -1 && explicit_switch("1") == 1 &&
            explicit_switch("0") == 0 && explicit_switch("yes") == 0, "switch parsing");
    // One load-time identity: first bind wins, a different later value is refused.
    require(hip_pretile_load::bind(true) && hip_pretile_load::enabled(), "first bind");
    require(hip_pretile_load::bind(true) && !hip_pretile_load::bind(false) && hip_pretile_load::enabled(), "frozen");
    // A retry whose memory verdict differs is reported as disagreeing with the bound identity (never silent).
    require(hip_pretile_load::rebind(true).agrees && hip_pretile_load::rebind(true).bound, "rebind same agrees");
    const auto differs = hip_pretile_load::rebind(false);
    require(!differs.agrees && differs.bound && hip_pretile_load::enabled(), "rebind differing verdict disagrees");
    {
        // Lazy KV budget on a retried decoder (bound on): an admitted image agrees; a candidate whose memory no longer
        // admits it is refused (on->off -> the caller throws DeviceAllocationError); bound off, a fit only declines.
        const HipGroupedMoeInputs fits{.pretile_bytes = 1ULL << 20U, .free_bytes = 1ULL << 34U, .lazy_budget = true};
        const HipGroupedMoeInputs tight{.pretile_bytes = 1ULL << 33U, .free_bytes = 1ULL << 33U, .lazy_budget = true};
        const auto agree = bind_hip_pretile_budget(fits);
        require(agree.decision.pretile && agree.rebound.agrees && !agree.bound_image_refused(), "budget bind agrees");
        const auto refused = bind_hip_pretile_budget(tight);
        require(!refused.decision.pretile && refused.bound_image_refused() && hip_pretile_load::enabled(),
                "bound image refused on->off");
        hip_pretile_load::state().store(0);
        const auto off_on = bind_hip_pretile_budget(fits);
        require(!off_on.decision.pretile && !off_on.bound_image_refused() && !off_on.decision.decline.empty() &&
                !hip_pretile_load::enabled(), "off->on declines without an image");
        hip_pretile_load::state().store(1);
    }
    // One switch for strix-serve and the HIP command line: unset = FAST default through the resolver,
    // explicit 1 = grouped, wmma = the register arm, lever off = packed R1.
    const HipGroupedMoeInputs hip{.backend = "hip", .grouped_device = true, .packed_route = true};
    require(resolve_hip_grouped_switch(true, nullptr, hip).identity == "grouped-bf16", "switch default grouped");
    require(!resolve_hip_grouped_switch(true, nullptr, {.backend = "hip", .grouped_device = true}).grouped,
            "switch default declines non-packed");
    require(resolve_hip_grouped_switch(true, "1", {}).grouped, "switch explicit 1");
    require(resolve_hip_grouped_switch(true, "wmma", hip).identity == "register-wmma", "switch wmma");
    require(!resolve_hip_grouped_switch(false, nullptr, hip).grouped, "switch off");
    // KV/slot reserve: the slot cap's promise minus slot zero's resident part, capped by an explicit KV budget.
    require(hip_pretile_kv_reserve(GiB, GiB, 64, 0) == 63 * GiB, "reserve 64 slots");
    require(hip_pretile_kv_reserve(GiB, 0, 4, 2 * GiB) == 2 * GiB, "reserve kv cap");
    require(hip_pretile_kv_reserve(GiB, GiB, 1, 0) == 0 && hip_pretile_kv_reserve(0, 0, 8, 0) == 0, "reserve none");
    require(hip_pretile_kv_reserve(~0ULL, 0, 2, 0) == ~0ULL, "reserve saturates");
    // Strict receipt: an explicit arm that is not the one running refuses the load.
    const HipGroupedMoeReceipt wm_pretile{.grouped = true, .register_wmma = true};
    require(refused(wm_pretile, "wmma", 1), "wmma + pretile=1 refused (no image on the register arm)");
    require(!refused(wm_pretile, "wmma", -1), "wmma alone runs");
    const HipGroupedMoeReceipt bank{.grouped = true, .pretile_decided = true, .pretile_bytes = 13 * GiB};
    require(!refused(bank, nullptr, -1) && !refused(bank, "1", 1), "grouped + bank");
    require(refused(bank, nullptr, 0) && refused(bank, "wmma", -1), "bank against a forced-off or wmma request");
    const HipGroupedMoeReceipt plain{.grouped = true};
    require(refused(plain, "1", 1) && !refused(plain, "1", 0), "pretile=1 without bank refused");
    require(refused(HipGroupedMoeReceipt{}, "1", -1), "wide=1 without grouped refused");
    require(!refused(HipGroupedMoeReceipt{.grouped = true, .pretile_decided = true}, nullptr, -1),
            "profile default never refused");
    require(bank.line() == "strix-hip-moe-receipt/v1 identity=grouped-bf16+pretile pretile_bytes=" +
                std::to_string(13 * GiB) + " bank=active decided=1", "receipt line");
    std::puts("hip_grouped_moe_default_tests PASS");
    return 0;
}
