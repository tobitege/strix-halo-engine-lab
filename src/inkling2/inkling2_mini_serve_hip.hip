#include "strix/hip/legacy_intrinsics.hpp"
#include "strix/hip/legacy_launch.hpp"
#include "inkling2_mini_serve_device.hpp"
#include "strix/serve/hip_grouped_moe_default.hpp"
#include "strix/device/hip_gate.hpp"

namespace strix::inkling2 {

MiniServeCohort make_mini_hip_cohort(const MiniServeOptions& requested) {
    auto opt = requested;
    const auto& bound = serve::measure_startup("hip_device_gate", [&]() -> const device::Bound& {
        return device::bind_hip(mini_serve_device_request(opt), opt.devices_path);
    });
    // The startup ladder rows (grouped MoE FAST default, expert image) decide here, with the device named.
    const auto tier = mini_bind_hip_startup_device(opt, bound.visible.arch, std::cerr);
    opt.hip_decode_wmma_unset = std::string(mini_hip_decode_wmma_unset(tier));
    const auto expert_image = mini_expert_nvfp4_policy(tier);
    opt.experts_nvfp4 = expert_image.has_value();
    if (expert_image) opt.expert_nvfp4_policy = *expert_image;
    const auto grouped = opt.hip_register_moe
        ? lowprec::hip_register_decode_capability(bound.visible.arch)
        : lowprec::expert_batch_decode_capability(lowprec::capabilities(lowprec::device_for_gfx(bound.visible.arch)));
    if (opt.hip_register_moe && !grouped.register_wmma)
        throw std::invalid_argument("STRIX_INK_WIDE_GROUPED_MOE=wmma requires HIP gfx1151");
    const bool packed = mini_served_packed_decode(true, opt.served_cli_route,
                                                  opt.packed_decode_flag, opt.expert_batch_decode_flag);
    // Binding: the shared switch (explicit 1/wmma, or the FAST default through the resolver), as the command line.
    const auto decision = serve::resolve_hip_grouped_switch(opt.wide_grouped_moe,
        envcfg::text(serve::kHipWideGroupedSwitch.data()),
        {.backend = "hip", .grouped_device = grouped.min_rows != 0U, .packed_route = packed});
    if (opt.wide_grouped_moe && !decision.grouped)
        serve::report_hip_moe_default(decision, serve::kHipWideGroupedSwitch, "fast-default",
                                      profile::DeclineOrigin::backend, std::cerr);
    const bool wide = decision.grouped;
    if (wide && grouped.min_rows == 0U)
        throw std::invalid_argument("STRIX_INK_WIDE_GROUPED_MOE requires an RDNA3 or RDNA3.5 HIP device");
    if (wide && !packed)
        throw std::invalid_argument("STRIX_INK_WIDE_GROUPED_MOE requires packed HIP decode");
    return make_mini_device_cohort(opt, bound, "HIP", 0U, lowprec::bind_hip_grouped_fp16(
        wide ? grouped : lowprec::ExpertBatchDecodeCapability{}, opt.hip_moe_fp16, bound.visible.arch, std::cerr));
}

} // namespace strix::inkling2
