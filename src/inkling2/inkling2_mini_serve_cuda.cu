#include "inkling2_mini_serve_device.hpp"
#include "strix/serve/hip_grouped_moe_default.hpp"
#include "strix/device/cuda_enumerator.hpp"

namespace strix::inkling2 {

MiniServeCohort make_mini_cuda_cohort(const MiniServeOptions& opt) {
    // The device binding lives for the process. A reference declaration here triggers
    // GCC -Wdangling-reference because bind_cuda takes a temporary request.
    const auto* bound = serve::measure_startup("cuda_device_gate", [&] {
        return &device::bind_cuda(mini_serve_device_request(opt), opt.devices_path);
    });
    const int requested = strix::envcfg::integer("STRIX_INKLING_COLD_LAYERS", 0);
    const auto cold_layers = !bound->visible.integrated && requested > 0 ? static_cast<unsigned>(requested) : 0U;
    if (cold_layers) std::cerr << "Inkling cold expert layers " << cold_layers << '\n';
    const auto& arch = bound->visible.arch;
    const auto device = arch == "sm_120" || arch == "sm_121" ? lowprec::Device::sm_120 : lowprec::Device::unknown;
    opt.decode_step.require_native(device == lowprec::Device::sm_120);
    // Binding: the shared CUDA grouped rule (serve::ResidentArithmeticPolicy::bind_cuda_grouped_switch, also the command
    // line). The FAST default declines to packed R1; the fixed image comes only from the resolution (`all`: explicit,
    // the resident step plan, or STRIX_CUDA_FAST_GROUPED_MOE=1 through mini_bind_cuda_fixed_grouped).
    const auto grouped = serve::ResidentArithmeticPolicy::from_env(opt.tier, false).bind_cuda_grouped_switch(
        opt.wide_grouped_moe, opt.cuda_fixed_grouped_moe, envcfg::text(serve::kHipWideGroupedSwitch.data()),
        !opt.expert_batch_decode_flag && !opt.route_prune && opt.integer_projection.decode_moe == MiniIntegerMode::off,
        lowprec::capabilities(device), kMiniWideGroupedMoe, std::cerr);
    return make_mini_device_cohort(opt, *bound, "CUDA", cold_layers, grouped);
}

} // namespace strix::inkling2
