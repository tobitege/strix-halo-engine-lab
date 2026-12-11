#include "strix/spec/mtp/hip_mtp_fast_draft.hpp"
#include <cstdio>

namespace {
using strix::HipMtpFfnGeometry;
using strix::hip_mtp_fast_moe_geometry_supported;
using strix::hip_mtp_fast_moe_workspace_floats_for;
constexpr HipMtpFfnGeometry qwen4{2048U,512U,256U,8U};
static_assert(hip_mtp_fast_moe_geometry_supported(strix::hip_mtp_flash_next_ffn));
static_assert(hip_mtp_fast_moe_geometry_supported(qwen4));
static_assert(strix::hip_mtp_fast_moe_workspace_floats==7041U);
static_assert(hip_mtp_fast_moe_workspace_floats_for(strix::hip_mtp_flash_next_ffn)==7041U);
static_assert(hip_mtp_fast_moe_workspace_floats_for(qwen4)==4609U);
static_assert(!hip_mtp_fast_moe_geometry_supported(HipMtpFfnGeometry{}));
static_assert(!hip_mtp_fast_moe_geometry_supported(HipMtpFfnGeometry{2048U,512U,256U,10U}));
static_assert(!hip_mtp_fast_moe_geometry_supported(HipMtpFfnGeometry{2560U,640U,256U,10U}));
static_assert(!hip_mtp_fast_moe_geometry_supported(HipMtpFfnGeometry{2560U,512U,512U,10U}));
static_assert(!hip_mtp_fast_moe_geometry_supported(HipMtpFfnGeometry{4096U,512U,256U,8U}));
static_assert(!hip_mtp_fast_moe_geometry_supported(HipMtpFfnGeometry{2048U,640U,256U,8U}));
static_assert(strix::HipMtpFastMoeViews{}.geometry.hidden==2560U && strix::HipMtpFastMoeViews{}.geometry.top_k==10U);

int fail(const char* what) {std::fprintf(stderr,"mtp fast draft geometry: %s\n",what);return 1;}
} // namespace

int main() {
    // Run-time copies of the constexpr checks (a volatile geometry defeats constant folding).
    volatile std::uint32_t top_k=8U;
    const HipMtpFfnGeometry runtime{2048U,512U,256U,top_k};
    if(!hip_mtp_fast_moe_geometry_supported(runtime)) return fail("Qwen4 geometry not supported");
    if(hip_mtp_fast_moe_workspace_floats_for(runtime)!=4609U) return fail("Qwen4 workspace is not 4609 floats");
    const HipMtpFfnGeometry odd{2048U,512U,256U,top_k+1U};
    if(hip_mtp_fast_moe_geometry_supported(odd)) return fail("top-9 geometry admitted");
    const strix::HipMtpFastMoeViews views{};
    if(hip_mtp_fast_moe_workspace_floats_for(views.geometry)!=strix::hip_mtp_fast_moe_workspace_floats)
        return fail("default views geometry is not Flash Next");
    std::puts("mtp fast draft geometry tests passed");
    return 0;
}
