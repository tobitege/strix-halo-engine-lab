#pragma once
// Plan of the fused low-rank controller tail on tensor cores (host-only; launches in controller_block_cuda.hpp)
// The narrow tail runs the operand norms and down projection in one launch, and the
// [forget, gain] gate pair, the controller values and the final norm in a second one, in place of the five launches of the
// shared tail (normalize pair, down, gate pair, controller, final norm). The plan and the admission are the shared ones
// (core/controller_block_plan.hpp); the arithmetic of every value is the arithmetic of the launch it replaces
// (dense/controller_block_body.inc).
#include "core/controller_block_plan.hpp"
#include "core/tall_bf16_plan.hpp"
#include "strix/device/decode_geometry.hpp"
#include "strix/exec/cohort_limits.hpp"

#include <algorithm>

namespace strix::cuda_core {

// The width of the tensor-core specialisation: the controller shape the shared plan is instantiated for.
inline constexpr unsigned kControllerWidth = core::controller_block::InstantiatedShape::width;
inline constexpr unsigned kControllerRegs = core::controller_block::row_regs(kControllerWidth);
static_assert(kControllerRegs != 0U && kControllerRegs * core::controller_block::kThreads == kControllerWidth);
// The readout is a separate launch on this backend.
[[nodiscard]] inline bool controller_block_admits(const core::controller_block::Args& a) noexcept {
    return a.message != nullptr && a.bank0 == nullptr &&
           a.bank1 == nullptr && core::controller_block::admits(a);
}

// Banks form (visit cut, site controller_read): the down launch computes the readout itself from the two normalized
// banks and the controller's query (the bits of the readout launch: dense/controller_block_body.inc) and stores it in
// the scratch's readout plane for the gate launch, so a controller is two launches without a readout launch. The
// shared admission covers the banks, the query and the scratch (which holds the readout plane) against every write.
[[nodiscard]] inline bool controller_block_banks_admits(const core::controller_block::Args& a) noexcept {
    const auto aligned = [](const void* p) { return reinterpret_cast<std::uintptr_t>(p) % alignof(float) == 0U; };
    return a.message == nullptr && a.bank0 != nullptr && a.bank1 != nullptr && a.query != nullptr &&
           a.width == kControllerWidth && aligned(a.bank0) && aligned(a.bank1) && aligned(a.query) &&
           core::controller_block::admits(a);
}
[[nodiscard]] constexpr bool controller_block_banks_form(const core::controller_block::Args& a) noexcept {
    return a.message == nullptr;
}
// Either narrow form.
[[nodiscard]] inline bool controller_block_narrow_admits(const core::controller_block::Args& a) noexcept {
    return controller_block_banks_form(a) ? controller_block_banks_admits(a) : controller_block_admits(a);
}

// The independent controllers of one site as one launch per leaf (grid z = stream): every stream admitted alone and
// the shared stream rules (same rows and width, writes apart from everything another stream touches).
[[nodiscard]] inline bool controller_block_site_admits(const core::controller_block::Streams& s) noexcept {
    if (!core::controller_block::streams_admit(s)) return false;
    for (unsigned i = 0; i < s.count; ++i)
        if (!controller_block_admits(s.args[i])) return false;
    return true;
}
// The same site in the banks form: every stream computes its own readout (one form per site launch).
[[nodiscard]] inline bool controller_block_site_banks_admits(const core::controller_block::Streams& s) noexcept {
    if (!core::controller_block::streams_admit(s)) return false;
    for (unsigned i = 0; i < s.count; ++i)
        if (!controller_block_banks_admits(s.args[i])) return false;
    return true;
}
[[nodiscard]] inline bool controller_block_site_narrow_admits(const core::controller_block::Streams& s) noexcept {
    return s.count != 0U && controller_block_banks_form(s.args[0]) ? controller_block_site_banks_admits(s)
                                                                   : controller_block_site_admits(s);
}

// The wide tail uses the existing scratch allocation. The controlled plane first
// holds the two packed BF16 operand rows, then the blend. The unused readout
// plane holds the FP32 Split-K partials and the latent plane holds the BF16 result.
inline constexpr unsigned kControllerWideMaxRows = 128U;
inline constexpr unsigned kControllerRowsPerTile = 8U;
inline constexpr unsigned kControllerDownSplits = core::tall::Bf16ExactPlan::segments;
inline constexpr unsigned kControllerDownChunk = core::tall::Bf16ExactPlan::blocks_per_group *
    core::tall::Bf16ExactPlan::block_k;
inline constexpr unsigned kControllerDownStride = kControllerDownSplits * kControllerDownChunk;
static_assert(2U * kControllerWidth % kControllerDownChunk == 0U);
static_assert(kControllerDownSplits * core::controller_block::kRank <= kControllerWidth);

[[nodiscard]] inline bool controller_block_wide_admits(const core::controller_block::Args& a) noexcept {
    return a.message != nullptr && a.rows > core::controller_block::kMaxRows &&
           core::controller_block::admits(a, exec::kWideVerifyMaxRows);
}

// A panel uses the same row-local reductions and scratch layout as M128.
[[nodiscard]] inline core::controller_block::Args controller_block_panel(
    const core::controller_block::Args& args, unsigned first) noexcept {
    auto panel = args;
    panel.rows = std::min(kControllerWideMaxRows, args.rows - first);
    const auto offset = std::size_t{first} * args.width;
    panel.raw += offset;
    panel.message += offset;
    panel.output += offset;
    panel.scratch += core::controller_block::scratch_elements_for(first, args.width);
    panel.scratch_elements = core::controller_block::scratch_elements_for(panel.rows, args.width);
    return panel;
}

[[nodiscard]] inline bool controller_block_admits(const core::controller_block::Args& a, bool wide) noexcept {
    return wide ? controller_block_wide_admits(a) : controller_block_admits(a);
}

// One block per eight latents of the down projection; one block per eight 16-output tiles of the gate pair.
inline constexpr unsigned kControllerDownBlocks = core::controller_block::kRank / 8U;
inline constexpr unsigned kControllerGateTile = 16U;
[[nodiscard]] constexpr unsigned controller_gate_blocks(unsigned width) noexcept {
    return width / (8U * kControllerGateTile);
}

// streams: the controllers of one site launch (grid z; SiteControllers in dense/controller_block_body.inc).
[[nodiscard]] constexpr device::LaunchGeometry controller_down_geometry(unsigned rows = 1U,
                                                                        unsigned streams = 1U) noexcept {
    auto geometry = device::decode_geometry::row_groups(kControllerDownBlocks, rows, core::controller_block::kThreads);
    geometry.blocks[2] = streams;
    return geometry;
}
[[nodiscard]] constexpr device::LaunchGeometry controller_gate_geometry(unsigned width, unsigned rows = 1U,
                                                                        unsigned streams = 1U) noexcept {
    auto geometry = device::decode_geometry::row_groups(controller_gate_blocks(width), rows,
                                                        core::controller_block::kThreads);
    geometry.blocks[2] = streams;
    return geometry;
}

}  // namespace strix::cuda_core
