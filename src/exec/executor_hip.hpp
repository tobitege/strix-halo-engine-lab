#pragma once
// HIP executor of compiled stage programs (the TOML spec path on Strix). Same structure as CudaExecutor
// (executor_cuda.hpp): a Program of bound launches (kernel thunks, D2D copies, memsets) runs in declaration order on
// one stream against a stable device StepReplayBlock descriptor; the program's greedy pick writes one CudaStepOut
// per row to the executor's device output, which a ticket reads back. This first slice is eager and serial (no
// graph capture, no PDL, legacy descriptor layout, one step per ticket); the CUDA replay / chain forms come after
// the bitwise ticket against the production forwards passes.
//
// Kernel thunks come from HipStageResolver: each lowered stage (src/exec/lowering.cpp) names its catalogue row; a
// HipStageBinder registered for that row's launcher (symbol, mode) builds the typed launch. A stage whose row has no
// registered binder fails compile with its name, so a spec never runs half-bound.
#include "executor_cuda.hpp"
#include "strix/exec/compiler.hpp"
#include "strix/exec/lowering.hpp"

#include <cstdint>
#include <functional>
#include <memory>
#include <span>
#include <string_view>
#include <vector>

namespace strix::exec {

using HipStepOut = CudaStepOut;
using HipStepIn = CudaStepIn;
using HipNodeKind = CudaNodeKind;
using HipCopyArgs = CudaCopyArgs;
using HipMemsetArgs = CudaMemsetArgs;
using HipProgramBinding = CudaProgramBinding;  // readback must be executor; edges are ignored (serial stream)

struct HipTicket {
    std::uint64_t serial = 0;
};

// Builds the launch of one lowered stage. `request.launch.stages` carries the stage's port bindings; the binder
// reads weights and buffer addresses from its own context (the engine's loaded pack and arena).
struct HipStageBinder {
    std::string_view symbol, mode;  // LauncherRef of the catalogue row the binder serves
    std::function<KernelBinding(const LaunchBindingRequest&, const LoweredStage&)> bind;
};

// KernelResolver for Compiler over a lowering and its binders. The lowering outlives the resolver.
[[nodiscard]] KernelResolver hip_stage_resolver(const Lowering& lowering, std::vector<HipStageBinder> binders);
// Rows of the lowering with no registered binder ("stage symbol/mode"): empty when the spec can compile.
[[nodiscard]] std::vector<std::string> unbound_stages(const Lowering& lowering, std::span<const HipStageBinder> binders);

// One device and one serial host owner; construct with the device selected. `stream` null: the executor owns a
// non-blocking stream. Programs, their args and the buffers they address outlive every ticket that uses them.
class HipExecutor {
public:
    explicit HipExecutor(void* stream = nullptr);
    ~HipExecutor();
    HipExecutor(const HipExecutor&) = delete;
    HipExecutor& operator=(const HipExecutor&) = delete;

    // Stable device addresses to bind into Program::args (token / position rows in, greedy pick out).
    [[nodiscard]] session::StepReplayBlock* descriptor() const noexcept;
    [[nodiscard]] HipStepOut* output() const noexcept;
    [[nodiscard]] void* stream() const noexcept;

    [[nodiscard]] HipTicket submit(const Program& program, const HipStepIn& input, const HipProgramBinding& binding = {});
    // Consume a completed ticket; `out` holds program.key.rows elements.
    [[nodiscard]] bool poll(HipTicket ticket, std::span<HipStepOut> out);
    void wait(HipTicket ticket, std::span<HipStepOut> out);

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

// Host callback before each step's submit (token fed, its position): the spec binders' HipStepHost and the position
// words the step programs read are filled here (hip_stage_binders.hpp).
using HipStepHook = std::function<void(std::uint32_t token, std::uint32_t position)>;
// Picks the step program of a position (the position regimes of ProgramKey::pos). Null: `step` for every position.
using HipStepPicker = std::function<const Program&(std::uint32_t position)>;

// Greedy decode of one sequence (rows = 1): feeds `token` at `position`, runs the step, feeds the pick back.
// Stops after `steps` tokens or on a pick with a nonzero status. Returns the picked tokens.
[[nodiscard]] std::vector<std::uint32_t> hip_greedy_decode(HipExecutor& executor, const Program& step,
                                                           std::uint32_t token, std::uint32_t position,
                                                           std::uint32_t steps, const HipProgramBinding& binding = {},
                                                           const HipStepHook& on_step = {}, const HipStepPicker& pick = {});

} // namespace strix::exec
