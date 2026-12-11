#pragma once
// Inkling 2 Mini binders of the TOML spec path (hip_binders_inkling2.hip). models/spec/inkling2-mini.toml groups its
// stages into the calls the production resident forward makes on its HIP backend (`call` groups: embed, attn_input,
// attention, moe, final, head; inkling2_mini_resident_forward.hpp run / run_layer, MiniForwardBackend). One binder
// per group leader row binds the launch of the whole group to that production call through Inkling2StepCalls; the
// native copies (core entry save / restore, boundary capture, block hand-over) and the pass bank capture bind to the
// walk's own hooks. The walk (hip_inkling2_walk.hpp) owns the production images (hidden, entry, residual blocks,
// message bank, readouts, layer inputs, operator output, residual) and the session visit state, exactly as
// MiniResidentForward::ChunkForward: the arena values of the spec order the calls, the data lives in the walk.
#include "exec/hip_stage_binders.hpp"

#include <cstdint>
#include <string_view>
#include <vector>

namespace strix::exec {

// One logical visit of the walk (physical layer, pass of the looped core); edge stages have layer -1.
struct Inkling2Visit {
    std::int32_t layer = -1;
    std::uint32_t pass = 0;
};

enum class Inkling2Copy : std::uint8_t { save_core_entry, restore_core_entry, capture_boundary, save_block };

// The production calls of one decode row, in spec order. Implementations enqueue on the backend's stream, which is
// the executor's stream (the HipExecutor is constructed on it), so the program and the calls stay serial.
class Inkling2StepCalls {
public:
    virtual ~Inkling2StepCalls() = default;
    virtual void embed(const HipStepHost& step) = 0;                // embedding + embed norm into the hidden row
    virtual void copy(Inkling2Copy what, Inkling2Visit visit) = 0;  // the walk's pass / block hooks
    virtual void attention_input(Inkling2Visit visit) = 0;          // site readout + q/k/v layer-input norms
    virtual void attention(Inkling2Visit visit) = 0;                // attention + post convolution (+ residual add)
    virtual void moe(Inkling2Visit visit) = 0;                      // MoE-site readout + norm, MoE, convolution + add
    virtual void capture_bank(Inkling2Visit visit) = 0;             // previous-pass message bank
    virtual void final_norm() = 0;                                  // output readout + final norm
    virtual void head(const HipStepHost& step) = 0;                 // LM head + softcap
    virtual void pick(HipStepOut* out) = 0;                         // greedy pick into the executor's output row
};

struct Inkling2BindState {
    Inkling2StepCalls* calls = nullptr;  // outlives the Programs bound against it
};

// Binders (host, strix_exec_lowering) for every inkling2_binder_launchers() row; `context`
// and `state` outlive the returned binders.
[[nodiscard]] std::vector<HipStageBinder> inkling2_stage_binders(const HipBindContext& context, const Inkling2BindState& state);

// Visit of the request's first stage: the layer and pass of its instance (graph::instances walks the declared
// schedule, so the looped core's layers carry pass 0, 1, 2).
[[nodiscard]] Inkling2Visit inkling2_visit_of(const LaunchBindingRequest& request);

} // namespace strix::exec
