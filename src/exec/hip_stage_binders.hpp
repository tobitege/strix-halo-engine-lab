#pragma once
// Per-launcher argument binders of the TOML spec path on HIP (executor_hip.hpp HipStageBinder): each binder builds the
// typed arguments of the existing shared launcher a lowered stage names (src/exec/lowering.cpp, data/catalog/
// hip_decode.toml), in the call form of the production forward of its model:
//   hy4-flash      src/hy4/hip/hy4_hip_forward.hip (Impl::step / engram / site / attention / index_* / ffn, the head)
//   inkling2-mini  src/inkling2/inkling2_mini_resident_forward.hpp run / run_layer on MiniForwardBackend: one binder per
//                  spec call group, forwarding to the production call (hip_binders_inkling2.hpp, hip_inkling2_walk.hpp)
// No new kernel: a binder only fills the launcher's view from the engine's loaded pack, its arena and its state.
//
// Bind time vs enqueue time. Arena buffers, weights and state pointers are resolved when the Program is compiled and
// stored in the launch's argument bytes. Everything the production forward decides on the host per step (the token of
// the embedding gather, the position of a window flash, the visible group count of the score scan, the Engram rows
// read from host pages) is read by the thunk at enqueue time from HipStepHost, which the decode loop fills before each
// submit (hip_greedy_decode `on_step`). The step programs are keyed by position regime (ProgramKey::pos: prefix_dense,
// prefix_select, group_close) exactly as the declaration's `pos` stages.
//
// This header is host-only: the launcher tables let a host test check that every lowered stage of a spec has a
// binder; the binders themselves are built in hip_binders_hy4.hip (HIP) and hip_binders_inkling2.cpp (host: it forwards to calls).
#include "executor_hip.hpp"

#include <cstdint>
#include <functional>
#include <span>
#include <string_view>
#include <vector>

namespace strix::exec {

// The launcher (symbol, mode) pairs a binder set serves: one per catalogue row its spec lowers to, plus the native
// commands ("native", copy / clear / upload) the spec declares.
struct HipBinderName {
    std::string_view symbol, mode;
};
[[nodiscard]] std::span<const HipBinderName> hy4_binder_launchers() noexcept;
[[nodiscard]] std::span<const HipBinderName> inkling2_binder_launchers() noexcept;

// Host test helper: binders that only carry the names (no bind function), so unbound_stages() can be checked
// without a device. Never compiled into a Program (their bind throws).
[[nodiscard]] std::vector<HipStageBinder> name_only_binders(std::span<const HipBinderName> names);

// A device tensor of the loaded pack (ggml type id, bytes, row width in elements of dims[0]).
struct HipDeviceTensor {
    const std::uint8_t* data = nullptr;
    std::uint32_t type = 0;
    std::uint64_t bytes = 0;
    std::uint64_t width = 0;
    [[nodiscard]] const float* f() const noexcept { return reinterpret_cast<const float*>(data); }
};

// Host view of the step being enqueued (one row: decode). `tokens` is the whole sequence so far, ending with `token`
// (the Engram hash reads the n-gram behind the position).
struct HipStepHost {
    std::uint32_t token = 0, position = 0;
    std::vector<std::uint32_t> tokens;
};

// What every binder reads, provided by the engine adapter that owns the loaded pack.
struct HipBindContext {
    std::byte* arena = nullptr;  // device base of the Program's arena (Program::arena offsets)
    std::uint64_t arena_bytes = 0;
    // Weight by stage symbol ([source.names] key or tensor name) at a layer (-1: edge stage). Throws when absent.
    std::function<HipDeviceTensor(std::string_view symbol, std::int32_t layer)> weight;
    // Live-in value outside the arena (e.g. the residual stream "x" of the first layer, a bank). nullptr: unknown.
    std::function<void*(std::string_view value)> external;
    HipStepHost* step = nullptr;          // filled before each submit
    HipStepOut* step_output = nullptr;    // HipExecutor::output()
};

// Device address of stage port `port` (0..3 inputs, 4 = output) of the request's first stage.
[[nodiscard]] void* port_address(const HipBindContext& context, const LaunchBindingRequest& request, unsigned port);

} // namespace strix::exec
