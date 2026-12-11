#pragma once
// Hy4-flash binders of the TOML spec path (hip_binders_hy4.hip). Hy4BindState is the engine-owned state the
// production forward keeps in Forward::Impl (src/hy4/hip/hy4_hip_forward.hip: caches, query operand image, rope tables,
// position words, indexer scratch, A8 workspace, greedy scratch, Engram staging), filled by the engine adapter that
// loads the pack; every pointer outlives the Programs bound against it.
#include "exec/hip_stage_binders.hpp"
#include "hy4/ref/hy4_host_ref.hpp"

#include <cstdint>
#include <functional>
#include <map>
#include <span>
#include <vector>

namespace strix {
struct HipGreedyRowsReply;
}

namespace strix::exec {

struct Hy4BindState {
    const hy4::Config* config = nullptr;
    std::uint32_t context = 0;  // positions the caches hold (layer_caches(config, l, context, 1))
    // per layer (index = layer): latent rows, indexer token-key ring, group keys (nullptr on sliding layers)
    std::vector<std::uint16_t*> latent, token_keys, group_keys;
    std::uint16_t* query_image = nullptr;  // [heads][kv_lora + qk_rope] bf16 operand image of the flash
    const float *cos_idx = nullptr, *sin_idx = nullptr, *cos_swa = nullptr, *sin_swa = nullptr;
    std::uint32_t* device_position = nullptr;  // [4] {pos, group rope slot, closing group, 0} (rows::position_words)
    std::uint32_t* flag = nullptr;             // non-finite store flag
    float* hc_partial = nullptr;               // max(mix_partial_floats<kSub>(1, hidden), <kHead>)
    // indexer
    const std::uint32_t* iota = nullptr;  // [context + 1] 0, 1, 2, ..
    std::uint32_t* list_n = nullptr;      // device list length (dense prefix)
    std::uint32_t* host_list_n = nullptr; // pinned [layers]
    std::uint32_t *index_list = nullptr, *index_count = nullptr, *score_keys = nullptr, *hist = nullptr;
    std::uint32_t group_cap = 0;
    // routed experts (A8): gate / up and down operand codes, per-layer status words [layers][8]
    std::int8_t *gate_codes = nullptr, *down_codes = nullptr;
    float *gate_deltas = nullptr, *gate_sums = nullptr, *down_deltas = nullptr, *down_sums = nullptr;
    std::uint32_t* expert_status = nullptr;
    // head
    std::uint8_t* greedy_partials = nullptr;
    std::uint64_t greedy_bytes = 0;
    HipGreedyRowsReply* greedy_reply = nullptr;  // device
    // Engram: [copy scale 4 x hidden | pre gamma hidden] per Engram layer (built at load, as engram_w1 in the forward),
    // pinned staging (one slot of engram_heads x engram_dim per Engram ordinal) and the host row read (shared Engram
    // hash + row reader) of the step's position into `rows`.
    std::map<std::int32_t, const float*> engram_w1;
    std::uint8_t* engram_stage = nullptr;
    std::function<void(std::int32_t layer, const HipStepHost& step, std::span<std::uint8_t> rows)> engram_read;
};

// Binders (built in the HIP library strix_exec_hip_hy4) for every hy4_binder_launchers() row; `context` and `state` outlive the returned binders.
[[nodiscard]] std::vector<HipStageBinder> hy4_stage_binders(const HipBindContext& context, const Hy4BindState& state);

} // namespace strix::exec
