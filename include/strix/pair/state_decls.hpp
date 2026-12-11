#pragma once
// Prompt-state declarations for strix/pair/state_owners.hpp: tensors only (owner, bytes, layers). MiniMax and GLM are
// bound from their model TOML in include/strix/{minimax,glm}/pair_state.hpp (same namespace). Qwen is bound here.
// DeepSeek V4.1 still declares approximate capacity separately from its serializer.
// No family decides here what crosses which link; the shared planner does. Sizes are the consumer's import contract
// today (file:line in each piece); a format change updates the declaration and the host test that pins its totals.
#include <array>
#include <cstddef>
#include <cstdint>

#include "strix/deepseek41_attention_state.hpp"
#include "strix/model_data/qwen3_8_flash_next.hpp"
#include "strix/pair/state_owners.hpp"

namespace strix::pair::state::decl {

// DeepSeek V4.1 pair: the whole serialized state is the same on both ranks; the serve app already takes ONE copy and
// rank 0 relays it (apps/deepseek41_serve_main.cpp:2874-2875). Four KV sources (three ratio-2 at N/2 entries, one at
// N), FP4 KV 288 B + FP4 IK 68 B per entry (include/strix/ds41_attention.hpp:28-36), token ids 4 B, 40 window rings
// of capacity 136 x 528 B. rows = N. This is a tensor/token capacity estimate, NOT serialized traffic:
// carry/top-k capacity assumes three 1024-float carries and eight full 512-entry top-k vectors, and excludes framing.
// Use ds41_serialized_bytes with the actual state for wire traffic (short/absent vectors included).
inline constexpr std::array<Piece, 7> ds41_pieces{{
    {"kv_ratio2", 0, Owner::shared, Extent::rows, 288, 3, 0, 1, 2, 0, "src/ds41_attention.cpp:130-146"},
    {"kv_full", 1, Owner::shared, Extent::rows, 288, 1, 0, 1, 1, 0, "src/ds41_attention.cpp:130-146"},
    {"ik_ratio2", 2, Owner::shared, Extent::rows, 68, 3, 0, 1, 2, 0, "include/strix/ds41_attention.hpp:28-36"},
    {"ik_full", 3, Owner::shared, Extent::rows, 68, 1, 0, 1, 1, 0, "include/strix/ds41_attention.hpp:28-36"},
    {"token_ids", 4, Owner::shared, Extent::rows, 4, 1, 0, 1, 1, 0, "src/hip_deepseek41_batch_forward.hip:1490-1526"},
    {"window_rings", 5, Owner::shared, Extent::fixed, 136U * 528U, 40, 0, 1, 1, 0, "src/hip_ds41_attention.hip:122,1375-1395"},
    {"carry_topk_capacity", 6, Owner::shared, Extent::fixed, 28672, 1, 0, 1, 1, 0, "src/hip_deepseek41_device_forward.hip:1247-1263"},
}};
inline constexpr Family ds41{"deepseek-v4.1", "N", ds41_pieces, 2, 256, false, true,
                             "shipped relay: apps/deepseek41_serve_main.cpp:2874-2875"};

// Reuse the serializer's layout, including every vector length, header and digest; no second wire-size formula.
[[nodiscard]] inline std::uint64_t ds41_serialized_bytes(const deepseek41::AttentionState& state) {
    deepseek41::AttentionFrame frame;
    frame.token_count = state.tokens.size();
    for (const auto& layer : state.layers) {
        deepseek41::AttentionFrameLayer f;
        f.ring_bytes = layer.ring.size();
        f.kv_bytes = layer.kv.size();
        f.idx_bytes = layer.idx_keys.size();
        f.carry_floats = layer.carry.size();
        f.topk_count = layer.topk.size();
        frame.layers.push_back(f);
    }
    deepseek41::plan_attention_frame(frame);
    return frame.total;
}

// Qwen3.8-Flash-Next: 48 layers, QSA at (layer + 1) % 4 == 0 (src/session_state_memory.cpp resolve_layer_states), GDN on the
// other 36. On a pair each layer's state belongs to the stage that runs it (src/distributed_stage_state.cpp:76-104);
// PLE, n-gram ids and the MTP layer belong to stage A (input stage, apps/hip_qwen_prefill_mtp_handoff.inc run_pair_tiled_mtp_prompt);
// the position is replicated (8 B). rows = N; MTP rows stop one short.
namespace qwen_data = ::strix::model_data::qwen3_8_flash_next::pair;
inline constexpr auto qwen_pieces = pieces_of(qwen_data::state::name, qwen_data::state::kind, qwen_data::state::owner,
    qwen_data::state::extent, qwen_data::state::bytes, qwen_data::state::layers, qwen_data::state::layer0,
    qwen_data::state::layer_stride, qwen_data::state::row_div, qwen_data::state::rows_less, qwen_data::state::source);
inline constexpr Family qwen_pair{qwen_data::family, qwen_data::rows_of, qwen_pieces,
    ::strix::model::narrow<std::uint32_t>(qwen_data::world), ::strix::model::narrow<std::uint32_t>(qwen_data::block_rows),
    qwen_data::prefix_rows_invariant, qwen_data::shared_once_default, qwen_data::shared_once_source};
inline constexpr Family qwen_single{qwen_data::family, qwen_data::rows_of, qwen_pieces, 1, qwen_pair.block_rows,
    qwen_pair.prefix_rows_invariant, false, "single destination"};

inline constexpr std::array<const Family*, 3> all{&ds41, &qwen_pair, &qwen_single};

}  // namespace strix::pair::state::decl
