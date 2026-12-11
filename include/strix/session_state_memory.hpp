#pragma once

#include "strix/session_state_layout.hpp"

#include <cstdint>
#include <vector>

namespace strix {
class DistributedStageStateMapping;

struct SessionStateMemoryBinding {
    std::uint64_t layout_identity = 0;

    std::uintptr_t device_base = 0;
    std::uint64_t device_bytes = 0;
    std::uint64_t device_allocation_generation = 0;

    std::uintptr_t host_base = 0;
    std::uint64_t host_bytes = 0;
    std::uint64_t host_allocation_generation = 0;
    // Explicit stage-local pools. Null preserves the complete legacy layout.
    const DistributedStageStateMapping* stage_mapping = nullptr;
};

struct SessionStateAddress {
    SessionStateComponent component =
        SessionStateComponent::attention_kv;
    PersistentState state_flag =
        PersistentState::none;
    SessionStateStorage storage =
        SessionStateStorage::device;
    std::uintptr_t address = 0;
    std::uint64_t bytes = 0;
    std::uint64_t allocation_generation = 0;
    bool provisional = false;
};

void validate_session_state_memory_binding(
    const SerialSessionStateLayout& layout,
    const SessionStateMemoryBinding& memory);

[[nodiscard]] SessionStateAddress resolve_session_state(
    const SerialSessionStateLayout& layout,
    const SessionStateMemoryBinding& memory,
    SessionStateComponent component);

[[nodiscard]] std::uint32_t indexed_attention_layer_ordinal(
    const ModelContract& model,
    std::uint32_t zero_based_layer);

[[nodiscard]] SessionStateAddress resolve_indexed_attention_layer_state(
    const SerialSessionStateLayout& layout,
    const SessionStateMemoryBinding& memory,
    const ModelContract& model,
    std::uint32_t zero_based_layer,
    SessionStateComponent component);

[[nodiscard]] std::uint32_t gdn_layer_ordinal(
    const ModelContract& model,
    std::uint32_t zero_based_layer);

[[nodiscard]] SessionStateAddress resolve_gdn_layer_state(
    const SerialSessionStateLayout& layout,
    const SessionStateMemoryBinding& memory,
    const ModelContract& model,
    std::uint32_t zero_based_layer,
    SessionStateComponent component);

// Occupied extent of one resolved per-layer state slice. KV and raw sparse-index state are token-major rows,
// one per position (IndexedAttentionStateLayout), and append-only: at frontier `rows` every byte a later step
// reads lies in rows [0, rows); the inactive capacity is unspecified (the SessionSnapshotPolicy::occupied_kv_v1
// contract). Recurrent matrices, convolutions and session-wide components are mutable and keep their extent.
// The slice must be one canonical layer (row bytes x layout.context_tokens) and rows <= context_tokens.
[[nodiscard]] SessionStateAddress occupied_layer_state(
    const SerialSessionStateLayout& layout,
    const ModelContract& model,
    SessionStateAddress state,
    std::uint64_t rows);

struct LayerStateView {
    std::uint32_t layer = 0;
    SessionStateAddress state;
};

// Persistent per-layer state of layers [begin, end) in the canonical transfer order: an indexed-attention layer
// gives attention_kv then sparse_index, a GDN layer recurrent_matrix then gdn_convolution. Each slice is clipped
// by occupied_layer_state to `rows` (rows = layout.context_tokens keeps every extent whole).
[[nodiscard]] std::vector<LayerStateView> resolve_layer_states(
    const SerialSessionStateLayout& layout,
    const SessionStateMemoryBinding& memory,
    const ModelContract& model,
    std::uint32_t begin,
    std::uint32_t end,
    std::uint64_t rows);

}  // namespace strix
