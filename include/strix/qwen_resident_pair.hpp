#pragma once
// Qwen described-model binding of the resident pair forms (strix/deploy/resident_pair.hpp). The model supplies only
// its contract dimensions and the checkpoint census per layer; the shared partition resolver selects the stage
// ranges and the provider accounts for each range's state. Layout (models/qwen4-35b-a3b.toml): every
// `full_attention_interval`-th layer is QSA (KV cache plus the
// compressed index rows), the others GDN (FP32 recurrent matrix plus BF16 conv history). The seam row is the HC
// residual streams plus the layer input in BF16 and one FP32 word per stream, the same row the pair prefill sends
// (cx-q4pair: 20,496 B per row for Qwen4).
#include <cstdint>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "strix/deploy/resident_pair.hpp"

namespace strix::qwen_resident {

struct Shape {
    std::string model;
    std::uint64_t layers = 0, interval = 0, hidden = 0, hc_count = 0;
    std::uint64_t kv_heads = 0, head_dim = 0;
    std::uint64_t gdn_key_heads = 0, gdn_key_dim = 0, gdn_value_heads = 0, gdn_value_dim = 0, gdn_conv_kernel = 0;
    std::uint64_t index_kv_heads = 0, index_head_dim = 0, index_ratio = 1;
    [[nodiscard]] bool attention(std::uint32_t l) const { return interval && (l + 1U) % interval == 0U; }
    [[nodiscard]] std::uint64_t seam_row_bytes() const { return (hc_count + 1U) * hidden * 2U + hc_count * 4U; }
    [[nodiscard]] std::uint64_t decode_seam_row_bytes() const { return hc_count * hidden * 2U; }
    [[nodiscard]] std::uint64_t gdn_fixed_bytes() const {
        const auto channels = 2U * gdn_key_heads * gdn_key_dim + gdn_value_heads * gdn_value_dim;
        return gdn_value_heads * gdn_key_dim * gdn_value_dim * 4U + channels * gdn_conv_kernel * 2U;
    }
    [[nodiscard]] std::uint64_t qsa_bytes(std::uint64_t context) const {
        const auto index_rows = (context + index_ratio - 1U) / index_ratio;
        return 2U * kv_heads * head_dim * 2U * context + index_kv_heads * index_head_dim * 2U * index_rows;
    }
};

// Any contract with the ModelContract field names (strix/model_contract.hpp).
template<class Contract> [[nodiscard]] Shape shape_of(const Contract& c) {
    Shape s;
    s.model = std::string(c.name);
    s.layers = c.hidden_layers;
    s.interval = c.full_attention_interval;
    s.hidden = c.hidden_size;
    s.hc_count = c.hc_count;
    s.kv_heads = c.kv_heads;
    s.head_dim = c.head_dim;
    s.gdn_key_heads = c.gdn_key_heads;
    s.gdn_key_dim = c.gdn_key_head_dim;
    s.gdn_value_heads = c.gdn_value_heads;
    s.gdn_value_dim = c.gdn_value_head_dim;
    s.gdn_conv_kernel = c.gdn_conv_kernel;
    s.index_kv_heads = c.indexer_kv_heads;
    s.index_head_dim = c.indexer_head_dim;
    s.index_ratio = c.indexer_compress_ratio ? c.indexer_compress_ratio : 1U;
    return s;
}

// Inventory for the shared provider. `layer_weights` comes from the checkpoint census (one entry per trunk layer);
// `topologies` lists the executors this binary links ("pipeline" for layers, "tp2" for tensor).
// `cut` pins the existing two-stage layout. For longer pipelines the resolver supplies all stage ranges.
[[nodiscard]] inline deploy::LayerInventory inventory(const Shape& s, std::vector<std::uint64_t> layer_weights,
                                                      std::uint64_t embed, std::uint64_t head, std::uint64_t mtp,
                                                      std::uint32_t prefill_rows, std::vector<std::string> topologies,
                                                      std::uint32_t cut = 0, std::uint32_t max_slots = 4) {
    if (layer_weights.size() != s.layers) throw std::invalid_argument(s.model + ": layer census does not match the contract");
    deploy::LayerInventory inv;
    inv.model = s.model;
    inv.link = "usb4auto";
    inv.topologies = std::move(topologies);
    inv.layer_weights = std::move(layer_weights);
    inv.embed_weights = embed;
    inv.head_weights = head;
    inv.whole_model_weights = mtp;  // the next-token block stays on rank 0 with the whole model
    inv.layer_state = [s](std::uint32_t l, std::uint32_t context) {
        return s.attention(l) ? s.qsa_bytes(context) : s.gdn_fixed_bytes();
    };
    inv.seam_row_bytes = s.seam_row_bytes();
    inv.prefill_rows = prefill_rows;
    inv.tp_gather_bytes = deploy::checked_mul(2, s.hc_count * s.hidden * 2U);
    inv.cut = cut;
    inv.max_slots = max_slots;  // C4: four sessions, each with its own layer state
    return inv;
}

}  // namespace strix::qwen_resident
