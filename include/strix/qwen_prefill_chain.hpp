#pragma once
// Qwen binding of the shared heterogeneous chain planner (strix/pair/chain.hpp): the model adds only its
// dimensions and state layout, every device / link / block decision is the shared planner's.
//  - seam: hidden x HC row (Flash Next 25,616 B) at a whole- or half-layer cut (qwen_prefill_pipeline.hpp SeamGeometry).
//  - state crossing to the decoder: QSA layers (layer % 4 == 3) carry KV + indices 2,304 B/row; the MTP held
//    layer adds 2,304 B/row and 20,480 B fixed on the last stage; each GDN layer carries a recurrent matrix and a
//    convolution history of fixed size; layer 1 (PLE) a 10,240 x 9 BF16 convolution (src/cuda/models/qwen/qwen_prefill_driver.cu
//    export: recurrent_matrix / gdn_convolution / ple_convolution / mtp.held). Total 29,952 B/row + ~116.4 MB.
#include "strix/pair/chain.hpp"
#include "strix/qwen_prefill_pipeline.hpp"
#include <span>
#include <stdexcept>
#include <string>

namespace strix::qwen_pp {
// Per-model numbers of the chain shape. Every term is a product of contract dimensions (Flash Next values in the
// defaults, the constants this header carried before):
//  - QSA layer KV + indexer: kv_heads x head_dim x 2 (K,V) x BF16 + indexer_kv_heads x indexer_dim x BF16 = 2,304 B/row;
//  - GDN layer: FP32 recurrent value_heads x key_dim x value_dim + BF16 conv history (2 key + value channels) x kernel
//    = 3,145,728 + 81,920 = 3,227,648 B;
//  - PLE convolution history on layer 1: (hc_count x hidden) x 9 x BF16; MTP held row: hc_count x hidden x BF16.
struct ChainModel {
    std::uint32_t layers = 48U;
    std::uint32_t full_interval = 4U;
    SeamGeometry seam;
    double qsa_bytes_per_row = 2304.0;
    double gdn_fixed_bytes = 3227648.0;
    static ChainModel flash_next() { return {}; }
    template<class Contract> static ChainModel of(const Contract& m) {
        ChainModel c;
        if (m.hidden_layers < 2U || m.hidden_layers > max_pair_layers || m.full_attention_interval == 0U)
            throw std::invalid_argument("chain shape requires 2..64 layers and a full-attention interval");
        c.layers = static_cast<std::uint32_t>(m.hidden_layers);
        c.full_interval = static_cast<std::uint32_t>(m.full_attention_interval);
        c.seam = SeamGeometry::of(m.hidden_size, m.hc_count);
        c.qsa_bytes_per_row = static_cast<double>(m.kv_heads * m.head_dim * 2U * 2U + m.indexer_kv_heads * m.indexer_head_dim * 2U);
        const auto conv_channels = 2U * m.gdn_key_heads * m.gdn_key_head_dim + m.gdn_value_heads * m.gdn_value_head_dim;
        c.gdn_fixed_bytes = static_cast<double>(m.gdn_value_heads * m.gdn_key_head_dim * m.gdn_value_head_dim * 4U +
                                                conv_channels * m.gdn_conv_kernel * 2U);
        return c;
    }
    double stream_row_bytes() const { return static_cast<double>(seam.hc_count) * seam.hidden * 2.0; }
};
inline constexpr std::uint32_t chain_layers = 48U; // Flash Next depth (seed tools without a model)
inline constexpr double qsa_state_bytes_per_row = 2304.0;
inline constexpr double mtp_state_bytes_per_row = 2304.0;
inline constexpr double gdn_state_fixed_bytes = 3227648.0; // recurrent matrix + convolution history per GDN layer
inline pair::chain::ModelShape chain_shape(const ChainModel& model) {
    pair::chain::ModelShape shape;
    const auto layers = model.layers;
    shape.layers = layers;
    shape.seam_bytes_per_row = static_cast<double>(model.seam.row_bytes());
    shape.state_bytes_per_row.assign(layers, 0.0);
    shape.state_fixed_bytes.assign(layers, 0.0);
    for (std::uint32_t layer = 0; layer < layers; ++layer) {
        if (layer % model.full_interval == model.full_interval - 1U) shape.state_bytes_per_row[layer] = model.qsa_bytes_per_row;
        else shape.state_fixed_bytes[layer] = model.gdn_fixed_bytes;
    }
    shape.state_fixed_bytes[1] += model.stream_row_bytes() * 9.0;          // PLE convolution history
    shape.state_bytes_per_row[layers - 1U] += model.qsa_bytes_per_row;     // MTP KV of the head owner
    shape.state_fixed_bytes[layers - 1U] += model.stream_row_bytes();      // MTP held row
    return shape;
}
inline pair::chain::ModelShape chain_shape(double gdn_fixed_bytes = gdn_state_fixed_bytes) {
    auto model = ChainModel::flash_next();
    model.gdn_fixed_bytes = gdn_fixed_bytes;
    return chain_shape(model);
}
// A seed device from a whole-model rate (rows/s) and the shape of a measured per-layer cost vector
// (qwen_prefill_balance.hpp LayerCosts::layers of the HIP node). Search seed only, never a qualified cost.
inline pair::chain::Device chain_seed_device(std::string name, double rows_per_s, std::span<const double> shape = {},
    double block_fixed_ms = 0.0, std::uint32_t layers = chain_layers) {
    pair::chain::Device device;
    device.name = std::move(name);
    device.layer_ms_per_row = pair::chain::scaled_costs(rows_per_s, layers, shape);
    device.block_fixed_ms = block_fixed_ms;
    return device;
}
} // namespace strix::qwen_pp
