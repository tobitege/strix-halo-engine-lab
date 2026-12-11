#include "strix/model_contract.hpp"

#include "strix/model/bind.hpp"
#include "strix/model_data/qwen4_35b_a3b.hpp"
#include "strix/recurrent_state_policy.hpp"

#include <cmath>

namespace strix {

ModelContract ModelContract::qwen38_flash_next() {
    ModelContract model;
    model.recurrent_state = recurrent_state_policy().type;  // STRIX_RECURRENT_STATE: the one resolver, read at plan time
    model.recurrent_state_cadence = recurrent_state_policy().cadence;  // STRIX_RECURRENT_STATE_ACCUM, same resolver
    return model;
}

ModelContract ModelContract::qwen4_35b_a3b() {
    namespace d = model_data::qwen4_35b_a3b;
    using model::narrow;
    // Start from the Flash Next contract: every semantic flag, epsilon and storage form is shared; only the
    // described dimensions below are rebound from the generated header (models/qwen4-35b-a3b.toml).
    auto m = qwen38_flash_next();
    m.name = d::name;
    m.gguf_architecture = d::source::architecture;
    m.source_pack = d::source::pack;
    m.fast_gate_v2 = d::gates::fast_v2;
    m.fast_gate_v2_prompt = d::gates::fast_v2_prompt;
    m.fast_gate_v2_a8_envelope = d::gates::fast_v2_a8_envelope;
    m.turbo_decode_iu4_gate = d::gates::turbo_decode_iu4;
    m.turbo_decode_iu4_packs = d::gates::turbo_decode_iu4_packs;
    m.vocab_size = narrow<std::uint64_t>(d::dims::vocab);
    m.hidden_size = narrow<std::uint64_t>(d::dims::hidden);
    m.max_position_embeddings = narrow<std::uint64_t>(d::dims::max_context);
    m.hidden_layers = narrow<std::uint64_t>(d::dims::layers);
    m.attention_heads = narrow<std::uint64_t>(d::dims::n_heads);
    m.kv_heads = narrow<std::uint64_t>(d::dims::n_kv_heads);
    m.head_dim = narrow<std::uint64_t>(d::dims::head_dim);
    m.full_attention_interval = narrow<std::uint64_t>(d::attention::full_interval);
    m.full_attention_layers = narrow<std::uint64_t>(d::attention::qsa_layers);
    m.gdn_layers = narrow<std::uint64_t>(d::attention::gdn_layers);
    m.gdn_key_heads = narrow<std::uint64_t>(d::gdn::key_heads);
    m.gdn_key_head_dim = narrow<std::uint64_t>(d::gdn::key_head_dim);
    m.gdn_value_heads = narrow<std::uint64_t>(d::gdn::value_heads);
    m.gdn_value_head_dim = narrow<std::uint64_t>(d::gdn::value_head_dim);
    m.gdn_conv_kernel = narrow<std::uint64_t>(d::gdn::conv_kernel);
    m.indexer_n_heads = narrow<std::uint64_t>(d::indexer::n_heads);
    m.indexer_kv_heads = narrow<std::uint64_t>(d::indexer::kv_heads);
    m.indexer_head_dim = narrow<std::uint64_t>(d::indexer::head_dim);
    m.indexer_budget = narrow<std::uint64_t>(d::indexer::budget);
    m.indexer_compress_ratio = narrow<std::uint64_t>(d::indexer::compress_ratio);
    m.moe_intermediate_size = narrow<std::uint64_t>(d::moe::intermediate);
    m.shared_expert_intermediate_size = narrow<std::uint64_t>(d::moe::shared_intermediate);
    m.num_experts = narrow<std::uint64_t>(d::moe::experts);
    m.num_experts_per_token = narrow<std::uint64_t>(d::moe::top_k);
    m.ple_layer_1based = narrow<std::uint64_t>(d::ple::layer_1based);
    m.ple_embed_dim = narrow<std::uint64_t>(d::ple::embed_dim);
    m.ple_conv_kernel_size = narrow<std::uint64_t>(d::ple::conv_kernel_size);
    m.ngram_size = narrow<std::uint64_t>(d::ple::ngram_size);
    m.heads_per_ngram = narrow<std::uint64_t>(d::ple::heads_per_ngram);
    m.ngram_vocab_size_base = narrow<std::uint64_t>(d::ple::ngram_vocab_size_base);
    m.ngram_vocab_divisor = narrow<std::uint64_t>(d::ple::ngram_vocab_divisor);
    m.ngram_hash_seed = narrow<std::uint64_t>(d::ple::ngram_hash_seed);
    m.ple_eos_token_id = narrow<std::uint64_t>(d::ple::eos_token_id);
    m.hc_count = narrow<std::uint64_t>(d::hc::count);
    m.hc_lowrank = narrow<std::uint64_t>(d::hc::lowrank);
    m.mtp_full_attention_layers = narrow<std::uint64_t>(d::mtp::full_attention_layers);
    m.rope_theta = static_cast<float>(d::rope::theta);
    m.partial_rotary_factor = static_cast<float>(d::rope::partial);
    m.rms_norm_epsilon = static_cast<float>(d::norm::rms_epsilon);
    return m;
}

std::vector<ModelContract> ModelContract::described_qwen_contracts() {
    return {qwen38_flash_next(), qwen4_35b_a3b()};
}

std::optional<ModelContract> ModelContract::described_qwen_contract(std::string_view wanted) {
    for (auto& m : described_qwen_contracts())
        if (m.name == wanted) return m;
    return std::nullopt;
}

std::string admit_described_qwen_contract(const ModelContract& model, const char* switch_value) {
    if (model.is_qwen38_flash_next()) return {};
    std::string_view list = switch_value ? std::string_view(switch_value) : std::string_view{};
    while (!list.empty()) {
        const auto comma = list.find(',');
        const auto item = list.substr(0, comma);
        if (item == model.name) return {};
        list = comma == std::string_view::npos ? std::string_view{} : list.substr(comma + 1);
    }
    return "described Qwen contract " + std::string(model.name) + " (GGUF architecture " +
        std::string(model.gguf_architecture) + ") is not admitted: it is unqualified; opt in with "
        "STRIX_QWEN_DESCRIBED_MODELS=" + std::string(model.name);
}

std::string described_qwen_contract_receipt(const ModelContract& m) {
    return "qwen contract: " + std::string(m.name) + " arch " + std::string(m.gguf_architecture) +
        " hidden " + std::to_string(m.hidden_size) + " layers " + std::to_string(m.hidden_layers) +
        " (gdn " + std::to_string(m.gdn_layers) + " qsa " + std::to_string(m.full_attention_layers) +
        ") heads " + std::to_string(m.attention_heads) + "/" + std::to_string(m.kv_heads) +
        " gdn_v " + std::to_string(m.gdn_value_heads) + " hc_rank " + std::to_string(m.hc_lowrank) +
        " experts " + std::to_string(m.num_experts) + " top_k " + std::to_string(m.num_experts_per_token) +
        " ffn " + std::to_string(m.moe_intermediate_size) + "/" + std::to_string(m.shared_expert_intermediate_size) +
        " ple_dim " + std::to_string(m.ple_head_dim()) + " max_pos " + std::to_string(m.max_position_embeddings) +
        (m.is_qwen38_flash_next() ? " qualified" : " unqualified (opt-in)");
}

std::string ModelContract::validate() const {
    if (hidden_layers == 0 || full_attention_layers == 0 || gdn_layers == 0) {
        return "layer counts must be non-zero";
    }
    if (full_attention_layers > hidden_layers ||
        gdn_layers != hidden_layers - full_attention_layers) {
        return "full-attention plus GDN layers must equal hidden layers";
    }
    if (full_attention_interval == 0 ||
        hidden_layers % full_attention_interval != 0 ||
        hidden_layers / full_attention_interval != full_attention_layers ||
        ple_layer_1based == 0 ||
        ple_layer_1based > hidden_layers ||
        ple_embed_dim == 0 ||
        ple_conv_kernel_size <= 1 ||
        ngram_size < 2 ||
        heads_per_ngram == 0 ||
        hc_count <= 1) {
        return "layer pattern, PLE layer and hyper-connection geometry must be valid";
    }
    const auto ple_heads =
        (ngram_size - 1ULL) * heads_per_ngram;
    if (ple_heads == 0 ||
        ple_embed_dim % ple_heads != 0) {
        return "PLE embedding dimension must divide the n-gram head count";
    }
    if (ngram_vocab_size_base == 0 ||
        ngram_vocab_divisor == 0 ||
        ngram_hash_seed == 0 ||
        ple_eos_token_id >= vocab_size) {
        return "PLE hash geometry and EOS token must be valid";
    }
    if (mtp_full_attention_layers == 0) {
        return "MTP layer count must be non-zero";
    }
    if (kv_heads == 0 || head_dim == 0 || bytes_bf16 == 0 || bytes_fp32 == 0) {
        return "head and dtype dimensions must be non-zero";
    }
    if (gdn_key_heads == 0 || gdn_key_head_dim == 0 ||
        gdn_value_heads == 0 || gdn_value_head_dim == 0 ||
        gdn_conv_kernel == 0) {
        return "GDN head and convolution dimensions must be non-zero";
    }
    if (gdn_value_heads % gdn_key_heads != 0) {
        return "GDN value heads must be divisible by key heads";
    }
    if (attention_kv_storage != AttentionKvStorage::bf16 &&
        attention_kv_storage != AttentionKvStorage::int8_token) {
        return "attention KV storage must be bf16 or int8_token";
    }
    if (indexer_n_heads == 0 ||
        indexer_kv_heads == 0 ||
        indexer_head_dim == 0 ||
        indexer_budget == 0 ||
        indexer_compress_ratio == 0 ||
        indexer_budget % indexer_compress_ratio != 0) {
        return "indexer geometry and budget must be valid";
    }
    if (!std::isfinite(partial_rotary_factor) ||
        partial_rotary_factor <= 0.0F ||
        partial_rotary_factor > 1.0F ||
        rotary_dim() == 0 ||
        rotary_dim() % 2ULL != 0 ||
        rotary_dim() > head_dim ||
        rotary_dim() > indexer_head_dim ||
        !std::isfinite(rope_theta) ||
        rope_theta <= 1.0F) {
        return "partial rotary geometry and theta must be valid";
    }
    if (resolved_rotary.descriptor().mode() == RotaryMode::yarn &&
        (max_position_embeddings != RotaryDescriptor::original_max ||
         rotary_dim() != RotaryDescriptor::rotary_dim || rope_theta != RotaryDescriptor::theta ||
         (qwen_rotary_table && resolved_rotary != qwen_rotary_table->identity())))
        return "resolved rotary checkpoint/identity mismatch";
    if (qwen_rotary_table && (rotary_dim() != RotaryDescriptor::rotary_dim ||
        rope_theta != RotaryDescriptor::theta || max_position_embeddings > qwen_rotary_table->extent()))
        return "resolved rotary table/model geometry mismatch";
    if (!std::isfinite(rms_norm_epsilon) ||
        rms_norm_epsilon <= 0.0F) {
        return "RMS normalization epsilon must be finite and positive";
    }
    if (!std::isfinite(gdn_qk_l2_epsilon) ||
        gdn_qk_l2_epsilon <= 0.0F) {
        return "GDN q/k L2 epsilon must be finite and positive";
    }
    if (hc_count <= 1 || hc_lowrank == 0) {
        return "hyper-connection count must exceed one and low-rank width must be non-zero";
    }
    if (vocab_size == 0 ||
        hidden_size == 0 ||
        max_position_embeddings == 0 ||
        moe_intermediate_size == 0 ||
        shared_expert_intermediate_size == 0 ||
        num_experts == 0 ||
        num_experts_per_token == 0 ||
        num_experts_per_token > num_experts) {
        return "MoE and hidden dimensions must be valid and non-zero";
    }
    return {};
}

}  // namespace strix
