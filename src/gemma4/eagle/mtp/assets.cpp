#include "gemma4/eagle/mtp/mtp.hpp"
#include "spec/mtp/assistant/host_checks.hpp"
#include "strix/env_flags.hpp"
#include "gemma4/model/model.hpp"
#include "strix/model_data/nemotron_3_5_bolt_e4b.hpp"
#include <cmath>
#include <cstring>
#include <map>
#include <set>

namespace strix::gemma4::eagle::mtp {

using host_detail::require;
using host_detail::mtp_format_check;

std::uint32_t top_k_from_environment(std::uint32_t fallback) {
    const char* v = strix::envcfg::lookup_unrecorded("STRIX_G4_MTP_TOPK");
    if (!v || !*v) return fallback;
    const auto k = std::strtoul(v, nullptr, 10);
    require(k >= 1 && k <= 64, "STRIX_G4_MTP_TOPK must be 1..64");
    return std::uint32_t(k);
}

std::filesystem::path resolve_drafter(const std::filesystem::path& path) {
    namespace fs = std::filesystem;
    std::error_code ec;
    const auto has = [&](const fs::path& d) { return fs::is_regular_file(d / "model.safetensors", ec); };
    if (fs::is_directory(path, ec)) {
        if (has(path)) return path;
        if (has(path / drafter_subdirectory)) return path / drafter_subdirectory;
        return {};
    }
    if (fs::is_regular_file(path, ec) && has(path.parent_path() / drafter_subdirectory)) return path.parent_path() / drafter_subdirectory;
    return {};
}

// Measured thresholds (gate n2/n3, see the comment below); ConfidenceConfig::builtin_tau covers unknown weights.
constexpr float TAU_UNTUNED = 0.6F, TAU_FT1 = 0.4F;

ConfidenceKeys confidence_keys(const strix::serve::Json& cfg) {
    ConfidenceKeys k;
    if (const auto* t = cfg.find("confidence_tau")) {
        require(t->is_number() && t->as_double() > 0 && t->as_double() <= 1, "config.json confidence_tau must be in (0,1]");
        k.tau = float(t->as_double());
    }
    for (auto [key, out] : {std::pair{"confidence_max_k", &k.max_k}, std::pair{"confidence_first", &k.first}})
        if (const auto* v = cfg.find(key)) {
            const double x = v->is_number() ? v->as_double() : 0;
            require(x >= 1 && x <= 7 && x == std::floor(x), std::string("config.json ") + key + " must be an integer 1..7");
            *out = std::uint32_t(x);
        }
    return k;
}
ConfidenceKeys confidence_keys(std::string_view config_json) { return confidence_keys(strix::serve::parse_json(config_json)); }

float builtin_confidence_tau(std::string_view sha) {
    // Measured C1 gate (EN/ES/JA/code, 256 tokens, ids == OFF): the untuned Google assistant is over-confident (top-1
    // prob 0.80 vs 0.65 accepted), the Nemotron fine-tune ft1 is calibrated, hence different thresholds.
    struct Known { std::string_view prefix; float tau; };
    static constexpr Known known[] = {
        {"12875062fc25c51e8fa9b62abd2de7ad48b7d63f8559d5d604fbd5a3d6bcff16", TAU_UNTUNED}, // google gemma-4-E4B-it-assistant
        {"19594909271ef877", TAU_FT1},                                                      // e4bdraft ft1 (release drafter)
    };
    for (const auto& k : known) if (sha.substr(0, k.prefix.size()) == k.prefix) return k.tau;
    return 0.0F;
}

Weights Weights::load(const std::filesystem::path& path, WeightFormat matrices) {
    (void)mtp_format_check(matrices);
    const auto directory = resolve_drafter(path);
    require(!directory.empty(), "no MTP drafter at " + path.string() + " (model.safetensors or " + std::string(drafter_subdirectory) + "/)");
    ConfidenceKeys confidence;
    if (std::filesystem::exists(directory / "config.json")) {
        const auto cfg = read_json(directory / "config.json");
        const auto* type = cfg.find("model_type");
        const auto* backbone = cfg.find("backbone_hidden_size");
        require(type && type->is_string() && type->as_string() == "gemma4_assistant", "config.json model_type must be gemma4_assistant");
        require(!backbone || backbone->as_int() == gemma4::hidden, "config.json backbone_hidden_size must be 2560");
        confidence = confidence_keys(cfg);
    }
    const auto file = read_safetensors(directory / "model.safetensors");
    std::map<std::string, const SafeTensor*> by;
    for (const auto& t : file.tensors) by[t.name] = &t;
    std::size_t used = 0;
    auto get = [&](const std::string& name, const char* dtype, std::vector<std::uint64_t> shape) -> const SafeTensor& {
        const auto it = by.find(name);
        require(it != by.end(), "missing tensor " + name);
        require(it->second->dtype == dtype && it->second->shape == shape, "dtype/shape mismatch " + name);
        ++used;
        return *it->second;
    };
    auto bf16_floats = [&](const SafeTensor& t) {
        std::vector<float> out(t.bytes / 2);
        const auto* p = file.storage->data() + t.offset;
        for (std::size_t i = 0; i < out.size(); ++i) out[i] = bf16_value(load16(p + 2 * i));
        return out;
    };
    auto mat = [&](const std::string& name, std::uint32_t outputs, std::uint32_t inputs) {
        const auto& t = get(name, "BF16", {outputs, inputs});
        if (matrices == WeightFormat::bf16) {
            const auto* p = file.storage->data() + t.offset;
            return Matrix{std::vector<std::uint8_t>(p, p + t.bytes), outputs, inputs, WeightFormat::bf16};
        }
        return pack(bf16_floats(t), outputs, inputs, matrices);
    };
    auto vec = [&](const std::string& name, std::uint32_t width) { return bf16_floats(get(name, "BF16", {width})); };
    Weights w;
    auto& c = w.config;
    {
        const auto it = by.find("model.layers.0.self_attn.q_proj.weight");
        require(it != by.end() && it->second->shape.size() == 2, "missing model.layers.0 q_proj");
        c.hidden = std::uint32_t(it->second->shape[1]);
    }
    {
        const auto it = by.find("masked_embedding.centroids.weight");
        require(it != by.end() && it->second->shape.size() == 2, "missing centroids");
        c.centroids = std::uint32_t(it->second->shape[0]);
    }
    {
        const auto it = by.find("model.layers.0.mlp.gate_proj.weight");
        require(it != by.end() && it->second->shape.size() == 2, "missing gate_proj");
        c.ffn = std::uint32_t(it->second->shape[0]);
    }
    c.top_k = top_k_from_environment(c.top_k); // runtime parameter (default 64), not the checkpoint's 32
    for (std::uint32_t l = 0; l < layers; ++l) {
        const auto it = by.find("model.layers." + std::to_string(l) + ".self_attn.q_norm.weight");
        require(it != by.end(), "missing q_norm");
        c.full[l] = it->second->shape.at(0) == c.full_dim;
    }
    c.validate();
    w.pre_projection = mat("pre_projection.weight", c.hidden, 2 * c.backbone);
    w.post_projection = mat("post_projection.weight", c.backbone, c.hidden);
    w.centroids = mat("masked_embedding.centroids.weight", c.centroids, c.hidden);
    w.table = mat("model.embed_tokens.weight", c.vocab, c.hidden);
    for (std::uint32_t l = 0; l < layers; ++l) {
        const auto s = "model.layers." + std::to_string(l) + ".";
        const auto d = c.head_dim(l);
        auto& y = w.layer[l];
        y.q = mat(s + "self_attn.q_proj.weight", c.heads * d, c.hidden);
        y.o = mat(s + "self_attn.o_proj.weight", c.hidden, c.heads * d);
        y.gate = mat(s + "mlp.gate_proj.weight", c.ffn, c.hidden);
        y.up = mat(s + "mlp.up_proj.weight", c.ffn, c.hidden);
        y.down = mat(s + "mlp.down_proj.weight", c.hidden, c.ffn);
        y.input_norm = vec(s + "input_layernorm.weight", c.hidden);
        y.q_norm = vec(s + "self_attn.q_norm.weight", d);
        y.post_attn_norm = vec(s + "post_attention_layernorm.weight", c.hidden);
        y.pre_ffn_norm = vec(s + "pre_feedforward_layernorm.weight", c.hidden);
        y.post_ffn_norm = vec(s + "post_feedforward_layernorm.weight", c.hidden);
        y.scalar = vec(s + "layer_scalar", 1)[0];
    }
    w.final_norm = vec("model.norm.weight", c.hidden);
    {
        const auto& t = get("masked_embedding.token_ordering", "I64", {c.vocab});
        w.ordering.resize(c.vocab);
        const auto* p = file.storage->data() + t.offset;
        for (std::size_t i = 0; i < c.vocab; ++i) {
            std::int64_t x = 0;
            std::memcpy(&x, p + 8 * i, 8);
            require(x >= 0 && x < std::int64_t(c.vocab), "token_ordering id");
            w.ordering[i] = std::uint32_t(x);
        }
    }
    require(used == file.tensors.size(), "unexpected tensor in assistant checkpoint (lm_head must stay tied)");
    w.source = hash_bytes(file.storage->data(), file.storage->size());
    w.config.confidence_tau = confidence.tau;
    w.config.confidence_max_k = confidence.max_k;
    w.config.confidence_first = confidence.first;
    w.config.confidence_builtin = builtin_confidence_tau(w.source);
    w.directory = directory;
    w.has_license = std::filesystem::exists(directory / "LICENSE");
    w.has_notice = std::filesystem::exists(directory / "NOTICE");
    w.has_lineage = std::filesystem::exists(directory / "LINEAGE.md");
    w.validate();
    return w;
}

}  // namespace strix::gemma4::eagle::mtp
