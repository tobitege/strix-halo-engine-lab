#include "gemma4/dflash/dflash.hpp"
#include "spec/dflash/host_checks.hpp"
#include "strix/gguf_reader.hpp"
#include <algorithm>
#include <bit>
#include <fstream>
#include <set>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace strix::gemma4::dflash {

using host_detail::require;

namespace {
class Loader {
public:
    Loader(const std::filesystem::path& path, Shape shape) : input_(path, std::ios::binary) {
        shape.validate();
        gguf::Limits limits;
        limits.max_retained_array_elements = 64;
        info_ = gguf::read_file(path, limits);
        require(static_cast<bool>(input_), "cannot open checkpoint");
        weights_.shape = shape;
    }

    Weights load() {
        const Shape& s = weights_.shape;
        require(text("general.architecture") == "dflash", "unsupported architecture");
        integer("dflash.block_count", s.layers);
        integer("dflash.embedding_length", s.hidden);
        integer("dflash.feed_forward_length", s.inter);
        integer("dflash.attention.head_count", s.heads);
        integer("dflash.attention.head_count_kv", s.kv_heads);
        integer("dflash.attention.key_length", s.head_dim);
        integer("dflash.attention.value_length", s.head_dim);
        integer("dflash.block_size", block);
        integer("dflash.attention.sliding_window", window);
        require(number("dflash.rope.freq_base") == 1000000.0, "unsupported RoPE theta");
        require(static_cast<float>(number("dflash.attention.layer_norm_rms_epsilon")) == 1e-6F,
                "unsupported RMSNorm epsilon");
        const auto* causal = info_.find_metadata("dflash.attention.causal");
        require(causal && causal->boolean_value && !*causal->boolean_value, "block must be non-causal");
        const auto* pattern = info_.find_metadata("dflash.attention.sliding_window_pattern");
        require(pattern && pattern->unsigned_array.size() == s.layers, "missing sliding-window pattern");
        for (auto v : pattern->unsigned_array) require(v == 1, "all draft layers must use sliding context");
        const auto* taps = info_.find_metadata("dflash.target_layers");
        require(taps && (taps->unsigned_array.size() == tap_count || taps->signed_array.size() == tap_count),
                "missing target taps");
        for (std::size_t i = 0; i < tap_count; ++i)
            require(taps->signed_array.empty() ? taps->unsigned_array[i] == tap_layers[i] + 1 :
                    taps->signed_array[i] == static_cast<std::int64_t>(tap_layers[i] + 1), "target tap mapping mismatch");
        if (info_.find_metadata("dflash.mask_token_id")) integer("dflash.mask_token_id", mask_id);
        if (info_.find_metadata("dflash.rope.dimension_count")) integer("dflash.rope.dimension_count", s.head_dim);
        if (info_.find_metadata("dflash.rope.scaling.factor"))
            require(number("dflash.rope.scaling.factor") == 1.0, "RoPE scaling is unsupported");
        if (info_.find_metadata("dflash.attention.scale"))
            require(static_cast<float>(number("dflash.attention.scale")) == attention_scale,
                    "attention scale override is unsupported");
        weights_.checkpoint_embedding_scale = static_cast<float>(number("dflash.embedding_scale"));
        if (info_.find_metadata("dflash.logit_scale"))
            weights_.logit_scale = static_cast<float>(number("dflash.logit_scale"));
        if (info_.find_metadata("dflash.final_logit_softcapping"))
            weights_.logit_cap = static_cast<float>(number("dflash.final_logit_softcapping"));
        weights_.license = text("general.license", false);
        weights_.license_name = text("general.license.name", false);
        weights_.license_link = text("general.license.link", false);
        weights_.fc = matrix("fc", s.hidden, static_cast<std::uint32_t>(s.tap_width()));
        weights_.context_norm = norm("enc.output_norm", s.hidden);
        weights_.final_norm = norm("output_norm", s.hidden);
        weights_.layer.resize(s.layers);
        for (std::uint32_t l = 0; l < s.layers; ++l) {
            LayerWeights& w = weights_.layer[l];
            const std::string p = "blk." + std::to_string(l) + ".";
            w.q = matrix(p + "attn_q", static_cast<std::uint32_t>(s.q_width()), s.hidden);
            w.k = matrix(p + "attn_k", static_cast<std::uint32_t>(s.kv_width()), s.hidden);
            w.v = matrix(p + "attn_v", static_cast<std::uint32_t>(s.kv_width()), s.hidden);
            w.o = matrix(p + "attn_output", s.hidden, static_cast<std::uint32_t>(s.q_width()));
            w.gate = matrix(p + "ffn_gate", s.inter, s.hidden);
            w.up = matrix(p + "ffn_up", s.inter, s.hidden);
            w.down = matrix(p + "ffn_down", s.hidden, s.inter);
            w.input_norm = norm(p + "attn_norm", s.hidden);
            w.ffn_norm = norm(p + "ffn_norm", s.hidden);
            w.q_norm = norm(p + "attn_q_norm", s.head_dim);
            w.k_norm = norm(p + "attn_k_norm", s.head_dim);
        }
        require(used_.size() == info_.tensors.size(), "unexpected tensor (bias, head, embedding or unsupported layer)");
        weights_.validate();
        return std::move(weights_);
    }

private:
    std::string text(const std::string& key, bool mandatory = true) const {
        const auto* e = info_.find_metadata(key);
        if (!mandatory && !e) return {};
        require(e && e->string_value, "missing/string metadata " + key);
        return *e->string_value;
    }
    double number(const std::string& key) const {
        const auto* e = info_.find_metadata(key);
        require(e != nullptr, "missing numeric metadata " + key);
        if (e->floating_value) return *e->floating_value;
        if (e->unsigned_value) return static_cast<double>(*e->unsigned_value);
        if (e->signed_value) return static_cast<double>(*e->signed_value);
        throw std::runtime_error("dflash: invalid numeric metadata " + key);
    }
    void integer(const std::string& key, std::uint32_t expected) const {
        require(number(key) == expected, "metadata mismatch " + key);
    }
    const gguf::TensorInfo& tensor(const std::string& base, const std::vector<std::uint64_t>& shape) {
        const std::string name = base + ".weight";
        const auto it = std::find_if(info_.tensors.begin(), info_.tensors.end(),
                                     [&](const auto& t) { return t.name == name; });
        require(it != info_.tensors.end(), "missing tensor " + name);
        require(it->dimensions == shape, "shape mismatch " + name);
        used_.insert(name);
        weights_.tensor_bytes += it->byte_size;
        return *it;
    }
    std::vector<std::uint8_t> bytes(const gguf::TensorInfo& t) {
        std::vector<std::uint8_t> data(static_cast<std::size_t>(t.byte_size));
        input_.seekg(static_cast<std::streamoff>(t.absolute_offset));
        input_.read(reinterpret_cast<char*>(data.data()), static_cast<std::streamsize>(data.size()));
        require(static_cast<bool>(input_), "truncated tensor " + t.name);
        return data;
    }
    Bf16Matrix matrix(const std::string& name, std::uint32_t outputs, std::uint32_t width) {
        const auto& t = tensor(name, {width, outputs});
        require(t.ggml_type == 30, "matrix must be BF16 " + name);
        const auto data = bytes(t);
        Bf16Matrix m{outputs, width, std::vector<std::uint16_t>(std::size_t{outputs} * width)};
        for (std::size_t i = 0; i < m.bits.size(); ++i)
            m.bits[i] = static_cast<std::uint16_t>(data[2 * i] | (std::uint16_t{data[2 * i + 1]} << 8));
        return m;
    }
    std::vector<float> norm(const std::string& name, std::uint32_t width) {
        const auto& t = tensor(name, {width});
        require(t.ggml_type == 0, "norm must retain FP32 storage " + name);
        const auto data = bytes(t);
        std::vector<float> out(width);
        for (std::size_t i = 0; i < width; ++i) {
            std::uint32_t bits = 0;
            for (std::size_t b = 0; b < 4; ++b) bits |= std::uint32_t{data[4 * i + b]} << (8 * b);
            out[i] = std::bit_cast<float>(bits);
        }
        return out;
    }
    std::ifstream input_;
    gguf::FileInfo info_;
    Weights weights_;
    std::set<std::string> used_;
};
}  // namespace

DraftFile DraftFile::open(const std::filesystem::path& path) { return open_fixture(path, Shape{}); }
DraftFile DraftFile::open_fixture(const std::filesystem::path& path, const Shape& shape) {
    DraftFile file;
    file.weights_ = Loader(path, shape).load();
    return file;
}

RopeFile RopeFile::open(const std::filesystem::path& path) {
    std::ifstream in(path, std::ios::binary);
    char magic[4]{};
    in.read(magic, 4);
    require(std::string(magic, 4) == "G4DR", "invalid draft RoPE table magic");
    auto word = [&]() {
        std::uint32_t v = 0;
        for (unsigned i = 0; i < 4; ++i) {
            const int c = in.get();
            require(c != std::char_traits<char>::eof(), "truncated draft RoPE table");
            v |= static_cast<std::uint32_t>(c) << (8 * i);
        }
        return v;
    };
    require(word() == 1, "unsupported draft RoPE table version");
    RopeFile file;
    file.positions = word(); file.head_dim = word();
    require(file.positions > 0 && file.positions <= position_limit && file.head_dim > 0 &&
            file.head_dim <= 128 && file.head_dim % 2 == 0, "unsupported draft RoPE table dimensions");
    file.cosine.resize(std::size_t{file.positions} * (file.head_dim / 2));
    file.sine.resize(file.cosine.size());
    for (float& x : file.cosine) x = std::bit_cast<float>(word());
    for (float& x : file.sine) x = std::bit_cast<float>(word());
    require(in.get() == std::char_traits<char>::eof(), "trailing draft RoPE table bytes");
    file.view().validate();
    return file;
}

}  // namespace strix::gemma4::dflash
