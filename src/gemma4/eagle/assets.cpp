#include "gemma4/eagle/eagle.hpp"
#include "spec/eagle/host_checks.hpp"
#include "strix/gguf_reader.hpp"
#include <algorithm>
#include <cstring>
#include <fstream>
#include <set>

namespace strix::gemma4::eagle {

using host_detail::require;

namespace {
class Loader {
public:
    explicit Loader(const std::filesystem::path& path) : input_(path, std::ios::binary) {
        gguf::Limits limits;
        limits.max_retained_array_elements = 64;
        info_ = gguf::read_file(path, limits);
        require(bool(input_), "cannot open drafter file");
    }
    Weights load() {
        Weights w;
        auto& c = w.config;
        require(text("general.architecture") == "e4b-eagle", "unsupported architecture (want e4b-eagle)");
        require(number("eagle.version") == 1, "unsupported eagle.version");
        c.hidden = u32("eagle.embedding_length");
        c.ffn = u32("eagle.feed_forward_length");
        c.heads = u32("eagle.attention.head_count");
        c.kv_heads = u32("eagle.attention.head_count_kv");
        c.head_dim = u32("eagle.attention.key_length");
        require(u32("eagle.attention.value_length") == c.head_dim, "value_length must equal key_length");
        c.window = u32("eagle.attention.sliding_window");
        c.attention_scale = float(number("eagle.attention.scale"));
        c.eps = float(number("eagle.attention.layer_norm_rms_epsilon"));
        c.rope_theta = float(number("eagle.rope.freq_base"));
        c.vocab = u32("eagle.vocab_size");
        c.softcap = float(number("eagle.final_logit_softcapping"));
        c.target_hidden = u32("eagle.target_embedding_length");
        c.target_vocab = u32("eagle.target_vocab_size");
        c.embedding_scale = float(number("eagle.embedding_scale"));
        const auto combine = text("eagle.combine");
        require(combine == "concat" || combine == "sum", "eagle.combine must be concat or sum");
        c.concat = combine == "concat";
        const auto* aux = info_.find_metadata("eagle.aux");
        require(!aux || (aux->boolean_value && !*aux->boolean_value), "PLE aux adapter is not supported by engine v1");
        const auto* taps = info_.find_metadata("eagle.target_layers");
        require(taps && (!taps->signed_array.empty() || !taps->unsigned_array.empty()), "missing eagle.target_layers");
        c.taps.clear();
        if (!taps->signed_array.empty())
            for (const auto t : taps->signed_array) c.taps.push_back(std::int32_t(t));
        else
            for (const auto t : taps->unsigned_array) c.taps.push_back(std::int32_t(t));
        c.validate();
        w.license = text("general.license", false);
        w.license_name = text("general.license.name", false);
        w.license_link = text("general.license.link", false);
        const auto H = c.hidden;
        for (std::uint32_t j = 0; j < c.tap_count(); ++j) w.tap_norm.push_back(norm("tap_norm." + std::to_string(j), H));
        w.fc = matrix("fc", H, c.tap_count() * H);
        w.h_norm = norm("h_norm", H); w.e_norm = norm("e_norm", H);
        if (c.concat) w.in_proj = matrix("in_proj", H, 2 * H);
        w.input_norm = norm("blk.0.attn_norm", H);
        w.q = matrix("blk.0.attn_q", c.q_width(), H);
        w.k = matrix("blk.0.attn_k", c.kv_width(), H);
        w.v = matrix("blk.0.attn_v", c.kv_width(), H);
        w.q_norm = norm("blk.0.attn_q_norm", c.head_dim);
        w.k_norm = norm("blk.0.attn_k_norm", c.head_dim);
        w.o = matrix("blk.0.attn_output", H, c.q_width());
        w.post_attn_norm = norm("blk.0.post_attention_norm", H);
        w.pre_ffn_norm = norm("blk.0.ffn_norm", H);
        w.gate = matrix("blk.0.ffn_gate", c.ffn, H);
        w.up = matrix("blk.0.ffn_up", c.ffn, H);
        w.down = matrix("blk.0.ffn_down", H, c.ffn);
        w.post_ffn_norm = norm("blk.0.post_ffw_norm", H);
        w.final_norm = norm("output_norm", H);
        w.head = matrix("output", c.vocab, H);
        {
            const auto& t = tensor("d2t", {c.vocab}, false);
            require(t.ggml_type == 26, "d2t must be I32");
            const auto data = bytes(t);
            w.d2t.resize(c.vocab);
            for (std::size_t i = 0; i < c.vocab; ++i) {
                std::int32_t value = 0;
                std::memcpy(&value, data.data() + 4 * i, 4);
                require(value >= 0, "negative d2t id");
                w.d2t[i] = std::uint32_t(value);
            }
        }
        require(used_.size() == info_.tensors.size(), "unexpected tensor in drafter file");
        w.tensor_bytes = tensor_bytes_;
        w.validate();
        return w;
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
        if (e->unsigned_value) return double(*e->unsigned_value);
        if (e->signed_value) return double(*e->signed_value);
        throw std::runtime_error("eagle: invalid numeric metadata " + key);
    }
    std::uint32_t u32(const std::string& key) const {
        const double x = number(key);
        require(x >= 0 && x <= 4294967295.0 && x == std::floor(x), "invalid integer metadata " + key);
        return std::uint32_t(x);
    }
    const gguf::TensorInfo& tensor(const std::string& name, const std::vector<std::uint64_t>& shape, bool weight = true) {
        const std::string full = weight ? name + ".weight" : name;
        const auto it = std::find_if(info_.tensors.begin(), info_.tensors.end(), [&](const auto& t) { return t.name == full; });
        require(it != info_.tensors.end(), "missing tensor " + full);
        require(it->dimensions == shape, "shape mismatch " + full);
        used_.insert(full);
        tensor_bytes_ += it->byte_size;
        return *it;
    }
    std::vector<std::uint8_t> bytes(const gguf::TensorInfo& t) {
        std::vector<std::uint8_t> data(std::size_t(t.byte_size));
        input_.seekg(std::streamoff(t.absolute_offset));
        input_.read(reinterpret_cast<char*>(data.data()), std::streamsize(data.size()));
        require(bool(input_), "truncated tensor " + t.name);
        return data;
    }
    Matrix matrix(const std::string& name, std::uint32_t outputs, std::uint32_t inputs) {
        const auto& t = tensor(name, {inputs, outputs});
        WeightFormat format = WeightFormat::bf16;
        if (t.ggml_type == 8) format = WeightFormat::q8_0;
        else if (t.ggml_type == 30) format = WeightFormat::bf16;
        else if (t.ggml_type == 0) format = WeightFormat::f32;
        else throw std::runtime_error("eagle: matrix must be Q8_0 (BF16/F32 fixtures) " + name);
        Matrix m{bytes(t), outputs, inputs, format};
        require(m.bytes.size() == std::size_t(outputs) * m.row_bytes(), "matrix byte size " + name);
        return m;
    }
    std::vector<float> norm(const std::string& name, std::uint32_t width) {
        const auto& t = tensor(name, {width});
        require(t.ggml_type == 0, "norm must be F32 " + name);
        const auto data = bytes(t);
        std::vector<float> out(width);
        std::memcpy(out.data(), data.data(), 4ULL * width);
        return out;
    }
    std::ifstream input_;
    gguf::FileInfo info_;
    std::set<std::string> used_;
    std::uint64_t tensor_bytes_ = 0;
};

// Minimal GGUF v3 writer (little endian host assumed, as everywhere in this engine).
class Writer {
public:
    void str(const std::string& key, const std::string& value) { kv(key, 8); put_string(meta_, value); ++count_; }
    void u32(const std::string& key, std::uint32_t value) { kv(key, 4); put(meta_, value); ++count_; }
    void f32(const std::string& key, float value) { kv(key, 6); put(meta_, value); ++count_; }
    void boolean(const std::string& key, bool value) { kv(key, 7); put(meta_, std::uint8_t(value ? 1 : 0)); ++count_; }
    void i32s(const std::string& key, std::span<const std::int32_t> values) {
        kv(key, 9); put(meta_, std::uint32_t(5)); put(meta_, std::uint64_t(values.size()));
        for (const auto x : values) put(meta_, x);
        ++count_;
    }
    void tensor(const std::string& name, std::vector<std::uint64_t> dims, std::uint32_t type, const void* data, std::size_t size) {
        tensors_.push_back({name, std::move(dims), type, std::vector<std::uint8_t>(static_cast<const std::uint8_t*>(data),
                                                                                     static_cast<const std::uint8_t*>(data) + size)});
    }
    void save(const std::filesystem::path& path) const {
        std::vector<std::uint8_t> out;
        out.insert(out.end(), {'G', 'G', 'U', 'F'});
        put(out, std::uint32_t(3)); put(out, std::uint64_t(tensors_.size())); put(out, std::uint64_t(count_));
        out.insert(out.end(), meta_.begin(), meta_.end());
        std::uint64_t offset = 0;
        for (const auto& t : tensors_) {
            put_string(out, t.name); put(out, std::uint32_t(t.dims.size()));
            for (const auto d : t.dims) put(out, d);
            put(out, t.type); put(out, offset);
            offset += (t.data.size() + 31U) / 32U * 32U;
        }
        out.resize((out.size() + 31U) / 32U * 32U, 0);
        for (const auto& t : tensors_) {
            out.insert(out.end(), t.data.begin(), t.data.end());
            out.resize((out.size() + 31U) / 32U * 32U, 0);
        }
        std::ofstream f(path, std::ios::binary);
        f.write(reinterpret_cast<const char*>(out.data()), std::streamsize(out.size()));
        require(bool(f), "cannot write drafter file");
    }
private:
    struct T { std::string name; std::vector<std::uint64_t> dims; std::uint32_t type; std::vector<std::uint8_t> data; };
    template <class X> static void put(std::vector<std::uint8_t>& o, X x) {
        const auto* p = reinterpret_cast<const std::uint8_t*>(&x);
        o.insert(o.end(), p, p + sizeof(X));
    }
    static void put_string(std::vector<std::uint8_t>& o, const std::string& s) {
        put(o, std::uint64_t(s.size())); o.insert(o.end(), s.begin(), s.end());
    }
    void kv(const std::string& key, std::uint32_t type) { put_string(meta_, key); put(meta_, type); }
    std::vector<std::uint8_t> meta_;
    std::vector<T> tensors_;
    std::uint64_t count_ = 0;
};
std::uint32_t ggml_type(WeightFormat f) {
    return f == WeightFormat::q8_0 ? 8U : f == WeightFormat::bf16 ? 30U : 0U;
}
}  // namespace

Weights Weights::load(const std::filesystem::path& path) { return Loader(path).load(); }

void Weights::save(const std::filesystem::path& path) const {
    validate();
    const auto& c = config;
    Writer w;
    w.str("general.architecture", "e4b-eagle");
    if (!license.empty()) w.str("general.license", license);
    if (!license_name.empty()) w.str("general.license.name", license_name);
    if (!license_link.empty()) w.str("general.license.link", license_link);
    w.u32("eagle.version", 1); w.u32("eagle.embedding_length", c.hidden); w.u32("eagle.feed_forward_length", c.ffn);
    w.u32("eagle.attention.head_count", c.heads); w.u32("eagle.attention.head_count_kv", c.kv_heads);
    w.u32("eagle.attention.key_length", c.head_dim); w.u32("eagle.attention.value_length", c.head_dim);
    w.u32("eagle.attention.sliding_window", c.window); w.f32("eagle.attention.scale", c.attention_scale);
    w.f32("eagle.attention.layer_norm_rms_epsilon", c.eps); w.f32("eagle.rope.freq_base", c.rope_theta);
    w.u32("eagle.vocab_size", c.vocab); w.f32("eagle.final_logit_softcapping", c.softcap);
    w.i32s("eagle.target_layers", c.taps); w.str("eagle.combine", c.concat ? "concat" : "sum");
    w.boolean("eagle.aux", false);
    w.u32("eagle.target_embedding_length", c.target_hidden); w.u32("eagle.target_vocab_size", c.target_vocab);
    w.f32("eagle.embedding_scale", c.embedding_scale);
    auto norm = [&](const std::string& name, const std::vector<float>& values) {
        w.tensor(name + ".weight", {values.size()}, 0, values.data(), values.size() * 4);
    };
    auto matrix = [&](const std::string& name, const Matrix& m) {
        w.tensor(name + ".weight", {m.inputs, m.outputs}, ggml_type(m.format), m.bytes.data(), m.bytes.size());
    };
    for (std::size_t j = 0; j < tap_norm.size(); ++j) norm("tap_norm." + std::to_string(j), tap_norm[j]);
    matrix("fc", fc); norm("h_norm", h_norm); norm("e_norm", e_norm);
    if (c.concat) matrix("in_proj", in_proj);
    norm("blk.0.attn_norm", input_norm);
    matrix("blk.0.attn_q", q); matrix("blk.0.attn_k", k); matrix("blk.0.attn_v", v);
    norm("blk.0.attn_q_norm", q_norm); norm("blk.0.attn_k_norm", k_norm);
    matrix("blk.0.attn_output", o);
    norm("blk.0.post_attention_norm", post_attn_norm); norm("blk.0.ffn_norm", pre_ffn_norm);
    matrix("blk.0.ffn_gate", gate); matrix("blk.0.ffn_up", up); matrix("blk.0.ffn_down", down);
    norm("blk.0.post_ffw_norm", post_ffn_norm); norm("output_norm", final_norm);
    matrix("output", head);
    std::vector<std::int32_t> ids(d2t.begin(), d2t.end());
    w.tensor("d2t", {ids.size()}, 26, ids.data(), ids.size() * 4);
    w.save(path);
}

}  // namespace strix::gemma4::eagle
