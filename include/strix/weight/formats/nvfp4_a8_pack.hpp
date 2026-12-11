#pragma once
// Converted pack of nvfp4-a8-v1 images: a microscaled (NVFP4) format of the shared weight formats, beside
// microscaled_pack.hpp (expert slabs); the source identity is the shared weight digest (strix/weight/source.hpp).
// Converted pack of nvfp4-a8-v1 images (TURBO 'converted' source of an engine whose onfly route builds these images;
// today the CUDA Qwen exp engine, qwen_prefill_driver.cu convert_onfly). Host only, engine-neutral.
//
// The pack is a GGUF beside the model: the model's key/value section copied byte for byte (gguf::PackWriter), then per
// converted source tensor S, in conversion order:
//   S + kCodesSuffix   I8 [K/2,  N]   image codes  [N][K/2]  (low nibble first, E2M1), the exact bytes of the image
//   S + kScalesSuffix  I8 [K/16, N]   image scales [N][K/16] (E4M3FN)
// and two tables in the same order:
//   kScaleTable   F32 [count]      tensor scale of each image
//   kSourceTable  I32 [14, count]  source identity: ggml type, N, K, bytes lo, bytes hi, digest (8 words), 0
// The images are the bytes the onfly converter produced (same kernel, same bytes), so a run that loads the pack has the
// identity of the onfly run (arithmetic kArithmeticId, converter kConverterId). The source digest covers the
// first and the last kDigestSpan bytes of the source tensor plus its size, as weight::digest_bytes (SHA-256): a stale pack (another model file, another
// quantisation) is refused at load; it is a sampled identity, not a full hash of the tensor.
// Three keys follow the copied model keys: kVersionKey (uint32 kFormatVersion), kArithmeticKey (string kArithmeticId) and
// kConverterKey (string kConverterId). read_index refuses a pack whose keys are missing or differ, so a change of the image
// format, of the arithmetic or of the converter never loads old images silently.
#include <algorithm>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <map>
#include <stdexcept>
#include <string>
#include <vector>

#include "strix/cuda/core/nvfp4_a8.hpp"
#include "strix/gguf_reader.hpp"
#include "strix/gguf_writer.hpp"
#include "strix/weight/source.hpp"
#include "strix/weight/types.hpp"

namespace strix::weight::microscaled::nvfp4_a8_pack {
using ::strix::cuda::core::nvfp4_a8::kArithmeticId;
using ::strix::cuda::core::nvfp4_a8::kBlock;
using ::strix::cuda::core::nvfp4_a8::kConverterId;

inline constexpr const char* kScaleTable = "strix.nvfp4a8.tscale";
inline constexpr const char* kSourceTable = "strix.nvfp4a8.source";
inline constexpr const char* kCodesSuffix = ".nvfp4a8.codes";
inline constexpr const char* kScalesSuffix = ".nvfp4a8.scales";
inline constexpr const char* kVersionKey = "strix.nvfp4a8.version";
inline constexpr const char* kArithmeticKey = "strix.nvfp4a8.arithmetic";
inline constexpr const char* kConverterKey = "strix.nvfp4a8.converter";
inline constexpr std::uint32_t kFormatVersion = 2;   // 2: shared SHA-256 source digest
inline constexpr std::uint32_t kTypeF32 = 0, kTypeI8 = 24, kTypeI32 = 26;
inline constexpr std::uint32_t kSourceWords = 14;
inline constexpr std::uint64_t kDigestSpan = std::uint64_t{64} << 10;

struct Source {
    std::string name;
    std::uint32_t type = 0, n = 0, k = 0;
    std::uint64_t bytes = 0;
    Digest256 digest{};
    [[nodiscard]] bool operator==(const Source& o) const {
        return name == o.name && type == o.type && n == o.n && k == o.k && bytes == o.bytes && digest.bytes == o.digest.bytes;
    }
};

// Digest of a tensor given its head (first min(bytes, kDigestSpan) bytes) and tail (last min(bytes, kDigestSpan)).
inline Digest256 source_digest(const void* head, std::size_t head_size, const void* tail, std::size_t tail_size,
                               std::uint64_t bytes) {
    std::vector<Byte> buffer(sizeof bytes + head_size + tail_size);
    std::memcpy(buffer.data(), &bytes, sizeof bytes);
    std::memcpy(buffer.data() + sizeof bytes, head, head_size);
    std::memcpy(buffer.data() + sizeof bytes + head_size, tail, tail_size);
    return digest_bytes(buffer);
}
// Reads the head and tail of tensor `t` of the GGUF at `in` and returns its Source (name, type, N = dims[1], K = dims[0]).
inline Source source_of(std::ifstream& in, const gguf::TensorInfo& t) {
    if (t.dimensions.size() != 2) throw std::invalid_argument("nvfp4-a8 pack: source " + t.name + " is not 2-D");
    Source s;
    s.name = t.name;
    s.type = t.ggml_type;
    s.k = static_cast<std::uint32_t>(t.dimensions[0]);
    s.n = static_cast<std::uint32_t>(t.dimensions[1]);
    s.bytes = t.byte_size;
    const auto span = static_cast<std::size_t>(std::min(t.byte_size, kDigestSpan));
    std::vector<char> head(span), tail(span);
    in.clear();
    in.seekg(static_cast<std::streamoff>(t.absolute_offset));
    in.read(head.data(), static_cast<std::streamsize>(span));
    in.seekg(static_cast<std::streamoff>(t.absolute_offset + t.byte_size - span));
    in.read(tail.data(), static_cast<std::streamsize>(span));
    if (!in) throw std::runtime_error("nvfp4-a8 pack: short read of source " + t.name);
    s.digest = source_digest(head.data(), span, tail.data(), span, s.bytes);
    return s;
}

struct HostImage {
    Source source;
    float tensor_scale = 1;
    std::vector<std::uint8_t> codes, scales;  // [N][K/2], [N][K/16]
};

// Writes `images` (in order) as a pack at out_path; the key/value section comes from the model GGUF.
inline std::uint64_t write(const std::string& out_path, const std::string& model_path, const gguf::FileInfo& model,
                           const std::vector<HostImage>& images) {
    if (images.empty()) throw std::invalid_argument("nvfp4-a8 pack: no image to write");
    std::vector<gguf::OutTensor> outs;
    const auto count = static_cast<std::uint64_t>(images.size());
    for (const auto& im : images) {
        const auto& s = im.source;
        if (s.k == 0 || s.k % kBlock != 0 || s.n == 0) throw std::invalid_argument("nvfp4-a8 pack: bad shape " + s.name);
        if (im.codes.size() != std::size_t{s.n} * (s.k / 2) || im.scales.size() != std::size_t{s.n} * (s.k / 16))
            throw std::invalid_argument("nvfp4-a8 pack: image bytes do not match the shape of " + s.name);
        outs.push_back({s.name + kCodesSuffix, {s.k / 2U, s.n}, kTypeI8, im.codes.size(), 0});
        outs.push_back({s.name + kScalesSuffix, {s.k / 16U, s.n}, kTypeI8, im.scales.size(), 0});
    }
    outs.push_back({kScaleTable, {count}, kTypeF32, count * 4U, 0});
    outs.push_back({kSourceTable, {kSourceWords, count}, kTypeI32, count * kSourceWords * 4U, 0});
    const std::vector<gguf::ExtraKv> keys = {{kVersionKey, true, kFormatVersion, {}},
                                             {kArithmeticKey, false, 0, kArithmeticId},
                                             {kConverterKey, false, 0, kConverterId}};
    gguf::PackWriter w(out_path, model_path, model, outs, keys);
    for (const auto& im : images) {
        w.append(im.codes.data(), im.codes.size());
        w.finish_tensor();
        w.append(im.scales.data(), im.scales.size());
        w.finish_tensor();
    }
    for (const auto& im : images) w.append(&im.tensor_scale, 4);
    w.finish_tensor();
    for (const auto& im : images) {
        const auto& s = im.source;
        std::uint32_t words[kSourceWords] = {s.type, s.n, s.k, static_cast<std::uint32_t>(s.bytes),
            static_cast<std::uint32_t>(s.bytes >> 32)};
        std::memcpy(&words[5], s.digest.bytes.data(), s.digest.bytes.size());
        words[kSourceWords - 1] = 0U;
        w.append(words, sizeof words);
    }
    w.finish_tensor();
    return w.close();
}

struct Entry {
    Source source;
    float tensor_scale = 1;
    std::uint64_t codes_offset = 0, scales_offset = 0;  // absolute file offsets
};

class Index {
public:
    std::vector<Entry> entries;
    [[nodiscard]] const Entry* find(const std::string& name) const {
        const auto it = by_name_.find(name);
        return it == by_name_.end() ? nullptr : &entries[it->second];
    }
    void bind() {
        by_name_.clear();
        for (std::size_t i = 0; i < entries.size(); ++i)
            if (!by_name_.emplace(entries[i].source.name, i).second)
                throw std::runtime_error("nvfp4-a8 pack: duplicate source " + entries[i].source.name);
    }

private:
    std::map<std::string, std::size_t> by_name_;
};

// Parses and validates a pack (tables present, pairs complete, sizes = shapes). Throws on any inconsistency.
inline Index read_index(const std::string& pack_path) {
    const auto info = gguf::read_file(pack_path);
    const auto* version = info.find_metadata(kVersionKey);
    if (!version || !version->unsigned_value || *version->unsigned_value != kFormatVersion)
        throw std::runtime_error("nvfp4-a8 pack: format version missing or not " + std::to_string(kFormatVersion) + " in " +
                                 pack_path + ": rewrite the pack");
    const auto string_key = [&](const char* key, const char* want) {
        const auto* e = info.find_metadata(key);
        if (!e || !e->string_value || *e->string_value != want)
            throw std::runtime_error(std::string("nvfp4-a8 pack: ") + key + " missing or not " + want + " in " + pack_path +
                                     ": rewrite the pack");
    };
    string_key(kArithmeticKey, kArithmeticId);
    string_key(kConverterKey, kConverterId);
    std::map<std::string, const gguf::TensorInfo*> by;
    for (const auto& t : info.tensors) by[t.name] = &t;
    const auto table = [&](const char* name, std::uint32_t type) -> const gguf::TensorInfo& {
        const auto it = by.find(name);
        if (it == by.end() || it->second->ggml_type != type)
            throw std::runtime_error(std::string("nvfp4-a8 pack: missing or mistyped table ") + name + " in " + pack_path);
        return *it->second;
    };
    const auto& scales_t = table(kScaleTable, kTypeF32);
    const auto& source_t = table(kSourceTable, kTypeI32);
    if (scales_t.dimensions.size() != 1 || source_t.dimensions.size() != 2 || source_t.dimensions[0] != kSourceWords ||
        source_t.dimensions[1] != scales_t.dimensions[0] || scales_t.dimensions[0] == 0)
        throw std::runtime_error("nvfp4-a8 pack: table shapes disagree in " + pack_path);
    const auto count = static_cast<std::size_t>(scales_t.dimensions[0]);
    // The reader bounds every tensor extent by the file size; tie the table bytes to their shapes before sizing from them.
    if (scales_t.byte_size != std::uint64_t{count} * 4U || source_t.byte_size != std::uint64_t{count} * kSourceWords * 4U)
        throw std::runtime_error("nvfp4-a8 pack: table bytes disagree with their shapes in " + pack_path);
    std::ifstream in(pack_path, std::ios::binary);
    if (!in) throw std::runtime_error("cannot open " + pack_path);
    std::vector<float> ts(count);
    std::vector<std::uint32_t> words(count * kSourceWords);
    in.seekg(static_cast<std::streamoff>(scales_t.absolute_offset));
    in.read(reinterpret_cast<char*>(ts.data()), static_cast<std::streamsize>(count * 4U));
    in.seekg(static_cast<std::streamoff>(source_t.absolute_offset));
    in.read(reinterpret_cast<char*>(words.data()), static_cast<std::streamsize>(words.size() * 4U));
    if (!in) throw std::runtime_error("nvfp4-a8 pack: short read of the tables in " + pack_path);
    // Source names: the codes tensors in file order (the writer's order).
    std::vector<const gguf::TensorInfo*> codes;
    for (const auto& t : info.tensors) {
        const std::string& nm = t.name;
        const std::size_t sl = std::strlen(kCodesSuffix);
        if (nm.size() > sl && nm.compare(nm.size() - sl, sl, kCodesSuffix) == 0) codes.push_back(&t);
    }
    if (codes.size() != count) throw std::runtime_error("nvfp4-a8 pack: image count does not match its tables in " + pack_path);
    Index index;
    for (std::size_t i = 0; i < count; ++i) {
        const auto& c = *codes[i];
        Entry e;
        e.source.name = c.name.substr(0, c.name.size() - std::strlen(kCodesSuffix));
        const std::uint32_t* w = &words[i * kSourceWords];
        e.source.type = w[0];
        e.source.n = w[1];
        e.source.k = w[2];
        e.source.bytes = std::uint64_t{w[3]} | (std::uint64_t{w[4]} << 32);
        std::memcpy(e.source.digest.bytes.data(), &w[5], e.source.digest.bytes.size());
        e.tensor_scale = ts[i];
        const auto sit = by.find(e.source.name + kScalesSuffix);
        if (sit == by.end()) throw std::runtime_error("nvfp4-a8 pack: scales missing for " + e.source.name);
        const auto& s = *sit->second;
        const std::uint64_t n = e.source.n, k = e.source.k;
        if (k == 0 || k % kBlock != 0 || c.ggml_type != kTypeI8 || s.ggml_type != kTypeI8 || c.byte_size != n * (k / 2U) ||
            s.byte_size != n * (k / 16U) || !(e.tensor_scale > 0.0F))
            throw std::runtime_error("nvfp4-a8 pack: image of " + e.source.name + " does not match its recorded shape");
        e.codes_offset = c.absolute_offset;
        e.scales_offset = s.absolute_offset;
        index.entries.push_back(std::move(e));
    }
    index.bind();
    return index;
}

// The pack's image of `expected` (its identity read from the model now); throws when absent or stale.
inline const Entry& require(const Index& index, const Source& expected) {
    const Entry* e = index.find(expected.name);
    if (!e) throw std::runtime_error("nvfp4-a8 pack: no image for " + expected.name);
    if (!(e->source == expected))
        throw std::runtime_error("nvfp4-a8 pack: image of " + expected.name +
                                 " was converted from another source tensor (type/shape/size/digest differ): rewrite the pack");
    return *e;
}

inline void read_image(std::ifstream& in, const Entry& e, std::uint8_t* codes, std::uint8_t* scales) {
    in.clear();
    in.seekg(static_cast<std::streamoff>(e.codes_offset));
    in.read(reinterpret_cast<char*>(codes), static_cast<std::streamsize>(std::uint64_t{e.source.n} * (e.source.k / 2U)));
    in.seekg(static_cast<std::streamoff>(e.scales_offset));
    in.read(reinterpret_cast<char*>(scales), static_cast<std::streamsize>(std::uint64_t{e.source.n} * (e.source.k / 16U)));
    if (!in) throw std::runtime_error("nvfp4-a8 pack: short read of " + e.source.name);
}

}  // namespace strix::weight::microscaled::nvfp4_a8_pack
