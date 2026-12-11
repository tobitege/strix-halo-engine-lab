// nvfp4-a8 converted pack (include/strix/weight/formats/nvfp4_a8_pack.hpp): write -> index -> read returns the exact image
// bytes and tensor scales in order; a stale source (other bytes, other shape, missing tensor) is refused; malformed
// images are refused at write time. Host only: the images are synthetic bytes (the pack stores, it does not convert).
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <cstring>
#include <fstream>
#include <iterator>
#include <random>
#include <string>
#include <vector>

#include "strix/weight/formats/nvfp4_a8_pack.hpp"
#include "strix/gguf_reader.hpp"

namespace fs = std::filesystem;
namespace pk = strix::weight::microscaled::nvfp4_a8_pack;

namespace {
int failures = 0;
void check(bool ok, const char* what) {
    if (!ok) {
        std::fprintf(stderr, "FAIL %s\n", what);
        ++failures;
    }
}
template <class F> bool throws(F&& f) {
    try { f(); } catch (const std::exception&) { return true; }
    return false;
}

struct Writer {
    std::ofstream out;
    void u32(std::uint32_t v) { out.write(reinterpret_cast<const char*>(&v), 4); }
    void u64(std::uint64_t v) { out.write(reinterpret_cast<const char*>(&v), 8); }
    void str(const std::string& s) { u64(s.size()); out.write(s.data(), static_cast<std::streamsize>(s.size())); }
};

// A minimal GGUF v3 "model": one string key, Q8_0 tensors [k, n] with the given payload bytes (alignment 32).
void write_model(const fs::path& path, const std::vector<std::pair<std::string, std::vector<std::uint8_t>>>& tensors,
                 const std::vector<std::pair<std::uint32_t, std::uint32_t>>& shapes) {
    Writer w{std::ofstream(path, std::ios::binary | std::ios::trunc)};
    w.out.write("GGUF", 4);
    w.u32(3);
    w.u64(tensors.size());
    w.u64(1);
    w.str("general.architecture");
    w.u32(8);  // string
    w.str("qwen4exp");
    std::uint64_t rel = 0;
    std::vector<std::uint64_t> offsets;
    for (std::size_t i = 0; i < tensors.size(); ++i) {
        w.str(tensors[i].first);
        w.u32(2);
        w.u64(shapes[i].second);  // k (row)
        w.u64(shapes[i].first);   // n
        w.u32(8);                 // Q8_0
        w.u64(rel);
        offsets.push_back(rel);
        rel += (tensors[i].second.size() + 31) / 32 * 32;
    }
    auto pos = static_cast<std::uint64_t>(w.out.tellp());
    while (pos % 32 != 0) { w.out.put(0); ++pos; }
    for (const auto& t : tensors) {
        w.out.write(reinterpret_cast<const char*>(t.second.data()), static_cast<std::streamsize>(t.second.size()));
        for (std::size_t p = t.second.size(); p % 32 != 0; ++p) w.out.put(0);
    }
}

std::vector<std::uint8_t> q8_payload(std::uint32_t n, std::uint32_t k, std::mt19937& rng) {
    std::vector<std::uint8_t> v(std::size_t{n} * (k / 32) * 34);
    for (auto& b : v) b = static_cast<std::uint8_t>(rng());
    return v;
}
}  // namespace

int main() {
    const fs::path dir = fs::temp_directory_path() / ("nvfp4_a8_pack_tests_" + std::to_string(std::random_device{}()));
    fs::create_directories(dir);
    const fs::path model = dir / "model.gguf", pack = dir / "model.nvfp4a8.gguf";
    std::mt19937 rng(7);
    // Shapes: one wide enough for head != tail (> 2 x 64 KiB), two small ones.
    const std::vector<std::pair<std::uint32_t, std::uint32_t>> shapes = {{512, 2048}, {64, 96}, {32, 32}};
    std::vector<std::pair<std::string, std::vector<std::uint8_t>>> tensors;
    for (std::size_t i = 0; i < shapes.size(); ++i)
        tensors.emplace_back("blk." + std::to_string(i) + ".attn_qkv.weight", q8_payload(shapes[i].first, shapes[i].second, rng));
    write_model(model, tensors, shapes);
    const auto info = strix::gguf::read_file(model);
    check(info.tensors.size() == 3, "model readable");

    std::ifstream src(model, std::ios::binary);
    std::vector<pk::HostImage> images;
    for (const auto& t : info.tensors) {
        pk::HostImage im;
        im.source = pk::source_of(src, t);
        im.codes.resize(std::size_t{im.source.n} * (im.source.k / 2));
        im.scales.resize(std::size_t{im.source.n} * (im.source.k / 16));
        for (auto& b : im.codes) b = static_cast<std::uint8_t>(rng());
        for (auto& b : im.scales) b = static_cast<std::uint8_t>(rng() & 0x7e);
        im.tensor_scale = 0.001F * static_cast<float>(1 + images.size());
        images.push_back(std::move(im));
    }
    check(images[0].source.n == 512 && images[0].source.k == 2048 && images[0].source.type == 8, "source shape read");
    pk::write(pack.string(), model.string(), info, images);

    const auto index = pk::read_index(pack.string());
    check(index.entries.size() == images.size(), "index count");
    std::ifstream in(pack, std::ios::binary);
    for (std::size_t i = 0; i < images.size(); ++i) {
        const auto& e = pk::require(index, images[i].source);
        check(&e == &index.entries[i], "pack order = conversion order");
        check(e.tensor_scale == images[i].tensor_scale, "tensor scale round trip");
        std::vector<std::uint8_t> codes(images[i].codes.size()), scales(images[i].scales.size());
        pk::read_image(in, e, codes.data(), scales.data());
        check(codes == images[i].codes && scales == images[i].scales, "image bytes round trip");
    }
    // The pack carries the model's key/value section.
    const auto pinfo = strix::gguf::read_file(pack);
    check(pinfo.find_metadata("general.architecture") != nullptr, "model metadata copied");
    // The pack records its format version, arithmetic and converter; a pack whose key differs is refused at read.
    {
        const auto* v = pinfo.find_metadata(pk::kVersionKey);
        const auto* ar = pinfo.find_metadata(pk::kArithmeticKey);
        const auto* cv = pinfo.find_metadata(pk::kConverterKey);
        check(v && v->unsigned_value && *v->unsigned_value == pk::kFormatVersion, "format version key written");
        check(ar && ar->string_value && *ar->string_value == strix::cuda::core::nvfp4_a8::kArithmeticId, "arithmetic key written");
        check(cv && cv->string_value && *cv->string_value == strix::cuda::core::nvfp4_a8::kConverterId, "converter key written");
        std::ifstream raw(pack, std::ios::binary);
        const std::string whole((std::istreambuf_iterator<char>(raw)), std::istreambuf_iterator<char>());
        raw.close();
        const auto patched = [&](const std::string& bytes, const char* name) {
            const fs::path p2 = dir / name;
            std::ofstream o(p2, std::ios::binary | std::ios::trunc);
            o.write(bytes.data(), static_cast<std::streamsize>(bytes.size()));
            o.close();
            return p2.string();
        };
        // Version: the uint32 value follows the key and its 4-byte type.
        auto vbytes = whole;
        const auto vat = vbytes.find(pk::kVersionKey);
        check(vat != std::string::npos, "version key in the file");
        if (vat != std::string::npos) {
            vbytes[vat + std::strlen(pk::kVersionKey) + 4] = static_cast<char>(pk::kFormatVersion + 1);
            check(throws([&] { (void)pk::read_index(patched(vbytes, "v2.gguf")); }), "other format version refused");
        }
        // Arithmetic and converter: same length, last character changed.
        for (const char* id : {strix::cuda::core::nvfp4_a8::kArithmeticId, strix::cuda::core::nvfp4_a8::kConverterId}) {
            auto abytes = whole;
            const auto at = abytes.find(id);
            check(at != std::string::npos, "identity string in the file");
            if (at == std::string::npos) continue;
            abytes[at + std::strlen(id) - 1] = '#';
            check(throws([&] { (void)pk::read_index(patched(abytes, "id2.gguf")); }), "other arithmetic/converter refused");
        }
        check(!throws([&] { (void)pk::read_index(patched(whole, "same.gguf")); }), "unpatched copy accepted");
    }

    // Stale source: one byte in the head, one in the tail, another size, another name.
    auto stale = images[0].source;
    stale.digest.bytes[0] ^= 1U;
    check(throws([&] { (void)pk::require(index, stale); }), "digest mismatch refused");
    stale = images[1].source;
    stale.k = 128;
    check(throws([&] { (void)pk::require(index, stale); }), "shape mismatch refused");
    stale = images[2].source;
    stale.name = "blk.9.attn_qkv.weight";
    check(throws([&] { (void)pk::require(index, stale); }), "missing tensor refused");
    {
        auto bytes = tensors;
        bytes[0].second[bytes[0].second.size() - 1] ^= 0x40U;  // tail byte of the large tensor
        const fs::path other = dir / "model2.gguf";
        write_model(other, bytes, shapes);
        const auto oinfo = strix::gguf::read_file(other);
        std::ifstream os(other, std::ios::binary);
        const auto s = pk::source_of(os, oinfo.tensors[0]);
        check(s.digest.bytes != images[0].source.digest.bytes, "tail change changes the digest");
        check(throws([&] { (void)pk::require(index, s); }), "requantised source refused");
        const auto same = pk::source_of(os, oinfo.tensors[1]);
        check(same == images[1].source, "untouched tensor keeps its identity");
    }
    // Malformed images are refused before anything is written.
    auto bad = images;
    bad[1].codes.pop_back();
    check(throws([&] { pk::write((dir / "bad.gguf").string(), model.string(), info, bad); }), "short codes refused");
    check(throws([&] { pk::write((dir / "none.gguf").string(), model.string(), info, {}); }), "empty pack refused");
    // A file without the tables is not a pack.
    check(throws([&] { (void)pk::read_index(model.string()); }), "model file is not a pack");

    std::error_code ec;
    in.close();
    src.close();
    fs::remove_all(dir, ec);
    if (failures != 0) return EXIT_FAILURE;
    std::puts("nvfp4_a8_pack_tests: OK");
    return EXIT_SUCCESS;
}
