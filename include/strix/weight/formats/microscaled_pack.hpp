#pragma once

#include "strix/weight/formats/microscaled_encode.hpp"

#include <array>
#include <bit>
#include <chrono>
#include <filesystem>
#include <fstream>
#include <istream>
#include <ostream>
#include <type_traits>

namespace strix::weight::microscaled {

// One cache name for both offline preparation and the runtime loader.
[[nodiscard]] inline std::string nvfp4_slab_cache_name(Nvfp4ScaleSearch policy, unsigned layer,
                                                       std::string_view projection) {
    return std::string(nvfp4_pack_identity(policy)) + "-layer" + std::to_string(layer) + "-" +
           std::string(projection) + ".nvfp4";
}

struct Nvfp4SourceIdentity {
    Digest256 codes{}, scales{};
};

[[nodiscard]] inline Status nvfp4_source_identity(const ExpertSlabView& source, Nvfp4SourceIdentity& output) {
    if (source.format != MatrixFormat::mxfp8) return {Error::unknown_format, "expected MXFP8 source"};
    MatrixView first;
    if (const auto status = source.matrix(0, first); !status) return status;
    Nvfp4SourceIdentity result;
    if (const auto status = digest_slice(source.codes, result.codes); !status) return status;
    if (const auto status = digest_slice(source.block_scales, result.scales); !status) return status;
    output = result;
    return {Error::ok, {}};
}

namespace detail {

inline constexpr std::string_view kNvfp4SlabTag = "strix-nvfp4-slab@1";
inline constexpr auto kSlabChunk = std::size_t{1} << 20U;

inline bool slab_write(std::ostream& out, std::span<const std::uint8_t> data) {
    for (std::size_t offset = 0; offset < data.size();) {
        const auto bytes = std::min(kSlabChunk, data.size() - offset);
        if (!out.write(reinterpret_cast<const char*>(data.data() + offset), static_cast<std::streamsize>(bytes)))
            return false;
        offset += bytes;
    }
    return true;
}

inline bool slab_read(std::istream& in, std::span<std::uint8_t> data) {
    for (std::size_t offset = 0; offset < data.size();) {
        const auto bytes = std::min(kSlabChunk, data.size() - offset);
        if (!in.read(reinterpret_cast<char*>(data.data() + offset), static_cast<std::streamsize>(bytes))) return false;
        offset += bytes;
    }
    return true;
}

template <class UInt> requires std::is_unsigned_v<UInt>
void slab_append(std::vector<std::uint8_t>& bytes, UInt value) {
    for (unsigned i = 0; i < sizeof(UInt); ++i)
        bytes.push_back(static_cast<std::uint8_t>(value >> (8U * i)));
}

template <class UInt> requires std::is_unsigned_v<UInt>
UInt slab_take(std::span<const std::uint8_t>& bytes) {
    UInt value{};
    for (unsigned i = 0; i < sizeof(UInt); ++i)
        value |= static_cast<UInt>(bytes[i]) << (8U * i);
    bytes = bytes.subspan(sizeof(UInt));
    return value;
}

inline std::vector<std::uint8_t> slab_header(const ExpertSlabView& source, const Nvfp4SourceIdentity& identity,
                                            Nvfp4ScaleSearch policy) {
    std::vector<std::uint8_t> header(kNvfp4SlabTag.begin(), kNvfp4SlabTag.end());
    const auto name = nvfp4_pack_identity(policy);
    header.insert(header.end(), name.begin(), name.end());
    header.push_back(0U);
    header.push_back(source.row_order == RowOrder::contiguous ? 0U : 1U);
    slab_append(header, std::uint64_t{source.experts});
    slab_append(header, std::uint64_t{source.rows});
    slab_append(header, std::uint64_t{source.columns});
    header.insert(header.end(), identity.codes.bytes.begin(), identity.codes.bytes.end());
    header.insert(header.end(), identity.scales.bytes.begin(), identity.scales.bytes.end());
    return header;
}

inline std::vector<std::uint8_t> slab_aux(const Nvfp4Slab& slab) {
    std::vector<std::uint8_t> bytes;
    for (const auto outer : slab.outer) slab_append(bytes, std::bit_cast<std::uint32_t>(outer));
    slab_append(bytes, std::bit_cast<std::uint64_t>(slab.error.sse));
    slab_append(bytes, std::bit_cast<std::uint64_t>(slab.error.energy));
    slab_append(bytes, std::bit_cast<std::uint32_t>(slab.error.max_abs));
    return bytes;
}

inline bool slab_values_valid(const Nvfp4Slab& slab) {
    return std::ranges::all_of(slab.outer, [](float x) { return x > 0.0F && std::isfinite(x); }) &&
           std::ranges::all_of(slab.scales, [](std::uint8_t x) { return x <= 0x7eU; }) &&
           std::isfinite(slab.error.sse) && slab.error.sse >= 0.0 &&
           std::isfinite(slab.error.energy) && slab.error.energy >= 0.0 &&
           std::isfinite(slab.error.max_abs) && slab.error.max_abs >= 0.0F;
}

inline bool slab_write_section(std::ostream& out, std::span<const std::uint8_t> bytes) {
    return slab_write(out, digest_bytes(std::as_bytes(bytes)).bytes) && slab_write(out, bytes);
}

inline bool slab_read_section(std::istream& in, std::span<std::uint8_t> bytes) {
    Digest256 expected{};
    return slab_read(in, expected.bytes) && slab_read(in, bytes) &&
           digest_bytes(std::as_bytes(bytes)).bytes == expected.bytes;
}

} // namespace detail

// Stable image fingerprint for graph keys, cache keys and receipts. Each
// plane is hashed in place, without allocating another slab.
[[nodiscard]] inline Digest256 nvfp4_slab_fingerprint(const ExpertSlabView& source,
                                                      const Nvfp4SourceIdentity& identity,
                                                      const Nvfp4Slab& slab) {
    auto header = detail::slab_header(source, identity, slab.policy);
    const auto aux = detail::slab_aux(slab);
    for (const auto digest : {digest_bytes(std::as_bytes(std::span{aux})),
                              digest_bytes(std::as_bytes(std::span{slab.codes})),
                              digest_bytes(std::as_bytes(std::span{slab.scales}))})
        header.insert(header.end(), digest.bytes.begin(), digest.bytes.end());
    return digest_bytes(std::as_bytes(std::span{header}));
}

// Canonical single-slab cache record. The caller owns cache paths and atomic
// publication. The identity includes both source slices, their row geometry,
// and the packing policy. Each payload plane has its own integrity digest.
[[nodiscard]] inline Status write_nvfp4_slab(std::ostream& out, const ExpertSlabView& source,
                                            const Nvfp4SourceIdentity& identity, const Nvfp4Slab& slab) {
    std::size_t code_stride{}, scale_stride{};
    if (const auto status = detail::slab_strides(MatrixFormat::nvfp4, slab.row_order, slab.experts, slab.rows,
                                                slab.columns, code_stride, scale_stride); !status) return status;
    if (source.format != MatrixFormat::mxfp8 || source.row_order != slab.row_order || source.experts != slab.experts ||
        source.rows != slab.rows || source.columns != slab.columns || nvfp4_pack_identity(slab.policy).empty() ||
        slab.outer.size() != slab.experts || slab.codes.size() != slab.experts * code_stride ||
        slab.scales.size() != slab.experts * scale_stride || !detail::slab_values_valid(slab))
        return {Error::malformed, "invalid NVFP4 cache record"};
    const auto header = detail::slab_header(source, identity, slab.policy);
    const auto aux = detail::slab_aux(slab);
    if (!detail::slab_write(out, header) || !detail::slab_write_section(out, aux) ||
        !detail::slab_write_section(out, slab.codes) || !detail::slab_write_section(out, slab.scales))
        return {Error::malformed, "could not write NVFP4 cache record"};
    return {Error::ok, {}};
}

[[nodiscard]] inline Status read_nvfp4_slab(std::istream& in, const ExpertSlabView& source,
                                           const Nvfp4SourceIdentity& identity, Nvfp4ScaleSearch policy,
                                           Nvfp4Slab& output) {
    if (source.format != MatrixFormat::mxfp8 || nvfp4_pack_identity(policy).empty())
        return {Error::malformed, "invalid NVFP4 cache request"};
    std::size_t code_stride{}, scale_stride{};
    if (const auto status = detail::slab_strides(MatrixFormat::nvfp4, source.row_order, source.experts, source.rows,
                                                source.columns, code_stride, scale_stride); !status) return status;
    const auto header = detail::slab_header(source, identity, policy);
    std::vector<std::uint8_t> stored(header.size());
    if (!detail::slab_read(in, stored) || stored != header) return {Error::stale_source, "NVFP4 cache key mismatch"};
    Nvfp4Slab slab;
    slab.experts = source.experts;
    slab.rows = source.rows;
    slab.columns = source.columns;
    slab.row_order = source.row_order;
    slab.policy = policy;
    slab.codes.resize(slab.experts * code_stride);
    slab.scales.resize(slab.experts * scale_stride);
    slab.outer.resize(slab.experts);
    std::vector<std::uint8_t> aux(slab.experts * sizeof(float) + 2U * sizeof(double) + sizeof(float));
    if (!detail::slab_read_section(in, aux) || !detail::slab_read_section(in, slab.codes) ||
        !detail::slab_read_section(in, slab.scales) || in.peek() != std::char_traits<char>::eof() || in.bad())
        return {Error::malformed, "NVFP4 cache payload is incomplete or corrupt"};
    std::span<const std::uint8_t> bytes(aux);
    for (auto& outer : slab.outer) outer = std::bit_cast<float>(detail::slab_take<std::uint32_t>(bytes));
    slab.error.sse = std::bit_cast<double>(detail::slab_take<std::uint64_t>(bytes));
    slab.error.energy = std::bit_cast<double>(detail::slab_take<std::uint64_t>(bytes));
    slab.error.max_abs = std::bit_cast<float>(detail::slab_take<std::uint32_t>(bytes));
    if (!detail::slab_values_valid(slab)) return {Error::malformed, "invalid NVFP4 cache scales or error receipt"};
    output = std::move(slab);
    return {Error::ok, {}};
}

// Cache data is optional for online loads. A preparation command can require
// publication, so it only returns success when the resulting file is usable.
[[nodiscard]] inline Status stage_cached_nvfp4_slab(const ExpertSlabView& source, Nvfp4ScaleSearch policy,
                                                    const std::filesystem::path& path, Nvfp4Slab& slab,
                                                    bool require_cache = false, unsigned threads = 0U) {
    Nvfp4SourceIdentity identity;
    if (const auto status = nvfp4_source_identity(source, identity); !status) return status;
    if (std::ifstream input(path, std::ios::binary); input && read_nvfp4_slab(input, source, identity, policy, slab))
        return {Error::ok, {}};
    Nvfp4Slab generated;
    if (const auto status = transcode_slab_to_nvfp4(source, generated, threads, policy); !status) return status;

    // Publish a complete cache file. Other processes may read the previous
    // file or stage their own image while this writer holds the temporary name.
    std::error_code ec;
    if (path.has_parent_path()) std::filesystem::create_directories(path.parent_path(), ec);
    const auto stamp = std::chrono::steady_clock::now().time_since_epoch().count();
    auto temporary = path;
    temporary += "-" + std::to_string(stamp) + ".tmp";
    bool published = false;
    if (!ec && std::filesystem::create_directory(temporary, ec)) {
        struct Cleanup {
            const std::filesystem::path& directory;
            const std::filesystem::path file;
            ~Cleanup() {
                std::error_code ignored;
                std::filesystem::remove(file, ignored);
                std::filesystem::remove(directory, ignored);
            }
        } cleanup{temporary, temporary / "bank"};
        std::ofstream output(cleanup.file, std::ios::binary);
        const auto written = write_nvfp4_slab(output, source, identity, generated);
        output.close();
        if (written && output) {
            std::filesystem::rename(cleanup.file, path, ec);
            published = !ec;
        }
    }
    if (require_cache && !published) return {Error::stale_source, "cannot publish expert NVFP4 cache " + path.string()};
    slab = std::move(generated);
    return {Error::ok, {}};
}

} // namespace strix::weight::microscaled
