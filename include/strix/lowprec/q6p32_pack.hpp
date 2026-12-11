#pragma once

#include "strix/lowprec/q6p32.hpp"
#include "strix/weight/lowbit_pack.hpp"

#include <algorithm>
#include <bit>
#include <limits>
#include <stdexcept>
#include <vector>

namespace strix::lowprec::w6 {

inline constexpr std::string_view kPackCoder = "q6p32-bf16@1";

// The offline writer and the resident fallback use the same chunk order
// and encoder. Only the destination of the complete rows differs.
template <class Sink>
[[nodiscard]] weight::Status stage_bf16(const weight::Slice& source, unsigned outputs, unsigned inputs, Sink sink) {
    constexpr auto chunk_rows = 512U;
    const auto bytes = storage_bytes(outputs, inputs);
    const auto rows = std::min(outputs, chunk_rows);
    const auto source_row = std::uint64_t{inputs} * sizeof(std::uint16_t);
    if (!source.source || bytes == 0U || source.range.bytes / source_row != outputs ||
        source.range.bytes % source_row != 0U ||
        rows > std::numeric_limits<std::size_t>::max() / source_row)
        return {weight::Error::malformed, "invalid BF16 source geometry for Q6P32"};
    const auto packed_row = bytes / outputs;
    std::vector<std::uint16_t> host(std::size_t{rows} * inputs);
    std::vector<std::uint8_t> packed(std::size_t{rows} * packed_row);
    for (unsigned first = 0U; first < outputs;) {
        const auto count = std::min(rows, outputs - first);
        auto input = std::span(host).first(std::size_t{count} * inputs);
        const auto input_bytes = std::as_writable_bytes(input);
        auto encoded = std::span(packed).first(std::size_t{count} * packed_row);
        weight::Slice chunk;
        if (const auto status = weight::subslice(source, {source_row * first, input_bytes.size()}, chunk); !status)
            return status;
        if (const auto status = weight::read_slice(chunk, input_bytes); !status) return status;
        if constexpr (std::endian::native == std::endian::big)
            for (auto& bits : input) bits = static_cast<std::uint16_t>((bits << 8U) | (bits >> 8U));
        if (!q6p::quantize_bf16_q6p32(input, count, inputs, encoded))
            return {weight::Error::malformed, "Q6P32 source has nonfinite weights or an unrepresentable scale"};
        if (const auto status = sink(std::size_t{first} * packed_row, std::span<const std::uint8_t>(encoded)); !status)
            return status;
        first += count;
    }
    return {weight::Error::ok, {}};
}

// A supplied pack is mandatory for each selected W6 tensor. Match its
// source bytes, then take the valid row prefix when the model pads its head.
class Pack {
public:
    explicit Pack(const char* path) : path_(path ? path : "") {}

    [[nodiscard]] std::optional<weight::Slice> find(std::string_view name, const weight::RawTensor& tensor,
        unsigned outputs, unsigned inputs) {
        if (path_.empty()) return std::nullopt;
        if (!tensor.payload.source) throw std::invalid_argument("Q6P32 source has no checkpoint");
        if (!source_) {
            if (const auto status = weight::LowbitPack::open(path_, tensor.payload.source->identity(), pack_); !status)
                throw std::runtime_error("open Q6P32 pack: " + status.detail);
            if (pack_.version() != weight::PackVersion::checked)
                throw std::invalid_argument("Q6P32 requires a checked pack");
            source_ = tensor.payload.source;
        }
        if (source_ != tensor.payload.source)
            throw std::invalid_argument("Q6P32 pack covers one checkpoint source");
        const auto* entry = pack_.entry(name);
        if (!entry || entry->coding.coder != kPackCoder)
            throw std::invalid_argument("Q6P32 pack lacks the required coded tensor " + std::string(name));
        std::optional<weight::Slice> packed;
        if (const auto status = pack_.find(name, weight::kQ6P32WeightStorage, tensor, packed); !status)
            throw std::runtime_error("bind Q6P32 pack: " + status.detail);
        weight::Slice prefix;
        const auto bytes = storage_bytes(outputs, inputs);
        if (!packed || bytes == 0U || tensor.shape.dims[1] != inputs)
            throw std::invalid_argument("invalid Q6P32 pack geometry");
        if (const auto status = weight::subslice(*packed, {0U, bytes}, prefix); !status)
            throw std::runtime_error("slice Q6P32 pack: " + status.detail);
        return prefix;
    }

private:
    std::string path_;
    std::shared_ptr<const weight::Source> source_;
    weight::LowbitPack pack_;
};

} // namespace strix::lowprec::w6
