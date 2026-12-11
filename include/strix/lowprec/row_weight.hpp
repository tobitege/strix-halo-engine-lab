#pragma once

#include "strix/lowprec/resolver.hpp"
#include "strix/weight/formats/integer_round.hpp"
#include "strix/weight/formats/microscaled_encode.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <future>
#include <limits>
#include <span>
#include <stdexcept>
#include <type_traits>
#include <vector>

namespace strix::lowprec {

inline constexpr Operand int8_row_weight{Format::int8, {ScaleGranularity::row, ScaleEncoding::fp32}};
inline constexpr Operand e4m3_row_weight{Format::fp8_e4m3, {ScaleGranularity::row, ScaleEncoding::fp32}};

[[nodiscard]] constexpr std::string_view row_weight_pack_identity(Operand operand) noexcept {
    if (operand == int8_row_weight) return "int8-row-fp32-amax@1";
    if (operand == e4m3_row_weight) return "e4m3-row-fp32-amax@1";
    return {};
}

// The CUDA mixed body widens unscaled codes exactly to the activation
// type, then uses that type's matrix instruction. Its availability also
// requires an explicit binding and a compatible compiled image.
[[nodiscard]] constexpr MatrixClass row_weight_matrix(const GemmQContract& contract) noexcept {
    if ((contract.b != int8_row_weight && contract.b != e4m3_row_weight) ||
        contract.accumulate != Accumulate::fp32 || contract.rounding != Rounding::none ||
        !valid(contract)) return MatrixClass::none;
    if (contract.a == Operand{Format::bf16}) return MatrixClass::bf16;
    if (contract.a == Operand{Format::fp16}) return MatrixClass::fp16;
    return MatrixClass::none;
}

struct RowWeightStorage {
    std::size_t codes{}, scales{};
    [[nodiscard]] constexpr std::size_t bytes() const noexcept { return codes + scales; }
    constexpr bool operator==(const RowWeightStorage&) const = default;
};

[[nodiscard]] constexpr RowWeightStorage row_weight_storage(Operand operand, std::size_t rows,
                                                            std::size_t columns) noexcept {
    constexpr auto max = std::numeric_limits<std::size_t>::max();
    if (row_weight_pack_identity(operand).empty() || rows == 0U || columns == 0U ||
        columns > max - sizeof(float) || rows > max / (columns + sizeof(float))) return {};
    return {rows * columns, rows * sizeof(float)};
}

namespace detail {

struct Int8Symmetric {
    static constexpr int qmax = 127, qmin = -127;
};

// E4M3 positive finite values in units of 2^-9. Adjacent midpoints
// are therefore exact multiples of 2^-10.
inline constexpr auto e4m3_midpoints = [] {
    constexpr auto units = [](unsigned code) {
        const auto exponent = code >> 3U;
        const auto fraction = code & 7U;
        return exponent == 0U ? fraction : (8U + fraction) << (exponent - 1U);
    };
    std::array<double, 128> result{};
    for (unsigned code = 1U; code < 127U; ++code)
        result[code] = static_cast<double>(units(code - 1U) + units(code)) * 0x1p-10;
    result.back() = std::numeric_limits<double>::infinity();
    return result;
}();

inline std::uint8_t e4m3_scaled(double magnitude, double scale, double inverse) {
    namespace sf = weight::scalar_float;
    const auto value = static_cast<float>(std::min(magnitude * inverse, 448.0));
    // For normals, discard 20 mantissa bits with RN-even. Exponent
    // rebiasing also handles a carry out of the three retained bits.
    const auto bits = sf::f2u(value);
    const auto code = value < 0x1p-6F ? unsigned{sf::e4m3_encode(value)} :
        ((bits - (120U << 23U) + 0x7ffffU + ((bits >> 20U) & 1U)) >> 20U);
    // FP32 normalization can move a tie by one code. Correct against
    // products of the exact midpoints and the original FP32 scale.
    const bool odd = (code & 1U) != 0U;
    const double lower = e4m3_midpoints[code] * scale;
    const double upper = e4m3_midpoints[code + 1U] * scale;
    const bool below = magnitude < lower || (magnitude == lower && odd);
    const bool above = magnitude > upper || (magnitude == upper && odd);
    return static_cast<std::uint8_t>(code + unsigned{above} - unsigned{below});
}

template <class T>
float row_weight_value(T x) {
    if constexpr (std::is_same_v<T, float>) return x;
    else return weight::scalar_float::u2f(std::uint32_t{x} << 16U);
}

} // namespace detail

// FP32 amax / max_code; minimum nonzero FP32 scale on underflow, and
// canonical +0 codes with scale 1 for a zero row. The BF16 source overload
// widens directly, without a second full-sized source image.
template <class T> requires (std::is_same_v<T, float> || std::is_same_v<T, std::uint16_t>)
float encode_row_weight(Operand operand, std::span<const T> source, std::span<std::uint8_t> codes) {
    if (row_weight_pack_identity(operand).empty() || source.empty() || codes.size() != source.size())
        throw std::invalid_argument("invalid row-weight encoder geometry");
    float amax = 0.0F;
    for (const auto bits : source) {
        const float x = detail::row_weight_value(bits);
        if (!std::isfinite(x)) throw std::invalid_argument("non-finite row weight");
        amax = std::max(amax, std::fabs(x));
    }
    if (amax == 0.0F) {
        std::fill(codes.begin(), codes.end(), std::uint8_t{0});
        return 1.0F;
    }
    const weight::lowbit::NearestRounding rounding;
    const bool integer = operand == int8_row_weight;
    const float limit = integer ? 127.0F : 448.0F;
    float scale = std::max(amax / limit, std::numeric_limits<float>::denorm_min());
    if (double{scale} * double{limit} > double{std::numeric_limits<float>::max()})
        scale = std::nextafter(scale, 0.0F);
    const double inverse = 1.0 / double{scale};
    for (std::size_t k = 0; k < source.size(); ++k) {
        const float x = detail::row_weight_value(source[k]);
        if (integer) {
            codes[k] = static_cast<std::uint8_t>(weight::lowbit::detail::quantise<detail::Int8Symmetric>(
                x, double{scale}, inverse));
        } else {
            const auto magnitude = detail::e4m3_scaled(std::fabs(double{x}), scale, inverse);
            codes[k] = static_cast<std::uint8_t>(magnitude | (std::signbit(x) ? 0x80U : 0U));
        }
    }
    return scale;
}

struct RowWeightPack {
    Operand operand;
    std::size_t rows{}, columns{};
    std::vector<std::uint8_t> codes;
    std::vector<float> scales;

    [[nodiscard]] OperandView view() const noexcept {
        return {codes.data(), scales.data(), nullptr, nullptr, columns, 0, sizeof(float), 0, 1};
    }
};

// A persistent image may place the two planes in a single allocation. The
// scale plane starts at its natural alignment and is accounted for as bytes.
struct RowWeightImageLayout {
    std::size_t scale_offset{}, bytes{};
    [[nodiscard]] OperandView view(const void* image, std::size_t columns) const noexcept {
        if (!image || bytes == 0U) return {};
        const auto* base = static_cast<const std::uint8_t*>(image);
        return {base, base + scale_offset, nullptr, nullptr, columns, 0, sizeof(float), 0, 1};
    }
};

[[nodiscard]] constexpr RowWeightImageLayout row_weight_image_layout(Operand operand, std::size_t rows,
                                                                      std::size_t columns) noexcept {
    const auto storage = row_weight_storage(operand, rows, columns);
    if (storage.bytes() == 0U) return {};
    constexpr auto mask = alignof(float) - 1U;
    if (storage.bytes() > std::numeric_limits<std::size_t>::max() - mask) return {};
    const auto offset = (storage.codes + mask) & ~mask;
    return {offset, offset + storage.scales};
}

// The producer is deterministic for the source slice, geometry and version.
// This names its image before any backend repack, independently of execution.
[[nodiscard]] inline weight::Status row_weight_source_fingerprint(Operand operand, const weight::Slice& source,
                                                                  std::size_t rows, std::size_t columns,
                                                                  weight::Digest256& output) {
    const auto storage = row_weight_storage(operand, rows, columns);
    constexpr auto limit = std::numeric_limits<std::size_t>::max() / sizeof(std::uint16_t);
    if (storage.bytes() == 0U || storage.codes > limit || source.range.bytes != storage.codes * sizeof(std::uint16_t))
        return {weight::Error::unsupported_shape, "invalid BF16 row-weight source"};
    weight::Digest256 digest;
    if (const auto status = weight::digest_slice(source, digest); !status) return status;
    const auto label = row_weight_pack_identity(operand);
    std::vector<std::uint8_t> bytes(label.begin(), label.end());
    bytes.push_back(0U);
    for (const auto extent : {std::uint64_t{rows}, std::uint64_t{columns}})
        for (unsigned i = 0; i < sizeof(extent); ++i)
            bytes.push_back(static_cast<std::uint8_t>(extent >> (8U * i)));
    bytes.insert(bytes.end(), digest.bytes.begin(), digest.bytes.end());
    output = weight::digest_bytes(std::as_bytes(std::span{bytes}));
    return {weight::Error::ok, {}};
}

// Stage directly from a contiguous BF16 checkpoint slice in bounded chunks.
// upload(offset, bytes) must finish reading the supplied host span before
// returning. It may write device memory or a persistent pack's payload.
template <class Upload>
weight::Status stage_bf16_row_weights(Operand operand, const weight::Slice& source, std::size_t rows,
                                     std::size_t columns, const Upload& upload) {
    const auto layout = row_weight_image_layout(operand, rows, columns);
    const auto storage = row_weight_storage(operand, rows, columns);
    constexpr auto limit = std::numeric_limits<std::size_t>::max() / sizeof(std::uint16_t);
    if (layout.bytes == 0U || storage.codes > limit || source.range.bytes != storage.codes * sizeof(std::uint16_t))
        return {weight::Error::unsupported_shape, "invalid BF16 row-weight source"};
    // Each chunk uploads two planes and waits before reusing its buffers.
    // Amortize those transfers while keeping the BF16 read and code plane bounded.
    constexpr auto chunk_elements = std::size_t{1} << 21U;
    const auto chunk_rows = std::min(rows, std::max(std::size_t{1}, chunk_elements / columns));
    std::vector<std::uint16_t> input(chunk_rows * columns);
    std::vector<std::uint8_t> codes(chunk_rows * columns);
    std::vector<std::uint8_t> scales(chunk_rows * sizeof(float));
    for (std::size_t first = 0; first < rows;) {
        const auto count = std::min(chunk_rows, rows - first);
        auto values = std::span{input}.first(count * columns);
        weight::Slice slice{};
        if (const auto status = weight::subslice(source,
                {first * columns * sizeof(std::uint16_t), values.size_bytes()}, slice); !status) return status;
        if (const auto status = weight::read_slice(slice, std::as_writable_bytes(values)); !status) return status;
        if constexpr (std::endian::native == std::endian::big) {
            for (auto& x : values) x = static_cast<std::uint16_t>((x << 8U) | (x >> 8U));
        }
        const auto encode = [&](std::size_t begin, std::size_t end) {
            for (std::size_t r = begin; r < end; ++r) {
                float scale;
                try {
                    scale = encode_row_weight(operand, std::span<const std::uint16_t>(values).subspan(r * columns, columns),
                                              std::span{codes}.subspan(r * columns, columns));
                } catch (const std::invalid_argument&) {
                    return false;
                }
                const auto bits = std::bit_cast<std::uint32_t>(scale);
                for (unsigned i = 0; i < sizeof(float); ++i)
                    scales[r * sizeof(float) + i] = static_cast<std::uint8_t>(bits >> (8U * i));
            }
            return true;
        };
        bool valid;
        constexpr unsigned workers = 4U;
        if (values.size() >= chunk_elements / 2U && count >= workers) {
            // Independent rows write disjoint output ranges. Only the
            // caller reads the source, submits uploads and owns the stream.
            std::array<std::future<bool>, workers - 1U> pending;
            for (unsigned worker = 1U; worker < workers; ++worker)
                pending[worker - 1U] = std::async(encode, count * worker / workers, count * (worker + 1U) / workers);
            valid = encode(0U, count / workers);
            for (auto& task : pending) valid = task.get() && valid;
        } else {
            valid = encode(0U, count);
        }
        if (!valid) return {weight::Error::malformed, "non-finite BF16 row weight"};
        if (const auto status = upload(first * columns, std::as_bytes(std::span{codes}.first(values.size()))); !status)
            return status;
        if (const auto status = upload(layout.scale_offset + first * sizeof(float),
                                       std::as_bytes(std::span{scales}.first(count * sizeof(float)))); !status) return status;
        first += count;
    }
    if (layout.scale_offset > storage.codes) {
        constexpr std::array<weight::Byte, alignof(float) - 1U> zeros{};
        if (const auto status = upload(storage.codes, std::span{zeros}.first(layout.scale_offset - storage.codes));
            !status) return status;
    }
    return {weight::Error::ok, {}};
}

template <class T> requires (std::is_same_v<T, float> || std::is_same_v<T, std::uint16_t>)
[[nodiscard]] RowWeightPack pack_row_weights(Operand operand, std::span<const T> source, std::size_t rows,
                                             std::size_t columns, std::size_t source_pitch = 0) {
    const auto storage = row_weight_storage(operand, rows, columns);
    if (source_pitch == 0U) source_pitch = columns;
    if (storage.bytes() == 0U || source_pitch < columns || source.size() < columns ||
        (rows - 1U) > (source.size() - columns) / source_pitch)
        throw std::invalid_argument("invalid row-weight matrix extent");
    RowWeightPack pack{operand, rows, columns, std::vector<std::uint8_t>(storage.codes), std::vector<float>(rows)};
    for (std::size_t row = 0; row < rows; ++row)
        pack.scales[row] = encode_row_weight(operand, source.subspan(row * source_pitch, columns),
            std::span{pack.codes}.subspan(row * columns, columns));
    return pack;
}

// Packed weights, any retained source/derived image and partial buffers
// coexist at admission. Sum separately sized allocations without wraparound.
[[nodiscard]] constexpr bool weight_storage_total(std::span<const std::size_t> allocations,
                                                   std::size_t& bytes) noexcept {
    std::size_t total = 0;
    for (const auto size : allocations) {
        if (size > std::numeric_limits<std::size_t>::max() - total) return false;
        total += size;
    }
    bytes = total;
    return true;
}

} // namespace strix::lowprec
