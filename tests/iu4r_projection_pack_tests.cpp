#include "core/iu4r.hpp"
#include "core/iu4r_a8.hpp"
#include "strix/ggml_dequant.hpp"
#include "strix/weight/host_lowbit.hpp"
#include "strix/weight/pack_source.hpp"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <iostream>
#include <span>
#include <vector>

namespace {
namespace weight = strix::weight;
using strix::ggml_dequant::Type;

bool bank_ranges_and_digest() {
    constexpr std::size_t block_bytes = 144, rows = 2, columns = 256, experts = 2, offset = 16;
    constexpr auto type = static_cast<std::uint32_t>(Type::q4_k);
    std::array<std::byte, offset + experts * rows * block_bytes> image{};
    for (std::size_t r = 0; r < experts * rows; ++r) {
        auto* block = image.data() + offset + r * block_bytes;
        block[1] = std::byte{0x3c};
        block[4] = std::byte{1};
        block[16] = static_cast<std::byte>(r + 1U);
    }
    weight::RawTensor tensor;
    tensor.name = "routed";
    tensor.shape = {{experts, rows, columns, 0}, 3};
    tensor.wire_type = type;
    tensor.payload = {weight::memory_source(image), {offset, experts * rows * block_bytes}};
    weight::PackMatrixSource a, b;
    if (!weight::pack_gguf_expert(tensor, 0, a) || !weight::pack_gguf_expert(tensor, 1, b) ||
        weight::pack_gguf_expert(tensor, 2, b) || b.codes.range.offset != offset + rows * block_bytes) return false;
    std::vector<float> decoded;
    weight::Digest256 d0{}, d1{}, decoded_digest{};
    if (!a.digest(d0) || !b.digest(d1) || !b.decode(decoded, &decoded_digest) || d1.bytes == d0.bytes ||
        d1.bytes != decoded_digest.bytes || decoded.size() != rows * columns) return false;
    std::array<float, columns> reference{};
    for (std::size_t r = 0; r < rows; ++r) {
        strix::ggml_dequant::dequantize_row(type,
            std::span(image).subspan(offset + (rows + r) * block_bytes, block_bytes), reference);
        if (!std::equal(reference.begin(), reference.end(), decoded.begin() + static_cast<std::ptrdiff_t>(r * columns)))
            return false;
    }
    --tensor.payload.range.bytes;
    return !weight::pack_gguf_expert(tensor, 0, a);
}

bool grouped_row_offsets() {
    using Storage = weight::Q4G64Storage;
    namespace a8 = strix::core::iu4r_a8;
    // Distinct lane / sub-block codes and scales expose mistakes at either K64 boundary.
    std::array<std::uint8_t, 2U * Storage::bytes> row{};
    for (unsigned k = 0; k < 256U; ++k) {
        auto* superblock = row.data() + (k / Storage::elements) * Storage::bytes;
        const auto nibble = static_cast<std::uint8_t>((k * 5U + k / 8U) & 15U);
        superblock[(k % Storage::elements) / 2U] |= static_cast<std::uint8_t>(nibble << (4U * (k % 2U)));
    }
    for (unsigned group = 0; group < 4U; ++group)
        row[(group / 2U) * Storage::bytes + Storage::scale_offset + (group % 2U) * 2U] =
            static_cast<std::uint8_t>(group + 1U);
    std::array<int, 4> lane_sum{}, scalar_sum{};
    for (unsigned lane = 0; lane < 32U; ++lane) {
        const auto* superblock = row.data() + (lane / 16U) * Storage::bytes;
        const auto* bytes = superblock + (lane % 16U) * 4U;
        std::uint32_t word = 0U;
        for (unsigned j = 0; j < 4U; ++j) word |= std::uint32_t{bytes[j]} << (j * 8U);
        const auto even = a8::expand_even(word), odd = a8::expand_even(word >> 4U);
        if (Storage::scale_bits(superblock, (lane / 8U) % 2U) != lane / 8U + 1U) return false;
        for (unsigned j = 0; j < 8U; ++j) {
            const auto code = static_cast<std::int8_t>((j % 2U ? odd : even) >> ((j / 2U) * 8U));
            const int activation = static_cast<int>((lane * 8U + j) % 255U) - 127;
            lane_sum[lane / 8U] += code * activation;
            scalar_sum[lane / 8U] += Storage::code(superblock, (lane * 8U + j) % Storage::elements) * activation;
        }
    }
    return lane_sum == scalar_sum && strix::core::iu4r::admits(512U) && !strix::core::iu4r::admits(384U);
}
}  // namespace

int main() {
    if (!bank_ranges_and_digest() || !grouped_row_offsets()) {
        std::cerr << "FAIL H256 A8 projection pack source or K64 row layout\n";
        return 1;
    }
    std::cout << "PASS H256 A8 projection pack source and K64 row layout\n";
    return 0;
}
