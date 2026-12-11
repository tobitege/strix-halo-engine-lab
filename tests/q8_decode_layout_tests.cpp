#include "strix/q8_weight_projection_organization.hpp"
#include "strix/hc_parallel_projection_oracle.hpp"

#include <bit>
#include <iostream>
#include <vector>

namespace {
void require(bool condition, const char* message) {
    if (!condition) throw std::runtime_error(message);
}

float decode(const std::uint8_t* scale, std::uint8_t bits) {
    const auto fp16 = static_cast<std::uint16_t>(static_cast<unsigned>(scale[0]) |
                                                static_cast<unsigned>(scale[1]) << 8U);
    return strix::hc_parallel_projection_oracle::half_to_float(fp16) *
        static_cast<float>(std::bit_cast<std::int8_t>(bits));
}

void check_layout(std::uint32_t width, std::uint32_t rows) {
    using namespace strix::q8_decode;
    const auto matrix = Matrix::from_shape(width, rows);
    const auto payload = static_cast<std::size_t>(width / 32U) * rows * 34U;
    require(matrix.bytes() == payload, "resident size");
    require(matrix.staging_bytes() == static_cast<std::size_t>(width / 32U) * std::min(4U, rows) * 34U,
            "bounded staging");
    std::vector<std::uint8_t> weights(payload + 2U, 0xCDU);
    std::span image(weights.data() + 1U, payload);
    std::vector<std::uint8_t> scratch(matrix.staging_bytes() + 2U, 0xA7U);
    for (std::size_t i = 0; i < payload; ++i)
        image[i] = static_cast<std::uint8_t>(i * 197U + (i / 29U) * 67U);
    const std::vector<std::uint8_t> native(image.begin(), image.end());
    repack_in_place(matrix, image, std::span(scratch).subspan(1U, matrix.staging_bytes()), Layout::planes4);
    std::vector<unsigned> seen(payload);
    std::size_t cursor = 0;
    for (std::uint32_t first = 0; first < rows; first += 4U) {
        const auto n = std::min(4U, rows - first);
        const auto scales = cursor + static_cast<std::size_t>(n) * width;
        for (std::uint32_t block = 0; block < width / 32U; ++block) {
            for (std::uint32_t r = 0; r < n; ++r) {
                const auto source = (static_cast<std::size_t>(first + r) * (width / 32U) + block) * 34U;
                const auto slot = static_cast<std::size_t>(block) * n + r;
                const auto raw = Matrix::native_block(source / 34U);
                const auto p = matrix.planes_block(first + r, block);
                require(raw.scale == source && raw.codes == source + 2U, "native reader");
                require(p.codes == cursor + slot * 32U && p.scale == scales + slot * 2U, "planes4 permutation");
                for (unsigned byte = 0; byte < 2U; ++byte) {
                    require(image[p.scale + byte] == native[source + byte], "scale byte");
                    ++seen[p.scale + byte];
                }
                for (unsigned code = 0; code < 32U; ++code) {
                    const auto a = native[raw.codes + code];
                    const auto b = image[p.codes + code];
                    require(a == b, "code byte");
                    require(std::bit_cast<std::uint32_t>(decode(native.data() + raw.scale, a)) ==
                            std::bit_cast<std::uint32_t>(decode(image.data() + p.scale, b)), "decoded value");
                    ++seen[p.codes + code];
                }
            }
        }
        cursor += static_cast<std::size_t>(n) * (width / 32U) * 34U;
    }
    for (const auto count : seen) require(count == 1U, "permutation covers every resident byte once");
    repack_in_place(matrix, image, std::span(scratch).subspan(1U, matrix.staging_bytes()), Layout::native);
    require(std::equal(image.begin(), image.end(), native.begin()), "round-trip bytes");
    require(weights.front() == 0xCDU && weights.back() == 0xCDU &&
            scratch.front() == 0xA7U && scratch.back() == 0xA7U, "guard bytes");
}
} // namespace

int main() try {
    using namespace strix::q8_decode;
    using strix::q8_weight_projection_organization::resolve_decode_layout;
    using strix::q8_weight_projection_organization::validate_decode_layout;
    require(resolve_decode_layout("") == Layout::native && resolve_decode_layout("native") == Layout::native &&
            resolve_decode_layout("planes4") == Layout::planes4, "explicit layout control");
    bool refused = false;
    try { (void)resolve_decode_layout("auto"); } catch (const std::invalid_argument&) { refused = true; }
    require(refused, "unknown layout");
    validate_decode_layout(Layout::native, 0U, false);
    validate_decode_layout(Layout::native, 1U, true);
    validate_decode_layout(Layout::planes4, 1U, true);
    refused = false;
    try { validate_decode_layout(Layout::planes4, 0U, true); } catch (const std::invalid_argument&) { refused = true; }
    require(refused, "planes4 is explicit and requires a labeled tensor");
    refused = false;
    try { validate_decode_layout(Layout::native, 1U, false); } catch (const std::invalid_argument&) { refused = true; }
    require(refused, "labeled tensor needs a resident native copy even with planes4 off");
    refused = false;
    try { (void)Matrix::from_shape(33U, 4U); } catch (const std::invalid_argument&) { refused = true; }
    require(refused, "partial Q8 block");
    std::vector<std::uint8_t> bytes(4U * 34U);
    refused = false;
    try {
        repack_in_place(Matrix::from_shape(32U, 4U), bytes, bytes, Layout::planes4);
    } catch (const std::invalid_argument&) { refused = true; }
    require(refused, "overlapping scratch");
    for (const auto width : {32U, 64U, 96U, 224U, 256U, 288U, 2560U, 8192U})
        for (const auto rows : {1U, 2U, 3U, 4U, 5U, 6U, 7U, 8U, 9U, 17U})
            check_layout(width, rows);
    return 0;
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
