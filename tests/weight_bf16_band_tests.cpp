// Lossless exponent-banded BF16 rows (strix/weight/formats/bf16_exponent_band.hpp) read through the shared row-sweep
// chunk decoder (core/weight_decode.hpp Format::bf16_band128): every weight decodes to its original BF16 halfword,
// host decode and 16-chunk decode alike (FP32 bits equal to the plain BF16 chunk's), for weight-like rows, every 16-bit
// pattern, signed zeros, subnormals, Inf/NaN, and blocks whose exponent span forces the escape table; the image size
// is rows * row_bytes + escapes * 32 and refused shapes stay plain BF16.
#include "core/weight_decode.hpp"
#include "strix/weight/formats/bf16_exponent_band.hpp"

#include <bit>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <random>
#include <vector>

namespace {

namespace wd = strix::core::weight_decode;
namespace band = strix::weight::bf16_band;

int failures = 0;
void expect(bool condition, const char* what) {
    if (!condition) {
        std::fprintf(stderr, "FAIL %s\n", what);
        ++failures;
    }
}

std::uint16_t to_bf16(float v) { return static_cast<std::uint16_t>(std::bit_cast<std::uint32_t>(v) >> 16U); }

// Round trip of a rows x inputs matrix: host decode, band chunk and plain BF16 chunk agree bit for bit.
void check_matrix(const std::vector<std::uint16_t>& w, std::size_t rows, std::size_t inputs, const char* label,
                  std::size_t want_escapes_at_least = 0U) {
    const auto image = band::pack_matrix(w, rows, inputs);
    if (image.bytes.empty()) {
        std::fprintf(stderr, "FAIL %s: refused\n", label);
        ++failures;
        return;
    }
    expect(image.plan.pitch == wd::row_bytes(wd::Format::bf16_band128, inputs), "pitch is the decoder's row_bytes");
    expect(image.bytes.size() == rows * image.plan.pitch + image.plan.escapes * band::kEscapeBytes, "image size");
    expect(image.plan.escapes >= want_escapes_at_least, "escape blocks present");
    std::size_t mismatches = 0;
    for (std::size_t r = 0; r < rows; ++r) {
        const auto* row = image.bytes.data() + r * image.plan.pitch;
        const auto* plain = reinterpret_cast<const std::uint8_t*>(w.data() + r * inputs);
        for (unsigned i = 0; i < inputs; i += 16U) {
            const wd::Chunk<wd::Format::bf16_band128> chunk(row, i);
            const wd::Chunk<wd::Format::bf16> reference(plain, i);
            for (unsigned e = 0; e < 16U; ++e) {
                const auto want = w[r * inputs + i + e];
                const bool host_ok = band::decode(row, i + e) == want;
                const bool chunk_ok =
                    std::bit_cast<std::uint32_t>(chunk.at(e)) == std::bit_cast<std::uint32_t>(reference.at(e)) &&
                    std::bit_cast<std::uint32_t>(chunk.at(e)) == std::uint32_t{want} << 16U;
                if ((!host_ok || !chunk_ok) && mismatches++ < 4U)
                    std::fprintf(stderr, "%s row %zu col %u: want %04x host %04x chunk %08x\n", label, r, i + e,
                                 unsigned{want}, unsigned{band::decode(row, i + e)},
                                 unsigned{std::bit_cast<std::uint32_t>(chunk.at(e))});
            }
        }
    }
    if (mismatches != 0U) ++failures;
    std::printf("check %s rows=%zu K=%zu escapes=%zu bits/weight=%.3f %s\n", label, rows, inputs, image.plan.escapes,
                image.plan.bits_per_weight(), mismatches == 0U ? "PASS" : "FAIL");
}

}  // namespace

int main() {
    std::mt19937 random(20261206U);

    // Weight-like rows: N(0, 0.02) with a few outlier channels and exact zeros.
    {
        const std::size_t rows = 24, inputs = 2304;
        std::normal_distribution<float> normal(0.0F, 0.02F);
        std::vector<std::uint16_t> w(rows * inputs);
        for (std::size_t i = 0; i < w.size(); ++i) {
            float v = normal(random);
            if (i % 997U == 0U) v *= 64.0F;
            if (i % 1531U == 0U) v = 0.0F;
            if (i % 2039U == 0U) v = -0.0F;
            w[i] = to_bf16(v);
        }
        check_matrix(w, rows, inputs, "weight-like", 1U);
    }
    // Narrow blocks only: no escapes, exactly 12.25 bits per weight.
    {
        const std::size_t rows = 8, inputs = 512;
        std::uniform_real_distribution<float> uniform(0.01F, 0.2F);
        std::vector<std::uint16_t> w(rows * inputs);
        for (auto& x : w) x = to_bf16(random() & 1U ? uniform(random) : -uniform(random));
        const auto image = band::pack_matrix(w, rows, inputs);
        expect(image.plan.escapes == 0U, "narrow matrix has no escape");
        expect(image.plan.bits_per_weight() == 12.25, "narrow matrix is 12.25 bits per weight");
        check_matrix(w, rows, inputs, "narrow", 0U);
    }
    // Every 16-bit pattern (signed zeros, subnormals, Inf, NaN payloads): 65536 weights, mostly escape blocks.
    {
        const std::size_t rows = 4, inputs = 16384;
        std::vector<std::uint16_t> w(rows * inputs);
        for (std::size_t i = 0; i < w.size(); ++i) w[i] = static_cast<std::uint16_t>(i);
        check_matrix(w, rows, inputs, "all-patterns", 1U);
        // and shuffled, so escape and banded blocks interleave within superblocks
        for (std::size_t i = w.size() - 1U; i > 0U; --i) std::swap(w[i], w[random() % (i + 1U)]);
        check_matrix(w, rows, inputs, "all-patterns-shuffled", 1U);
    }
    // Span edges: exactly 15 binades stays banded, 16 escapes; an all-Inf/NaN block escapes; base 254 + offset 1.
    {
        const std::size_t rows = 1, inputs = 128;
        std::vector<std::uint16_t> w(inputs, 0x3F80U);  // 1.0
        w[0] = static_cast<std::uint16_t>((127U + 15U) << 7U);  // block 0 span 15
        w[32] = static_cast<std::uint16_t>((127U + 16U) << 7U);  // block 1 span 16
        for (unsigned e = 64; e < 96; ++e) w[e] = static_cast<std::uint16_t>(0x7F80U | (e & 1U ? 0x41U : 0U));  // Inf/NaN
        for (unsigned e = 96; e < 128; ++e) w[e] = static_cast<std::uint16_t>(e & 1U ? 0x7F00U : 0xFF7FU);  // 254 / 254
        w[127] = 0x7F80U;  // +Inf: base 254, offset 1
        const auto image = band::pack_matrix(w, rows, inputs);
        expect(image.plan.escapes == 2U, "span 16 and all-Inf/NaN blocks escape, span 15 does not");
        expect(!image.bytes.empty() && image.bytes[0] != band::kEscape && image.bytes[1] == band::kEscape &&
                   image.bytes[2] == band::kEscape && image.bytes[3] == 254U,
               "block bases");
        check_matrix(w, rows, inputs, "span-edges", 2U);
    }
    // Refusals: K not a multiple of 128, size mismatch.
    {
        std::vector<std::uint16_t> w(3U * 96U, 0x3F80U);
        expect(band::pack_matrix(w, 3U, 96U).bytes.empty(), "K % 128 != 0 refused");
        expect(band::pack_matrix(w, 2U, 96U).bytes.empty(), "size mismatch refused");
        expect(!band::plan(w, 0U, 128U).valid, "zero rows refused");
    }
    std::printf("bf16 band checks %s\n", failures == 0 ? "PASS" : "FAIL");
    return failures == 0 ? 0 : 1;
}
