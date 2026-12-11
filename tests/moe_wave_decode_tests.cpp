// Loads-ahead trait of the moe-wave-rows kernels (src/moe_core/hip_moe_wave_rows.inc): the raw-word decoders give the
// byte decoders' integers. (1) Q4_K / Q5_K group factors from (b0, b1, b2) == k_group_factors on the 12 scale bytes,
// exhaustively over every byte triple and group. (2) Q5_1 code of every position from the lane's 8-byte code word and
// the 32-bit qh word == the byte-wise q51_wave_chunk / load_weight<q5_1> code, over random blocks and every lane.
// (3) The lane payload addresses: the lane's 8 code bytes start at qs + (8 lane) % 16 and cover positions
// first .. first + 7 with first = (8 lane) % 32.
#include "moe_core/wave_raw_decode.hpp"

#include <array>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>

namespace {

int failures = 0;

void expect(bool condition, const char* what, std::uint32_t a, std::uint32_t b) {
    if (condition) return;
    if (++failures <= 10) std::printf("FAIL %s (%u, %u)\n", what, a, b);
}

// GGML get_scale_min_k4 / k_group_factors (src/hip_moe_experts_launcher.hip) on the 12-byte scales array.
void reference_group_factors(const std::uint8_t* packed, std::uint32_t group, std::uint32_t& scale, std::uint32_t& minimum) {
    if (group < 4U) {
        scale = packed[group] & 63U;
        minimum = packed[group + 4U] & 63U;
    } else {
        scale = (packed[group + 4U] & 15U) | ((static_cast<std::uint32_t>(packed[group - 4U]) >> 6U) << 4U);
        minimum = (static_cast<std::uint32_t>(packed[group + 4U]) >> 4U) | ((static_cast<std::uint32_t>(packed[group]) >> 6U) << 4U);
    }
}

void test_group_factors() {
    std::array<std::uint8_t, 12> packed{};
    for (std::uint32_t group = 0; group < 8U; ++group) {
        const auto g4 = group & 3U;
        for (std::uint32_t b0 = 0; b0 < 256U; ++b0)
            for (std::uint32_t b1 = 0; b1 < 256U; ++b1)
                for (std::uint32_t b2 = 0; b2 < 256U; ++b2) {
                    packed.fill(0xA5U);  // bytes outside the triple must not matter
                    packed[g4] = static_cast<std::uint8_t>(b0);
                    packed[g4 + 4U] = static_cast<std::uint8_t>(b1);
                    packed[g4 + 8U] = static_cast<std::uint8_t>(b2);
                    std::uint32_t rs = 0, rm = 0, s = 0, m = 0;
                    reference_group_factors(packed.data(), group, rs, rm);
                    strix::moe_core::wave_raw::kquant_group_factors(b0, b1, b2, group, s, m);
                    expect(rs == s && rm == m, "kquant group factors", group, b0 * 65536U + b1 * 256U + b2);
                }
    }
}

struct Q51 {
    std::uint8_t qh[4];
    std::uint8_t qs[16];
};

// q51_wave_chunk's per-position code (byte-wise).
std::uint32_t reference_q51_code(const Q51& block, std::uint32_t position) {
    const auto byte = block.qs[position % 16U];
    const auto low = position < 16U ? byte & 15U : static_cast<std::uint32_t>(byte) >> 4U;
    const auto high = (static_cast<std::uint32_t>(block.qh[position / 8U]) >> (position % 8U)) & 1U;
    return low | (high << 4U);
}

void test_q51_codes() {
    std::mt19937 rng(20261207U);
    for (int trial = 0; trial < 20000; ++trial) {
        Q51 block{};
        for (auto& b : block.qh) b = static_cast<std::uint8_t>(rng());
        for (auto& b : block.qs) b = static_cast<std::uint8_t>(rng());
        std::uint32_t qh = 0;
        std::memcpy(&qh, block.qh, 4);  // little-endian word, as the device load
        for (std::uint32_t lane = 0; lane < 32U; ++lane) {
            const auto first = (8U * lane) % 32U;
            std::uint64_t codes = 0;
            std::memcpy(&codes, block.qs + (8U * lane) % 16U, 8);
            for (std::uint32_t j = 0; j < 8U; ++j)
                expect(strix::moe_core::wave_raw::q51_code(codes, qh, first, j) == reference_q51_code(block, first + j),
                    "q51 code", lane, j);
        }
    }
}

void test_lane_payload_map() {
    for (std::uint32_t lane = 0; lane < 32U; ++lane) {
        const auto first = (8U * lane) % 32U;
        const auto code_offset = (8U * lane) % 16U;
        for (std::uint32_t j = 0; j < 8U; ++j) expect(code_offset + j == (first + j) % 16U, "q51 code byte", lane, j);
        // Q4_K: lane's group (lane / 4) and its 8 codes at qs + (group / 2) * 32 + (8 lane) % 32 stay inside the
        // 32-byte code run of the group pair, so the 8-byte load never crosses a group boundary.
        const auto group = lane / 4U;
        const auto q4_offset = (group / 2U) * 32U + (8U * lane) % 32U;
        expect(q4_offset % 32U + 8U <= 32U && q4_offset + 8U <= 128U, "q4_k code run", lane, q4_offset);
    }
}

}  // namespace

int main() {
    test_group_factors();
    test_q51_codes();
    test_lane_payload_map();
    if (failures != 0) {
        std::printf("moe_wave_decode_tests: %d failures\n", failures);
        return 1;
    }
    std::printf("moe_wave_decode_tests: PASS\n");
    return 0;
}
