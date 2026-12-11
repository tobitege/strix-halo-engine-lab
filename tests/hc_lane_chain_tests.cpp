// Shared HC lane chain: the host-callable chain of core/hc_lane_chain.hpp equals, bit for bit, the per-lane serial
// chain the HC launchers write inline (scalar, row-tile, row-split and eight-code-word forms), the coefficient is
// exact for every finite FP16 scale and every 8-bit code, and LaneChainTile gives the launchers' tile byte sizes.

#include "core/hc_geometry.hpp"
#include "core/hc_lane_chain.hpp"

#include <bit>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <vector>

namespace {
namespace hc = strix::core::hc;

int failures = 0;
void check(bool ok, const char* what) {
    if (!ok) {
        std::printf("FAIL %s\n", what);
        ++failures;
    }
}

float half_to_float(std::uint16_t h) {
    const int exponent = (h >> 10) & 31;
    const int mantissa = h & 1023;
    const float sign = (h & 0x8000U) ? -1.0F : 1.0F;
    if (exponent == 0) return sign * std::ldexp(static_cast<float>(mantissa), -24);
    return sign * std::ldexp(static_cast<float>(1024 + mantissa), exponent - 25);
}

std::uint32_t lcg(std::uint32_t& s) { return s = s * 1664525U + 1013904223U; }

// The private chain as the launchers write it: per block, coefficient = scale * float(code), then
// gate += low[block * 32 + k] * coefficient in ascending k.
float private_chain(const std::vector<unsigned char>& row, const float* low, std::uint32_t rank) {
    float gate = 0.0F;
    for (std::uint32_t block = 0; block < rank / 32U; ++block) {
        const unsigned char* weight = row.data() + static_cast<std::uint64_t>(block) * 34U;
        const auto scale_bits = static_cast<unsigned short>(static_cast<unsigned>(weight[0]) | (static_cast<unsigned>(weight[1]) << 8U));
        const float scale = half_to_float(scale_bits);
        for (std::uint32_t k = 0; k < 32U; ++k) {
            const float coefficient = scale * static_cast<float>(static_cast<signed char>(weight[2U + k]));
            gate += low[static_cast<std::uint64_t>(block) * 32U + k] * coefficient;
        }
    }
    return gate;
}

template <bool Unrolled, std::uint32_t Rows>
void shared_chain(const std::vector<unsigned char>& row, const float* const* low, std::uint32_t rank, float* gate) {
    for (std::uint32_t t = 0; t < Rows; ++t) gate[t] = 0.0F;
    for (std::uint32_t block = 0; block < rank / 32U; ++block) {
        const unsigned char* weight = row.data() + static_cast<std::uint64_t>(block) * 34U;
        const float scale = half_to_float(hc::lane_chain_q8_scale_bits(weight));
        hc::lane_chain_block<Unrolled, Rows>(
            scale, [weight](std::uint32_t k) { return static_cast<signed char>(weight[2U + k]); },
            [&](std::uint32_t t, std::uint32_t k) { return low[t][static_cast<std::uint64_t>(block) * 32U + k]; },
            [&](std::uint32_t t) -> float& { return gate[t]; });
    }
}

template <bool Unrolled>
float shared_chain8(const std::vector<unsigned char>& row, const float* low, std::uint32_t rank) {
    float gate = 0.0F;
    for (std::uint32_t block = 0; block < rank / 32U; ++block) {
        const unsigned char* weight = row.data() + static_cast<std::uint64_t>(block) * 34U;
        const float scale = half_to_float(hc::lane_chain_q8_scale_bits(weight));
        hc::lane_chain_block8<Unrolled, 1U>(
            scale,
            [weight](std::uint32_t g) {
                std::uint64_t w = 0;
                for (std::uint32_t l = 0; l < 8U; ++l) w |= static_cast<std::uint64_t>(weight[2U + 8U * g + l]) << (8U * l);
                return w;
            },
            [&](std::uint32_t, std::uint32_t g, std::uint32_t l) { return low[static_cast<std::uint64_t>(block) * 32U + 8U * g + l]; },
            [&](std::uint32_t) -> float& { return gate; });
    }
    return gate;
}

void test_coefficient_exact() {
    std::uint64_t inexact = 0;
    for (std::uint32_t h = 0; h < 65536U; ++h) {
        if (((h >> 10) & 31U) == 31U) continue;  // Inf / NaN scales are not finite blocks
        const float scale = half_to_float(static_cast<std::uint16_t>(h));
        for (int c = -128; c < 128; ++c) {
            const float coefficient = hc::lane_chain_coefficient(scale, static_cast<signed char>(c));
            if (static_cast<double>(coefficient) != static_cast<double>(scale) * static_cast<double>(c)) ++inexact;
        }
    }
    check(inexact == 0U, "coefficient exact for every finite FP16 scale and 8-bit code");
}

void test_chains() {
    std::uint32_t seed = 12345U;
    const std::uint32_t ranks[] = {32U, 64U, 320U};
    for (std::uint32_t rank : ranks) {
        for (int trial = 0; trial < 64; ++trial) {
            constexpr std::uint32_t kRows = 4U;
            std::vector<unsigned char> row(static_cast<std::size_t>(rank / 32U) * 34U);
            for (std::uint32_t block = 0; block < rank / 32U; ++block) {
                // finite scales of mixed magnitude, random codes
                const std::uint32_t h = (lcg(seed) >> 16) & 0x7bffU;
                row[block * 34U] = static_cast<unsigned char>(h & 255U);
                row[block * 34U + 1U] = static_cast<unsigned char>((h >> 8) | ((lcg(seed) >> 31) << 7));
                for (std::uint32_t k = 0; k < 32U; ++k) row[block * 34U + 2U + k] = static_cast<unsigned char>(lcg(seed) >> 24);
            }
            std::vector<float> low(static_cast<std::size_t>(kRows) * rank);
            for (float& v : low) v = static_cast<float>(static_cast<std::int32_t>(lcg(seed))) * 0x1p-31F * 4.0F;
            const float* rows[kRows];
            float reference[kRows];
            for (std::uint32_t t = 0; t < kRows; ++t) {
                rows[t] = low.data() + static_cast<std::size_t>(t) * rank;
                reference[t] = private_chain(row, rows[t], rank);
            }
            float one_plain = 0.0F, one_unrolled = 0.0F, tile_plain[kRows], tile_unrolled[kRows];
            shared_chain<false, 1U>(row, rows, rank, &one_plain);
            shared_chain<true, 1U>(row, rows, rank, &one_unrolled);
            shared_chain<false, kRows>(row, rows, rank, tile_plain);
            shared_chain<true, kRows>(row, rows, rank, tile_unrolled);
            bool same = std::bit_cast<std::uint32_t>(one_plain) == std::bit_cast<std::uint32_t>(reference[0]) &&
                        std::bit_cast<std::uint32_t>(one_unrolled) == std::bit_cast<std::uint32_t>(reference[0]);
            for (std::uint32_t t = 0; t < kRows; ++t)
                same = same && std::bit_cast<std::uint32_t>(tile_plain[t]) == std::bit_cast<std::uint32_t>(reference[t]) &&
                       std::bit_cast<std::uint32_t>(tile_unrolled[t]) == std::bit_cast<std::uint32_t>(reference[t]);
            same = same && std::bit_cast<std::uint32_t>(shared_chain8<false>(row, rows[0], rank)) == std::bit_cast<std::uint32_t>(reference[0]) &&
                   std::bit_cast<std::uint32_t>(shared_chain8<true>(row, rows[0], rank)) == std::bit_cast<std::uint32_t>(reference[0]);
            check(same, "shared chain forms equal the private chain bit for bit");
        }
    }
}

// Window rows of the lane-chain projection (rows_lane_chain_projection_body in src/hip_hyper_mix_launcher.hip): R rows
// advance on one decoded coefficient, row t reads feature f of a 256-feature group as lane f / 8, element f % 8 of the
// lane's two float4 (lane L holds features 8L .. 8L + 7). Every row must equal its own single-row chain bit for bit.
template <std::uint32_t R>
bool window_rows_match(const std::vector<unsigned char>& row, const std::vector<float>& x, std::uint32_t width,
    bool reverse_control) {
    float sum[R] = {};
    for (std::uint32_t group = 0; group < width / 256U; ++group) {
        float lanes[R][32][8];
        for (std::uint32_t t = 0; t < R; ++t)
            for (std::uint32_t lane = 0; lane < 32U; ++lane)
                for (std::uint32_t e = 0; e < 8U; ++e)
                    lanes[t][lane][e] = x[static_cast<std::size_t>(t) * width + group * 256U + lane * 8U + e];
        for (std::uint32_t b = 0; b < 8U; ++b) {
            const unsigned char* weight = row.data() + (static_cast<std::uint64_t>(group) * 8U + b) * 34U;
            const float scale = half_to_float(hc::lane_chain_q8_scale_bits(weight));
            hc::lane_chain_block<true, R>(
                scale, [&](std::uint32_t k) { return static_cast<signed char>(weight[2U + (reverse_control ? 31U - k : k)]); },
                [&](std::uint32_t t, std::uint32_t k) {
                    const std::uint32_t f = b * 32U + (reverse_control ? 31U - k : k);
                    return lanes[t][f / 8U][f % 8U];
                },
                [&](std::uint32_t t) -> float& { return sum[t]; });
        }
    }
    bool same = true;
    for (std::uint32_t t = 0; t < R; ++t)
        same = same && std::bit_cast<std::uint32_t>(sum[t]) ==
                           std::bit_cast<std::uint32_t>(private_chain(row, x.data() + static_cast<std::size_t>(t) * width, width));
    return same;
}

void test_window_rows() {
    std::uint32_t seed = 777U;
    constexpr std::uint32_t width = 8192U;  // Qwen4 HC: hidden 2048 x 4 streams
    std::vector<unsigned char> row(static_cast<std::size_t>(width / 32U) * 34U);
    std::vector<float> x(static_cast<std::size_t>(8U) * width);
    bool control_failed = false;
    for (int trial = 0; trial < 8; ++trial) {
        for (std::uint32_t block = 0; block < width / 32U; ++block) {
            const std::uint32_t h = (lcg(seed) >> 16) & 0x7bffU;
            row[block * 34U] = static_cast<unsigned char>(h & 255U);
            row[block * 34U + 1U] = static_cast<unsigned char>((h >> 8) | ((lcg(seed) >> 31) << 7));
            for (std::uint32_t k = 0; k < 32U; ++k) row[block * 34U + 2U + k] = static_cast<unsigned char>(lcg(seed) >> 24);
        }
        for (float& v : x) v = static_cast<float>(static_cast<std::int32_t>(lcg(seed))) * 0x1p-31F * 4.0F;
        check(window_rows_match<1U>(row, x, width, false) && window_rows_match<2U>(row, x, width, false) &&
                  window_rows_match<3U>(row, x, width, false) && window_rows_match<4U>(row, x, width, false) &&
                  window_rows_match<5U>(row, x, width, false) && window_rows_match<6U>(row, x, width, false) &&
                  window_rows_match<7U>(row, x, width, false) && window_rows_match<8U>(row, x, width, false),
              "window rows lane chain equals the single-row chain bit for bit (R = 1 .. 8)");
        control_failed = control_failed || !window_rows_match<2U>(row, x, width, true);
    }
    check(control_failed, "negative control: a reordered chain differs");
}

// Ring form of the one-row lane chain (lane_chain_q8_lane_ring in src/hip_hyper_mix_launcher.hip): the 32 lanes of a
// wave load the group words of its 8 chain rows by core::hc::LaneChainRing and stage them at LDS word w; chain c reads
// words c * 17 + v back. Every word must be written exactly once, every chain must see its own row's bytes in order,
// and the chain over those bytes must equal the private chain bit for bit (rows past the output count load bytes no
// chain reads back).
bool ring_rows_match(const std::vector<std::vector<unsigned char>>& rows, const std::vector<float>& x, std::uint32_t width,
    std::uint32_t outputs, bool shifted_control) {
    using Geo = hc::LaneChainRing<8U, 32U>;
    float sum[8] = {};
    for (std::uint32_t group = 0; group < width / 256U; ++group) {
        unsigned char lds[Geo::group_words][16] = {};
        int writes[Geo::group_words] = {};
        for (std::uint32_t lane = 0; lane < 32U; ++lane)
            for (std::uint32_t j = 0; j < Geo::words_per_lane; ++j) {
                const std::uint32_t w = Geo::word(lane, j);
                if (w >= Geo::group_words) continue;
                ++writes[w];
                const std::uint32_t r = Geo::row_of(w);
                for (std::uint32_t i = 0; i < 16U; ++i)
                    lds[w][i] = r < outputs ? rows[r][Geo::row_offset(group, w) + i] : static_cast<unsigned char>(0xa5U);
            }
        for (std::uint32_t w = 0; w < Geo::group_words; ++w) check(writes[w] == 1, "ring: every group word is staged once");
        for (std::uint32_t c = 0; c < outputs && c < 8U; ++c) {
            unsigned char bytes[Geo::group_bytes];
            for (std::uint32_t v = 0; v < Geo::words_per_row; ++v)
                for (std::uint32_t i = 0; i < 16U; ++i)
                    bytes[v * 16U + i] = lds[Geo::lds_word(c, shifted_control ? (v + 1U) % Geo::words_per_row : v)][i];
            for (std::uint32_t b = 0; b < 8U; ++b) {
                const unsigned char* weight = bytes + b * 34U;
                const float scale = half_to_float(hc::lane_chain_q8_scale_bits(weight));
                hc::lane_chain_block<true, 1U>(
                    scale, [&](std::uint32_t k) { return static_cast<signed char>(weight[2U + k]); },
                    [&](std::uint32_t, std::uint32_t k) { return x[group * 256U + b * 32U + k]; },
                    [&](std::uint32_t) -> float& { return sum[c]; });
            }
        }
    }
    bool same = true;
    for (std::uint32_t c = 0; c < outputs && c < 8U; ++c)
        same = same && std::bit_cast<std::uint32_t>(sum[c]) == std::bit_cast<std::uint32_t>(private_chain(rows[c], x.data(), width));
    return same;
}

void test_ring() {
    using Geo = hc::LaneChainRing<8U, 32U>;
    static_assert(Geo::group_bytes == 272U && Geo::words_per_row == 17U && Geo::group_words == 136U && Geo::words_per_lane == 5U);
    std::uint32_t seed = 4242U;
    constexpr std::uint32_t width = 8192U;
    std::vector<std::vector<unsigned char>> rows(8U, std::vector<unsigned char>(static_cast<std::size_t>(width / 32U) * 34U));
    std::vector<float> x(width);
    bool control_failed = false;
    for (int trial = 0; trial < 4; ++trial) {
        for (auto& row : rows)
            for (std::uint32_t block = 0; block < width / 32U; ++block) {
                const std::uint32_t h = (lcg(seed) >> 16) & 0x7bffU;
                row[block * 34U] = static_cast<unsigned char>(h & 255U);
                row[block * 34U + 1U] = static_cast<unsigned char>((h >> 8) | ((lcg(seed) >> 31) << 7));
                for (std::uint32_t k = 0; k < 32U; ++k) row[block * 34U + 2U + k] = static_cast<unsigned char>(lcg(seed) >> 24);
            }
        for (float& v : x) v = static_cast<float>(static_cast<std::int32_t>(lcg(seed))) * 0x1p-31F * 4.0F;
        check(ring_rows_match(rows, x, width, 8U, false) && ring_rows_match(rows, x, width, 4U, false) &&
                  ring_rows_match(rows, x, width, 1U, false),
              "ring-staged chains equal the private chain bit for bit (8, 4 and 1 live rows)");
        control_failed = control_failed || !ring_rows_match(rows, x, width, 8U, true);
    }
    check(control_failed, "negative control: a shifted LDS read-back differs");
}

// Slot schedule of lane_chain_q8_lane_ring (device order): prologue issues weights and features of groups 0 .. depth-1
// into their slots; per slot S of a turn: store the slot's weights to LDS, issue the weights of group + depth, run the
// chain on the staged words and the slot's features, then issue the features of group + depth. Every group must be
// consumed once, in ascending order, with its own weight words and its own features. Negative control: refilling the
// features before the chain (no copy) hands the chain the features of group + depth.
bool ring_schedule_ok(std::uint32_t width, bool refill_x_first) {
    using Geo = hc::LaneChainRing<8U, 32U>;
    constexpr std::uint32_t D = Geo::depth;
    const std::uint32_t groups = width / Geo::group_features;
    const auto clamp = [&](std::uint32_t g) { return g < groups ? g : groups - 1U; };
    std::uint32_t pending[D], xs[D], staged[D];
    for (std::uint32_t s = 0; s < D; ++s) pending[s] = xs[s] = clamp(s);
    std::uint32_t consumed = 0;
    bool ok = true;
    for (std::uint32_t first = 0; first < groups; first += D)
        for (std::uint32_t s = 0; s < D; ++s) {
            const std::uint32_t g = first + s;
            staged[s] = pending[s];
            pending[s] = clamp(g + D);
            if (refill_x_first) xs[s] = clamp(g + D);
            ok = ok && Geo::slot(g) == s && staged[s] == g && xs[s] == g && g == consumed;
            ++consumed;
            if (!refill_x_first) xs[s] = clamp(g + D);
        }
    return ok && consumed == groups;
}

void test_ring_schedule() {
    using Geo = hc::LaneChainRing<8U, 32U>;
    static_assert(Geo::depth == 2U && Geo::admits(8192U) && Geo::admits(512U) && !Geo::admits(8192U + 256U));
    for (std::uint32_t width = 512U; width <= 16384U; width += 512U) {
        check(Geo::admits(width), "ring admits whole turns");
        check(ring_schedule_ok(width, false), "ring schedule: every group once, ascending, own words and features");
    }
    check(!ring_schedule_ok(8192U, true), "negative control: features refilled before the chain are the wrong group");
}

void test_tile() {
    static_assert(hc::LaneChainTile<false>::row_bytes(320U) == 340U && hc::LaneChainTile<false>::tile_bytes(320U) == 10880U);
    static_assert(hc::LaneChainTile<true>::row_bytes(320U) == 260U && hc::LaneChainTile<true>::tile_bytes(320U) == 8320U);
    for (std::uint32_t rank = 32U; rank <= 4096U; rank += 32U) {
        check(hc::LaneChainTile<false>::tile_bytes(rank) == 32U * hc::LaneChainTile<false>::row_bytes(rank), "Q8 tile is 32 rows");
        check(hc::LaneChainTile<true>::tile_bytes(rank) == 32U * hc::LaneChainTile<true>::row_bytes(rank), "Q6P32 tile is 32 rows");
        check(hc::LaneChainTile<false>::tile_bytes(rank) % 16U == 0U && hc::LaneChainTile<true>::tile_bytes(rank) % 16U == 0U,
              "tiles are 16-byte multiples");
    }
    const unsigned char bytes[2] = {0x34U, 0x3cU};
    check(hc::lane_chain_q8_scale_bits(bytes) == 0x3c34U, "scale bits are little endian");
}

// Loads-ahead geometries (k-c1qwen): the HC norm's ahead leaves visit a thread's features in the feature loop's
// order, and the HC output's low registers give the chain the incumbent's input index for every block and code.
void test_ahead_geometry() {
    using Norm = hc::NormAhead<8U, 256U>;
    for (std::uint32_t hidden = 1U; hidden <= 2048U; ++hidden) {
        check(Norm::admits(hidden), "norm ahead admits hidden <= 2048");
        for (std::uint32_t lane = 0; lane < 256U; ++lane) {
            std::vector<std::uint32_t> loop, ahead;
            for (std::uint32_t feature = lane; feature < hidden; feature += 256U) loop.push_back(feature);
            for (std::uint32_t k = 0; k < Norm::count; ++k)
                if (Norm::feature(lane, k) < hidden) ahead.push_back(Norm::feature(lane, k));
            if (loop != ahead) { check(false, "norm ahead leaves follow the feature loop"); return; }
        }
    }
    check(!Norm::admits(2049U), "norm ahead declines hidden > 2048");
    using Low = hc::OutputLowRegs<8U>;
    for (std::uint32_t rank = 32U; rank <= 256U; rank += 32U) {
        check(Low::admits(rank), "low registers admit rank <= 256");
        for (std::uint32_t block = 0; block < rank / 32U; ++block)
            for (std::uint32_t k = 0; k < 32U; ++k)  // readlane(register block, k) = what lane k loaded
                check(Low::loaded(k, block) == block * 32U + k && Low::loaded(k, block) < rank, "readlane input is low[32 b + k]");
    }
    check(!Low::admits(288U) && !Low::admits(48U), "low registers decline rank > 256 or rank % 32 != 0");
}

}  // namespace

int main() {
    test_coefficient_exact();
    test_chains();
    test_window_rows();
    test_ring();
    test_ring_schedule();
    test_tile();
    test_ahead_geometry();
    if (failures != 0) return 1;
    std::printf("hc lane chain tests: PASS\n");
    return 0;
}
