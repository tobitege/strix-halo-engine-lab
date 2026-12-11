// Quantizing MXFP8 gate-up epilogue (grouped_mxfp8.cuh store_quantized_gate) on the host: the lane / fragment / row maps of
// grouped_mxfp8_layout.hpp (gate_quantize_*, acc_row, acc_output, live_blocks) and expert_small_m::paired_gate_channel drive an
// emulation of the epilogue (per-lane registers, xor 4 / 8 / 16 reductions, guarded stores). A separate oracle quantizes each
// 32-channel block the way the standalone row quantizer does (one value per lane, amax of the block, NaN block -> 255), with
// its own exponent rule (frexp, not the bit form of act_block_exponent). Codes and UE8M0 scales must match bitwise, every
// (row, channel) and (row, block) is stored exactly once, rows past the tile's live rows are never stored, and only a
// 64-output tile is admitted (gate_quantize_tile).

#include "cuda/core/arch/sm120/grouped_mxfp8_layout.hpp"
#include "moe_core/expert_small_m.hpp"

#include <bit>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <random>
#include <vector>

namespace mx8 = strix::cuda::core::grouped_mxfp8::sm120;
namespace small = strix::moe_core::expert_small_m;

namespace {

int failures = 0;
long long cases = 0;

void check(bool ok, const char* what, unsigned a = 0U, unsigned b = 0U, unsigned c = 0U) {
    ++cases;
    if (ok) return;
    if (++failures <= 20) std::printf("FAIL %s (%u, %u, %u)\n", what, a, b, c);
}

float bits_float(std::uint32_t u) {
    float f;
    std::memcpy(&f, &u, sizeof f);
    return f;
}

// E4M3 (bias 7, no infinity, 0x7F NaN) round to nearest even, saturating to +-448: nearest table value, ties to the even
// code. This stands in for cvt.rn.satfinite.e4m3x2.f32, which both device paths share.
std::uint8_t e4m3_rn_satfinite(float v) {
    if (std::isnan(v)) return 0x7FU;
    const std::uint8_t sign = std::signbit(v) ? 0x80U : 0x00U;
    const double a = std::fabs(static_cast<double>(v));
    std::uint8_t best = 0U;
    double best_err = std::numeric_limits<double>::infinity();
    for (unsigned code = 0U; code <= 0x7EU; ++code) {
        const unsigned e = code >> 3U, m = code & 7U;
        const double value = e == 0U ? std::ldexp(m / 8.0, -6) : std::ldexp(1.0 + m / 8.0, static_cast<int>(e) - 7);
        const double err = std::fabs(value - a);
        if (err < best_err || (err == best_err && (code & 1U) == 0U)) {
            best = static_cast<std::uint8_t>(code);
            best_err = err;
        }
    }
    return static_cast<std::uint8_t>(sign | best);
}

// Oracle exponent: raw = amax / 448 as one FP32 product, rounded up to a power of two 2^(e - 127); 0 at or below 2^-127,
// 254 at most (infinity included), 255 for NaN.
std::uint8_t oracle_exponent(float amax) {
    const float raw = amax * (1.0F / 448.0F);
    if (std::isnan(raw)) return 255U;
    if (raw <= std::ldexp(1.0F, -127)) return 0U;
    if (std::isinf(raw)) return 254U;
    int q = 0;
    const float m = std::frexp(raw, &q);  // raw = m 2^q, m in [0.5, 1)
    const int e = (m == 0.5F ? q - 1 : q) + 127;
    return static_cast<std::uint8_t>(e < 254 ? e : 254);
}

float oracle_inverse(std::uint8_t e) { return e == 255U ? 0.0F : std::ldexp(1.0F, 127 - static_cast<int>(e)); }

// The standalone quantizer's view of one (row, block): 32 values in channel order.
void oracle_block(const float* x, std::uint8_t* codes, std::uint8_t& scale) {
    float amax = 0.0F;
    bool nan = false;
    for (unsigned i = 0U; i < mx8::kBlock; ++i) {
        nan = nan || std::isnan(x[i]);
        if (!std::isnan(x[i])) amax = std::fmax(amax, std::fabs(x[i]));
    }
    scale = oracle_exponent(nan ? std::numeric_limits<float>::quiet_NaN() : amax);
    const float inverse = oracle_inverse(scale);
    for (unsigned i = 0U; i < mx8::kBlock; ++i) codes[i] = e4m3_rn_satfinite(x[i] * inverse);
}

float bf16_value(std::mt19937& rng, unsigned kind) {
    std::uniform_int_distribution<unsigned> bits(0U, 0xFFFFU);
    std::normal_distribution<float> normal(0.0F, 1.0F);
    switch (kind) {
    case 0U: {  // a BF16 bit pattern (the activation is stored as BF16), finite
        float v;
        do v = bits_float(bits(rng) << 16U); while (!std::isfinite(v));
        return v;
    }
    case 1U: return bits_float((std::bit_cast<std::uint32_t>(normal(rng)) >> 16U) << 16U);
    case 2U: return 0.0F;
    case 3U: return -0.0F;
    case 4U: return bits_float(0x00010000U);  // smallest BF16 subnormal
    case 5U: return std::numeric_limits<float>::infinity();
    case 6U: return -std::numeric_limits<float>::infinity();
    case 7U: return bits_float(0x7FC00000U);
    case 8U: return bits_float(0x43E00000U);  // 448
    default: return bits_float(0x7F7F0000U);  // largest finite BF16
    }
}

// Activation of row r, channel c (block-local channels of tile x are 32 x + c).
struct Plane {
    unsigned rows{}, width{};
    std::vector<float> v;
    float at(unsigned r, unsigned c) const { return v[std::size_t{r} * width + c]; }
};

Plane make_plane(unsigned rows, unsigned width, unsigned regime, std::mt19937& rng) {
    Plane p{rows, width, std::vector<float>(std::size_t{rows} * width)};
    std::uniform_int_distribution<unsigned> kind(0U, 9U), rare(0U, 63U);
    for (auto& x : p.v) {
        switch (regime) {
        case 0U: x = bf16_value(rng, 1U); break;                                   // normal values
        case 1U: x = bf16_value(rng, 0U); break;                                   // any finite BF16
        case 2U: x = bf16_value(rng, rare(rng) == 0U ? kind(rng) : 1U); break;      // rare specials
        default: x = bf16_value(rng, kind(rng) < 5U ? 2U + kind(rng) % 3U : 1U);    // zero / tiny heavy
        }
    }
    return p;
}

template <class P>
void tile_case(unsigned rows, unsigned tile_x, unsigned intermediate, const Plane& act) {
    using Q = mx8::Policy<P>;
    using L = typename Q::Layout;
    static_assert(Q::kBN == mx8::kGateQuantizeOutputs && L::column_fragments == 4U);
    constexpr unsigned kWarps = L::threads / 32U;
    const unsigned width = intermediate;
    const unsigned first_col = tile_x * mx8::kGateQuantizeOutputs / 2U;
    std::vector<std::uint8_t> codes(std::size_t{Q::kBM} * width, 0xA5U), scales(std::size_t{Q::kBM} * (width / 32U), 0xA5U);
    std::vector<unsigned> code_hits(codes.size(), 0U), scale_hits(scales.size(), 0U);

    for (unsigned warp = 0U; warp < kWarps; ++warp) {
        const unsigned live = mx8::live_blocks<P>(warp, rows);
        for (unsigned nt = 0U; nt < L::row_fragments; ++nt) {
            if (nt >= live) continue;
            for (unsigned z = 0U; z < 2U; ++z) {
                float values[32][2][2];
                float amax[32];
                unsigned nan[32];
                for (unsigned lane = 0U; lane < 32U; ++lane) {
                    amax[lane] = 0.0F;
                    nan[lane] = 0U;
                    const unsigned row = mx8::acc_row<P>(warp, nt, lane, z);
                    for (unsigned mt = 0U; mt < 2U; ++mt) {
                        for (unsigned half = 0U; half < 2U; ++half) {
                            const unsigned j = mx8::gate_quantize_accumulator(z, half);
                            const unsigned c = mx8::gate_quantize_channel(mt, half, lane);
                            // The accumulators the device pairs are gate (mt) and up (mt + 2) of the same channel, same row.
                            const unsigned gate_out = mx8::acc_output<P>(warp, mt, lane, j);
                            const unsigned up_out = mx8::acc_output<P>(warp, mt + 2U, lane, j);
                            const unsigned logical = tile_x * mx8::kGateQuantizeOutputs;
                            check(small::paired_gate_channel(logical + gate_out, intermediate) == first_col + c,
                                  "gate weight row", warp, lane, c);
                            check(small::paired_gate_channel(logical + up_out, intermediate) == intermediate + first_col + c,
                                  "up weight row", warp, lane, c);
                            check(mx8::acc_row<P>(warp, nt, lane, j) == row, "accumulator row", warp, lane, j);
                            const float value = row < Q::kBM ? act.at(row, first_col + c) : 0.0F;
                            values[lane][mt][half] = value;
                            amax[lane] = std::fmax(amax[lane], std::fabs(value));  // fmaxf drops NaN, as on the device
                            nan[lane] |= value != value ? 1U : 0U;
                        }
                    }
                }
                for (unsigned delta = 4U; delta <= 16U; delta *= 2U) {
                    float a2[32];
                    unsigned n2[32];
                    for (unsigned lane = 0U; lane < 32U; ++lane) {
                        a2[lane] = std::fmax(amax[lane], amax[lane ^ delta]);
                        n2[lane] = nan[lane] | nan[lane ^ delta];
                    }
                    std::memcpy(amax, a2, sizeof amax);
                    std::memcpy(nan, n2, sizeof nan);
                }
                for (unsigned lane = 0U; lane < 32U; ++lane) {
                    const unsigned row = mx8::acc_row<P>(warp, nt, lane, z);
                    // The reduction group (lane xor 4 / 8 / 16) shares one row.
                    for (unsigned d = 4U; d < 32U; d += 4U)
                        check(mx8::acc_row<P>(warp, nt, lane ^ d, z) == row, "reduction group row", warp, lane, d);
                    if (row >= rows) continue;
                    const auto scale = mx8::act_block_exponent(nan[lane] ? bits_float(0x7FC00000U) : amax[lane]);
                    const float inverse = mx8::act_block_inverse(scale);
                    for (unsigned mt = 0U; mt < 2U; ++mt) {
                        for (unsigned half = 0U; half < 2U; ++half) {
                            const std::size_t at = std::size_t{row} * width + first_col + mx8::gate_quantize_channel(mt, half, lane);
                            codes[at] = e4m3_rn_satfinite(values[lane][mt][half] * inverse);
                            ++code_hits[at];
                        }
                    }
                    if (mx8::gate_quantize_scale_lane(lane)) {
                        const std::size_t at = std::size_t{row} * (width / 32U) + first_col / 32U;
                        scales[at] = scale;
                        ++scale_hits[at];
                    }
                }
            }
        }
    }

    for (unsigned row = 0U; row < Q::kBM; ++row) {
        const bool stored = row < rows;
        std::uint8_t want[32], want_scale = 0U;
        float x[32];
        for (unsigned c = 0U; c < 32U; ++c) x[c] = act.at(row, first_col + c);
        oracle_block(x, want, want_scale);
        const std::size_t s = std::size_t{row} * (width / 32U) + first_col / 32U;
        check(scale_hits[s] == (stored ? 1U : 0U), "scale stored once per live row", rows, row, tile_x);
        if (stored) check(scales[s] == want_scale, "UE8M0 scale vs oracle", rows, row, want_scale);
        for (unsigned c = 0U; c < 32U; ++c) {
            const std::size_t at = std::size_t{row} * width + first_col + c;
            check(code_hits[at] == (stored ? 1U : 0U), "code stored once per live row", rows, row, c);
            if (stored) check(codes[at] == want[c], "E4M3 code vs oracle", row, c, codes[at]);
        }
    }
    // Columns outside the tile's block are never touched.
    for (unsigned row = 0U; row < Q::kBM; ++row)
        for (unsigned c = 0U; c < width; ++c)
            if (c / 32U != first_col / 32U)
                check(code_hits[std::size_t{row} * width + c] == 0U, "no store outside the block", row, c, tile_x);
}

template <class P>
void policy_cases(std::mt19937& rng) {
    constexpr unsigned kIntermediate = 128U;  // four 64-output tiles (gate | up pairs), four MX blocks per row
    for (unsigned regime = 0U; regime < 4U; ++regime) {
        const Plane act = make_plane(P::kBM, kIntermediate, regime, rng);
        for (unsigned rows = 1U; rows <= P::kBM; rows += (rows < 18U ? 1U : 7U))
            for (unsigned x = 0U; x < kIntermediate / 32U; ++x) tile_case<P>(rows, x, kIntermediate, act);
        tile_case<P>(P::kBM, kIntermediate / 32U - 1U, kIntermediate, act);
    }
}

void exponent_rule() {
    // The bit rule (act_block_exponent / act_block_inverse) against the frexp oracle on every BF16 magnitude and the
    // FP32 neighbours of the boundaries.
    for (std::uint32_t hi = 0U; hi <= 0x7F80U; ++hi) {
        const float amax = bits_float(hi << 16U);
        check(mx8::act_block_exponent(amax) == oracle_exponent(amax), "exponent rule (BF16 amax)", hi);
    }
    for (const std::uint32_t u : {0x00000000U, 0x00000001U, 0x3EFFFFFFU, 0x3F000000U, 0x43DFFFFFU, 0x43E00000U,
                                  0x43E00001U, 0x7F7FFFFFU, 0x7F800000U, 0x7FC00000U})
        check(mx8::act_block_exponent(bits_float(u)) == oracle_exponent(bits_float(u)), "exponent rule (edge)", u);
    for (unsigned e = 0U; e <= 255U; ++e) {
        const auto ue = static_cast<std::uint8_t>(e);
        check(std::bit_cast<std::uint32_t>(mx8::act_block_inverse(ue)) == std::bit_cast<std::uint32_t>(oracle_inverse(ue)),
              "inverse rule", e);
    }
}

void admission() {
    // A tile owns a whole MX block only at 64 outputs; the 32-output narrow tile keeps the split activation + quantizer.
    for (unsigned tile = 1U; tile <= 128U; ++tile) {
        for (const unsigned k : {256U, 1152U, 1153U, 2304U}) {
            const auto t = mx8::select_small_m_tile(tile, k);
            check(mx8::gate_quantize_tile(t) == (t.outputs == 64U), "admission follows the tile width", tile, k);
            if (tile <= 16U) check(mx8::gate_quantize_tile(t) == (k > mx8::w4::kSmallMNarrowK), "narrow K below 17 rows", tile, k);
            else check(mx8::gate_quantize_tile(t), "64-output tile from 17 rows", tile, k);
        }
    }
    check(mx8::kGateQuantizeOutputs == 2U * mx8::kBlock, "64 outputs = gate + up of one block");
    for (unsigned lane = 0U; lane < 32U; ++lane)
        check(mx8::gate_quantize_scale_lane(lane) == (lane / 4U == 0U), "scale lane is channel group 0", lane);
}

}  // namespace

int main() {
    std::mt19937 rng(20261206U);
    exponent_rule();
    admission();
    policy_cases<mx8::SmallM16N64>(rng);
    policy_cases<mx8::SmallM64N64>(rng);
    policy_cases<mx8::SmallM128N64>(rng);
    std::printf("%s grouped MXFP8 gate quantize: %lld cases, %d failures\n", failures ? "FAIL" : "PASS", cases, failures);
    return failures ? 1 : 0;
}
