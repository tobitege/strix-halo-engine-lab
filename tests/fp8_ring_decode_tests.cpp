// Host invariants of the TURBO plain decode attention levers:
//   - kv_grouped_rows::contiguous_ring_pages: a contiguous per-visit ring as one affine page run (every row address is
//     ring base + slot x row bytes, no directory entry is needed, the compact rows fit the BF16 ring);
//   - the E4M3 group-32 rows (kv-e4m3-e8m0-g32-pow2-v1): the host pack of the shared row codec (the math of the device
//     pack the glue store calls, kv_pack::pack_head) decoded by read_piece (the reader of the paged flash and of the
//     WMMA row head) is bit for bit bf16(e4m3(code) x e8m0(scale)), within the format's rounding of the BF16 source;
//   - one decode row of attention over that 8-bit KV against the same attention over the BF16 KV, within tolerance;
//   - step_key_splits (attn.hip.decode-step-splits@1): fill 0 is the incumbent rule, a fill covers every key tile of
//     the flash share rule exactly once.
#include "attn_core/prepared_bf16_lanes_plan.hpp"
#include "strix/attn/kv_grouped_rows.hpp"
#include "strix/session/kv_row_codec.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <random>
#include <span>
#include <vector>

namespace dense = strix::attn_core::dense;
namespace grouped = strix::attn::kv_grouped_rows;
namespace codec = strix::kv::row_codec;
namespace sf = strix::weight::scalar_float;
using strix::kv::Form;

namespace {

int failures = 0;

void check(bool ok, const char* what, double a = 0.0, double b = 0.0) {
    if (!ok) {
        if (failures < 20) std::printf("FAIL %s (%g %g)\n", what, a, b);
        ++failures;
    }
}

struct Piece {
    std::uint32_t w[4];
};

constexpr unsigned kHeads = 8U, kDim = 128U, kGroup = 3U, kWindow = 1024U;
constexpr grouped::Row<Form::e4m3_e8m0_g32> kLayout{kHeads, kDim};

void ring_pages() {
    static_assert(kLayout.bytes() == 1056U, "8 heads x (128 codes + 4 scales)");
    for (const unsigned slots : {1024U, 1031U, 6611U}) {
        std::vector<std::uint16_t> planes(std::size_t{2U} * slots * kHeads * kDim);
        auto* keys = planes.data();
        auto* values = planes.data() + std::size_t{slots} * kHeads * kDim;
        const auto pages = grouped::contiguous_ring_pages(keys, values, slots, kLayout.bytes());
        check(bool(pages) && pages.block_rows == grouped::page_rows, "ring pages bound", slots);
        const auto* k = reinterpret_cast<const std::uint8_t*>(keys);
        const auto* v = reinterpret_cast<const std::uint8_t*>(values);
        for (unsigned slot = 0U; slot < slots; ++slot) {
            const unsigned page = slot / grouped::page_rows;
            check(page < pages.affine.blocks, "every page is in the affine run (no directory read)", slot);
            check(pages.row(slot, false, kLayout.bytes()) == k + std::size_t{slot} * kLayout.bytes(), "key row", slot);
            check(pages.row(slot, true, kLayout.bytes()) == v + std::size_t{slot} * kLayout.bytes(), "value row", slot);
        }
        check(std::size_t{slots} * kLayout.bytes() <= std::size_t{slots} * kHeads * kDim * 2U,
              "compact rows fit the BF16 ring", slots);
        // The glue's write lane and the flash's ring slot agree on a wrapped sliding ring.
        const grouped::Lane lane{pages, slots + 5U};
        check(lane.write(slots, true, kLayout.bytes()) == v + std::size_t{5U} * kLayout.bytes(), "wrapped write row");
        check(!grouped::contiguous_ring_pages(values, keys, slots, kLayout.bytes()), "V before K is refused");
        check(!grouped::contiguous_ring_pages(nullptr, values, slots, kLayout.bytes()), "null K is refused");
    }
}

std::uint16_t bf16(float x) { return sf::bf16_encode(x); }
float value(std::uint16_t bits) { return sf::u2f(std::uint32_t{bits} << 16U); }

// One token row of the ring: every head packed by the shared codec into the Row layout (codes, then scales).
void pack_row(std::span<const std::uint16_t> source, std::uint8_t* row) {
    for (unsigned h = 0U; h < kHeads; ++h)
        codec::detail::pack_head<Form::e4m3_e8m0_g32, true>(source.subspan(std::size_t{h} * kDim, kDim),
                                                            kLayout.codes(row, h), kLayout.scales(row, h), nullptr);
}

// The decoded row (what read_piece hands the flash stage and the WMMA head), checked against the format definition.
std::vector<float> decode_row(const std::uint8_t* row, std::span<const std::uint16_t> source) {
    std::vector<float> out(std::size_t{kHeads} * kDim);
    for (unsigned h = 0U; h < kHeads; ++h) {
        float group_max[kDim / 32U] = {};
        for (unsigned c = 0U; c < kDim; ++c)
            group_max[c / 32U] = std::fmax(group_max[c / 32U], std::fabs(value(source[h * kDim + c])));
        for (unsigned c = 0U; c < kDim; c += 8U) {
            const auto piece = grouped::read_piece<Piece>(kLayout, row, h, c);
            for (unsigned i = 0U; i < 8U; ++i) {
                const auto bits = static_cast<std::uint16_t>(piece.w[i / 2U] >> (16U * (i % 2U)));
                const auto code = kLayout.codes(row, h)[c + i];
                const auto scale = kLayout.scales(row, h)[(c + i) / 32U];
                check(bits == sf::bf16_encode(sf::e4m3(code) * sf::e8m0(scale)), "read_piece = bf16(e4m3 x e8m0)",
                      c + i, h);
                const float x = value(source[h * kDim + c + i]), y = value(bits);
                // E4M3: 3 mantissa bits (half-ulp 2^-4 relative) above the group's subnormal floor, then BF16 rounding.
                const float bound = 0.0703125F * std::fabs(x) + group_max[(c + i) / 32U] * 0.00390625F;
                check(std::fabs(y - x) <= bound, "decoded value within the E4M3 group-32 rounding", x, y);
                out[std::size_t{h} * kDim + c + i] = y;
            }
        }
    }
    return out;
}

void fp8_rows_and_attention() {
    std::mt19937 rng(20261206U);
    // Box-Muller over the raw mt19937 words: std::normal_distribution is implementation-defined, so the same seed
    // would give each standard library a different sample (and a different tolerance margin).
    const auto normal = [](std::mt19937& r) {
        const double u1 = (double(r()) + 1.0) / 4294967297.0, u2 = double(r()) / 4294967296.0;
        return float(std::sqrt(-2.0 * std::log(u1)) * std::cos(6.283185307179586 * u2));
    };
    constexpr unsigned keys = kWindow, width = kHeads * kDim;
    std::vector<std::uint16_t> k(std::size_t{keys} * width), v(k.size());
    for (std::size_t i = 0; i < k.size(); ++i) {
        const unsigned channel = static_cast<unsigned>(i % kDim);
        // Outlier channels in K (the case per-token 4-bit keys lose); V near unit scale.
        k[i] = bf16(normal(rng) * (channel % 37U == 3U ? 4.0F : 1.0F));
        v[i] = bf16(normal(rng));
    }
    std::vector<std::uint8_t> kr(std::size_t{keys} * kLayout.bytes()), vr(kr.size());
    std::vector<float> kd(k.size()), vd(v.size());
    for (unsigned t = 0U; t < keys; ++t) {
        const auto ks = std::span<const std::uint16_t>(k).subspan(std::size_t{t} * width, width);
        const auto vs = std::span<const std::uint16_t>(v).subspan(std::size_t{t} * width, width);
        pack_row(ks, kr.data() + std::size_t{t} * kLayout.bytes());
        pack_row(vs, vr.data() + std::size_t{t} * kLayout.bytes());
        const auto kt = decode_row(kr.data() + std::size_t{t} * kLayout.bytes(), ks);
        const auto vt = decode_row(vr.data() + std::size_t{t} * kLayout.bytes(), vs);
        std::copy(kt.begin(), kt.end(), kd.begin() + std::ptrdiff_t(std::size_t{t} * width));
        std::copy(vt.begin(), vt.end(), vd.begin() + std::ptrdiff_t(std::size_t{t} * width));
    }
    // One decode row: 24 query heads (3 per KV head) over the 1024-key window, BF16 operands vs E4M3-decoded operands.
    const float scale = 1.0F / std::sqrt(float(kDim));
    double worst = 0.0, cos_min = 1.0, err_sq = 0.0, ref_sq = 0.0;
    for (unsigned kvh = 0U; kvh < kHeads; ++kvh) {
        for (unsigned g = 0U; g < kGroup; ++g) {
            std::vector<float> q(kDim);
            for (auto& x : q) x = value(bf16(normal(rng)));
            const auto attend = [&](auto key_of, auto value_of) {
                std::vector<double> s(keys), o(kDim, 0.0);
                double m = -1e300, l = 0.0;
                for (unsigned t = 0U; t < keys; ++t) {
                    double dot = 0.0;
                    for (unsigned d = 0U; d < kDim; ++d) dot += double(q[d]) * key_of(t, d);
                    s[t] = dot * scale;
                    m = std::fmax(m, s[t]);
                }
                for (unsigned t = 0U; t < keys; ++t) {
                    const double p = std::exp(s[t] - m);
                    l += p;
                    for (unsigned d = 0U; d < kDim; ++d) o[d] += p * value_of(t, d);
                }
                for (auto& x : o) x /= l;
                return o;
            };
            const auto at = [&](unsigned t, unsigned d) { return std::size_t{t} * width + kvh * kDim + d; };
            const auto ref = attend([&](unsigned t, unsigned d) { return double(value(k[at(t, d)])); },
                                    [&](unsigned t, unsigned d) { return double(value(v[at(t, d)])); });
            const auto fp8 = attend([&](unsigned t, unsigned d) { return double(kd[at(t, d)]); },
                                    [&](unsigned t, unsigned d) { return double(vd[at(t, d)]); });
            double num = 0.0, ra = 0.0, rb = 0.0, peak = 0.0, err = 0.0;
            for (unsigned d = 0U; d < kDim; ++d) {
                num += ref[d] * fp8[d];
                ra += ref[d] * ref[d];
                rb += fp8[d] * fp8[d];
                peak = std::fmax(peak, std::fabs(ref[d]));
                err = std::fmax(err, std::fabs(ref[d] - fp8[d]));
                err_sq += (ref[d] - fp8[d]) * (ref[d] - fp8[d]);
                ref_sq += ref[d] * ref[d];
            }
            worst = std::fmax(worst, err / peak);
            cos_min = std::fmin(cos_min, num / std::sqrt(ra * rb));
        }
    }
    const double rel_rms = std::sqrt(err_sq / ref_sq);
    std::printf("fp8 ring attention vs bf16: rms err / rms ref %.4f, max |err| / peak %.4f, min cosine %.6f\n", rel_rms,
                worst, cos_min);
    // E4M3 rounds each element with about 2.5 % rms relative error (uniform over an ulp of 2^-3). V carries that
    // into the output directly and K perturbs every score by about the same share of its spread, so the pooled output
    // error over all 24 heads sits near 7 %; 8 % is the bound. The per-head cosine and the single-coordinate error are
    // extremes of one sample and only guard against a broken codec. The row bound above is the exact element check.
    check(rel_rms <= 0.08, "8-bit KV attention within tolerance of BF16 KV (pooled rms error)", rel_rms);
    check(cos_min >= 0.99, "8-bit KV attention within tolerance of BF16 KV (cosine)", cos_min);
    check(worst <= 0.30, "8-bit KV attention within tolerance of BF16 KV (max error / peak)", worst);
}

void step_splits() {
    for (unsigned position = 0U; position < 9000U; ++position) {
        for (const unsigned window : {0U, kWindow}) {
            check(dense::step_key_splits(position, 1U, window, 0U) == dense::small_row_key_splits(position, 1U, window),
                  "fill 0 is the incumbent rule", position, window);
            for (const unsigned fill : {8U, 12U, 16U}) {
                const unsigned splits = dense::step_key_splits(position, 1U, window, fill);
                const unsigned lo = strix::attn_core::mask::window_lo(position, window) & ~15U;
                const unsigned tiles = (position >> 4U) - (lo >> 4U) + 1U;
                check(splits >= 1U && splits <= fill && splits <= tiles && splits <= 16U, "split bound", position,
                      splits);
                // flash_body share rule: split z walks tiles [z share, (z + 1) share) clamped to the visible tiles.
                const unsigned share = (tiles + splits - 1U) / splits;
                unsigned covered = 0U;
                for (unsigned z = 0U; z < splits; ++z) {
                    const unsigned b = std::min(tiles, z * share), e = std::min(tiles, (z + 1U) * share);
                    check(b == covered || b == e, "shares are contiguous", position, z);
                    covered = std::max(covered, e);
                }
                check(covered == tiles, "every key tile is visited once", position, tiles);
            }
        }
    }
    // The sliding window at depth: 64-65 tiles -> 16 splits x 8 KV heads = 128 work-groups (incumbent 8 x 8 = 64).
    check(dense::step_key_splits(6354U, 1U, kWindow, 16U) == 16U, "sliding window takes 16 splits");
    check(dense::small_row_key_splits(6354U, 1U, kWindow) == 8U, "incumbent sliding window takes 8 splits");
}

}  // namespace

int main() {
    ring_pages();
    fp8_rows_and_attention();
    step_splits();
    if (failures != 0) {
        std::printf("fp8_ring_decode_tests: %d failure(s)\n", failures);
        return 1;
    }
    std::printf("fp8_ring_decode_tests: OK\n");
    return 0;
}
