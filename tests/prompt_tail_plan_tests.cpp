// Prompt row ladder and tail policy (strix/prompt_tail_plan.hpp), host only:
// 1. Policy::exact_rows reproduces the incumbent GDN / shared expert width ladder launch for launch, for every row count
//    up to 2,100 and every ladder configuration (the default and EXACT plans are unchanged).
// 2. Policy::masked32 changes only the tail: one masked 32-row WMMA launch for 8..24 rows left, only with the FP16
//    family and a narrow width of at least 32; launches of 32 rows or more are those of exact_rows.
// 3. The Qwen4 capability ladder at 1/8/16/24/31/32/33 prompt rows, launch by launch, under both policies.
// 4. Canaries: a host emulation of the nominal 32-row layout with the row mask writes only the launch's valid rows, and
//    each stored row equals its own row's dot product bit for bit.
// 5. The numerical identity: the tail bit needs an admitted FP16 family and changes the pair identity.
#include "strix/decode_numerical_profile.hpp"
#include "strix/prompt_tail_plan.hpp"

#include <cstdint>
#include <cstring>
#include <iostream>
#include <string>
#include <vector>

namespace {
namespace pt = strix::prompt_tail;
int failures = 0;
void expect(bool good, const std::string& message) {
    if (!good) { ++failures; std::cerr << "FAIL: " << message << "\n"; }
}

// The incumbent ladder of hip_gdn_launcher.hip each_width (the shared expert ladder is the same with wide = 64).
std::vector<pt::Launch> incumbent(std::uint32_t rows, std::uint32_t dense_wide, std::uint32_t wide, bool f16) {
    std::vector<pt::Launch> out;
    const std::uint32_t total = (rows + 7U) / 8U * 8U;
    for (std::uint32_t r = 0U; r < total;) {
        const std::uint32_t left = total - r;
        std::uint32_t w = 8U;
        if (dense_wide >= 256U && left >= 256U) w = 256U;
        else if (dense_wide >= 128U && left >= 128U) w = 128U;
        else if (wide >= 64U && left >= 64U) w = 64U;
        else if (wide >= 32U && left >= 32U) w = 32U;
        else if (wide >= 16U && left >= 16U) w = 16U;
        out.push_back({r, w, w, f16 && w >= 32U});
        r += w;
    }
    return out;
}

std::string describe(const std::vector<pt::Launch>& launches) {
    std::string s;
    for (const auto& l : launches)
        s += "[" + std::to_string(l.first) + " " + std::to_string(l.valid) + "/" + std::to_string(l.nominal) + (l.wmma ? " wmma]" : " rows]");
    return s;
}

void check_ladders() {
    for (const std::uint32_t dense_wide : {0U, 128U, 256U})
        for (const std::uint32_t wide : {8U, 16U, 32U, 64U})
            for (const bool f16 : {false, true}) {
                const pt::Ladder ladder{dense_wide, wide, f16};
                for (std::uint32_t rows = 1U; rows <= 2100U; ++rows) {
                    const auto base = incumbent(rows, dense_wide, wide, f16);
                    const auto exact = pt::plan(rows, ladder, pt::Policy::exact_rows);
                    const auto masked = pt::plan(rows, ladder, pt::Policy::masked32);
                    const std::string what = "rows " + std::to_string(rows) + " dense " + std::to_string(dense_wide) + " wide " +
                        std::to_string(wide) + (f16 ? " f16" : " a8");
                    expect(exact == base, "exact_rows is the incumbent ladder: " + what + " " + describe(exact));
                    // Coverage: every tile row exactly once, valid <= nominal, a masked launch only at the end.
                    std::uint32_t next_row = 0U;
                    for (std::size_t i = 0; i < masked.size(); ++i) {
                        const auto& l = masked[i];
                        expect(l.first == next_row && l.valid != 0U && l.valid <= l.nominal, "masked plan covers rows once: " + what);
                        if (l.masked())
                            expect(i + 1U == masked.size() && l.nominal == pt::kNominalRows && pt::masked_rows(l.valid) && l.wmma,
                                "a masked launch is the final 8..24-row tail on the 32-row layout: " + what);
                        next_row += l.valid;
                    }
                    expect(next_row == pt::tile_rows(rows), "masked plan ends at the tile rows: " + what);
                    // Only the tail differs, and only where the policy is admitted.
                    const bool admitted = pt::masked_admitted(ladder, pt::Policy::masked32);
                    const std::uint32_t tail = pt::tile_rows(rows) % pt::kNominalRows;
                    if (!admitted || tail == 0U) expect(masked == exact, "masked32 leaves this ladder unchanged: " + what);
                    else {
                        std::size_t same = 0;
                        while (same < masked.size() && same < exact.size() && masked[same] == exact[same]) ++same;
                        expect(same + 1U == masked.size() && masked.back() == pt::Launch{pt::tile_rows(rows) - tail, 32U, tail, true},
                            "masked32 replaces only the exact-rows tail: " + what + " " + describe(masked));
                        for (std::size_t i = same; i < exact.size(); ++i)
                            expect(!exact[i].wmma && exact[i].valid < 32U, "the replaced launches were exact-row tails: " + what);
                    }
                }
            }
    expect(!pt::masked_admitted({256U, 64U, false}, pt::Policy::masked32) && !pt::masked_admitted({256U, 16U, true}, pt::Policy::masked32) &&
            pt::masked_admitted({256U, 32U, true}, pt::Policy::masked32) && !pt::masked_admitted({256U, 64U, true}, pt::Policy::exact_rows),
        "masked32 needs the FP16 family and a 32-row narrow width");
    expect(pt::masked_only_rows(24U) && !pt::masked_only_rows(8U) && !pt::masked_only_rows(16U) && !pt::masked_only_rows(32U) &&
            !pt::masked_rows(0U) && !pt::masked_rows(12U) && !pt::masked_rows(32U),
        "masked row counts");
    expect(pt::identity(pt::Policy::masked32) == "tail-mask32-v1" && pt::identity(pt::Policy::exact_rows) == "exact-rows",
        "policy identity names");
}

void check_qwen4_rows() {
    // Qwen4 capability FP16 family: dense launches of 256 rows, narrow width 64 (hip_gdn_launcher.hip).
    const pt::Ladder ladder{256U, 64U, true};
    struct Case {
        std::uint32_t rows;
        std::vector<pt::Launch> exact, masked;
    };
    const std::vector<Case> cases{
        {1U, {{0U, 8U, 8U, false}}, {{0U, 32U, 8U, true}}},
        {8U, {{0U, 8U, 8U, false}}, {{0U, 32U, 8U, true}}},
        {16U, {{0U, 16U, 16U, false}}, {{0U, 32U, 16U, true}}},
        {24U, {{0U, 16U, 16U, false}, {16U, 8U, 8U, false}}, {{0U, 32U, 24U, true}}},
        {31U, {{0U, 32U, 32U, true}}, {{0U, 32U, 32U, true}}},
        {32U, {{0U, 32U, 32U, true}}, {{0U, 32U, 32U, true}}},
        {33U, {{0U, 32U, 32U, true}, {32U, 8U, 8U, false}}, {{0U, 32U, 32U, true}, {32U, 32U, 8U, true}}},
    };
    for (const auto& c : cases) {
        const auto exact = pt::plan(c.rows, ladder, pt::Policy::exact_rows);
        const auto masked = pt::plan(c.rows, ladder, pt::Policy::masked32);
        expect(exact == c.exact, "Qwen4 exact_rows plan at " + std::to_string(c.rows) + " rows: " + describe(exact));
        expect(masked == c.masked, "Qwen4 masked32 plan at " + std::to_string(c.rows) + " rows: " + describe(masked));
    }
}

// wmma_prefix_rows: the rows a whole-call FP16 form may take are exactly the plan's leading full FP16 launches, and the
// walk resumed there gives the plan's remaining launches (the GDN input projection's tiled prefix relies on both).
void check_wmma_prefix() {
    const pt::Ladder qwen4{256U, 64U, true};
    struct Case { std::uint32_t rows; pt::Policy policy; std::uint32_t prefix; };
    const std::vector<Case> cases{
        {3472U, pt::Policy::exact_rows, 3456U},  // 11,664-token packet remainder: 13 x 256 + 128, then a 16-row exact launch
        {3472U, pt::Policy::masked32, 3456U},    // the masked 16-row tail keeps its launch
        {11664U, pt::Policy::exact_rows, 11648U}, // single-pass 11,664-token block: 11,648 tiled/core16 prefix + 16-row tail
        {11664U, pt::Policy::masked32, 11648U},
        {8208U, pt::Policy::exact_rows, 8192U},
        {8192U, pt::Policy::exact_rows, 8192U},
        {16384U, pt::Policy::exact_rows, 16384U},
        {33U, pt::Policy::exact_rows, 32U},
        {31U, pt::Policy::exact_rows, 0U},       // the 32-row launch would pad the partial tile
        {16U, pt::Policy::masked32, 0U},
    };
    for (const auto& c : cases) {
        const auto got = pt::wmma_prefix_rows(c.rows, qwen4, c.policy);
        expect(got == c.prefix, "wmma prefix at " + std::to_string(c.rows) + " rows: " + std::to_string(got));
    }
    expect(pt::wmma_prefix_rows(4096U, pt::Ladder{256U, 64U, false}, pt::Policy::exact_rows) == 0U, "wmma prefix without f16");
    const std::vector<pt::Ladder> ladders{{256U, 64U, true}, {128U, 64U, true}, {0U, 64U, true}, {0U, 32U, true},
        {0U, 16U, true}, {256U, 16U, true}, {256U, 64U, false}};
    for (const auto& ladder : ladders)
        for (const auto policy : {pt::Policy::exact_rows, pt::Policy::masked32})
            for (std::uint32_t rows = 1U; rows <= 2600U; ++rows) {
                const auto prefix = pt::wmma_prefix_rows(rows, ladder, policy);
                const auto launches = pt::plan(rows, ladder, policy);
                std::size_t i = 0;
                bool good = prefix <= rows && prefix % pt::kTileRows == 0U;
                for (; i < launches.size() && launches[i].first < prefix; ++i)
                    good = good && launches[i].wmma && !launches[i].masked() && launches[i].first + launches[i].valid <= prefix;
                if (i < launches.size()) {
                    const auto& stop = launches[i];
                    good = good && stop.first == prefix && (!stop.wmma || stop.masked() || stop.first + stop.valid > rows);
                    const std::uint32_t total = pt::tile_rows(rows);
                    for (std::uint32_t first = prefix; first < total && good; ++i) {
                        const auto launch = pt::next(first, total - first, ladder, policy);
                        good = i < launches.size() && launch == launches[i];
                        first += launch.valid;
                    }
                    good = good && i == launches.size();
                } else {
                    good = good && prefix == rows;
                }
                if (!good) {
                    expect(false, "wmma prefix invariant at " + std::to_string(rows) + " rows: prefix " + std::to_string(prefix) +
                        ", plan " + describe(launches));
                    return;
                }
            }
}

// Host emulation of one launch on its nominal layout: row r reads source_row(r) and is stored only if stored_row(r).
void check_canaries() {
    constexpr std::uint32_t width = 64U, total = 64U;
    constexpr float canary = -1234.5F;
    std::vector<float> x(total * width), w(width);
    std::uint32_t rng = 0x2545f491U;
    const auto next = [&] { rng = 1664525U * rng + 1013904223U; return static_cast<float>(static_cast<int>(rng >> 20U) - 2048) / 512.0F; };
    for (auto& v : x) v = next();
    for (auto& v : w) v = next();
    const auto dot = [&](std::uint32_t row) {
        float acc = 0.0F;
        for (std::uint32_t k = 0; k < width; ++k) acc += x[row * width + k] * w[k];
        return acc;
    };
    const pt::Ladder ladder{256U, 64U, true};
    for (const std::uint32_t rows : {1U, 8U, 16U, 24U, 31U, 32U, 33U}) {
        std::vector<float> y(total, canary);
        std::vector<unsigned> writes(total, 0U);
        for (const auto& l : pt::plan(rows, ladder, pt::Policy::masked32))
            for (std::uint32_t r = 0; r < l.nominal; ++r) {
                const std::uint32_t source = l.first + pt::source_row(l, r);
                expect(source < l.first + l.valid, "a padded row reads only rows of its own launch");
                const float value = dot(source);
                if (pt::stored_row(l, r)) { y[l.first + r] = value; ++writes[l.first + r]; }
            }
        const std::uint32_t covered = pt::tile_rows(rows);
        for (std::uint32_t r = 0; r < total; ++r) {
            const std::string what = std::to_string(rows) + " rows, row " + std::to_string(r);
            if (r < covered) {
                const float want = dot(r);
                expect(writes[r] == 1U && std::memcmp(&y[r], &want, sizeof(float)) == 0, "stored row equals its own dot once: " + what);
            } else expect(writes[r] == 0U && y[r] == canary, "canary row untouched: " + what);
        }
    }
}

void check_identity() {
    using namespace strix;
    NumericalProfilePair f16;
    f16.fast_components = kFastPrefillCapGdn | kFastPrefillCapShared;
    auto tail = f16;
    tail.fast_components |= kFastPrefillCapTailMask32;
    NumericalProfilePair alone;
    alone.fast_components = kFastPrefillCapTailMask32;
    expect(numerical_profile_pair_admitted(f16) && numerical_profile_pair_admitted(tail) && !numerical_profile_pair_admitted(alone),
        "the tail bit is admitted only with an FP16 family");
    expect(numerical_profile_pair_identity(tail) != numerical_profile_pair_identity(f16), "the masked tail has its own identity");
    auto q8 = f16;
    q8.fast_components |= kFastPrefillCapQ8Bf16;
    auto both = q8;
    both.fast_components |= kFastPrefillCapTailMask32;
    expect(numerical_profile_pair_identity(both) != numerical_profile_pair_identity(q8) &&
            numerical_profile_pair_identity(both) != numerical_profile_pair_identity(tail),
        "tail and Q8 operand identities compose");
    expect(numerical_profile_pair_identity(NumericalProfilePair{}) == numerical_profile_identity(DecodeNumericalProfile::exact_v5),
        "EXACT identity unchanged");
    expect((kFastPrefillCapWmma & kFastPrefillCapTailMask32) != 0U && (kFastPrefillCapF16 & kFastPrefillCapTailMask32) == 0U,
        "the tail bit rides the capability WMMA mask, not the family set");
}
} // namespace

int main() {
    check_ladders();
    check_qwen4_rows();
    check_wmma_prefix();
    check_canaries();
    check_identity();
    if (failures) { std::cerr << failures << " failure(s)\n"; return 1; }
    std::cout << "prompt tail plan tests passed\n";
    return 0;
}
