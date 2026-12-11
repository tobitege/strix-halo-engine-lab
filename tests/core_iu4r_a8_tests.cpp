#include "core/iu4_rows_plan.hpp"
#include "core/iu4r.hpp"
#include "core/iu4r_a8.hpp"
#include "strix/profiles/qwen.hpp"

#include <cstdint>
#include <cstdio>
#include <string>

namespace {
namespace a8 = strix::core::iu4r_a8;
namespace rows = strix::core::iu4_rows;

int signed_byte(std::uint32_t word, unsigned at) {
    const int value = static_cast<int>((word >> (8U * at)) & 255U);
    return value < 128 ? value : value - 256;
}

int dot4(std::uint32_t weights, std::uint32_t activation) {
    int sum = 0;
    for (unsigned j = 0; j < 4U; ++j) sum += signed_byte(weights, j) * signed_byte(activation, j);
    return sum;
}

bool packed_dots() {
    const std::int8_t a[8] = {-127, 127, 1, -1, 0, 64, -64, 13};
    const auto packed_a = a8::pack_activation(a);
    // Enumerate all input patterns of a dot4. Invert/permute the other
    // quartet to exercise distinct even and odd weights in each byte.
    for (std::uint32_t pattern = 0; pattern <= 0xFFFFU; ++pattern) {
        std::uint32_t w = 0U;
        int expected = 0;
        for (unsigned j = 0; j < 4U; ++j) {
            const auto even = (pattern >> (4U * j)) & 15U;
            const auto odd = 15U ^ ((pattern >> (4U * (3U - j))) & 15U);
            w |= (even | (odd << 4U)) << (8U * j);
            expected += (static_cast<int>(even) - (even >= 8U ? 16 : 0)) * a[2U * j];
            expected += (static_cast<int>(odd) - (odd >= 8U ? 16 : 0)) * a[2U * j + 1U];
        }
        const int actual = dot4(a8::expand_even(w), packed_a.even) + dot4(a8::expand_even(w >> 4U), packed_a.odd);
        if (actual != expected) return false;
    }
    return true;
}

bool scales() {
    for (const unsigned groups : {16U, 32U, 40U, 48U, 64U, 96U}) {
        const auto plan = rows::iu4_plan(1, groups, rows::RowReduction::canonical);
        const unsigned stage = plan.GC * 64U;
        for (unsigned pass = 0; pass < groups / plan.GC; ++pass) {
            for (unsigned wave = 0; wave < plan.S; ++wave) {
                for (unsigned g = 0; g < plan.GC / plan.S; ++g) {
                    const unsigned k = pass * stage + (wave * (plan.GC / plan.S) + g) * 64U;
                    if (a8::scale_block(k / 16U, stage) != (k - pass * stage) / strix::core::iu4r::kBlock)
                        return false;
                }
            }
        }
    }
    return true;
}

// A canonical execution runs A8 on every rotated plan of a width at every row bucket, whichever reduction tag the
// launcher instantiated: the legacy tag stands in for the canonical plan whenever both coincide.
bool a8_admission() {
    for (const unsigned groups : {16U, 32U, 40U, 48U, 64U, 96U}) {
        for (unsigned r = 1; r <= 8U; ++r) {
            const auto canonical = rows::iu4_plan(r, groups, rows::RowReduction::canonical);
            const auto legacy = rows::iu4_plan(r, groups, rows::RowReduction::legacy);
            const bool same = canonical.S == legacy.S && canonical.GC == legacy.GC;
            // the canonical-tagged run always admits; the legacy-tagged run admits exactly when it is the same plan
            if (!rows::rotated_a8_runs(r, groups, rows::RowReduction::canonical) ||
                rows::rotated_a8_runs(r, groups, rows::RowReduction::legacy) != same)
                return false;
        }
    }
    // Qwen hidden 2048 (32 groups) and the fixture widths at rows 4 take the legacy-tagged instantiation.
    return rows::rotated_a8_runs(4, 32U, rows::RowReduction::legacy) &&
           rows::rotated_a8_runs(4, 40U, rows::RowReduction::legacy) &&
           rows::rotated_a8_runs(4, 96U, rows::RowReduction::legacy) &&
           !rows::rotated_a8_runs(1, 96U, rows::RowReduction::legacy);
}

bool identity() {
    strix::qwen::profile::Resolution profile;
    profile.onfly.source = strix::onfly_i4::Source::converted;
    profile.onfly.pack = "fixture.lowbit-pack";
    const auto incumbent = profile.fingerprint();
    const auto incumbent_weights = profile.onfly.identity();
    profile.onfly.rotated_a8 = true;
    return profile.fingerprint() != incumbent &&
           profile.onfly.identity() == incumbent_weights + "-" + std::string(a8::kIdentity);
}
}  // namespace

int main() {
    if (!packed_dots() || !scales() || !a8_admission() || !identity() || a8::requested("0") || !a8::requested("1") ||
        rows::ExecutionPolicy{}.rotated_a8) {
        std::fputs("FAIL rotated IU4 A8 packing, scale schedule, plan admission, identity or default admission\n", stderr);
        return 1;
    }
    std::puts("PASS rotated IU4 A8 packing, H256 scale schedule and separate identity");
}
