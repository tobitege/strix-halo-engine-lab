// Host test of STRIX_SERVE_FIXED_DEPTH (FixedServeDepth, fixed_kv_cohort.hpp): the offered depth is the configured
// maximum capped by K and by the structural round limit only, the switch applies only to batched ordinary rounds,
// and the startup receipt names the switch, the depth and served_block.
#include "strix/serve/fixed_kv_cohort.hpp"
#include "strix/spec/lane/round_depth.hpp"

#include <cstdio>
#include <string>

namespace {

using strix::serve::FixedServeDepth;

int failures = 0;

void require(bool condition, const char* message) {
    if (condition) return;
    std::fprintf(stderr, "FAIL %s\n", message);
    ++failures;
}

}  // namespace

int main() {
    // Unset (the test environment): default OFF.
    require(!FixedServeDepth::requested(), "default off");
    // Depth: K = 7 whenever the structure allows it; a smaller structural cap or max_draft wins; no price enters.
    require(FixedServeDepth::offer(7U, 7U) == 7U, "K granted");
    require(FixedServeDepth::offer(16U, 63U) == 7U, "capped by K");
    require(FixedServeDepth::offer(7U, 3U) == 3U, "capped by structural limit");
    require(FixedServeDepth::offer(4U, 7U) == 4U, "capped by max_draft");
    require(FixedServeDepth::offer(7U, 0U) == 0U, "no structural room stays plain");
    // C64 / C8 settled cohorts (512 / 64 verify rows): every lane is offered 7.
    for (const unsigned width : {8U, 64U})
        require(FixedServeDepth::offer(7U, strix::spec::round_depth_limit(width, width * 8U, width * 8U)) == 7U,
                "C8/C64 full window");
    // Applies only with the switch, outside the startup trial, on the ordinary batched route of two or more lanes.
    require(FixedServeDepth::applies(true, false, false, true, true, 8U), "applies C8");
    require(FixedServeDepth::applies(true, false, false, true, true, 64U), "applies C64");
    require(!FixedServeDepth::applies(false, false, false, true, true, 64U), "off keeps the policy");
    require(!FixedServeDepth::applies(true, true, false, true, true, 64U), "startup trial keeps its depth");
    require(!FixedServeDepth::applies(true, false, true, true, true, 64U), "wide round keeps its own switch");
    require(!FixedServeDepth::applies(true, false, false, false, true, 64U), "non-adaptive round untouched");
    require(!FixedServeDepth::applies(true, false, false, true, false, 64U), "no batched drafter");
    require(!FixedServeDepth::applies(true, false, false, true, true, 1U), "C1 keeps the singleton route");
    require(!FixedServeDepth::applies(true, false, false, true, true, 64U, true), "EXACT keeps its round shape");
    // Band (env unset: the engine's rows decide): a fixed round of width x 8 rows inside the band runs fixed.
    require(FixedServeDepth::in_band(8U, 256U), "C8 inside a 256-row band");
    require(FixedServeDepth::in_band(32U, 256U), "C32 fills a 256-row band");
    require(!FixedServeDepth::in_band(33U, 256U), "C33 above a 256-row band");
    require(!FixedServeDepth::in_band(64U, 256U), "C64 keeps the price");
    require(!FixedServeDepth::in_band(8U, 0U), "no band keeps the incumbent policy");
    require(!FixedServeDepth::in_band(0xFFFFFFFFU, 0xFFFFFFFFU), "band product does not wrap");
    if (!FixedServeDepth::overridden()) {  // a shell that exports the switch overrides the band
        require(FixedServeDepth::active(8U, 256U) && !FixedServeDepth::active(64U, 256U), "unset: the band decides");
        require(FixedServeDepth::band_receipt(256U) ==
                    "strix-fixed-depth-band/v1 depth=7 band_rows=256 max_width=32 source=engine", "band receipt");
        require(FixedServeDepth::band_receipt(0U) ==
                    "strix-fixed-depth-band/v1 depth=7 band_rows=0 max_width=0 source=none", "band receipt none");
    }
    // Explicit setting (pure resolver, environment independent): the program's band replaces the engine's.
    constexpr auto every = FixedServeDepth::every_width;
    static_assert(FixedServeDepth::resolve_band(nullptr, 256U) == 256U && FixedServeDepth::resolve_band("", 256U) == 0U);
    static_assert(FixedServeDepth::resolve_band("1", 256U) == every && FixedServeDepth::resolve_band("0", 256U) == 0U);
    static_assert(FixedServeDepth::resolve_band("512", 256U) == 512U && FixedServeDepth::resolve_band("512", 0U) == 512U);
    static_assert(FixedServeDepth::resolve_band("16", 256U) == 16U && FixedServeDepth::resolve_band("15", 256U) == 0U);
    static_assert(FixedServeDepth::resolve_band("8", 256U) == 0U && FixedServeDepth::resolve_band("on", 256U) == 0U);
    static_assert(FixedServeDepth::resolve_band("51x", 256U) == 0U && FixedServeDepth::resolve_band("-512", 256U) == 0U);
    static_assert(FixedServeDepth::resolve_band("99999999999", 256U) == 0U, "overflow is off, not a wrapped band");
    // The acceptance trim: bypassed only by an explicit setting's fixed round; the engine band keeps it (defaults).
    static_assert(FixedServeDepth::bypasses_trim(true, "512") && !FixedServeDepth::bypasses_trim(true, "1"));
    static_assert(!FixedServeDepth::bypasses_trim(true, nullptr) && !FixedServeDepth::bypasses_trim(true, ""));
    static_assert(!FixedServeDepth::bypasses_trim(false, "512") && !FixedServeDepth::bypasses_trim(true, "0"));
    if (!FixedServeDepth::overridden()) require(!FixedServeDepth::bypasses_trim(true), "unset: the trim stays");
    const auto program = FixedServeDepth::resolve_band("512", 256U);
    for (std::uint32_t width = 2U; width <= 64U; ++width) {
        require(FixedServeDepth::in_band(width, program), "512-row program: every width up to C64 drafts K");
        // The structural cap at the program's rows grants the full K to every lane (width x 8 <= 512).
        require(FixedServeDepth::offer(7U, strix::spec::round_depth_limit(width, program, program)) == 7U,
                "512-row program: K granted up to C64");
    }
    require(!FixedServeDepth::in_band(65U, program), "512-row program: C65 keeps the price");
    require(FixedServeDepth::in_band(4096U, every), "1: every width");
    require(!FixedServeDepth::in_band(2U, FixedServeDepth::resolve_band("0", 256U)), "0: off everywhere");
    require(FixedServeDepth::band_receipt("512", 256U) ==
                "strix-fixed-depth-band/v1 depth=7 band_rows=512 max_width=64 source=env-band", "program band receipt");
    require(FixedServeDepth::band_receipt("1", 256U) ==
                "strix-fixed-depth-band/v1 depth=7 band_rows=all max_width=all source=env-on", "env-on receipt");
    require(FixedServeDepth::band_receipt("0", 256U) ==
                "strix-fixed-depth-band/v1 depth=7 band_rows=0 max_width=0 source=env-off", "env-off receipt");
    require(FixedServeDepth::band_receipt(nullptr, 256U) ==
                "strix-fixed-depth-band/v1 depth=7 band_rows=256 max_width=32 source=engine", "engine receipt");
    // Receipt.
    const auto on = FixedServeDepth::receipt(true, true, true);
    require(on == "strix-fixed-depth/v1 fixed_depth=on depth=7 cap=structural cost_gate=bypassed served_block=1 "
                  "round_proposer=1", "receipt on");
    const auto off = FixedServeDepth::receipt(false, false, true);
    require(off == "strix-fixed-depth/v1 fixed_depth=off depth=0 cap=structural cost_gate=on served_block=0 "
                   "round_proposer=1", "receipt off");
    require(on.find("declin") == std::string::npos, "receipt wording");
    if (failures != 0) return 1;
    std::puts("fixed-serve-depth tests: PASS");
    return 0;
}
