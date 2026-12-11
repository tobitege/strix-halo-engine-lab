// Server start warm-up (strix/serve/startup_warmup.hpp): the plan bounds, the synthetic ids and the run wrapper.
// Host-only.
#include "strix/serve/prefill_chunk_fallback.hpp"
#include "strix/serve/startup_warmup.hpp"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <functional>
#include <sstream>
#include <stdexcept>
#include <string>

namespace {
void require(bool ok, const char* what) {
    if (!ok) { std::fprintf(stderr, "FAIL: %s\n", what); std::exit(1); }
}

void test_verify_preparation() {
    using namespace strix::serve;
    struct Service {
        std::uint32_t chunk;
        bool ready = false;
    };
    const std::uint32_t chunks[]{4096U, 1024U, 128U};
    const auto run = [&](std::span<const std::uint32_t> ladder, bool selected_only, std::uint32_t first_slots,
                         std::uint32_t fail_prepare, std::uint32_t expected,
                         const std::vector<std::uint32_t>& expected_prepared) {
        const auto capacity = [&](std::uint32_t chunk) { return chunk == chunks[0] ? first_slots : 16U; };
        std::vector<std::uint32_t> prepared;
        std::ostringstream log;
        const auto picked = load_with_chunk_ladder(ladder, 16U, log,
            [&](std::uint32_t chunk, bool) { return ChunkAdmission{Service{chunk}, capacity(chunk)}; }, capacity, 0U,
            [&](Service& service) {
                require(!service.ready, "a candidate is prepared once");
                prepared.push_back(service.chunk);
                if (service.chunk == fail_prepare) throw strix::DeviceAllocationError("warm-up pressure", 2);
                service.ready = true;
            }, selected_only);
        require(picked.service.ready && picked.chunk == expected && picked.slots == capacity(expected),
                "the returned service is prepared and keeps its admitted capacity");
        require(prepared == expected_prepared, "only the intended candidates are prepared in load order");
    };
    run(chunks, true, 16U, 0U, 4096U, {4096U});
    run(chunks, true, 8U, 0U, 1024U, {1024U});
    run(chunks, false, 8U, 0U, 1024U, {4096U, 128U, 1024U});
    run(chunks, true, 8U, 1024U, 128U, {1024U, 128U});
    run(chunks, true, 16U, 4096U, 1024U, {4096U, 1024U});
    run(std::span(chunks).first(1U), true, 8U, 0U, 4096U, {4096U});
}

void test_verify_preparation_on_incumbent_reload() {
    using namespace strix::serve;
    struct Service {
        std::size_t load_number;
        bool ready = false;
    };
    const std::uint32_t chunks[]{4096U, 1024U, 128U};
    std::vector<std::uint32_t> loaded;
    std::vector<std::size_t> prepared;
    std::ostringstream log;
    const auto picked = load_with_chunk_ladder(chunks, 16U, log,
        [&](std::uint32_t chunk, bool) {
            loaded.push_back(chunk);
            return ChunkAdmission{Service{loaded.size()}, chunk == chunks[2] ? 16U : 8U};
        },
        [](std::uint32_t) { return 16U; }, 0U,
        [&](Service& service) {
            prepared.push_back(service.load_number);
            service.ready = true;
        });

    require(loaded == std::vector<std::uint32_t>{4096U, 128U, 1024U, 128U},
            "an optimistic bound can lead to reloading the incumbent after the probe");
    require(picked.chunk == 128U && picked.slots == 16U && picked.service.load_number == 4U && picked.service.ready,
            "the reloaded incumbent has its verify programs prepared and keeps capacity");
    require(prepared == std::vector<std::size_t>{4U}, "only the final incumbent instance is prepared");
}
}  // namespace

int main() {
    using namespace strix::serve;
    require(startup_warmup_lever.default_on, "warm-up is on by default");
    require(startup_warmup_lever.exactness == strix::lever::Exactness::bitwise, "warm-up is bitwise for later requests");
    require(startup_lazy_windows_lever.default_on && startup_lazy_windows_lever.exactness == strix::lever::Exactness::bitwise,
            "preparing verify graphs on selection is a default startup schedule");
    test_verify_preparation_on_incumbent_reload();
    test_verify_preparation();

    // The tile bounds the rows; a short context leaves room for the output token.
    const auto tile = plan_startup_warmup(true, 8192U, 40960U);
    require(tile.rows == 8192U && tile.outputs == 1U && tile.reason == "tile", "tile-bounded plan");
    const auto ctx = plan_startup_warmup(true, 8192U, 4096U);
    require(ctx.rows == 4094U && ctx.reason == "context", "context-bounded plan keeps prompt + output < context");
    require(plan_startup_warmup(true, 8192U, 8194U).rows == 8192U, "exact fit: 8192 + 1 output < 8194");
    {   // serial-row prefill routes warm up with a short prompt
        const auto serial = plan_startup_warmup_serial_rows(true, 8192U, 8192U);
        require(serial.rows == 32U && serial.reason == "serial-row prefill", "serial-row warm-up is 32 rows");
        require(plan_startup_warmup_serial_rows(true, 16U, 8192U).rows == 16U, "smaller tile kept");
        require(plan_startup_warmup_serial_rows(false, 8192U, 8192U).rows == 0U, "off stays off");
        const auto bounded = plan_startup_warmup_serial_rows(true, 8192U, 20U);
        require(bounded.rows == 18U && bounded.reason == "context", "context below 32 rows bounds the warm-up");
    }
    require(plan_startup_warmup(false, 8192U, 40960U).rows == 0U, "off");
    require(plan_startup_warmup(true, 0U, 40960U).rows == 0U, "no tile");
    require(plan_startup_warmup(true, 8192U, 2U).rows == 0U && plan_startup_warmup(true, 8192U, 0U).rows == 0U, "no room");
    static_assert(plan_startup_warmup(true, 16384U, 131072U).rows == 16384U, "constexpr plan");
    const auto cohort = plan_startup_cohort_warmup(true, 12U, 8192U);
    require(cohort.lanes == 8U && cohort.rows == 32U && cohort.outputs == 3U, "bounded cohort warm-up");
    require(plan_startup_cohort_warmup(true, 2U, 5U).rows == 1U, "cohort leaves room to decode");
    require(plan_startup_cohort_warmup(true, 2U, 4U).rows == 0U, "cohort cannot decode in context");
    require(plan_startup_cohort_warmup(true, 1U, 8192U).rows == 0U, "single slot needs only tile warm-up");
    require(plan_startup_cohort_warmup(false, 8U, 8192U).rows == 0U, "cohort warm-up can be disabled");

    // Synthetic ids: deterministic, inside [1, vocabulary / 2), varied.
    const auto a = startup_warmup_prompt(8192U, 248320U);
    const auto b = startup_warmup_prompt(8192U, 248320U);
    require(a == b && a.size() == 8192U, "deterministic ids");
    std::uint32_t lo = UINT32_MAX, hi = 0U, repeats = 0U;
    for (std::size_t i = 0; i < a.size(); ++i) {
        lo = std::min(lo, a[i]);
        hi = std::max(hi, a[i]);
        if (i && a[i] == a[i - 1U]) ++repeats;
    }
    require(lo >= 1U && hi < 248320U / 2U, "ids inside [1, vocabulary / 2)");
    require(hi - lo > 100000U && repeats < 4U, "ids spread over the range");
    for (const auto id : startup_warmup_prompt(64U, 3U)) require(id == 1U, "tiny vocabulary stays valid");

    // Unset and 1 warm up; an explicit 0 keeps the lazy start. All other values are refused.
    namespace lever = strix::lever;
    require(lever::select(startup_warmup_lever, {}, nullptr).on && lever::select(startup_warmup_lever, {}, "").on,
            "unset switch: warm-up on (default)");
    require(!lever::select(startup_warmup_lever, {}, "0").on && lever::select(startup_warmup_lever, {}, "1").on,
            "STRIX_SERVE_WARMUP=0 off, =1 on");
    bool refused = false;
    try {
        (void)lever::select(startup_warmup_lever, {}, "yes");
    } catch (const std::invalid_argument&) { refused = true; }
    require(refused, "switch values other than 0/1 refused");
    const auto off = plan_startup_warmup(lever::select(startup_warmup_lever, {}, "0").on, 8192U, 40960U);
    const auto unset = plan_startup_warmup(lever::select(startup_warmup_lever, {}, nullptr).on, 8192U, 40960U);
    const auto enabled = plan_startup_warmup(lever::select(startup_warmup_lever, {}, "1").on, 8192U, 40960U);
    require(off.rows == 0U && off.reason == "off", "disabled: no synthetic request");
    require(unset.rows == 8192U && unset.outputs == 1U && unset.reason == "tile", "default: tile warm-up");
    require(enabled.rows == 8192U && enabled.outputs == 1U, "explicit warm-up");

    // The run wrapper hands the planned prompt to the engine and does nothing without a plan.
    std::size_t seen = 0;
    const auto ran = run_startup_warmup(ctx, 248320U, [&](std::vector<std::uint32_t> prompt) { seen = prompt.size(); });
    require(seen == 4094U && ran.failure.empty(), "run gets the planned rows");
    seen = 7U;
    const auto none = run_startup_warmup(off, 248320U, [&](std::vector<std::uint32_t>) { seen = 0U; });
    require(none.ms == 0.0 && none.failure.empty() && seen == 7U, "disabled: no run");

    // Failure paths: a failed warm-up REQUEST (StartupWarmupFailed) is reported and the start goes on lazily (bounded
    // fail-open); any other exception (an engine fault) still fails the start.
    bool thrown = false;
    StartupWarmupResult failed;
    try {
        failed = run_startup_warmup(tile, 248320U,
                                    [](std::vector<std::uint32_t>) { throw StartupWarmupFailed("out of memory"); });
    } catch (...) { thrown = true; }
    require(!thrown && failed.failure == "out of memory", "a failed warm-up request does not fail the start");
    thrown = false;
    try {
        (void)run_startup_warmup(tile, 248320U, [](std::vector<std::uint32_t>) { throw std::runtime_error("fault"); });
    } catch (const StartupWarmupFailed&) {
    } catch (const std::runtime_error&) { thrown = true; }
    require(thrown, "an engine fault in the warm-up fails the start");

    const auto line = startup_warmup_line("strix serve", tile, 7123.4);
    require(line == "strix serve warm-up: 8192 rows + 1 token (tile) 7123 ms before listening", "warm-up line");
    require(startup_warmup_line("strix serve", tile, StartupWarmupResult{7123.4, {}}) == line, "completed result line");
    require(startup_warmup_line("strix serve", tile, StartupWarmupResult{12.0, "out of memory"}) ==
                "strix serve warm-up: 8192 rows + 1 token (tile) FAILED after 12 ms (out of memory): lazy start",
            "failed warm-up line");
    require(startup_warmup_line("strix serve", plan_startup_warmup(false, 8192U, 40960U), 0.0) ==
                "strix serve warm-up: none (off)", "off line");
    require(startup_warmup_line("strix serve", cohort, 20.0) ==
                "strix serve warm-up: 8 lanes, 32 rows + 3 tokens (short prompt) 20 ms before listening", "cohort line");
    std::vector<std::function<void(std::string_view)>> finish;
    bool prefilling_done = false;
    const auto wave = run_startup_warmup_round(cohort, 248320U,
        [&](std::vector<std::uint32_t> prompt, std::uint32_t outputs, const auto& done) {
            require(prompt == startup_warmup_prompt(cohort.rows, 248320U, finish.size()) && outputs == 3U, "lane request");
            if (!finish.empty()) require(prompt != startup_warmup_prompt(cohort.rows, 248320U), "distinct prompt");
            finish.emplace_back(done);
        },
        [&] {
            require(finish.size() == cohort.lanes, "all lanes admitted before prefill");
            prefilling_done = true;
        },
        [&] {
            require(prefilling_done, "all prompts before decode");
            for (auto& done : finish) done({});
        });
    require(wave.failure.empty(), "cohort completes");
    std::puts("serve startup warm-up tests: PASS");
    return 0;
}
