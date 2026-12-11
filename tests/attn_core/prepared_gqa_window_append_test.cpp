// Host contract of the replayed verify window's K/V append in the fused GQA prologue
// (attn_core::PreparedGqaWindowAppend) and of the two opt-in prologue levers:
//  - flags: both levers default OFF, "1" (exact) enables, every other value keeps OFF; distinct names;
//  - ownership: exactly one owner per window row, the prologue only when every fact admits it, never for a
//    cohort replay (the cohort route binds its own lanes) and never on a backend without the lane store;
//  - funding: the cache lanes resolve inside the slot directory (offsets from the lane-0 bases), aliasing or
//    host-resident caches, empty rings and unfused packed forms bind nothing, a plane below its base throws.
#include "attn_core/prepared_gqa.hpp"

#include <array>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <stdexcept>

namespace {
namespace ac = strix::attn_core;
namespace serve = strix::serve;

void check(bool condition, const char* message) {
    if (!condition) throw std::runtime_error(message);
}

void levers() {
    using ac::prepared_gqa_prologue_lever_resolve;
    check(!prepared_gqa_prologue_lever_resolve(nullptr), "unset keeps the lever off");
    check(!prepared_gqa_prologue_lever_resolve(""), "empty keeps the lever off");
    check(!prepared_gqa_prologue_lever_resolve("0"), "0 keeps the lever off");
    check(!prepared_gqa_prologue_lever_resolve("2"), "a non-exact value keeps the lever off");
    check(!prepared_gqa_prologue_lever_resolve("10"), "exact match only");
    check(prepared_gqa_prologue_lever_resolve("1"), "1 enables the lever");
    const char* window = ac::prepared_gqa_prologue_lever_name(ac::PreparedGqaPrologueLever::window_append);
    const char* pdl = ac::prepared_gqa_prologue_lever_name(ac::PreparedGqaPrologueLever::program_pdl);
    check(std::strcmp(window, pdl) != 0, "the levers have distinct names");
    check(std::strncmp(window, "STRIX_SERVE_PREPARED_GQA_", 25) == 0 &&
              std::strncmp(pdl, "STRIX_SERVE_PREPARED_GQA_", 25) == 0,
          "the levers live in the prologue's name space");
}

ac::PreparedGqaWindowAppendFacts facts_of(unsigned bits) {
    ac::PreparedGqaWindowAppendFacts f{};
    f.lever = (bits & 1U) != 0U;
    f.prologue = (bits & 2U) != 0U;
    f.window_replay = (bits & 4U) != 0U;
    f.cohort_replay = (bits & 8U) != 0U;
    f.lane_store_backend = (bits & 16U) != 0U;
    f.cache_lanes_bound = (bits & 32U) != 0U;
    f.taped = (bits & 64U) != 0U;
    f.tape_planes_bound = (bits & 128U) != 0U;
    f.multiple_rows = (bits & 256U) != 0U;
    return f;
}

void ownership() {
    using W = ac::PreparedGqaWindowAppend;
    unsigned admitted = 0;
    for (unsigned bits = 0; bits < 512U; ++bits) {
        const auto f = facts_of(bits);
        const auto answer = ac::prepared_gqa_window_append(f);
        const bool expect = f.lever && f.prologue && f.window_replay && !f.cohort_replay && f.lane_store_backend &&
                            f.multiple_rows && f.cache_lanes_bound && (!f.taped || f.tape_planes_bound);
        check((answer == W::prologue) == expect, "the prologue owns the store exactly when every fact admits it");
        if (answer == W::prologue) ++admitted;
        if (f.cohort_replay) check(answer != W::prologue, "a cohort replay keeps its own binding");
        if (!f.lane_store_backend) check(answer != W::prologue, "a backend without the lane store keeps the append");
        check(std::strcmp(ac::prepared_gqa_window_append_name(answer), "unknown") != 0, "every answer is named");
    }
    check(admitted == 3U, "three admitted rows: untaped (tape planes either way), or taped with its planes");
    // Reasons in admission order: the first missing fact names the decline.
    ac::PreparedGqaWindowAppendFacts f{};
    check(ac::prepared_gqa_window_append(f) == W::lever_off, "default: lever off");
    f.lever = true;
    check(ac::prepared_gqa_window_append(f) == W::prologue_off, "prologue off");
    f.prologue = true;
    check(ac::prepared_gqa_window_append(f) == W::not_window, "no window replay");
    f.window_replay = true;
    f.cohort_replay = true;
    check(ac::prepared_gqa_window_append(f) == W::not_window, "the cohort replay is not a window");
    f.cohort_replay = false;
    check(ac::prepared_gqa_window_append(f) == W::backend, "lane store backend");
    f.lane_store_backend = true;
    check(ac::prepared_gqa_window_append(f) == W::one_row, "one-row replay");
    f.multiple_rows = true;
    check(ac::prepared_gqa_window_append(f) == W::cache_unbound, "cache lanes");
    f.cache_lanes_bound = true;
    f.taped = true;
    check(ac::prepared_gqa_window_append(f) == W::tape_unbound, "tape planes");
    f.tape_planes_bound = true;
    check(ac::prepared_gqa_window_append(f) == W::prologue, "admitted");
}

struct Cache {
    std::uint16_t* keys{};
    std::uint16_t* values{};
    unsigned slots{};
    bool wrapped{};
    bool host_keys{};
    strix::attn::kv_grouped_rows::Pages pages{};
    strix::kv::Form form = strix::kv::Form::bf16;
};

void funding() {
    if (!ac::prepared_gqa_prologue_enabled()) {
        std::puts("prepared-gqa-window-append funding: SKIP (prologue switched off in this environment)");
        return;
    }
    std::array<std::uint16_t, 4096> keys{}, values{};
    serve::ResidentCohortLanes lanes{};
    lanes.base[serve::kResidentLaneKeys] = reinterpret_cast<std::uintptr_t>(keys.data());
    lanes.base[serve::kResidentLaneValues] = reinterpret_cast<std::uintptr_t>(values.data());
    unsigned failure = 0;
    Cache cache{keys.data() + 256, values.data() + 512, 64U, true};
    const auto bound = ac::bind_prepared_gqa_cache_lanes(cache, lanes, &failure);
    check(bound.slots == 64U && bound.wrapped, "a contiguous BF16 cache binds its ring");
    check(bound.keys.state == serve::kResidentLaneKeys && bound.keys.offset == 256U * sizeof(std::uint16_t),
          "keys resolve as a lane-0 plane offset");
    check(bound.values.state == serve::kResidentLaneValues && bound.values.offset == 512U * sizeof(std::uint16_t),
          "values resolve as a lane-0 plane offset");
    check(bound.table.state == strix::state::kNoLanePlane && !bound.pages, "a contiguous cache has no page table");

    auto declined = [&](Cache c, const char* message) {
        check(ac::bind_prepared_gqa_cache_lanes(c, lanes, &failure).slots == 0U, message);
    };
    Cache c = cache;
    c.host_keys = true;
    declined(c, "a host-resident cache binds nothing");
    c = cache;
    c.slots = 0U;
    declined(c, "an empty ring binds nothing");
    c = cache;
    c.values = c.keys;
    declined(c, "aliasing key and value planes bind nothing");
    c = cache;
    c.values = nullptr;
    declined(c, "a missing value plane binds nothing");
    c = cache;
    c.form = strix::kv::Form::int8_token;
    declined(c, "a packed contiguous form binds nothing");

    c = cache;
    c.keys = keys.data();
    lanes.base[serve::kResidentLaneKeys] = reinterpret_cast<std::uintptr_t>(keys.data() + 1);
    bool threw = false;
    try {
        (void)ac::bind_prepared_gqa_cache_lanes(c, lanes, &failure);
    } catch (const std::logic_error&) {
        threw = true;
    }
    check(threw, "a plane below its slot base is refused");
}

}  // namespace

int main() {
    try {
        levers();
        ownership();
        funding();
    } catch (const std::exception& error) {
        std::fprintf(stderr, "prepared-gqa-window-append: FAIL %s\n", error.what());
        return 1;
    }
    std::puts("prepared-gqa-window-append: PASS");
    return 0;
}
