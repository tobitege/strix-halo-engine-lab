// Host checks of the HIP prologue lane append (serve/prepared_kv_write.hpp): the opt-in switch, the ring admission
// of a store that runs ahead of every attention launch of the visit, and the lane binder's admission per visit mode.
#include "serve/prepared_kv_write.hpp"

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <vector>

namespace {

namespace ac = strix::attn_core;

int failures = 0;

void check(bool condition, const char* message) {
    if (!condition) {
        std::fprintf(stderr, "FAIL: %s\n", message);
        ++failures;
    }
}

// STRIX_SERVE_PREPARED_GQA_HIP_LANE_APPEND: off by default, exact "1" enables.
void lane_append_switch() {
    using ac::prepared_gqa_hip_lane_append_resolve;
    check(!ac::kPreparedGqaHipLaneAppendDefault, "the lane append stays opt-in");
    check(!prepared_gqa_hip_lane_append_resolve(nullptr), "unset keeps the attention-stage store");
    check(!prepared_gqa_hip_lane_append_resolve(""), "empty keeps the attention-stage store");
    check(!prepared_gqa_hip_lane_append_resolve("0"), "0 keeps the attention-stage store");
    check(!prepared_gqa_hip_lane_append_resolve("10"), "exact match only");
    check(!prepared_gqa_hip_lane_append_resolve("2"), "another value keeps the default");
    check(prepared_gqa_hip_lane_append_resolve("1"), "1 enables");
}

void ring_admission_table() {
    using ac::prepared_gqa_lane_store_admits;
    check(!prepared_gqa_lane_store_admits(0U, false, 0U, 1U), "no cache");
    check(!prepared_gqa_lane_store_admits(16U, false, 0U, 0U), "no rows");
    check(prepared_gqa_lane_store_admits(16U, false, 0U, 64U), "a linear cache never aliases");
    check(prepared_gqa_lane_store_admits(16U, true, 8U, 9U), "ring = window - 1 + rows");
    check(!prepared_gqa_lane_store_admits(16U, true, 8U, 10U), "one row more evicts a visible row");
    check(!prepared_gqa_lane_store_admits(16U, true, 0U, 1U), "a full-context ring cannot run ahead");
    check(!prepared_gqa_lane_store_admits(8U, true, 8U, 9U), "more rows than slots");
    check(prepared_gqa_lane_store_admits(8U, true, 8U, 1U), "one decode row per lane, ring = window");
}

// Order model of one visit: lanes in packed order, each request a run of consecutive positions in its own cache.
// Incumbent: per launch chunk of `per_launch` lanes, store the chunk, then attend it. Prologue: store every lane,
// then attend every chunk. A query reads the slots of its visible positions; the test records which position each
// slot holds at that read. Whenever the admission holds, both orders read the same rows.
struct Request {
    unsigned first, rows;
};

using Reads = std::vector<std::uint64_t>;

Reads run_order(const std::vector<Request>& requests, unsigned slots, bool wrapped, unsigned window,
                unsigned per_launch, bool ahead) {
    constexpr std::uint64_t kEmpty = ~std::uint64_t{0};
    struct Lane {
        unsigned request, position;
    };
    std::vector<Lane> lanes;
    std::vector<std::vector<std::uint64_t>> caches(requests.size(), std::vector<std::uint64_t>(slots, kEmpty));
    for (unsigned r = 0; r < requests.size(); ++r) {
        for (unsigned p = 0; p < requests[r].first; ++p) caches[r][wrapped ? p % slots : p] = p;  // the history
        for (unsigned k = 0; k < requests[r].rows; ++k) lanes.push_back({r, requests[r].first + k});
    }
    const auto store = [&](const Lane& lane) { caches[lane.request][wrapped ? lane.position % slots : lane.position] = lane.position; };
    Reads reads;
    const auto attend = [&](const Lane& lane) {
        const unsigned lo = window == 0U || lane.position + 1U < window ? 0U : lane.position + 1U - window;
        for (unsigned p = lo; p <= lane.position; ++p) reads.push_back(caches[lane.request][wrapped ? p % slots : p]);
    };
    if (ahead)
        for (const auto& lane : lanes) store(lane);
    for (std::size_t begin = 0; begin < lanes.size(); begin += per_launch) {
        const std::size_t end = std::min(lanes.size(), begin + per_launch);
        if (!ahead)
            for (std::size_t l = begin; l < end; ++l) store(lanes[l]);
        for (std::size_t l = begin; l < end; ++l) attend(lanes[l]);
    }
    return reads;
}

void store_order_matches_incumbent() {
    unsigned admitted = 0U, declined_differs = 0U;
    for (const bool wrapped : {false, true}) {
        for (unsigned slots = 4U; slots <= 12U; ++slots) {
            for (const unsigned window : {0U, 3U, 4U, 6U, 8U}) {
                if (wrapped && window > slots) continue;  // a ring holds at least its window
                for (unsigned rows = 1U; rows <= 6U; ++rows) {
                    for (unsigned first = 0U; first <= 14U; ++first) {
                        if (!wrapped && first + rows > slots) continue;  // a linear cache admits its positions
                        // Two requests: one run of `rows`, one decode row; every launch chunk size.
                        const std::vector<Request> requests{{first, rows}, {first + 1U, 1U}};
                        const unsigned lanes = rows + 1U;
                        if (!wrapped && first + 2U > slots) continue;
                        const bool admits = ac::prepared_gqa_lane_store_admits(slots, wrapped, window, lanes);
                        for (unsigned per_launch = 1U; per_launch <= lanes; ++per_launch) {
                            const bool same = run_order(requests, slots, wrapped, window, per_launch, false) ==
                                              run_order(requests, slots, wrapped, window, per_launch, true);
                            if (admits) {
                                ++admitted;
                                if (!same) {
                                    std::fprintf(stderr, "slots %u wrapped %d window %u rows %u first %u chunk %u\n",
                                                 slots, wrapped ? 1 : 0, window, rows, first, per_launch);
                                    check(false, "an admitted store-ahead reads the incumbent rows");
                                }
                            } else if (!same) {
                                ++declined_differs;
                            }
                        }
                    }
                }
            }
        }
    }
    check(admitted > 1000U, "the order model covers admitted visits");
    check(declined_differs > 0U, "negative control: a declined ring does change the rows read ahead");
    std::printf("order model: %u admitted visits equal, %u declined visits that would differ\n", admitted,
                declined_differs);
}

// Lane binder per visit mode.
struct FakeCache {
    std::uint16_t* keys{};
    std::uint16_t* values{};
    unsigned slots{};
    bool wrapped{};
    const std::uint16_t* host_keys{};
    strix::attn::kv_grouped_rows::Pages pages{};
    strix::kv::Form form = strix::kv::Form::bf16;
};

void binder_modes() {
    namespace serve = strix::serve;
    std::array<std::uint16_t, 4096> slot{};
    std::uintptr_t page_table[1] = {1U};
    unsigned flag = 0U;
    serve::ResidentCohortLanes replay{};
    replay.base[serve::kResidentLaneKeys] = reinterpret_cast<std::uintptr_t>(slot.data());
    replay.base[serve::kResidentLaneValues] = reinterpret_cast<std::uintptr_t>(slot.data());
    const FakeCache linear{slot.data() + 64, slot.data() + 2048, 512U, false};
    const auto bound = ac::bind_prepared_gqa_hip_cache_lanes(linear, replay, 8U, 0U, &flag, true);
    check(bound.slots == 512U && !bound.wrapped && bound.failure == &flag, "a linear BF16 cohort binds");
    check(bound.keys.state == serve::kResidentLaneKeys && bound.keys.offset == 64U * sizeof(std::uint16_t),
          "key plane offset inside the slot");
    check(bound.values.state == serve::kResidentLaneValues && bound.values.offset == 2048U * sizeof(std::uint16_t),
          "value plane offset inside the slot");
    check(!bound.pages && bound.table.state == strix::state::kNoLanePlane && bound.form == strix::kv::Form::bf16,
          "contiguous BF16 planes only");

    check(ac::bind_prepared_gqa_hip_cache_lanes(linear, replay, 8U, 0U, &flag, false).slots == 0U,
          "switch off: the attention keeps the store");
    check(ac::bind_prepared_gqa_hip_cache_lanes(linear, replay, 8U, 0U, nullptr, true).slots == 0U,
          "no failure flag: the store_lanes flag rule cannot hold");
    auto host = linear;
    host.host_keys = slot.data();
    check(ac::bind_prepared_gqa_hip_cache_lanes(host, replay, 8U, 0U, &flag, true).slots == 0U, "host-tail KV declines");
    auto paged = linear;
    paged.pages.blocks = page_table;
    check(ac::bind_prepared_gqa_hip_cache_lanes(paged, replay, 8U, 0U, &flag, true).slots == 0U,
          "paged visits keep their visit store");
    auto packed = linear;
    packed.form = strix::kv::Form::int8_token;
    check(ac::bind_prepared_gqa_hip_cache_lanes(packed, replay, 8U, 0U, &flag, true).slots == 0U,
          "packed forms decline");
    auto alias = linear;
    alias.values = alias.keys;
    check(ac::bind_prepared_gqa_hip_cache_lanes(alias, replay, 8U, 0U, &flag, true).slots == 0U,
          "aliased key and value planes decline");
    const FakeCache ring{slot.data(), slot.data() + 1024, 16U, true};
    check(ac::bind_prepared_gqa_hip_cache_lanes(ring, replay, 9U, 8U, &flag, true).slots == 16U,
          "a sliding ring that holds the window and the pass binds");
    check(ac::bind_prepared_gqa_hip_cache_lanes(ring, replay, 10U, 8U, &flag, true).slots == 0U,
          "a sliding ring that would evict a visible row declines");
    check(ac::bind_prepared_gqa_hip_cache_lanes(ring, replay, 1U, 0U, &flag, true).slots == 0U,
          "a full-context ring declines");
}

}  // namespace

int main() {
    lane_append_switch();
    ring_admission_table();
    store_order_matches_incumbent();
    binder_modes();
    if (failures != 0) {
        std::fprintf(stderr, "%d check(s) failed\n", failures);
        return EXIT_FAILURE;
    }
    std::puts("prepared_gqa_lane_append_test: PASS");
    return EXIT_SUCCESS;
}
