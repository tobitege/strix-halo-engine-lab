#pragma once

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <exception>
#include <functional>
#include <memory>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>
#include <utility>
#include <vector>

namespace strix::serve {

// Logical lane numbers survive both first-use allocation and idle eviction.
// Each committed owner has a stable address until its lane is evicted.
template <class Slot>
class ResidentLanePool {
public:
    void resize(std::size_t capacity) { slots_.resize(capacity); }
    [[nodiscard]] std::size_t size() const noexcept { return slots_.size(); }
    [[nodiscard]] Slot* get_if(std::size_t lane) const noexcept {
        return lane < slots_.size() ? slots_[lane].get() : nullptr;
    }
    [[nodiscard]] Slot* at(std::size_t lane) const {
        const auto* const entry = &slots_.at(lane);
        if (!*entry) throw std::logic_error("resident lane used before first prefill or restore");
        return entry->get();
    }
    [[nodiscard]] Slot* operator[](std::size_t lane) const { return at(lane); }
    [[nodiscard]] Slot* front() const { return at(0U); }

    template <class Allocate>
    bool ensure(std::size_t lane, Allocate allocate) {
        auto& slot = slots_.at(lane);
        if (slot) return false;
        slot = allocate();
        return true;
    }
    void evict(std::size_t lane) { slots_.at(lane).reset(); }

private:
    std::vector<std::unique_ptr<Slot>> slots_;
};

// Startup may have backing for every slot while only slot zero has a sequence.
template <class Slot, class Reset>
[[nodiscard]] const char* prepare_mixed_prewarm_slots(ResidentLanePool<Slot>& slots, unsigned count, Reset reset) {
    for (unsigned slot = 0U; slot < count; ++slot) {
        auto* owner = slots.get_if(slot);
        if (!owner) return "slots-unbacked";
        const auto* state = owner->active_state();
        if (state && (state->committed() != 0U || state->staged() || state->poisoned())) return "slots-busy";
    }
    for (unsigned slot = 0U; slot < count; ++slot)
        if (!slots.at(slot)->active_state()) reset(slot);
    return nullptr;
}

// The (slot, rows) served-window bindings the eager startup warm-up captures outside slot 0: rows outer from 2,
// slots inner from 1, at most `entries` keys. A lazy server warms the same keys when each slot first grows, so the
// set of replayable window graphs equals the eager server's and nothing is captured inside a decode step.
[[nodiscard]] inline std::vector<std::pair<std::uint32_t, std::uint32_t>> extra_window_prewarm_plan(
    std::uint32_t slots, std::uint32_t max_rows, std::uint32_t entries) {
    std::vector<std::pair<std::uint32_t, std::uint32_t>> plan;
    for (std::uint32_t rows = 2U; rows <= max_rows && plan.size() < entries; ++rows)
        for (std::uint32_t slot = 1U; slot < slots && plan.size() < entries; ++slot) plan.emplace_back(slot, rows);
    return plan;
}

// Lanes to back in one admission wave: the lanes this wave will use (demand), and at least as many again as are
// already backed (geometric growth: a burst of N costs one wave, staggered arrivals log2(N) waves), never beyond the
// free lanes. The result never depends on live width for ids: growth only adds memory, never changes a route.
[[nodiscard]] inline std::uint32_t lazy_growth_wave(std::uint32_t demand, std::uint32_t backed,
                                                    std::uint32_t unbacked_free) {
    if (demand == 0U || unbacked_free == 0U) return 0U;
    return std::min(unbacked_free, std::max(demand, backed));
}

// Lanes the startup calibration grew that a lazy server keeps backed afterwards: the idle floor (`keep_warm`, slot 0
// included). The first burst then finds them backed instead of reallocating and faulting in the memory the startup
// just returned (rf_lazy5: 1.3-2.3 s admission at cold C8 on Strix UMA). Residency only: lanes and ids unchanged; it is
// the state an idle server returns to after any burst. STRIX_SERVE_KV_IDLE_KEEP=1 returns every calibration lane.
[[nodiscard]] constexpr bool startup_lane_kept(std::uint32_t slot, std::uint32_t keep_warm) noexcept {
    return slot != 0U && slot < keep_warm;
}

// Background backfill of lazy lanes (STRIX_SERVE_KV_LAZY_BACKFILL, default on with lazy lanes). Without it a burst
// wider than the backed lanes allocates its new lanes synchronously inside that burst (grow_served_slots: every new
// lane's KV is allocated and populated before its request is admitted, the decode of every live lane waits). While
// the cohort runs at >= 3/4 of its backed lanes, the next geometric wave (as many again as are backed, never beyond
// the free unbacked lanes) is allocated off the owner thread, so the wider burst finds its lanes backed. Residency
// only: the lanes a request may use and every id are unchanged; unused backfilled lanes return through the idle hold,
// so the idle saving is unchanged. `backed` counts slot 0.
[[nodiscard]] inline std::uint32_t lazy_backfill_wave(std::uint32_t live, std::uint32_t backed,
                                                      std::uint32_t unbacked_free) {
    if (live == 0U || backed == 0U || unbacked_free == 0U) return 0U;
    if (std::uint64_t{live} * 4U < std::uint64_t{backed} * 3U) return 0U;
    return std::min(unbacked_free, backed);
}

// Backfill hysteresis. An idle release means the lanes backfilled ahead went unused for a whole hold: at a steady
// load the 3/4 rule would allocate the same wave again at once and the hold would return it again (an allocate/free
// cycle of the whole wave per hold period). After an idle release the next backfill therefore waits until the live
// count exceeds the peak seen since the last backfill started (the load the released lanes were not needed for),
// capped by the lanes still backed after the release (a load that fell from a higher peak re-arms once it again
// needs more than the kept lanes). Residency timing only: the burst path (grow_served_slots) still backs any lane a
// request needs.
class BackfillHysteresis {
public:
    void observe(std::uint32_t live) noexcept { peak_ = std::max(peak_, live); }
    void started(std::uint32_t live) noexcept { peak_ = live; }
    // `backed` counts the lanes still backed after the release (slot 0 included).
    void idle_released(std::uint32_t backed) noexcept {
        latched_ = true;
        ceiling_ = std::min(peak_, backed);
        peak_ = 0U;
    }
    // Observes `live`, then answers whether a backfill may start now (the latch clears once the load is new).
    [[nodiscard]] bool allows(std::uint32_t live) noexcept {
        observe(live);
        if (latched_ && live <= ceiling_) return false;
        latched_ = false;
        return true;
    }
    [[nodiscard]] bool latched() const noexcept { return latched_; }
    [[nodiscard]] std::uint32_t ceiling() const noexcept { return ceiling_; }

private:
    std::uint32_t peak_ = 0U;
    std::uint32_t ceiling_ = 0U;
    bool latched_ = false;
};

// One in-flight batch of lane preparations on a worker thread. The factory runs off the owner thread and may only
// allocate (no stream work, no shared mutable state: it reads values captured by the owner); it returns nullopt to
// stop the batch (the next lane does not fit). take() hands the finished items to the owner thread, which installs
// them between forwards. A runtime failure stops the batch and is kept in error(); any other exception is rethrown
// by take() on the owner thread. Destruction joins the worker; items not taken are freed on the destroying thread.
template <class Prepared>
class LaneBackfill {
public:
    using Factory = std::function<std::optional<Prepared>(std::uint32_t lane)>;

    LaneBackfill() = default;
    LaneBackfill(const LaneBackfill&) = delete;
    LaneBackfill& operator=(const LaneBackfill&) = delete;
    ~LaneBackfill() {
        if (worker_.joinable()) worker_.join();
    }

    [[nodiscard]] bool in_flight() const noexcept { return worker_.joinable(); }
    [[nodiscard]] bool finished() const noexcept { return in_flight() && done_.load(std::memory_order_acquire); }
    [[nodiscard]] bool covers(std::uint32_t lane) const {
        return in_flight() && std::ranges::find(lanes_, lane) != lanes_.end();
    }
    [[nodiscard]] const std::string& error() const noexcept { return error_; }

    void start(std::vector<std::uint32_t> lanes, Factory factory) {
        if (worker_.joinable()) throw std::logic_error("lane backfill: a batch is already in flight");
        if (lanes.empty() || !factory) return;
        lanes_ = std::move(lanes);
        ready_.clear();
        error_.clear();
        failure_ = nullptr;
        done_.store(false, std::memory_order_release);
        worker_ = std::thread([this, factory = std::move(factory)] {
            for (const auto lane : lanes_) {
                try {
                    auto item = factory(lane);
                    if (!item) break;
                    const std::lock_guard lock(ready_mutex_);
                    ready_.push_back(std::move(*item));
                } catch (const std::runtime_error& ex) {
                    error_ = ex.what();
                    if (error_.empty()) error_ = "lane backfill failed";
                    break;
                } catch (...) {
                    failure_ = std::current_exception();
                    break;
                }
            }
            done_.store(true, std::memory_order_release);
        });
    }

    // The finished batch in lane order (the worker is joined). Without `wait`, an unfinished batch returns nothing.
    [[nodiscard]] std::vector<Prepared> take(bool wait) {
        if (!worker_.joinable() || (!wait && !done_.load(std::memory_order_acquire))) return {};
        worker_.join();
        lanes_.clear();
        if (failure_) {
            ready_.clear();
            std::rethrow_exception(std::exchange(failure_, nullptr));
        }
        return std::exchange(ready_, {});
    }
    // The lanes the worker finished so far, in lane order, without joining (STRIX_SERVE_KV_LAZY_DEFER: a burst uses
    // the first lanes of a batch while the worker still prepares the rest). take() later returns only the remainder.
    [[nodiscard]] std::vector<Prepared> take_ready() {
        if (!worker_.joinable()) return {};
        const std::lock_guard lock(ready_mutex_);
        return std::exchange(ready_, {});
    }

private:
    std::vector<std::uint32_t> lanes_;  // written by the owner before the worker starts, read-only meanwhile
    std::vector<Prepared> ready_;       // appended by the worker, taken by the owner (ready_mutex_ while running)
    std::mutex ready_mutex_;
    std::string error_;
    std::exception_ptr failure_;
    std::atomic<bool> done_{true};
    std::thread worker_;
};

// Admission lane choice with deferred lazy growth (STRIX_SERVE_KV_LAZY_DEFER): the lowest free lane that already
// holds its memory, else the lowest free lane. Without it, admission takes the lowest free lane even while a backed
// one is free and allocates that lane inside the burst. Lane choice only: no route or id depends on the lane.
template <class Free, class Backed>
[[nodiscard]] std::optional<std::uint32_t> first_backed_free_lane(std::uint32_t lanes, Free free, Backed backed) {
    std::optional<std::uint32_t> first;
    for (std::uint32_t lane = 0U; lane < lanes; ++lane) {
        if (!free(lane)) continue;
        if (backed(lane)) return lane;
        if (!first) first = lane;
    }
    return first;
}

// Deferred growth (STRIX_SERVE_KV_LAZY_DEFER): a burst wider than its backed free lanes hands its wave to the backfill
// worker instead of allocating it on the owner thread, when something runs meanwhile (a live lane, or a backed free
// lane the burst admits now); the rest of the burst waits queued and is admitted as lanes arrive. With nothing to run,
// the owner allocates as before (a request never waits on nothing).
[[nodiscard]] inline bool defer_lazy_growth(std::uint32_t demand, std::uint32_t live, std::uint32_t backed_free) noexcept {
    return demand != 0U && (live != 0U || backed_free != 0U);
}

// strix-lazy-cost/v1: cumulative owner-thread residency work of lazy lanes (receipt only, host counters).
struct LazyLaneCost {
    std::uint64_t owner_grow_lanes = 0U;   // lanes allocated on the owner thread (wave or admission)
    double owner_grow_ms = 0.0;            // owner time allocating them (incl. directory publish and window prewarm)
    double backfill_wait_ms = 0.0;         // owner time blocked on an unfinished backfill batch
    std::uint64_t backfill_lanes = 0U;     // lanes installed from the worker
    std::uint64_t partial_adopts = 0U;     // installs from a batch still running
    std::uint64_t deferred_waves = 0U;     // admission waves handed to the worker
    std::uint64_t pending_lanes = 0U;      // admissions requeued because their lane was still being prepared
    std::uint64_t evict_batches_loaded = 0U;
    std::uint64_t evict_batches_quiet = 0U;
    std::uint64_t evict_lanes = 0U;
    double evict_ms = 0.0;                 // owner time in returns (drain, graph drop, free)
};

[[nodiscard]] inline std::string lazy_cost_line(const LazyLaneCost& c, std::string_view event) {
    char text[512];
    const auto u = [](std::uint64_t v) { return static_cast<unsigned long long>(v); };
    std::snprintf(text, sizeof(text),
                  "strix-lazy-cost/v1 event=%.*s owner_grow_lanes=%llu owner_grow_ms=%.1f backfill_wait_ms=%.1f "
                  "backfill_lanes=%llu partial_adopts=%llu deferred_waves=%llu pending_lanes=%llu evict_loaded=%llu "
                  "evict_quiet=%llu evict_lanes=%llu evict_ms=%.1f\n",
                  static_cast<int>(event.size()), event.data(), u(c.owner_grow_lanes), c.owner_grow_ms,
                  c.backfill_wait_ms, u(c.backfill_lanes), u(c.partial_adopts), u(c.deferred_waves), u(c.pending_lanes),
                  u(c.evict_batches_loaded), u(c.evict_batches_quiet), u(c.evict_lanes), c.evict_ms);
    return text;
}

// Idle-lane hysteresis for lazy resident lanes (STRIX_SERVE_KV_RELEASE_IDLE). A released lane stays backed for `hold`;
// only then may it be returned, oldest idle first, and never below `keep_warm` backed lanes (slot 0 included). Lane 0
// and live lanes are never candidates (a lane is marked only once the cohort released it, and unmarked when it is
// prepared again or evicted). Residency only: which lane serves a request, and so every id, is unchanged.
// `loaded_hold` (STRIX_SERVE_KV_LAZY_DEFER): the hold while any lane is live. A lane returned under load is grown
// again by the next wider burst inside that burst, and every return drains the stream and drops the cohort-width
// graphs; a quiescent server keeps `hold`, so the idle saving is unchanged. Never below `hold` (off: equal).
struct IdleLanePolicy {
    std::chrono::milliseconds hold{30000};
    std::uint32_t keep_warm = 8U;
    std::chrono::milliseconds loaded_hold{0};
};

class IdleLaneHold {
public:
    using Clock = std::chrono::steady_clock;

    void configure(std::uint32_t lanes, IdleLanePolicy policy) {
        policy_ = policy;
        idle_since_.assign(lanes, std::nullopt);
    }
    [[nodiscard]] const IdleLanePolicy& policy() const noexcept { return policy_; }
    void released(std::uint32_t lane, Clock::time_point now) {
        if (lane != 0U && lane < idle_since_.size() && !idle_since_[lane]) idle_since_[lane] = now;
    }
    void claimed(std::uint32_t lane) noexcept {
        if (lane < idle_since_.size()) idle_since_[lane].reset();
    }
    [[nodiscard]] bool idle(std::uint32_t lane) const noexcept {
        return lane < idle_since_.size() && idle_since_[lane].has_value();
    }
    // Lanes to return at `now`, oldest idle first; `backed` counts every backed lane (live, idle and slot 0).
    // `loaded`: some lane is live (the loaded hold applies).
    [[nodiscard]] std::vector<std::uint32_t> due(Clock::time_point now, std::uint32_t backed, bool loaded = false) const {
        std::vector<std::uint32_t> lanes;
        if (backed <= policy_.keep_warm) return lanes;
        const auto wait = hold(loaded);
        for (std::uint32_t lane = 1U; lane < idle_since_.size(); ++lane)
            if (idle_since_[lane] && now - *idle_since_[lane] >= wait) lanes.push_back(lane);
        std::ranges::stable_sort(lanes, [&](std::uint32_t a, std::uint32_t b) { return *idle_since_[a] < *idle_since_[b]; });
        lanes.resize(std::min<std::size_t>(lanes.size(), backed - policy_.keep_warm));
        return lanes;
    }
    // Earliest instant a held lane becomes due (none while at or below keep_warm, or nothing is idle).
    [[nodiscard]] std::optional<Clock::time_point> next_due(std::uint32_t backed, bool loaded = false) const {
        std::optional<Clock::time_point> first;
        if (backed <= policy_.keep_warm) return first;
        for (std::uint32_t lane = 1U; lane < idle_since_.size(); ++lane)
            if (idle_since_[lane] && (!first || *idle_since_[lane] < *first)) first = idle_since_[lane];
        if (first) *first += hold(loaded);
        return first;
    }
    [[nodiscard]] std::chrono::milliseconds hold(bool loaded) const noexcept {
        return loaded ? std::max(policy_.hold, policy_.loaded_hold) : policy_.hold;
    }

private:
    IdleLanePolicy policy_{};
    std::vector<std::optional<Clock::time_point>> idle_since_;
};

}  // namespace strix::serve
