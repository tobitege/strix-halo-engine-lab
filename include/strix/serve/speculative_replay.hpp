#pragma once

#include "strix/engine_profile.hpp"
#include "strix/env_flags.hpp"
#include "strix/exec/cohort_limits.hpp"
#include "strix/exec/width_graph_lru.hpp"
#include "strix/serve/fixed_spec_round.hpp"
#include "strix/serve/proposal_depth.hpp"
#include "strix/serve/resident_append_kind.hpp"
#include "strix/serve/round_chain.hpp"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <span>
#include <utility>

namespace strix::serve {

// The chained served round (STRIX_SERVE_ROUND_CHAIN) implies it too: its successor then binds through slot-indirect
// replay rings, so its round program is one per lane count instead of one per lane set (an explicit 0 still wins).
[[nodiscard]] inline bool speculative_replay_enabled(profile::Name tier) {
    static const ImpliedSwitch control("STRIX_SERVE_SPECULATIVE_REPLAY");
    return control.value(FixedSpecRound::implied(tier) || RoundChain::requested()) && (tier == profile::Name::fast || tier == profile::Name::turbo);
}

[[nodiscard]] inline bool speculative_replay_trace() {
    static const bool enabled = envcfg::flag("STRIX_SERVE_SPECULATIVE_REPLAY_TRACE", false, EnvFlagMatch::exact);
    return enabled;
}

// The switch without the tier: the serving owner's startup warm trial asks
// it before it knows which route a backend resolved.
[[nodiscard]] inline bool speculative_replay_requested() {
    return envcfg::flag("STRIX_SERVE_SPECULATIVE_REPLAY", FixedSpecRound::active(), EnvFlagMatch::exact);
}

// True while the serving owner runs its startup replay warm trial, so the
// warm receipt can say whether the ladder was recorded before listening.
inline bool& speculative_replay_startup_flag() noexcept {
    static bool startup = false;
    return startup;
}
[[nodiscard]] inline bool speculative_replay_startup() noexcept { return speculative_replay_startup_flag(); }

// Record the whole bounded ladder on the first eligible pass of a launch
// epoch, so no later live step pays a capture. The serving owner makes that
// pass a startup trial (CohortDecoder::warm_speculative_replay).
[[nodiscard]] inline bool speculative_replay_warm() {
    static const bool enabled = envcfg::flag("STRIX_SERVE_SPECULATIVE_REPLAY_WARM", true, EnvFlagMatch::exact);
    return enabled;
}

// A replayed draft pass pads its live lanes to a rung of the one verify-row
// ladder (padded_verify_width); the capacity is the top rung. The rung, not
// the live count, names the executable, so the key space is finite.
[[nodiscard]] constexpr unsigned replay_lane_rung(unsigned live, unsigned capacity) noexcept {
    capacity = std::min(capacity, exec::kCohortTableMaxRows);
    if (live == 0U || live > capacity) return 0U;
    const auto rung = padded_verify_width(live, capacity);
    return padded_verify_width(rung, exec::kCohortTableMaxRows) == rung ? rung : capacity;
}

[[nodiscard]] constexpr unsigned replay_lane_rungs(unsigned capacity) noexcept {
    capacity = std::min(capacity, exec::kCohortTableMaxRows);
    unsigned rungs = 0U;
    for (unsigned live = 1U, last = 0U; live <= capacity; ++live) {
        const auto rung = replay_lane_rung(live, capacity);
        rungs += rung != last ? 1U : 0U;
        last = rung;
    }
    return rungs;
}

// Compile-time ceiling of a ladder-bounded cache (the runtime limit is the ladder).
inline constexpr std::size_t kSpeculativeReplayLadderCeiling = 128U;

// Every (rung, depth) a draft pass can name: the cache holds all of them.
[[nodiscard]] constexpr std::size_t replay_draft_ladder(unsigned lane_capacity, unsigned max_depth) noexcept {
    return std::size_t{replay_lane_rungs(lane_capacity)} * max_depth;
}

inline constexpr std::uint64_t kIndirectDraftShape = std::uint64_t{1} << 62U;

// Draft passes retain the eager block and head widths. A shape names their
// lane count and ordered head depths; the lane identities live in device data.
inline constexpr std::size_t kReplayDraftPasses = 7U;

[[nodiscard]] constexpr std::uint64_t indirect_draft_shape(unsigned lanes, std::span<const unsigned> depths) {
    if (lanes == 0U || lanes > 65535U || depths.empty() || depths.size() > kReplayDraftPasses) return 0U;
    auto shape = kIndirectDraftShape | lanes;
    unsigned shift = 16U;
    for (const auto depth : depths) {
        if (depth == 0U || depth > 63U) return 0U;
        shape |= std::uint64_t{depth} << shift;
        shift += 6U;
    }
    return shape;
}

[[nodiscard]] constexpr bool is_indirect_draft_shape(std::uint64_t shape) {
    return (shape & kIndirectDraftShape) != 0U;
}

struct StagedDraftReplayKey {
    unsigned blocks;
    unsigned depth;
    std::uint64_t target;
    std::uint64_t weights = 0U;
    std::uint64_t launch = 0U;
    bool sampled = false;
    ResidentDraftProjectionBinding projection{};
    ResidentDraftLaunchBinding native_projection{};
    bool operator==(const StagedDraftReplayKey&) const = default;
};

enum class SpeculativeReplayResult { capture, replay, capacity, capture_failed, unavailable, binding_mismatch };

struct SpeculativeReplayCounts {
    std::uint64_t capture = 0U, replay = 0U, capacity = 0U, failed = 0U, unavailable = 0U, mismatch = 0U;
    std::uint64_t live_lanes = 0U, padded_lanes = 0U;
    [[nodiscard]] constexpr std::uint64_t submissions() const noexcept {
        return capture + replay + capacity + failed + unavailable + mismatch;
    }
};

inline constexpr std::uint64_t kSpeculativeReplayReceiptPeriod = 512U;

inline void print_speculative_replay_receipt(const char* route, const SpeculativeReplayCounts& counts,
                                             std::size_t ladder, std::size_t limit) {
    const auto total = counts.submissions();
    std::fprintf(stderr,
        "strix-speculative-replay-receipt/v1 route=%s ladder=%zu limit=%zu submissions=%llu replay=%llu capture=%llu "
        "capacity=%llu failed=%llu unavailable=%llu mismatch=%llu hit=%.4f live_lanes=%llu padded_lanes=%llu\n",
        route, ladder, limit, static_cast<unsigned long long>(total), static_cast<unsigned long long>(counts.replay),
        static_cast<unsigned long long>(counts.capture), static_cast<unsigned long long>(counts.capacity),
        static_cast<unsigned long long>(counts.failed), static_cast<unsigned long long>(counts.unavailable),
        static_cast<unsigned long long>(counts.mismatch), total == 0U ? 0.0 : static_cast<double>(counts.replay) / static_cast<double>(total),
        static_cast<unsigned long long>(counts.live_lanes), static_cast<unsigned long long>(counts.padded_lanes));
}

[[nodiscard]] constexpr const char* speculative_replay_result(SpeculativeReplayResult result) {
    switch (result) {
    case SpeculativeReplayResult::capture: return "capture:new-key";
    case SpeculativeReplayResult::replay: return "replay";
    case SpeculativeReplayResult::capacity: return "eager:key-capacity";
    case SpeculativeReplayResult::capture_failed: return "eager:capture-failed";
    case SpeculativeReplayResult::unavailable: return "eager:key-unavailable";
    case SpeculativeReplayResult::binding_mismatch: return "eager:binding-mismatch";
    }
    return "eager:unknown";
}

// A burst of novel shapes cannot evict useful executables or cause repeated
// recording. Failed entries occupy their slot too; a failed capture is retried
// once, then the key runs eagerly for this owner and launch epoch. An owner
// whose keys form a finite ladder bounds the cache to ladder x bindings; only
// a compile-time ceiling below that product allows capacity misses.
template <class Key, class Backend, std::size_t Capacity>
class SpeculativeReplayCache {
    struct Entry {
        Backend backend;
        bool attempted = false;
        bool installed = false;
        unsigned failures = 0U;
    };
    static constexpr unsigned kCaptureAttempts = 2U;

public:
    explicit SpeculativeReplayCache(std::size_t limit = Capacity) noexcept : cache_(limit), limit_(clamp(limit)) {}

    // Drops captured executables; the owner retires their work first.
    void bound(std::size_t limit) noexcept {
        limit_ = clamp(limit);
        cache_.reset_limit(limit_);
    }

    template <class Submit>
    SpeculativeReplayResult submit(const Key& key, Submit&& submit_graph) {
        const auto result = submit_once(key, submit_graph);
        count(result);
        return result;
    }

    // A physical round bucket owns one executable. A binding that would
    // change its launches can still run eagerly without evicting it.
    template <class SameBucket, class Submit>
    SpeculativeReplayResult submit_bound(const Key& key, SameBucket&& same_bucket, Submit&& submit_graph) {
        if (cache_.most_recent_if([&](const Key& seen) { return same_bucket(seen, key) && seen != key; })) {
            count(SpeculativeReplayResult::binding_mismatch);
            return SpeculativeReplayResult::binding_mismatch;
        }
        return submit(key, std::forward<Submit>(submit_graph));
    }

    [[nodiscard]] bool contains(const Key& key) const {
        return cache_.most_recent_if([&](const Key& seen) { return seen == key; }) != nullptr;
    }

    void count_lanes(std::uint64_t live, std::uint64_t padded) noexcept {
        counts_.live_lanes += live;
        counts_.padded_lanes += padded;
    }

    [[nodiscard]] const SpeculativeReplayCounts& counts() const noexcept { return counts_; }
    [[nodiscard]] std::size_t limit() const noexcept { return limit_; }
    [[nodiscard]] std::size_t size() const noexcept { return cache_.size(); }
    [[nodiscard]] bool receipt_due() const noexcept {
        const auto total = counts_.submissions();
        return total != 0U && total % kSpeculativeReplayReceiptPeriod == 0U;
    }

    void reset(std::uint64_t epoch) {
        if (epoch_ == epoch) return;
        cache_.clear();
        epoch_ = epoch;
    }

private:
    static constexpr std::size_t clamp(std::size_t limit) noexcept {
        return std::clamp(limit, std::size_t{1U}, Capacity);
    }

    template <class Submit>
    SpeculativeReplayResult submit_once(const Key& key, Submit& submit_graph) {
        if (cache_.size() == limit_ && !contains(key)) return SpeculativeReplayResult::capacity;
        auto& entry = cache_.touch(key);
        // A failed capture is retried once (the first attempt can meet
        // first-use allocation or a concurrent capture); then it stays eager
        // for this owner and launch epoch.
        if (entry.attempted && !entry.installed && entry.failures >= kCaptureAttempts)
            return SpeculativeReplayResult::unavailable;
        const auto before = [&] {
            if constexpr (requires { entry.backend.instantiations(); }) return entry.backend.instantiations();
            else return unsigned{entry.installed};
        }();
        entry.attempted = true;
        entry.installed = submit_graph(entry.backend);
        if (!entry.installed) {
            ++entry.failures;
            return SpeculativeReplayResult::capture_failed;
        }
        if constexpr (requires { entry.backend.instantiations(); })
            return entry.backend.instantiations() != before ? SpeculativeReplayResult::capture : SpeculativeReplayResult::replay;
        return before != 0U ? SpeculativeReplayResult::replay : SpeculativeReplayResult::capture;
    }

    void count(SpeculativeReplayResult result) noexcept {
        switch (result) {
        case SpeculativeReplayResult::capture: ++counts_.capture; break;
        case SpeculativeReplayResult::replay: ++counts_.replay; break;
        case SpeculativeReplayResult::capacity: ++counts_.capacity; break;
        case SpeculativeReplayResult::capture_failed: ++counts_.failed; break;
        case SpeculativeReplayResult::unavailable: ++counts_.unavailable; break;
        case SpeculativeReplayResult::binding_mismatch: ++counts_.mismatch; break;
        }
    }

    exec::WidthGraphLru<Key, Entry, Capacity> cache_;
    std::size_t limit_;
    std::uint64_t epoch_ = 0U;
    SpeculativeReplayCounts counts_{};
};

[[nodiscard]] constexpr bool speculative_replay_launched(SpeculativeReplayResult result) {
    return result == SpeculativeReplayResult::capture || result == SpeculativeReplayResult::replay;
}

}  // namespace strix::serve
