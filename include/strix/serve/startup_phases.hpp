// Server start: one timing line per process, and independent host work overlapped with the weight load.
//
// StartupPhases: mark("name") closes the interval since the previous mark; line() gives
//   "<who> startup: transport 1012 ms, weights 32810 ms, ..., total 44120 ms"
// so a slow start names its phase (weight load, waiting for the peer rank, auxiliary assets, session admission)
// without a profiler. Every family's server can print it before its READY line.
//
// startup_overlap(work): host-only start work that does not depend on the model weights (reading an auxiliary
// model file, a tokenizer, a table) starts on its own thread before the weight load and is collected where it was
// done before. Same bytes, same order of device work; only the wall clock overlaps. STRIX_SERVE_STARTUP_OVERLAP=0
// keeps the serial form (the work runs at the collection point).
#pragma once

#include "strix/env_flags.hpp"
#include "strix/lever.hpp"

#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <functional>
#include <mutex>
#include <optional>
#include <future>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace strix::serve {

inline constexpr lever::Decl startup_overlap_lever{
    "serve-startup-overlap", "STRIX_SERVE_STARTUP_OVERLAP", lever::Exactness::bitwise, true, {}, {},
    "pair server start, auxiliary drafter read beside the weight load (docs/serving.md, server start)"};

[[nodiscard]] inline bool startup_overlap_enabled() { return lever::select(startup_overlap_lever, {}).on; }

// `work` must be host-only and independent of the caller's device state until get().
template <class Work>
[[nodiscard]] auto startup_overlap(Work&& work, bool enabled = startup_overlap_enabled()) {
    return std::async(enabled ? std::launch::async : std::launch::deferred, std::forward<Work>(work));
}

class StartupPhases {
public:
    using Clock = std::chrono::steady_clock;
    explicit StartupPhases(Clock::time_point origin = Clock::now()) : origin_(origin), last_(origin) {}
    void mark(std::string_view name, Clock::time_point now = Clock::now()) {
        phases_.emplace_back(std::string(name), ms(last_, now));
        last_ = now;
    }
    [[nodiscard]] std::string line(std::string_view who) const {
        std::string out(who);
        out += " startup:";
        for (const auto& [name, value] : phases_) out += " " + name + " " + std::to_string(value) + " ms,";
        out += " total " + std::to_string(ms(origin_, last_)) + " ms";
        return out;
    }
    [[nodiscard]] const std::vector<std::pair<std::string, long long>>& phases() const noexcept { return phases_; }

private:
    static long long ms(Clock::time_point a, Clock::time_point b) {
        return std::chrono::duration_cast<std::chrono::milliseconds>(b - a).count();
    }
    Clock::time_point origin_, last_;
    std::vector<std::pair<std::string, long long>> phases_;
};

// First listener and first committed token publication of a server process.
class StartupMilestones {
public:
    using Clock = StartupPhases::Clock;
    struct TimeToFirstToken {
        Clock::time_point ready, first_token;
        [[nodiscard]] double milliseconds() const noexcept {
            return std::chrono::duration<double, std::milli>(first_token - ready).count();
        }
    };

    [[nodiscard]] bool mark_ready(Clock::time_point now) {
        const std::lock_guard lock(mutex_);
        if (ready_) return false;
        ready_ = now;
        return true;
    }

    [[nodiscard]] std::optional<TimeToFirstToken> mark_first_token(Clock::time_point now) {
        if (complete_.load(std::memory_order_relaxed)) return std::nullopt;
        const std::lock_guard lock(mutex_);
        if (complete_.load(std::memory_order_relaxed) || !ready_ || now < *ready_) return std::nullopt;
        complete_.store(true, std::memory_order_relaxed);
        return TimeToFirstToken{*ready_, now};
    }

private:
    std::mutex mutex_;
    std::optional<Clock::time_point> ready_;
    std::atomic<bool> complete_{false};
};

[[nodiscard]] inline StartupMilestones& startup_milestones() {
    static StartupMilestones milestones;
    return milestones;
}

[[nodiscard]] inline bool startup_receipt_enabled() noexcept {
    static const bool enabled = env_flag_default_off("STRIX_SERVE_RECEIPT");
    return enabled;
}

[[nodiscard]] inline long long startup_stamp_ns(StartupPhases::Clock::time_point at) noexcept {
    return std::chrono::duration_cast<std::chrono::nanoseconds>(at.time_since_epoch()).count();
}

// Timestamp both ends because independent startup stages can overlap.
class StartupStage {
public:
    explicit StartupStage(const char* stage) noexcept : stage_(stage) {
        if (startup_receipt_enabled()) start_ = StartupPhases::Clock::now();
    }
    StartupStage(const StartupStage&) = delete;
    StartupStage& operator=(const StartupStage&) = delete;

    ~StartupStage() {
        if (!start_) return;
        const auto end = StartupPhases::Clock::now();
        const double elapsed_ms = std::chrono::duration<double, std::milli>(end - *start_).count();
        std::fprintf(stderr, "serve startup stage=%s begin_ns=%lld end_ns=%lld elapsed_ms=%.6f\n",
                     stage_, startup_stamp_ns(*start_), startup_stamp_ns(end), elapsed_ms);
    }

private:
    const char* stage_;
    std::optional<StartupPhases::Clock::time_point> start_;
};

template <class Work>
decltype(auto) measure_startup(const char* stage, Work&& work) {
    const StartupStage timer{stage};
    return std::invoke(std::forward<Work>(work));
}

// The auxiliary asset is host-only. Preserve auxiliary-first ordering in the serial arm.
template <class Auxiliary, class Primary>
[[nodiscard]] auto load_startup_assets(Auxiliary&& auxiliary, Primary&& primary,
                                       bool overlap = startup_overlap_enabled()) {
    if (!overlap) return std::pair{std::invoke(std::forward<Auxiliary>(auxiliary)),
                                   std::invoke(std::forward<Primary>(primary))};
    (void)startup_receipt_enabled();  // resolve on the caller before a device start gate can set environment variables
    auto pending = startup_overlap(std::forward<Auxiliary>(auxiliary), true);
    auto device = std::invoke(std::forward<Primary>(primary));
    return std::pair{pending.get(), std::move(device)};
}

inline void record_startup_ready() {
    if (!startup_receipt_enabled()) return;
    const auto now = StartupPhases::Clock::now();
    if (startup_milestones().mark_ready(now))
        std::fprintf(stderr, "serve startup ready_ns=%lld\n", startup_stamp_ns(now));
}

inline void record_startup_first_token() {
    if (!startup_receipt_enabled()) return;
    const auto first = startup_milestones().mark_first_token(StartupPhases::Clock::now());
    if (first)
        std::fprintf(stderr, "serve startup ready_ns=%lld first_token_ns=%lld ready_to_first_token_ms=%.6f\n",
                     startup_stamp_ns(first->ready), startup_stamp_ns(first->first_token), first->milliseconds());
}

}  // namespace strix::serve
