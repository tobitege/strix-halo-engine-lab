#pragma once
// Dispatch keepalive: a doorbell on a private queue at a fixed period while a step is in flight.
// Measured on gfx1151 (no-model bench, one in-order stream, the host enqueued ahead and idle): a dependent dispatch
// that waits behind a kernel running longer than about 50 us starts 6.1-10.7 us after it ends instead of the
// 1.6 us floor, unless some queue receives a doorbell during the wait. A one-workgroup dispatch on another stream
// every 30-50 us restores the floor on every pair and leaves dependent short kernels at the floor. A host stream
// query or an event record on an idle stream does not ring a doorbell and does not help. The tick is not free: at
// 25 us the step's own kernels ran longer (DeepSeek V4.1 pair decode, kernel time +0.3 ms/step at 1 row, +1.1 at 8),
// so the period is the longest one that still keeps every wait below the wake threshold.
// Engines whose host runs ahead of the device (the step enqueued long before it runs) arm a Scope while the step is
// in flight. Scheduling only: no kernel of the step, no byte and no order of the step changes.
// Home: shared (host shared policy + thread; backend bodies in hip_dispatch_keepalive.hpp).
// Control: STRIX_DISPATCH_KEEPALIVE_US = period in microseconds (0 = off); unset = the backend binding's default.
#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <cstdlib>
#include <mutex>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>
#include <utility>

#if defined(__linux__)
#include <sys/prctl.h>
#endif

namespace strix::device {

inline constexpr std::uint32_t kKeepaliveMaxPeriodUs = 1000U;

struct KeepalivePolicy {
    std::uint32_t period_us = 0;  // 0 = off
    const char* source = "backend";
    [[nodiscard]] bool on() const noexcept { return period_us != 0U; }
};

// text: the STRIX_DISPATCH_KEEPALIVE_US value (nullptr or "" = unset); backend_default_us: the binding's default.
[[nodiscard]] inline KeepalivePolicy resolve_dispatch_keepalive(std::uint32_t backend_default_us, const char* text) {
    if (text == nullptr || *text == '\0') return {backend_default_us <= kKeepaliveMaxPeriodUs ? backend_default_us : 0U, "backend"};
    char* end = nullptr;
    const unsigned long value = std::strtoul(text, &end, 10);
    if (end == text || *end != '\0' || value > kKeepaliveMaxPeriodUs)
        throw std::invalid_argument(std::string("STRIX_DISPATCH_KEEPALIVE_US: expected 0..") + std::to_string(kKeepaliveMaxPeriodUs) +
                                    " (microseconds, 0 = off), got '" + text + "'");
    return {static_cast<std::uint32_t>(value), "STRIX_DISPATCH_KEEPALIVE_US"};
}

// "dispatch keepalive: period=40us (default)" / "dispatch keepalive: off (STRIX_DISPATCH_KEEPALIVE_US)".
[[nodiscard]] inline std::string keepalive_receipt(const KeepalivePolicy& policy) {
    const bool env = std::string_view(policy.source) != "backend";
    if (!policy.on()) return std::string("dispatch keepalive: off (") + (env ? policy.source : "backend default") + ")";
    return "dispatch keepalive: period=" + std::to_string(policy.period_us) + "us (" + (env ? policy.source : "default") + ")";
}

// Tick: callable returning bool (false = the backend refused; ticking stops, the owner's work is unaffected).
template<class Tick>
class DispatchKeepalive {
public:
    DispatchKeepalive(std::chrono::microseconds period, Tick tick) : period_(period), tick_(std::move(tick)) {
        if (period_.count() <= 0) throw std::invalid_argument("dispatch keepalive: period must be positive");
        thread_ = std::thread([this] { loop(); });
    }
    DispatchKeepalive(const DispatchKeepalive&) = delete;
    DispatchKeepalive& operator=(const DispatchKeepalive&) = delete;
    ~DispatchKeepalive() {
        {
            const std::lock_guard<std::mutex> lock(mutex_);
            stop_ = true;
        }
        cv_.notify_all();
        if (thread_.joinable()) thread_.join();
    }
    void arm() {
        {
            const std::lock_guard<std::mutex> lock(mutex_);
            ++armed_;
        }
        cv_.notify_all();
    }
    void disarm() {
        const std::lock_guard<std::mutex> lock(mutex_);
        if (armed_ != 0U) --armed_;
    }
    // Armed for the lifetime of the scope (nested scopes count).
    class Scope {
    public:
        explicit Scope(DispatchKeepalive* owner) : owner_(owner) { if (owner_) owner_->arm(); }
        Scope(const Scope&) = delete;
        Scope& operator=(const Scope&) = delete;
        Scope(Scope&& other) noexcept : owner_(std::exchange(other.owner_, nullptr)) {}
        Scope& operator=(Scope&&) = delete;
        ~Scope() { if (owner_) owner_->disarm(); }
    private:
        DispatchKeepalive* owner_;
    };
    [[nodiscard]] Scope scope() { return Scope(this); }
    [[nodiscard]] std::uint64_t ticks() const noexcept { return ticks_.load(std::memory_order_relaxed); }
    [[nodiscard]] bool failed() const noexcept { return failed_.load(std::memory_order_relaxed); }
    [[nodiscard]] std::chrono::microseconds period() const noexcept { return period_; }

private:
    using Clock = std::chrono::steady_clock;
    void loop() {
#if defined(__linux__)
        (void)prctl(PR_SET_TIMERSLACK, 1000UL, 0UL, 0UL, 0UL);  // 1 us: the default 50 us slack exceeds the period
#endif
        // Sleep to within `margin` of the tick, then spin: a late wake-up would leave a wait without a doorbell.
        const auto margin = std::min(period_ / 3, std::chrono::microseconds(10));
        std::unique_lock<std::mutex> lock(mutex_);
        while (!stop_) {
            cv_.wait(lock, [this] { return stop_ || (armed_ != 0U && !failed_.load(std::memory_order_relaxed)); });
            auto next = Clock::now();
            while (!stop_ && armed_ != 0U && !failed_.load(std::memory_order_relaxed)) {
                lock.unlock();
                next += period_;
                const auto now = Clock::now();
                if (next < now) next = now;  // never burst to catch up
                std::this_thread::sleep_until(next - margin);
                while (Clock::now() < next) {}
                lock.lock();
                if (stop_ || armed_ == 0U) continue;
                lock.unlock();
                const bool ok = tick_();
                ticks_.fetch_add(1U, std::memory_order_relaxed);
                if (!ok) failed_.store(true, std::memory_order_relaxed);
                lock.lock();
            }
        }
    }
    const std::chrono::microseconds period_;
    Tick tick_;
    std::mutex mutex_;
    std::condition_variable cv_;
    std::uint32_t armed_ = 0;
    bool stop_ = false;
    std::atomic<std::uint64_t> ticks_{0};
    std::atomic<bool> failed_{false};
    std::thread thread_;
};

}  // namespace strix::device
