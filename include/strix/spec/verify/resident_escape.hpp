#pragma once

// Per-lane route choice between the resident block verify and the singleton
// chain (whose selector carries the plain arm and the lookup index). The
// resident route runs a fixed width; on weak prompts its accepted length does
// not pay for the width. This policy prices both routes with the lane's own
// measured emitted tokens per millisecond and returns the lane to the chain for
// a growing number of positions when the resident rate loses. A runtime
// refusal backs off the same way instead of repeating the attempt every step.
// Scheduling only: both routes verify against the target, so the ids are the
// target's choice; EXACT does not use it (the caller keeps it off there).

#include "strix/env_flags.hpp"

#include <algorithm>
#include <cstdint>

namespace strix::spec {

[[nodiscard]] inline bool resident_escape_enabled() {
    // Read once per decoder construction.
    return envcfg::flag("STRIX_SERVE_RESIDENT_ESCAPE", false, EnvFlagMatch::exact);
}

class ResidentEscape {
public:
    static constexpr std::uint32_t kWarmSteps = 8U;        // steady samples per route before a decision
    static constexpr std::uint64_t kFirstWindow = 32U;     // chain positions after the first escape or refusal
    static constexpr std::uint64_t kMaxWindow = 1024U;
    static constexpr double kMargin = 0.05;                // resident keeps the lane within 5 % of the chain
    static constexpr double kDecay = 0.125;

    // The resident route may run at this position.
    [[nodiscard]] bool allows(std::uint64_t position) const noexcept { return position >= retry_at_; }

    // A resident attempt was refused at runtime: the chain serves the next window.
    void refused(std::uint64_t position) noexcept {
        ++refusals_;
        back_off(position);
    }

    // One steady resident cycle: emitted tokens in ms. Returns true when the lane escapes.
    bool observe_resident(std::uint64_t position, std::uint32_t emitted, double ms) noexcept {
        if (!add(resident_, emitted, ms)) return false;
        if (resident_.samples < kWarmSteps) return false;
        // The chain has not been priced on this lane yet: one exploration window.
        if (chain_.samples < kWarmSteps) {
            if (explored_) return false;
            explored_ = true;
            retry_at_ = position + kFirstWindow;
            return true;
        }
        if (resident_.rate >= chain_.rate * (1.0 - kMargin)) {
            losses_ = 0U;
            return false;
        }
        ++losses_;
        back_off(position);
        resident_.samples = 0U;  // re-price the resident route after the window
        return true;
    }

    // One chain cycle (any arm, plain included) while the resident route waits.
    void observe_chain(std::uint32_t emitted, double ms) noexcept { (void)add(chain_, emitted, ms); }

    [[nodiscard]] std::uint32_t refusals() const noexcept { return refusals_; }
    [[nodiscard]] std::uint32_t escapes() const noexcept { return escapes_; }
    [[nodiscard]] double resident_rate() const noexcept { return resident_.rate; }
    [[nodiscard]] double chain_rate() const noexcept { return chain_.rate; }

private:
    struct Rate {
        double rate = 0.0;  // emitted tokens per ms, exponentially weighted
        std::uint32_t samples = 0U;
    };
    static bool add(Rate& r, std::uint32_t emitted, double ms) noexcept {
        if (emitted == 0U || !(ms > 0.0)) return false;
        const double x = static_cast<double>(emitted) / ms;
        r.rate = r.samples == 0U ? x : r.rate + kDecay * (x - r.rate);
        ++r.samples;
        return true;
    }
    void back_off(std::uint64_t position) noexcept {
        ++escapes_;
        const auto shift = std::min<std::uint32_t>(escapes_ - 1U, 5U);
        retry_at_ = position + std::min(kFirstWindow << shift, kMaxWindow);
    }

    Rate resident_{};
    Rate chain_{};
    std::uint64_t retry_at_ = 0U;
    std::uint32_t refusals_ = 0U;
    std::uint32_t escapes_ = 0U;
    std::uint32_t losses_ = 0U;
    bool explored_ = false;
};

}  // namespace strix::spec
