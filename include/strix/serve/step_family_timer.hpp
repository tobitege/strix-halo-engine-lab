#pragma once

// Per-kernel-family device timer of one serving round (STRIX_STEP_FAMILY_TIMER, default off). Backend-neutral half:
// the family table, the packed stamp arithmetic shared with the device stamp kernel, the window totals and the receipt
// line. The device half (strix/serve/step_family_timer_device.hpp, CUDA and HIP) launches one single-thread stamp
// kernel at each family boundary; the stamp reads the device clock (CUDA %globaltimer, HIP wall_clock64) and charges the
// interval since the previous stamp to the previous family. A stamp is an ordinary kernel launch, so it is captured as a
// kernel node and runs on every replay of a CUDA or HIP graph (the event-record marks of step_stage_clock.hpp are not:
// HIP has no external event-record nodes and graphs captured outside ForwardGraph::record never collected them).
// Off: every hook is one load of a function-local static and a branch.
//
// Values: 0 off; 1 family stamps; 2 also eager copies and clears (runtime.hpp copy/clear) as their own family.
// STRIX_STEP_FAMILY_TIMER_EVERY (default 32): rounds per receipt window.
// Receipt per window, one line on stderr:
//   strix-step-family/v1 window=W rounds=R round_ms=T device_ms=D <family>_ms=X <family>_launches=L <family>_stamps=S ... skipped=K
// <family>_ms is device wall time per round from that family's stamp to the next stamp (any family), so the families
// partition the stamped device timeline: their sum equals round_ms; device_ms = round_ms - host_ms. host_ms is round end -> next round begin (host gap
// plus any device work the host issues between rounds); setup_ms is round begin -> the first stamp of the round's
// device work (host preparation before its graph launches, unstamped eager setup). <family>_launches is graph nodes
// captured between a stamp of that family and the next stamp of the same capture, per round (kernels, copies and
// clears; stamps excluded); eager launches are not counted (0). Work on a second stream is charged to the family of the newest stamp at the time.

#include "strix/env_flags.hpp"

#include <array>
#include <cstdint>
#include <atomic>
#include <cstdio>
#include <mutex>
#include <string>

// A device compiler (nvcc / clang CUDA, or clang in HIP mode). A host test that only defines __CUDACC__ or
// __HIPCC__ over a runtime stub (tests/stubs/*) gets the host half and the no-op hooks.
#if (defined(__CUDACC__) && (defined(__NVCC__) || defined(__CUDA__))) || (defined(__HIPCC__) && defined(__HIP__))
#define STRIX_FAMILY_DEVICE 1
#else
#define STRIX_FAMILY_DEVICE 0
#endif

#if STRIX_FAMILY_DEVICE
#define STRIX_FAMILY_HD __host__ __device__
#else
#define STRIX_FAMILY_HD
#endif

namespace strix::serve {

enum class StepFamily : unsigned {
    host,           // round end -> next round begin
    setup,          // round begin -> first stamped device work (host round preparation, unstamped eager setup)
    other,          // verify inputs, embeddings, verify preparation, anything not stamped
    controller,     // AttnRes reads, norms, residual reads, loop controllers
    dense_proj,     // per-layer dense input projections (query / key / value / MoE input)
    attn_prologue,  // fused attention prologue (q/k/v projection, rope, KV append)
    attn_core,      // flash / split scan and planned merge
    attn_out,       // output gate and output projection
    conv_residual,  // post convolution and residual add
    moe_route,      // router logits and top-k
    moe_plan,       // CSR plan / materialize
    moe_experts,    // gather, gate_up, activation, down, combine
    head,           // final norm and LM head
    head_readout,   // after the LM head projection: greedy / argmax, status and score readback up to the next stamp
    sampler,        // sampling / greedy decision / acceptance
    drafter,        // drafter forward (all its layers, top-k and selector)
    drafter_head,   // the drafter's head projection (its own W6 head or the reused target head)
    recurrent,      // recurrent layers (gated delta / linear attention): projections, state update, output
    mixing,         // multi-stream residual mixing (hyper connections) and its projections
    shared_expert,  // the shared (always-on) expert FFN
    copies,         // eager copies and clears (level 2)
    count
};

inline constexpr unsigned kStepFamilies = static_cast<unsigned>(StepFamily::count);
inline constexpr std::array<const char*, kStepFamilies> step_family_names{
    "host", "setup", "other", "controller", "dense_proj", "attn_prologue", "attn_core", "attn_out", "conv_residual",
    "moe_route", "moe_plan", "moe_experts", "head", "head_readout", "sampler", "drafter", "drafter_head", "recurrent",
    "mixing", "shared_expert", "copies"};

// Device state, 64-bit words: [0] last stamp packed, then ticks, launches and stamps per family, then rounds.
inline constexpr unsigned kFamilyTicksAt = 1U, kFamilyLaunchesAt = kFamilyTicksAt + kStepFamilies,
                          kFamilyStampsAt = kFamilyLaunchesAt + kStepFamilies, kFamilyRoundsAt = kFamilyStampsAt + kStepFamilies,
                          kFamilyStateWords = kFamilyRoundsAt + 1U;
inline constexpr std::uint64_t kFamilyTickMask = (std::uint64_t{1} << 56U) - 1U;
// An interval longer than this (2^40 ticks: ~18 min of ns) is a stale stamp (idle server), not charged.
inline constexpr std::uint64_t kFamilyMaxInterval = std::uint64_t{1} << 40U;

// Packed stamp: 56 clock bits, 8 family bits. Never 0 for a real stamp (the family field holds family + 1).
STRIX_FAMILY_HD inline constexpr std::uint64_t step_family_pack(std::uint64_t ticks, unsigned family) {
    return ((ticks & kFamilyTickMask) << 8U) | static_cast<std::uint64_t>((family + 1U) & 0xFFU);
}
struct StepFamilyInterval {
    unsigned family;   // kStepFamilies: nothing to charge
    std::uint64_t ticks;
};
// The interval the stamp at `now` closes, given the previous packed stamp (0: none yet).
STRIX_FAMILY_HD inline constexpr StepFamilyInterval step_family_close(std::uint64_t previous, std::uint64_t now) {
    if (previous == 0U) return {kStepFamilies, 0U};
    const unsigned family = static_cast<unsigned>(previous & 0xFFU) - 1U;
    const std::uint64_t ticks = ((now & kFamilyTickMask) - (previous >> 8U)) & kFamilyTickMask;
    if (family >= kStepFamilies || ticks >= kFamilyMaxInterval) return {kStepFamilies, 0U};
    return {family, ticks};
}

struct StepFamilyTotals {
    std::array<std::uint64_t, kStepFamilies> ticks{}, launches{}, stamps{};
    std::uint64_t rounds = 0;

    static StepFamilyTotals from_words(const std::uint64_t* words) noexcept {
        StepFamilyTotals t;
        for (unsigned f = 0; f < kStepFamilies; ++f) {
            t.ticks[f] = words[kFamilyTicksAt + f];
            t.launches[f] = words[kFamilyLaunchesAt + f];
            t.stamps[f] = words[kFamilyStampsAt + f];
        }
        t.rounds = words[kFamilyRoundsAt];
        return t;
    }
    [[nodiscard]] StepFamilyTotals since(const StepFamilyTotals& before) const noexcept {
        StepFamilyTotals d;
        for (unsigned f = 0; f < kStepFamilies; ++f) {
            d.ticks[f] = ticks[f] - before.ticks[f];
            d.launches[f] = launches[f] - before.launches[f];
            d.stamps[f] = stamps[f] - before.stamps[f];
        }
        d.rounds = rounds - before.rounds;
        return d;
    }
};

// Host model of one stamp (the device kernel does the same with atomics): used by the host test and as the contract.
inline void step_family_fold(std::uint64_t* words, unsigned family, std::uint64_t now, unsigned launch_family,
                             std::uint64_t launches, bool round) noexcept {
    const auto closed = step_family_close(words[0], now);
    words[0] = step_family_pack(now, family);
    if (closed.family < kStepFamilies) words[kFamilyTicksAt + closed.family] += closed.ticks;
    if (launches != 0U && launch_family < kStepFamilies) words[kFamilyLaunchesAt + launch_family] += launches;
    if (family < kStepFamilies) ++words[kFamilyStampsAt + family];
    if (round) ++words[kFamilyRoundsAt];
}

// The receipt line of one window (`delta`: totals of the window; ticks_per_ms: 1e6 for a ns clock).
inline std::string step_family_line(std::uint64_t window, const StepFamilyTotals& delta, double ticks_per_ms,
                                    std::uint64_t skipped) {
    const double rounds = delta.rounds == 0U ? 1.0 : static_cast<double>(delta.rounds);
    const double scale = ticks_per_ms > 0.0 ? 1.0 / (ticks_per_ms * rounds) : 0.0;
    double total = 0.0;
    for (const auto t : delta.ticks) total += static_cast<double>(t);
    std::string out = "strix-step-family/v1 window=" + std::to_string(window);
    char buf[160];
    const double host = static_cast<double>(delta.ticks[static_cast<unsigned>(StepFamily::host)]);
    std::snprintf(buf, sizeof buf, " rounds=%llu round_ms=%.3f device_ms=%.3f",
                  static_cast<unsigned long long>(delta.rounds), total * scale, (total - host) * scale);
    out += buf;
    for (unsigned f = 0; f < kStepFamilies; ++f) {
        std::snprintf(buf, sizeof buf, " %s_ms=%.3f %s_launches=%.1f %s_stamps=%.1f", step_family_names[f],
                      static_cast<double>(delta.ticks[f]) * scale, step_family_names[f],
                      static_cast<double>(delta.launches[f]) / rounds, step_family_names[f],
                      static_cast<double>(delta.stamps[f]) / rounds);
        out += buf;
    }
    std::snprintf(buf, sizeof buf, " skipped=%llu", static_cast<unsigned long long>(skipped));
    out += buf;
    return out;
}

// 0 off, 1 families, 2 families + eager copies. Read once.
inline unsigned step_family_timer_level() noexcept {
    static const unsigned level = [] {
        try {
            const int v = envcfg::integer("STRIX_STEP_FAMILY_TIMER", 0);
            return v <= 0 ? 0U : v >= 2 ? 2U : 1U;
        } catch (...) {
            return 0U;
        }
    }();
    return level;
}

// Bound by the device half at its first stamp: round boundaries and the totals read (host TUs reach the device clock
// through these; no device code in a host TU).
struct StepFamilyHooks {
    void* context = nullptr;
    void (*round_begin)(void*) = nullptr;
    void (*round_end)(void*) = nullptr;
    // Copies the device totals (synchronous copy, at a host point between rounds); false when unavailable.
    bool (*read)(void*, StepFamilyTotals&, double& ticks_per_ms, std::uint64_t& skipped) = nullptr;
    std::atomic<bool> bound{false};  // set (release) once the fields above are written; readers acquire it first
};
inline StepFamilyHooks& step_family_hooks() noexcept {
    static StepFamilyHooks hooks;
    return hooks;
}

// Window of rounds on the host: one receipt line per `every` rounds.
class StepFamilyWindow {
public:
    explicit StepFamilyWindow(std::uint32_t every) : every_(every == 0U ? 1U : every) {}
    // Returns the receipt line when this round closes a window (empty otherwise).
    std::string round_end() {
        auto& hooks = step_family_hooks();
        if (!hooks.bound.load(std::memory_order_acquire)) return {};
        if (hooks.round_end) hooks.round_end(hooks.context);
        if (++pending_ < every_ || !hooks.read) return {};
        pending_ = 0;
        StepFamilyTotals now;
        double ticks_per_ms = 0.0;
        std::uint64_t skipped = 0;
        if (!hooks.read(hooks.context, now, ticks_per_ms, skipped)) return {};
        const auto line = step_family_line(window_++, now.since(last_), ticks_per_ms, skipped - last_skipped_);
        last_ = now;
        last_skipped_ = skipped;
        return line;
    }

private:
    std::uint32_t every_;
    std::uint32_t pending_ = 0;
    std::uint64_t window_ = 0, last_skipped_ = 0;
    StepFamilyTotals last_{};
};

// Serving loop hooks (host TUs): around one round (cohort step).
inline void step_family_round_begin() noexcept {
    if (step_family_timer_level() == 0U) return;
    auto& hooks = step_family_hooks();
    if (hooks.bound.load(std::memory_order_acquire) && hooks.round_begin) hooks.round_begin(hooks.context);
}
inline void step_family_round_end() noexcept {
    if (step_family_timer_level() == 0U) return;
    try {
        static StepFamilyWindow window(static_cast<std::uint32_t>(envcfg::integer("STRIX_STEP_FAMILY_TIMER_EVERY", 32)));
        static std::mutex window_mutex;  // serving threads may close rounds concurrently
        std::string line;
        {
            std::lock_guard lock(window_mutex);
            line = window.round_end();
        }
        if (!line.empty()) std::fprintf(stderr, "%s\n", line.c_str());
    } catch (...) {
    }
}

}  // namespace strix::serve

#if !STRIX_FAMILY_DEVICE
namespace strix::serve {
// Host compilers: no device stamps.
template <class Stream>
inline void step_family(StepFamily, Stream) noexcept {}
inline void step_family_prepare() noexcept {}
struct StepFamilyCopyScope {
    template <class Stream>
    explicit StepFamilyCopyScope(Stream) noexcept {}
};
}  // namespace strix::serve
#endif
