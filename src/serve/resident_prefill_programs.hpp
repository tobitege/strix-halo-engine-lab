#pragma once

#include "strix/device/runtime.hpp"
#include "strix/env_flags.hpp"
#include "strix/exec/width_graph_lru.hpp"

#include <array>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <optional>

#if defined(__CUDACC__) && !defined(__HIPCC__) && __has_include(<nvtx3/nvToolsExt.h>)
#include <nvtx3/nvToolsExt.h>
#define STRIX_PREFILL_NVTX 1
#endif

#if defined(__HIPCC__)
#define STRIX_PREFILL_RT(name) hip##name
#else
#define STRIX_PREFILL_RT(name) cuda##name
#endif

namespace strix::serve {

inline bool resident_prefill_pinned() noexcept {
    static const bool enabled = envcfg::flag("STRIX_RESIDENT_PREFILL_PINNED", false, EnvFlagMatch::exact);
    return enabled;
}

inline bool resident_prefill_graph() noexcept {
    static const bool enabled = envcfg::flag("STRIX_RESIDENT_PREFILL_GRAPH", false, EnvFlagMatch::exact);
    return enabled;
}

inline bool resident_prefill_live_positions() noexcept {
#if defined(__HIPCC__)
    return false;
#else
    static const bool enabled = envcfg::flag("STRIX_RESIDENT_PREFILL_LIVE_POSITIONS", false, EnvFlagMatch::exact);
    return enabled && resident_prefill_graph() && resident_prefill_pinned();
#endif
}

inline bool resident_prefill_receipt() noexcept {
    static const bool enabled = envcfg::flag("STRIX_RESIDENT_PREFILL_RECEIPT", false, EnvFlagMatch::exact);
    return enabled;
}

inline bool resident_prefill_events() noexcept {
    static const bool enabled = envcfg::flag("STRIX_RESIDENT_PREFILL_EVENTS", false, EnvFlagMatch::exact);
    return enabled;
}

struct ResidentPrefillMemberBinding {
    const void* state{};
    const void* taps{};
    std::size_t tap_words{};
    unsigned position{};
    unsigned rows{};
    bool operator==(const ResidentPrefillMemberBinding&) const noexcept = default;
};

inline constexpr unsigned kResidentPrefillGraphMaxMembers = 64U;

struct ResidentPrefillProgramKey {
    unsigned rows{};
    unsigned members{};
    unsigned kv_form{};
    unsigned first_visit{};
    unsigned last_visit{};
    unsigned format{};
    bool grouped{};
    bool live_positions{};
    std::array<ResidentPrefillMemberBinding, kResidentPrefillGraphMaxMembers> lanes{};
    bool operator==(const ResidentPrefillProgramKey&) const noexcept = default;
};

inline constexpr unsigned kResidentPrefillGraphMaxRows = 4096U;

// These timestamps share the compute stream and are read only after the
// existing pass completion. An interval includes gaps in stream submission.
class ResidentPrefillEvents {
public:
    enum Mark : unsigned { begin, forward_begin, forward_end, status_end, count };

    ResidentPrefillEvents() noexcept {
        for (auto& event : events_) {
            if (STRIX_PREFILL_RT(EventCreate)(&event) != STRIX_PREFILL_RT(Success)) {
                (void)STRIX_PREFILL_RT(GetLastError)();
                return;
            }
        }
        ready_ = true;
    }

    ~ResidentPrefillEvents() {
        for (const auto event : events_)
            if (event) (void)STRIX_PREFILL_RT(EventDestroy)(event);
    }

    ResidentPrefillEvents(const ResidentPrefillEvents&) = delete;
    ResidentPrefillEvents& operator=(const ResidentPrefillEvents&) = delete;

    [[nodiscard]] bool mark(Mark point, device::native::Stream stream) const noexcept {
        return ready_ && STRIX_PREFILL_RT(EventRecord)(events_[point], stream) == STRIX_PREFILL_RT(Success);
    }

    [[nodiscard]] double elapsed(unsigned marked, Mark from, Mark to) const noexcept {
        if (!(marked & (1U << from)) || !(marked & (1U << to))) return -1.0;
        float value{};
        return STRIX_PREFILL_RT(EventElapsedTime)(&value, events_[from], events_[to]) == STRIX_PREFILL_RT(Success)
            ? static_cast<double>(value) : -1.0;
    }

private:
    std::array<STRIX_PREFILL_RT(Event_t), count> events_{};
    bool ready_{};
};

class ResidentPrefillPrograms {
    struct Entry {
        Entry() noexcept : graph{}, copy_calls(0U), copy_bytes(0U) {}
        device::native::StepGraph graph;
        std::size_t copy_calls;
        std::size_t copy_bytes;
    };
    using Stats = device::native::TransferStats;

public:
    class Pass {
    public:
        Pass(ResidentPrefillPrograms& programs, device::native::Stream stream, unsigned rows,
             unsigned members, const char* model, bool active, const char* segment)
            : owner_(active ? &programs : nullptr), stream_(stream), rows_(rows), members_(members),
              model_(model), segment_(segment),
              receipt_(active && (resident_prefill_receipt() || resident_prefill_events())) {
            if (!owner_) return;
            owner_->pass_ = this;
            if (receipt_) {
                transfers_.emplace(&stats_);
                start_ = Stats::Clock::now();
#if defined(STRIX_PREFILL_NVTX)
                nvtxRangePushA("strix-resident-prefill");
#endif
            }
            if (resident_prefill_events()) {
                if (!owner_->events_) owner_->events_.emplace();
                mark(ResidentPrefillEvents::begin);
            }
        }

        ~Pass() {
            if (!owner_) return;
            owner_->pass_ = nullptr;
            if (!receipt_) return;
#if defined(STRIX_PREFILL_NVTX)
            nvtxRangePop();
#endif
            const auto elapsed = Stats::Clock::now() - start_;
            const auto& up = stats_.copies[Stats::upload];
            const auto& down = stats_.copies[Stats::download];
            const auto& local = stats_.copies[Stats::local];
            const auto& other = stats_.copies[Stats::other];
            const auto& events = owner_->events_;
            using enum ResidentPrefillEvents::Mark;
            const auto gpu = [&](ResidentPrefillEvents::Mark from, ResidentPrefillEvents::Mark to) {
                return events ? events->elapsed(marked_, from, to) : -1.0;
            };
            std::fprintf(stderr,
                "strix-resident-prefill/v1 model=%s backend=%s rows=%u members=%u segment=%s route=%s captures=%u "
                "graph_launches=%u replays=%u graph_nodes=%zu graph_kernels=%zu graph_memcpy_nodes=%zu "
                "live_positions=%u format=%u kv_form=%u "
                "graph_copy_calls=%zu graph_copy_bytes=%zu "
                "h2d_calls=%zu h2d_bytes=%zu h2d_api_ms=%.3f d2h_calls=%zu d2h_bytes=%zu d2h_api_ms=%.3f "
                "d2d_calls=%zu d2d_bytes=%zu d2d_api_ms=%.3f other_copy_calls=%zu other_copy_bytes=%zu "
                "wall_ms=%.3f host_ms=%.3f explicit_wait_ms=%.3f waits=%zu "
                "stream_input_ms=%.3f stream_forward_ms=%.3f stream_status_ms=%.3f\n",
                model_,
#if defined(__HIPCC__)
                "hip",
#else
                "cuda",
#endif
                rows_, members_, segment_, route_, captures_, launches_, replays_, nodes_, kernels_, memcpy_nodes_,
                live_positions_, format_, kv_form_, graph_copies_, graph_bytes_,
                up.calls, up.bytes, ms(up.host_time), down.calls, down.bytes, ms(down.host_time),
                local.calls, local.bytes, ms(local.host_time), other.calls, other.bytes,
                ms(elapsed), ms(elapsed - stats_.wait_time), ms(stats_.wait_time), stats_.waits,
                gpu(begin, forward_begin), gpu(forward_begin, forward_end), gpu(forward_end, status_end));
        }

        Pass(const Pass&) = delete;
        Pass& operator=(const Pass&) = delete;

        void mark(ResidentPrefillEvents::Mark point) noexcept {
            if (owner_ && owner_->events_ && owner_->events_->mark(point, stream_))
                marked_ |= 1U << point;
        }

    private:
        friend class ResidentPrefillPrograms;
        static double ms(Stats::Clock::duration duration) noexcept {
            return std::chrono::duration<double, std::milli>(duration).count();
        }
        ResidentPrefillPrograms* owner_;
        device::native::Stream stream_;
        unsigned rows_, members_;
        const char* model_;
        const char* segment_;
        bool receipt_;
        Stats::Clock::time_point start_{};
        Stats stats_;
        std::optional<device::native::TransferScope> transfers_;
        const char* route_ = "eager";
        unsigned marked_{}, captures_{}, launches_{}, replays_{}, live_positions_{}, format_{}, kv_form_{};
        std::size_t nodes_{}, kernels_{}, memcpy_nodes_{}, graph_copies_{}, graph_bytes_{};
    };

    [[nodiscard]] bool active() const noexcept { return pass_ != nullptr; }
    [[nodiscard]] bool capturing() const noexcept { return capturing_; }
    [[nodiscard]] const std::uint32_t* capture_position(unsigned offset = 0U) const noexcept {
        return positions_ ? positions_ + offset : nullptr;
    }

    [[nodiscard]] std::uint64_t replays() const noexcept { return replays_; }

    void mark_status() noexcept {
        if (pass_) pass_->mark(ResidentPrefillEvents::status_end);
    }

    // Only the forward, with device-resident input, belongs to the graph.
    // The existing append owns masking, stage errors, finish and publication.
    template <class Work>
    void run(device::native::Stream stream, const ResidentPrefillProgramKey* key,
             const std::uint32_t* positions, Work&& work) {
        if (!pass_) {
            work();
            return;
        }
        pass_->mark(ResidentPrefillEvents::forward_begin);
        if (!key || !try_submit(stream, *key, positions, work)) work();
        pass_->mark(ResidentPrefillEvents::forward_end);
    }

private:
    template <class Work>
    bool try_submit(device::native::Stream stream, const ResidentPrefillProgramKey& key,
                    const std::uint32_t* positions, Work& work) {
        pass_->live_positions_ = key.live_positions ? 1U : 0U;
        pass_->format_ = key.format;
        pass_->kv_form_ = key.kv_form;
        const auto matches = [&](const ResidentPrefillProgramKey& candidate) { return candidate == key; };
        if (!programs_.most_recent_if(matches) && !std::exchange(warmup_.touch(key), true)) {
            pass_->route_ = "eager-warmup";
            return false;
        }
        auto& entry = programs_.touch(key);
        const auto captures = entry.graph.instantiations();
        if (pass_->receipt_) entry.graph.count_node_kinds();
        const auto nodes_before = entry.graph.submissions().nodes;
        Stats recording;
        const auto capture = [&] {
            struct Reset {
                ResidentPrefillPrograms& owner;
                ~Reset() {
                    owner.capturing_ = false;
                    owner.positions_ = nullptr;
                }
            } reset{*this};
            capturing_ = true;
            positions_ = positions;
            const device::native::TransferScope copies(&recording);
            work();
        };
        if (!entry.graph.try_launch_resident(stream, key.rows, capture, kResidentPrefillGraphMaxRows)) {
            pass_->route_ = "eager-capture-unavailable";
            return false;
        }
        const bool installed = entry.graph.instantiations() != captures;
        if (installed) {
            for (const auto& copies : recording.copies) {
                entry.copy_calls += copies.calls;
                entry.copy_bytes += copies.bytes;
            }
        }
        pass_->route_ = installed ? "capture" : "replay";
        pass_->captures_ += installed ? 1U : 0U;
        ++pass_->launches_;
        pass_->replays_ += installed ? 0U : 1U;
        replays_ += installed ? 0U : 1U;
        pass_->nodes_ += entry.graph.submissions().nodes - nodes_before;
        pass_->kernels_ += entry.graph.node_kinds().kernels;
        pass_->memcpy_nodes_ += entry.graph.node_kinds().copies;
        pass_->graph_copies_ += entry.copy_calls;
        pass_->graph_bytes_ += entry.copy_bytes;
        return true;
    }

    exec::WidthGraphLru<ResidentPrefillProgramKey, bool, 2U * exec::kWidthGraphCacheEntries> warmup_;
    exec::WidthGraphLru<ResidentPrefillProgramKey, Entry, exec::kWidthGraphCacheEntries> programs_;
    std::optional<ResidentPrefillEvents> events_;
    Pass* pass_{};
    std::uint64_t replays_{};
    const std::uint32_t* positions_{};
    bool capturing_{};
};

}  // namespace strix::serve

#undef STRIX_PREFILL_RT
#undef STRIX_PREFILL_NVTX
