#pragma once

// Device stage clock of STRIX_SERVE_STEP_BUDGET (strix/serve/step_budget.hpp): timing events recorded on the issuing
// stream at stage boundaries, resolved later with a non-blocking query. No arithmetic, no graph node (a mark on a
// capturing stream is skipped), no wait. Without an active budget a mark is one null thread-local load.

#include "strix/serve/step_budget.hpp"

#if defined(__HIPCC__) || defined(__CUDACC__)
#include "strix/device/runtime.hpp"

#if defined(__HIPCC__)
#define STRIX_STAGE_RT(name) hip##name
#else
#define STRIX_STAGE_RT(name) cuda##name
#endif

#include <array>
#include <cstdint>
#include <memory>
#include <utility>
#include <vector>
namespace strix::serve {

class DeviceStageClock {
public:
    using Stream = device::native::Stream;
    using Event = STRIX_STAGE_RT(Event_t);
    static constexpr unsigned kSlots = 4U, kMarks = 512U;

    // In-graph marks of one captured graph (STRIX_SERVE_STEP_BUDGET_GRAPH): timing events recorded by external
    // event-record nodes, owned by the graph that captured them (ForwardGraph) and charged after each of its replays.
    struct GraphMarks {
        std::vector<Event> events;
        std::vector<StepStage> stages;
        std::uint64_t replay_seq = 0;
        GraphMarks() = default;
        GraphMarks(const GraphMarks&) = delete;
        GraphMarks& operator=(const GraphMarks&) = delete;
        ~GraphMarks() {
            for (auto event : events)
                if (event) (void)STRIX_STAGE_RT(EventDestroy)(event);
        }
    };
    using GraphMarksHandle = std::shared_ptr<GraphMarks>;

    static void mark(StepStage stage, Stream stream) noexcept {
        auto* budget = StepBudget::active();
        if (!budget && !collecting_) return;
        if (auto* clock = of_thread()) clock->record(budget, stage, stream);
    }

    // Around one capture on this thread (ForwardGraph::record): collects the marks issued on the capturing stream.
    // The events are created before the capture begins (the reserve), never inside it.
    // HIP: no external event-record nodes; its captured marks stay skipped (dev.skipped_capture).
    // Returns true when this call opened the collection (a nested capture leaves the outer one collecting).
    [[nodiscard]] static bool begin_capture() noexcept {
#if defined(__CUDACC__)
        if (collecting_ || !step_budget_graph_marks()) return false;
        auto* clock = of_thread();
        if (!clock) return false;
        try {
            if (!clock->fill_reserve()) return false;
            auto marks = std::make_shared<GraphMarks>();
            marks->events.reserve(kMarks);
            marks->stages.reserve(kMarks);
            clock->collect_ = std::move(marks);
        } catch (...) {
            return false;
        }
        collecting_ = true;
        return true;
#else
        return false;
#endif
    }
    [[nodiscard]] static GraphMarksHandle end_capture(bool opened) noexcept {
        if (!opened || !collecting_) return {};
        collecting_ = false;
        auto* clock = of_thread();
        if (!clock) return {};
        auto marks = std::move(clock->collect_);
        return marks && !marks->events.empty() ? marks : GraphMarksHandle{};
    }
    // Right after the graph launch: the replay is charged when the step's marks resolve.
    static void replayed(const GraphMarksHandle& marks) noexcept {
        auto* budget = StepBudget::active();
        if (!budget || !marks) return;
        if (auto* clock = of_thread()) {
            try {
                clock->note_replay(*budget, marks);
            } catch (...) {
                ++budget->device().graph_unmarked;
            }
        }
    }
    ~DeviceStageClock() {
        for (auto& slot : slots_)
            for (auto event : slot.events)
                if (event) (void)STRIX_STAGE_RT(EventDestroy)(event);
        for (auto event : reserve_)
            if (event) (void)STRIX_STAGE_RT(EventDestroy)(event);
    }

private:
    struct Replay {
        GraphMarksHandle marks;
        std::uint64_t seq = 0;
        unsigned launch_mark = 0;  // index of the slot's mark just before the launch
    };
    struct Slot {
        std::uint64_t step = 0, seq = 0;
        unsigned used = 0;
        bool pending = false;
        std::array<Event, kMarks> events{};
        std::array<StepStage, kMarks> stages{};
        std::vector<Replay> replays;
    };
    static inline thread_local bool collecting_ = false;

    static DeviceStageClock* of_thread() noexcept {
        static thread_local std::unique_ptr<DeviceStageClock> clock;
        static thread_local bool failed = false;
        if (!clock && !failed) {
            auto created = std::make_unique<DeviceStageClock>();
            if (created->create()) clock = std::move(created);
            else failed = true;
        }
        return clock.get();
    }

    bool create() noexcept {
        if (STRIX_STAGE_RT(GetDevice)(&device_) != STRIX_STAGE_RT(Success)) return fail();
        for (auto& slot : slots_)
            for (auto& event : slot.events)
                if (STRIX_STAGE_RT(EventCreate)(&event) != STRIX_STAGE_RT(Success)) return fail();
        return true;
    }
    static bool fail() noexcept {
        (void)STRIX_STAGE_RT(GetLastError)();
        return false;
    }

    static void idle_hook(void* self) noexcept {
        auto* clock = static_cast<DeviceStageClock*>(self);
        if (auto* budget = StepBudget::active(); budget && clock->last_stream_set_)
            clock->record(budget, StepStage::idle, clock->last_stream_);
    }
    static void end_hook(void* self) noexcept {
        auto* clock = static_cast<DeviceStageClock*>(self);
        if (auto* budget = StepBudget::active(); budget && clock->last_stream_set_)
            clock->record(budget, StepStage::between, clock->last_stream_);
    }

    bool fill_reserve() noexcept {
        while (reserve_.size() < kMarks) {
            Event event{};
            if (STRIX_STAGE_RT(EventCreate)(&event) != STRIX_STAGE_RT(Success)) return fail();
            reserve_.push_back(event);
        }
        return true;
    }
    // A mark on the capturing stream: one external event-record node (CUDA). HIP and an empty reserve leave it out.
    void collect(StepStage stage, Stream stream) noexcept {
#if defined(__CUDACC__)
        auto& marks = *collect_;
        if (marks.events.size() < kMarks && !reserve_.empty() &&
            cudaEventRecordWithFlags(reserve_.back(), stream, cudaEventRecordExternal) == cudaSuccess) {
            marks.events.push_back(reserve_.back());
            marks.stages.push_back(stage);
            reserve_.pop_back();
            return;
        }
        (void)cudaGetLastError();
#else
        (void)stage;
        (void)stream;
#endif
        ++unmarked_;
    }
    void note_replay(StepBudget& budget, const GraphMarksHandle& marks) {
        if (open_ == nullptr || open_->step != budget.step_id() || open_->used == 0U ||
            open_->stages[open_->used - 1U] != StepStage::graph) {
            ++budget.device().graph_unmarked;
            return;
        }
        open_->replays.push_back({marks, ++marks->replay_seq, open_->used - 1U});
    }
    void charge_replays(Slot& slot, StepBudgetDevice& device) {
        std::vector<float> gaps;
        for (auto& replay : slot.replays) {
            const auto& marks = *replay.marks;
            if (replay.seq != marks.replay_seq) {  // replayed again before this replay was read
                ++device.graph_overwritten;
                continue;
            }
            const auto n = marks.events.size();
            gaps.assign(n + 1U, -1.0F);
            const auto elapsed = [](Event from, Event to) {
                float ms = -1.0F;
                if (STRIX_STAGE_RT(EventElapsedTime)(&ms, from, to) != STRIX_STAGE_RT(Success)) {
                    (void)STRIX_STAGE_RT(GetLastError)();
                    return -1.0F;
                }
                return ms;
            };
            gaps[0] = elapsed(slot.events[replay.launch_mark], marks.events.front());
            for (std::size_t i = 1; i < n; ++i) gaps[i] = elapsed(marks.events[i - 1U], marks.events[i]);
            if (replay.launch_mark + 1U < slot.used) gaps[n] = elapsed(marks.events.back(), slot.events[replay.launch_mark + 1U]);
            charge_graph_replay(device, marks.stages, gaps);
        }
        slot.replays.clear();
    }
    void record(StepBudget* active, StepStage stage, Stream stream) noexcept {
        const auto begin = CohortHostStep::now();
        int current = -1;
        STRIX_STAGE_RT(StreamCaptureStatus) capture = STRIX_STAGE_RT(StreamCaptureStatusNone);
        if (STRIX_STAGE_RT(GetDevice)(&current) != STRIX_STAGE_RT(Success) || current != device_ ||
            STRIX_STAGE_RT(StreamIsCapturing)(stream, &capture) != STRIX_STAGE_RT(Success) ||
            capture != STRIX_STAGE_RT(StreamCaptureStatusNone)) {
            (void)STRIX_STAGE_RT(GetLastError)();
            if (collect_ && capture == STRIX_STAGE_RT(StreamCaptureStatusActive)) collect(stage, stream);
            if (active) {
                if (!collect_) ++active->device().skipped_capture;
                active->device().mark_host_ns += CohortHostStep::now() - begin;
            }
            return;
        }
        if (!active) return;
        auto& budget = *active;
        auto& device = budget.device();
        if (budget.hooks().context != this) budget.hooks() = {this, &idle_hook, &end_hook};
        if (open_ == nullptr || open_->step != budget.step_id()) open(budget);
        if (open_->used == kMarks) {
            ++device.overflow;
        } else if (STRIX_STAGE_RT(EventRecord)(open_->events[open_->used], stream) == STRIX_STAGE_RT(Success)) {
            open_->stages[open_->used++] = stage;
            ++device.marks;
            last_stream_ = stream;
            last_stream_set_ = true;
        } else {
            (void)STRIX_STAGE_RT(GetLastError)();
            ++device.skipped_capture;
        }
        device.mark_host_ns += CohortHostStep::now() - begin;
    }

    void open(StepBudget& budget) noexcept {
        if (open_ != nullptr) open_->pending = open_->used != 0U;
        resolve(budget.device());
        if (unmarked_ != 0U) budget.device().graph_unmarked += std::exchange(unmarked_, 0U);
        auto& next = slots_[(seq_ + 1U) % kSlots];
        if (next.pending) {  // the device is kSlots steps behind: drop the oldest rather than wait
            next.pending = false;
            ++budget.device().dropped_steps;
        }
        next.step = budget.step_id();
        next.seq = ++seq_;
        next.used = 0U;
        next.replays.clear();
        open_ = &next;
    }

    // Oldest first; stops at the first slot whose last event has not completed.
    void resolve(StepBudgetDevice& device) noexcept {
        for (std::uint64_t seq = seq_ >= kSlots ? seq_ - kSlots + 1U : 1U; seq <= seq_; ++seq) {
            auto& slot = slots_[seq % kSlots];
            if (!slot.pending || slot.seq != seq) continue;
            const auto status = STRIX_STAGE_RT(EventQuery)(slot.events[slot.used - 1U]);
            if (status == STRIX_STAGE_RT(ErrorNotReady)) return;
            slot.pending = false;
            if (status != STRIX_STAGE_RT(Success)) {
                (void)STRIX_STAGE_RT(GetLastError)();
                ++device.dropped_steps;
                continue;
            }
            float ms = 0.0F;
            // The device time between the previous step's last mark and this step's first mark.
            const auto& previous = slots_[(seq - 1U) % kSlots];
            if (seq > 1U && previous.seq == seq - 1U && previous.step + 1U == slot.step && previous.used != 0U &&
                !previous.pending &&
                STRIX_STAGE_RT(EventElapsedTime)(&ms, previous.events[previous.used - 1U], slot.events[0]) ==
                    STRIX_STAGE_RT(Success))
                device.ms[static_cast<std::size_t>(previous.stages[previous.used - 1U])] += ms;
            for (unsigned i = 0; i + 1U < slot.used; ++i)
                if (STRIX_STAGE_RT(EventElapsedTime)(&ms, slot.events[i], slot.events[i + 1U]) == STRIX_STAGE_RT(Success))
                    device.ms[static_cast<std::size_t>(slot.stages[i])] += ms;
            (void)STRIX_STAGE_RT(GetLastError)();
            if (!slot.replays.empty()) {
                try {
                    charge_replays(slot, device);
                } catch (...) {
                    device.graph_unmarked += slot.replays.size();
                    slot.replays.clear();
                }
            }
            ++device.steps;
        }
    }

    std::array<Slot, kSlots> slots_{};
    Slot* open_ = nullptr;
    std::uint64_t seq_ = 0;
    int device_ = -1;
    Stream last_stream_{};
    bool last_stream_set_ = false;
    std::vector<Event> reserve_;     // created outside any capture; consumed by in-graph marks
    GraphMarksHandle collect_;       // the capture in progress on this thread
    std::uint64_t unmarked_ = 0;     // in-graph marks left out (charged to the next active budget)
};
inline void step_stage(StepStage stage, device::native::Stream stream) noexcept { DeviceStageClock::mark(stage, stream); }
using StepGraphMarks = DeviceStageClock::GraphMarksHandle;
[[nodiscard]] inline bool step_graph_capture_begin() noexcept { return DeviceStageClock::begin_capture(); }
[[nodiscard]] inline StepGraphMarks step_graph_capture_end(bool opened) noexcept {
    return DeviceStageClock::end_capture(opened);
}
inline void step_graph_replayed(const StepGraphMarks& marks) noexcept { DeviceStageClock::replayed(marks); }

}  // namespace strix::serve

#undef STRIX_STAGE_RT

#else

namespace strix::serve {
template <class Stream>
inline void step_stage(StepStage, Stream) noexcept {}
}  // namespace strix::serve

#endif
