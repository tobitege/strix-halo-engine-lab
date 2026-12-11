#pragma once

#include "strix/serve/cohort_host_timing.hpp"
#include "core/pointwise.hpp"
#include "strix/device/runtime.hpp"
#if defined(__HIPCC__)
#include "strix/device/hip_completion_wait.hpp"
#endif
#include "strix/serve/speculative_lookahead.hpp"
#include "strix/spec/speculative_frontier.hpp"

#include <exception>
#include <optional>
#include <stdexcept>

namespace strix::serve {

struct AdvanceSpeculativeFrontier {
    const exec::ResidentDraftVerifyInput* input;
    const exec::DraftGraphInput* context;
    const exec::ResidentDraftVerifyOutput* reply;
    spec::SpeculativeFrontier* next;
    unsigned width;
    unsigned draft_block;

    __device__ void operator()(std::size_t) const {
        *next = spec::next_speculative_frontier(*input, *context, *reply, width, draft_block);
    }
};

inline void advance_speculative_frontier(AdvanceSpeculativeFrontier work, device::native::Stream stream) {
    device::native::check(core::pointwise::elements(1U, work, stream), "advance speculative frontier");
}

// The result copy precedes the in-graph event. Waiting for that event can
// release the host while the same stream computes the next proposal.
class SpeculativeReplyFence {
public:
    SpeculativeReplyFence() = default;
    SpeculativeReplyFence(const SpeculativeReplyFence&) = delete;
    SpeculativeReplyFence& operator=(const SpeculativeReplyFence&) = delete;
    ~SpeculativeReplyFence() {
#if defined(__HIPCC__)
        if (event_) (void)hipEventDestroy(event_);
#else
        if (event_) (void)cudaEventDestroy(event_);
#endif
    }

    void reserve(bool timing = false) {
        if (event_) return;
#if defined(__HIPCC__)
        const unsigned flags = timing ? 0U : hipEventDisableTiming | hipEventReleaseToSystem;
        device::native::check(hipEventCreateWithFlags(&event_, flags), "allocate speculative reply event");
        visibility_ = device::hip_event_visibility(flags);
#else
        device::native::check(cudaEventCreateWithFlags(&event_, timing ? 0U : cudaEventDisableTiming | cudaEventBlockingSync),
                              "allocate speculative reply event");
#endif
    }

    void record(device::native::Stream stream, bool capturing) const {
#if defined(__HIPCC__)
        // Plain hipEventRecord participates in stream capture dependencies.
        // An explicit node records an event the host can observe on replay.
        if (capturing) {
            hipStreamCaptureStatus status{};
            hipGraph_t graph{};
            const hipGraphNode_t* dependencies{};
            std::size_t count{};
            device::native::check(hipStreamGetCaptureInfo_v2(stream, &status, nullptr, &graph, &dependencies, &count),
                                  "find speculative reply capture point");
            hipGraphNode_t node{};
            device::native::check(hipGraphAddEventRecordNode(&node, graph, dependencies, count, event_),
                                  "add speculative reply event to graph");
            device::native::check(hipStreamUpdateCaptureDependencies(stream, &node, 1U, hipStreamSetCaptureDependencies),
                                  "link speculative graph tail");
        } else {
            device::native::check(hipEventRecord(event_, stream), "record speculative reply event");
        }
#else
        device::native::check(cudaEventRecordWithFlags(event_, stream, capturing ? cudaEventRecordExternal : 0U),
                              "record speculative reply event");
#endif
    }

    void enqueue_wait(device::native::Stream stream) const {
#if defined(__HIPCC__)
        device::native::check(hipStreamWaitEvent(stream, event_, 0U), "wait for speculative producer");
#else
        device::native::check(cudaStreamWaitEvent(stream, event_, 0U), "wait for speculative producer");
#endif
    }

    // Non-blocking: true when the recorded work has completed.
    [[nodiscard]] bool ready() const {
#if defined(__HIPCC__)
        const auto status = hipEventQuery(event_);
        if (status == hipErrorNotReady) return false;
        device::native::check(status, "query speculative reply");
#else
        const auto status = cudaEventQuery(event_);
        if (status == cudaErrorNotReady) return false;
        device::native::check(status, "query speculative reply");
#endif
        return true;
    }

    void wait() const {
        const CohortHostTimingScope::ReplyWait timing;
#if defined(__HIPCC__)
        device::native::check(device::hip_wait_event(event_, visibility_), "receive speculative reply");
#else
        device::native::check(cudaEventSynchronize(event_), "receive speculative reply");
#endif
    }

    [[nodiscard]] std::optional<double> elapsed_ms_since(const SpeculativeReplyFence& begin) const noexcept {
        float ms = 0.0F;
#if defined(__HIPCC__)
        if (hipEventElapsedTime(&ms, begin.event_, event_) != hipSuccess) return std::nullopt;
#else
        if (cudaEventElapsedTime(&ms, begin.event_, event_) != cudaSuccess) return std::nullopt;
#endif
        return static_cast<double>(ms);
    }

private:
#if defined(__HIPCC__)
    hipEvent_t event_{};
    device::CompletionVisibility visibility_ = device::CompletionVisibility::native;
#else
    cudaEvent_t event_{};
#endif
};

// The producer records its event before the next proposal. On replay the
// copy stream observes that event without joining the rest of the graph.
class SpeculativeReplyCopy {
public:
    SpeculativeReplyCopy() { ready_.reserve(); }
    ~SpeculativeReplyCopy() { drain(); }

    template <class Copy>
    void submit(const SpeculativeReplyFence& producer, Copy&& copy) {
        if (pending_) throw std::logic_error("speculative reply copy already in flight");
        pending_ = true;
        try {
            producer.enqueue_wait(stream_.get());
            copy(stream_.get());
            ready_.record(stream_.get(), false);
        } catch (...) {
            drain();
            throw;
        }
    }

    void wait() {
        ready_.wait();
        pending_ = false;
    }

    // True when the copy already landed (no blocking wait); then the reply is consumed as by wait().
    [[nodiscard]] bool poll() {
        if (!pending_ || !ready_.ready()) return false;
        pending_ = false;
        return true;
    }

    // Device-side order: `stream` waits until this copy has read its source (no host block).
    void enqueue_ready_wait(device::native::Stream stream) const { ready_.enqueue_wait(stream); }

    [[nodiscard]] bool pending() const noexcept { return pending_; }

    void drain() noexcept {
        if (pending_) {
            try {
                device::native::synchronize(stream_.get());
            } catch (...) {
                std::terminate();  // the failed stream may still hold the pinned destination
            }
        }
        pending_ = false;
    }

private:
    device::native::StreamOwner stream_;
    SpeculativeReplyFence ready_;
    bool pending_ = false;
};

}  // namespace strix::serve
