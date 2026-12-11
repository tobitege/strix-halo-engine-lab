#pragma once

#include "strix/hip_check.hpp"
#include "strix/device/completion_wait.hpp"
#include "strix/env_flags.hpp"

namespace strix::device {

[[nodiscard]] inline std::chrono::microseconds hip_completion_spin_budget() {
    static const std::chrono::microseconds budget{
        envcfg::number<unsigned>("STRIX_HIP_COMPLETION_SPIN_US", 0U, 0U, 1000U)};
    return budget;
}

namespace completion_detail {
template<class Query, class Block>
[[nodiscard]] hipError_t hip_wait(Query query, Block block, CompletionVisibility visibility) {
    bool was_pending = false;
    const auto clear_pending = [&] {
        // Some HIP versions leave a query's transient status in the
        // thread-local error slot. Preserve any unrelated runtime error.
        if (was_pending && hipPeekAtLastError() == hipErrorNotReady) (void)hipGetLastError();
        was_pending = false;
    };
    const auto finish = [&] {
        clear_pending();
        return block();
    };
    const auto status = wait_for_completion(hip_completion_spin_budget(), hipErrorNotReady, [&] {
        const auto result = query();
        was_pending |= result == hipErrorNotReady;
        return result;
    }, finish, [&](hipError_t result) {
        return visibility == CompletionVisibility::native && result == hipSuccess;
    });
    if (status == hipSuccess) clear_pending();
    return status;
}
}  // namespace completion_detail

// The host visibility of an event follows its creation flags. Only an explicit
// system-scope release may skip the native wait after a successful query.
[[nodiscard]] constexpr CompletionVisibility hip_event_visibility(unsigned flags) noexcept {
    return completion_visibility((flags & hipEventReleaseToSystem) != 0U,
                                 (flags & (hipEventReleaseToDevice | hipEventDisableSystemFence)) != 0U);
}
static_assert(hip_event_visibility(hipEventDisableTiming | hipEventReleaseToSystem) == CompletionVisibility::query);
static_assert(hip_event_visibility(0U) == CompletionVisibility::native);
static_assert(hip_event_visibility(hipEventDisableTiming) == CompletionVisibility::native);
static_assert(hip_event_visibility(hipEventReleaseToSystem | hipEventDisableSystemFence) == CompletionVisibility::native);
static_assert(hip_event_visibility(hipEventReleaseToDevice) == CompletionVisibility::native);

// For host consumption after submission. Keep setup, capture and teardown
// fences on their original path. Poll the existing fence without adding work.
// `visibility` comes from hip_event_visibility(<the event's creation flags>).
[[nodiscard]] inline hipError_t hip_wait_event(hipEvent_t event, CompletionVisibility visibility) {
    return completion_detail::hip_wait([&] { return hipEventQuery(event); },
                                       [&] { return hipEventSynchronize(event); }, visibility);
}

[[nodiscard]] inline hipError_t hip_wait_stream(hipStream_t stream) {
    // A stream query tells us when to take the incumbent host visibility
    // fence. A successful query leaves that fence with no pending GPU work.
    return completion_detail::hip_wait([&] { return hipStreamQuery(stream); },
                                       [&] { return hipStreamSynchronize(stream); }, CompletionVisibility::native);
}

}  // namespace strix::device
