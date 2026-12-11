#pragma once

#include <chrono>

namespace strix::device {

// How a successful completion query exposes the producer's writes to the host.
enum class CompletionVisibility : unsigned char {
    // The recorded completion releases to system scope: a successful query is enough.
    query,
    // Narrower or unverified release scope: take the native wait after a successful query.
    native,
};

// Only an explicit system-scope release that nothing narrows lets the query stand alone.
[[nodiscard]] constexpr CompletionVisibility completion_visibility(bool releases_to_system, bool narrowed) noexcept {
    return releases_to_system && !narrowed ? CompletionVisibility::query : CompletionVisibility::native;
}

// Query and block on the same recorded completion. Only a pending status can
// retry. Zero budget takes the incumbent wait without reading the clock.
// A status for which `confirm` holds takes the blocking wait as well.
template <class Clock = std::chrono::steady_clock, class Status, class Query, class Block, class Confirm>
[[nodiscard]] Status wait_for_completion(std::chrono::microseconds budget, Status pending, Query query, Block block,
                                         Confirm confirm) {
    if (budget > std::chrono::microseconds::zero()) {
        const auto deadline = Clock::now() + budget;
        do {
            const auto status = query();
            if (status != pending) return confirm(status) ? block() : status;
        } while (Clock::now() < deadline);
    }
    return block();
}

template <class Clock = std::chrono::steady_clock, class Status, class Query, class Block>
[[nodiscard]] Status wait_for_completion(std::chrono::microseconds budget, Status pending, Query query, Block block) {
    return wait_for_completion<Clock>(budget, pending, query, block, [](const Status&) { return false; });
}

}  // namespace strix::device
