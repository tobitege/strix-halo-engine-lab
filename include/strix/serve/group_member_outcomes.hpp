#pragma once

#include <algorithm>
#include <cstddef>
#include <exception>
#include <new>
#include <string>
#include <string_view>
#include <type_traits>
#include <utility>

#include "strix/known_prefill_cancelled.hpp"

// Per-member outcomes of a grouped prompt pass (engine-neutral; every runner that serves several requests in one
// prompt pass binds these instead of its own loop).
namespace strix::serve {

// The grouped prompt loop of one cohort pass. `next()` returns the member whose prompt runs next (a pointer, null when
// no member is prefilling); `run(m)` runs its next unit (alone or with peers). A member whose request is cancelled
// before its unit ends at no boundary (`cancel(m, false)`); a member whose own native unit stops at a cancel point
// (KnownPrefillCancelled) ends alone at that boundary (`cancel(m, true)`). In both cases the loop continues with its
// peers: one request's cancel never ends the pass of the others. `cancel` must leave `m` out of `next()`. Any other
// exception propagates to the pass owner unchanged.
template <class Next, class Run, class Requested, class Cancel>
void run_group_prompts(Next&& next, Run&& run, Requested&& requested, Cancel&& cancel) {
    for (auto* member = next(); member != nullptr; member = next()) {
        try {
            if (requested(*member)) cancel(*member, false);
            else run(*member);
        } catch (const KnownPrefillCancelled&) {
            cancel(*member, true);
        }
    }
}

// Retirement of the slots one failure made unusable (for example a failed fence left their destinations
// indeterminate), in two phases:
//   phase 1, for every slot with `affected(s)`: `fence(s)` (noexcept, allocation-free) marks it retired, so no
//            admission leases it again, and establishes the device drain or the fail-stop;
//   phase 2, for every slot: `report(s)` (fallible: formats the error, ends the request; a no-op for a slot phase 1
//            did not fence) runs isolated, so a failure while reporting one slot (std::bad_alloc while formatting)
//            neither skips the next slots nor un-retires any slot.
// No slot is reported before every affected slot is fenced. The first report failure is rethrown after the last
// report; nothing here allocates. `affected` is evaluated once per slot, so `fence` records in the slot what `report`
// needs (for example a pending-report bit).
template <class Slots, class Affected, class Fence, class Report>
void retire_failed_slots(Slots&& slots, Affected&& affected, Fence&& fence, Report&& report) {
    for (auto&& slot : slots) {
        static_assert(noexcept(fence(slot)), "retire_failed_slots: the fence phase must not throw");
        static_assert(noexcept(affected(slot)), "retire_failed_slots: the selection must not throw");
        if (affected(slot)) fence(slot);
    }
    std::exception_ptr first;
    for (auto&& slot : slots) {
        try {
            report(slot);
        } catch (...) {
            if (!first) first = std::current_exception();
        }
    }
    if (first) std::rethrow_exception(first);
}

// Ends one request with an execution failure in an order that no allocation failure turns into a success:
//   `mark()` (noexcept, allocation-free) records the failure where the completion reads it (a flag in the result);
//   `describe()` (fallible) writes the details: the finish name, the error text, a constraint verdict;
//   `finish()` ends the request exactly once, whether or not describing succeeded.
// A describe failure (std::bad_alloc while formatting) is rethrown after the request has ended. The completion adapter
// classifies the result with completion_error, so the API sees a failed request even with no detail written.
template <class Mark, class Describe, class Finish>
void end_failed_request(Mark&& mark, Describe&& describe, Finish&& finish) {
    static_assert(noexcept(mark()), "end_failed_request: the failure mark must not throw");
    mark();
    std::exception_ptr reporting;
    try {
        describe();
    } catch (...) {
        reporting = std::current_exception();
    }
    finish();
    if (reporting) std::rethrow_exception(reporting);
}

// The error text a completion hands to the API. The API treats an empty error as a success, so a request its runner
// marked failed (end_failed_request) always carries a nonempty error, a fixed one when its detail was not written.
inline constexpr std::string_view unreported_execution_failure = "execution failure (detail unavailable)";
inline std::string completion_error(bool failed, std::string error) {
    if (failed && error.empty()) error = unreported_execution_failure;
    return error;
}
// The same for an adapter that also fills generation stats: a failed request ends as `execution_failure` with
// HTTP status 500 (unless the runner chose another error status).
template <class Stats>
std::string completion_error(Stats& stats, bool failed, std::string error) {
    if (!failed) return error;
    stats.finish = "execution_failure";
    if (!stats.error_status) stats.error_status = 500;
    return completion_error(true, std::move(error));
}

// A request's failure text without an allocation at failure time. `reserve_failure_text()` is called when the request
// is admitted (where an allocation failure is an ordinary admission failure) and the reserve is kept with the request.
// `record_failure(error, reserve, text)` writes `text` into an empty `error` (a nonempty error is kept: the first
// failure wins). When copying `text` cannot allocate, the prefix of `text` that fits the reserve's capacity is
// written into the reserve and swapped in, so `error` is never left empty and a failure never reads as a success.
inline constexpr std::size_t reserved_failure_capacity = 96;
inline std::string reserve_failure_text() {
    std::string text;
    text.reserve(reserved_failure_capacity);
    return text;
}
inline void record_failure(std::string& error, std::string& reserve, std::string_view text) noexcept {
    if (!error.empty()) return;
    if (text.empty()) text = "failure";
    try {
        error.assign(text);
        return;
    } catch (...) {
    }
    // Within the reserve's capacity: no allocation. Every std::string has a nonzero capacity (its inline buffer),
    // so even a reserve that was already used keeps a nonempty prefix.
    reserve.assign(text.data(), std::min(text.size(), reserve.capacity()));
    error.swap(reserve);
}

// The completion a request ends with when its full completion (stats, receipts, error text) cannot be built, for
// example on std::bad_alloc while formatting a receipt: an execution failure (HTTP 500) with a fixed nonempty error.
// It is allocated when the request is admitted, where an allocation failure is an ordinary admission failure, so
// ending the request later needs no allocation.
inline constexpr std::string_view unavailable_completion_receipt = "execution failure (completion receipt unavailable)";
template <class Stats>
struct ReservedCompletion {
    Stats stats;
    std::string error;
    bool used = false;
    ReservedCompletion() : error(unavailable_completion_receipt) {
        stats.finish = "execution_failure";
        stats.error_status = 500;
    }
};

// Ends one request exactly once. `build(stats, error)` (fallible) writes its full completion into default-constructed
// values; `finish(stats, error)` ends the request. When `build` throws, `finish` receives the reserved failure
// completion instead, so no allocation failure anywhere inside `build` loses the request or turns it into a success.
// `finish` is called exactly once per call (the reserve once per request). An allocation failure in `build` is fully
// handled here; any other exception from `build` is rethrown after the request has ended, and one from `finish`
// itself (the shared completion) propagates. Returns false when the reserve was delivered.
template <class Stats, class Build, class Finish>
bool deliver_completion(ReservedCompletion<Stats>& reserve, Build&& build, Finish&& finish) {
    std::exception_ptr defect;
    {
        Stats stats;
        std::string error;
        bool built = false;
        try {
            build(stats, error);
            built = true;
        } catch (const std::bad_alloc&) {
        } catch (...) {
            defect = std::current_exception();
        }
        if (built) {
            finish(std::move(stats), std::move(error));
            return true;
        }
    }
    reserve.used = true;
    finish(std::move(reserve.stats), std::move(reserve.error));
    if (defect) std::rethrow_exception(defect);
    return false;
}

}  // namespace strix::serve
