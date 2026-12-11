#pragma once

#include <algorithm>
#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <functional>
#include <limits>
#include <optional>
#include <ostream>
#include <span>
#include <stdexcept>
#include <utility>
#include <vector>

#include "strix/device_allocation_error.hpp"
#include "strix/serve/row_budget.hpp"

namespace strix::serve {

struct CohortGeometry {
    std::uint32_t slot_cap;
    // Zero retains the incumbent-capacity rule of the chunk ladder.
    std::uint32_t chunk_slot_floor;
};

// Bound automatic reservations by expected concurrency. The resident memory probe
// may admit fewer slots, and keeps the primary chunk as long as it fits one slot.
// Explicit reservations keep the incumbent-capacity rule.
[[nodiscard]] constexpr CohortGeometry resolve_cohort_geometry(std::uint32_t offered_slots,
    std::uint32_t explicit_slots, std::uint32_t expected_concurrency) noexcept {
    if (explicit_slots != 0U) return {explicit_slots, 0U};
    if (expected_concurrency == 0U) return {offered_slots, 0U};
    const auto cap = std::min(offered_slots, expected_concurrency);
    return {cap, cap != 0U ? 1U : 0U};
}

struct PrefillChunkLadder {
    std::array<std::uint32_t, 4> rows{};
    std::size_t count = 0;

    [[nodiscard]] constexpr std::span<const std::uint32_t> view() const noexcept {
        return {rows.data(), count};
    }
};

// A zero fallback fixes the primary chunk. An optional intermediate candidate
// can fill the gap between the primary and fallback without replacing either.
[[nodiscard]] constexpr PrefillChunkLadder prefill_chunk_ladder(
    std::uint32_t primary, std::uint32_t fallback, std::uint32_t incumbent,
    std::uint32_t intermediate = 0U) noexcept {
    PrefillChunkLadder ladder;
    ladder.rows[ladder.count++] = primary;
    if (fallback == 0U) return ladder;
    if (fallback < intermediate && intermediate < primary) ladder.rows[ladder.count++] = intermediate;
    if (fallback < primary) ladder.rows[ladder.count++] = fallback;
    if (incumbent < ladder.rows[ladder.count - 1U]) ladder.rows[ladder.count++] = incumbent;
    return ladder;
}


// Loads a decoder at `chunk` rows. When the chunk is the family's implicit default (not set by the user) and the load
// fails with a typed device allocation failure (strix::DeviceAllocationError, thrown only for an out-of-memory status of
// a device-memory allocation, device::native::check_device_allocation: the row-dependent device buffers; a pinned host
// staging buffer refused for lack of memory is a generic runtime error), the load retries the eligible smaller
// candidates and logs each transition. Nothing else is retried: not a message that merely contains "out of memory",
// and not std::bad_alloc, a host allocation failure that fewer device rows do not address.
// An explicit chunk, or a chunk already at or below the fallback, is never changed: the error propagates.
template <class Load>
auto load_with_chunk_fallback(std::uint32_t chunk, bool explicit_chunk, std::uint32_t fallback, std::ostream& log,
                              Load&& load, std::uint32_t intermediate = 0U) {
    const auto ladder = prefill_chunk_ladder(chunk, explicit_chunk ? 0U : fallback, fallback, intermediate);
    const auto candidates = ladder.view();
    for (std::size_t i = 0; i + 1U < candidates.size(); ++i) {
        try {
            return load(candidates[i]);
        } catch (const DeviceAllocationError&) {
            log << "strix-prefill-chunk " << candidates[i] << " -> " << candidates[i + 1U] << " (device memory)\n";
        }
    }
    return load(candidates.back());
}

// A service loaded at one candidate prefill chunk with the session slots it admitted (what load_with_chunk_ladder's
// load returns), and the ladder's pick: the kept service, its slots and its chunk.
template <class Service>
struct ChunkAdmission {
    Service service{};
    std::uint32_t slots = 0;
};

template <class Service>
struct ChunkLadderPick {
    Service service{};
    std::uint32_t slots = 0;
    std::uint32_t chunk = 0;
};

// Served chunk admission of an implicit server chunk. `chunks`: the candidates, largest first, the incumbent last.
// `cap`: the most slots one service uses (its lanes). load(chunk, last) builds the service at
// `chunk` rows with its slots allocated and returns ChunkAdmission{service, slots}; a non-last load declines with zero
// slots or the typed device allocation failure (strix::DeviceAllocationError); the last load (the incumbent) applies
// the caller's own refusals. The pick (ChunkLadderPick) adds the kept chunk. bound(chunk): an upper bound of the slots
// a candidate can admit, called only after the incumbent loaded (host arithmetic from the incumbent's measured budget),
// so a candidate that cannot keep the capacity is never loaded. The optional minimum is the useful concurrency of an
// automatic slot plan. When memory admits the minimum at a larger chunk, keep that chunk even if the incumbent would
// admit more slots. Loads, in order:
//   1. the largest candidate: kept when it admits the minimum (or `cap` if no minimum was specified);
//   2. the incumbent: its slots (bounded by the optional minimum) are the capacity to keep;
//   3. the other candidates, largest first: the first that reaches the capacity is kept; else the incumbent again.
// The returned service is always the last one loaded, so side outputs of `load` describe it. One line names a change.
// `prepare(service)` completes startup work before the service is returned. Normally it runs only for a pick that
// meets the slot target. With `prepare_on_selection` off, it is part of every successful load. In either case an
// allocation failure preparing a non-incumbent is handled like an allocation failure loading it.
template <class Load, class Bound, class Prepare = std::identity>
auto load_with_chunk_ladder(std::span<const std::uint32_t> chunks, std::uint32_t cap, std::ostream& log, Load&& load,
                            Bound&& bound, std::uint32_t minimum = 0U, Prepare&& prepare = {},
                            bool prepare_on_selection = true) {
    using Service = decltype(load(std::uint32_t{}, true).service);
    using Admission = ChunkLadderPick<Service>;
    if (chunks.empty()) throw std::invalid_argument("chunk ladder: no candidate chunk");
    if (minimum > cap) throw std::invalid_argument("chunk ladder: minimum exceeds slot cap");
    const auto desired = minimum == 0U ? cap : minimum;
    const std::size_t last = chunks.size() - 1U;
    const auto admit = [&](std::size_t i, bool final_load) {
        auto loaded = load(chunks[i], final_load);
        if (!prepare_on_selection && loaded.slots != 0U) (void)prepare(loaded.service);
        return Admission{std::move(loaded.service), loaded.slots, chunks[i]};
    };
    const auto finish = [&](Admission& admitted) {
        if (prepare_on_selection && admitted.slots != 0U) (void)prepare(admitted.service);
    };
    if (last == 0U) {
        auto admitted = admit(0U, true);
        finish(admitted);
        return admitted;
    }
    constexpr std::uint32_t kUnmeasured = std::numeric_limits<std::uint32_t>::max();
    std::vector<std::uint32_t> slots(chunks.size(), kUnmeasured);
    const auto attempt = [&](std::size_t i, std::uint32_t target) -> std::optional<Admission> {
        try {
            auto admitted = admit(i, false);
            slots[i] = admitted.slots;
            if (admitted.slots != 0U && admitted.slots >= target) {
                finish(admitted);
                return admitted;
            }
        } catch (const DeviceAllocationError&) {
            slots[i] = 0U;
        } catch (const ResidentKvCapacityError&) {
            slots[i] = 0U;
        }
        return std::nullopt;
    };
    const auto changed = [&](const Admission& kept, std::uint32_t target) {
        log << "strix-prefill-chunk " << chunks[0] << " -> " << kept.chunk << " (slots " << slots[0] << " < "
            << target;
        if (minimum == 0U) log << " of the " << chunks[last] << "-row chunk";
        else log << " useful concurrency";
        log << ")\n";
    };
    if (auto first = attempt(0U, desired)) return std::move(*first);
    std::uint32_t target = 0;
    std::vector<bool> reachable(last, false);
    {
        auto incumbent = admit(last, true);
        target = minimum == 0U ? incumbent.slots : std::min(incumbent.slots, minimum);
        bool any = false;
        for (std::size_t i = 0; i < last; ++i) {
            reachable[i] = slots[i] == kUnmeasured ? bound(chunks[i]) >= target : slots[i] >= target;
            any = any || reachable[i];
        }
        if (!any) {
            finish(incumbent);
            changed(incumbent, target);
            return incumbent;
        }
    }  // the incumbent is released before a larger candidate loads
    for (std::size_t i = 0; i < last; ++i) {
        if (!reachable[i]) continue;
        if (auto admitted = attempt(i, target)) {
            if (i != 0U) changed(*admitted, target);
            return std::move(*admitted);
        }
    }
    auto incumbent = admit(last, true);
    finish(incumbent);
    changed(incumbent, target);
    return incumbent;
}

} // namespace strix::serve
