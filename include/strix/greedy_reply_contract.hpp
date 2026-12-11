#pragma once

// Freshness contract of a single-row greedy reply slot (backend-neutral).
//
// A device output owner keeps one reply slot that survives between calls. A reply is
// accepted only if it carries the epoch, position and execution identity of the current
// call. Epochs are nonzero and strictly increasing per owner, and the slot is poisoned
// once with the never-admitted epoch at allocation. Every reply that the current call did
// not write therefore carries a smaller epoch (a previous call's or the sentinel) and is
// rejected, so the slot needs no per-call device poison.
//
// The kernel that writes the reply must store the whole record in one write; a partially
// written record is outside this contract.
#include <cstdint>

namespace strix::greedy_reply {

// Epoch of the allocation poison. admits_epoch() never accepts it.
inline constexpr std::uint64_t unwritten_epoch = 0;

[[nodiscard]] constexpr bool admits_epoch(std::uint64_t epoch, std::uint64_t last_epoch) noexcept {
    return epoch != unwritten_epoch && epoch > last_epoch;
}

// Reply is any record with epoch, position and execution_identity fields.
template <class Reply>
[[nodiscard]] constexpr bool current(const Reply& reply, std::uint64_t epoch, std::uint64_t position,
                                     std::uint64_t execution_identity) noexcept {
    return epoch != unwritten_epoch && reply.epoch == epoch && reply.position == position &&
           reply.execution_identity == execution_identity;
}

// Allocation poison: never current for any admitted epoch.
template <class Reply>
[[nodiscard]] constexpr Reply allocation_poison(std::uint64_t execution_identity) noexcept {
    Reply reply{};
    reply.epoch = unwritten_epoch;
    reply.position = ~std::uint64_t{0};
    reply.token = 0xffffffffU;
    reply.status = 0xffffffffU;
    reply.execution_identity = ~execution_identity;
    return reply;
}

} // namespace strix::greedy_reply
