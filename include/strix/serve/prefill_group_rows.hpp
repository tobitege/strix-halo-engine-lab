#pragma once

#include <algorithm>
#include <cstddef>
#include <span>
#include <stdexcept>
#include <vector>

namespace strix::serve {

struct PrefillGroupSlice {
    std::size_t member;
    unsigned offset;
    unsigned rows;
};
using PrefillGroupPass = std::vector<PrefillGroupSlice>;

// Pack waiting prompts in admission order. Finish the current member if it
// fits. Otherwise fill the remaining budget with an aligned cut and resume
// that member first in the next pass. Cuts keep complete query tiles together
// when the caller provides its tile height. Final prompt tails need no padding.
[[nodiscard]] inline std::vector<PrefillGroupPass> plan_prefill_group_rows(
    std::span<const unsigned> lengths, unsigned budget, unsigned split_alignment = 1U) {
    if (split_alignment == 0U || split_alignment > budget ||
        std::ranges::any_of(lengths, [](unsigned length) { return length == 0U; }))
        throw std::invalid_argument("invalid sliced prefill group geometry");

    std::vector<PrefillGroupPass> passes;
    std::size_t member = 0U;
    unsigned offset = 0U;
    while (member < lengths.size()) {
        auto& pass = passes.emplace_back();
        unsigned spare = budget;
        while (member < lengths.size() && spare != 0U) {
            const unsigned remaining = lengths[member] - offset;
            const unsigned take = remaining <= spare ? remaining : spare - spare % split_alignment;
            if (take == 0U) break;
            pass.push_back({member, offset, take});
            spare -= take;
            if (take != remaining) {
                offset += take;
                break;
            }
            ++member;
            offset = 0U;
        }
    }
    return passes;
}

} // namespace strix::serve
