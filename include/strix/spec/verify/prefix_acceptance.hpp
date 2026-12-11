#pragma once

#include <algorithm>
#include <cstddef>

namespace strix::spec {

// Only the accepted prefix and the first comparable mismatch provide labels.
// A stop, budget boundary or invalid target row can censor the first
// uncommitted draft too. Drafts beyond a mismatch have a different history.
struct PrefixAcceptance {
    std::size_t accepted;
    std::size_t tested;
};

[[nodiscard]] constexpr PrefixAcceptance prefix_acceptance(std::size_t proposed, std::size_t accepted,
                                                            bool censored = false) noexcept {
    accepted = std::min(proposed, accepted);
    return {accepted, accepted + static_cast<std::size_t>(!censored && accepted < proposed)};
}

}  // namespace strix::spec
