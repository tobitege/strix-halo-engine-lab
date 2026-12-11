#pragma once

#include <cstddef>
#include <optional>
#include <span>
#include <stdexcept>

namespace strix::serve {

// Each offer borrows one independent draft session until the round returns.
// Declined submissions keep their lane's scalar fallback. Drain work on an exception
// before the caller can release a lane or retry against the same session.
template<class Offer, class Reply>
void collect_host_draft_round(std::span<Offer> offers, std::span<std::optional<Reply>> replies) {
    if (offers.size() != replies.size()) throw std::invalid_argument("draft round reply extent");
    struct Pending {
        std::span<Offer> offers;
        ~Pending() {
            for (auto& offer : offers)
                if (offer.pending) offer.session->discard();
        }
    } guard{offers};
    for (auto& offer : offers)
        offer.pending = offer.enqueue();
    for (std::size_t i = 0; i < offers.size(); ++i) {
        auto& offer = offers[i];
        if (!offer.pending) continue;
        replies[i] = offer.session->finish_proposal();
        offer.pending = false;
    }
}

} // namespace strix::serve
