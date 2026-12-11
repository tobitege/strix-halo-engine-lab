#pragma once

#include "strix/env_flags.hpp"
#include "strix/spec/lane/block_batch.hpp"

#include <optional>
#include <utility>

namespace strix::spec {

// Temporary A/B switch for the resident draft lifecycle. It is independent of
// the serve policy which decides whether and how many rows a request may draft.
[[nodiscard]] inline bool resident_runtime_enabled() {
    static const bool enabled = envcfg::flag("STRIX_SPEC_RESIDENT_RUNTIME", false, EnvFlagMatch::exact);
    return enabled;
}

// A committed tap projection is valid for one slot generation. Rewinding is
// permitted only for a caller that can rebuild its entire projected context.
class ResidentTapFrontier {
public:
    bool bind(std::uint64_t generation, unsigned limit, bool allow_rewind = false) noexcept {
        if (generation == generation_ && (!allow_rewind || position_ <= limit)) return false;
        generation_ = generation;
        reset();
        return true;
    }

    void reset() noexcept { position_ = 0U; }
    void publish(unsigned position) noexcept { position_ = position; }
    [[nodiscard]] unsigned position() const noexcept { return position_; }
    [[nodiscard]] unsigned position(std::uint64_t generation) const noexcept {
        return generation == generation_ ? position_ : 0U;
    }

private:
    std::uint64_t generation_ = 0U;
    unsigned position_ = 0U;
};

// A causal predictor writes a tentative suffix after a committed target
// ticket. Its device storage is supplied by the backend. The checkpoint owns
// the causal metadata and the verified teacher pairs that overwrite the suffix.
template <class Ticket, class TeacherRow>
struct ResidentDraftCheckpoint {
    std::optional<Ticket> anchor, previous_target, final_target;
    std::optional<std::uint32_t> previous_input;
    std::vector<TeacherRow> replay;
    std::uint64_t position = 0U;
    std::uint32_t pending = 0U;
    bool first_cache_reusable = false;

    [[nodiscard]] bool live() const noexcept { return anchor.has_value(); }

    void begin(const Ticket& ticket, std::uint64_t first, std::uint32_t token,
               const std::optional<Ticket>& previous, std::optional<std::uint32_t> input) {
        previous_target = previous;
        previous_input = input;
        position = first;
        pending = token;
        replay.clear();
        final_target.reset();
        first_cache_reusable = false;
        anchor = ticket;
    }

    void stage_committed(std::span<const TeacherRow> rows, const Ticket& final) {
        replay.assign(rows.begin(), rows.end());
        final_target = final;
    }

    template <class Invalidate>
    void rewind(std::uint64_t& next, std::optional<Ticket>& previous,
                std::optional<std::uint32_t>& input, Invalidate invalidate) const {
        invalidate(position);
        next = position;
        previous = previous_target;
        input = previous_input;
    }

    void finish() noexcept {
        anchor.reset();
        previous_target.reset();
        previous_input.reset();
        final_target.reset();
        replay.clear();
        first_cache_reusable = false;
    }
};

enum class DraftPassPacking { full, balanced };

// Visit each physical launch exactly once, in request order. The balanced
// packing is for a predictor shared by lanes with separately allocated state.
template <class Lane, class Forward>
void for_each_resident_draft_pass(std::span<const Lane> lanes, unsigned capacity, DraftPassPacking packing,
                                  Forward forward) {
    if (packing == DraftPassPacking::full)
        return for_each_block_batch(lanes, capacity, std::move(forward));
    if (lanes.empty()) return;
    if (capacity == 0U) throw std::invalid_argument("empty draft batch capacity");
    const auto passes = 1U + (lanes.size() - 1U) / capacity;
    const auto base = lanes.size() / passes;
    const auto extra = lanes.size() % passes;
    std::size_t first = 0U;
    for (std::size_t pass = 0U; pass < passes; ++pass) {
        const auto count = base + (pass < extra ? 1U : 0U);
        forward(lanes.subspan(first, count), first);
        first += count;
    }
}

// A draft rollback runs while the owner's scratch and request lease are still
// live. Target publication belongs to the verifier, after a successful pass.
template <class Body, class Rollback>
decltype(auto) resident_draft_transaction(Body body, Rollback rollback) {
    try {
        return body();
    } catch (...) {
        rollback();
        throw;
    }
}

// A native predictor can leave several lane cycles open for a later target
// verify. If a physical pass fails, retire the cycles of that pass as well as
// the ones opened in earlier passes. A closed lane may be a terminal request.
template <class Lane, class Forward, class Cancel>
[[nodiscard]] std::vector<bool> open_resident_draft_round(std::span<const Lane> lanes, unsigned capacity,
    DraftPassPacking packing, Forward forward, Cancel cancel) {
    std::vector<bool> open(lanes.size(), false);
    resident_draft_transaction([&] {
        for_each_resident_draft_pass(lanes, capacity, packing, [&](auto part, std::size_t first) {
            if (part.size() == lanes.size()) {
                forward(part, open);
                return;
            }
            std::vector<bool> pass_open(part.size(), false);
            const auto collect = [&] {
                std::copy(pass_open.begin(), pass_open.end(), open.begin() + static_cast<std::ptrdiff_t>(first));
            };
            resident_draft_transaction([&] { forward(part, pass_open); }, collect);
            collect();
        });
    }, [&] {
        for (std::size_t i = 0; i < lanes.size(); ++i)
            if (open[i]) cancel(lanes[i]);
    });
    return open;
}

template <class Verify, class Commit, class Rollback>
decltype(auto) settle_resident_draft(Verify verify, Commit commit, Rollback rollback) {
    return resident_draft_transaction([&]() -> decltype(auto) { return commit(verify()); }, std::move(rollback));
}

template <class Submit, class Complete>
void run_resident_draft_chain_steps(Submit submit, Complete complete) {
    while (submit() && complete()) {}
}

template <class Chain>
void run_resident_draft_chain(Chain& chain) {
    if (!chain.drafting()) return;
    run_resident_draft_chain_steps([&] { return chain.draft_launch_step(); }, [&] { return chain.draft_after_step(); });
    chain.draft_end();
}

}  // namespace strix::spec
