#pragma once
// Stepped prompts: bounded prompt pieces (CohortConfig::prompt_slice_decoding) over a decoder whose prefill is ONE
// resumable task planned on the whole prompt (its piece plan, route pin and look-ahead read the whole prompt).
//
// A decoder that offers
//   void prefill_slot_begin(lane, std::span<const std::uint32_t> prompt)        // open the task of a fresh prompt
//   bool prefill_slot_advance(lane, std::uint64_t rows, std::uint32_t& next)     // whole units until >= rows are read
//                                                                                // (true = the prompt ended, next = id)
//   void prefill_slot_cancel(lane)                                               // drop an open task
// next to its whole call prefill_slot_first(lane, tokens, first) gets each piece stepped over the task: the task runs
// the same units in the same order whatever the scheduler runs between two pieces, so the slot's state and the first
// id equal the whole call's (the EXACT contract of the bounded slices, CohortDecoder::piece_rows).
// Calls the task cannot express keep the whole call: a whole prompt (first and final), a piece whose end the
// scheduler reads as a checkpoint (CohortPrefillScope::checkpoint), the pieces before a checkpoint the scheduler
// announces ahead (checkpoint_ahead: held and handed as ONE call at the checkpoint), and a continuation after a
// restored or checkpointed prefix (no open task): its pieces are held and handed to prefill_slot_first as ONE call at
// the final piece, which is the call the unbounded schedule makes.
#include <concepts>
#include <cstdint>
#include <cstring>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

#include "strix/serve/cohort_decode.hpp"

namespace strix::serve {

template <class D>
concept SteppedPromptDecoder = requires(D& d, std::uint32_t lane, std::span<const std::uint32_t> tokens, std::uint32_t& next) {
    d.prefill_slot_begin(lane, tokens);
    { d.prefill_slot_advance(lane, std::uint64_t{}, next) } -> std::convertible_to<bool>;
    d.prefill_slot_cancel(lane);
    { d.prefill_slot_first(lane, tokens, bool{}) } -> std::convertible_to<std::uint32_t>;
};

class SteppedPrompts {
public:
    void resize(std::size_t lanes) { lanes_.resize(lanes); }
    [[nodiscard]] bool any_open() const noexcept {
        for (const auto& l : lanes_)
            if (l.open || !l.held.empty()) return true;
        return false;
    }
    [[nodiscard]] std::uint64_t units() const noexcept { return stepped_calls_; }
    [[nodiscard]] std::uint64_t settled() const noexcept { return settled_; }

    // One prompt call. Returns the first id when this call ended the prompt (scope.final), else nullopt.
    template <SteppedPromptDecoder D>
    std::optional<std::uint32_t> call(D& d, std::uint32_t lane, std::span<const std::uint32_t> tokens, bool first,
                                      const CohortPrefillScope& scope) {
        auto& l = at(lane);
        if (first) drop(d, lane, l);  // a fresh prompt: nothing of the previous one survives
        settle_others(d, lane);
        if (l.open) return step(d, lane, l, tokens, scope);
        const bool whole = l.held.empty() && scope.final;
        if (whole) return d.prefill_slot_first(lane, tokens, first);
        // a fresh prompt planned on the whole prompt: open its task and step it
        if (first && !scope.checkpoint && !scope.checkpoint_ahead && !scope.prompt.empty() && scope.prompt.size() >= tokens.size() &&
            std::memcmp(scope.prompt.data(), tokens.data(), tokens.size_bytes()) == 0) {
            l.prompt.assign(scope.prompt.begin(), scope.prompt.end());
            d.prefill_slot_begin(lane, std::span<const std::uint32_t>(l.prompt));
            l.open = true;
            l.read = 0U;
            return step(d, lane, l, tokens, scope);
        }
        if (scope.checkpoint && l.held.empty()) return d.prefill_slot_first(lane, tokens, first);
        // a continuation the task cannot express: one whole call at the final piece
        if (l.held.empty()) l.held_first = first;
        l.held.insert(l.held.end(), tokens.begin(), tokens.end());
        if (!scope.final && !scope.checkpoint) return std::nullopt;
        std::vector<std::uint32_t> held = std::move(l.held);
        l.held.clear();
        return d.prefill_slot_first(lane, std::span<const std::uint32_t>(held), l.held_first);
    }

    // The lane leaves (release, failure): an open task is dropped at its unit boundary.
    template <SteppedPromptDecoder D>
    void release(D& d, std::uint32_t lane) {
        if (lane < lanes_.size()) drop(d, lane, lanes_[lane]);
    }

private:
    struct Lane {
        bool open = false, done = false, held_first = false;
        std::uint32_t next = 0;
        std::uint64_t read = 0;  // prompt rows the scheduler handed (the task may be ahead by part of one unit)
        std::vector<std::uint32_t> prompt, held;
    };
    Lane& at(std::uint32_t lane) {
        if (lane >= lanes_.size()) throw std::out_of_range("stepped prompts: lane outside the cohort");
        return lanes_[lane];
    }
    template <class D>
    static void drop(D& d, std::uint32_t lane, Lane& l) {
        if (l.open && !l.done) d.prefill_slot_cancel(lane);
        l = Lane{};
    }
    // An engine keeps ONE resumable prefill task: before another lane's prompt call, an open task of a different lane
    // runs its remaining units now (the same units: its bits do not change, only its pieces stop being bounded).
    template <class D>
    void settle_others(D& d, std::uint32_t lane) {
        for (std::uint32_t i = 0; i < lanes_.size(); ++i) {
            auto& o = lanes_[i];
            if (i == lane || !o.open || o.done) continue;
            ++settled_;
            o.done = d.prefill_slot_advance(i, o.prompt.size(), o.next);
            if (!o.done) throw std::logic_error("stepped prompts: the task did not end with the prompt");
        }
    }
    template <class D>
    std::optional<std::uint32_t> step(D& d, std::uint32_t lane, Lane& l, std::span<const std::uint32_t> tokens,
                                      const CohortPrefillScope& scope) {
        const std::uint64_t end = l.read + tokens.size();
        if (end > l.prompt.size() ||
            std::memcmp(l.prompt.data() + l.read, tokens.data(), tokens.size_bytes()) != 0)
            throw std::logic_error("stepped prompts: a piece outside the lane's prompt");
        if (scope.final != (end == l.prompt.size()))
            throw std::logic_error("stepped prompts: the final piece must end the lane's prompt");
        if (scope.checkpoint) {
            // A checkpoint the scheduler did not announce when the task opened: the task's units may run past `end`,
            // so the state there is not the one to hand over. Drop the task and make the unbounded schedule's call
            // for this prefix, one whole call ending at the checkpoint (same bits; the stepped rows run again).
            std::vector<std::uint32_t> prefix(l.prompt.begin(), l.prompt.begin() + static_cast<std::ptrdiff_t>(end));
            drop(d, lane, l);
            return d.prefill_slot_first(lane, std::span<const std::uint32_t>(prefix), true);
        }
        l.read = end;
        if (!l.done) {
            ++stepped_calls_;
            l.done = d.prefill_slot_advance(lane, end, l.next);
            if (l.done && end != l.prompt.size() && !scope.final) {
                // the last unit reached past this piece: the prompt ended early, the id waits for the final piece
            } else if (!l.done && scope.final) {
                throw std::logic_error("stepped prompts: the task did not end with the prompt");
            }
        }
        if (!scope.final) return std::nullopt;
        const std::uint32_t next = l.next;
        l = Lane{};
        return next;
    }
    std::vector<Lane> lanes_;
    std::uint64_t stepped_calls_ = 0, settled_ = 0;
};

}  // namespace strix::serve
