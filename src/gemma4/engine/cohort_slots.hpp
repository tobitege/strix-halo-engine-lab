#pragma once

#include "coordinator.hpp"
#include "strix/serve/greedy_row_selection.hpp"
#include "strix/serve/packed_slot_cohort.hpp"
#include "strix/session/slot_book.hpp"

#include <algorithm>
#include <span>
#include <mutex>

namespace strix::gemma4::engine {

// The family already has a row forward and one transactional KV stream per
// request. Translate the shared slot plan into that forward's RowPlan ABI.
class CohortSlots {
public:
    // HostTarget's exact row forward accepts up to eight live rows.
    static constexpr std::uint32_t max_rows = 8;

    explicit CohortSlots(Backend& backend, std::mutex* mutex = nullptr) : backend_(backend), mutex_(mutex) {}
    [[nodiscard]] std::uint32_t vocab() const { return backend_.config().vocab; }
    [[nodiscard]] bool aborts_slot_windows() const { return true; }

    void configure_slots(std::uint32_t slots) {
        book_.configure(slots, backend_.config().max_positions, max_rows);
        streams_.resize(slots);
        pending_.reserve(slots);
        rows_.reserve(max_rows);
    }

    void reset_slot(std::uint32_t slot) {
        if (!pending_.empty()) throw std::logic_error("Gemma4 reset during a staged forward");
        book_.reset(slot);
        streams_.at(slot).reset();
    }

    void release_slot(std::uint32_t slot) {
        reset_slot(slot);
    }

    void forward_slots(std::span<const session::SlotRows> groups, std::span<const std::uint32_t> ids,
                       std::uint32_t eager, std::span<std::uint32_t> top, bool want_head) {
        if (!pending_.empty()) throw std::logic_error("Gemma4 forward has uncommitted rows");
        const auto& plan = book_.plan(groups);
        if (ids.size() != book_.planned_rows() || top.size() != ids.size() || eager > plan.size())
            throw std::invalid_argument("Gemma4 packed forward geometry");

        rows_.clear();
        try {
            for (const auto& group : plan) {
                auto& stream = streams_.at(group.slot);
                if (!stream && group.pos0 == 0U)
                    stream = backend_.create_stream(backend_.config().max_positions);
                if (!stream || stream->frontier() != group.pos0)
                    throw std::logic_error("Gemma4 KV frontier differs from the slot plan");
                auto txn = stream->begin();
                for (std::uint32_t i = 0; i < group.rows; ++i) {
                    const auto row = group.row0 + i;
                    rows_.push_back({group.slot, 0U, std::uint64_t(group.pos0) + i, ids[row], txn.get(), row,
                                     true, false, want_head, false});
                }
                pending_.push_back(std::move(txn));
            }

            {
                auto lock = mutex_ ? std::unique_lock(*mutex_) : std::unique_lock<std::mutex>{};
                result_ = backend_.forward_rows(rows_);
            }
            if (result_.rows != ids.size() || (want_head &&
                (result_.vocab != vocab() || result_.logits.size() != ids.size() * vocab())))
                throw std::runtime_error("Gemma4 packed forward returned invalid scores");

            if (want_head) {
                for (std::size_t row = 0; row < top.size(); ++row) {
                    const auto scores = std::span(result_.logits).subspan(row * vocab(), vocab());
                    top[row] = strix::serve::select_greedy_row(vocab(), scores);
                }
            }

            for (std::size_t i = 0; i < eager; ++i)
                pending_[i]->commit(plan[i].rows);
            pending_.erase(pending_.begin(), pending_.begin() + eager);
            book_.finish_eager(eager);
        } catch (...) {
            discard(plan);
            throw;
        }
    }

    void read_slot_logits(std::uint32_t row, std::span<float> logits) const {
        if (row >= result_.rows || logits.size() != vocab() || result_.logits.empty())
            throw std::invalid_argument("Gemma4 packed score row is unavailable");
        std::ranges::copy(std::span(result_.logits).subspan(std::size_t(row) * vocab(), vocab()), logits.begin());
    }

    void commit_slots(std::span<const std::uint32_t> keep) {
        // PackedSlotCohort may discard after commit reported an error.
        if (book_.pending().empty() && std::ranges::all_of(keep, [](auto rows) { return rows == 0U; })) return;
        book_.check_accept(keep);
        try {
            for (std::size_t i = 0; i < keep.size(); ++i)
                if (keep[i] != 0U) pending_[i]->commit(keep[i]);
            book_.commit(keep);
            pending_.clear();
        } catch (...) {
            discard(book_.pending());
            throw;
        }
    }

private:
    Backend& backend_;
    std::mutex* mutex_;
    session::SlotBook book_;
    std::vector<std::unique_ptr<StreamState>> streams_;
    std::vector<std::unique_ptr<KvTxn>> pending_;
    std::vector<RowPlan> rows_;
    ForwardResult result_;

    void discard(std::span<const session::SlotBook::Group> affected) {
        pending_.clear();  // destruction rolls back every unpublished overlay
        result_ = {};
        for (const auto& group : affected)
            if (const auto& stream = streams_[group.slot])
                book_.set_committed(group.slot, static_cast<std::uint32_t>(stream->frontier()));
        book_.discard();
    }
};

} // namespace strix::gemma4::engine
