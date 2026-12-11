#pragma once

#include "core/pointwise.hpp"
#include "core/residual_image_pool.hpp"
#include "strix/env_flags.hpp"
#include "strix/exec/step_lanes.hpp"
#include "strix/serve/async_decode.hpp"
#include "strix/serve/device_decode_mailbox.hpp"
#include "strix/session/slot_rows.hpp"
#include "strix/session/step_replay.hpp"
#include "strix/spec/draft_input_ring.hpp"

#include <algorithm>
#include <concepts>
#include <limits>
#include <memory>
#include <span>
#include <type_traits>
#include <utility>
#include <vector>

namespace strix::serve {

// The new routes stay opt-in until their native identity gate
// (extended_decode_advance_enabled, strix/serve/async_decode.hpp). The
// original linear single-pass path still follows the scheduler's default.

// Window trait (STRIX_SPEC_LAGGED_COMMIT): picks that also describe the verify window each lane ran. The advance then
// runs once per lane over the cohort table: every row of the lane moves by the lane's device greedy prefix (keep), the
// first row takes the bonus pick (the target pick at the last kept row) and the following rows the next drafts. The
// table then holds round N+1's rows without a host round trip.
template <class Picks>
concept WindowAdvancePicks = requires(const Picks& picks, unsigned lane) {
    { picks.window_start(lane) } -> std::convertible_to<unsigned>;
    { picks.window_keep(lane) } -> std::convertible_to<unsigned>;
    { picks.draft(lane, lane) } -> std::convertible_to<unsigned>;
};

// Device buffers of a resident greedy round for the window trait: target picks per row, the lane row starts
// (starts[lanes] = rows), the device greedy prefixes and the next drafts (`stride` per lane).
struct GreedyWindowPicks {
    const unsigned* picks;
    const unsigned* starts;
    const unsigned* keeps;
    const unsigned* drafts;
    unsigned stride;

    __device__ unsigned operator()(unsigned row) const { return picks[row]; }
    __device__ unsigned window_start(unsigned lane) const { return starts[lane]; }
    __device__ unsigned window_keep(unsigned lane) const { return keeps[lane]; }
    __device__ unsigned draft(unsigned lane, unsigned row) const { return drafts[std::size_t{lane} * stride + row]; }
};

// The window trait over the device greedy prefix of a mixed round: target picks by row (any row picks functor, e.g.
// core::ResidentGreedy::DevicePicks), the prefix pass's lane row starts and keeps, and the drafter's next proposals
// (`stride` per drafter lane; a pick with a failure or an out-of-vocabulary token ends the lane's chain). It feeds the
// drafter's input ring (spec::WriteDraftRing, strix/spec/draft_input_ring.hpp).
template <class RowPicks, class Draft>
struct DraftWindowPicks {
    RowPicks picks;
    const std::uint32_t* starts;
    const std::uint32_t* keeps;
    const Draft* drafts;
    unsigned stride;
    unsigned vocabulary;

    __device__ unsigned operator()(unsigned row) const { return picks(row); }
    __device__ unsigned window_start(unsigned lane) const { return starts[lane]; }
    __device__ unsigned window_keep(unsigned lane) const { return keeps[lane]; }
    __device__ unsigned draft(unsigned lane, unsigned i) const {
        if (i >= stride) return vocabulary;
        const auto& pick = drafts[std::size_t{lane} * stride + i];
        return pick.failure != 0U ? vocabulary : pick.token;
    }
};

// Lagged round N+1 from the drafter's input ring (STRIX_SPEC_LAGGED_COMMIT, EXACT): pointwise over the lanes of the
// planned N+1 window (spec::apply_draft_ring_lane), each lane's table rows [starts[lane], starts[lane + 1]) take the
// ring's newest entry of `slots[lane]` (bonus, then chained drafts) at positions spec::draft_ring_window_start(entry)
// + i, when the entry is ready, its lease matches grants[lane] (lease, planned start, depth; the anchor is the
// entry's own) and its chain covers the window. A lane whose starts are not monotone or leave the table (`capacity`
// rows), or that does not qualify, keeps its planned rows and sets fallback[lane] = 1. fallback[] is written only for
// such lanes: ClearDraftRingFallback runs first on the same stream. Launched on the decoder stream after round N's
// spec::AdvanceDraftRingHead (stream order) and before round N+1's target pass (DraftRingRowsStage::enqueue).
struct ApplyDraftRingRows {
    exec::CohortTableRow* table;
    const std::uint32_t* starts;  // lanes + 1
    const std::uint32_t* slots;
    const spec::DraftRingGrant* grants;
    spec::DraftRingView ring;
    std::uint32_t* fallback;
    unsigned lanes;
    unsigned capacity;  // rows of `table`

    __device__ void operator()(std::size_t index) const {
        if (index >= lanes) return;
        const auto lane = static_cast<unsigned>(index);
        if (!spec::apply_draft_ring_lane(table, starts, slots, grants, ring, lane, capacity)) fallback[lane] = 1U;
    }
};

struct ClearDraftRingFallback {
    std::uint32_t* fallback;
    unsigned lanes;
    __device__ void operator()(std::size_t index) const {
        if (index < lanes) fallback[index] = 0U;
    }
};

// Clears fallback[] and launches ApplyDraftRingRows over `lanes` lanes on `stream` (eager or under capture).
inline void enqueue_draft_ring_rows(const ApplyDraftRingRows& apply, device::native::Stream stream) {
    if (apply.lanes == 0U) return;
    device::native::check(core::pointwise::elements(apply.lanes, ClearDraftRingFallback{apply.fallback, apply.lanes},
                                                    stream), "clear draft ring fallback");
    device::native::check(core::pointwise::elements(apply.lanes, apply, stream), "apply draft ring rows");
}

// Backend contract (STRIX_SPEC_LAGGED_COMMIT, EXACT): submit_resident_greedy_ahead.
//
// The cohort calls `bool submit_resident_greedy_ahead(lanes, tokens, top, stops, keep, usable, collect)` with round N
// submitted and its reply deferred, and round N+1 planned over N's staged head (`tokens` may hold placeholders: the
// device fills the rows from the drafter's ring). On return round N is always collected (`collect()` ran exactly once):
//  - true: round N+1 was built and submitted BEFORE `collect()`: its rows came from the device ring
//    (ApplyDraftRingRows), so the host never read N's reply to build N+1. top / keep / usable hold N+1's reply; a lane
//    the device could not build (fallback: no ready entry, a lease or start that does not match, a partial keep of N,
//    an eager pass) reports keep = usable = 0 and its lagged window holds nothing to commit: the cohort re-runs it
//    synchronously after N commits.
//  - false: nothing of N+1 ran; `collect()` ran first and the cohort runs N+1 the synchronous way after committing N.
// submit_resident_greedy_ahead_or_sync is the default form for a backend without the entry point.
template <class Backend>
concept SubmitsResidentGreedyAhead = requires(Backend& backend, std::span<const session::SlotRows> lanes,
                                              std::span<std::uint32_t> words,
                                              std::span<const std::span<const std::uint32_t>> stops) {
    { backend.submit_resident_greedy_ahead(lanes, words, words, stops, words, words, [] {}) } -> std::convertible_to<bool>;
};

template <class Backend, class Collect>
bool submit_resident_greedy_ahead_or_sync(Backend& backend, std::span<const session::SlotRows> lanes,
                                          std::span<std::uint32_t> tokens, std::span<std::uint32_t> top,
                                          std::span<const std::span<const std::uint32_t>> stops,
                                          std::span<std::uint32_t> keep, std::span<std::uint32_t> usable,
                                          Collect&& collect) {
    if constexpr (SubmitsResidentGreedyAhead<Backend>) {
        return backend.submit_resident_greedy_ahead(lanes, tokens, top, stops, keep, usable,
                                                    std::forward<Collect>(collect));
    } else {
        collect();
        return false;
    }
}

// The source is from the current target's picks. An invalid pick will
// fail current-round validation; use a valid embedding address meanwhile.
// With window picks (WindowAdvancePicks) the index is a lane and active_rows counts lanes; only the table form exists.
template <class Picks>
struct AdvanceDecodeRows {
    Picks picks;
    exec::StepBlock* block;
    exec::CohortTableRow* table;
    session::StepDescriptor* step;
    unsigned vocabulary;
    unsigned active_rows = 1U;

    __device__ void operator()(std::size_t row) const {
        if constexpr (WindowAdvancePicks<Picks>) {
            advance_window(static_cast<unsigned>(row));
            return;
        }
        const bool padding = row >= active_rows;
        // The table pads with token 0. Step blocks repeat the first token.
        const auto token = padding && table ? 0U : picks(padding ? 0U : static_cast<unsigned>(row));
        const auto safe = token < vocabulary ? token : 0U;
        if (table) {
            table[row].token = safe;
            ++table[row].position;
        } else if (block) {
            block->row[row].token = safe;
            ++block->row[row].position;
        } else {
            step->token = safe;
            ++step->position;
        }
    }

private:
    __device__ void advance_window(unsigned lane) const {
        if (lane >= active_rows || !table) return;
        const auto start = picks.window_start(lane);
        const auto end = picks.window_start(lane + 1U);
        const auto keep = picks.window_keep(lane);
        // A lane without a kept row (cancelled, keep 0) or a malformed window keeps its rows: the host reads it.
        if (keep == 0U || end <= start || keep > end - start) return;
        for (unsigned row = start; row < end; ++row) {
            const auto token = row == start ? picks(start + keep - 1U) : picks.draft(lane, row - start - 1U);
            table[row].token = token < vocabulary ? token : 0U;
            table[row].position += keep;
        }
    }
};

template <class Picks>
struct AdvanceSavedDecodeRows {
    Picks picks;
    exec::StepBlock* block;
    exec::StepBlock* saved;
    unsigned vocabulary;
    unsigned active_rows;

    __device__ void operator()(std::size_t row) const {
        // Each pass owns its input, but their cached graphs share one block.
        AdvanceDecodeRows<Picks>{picks, saved, nullptr, nullptr, vocabulary, active_rows}(row);
        if (row == 0U) block->h = saved->h;
        block->row[row] = saved->row[row];
    }
};

// Borrowed from the existing width program on the serial compute owner.
struct CohortDecodeReplay {
    exec::StepBlock* block = nullptr;
    exec::CohortTableRow* table = nullptr;
    void* graph = nullptr;
    void (*launch)(void*, device::native::Stream, unsigned) = nullptr;

    template <class Graphs>
    void bind(Graphs& graphs) {
        if constexpr (std::is_same_v<typename Graphs::DeviceRow, exec::StepBlock>) block = graphs.block();
        else table = graphs.block();
        graph = &graphs;
        launch = [](void* owner, device::native::Stream stream, unsigned rows) {
            static_cast<Graphs*>(owner)->replay_device_descriptor(stream, rows);
        };
    }
};

template <class Picks>
struct SnapshotDecodePicks {
    Picks picks;
    std::uint32_t* destination;

    __device__ void operator()(std::size_t row) const {
        destination[row] = picks(static_cast<unsigned>(row));
    }
};

// The decode reply of one step as one launch (STRIX_SERVE_COPY_FOLD): element r < rows is the pick of row r, then the
// status words, then the auxiliary word, at the reply offsets the two separate device copies wrote (same words).
template <class Picks>
struct SnapshotDecodeReply {
    Picks picks;
    std::uint32_t* destination;
    const unsigned* status;
    const unsigned* auxiliary;
    std::size_t rows;
    std::size_t status_words;

    __device__ void operator()(std::size_t element) const {
        if (element < rows) destination[element] = picks(static_cast<unsigned>(element));
        else if (element < rows + status_words) destination[element] = status[element - rows];
        else destination[element] = *auxiliary;
    }
};

class ResidentAsyncDecode {
public:
    struct Row {
        unsigned slot;
        unsigned position;
        std::span<float> history;
    };

    using Stream = device::native::Stream;

    [[nodiscard]] bool reserve(std::span<const Row> rows, std::size_t status_capacity, unsigned passes = 1U) {
        if (disabled_) return false;
        if (pending_) throw std::logic_error("decode advance still owns a forward");
        if (passes == 0U || status_capacity > (std::numeric_limits<std::size_t>::max() - rows.size()) / passes)
            return false;
        std::size_t elements = 0U;
        for (const auto& row : rows) {
            if (row.history.size() > std::numeric_limits<std::size_t>::max() - elements)
                return false;
            elements += row.history.size();
        }
        try {
            if (elements != 0U && (!history_ || history_->span().size() < elements))
                history_ = std::make_unique<device::native::Buffer<float>>(elements);
            const auto words = rows.size() + status_capacity * passes;
            if (words > reply_capacity_) {
                auto first = std::make_unique<DeviceDecodeMailbox>(words);
                auto next = std::make_unique<DeviceDecodeMailbox>(words);
                first_ = std::move(first);
                next_ = std::move(next);
                reply_capacity_ = words;
            }
            rows_.assign(rows.begin(), rows.end());
            anchors_.resize(rows.size());
            if (passes > 1U && (!packed_ || packed_->span().size() < words))
                packed_ = std::make_unique<device::native::Buffer<unsigned>>(words);
            pass_replies_.assign(passes > 1U ? passes : 0U, {});
            recorded_passes_ = recorded_rows_ = 0U;
        } catch (const std::exception&) {
            disabled_ = true;
            return false;
        }
        return true;
    }

    struct PackedPicks {
        const unsigned* data;
        __device__ unsigned operator()(unsigned row) const { return data[row]; }
    };

    [[nodiscard]] PackedPicks pass_picks(unsigned first) const { return {packed_->data() + first}; }

    // The following pass may overwrite greedy replies and model flags. Save
    // each live slice on the producer before reusing those buffers.
    template <class Picks>
    void record_pass(Stream stream, unsigned pass, unsigned first, unsigned rows, Picks picks,
                     std::span<const unsigned> status, const unsigned* auxiliary) {
        auto& reply = pass_replies_.at(pass);
        const auto offset = pass == 0U ? rows_.size() : pass_replies_[pass - 1U].end();
        const PassReply shape{offset, status.size(), auxiliary != nullptr};
        auto packed = packed_->span();
        if (pass != recorded_passes_ || first != recorded_rows_ || rows == 0U ||
            rows > rows_.size() - first || shape.end() > packed.size() || (reply.offset != 0U && reply != shape))
            throw std::logic_error("invalid split decode reply slice");
        reply = shape;
        snapshot(stream, packed.subspan(first, rows), picks, packed.data() + offset, status, auxiliary);
        ++recorded_passes_;
        recorded_rows_ += rows;
    }

    template <class Picks, class Prepare, class Validate>
    void read_current(Stream stream, Picks picks, std::span<const unsigned> status, const unsigned* auxiliary,
                      Prepare&& prepare, Validate&& validate) {
        try {
            queue(*first_, stream, picks, status, auxiliary);
            prepare();
            read_first(status.size(), auxiliary != nullptr, validate);
        } catch (...) {
            discard(stream);
            throw;
        }
    }

    template <class Picks, class Submit, class Validate>
    void submit(Stream stream, Picks picks, std::span<const unsigned> status, const unsigned* auxiliary,
                Submit&& submit_next, Validate&& validate) {
        try {
            queue(*first_, stream, picks, status, auxiliary);
            transfer_history(stream, false);
            pending_ = true;
            submit_next();
            queue(*next_, stream, picks, status, auxiliary);
            read_first(status.size(), auxiliary != nullptr, validate);
        } catch (...) {
            discard(stream);
            throw;
        }
    }

    // The incoming step was already submitted in the previous round.
    // Reuse its now-idle mailbox for one new successor before receiving it.
    template <class Picks, class Submit, class Validate>
    void advance(Stream stream, Picks picks, std::span<const unsigned> status, const unsigned* auxiliary,
                 Submit&& submit_next, Validate&& validate) {
        if (!pending_) throw std::logic_error("decode advance has no input forward");
        std::swap(first_, next_);
        try {
            transfer_history(stream, false);
            for (auto& row : rows_) ++row.position;
            submit_next();
            queue(*next_, stream, picks, status, auxiliary);
            read_first(status.size(), auxiliary != nullptr, validate);
        } catch (...) {
            discard(stream);
            throw;
        }
    }

    [[nodiscard]] bool pending() const noexcept { return pending_; }
    [[nodiscard]] bool disabled() const noexcept { return disabled_; }

    [[nodiscard]] std::span<const unsigned> current_tokens() const noexcept { return anchors_; }

    [[nodiscard]] bool matches(std::span<const unsigned> slots, std::span<const unsigned> ids) const {
        return pending_ && slots.size() == rows_.size() && std::ranges::equal(anchors_, ids) &&
            std::ranges::equal(rows_, slots, {}, &Row::slot);
    }

    [[nodiscard]] std::span<const Row> rows() const noexcept { return rows_; }

    template <class Validate>
    void receive(std::span<unsigned> output, Validate&& validate) {
        if (!pending_ || output.size() != rows_.size())
            throw std::logic_error("invalid advanced decode reply");
        const auto reply = next_->receive();
        validate_reply(reply, status_words_, auxiliary_, validate);
        std::ranges::copy(reply.first(rows_.size()), output.begin());
        pending_ = false;
    }

    void discard(Stream stream) {
        if (first_) first_->discard();
        if (next_) next_->discard();
        if (!pending_) return;
        pending_ = false;
        // The tentative row did not replace any committed KV row. Restore
        // histories; the slot can reuse the reserved pages at its old frontier.
        transfer_history(stream, true);
        device::native::synchronize(stream);
    }

private:
    struct PassReply {
        std::size_t offset = 0U, status = 0U;
        bool auxiliary = false;
        [[nodiscard]] std::size_t end() const { return offset + status + auxiliary; }
        bool operator==(const PassReply&) const = default;
    };

    template <class Validate>
    void validate_reply(std::span<const unsigned> reply, std::size_t status_words, bool auxiliary, Validate& validate) {
        if (pass_replies_.empty()) {
            validate(reply.subspan(rows_.size(), status_words), auxiliary ? reply.back() : 0U);
            return;
        }
        for (const auto& pass : pass_replies_)
            validate(reply.subspan(pass.offset, pass.status), pass.auxiliary ? reply[pass.end() - 1U] : 0U);
    }

    template <class Validate>
    void read_first(std::size_t status_words, bool auxiliary, Validate&& validate) {
        const auto reply = first_->receive();
        validate_reply(reply, status_words, auxiliary, validate);
        std::ranges::copy(reply.first(rows_.size()), anchors_.begin());
    }

    template <class Picks>
    void queue(DeviceDecodeMailbox& mailbox, Stream stream, Picks picks,
               std::span<const unsigned> status, const unsigned* auxiliary) {
        if (!pass_replies_.empty()) {
            if (recorded_passes_ != pass_replies_.size() || recorded_rows_ != rows_.size())
                throw std::logic_error("incomplete split decode reply");
            mailbox.submit(stream, pass_replies_.back().end(), [&](auto destination) {
                device::native::copy(destination.data(), packed_->data(), destination.size_bytes(),
                                     device::native::device_to_device, stream);
            });
            recorded_passes_ = recorded_rows_ = 0U;
            return;
        }
        status_words_ = status.size();
        auxiliary_ = auxiliary != nullptr;
        mailbox.submit(stream, rows_.size() + status_words_ + auxiliary_, [&](auto destination) {
            snapshot(stream, destination.first(rows_.size()), picks, destination.data() + rows_.size(), status, auxiliary);
        });
    }

    template <class Picks>
    static void snapshot(Stream stream, std::span<unsigned> tokens, Picks picks, unsigned* flags,
                         std::span<const unsigned> status, const unsigned* auxiliary) {
        if (core::copy_fold_enabled() && flags == tokens.data() + tokens.size()) {
            const std::size_t words = tokens.size() + status.size() + (auxiliary ? 1U : 0U);
            device::native::check(core::pointwise::elements(words,
                SnapshotDecodeReply<Picks>{picks, tokens.data(), status.data(), auxiliary, tokens.size(), status.size()},
                stream), "snapshot decode reply");
            return;
        }
        device::native::check(core::pointwise::elements(tokens.size(),
            SnapshotDecodePicks<Picks>{picks, tokens.data()}, stream), "snapshot decode picks");
        if (!status.empty())
            device::native::copy(flags, status.data(), status.size_bytes(), device::native::device_to_device, stream);
        if (auxiliary)
            device::native::copy(flags + status.size(), auxiliary, sizeof(unsigned), device::native::device_to_device, stream);
    }

    void transfer_history(Stream stream, bool restore) {
        std::size_t offset = 0U;
        for (const auto& row : rows_) {
            if (row.history.empty()) continue;
            auto* saved = history_->data() + offset;
            auto* live = row.history.data();
            device::native::copy(restore ? live : saved, restore ? saved : live,
                                 row.history.size_bytes(), device::native::device_to_device, stream);
            offset += row.history.size();
        }
    }

    std::unique_ptr<DeviceDecodeMailbox> first_, next_;
    std::unique_ptr<device::native::Buffer<float>> history_;
    std::unique_ptr<device::native::Buffer<unsigned>> packed_;
    std::vector<Row> rows_;
    std::vector<unsigned> anchors_;
    std::vector<PassReply> pass_replies_;
    std::size_t reply_capacity_ = 0U;
    std::size_t status_words_ = 0U;
    unsigned recorded_passes_ = 0U, recorded_rows_ = 0U;
    bool auxiliary_ = false;
    bool pending_ = false;
    bool disabled_ = false;
};

}  // namespace strix::serve
