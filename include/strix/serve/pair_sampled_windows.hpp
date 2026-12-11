#pragma once

#include "strix/serve/cohort_decode.hpp"
#include "strix/serve/slot_windows.hpp"

#include <algorithm>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <span>
#include <stdexcept>
#include <utility>
#include <vector>

namespace strix::serve {

struct ScoreRowCopy {
    std::uint32_t source, destination, rows;
};

// Accepted rows and next-token inputs for a deferred target commit.
struct SpecKeep {
    std::uint32_t slot, row0;
    std::uint64_t pos;
    std::uint32_t keep;
    std::vector<std::uint32_t> catch_up;
    std::uint32_t retained_pass_end = 0;
};

template <class Ops>
concept ScoredRoundOps = requires(Ops& ops, const Ops& view, std::span<const ScoreRowCopy> copies,
                                  std::span<CohortSampleWindow> windows, TokenSampler& sampler) {
    ops.begin_cohort_scores(std::size_t{}, std::size_t{});
    ops.save_cohort_pass(std::uint32_t{}, std::uint32_t{}, copies);
    ops.finish_cohort_scores();
    { view.cohort_vocabulary() } -> std::convertible_to<std::uint32_t>;
    { ops.cohort_score_row(std::uint32_t{}) } -> std::same_as<std::span<const float>>;
    { view.cohort_device_sampling() } -> std::convertible_to<bool>;
    ops.sample_cohort_windows(windows);
    { ops.sample_cohort_first(std::uint32_t{}, std::uint32_t{}, sampler, std::uint64_t{}) }
        -> std::convertible_to<std::uint32_t>;
};

// Maps logical lane order to the target's pass-local hidden rows and to a
// compact score image. The target supplies each pass's hidden offsets and flags.
struct ScoredPassRows {
    std::span<const std::uint32_t> hidden, flags;
};

class ScoredRound {
public:
    [[nodiscard]] bool pending() const noexcept { return pending_; }

    template <ScoredRoundOps Ops, class Prepare, class Forward>
    CohortVerifyWork stage(Ops& ops, std::span<const session::SlotRows> lanes, std::size_t rows, std::size_t picks,
                           std::span<const CohortGroup> groups, SlotWindowLimits limits,
                           std::uint32_t pass_rows, Prepare&& prepare, Forward&& forward) {
        if (pending_ || lanes.size() != groups.size())
            throw std::logic_error("cannot open a scored verify round");
        limits.max_window = std::min(limits.max_window, pass_rows);
        check_slot_windows("scored round", lanes, rows, picks, limits);
        std::size_t score_rows = 0;
        for (std::size_t i = 0; i < groups.size(); ++i) {
            if (groups[i].lane != lanes[i].slot || groups[i].rows != lanes[i].rows)
                throw std::logic_error("score groups differ from the verify windows");
            if (groups[i].reads_scores) score_rows += groups[i].rows;
        }
        prepare();
        window_by_slot_.assign(limits.slots, kNoRow);
        score_by_row_.assign(rows, kNoRow);
        windows_.resize(lanes.size());
        flags_.resize(rows);
        copies_.reserve(pass_rows);
        ops.begin_cohort_scores(rows, score_rows);
        CohortVerifyWork work{};
        std::uint32_t next_score = 0;
        for_each_slot_pass(lanes, pass_rows, [&](std::size_t first, std::size_t count,
                                                std::size_t offset, std::size_t width) {
            const auto pass = lanes.subspan(first, count);
            const auto image = forward(pass, offset, width);
            if (image.hidden.size() != count || image.flags.size() < width)
                throw std::logic_error("score image differs from the verify pass");
            copies_.clear();
            const auto row0 = static_cast<std::uint32_t>(offset);
            const auto pass_width = static_cast<std::uint32_t>(width);
            auto logical = row0;
            for (std::size_t i = 0; i < count; ++i) {
                const auto [slot, n] = pass[i];
                const auto hidden = image.hidden[i];
                if (hidden > pass_width - n) throw std::logic_error("score window exceeds its hidden image");
                auto& window = windows_[first + i];
                window = {slot, logical, row0 + hidden, row0 + pass_width, kNoRow, n};
                window_by_slot_[slot] = first + i;
                std::copy_n(image.flags.begin() + hidden, n, flags_.begin() + logical);
                if (groups[first + i].reads_scores) {
                    window.score = next_score;
                    copies_.push_back({hidden, next_score, n});
                    for (std::uint32_t j = 0; j < n; ++j) score_by_row_[logical + j] = next_score++;
                }
                logical += n;
            }
            ops.save_cohort_pass(row0, pass_width, copies_);
            ++work.passes;
            work.physical_rows += pass_width;
            work.max_pass_rows = std::max(work.max_pass_rows, pass_width);
        });
        ops.finish_cohort_scores();
        pending_ = true;
        return work;
    }

    void note_prefill(std::uint32_t slot, std::uint32_t pick) noexcept {
        prefill_slot_ = slot;
        prefill_pick_ = pick;
    }

    template <ScoredRoundOps Ops>
    std::uint32_t sample_row(Ops& ops, std::uint32_t row, TokenSampler& sampler, std::uint64_t position,
                             std::span<const std::uint64_t> positions) const {
        if (pending_) return sampler.decide(ops.cohort_score_row(score_index(row)), position, nullptr).token;
        if (row != 0U || prefill_slot_ >= positions.size() || position != positions[prefill_slot_])
            throw std::logic_error("the sampled prompt's final row is unavailable");
        return ops.sample_cohort_first(prefill_slot_, prefill_pick_, sampler, position);
    }

    template <ScoredRoundOps Ops>
    [[nodiscard]] std::span<const float> score_row(Ops& ops, std::uint32_t slot, std::uint32_t row) const {
        if (!pending_) throw std::logic_error("no pending score rows");
        const auto& window = windows_.at(window_by_slot_.at(slot));
        if (window.score == kNoRow || row >= window.rows)
            throw std::logic_error("missing staged score row");
        return ops.cohort_score_row(window.score + row);
    }

    template <ScoredRoundOps Ops>
    void sample(Ops& ops, std::span<CohortSampleWindow> samples) const {
        if (!pending_) throw std::logic_error("no pending score rows");
        for (auto& sample : samples) sample.lane = score_index(sample.lane);
        ops.sample_cohort_windows(samples);
    }

    std::vector<SpecKeep> commit(std::span<const session::SlotRows> lanes, std::span<const std::uint32_t> tokens,
                                 std::span<const std::uint32_t> keep, std::span<const std::uint32_t> terminal,
                                 std::span<std::uint64_t> positions) {
        if (!pending_ || lanes.size() != windows_.size() || tokens.size() != flags_.size() ||
            terminal.size() != lanes.size() || positions.size() < window_by_slot_.size())
            throw std::logic_error("selected commit differs from staged verify");
        check_slot_keeps("scored round", lanes, keep);
        std::vector<SpecKeep> selected;
        selected.reserve(lanes.size());
        for (std::size_t i = 0; i < lanes.size(); ++i) {
            const auto& window = windows_[i];
            if (lanes[i].slot != window.slot || lanes[i].rows != window.rows)
                throw std::logic_error("selected commit windows differ from staged verify");
            if (keep[i] == 0U) continue;
            const auto flags = std::span(flags_).subspan(window.offset, keep[i]);
            if (std::ranges::any_of(flags, [](auto flag) { return flag != 0U; }))
                throw std::runtime_error("non-finite required row: request aborted (as plain sampling)");
            const auto prefix = tokens.subspan(window.offset + 1U, keep[i] - 1U);
            std::vector<std::uint32_t> catch_up(prefix.begin(), prefix.end());
            catch_up.push_back(terminal[i]);
            selected.push_back({window.slot, window.hidden, positions[window.slot], keep[i],
                                std::move(catch_up), window.pass_end});
        }
        std::ranges::sort(selected, {}, &SpecKeep::row0);
        for (const auto& k : selected) positions[k.slot] += k.keep;
        pending_ = false;
        return selected;
    }

    void discard(std::span<const std::uint32_t> keep) {
        if (std::ranges::any_of(keep, [](auto count) { return count != 0U; }))
            throw std::logic_error("scored verify needs its selected tokens");
        pending_ = false;
    }

private:
    static constexpr auto kNoRow = ~std::uint32_t{0};
    [[nodiscard]] std::uint32_t score_index(std::uint32_t row) const {
        if (!pending_) throw std::logic_error("no pending score rows");
        const auto score = score_by_row_.at(row);
        if (score == kNoRow) throw std::logic_error("missing staged score row");
        return score;
    }

    struct Window {
        std::uint32_t slot, offset, hidden, pass_end, score, rows;
    };
    bool pending_ = false;
    std::uint32_t prefill_slot_ = kNoRow, prefill_pick_ = 0U;
    std::vector<Window> windows_;
    std::vector<std::size_t> window_by_slot_;
    std::vector<std::uint32_t> score_by_row_, flags_;
    std::vector<ScoreRowCopy> copies_;
};

template<class Transfer>
void for_each_score_frame(std::size_t values, std::size_t frame_values, Transfer transfer) {
    if (frame_values == 0U) throw std::invalid_argument("pair score rows: empty frame capacity");
    for (std::size_t first = 0; first < values;) {
        const auto count = std::min(frame_values, values - first);
        transfer(first, count);
        first += count;
    }
}

// Joins a packed run of vocabulary shards on the selecting rank. The shard
// uses row-major order. Transport frames can cross vocabulary row boundaries.
class PairScoreRows {
public:
    template<class Exchange>
    std::span<const float> gather(std::span<const float> local, std::size_t width, bool paired, bool lead,
                                 std::size_t frame_floats, Exchange exchange) {
        if (width == 0U || local.size() % width != 0U || (paired && frame_floats == 0U))
            throw std::invalid_argument("pair score rows: invalid shard geometry");
        if (!paired) return local;

        joined_.resize(lead ? local.size() * 2U : 0U);
        peer_.resize(lead ? local.size() : 0U);
        scratch_.resize(std::min(frame_floats, local.size()));
        for_each_score_frame(local.size(), frame_floats, [&](std::size_t first, std::size_t count) {
            auto scratch = std::span(scratch_).first(count);
            if (lead) exchange(std::span<const float>(scratch), std::span(peer_).subspan(first, count));
            else exchange(local.subspan(first, count), scratch);
        });
        if (lead) {
            for (std::size_t first = 0; first < local.size(); first += width) {
                std::ranges::copy(local.subspan(first, width), joined_.begin() + static_cast<std::ptrdiff_t>(2U * first));
                std::ranges::copy(std::span(peer_).subspan(first, width),
                                  joined_.begin() + static_cast<std::ptrdiff_t>(2U * first + width));
            }
        }
        return joined_;
    }

private:
    std::vector<float> joined_, peer_, scratch_;
};

} // namespace strix::serve
