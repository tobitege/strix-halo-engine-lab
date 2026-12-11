#pragma once
// Lane overlap of a two-stage layer split serving several independent requests (host only, model- and
// vendor-agnostic).
//
// A layer split decodes one request serially: stage 0, hop, last stage (+ head), id back. With N resident requests
// a cohort step that runs the lanes one after another costs N x (a + hop + b + back) and one device is always idle.
// The lanes are independent, so stage 0 can run lane i+1 while the last stage runs lane i: the step then costs about
// a + N x max(a, b) + hops. Every lane runs the same kernels on the same rows and the same lane state as alone, so the
// ids are the serial loop's (EXACT); only the order of the wire commands changes.
//
// issue(i)   : the lane's stage-0 work and its sends (command + seam).
// finish(i)  : the lane's reply from the last stage (+ its commit).
// overlappable(i): lane i may stay in flight while lane i+1 is issued. A lane is overlappable only when
//   - its finish touches no device state the next lane's forward overwrites, on either rank (e.g. a commit that keeps
//     every staged row is host bookkeeping; a drafter that reads the last forward's hidden rows is not), and
//   - the last stage's reply to it is small enough for the transport to buffer while stage 0 is still sending the
//     next lane's seam (an id: yes; a vocabulary of scores: no).
// At most two lanes are in flight, and finishes keep the issue order, so a last stage that serves commands in arrival
// order needs no change. Deadlock-free under those two conditions: a stage 0 blocked sending lane i+1 waits only for
// the last stage to finish lane i and post its small reply.
// Home: shared (strix/pair); first binder: the ERNIE pair serve lanes (src/ernie/serve/hip_session.hip).
//
// Cross-step cohort rotation keeps one cohort per stage in flight. A cohort may be issued again after
// its previous reply, while the remaining cohorts still occupy later stages.
// With weight work W (shared by the rows of one pass) and per-row state work K (rows x context), grouped costs about
// 2(W + K) and rotated about 2W + K: rotation pays when K is not small next to W (long contexts, several requests),
// and gains nothing when K << W. choose_decode_shape decides from the binder's MEASURED per-stage costs.
// Exactness: every request keeps its rows and state; what changes is the pass a row shares (its other rows AND the
// row count, which may select a different kernel, tiling or split). Any shape other than the binder's current one is
// therefore EXACT only when its batched pass is row-invariant in both senses, which the binder states in
// DecodeShapeInputs::rows_invariant; without it choose_decode_shape keeps grouped.
// With FIFO finishes and blocking sends, each reply path must accommodate up to depth - 1 whole replies while the
// leader sends another seam. A binder whose finish sends a commit must also accommodate that message. After an
// issue/finish failure, the binder tears down the session or accounts for the unfinished rounds.
// Drained steps: a binder whose scheduler hands it one serve step at a time runs rotate_decode_cohorts with one round
// per cohort (issue A, issue B, finish A, finish B) and sets DecodeShapeInputs::drained_steps, which prices that step's
// makespan. DecodeShapeMeter feeds choose_decode_shape from the binder's own stage timings (StageCostFit) and demotes
// a shape whose measured rounds do not beat grouped. First binder: the ERNIE packed decode round
// (include/strix/ernie/pair_speculation.hpp, PairDecodeShapes).
#include "strix/dist/link_cost.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <limits>
#include <optional>
#include <numeric>
#include <span>
#include <stdexcept>
#include <utility>
#include <vector>

namespace strix::pair {

// Runs issue(i) then finish(i) for every lane i in [0, lanes), finishes in issue order. When `overlap` is set, a lane
// with overlappable(i) is finished after issue(i + 1); any other lane is finished before the next issue. Returns the
// number of lanes that were finished after their successor's issue (0 when nothing overlapped).
template <class Issue, class Finish, class Overlappable>
std::size_t overlap_two_stage_lanes(std::size_t lanes, Issue&& issue, Finish&& finish, Overlappable&& overlappable,
                                    bool overlap = true) {
    std::optional<std::size_t> pending;
    std::size_t overlapped = 0;
    for (std::size_t i = 0; i < lanes; ++i) {
        issue(i);
        if (pending) {
            finish(*pending);
            pending.reset();
            ++overlapped;
        }
        if (overlap && i + 1U < lanes && overlappable(i)) pending = i;
        else finish(i);
    }
    return overlapped;
}

// One ready row of a decode round. state_cost: the row's per-row state work in the binder's unit (e.g. context rows
// read by attention); only its ratio between rows matters for the split.
struct DecodeRow {
    std::uint32_t lane = 0;
    double state_cost = 0.0;
};

// Each cohort keeps its rows in input (wire) order.
using DecodeCohorts = std::vector<std::vector<std::uint32_t>>;

// Splits the rows into cohorts with balanced state cost, then balanced row count; deterministic (rows are placed
// largest cost first, ties by input position; a row goes to the cohort with the smaller cost sum, then fewer rows,
// then lowest cohort index). Throws on a duplicate lane or a negative / non-finite cost.
inline DecodeCohorts split_decode_cohorts(std::span<const DecodeRow> rows, std::size_t stages = 2U) {
    if (stages == 0U) throw std::invalid_argument("decode cohorts: need at least one stage");
    std::vector<std::size_t> order(rows.size());
    std::iota(order.begin(), order.end(), std::size_t{0});
    for (const auto& row : rows)
        if (!std::isfinite(row.state_cost) || row.state_cost < 0.0)
            throw std::invalid_argument("decode cohorts: row state cost must be finite and >= 0");
    std::ranges::sort(order, {}, [&](std::size_t i) { return rows[i].lane; });  // one O(n log n) duplicate scan
    if (std::ranges::adjacent_find(order, {}, [&](std::size_t i) { return rows[i].lane; }) != order.end())
        throw std::invalid_argument("decode cohorts: duplicate lane");
    std::iota(order.begin(), order.end(), std::size_t{0});
    std::stable_sort(order.begin(), order.end(),
                     [&](std::size_t x, std::size_t y) { return rows[x].state_cost > rows[y].state_cost; });
    std::vector<double> cost(stages);
    std::vector<std::vector<std::size_t>> picked(stages);
    for (const auto i : order) {
        std::size_t c = 0;
        for (std::size_t j = 1; j < stages; ++j)
            if (cost[j] < cost[c] || (cost[j] == cost[c] && picked[j].size() < picked[c].size())) c = j;
        cost[c] += rows[i].state_cost;
        picked[c].push_back(i);
    }
    DecodeCohorts out(stages);
    for (std::size_t c = 0; c < stages; ++c) {
        std::sort(picked[c].begin(), picked[c].end());
        for (const auto i : picked[c]) out[c].push_back(rows[i].lane);
    }
    return out;
}

struct RotationStats {
    std::uint64_t issued = 0, finished = 0;
    std::uint64_t overlapped = 0;          // finishes that ran while another cohort was in flight
    std::vector<std::uint64_t> rounds;     // finished rounds per cohort
};

enum class RotationIssue : std::uint8_t { issued, blocked, retired };

// Each advance finishes at most one round in wire order. An owner may keep
// this state across scheduler turns and retry a cohort when its backing or
// input becomes ready. A live round may overlap only when the owner can
// buffer its reply and issue the new round without reusing live scratch.
class DecodeRotation {
public:
    DecodeRotation() { stats_.rounds.resize(2); }
    template <class Issue, class Finish, class CanOverlap>
    bool advance(Issue&& issue, Finish&& finish, CanOverlap&& can_overlap) {
        bool progress = false;
        for (std::size_t c = 0; c < in_flight_.size(); ++c) {
            if (retired_[c] || in_flight_[c]) continue;
            if (queued_ != 0U && !can_overlap(fifo_[0], c)) break;
            const auto outcome = issue(c);
            if (outcome == RotationIssue::blocked) continue;
            progress = true;
            if (outcome == RotationIssue::retired) {
                retired_[c] = true;
                continue;
            }
            in_flight_[c] = true;
            fifo_[queued_++] = c;
            ++stats_.issued;
        }
        if (queued_ == 0U) return progress;
        const auto c = fifo_[0];
        finish(c);
        fifo_[0] = fifo_[1];
        --queued_;
        in_flight_[c] = false;
        ++stats_.finished;
        ++stats_.rounds[c];
        if (queued_ != 0U) ++stats_.overlapped;
        return true;
    }

    [[nodiscard]] bool retired() const noexcept { return queued_ == 0U && retired_[0] && retired_[1]; }
    [[nodiscard]] std::size_t pending() const noexcept { return queued_; }
    [[nodiscard]] const RotationStats& stats() const noexcept { return stats_; }

private:
    std::array<bool, 2> retired_{}, in_flight_{};
    std::array<std::size_t, 2> fifo_{};
    std::size_t queued_ = 0;
    RotationStats stats_;
};

// Rotates stage-count cohorts across steps. issue(c) issues cohort c's next round (its stage-0 work and sends) and returns
// false when the cohort has nothing left to issue, which removes it from the rotation for good. finish(c) takes the
// cohort's reply and commits it. A cohort is never issued while its previous round is unfinished (one step in flight
// per request), at most depth rounds are in flight, and finishes keep the issue order. With one cohort left this is
// the serial loop.
// Membership: the binder may change which rows a cohort carries only inside issue(c) (rows that just finished leave,
// new rows join); a row must never be in both cohorts. A retired cohort does not come back: new rows then join the
// remaining cohorts. To re-split, retire every cohort and call again. The drain is not priced by the steady-state model,
// while grouped_ms / lanes_ms are whole-step makespans (fill and drain included), as their drivers run.
template <class Issue, class Finish>
RotationStats rotate_decode_cohorts(std::size_t stages, Issue&& issue, Finish&& finish,
                                    std::size_t depth = 0U) {
    if (depth == 0U) depth = stages;
    if (stages == 0U || depth > stages) throw std::invalid_argument("decode rotation: invalid stages or depth");
    std::deque<std::size_t> ready(stages), in_flight;
    std::iota(ready.begin(), ready.end(), std::size_t{0});
    RotationStats out;
    out.rounds.resize(stages);
    for (;;) {
        while (!ready.empty() && in_flight.size() < depth) {
            const auto c = ready.front();
            ready.pop_front();
            if (!issue(c)) continue;
            in_flight.push_back(c);
            ++out.issued;
        }
        if (in_flight.empty()) break;
        const auto c = in_flight.front();
        in_flight.pop_front();
        finish(c);
        ready.push_back(c);
        ++out.finished;
        ++out.rounds[c];
        if (!in_flight.empty()) ++out.overlapped;
    }
    return out;
}
template <class Issue, class Finish>
RotationStats rotate_decode_cohorts(Issue&& issue, Finish&& finish) {
    return rotate_decode_cohorts(2U, std::forward<Issue>(issue), std::forward<Finish>(finish));
}

// A caller that receives one HTTP step at a time can fill the two cohorts with distinct one-row
// requests from that step. Keep the existing per-lane drain if a reply or commit needs a barrier.
template <class Issue, class Finish, class Safe>
std::size_t rotate_decode_lane_step(std::size_t lanes, Issue&& issue, Finish&& finish, Safe&& safe, bool overlap) {
    bool rotate = overlap && lanes > 1U;
    for (std::size_t row = 0; rotate && row + 1U < lanes; ++row) rotate = safe(row);
    if (!rotate) return overlap_two_stage_lanes(lanes, issue, finish, safe, overlap);
    std::size_t next = 0;
    std::array<std::size_t, 2> active{};
    const auto stats = rotate_decode_cohorts(active.size(), [&](std::size_t cohort) {
        if (next == lanes) return false;
        active[cohort] = next++;
        issue(active[cohort]);
        return true;
    }, [&](std::size_t cohort) { finish(active[cohort]); });
    return static_cast<std::size_t>(stats.overlapped);
}

// Measured per-stage cost of one batched decode pass: fixed (weights, launches) + per row + per unit of state cost.
struct StageDecodeCost {
    double fixed_ms = 0.0, per_row_ms = 0.0, per_state_ms = 0.0;
    [[nodiscard]] bool valid() const {
        return std::isfinite(fixed_ms) && fixed_ms >= 0.0 && std::isfinite(per_row_ms) && per_row_ms >= 0.0 &&
               std::isfinite(per_state_ms) && per_state_ms >= 0.0 && fixed_ms + per_row_ms > 0.0;  // all-zero = unmeasured
    }
    [[nodiscard]] double ms(std::size_t rows, double state) const {
        return rows == 0U ? 0.0 : fixed_ms + per_row_ms * static_cast<double>(rows) + per_state_ms * state;
    }
};

enum class DecodeShape : std::uint8_t { grouped, rotated, lanes };

struct DecodeShapeInputs {
    StageDecodeCost first, last;     // stage 0 (embedding) and last stage (+ head), measured by the binder
    dist::LinkCost link;             // measured exchange cost (seam down and reply back are one exchange each)
    std::uint64_t seam_row_bytes = 0, reply_row_bytes = 0;
    std::span<const DecodeRow> rows;
    bool rows_invariant = false;     // a row's output depends neither on the other rows nor on the row count (EXACT)
    bool lanes_allowed = true;       // the binder's lanes are overlappable (overlap_two_stage_lanes)
    std::span<const StageDecodeCost> stage_costs{};  // all stages, in order (empty: first and last)
    // The binder drains both cohorts inside every serve step (its scheduler hands it one step at a time): rotated is
    // then priced as that step's makespan (both passes back to back, lanes_step_ms), not as the cross-step period.
    bool drained_steps = false;
    // first / last already include the exchanges (a lead that times its own stage-0 occupancy and its reply wait):
    // link is then unused and margin_ms (> 0, the binder's measured timing noise) replaces the one-exchange margin.
    bool hops_in_stage_costs = false;
    double margin_ms = 0.0;
    // Transport credit for a complete unread reply. A missing credit keeps
    // the binding's incumbent admission. The binder accounts for headers or
    // commits before supplying the payload credit.
    std::optional<std::uint64_t> buffered_reply_bytes{};
};

struct DecodeShapeChoice {
    DecodeShape shape = DecodeShape::grouped;
    double grouped_ms = 0.0, rotated_ms = 0.0, lanes_ms = 0.0;  // predicted per round; rotated / lanes: +inf if not allowed
    DecodeCohorts cohorts;                                     // the split rotation would use
};

namespace detail {
inline double stage_pass_ms(const DecodeShapeInputs& in, const StageDecodeCost& stage, std::size_t rows,
                            double state, std::size_t index, std::size_t stages) {
    if (rows == 0U) return 0.0;
    const auto n = static_cast<std::uint64_t>(rows);
    double ms = stage.ms(rows, state);
    if (in.hops_in_stage_costs) return ms;  // the measured stage costs already include their exchanges
    if (index + 1U < stages) ms += in.link.exchange_us(n * in.seam_row_bytes) / 1000.0;
    if (index > 0U) ms += in.link.exchange_us(n * in.reply_row_bytes) / 1000.0;
    return ms;
}
struct PassTimes {
    double first = 0.0, last = 0.0;  // stage-0 occupancy (work + seam send), last-stage occupancy (work + reply)
};
inline PassTimes pass_times(const DecodeShapeInputs& in, std::size_t rows, double state) {
    if (rows == 0U) return {};
    if (in.hops_in_stage_costs) return {in.first.ms(rows, state), in.last.ms(rows, state)};
    const auto n = static_cast<std::uint64_t>(rows);
    return {in.first.ms(rows, state) + in.link.exchange_us(n * in.seam_row_bytes) / 1000.0,
            in.last.ms(rows, state) + in.link.exchange_us(n * in.reply_row_bytes) / 1000.0};
}
}  // namespace detail

// Steady-state ms per round of two cohorts rotating on two stages: the slower stage's work on both cohorts, or one
// cohort's own cycle (it cannot be re-issued before its reply), whichever is longer.
inline double rotated_round_ms(const detail::PassTimes& a, const detail::PassTimes& b) {
    return std::max({a.first + b.first, a.last + b.last, a.first + a.last, b.first + b.last});
}

// Makespan of one step of overlap_two_stage_lanes with every lane overlappable (issue i+1 before finish i).
inline double lanes_step_ms(std::span<const detail::PassTimes> lanes) {
    double stage0 = 0.0, done_prev = 0.0, done_prev2 = 0.0;
    for (const auto& lane : lanes) {
        stage0 = std::max(stage0, done_prev2) + lane.first;  // issue(i) runs after finish(i-2)
        const double done = std::max(stage0, done_prev) + lane.last;
        done_prev2 = done_prev;
        done_prev = done;
    }
    return done_prev;
}

// Picks the decode shape for one round from measured costs. A shape replaces grouped (today's default) only when it
// saves more than one measured exchange (latency + tail): the hop model is not finer than that, and when rows cost
// almost nothing rotation and grouped differ by less (rotation adds one hop and hides the reply). Then rotated wins
// ties against lanes. With hops_in_stage_costs the margin is the binder's measured noise (margin_ms) instead.
inline DecodeShapeChoice choose_decode_shape(const DecodeShapeInputs& in) {
    const std::array pair_costs{in.first, in.last};
    const auto stages = in.stage_costs.empty() ? std::span<const StageDecodeCost>(pair_costs) : in.stage_costs;
    if (stages.size() < 2U || !std::ranges::all_of(stages, &StageDecodeCost::valid))
        throw std::invalid_argument("decode shape: stage costs must be measured");
    if (in.hops_in_stage_costs ? !(std::isfinite(in.margin_ms) && in.margin_ms > 0.0) : !in.link.valid())
        throw std::invalid_argument("decode shape: the link cost (or the measured margin) must be measured");
    for (const auto bytes : {in.seam_row_bytes, in.reply_row_bytes})
        if (bytes != 0U && in.rows.size() > std::numeric_limits<std::uint64_t>::max() / bytes)
            throw std::invalid_argument("decode shape: payload overflows");
    DecodeShapeChoice out;
    out.cohorts = split_decode_cohorts(in.rows, stages.size());
    const auto stage_time = [&](std::size_t i, std::size_t rows, double state) {
        return detail::stage_pass_ms(in, stages[i], rows, state, i, stages.size());
    };
    double total_state = 0.0;
    for (const auto& row : in.rows) total_state += row.state_cost;
    for (std::size_t i = 0; i < stages.size(); ++i)
        out.grouped_ms += stage_time(i, in.rows.size(), total_state);
    constexpr double never = std::numeric_limits<double>::infinity();
    out.rotated_ms = never;
    out.lanes_ms = never;
    const auto buffers_reply = [&](std::size_t rows) {
        return !in.buffered_reply_bytes || in.reply_row_bytes == 0U ||
               rows <= *in.buffered_reply_bytes / in.reply_row_bytes;
    };
    // Every cohort's reply must fit the transport buffer while another is in flight (drained steps: all but the last).
    const auto cohorts_buffered = [&] {
        const auto n = out.cohorts.size() - (in.drained_steps && !out.cohorts.empty() ? 1U : 0U);
        for (std::size_t c = 0; c < n; ++c)
            if (!buffers_reply(out.cohorts[c].size())) return false;
        return true;
    };
    if (in.rows_invariant && in.rows.size() >= 2U && cohorts_buffered()) {
        out.rotated_ms = 0.0;
        std::vector<double> work(stages.size());
        std::vector<double> drain_free(stages.size());
        double drained_ms = 0.0;
        for (const auto& cohort : out.cohorts) {
            double state = 0.0, cycle = 0.0;
            for (const auto lane : cohort)
                for (const auto& row : in.rows)
                    if (row.lane == lane) state += row.state_cost;
            for (std::size_t i = 0; i < stages.size(); ++i) {
                const double ms = stage_time(i, cohort.size(), state);
                work[i] += ms;
                cycle += ms;
            }
            out.rotated_ms = std::max(out.rotated_ms, cycle);
            if (in.drained_steps) {
                // The binder drains every cohort inside one serve step (issue each, then finish each): the step's
                // makespan, a pipeline of the cohorts through the stages, replaces the cross-step period.
                double t = 0.0;
                for (std::size_t i = 0; i < stages.size(); ++i) {
                    t = std::max(t, drain_free[i]) + stage_time(i, cohort.size(), state);
                    drain_free[i] = t;
                }
                drained_ms = std::max(drained_ms, t);
            }
        }
        out.rotated_ms = in.drained_steps ? drained_ms : std::max(out.rotated_ms, *std::ranges::max_element(work));
    }
    if (in.rows_invariant && in.lanes_allowed && in.rows.size() > 1U && buffers_reply(1U)) {
        std::vector<double> stage_free(stages.size()), replies(stages.size());
        for (std::size_t r = 0; r < in.rows.size(); ++r) {
            const auto slot = r % stages.size();
            double done = replies[slot];
            for (std::size_t i = 0; i < stages.size(); ++i) {
                done = std::max(done, stage_free[i]) + stage_time(i, 1U, in.rows[r].state_cost);
                stage_free[i] = done;
            }
            replies[slot] = done;
        }
        out.lanes_ms = stage_free.back();
    }
    const double beat =
        out.grouped_ms - (in.hops_in_stage_costs ? in.margin_ms : (in.link.latency_us + in.link.tail_us) / 1000.0);
    if (out.rotated_ms < beat && out.rotated_ms <= out.lanes_ms) out.shape = DecodeShape::rotated;
    else if (out.lanes_ms < beat && out.lanes_ms < out.rotated_ms) out.shape = DecodeShape::lanes;
    return out;
}

[[nodiscard]] inline const char* decode_shape_name(DecodeShape shape) noexcept {
    switch (shape) {
    case DecodeShape::grouped: return "grouped";
    case DecodeShape::rotated: return "rotated";
    case DecodeShape::lanes: return "lanes";
    }
    return "?";
}

// StageDecodeCost from a binder's own timings of one stage (a sliding window of the last `window` passes). Least squares
// of ms on {1, rows, state} with non-negative terms: every subset of the three terms is solved and the one with the
// smallest residual wins; near ties keep the earlier subset in the order {fixed}, {fixed, row}, {fixed, state},
// {fixed, row, state}, {row}, {state}, {row, state}. Terms the samples cannot separate (one row count, one context)
// therefore stay in fixed_ms, which prices a second pass at full cost: the fit errs towards the grouped control.
class StageCostFit {
public:
    explicit StageCostFit(std::size_t window = 64U) : window_(window) {
        if (window < 3U) throw std::invalid_argument("stage cost fit: the window needs at least three passes");
    }
    void add(std::size_t rows, double state, double ms) {
        if (!std::isfinite(state) || state < 0.0 || !std::isfinite(ms) || ms < 0.0)
            throw std::invalid_argument("stage cost fit: a sample must be finite and >= 0");
        if (rows == 0U) return;
        if (samples_.size() == window_) samples_.erase(samples_.begin());
        samples_.push_back({static_cast<double>(rows), state, ms});
    }
    [[nodiscard]] std::size_t samples() const { return samples_.size(); }
    // nullopt below min_samples passes or when no subset gives a valid (non-zero) cost.
    [[nodiscard]] std::optional<StageDecodeCost> fit(std::size_t min_samples) const {
        if (samples_.size() < std::max<std::size_t>(min_samples, 1U)) return std::nullopt;
        constexpr std::array<std::array<bool, 3>, 7> subsets{{{true, false, false}, {true, true, false},
                                                             {true, false, true}, {true, true, true},
                                                             {false, true, false}, {false, false, true},
                                                             {false, true, true}}};
        std::optional<StageDecodeCost> best;
        double best_sse = 0.0;
        for (const auto& use : subsets) {
            const auto cost = solve(use);
            if (!cost || !cost->valid()) continue;
            const double err = sse(*cost);
            if (!best || err < best_sse - 1e-12 * (1.0 + best_sse)) {
                best = cost;
                best_sse = err;
            }
        }
        return best;
    }
    // p90 of the absolute residuals of `cost` over the window: the stage's measured timing noise.
    [[nodiscard]] double noise_ms(const StageDecodeCost& cost) const {
        if (samples_.empty()) return 0.0;
        std::vector<double> residual;
        residual.reserve(samples_.size());
        for (const auto& s : samples_) residual.push_back(std::abs(s.ms - predict(cost, s)));
        return dist::percentile(std::move(residual), 0.9);
    }

private:
    struct Sample {
        double rows = 0.0, state = 0.0, ms = 0.0;
    };
    static double predict(const StageDecodeCost& c, const Sample& s) {
        return c.fixed_ms + c.per_row_ms * s.rows + c.per_state_ms * s.state;
    }
    [[nodiscard]] double sse(const StageDecodeCost& c) const {
        double out = 0.0;
        for (const auto& s : samples_) {
            const double d = s.ms - predict(c, s);
            out += d * d;
        }
        return out;
    }
    // Normal equations of the chosen terms, Gaussian elimination with partial pivoting; nullopt when singular or when a
    // coefficient is negative.
    [[nodiscard]] std::optional<StageDecodeCost> solve(const std::array<bool, 3>& use) const {
        std::array<std::size_t, 3> term{};
        std::size_t n = 0;
        for (std::size_t t = 0; t < 3U; ++t)
            if (use[t]) term[n++] = t;
        const auto x = [](const Sample& s, std::size_t t) { return t == 0U ? 1.0 : t == 1U ? s.rows : s.state; };
        std::array<std::array<double, 4>, 3> m{};
        for (const auto& s : samples_)
            for (std::size_t i = 0; i < n; ++i) {
                for (std::size_t j = 0; j < n; ++j) m[i][j] += x(s, term[i]) * x(s, term[j]);
                m[i][3] += x(s, term[i]) * s.ms;
            }
        double scale = 0.0;
        for (std::size_t i = 0; i < n; ++i) scale = std::max(scale, std::abs(m[i][i]));
        if (!(scale > 0.0)) return std::nullopt;
        for (std::size_t col = 0; col < n; ++col) {
            std::size_t pivot = col;
            for (std::size_t r = col + 1U; r < n; ++r)
                if (std::abs(m[r][col]) > std::abs(m[pivot][col])) pivot = r;
            if (std::abs(m[pivot][col]) <= 1e-12 * scale) return std::nullopt;
            std::swap(m[col], m[pivot]);
            for (std::size_t r = 0; r < n; ++r) {
                if (r == col) continue;
                const double f = m[r][col] / m[col][col];
                for (std::size_t k = col; k < 4U; ++k) m[r][k] -= f * m[col][k];
            }
        }
        std::array<double, 3> coef{};
        for (std::size_t i = 0; i < n; ++i) {
            coef[term[i]] = m[i][3] / m[i][i];
            if (!std::isfinite(coef[term[i]])) return std::nullopt;
            if (coef[term[i]] < 0.0) {
                if (coef[term[i]] > -1e-12) coef[term[i]] = 0.0;  // rounding of an exact zero
                else return std::nullopt;
            }
        }
        return StageDecodeCost{coef[0], coef[1], coef[2]};
    }

    std::size_t window_;
    std::vector<Sample> samples_;
};

// A binder's measured shape choice: per-stage fits from its own timings, the predicted vs measured ms of every round it
// ran, and a measured demotion. Stage 0 = the lead's own occupancy (stage-0 work + its sends), last = the lead's wait for
// the reply (hops + last stage); feed `last` only from passes that ran alone (an overlapped wait is not one stage).
// A shape other than grouped is demoted when, over its last `min_samples` rounds, the measured round was not faster
// than grouped's prediction for the same rows rescaled by grouped's own measured / predicted ratio. A demotion lasts
// `window` grouped rounds, then the shape is probed again (contexts grow during a session).
class DecodeShapeMeter {
public:
    struct Record {
        std::uint64_t rounds = 0;
        double predicted_ms = 0.0, grouped_ms = 0.0, measured_ms = 0.0;  // sums
    };

    explicit DecodeShapeMeter(std::size_t window = 64U, std::size_t min_samples = 8U)
        : first(window), last(window), window_(window), min_samples_(std::max<std::size_t>(min_samples, 3U)) {}

    StageCostFit first, last;

    // Fills first / last / margin from the fits and chooses (hops_in_stage_costs); nullopt until both stages have
    // min_samples passes. A demoted shape is reported but not chosen.
    [[nodiscard]] std::optional<DecodeShapeChoice> choose(DecodeShapeInputs in) const {
        const auto a = first.fit(min_samples_), b = last.fit(min_samples_);
        if (!a || !b) return std::nullopt;
        in.first = *a;
        in.last = *b;
        in.hops_in_stage_costs = true;
        in.margin_ms = std::max(first.noise_ms(*a) + last.noise_ms(*b), std::numeric_limits<double>::min());
        auto out = choose_decode_shape(in);
        if (out.shape != DecodeShape::grouped && demoted(out.shape)) out.shape = DecodeShape::grouped;
        return out;
    }
    // predicted: this shape's prediction (0 when none); grouped: grouped's prediction for the same rows (0 when none).
    void record(DecodeShape shape, double predicted_ms, double grouped_ms, double measured_ms) {
        if (!std::isfinite(predicted_ms) || !std::isfinite(grouped_ms) || !std::isfinite(measured_ms) || measured_ms < 0.0)
            throw std::invalid_argument("decode shape meter: a round needs finite times");
        const auto s = static_cast<std::size_t>(shape);
        add(total_[s], predicted_ms, grouped_ms, measured_ms);
        if (shape == DecodeShape::grouped) {
            if (predicted_ms > 0.0) add(calibration_, predicted_ms, grouped_ms, measured_ms);
            ++grouped_rounds_;
            for (std::size_t k = 1; k < 3U; ++k)
                if (demoted_[k] && grouped_rounds_ >= probe_at_[k]) demoted_[k] = false;
            return;
        }
        add(trial_[s], predicted_ms, grouped_ms, measured_ms);
        if (trial_[s].rounds < min_samples_) return;
        if (regret(trial_[s]) >= 0.0) {
            demoted_[s] = true;
            probe_at_[s] = grouped_rounds_ + window_;
        }
        trial_[s] = {};
    }
    [[nodiscard]] bool demoted(DecodeShape shape) const { return demoted_[static_cast<std::size_t>(shape)]; }
    [[nodiscard]] const Record& total(DecodeShape shape) const { return total_[static_cast<std::size_t>(shape)]; }
    // Mean measured round minus grouped's calibrated prediction for the same rounds (< 0: the shape beat grouped);
    // NaN when the shape has no round yet or grouped has no calibration.
    [[nodiscard]] double regret_ms(DecodeShape shape) const { return regret(total(shape)); }

private:
    static void add(Record& r, double predicted, double grouped, double measured) {
        ++r.rounds;
        r.predicted_ms += predicted;
        r.grouped_ms += grouped;
        r.measured_ms += measured;
    }
    [[nodiscard]] double regret(const Record& r) const {
        if (r.rounds == 0U || calibration_.rounds == 0U || !(calibration_.predicted_ms > 0.0))
            return std::numeric_limits<double>::quiet_NaN();
        const double ratio = calibration_.measured_ms / calibration_.predicted_ms;
        return (r.measured_ms - ratio * r.grouped_ms) / static_cast<double>(r.rounds);
    }

    std::size_t window_, min_samples_;
    std::array<Record, 3> total_{}, trial_{};
    Record calibration_{};
    std::array<bool, 3> demoted_{};
    std::array<std::uint64_t, 3> probe_at_{};
    std::uint64_t grouped_rounds_ = 0;
};

}  // namespace strix::pair
