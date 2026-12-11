#include "strix/spec/mtp/resident_causal.hpp"
#include "strix/spec/verify/greedy_prefix.hpp"

#include <array>
#include <cstdio>
#include <numeric>

namespace {

namespace sp = strix::spec;

void check(bool value, const char* message) {
    if (!value) throw std::runtime_error(message);
}

std::uint32_t predict(std::uint32_t input, std::uint64_t position) {
    return static_cast<std::uint32_t>((input * 17U + position * 13U + 7U) % 997U);
}

struct Lane {
    std::uint64_t position = 0;
    std::uint32_t pending = 0;
    std::uint32_t remaining = 0;
    std::vector<std::uint32_t> offered, emitted;
    unsigned depth = 0;

    bool drafting() const { return remaining != 0U; }
    bool draft_launch_step() {
        if (offered.size() == depth) return false;
        const auto row = position + offered.size();
        const auto input = offered.empty() ? pending : offered.back();
        auto token = predict(input, row);
        if (row % 7U == 0U) token ^= 1U;
        offered.push_back(token);
        return true;
    }
    bool draft_after_step() const { return offered.size() < depth; }
    void draft_end() const { check(offered.size() == depth, "draft ended early"); }

    std::vector<std::uint32_t> verify() const {
        std::vector<std::uint32_t> top;
        top.push_back(predict(pending, position));
        for (std::size_t row = 0; row < offered.size(); ++row)
            top.push_back(predict(offered[row], position + row + 1U));
        return top;
    }

    void commit(std::vector<std::uint32_t> top) {
        const auto keep = sp::greedy_verified_rows(offered, top, remaining);
        emitted.insert(emitted.end(), top.begin(), top.begin() + static_cast<std::ptrdiff_t>(keep));
        position += keep;
        remaining -= static_cast<std::uint32_t>(keep);
        pending = emitted.back();
    }
};

enum class Route { serial, legacy, resident_block, resident_chain };

std::vector<std::vector<std::uint32_t>> generate(unsigned width, Route route) {
    std::vector<Lane> lanes(width);
    for (unsigned i = 0; i < width; ++i) {
        lanes[i].position = 51U + i % 3U;
        lanes[i].pending = 30U + i;
        lanes[i].remaining = 16U + i % 9U;
    }
    std::vector<unsigned> ready;
    unsigned drafted = 0U;
    unsigned accepted = 0U;
    for (;;) {
        ready.clear();
        for (unsigned i = 0; i < width; ++i)
            if (lanes[i].drafting()) ready.push_back(i);
        if (ready.empty()) break;
        const auto jobs = std::span<const unsigned>(ready);
        const auto prepare = [&](unsigned i) {
            auto& lane = lanes[i];
            lane.offered.clear();
            lane.depth = route == Route::serial ? 0U : std::min(4U, lane.remaining - 1U);
            if (route == Route::resident_block || route == Route::resident_chain) {
                sp::run_resident_draft_chain(lane);
            } else {
                while (lane.draft_launch_step() && lane.draft_after_step()) {}
                lane.draft_end();
            }
            drafted += lane.depth;
        };
        if (route == Route::resident_chain) {
            const auto open = sp::open_resident_draft_round(jobs, 8U, sp::DraftPassPacking::balanced,
                [&](auto part, auto& live) {
                    for (std::size_t i = 0; i < part.size(); ++i) {
                        live[i] = true;
                        prepare(part[i]);
                    }
                }, [](unsigned) { throw std::logic_error("unexpected lane rollback"); });
            check(std::ranges::all_of(open, [](bool live) { return live; }), "an active chain was lost");
        } else if (route == Route::resident_block) {
            sp::for_each_resident_draft_pass(jobs, 3U, sp::DraftPassPacking::full, [&](auto part, std::size_t) {
                for (auto i : part) prepare(i);
            });
        } else {
            for (auto i : jobs) prepare(i);
        }
        for (auto i : jobs) {
            auto& lane = lanes[i];
            const auto before = lane.position;
            if (route == Route::resident_block || route == Route::resident_chain)
                sp::settle_resident_draft([&] { return lane.verify(); }, [&](auto top) { lane.commit(std::move(top)); },
                                         [] { throw std::logic_error("unexpected verify rollback"); });
            else
                lane.commit(lane.verify());
            accepted += static_cast<unsigned>(lane.position - before - 1U);
        }
    }
    if (route != Route::serial) check(accepted > 0U && drafted > accepted, "missing acceptance/rejection coverage");
    std::vector<std::vector<std::uint32_t>> ids;
    for (auto& lane : lanes) ids.push_back(std::move(lane.emitted));
    return ids;
}

void rollback() {
    std::array<unsigned, 17> jobs;
    std::iota(jobs.begin(), jobs.end(), 0U);
    std::vector<unsigned> aborted;
    std::vector<std::size_t> passes;
    try {
        (void)sp::open_resident_draft_round(std::span<const unsigned>(jobs), 8U, sp::DraftPassPacking::balanced,
            [&](auto part, auto& open) {
                passes.push_back(part.size());
                open.front() = true;
                if (part.front() == 6U) throw std::runtime_error("partial launch");
                open.back() = true;
            }, [&](unsigned lane) { aborted.push_back(lane); });
        throw std::logic_error("launch error did not propagate");
    } catch (const std::runtime_error&) {
        check((passes == std::vector<std::size_t>{6U, 6U}) && (aborted == std::vector<unsigned>{0U, 5U, 6U}),
              "rollback must retire only the opened lanes, including the failing pass");
    }

    bool committed = false;
    bool retired = false;
    try {
        sp::settle_resident_draft([]() -> int { throw std::runtime_error("verify"); },
                                 [&](int) { committed = true; }, [&] { retired = true; });
        throw std::logic_error("verify error did not propagate");
    } catch (const std::runtime_error&) {
        check(!committed && retired, "failed verify published rows");
    }
}

void frontiers() {
    sp::ResidentTapFrontier taps;
    check(taps.bind(9U, 0U), "new lane did not bind");
    taps.publish(1025U);
    check(taps.position(9U) == 1025U && taps.position(8U) == 0U, "tap frontier leaked across slot reuse");
    check(!taps.bind(9U, 1024U) && taps.bind(9U, 1024U, true) && taps.position() == 0U, "wrong rewind policy");
    taps.publish(1025U);
    check(taps.bind(10U, 1025U) && taps.position() == 0U, "new request reused stale projected rows");

    sp::ResidentDraftCheckpoint<unsigned, unsigned> checkpoint;
    checkpoint.begin(20U, 10U, 7U, 19U, 5U);
    checkpoint.first_cache_reusable = true;
    const std::array committed{7U, 13U};
    checkpoint.stage_committed(committed, 22U);
    std::uint64_t next = 15U;
    std::optional<unsigned> previous = 24U, input = 9U;
    checkpoint.rewind(next, previous, input, [&](std::uint64_t at) {
        check(at == 10U && next == 15U, "invalidate tentative K/V before publishing the old frontier");
    });
    check(next == 10U && previous == 19U && input == 5U && checkpoint.live() &&
          std::ranges::equal(checkpoint.replay, committed) && checkpoint.final_target == 22U,
          "rewind changed the committed predecessor or replay");
    checkpoint.finish();
    check(!checkpoint.live() && checkpoint.replay.empty() && !checkpoint.final_target && !checkpoint.first_cache_reusable,
          "reused draft owner retained a rejected suffix");
}

struct CausalTicket {
    std::uint64_t position;
    unsigned commit;
    unsigned buffer;

    std::uint64_t source_position() const { return position; }
    bool same_commit(const CausalTicket& other) const { return commit == other.commit; }
    unsigned view() const { return buffer; }
};
struct CausalTeacher {
    CausalTicket hidden;
    std::uint32_t next_input_token;
};

void causal_replay() {
    const CausalTicket anchor{4U, 1U, 11U};
    const CausalTicket earlier{3U, 0U, 10U};
    const CausalTicket final{6U, 2U, 13U};
    const std::array teacher{CausalTeacher{anchor, 100U}, CausalTeacher{{5U, 2U, 12U}, 200U}};
    for (const bool reuse : {false, true}) {
        sp::ResidentDraftCheckpoint<CausalTicket, CausalTeacher> checkpoint;
        checkpoint.begin(anchor, 4U, 100U, earlier, 50U);
        checkpoint.first_cache_reusable = true;
        checkpoint.stage_committed(teacher, final);
        check(!sp::resident_first_cache_matches(checkpoint, {4U, 1U, 99U}, 100U),
              "same commit with a different buffer reused the tentative cache");
        check(!sp::resident_first_cache_matches(checkpoint, anchor, 101U),
              "a different teacher input reused the tentative cache");

        std::uint64_t next = 9U;
        std::optional<CausalTicket> previous = final;
        std::optional<std::uint32_t> input = 123U;
        unsigned reuses = 0;
        std::vector<std::uint32_t> writes;
        sp::reconcile_resident_causal_draft(checkpoint, next, previous, input, reuse,
            [&](std::uint64_t first) {
                check(first == 4U && next == 9U, "invalidated past the tentative suffix");
            }, [&](const CausalTeacher& row) {
                check(previous && previous->same_commit(earlier) && input == 50U && row.hidden.position == next,
                      "cache reuse did not restore the teacher predecessor");
                ++reuses;
                ++next;
            }, [&](std::span<const CausalTeacher> rows) {
                for (const auto& row : rows) {
                    check(row.hidden.position == next++, "teacher pairs were replayed out of order");
                    writes.push_back(row.next_input_token);
                }
            });
        check(reuses == (reuse ? 1U : 0U), "first cache eligibility changed");
        check((reuse ? writes == std::vector{200U} : writes == std::vector{100U, 200U}),
              "teacher replay changed its target inputs");
        check(!checkpoint.live() && next == 6U, "completed teacher replay retained the draft");
    }
}

void causal_round(unsigned width, bool resident) {
    std::vector<bool> live(width);
    std::vector<unsigned> remaining(width);
    for (unsigned lane = 0; lane < width; ++lane) {
        remaining[lane] = (lane + 3U) % 8U;
        live[lane] = remaining[lane] > 0U;
    }
    const auto maximum = *std::max_element(remaining.begin(), remaining.end());
    unsigned steps = 0;
    unsigned submitted = 0;
    unsigned waited = 0;
    sp::run_resident_draft_round_steps<unsigned>(live, resident,
        [&](const std::vector<bool>& active, sp::ResidentDraftStep<unsigned>& step) {
            check(step.batch.empty() && std::ranges::none_of(step.launched, [](bool done) { return done; }),
                  "a new depth reuses old launch metadata");
            submitted = 0;
            waited = 0;
            for (unsigned lane = width; lane-- > 0U;) {
                if (!active[lane]) continue;
                if (lane % 2U == 0U) step.batch.push_back(lane);
                step.launched[lane] = true;
                ++submitted;
            }
            check(std::ranges::is_sorted(step.batch, std::greater<>{}), "batch binding order changed");
        }, [&](std::size_t lane, bool launched) {
            check(launched && remaining[lane] != 0U && waited < submitted, "wait without this depth's launch");
            ++waited;
            return --remaining[lane] > 0U;
        }, [&] {
            check(waited == submitted, "depth ended before all submitted lanes settled");
            ++steps;
        });
    check(steps == maximum && std::ranges::none_of(live, [](bool active) { return active; }),
          "resident draft round did not settle to the deepest live lane");
}

}  // namespace

int main() {
    try {
        for (const auto width : {1U, 2U, 4U, 8U, 16U, 32U, 64U}) {
            const auto serial = generate(width, Route::serial);
            check(generate(width, Route::legacy) == serial, "legacy IDs differ from serial");
            check(generate(width, Route::resident_block) == serial, "resident block IDs differ from legacy");
            check(generate(width, Route::resident_chain) == serial, "resident chain IDs differ from legacy");
        }
        rollback();
        frontiers();
        causal_replay();
        for (const auto width : {1U, 8U, 32U, 64U}) {
            causal_round(width, true);
            causal_round(width, false);
        }
    } catch (const std::exception& error) {
        std::fprintf(stderr, "%s\n", error.what());
        return 1;
    }
}
