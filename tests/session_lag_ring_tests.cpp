// Depth-2 ring of staged windows in RowAppendState: a lagged window (round N+1) staged on top of an uncommitted head
// (round N). Random windows and keeps: every commit of the head leaves the convolution histories, the frontier and the
// visible KV cells bitwise equal to the sequential staged commit of the head alone; an overrun lagged window (head
// kept partially) aborts to exactly that state, or is repaired at committed + keep bitwise equal to the synchronous
// stage there; a fully kept head promotes the lagged window.
#include "strix/session/kv_row_append.hpp"

#include <array>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <random>
#include <span>
#include <stdexcept>
#include <utility>
#include <vector>

namespace {

namespace session = strix::session;

void check(bool ok, const char* what) {
    if (!ok) {
        std::cerr << "FAIL: " << what << '\n';
        std::exit(1);
    }
}

constexpr unsigned kContext = 512;
constexpr unsigned kHistoryRows = 3;
constexpr unsigned kMaxChunk = 8;
constexpr unsigned kWindow = 4;
unsigned total_repairs = 0;

// Visit 0: full cache, two streams (widths 3 and 2). Visit 1: sliding window (ring), one stream of width 5.
struct Traits {
    using Visit = unsigned;
    static constexpr auto schedule() { return std::array{0U, 1U}; }
    static constexpr unsigned index(Visit visit) { return visit; }
    static constexpr bool valid(Visit visit) { return visit < 2U; }
    static constexpr session::VisitCacheLayout<2> layout(Visit visit, unsigned context, unsigned max_chunk) {
        return visit == 0U
                   ? session::make_visit_cache_layout(context, max_chunk, 1U, 0U, std::array{3U, 2U}, kHistoryRows)
                   : session::make_visit_cache_layout(context, max_chunk, 1U, kWindow, std::array{5U, 0U}, kHistoryRows);
    }
};

// Row-invariant inputs: a function of (position, visit, stream, element) only.
float input(unsigned position, unsigned visit, std::size_t stream, std::size_t element) {
    return static_cast<float>(position) * 0.5F + static_cast<float>(visit * 100U + stream * 10U + element) * 0.001F +
           1.0F;
}

struct Lane {
    using Plan = session::VisitCachePlan<Traits>;
    using State = session::KvStore::RowAppendState<Plan>;
    static constexpr Plan kPlan{kContext, kMaxChunk};
    std::vector<std::uint16_t> keys = std::vector<std::uint16_t>(kPlan.kv_elements_per_plane());
    std::vector<std::uint16_t> values = std::vector<std::uint16_t>(kPlan.kv_elements_per_plane());
    std::vector<float> history = std::vector<float>(kPlan.convolution_elements());
    std::array<std::vector<float>, 2> history_backup{std::vector<float>(kPlan.convolution_elements()),
                                                     std::vector<float>(kPlan.convolution_elements())};
    std::array<std::vector<std::uint16_t>, 2> kv_backup{
        std::vector<std::uint16_t>(kPlan.kv_checkpoint_elements() + 1U),
        std::vector<std::uint16_t>(kPlan.kv_checkpoint_elements() + 1U)};
    std::vector<float> tape;
    State state{kPlan, {keys, values}, history};
    unsigned head_rows = 0, lag_rows = 0;
    unsigned head_slot = 0;  // checkpoint workspace of the head window; the lagged window takes the other one
    bool use_stage_batch = false;  // stage windows through State::stage_batch (the mixed verify pass form)
    unsigned replays = 0;

    bool fail_copy = false;    // the next backend copy throws
    bool fail_finish = false;  // every backend finish throws

    template <class T>
    void copy(std::span<const T> from, std::span<T> to) {
        if (std::exchange(fail_copy, false)) throw std::runtime_error("injected copy failure");
        check(from.size() == to.size(), "copy extents");
        std::copy(from.begin(), from.end(), to.begin());
    }
    void finish() {
        if (fail_finish) throw std::runtime_error("injected finish failure");
    }

    void forward(unsigned first, unsigned rows) {
        for (const auto visit : Plan::visits()) {
            const auto view = state.visit(visit);
            const auto& layout = kPlan.visit(visit);
            for (unsigned r = 0; r < rows; ++r) {
                const auto position = first + r;
                const auto cell = view.kv.wrapped ? position % view.kv.slots : position;
                view.kv.keys[cell] = static_cast<std::uint16_t>(position + 1U);
            }
            for (std::size_t stream = 0; stream < 2U; ++stream) {
                const std::size_t width = layout.convolution_widths[stream];
                auto h = view.history[stream];
                for (unsigned r = 0; r < rows; ++r) {
                    for (std::size_t row = 0; row + 1U < kHistoryRows; ++row)
                        for (std::size_t e = 0; e < width; ++e) h[row * width + e] = h[(row + 1U) * width + e];
                    for (std::size_t e = 0; e < width; ++e) {
                        const auto x = input(first + r, visit, stream, e);
                        h[(kHistoryRows - 1U) * width + e] = x;
                        if (!view.tape[stream].empty()) view.tape[stream][r * width + e] = x;
                    }
                }
            }
        }
    }

    void append(unsigned rows, bool stage, unsigned slot = 0) {
        const auto first = state.committed();
        if (stage && use_stage_batch) {
            const typename State::StagedGroup group{&state, {first, rows}, history_backup[slot], kv_backup[slot]};
            State::stage_batch(*this, std::span(&group, 1U), [&] { forward(first, rows); }, [] {});
            head_rows = rows;
            head_slot = slot;
            return;
        }
        state.append(*this, {first, rows}, history_backup[slot], kv_backup[slot], [&] { forward(first, rows); },
                     [] {}, nullptr, stage);
        if (stage) {
            head_rows = rows;
            head_slot = slot;
        }
    }
    // Returns false when the ring refuses the lagged window (it would evict a row of the head's window).
    bool stage_lag(unsigned rows) {
        const auto first = state.committed() + head_rows;
        const unsigned slot = 1U - head_slot;
        try {
            if (use_stage_batch) {
                // The mixed verify pass form: one staged batch whose group is flagged lag.
                const typename State::StagedGroup group{&state, {first, rows}, history_backup[slot], kv_backup[slot],
                                                        true};
                State::stage_batch(*this, std::span(&group, 1U), [&] { forward(first, rows); }, [] {});
            } else {
                state.append(*this, {first, rows}, history_backup[slot], kv_backup[slot], [&] { forward(first, rows); },
                             [] {}, nullptr, true, true);
            }
        } catch (const std::invalid_argument&) {
            check(state.staged() && !state.poisoned(), "refused lagged window leaves the head");
            return false;
        }
        lag_rows = rows;
        return true;
    }
    void commit(unsigned keep, bool batch, const std::vector<std::uint32_t>& tokens) {
        const bool had_lag = state.lagged() && !state.overrun();
        const auto replay = [&](unsigned rows) {
            ++replays;
            append(rows, false);
        };
        if (batch) {
            const typename State::StagedPrefix prefix{&state, std::span(tokens).first(head_rows), keep};
            State::commit_staged_batch(*this, std::span(&prefix, 1U),
                                       [&](State&, std::span<const std::uint32_t> kept) {
                                           replay(static_cast<unsigned>(kept.size()));
                                       });
        } else {
            state.commit_staged(*this, keep, replay);
        }
        if (had_lag) {
            head_rows = lag_rows;
            head_slot = 1U - head_slot;
        }
    }
};

void bind_tape(Lane& lane) {
    lane.tape.resize(std::size_t{kMaxChunk} * lane.state.convolution_row_elements());
    lane.state.bind_convolution_tape(lane.tape, kMaxChunk);
}

void require_equal(const Lane& ring, const Lane& sync, const char* what) {
    check(!ring.state.poisoned() && !sync.state.poisoned(), "no lane poisoned");
    check(ring.state.committed() == sync.state.committed(), what);
    check(ring.history == sync.history, what);
    const auto frontier = sync.state.committed();
    for (const auto visit : Lane::Plan::visits()) {
        const auto a = ring.state.visit(visit).kv, b = sync.state.visit(visit).kv;
        for (unsigned position = 0; position < frontier; ++position) {
            if (a.wrapped && position + kWindow < frontier) continue;  // outside the window: may be reused
            const auto cell = a.wrapped ? position % a.slots : position;
            check(a.keys[cell] == b.keys[cell], what);
        }
    }
}

void random_sequences(unsigned seed, bool taped, bool batch_mode, bool staged_batch = false) {
    std::mt19937 rng(seed);
    const auto pick = [&](unsigned lo, unsigned hi) { return std::uniform_int_distribution<unsigned>(lo, hi)(rng); };
    Lane ring, sync;
    ring.use_stage_batch = staged_batch;
    if (taped) {
        bind_tape(ring);
        bind_tape(sync);
    }
    std::vector<std::uint32_t> tokens(kMaxChunk, 7U);
    const unsigned prefix = pick(0U, 9U);
    for (auto* lane : {&ring, &sync})
        for (unsigned done = 0; done < prefix;) {
            const unsigned chunk = std::min(prefix - done, kMaxChunk);
            lane->append(chunk, false);
            done += chunk;
        }
    ring.append(pick(1U, kMaxChunk), true);
    unsigned lags = 0, overruns = 0, promotions = 0, aborts = 0, repairs = 0;
    for (unsigned round = 0; round < 60U && ring.state.committed() + 3U * kMaxChunk < kContext; ++round) {
        const unsigned head = ring.head_rows;
        bool lag = ring.stage_lag(pick(1U, kMaxChunk));
        lags += lag ? 1U : 0U;
        if (lag && pick(0U, 4U) == 0U) {
            ring.state.abort_lagged(ring);
            check(!ring.state.lagged() && ring.state.staged(), "abort keeps the head");
            lag = false;
            ++aborts;
        }
        const unsigned keep = pick(0U, 1U) != 0U ? head : pick(0U, head);
        const bool batch = batch_mode && pick(0U, 1U) != 0U;
        sync.append(head, true);
        sync.commit(keep, batch, tokens);
        ring.commit(keep, batch, tokens);
        if (lag && keep == head) {
            // The resident state holds the promoted window's work: compared when that window commits.
            check(ring.state.committed() == sync.state.committed() && !ring.state.poisoned(), "promotion frontier");
            ++promotions;
            check(ring.state.staged() && !ring.state.overrun() && !ring.state.lagged(), "lagged window promoted");
            continue;
        }
        require_equal(ring, sync, "head commit equals the sequential staged commit");
        if (lag) {
            ++overruns;
            check(ring.state.staged() && ring.state.overrun(), "overrun lagged window stays as head");
            bool refused = false;
            try {
                ring.state.commit_staged(ring, 1U, [](unsigned) {});
            } catch (const std::invalid_argument&) {
                refused = true;
            }
            check(refused && !ring.state.poisoned(), "an overrun window admits keep 0 only");
            if (pick(0U, 1U) != 0U) {
                // Device-positioned repair: the window re-runs at committed + keep and commits any prefix, bitwise
                // equal to the synchronous stage of the same window there.
                const auto first = ring.state.committed();
                const unsigned rows = ring.lag_rows, slot = 1U - ring.head_slot;
                ring.state.repair_overrun(ring, {first, rows}, ring.history_backup[slot], ring.kv_backup[slot],
                                          [&] { ring.forward(first, rows); }, [] {});
                check(ring.state.staged() && !ring.state.overrun(), "repaired window is a head");
                ring.head_rows = rows;
                ring.head_slot = slot;
                const unsigned lag_keep = pick(0U, rows);
                sync.append(rows, true);
                sync.commit(lag_keep, batch, tokens);
                ring.commit(lag_keep, batch, tokens);
                require_equal(ring, sync, "repaired lagged window equals the synchronous stage at committed + keep");
                ++repairs;
                check(!ring.state.staged(), "ring drained");
                ring.append(pick(1U, kMaxChunk), true, pick(0U, 1U));
                continue;
            }
            ring.head_rows = ring.lag_rows;
            ring.commit(0U, batch, tokens);
            require_equal(ring, sync, "overrun abort restores the state after the head's commit");
        }
        check(!ring.state.staged(), "ring drained");
        ring.append(pick(1U, kMaxChunk), true, pick(0U, 1U));
    }
    check(lags > 0U && promotions > 0U && overruns > 0U, "sequence covered promotion and overrun");
    total_repairs += repairs;
    (void)aborts;
    // Both lanes continue identically.
    if (ring.state.staged()) {
        sync.append(ring.head_rows, true);
        sync.commit(ring.head_rows, false, tokens);
        ring.commit(ring.head_rows, false, tokens);
    }
    ring.append(2U, false);
    sync.append(2U, false);
    require_equal(ring, sync, "next append equal");
}

void refusals() {
    Lane lane;
    bool refused = false;
    try {
        lane.state.append(lane, {0U, 2U}, lane.history_backup[1], lane.kv_backup[1], [] {}, [] {}, nullptr, true, true);
    } catch (const std::invalid_argument&) {
        refused = true;
    }
    check(refused && !lane.state.staged(), "a lagged window needs a staged head");
    lane.append(3U, true);
    refused = false;
    try {
        lane.state.append(lane, {3U, 2U}, lane.history_backup[0], lane.kv_backup[1], [] {}, [] {}, nullptr, true, true);
    } catch (const std::invalid_argument&) {
        refused = true;
    }
    check(refused && !lane.state.lagged(), "a lagged window may not share the head's checkpoint");
    refused = false;
    try {
        lane.state.append(lane, {2U, 2U}, lane.history_backup[1], lane.kv_backup[1], [] {}, [] {}, nullptr, true, true);
    } catch (const std::invalid_argument&) {
        refused = true;
    }
    check(refused && !lane.state.lagged(), "a lagged window starts at the head's full frontier");
    check(lane.stage_lag(2U), "lagged window staged");
    check(!lane.stage_lag(1U), "depth is two");
    // Depth 1 is unchanged: an ordinary append is still refused while staged.
    refused = false;
    try {
        lane.append(1U, false);
    } catch (const std::invalid_argument&) {
        refused = true;
    }
    check(refused, "ordinary append refused while staged");
}

// A backend copy or finish that throws while the ring rolls a lagged window back resets the ring and poisons the lane.
void backend_failures() {
    const std::vector<std::uint32_t> tokens(kMaxChunk, 7U);
    for (unsigned form = 0; form < 6U; ++form) {
        const bool fail_copy = form % 2U == 0U;
        Lane lane;
        lane.append(4U, true);
        check(lane.stage_lag(3U), "lagged window staged");
        if (fail_copy) lane.fail_copy = true;
        else lane.fail_finish = true;
        bool thrown = false;
        try {
            if (form < 4U) lane.commit(1U, form >= 2U, tokens);  // settle_lag under a partially kept head
            else lane.state.abort_lagged(lane);
        } catch (const std::runtime_error&) {
            thrown = true;
        }
        check(thrown, "injected backend failure propagates");
        check(lane.state.poisoned(), "a failed lag rollback poisons the lane");
        check(!lane.state.lagged(), "a failed lag rollback resets the lagged window");
        if (form == 2U || form == 3U) check(!lane.state.staged(), "a failed batch commit resets the head");
    }
}

// A repair whose re-run throws (the append's work, then its finish) keeps no silent stub: the state is poisoned and
// still refuses commits other than keep 0 of the stub it held.
void repair_failures() {
    const std::vector<std::uint32_t> tokens(kMaxChunk, 7U);
    for (unsigned form = 0; form < 2U; ++form) {
        Lane lane;
        lane.append(4U, true);
        check(lane.stage_lag(3U), "lagged window staged");
        lane.commit(1U, false, tokens);
        check(lane.state.staged() && lane.state.overrun() && !lane.state.poisoned(), "overrun stub after keep 1");
        const auto first = lane.state.committed();
        const unsigned slot = 1U - lane.head_slot;
        bool thrown = false;
        try {
            if (form == 0U) {
                lane.state.repair_overrun(lane, {first, 3U}, lane.history_backup[slot], lane.kv_backup[slot],
                                          [] { throw std::runtime_error("injected repair work failure"); }, [] {});
            } else {
                lane.fail_finish = true;
                lane.state.repair_overrun(lane, {first, 3U}, lane.history_backup[slot], lane.kv_backup[slot],
                                          [&] { lane.forward(first, 3U); }, [] {});
            }
        } catch (const std::runtime_error&) {
            thrown = true;
        }
        lane.fail_finish = false;
        check(thrown, "a throwing repair append propagates");
        check(lane.state.poisoned(), "a throwing repair append poisons the lane");
        check(lane.state.committed() == first, "a throwing repair append commits nothing");
    }
}

// A taped head may not publish its tape prefix while a lagged window sits on its frontier.
void publish_refused_under_lag() {
    Lane lane;
    bind_tape(lane);
    lane.append(4U, true);
    check(lane.stage_lag(2U), "lagged window staged over a taped head");
    bool refused = false;
    try {
        lane.state.publish_resident_tape(2U);
    } catch (const std::invalid_argument&) {
        refused = true;
    }
    check(refused, "resident tape publication refused under a lagged window");
    check(lane.state.staged() && lane.state.lagged() && !lane.state.poisoned(), "refusal leaves the ring intact");
}

}  // namespace

int main() {
    refusals();
    backend_failures();
    repair_failures();
    publish_refused_under_lag();
    for (unsigned seed = 1; seed <= 200U; ++seed) {
        random_sequences(seed, false, false);
        random_sequences(seed, true, false);
        random_sequences(seed, seed % 2U == 0U, true);
        random_sequences(seed, false, seed % 2U == 0U, true);
        random_sequences(seed, true, seed % 2U != 0U, true);
    }
    check(total_repairs > 0U, "repaired lagged windows were exercised");
    std::cout << "session lag ring tests passed (repairs " << total_repairs << ")\n";
    return 0;
}
