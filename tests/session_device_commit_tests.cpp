// Device commit by accepted length (RowAppendState::commit_staged_device, src/cuda/core/spec_kv_rollback.hpp): the
// convolution histories are selected by a keep that only the device holds (here the host reference of the device
// body), round N+1 is staged at the device committed length before the host learns keep, and the host mirror
// reconciles from the lagged reply. Random windows, keeps, tape on and off, one lane and a batch: every state is
// bitwise the synchronous commit_staged_batch with the same keep (histories, frontier, visible KV cells).
#include "strix/session/kv_row_append.hpp"
#include "cuda/core/spec_kv_rollback.hpp"

#include <algorithm>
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


// Device side of a lane: committed length and the keep of the last device commit, as device memory would hold them.
struct DeviceLane {
    Lane* lane;
    std::uint32_t committed = 0;
    std::uint32_t status = 0;
    unsigned window = 0;
};

// The integrator's enqueue: regions from visit_resident_history, the host reference of the CUDA body.
void device_commit(std::span<DeviceLane*> lanes, std::span<const std::uint32_t> keeps) {
    std::vector<session::SpecKvRegion> regions;
    std::vector<session::SpecKvLane> descriptors;
    for (std::uint32_t i = 0; i < lanes.size(); ++i) {
        auto& d = *lanes[i];
        d.lane->state.commit_staged_device([&](unsigned rows, std::span<const float> checkpoint) {
            d.window = rows;
            d.lane->state.visit_resident_history(checkpoint, [&](float* dst, const float* base, const float* tape,
                                                                 unsigned count, unsigned width) {
                regions.push_back({dst, base, tape, count, width, i});
            });
        });
        descriptors.push_back({d.window, &d.committed, &d.status});
    }
    session::spec_kv_commit_reference(regions, descriptors, keeps.data());
}

// Stage at the device committed length; returns false when the host refuses the device-positioned window.
bool stage_on_device(DeviceLane& d, unsigned rows, unsigned slot) {
    auto& l = *d.lane;
    const auto bound = l.state.device_frontier_bound();
    const auto first = d.committed;
    try {
        l.state.append(l, {bound, rows}, l.history_backup[slot], l.kv_backup[slot], [&] { l.forward(first, rows); },
                       [] {}, nullptr, true);
    } catch (const std::invalid_argument&) {
        check(!l.state.staged() && !l.state.poisoned(), "refused device-positioned window leaves the state");
        return false;
    }
    l.head_rows = rows;
    l.head_slot = slot;
    return true;
}

void sync_commit(std::span<Lane*> lanes, std::span<const unsigned> keeps, const std::vector<std::uint32_t>& tokens) {
    std::vector<Lane::State::StagedPrefix> prefixes;
    for (std::size_t i = 0; i < lanes.size(); ++i)
        prefixes.push_back({&lanes[i]->state, std::span(tokens).first(lanes[i]->head_rows), keeps[i]});
    Lane::State::commit_staged_batch(*lanes[0], std::span<const Lane::State::StagedPrefix>(prefixes),
                                     [&](Lane::State& state, std::span<const std::uint32_t> kept) {
                                         for (auto* l : lanes)
                                             if (&l->state == &state) l->append(static_cast<unsigned>(kept.size()), false);
                                     });
}

unsigned total_device = 0, total_refused = 0, total_fallback = 0;

void random_batch(unsigned seed, unsigned width, bool taped) {
    std::mt19937 rng(seed);
    const auto pick = [&](unsigned lo, unsigned hi) { return std::uniform_int_distribution<unsigned>(lo, hi)(rng); };
    std::vector<Lane> dev(width), sync(width);
    std::vector<DeviceLane> devices;
    std::vector<std::uint32_t> tokens(kMaxChunk, 7U);
    for (unsigned i = 0; i < width; ++i) {
        if (taped) {
            bind_tape(dev[i]);
            bind_tape(sync[i]);
        }
        const unsigned prefix = pick(0U, 9U);
        for (auto* lane : {&dev[i], &sync[i]})
            for (unsigned done = 0; done < prefix;) {
                const unsigned chunk = std::min(prefix - done, kMaxChunk);
                lane->append(chunk, false);
                done += chunk;
            }
        devices.push_back({&dev[i], prefix});
    }
    // Round 0 staged synchronously on both sides.
    for (unsigned i = 0; i < width; ++i) {
        const unsigned rows = pick(1U, kMaxChunk);
        dev[i].append(rows, true);
        sync[i].append(rows, true);
    }
    unsigned slot = 1;
    for (unsigned round = 0; round < 40U && dev[0].state.device_frontier_bound() + 3U * kMaxChunk < kContext; ++round) {
        std::vector<unsigned> keeps(width);
        for (unsigned i = 0; i < width; ++i)
            keeps[i] = pick(0U, 1U) != 0U ? dev[i].head_rows : pick(0U, dev[i].head_rows);
        const bool admitted = std::ranges::all_of(dev, [](const Lane& l) { return l.state.admits_device_commit(); });
        check(admitted == taped, "a device commit needs a taped window");
        std::vector<Lane*> sync_lanes;
        for (auto& l : sync) sync_lanes.push_back(&l);
        sync_commit(sync_lanes, keeps, tokens);
        if (!admitted) {
            bool refused = false;
            try {
                dev[0].state.commit_staged_device([](unsigned, std::span<const float>) {});
            } catch (const std::invalid_argument&) {
                refused = true;
            }
            check(refused && !dev[0].state.poisoned() && dev[0].state.staged(), "untaped device commit refused");
            std::vector<Lane*> dev_lanes;
            for (auto& l : dev) dev_lanes.push_back(&l);
            sync_commit(dev_lanes, keeps, tokens);
            for (unsigned i = 0; i < width; ++i) {
                require_equal(dev[i], sync[i], "fallback commit equals the synchronous commit");
                devices[i].committed = dev[i].state.committed();
                const unsigned rows = pick(1U, kMaxChunk);
                dev[i].append(rows, true, slot);
                sync[i].append(rows, true, slot);
            }
            ++total_fallback;
        } else {
            std::vector<DeviceLane*> ptrs;
            for (auto& d : devices) ptrs.push_back(&d);
            std::vector<std::uint32_t> device_keeps(keeps.begin(), keeps.end());
            device_commit(ptrs, device_keeps);
            ++total_device;
            for (unsigned i = 0; i < width; ++i) {
                check(devices[i].status == 0U && !dev[i].state.staged(), "device commit leaves nothing staged");
                check(devices[i].committed == sync[i].state.committed(), "device committed length == sync frontier");
                check(dev[i].history == sync[i].history, "device-selected histories == commit_staged_batch");
                check(dev[i].state.unresolved_device_commits() == 1U, "one unresolved keep");
            }
            // Round N+1 staged on the device frontier before the host knows keep (half of the time).
            const bool early = pick(0U, 1U) != 0U;
            std::vector<unsigned> rows(width);
            for (auto& r : rows) r = pick(1U, kMaxChunk);
            std::vector<bool> staged(width, false);
            if (early)
                for (unsigned i = 0; i < width; ++i) {
                    staged[i] = stage_on_device(devices[i], rows[i], slot);
                    total_refused += staged[i] ? 0U : 1U;
                }
            // Lagged reply: the host mirror reconciles.
            for (unsigned i = 0; i < width; ++i) {
                dev[i].state.reconcile_device_commit(keeps[i]);
                check(dev[i].state.unresolved_device_commits() == 0U, "reconciled");
                if (!staged[i]) {
                    check(dev[i].state.committed() == sync[i].state.committed(), "host mirror == sync frontier");
                    require_equal(dev[i], sync[i], "reconciled state equals the synchronous commit");
                    dev[i].append(rows[i], true, slot);
                }
                sync[i].append(rows[i], true, slot);
                check(dev[i].state.committed() == sync[i].state.committed(), "frontier after reconcile");
            }
        }
        slot = 1U - slot;
    }
    std::vector<unsigned> keeps(width);
    std::vector<Lane*> d, s;
    for (unsigned i = 0; i < width; ++i) {
        keeps[i] = dev[i].head_rows;
        d.push_back(&dev[i]);
        s.push_back(&sync[i]);
    }
    sync_commit(d, keeps, tokens);
    sync_commit(s, keeps, tokens);
    for (unsigned i = 0; i < width; ++i) require_equal(dev[i], sync[i], "final state equals the synchronous commit");
}

void contract_checks() {
    Lane lane;
    bind_tape(lane);
    lane.append(3, false);
    lane.append(4, true);
    DeviceLane d{&lane, 3U};
    DeviceLane* ptr = &d;
    const std::array<std::uint32_t, 1> keep{5U};  // invalid on the device: status, no change
    const auto before = lane.history;
    device_commit(std::span(&ptr, 1U), keep);
    check(d.status == 1U && d.committed == 3U && lane.history == before, "device keep > window: status, no change");
    bool threw = false;
    try {
        lane.state.reconcile_device_commit(5U);
    } catch (const std::invalid_argument&) {
        threw = true;
    }
    check(threw && lane.state.poisoned(), "a reconcile keep past the window poisons");
    Lane other;
    bind_tape(other);
    other.append(4, true);
    DeviceLane o{&other, 0U};
    DeviceLane* optr = &o;
    const std::array<std::uint32_t, 1> two{2U};
    device_commit(std::span(&optr, 1U), two);
    threw = false;
    try {
        other.append(1, false);
    } catch (const std::invalid_argument&) {
        threw = true;
    }
    check(threw && !other.state.poisoned(), "plain append waits for the reconcile");
    check(stage_on_device(o, 3U, 1U), "device-positioned stage");
    threw = false;
    try {
        other.state.commit_staged(other, 1U, [](unsigned) {});
    } catch (const std::invalid_argument&) {
        threw = true;
    }
    check(threw && !other.state.poisoned(), "host commit waits for the reconcile");
    other.state.reconcile_device_commit(2U);
    other.state.commit_staged(other, 3U, [](unsigned) {});
    check(other.state.committed() == 5U, "depth-2 chain frontier");
}

}  // namespace

int main() {
    contract_checks();
    for (unsigned seed = 1; seed <= 120U; ++seed)
        for (const unsigned width : {1U, 3U})
            for (const bool taped : {true, false}) random_batch(seed * 7919U + width, width, taped);
    check(total_device > 0U && total_fallback > 0U, "both commit forms covered");
    std::cout << "session device commit: " << total_device << " device commits, " << total_fallback
              << " fallbacks, " << total_refused << " refused early stages; bitwise equal to commit_staged_batch\n";
    return 0;
}
