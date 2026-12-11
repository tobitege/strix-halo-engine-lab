// Lane overlap of a two-stage layer split (include/strix/pair/lane_overlap.hpp): order of issues and finishes, and a
// threaded two-stage pair over one-message channels that must return the serial loop's ids without deadlock.
#include "strix/pair/lane_overlap.hpp"
#include "strix/pair/layer_decode_cohorts.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <deque>
#include <exception>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace {
void require(bool ok, const char* what) { if (!ok) throw std::runtime_error(what); }

struct Event {
    char kind;  // 'i' issue, 'f' finish
    std::size_t lane;
    bool operator==(const Event&) const = default;
};

std::vector<Event> trace(std::size_t lanes, const std::vector<bool>& overlappable, bool overlap, std::size_t* count) {
    std::vector<Event> events;
    const auto issue = [&](std::size_t i) { events.push_back({'i', i}); };
    const auto finish = [&](std::size_t i) { events.push_back({'f', i}); };
    const auto safe = [&](std::size_t i) { return static_cast<bool>(overlappable.at(i)); };
    const auto n = strix::pair::overlap_two_stage_lanes(lanes, issue, finish, safe, overlap);
    std::vector<Event> legacy;
    legacy.swap(events);
    const auto rotated = strix::pair::rotate_decode_lane_step(lanes, issue, finish, safe, overlap);
    require(rotated == n && events == legacy, "ERNIE cohort binding preserves the pair wire order");
    if (count) *count = n;
    return events;
}

// A bounded channel of `capacity` messages (1 = the least buffering a transport can have and still accept a send).
struct Message {
    char op;  // 'v' verify (stage 0 done), 'c' commit, 'r' reply, 'x' end
    std::uint32_t lane;
    std::uint64_t value;
};
class Channel {
public:
    explicit Channel(std::size_t capacity) : capacity_(capacity) {}
    void send(const Message& m) {
        std::unique_lock lock(mutex_);
        cv_.wait(lock, [&] { return queue_.size() < capacity_; });
        queue_.push_back(m);
        cv_.notify_all();
    }
    Message receive() {
        std::unique_lock lock(mutex_);
        cv_.wait(lock, [&] { return !queue_.empty(); });
        const auto m = queue_.front();
        queue_.pop_front();
        cv_.notify_all();
        return m;
    }
private:
    std::size_t capacity_;
    std::mutex mutex_;
    std::condition_variable cv_;
    std::deque<Message> queue_;
};

std::uint64_t mix(std::uint64_t a, std::uint64_t b) { return (a ^ (b + 0x9e3779b97f4a7c15ULL + (a << 6) + (a >> 2))) * 0xff51afd7ed558ccdULL; }

// Lead = stage 0, follower = last stage. Each lane carries its own history on both ranks; stage 0's row depends on the
// lane's committed ids, the last stage's id on its own lane history and the row. The follower serves commands in
// arrival order and refuses a verify on a lane with a staged (uncommitted) row, like follow_window.
std::vector<std::vector<std::uint64_t>> run_pair(std::size_t lanes, std::size_t steps, bool overlap,
                                                  const std::vector<bool>& overlappable, std::size_t capacity) {
    Channel down(capacity), up(capacity);
    std::thread follower([&] {
        std::vector<std::uint64_t> history(lanes, 7U);
        std::vector<bool> staged(lanes, false);
        std::vector<std::uint64_t> last(lanes, 0U);
        for (;;) {
            const auto m = down.receive();
            if (m.op == 'x') return;
            if (m.op == 'v') {
                if (staged.at(m.lane)) throw std::runtime_error("verify on a staged lane");
                staged[m.lane] = true;
                last[m.lane] = mix(history[m.lane], m.value);
                up.send({'r', m.lane, last[m.lane] % 1000U});
            } else if (m.op == 'c') {
                if (!staged.at(m.lane)) throw std::runtime_error("commit without a staged row");
                staged[m.lane] = false;
                history[m.lane] = last[m.lane];
            }
        }
    });
    std::vector<std::uint64_t> lead_history(lanes, 11U), token(lanes, 1U);
    std::vector<std::vector<std::uint64_t>> ids(lanes);
    std::string error;
    try {
        for (std::size_t s = 0; s < steps; ++s) {
            strix::pair::rotate_decode_lane_step(
                lanes,
                [&](std::size_t i) {
                    lead_history[i] = mix(lead_history[i], token[i]);
                    down.send({'v', static_cast<std::uint32_t>(i), lead_history[i]});
                },
                [&](std::size_t i) {
                    const auto r = up.receive();
                    if (r.lane != i) throw std::runtime_error("reply out of issue order");
                    token[i] = r.value;
                    ids[i].push_back(r.value);
                    down.send({'c', static_cast<std::uint32_t>(i), 0U});
                },
                [&](std::size_t i) { return static_cast<bool>(overlappable.at(i)); }, overlap);
        }
    } catch (const std::exception& e) {
        error = e.what();
    }
    down.send({'x', 0U, 0U});
    follower.join();
    if (!error.empty()) throw std::runtime_error(error);
    return ids;
}

// ---- cross-step cohort rotation ----
template <class T>
class Queue {
public:
    explicit Queue(std::size_t capacity) : capacity_(capacity) {}
    void send(T m) {
        std::unique_lock lock(mutex_);
        if (!cv_.wait_for(lock, std::chrono::seconds(3), [&] { return queue_.size() < capacity_; }))
            throw std::runtime_error("loopback send stalled");
        queue_.push_back(std::move(m));
        cv_.notify_all();
    }
    T receive() {
        std::unique_lock lock(mutex_);
        if (!cv_.wait_for(lock, std::chrono::seconds(3), [&] { return !queue_.empty(); }))
            throw std::runtime_error("loopback receive stalled");
        T m = std::move(queue_.front());
        queue_.pop_front();
        cv_.notify_all();
        return m;
    }
private:
    std::size_t capacity_;
    std::mutex mutex_;
    std::condition_variable cv_;
    std::deque<T> queue_;
};

struct CohortMessage {
    char op;  // 'v' batched pass (seam rows), 'c' commit, 'r' reply (one per cohort), 'x' end
    std::uint32_t cohort;
    std::vector<std::uint32_t> lanes;
    std::vector<std::uint64_t> values;
};

void test_three_stage_cohorts() {
    namespace pair = strix::pair;
    namespace layers = strix::pair::layers;
    constexpr std::size_t lanes = 8U, stages = 3U;
    constexpr std::uint32_t count = 32U;
    using Bytes = std::vector<std::byte>;
    std::array<std::uint32_t, lanes> initial{};
    std::vector<pair::DecodeRow> rows;
    std::vector<std::vector<std::uint32_t>> reference(lanes);
    for (std::uint32_t lane = 0; lane < lanes; ++lane) {
        rows.push_back({lane, 10.0 + lane});
        initial[lane] = lane + 1U;
        auto value = std::uint64_t(initial[lane]);
        reference[lane].push_back(initial[lane]);
        std::array<std::uint64_t, stages> state{};
        for (std::uint32_t i = 1U; i < count; ++i) {
            for (auto& s : state) {
                s = mix(s, value);
                value = s;
            }
            value %= 10007U;
            reference[lane].push_back(static_cast<std::uint32_t>(value));
        }
    }
    const auto cohorts = pair::split_decode_cohorts(rows, stages);
    require(std::ranges::all_of(cohorts, [](const auto& c) { return !c.empty(); }), "eight lanes fill three cohorts");
    for (const bool rotate : {false, true}) {
        Queue<Bytes> down0(1), down1(1), up0(stages - 1U), up1(stages - 1U);
        const auto link = [](Queue<Bytes>& send, Queue<Bytes>& recv) {
            return layers::Link{[&send](std::span<const std::byte> bytes) { send.send(Bytes(bytes.begin(), bytes.end())); },
                [&recv](std::span<std::byte> bytes) {
                    const auto message = recv.receive();
                    require(message.size() == bytes.size(), "cohort packet size");
                    std::ranges::copy(message, bytes.begin());
                }};
        };
        const auto d0 = link(down0, up0), d1 = link(down1, up1), u1 = link(up0, down0), u2 = link(up1, down1);
        std::array<layers::CohortDecodeStats, stages> results;
        std::array<std::exception_ptr, stages> errors;
        const auto rank = [&](unsigned stage, const layers::Link* up, const layers::Link* down) {
            try {
                std::array<std::uint64_t, lanes> state{};
                layers::CohortDecodeOps ops;
                ops.row_bytes = sizeof(std::uint64_t);
                ops.forward = [&](auto group, auto ids, auto seam, auto top) {
                    for (std::size_t r = 0; r < group.size(); ++r) {
                        auto value = std::uint64_t(ids[r]);
                        const auto bytes = seam.subspan(r * sizeof(value), sizeof(value));
                        if (up) std::memcpy(&value, bytes.data(), sizeof(value));
                        auto& history = state[group[r]];
                        history = mix(history, value);
                        if (down) std::memcpy(bytes.data(), &history, sizeof(history));
                        else top[r] = static_cast<std::uint32_t>(history % 10007U);
                    }
                };
                results[stage] = layers::decode_cohorts({{0, 1, 2, 3}, stage}, cohorts, initial, count, up, down, ops, rotate);
            } catch (...) {
                errors[stage] = std::current_exception();
            }
        };
        std::thread a(rank, 0U, nullptr, &d0), b(rank, 1U, &u1, &d1), c(rank, 2U, &u2, nullptr);
        a.join(); b.join(); c.join();
        for (const auto& error : errors) if (error) std::rethrow_exception(error);
        for (const auto& result : results) {
            require(result.ids == reference, "three-stage cohort IDs equal the per-lane serial loop");
            require(result.rotation.finished == stages * (count - 1U), "every three-stage round finished");
            require((result.rotation.overlapped != 0U) == rotate, "serial and rotated depth differ");
        }
    }
    const std::array costs{pair::StageDecodeCost{0.1, 0.0, 1.0}, pair::StageDecodeCost{0.1, 0.0, 2.0},
                           pair::StageDecodeCost{0.1, 0.0, 3.0}};
    pair::DecodeShapeInputs in;
    in.rows = rows;
    in.stage_costs = costs;
    in.link = {1.0, 0.0, 0.0};
    in.lanes_allowed = false;
    require(pair::choose_decode_shape(in).shape == pair::DecodeShape::grouped, "three-stage rotation needs row invariance");
    in.rows_invariant = true;
    const auto picked = pair::choose_decode_shape(in);
    require(picked.shape == pair::DecodeShape::rotated && picked.cohorts == cohorts, "three-stage costs choose rotation");
    require(std::abs(picked.grouped_ms - 648.304) < 1e-9, "grouped price includes all three stages and four hops");
}

// Per-lane serial reference: the same lane functions as rotate_pair, one lane at a time.
std::vector<std::uint64_t> serial_lane(std::size_t steps) {
    std::uint64_t lead = 11U, history = 7U, token = 1U;
    std::vector<std::uint64_t> ids;
    for (std::size_t s = 0; s < steps; ++s) {
        lead = mix(lead, token);
        history = mix(history, lead);
        token = history % 1000U;
        ids.push_back(token);
    }
    return ids;
}

// Lead runs rotate_decode_cohorts; the follower serves one batched pass per cohort message in arrival order and
// refuses a pass on a lane whose previous row is not committed (one step in flight per request). Cohort c runs
// rounds[c] rounds. Channels of capacity 1: a blocked lead send waits only for the follower's one reply message.
std::vector<std::vector<std::uint64_t>> rotate_pair(const strix::pair::DecodeCohorts& cohorts,
                                                    std::array<std::size_t, 2> rounds, std::size_t lanes,
                                                    strix::pair::RotationStats* stats) {
    Queue<CohortMessage> down(1), up(1);
    std::string follower_error;
    std::thread follower([&] {
        try {
            std::vector<std::uint64_t> history(lanes, 7U), last(lanes, 0U);
            std::vector<bool> staged(lanes, false);
            for (;;) {
                auto m = down.receive();
                if (m.op == 'x') return;
                if (m.op == 'v') {
                    CohortMessage reply{'r', m.cohort, m.lanes, {}};
                    for (std::size_t i = 0; i < m.lanes.size(); ++i) {
                        const auto lane = m.lanes[i];
                        if (staged.at(lane)) throw std::runtime_error("pass on a lane with an uncommitted row");
                        staged[lane] = true;
                        last[lane] = mix(history[lane], m.values[i]);
                        reply.values.push_back(last[lane] % 1000U);
                    }
                    up.send(std::move(reply));
                } else {
                    for (const auto lane : m.lanes) {
                        if (!staged.at(lane)) throw std::runtime_error("commit without a staged row");
                        staged[lane] = false;
                        history[lane] = last[lane];
                    }
                }
            }
        } catch (const std::exception& e) {
            follower_error = e.what();
            up.send({'e', 0U, {}, {}});  // unblock the lead: a protocol bug fails instead of hanging
            while (down.receive().op != 'x') {}
        }
    });
    std::vector<std::uint64_t> lead(lanes, 11U), token(lanes, 1U);
    std::vector<std::vector<std::uint64_t>> ids(lanes);
    std::array<std::size_t, 2> issued{};
    std::string error;
    try {
        *stats = strix::pair::rotate_decode_cohorts(
            [&](std::size_t c) {
                if (issued[c] == rounds[c] || cohorts[c].empty()) return false;
                ++issued[c];
                CohortMessage m{'v', static_cast<std::uint32_t>(c), cohorts[c], {}};
                for (const auto lane : cohorts[c]) {
                    lead[lane] = mix(lead[lane], token[lane]);
                    m.values.push_back(lead[lane]);
                }
                down.send(std::move(m));
                return true;
            },
            [&](std::size_t c) {
                const auto r = up.receive();
                if (r.op != 'r') throw std::runtime_error("follower failed");
                if (r.cohort != c || r.lanes != cohorts[c]) throw std::runtime_error("reply out of issue order");
                for (std::size_t i = 0; i < r.lanes.size(); ++i) {
                    token[r.lanes[i]] = r.values[i];
                    ids[r.lanes[i]].push_back(r.values[i]);
                }
                down.send({'c', static_cast<std::uint32_t>(c), cohorts[c], {}});
            });
    } catch (const std::exception& e) {
        error = e.what();
    }
    down.send({'x', 0U, {}, {}});
    follower.join();
    if (!error.empty()) throw std::runtime_error(error);
    if (!follower_error.empty()) throw std::runtime_error(follower_error);
    return ids;
}

// Event simulation: the lead host occupies stage 0 for p.first per issue; the last stage serves passes in arrival
// order for p.last each; finish(c) blocks the host until cohort c's reply. Returns the host time after each finish.
struct Sim {
    double host = 0.0, last_stage = 0.0;
    std::vector<double> done;  // per in-flight entry, FIFO
};

bool near(double a, double b) { return std::fabs(a - b) <= 1e-9 * std::max(1.0, std::fabs(b)); }

double simulated_rotation_period(const strix::pair::detail::PassTimes& a, const strix::pair::detail::PassTimes& b) {
    const std::array<strix::pair::detail::PassTimes, 2> p{a, b};
    Sim sim;
    std::array<std::size_t, 2> issued{};
    std::vector<double> finishes;
    constexpr std::size_t rounds = 400;
    (void)strix::pair::rotate_decode_cohorts(
        [&](std::size_t c) {
            if (issued[c] == rounds) return false;
            ++issued[c];
            sim.host += p[c].first;
            sim.last_stage = std::max(sim.last_stage, sim.host) + p[c].last;
            sim.done.push_back(sim.last_stage);
            return true;
        },
        [&](std::size_t c) {
            sim.host = std::max(sim.host, sim.done.front());
            sim.done.erase(sim.done.begin());
            if (c == 0U) finishes.push_back(sim.host);
        });
    return (finishes[rounds - 1U] - finishes[rounds / 2U - 1U]) / static_cast<double>(rounds / 2U);
}

double simulated_lanes_step(const std::vector<strix::pair::detail::PassTimes>& lanes) {
    Sim sim;
    (void)strix::pair::overlap_two_stage_lanes(
        lanes.size(),
        [&](std::size_t i) {
            sim.host += lanes[i].first;
            sim.last_stage = std::max(sim.last_stage, sim.host) + lanes[i].last;
            sim.done.push_back(sim.last_stage);
        },
        [&](std::size_t) {
            sim.host = std::max(sim.host, sim.done.front());
            sim.done.erase(sim.done.begin());
        },
        [](std::size_t) { return true; });
    return sim.host;
}
}  // namespace

int main() try {
    test_three_stage_cohorts();
    {
        using namespace strix::pair;
        DecodeRotation rotation;
        std::array<bool, 2> ready{false, true}, issued{};
        std::vector<Event> events;
        const auto issue = [&](std::size_t c) {
            if (issued[c]) return RotationIssue::retired;
            if (!ready[c]) return RotationIssue::blocked;
            issued[c] = true;
            events.emplace_back('i', c);
            return RotationIssue::issued;
        };
        const auto finish = [&](std::size_t c) { events.emplace_back('f', c); };
        const auto no_credit = [](std::size_t, std::size_t) { return false; };
        require(rotation.advance(issue, finish, no_credit), "ready cohort runs with peer blocked");
        while (rotation.advance(issue, finish, no_credit)) {}
        require(!rotation.retired() && rotation.pending() == 0U, "backpressure pauses without retiring");
        ready[0] = true;
        while (rotation.advance(issue, finish, no_credit)) {}
        require(rotation.retired() && rotation.stats().overlapped == 0U &&
                    events == std::vector<Event>{{'i', 1U}, {'f', 1U}, {'i', 0U}, {'f', 0U}},
                "released credit retries the same cohort in wire order");
    }
    {  // all lanes overlappable: issue i+1 before finish i, at most two in flight, finishes in issue order
        std::size_t n = 0;
        const auto events = trace(4, {true, true, true, true}, true, &n);
        const std::vector<Event> want{{'i', 0}, {'i', 1}, {'f', 0}, {'i', 2}, {'f', 1}, {'i', 3}, {'f', 2}, {'f', 3}};
        require(events == want, "overlapped order: issue i+1, then finish i");
        require(n == 3U, "three lanes finished after their successor's issue");
    }
    {  // switched off: the serial loop
        std::size_t n = 9;
        const auto events = trace(3, {true, true, true}, false, &n);
        const std::vector<Event> want{{'i', 0}, {'f', 0}, {'i', 1}, {'f', 1}, {'i', 2}, {'f', 2}};
        require(events == want, "overlap off = issue, finish per lane");
        require(n == 0U, "nothing overlapped when off");
    }
    {  // a lane that is not overlappable is finished before anything else is issued
        const auto events = trace(4, {true, false, true, true}, true, nullptr);
        const std::vector<Event> want{{'i', 0}, {'i', 1}, {'f', 0}, {'f', 1}, {'i', 2}, {'i', 3}, {'f', 2}, {'f', 3}};
        require(events == want, "lane 1 (not overlappable) finishes before lane 2 is issued");
    }
    {  // one lane and no lanes
        require(trace(1, {true}, true, nullptr) == std::vector<Event>{{'i', 0}, {'f', 0}}, "one lane = serial");
        require(trace(0, {}, true, nullptr).empty(), "no lanes, no events");
    }
    {  // threaded pair over one-message channels: same ids as serial, no deadlock, every lane independent
        for (const std::size_t lanes : {1U, 2U, 3U, 8U}) {
            const std::vector<bool> all(lanes, true);
            std::vector<bool> mixed(lanes, true);
            mixed[0] = false;  // e.g. a lane feeding the drafter, or a sampled lane
            const auto serial = run_pair(lanes, 40, false, all, 1);
            require(run_pair(lanes, 40, true, all, 1) == serial, "overlapped ids == serial ids (capacity 1)");
            require(run_pair(lanes, 40, true, mixed, 1) == serial, "mixed lanes: ids == serial ids");
            require(run_pair(lanes, 40, true, all, 4) == serial, "overlapped ids == serial ids (capacity 4)");
        }
    }
    {  // cohort split: balanced state cost, wire order kept, deterministic, bad input refused
        using strix::pair::DecodeRow;
        const std::vector<DecodeRow> uniform{{3, 1.0}, {5, 1.0}, {8, 1.0}, {9, 1.0}, {12, 1.0}};
        const auto u = strix::pair::split_decode_cohorts(uniform);
        require(u[0] == std::vector<std::uint32_t>{3, 8, 12} && u[1] == std::vector<std::uint32_t>{5, 9},
                "uniform rows alternate, each cohort in wire order");
        const std::vector<DecodeRow> skew{{0, 100.0}, {1, 10.0}, {2, 30.0}, {3, 60.0}, {4, 1.0}};
        const auto s = strix::pair::split_decode_cohorts(skew);
        require(s[0] == std::vector<std::uint32_t>{0, 4} && s[1] == std::vector<std::uint32_t>{1, 2, 3},
                "skewed rows: 101 vs 100 state cost");
        require(strix::pair::split_decode_cohorts(skew) == s, "split is deterministic");
        require(strix::pair::split_decode_cohorts(std::span<const DecodeRow>{})[0].empty(), "no rows, empty cohorts");
        bool threw = false;
        try { (void)strix::pair::split_decode_cohorts(std::vector<DecodeRow>{{1, 1.0}, {1, 2.0}}); } catch (const std::invalid_argument&) { threw = true; }
        require(threw, "duplicate lane refused");
        threw = false;
        try { (void)strix::pair::split_decode_cohorts(std::vector<DecodeRow>{{1, -1.0}}); } catch (const std::invalid_argument&) { threw = true; }
        require(threw, "negative state cost refused");
    }
    {  // rotation order: issue 0, 1, then finish oldest and re-issue it; a cohort that runs out leaves
        std::vector<Event> events;
        std::array<std::size_t, 2> left{3, 1};
        const auto st = strix::pair::rotate_decode_cohorts(
            [&](std::size_t c) {
                if (left[c] == 0U) return false;
                --left[c];
                events.push_back({'i', c});
                return true;
            },
            [&](std::size_t c) { events.push_back({'f', c}); });
        const std::vector<Event> want{{'i', 0}, {'i', 1}, {'f', 0}, {'i', 0}, {'f', 1}, {'f', 0}, {'i', 0}, {'f', 0}};
        require(events == want, "rotation order");
        require(st.issued == 4U && st.finished == 4U && st.rounds[0] == 3U && st.rounds[1] == 1U, "rotation counts");
        require(st.overlapped == 2U, "two finishes overlapped the other cohort");
    }
    {  // threaded rotation: ids == per-lane serial ids, no deadlock over capacity-1 channels
        const std::vector<strix::pair::DecodeRow> rows{{0, 4.0}, {1, 1.0}, {2, 2.0}, {3, 3.0}, {4, 1.0}};
        const auto cohorts = strix::pair::split_decode_cohorts(rows);
        for (const auto rounds : {std::array<std::size_t, 2>{30, 30}, std::array<std::size_t, 2>{30, 7},
                                  std::array<std::size_t, 2>{0, 12}}) {
            strix::pair::RotationStats st;
            const auto ids = rotate_pair(cohorts, rounds, rows.size(), &st);
            for (std::size_t c = 0; c < 2; ++c)
                for (const auto lane : cohorts[c])
                    require(ids[lane] == serial_lane(rounds[c]), "rotated ids == per-lane serial ids");
            require(st.rounds[0] == rounds[0] && st.rounds[1] == rounds[1], "every cohort ran its rounds");
        }
    }
    {  // closed forms == event simulation of the drivers
        using P = strix::pair::detail::PassTimes;
        for (const auto& [a, b] : std::vector<std::pair<P, P>>{{{3.0, 3.0}, {3.0, 3.0}}, {{5.0, 2.0}, {4.0, 1.5}},
                                                              {{1.0, 6.0}, {2.0, 5.0}}, {{7.0, 1.0}, {0.5, 0.5}}})
            require(near(simulated_rotation_period(a, b), strix::pair::rotated_round_ms(a, b)),
                    "rotated_round_ms == simulated steady period");
        const std::vector<P> lanes{{2.0, 3.0}, {1.0, 4.0}, {3.0, 1.0}, {2.5, 2.5}, {0.5, 6.0}};
        require(near(simulated_lanes_step(lanes), strix::pair::lanes_step_ms(lanes)), "lanes_step_ms == simulation");
    }
    {  // shape choice from measured costs
        strix::pair::DecodeShapeInputs in;
        in.link = {.latency_us = 34.0, .us_per_byte = 1.0 / 3500.0, .tail_us = 0.0};
        in.seam_row_bytes = 25616U;
        in.reply_row_bytes = 4U;
        in.rows_invariant = true;
        const std::vector<strix::pair::DecodeRow> rows{{0, 32768.0}, {1, 32768.0}, {2, 32768.0}, {3, 32768.0}};
        in.rows = rows;
        // weight-bound: rows nearly free -> grouped (rotation reads the weights twice per round; within one exchange)
        in.first = {.fixed_ms = 20.0, .per_row_ms = 0.001, .per_state_ms = 0.0};
        in.last = in.first;
        auto c = strix::pair::choose_decode_shape(in);
        require(c.shape == strix::pair::DecodeShape::grouped, "weight-bound -> grouped");
        require(c.grouped_ms - c.rotated_ms < in.link.latency_ms() && c.lanes_ms > 2.0 * c.grouped_ms,
                "weight-bound predictions");
        // long contexts: state work dominates -> rotated
        in.first.per_state_ms = in.last.per_state_ms = 20.0 / 32768.0;
        c = strix::pair::choose_decode_shape(in);
        require(c.shape == strix::pair::DecodeShape::rotated, "state-bound -> rotated");
        require(c.rotated_ms < 0.8 * c.grouped_ms, "state-bound rotation saves the idle stage");
        in.buffered_reply_bytes = 3U;
        const auto backed_up = strix::pair::choose_decode_shape(in);
        require(backed_up.shape == strix::pair::DecodeShape::grouped &&
                    std::isinf(backed_up.rotated_ms) && std::isinf(backed_up.lanes_ms),
                "rotation and per-lane overlap pay for whole unread replies");
        in.buffered_reply_bytes = 8U;
        const auto funded = strix::pair::choose_decode_shape(in);
        require(funded.shape == c.shape && funded.cohorts == c.cohorts && funded.rotated_ms == c.rotated_ms,
                "sufficient reply credit preserves the same plan");
        // not row-invariant: never rotated (EXACT)
        in.rows_invariant = false;
        c = strix::pair::choose_decode_shape(in);
        require(c.shape == strix::pair::DecodeShape::grouped && std::isinf(c.rotated_ms) && std::isinf(c.lanes_ms),
                "no rotation and no lanes without invariance");
        bool threw = false;
        in.link = {};
        try { (void)strix::pair::choose_decode_shape(in); } catch (const std::invalid_argument&) { threw = true; }
        require(threw, "unmeasured link refused");
    }
    {  // drained steps (one round per cohort per serve step) and stage costs that already hold the hops
        using P = strix::pair::detail::PassTimes;
        strix::pair::DecodeShapeInputs in;
        in.rows_invariant = true;
        in.lanes_allowed = false;
        in.drained_steps = true;
        in.hops_in_stage_costs = true;
        const std::vector<strix::pair::DecodeRow> rows{{0, 32768.0}, {1, 32768.0}, {2, 32768.0}, {3, 32768.0}};
        in.rows = rows;
        in.first = {.fixed_ms = 20.0, .per_row_ms = 0.001, .per_state_ms = 20.0 / 32768.0};
        in.last = in.first;
        bool threw = false;
        try { (void)strix::pair::choose_decode_shape(in); } catch (const std::invalid_argument&) { threw = true; }
        require(threw, "hops in stage costs need a measured margin");
        in.margin_ms = 0.5;
        auto c = strix::pair::choose_decode_shape(in);  // link left unmeasured: unused here
        const P half{in.first.ms(2U, 65536.0), in.last.ms(2U, 65536.0)};
        require(near(c.grouped_ms, in.first.ms(4U, 131072.0) + in.last.ms(4U, 131072.0)), "no link term added");
        require(near(c.rotated_ms, strix::pair::lanes_step_ms(std::vector<P>{half, half})) &&
                    near(c.rotated_ms, simulated_lanes_step({half, half})),
                "drained rotation = the step's makespan");
        require(c.shape == strix::pair::DecodeShape::rotated && std::isinf(c.lanes_ms), "state-bound drained -> rotated");
        require(c.rotated_ms > strix::pair::rotated_round_ms(half, half), "a drained step costs more than the period");
        in.first.per_state_ms = in.last.per_state_ms = 0.0;  // weight-bound: two passes cost more than one
        c = strix::pair::choose_decode_shape(in);
        require(c.shape == strix::pair::DecodeShape::grouped && c.rotated_ms > c.grouped_ms, "weight-bound -> grouped");
        in.first = {.fixed_ms = 10.0, .per_row_ms = 0.0, .per_state_ms = 10.0 / 32768.0};
        in.last = in.first;
        c = strix::pair::choose_decode_shape(in);
        in.margin_ms = c.grouped_ms - c.rotated_ms;  // saving == margin: not enough
        require(strix::pair::choose_decode_shape(in).shape == strix::pair::DecodeShape::grouped,
                "a shape must save more than the measured margin");
    }
    {  // stage cost fit from a binder's own timings
        strix::pair::StageCostFit fit(16U);
        require(!fit.fit(3U), "no samples, no fit");
        const strix::pair::StageDecodeCost truth{.fixed_ms = 3.0, .per_row_ms = 0.5, .per_state_ms = 0.001};
        for (const std::size_t rows : {2U, 3U, 4U, 6U, 8U})
            for (const double state : {1000.0, 7000.0, 30000.0}) fit.add(rows, state * static_cast<double>(rows),
                                                                          truth.ms(rows, state * static_cast<double>(rows)));
        const auto got = fit.fit(8U);
        require(got && std::fabs(got->fixed_ms - 3.0) < 1e-4 && std::fabs(got->per_row_ms - 0.5) < 1e-5 &&
                    std::fabs(got->per_state_ms - 0.001) < 1e-9,
                "fit recovers fixed, per row and per state");
        require(fit.noise_ms(*got) < 1e-4, "exact samples have no noise");
        strix::pair::StageCostFit flat(8U);
        for (int i = 0; i < 8; ++i) flat.add(4U, 4000.0, 12.0);
        const auto f = flat.fit(8U);
        require(f && f->fixed_ms == 12.0 && f->per_row_ms == 0.0 && f->per_state_ms == 0.0,
                "inseparable terms stay fixed (prices a second pass at full cost)");
        strix::pair::StageCostFit window(3U);
        window.add(1U, 0.0, 100.0);
        for (int i = 0; i < 3; ++i) window.add(2U, 0.0, 5.0);
        require(window.samples() == 3U && window.fit(3U)->fixed_ms == 5.0, "the window drops the oldest pass");
        window.add(0U, 1.0, 1.0);
        require(window.samples() == 3U, "an empty pass is ignored");
        bool threw = false;
        try { window.add(1U, -1.0, 1.0); } catch (const std::invalid_argument&) { threw = true; }
        require(threw, "negative state refused");
        threw = false;
        try { strix::pair::StageCostFit tiny(2U); } catch (const std::invalid_argument&) { threw = true; }
        require(threw, "a window below three passes refused");
    }
    {  // shape meter: choose from the fits, demote a losing shape, probe it again after a window of grouped rounds
        strix::pair::DecodeShapeMeter meter(8U, 4U);
        strix::pair::DecodeShapeInputs in;
        in.rows_invariant = true;
        in.lanes_allowed = false;
        in.drained_steps = true;
        const std::vector<strix::pair::DecodeRow> rows{{0, 30000.0}, {1, 20000.0}, {2, 26000.0}, {3, 24000.0}};
        in.rows = rows;
        require(!meter.choose(in), "unmeasured until both stages have samples");
        const strix::pair::StageDecodeCost stage{.fixed_ms = 4.0, .per_row_ms = 0.2, .per_state_ms = 0.0005};
        double pred = 0.0;
        for (const std::size_t n : {2U, 4U, 3U, 4U, 2U, 4U}) {
            const double state = 25000.0 * static_cast<double>(n) + 100.0 * static_cast<double>(n * n);
            meter.first.add(n, state, stage.ms(n, state));
            meter.last.add(n, state, stage.ms(n, state));
            pred = 2.0 * stage.ms(n, state);
            meter.record(strix::pair::DecodeShape::grouped, pred, pred, pred);  // measured == predicted
        }
        auto c = meter.choose(in);
        require(c && c->shape == strix::pair::DecodeShape::rotated, "state-bound fits -> rotated");
        require(std::isnan(meter.regret_ms(strix::pair::DecodeShape::rotated)), "no rotated round yet");
        for (int i = 0; i < 3; ++i) meter.record(strix::pair::DecodeShape::rotated, c->rotated_ms, c->grouped_ms, c->grouped_ms);
        require(!meter.demoted(strix::pair::DecodeShape::rotated), "not judged before min_samples rounds");
        meter.record(strix::pair::DecodeShape::rotated, c->rotated_ms, c->grouped_ms, c->grouped_ms + 1.0);
        require(meter.demoted(strix::pair::DecodeShape::rotated) &&
                    meter.choose(in)->shape == strix::pair::DecodeShape::grouped,
                "measured rounds that do not beat grouped demote rotation");
        for (int i = 0; i < 7; ++i) meter.record(strix::pair::DecodeShape::grouped, pred, pred, pred);
        require(meter.demoted(strix::pair::DecodeShape::rotated), "demoted for a window of grouped rounds");
        meter.record(strix::pair::DecodeShape::grouped, pred, pred, pred);
        require(!meter.demoted(strix::pair::DecodeShape::rotated), "probed again after the window");
        for (int i = 0; i < 4; ++i)
            meter.record(strix::pair::DecodeShape::rotated, c->rotated_ms, c->grouped_ms, c->rotated_ms);
        require(!meter.demoted(strix::pair::DecodeShape::rotated) &&
                    meter.total(strix::pair::DecodeShape::rotated).rounds == 8U,
                "a winning shape stays");
        bool threw = false;
        try { meter.record(strix::pair::DecodeShape::grouped, 1.0, 1.0, -1.0); } catch (const std::invalid_argument&) {
            threw = true;
        }
        require(threw, "negative measured round refused");
    }
    std::puts("pair lane overlap tests PASS");
    return 0;
} catch (const std::exception& e) {
    std::fprintf(stderr, "pair lane overlap tests FAIL: %s\n", e.what());
    return 1;
}
