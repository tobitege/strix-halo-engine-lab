// Causal row split of a verify window over a whole-model pair (include/strix/pair/row_split.hpp).
// A two-rank loopback runs a small causal model (attention over the cache and the window, a per-row recurrent state)
// split at every lead share m and every acceptance length, over several rounds, and checks that the ids, the cache
// bytes and the state bytes on BOTH ranks equal a one-node verify bit for bit when the pass is row-invariant. A pass
// whose key reduction depends on the pass's row count shows why the binder must state the invariance (and the tier
// then refuses EXACT). Also: the measured choice, the switch default, and the wire checks.
// The same model exercises a chain with blocking links, every three-rank cut and acceptance length, and four ranks.
#include "strix/pair/row_split.hpp"

#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <cstring>
#include <deque>
#include <exception>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace {
using namespace strix::pair;
void require(bool ok, const char* what) {
    if (!ok) throw std::runtime_error(what);
}

// ---- two-rank loopback -----------------------------------------------------------------------------------------
struct Wire {
    std::mutex m;
    std::condition_variable cv;
    std::deque<std::vector<std::byte>> q[2];
    bool aborted = false;
    bool blocking_send = false;
};
class QueueTransport final : public strix::dist::Transport {
public:
    QueueTransport(std::shared_ptr<Wire> wire, int rank) : wire_(std::move(wire)), rank_(rank) {}
    void send(std::span<const std::byte> message) override {
        std::vector<std::byte> copy(message.begin(), message.end());
        if (corrupt_send == sent_ && !copy.empty()) copy.back() ^= std::byte{1};
        ++sent_;
        std::unique_lock lock(wire_->m);
        auto& pending = wire_->q[1 - rank_];
        pending.push_back(std::move(copy));
        wire_->cv.notify_all();
        if (wire_->blocking_send) {
            if (!wire_->cv.wait_for(lock, std::chrono::seconds(5), [&] { return wire_->aborted || pending.empty(); }))
                throw std::runtime_error("link send timed out");
            if (wire_->aborted) throw std::runtime_error("link aborted");
        }
    }
    void receive(std::span<std::byte> message) override {
        std::unique_lock lock(wire_->m);
        if (!wire_->cv.wait_for(lock, std::chrono::seconds(5), [&] { return wire_->aborted || !wire_->q[rank_].empty(); }))
            throw std::runtime_error("link receive timed out");
        if (wire_->q[rank_].empty()) throw std::runtime_error("link aborted");
        auto got = std::move(wire_->q[rank_].front());
        wire_->q[rank_].pop_front();
        wire_->cv.notify_all();
        if (got.size() != message.size()) throw std::runtime_error("message size mismatch");
        std::memcpy(message.data(), got.data(), got.size());
    }
    void exchange(std::span<const std::byte> out, std::span<std::byte> in) override {
        send(out);
        receive(in);
    }
    std::string name() const override { return "test-queue"; }
    [[nodiscard]] long messages_sent() const { return sent_; }
    void abort(const std::string&) override {
        std::lock_guard lock(wire_->m);
        wire_->aborted = true;
        wire_->cv.notify_all();
    }
    long corrupt_send = -1;

private:
    std::shared_ptr<Wire> wire_;
    int rank_;
    long sent_ = 0;
};

// ---- a small causal model ---------------------------------------------------------------------------------------
constexpr std::uint32_t D = 4, VISITS = 3, MAXR = 8, VOCAB = 50;
constexpr std::uint32_t ROW_BYTES = 2 * D * 4, STATE_BYTES = D * 4;

RowSplitGeometry geometry() {
    RowSplitGeometry g;
    g.max_rows = MAXR;
    g.visits.assign(VISITS, RowSplitVisit{ROW_BYTES, STATE_BYTES});
    return g;
}

struct Toy {
    // committed cache per visit: rows of [K(D) V(D)]; committed state per visit
    std::vector<std::vector<float>> cache = std::vector<std::vector<float>>(VISITS);
    std::vector<std::vector<float>> state = std::vector<std::vector<float>>(VISITS, std::vector<float>(D, 0.0f));
    std::uint32_t ctx = 0;
    bool row_count_dependent = false;  // the counter-example pass
    // window
    std::vector<std::vector<float>> win = std::vector<std::vector<float>>(VISITS, std::vector<float>(MAXR * 2 * D));
    std::vector<std::vector<float>> stash = std::vector<std::vector<float>>(VISITS, std::vector<float>(MAXR * D));
    std::vector<std::uint32_t> ids;  // targets of the rows this rank ran
    std::vector<float> adopted;      // whole state adopted from the peer this round

    static float embed(std::uint32_t token, std::uint32_t pos, std::uint32_t d) {
        return std::sin(static_cast<float>(token) * 0.37f + static_cast<float>(d) * 1.1f + static_cast<float>(pos) * 0.013f);
    }

    // Runs window rows [begin, begin+count). before(v) may import rows / state; after(v) may publish.
    template <class Before, class After>
    void forward(const std::vector<std::uint32_t>& tokens, std::uint32_t begin, std::uint32_t count, Before&& before,
                 After&& after) {
        std::vector<std::vector<float>> h(count, std::vector<float>(D));
        for (std::uint32_t r = 0; r < count; ++r)
            for (std::uint32_t d = 0; d < D; ++d) h[r][d] = embed(tokens[begin + r], ctx + begin + r, d);
        for (std::uint32_t v = 0; v < VISITS; ++v) {
            std::vector<float> s_start = state[v];
            before(v, s_start);
            auto& w = win[v];
            for (std::uint32_t r = 0; r < count; ++r) {
                const auto i = begin + r;
                for (std::uint32_t d = 0; d < D; ++d) {
                    w[i * 2 * D + d] = h[r][d] * (0.8f + 0.1f * static_cast<float>(v)) + 0.1f * static_cast<float>(d);
                    w[i * 2 * D + D + d] = h[r][(d + 1) % D] * 0.7f - 0.05f;
                }
            }
            std::vector<std::vector<float>> next = h;
            std::vector<float> s = s_start;
            for (std::uint32_t r = 0; r < count; ++r) {
                const auto i = begin + r;
                const auto& q = h[r];
                const std::uint32_t keys = ctx + i + 1;
                auto key = [&](std::uint32_t j) -> const float* {
                    return j < ctx ? &cache[v][j * 2 * D] : &w[(j - ctx) * 2 * D];
                };
                std::vector<float> score(keys);
                float mx = -1e30f;
                for (std::uint32_t j = 0; j < keys; ++j) {
                    float dot = 0.0f;
                    for (std::uint32_t d = 0; d < D; ++d) dot += q[d] * key(j)[d];
                    score[j] = dot * 0.25f;
                    mx = std::max(mx, score[j]);
                }
                float den = 0.0f;
                std::vector<float> out(D, 0.0f);
                auto acc = [&](std::uint32_t j) {
                    const float p = std::exp(score[j] - mx);
                    den += p;
                    for (std::uint32_t d = 0; d < D; ++d) out[d] += p * key(j)[D + d];
                };
                if (row_count_dependent && count > 3) {
                    for (std::uint32_t j = keys; j-- > 0;) acc(j);  // a wide pass reduces in another order
                } else {
                    for (std::uint32_t j = 0; j < keys; ++j) acc(j);
                }
                for (std::uint32_t d = 0; d < D; ++d) {
                    s[d] = 0.9f * s[d] + 0.1f * q[d];
                    next[r][d] = q[d] + 0.5f * out[d] / den + s[d];
                }
                std::memcpy(&stash[v][i * D], s.data(), D * 4);
            }
            h = std::move(next);
            after(v);
        }
        ids.assign(count, 0);
        for (std::uint32_t r = 0; r < count; ++r) {
            float sum = 0.0f;
            for (std::uint32_t d = 0; d < D; ++d) sum += std::fabs(h[r][d]) * static_cast<float>(d + 1);
            ids[r] = static_cast<std::uint32_t>(std::floor(sum * 1000.0f)) % VOCAB;
        }
    }
    std::vector<std::byte> state_after(std::uint32_t row) const {
        std::vector<std::byte> out(static_cast<std::size_t>(VISITS) * STATE_BYTES);
        for (std::uint32_t v = 0; v < VISITS; ++v) std::memcpy(out.data() + v * STATE_BYTES, &stash[v][row * D], STATE_BYTES);
        return out;
    }
    void keep(std::uint32_t kept) {
        for (std::uint32_t v = 0; v < VISITS; ++v) {
            cache[v].insert(cache[v].end(), win[v].begin(), win[v].begin() + kept * 2 * D);
            if (!adopted.empty()) std::memcpy(state[v].data(), adopted.data() + v * D, STATE_BYTES);
            else std::memcpy(state[v].data(), &stash[v][(kept - 1) * D], STATE_BYTES);
        }
        ctx += kept;
        adopted.clear();
    }
};

// One-node verify: all rows, greedy acceptance.
std::uint32_t one_node(Toy& t, const std::vector<std::uint32_t>& tokens, std::vector<std::uint32_t>& ids) {
    t.forward(tokens, 0, static_cast<std::uint32_t>(tokens.size()), [](std::uint32_t, std::vector<float>&) {},
              [](std::uint32_t) {});
    std::uint32_t k = static_cast<std::uint32_t>(tokens.size());
    for (std::uint32_t i = 1; i < tokens.size(); ++i)
        if (tokens[i] != t.ids[i - 1]) {
            k = i;
            break;
        }
    ids.assign(t.ids.begin(), t.ids.begin() + k);
    t.keep(k);
    return k;
}

// Drafts accepted through row `accept` (drafts 1..accept match), then one miss (if inside the window).
std::vector<std::uint32_t> make_window(const Toy& base, std::uint32_t last, std::uint32_t M, std::uint32_t accept,
                                       std::uint32_t salt) {
    std::vector<std::uint32_t> tok(M);
    tok[0] = last;
    for (std::uint32_t i = 1; i < M; ++i) tok[i] = (salt * 7U + i * 13U) % VOCAB;
    for (std::uint32_t i = 1; i < M; ++i) {
        Toy probe = base;
        probe.forward(tok, 0, M, [](std::uint32_t, std::vector<float>&) {}, [](std::uint32_t) {});
        tok[i] = i <= accept ? probe.ids[i - 1] : (probe.ids[i - 1] + 1U) % VOCAB;
    }
    return tok;
}

bool same(const Toy& a, const Toy& b) {
    if (a.ctx != b.ctx) return false;
    for (std::uint32_t v = 0; v < VISITS; ++v) {
        if (a.cache[v].size() != b.cache[v].size()) return false;
        if (std::memcmp(a.cache[v].data(), b.cache[v].data(), a.cache[v].size() * 4) != 0) return false;
        if (std::memcmp(a.state[v].data(), b.state[v].data(), STATE_BYTES) != 0) return false;
    }
    return true;
}

struct SplitRun {
    RowSplitResult lead, follow;
};

SplitRun split_round(Toy& lead, Toy& follow, QueueTransport& tl, QueueTransport& tf, const RowSplitGeometry& g,
                     std::uint64_t round, const std::vector<std::uint32_t>& tokens, std::uint32_t m) {
    RowSplitLeadHooks lh;
    lh.forward = [&](const RowSplitRound& r, const auto& publish) {
        lead.forward(r.tokens, 0, r.lead_rows, [](std::uint32_t, std::vector<float>&) {}, [&](std::uint32_t v) {
            publish(v, std::as_bytes(std::span(lead.win[v]).first(r.lead_rows * 2 * D)),
                    std::as_bytes(std::span(lead.stash[v]).subspan((r.lead_rows - 1) * D, D)));
        });
    };
    lh.targets = [&] { return lead.ids; };
    lh.state_after = [&](std::uint32_t row) { return lead.state_after(row); };
    lh.import_rows = [&](std::uint32_t v, std::uint32_t first, std::uint32_t rows, std::span<const std::byte> b) {
        require(b.size() == static_cast<std::size_t>(rows) * ROW_BYTES, "import size");
        std::memcpy(&lead.win[v][first * 2 * D], b.data(), b.size());
    };
    lh.adopt_state = [&](std::span<const std::byte> b) {
        lead.adopted.resize(VISITS * D);
        std::memcpy(lead.adopted.data(), b.data(), b.size());
    };
    lh.keep_rows = [&](std::uint32_t k) { lead.keep(k); };

    RowSplitFollowHooks fh;
    fh.forward = [&](const RowSplitRound& r, const auto& fetch) {
        const auto M = static_cast<std::uint32_t>(r.tokens.size());
        follow.forward(r.tokens, r.lead_rows, M - r.lead_rows,
                       [&](std::uint32_t v, std::vector<float>& s_start) {
                           const auto view = fetch(v);
                           std::memcpy(follow.win[v].data(), view.rows.data(), view.rows.size());
                           std::memcpy(s_start.data(), view.state.data(), view.state.size());
                       },
                       [](std::uint32_t) {});
    };
    fh.targets = [&] { return follow.ids; };
    fh.state_after = [&](std::uint32_t row) { return follow.state_after(row); };
    fh.export_rows = [&](std::uint32_t v, std::uint32_t first, std::uint32_t rows) {
        const auto s = std::as_bytes(std::span(follow.win[v]).subspan(first * 2 * D, rows * 2 * D));
        return std::vector<std::byte>(s.begin(), s.end());
    };
    fh.adopt_state = [&](std::span<const std::byte> b) {
        follow.adopted.resize(VISITS * D);
        std::memcpy(follow.adopted.data(), b.data(), b.size());
    };
    fh.keep_rows = [&](std::uint32_t k) { follow.keep(k); };

    SplitRun out;
    std::exception_ptr lead_error;
    RowSplitRound r{round, m, tokens};
    std::thread th([&] {
        try {
            out.lead = row_split_lead_round(tl, g, r, lh);
        } catch (...) {
            lead_error = std::current_exception();
            tl.abort("lead failed");
        }
    });
    std::exception_ptr follow_error;
    try {
        out.follow = row_split_follow_round(tf, g, round, fh);
    } catch (...) {
        follow_error = std::current_exception();
        tf.abort("follow failed");
    }
    th.join();
    if (lead_error) std::rethrow_exception(lead_error);
    if (follow_error) std::rethrow_exception(follow_error);
    return out;
}

// Every m, every acceptance length, several rounds: ids and both ranks' state equal one node's, bit for bit.
std::size_t test_exact_against_one_node(bool row_count_dependent) {
    const auto g = geometry();
    std::size_t mismatches = 0, cases = 0;
    for (std::uint32_t M = 2; M <= MAXR; M += 3) {
        for (std::uint32_t m = 1; m < M; ++m) {
            for (std::uint32_t accept = 0; accept < M; ++accept) {
                auto wire = std::make_shared<Wire>();
                QueueTransport tl(wire, 0), tf(wire, 1);
                Toy ref, lead, follow;
                ref.row_count_dependent = lead.row_count_dependent = follow.row_count_dependent = row_count_dependent;
                std::uint32_t last = 3;
                for (std::uint64_t round = 0; round < 3; ++round) {
                    const auto tokens = make_window(ref, last, M, (accept + static_cast<std::uint32_t>(round)) % M,
                                                    static_cast<std::uint32_t>(round + M + m));
                    std::vector<std::uint32_t> ref_ids;
                    one_node(ref, tokens, ref_ids);
                    const auto sent_before = tl.messages_sent();
                    const auto run = split_round(lead, follow, tl, tf, g, round, tokens, m);
                    require(tl.messages_sent() - sent_before == 4L + static_cast<long>(VISITS),
                            "lead sends one message per visit plus open and verdict");
                    ++cases;
                    const bool ok = run.lead.ids == ref_ids && run.follow.ids == ref_ids && run.lead.kept == run.follow.kept &&
                                    same(ref, lead) && same(ref, follow);
                    if (!ok) ++mismatches;
                    if (!row_count_dependent) {
                        require(ok, "row split differs from the one-node verify");
                        require(run.lead.follow_owned_last == (run.lead.kept > m), "owner of the last kept row");
                    }
                    last = ref_ids.back();
                    if (!same(ref, lead) || !same(ref, follow)) {  // resync after a counter-example mismatch
                        lead = ref;
                        follow = ref;
                    }
                }
            }
        }
    }
    std::printf("row split %s pass: %zu rounds, %zu differ from one node\n",
                row_count_dependent ? "row-count dependent" : "row-invariant", cases, mismatches);
    return mismatches;
}

RowSplitChainHooks chain_hooks(Toy& toy) {
    RowSplitChainHooks h;
    h.forward = [&](const RowSplitChainWindow& window, std::uint32_t first, std::uint32_t end, const auto& fetch,
                    const auto& publish) {
        toy.forward(window.tokens, first, end - first, [&](std::uint32_t v, std::vector<float>& start) {
            const auto view = fetch(v);
            require(view.rows.size() == first * ROW_BYTES, "chain prefix row count");
            require(view.state.size() == (first == 0U ? 0U : STATE_BYTES), "chain boundary state size");
            if (first != 0U) {
                std::memcpy(toy.win[v].data(), view.rows.data(), view.rows.size());
                std::memcpy(start.data(), view.state.data(), view.state.size());
            }
        }, [&](std::uint32_t v) {
            publish(v, std::as_bytes(std::span(toy.win[v]).subspan(first * 2 * D, (end - first) * 2 * D)),
                    std::as_bytes(std::span(toy.stash[v]).subspan((end - 1) * D, D)));
        });
    };
    h.targets = [&] { return toy.ids; };
    h.state_after = [&](std::uint32_t row) { return toy.state_after(row); };
    h.import_rows = [&](std::uint32_t v, std::uint32_t first, std::uint32_t rows, std::span<const std::byte> bytes) {
        require(bytes.size() == rows * ROW_BYTES, "chain commit row count");
        std::memcpy(&toy.win[v][first * 2 * D], bytes.data(), bytes.size());
    };
    h.export_rows = [&](std::uint32_t v, std::uint32_t first, std::uint32_t rows) {
        const auto bytes = std::as_bytes(std::span(toy.win[v]).subspan(first * 2 * D, rows * 2 * D));
        return std::vector<std::byte>(bytes.begin(), bytes.end());
    };
    h.adopt_state = [&](std::span<const std::byte> bytes) {
        require(bytes.size() == VISITS * STATE_BYTES, "chain commit state size");
        toy.adopted.resize(VISITS * D);
        std::memcpy(toy.adopted.data(), bytes.data(), bytes.size());
    };
    h.keep_rows = [&](std::uint32_t kept) { toy.keep(kept); };
    return h;
}

class ChainLoopback {
public:
    explicit ChainLoopback(std::uint32_t world) : ranks(world), toys(world) {
        for (std::uint32_t j = 0; j + 1U < world; ++j) {
            auto wire = std::make_shared<Wire>();
            wire->blocking_send = true;
            downstream.push_back(std::make_unique<QueueTransport>(wire, 0));
            upstream.push_back(std::make_unique<QueueTransport>(wire, 1));
            ranks[j].next = downstream.back().get();
            ranks[j + 1U].previous = upstream.back().get();
        }
        for (std::uint32_t j = 0; j < world; ++j) {
            ranks[j].rank = j;
            ranks[j].world = world;
        }
    }

    std::vector<RowSplitChainResult> run(const RowSplitChainWindow& window, std::uint64_t round) {
        const auto g = geometry();
        std::vector<RowSplitChainResult> results(ranks.size());
        std::vector<std::exception_ptr> errors(ranks.size());
        std::vector<std::jthread> threads;
        for (std::size_t j = 0; j < ranks.size(); ++j) {
            threads.emplace_back([&, j] {
                const auto& rank = ranks[j];
                try {
                    results[j] = row_split_chain_round(rank, g, round, chain_hooks(toys[j]), j == 0 ? &window : nullptr);
                } catch (...) {
                    errors[j] = std::current_exception();
                    if (rank.previous) rank.previous->abort("chain rank failed");
                    if (rank.next) rank.next->abort("chain rank failed");
                }
            });
        }
        for (auto& thread : threads) thread.join();
        // A post-abort failure can reach the lead before the originating rank's error.
        for (const auto& error : errors) {
            if (!error) continue;
            try {
                std::rethrow_exception(error);
            } catch (const std::runtime_error& e) {
                if (std::string(e.what()) != "link aborted") throw;
            }
        }
        for (const auto& error : errors) if (error) std::rethrow_exception(error);
        return results;
    }

    std::vector<RowSplitChain> ranks;
    std::vector<Toy> toys;
    std::vector<std::unique_ptr<QueueTransport>> downstream, upstream;
};

std::size_t check_chain_cuts(const std::vector<std::uint32_t>& cuts) {
    const auto M = cuts.back();
    const auto world = static_cast<std::uint32_t>(cuts.size() - 1U);
    std::size_t cases = 0;
    for (std::uint32_t accept = 0; accept < M; ++accept) {
        ChainLoopback chain(world);
        Toy ref;
        std::uint32_t last = 3;
        for (std::uint64_t round = 0; round < 3; ++round) {
            const auto accepted = (accept + static_cast<std::uint32_t>(round)) % M;
            const RowSplitChainWindow window{cuts, make_window(ref, last, M, accepted, accept + M)};
            std::vector<std::uint32_t> ids;
            const auto kept = one_node(ref, window.tokens, ids);
            require(kept == accepted + 1U, "constructed window acceptance length");
            const auto result = chain.run(window, round);
            for (std::uint32_t j = 0; j < world; ++j) {
                require(result[j].kept == kept && result[j].ids == ids, "chain kept IDs differ from one node");
                require(same(chain.toys[j], ref), "chain cache or recurrent state differs from one node");
            }
            last = ids.back();
            ++cases;
        }
    }
    return cases;
}

void test_chain_exact() {
    std::size_t cases = 0;
    for (std::uint32_t M = 3; M <= MAXR; ++M)
        for (std::uint32_t first = 1; first + 1 < M; ++first)
            for (std::uint32_t second = first + 1; second < M; ++second)
                cases += check_chain_cuts({0, first, second, M});
    std::printf("row split chain: %zu three-rank rounds, %zu four-rank rounds bit-exact\n",
                cases, check_chain_cuts({0, 1, 3, 4, MAXR}));
}

void test_chain_wire_checks() {
    const RowSplitChainWindow window{{0, 1, 3, 6}, make_window(Toy{}, 3, 6, 5, 1)};
    ChainLoopback chain(3);
    chain.downstream[1]->corrupt_send = 3;  // open header/body, then visit header/body
    bool corrupt = false;
    try {
        (void)chain.run(window, 0);
    } catch (const std::runtime_error& e) {
        corrupt = std::string(e.what()).find("checksum") != std::string::npos;
    }
    require(corrupt, "chain detects corruption on the second link");

    ChainLoopback invalid(3);
    auto empty_rank = window;
    empty_rank.cuts[1] = 0;
    bool threw = false;
    try {
        (void)invalid.run(empty_rank, 0);
    } catch (const std::invalid_argument&) {
        threw = true;
    }
    require(threw, "chain rejects an empty range");
}

void test_choice() {
    // Budget shape of a 48-visit MoE verify: 1 row 35.2 ms, 4 rows 64.4, 8 rows 128.8; link 34 us + 3.5 GB/s.
    std::vector<double> ms(9, 0.0);
    ms[1] = 35.2;
    ms[4] = 64.4;
    ms[8] = 128.8;
    RowSplitInputs in;
    in.verify_ms = ms;
    in.geometry.max_rows = 8;
    in.geometry.visits.assign(48, RowSplitVisit{4096, 0});
    in.link = strix::dist::LinkCost{34.0, 1.0 / 3500.0, 5.0};
    in.publish_us = 10.0;
    in.rows = 8;
    in.traits = {true, true, true};
    const auto c = choose_row_split(in);
    std::printf("row split choice: local %.1f ms, split %.1f ms at m=%u (%s)\n", c.local_ms, c.split_ms, c.lead_rows,
                row_split_tier_name(c.tier));
    require(c.split && c.tier == RowSplitTier::exact, "split chosen as exact");
    require(c.lead_rows == 4, "balanced lead share for a linear cost");
    require(c.split_ms > 64.4 && c.split_ms < 70.0, "split round near the 4-row verify plus exposed hops");

    auto refused = in;
    refused.traits.keys_invariant = false;
    const auto r = choose_row_split(refused);
    require(!r.split && r.tier == RowSplitTier::refused, "no invariance and no lossy profile: refused");
    refused.lossy_allowed = true;
    const auto f = choose_row_split(refused);
    require(f.split && f.tier == RowSplitTier::fast, "no invariance under FAST: fast lever");

    // Weight-bound verify (rows nearly free): the split saves nothing.
    std::vector<double> flat(9, 0.0);
    flat[1] = 30.0;
    flat[8] = 30.5;
    auto weight_bound = in;
    weight_bound.verify_ms = flat;
    require(!choose_row_split(weight_bound).split, "flat verify cost keeps one node");

    bool threw = false;
    try {
        std::vector<double> holes(9, 0.0);
        holes[8] = 100.0;  // nothing measured below 8
        auto bad = in;
        bad.verify_ms = holes;
        (void)choose_row_split(bad);
    } catch (const std::invalid_argument&) {
        threw = true;
    }
    require(threw, "unmeasured row counts are not extrapolated");

    require(row_split_regime(Load{.prompt = 0, .chunks = 0, .queued = 0, .active_decodes = 1, .peer_idle = true}),
            "one request on an idle pair");
    require(!row_split_regime(Load{.prompt = 0, .chunks = 0, .queued = 1, .active_decodes = 1, .peer_idle = true}),
            "queued work goes to replicas");
    const auto u = uniform_row_split_geometry(48, 1, 8, 128, 2, 0, 8);
    require(u.visits.size() == 48 && u.visits[0].row_bytes == 4096, "uniform geometry");
}

void test_switch_default_off() { require(!row_split_switch(), "STRIX_PAIR_ROW_SPLIT is off unless set"); }

void test_wire_checks() {
    const auto g = geometry();
    // A corrupted visit packet body is refused by its checksum.
    {
        auto wire = std::make_shared<Wire>();
        QueueTransport tl(wire, 0), tf(wire, 1);
        tl.corrupt_send = 2;  // sends: open header, open body, complete visit 0
        Toy ref, lead, follow;
        const auto tokens = make_window(ref, 3, 6, 5, 1);
        bool threw = false;
        try {
            (void)split_round(lead, follow, tl, tf, g, 0, tokens, 3);
        } catch (const std::runtime_error& e) {
            threw = std::string(e.what()).find("checksum") != std::string::npos ||
                    std::string(e.what()).find("aborted") != std::string::npos;
        }
        require(threw, "corrupted visit packet detected");
    }
    // A geometry disagreement is refused at bind.
    {
        auto wire = std::make_shared<Wire>();
        QueueTransport ta(wire, 0), tb(wire, 1);
        auto other = g;
        other.visits[1].state_bytes = 0;
        bool a_threw = false, b_threw = false;
        std::thread th([&] {
            try {
                row_split_agree(ta, g);
            } catch (const std::runtime_error&) {
                a_threw = true;
            }
        });
        try {
            row_split_agree(tb, other);
        } catch (const std::runtime_error&) {
            b_threw = true;
        }
        th.join();
        require(a_threw && b_threw, "geometry mismatch refused on both ranks");
    }
}
}  // namespace

int main() {
    try {
        require(test_exact_against_one_node(false) == 0, "row-invariant split is bit-exact");
        require(test_exact_against_one_node(true) > 0, "a row-count dependent pass must show a difference");
        test_choice();
        test_switch_default_off();
        test_wire_checks();
        test_chain_exact();
        test_chain_wire_checks();
    } catch (const std::exception& e) {
        std::fprintf(stderr, "FAIL: %s\n", e.what());
        return 1;
    }
    std::puts("pair row split tests: ok");
    return 0;
}
