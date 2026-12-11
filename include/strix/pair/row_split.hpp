#pragma once
// Causal row split of one verify window over a pair that holds the WHOLE model on both nodes (host only, model- and
// vendor-agnostic; shared by every engine's pair route).
//
// A verify window of M rows (row 0 = the last committed token, rows 1..M-1 = drafts) is split by position: the lead
// rank runs rows [0, m), the follow rank rows [m, M). Causality makes the dependency one-way: the follow rank's rows
// attend to the lead's rows (and, on recurrent layers, start from the lead's state after row m-1), the lead needs
// nothing from the follow. So per visit (one step of the engine's layer walk: a layer, a layer group, or a block of
// the descriptor) the lead publishes the K/V rows it has just written for [0, m) plus the boundary recurrent state
// and moves on; the follow imports them before its own visit and runs one visit behind. No round trip per visit.
// At the end of the window both ranks commit the same accepted prefix:
//   - the lead sends its verdict: its target ids for rows [0, m) and whether every draft up to row m matched; when a
//     draft was rejected inside the lead's range the kept rows all belong to the lead, and the verdict also carries
//     the recurrent state after the last kept row (the follow already holds those K/V rows);
//   - the follow answers with one commit message: the kept row count, its target ids for kept rows >= m, and, when
//     it owns the last kept row, the K/V rows [m, kept) of every visit plus the recurrent state after the last kept
//     row. After it both ranks hold the same rows, bit for bit (they are copied, never recomputed).
// Acceptance is greedy (draft i is kept while it equals the target id of row i-1), so the emitted ids are exactly
// those of a one-node verify of the same window when the per-row results are the same.
// For three or more ranks, the same dependency runs along a line. Each rank imports the earlier ranks' K/V
// and the immediately preceding rank's boundary state, then appends its own K/V and updates that boundary.
// Rank j runs j visits behind rank 0 in the pipeline. The verdict travels to the end of the line, and the
// commit travels back, with each link carrying the kept K/V suffix its upstream rank still needs.
//
// Tier. A row's result on the follow rank comes from a pass of M-m rows whose keys [0, m) were imported, instead of a
// pass of M rows that wrote them itself; on the lead from a pass of m rows. The ids and bits equal one node's only if
//   rows_invariant  : a row's output depends neither on the other rows of its pass nor on the row count (no row-count
//                     dependent kernel, tiling, split-K or split-KV choice), and
//   keys_invariant  : attention reduces a row's keys in the same order whether a key was written by this pass or was
//                     already in the cache (imported rows are cache rows to the follow), and
//   state_invariant : a recurrent layer started from the imported state after row m-1 gives the same bits as running
//                     through row m-1 itself (no chunked scan whose chunk boundaries move with the split).
// The binder states the three in RowSplitTraits (proved by its device cell, never assumed). All three: EXACT. Any one
// missing: the split is a FAST lever (same model, rounding may differ) and is refused unless the FAST/TURBO profile
// allows it. The switch STRIX_PAIR_ROW_SPLIT (default off) gates it on top of the measured choice.
//
// When to use it. Two requests on a pair are cheaper as two replicas (strix/serve/replica_router.hpp): each node
// reads its own weights for its own rows. The split is for ONE request on an idle pair (or an odd lane out), where a
// verify of M rows costs about twice M/2 rows on one node because the MoE and per-row work grow with rows.
// choose_row_split decides from the binder's measured verify cost per row count and the measured link.
//
// Transport: blocking ordered send / receive (dist::Transport); the follow's receives match the lead's sends one by
// one, so no extra buffering is needed beyond one visit packet in flight. Every payload carries a CRC32C (SeamCrc).
// Failure: any wire or check error throws; the binder tears the pair session down, as for every pair wire error.

#include "strix/dist/link_cost.hpp"
#include "strix/dist/transport.hpp"
#include "strix/env_flags.hpp"
#include "strix/pair/pipe.hpp"
#include "strix/pair/regime.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <functional>
#include <limits>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

namespace strix::pair {

// ---------------------------------------------------------------------------------------------------------------
// Geometry: what one visit moves per row. Filled by the binder from its model description (per visit: the K/V
// bytes one row adds to the cache, and the recurrent / convolution state bytes of that visit, 0 for attention).
struct RowSplitVisit {
    std::uint32_t row_bytes = 0;    // K/V bytes per row written by this visit (all its layers)
    std::uint32_t state_bytes = 0;  // recurrent + convolution state of this visit after one row
};

struct RowSplitGeometry {
    std::vector<RowSplitVisit> visits;
    std::uint32_t max_rows = 0;  // largest verify window M

    [[nodiscard]] std::uint64_t state_bytes() const {
        std::uint64_t sum = 0;
        for (const auto& v : visits) sum += v.state_bytes;
        return sum;
    }
    [[nodiscard]] std::uint64_t row_bytes() const {
        std::uint64_t sum = 0;
        for (const auto& v : visits) sum += v.row_bytes;
        return sum;
    }
    [[nodiscard]] bool valid() const { return !visits.empty() && max_rows >= 2U && row_bytes() > 0U; }
    // FNV-1a over the fields, so both ranks can agree on one value.
    [[nodiscard]] std::uint64_t fingerprint() const {
        std::uint64_t h = 1469598103934665603ULL;
        const auto mix = [&](std::uint64_t x) {
            for (int i = 0; i < 8; ++i) {
                h ^= (x >> (8 * i)) & 0xffU;
                h *= 1099511628211ULL;
            }
        };
        mix(visits.size());
        mix(max_rows);
        for (const auto& v : visits) {
            mix(v.row_bytes);
            mix(v.state_bytes);
        }
        return h;
    }
};

// Uniform helper for descriptor-driven binders: `layers` attention layers with kv_heads x head_dim keys and values of
// `elem_bytes` each, grouped `layers_per_visit` per visit, plus `recurrent_state_bytes` per visit.
[[nodiscard]] inline RowSplitGeometry uniform_row_split_geometry(std::uint32_t layers, std::uint32_t layers_per_visit,
                                                                 std::uint32_t kv_heads, std::uint32_t head_dim,
                                                                 std::uint32_t elem_bytes, std::uint32_t recurrent_state_bytes,
                                                                 std::uint32_t max_rows) {
    if (layers == 0U || layers_per_visit == 0U || layers % layers_per_visit != 0U)
        throw std::invalid_argument("row split: layers must be a positive multiple of layers per visit");
    const std::uint64_t per_layer = 2ULL * kv_heads * head_dim * elem_bytes;
    const std::uint64_t per_visit = per_layer * layers_per_visit;
    if (per_visit > std::numeric_limits<std::uint32_t>::max()) throw std::invalid_argument("row split: visit row too large");
    RowSplitGeometry g;
    g.max_rows = max_rows;
    g.visits.assign(layers / layers_per_visit, RowSplitVisit{static_cast<std::uint32_t>(per_visit), recurrent_state_bytes});
    return g;
}

// ---------------------------------------------------------------------------------------------------------------
// Tier and switch.
struct RowSplitTraits {
    bool rows_invariant = false;
    bool keys_invariant = false;
    bool state_invariant = false;
    [[nodiscard]] bool exact() const { return rows_invariant && keys_invariant && state_invariant; }
};

enum class RowSplitTier : std::uint8_t { refused, exact, fast };

[[nodiscard]] inline const char* row_split_tier_name(RowSplitTier t) {
    switch (t) {
    case RowSplitTier::refused: return "refused";
    case RowSplitTier::exact: return "exact";
    case RowSplitTier::fast: return "fast";
    }
    return "?";
}

// lossy_allowed: the request runs under a FAST or TURBO profile.
[[nodiscard]] inline RowSplitTier row_split_tier(const RowSplitTraits& traits, bool lossy_allowed) {
    if (traits.exact()) return RowSplitTier::exact;
    return lossy_allowed ? RowSplitTier::fast : RowSplitTier::refused;
}

[[nodiscard]] inline bool row_split_switch() { return envcfg::flag("STRIX_PAIR_ROW_SPLIT", false); }

namespace row_split_wire {
using Header = std::array<std::uint64_t, 8>;
inline constexpr std::size_t header_bytes = sizeof(Header);

[[nodiscard]] inline std::uint64_t visit_body_bytes(const RowSplitVisit& visit, std::uint32_t rows) {
    return static_cast<std::uint64_t>(rows) * visit.row_bytes + visit.state_bytes;
}

[[nodiscard]] inline std::size_t visit_packet_capacity(const RowSplitGeometry& g, std::uint32_t rows) {
    std::uint64_t largest = 0;
    for (const auto& v : g.visits) largest = std::max(largest, visit_body_bytes(v, rows));
    if (largest > std::numeric_limits<std::size_t>::max() - header_bytes)
        throw std::length_error("row split: visit packet exceeds addressable size");
    return static_cast<std::size_t>(largest) + header_bytes;
}
}  // namespace row_split_wire

// ---------------------------------------------------------------------------------------------------------------
// Measured choice.
//
// verify_ms[r] = measured one-node verify of r rows (index 0 unused; missing entries <= 0 are interpolated linearly
// between measured neighbours, never extrapolated). publish_us = the lead's cost to publish one visit packet (the
// device-to-host copy of its new rows; measured, it runs on the lead's critical path). The split round is a two-stage
// flow over the visits: the follow starts visit v when its own visit v-1 is done and the lead's packet v has
// arrived. Per-visit cost is the pass cost spread evenly over the visits. The lead waits for each send to hand off
// the packet. One verdict and one commit follow, each with a header and an optional body.
struct RowSplitInputs {
    std::span<const double> verify_ms;
    RowSplitGeometry geometry;
    dist::LinkCost link;
    double publish_us = 0.0;
    std::uint32_t rows = 0;  // M of this window
    RowSplitTraits traits;
    bool lossy_allowed = false;
    std::uint32_t expected_kept = 0;  // expected kept rows (for the commit size); 0 = price the worst case (all rows)
};

struct RowSplitChoice {
    bool split = false;
    std::uint32_t lead_rows = 0;       // m
    double local_ms = 0.0;             // one node, M rows
    double split_ms = std::numeric_limits<double>::infinity();
    RowSplitTier tier = RowSplitTier::refused;
    std::vector<double> split_ms_by_m;  // index m (0 and M unused = +inf)
};

[[nodiscard]] inline double row_split_measured_ms(std::span<const double> verify_ms, std::uint32_t rows) {
    if (rows == 0U) return 0.0;
    if (rows >= verify_ms.size()) throw std::invalid_argument("row split: no verify cost at this row count");
    if (std::isfinite(verify_ms[rows]) && verify_ms[rows] > 0.0) return verify_ms[rows];
    std::uint32_t lo = rows, hi = rows;
    while (lo > 0U && !(std::isfinite(verify_ms[lo]) && verify_ms[lo] > 0.0)) --lo;
    while (hi < verify_ms.size() && !(std::isfinite(verify_ms[hi]) && verify_ms[hi] > 0.0)) ++hi;
    if (lo == 0U || hi >= verify_ms.size())
        throw std::invalid_argument("row split: verify cost must be measured on both sides of every row count used");
    const double t = static_cast<double>(rows - lo) / static_cast<double>(hi - lo);
    return verify_ms[lo] + t * (verify_ms[hi] - verify_ms[lo]);
}

// Predicted ms of one split round with m lead rows (without the drafter, which is the same on both shapes).
[[nodiscard]] inline double row_split_round_ms(const RowSplitInputs& in, std::uint32_t m) {
    const auto& g = in.geometry;
    const std::uint32_t M = in.rows;
    const auto visits = static_cast<double>(g.visits.size());
    const double a = row_split_measured_ms(in.verify_ms, m) / visits;
    const double b = row_split_measured_ms(in.verify_ms, M - m) / visits;
    const double header = in.link.exchange_us(row_split_wire::header_bytes) / 1000.0;
    double lead_done = header + in.link.exchange_us(4ULL * M) / 1000.0;
    double follow_done = lead_done;
    for (const auto& v : g.visits) {
        const auto bytes = row_split_wire::visit_body_bytes(v, m) + row_split_wire::header_bytes;
        lead_done += a + in.publish_us / 1000.0 + in.link.exchange_us(bytes) / 1000.0;
        follow_done = std::max(follow_done, lead_done) + b;
    }
    // Verdict (lead ids, worst case with state) overlaps the follow's tail; the commit is exposed on both.
    const double verdict = lead_done + header + in.link.exchange_us(4ULL * m + g.state_bytes()) / 1000.0;
    const std::uint32_t kept = in.expected_kept == 0U ? M : std::clamp(in.expected_kept, 1U, M);
    const std::uint64_t moved = kept > m ? static_cast<std::uint64_t>(kept - m) * (g.row_bytes() + 4U) + g.state_bytes() : 0U;
    return std::max(verdict, follow_done) + header + (moved != 0U ? in.link.exchange_us(moved) / 1000.0 : 0.0);
}

// Picks m and whether to split. The split replaces the one-node verify only when it saves more than one measured
// exchange (latency + tail), as the other pair shape choices do, and only when the tier allows it.
[[nodiscard]] inline RowSplitChoice choose_row_split(const RowSplitInputs& in) {
    if (!in.geometry.valid() || !in.link.valid()) throw std::invalid_argument("row split: geometry and link must be valid");
    if (in.rows < 2U || in.rows > in.geometry.max_rows) throw std::invalid_argument("row split: rows outside [2, max_rows]");
    RowSplitChoice out;
    out.tier = row_split_tier(in.traits, in.lossy_allowed);
    out.local_ms = row_split_measured_ms(in.verify_ms, in.rows);
    out.split_ms_by_m.assign(in.rows + 1U, std::numeric_limits<double>::infinity());
    for (std::uint32_t m = 1; m < in.rows; ++m) {
        const double ms = row_split_round_ms(in, m);
        out.split_ms_by_m[m] = ms;
        if (ms < out.split_ms) {  // strict: ties keep the smaller lead share
            out.split_ms = ms;
            out.lead_rows = m;
        }
    }
    const double beat = out.local_ms - (in.link.latency_us + in.link.tail_us) / 1000.0;
    out.split = out.tier != RowSplitTier::refused && out.split_ms < beat;
    return out;
}

// Per-request placement (strix/pair/regime.hpp Load): the split is for a single request on an idle pair. Anything
// else runs as replicas (each node its own requests) or the existing modes.
[[nodiscard]] inline bool row_split_regime(const Load& load) {
    return load.peer_idle && load.queued == 0U && load.active_decodes <= 1U;
}

// ---------------------------------------------------------------------------------------------------------------
// Wire. A fixed header of u64 words and a body whose size both ranks derive from the protocol and the agreed geometry.
// The visit header and body are one transport message because the size is known before receiving.
// Header words: [0] magic, [1] kind, [2] round, then kind-specific, [7] body CRC32C.
namespace row_split_wire {
inline constexpr std::uint64_t magic = 0x5452'4c50'5352'0002ULL;
enum Kind : std::uint64_t {
    agree = 1, open = 2, visit = 3, verdict = 4, commit = 5,
    chain_open = 6, chain_visit = 7, chain_verdict = 8, chain_commit = 9,
};
inline constexpr std::size_t header_words = 8;
static_assert(std::tuple_size_v<Header> == header_words);

inline std::uint32_t crc(std::span<const std::byte> bytes) {
    SeamCrc c;
    c.update(bytes);
    return c.value();
}
inline void send(dist::Transport& t, Header h, std::span<const std::byte> body) {
    h[0] = magic;
    h[7] = crc(body);
    t.send(std::as_bytes(std::span(h)));
    if (!body.empty()) t.send(body);
}
inline void check_header(const Header& h, Kind kind, std::uint64_t round) {
    if (h[0] != magic) throw std::runtime_error("row split: bad magic");
    if (h[1] != kind) throw std::runtime_error("row split: unexpected message kind " + std::to_string(h[1]));
    if (h[2] != round) throw std::runtime_error("row split: round mismatch");
}
inline Header receive_header(dist::Transport& t, Kind kind, std::uint64_t round) {
    Header h{};
    t.receive(std::as_writable_bytes(std::span(h)));
    check_header(h, kind, round);
    return h;
}
inline std::vector<std::byte> receive_body(dist::Transport& t, const Header& h, std::uint64_t bytes) {
    std::vector<std::byte> body(bytes);
    if (bytes != 0U) t.receive(body);
    if (crc(body) != h[7]) throw std::runtime_error("row split: body checksum mismatch");
    return body;
}
template <class T>
std::span<const std::byte> bytes_of(const std::vector<T>& v) {
    return std::as_bytes(std::span(v));
}
}  // namespace row_split_wire

// Both ranks call this once per session; throws unless both hold the same geometry.
inline void row_split_agree(dist::Transport& t, const RowSplitGeometry& g) {
    if (!g.valid()) throw std::invalid_argument("row split: invalid geometry");
    std::array<std::uint64_t, 3> mine{row_split_wire::magic, g.fingerprint(), g.max_rows}, peer{};
    t.exchange(std::as_bytes(std::span(mine)), std::as_writable_bytes(std::span(peer)));
    if (peer != mine) throw std::runtime_error("row split: the ranks disagree on the split geometry");
}

// ---------------------------------------------------------------------------------------------------------------
// Round drivers. The engine adapts through the hooks; the drivers own the wire and the acceptance.
struct RowSplitRound {
    std::uint64_t round = 0;
    std::uint32_t lead_rows = 0;        // m, 1 <= m < M
    std::vector<std::uint32_t> tokens;  // M row tokens: [0] last committed, [1..] drafts (lead's copy; sent to the follow)
};

struct RowSplitResult {
    std::uint32_t kept = 0;             // rows whose K/V stay (k + 1)
    std::vector<std::uint32_t> ids;     // emitted ids t_0 .. t_k (kept ids)
    bool follow_owned_last = false;     // the last kept row was the follow's
};

// One visit's view of the lead's packet on the follow.
struct RowSplitVisitView {
    std::span<const std::byte> rows;   // lead_rows x row_bytes, row-major by position
    std::span<const std::byte> state;  // state after row m-1 (state_bytes)
};

struct RowSplitLeadHooks {
    // Run rows [0, count) of the window; after each visit v (in order) call publish(v, rows, state) with the K/V rows
    // this visit wrote (count x row_bytes) and the visit's state after row count-1.
    std::function<void(const RowSplitRound&,
                       const std::function<void(std::uint32_t, std::span<const std::byte>, std::span<const std::byte>)>&)>
        forward;
    std::function<std::vector<std::uint32_t>()> targets;                    // target ids of the lead's rows
    std::function<std::vector<std::byte>(std::uint32_t row)> state_after;  // whole state after window row `row`
    std::function<void(std::uint32_t visit, std::uint32_t first_row, std::uint32_t rows, std::span<const std::byte>)> import_rows;
    std::function<void(std::span<const std::byte>)> adopt_state;           // whole state (all visits)
    std::function<void(std::uint32_t kept)> keep_rows;                      // commit the first `kept` window rows
};

struct RowSplitFollowHooks {
    // Run rows [m, M); before visit v call fetch(v) (in order) and import its rows at window positions [0, m).
    std::function<void(const RowSplitRound&, const std::function<RowSplitVisitView(std::uint32_t)>&)> forward;
    std::function<std::vector<std::uint32_t>()> targets;  // target ids of the follow's rows (M - m)
    std::function<std::vector<std::byte>(std::uint32_t row)> state_after;
    std::function<std::vector<std::byte>(std::uint32_t visit, std::uint32_t first_row, std::uint32_t rows)> export_rows;
    std::function<void(std::span<const std::byte>)> adopt_state;
    std::function<void(std::uint32_t kept)> keep_rows;
};

namespace detail {
inline void check_round(const RowSplitGeometry& g, const RowSplitRound& r) {
    const auto M = r.tokens.size();
    if (M < 2U || M > g.max_rows || r.lead_rows == 0U || r.lead_rows >= M)
        throw std::invalid_argument("row split: need 1 <= lead rows < window rows <= max rows");
}
inline void check_state(const std::vector<std::byte>& s, const RowSplitGeometry& g) {
    if (s.size() != g.state_bytes()) throw std::runtime_error("row split: state size does not match the geometry");
}
}  // namespace detail

inline RowSplitResult row_split_lead_round(dist::Transport& t, const RowSplitGeometry& g, const RowSplitRound& r,
                                           const RowSplitLeadHooks& h) {
    namespace w = row_split_wire;
    detail::check_round(g, r);
    const std::uint32_t M = static_cast<std::uint32_t>(r.tokens.size()), m = r.lead_rows;
    w::send(t, {0, w::open, r.round, M, m, g.fingerprint(), 0, 0}, w::bytes_of(r.tokens));
    std::uint32_t next_visit = 0;
    std::vector<std::byte> packet(w::visit_packet_capacity(g, m));
    h.forward(r, [&](std::uint32_t v, std::span<const std::byte> rows, std::span<const std::byte> state) {
        if (v != next_visit || v >= g.visits.size()) throw std::logic_error("row split: lead published out of order");
        const auto& gv = g.visits[v];
        if (rows.size() != static_cast<std::size_t>(m) * gv.row_bytes || state.size() != gv.state_bytes)
            throw std::logic_error("row split: lead visit bytes do not match the geometry");
        auto frame = std::span(packet).first(w::header_bytes + rows.size() + state.size());
        auto body = frame.subspan(w::header_bytes);
        const auto state_begin = std::copy(rows.begin(), rows.end(), body.begin());
        std::copy(state.begin(), state.end(), state_begin);
        const w::Header header{w::magic, w::visit, r.round, v, m, body.size(), 0, w::crc(body)};
        std::memcpy(frame.data(), header.data(), w::header_bytes);
        t.send(frame);
        ++next_visit;
    });
    if (next_visit != g.visits.size()) throw std::logic_error("row split: lead did not publish every visit");
    const auto ids = h.targets();
    if (ids.size() != m) throw std::logic_error("row split: lead target count");
    std::uint32_t kept = m;  // provisional
    bool all = true;
    for (std::uint32_t i = 1; i <= m; ++i)
        if (r.tokens[i] != ids[i - 1]) {
            kept = i;  // drafts 1..i-1 kept: rows 0..i-1
            all = false;
            break;
        }
    const auto id_bytes = w::bytes_of(ids);
    std::vector<std::byte> body(id_bytes.begin(), id_bytes.end());
    if (!all) {
        const auto st = h.state_after(kept - 1U);
        detail::check_state(st, g);
        body.insert(body.end(), st.begin(), st.end());
    }
    w::send(t, {0, w::verdict, r.round, all ? 1U : 0U, kept, body.size(), 0, 0}, body);
    // Commit from the follow.
    const auto ch = w::receive_header(t, w::commit, r.round);
    const auto k = static_cast<std::uint32_t>(ch[3]);
    const bool follow_owned = ch[4] != 0U;
    if (follow_owned != all || (all ? (k <= m || k > M) : k != kept))
        throw std::runtime_error("row split: commit disagrees with the verdict");
    const auto body_in = w::receive_body(t, ch, ch[5]);
    RowSplitResult out;
    out.kept = k;
    out.follow_owned_last = follow_owned;
    out.ids.assign(ids.begin(), ids.begin() + std::min(k, m));
    if (follow_owned) {
        const std::uint32_t extra = k - m;
        std::uint64_t expect = 4ULL * extra + g.state_bytes();
        for (const auto& gv : g.visits) expect += static_cast<std::uint64_t>(extra) * gv.row_bytes;
        if (body_in.size() != expect) throw std::runtime_error("row split: commit body size");
        std::size_t at = 0;
        for (std::uint32_t i = 0; i < extra; ++i, at += 4) {
            std::uint32_t id = 0;
            std::memcpy(&id, body_in.data() + at, 4);
            out.ids.push_back(id);
        }
        for (std::uint32_t v = 0; v < g.visits.size(); ++v) {
            const std::size_t n = static_cast<std::size_t>(extra) * g.visits[v].row_bytes;
            h.import_rows(v, m, extra, std::span(body_in).subspan(at, n));
            at += n;
        }
        h.adopt_state(std::span(body_in).subspan(at, g.state_bytes()));
    } else if (!body_in.empty()) {
        throw std::runtime_error("row split: unexpected commit body");
    }
    h.keep_rows(k);
    return out;
}

inline RowSplitResult row_split_follow_round(dist::Transport& t, const RowSplitGeometry& g, std::uint64_t round,
                                             const RowSplitFollowHooks& h) {
    namespace w = row_split_wire;
    const auto oh = w::receive_header(t, w::open, round);
    if (oh[5] != g.fingerprint()) throw std::runtime_error("row split: geometry fingerprint mismatch");
    RowSplitRound r;
    r.round = round;
    const auto M = static_cast<std::uint32_t>(oh[3]);
    r.lead_rows = static_cast<std::uint32_t>(oh[4]);
    if (M > g.max_rows) throw std::runtime_error("row split: window larger than max rows");
    const auto tok = w::receive_body(t, oh, 4ULL * M);
    r.tokens.resize(M);
    std::memcpy(r.tokens.data(), tok.data(), tok.size());
    detail::check_round(g, r);
    const std::uint32_t m = r.lead_rows;
    std::uint32_t next_visit = 0;
    std::vector<std::byte> packet(w::visit_packet_capacity(g, m));
    h.forward(r, [&](std::uint32_t v) -> RowSplitVisitView {
        if (v != next_visit || v >= g.visits.size()) throw std::logic_error("row split: follow fetched out of order");
        const auto& gv = g.visits[v];
        const auto bytes = static_cast<std::size_t>(w::visit_body_bytes(gv, m));
        auto frame = std::span(packet).first(w::header_bytes + bytes);
        t.receive(frame);
        w::Header ph{};
        std::memcpy(ph.data(), frame.data(), w::header_bytes);
        w::check_header(ph, w::visit, round);
        if (ph[3] != v || ph[4] != m || ph[5] != bytes) throw std::runtime_error("row split: visit packet header");
        const auto body = std::span<const std::byte>(frame).subspan(w::header_bytes);
        if (w::crc(body) != ph[7]) throw std::runtime_error("row split: body checksum mismatch");
        ++next_visit;
        const auto row_bytes = static_cast<std::size_t>(m) * gv.row_bytes;
        return {body.first(row_bytes), body.subspan(row_bytes)};
    });
    if (next_visit != g.visits.size()) throw std::logic_error("row split: follow did not fetch every visit");
    const auto mine = h.targets();
    if (mine.size() != M - m) throw std::logic_error("row split: follow target count");
    const auto vh = w::receive_header(t, w::verdict, round);
    const bool all = vh[3] != 0U;
    const auto lead_kept = static_cast<std::uint32_t>(vh[4]);
    const std::uint64_t vbytes = 4ULL * m + (all ? 0U : g.state_bytes());
    if (vh[5] != vbytes) throw std::runtime_error("row split: verdict size");
    const auto vb = w::receive_body(t, vh, vbytes);
    std::vector<std::uint32_t> lead_ids(m);
    std::memcpy(lead_ids.data(), vb.data(), 4ULL * m);
    RowSplitResult out;
    std::vector<std::byte> body;
    if (!all) {
        if (lead_kept == 0U || lead_kept > m) throw std::runtime_error("row split: verdict kept rows");
        for (std::uint32_t i = 1; i < lead_kept; ++i)
            if (r.tokens[i] != lead_ids[i - 1]) throw std::runtime_error("row split: verdict acceptance does not match the lead ids");
        out.kept = lead_kept;
        out.ids.assign(lead_ids.begin(), lead_ids.begin() + lead_kept);
        h.adopt_state(std::span(vb).subspan(4ULL * m));
    } else {
        for (std::uint32_t i = 1; i <= m; ++i)
            if (r.tokens[i] != lead_ids[i - 1]) throw std::runtime_error("row split: verdict acceptance does not match the lead ids");
        std::uint32_t k = M;
        for (std::uint32_t i = m + 1; i < M; ++i)
            if (r.tokens[i] != mine[i - 1 - m]) {
                k = i;
                break;
            }
        out.kept = k;
        out.follow_owned_last = true;
        out.ids = lead_ids;
        out.ids.insert(out.ids.end(), mine.begin(), mine.begin() + (k - m));
        const std::uint32_t extra = k - m;
        const auto mine_bytes = w::bytes_of(mine).first(4ULL * extra);
        body.insert(body.end(), mine_bytes.begin(), mine_bytes.end());
        for (std::uint32_t v = 0; v < g.visits.size(); ++v) {
            const auto rows = h.export_rows(v, m, extra);
            if (rows.size() != static_cast<std::size_t>(extra) * g.visits[v].row_bytes)
                throw std::logic_error("row split: exported rows do not match the geometry");
            body.insert(body.end(), rows.begin(), rows.end());
        }
        const auto st = h.state_after(k - 1U);
        detail::check_state(st, g);
        body.insert(body.end(), st.begin(), st.end());
    }
    w::send(t, {0, w::commit, round, out.kept, all ? 1U : 0U, body.size(), 0, 0}, body);
    h.keep_rows(out.kept);
    return out;
}

// One ordered transport per neighbor. For a two-rank line, use the lead/follow drivers and their pair wire above.
struct RowSplitChain {
    std::uint32_t rank = 0;
    std::uint32_t world = 0;
    dist::Transport* previous = nullptr;
    dist::Transport* next = nullptr;
};

struct RowSplitChainWindow {
    std::vector<std::uint32_t> cuts;    // world + 1 increasing boundaries, from 0 to tokens.size()
    std::vector<std::uint32_t> tokens;  // last committed token, then drafts
};

struct RowSplitChainResult {
    std::uint32_t kept = 0;
    std::vector<std::uint32_t> ids;
};

struct RowSplitChainHooks {
    using Fetch = std::function<RowSplitVisitView(std::uint32_t)>;
    using Publish = std::function<void(std::uint32_t, std::span<const std::byte>, std::span<const std::byte>)>;
    // Run rows [first, end). At every visit, fetch the K/V at [0, first) and the state after first-1
    // (empty on rank 0), then publish the visit's own K/V and state after end-1. Fetch views last until publish.
    std::function<void(const RowSplitChainWindow&, std::uint32_t first, std::uint32_t end, const Fetch&, const Publish&)>
        forward;
    std::function<std::vector<std::uint32_t>()> targets;
    std::function<std::vector<std::byte>(std::uint32_t row)> state_after;
    std::function<void(std::uint32_t visit, std::uint32_t first, std::uint32_t rows, std::span<const std::byte>)> import_rows;
    // Export kept rows already present in the local window, including rows imported during commit.
    std::function<std::vector<std::byte>(std::uint32_t visit, std::uint32_t first, std::uint32_t rows)> export_rows;
    std::function<void(std::span<const std::byte>)> adopt_state;
    std::function<void(std::uint32_t kept)> keep_rows;
};

namespace detail {
inline void check_chain_window(const RowSplitChainWindow& window, const RowSplitChain& chain,
                               const RowSplitGeometry& g) {
    if (window.cuts.size() != std::uint64_t{chain.world} + 1U || window.tokens.size() > g.max_rows ||
        window.cuts.front() != 0U || window.cuts.back() != window.tokens.size())
        throw std::invalid_argument("row split: invalid chain window");
    for (std::size_t j = 1; j < window.cuts.size(); ++j)
        if (window.cuts[j] <= window.cuts[j - 1U]) throw std::invalid_argument("row split: chain cuts must increase");
}

inline std::vector<std::byte> receive_chain_body(dist::Transport& link, const row_split_wire::Header& header,
                                                 std::uint64_t bytes) {
    if (header[5] != bytes || header[6] != 0U || bytes > std::numeric_limits<std::size_t>::max())
        throw std::runtime_error("row split: chain payload size or reserved word");
    return row_split_wire::receive_body(link, header, bytes);
}
}  // namespace detail

// All ranks call in window order. Rank 0 supplies the window; every other rank receives it from its previous link.
// The binder uses the same tier admission as the pair and tears down the line on a wire or hook failure.
inline RowSplitChainResult row_split_chain_round(const RowSplitChain& chain, const RowSplitGeometry& g,
                                                  std::uint64_t round, const RowSplitChainHooks& h,
                                                  const RowSplitChainWindow* leader_window = nullptr) {
    namespace w = row_split_wire;
    if (chain.world < 3U || chain.world > g.max_rows || chain.rank >= chain.world ||
        (chain.previous != nullptr) != (chain.rank != 0U) ||
        (chain.next != nullptr) != (chain.rank + 1U < chain.world) ||
        (chain.previous != nullptr && chain.previous == chain.next) ||
        (leader_window != nullptr) != (chain.rank == 0U) || !g.valid() ||
        g.visits.size() > std::numeric_limits<std::uint32_t>::max())
        throw std::invalid_argument("row split: invalid chain or geometry");

    RowSplitChainWindow received;
    std::vector<std::byte> packet;
    const auto geometry_id = g.fingerprint();
    if (chain.previous) {
        const auto open = w::receive_header(*chain.previous, w::chain_open, round);
        const auto rows = open[3];
        const auto cuts = std::uint64_t{chain.world} + 1U;
        if (rows < chain.world || rows > g.max_rows || open[4] != geometry_id)
            throw std::runtime_error("row split: chain open geometry or row count");
        packet = detail::receive_chain_body(*chain.previous, open, sizeof(std::uint32_t) * (cuts + rows));
        received.cuts.resize(static_cast<std::size_t>(cuts));
        received.tokens.resize(static_cast<std::size_t>(rows));
        const auto cut_bytes = received.cuts.size() * sizeof(std::uint32_t);
        std::memcpy(received.cuts.data(), packet.data(), cut_bytes);
        std::memcpy(received.tokens.data(), packet.data() + cut_bytes, packet.size() - cut_bytes);
    }
    const auto& window = leader_window ? *leader_window : received;
    detail::check_chain_window(window, chain, g);
    const auto rows = static_cast<std::uint32_t>(window.tokens.size());
    const auto first = window.cuts[chain.rank], end = window.cuts[chain.rank + 1U];
    const auto state_bytes = g.state_bytes();
    const auto id_bytes = [](std::uint32_t count) { return std::uint64_t{count} * sizeof(std::uint32_t); };
    const auto max_bytes = std::numeric_limits<std::size_t>::max();
    if (state_bytes > max_bytes || id_bytes(rows) > max_bytes - state_bytes ||
        g.row_bytes() > (max_bytes - state_bytes - id_bytes(rows)) / rows)
        throw std::invalid_argument("row split: chain payload exceeds addressable size");

    if (chain.next) {
        if (leader_window) {
            const auto cuts = w::bytes_of(window.cuts);
            const auto tokens = w::bytes_of(window.tokens);
            packet.assign(cuts.begin(), cuts.end());
            packet.insert(packet.end(), tokens.begin(), tokens.end());
        }
        w::send(*chain.next, {0, w::chain_open, round, rows, geometry_id, packet.size(), 0, 0}, packet);
    }

    std::uint32_t visit = 0;
    bool fetched = false;
    h.forward(window, first, end, [&](std::uint32_t v) -> RowSplitVisitView {
        if (v != visit || v >= g.visits.size() || fetched)
            throw std::logic_error("row split: chain fetch out of order");
        fetched = true;
        if (!chain.previous) return {};
        const auto& gv = g.visits[v];
        const auto prefix = std::size_t{first} * gv.row_bytes;
        const auto ph = w::receive_header(*chain.previous, w::chain_visit, round);
        if (ph[3] != v || ph[4] != first) throw std::runtime_error("row split: chain visit header");
        packet = detail::receive_chain_body(*chain.previous, ph, prefix + gv.state_bytes);
        const std::span<const std::byte> all(packet);
        return {all.first(prefix), all.subspan(prefix)};
    }, [&](std::uint32_t v, std::span<const std::byte> local_rows, std::span<const std::byte> state) {
        if (v != visit || v >= g.visits.size() || !fetched)
            throw std::logic_error("row split: chain publish out of order");
        const auto& gv = g.visits[v];
        if (local_rows.size() != std::size_t{end - first} * gv.row_bytes || state.size() != gv.state_bytes)
            throw std::logic_error("row split: chain visit bytes do not match the geometry");
        if (chain.next) {
            packet.resize(std::size_t{first} * gv.row_bytes);
            packet.insert(packet.end(), local_rows.begin(), local_rows.end());
            packet.insert(packet.end(), state.begin(), state.end());
            w::send(*chain.next, {0, w::chain_visit, round, v, end, packet.size(), 0, 0}, packet);
        }
        ++visit;
        fetched = false;
    });
    if (visit != g.visits.size()) throw std::logic_error("row split: chain did not complete every visit");

    const auto mine = h.targets();
    if (mine.size() != end - first) throw std::logic_error("row split: chain target count");
    RowSplitChainResult out;
    std::vector<std::byte> final_state;
    bool stopped = false;
    if (chain.previous) {
        const auto vh = w::receive_header(*chain.previous, w::chain_verdict, round);
        stopped = vh[4] == 1U;
        if (vh[4] > 1U || vh[3] == 0U || vh[3] > first || (!stopped && vh[3] != first))
            throw std::runtime_error("row split: chain verdict count");
        out.kept = static_cast<std::uint32_t>(vh[3]);
        const auto bytes = static_cast<std::size_t>(id_bytes(out.kept));
        packet = detail::receive_chain_body(*chain.previous, vh, bytes + (stopped ? state_bytes : 0U));
        out.ids.resize(out.kept);
        std::memcpy(out.ids.data(), packet.data(), bytes);
        for (std::uint32_t i = 0; i < out.kept; ++i) {
            const bool match = out.ids[i] == window.tokens[i + 1U];
            const bool should_match = !stopped || i + 1U < out.kept;
            if (match != should_match)
                throw std::runtime_error("row split: chain verdict acceptance inconsistent");
        }
        if (stopped) final_state.assign(packet.begin() + static_cast<std::ptrdiff_t>(bytes), packet.end());
    }
    if (!stopped) {
        for (std::uint32_t i = first; i < end; ++i) {
            out.ids.push_back(mine[i - first]);
            out.kept = i + 1U;
            if (out.kept < rows && out.ids.back() != window.tokens[out.kept]) {
                stopped = true;
                break;
            }
        }
        if (stopped || !chain.next) {
            final_state = h.state_after(out.kept - 1U);
            detail::check_state(final_state, g);
        }
    }
    if (chain.next) {
        const auto ids = w::bytes_of(out.ids);
        packet.assign(ids.begin(), ids.end());
        packet.insert(packet.end(), final_state.begin(), final_state.end());
        w::send(*chain.next, {0, w::chain_verdict, round, out.kept, stopped ? 1U : 0U, packet.size(), 0, 0}, packet);

        const auto ch = w::receive_header(*chain.next, w::chain_commit, round);
        if (ch[3] > rows || ch[4] != 0U || (stopped ? ch[3] != out.kept : ch[3] <= end))
            throw std::runtime_error("row split: chain commit disagrees with verdict");
        if (!stopped) {
            const auto kept = static_cast<std::uint32_t>(ch[3]);
            const auto extra = kept - end;
            const auto bytes = static_cast<std::size_t>(id_bytes(extra));
            packet = detail::receive_chain_body(*chain.next, ch, bytes + extra * g.row_bytes() + state_bytes);
            out.ids.resize(kept);
            std::memcpy(out.ids.data() + end, packet.data(), bytes);
            for (std::uint32_t i = end; i + 1U < kept; ++i)
                if (out.ids[i] != window.tokens[i + 1U])
                    throw std::runtime_error("row split: chain commit acceptance inconsistent");
            if (kept < rows && out.ids.back() == window.tokens[kept])
                throw std::runtime_error("row split: chain commit rejection inconsistent");
            std::size_t at = bytes;
            const std::span<const std::byte> body(packet);
            for (std::uint32_t v = 0; v < g.visits.size(); ++v) {
                const auto n = std::size_t{extra} * g.visits[v].row_bytes;
                if (n != 0U) h.import_rows(v, end, extra, body.subspan(at, n));
                at += n;
            }
            const auto state = body.subspan(at);
            final_state.assign(state.begin(), state.end());
            out.kept = kept;
        } else {
            (void)detail::receive_chain_body(*chain.next, ch, 0U);
        }
    }

    if (chain.previous) {
        packet.clear();
        if (out.kept > first) {
            const auto ids = w::bytes_of(out.ids).subspan(static_cast<std::size_t>(id_bytes(first)));
            packet.assign(ids.begin(), ids.end());
            for (std::uint32_t v = 0; v < g.visits.size(); ++v) {
                const auto count = out.kept - first;
                const auto n = std::size_t{count} * g.visits[v].row_bytes;
                if (n == 0U) continue;
                const auto kv = h.export_rows(v, first, count);
                if (kv.size() != n) throw std::logic_error("row split: chain export bytes do not match the geometry");
                packet.insert(packet.end(), kv.begin(), kv.end());
            }
            packet.insert(packet.end(), final_state.begin(), final_state.end());
        }
        w::send(*chain.previous, {0, w::chain_commit, round, out.kept, 0, packet.size(), 0, 0}, packet);
    }
    if (state_bytes != 0U && (out.kept <= first || out.kept > end)) h.adopt_state(final_state);
    h.keep_rows(out.kept);
    return out;
}

}  // namespace strix::pair
