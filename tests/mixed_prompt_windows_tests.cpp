// Host-only tests for mixed prompt windows (strix/serve/mixed_prompt_windows.hpp and CohortConfig::mixed_windows): one
// token budget per step, running rows first, waiting prompts fill the rest of the SAME verify forward as kept windows.
// Invariants: every request's ids equal its solo greedy run; a window-route prompt never takes a prefill pass; once a
// lane decodes, every later forward carries it until it ends (no prompt-only pass beside a decoder); the pieces are
// fixed by the prompt (multiples of the window width from position 0), whatever the traffic.
#include "strix/serve/async_decode.hpp"
#include "strix/serve/cohort_decode.hpp"
#include "strix/serve/mixed_prompt_windows.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <iostream>
#include <set>
#include <stdexcept>
#include <span>
#include <string>
#include <utility>
#include <vector>

using namespace strix::serve;

namespace {
int failures = 0;
void check(bool value, const std::string& label) {
    if (!value) {
        ++failures;
        std::cerr << "FAIL: " << label << '\n';
    }
}

// Deterministic per-lane "model" (batch invariant by construction); the position enters, so a wrong commit shows.
std::uint32_t next_id(const std::vector<std::uint32_t>& ctx, std::uint32_t vocab) {
    const std::uint32_t a = ctx.empty() ? 0U : ctx.back();
    const auto parity = static_cast<std::uint32_t>(ctx.size() % 2U);
    return (a * 5U + 1U + parity * (a % 2U)) % vocab;
}

std::vector<std::uint32_t> solo(const CohortRequest& r, std::uint32_t vocab) {
    std::vector<std::uint32_t> ctx = r.prompt, out;
    while (out.size() < r.max_tokens) {
        const std::uint32_t t = next_id(ctx, vocab);
        out.push_back(t);
        ctx.push_back(t);
    }
    return out;
}

// A fake engine whose prefill emits the first id (as the resident decoders do) and whose verify runs any ragged set
// of windows in one forward; begin_prompt_window starts a fresh sequence. Every prompt has prompt_rows rows, so a
// group at or past that position is a decode group and its lane decodes from then on.
class WindowBackend final : public CohortBackend {
public:
    WindowBackend(std::uint32_t lanes, std::uint32_t rows, std::uint32_t window, std::uint32_t vocab, bool windows,
                  std::uint32_t prompt_rows)
        : lanes_(lanes), rows_(rows), window_rows_(window), vocab_(vocab), prompt_rows_(prompt_rows), windows_(windows),
          ctx_(lanes), decoding_(lanes, 0) {}
    std::uint32_t lanes() const override { return lanes_; }
    std::uint32_t rows_per_forward() const override { return rows_; }
    std::uint32_t max_batch_verify_rows() const override { return rows_; }
    std::uint32_t max_window(std::uint32_t) const override { return window_rows_; }
    std::uint32_t max_positions() const override { return 4096U; }
    bool prefill_emits_first() const override { return true; }
    bool supports_prompt_windows() const override { return windows_; }
    // The served backends overlap decode (STRIX_SERVE_ASYNC_DECODE, default on): the scheduler then takes the
    // overlapped forward. The continuation runs before the work here, so a failing forward leaves it prepared.
    bool supports_decode_overlap() const override { return overlap_; }
    void with_decode_overlap(DecodeOverlap& overlap, const std::function<void()>& forward) override {
        ++overlapped_forwards;
        overlap.prepare_next();
        forward();
    }
    bool begin_prompt_window(std::uint32_t lane) override {
        check(open_.empty(), "begin_prompt_window with an open window");
        ctx_.at(lane).clear();
        ++begins;
        return windows_;
    }
    void prefill(std::uint32_t lane, std::span<const std::uint32_t> tokens, bool first) override {
        check(open_.empty(), "prefill with an open window");
        if (first) ctx_.at(lane).clear();
        ctx_.at(lane).insert(ctx_[lane].end(), tokens.begin(), tokens.end());
        ++prefills;
        // A prompt pass beside a decoding lane is the stall the windows remove.
        if (std::ranges::any_of(decoding_, [](char d) { return d != 0; })) ++prefills_beside_decode;
    }
    std::uint32_t prefill_top(std::uint32_t lane) override { return next_id(ctx_.at(lane), vocab_); }
    void verify(std::span<const CohortGroup> groups, std::span<const std::uint32_t> tokens,
                std::span<std::uint32_t> top) override {
        check(open_.empty(), "verify with an open window");
        if (fail_mixed_ != 0U) {
            const bool prompt_group = std::ranges::any_of(groups, [&](const CohortGroup& g) { return g.position < prompt_rows_; });
            const bool decode_group = std::ranges::any_of(groups, [&](const CohortGroup& g) { return g.position >= prompt_rows_; });
            if (prompt_group && decode_group) {
                --fail_mixed_;
                ++failed_forwards;
                throw std::runtime_error("fake: out of KV pages");
            }
        }
        const auto before = decoding_;
        std::set<std::uint32_t> seen;
        std::size_t base = 0;
        std::uint32_t present = 0, prompts = 0;
        for (const auto& g : groups) {
            check(seen.insert(g.lane).second, "a lane twice in one forward");
            check(g.rows >= 1U && g.rows <= window_rows_, "a window within the lane's verify window");
            check(g.position == ctx_.at(g.lane).size(), "group position = committed rows");
            std::vector<std::uint32_t> c = ctx_.at(g.lane);
            for (std::uint32_t i = 0; i < g.rows; ++i) {
                c.push_back(tokens[base + i]);
                top[base + i] = next_id(c, vocab_);
            }
            open_.push_back({g.lane, std::vector<std::uint32_t>(tokens.begin() + static_cast<std::ptrdiff_t>(base),
                                                                tokens.begin() + static_cast<std::ptrdiff_t>(base + g.rows))});
            if (g.position >= prompt_rows_) decoding_.at(g.lane) = 1;
            else ++prompts;
            // a prompt row always carries the window flag (one arithmetic route), a decode row never does
            if (g.prompt_window != (g.position < prompt_rows_)) ++route_mismatch;
            if (before.at(g.lane) != 0) ++present;
            base += g.rows;
        }
        check(base == tokens.size() && top.size() == tokens.size(), "token / top sizes");
        check(base <= rows_, "rows of a forward above the cap");
        // RUNNING first: every lane that decoded before is in this forward (it leaves only when it ends).
        if (present < static_cast<std::uint32_t>(std::ranges::count(before, 1))) ++forwards_missing_decoders;
        if (prompts != 0U && present != 0U) ++mixed_forwards;
        ++forwards;
    }
    void commit(std::span<const std::uint32_t> accept) override {
        check(accept.size() == open_.size(), "one keep count per group");
        for (std::size_t g = 0; g < open_.size(); ++g) {
            check(accept[g] >= 1U && accept[g] <= open_[g].second.size(), "keep out of range");
            auto& c = ctx_.at(open_[g].first);
            c.insert(c.end(), open_[g].second.begin(), open_[g].second.begin() + accept[g]);
        }
        open_.clear();
    }
    void discard_verify() override { open_.clear(); }
    void release(std::uint32_t lane) override {
        ctx_.at(lane).clear();
        decoding_.at(lane) = 0;
    }

    std::uint64_t forwards = 0, prefills = 0, begins = 0, prefills_beside_decode = 0;
    std::uint64_t forwards_missing_decoders = 0, mixed_forwards = 0, route_mismatch = 0, failed_forwards = 0;
    std::uint32_t fail_mixed_ = 0;
    bool overlap_ = false;
    std::uint64_t overlapped_forwards = 0;

private:
    std::uint32_t lanes_, rows_, window_rows_, vocab_, prompt_rows_;
    bool windows_;
    std::vector<std::vector<std::uint32_t>> ctx_;
    std::vector<char> decoding_;
    std::vector<std::pair<std::uint32_t, std::vector<std::uint32_t>>> open_;
};

void policy_unit() {
    const MixedWindowPolicy off{};
    check(!off.enabled() && !off.routes(10U) && off.piece(0U, 10U) == 0U, "default policy is off");
    const MixedWindowPolicy p{8U, 64U};
    check(p.routes(1U) && p.routes(64U) && !p.routes(65U) && !p.routes(0U), "route by prompt length only");
    check(p.piece(0U, 20U) == 8U && p.piece(8U, 20U) == 8U && p.piece(16U, 20U) == 4U && p.piece(20U, 20U) == 0U,
          "pieces end at multiples of the window from position 0");
    check(p.piece(3U, 20U) == 5U, "an unaligned read finishes its window first");
    check(p.holds_drafts(false) && !p.holds_drafts(true) && off.holds_drafts(true),
          "only a prefill-route prompt holds a deterministic round's drafts");
    check(p.reserve(false, 64U, 4U) == 0U && p.reserve(true, 64U, 4U) == 8U && p.reserve(true, 11U, 4U) == 0U,
          "one window reserved only while a prompt waits and every running row still fits");

    std::vector<MixedWindowCandidate> sorted;
    std::vector<MixedWindowGrant> out;
    const std::vector<MixedWindowCandidate> c{{5U, 30U, 0U, 20U}, {2U, 10U, 16U, 20U}, {7U, 20U, 8U, 20U}};
    check(plan_mixed_windows(c, p, 100U, 8U, sorted, out) == 20U && out.size() == 3U && out[0].lane == 2U &&
              out[1].lane == 7U && out[2].lane == 5U,
          "oldest first");
    check(out.size() == 3U && out[0].rows == 4U && out[0].final && !out[0].first && out[2].first && !out[2].final,
          "first / final flags");
    // room 7: the oldest piece (4 rows) fits, the next (8 rows) does not; the plan stops there (no overtaking).
    check(plan_mixed_windows(c, p, 7U, 8U, sorted, out) == 4U && out.size() == 1U, "stop at the first misfit");
    check(plan_mixed_windows(c, p, 100U, 2U, sorted, out) == 12U && out.size() == 2U, "group cap");
    check(plan_mixed_windows(c, off, 100U, 8U, sorted, out) == 0U && out.empty(), "off grants nothing");
}

struct Run {
    std::uint64_t forwards = 0, prefills = 0, begins = 0, beside = 0, missing = 0, mixed = 0;
    std::uint64_t window_rows = 0, pieces = 0, merged = 0, alone = 0;
    std::uint64_t nofit = 0, retries = 0, failed = 0, route_mismatch = 0;
    bool windows_on = false;
    std::uint64_t overlapped = 0;
};

struct Options {
    std::uint32_t rows = 32U;    // rows of a forward (the verify budget)
    std::uint32_t window = 8U;   // the backend's per-lane window
    std::uint32_t fail_mixed = 0U;  // merged forwards that fail (out of pages)
    bool exact = false;          // EXACT tier schedule
    bool overlap = false;        // the backend overlaps decode (the served route)
    bool width_dependent = false;  // the mixed pass picks its arithmetic by row count (CUDA TURBO)
};

// Two cold prompts, then two refills arriving while they decode (second wave, staggered by `gap` steps).
Run staggered(bool windows, std::uint32_t prompt_rows, std::uint32_t gap, bool draft, const Options& opt = {}) {
    const std::uint32_t vocab = 23U, lanes = 4U;
    WindowBackend be(lanes, opt.rows, opt.window, vocab, windows, prompt_rows);
    be.fail_mixed_ = opt.fail_mixed;
    be.overlap_ = opt.overlap;
    CohortConfig cfg;
    cfg.exact_schedule = opt.exact;
    cfg.width_dependent_mixed_arithmetic = opt.width_dependent;
    cfg.mixed_windows = windows;
    cfg.mixed_window_prompt_rows = 64U;
    cfg.context_draft = draft;
    cfg.prompt_slice = 64U;
    cfg.prior = {13.3, 0.113, 0.13, 0.0};
    cfg.learn_cost = false;
    CohortDecoder dec(be, cfg);
    std::vector<CohortRequest> reqs;
    const auto make = [&](std::uint32_t i) {
        CohortRequest r;
        r.id = 300U + i;
        for (std::uint32_t k = 0; k < prompt_rows; ++k) r.prompt.push_back((i * 7U + k * 3U + 1U) % vocab);
        r.max_tokens = 24U + 4U * i;
        reqs.push_back(r);
        dec.submit(std::move(r));
    };
    make(0U);
    make(1U);
    std::uint32_t steps = 0U, next = 2U;
    while (!dec.idle() || next < lanes) {
        if (next < lanes && steps >= 6U + gap * (next - 2U)) make(next++);
        dec.step(0U);
        if (++steps > 2000U) {
            check(false, "no progress");
            break;
        }
    }
    std::uint64_t failed = 0U;
    for (const auto& r : dec.take_finished()) {
        const auto& q = reqs.at(static_cast<std::size_t>(r.id - 300U));
        if (!r.error.empty() && opt.fail_mixed != 0U) {
            ++failed;
            continue;
        }
        check(r.error.empty() && r.ids == solo(q, vocab),
              "ids == solo for request " + std::to_string(r.id) + (windows ? " (windows)" : " (off)"));
    }
    return {be.forwards, be.prefills, be.begins, be.prefills_beside_decode, be.forwards_missing_decoders,
            be.mixed_forwards, dec.window_rows(), dec.window_pieces(), dec.window_merged_steps(),
            dec.window_alone_steps(), dec.window_nofit_steps(), dec.window_retries(), failed, be.route_mismatch,
            dec.prompt_windows().enabled(), be.overlapped_forwards};
}

void windows_end_to_end() {
    for (const bool draft : {false, true}) {
        for (const std::uint32_t gap : {0U, 3U}) {
            const Run off = staggered(false, 20U, gap, draft);
            const Run on = staggered(true, 20U, gap, draft);
            const std::string tag = std::string(draft ? " draft" : "") + " gap " + std::to_string(gap);
            check(off.begins == 0U && off.pieces == 0U && off.prefills >= 4U, "off: the prefill route as before" + tag);
            check(off.beside >= 1U, "off: a refill prefill runs beside decoding lanes (the stall)" + tag);
            check(on.prefills == 0U && on.begins == 4U, "on: no prefill pass, one fresh sequence per prompt" + tag);
            check(on.pieces == 4U * 3U && on.window_rows == 4U * 20U, "on: 20 rows = 8 + 8 + 4 per prompt" + tag);
            check(on.alone == 3U, "on: only the cold pieces run alone (nothing decodes yet)" + tag);
            check(on.merged >= 3U && on.mixed >= 3U, "on: refill pieces ride in decode forwards" + tag);
            check(on.missing == 0U, "on: every decoding lane is in every forward" + tag);
            check(on.route_mismatch == 0U, "on: every prompt row carries the window route flag, no decode row does" + tag);
            std::cout << "mixed windows" << tag << ": off forwards " << off.forwards << " prefills " << off.prefills
                      << " beside-decode " << off.beside << "; on forwards " << on.forwards << " merged " << on.merged
                      << " alone " << on.alone << '\n';
        }
    }
}

// The running rows leave fewer spare rows than a window (verify budget = 3 decoders + 1..3): the merged plan grants
// nothing, and the windows still advance every step through an alone verify (no starvation; was: zero rows forever).
void small_budget_never_starves() {
    for (const std::uint32_t rows : {5U, 6U, 7U, 8U}) {
        Options opt;
        opt.rows = rows;
        opt.window = 4U;
        const Run on = staggered(true, 20U, 0U, false, opt);
        const std::string tag = " rows " + std::to_string(rows);
        check(on.window_rows == 4U * 20U && on.prefills == 0U, "small budget: every prompt served by windows" + tag);
        if (rows < 7U) check(on.nofit >= 1U, "small budget: a no-fit step is served alone" + tag);
        check(on.route_mismatch == 0U, "small budget: one route" + tag);
    }
}

// A merged forward that runs out of pages fails the windows' lanes only; the decoding lanes retry their rows once and
// finish with their solo ids (was: every lane of the forward failed).
void merged_failure_fails_only_windows() {
    Options opt;
    opt.fail_mixed = 1U;
    const Run on = staggered(true, 20U, 0U, false, opt);
    check(on.retries == 1U, "merged failure: one retry without the windows");
    check(on.failed >= 1U && on.failed <= 2U, "merged failure: only the window lanes of that forward fail");
}

// The same failure on the served route: a backend that overlaps decode takes the overlapped forward every round, and
// the retry covers it too (was: only the plain branch retried, every lane of the overlapped forward failed).
void merged_failure_with_overlap() {
    Options opt;
    opt.fail_mixed = 1U;
    opt.overlap = true;
    const Run on = staggered(true, 20U, 0U, false, opt);
    check(on.overlapped >= 1U, "overlap: the scheduler took the overlapped forward");
    check(on.retries == 1U, "overlap: one retry without the windows");
    check(on.failed >= 1U && on.failed <= 2U, "overlap: only the window lanes of that forward fail");
    opt.fail_mixed = 0U;
    const Run clean = staggered(true, 20U, 0U, false, opt);
    check(clean.retries == 0U && clean.failed == 0U && clean.merged >= 3U, "overlap: windows merge, ids == solo");
}

// CUDA TURBO's mixed pass picks the decode kind above the verify width: a window sharing a pass with live lanes would
// take width-dependent KV and first id, so the route is declined (the prefill program serves the prompt).
void width_dependent_declines() {
    Options opt;
    opt.width_dependent = true;
    const Run r = staggered(true, 20U, 0U, false, opt);
    check(!r.windows_on && r.pieces == 0U && r.begins == 0U && r.prefills >= 4U, "width-dependent arithmetic declines");
}

// EXACT: the window route replaces the prefill program without a bitwise receipt, so the switch is declined in code.
void exact_declines() {
    Options opt;
    opt.exact = true;
    const Run on = staggered(true, 20U, 0U, false, opt);
    check(!on.windows_on && on.pieces == 0U && on.prefills >= 4U, "EXACT: windows declined, prefill route");
}

void long_prompts_keep_prefill() {
    const Run on = staggered(true, 100U, 2U, false);
    check(on.begins == 0U && on.pieces == 0U && on.prefills >= 4U, "a prompt above the window limit keeps prefill");
}

}  // namespace

int main() {
    policy_unit();
    windows_end_to_end();
    long_prompts_keep_prefill();
    small_budget_never_starves();
    merged_failure_fails_only_windows();
    merged_failure_with_overlap();
    width_dependent_declines();
    exact_declines();
    if (failures != 0) {
        std::cerr << failures << " failure(s)\n";
        return 1;
    }
    std::cout << "mixed prompt windows tests: PASS\n";
    return 0;
}
