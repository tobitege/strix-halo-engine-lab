// Stepped prompts (strix/serve/stepped_prompt.hpp) over a fake decoder whose prefill is one whole-prompt task of fixed
// units. Invariant: whatever the pieces, the task runs the units of the whole call in the same order and the first id
// is the whole call's; calls the task cannot express (whole prompts, checkpoints, continuations) stay whole calls.
#include "strix/serve/stepped_prompt.hpp"

#include <cstdio>
#include <cstdlib>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using strix::serve::CohortPrefillScope;
using strix::serve::SteppedPrompts;
using Rows = std::vector<std::uint32_t>;

int failures = 0;
void check(bool ok, const std::string& what) {
    if (!ok) {
        ++failures;
        std::fprintf(stderr, "FAIL: %s\n", what.c_str());
    }
}

std::uint32_t id_of(const Rows& rows) {
    std::uint32_t h = 2166136261U;
    for (const auto r : rows) h = (h ^ r) * 16777619U;
    return h;
}

Rows prompt_of(std::uint32_t n, std::uint32_t seed) {
    Rows p(n);
    for (std::uint32_t i = 0; i < n; ++i) p[i] = seed * 1000U + i;
    return p;
}

struct FakeDecoder {
    explicit FakeDecoder(std::uint32_t lanes, std::uint64_t unit_rows) : unit(unit_rows), state(lanes) {}
    std::uint64_t unit;
    std::vector<Rows> state;  // per lane: the prompt rows read into the slot
    std::optional<std::uint32_t> open;
    Rows task;
    std::uint64_t read = 0, begins = 0, cancels = 0, whole_calls = 0;
    std::vector<std::uint64_t> unit_ends;
    std::vector<Rows> whole_args;

    std::uint32_t prefill_slot_first(std::uint32_t lane, std::span<const std::uint32_t> tokens, bool first) {
        if (first) state.at(lane).clear();
        state.at(lane).insert(state.at(lane).end(), tokens.begin(), tokens.end());
        ++whole_calls;
        whole_args.emplace_back(tokens.begin(), tokens.end());
        return id_of(state.at(lane));
    }
    void prefill_slot_begin(std::uint32_t lane, std::span<const std::uint32_t> prompt) {
        if (open) throw std::logic_error("one task at a time");
        open = lane;
        task.assign(prompt.begin(), prompt.end());
        read = 0U;
        ++begins;
    }
    bool prefill_slot_advance(std::uint32_t lane, std::uint64_t rows, std::uint32_t& next) {
        if (open != lane) throw std::logic_error("advance of a lane without the open task");
        while (read < task.size() && read < rows) {
            read = std::min<std::uint64_t>(read + unit, task.size());
            unit_ends.push_back(read);
        }
        if (read < task.size()) return false;
        state.at(lane) = task;
        next = id_of(task);
        open.reset();
        return true;
    }
    void prefill_slot_cancel(std::uint32_t lane) {
        if (open == lane) open.reset();
        ++cancels;
    }
};
static_assert(strix::serve::SteppedPromptDecoder<FakeDecoder>);

CohortPrefillScope scope_of(const Rows& prompt, bool final, bool checkpoint = false) {
    CohortPrefillScope s;
    s.prompt_rows = prompt.size();
    s.final = final;
    s.prompt = prompt;
    s.checkpoint = checkpoint;
    return s;
}

std::vector<std::uint64_t> solo_ends(std::uint64_t rows, std::uint64_t unit) {
    std::vector<std::uint64_t> e;
    for (std::uint64_t r = unit; r < rows; r += unit) e.push_back(r);
    e.push_back(rows);
    return e;
}

// Pieces of `piece` rows over one fresh prompt: the task's unit ends are the solo ones, the id comes at the final piece.
std::optional<std::uint32_t> run_pieces(SteppedPrompts& sp, FakeDecoder& d, std::uint32_t lane, const Rows& p,
                                        std::uint64_t piece, std::uint64_t* early_returns) {
    std::optional<std::uint32_t> id;
    for (std::uint64_t at = 0; at < p.size(); at += piece) {
        const std::uint64_t n = std::min<std::uint64_t>(piece, p.size() - at);
        const bool final = at + n == p.size();
        id = sp.call(d, lane, std::span<const std::uint32_t>(p).subspan(at, n), at == 0U, scope_of(p, final));
        if (!final && id && early_returns != nullptr) ++*early_returns;
    }
    return id;
}

void test_pieces_equal_whole() {
    for (const std::uint64_t piece : {1U, 7U, 48U, 64U, 100U, 699U}) {
        const std::string name = "pieces of " + std::to_string(piece);
        const Rows p = prompt_of(700U, 3U);
        FakeDecoder whole(2, 48U), stepped(2, 48U);
        SteppedPrompts ws, ss;
        ws.resize(2);
        ss.resize(2);
        const auto wid = ws.call(whole, 0U, p, true, scope_of(p, true));
        std::uint64_t early = 0;
        const auto sid = run_pieces(ss, stepped, 0U, p, piece, &early);
        check(wid.has_value() && sid.has_value() && *wid == *sid && *sid == id_of(p), name + ": first id == whole call");
        check(whole.begins == 0U && whole.whole_calls == 1U, name + ": a whole prompt stays one whole call");
        check(stepped.begins == 1U && stepped.whole_calls == 0U, name + ": the pieces stepped one task");
        check(stepped.unit_ends == solo_ends(700U, 48U), name + ": the task ran the solo units in order");
        check(early == 0U && !ss.any_open() && stepped.state[0] == p, name + ": id only at the final piece, slot holds it");
    }
}

void test_settle_and_release() {
    const Rows a = prompt_of(200U, 1U), b = prompt_of(90U, 2U), c = prompt_of(120U, 4U);
    FakeDecoder d(3, 32U);
    SteppedPrompts sp;
    sp.resize(3);
    // lane 0 opens its task, then lane 1's prompt call settles it (its remaining units now, the same units)
    check(!sp.call(d, 0U, std::span<const std::uint32_t>(a).first(40U), true, scope_of(a, false)).has_value(),
          "settle: lane 0's first piece returns no id");
    check(sp.any_open(), "settle: lane 0's task is open");
    const auto bid = run_pieces(sp, d, 1U, b, 30U, nullptr);
    check(sp.settled() == 1U && d.state[0] == a, "settle: lane 0's task ran to its end before lane 1's prompt");
    check(bid && *bid == id_of(b), "settle: lane 1's id == whole call");
    // lane 0's remaining pieces read the prompt on; the id comes at the final piece without new units
    const auto ends_before = d.unit_ends.size();
    const auto aid = sp.call(d, 0U, std::span<const std::uint32_t>(a).subspan(40U), false, scope_of(a, true));
    check(aid && *aid == id_of(a) && d.unit_ends.size() == ends_before, "settle: lane 0's id at its final piece");
    // release drops an open task at its unit boundary
    (void)sp.call(d, 2U, std::span<const std::uint32_t>(c).first(50U), true, scope_of(c, false));
    sp.release(d, 2U);
    check(d.cancels == 1U && !d.open && !sp.any_open(), "release: the open task was cancelled");
    // a misplaced piece is refused
    bool threw = false;
    (void)sp.call(d, 2U, std::span<const std::uint32_t>(c).first(50U), true, scope_of(c, false));
    try {
        (void)sp.call(d, 2U, std::span<const std::uint32_t>(a).subspan(50U, 10U), false, scope_of(c, false));
    } catch (const std::logic_error&) {
        threw = true;
    }
    check(threw, "a piece outside the lane's prompt is refused");
}

void test_whole_calls_kept() {
    const Rows p = prompt_of(160U, 5U);
    FakeDecoder d(1, 16U);
    SteppedPrompts sp;
    sp.resize(1);
    // a checkpoint piece of a fresh prompt is the unbounded schedule's whole call up to the checkpoint
    const auto first = std::span<const std::uint32_t>(p).first(64U);
    (void)sp.call(d, 0U, first, true, scope_of(p, false, true));
    check(d.begins == 0U && d.whole_calls == 1U && d.whole_args.back() == Rows(first.begin(), first.end()),
          "checkpoint: one whole call to the checkpoint");
    // the continuation after it (no open task) is held and handed as ONE call at the final piece
    std::optional<std::uint32_t> id;
    for (std::uint64_t at = 64U; at < p.size(); at += 40U) {
        const std::uint64_t n = std::min<std::uint64_t>(40U, p.size() - at);
        id = sp.call(d, 0U, std::span<const std::uint32_t>(p).subspan(at, n), false, scope_of(p, at + n == p.size()));
        check(at + n == p.size() || !id, "continuation: no id before the final piece");
    }
    check(d.whole_calls == 2U && d.whole_args.back() == Rows(p.begin() + 64, p.end()),
          "continuation: one whole call with the held rows");
    check(id && *id == id_of(p) && d.state[0] == p, "continuation: id == the unbounded schedule's");
}

// A burst-prefix checkpoint beyond the first bounded piece (the producer cuts [0, 40) then [40, 64) ending at the
// checkpoint). Announced (checkpoint_ahead on the earlier piece): no task opens, the pieces are held and handed as the
// unbounded schedule's one call ending at the checkpoint. Unannounced: the open task is dropped and the same one call
// is made instead of throwing. Either way the slot holds exactly the prefix at the checkpoint, and the continuation is
// the unbounded schedule's whole call.
void test_checkpoint_after_first_piece() {
    const Rows p = prompt_of(160U, 6U);
    const auto piece = [&](std::uint64_t at, std::uint64_t n) { return std::span<const std::uint32_t>(p).subspan(at, n); };
    for (const bool announced : {true, false}) {
        const std::string arm = announced ? "announced: " : "unannounced: ";
        FakeDecoder d(1, 16U);
        SteppedPrompts sp;
        sp.resize(1);
        CohortPrefillScope ahead = scope_of(p, false);
        ahead.checkpoint_ahead = announced;
        bool threw = false;
        try {
            check(!sp.call(d, 0U, piece(0U, 40U), true, ahead), arm + "no id on the first piece");
            (void)sp.call(d, 0U, piece(40U, 24U), false, scope_of(p, false, true));
        } catch (const std::logic_error&) {
            threw = true;
        }
        check(!threw, arm + "a checkpoint after the first piece does not throw");
        check(d.begins == (announced ? 0U : 1U), arm + "a task opens only when the checkpoint was not announced");
        check(d.cancels == (announced ? 0U : 1U), arm + "an unannounced checkpoint drops the open task");
        check(!d.open, arm + "no task stays open at the checkpoint");
        check(!d.whole_args.empty() && d.whole_args.back() == Rows(p.begin(), p.begin() + 64),
              arm + "one whole call ending at the checkpoint");
        check(d.state[0] == Rows(p.begin(), p.begin() + 64), arm + "the slot holds exactly the prefix at the checkpoint");
        const auto id = sp.call(d, 0U, piece(64U, 96U), false, scope_of(p, true));
        check(id && *id == id_of(p) && d.state[0] == p, arm + "continuation id == the unbounded schedule's");
        check(!sp.any_open(), arm + "nothing held or open after the final piece");
    }
}

}  // namespace

int main() {
    test_pieces_equal_whole();
    test_settle_and_release();
    test_whole_calls_kept();
    test_checkpoint_after_first_piece();
    if (failures != 0) {
        std::fprintf(stderr, "stepped prompt tests: %d failure(s)\n", failures);
        return EXIT_FAILURE;
    }
    std::printf("stepped prompt tests: all passed\n");
    return EXIT_SUCCESS;
}
