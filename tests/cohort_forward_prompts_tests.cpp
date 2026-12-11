// Host-only tests for prompt rows inside the decode forward (CohortBackend::forward_prompt_rows / verify_with_prompts,
// CohortConfig::forward_prompts) of the shared multi-request decoder. Invariants: every request's ids equal its solo
// run with the hook on or off, in both first-id forms (the last prompt token as the first decode row, or the prefill's
// last row: prefill_emits_first); every forward stays within rows_per_forward and the backend's prompt limits; while a
// lane decodes, a short prompt takes no pass of its own (its rows ride in decode forwards, after every decoding lane's
// certain row); a prompt above the limit keeps the prompt passes for all its rows; a riding prompt rides to its end.
#include "strix/env_flags.hpp"
#include "strix/recur/slot_commit.hpp"
#include "strix/serve/co_forward_policy.hpp"
#include "strix/serve/cohort_decode.hpp"
#include "strix/serve/packed_slot_cohort.hpp"
#include "strix/serve/phase_program_identity.hpp"
#include "strix/serve/slot_windows.hpp"
#include "strix/session/kv_block_pool.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cstdint>
#include <iostream>
#include <map>
#include <string>
#include <string_view>
#include <tuple>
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

constexpr std::uint32_t kVocab = 31;

std::uint32_t next_id(const std::vector<std::uint32_t>& ctx) {
    const std::uint32_t a = ctx.empty() ? 0U : ctx.back();
    const std::uint32_t parity = static_cast<std::uint32_t>(ctx.size() % 2U);  // position enters: a wrong append shows
    return (a * 7U + 5U + parity * (a % 3U)) % kVocab;
}

std::vector<std::uint32_t> solo(const CohortRequest& r) {
    std::vector<std::uint32_t> ctx = r.prompt, out;
    while (out.size() < r.max_tokens) {
        const std::uint32_t t = next_id(ctx);
        out.push_back(t);
        ctx.push_back(t);
    }
    return out;
}

class MixBackend : public CohortBackend {
public:
    MixBackend(std::uint32_t lanes, std::uint32_t rows, ForwardPromptRows limits, bool whole)
        : lanes_(lanes), rows_(rows), limits_(limits), whole_(whole), ctx_(lanes), logits_(kVocab) {}
    std::uint32_t lanes() const override { return lanes_; }
    std::uint32_t rows_per_forward() const override { return rows_; }
    std::uint32_t max_positions() const override { return 4096; }
    bool prefill_emits_first() const override { return whole_; }
    bool supports_kv_recompute() const override { return true; }
    bool live_decode_weight_routes() const override { return live_weights; }
    bool supports_decode_independent_prompt_kv() const override { return live_weights; }

    bool live_weights = false;

    ForwardPromptRows forward_prompt_rows() const override { return limits_; }
    PromptPieceRule prompt_piece_rule() const override { return pieces; }
    PrefillGroupCapacity prompt_group_capacity() const override { return packed_capacity; }
    std::size_t packable_prompt_prefix(std::span<const CohortPrompt> members) const override {
        return packs_prompts ? members.size() : 0U;
    }
    void prefill_packed_prompts(std::span<const CohortPrompt> members) override {
        check(members.size() > 1U && members.size() <= packed_capacity.max_members_per_pass, "packed member budget");
        std::size_t rows = 0U;
        for (const auto& member : members) {
            append(member.lane, member.tokens, member.first);
            rows += member.tokens.size();
        }
        check(rows <= packed_capacity.max_rows_per_pass, "packed physical row budget");
        if (reject_forward) throw std::runtime_error("injected packed prefill failure");
        ++packed_passes;
        packed_rows += rows;
    }
    void prefill(std::uint32_t lane, std::span<const std::uint32_t> tokens, bool first) override {
        check(window_.empty(), "prefill with an open window");
        append(lane, tokens, first);
        ++prompt_passes;
        prompt_pass_rows += tokens.size();
    }
    std::uint32_t prefill_top(std::uint32_t lane) override { return next_id(ctx_.at(lane)); }
    void verify(std::span<const CohortGroup> groups, std::span<const std::uint32_t> tokens,
                std::span<std::uint32_t> top) override {
        check(window_.empty(), "verify with an open window");
        const auto prompt_step = std::exchange(phase_step_, 0U);
        if (prompt_step != 0U && prompt_step == decoder->steps() && !groups.empty()) {
            // The decode program of a phase step: the prompt program ran just before it (the step's first ids are
            // published between them), and both programs share the step's physical rows and members.
            const auto cap = limits_.co_forward_rows != 0U ? limits_.co_forward_rows : rows_;
            check(phase_prompt_rows_ + tokens.size() <= cap, "phase step within its physical row limit");
            check(limits_.members == 0U || phase_members_ + groups.size() <= limits_.members,
                  "phase step within its member limit");
            last_mixed_verify_rows = tokens.size();
            last_mixed_decode_lanes = groups.size();
            max_mixed_rows = std::max(max_mixed_rows, phase_prompt_rows_ + tokens.size());
            ++mixed_with_groups;
            if (std::exchange(reject_phase_verify, false)) throw std::runtime_error("injected decode program failure");
            decoder->advance_fake_clock(decode_program_ms);
        }
        run_groups(groups, tokens, top);
        check(tokens.size() <= rows_, "verify within rows_per_forward");
        for (const auto& group : groups) max_verify_rows = std::max(max_verify_rows, group.rows);
        ++forwards;
    }
    void verify_with_prompts(std::span<const CohortPrompt> prompts, std::span<const CohortGroup> groups,
                             std::span<const std::uint32_t> tokens, std::span<std::uint32_t> top) override {
        phase_step_ = 0U;
        check(window_.empty(), "mixed forward with an open window");
        check(!prompts.empty(), "a mixed forward carries prompt rows");
        std::size_t prompt = 0;
        for (const auto& m : prompts) {
            check(m.tokens.size() >= 1U && m.tokens.size() <= limits_.piece(m.first), "a piece within the lane limit");
            check(std::none_of(groups.begin(), groups.end(), [&](const CohortGroup& g) { return g.lane == m.lane; }),
                  "a prompt lane is not a verify group");
            append(m.lane, m.tokens, m.first);
            prompt += m.tokens.size();
            riding_rows += m.tokens.size();
        }
        check(prompt <= limits_.rows, "prompt rows within the forward limit");
        const auto cap = limits_.co_forward_rows != 0U ? limits_.co_forward_rows : rows_;
        check(prompt + tokens.size() <= cap, "mixed forward within its physical row limit");
        check(limits_.members == 0U || prompts.size() + groups.size() <= limits_.members,
              "mixed forward within its member limit");
        check(limits_.decode_windows || groups.size() == tokens.size(), "certain-row-only mixed pass");
        if (limits_.unified_verify_rows != 0U && tokens.size() > groups.size()) {
            const auto finals = static_cast<std::size_t>(std::ranges::count_if(prompts, &CohortPrompt::final));
            check(tokens.size() + finals <= limits_.unified_verify_rows, "mixed forward within its compact score limit");
        }
        if (reject_forward) throw std::runtime_error("injected co-forward failure");
        last_mixed_verify_rows = tokens.size();
        last_mixed_decode_lanes = groups.size();
        max_members = std::max(max_members, prompts.size());
        max_mixed_rows = std::max(max_mixed_rows, prompt + tokens.size());
        run_groups(groups, tokens, top);
        ++forwards;
        ++mixed_forwards;
        mixed_with_groups += groups.empty() ? 0U : 1U;
        if (decoder && limits_.phase_programs && groups.empty()) {
            decoder->advance_fake_clock(prompt_program_ms);
            phase_step_ = decoder->steps();
            phase_prompt_rows_ = prompt;
            phase_members_ = prompts.size();
        }
    }
    bool device_drafts() const override { return offer_drafts; }
    void propose(const CohortProposal& offer, std::vector<std::uint32_t>& ids, std::vector<double>& probability) override {
        auto ctx = ctx_.at(offer.lane);
        ctx.push_back(offer.pending);
        for (std::uint32_t i = 0; i < offer.room; ++i) {
            auto id = next_id(ctx);
            if (i == 1U && offer.position % 2U != 0U) id = (id + 1U) % kVocab;
            ids.push_back(id);
            probability.push_back(0.99);
            ctx.push_back(id);
        }
    }
    bool supports_final_logits() const override { return true; }
    std::span<const float> read_final_logits(std::uint32_t lane) override {
        std::fill(logits_.begin(), logits_.end(), 0.0F);
        const auto it = final_.find(lane);
        logits_.at(it != final_.end() ? it->second : next_id(ctx_.at(lane))) = 1.0F;
        return logits_;
    }
    void commit(std::span<const std::uint32_t> accept) override {
        check(accept.size() == window_.size(), "one keep count per group");
        for (std::size_t g = 0; g < window_.size() && g < accept.size(); ++g) {
            auto& c = ctx_.at(window_[g].first);
            c.insert(c.end(), window_[g].second.begin(), window_[g].second.begin() + accept[g]);
        }
        window_.clear();
        final_.clear();
    }
    void release(std::uint32_t lane) override { ctx_.at(lane).clear(); }
    void discard_verify() override {
        phase_step_ = 0U;
        window_.clear();
        final_.clear();
    }

    CohortDecoder* decoder = nullptr;
    double prompt_program_ms = 0.0, decode_program_ms = 0.0;
    bool reject_forward = false, offer_drafts = false, reject_phase_verify = false;
    bool packs_prompts = false;
    PrefillGroupCapacity packed_capacity{};
    std::size_t packed_passes = 0U, packed_rows = 0U;
    PromptPieceRule pieces{};
    std::size_t last_mixed_verify_rows = 0, last_mixed_decode_lanes = 0;
    std::size_t max_members = 0, max_mixed_rows = 0;
    std::uint32_t max_verify_rows = 0;
    std::uint64_t forwards = 0, mixed_forwards = 0, mixed_with_groups = 0, prompt_passes = 0, prompt_pass_rows = 0,
                  riding_rows = 0;

private:
    void append(std::uint32_t lane, std::span<const std::uint32_t> tokens, bool first) {
        if (first) ctx_.at(lane).clear();
        ctx_.at(lane).insert(ctx_[lane].end(), tokens.begin(), tokens.end());
    }
    void run_groups(std::span<const CohortGroup> groups, std::span<const std::uint32_t> tokens,
                    std::span<std::uint32_t> top) {
        std::size_t base = 0;
        for (const auto& g : groups) {
            std::vector<std::uint32_t> c = ctx_.at(g.lane);
            for (std::uint32_t i = 0; i < g.rows; ++i) {
                c.push_back(tokens[base + i]);
                top[base + i] = next_id(c);
            }
            window_.push_back({g.lane, std::vector<std::uint32_t>(tokens.begin() + static_cast<std::ptrdiff_t>(base),
                                                                  tokens.begin() + static_cast<std::ptrdiff_t>(base + g.rows))});
            final_[g.lane] = top[base + g.rows - 1U];
            base += g.rows;
        }
        check(base == tokens.size(), "verify tokens match the groups");
    }
    std::uint32_t lanes_, rows_;
    ForwardPromptRows limits_;
    bool whole_;
    std::uint64_t phase_step_ = 0U;  // only a verify in the same scheduler step can consume the prompt program
    std::size_t phase_prompt_rows_ = 0, phase_members_ = 0;
    std::vector<std::vector<std::uint32_t>> ctx_;
    std::vector<std::pair<std::uint32_t, std::vector<std::uint32_t>>> window_;
    std::map<std::uint32_t, std::uint32_t> final_;
    std::vector<float> logits_;
};

CohortRequest request(std::uint64_t id, std::uint32_t len, std::uint32_t max_tokens, std::uint32_t seed) {
    CohortRequest r;
    r.id = id;
    for (std::uint32_t k = 0; k < len; ++k) r.prompt.push_back((seed * 11U + k * 7U) % kVocab);
    r.max_tokens = max_tokens;
    return r;
}

void admit_ready_lane_during_backfill() {
    class BackfillBackend final : public MixBackend {
    public:
        BackfillBackend() : MixBackend(3U, 3U, {}, true) {}
        bool lazy_resident_lanes() const override { return true; }
        bool prefer_backed_lanes() const override { return true; }
        bool lane_backed(std::uint32_t lane) const override { return lane == 0U || (lane == 2U && ready_); }
        bool lane_pending(std::uint32_t lane) override {
            if (lane != 1U) return false;
            ready_ = true;
            return true;
        }
        void prepare_lane(std::uint32_t lane) override { prepared.push_back(lane); }
        std::vector<std::uint32_t> prepared;
    private:
        bool ready_ = false;
    } backend;
    CohortDecoder decoder(backend, {});
    decoder.submit(request(0U, 2U, 5U, 1U));
    decoder.step();
    decoder.submit(request(1U, 2U, 3U, 2U));
    decoder.step();
    check(backend.prepared == std::vector<std::uint32_t>{0U, 2U} && decoder.lazy_lane_pending() == 0U,
          "admission uses the lane installed by the pending probe in the same step");
    decoder.run();
    const auto results = decoder.take_finished();
    check(results.size() == 2U && std::ranges::all_of(results, [](const auto& result) {
        return result.error.empty() && result.ids == (result.id == 0U
            ? solo(request(0U, 2U, 5U, 1U)) : solo(request(1U, 2U, 3U, 2U)));
    }), "deferred backfill keeps solo IDs on both lanes");
}

// limits: 4 prompt rows per forward, 3 per lane, a prompt's first piece 1 row, prompts of at most 16 rows ride
constexpr ForwardPromptRows kLimits{4U, 3U, 1U, 16U};

// One decoding request first, then three arrivals while it decodes: two short prompts (ride) and a long one (passes).
void scenario(bool whole, bool on, bool draft, const std::string& name) {
    MixBackend be(4, 8, kLimits, whole);
    CohortConfig cfg;
    cfg.context_draft = draft;
    cfg.forward_prompts = on;
    cfg.prompt_slice = 8;
    cfg.prior = {10.0, 0.1, 0.1, 0.0};
    CohortDecoder dec(be, cfg);
    const CohortRequest a = request(1, 5, 40, 1), b = request(2, 12, 12, 2), c = request(3, 40, 10, 3),
                        d = request(4, 7, 9, 4);
    dec.submit(a);
    for (int i = 0; i < 3; ++i) dec.step();  // a decodes
    const auto passes_before = be.prompt_pass_rows;
    dec.submit(b);
    dec.submit(c);
    dec.submit(d);
    dec.run();
    std::map<std::uint64_t, CohortResult> res;
    for (auto& r : dec.take_finished()) res[r.id] = std::move(r);
    for (const auto* q : {&a, &b, &c, &d})
        check(res[q->id].error.empty() && res[q->id].ids == solo(*q), name + ": ids == solo for " + std::to_string(q->id));
    const std::uint64_t tail = whole ? 0U : 1U;  // the last prompt token is the first decode row unless whole
    if (on) {
        check(be.mixed_forwards > 0 && be.mixed_with_groups > 0, name + ": prompt rows rode in decode forwards");
        check(be.riding_rows == (b.prompt.size() - tail) + (d.prompt.size() - tail), name + ": the short prompts rode whole");
        check(be.prompt_pass_rows - passes_before == c.prompt.size() - tail, name + ": the long prompt kept its passes");
        check(dec.forward_prompt_rows() == be.riding_rows && dec.forward_prompt_passes() == be.mixed_forwards,
              name + ": decoder counters");
    } else {
        check(be.mixed_forwards == 0 && dec.forward_prompt_rows() == 0, name + ": off switch: no mixed forward");
        check(be.prompt_pass_rows - passes_before == (b.prompt.size() + c.prompt.size() + d.prompt.size()) - 3U * tail,
              name + ": off switch: every prompt in passes");
    }
}

void chunked_burst(bool whole, bool on) {
    // Wider mixed tile than the decode-only path, with a per-lane limit
    // below the batch budget so several long prompts share each pass.
    MixBackend be(4U, 4U, {11U, 5U, 3U, 4096U, 12U, 4U, false}, whole);
    CohortConfig cfg;
    cfg.forward_prompts = on;
    cfg.prompt_slice = 8U;
    cfg.prompt_share = 10.0;
    CohortDecoder dec(be, cfg);
    const auto anchor = request(1U, 5U, 65U, 1U);
    dec.submit(anchor);
    for (int i = 0; i < 3; ++i) dec.step();
    const auto passes_before = be.prompt_pass_rows;
    const auto late1 = request(2U, 40U, 4U, 2U);
    const auto late2 = request(3U, 31U, 3U, 3U);
    const auto late3 = request(4U, 28U, 2U, 4U);
    for (const auto* q : {&late1, &late2, &late3}) dec.submit(*q);
    const auto before = be.mixed_with_groups;
    for (int i = 0; i < 8; ++i) dec.step();
    if (on) check(be.mixed_with_groups == before + 8U, "a decoding request progresses on every burst step");
    dec.run();
    std::map<std::uint64_t, CohortResult> res;
    for (auto& r : dec.take_finished()) res[r.id] = std::move(r);
    for (const auto* q : {&anchor, &late1, &late2, &late3})
        check(res[q->id].error.empty() && res[q->id].ids == solo(*q), "chunked burst IDs equal isolated requests");
    if (on) {
        check(be.max_members >= 2U && be.max_mixed_rows == 12U, "several prompt chunks fill the mixed budget");
        check(be.prompt_pass_rows == passes_before, "the long burst has no separate prefill pass");
    } else {
        check(be.mixed_forwards == 0U && be.prompt_pass_rows > passes_before, "off switch preserves separate service");
    }
}

void pressure_recomputes_committed_rows(bool whole, bool live_weights = false, bool prompt_victim = false) {
    MixBackend be(3U, 8U, {}, whole);
    be.live_weights = live_weights;
    CohortConfig cfg;
    cfg.admission = QueueSelection::short_first;
    cfg.context_draft = false;
    cfg.forward_prompts = false;
    cfg.max_draft = 0U;
    cfg.prompt_slice = prompt_victim ? 1U : 8U;
    cfg.max_num_batched_tokens = 4U;
    cfg.position_bytes = 1U;
    cfg.memory_budget = 26U;
    CohortDecoder dec(be, cfg);

    // The older waiter cannot fit while the first request is live, even if it
    // displaces the younger request. The younger lane starts emitting meanwhile.
    const auto first = request(1U, 2U, prompt_victim ? 4U : 8U, 1U);
    const auto oldest_waiter = request(2U, prompt_victim ? 17U : 16U, 5U, 2U);
    const auto younger = prompt_victim ? request(3U, 12U, 2U, 3U) : request(3U, 2U, 12U, 3U);
    dec.submit(first);
    dec.step();
    dec.submit(oldest_waiter);
    dec.submit(younger);
    dec.run();

    const auto finished = dec.take_finished();
    check(finished.size() == 3U, "preemption completes each request once");
    const auto chunked = strix::envcfg::flag("STRIX_SERVE_CHUNKED_KV_RECOMPUTE", true, strix::EnvFlagMatch::exact);
    const bool preempt = strix::envcfg::flag("STRIX_SERVE_KV_PREEMPTION", true, strix::EnvFlagMatch::exact);
    if (!preempt || (live_weights && !prompt_victim)) {
        check(dec.preemptions() == 0U && dec.recomputed_kv_rows() == 0U,
              "a decode suffix spanning weight routes cannot be preempted");
    } else if (prompt_victim) {
        check(dec.preemptions() == 1U && dec.recomputed_kv_rows() > 0U &&
              dec.recomputed_kv_rows() < younger.prompt.size() && be.max_verify_rows == 1U,
              "a lane using live weights can rebuild its partial prompt without replaying decode");
    } else {
        check(dec.preemptions() == 1U && dec.recomputed_kv_rows() > younger.prompt.size() + 1U,
              "the oldest waiter displaces a decoding lane and rebuilds its prompt and decode suffix");
        if (!chunked) check(be.max_verify_rows == 1U, "recompute OFF uses one target row at a time");
        else if (unified_token_budget_enabled()) check(be.max_verify_rows == 4U, "recompute fills the shared token budget");
        else check(be.max_verify_rows > 1U && be.max_verify_rows <= be.rows_per_forward(),
                   "recompute follows the backend capacity with the shared budget OFF");
    }
    for (const auto* q : {&first, &oldest_waiter, &younger}) {
        const auto it = std::ranges::find(finished, q->id, &CohortResult::id);
        check(it != finished.end() && it->error.empty() && it->ids == solo(*q),
              "KV recompute preserves the complete output");
    }
}

// Saturation must cut prompts after buying the configured verification windows.
// The reserved prompt row still advances while a long-lived decoder keeps drafting.
void unified_token_budget() {
    const auto anchor = request(1U, 5U, 60U, 1U);
    const auto prompt = request(2U, 48U, 5U, 2U);
    const auto third = request(3U, 30U, 5U, 3U);
    const auto queued = request(4U, 18U, 4U, 4U);
    for (const bool unified : {false, true}) {
        MixBackend be(4U, 10U, {10U, 10U, 0U, 4096U, 10U, 4U, true}, true);
        be.offer_drafts = true;
        CohortConfig cfg;
        cfg.unified_token_budget = unified;
        cfg.max_num_batched_tokens = 6U;
        cfg.max_num_seqs = 3U;
        cfg.max_draft = 4U;
        cfg.verify_first_device_draft = true;
        cfg.context_draft = false;
        cfg.prior = {10.0, 0.1, 0.1, 0.0};
        CohortDecoder dec(be, cfg);
        dec.submit(anchor);
        dec.step();
        for (const auto* q : {&prompt, &third, &queued}) dec.submit(*q);
        dec.step();
        check(dec.live() == (unified ? 3U : 4U), "sequence cap applies only in the unified scheduler");
        check(unified ? be.last_mixed_verify_rows > 1U : be.last_mixed_verify_rows == 1U,
              "unified grants verification before filling the prompt tail");
        check(be.riding_rows != 0U, "prompt progress survives speculative demand");
        check(be.prompt_passes == 1U, "arriving prompts share the decoding forward");
        dec.run();
        check(be.max_mixed_rows <= (unified ? 6U : 10U), "mixed target tokens stay within the configured budget");
        if (unified)
            check(be.prompt_passes == 1U, "a partially read mixed prompt keeps its route at width one");
        const auto results = dec.take_finished();
        check(results.size() == 4U, "all requests finish under the sequence cap");
        for (const auto& result : results) {
            for (const auto* q : {&anchor, &prompt, &third, &queued}) {
                if (q->id == result.id)
                    check(result.error.empty() && result.ids == solo(*q), "unified windows preserve the solo IDs");
            }
        }
    }
}

void lane_speculation_with_prompt_rider() {
    const bool enabled = strix::envcfg::flag("STRIX_SERVE_CO_FORWARD_LANE_SPECULATION", false,
                                             strix::EnvFlagMatch::exact);
    for (const auto& [windows, budget, max_live, round_drafts] :
         {std::tuple{true, 6U, 2U, 0U}, std::tuple{false, 6U, 2U, 0U},
          std::tuple{true, 2U, 2U, 0U}, std::tuple{true, 6U, 1U, 0U}, std::tuple{true, 6U, 2U, 1U}}) {
        MixBackend be(2U, 8U, {8U, 8U, 0U, 4096U, 8U, 2U, windows}, true);
        be.offer_drafts = true;
        CohortConfig cfg;
        cfg.max_num_batched_tokens = budget;
        cfg.max_draft = round_drafts;
        cfg.context_draft = false;
        cfg.verify_first_device_draft = true;
        cfg.lane_speculation.enabled = true;
        cfg.lane_speculation.max_live = max_live;
        cfg.lane_speculation.max_rows = 4U;
        const auto anchor = request(1U, 2U, 20U, 1U);
        const auto prompt = request(2U, 16U, 7U, 2U);
        CohortDecoder dec(be, cfg);
        dec.submit(anchor);
        dec.step();
        dec.submit(prompt);
        const auto forwards = be.forwards;
        dec.step();
        const bool speculates = round_drafts != 0U || (enabled && windows && budget > 2U && max_live == 2U);
        check(be.last_mixed_decode_lanes == 1U && be.riding_rows != 0U && be.forwards == forwards + 1U,
              "lane speculation shares one forward with the arriving prompt");
        check((be.last_mixed_verify_rows > 1U) == speculates,
              "only the admitted lane policy buys drafts in the mixed forward");
        if (round_drafts != 0U)
            check(be.last_mixed_verify_rows <= 1U + round_drafts, "the mixed arm respects the ordinary draft depth");
        dec.run();
        const auto results = dec.take_finished();
        check(results.size() == 2U, "lane speculation and prompt rider finish");
        for (const auto& result : results)
            check(result.error.empty() && result.ids == solo(result.id == anchor.id ? anchor : prompt),
                  "lane speculation with a prompt rider preserves each solo stream");
    }
}

void separate_prefill_budget(bool unified, bool cuttable, unsigned prompt_size) {
    constexpr std::uint32_t budget = 6U;
    MixBackend be(3U, 12U, {}, true);
    be.offer_drafts = true;
    if (cuttable) be.pieces = {2U, 1U};
    CohortConfig cfg;
    cfg.forward_prompts = false;
    cfg.unified_token_budget = unified;
    cfg.max_num_batched_tokens = budget;
    cfg.prompt_slice = 64U;
    cfg.prompt_share = 0.0;
    cfg.max_draft = 5U;
    cfg.verify_first_device_draft = true;
    cfg.context_draft = false;
    cfg.prior = {10.0, 0.1, 0.1, 0.0};
    const auto anchor = request(1U, 2U, 50U, 1U);
    const auto prompt = request(2U, prompt_size, 8U, 5U);
    CohortDecoder dec(be, cfg);
    dec.submit(anchor);
    dec.step();
    dec.submit(prompt);
    const auto prompt_before = dec.prefill_rows();
    dec.step();
    const auto prefill = dec.prefill_rows() - prompt_before;
    const auto verify = dec.physical_rows();
    if (!unified) {
        check(prefill + verify > budget, "OFF preserves independent prefill and verify budgets");
    } else if (cuttable) {
        check(prefill == 4U && verify != 0U && prefill + verify <= budget,
              "separate prefill cuts only at a certified position and shares the token budget");
    } else if (prompt_size == budget) {
        check(prefill == budget && verify == 0U, "a full indivisible prefill takes the step by itself");
        dec.submit(request(3U, budget, 3U, 4U));
        dec.step();
        check(dec.prefill_rows() == prompt_before + prefill && dec.physical_rows() != 0U,
              "the decoder runs before another separate prefill");
    } else {
        check(prefill == prompt_size && verify != 0U && prefill + verify <= budget,
              "a separate prefill is charged before buying draft rows");
    }
    dec.run();
    for (const auto& result : dec.take_finished()) {
        const auto* expected = result.id == anchor.id ? &anchor : result.id == prompt.id ? &prompt : nullptr;
        if (expected) check(result.error.empty() && result.ids == solo(*expected), "separate prefill preserves IDs");
    }
}

void wide_unified_token_budget(std::uint32_t sequences, std::uint32_t budget, bool adaptive) {
    MixBackend be(sequences, budget, {budget, budget, 0U, 4096U, budget, sequences, true,
                                     budget, 8U, true}, true);
    be.offer_drafts = true;
    CohortConfig cfg;
    cfg.max_num_batched_tokens = budget;
    cfg.max_num_seqs = sequences;
    cfg.adaptive_prefill = adaptive;
    cfg.max_draft = 7U;
    cfg.verify_first_device_draft = true;
    cfg.context_draft = false;
    cfg.prior = {10.0, 0.1, 0.1, 0.0};
    CohortDecoder dec(be, cfg);
    std::vector<CohortRequest> requests;
    for (std::uint32_t lane = 0; lane + 1U < sequences; ++lane) {
        requests.push_back(request(lane, 1U, 30U, lane));
        dec.submit(requests.back());
    }
    dec.step();
    requests.push_back(request(sequences - 1U, budget + 18U, 4U, 11U));
    dec.submit(requests.back());
    dec.step();
    check(be.last_mixed_decode_lanes == sequences - 1U && be.last_mixed_verify_rows >= 2U * (sequences - 1U),
          "wide round issues every decoding lane and its first draft beside prefill");
    const auto spare = be.last_mixed_verify_rows < budget ? budget - be.last_mixed_verify_rows : 0U;
    const bool pace = adaptive && strix::env_flag_default_on("STRIX_SERVE_ADAPTIVE_PREFILL");
    const auto grant = pace ? (spare * spare + budget - 1U) / budget : spare;
    check(grant != 0U && be.max_mixed_rows == be.last_mixed_verify_rows + grant,
          "wide round grants the planned adaptive or full prompt tail without overshoot");
    dec.run();
    const auto results = dec.take_finished();
    check(results.size() == sequences, "all wide slots drain");
    for (const auto& result : results)
        check(result.error.empty() && result.ids == solo(requests.at(result.id)), "wide mixed IDs equal solo");
}

void partial_mixed_admission() {
    MixBackend be(4U, 8U, {8U, 2U, 0U, 16U, 8U, 2U, true}, true);
    CohortConfig cfg;
    cfg.prompt_slice = 4U;
    cfg.prompt_share = 0.0;
    CohortDecoder dec(be, cfg);
    const auto anchor = request(1U, 2U, 60U, 1U);
    const auto separate = request(2U, 24U, 1U, 2U);
    const auto first = request(3U, 13U, 1U, 3U);
    const auto second = request(4U, 13U, 1U, 4U);
    dec.submit(anchor);
    dec.step();
    for (const auto* q : {&separate, &first, &second}) dec.submit(*q);
    dec.step();
    check(be.riding_rows == 2U && be.last_mixed_decode_lanes == 1U,
          "an oversized prompt and extra slots do not block the compatible prompt");
    dec.run();
    check(be.riding_rows == first.prompt.size() + second.prompt.size() &&
          be.prompt_pass_rows == anchor.prompt.size() + separate.prompt.size(),
          "a partial prompt continues on its original route while the older separate prompt advances");
    const auto results = dec.take_finished();
    check(results.size() == 4U, "the restricted mixed forward drains every lane");
    for (const auto& result : results)
        for (const auto* q : {&anchor, &separate, &first, &second})
            if (q->id == result.id)
                check(result.error.empty() && result.ids == solo(*q), "split eligibility preserves the solo IDs");
}

void mixed_terminal_score_budget() {
    MixBackend be(4U, 12U, {12U, 12U, 0U, 4096U, 12U, 4U, true, 4U, 8U, true}, true);
    be.offer_drafts = true;
    CohortConfig cfg;
    cfg.adaptive_prefill = false;
    cfg.max_draft = 4U;
    cfg.verify_first_device_draft = true;
    cfg.context_draft = false;
    cfg.prior = {10.0, 0.1, 0.1, 0.0};
    CohortDecoder dec(be, cfg);
    const auto anchor = request(1U, 5U, 60U, 1U);
    const auto head = request(2U, 2U, 2U, 2U);
    const auto tail = request(3U, 18U, 3U, 3U);
    const auto single = request(4U, 1U, 4U, 4U);
    dec.submit(anchor);
    dec.step();
    for (const auto* q : {&head, &tail, &single}) dec.submit(*q);
    dec.step();
    check(be.last_mixed_verify_rows > 1U && be.riding_rows != 0U,
          "nonterminal prompt chunks leave compact scores available for drafts");
    dec.run();
    const auto results = dec.take_finished();
    check(results.size() == 4U, "terminal rows make progress under sustained draft demand");
    for (const auto& result : results)
        for (const auto* q : {&anchor, &head, &tail, &single})
            if (q->id == result.id)
                check(result.error.empty() && result.ids == solo(*q), "compact score caps preserve the solo IDs");
}

void phase_program_fixed_pieces() {
    const auto run = [](unsigned anchors, unsigned budget) {
        MixBackend be(5U, 5U, {.rows = 192U, .lane_rows = 192U, .prompt_rows = 4096U,
            .co_forward_rows = 197U, .members = 5U, .phase_programs = true}, true);
        be.pieces = {16U, 16U};
        CohortConfig cfg;
        cfg.prompt_slice = 192U;
        cfg.prompt_slice_decoding = 96U;
        cfg.max_num_batched_tokens = budget;
        cfg.short_first_rows = 0U;
        cfg.prompt_share = 0.0;
        CohortDecoder dec(be, cfg);
        be.decoder = &dec;
        for (unsigned i = 0; i < anchors; ++i) dec.submit(request(i + 1U, 20U, 32U, i + 1U));
        while (be.prompt_pass_rows + be.riding_rows < 20U * anchors) dec.step();
        auto prompt = request(10U, 145U, 2U, 19U);
        auto tail = request(11U, 112U, 2U, 23U);
        std::vector<std::uint64_t> cuts, tail_cuts;
        prompt.prefilled = [&](std::uint64_t rows) { cuts.push_back(rows); };
        tail.prefilled = [&](std::uint64_t rows) { tail_cuts.push_back(rows); };
        dec.submit(prompt);
        dec.submit(tail);
        dec.run();
        const auto results = dec.take_finished();
        check(results.size() == anchors + 2U && be.mixed_with_groups != 0U, "mixed and deferred phase programs finish");
        check(be.max_mixed_rows <= budget, "phase programs share the physical row budget");
        for (const auto& result : results) {
            check(result.error.empty(), "phase programs finish without errors");
            if (result.id == prompt.id) check(result.ids == solo(prompt), "fixed long-prompt ids match solo");
            if (result.id == tail.id) check(result.ids == solo(tail), "fixed short-tail ids match solo");
        }
        return std::pair{cuts, tail_cuts};
    };
    const auto ample = run(1U, 192U);
    check(ample == run(0U, 192U), "cold admission does not change per-prompt cuts");
    // A neighbour budget below the fixed piece may take a certified 32-aligned cut (reserved lookahead, certified mixed
    // prompt cuts): every cut still rises, is 32-aligned or the prompt end, leaves no 16-row tail and ends at the prompt.
    const auto tight = run(2U, 97U);
    const auto cuts_ok = [](const std::vector<std::uint64_t>& cuts, std::uint64_t total) {
        std::uint64_t prev = 0U;
        for (const auto cut : cuts) {
            if (cut <= prev || (cut != total && (cut % 32U != 0U || total - cut == 16U))) return false;
            prev = cut;
        }
        return !cuts.empty() && cuts.back() == total;
    };
    check(cuts_ok(tight.first, 145U) && cuts_ok(tight.second, 112U),
          "a neighbour budget may take a certified 32-aligned cut");
    check(ample.first == std::vector<std::uint64_t>{96U, 145U} &&
          ample.second == std::vector<std::uint64_t>{64U, 112U}, "cuts stay 32-aligned and avoid a 16-row tail");
}

void cold_prompt_packing() {
    const auto run = [](bool enabled, bool supported, std::uint32_t budget, bool fail = false) {
        MixBackend be(8U, 8U, {}, true);
        be.packs_prompts = supported;
        be.packed_capacity = {.members = 8U, .rows = 256U, .member_rows = 32U,
                              .max_rows_per_pass = 128U, .max_members_per_pass = 4U};
        CohortConfig cfg;
        cfg.pack_prompt_chunks = enabled;
        cfg.forward_prompts = false;
        cfg.prompt_slice = 32U;
        cfg.max_num_batched_tokens = budget;
        CohortDecoder dec(be, cfg);
        std::array<std::vector<std::uint64_t>, 8> cuts;
        std::vector<CohortRequest> requests;
        for (std::uint32_t i = 0; i < cuts.size(); ++i) {
            auto req = request(i, 70U + i, 5U, i + 1U);
            req.prefilled = [&, i](std::uint64_t rows) { cuts[i].push_back(rows); };
            requests.push_back(req);
            dec.submit(std::move(req));
        }
        be.reject_forward = fail;
        dec.step();
        if (fail) {
            const auto failed = dec.take_finished();
            check(failed.size() == 3U && std::ranges::all_of(failed, [](const auto& r) {
                return !r.error.empty() && r.ids.empty();
            }), "packed failure retires only the participants before publishing IDs");
            check(std::ranges::all_of(cuts, [](const auto& c) { return c.empty(); }), "failed rows are unpublished");
            for (const auto& r : failed) dec.submit(requests.at(r.id));
            be.reject_forward = false;
        } else if (enabled && supported && budget >= 64U) {
            const auto expected = std::min(budget / 32U, 4U);
            check(be.packed_passes == 1U && be.packed_rows == expected * 32U && dec.prompt_groups() == 1U &&
                  dec.grouped_prompts() == expected, "one cold pass uses the tighter row cap and publishes its receipt");
            check(static_cast<std::size_t>(std::ranges::count_if(cuts, [](const auto& c) { return !c.empty(); })) == expected,
                  "only packed lanes advance, with no first token yet");
        } else {
            check(be.packed_passes == 0U && dec.prefill_rows() == 32U, "single-piece fallback keeps making progress");
        }
        dec.run();
        const auto results = dec.take_finished();
        check(results.size() == requests.size(), "every concurrent request drains");
        for (const auto& result : results)
            check(result.error.empty() && result.ids == solo(requests.at(result.id)), "packed IDs equal solo");
        return cuts;
    };
    const auto solo_cuts = run(false, true, 96U);
    check(solo_cuts == run(true, true, 96U) && solo_cuts == run(true, true, 256U) &&
          solo_cuts == run(true, false, 96U) && solo_cuts == run(true, true, 48U) &&
          solo_cuts == run(true, true, 96U, true), "budget, support and retry preserve the solo piece boundaries");
}

void chunked_sampled_identity() {
    auto anchor = request(1U, 5U, 36U, 1U);
    auto prompt = request(2U, 17U, 7U, 2U);
    anchor.sampling = {.temperature = 0.6F, .seed = 42U};
    prompt.sampling = {.temperature = 0.6F, .seed = 43U};
    const auto run = [&](bool co_forward) {
        MixBackend be(2U, 2U, {6U, 5U, 0U, 4096U, 6U, 2U, false}, true);
        CohortConfig cfg;
        cfg.forward_prompts = co_forward;
        CohortDecoder dec(be, cfg);
        dec.submit(anchor);
        dec.step();
        dec.submit(prompt);
        dec.run();
        check((be.mixed_with_groups != 0U) == co_forward, "seeded lanes exercise the selected forward route");
        std::map<std::uint64_t, std::vector<std::uint32_t>> ids;
        for (auto& result : dec.take_finished()) {
            check(result.error.empty(), "sampled requests complete");
            ids.emplace(result.id, std::move(result.ids));
        }
        return ids;
    };
    const auto alternating = run(false);
    check(alternating.size() == 2U && alternating == run(true), "chunked service preserves seeded sample streams");
}

void chunked_prompt_only_and_failure() {
    MixBackend be(3U, 3U, {8U, 4U, 0U, 4096U, 8U, 3U, false}, true);
    CohortConfig cfg;
    cfg.prompt_slice = 8U;
    CohortDecoder dec(be, cfg);
    const auto a = request(1U, 12U, 5U, 1U), b = request(2U, 14U, 5U, 2U), c = request(3U, 3U, 4U, 3U);
    dec.submit(a);
    dec.submit(b);
    dec.step();
    check(be.mixed_forwards == 1U && be.mixed_with_groups == 0U && be.max_members == 2U &&
          dec.prefill_passes() == 1U, "simultaneous cold prompts share one budget and one prompt pass");
    dec.run();
    for (const auto& res : dec.take_finished())
        check(res.error.empty() && res.ids == solo(res.id == a.id ? a : b), "cold chunked IDs equal isolated requests");

    dec.submit(c);
    dec.step();
    dec.submit(b);
    be.reject_forward = true;
    dec.step();
    const auto failed = dec.take_finished();
    check(dec.idle() && failed.size() == 2U && std::ranges::all_of(failed, [](const auto& res) { return !res.error.empty(); }),
          "a failed mixed pass retires both the prompt and decode lanes");
    be.reject_forward = false;
    dec.submit(a);
    dec.run();
    const auto recovered = dec.take_finished();
    check(recovered.size() == 1U && recovered.front().ids == solo(a), "the next request reuses the failed lanes safely");
}

// A phase step whose decode program fails after its prompt program published: the rider keeps its committed piece
// and finishes as solo; only the decode lane fails with the round.
void phase_program_decode_failure() {
    MixBackend be(5U, 5U, {.rows = 192U, .lane_rows = 192U, .prompt_rows = 4096U,
        .co_forward_rows = 197U, .members = 5U, .phase_programs = true}, true);
    be.pieces = {16U, 16U};
    CohortConfig cfg;
    cfg.prompt_slice = 192U;
    cfg.prompt_slice_decoding = 96U;
    cfg.short_first_rows = 0U;
    cfg.prompt_share = 0.0;
    CohortDecoder dec(be, cfg);
    be.decoder = &dec;
    const auto anchor = request(1U, 20U, 32U, 1U);
    dec.submit(anchor);
    while (be.prompt_pass_rows + be.riding_rows < 20U) dec.step();
    const auto rider = request(10U, 145U, 2U, 19U);
    dec.submit(rider);
    be.reject_phase_verify = true;
    dec.run();
    check(!be.reject_phase_verify, "phase decode failure: the decode program failed after a prompt program");
    const auto results = dec.take_finished();
    check(results.size() == 2U, "phase decode failure: both requests end");
    for (const auto& r : results) {
        if (r.id == rider.id) check(r.error.empty() && r.ids == solo(rider), "phase decode failure: the rider finishes as solo");
        else check(!r.error.empty(), "phase decode failure: the decode lane fails with its round");
    }
}

void phase_program_receipt() {
    MixBackend be(4U, 4U, {.rows = 16U, .prompt_rows = 4096U,
        .co_forward_rows = 20U, .members = 4U, .phase_programs = true}, true);
    CohortConfig cfg;
    cfg.prompt_slice = 16U;
    cfg.max_draft = 0U;
    CohortDecoder dec(be, cfg);
    be.decoder = &dec;
    dec.set_fake_clock(1.0);
    const auto anchor = request(1U, 5U, 12U, 1U);
    dec.submit(anchor);
    dec.step();

    // Close a prompt-only call at the step boundary, then exercise rollback in the same step.
    const std::array<std::uint32_t, 1> tokens{9U};
    const std::array<CohortPrompt, 1> prompts{{{3U, tokens, true}}};
    be.verify_with_prompts(prompts, {}, {}, {});
    dec.step();
    check(be.mixed_with_groups == 0U, "a prompt-only step does not pair with the next decode");
    be.verify_with_prompts(prompts, {}, {}, {});
    be.discard_verify();
    const std::array<CohortGroup, 1> groups{{{2U, 1U}}};
    std::array<std::uint32_t, 1> top{};
    be.verify(groups, tokens, top);
    be.discard_verify();
    be.release(3U);
    check(be.mixed_with_groups == 0U, "rollback closes the mock phase before the next verify");

    be.prompt_program_ms = 3.0;
    be.decode_program_ms = 7.0;
    auto rider = request(2U, 4U, 2U, 2U);
    rider.prefilled = [&](std::uint64_t) { dec.advance_fake_clock(1000.0); };
    bool published_first = false;
    rider.publish = [&](std::span<const std::uint32_t>) {
        if (!std::exchange(published_first, true)) dec.advance_fake_clock(2000.0);
        return true;
    };
    dec.submit(rider);
    dec.step();
    check(published_first && be.mixed_with_groups == 1U && be.last_mixed_verify_rows == 1U,
          "the next combined step publishes its prompt and times both programs");
    dec.run();
    const auto results = dec.take_finished();
    check(results.size() == 2U, "phase receipt: both requests finish");
    for (const auto& result : results)
        check(result.error.empty() && result.ids == solo(result.id == rider.id ? rider : anchor),
              "phase receipt: IDs equal solo after prompt-only and rollback");
}

// No decoding lane: a fresh prompt never rides (prompt passes as today); the hook changes nothing for a lone request.
void lone_request(bool whole) {
    MixBackend be(2, 8, kLimits, whole);
    CohortConfig cfg;
    cfg.prompt_slice = 8;
    CohortDecoder dec(be, cfg);
    const CohortRequest a = request(7, 6, 12, 5);
    dec.submit(a);
    dec.run();
    auto res = dec.take_finished();
    check(res.size() == 1U && res[0].ids == solo(a), std::string("lone request ids == solo") + (whole ? " (whole)" : ""));
    check(be.mixed_forwards == 0, "lone request: no mixed forward");
}

// A full forward: 7 decoding lanes on 8 rows leave one row: a riding prompt advances one row per forward, drafts get none.
void tight_forward() {
    MixBackend be(8, 8, kLimits, false);
    CohortConfig cfg;
    cfg.prompt_slice = 8;
    cfg.prior = {10.0, 0.1, 0.1, 0.0};
    CohortDecoder dec(be, cfg);
    std::vector<CohortRequest> reqs;
    for (std::uint32_t i = 0; i < 7; ++i) reqs.push_back(request(20 + i, 3, 30, 10 + i));
    for (const auto& r : reqs) dec.submit(r);
    for (int i = 0; i < 4; ++i) dec.step();
    const CohortRequest late = request(40, 9, 6, 30);
    reqs.push_back(late);
    dec.submit(late);
    dec.run();
    std::map<std::uint64_t, CohortResult> res;
    for (auto& r : dec.take_finished()) res[r.id] = std::move(r);
    for (const auto& q : reqs) check(res[q.id].error.empty() && res[q.id].ids == solo(q), "tight forward ids == solo " + std::to_string(q.id));
    check(be.riding_rows >= late.prompt.size() - 1U, "tight forward: the late prompt rode");
}

struct PackedFixture {
    std::vector<std::uint32_t> reset, released, keep, tokens;
    std::vector<strix::session::SlotRows> groups;
    std::uint32_t expected_slots = 0, eager = 0;
    bool head = false;

    std::uint32_t vocab() const { return 1; }
    void configure_slots(std::uint32_t n) { expected_slots = n; }
    void reset_slot(std::uint32_t slot) { reset.push_back(slot); }
    void release_slot(std::uint32_t slot) { released.push_back(slot); }

    void forward_slots(std::span<const strix::session::SlotRows> g, std::span<const std::uint32_t> ids,
                       std::uint32_t n, std::span<std::uint32_t> top, bool want_head) {
        head = want_head;
        groups.assign(g.begin(), g.end());
        tokens.assign(ids.begin(), ids.end());
        eager = n;
        if (head) std::ranges::copy(ids, top.begin());
    }
    void commit_slots(std::span<const std::uint32_t> count) { keep.assign(count.begin(), count.end()); }
    void read_slot_logits(std::uint32_t row, std::span<float> logits) const {
        logits.front() = static_cast<float>(tokens.at(row));
    }
};

void packed_binding() {
    PackedFixture fixture;
    PackedSlotCohort backend(fixture, 3, 8, 16);
    const std::array<std::uint32_t, 2> prompt{6, 7};
    const std::array<CohortPrompt, 1> prompts{{{1, prompt, true}}};
    const std::array<CohortGroup, 2> groups{{{2, 2, true}, {0, 1, false}}};
    const std::array<std::uint32_t, 3> decode{8, 9, 10};
    std::array<std::uint32_t, 3> top{};
    backend.verify_with_prompts(prompts, groups, decode, top);
    check(fixture.expected_slots == 3 && fixture.eager == 1 && fixture.reset == std::vector<std::uint32_t>{1},
          "the packed binding resets only the first prompt lane and marks it eager");
    check(fixture.groups.size() == 3 && fixture.groups[0].slot == 1 && fixture.groups[1].slot == 2 &&
          fixture.groups[2].slot == 0 && fixture.tokens == std::vector<std::uint32_t>{6, 7, 8, 9, 10},
          "prompt groups, then decode groups occupy one packed forward");
    check(top == decode && backend.prefill_top(1) == 7 && backend.read_final_logits(1).front() == 7.0F
          && backend.read_row_logits(2, 0).front() == 8.0F && backend.read_final_logits(2).front() == 9.0F
          && backend.read_final_logits(0).front() == 10.0F, "packed scores retain their lane and window row");
    backend.release(1);
    const std::array<std::uint32_t, 2> keep{1, 1};
    backend.commit(keep);
    check(fixture.keep == std::vector<std::uint32_t>{1, 1} && fixture.released == std::vector<std::uint32_t>{1},
          "commit consumes the decode groups only even when a prompt releases");
    backend.set_prompt_passes({.emits_first = false});
    backend.prefill_group(prompts);
    check(!fixture.head && !backend.prefill_emits_first() && fixture.eager == 1,
          "held-back prompt pass omits its head and commits its rows");
    backend.verify_with_prompts(prompts, groups, decode, top);
    check(fixture.head && top == decode, "held-back mixed pass scores the decode rows");
    backend.commit(keep);
}

struct RetainedGdnFixture {
    using Control = strix::GdnRowSpanControl;
    struct Lane {
        float state = 0.0F;
        Control control;
        std::array<std::vector<float>, 2> operands;
    };
    std::array<Lane, 3> lanes;
    std::vector<strix::session::SlotRows> pending;

    static float serial_row(float state, float operand) { return state * 0.625F + operand; }
    static float committed(const Lane& lane) {
        auto state = lane.state;
        for (std::uint32_t r = 0; r < lane.control.pending_rows; ++r)
            state = serial_row(state, lane.operands[lane.control.pending_slot][r]);
        return state;
    }
    static std::uint32_t pick(float state) { return std::bit_cast<std::uint32_t>(state) % kVocab; }

    std::uint32_t vocab() const { return kVocab; }
    void configure_slots(std::uint32_t n) { check(n == lanes.size(), "GDN fixture slot count"); }
    void reset_slot(std::uint32_t slot) { lanes.at(slot) = {}; }
    void release_slot(std::uint32_t slot) { reset_slot(slot); }
    bool aborts_slot_windows() const { return true; }

    void forward_slots(std::span<const strix::session::SlotRows> groups, std::span<const std::uint32_t> tokens,
                       std::uint32_t eager, std::span<std::uint32_t> top) {
        check(eager == 0U && pending.empty(), "GDN fixture stages one decode window");
        pending.assign(groups.begin(), groups.end());
        std::size_t offset = 0;
        for (const auto& group : groups) {
            auto& lane = lanes[group.slot];
            lane.state = committed(lane);
            lane.control.pending_rows = 0U;
            auto& operands = lane.operands[lane.control.pending_slot ^ 1U];
            operands.clear();
            float state = lane.state;
            for (const auto id : tokens.subspan(offset, group.rows)) {
                operands.push_back(static_cast<float>(id));
                state = serial_row(state, operands.back());
                top[offset++] = pick(state);
            }
        }
    }
    void commit_slots(std::span<const std::uint32_t> keep) {
        check_slot_keeps("GDN fixture", pending, keep);
        for (std::size_t g = 0; g < keep.size(); ++g) {
            auto& lane = lanes[pending[g].slot];
            lane.control = strix::recur::commit_gdn_slot_prefix(lane.control, keep[g]);
        }
        pending.clear();
    }
};

void packed_recurrent_rollback() {
    RetainedGdnFixture fixture;
    PackedSlotCohort backend(fixture, 3, 8, 16);
    check(!backend.supports_final_logits() && backend.aborts_verify_lanes(),
          "packed picks-only engine supports lane rollback");
    // Seed independent prefixes, leaving retained operands for the next forward to consume.
    const std::array<CohortGroup, 3> seed_groups{{{0, 1}, {1, 1}, {2, 1}}};
    const std::array<std::uint32_t, 3> seed{3, 5, 11};
    std::array<std::uint32_t, 3> seed_top{};
    backend.verify(seed_groups, seed, seed_top);
    backend.commit(std::array<std::uint32_t, 3>{1, 1, 1});
    std::array<float, 3> serial{3.0F, 5.0F, 11.0F};

    // Stage in a different lane order and accept partial, zero, and full windows.
    const std::array<CohortGroup, 3> groups{{{2, 3}, {0, 1}, {1, 2}}};
    const std::array<std::uint32_t, 6> ids{7, 17, 29, 23, 13, 19};
    std::array<std::uint32_t, 6> top{};
    backend.verify(groups, ids, top);
    const std::array<std::uint32_t, 3> keep{2, 0, 2};
    std::size_t offset = 0;
    for (std::size_t g = 0; g < groups.size(); ++g) {
        auto& expected = serial[groups[g].lane];
        auto staged = expected;
        for (std::uint32_t r = 0; r < groups[g].rows; ++r) {
            staged = RetainedGdnFixture::serial_row(staged, static_cast<float>(ids[offset]));
            check(top[offset++] == RetainedGdnFixture::pick(staged), "packed GDN pick matches the serial row");
            if (r < keep[g]) expected = staged;
        }
    }
    try {
        backend.commit(std::array<std::uint32_t, 3>{2, 0, 3});
        check(false, "late invalid keep is rejected");
    } catch (const std::invalid_argument&) {
        for (const auto& lane : fixture.lanes)
            check(lane.control.pending_rows == 0U && lane.control.pending_slot == 1U,
                  "invalid commit does not publish another lane's operands");
    }
    backend.commit(keep);
    for (std::size_t l = 0; l < serial.size(); ++l)
        check(std::bit_cast<std::uint32_t>(RetainedGdnFixture::committed(fixture.lanes[l])) ==
              std::bit_cast<std::uint32_t>(serial[l]), "GDN committed state bits match the serial prefix");
    check(fixture.lanes[0].control.pending_slot == 1U && fixture.lanes[0].control.pending_rows == 0U,
          "zero keep never publishes the tentative operand bank");

    const std::array<std::uint32_t, 3> next{21, 15, 9};
    backend.verify(seed_groups, next, seed_top);
    for (std::size_t l = 0; l < serial.size(); ++l) {
        const auto state = RetainedGdnFixture::serial_row(serial[l], static_cast<float>(next[l]));
        check(seed_top[l] == RetainedGdnFixture::pick(state), "next packed GDN round matches serial continuation");
    }
    backend.discard_verify();
    for (std::size_t l = 0; l < serial.size(); ++l)
        check(std::bit_cast<std::uint32_t>(RetainedGdnFixture::committed(fixture.lanes[l])) ==
              std::bit_cast<std::uint32_t>(serial[l]), "discard_verify restores every tentative suffix");
}

void reuse_kv_block() {
    strix::session::KvBlockPool<int> pool;
    pool.set_capacity(2);
    int allocs = 0;
    const auto allocate = [&] { return ++allocs; };
    const auto a = pool.acquire(allocate);
    const auto b = pool.acquire(allocate);
    check(a != b && pool[a] == 1 && pool[b] == 2, "live KV blocks have distinct physical owners");
    try {
        (void)pool.acquire(allocate);
        check(false, "the KV pool refuses above capacity");
    } catch (const std::runtime_error&) {
    }
    pool.release(a);
    check(pool.acquire(allocate) == a && allocs == 2, "a released block is reused without an allocation");
}


}  // namespace

// Generic phase programs (PhaseProgram): a backend that offers only its two programs (prefill, verify). Its first id
// lives in a prefill scratch that the verify pass overwrites, so a step that read it after the decode program fails.
class PhaseLaneBackend final : public CohortBackend {
public:
    PhaseLaneBackend(std::uint32_t lanes, std::uint32_t rows, bool whole) : lanes_(lanes), rows_(rows), whole_(whole),
        ctx_(lanes) {}
    std::uint32_t lanes() const override { return lanes_; }
    std::uint32_t rows_per_forward() const override { return rows_; }
    std::uint32_t max_positions() const override { return 4096U; }
    bool prefill_emits_first() const override { return whole_; }
    PhaseProgram phase_program() const override { return program; }
    void prefill(std::uint32_t lane, std::span<const std::uint32_t> tokens, bool first) override {
        check(window_.empty(), "phase lane: prefill with an open window");
        if (first) ctx_.at(lane).clear();
        ctx_.at(lane).insert(ctx_[lane].end(), tokens.begin(), tokens.end());
        scratch_lane_ = lane;
        scratch_pick_ = next_id(ctx_[lane]);
        ++prompt_calls;
        verifies_since_prompt = 0;
        max_piece = std::max<std::size_t>(max_piece, tokens.size());
    }
    std::uint32_t prefill_top(std::uint32_t lane) override {
        check(whole_ && lane == scratch_lane_, "phase lane: the first id is read from its own prefill");
        return scratch_pick_;
    }
    void verify(std::span<const CohortGroup> groups, std::span<const std::uint32_t> tokens,
                std::span<std::uint32_t> top) override {
        check(window_.empty(), "phase lane: verify with an open window");
        scratch_lane_ = kNoLane;  // the decode program reuses the prefill scratch
        ++verifies_since_prompt;
        std::size_t base = 0;
        for (const auto& g : groups) {
            auto c = ctx_.at(g.lane);
            for (std::uint32_t i = 0; i < g.rows; ++i) {
                c.push_back(tokens[base + i]);
                top[base + i] = next_id(c);
            }
            window_.push_back({g.lane, std::vector<std::uint32_t>(tokens.begin() + static_cast<std::ptrdiff_t>(base),
                                                                  tokens.begin() + static_cast<std::ptrdiff_t>(base + g.rows))});
            base += g.rows;
        }
        check(base == tokens.size(), "phase lane: verify tokens match the groups");
    }
    void verify_with_prompts(std::span<const CohortPrompt> prompts, std::span<const CohortGroup> groups,
                             std::span<const std::uint32_t> tokens, std::span<std::uint32_t> top) override {
        if (!prompts.empty()) ++rider_calls;
        CohortBackend::verify_with_prompts(prompts, groups, tokens, top);
    }
    void commit(std::span<const std::uint32_t> keep) override {
        check(keep.size() == window_.size(), "phase lane: one keep count per group");
        for (std::size_t g = 0; g < window_.size(); ++g) {
            auto& c = ctx_.at(window_[g].first);
            c.insert(c.end(), window_[g].second.begin(), window_[g].second.begin() + keep[g]);
        }
        window_.clear();
    }
    void release(std::uint32_t lane) override { ctx_.at(lane).clear(); }

    PhaseProgram program{};
    std::uint64_t prompt_calls = 0, rider_calls = 0, verifies_since_prompt = 0;
    std::size_t max_piece = 0;

private:
    static constexpr std::uint32_t kNoLane = ~0U;
    std::uint32_t lanes_, rows_;
    bool whole_;
    std::vector<std::vector<std::uint32_t>> ctx_;
    std::vector<std::pair<std::uint32_t, std::vector<std::uint32_t>>> window_;
    std::uint32_t scratch_lane_ = kNoLane, scratch_pick_ = 0;
};

// A packed slot engine whose prompt rows and verify rows never share a forward (a fused pass is refused), so only the
// phase programs (or separate prompt passes) can serve a prompt beside a decoding lane.
struct PhaseSlots {
    std::vector<std::vector<std::uint32_t>> ctx;
    std::vector<std::pair<std::uint32_t, std::vector<std::uint32_t>>> staged;
    std::uint64_t prompt_forwards = 0, verify_forwards = 0;
    std::uint32_t vocab() const { return kVocab; }
    void configure_slots(std::uint32_t n) { ctx.assign(n, {}); }
    void reset_slot(std::uint32_t slot) { ctx.at(slot).clear(); }
    void release_slot(std::uint32_t slot) { ctx.at(slot).clear(); }
    void forward_slots(std::span<const strix::session::SlotRows> groups, std::span<const std::uint32_t> ids,
                       std::uint32_t eager, std::span<std::uint32_t> picks) {
        check(staged.empty(), "phase slots: one staged window");
        check(eager == 0U || eager == groups.size(), "phase slots: no fused prompt and verify rows");
        ++(eager != 0U ? prompt_forwards : verify_forwards);
        std::size_t off = 0;
        for (std::size_t k = 0; k < groups.size(); ++k) {
            auto c = ctx.at(groups[k].slot);
            const auto first = off;
            for (std::uint32_t r = 0; r < groups[k].rows; ++r, ++off) {
                c.push_back(ids[off]);
                picks[off] = next_id(c);
            }
            if (k < eager) ctx[groups[k].slot] = std::move(c);
            else staged.push_back({groups[k].slot, std::vector<std::uint32_t>(ids.begin() + static_cast<std::ptrdiff_t>(first),
                                                                              ids.begin() + static_cast<std::ptrdiff_t>(off))});
        }
    }
    void commit_slots(std::span<const std::uint32_t> keep) {
        check(keep.size() == staged.size(), "phase slots: one keep count per staged group");
        for (std::size_t g = 0; g < staged.size(); ++g) {
            auto& c = ctx.at(staged[g].first);
            c.insert(c.end(), staged[g].second.begin(), staged[g].second.begin() + keep[g]);
        }
        staged.clear();
    }
};

void phase_program_combined_limit() {
    PhaseLaneBackend be(4U, 2U, true);
    be.program = {.enabled = true, .piece_rows = 4U};
    const std::array<std::uint32_t, 3> prompt{7U, 8U, 9U};
    const std::array<CohortPrompt, 2> prompts{{{1U, std::span(prompt).first(2U), true}, {2U, prompt, true}}};
    const std::array<std::uint32_t, 2> tokens{1U, 2U};
    std::array<std::uint32_t, 2> top{};
    CohortGroup group{0U, 2U};
    bool rejected = false;
    try {
        be.verify_with_prompts(prompts, std::span(&group, 1U), tokens, top);
    } catch (const std::invalid_argument&) {
        rejected = true;
    }
    check(rejected && be.prompt_calls == 0U && !be.phase_reply(1U) && !be.phase_reply(2U),
          "combined limit: one extra row is rejected before either program runs");
    group.rows = 1U;
    be.verify_with_prompts(prompts, std::span(&group, 1U), std::span(tokens).first(1U), std::span(top).first(1U));
    check(be.prompt_calls == 2U && be.verifies_since_prompt == 1U && be.phase_reply(1U) && be.phase_reply(2U),
          "combined limit: exactly six rows run both programs and preserve the prompt replies");
    be.commit(std::array<std::uint32_t, 1>{1U});
}

// Staggered arrivals: one request decodes, a long prompt and a short one arrive while it does. kind 0: generic
// backend, the prompt emits the first id; 1: generic, the last prompt token is the first decode row; 2: PackedSlotCohort.
void phase_program_staggered(int kind, bool on) {
    const auto name = std::string("generic phase programs kind ") + std::to_string(kind) + (on ? " on" : " off");
    const auto a = request(1U, 5U, 40U, 1U), b = request(2U, 37U, 6U, 2U), c = request(3U, 3U, 6U, 3U);
    PhaseLaneBackend lane_be(4U, 8U, kind == 0);
    lane_be.program.enabled = on;
    PhaseSlots slots;
    PackedSlotCohort packed(slots, 4U, 8U, 4096U);
    packed.set_prompt_passes({.ride = false});
    packed.set_phase_program({.enabled = on});
    CohortBackend& be = kind == 2 ? static_cast<CohortBackend&>(packed) : lane_be;
    check(be.forward_prompt_rows().phase_programs == on, name + ": the trait derives the step limits");
    CohortConfig cfg;
    cfg.prompt_slice = 8U;
    CohortDecoder dec(be, cfg);
    // A late prompt's first id is published before any decode program runs after its last piece (the decode rows
    // of its step are not on its first-token path).
    std::uint64_t late_firsts = 0, late_firsts_after_verify = 0;
    const auto first_watch = [&](CohortRequest& r) {
        r.publish = [&, seen = false](std::span<const std::uint32_t>) mutable {
            if (!std::exchange(seen, true)) {
                ++late_firsts;
                if (kind == 0 && lane_be.verifies_since_prompt != 0U) ++late_firsts_after_verify;
            }
            return true;
        };
    };
    auto b_watched = b, c_watched = c;
    first_watch(b_watched);
    first_watch(c_watched);
    dec.submit(a);
    for (int i = 0; i < 3; ++i) dec.step();
    dec.submit(b_watched);
    dec.step();
    dec.submit(c_watched);
    dec.run();
    check(late_firsts == 2U && late_firsts_after_verify == 0U, name + ": a late first id precedes the decode program");
    const auto results = dec.take_finished();
    check(results.size() == 3U, name + ": every request finishes");
    for (const auto& r : results) {
        const auto& q = r.id == a.id ? a : r.id == b.id ? b : c;
        check(r.error.empty() && r.ids == solo(q), name + ": ids == solo for " + std::to_string(r.id));
    }
    if (on) {
        const bool mixed = kind == 2 || lane_be.rider_calls != 0U;  // packed: forward_prompt_passes counts its phase steps
        check(dec.forward_prompt_passes() >= 4U && mixed, name + ": prompt pieces ran in decode steps");
        if (kind != 2) check(lane_be.max_piece <= 8U, name + ": a piece is one solo prefill call");
    } else {
        check(dec.forward_prompt_passes() == 0U && lane_be.rider_calls == 0U,
              name + ": off: prompts keep passes of their own");
    }
}

// The identity helper an engine fixture runs: a co-forward step equals its programs called one by one.
void phase_program_identity_helper() {
    const auto seed = [](CohortBackend& be) {
        const std::array<std::uint32_t, 3> prompt{4U, 9U, 2U};
        be.prefill(0U, prompt, true);
        const std::array<CohortGroup, 1> groups{{{0U, 1U}}};
        const std::array<std::uint32_t, 1> tokens{7U};
        std::array<std::uint32_t, 1> top{};
        be.verify(groups, tokens, top);
        be.commit(std::array<std::uint32_t, 1>{1U});
    };
    const std::array<std::uint32_t, 5> prompt{3U, 1U, 4U, 1U, 5U};
    const std::array<CohortPrompt, 1> prompts{{{1U, prompt, true, 64U, true, 5U}}};
    const std::array<CohortGroup, 1> groups{{{0U, 2U}}};
    const std::array<std::uint32_t, 2> tokens{8U, 6U};
    PhaseLaneBackend solo_be(2U, 8U, true), step_be(2U, 8U, true);
    solo_be.program.enabled = step_be.program.enabled = true;
    seed(solo_be);
    seed(step_be);
    const auto lane_identity = phase_program_identity(solo_be, step_be, prompts, groups, tokens);
    check(lane_identity.equal() && lane_identity.step_firsts.size() == 1U, "identity helper: generic backend");
    PhaseSlots solo_slots, step_slots;
    PackedSlotCohort solo_packed(solo_slots, 2U, 8U, 64U), step_packed(step_slots, 2U, 8U, 64U);
    for (auto* p : {&solo_packed, &step_packed}) {
        p->set_prompt_passes({.ride = false});
        p->set_phase_program({.enabled = true});
        seed(*p);
    }
    const auto packed_identity = phase_program_identity(solo_packed, step_packed, prompts, groups, tokens);
    check(packed_identity.equal() && step_packed.phase_reply(1U) != nullptr, "identity helper: packed slot cohort");
}

// The shared switch: FAST / TURBO with STRIX_SERVE_CO_FORWARD=1 only; EXACT and quality never bind it.
void co_forward_switch() {
    namespace pf = strix::profile;
    const auto env = [](const char* value) {
        return pf::Lookup([value](const char* key) -> const char* {
            return std::string_view(key) == kCoForwardControl ? value : nullptr;
        });
    };
    check(!co_forward_requested(pf::Name::standard, env("1")), "switch: EXACT never binds co-forward");
    check(!co_forward_requested(pf::Name::quality, env("1")), "switch: quality never binds co-forward");
    check(co_forward_requested(pf::Name::fast, env("1")) && co_forward_requested(pf::Name::turbo, env("1")),
          "switch: FAST and TURBO bind on =1");
    check(!co_forward_requested(pf::Name::fast, env(nullptr)) && !co_forward_requested(pf::Name::turbo, env("0")),
          "switch: no default column, =0 off");
    const auto program = co_forward_phase_program(pf::Name::fast, {.piece_rows = 64U}, env("1"));
    check(program.enabled && program.piece_rows == 64U, "switch: the engine's bounds pass through");
}

// The round plan of the GDN accepted-prefix control: taken once, by value, before the first layer; later changes of the
// mapped word (the next round's commit) do not reach a planned round; disabled = no plan, the mapped word is read.
void gdn_round_control_plan() {
    using strix::GdnRowSpanControl;
    namespace recur = strix::recur;
    GdnRowSpanControl mapped{3U, 1U};
    const auto off = recur::plan_gdn_round_control(false, mapped);
    check(!off.has_value(), "plan off: no snapshot");
    const auto none = recur::bind_gdn_segment_control(&mapped, nullptr);
    check(none.mapped == &mapped, "plan off: segment reads the mapped word");
    const auto plan = recur::plan_gdn_round_control(true, mapped);
    check(plan.has_value() && plan->pending_rows == 3U && plan->pending_slot == 1U, "plan on: snapshot equals the mapped word");
    mapped = recur::commit_gdn_slot_prefix(mapped, 2U);  // the next commit lands after the round
    check(plan->pending_rows == 3U && plan->pending_slot == 1U, "planned round keeps its control");
    // Every layer of the round binds the same values as the incumbent per-layer read of the unchanged word.
    const GdnRowSpanControl before{3U, 1U};
    for (unsigned layer = 0; layer < 48U; ++layer) {
        const auto bound = recur::bind_gdn_segment_control(&mapped, &*plan);
        check(bound.mapped == nullptr && bound.value.pending_rows == before.pending_rows &&
                  bound.value.pending_slot == before.pending_slot,
              "plan on: every layer sees the planned control by value");
    }
}

int main(int argc, char** argv) {
    if (argc == 2 && std::string_view(argv[1]) == "--phase-receipt") {
        phase_program_receipt();
        return failures == 0 ? 0 : 1;
    }
    for (const bool whole : {false, true})
        for (const bool on : {true, false})
            for (const bool draft : {true, false})
                scenario(whole, on, draft, std::string(whole ? "whole" : "decode-row") + (on ? " on" : " off") +
                                               (draft ? " drafts" : " plain"));
    gdn_round_control_plan();
    lone_request(false);
    lone_request(true);
    tight_forward();
    for (bool whole : {false, true})
        for (bool on : {false, true}) chunked_burst(whole, on);
    chunked_prompt_only_and_failure();
    chunked_sampled_identity();
    phase_program_fixed_pieces();
    phase_program_decode_failure();
    phase_program_combined_limit();
    for (const int kind : {0, 1, 2})
        for (const bool on : {true, false}) phase_program_staggered(kind, on);
    phase_program_identity_helper();
    co_forward_switch();
    admit_ready_lane_during_backfill();
    cold_prompt_packing();
    for (bool whole : {false, true}) {
        pressure_recomputes_committed_rows(whole);
        pressure_recomputes_committed_rows(whole, true);
        pressure_recomputes_committed_rows(whole, true, true);
    }
    unified_token_budget();
    lane_speculation_with_prompt_rider();
    separate_prefill_budget(false, false, 4U);
    separate_prefill_budget(true, false, 4U);
    separate_prefill_budget(true, false, 6U);
    separate_prefill_budget(true, true, 12U);
    partial_mixed_admission();
    mixed_terminal_score_budget();
    wide_unified_token_budget(64U, 512U, false);
    wide_unified_token_budget(64U, 512U, true);
    wide_unified_token_budget(128U, 1024U, false);
    wide_unified_token_budget(256U, 1024U, false);
    wide_unified_token_budget(256U, 1024U, true);
    packed_binding();
    packed_recurrent_rollback();
    reuse_kv_block();
    if (failures != 0) {
        std::cerr << failures << " failure(s)\n";
        return 1;
    }
    std::cout << "cohort forward prompts tests: PASS\n";
    return 0;
}
