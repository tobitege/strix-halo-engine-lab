// Host test of the Hy4 slot binding (src/hy4/hip/hy4_hip_rows.hpp rows::SlotEngine over a forward with the slot contract,
// driven by the shared packed slot cohort strix/serve/packed_slot_cohort.hpp with prompt passes of their own
// (PackedPromptPasses), the shared per-lane MTP drafts strix/serve/slot_mtp_drafts.hpp and the shared multi-request
// decoder, select_by_live on as served): with a
// deterministic host forward that keeps the slot contract of hipbind::Forward (prompt pieces commit, rows passes keep a
// window until commit_slots, greedy on the slot's own history, next-token block rows with device-style ids), every
// request's ids at C1 / C4 / C8, drafts off and on (MTP chain per lane), equal its greedy reference; the slot pass's
// greedy ids reach the decoder through read_top (top == nullptr) and the MTP rows' through their own ids.
#include "hy4/hip/hy4_hip_rows.hpp"
#include "strix/serve/packed_slot_cohort.hpp"
#include "strix/serve/slot_mtp_drafts.hpp"

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <span>
#include <stdexcept>
#include <string_view>
#include <vector>

#define CHECK(c) do { if (!(c)) { std::fprintf(stderr, "FAIL %s:%d %s\n", __FILE__, __LINE__, #c); std::exit(1); } } while (0)

namespace {
namespace ss = strix::session;
namespace sv = strix::serve;
namespace rows = strix::hy4::hipbind::rows;

constexpr std::uint32_t kVocab = 1000, kHidden = 4, kVerifyRows = 8, kContext = 1024;

// The host "model": the next greedy id after a history. Most positions follow the pattern the fake drafter predicts
// ((last * 7 + 3) % vocab), every fourth (by history hash) does not, so drafts are accepted and rejected.
std::uint32_t model_next(std::span<const std::uint32_t> h) {
    std::uint64_t x = 1469598103934665603ULL;
    for (const auto t : h) x = (x ^ t) * 1099511628211ULL;
    if (x % 4U == 0U) return static_cast<std::uint32_t>((x >> 17U) % kVocab);
    return (h.back() * 7U + 3U) % kVocab;
}

class FakeForward {
public:
    struct Cfg { std::uint32_t hidden = kHidden, vocab = kVocab; };
    struct NextnOut {
        const std::uint32_t* top = nullptr;
        const float* hidden_pre = nullptr;
        const float* hidden_post = nullptr;
    };
    static constexpr std::uint32_t kNextnRows = 32;
    explicit FakeForward(bool wide = false) : wide_(wide) {}

    [[nodiscard]] const Cfg& config() const { return cfg_; }
    [[nodiscard]] std::uint32_t max_positions() const { return kContext; }
    void configure_slots(std::uint32_t n, std::uint32_t cap) {
        hist_.assign(n, {});
        book_.configure(n, kContext, wide_ ? rows::serve_verify_rows(n) : kVerifyRows);
        cap_ = cap;
        ++configured;
    }
    void reset_slot(std::uint32_t s) {
        book_.reset(s);
        hist_.at(s).clear();
    }
    const float* forward_slots(const ss::SlotRows* g, std::uint32_t n, const std::uint32_t* toks, std::uint32_t eager) {
        CHECK(book_.pending().empty());
        const bool prompt = n == 1U && eager == 1U;
        if (n > 1U && eager == n) ++grouped_prompts;
        if (eager != 0U && eager < n) ++mixed_passes;
        const auto& plan = book_.plan(g, n, prompt ? cap_ : 0U);
        const auto R = book_.planned_rows();
        if (!prompt) {
            ++passes;
            if (n > 1U) ++multi_passes;
            max_groups = std::max<std::uint32_t>(max_groups, n);
        }
        if (prompt) ++prompt_passes;
        widest_prompt = prompt ? std::max(widest_prompt, R) : widest_prompt;
        if (eager == 0U) widest_verify = std::max(widest_verify, R);
        greedy_.assign(R, 0U);
        hidden_.assign(std::size_t{R} * kHidden, 0.0F);
        logits_.assign(std::size_t{R} * kVocab, 0.0F);
        for (const auto& gr : plan) {
            auto& h = hist_.at(gr.slot);
            CHECK(h.size() == gr.pos0);
            for (std::uint32_t i = 0; i < gr.rows; ++i) {
                const std::uint32_t r = gr.row0 + i;
                CHECK(toks[r] < kVocab);
                h.push_back(toks[r]);
                greedy_[r] = model_next(h);
                logits_[std::size_t{r} * kVocab + greedy_[r]] = 1.0F;
                hidden_[std::size_t{r} * kHidden] = static_cast<float>(gr.slot);
                hidden_[std::size_t{r} * kHidden + 1U] = static_cast<float>(gr.pos0 + i);
            }
        }
        if (prompt) slot_last_.assign(logits_.end() - kVocab, logits_.end());
        book_.finish_eager(eager);
        return hidden_.data();
    }
    void commit_slots(const std::uint32_t* accept) {
        book_.check_accept(accept);
        const auto& p = book_.pending();
        for (std::size_t i = 0; i < p.size(); ++i) hist_.at(p[i].slot).resize(p[i].pos0 + accept[i]);
        book_.commit(accept);
    }
    void bind_slot(std::uint32_t s) { bound = s; }
    void mtp_slot_rows(std::span<const strix::hy4::hipbind::Forward::MtpSlotRow> rows, bool post) {
        CHECK(post);
        ++round_draft_passes;
        for (const auto& row : rows) {
            const auto token = row.dev_id ? *row.dev_id : row.host_id;
            if (row.top_out) *row.top_out = (token * 7U + 3U) % kVocab;
            if (row.hidden_out && row.hidden_out != row.hidden)
                std::copy_n(row.hidden, kHidden, row.hidden_out);
        }
    }
    std::uint32_t* mtp_round_feed() { return feed_; }
    void mtp_round_read(std::uint32_t count, std::uint32_t* host) {
        std::copy_n(feed_, count, host);
    }
    [[nodiscard]] std::span<const std::uint32_t> rows_greedy() const { return greedy_; }
    [[nodiscard]] const float* rows_logits_device() const { return logits_.data(); }
    [[nodiscard]] const std::vector<float>& slot_prompt_logits() const { return slot_last_; }
    [[nodiscard]] bool has_nextn() const { return true; }
    NextnOut nextn_rows(const std::uint32_t* tokens, const float* hidden, std::uint32_t n, std::uint32_t, bool, std::uint32_t = ~0U) {
        CHECK(n >= 1U && n <= kNextnRows);
        auto& o = nextn_.emplace_back();  // stable until the test ends (a chain reads its rows later)
        o.top.resize(n);
        o.post.assign(hidden, hidden + std::size_t{n} * kHidden);
        for (std::uint32_t r = 0; r < n; ++r) o.top[r] = (tokens[r] * 7U + 3U) % kVocab;
        ++nextn_calls;
        return {o.top.data(), o.post.data(), o.post.data()};
    }
    float* alloc_f32(std::size_t n) { return buffers_.emplace_back(std::make_unique<float[]>(n)).get(); }
    void free_f32(float*) noexcept {}
    void copy_f32_async(float* d, const float* s, std::size_t n) { std::memcpy(d, s, n * sizeof(float)); }
    void read_ids(const std::uint32_t* d, std::uint32_t n, std::uint32_t* h) { std::memcpy(h, d, n * sizeof(std::uint32_t)); }
    void read_f32(const float* d, std::size_t n, float* h) { std::memcpy(h, d, n * sizeof(float)); }

    std::uint32_t bound = 0, configured = 0, passes = 0, multi_passes = 0, max_groups = 0, nextn_calls = 0;
    std::uint32_t prompt_passes = 0, widest_prompt = 0, round_draft_passes = 0, widest_verify = 0;
    std::uint32_t grouped_prompts = 0, mixed_passes = 0;

private:
    struct NextnRows {
        std::vector<std::uint32_t> top;
        std::vector<float> post;
    };
    Cfg cfg_;
    ss::SlotBook book_;
    std::uint32_t cap_ = 0;
    std::vector<std::vector<std::uint32_t>> hist_;
    std::vector<std::uint32_t> greedy_;
    std::vector<float> hidden_, logits_, slot_last_;
    std::vector<NextnRows> nextn_;
    bool wide_;
    std::uint32_t feed_[strix::hy4::hipbind::Forward::kMtpRoundFeed]{};
    std::vector<std::unique_ptr<float[]>> buffers_;
};

std::vector<std::uint32_t> reference(std::vector<std::uint32_t> h, std::uint32_t n) {
    std::vector<std::uint32_t> out;
    for (std::uint32_t i = 0; i < n; ++i) {
        out.push_back(model_next(h));
        h.push_back(out.back());
    }
    return out;
}

constexpr std::string_view kArms[] = {"mtp", "lookup"};
using Engine = rows::SlotEngine<FakeForward>;
using Drafts = sv::SlotMtpDrafts<Engine, strix::spec::EngineChainDev>;
using Backend = sv::PackedSlotCohort<Engine, Drafts>;
constexpr std::uint32_t kPromptRows = 256;

// The shared hook alone: by default a prompt shares the decode forward's rows and may ride in it; with prompt passes
// of their own a lone prompt group takes up to their rows, a verify forward keeps the row limit, prompts do not ride.
void prompt_passes_contract() {
    FakeForward f;
    Engine engine(f, kPromptRows);
    Backend be(engine, 4U, kVerifyRows, kContext, Drafts::Declared{FakeForward::kNextnRows, kArms});
    CHECK(be.forward_prompt_rows().enabled() && be.prompt_group_capacity().rows == kVerifyRows);
    std::vector<std::uint32_t> wide(kVerifyRows + 1U, 5U);
    bool refused = false;
    try {
        be.prefill(0U, wide, true);
    } catch (const std::invalid_argument&) {
        refused = true;
    }
    CHECK(refused);  // unchanged default: a prompt wider than the forward is refused
    be.set_prompt_passes({kPromptRows, 1U, false});
    CHECK(!be.forward_prompt_rows().enabled());
    CHECK(be.prompt_group_capacity().rows == kPromptRows && be.prompt_group_capacity().members == 1U);
    be.prefill(1U, wide, true);
    CHECK(f.widest_prompt == kVerifyRows + 1U && be.prefill_top(1U) == model_next(wide));
    refused = false;
    try {
        be.set_prompt_passes({kVerifyRows - 1U, 1U, false});
    } catch (const std::invalid_argument&) {
        refused = true;
    }
    CHECK(refused);  // narrower than the forward
}

void grouped_prompt_and_continuous_admission() {
    FakeForward f;
    Engine engine(f, kPromptRows);
    Backend be(engine, 4U, kVerifyRows, kContext, Drafts::Declared{FakeForward::kNextnRows, kArms});
    be.set_prompt_passes({.rows = kPromptRows, .group_rows = kVerifyRows});
    sv::CohortConfig cfg;
    cfg.context_draft = false;
    cfg.prompt_slice = kPromptRows;
    cfg.burst_admission = true;
    sv::CohortDecoder decoder(be, cfg);
    std::vector<sv::CohortRequest> requests = {
        {0, {22, 7, 9}, 18, {}}, {1, {9, 6, 8, 5}, 20, {}}, {2, {4, 3, 2, 1, 0, 7, 8, 3, 5}, 17, {}}};
    decoder.submit(requests[0]);
    decoder.submit(requests[1]);
    decoder.step();
    CHECK(f.grouped_prompts == 1U && decoder.grouped_prompts() == 2U && f.prompt_passes == 0U);
    while (decoder.decode_passes() == 0U) decoder.step();
    decoder.submit(requests[2]);
    decoder.run();
    const auto finished = decoder.take_finished();
    CHECK(finished.size() == requests.size());
    for (const auto& result : finished) {
        const auto& request = requests.at(result.id);
        CHECK(result.error.empty() && result.ids == reference(request.prompt, static_cast<std::uint32_t>(request.max_tokens)));
    }
    CHECK(f.mixed_passes >= 2U && f.prompt_passes == 0U);
}

void wide_native_round() {
    for (const std::uint32_t width : {1U, 2U, 4U, 8U, 16U, 32U}) {
        for (const bool draft : {false, true}) {
            FakeForward f(true);
            Engine engine(f, kPromptRows);
            const auto row_limit = rows::serve_verify_rows(width);
            Backend backend(engine, width, row_limit, kContext, Drafts::Declared{FakeForward::kNextnRows, kArms});
            backend.set_prompt_passes({kPromptRows, 1U, false});
            backend.drafts().set_drafting(draft);
            backend.drafts().set_round_verify_rows(row_limit);
            sv::CohortConfig cfg;
            cfg.context_draft = false;
            cfg.price_mixed_rows = true;
            cfg.prior = {.fixed_ms = 100.0, .row_ms = 0.0};  // fake device pricing
            cfg.learn_cost = false;
            cfg.round_arms.enabled = false;
            cfg.prompt_slice = kPromptRows;
            cfg.burst_admission = true;
            sv::CohortDecoder decoder(backend, cfg);
            std::vector<sv::CohortRequest> requests;
            for (std::uint32_t lane = 0; lane < width; ++lane) {
                requests.push_back({lane, {lane + 7U, lane + 8U, lane + 3U}, 48U, {}});
                decoder.submit(requests.back());
            }
            decoder.run();
            const auto results = decoder.take_finished();
            CHECK(results.size() == width);
            for (const auto& result : results)
                CHECK(result.error.empty() && result.ids == reference(requests[result.id].prompt, 48U));
            if (draft) CHECK(f.widest_verify > width);
            if (width > 1U) CHECK((f.round_draft_passes != 0U) == draft);
            std::printf("hy4 wide round C%u draft=%d verified=%u ids=%zu/%u\n",
                        width, int(draft), f.widest_verify, results.size(), width);
        }
    }
}

}  // namespace

int main() {
    prompt_passes_contract();
    grouped_prompt_and_continuous_admission();
    wide_native_round();
    FakeForward f;
    Engine engine(f, kPromptRows);
    Backend be(engine, 8U, kVerifyRows, kContext, Drafts::Declared{FakeForward::kNextnRows, kArms});
    be.set_prompt_passes({kPromptRows, 1U, false});  // as src/hy4/hip/cohort_backend.hpp declares
    be.drafts().set_round_drafts(false);
    CHECK(f.configured == 1U && be.lanes() == 8U && be.max_positions() == kContext);
    // read_top: a slot pass answers from its host ids, an MTP row from its own ids
    {
        const std::uint32_t dev[2] = {7U, 9U};
        std::uint32_t host[2] = {};
        engine.read_top({dev, nullptr, nullptr}, 2U, host);
        CHECK(host[0] == 7U && host[1] == 9U);
    }
    std::vector<sv::CohortRequest> reqs;
    for (std::uint32_t i = 0; i < 8U; ++i) {
        sv::CohortRequest r;
        r.id = i;
        for (std::uint32_t k = 0; k < 20U + 13U * i; ++k) r.prompt.push_back((i * 131U + k * 17U + 5U) % kVocab);
        r.max_tokens = 40U;
        reqs.push_back(r);
    }
    std::uint32_t arms_run = 0;
    for (const bool draft : {false, true})
        for (const std::uint32_t conc : {1U, 4U, 8U}) {
            be.drafts().set_drafting(draft);
            sv::CohortConfig cfg;
            cfg.context_draft = draft;
            cfg.lane_speculation.enabled = draft;
            cfg.lane_speculation.select_by_live = draft;  // as served with --slots N > 1
            cfg.prompt_slice = kPromptRows;               // whole prompts: one prompt pass each
            sv::CohortDecoder dec(be, cfg);
            // Exercise overlapping lanes, not host CPU speed: prompt debt and arm costs
            // use deterministic time in this synthetic forward, just as in the planner tests.
            dec.set_fake_clock(1.0);
            const auto multi0 = f.multi_passes;
            for (std::uint32_t i = 0; i < conc; ++i) dec.submit(reqs[i]);
            dec.run();
            std::uint32_t equal = 0;
            for (auto& r : dec.take_finished()) {
                CHECK(r.error.empty());
                const auto& p = reqs.at(r.id).prompt;
                equal += r.ids == reference(p, static_cast<std::uint32_t>(r.ids.size())) && r.ids.size() == 40U ? 1U : 0U;
            }
            std::printf("draft=%d C=%u ids_equal=%u/%u multi_passes=%u\n", draft ? 1 : 0, conc, equal, conc, f.multi_passes - multi0);
            CHECK(equal == conc);
            if (conc > 1U) CHECK(f.multi_passes > multi0);  // lanes share passes
            ++arms_run;
        }
    CHECK(arms_run == 6U && f.max_groups >= 4U && f.nextn_calls > 0U);
    CHECK(f.prompt_passes == 2U * (1U + 4U + 8U) && f.widest_prompt == 20U + 13U * 7U);  // one pass per whole prompt
    std::printf("hy4 slot engine prompt passes %u, widest prompt %u rows\n", f.prompt_passes, f.widest_prompt);
    std::printf("hy4 slot engine tests: PASS (passes %u, multi-group %u, widest %u groups, nextn calls %u)\n", f.passes,
                f.multi_passes, f.max_groups, f.nextn_calls);
    return 0;
}
