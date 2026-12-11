// Gemma 4 cohort route: Gemma4CohortDecoder bound to the shared CohortDecoder through FixedKvCohort, over a fake
// engine::Backend whose outputs depend on every committed row of a stream, on the route that wrote each prompt row
// (prefill_rows vs forward_rows, when the backend's prefill arithmetic differs from decode) and, for a banded backend,
// on the lane count its stream was bound with. Invariants: at 1/2/4/8 concurrent requests every lane's ids == the same
// request run alone through the Coordinator (greedy, seeded sampling, drafted), the prompt splits and the decode rows
// are the solo run's, the drafter sees every committed row once in order, and the shared decoder issues the same rows.
#include "gemma4/engine/cohort_decoder.hpp"
#include "strix/serve/cohort_decode.hpp"
#include "strix/serve/greedy_row_selection.hpp"

#include <algorithm>
#include <array>
#include <optional>
#include <cstdio>
#include <cstdlib>
#include <memory>
#include <stdexcept>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

namespace {

namespace engine = strix::gemma4::engine;
using strix::gemma4::ForwardResult;
using strix::gemma4::HiddenDemand;
using strix::gemma4::KvTxn;
using strix::gemma4::ModelConfig;
using strix::gemma4::RowPlan;

int failures = 0;
void check(bool ok, const std::string& label) {
    if (!ok) {
        std::fprintf(stderr, "FAIL %s\n", label.c_str());
        ++failures;
    }
}

constexpr std::uint32_t kVocab = 64, kHidden = 4, kContext = 320;

struct Row {
    std::uint32_t token = 0;
    std::uint32_t tag = 0;  // 1: written by prefill_rows of a backend whose prefill arithmetic differs from decode
};

std::uint64_t mix(std::uint64_t h, std::uint64_t v) {
    h ^= v + 0x9e3779b97f4a7c15ULL + (h << 6U) + (h >> 2U);
    return h * 1099511628211ULL;
}

class FakeState;
class FakeTxn final : public KvTxn {
public:
    FakeTxn(FakeState& state, std::uint64_t base) : state_(state), base_(base) {}
    [[nodiscard]] std::uint64_t frontier() const override { return base_; }
    void reserve_rows(std::size_t) override {}
    void commit(std::size_t prefix) override;
    std::vector<Row> overlay;
    FakeState& state() { return state_; }

private:
    FakeState& state_;
    std::uint64_t base_;
    bool done_ = false;
};

class FakeState final : public engine::StreamState {
public:
    explicit FakeState(bool banded) : banded_(banded) {}
    std::unique_ptr<KvTxn> begin() override { return std::make_unique<FakeTxn>(*this, rows.size()); }
    [[nodiscard]] std::uint64_t frontier() const override { return rows.size(); }
    [[nodiscard]] std::string digest() const override {
        std::uint64_t h = 1469598103934665603ULL;
        for (const auto& r : rows) h = mix(mix(h, r.token), r.tag);
        return std::to_string(h);
    }
    [[nodiscard]] std::unique_ptr<engine::StreamState> fork(std::uint32_t) const override {
        auto copy = std::make_unique<FakeState>(banded_);
        copy->rows = rows;
        copy->form = form;
        return copy;
    }
    void bind_request(std::uint32_t, std::uint32_t lanes) override { form = banded_ && lanes > 1U ? 1U : 0U; }
    std::vector<Row> rows;
    std::uint32_t form = 0;

private:
    bool banded_;
};

void FakeTxn::commit(std::size_t prefix) {
    if (done_ || state_.rows.size() != base_ || prefix > overlay.size())
        throw std::logic_error("fake transaction: invalid commit");
    state_.rows.insert(state_.rows.end(), overlay.begin(), overlay.begin() + static_cast<std::ptrdiff_t>(prefix));
    done_ = true;
}

// The greedy pick of a row is peak(token, position, K) (+1 on a history hash), K from the prefill route of the history
// and the bound form; logits fall off around the peak with a history-dependent ripple (sampled lanes see all of it).
struct RowOut {
    std::vector<float> logits, taps, hidden;
};
RowOut evaluate(const FakeState& state, const std::vector<Row>& overlay, const Row& row) {
    std::uint64_t h = 1469598103934665603ULL;
    std::uint32_t tagged = 0;
    const auto visit = [&](const Row& r) {
        h = mix(mix(h, r.token), r.tag);
        tagged += r.tag;
    };
    for (const auto& r : state.rows) visit(r);
    for (const auto& r : overlay) visit(r);
    visit(row);
    const auto position = state.rows.size() + overlay.size();
    const std::uint32_t k = (tagged * 13U + state.form * 29U) % kVocab;
    const auto peak = static_cast<std::uint32_t>((row.token * 7U + position * 3U + k + (h % 5U == 0U ? 1U : 0U)) % kVocab);
    RowOut out;
    out.logits.resize(kVocab);
    for (std::uint32_t v = 0; v < kVocab; ++v) {
        const std::uint32_t d = v > peak ? v - peak : peak - v;
        const std::uint32_t dist = std::min(d, kVocab - d);
        const auto ripple = static_cast<float>(mix(h, v) % 1000U) / 5000.0F;  // [0, 0.2)
        out.logits[v] = -0.25F * static_cast<float>(dist) + ripple;
    }
    out.taps.assign(5U * kHidden, 0.0F);
    out.taps[0] = static_cast<float>(k);
    for (std::size_t i = 1; i < out.taps.size(); ++i) out.taps[i] = static_cast<float>(mix(h, i) % 97U);
    out.hidden.assign(kHidden, static_cast<float>(h % 89U));
    return out;
}

class FakeBackend final : public engine::Backend {
public:
    FakeBackend(std::size_t chunk, bool matches, bool banded) : chunk_(chunk), matches_(matches), banded_(banded) {
        config_.vocab = kVocab;
        config_.hidden = kHidden;
        config_.max_positions = kContext;
    }
    [[nodiscard]] std::size_t prefill_chunk_rows() const override { return chunk_; }
    [[nodiscard]] bool prefill_matches_decode() const override { return matches_; }
    bool prefill_batch_supported() const override {
        return !experimental_prefill || strix::serve::prefill_group_auto_requested();
    }
    std::uint32_t prefill_batch_class(std::size_t rows, HiddenDemand hidden) const override {
        if (experimental_prefill && hidden != HiddenDemand::none) return 0U;
        return Backend::prefill_batch_class(rows, hidden);
    }
    engine::PrefillRows prefill_rows(KvTxn& transaction, std::span<const std::uint32_t> tokens, HiddenDemand hidden,
                                     bool taps) override {
        auto& tx = dynamic_cast<FakeTxn&>(transaction);
        ++prefill_calls;
        prefill_rows_total += tokens.size();
        engine::PrefillRows out;
        out.tap_width = 5U * kHidden;
        for (const auto token : tokens) {
            const Row row{token, matches_ ? 0U : 1U};
            auto r = evaluate(tx.state(), tx.overlay, row);
            tx.overlay.push_back(row);
            if (taps) out.taps.insert(out.taps.end(), r.taps.begin(), r.taps.end());
            if (hidden != HiddenDemand::none) out.hidden.insert(out.hidden.end(), r.hidden.begin(), r.hidden.end());
        }
        return out;
    }
    std::vector<engine::PrefillRows> prefill_rows_batch(std::span<const engine::PrefillItem> items, HiddenDemand hidden,
                                                        bool taps) override {
        ++batch_calls;
        std::vector<engine::PrefillRows> out;
        for (const auto& item : items) out.push_back(prefill_rows(*item.transaction, item.tokens, hidden, taps));
        prefill_calls -= items.size() - 1U;  // one call for the whole batch
        return out;
    }
    ForwardResult forward_rows(std::span<const RowPlan> rows) override {
        if (rows.empty() || rows.size() > 8U) throw std::invalid_argument("fake forward: 1..8 rows");
        ++forward_calls;
        forward_rows_total += rows.size();
        ForwardResult out;
        out.rows = rows.size();
        out.vocab = kVocab;
        out.tap_width = 5U * kHidden;
        out.logits.resize(rows.size() * kVocab);
        out.taps.resize(rows.size() * out.tap_width);
        out.hidden.resize(rows.size() * kHidden);
        for (const auto& plan : rows) {
            auto& tx = dynamic_cast<FakeTxn&>(*plan.transaction);
            if (plan.position != tx.frontier() + tx.overlay.size()) throw std::logic_error("fake forward: row position");
            const Row row{plan.token, 0U};
            auto r = evaluate(tx.state(), tx.overlay, row);
            tx.overlay.push_back(row);
            std::copy(r.logits.begin(), r.logits.end(), out.logits.begin() + static_cast<std::ptrdiff_t>(plan.output_row * kVocab));
            std::copy(r.taps.begin(), r.taps.end(), out.taps.begin() + static_cast<std::ptrdiff_t>(plan.output_row * out.tap_width));
            std::copy(r.hidden.begin(), r.hidden.end(), out.hidden.begin() + static_cast<std::ptrdiff_t>(plan.output_row * kHidden));
        }
        return out;
    }
    std::unique_ptr<engine::StreamState> create_stream() override { return std::make_unique<FakeState>(banded_); }
    [[nodiscard]] const ModelConfig& config() const override { return config_; }
    [[nodiscard]] strix::serve::Json identity() const override {
        return strix::serve::Json(strix::serve::Json::Object{{"backend", strix::serve::Json("fake")}});
    }
    bool experimental_prefill = false;
    void reset_counts() { forward_calls = forward_rows_total = prefill_calls = prefill_rows_total = batch_calls = 0; }
    std::uint64_t forward_calls = 0, forward_rows_total = 0, prefill_calls = 0, prefill_rows_total = 0, batch_calls = 0;

private:
    ModelConfig config_;
    std::size_t chunk_;
    bool matches_, banded_;
};

// A drafter that knows the target's rule but not the history-hash bump: mostly right. It checks the staging protocol:
// every committed row exactly once, in position order, published before the next proposal.
struct DraftLog {
    std::uint64_t errors = 0, proposals = 0, rows = 0;
    std::uint32_t queued = 0, peak = 0;
    bool fail_finish = false;
};
class FakeDraft final : public engine::DraftSession {
public:
    explicit FakeDraft(DraftLog& log, HiddenDemand hidden = HiddenDemand::none, bool async = false)
        : log_(log), hidden_(hidden), async_(async) {}
    bool multi_stream_candidate() const override { return async_; }
    bool enqueue_proposal(const strix::serve::CohortProposal& lane) override {
        if (!async_) return false;
        if (queued_) throw std::logic_error("fake draft already queued");
        queued_ = lane;
        log_.peak = std::max(log_.peak, ++log_.queued);
        return true;
    }
    RoundProposal finish_proposal() override {
        if (std::exchange(log_.fail_finish, false)) throw std::runtime_error("injected draft readback failure");
        const auto lane = queued_.value();
        queued_.reset();
        --log_.queued;
        return {{propose_window(lane.pending, lane.position, lane.room), lane.room, lane.room, false}, 1.0};
    }
    HiddenDemand hidden_demand() const override { return hidden_; }
    std::array<std::uint32_t, 7> propose(std::uint32_t anchor, std::uint64_t position) override {
        return propose_window(anchor, position, 7U);
    }
    std::array<std::uint32_t, 7> propose_window(std::uint32_t anchor, std::uint64_t position, std::uint32_t) override {
        ++log_.proposals;
        if (position != published_ || !staged_.empty()) ++log_.errors;
        std::array<std::uint32_t, 7> out{};
        std::uint32_t token = anchor;
        for (std::uint32_t d = 0; d < 7U; ++d) {
            token = static_cast<std::uint32_t>((token * 7U + (position + d) * 3U + k_) % kVocab);
            out[d] = token;
        }
        return out;
    }
    void stage_rows(std::span<const float> taps, std::span<const float>, std::span<const std::uint32_t> next,
                    std::span<const std::uint64_t> positions) override {
        if (taps.size() != positions.size() * 5U * kHidden || next.size() != positions.size()) ++log_.errors;
        for (std::size_t i = 0; i < positions.size(); ++i) {
            if (positions[i] != published_ + staged_.size()) ++log_.errors;
            staged_.push_back(positions[i]);
        }
        if (!taps.empty()) k_ = static_cast<std::uint32_t>(taps[taps.size() - 5U * kHidden]);
    }
    void publish() override {
        published_ += staged_.size();
        log_.rows += staged_.size();
        staged_.clear();
    }
    void discard() noexcept override {
        staged_.clear();
        if (queued_) {
            --log_.queued;
            queued_.reset();
        }
    }
    void append(std::span<const float>, std::span<const std::uint64_t>) override {}

private:
    DraftLog& log_;
    HiddenDemand hidden_;
    bool async_ = false;
    std::optional<strix::serve::CohortProposal> queued_;
    std::vector<std::uint64_t> staged_;
    std::uint64_t published_ = 0;
    std::uint32_t k_ = 0;
};

struct Case {
    std::vector<std::uint32_t> prompt;
    std::uint32_t max_tokens = 24;
    float temperature = 0.0F;
    std::uint64_t seed = 0;
};

std::vector<Case> cases(std::uint32_t n, bool sampled_mix) {
    // Lengths cover: forward-only prompts (<= 9 tokens), one-chunk prompts, a chunk plus a prefill_rows remainder, a
    // chunk plus a <= 8-row forward tail, several chunks.
    const std::uint32_t lengths[] = {5, 12, 17, 26, 25, 40, 9, 50};
    std::vector<Case> out;
    for (std::uint32_t i = 0; i < n; ++i) {
        Case c;
        for (std::uint32_t t = 0; t < lengths[i % 8U]; ++t) c.prompt.push_back((t * 11U + i * 5U + 3U) % (kVocab - 2U) + 2U);
        c.max_tokens = 16U + 3U * i;
        if (sampled_mix && i % 2U == 1U) {
            c.temperature = 0.8F;
            c.seed = 100U + i;
        }
        out.push_back(c);
    }
    return out;
}

engine::Request incumbent_request(const Case& c, const std::vector<std::uint32_t>& stops) {
    engine::Request r;
    r.prompt = c.prompt;
    r.max_tokens = c.max_tokens;
    r.stop_ids = stops;
    r.sampling.temperature = c.temperature;
    r.sampling.seed = c.seed;
    r.sampling.request_identity = 7U;
    r.dflash = engine::DraftMode::automatic;
    return r;
}

// The request alone through the Coordinator (the private path's scheduler).
std::vector<std::uint32_t> solo(FakeBackend& backend, const engine::DraftFactory& drafts, const Case& c,
                                const std::vector<std::uint32_t>& stops) {
    engine::Coordinator coordinator(backend, drafts);
    coordinator.submit(incumbent_request(c, stops));
    coordinator.run();
    const auto& r = coordinator.result(0);
    if (!r.error.empty()) {
        std::fprintf(stderr, "solo error: %s\n", r.error.c_str());
        ++failures;
    }
    return r.ids;
}

struct CohortRun {
    std::vector<std::vector<std::uint32_t>> ids;
    std::uint64_t drafted = 0, accepted = 0, grouped = 0;
    std::vector<std::string> errors;
};
CohortRun cohort(FakeBackend& backend, const engine::DraftFactory& drafts, const std::vector<Case>& requests,
                 const std::vector<std::uint32_t>& stops, std::uint32_t decoding_rows = 64U) {
    auto decoder = std::make_unique<engine::Gemma4CohortDecoder>(backend, drafts);
    auto config = engine::cohort_config(backend, *decoder, decoding_rows);
    engine::Gemma4Cohort lanes(std::move(decoder), kContext, engine::Gemma4CohortDecoder::kPassRows,
                               static_cast<std::uint32_t>(std::max<std::size_t>(requests.size(), 1U)));
    strix::serve::CohortDecoder shared(lanes, config);
    shared.set_fake_clock(1.0);
    for (std::size_t i = 0; i < requests.size(); ++i) {
        const auto& c = requests[i];
        strix::serve::CohortRequest q;
        q.id = i + 1U;
        q.prompt = c.prompt;
        q.max_tokens = c.max_tokens;
        q.stop = stops;
        q.sampling.temperature = c.temperature;
        q.sampling.seed = c.seed;
        q.sampler_options.request_identity = 7U;
        q.traits = engine::cohort_traits(c.prompt, c.max_tokens, c.temperature > 0.0F, engine::DraftMode::automatic);
        shared.submit(std::move(q));
    }
    shared.run();
    CohortRun out;
    out.ids.resize(requests.size());
    out.errors.resize(requests.size());
    for (auto& r : shared.take_finished()) {
        out.ids.at(r.id - 1U) = r.ids;
        out.errors.at(r.id - 1U) = r.error;
        out.drafted += r.drafted;
        out.accepted += r.accepted;
    }
    out.grouped = shared.grouped_prompts();
    return out;
}

void compare(const std::string& label, FakeBackend& backend, const engine::DraftFactory& drafts,
             const std::vector<Case>& requests, const std::vector<std::uint32_t>& stops, CohortRun* keep = nullptr,
             std::uint32_t decoding_rows = 64U) {
    std::vector<std::vector<std::uint32_t>> expected;
    for (const auto& c : requests) expected.push_back(solo(backend, drafts, c, stops));
    const auto run = cohort(backend, drafts, requests, stops, decoding_rows);
    for (std::size_t i = 0; i < requests.size(); ++i) {
        check(run.errors[i].empty(), label + ": lane " + std::to_string(i) + " error " + run.errors[i]);
        check(!expected[i].empty() && run.ids[i] == expected[i],
              label + ": lane " + std::to_string(i) + " ids == its solo Coordinator run");
    }
    if (keep) *keep = run;
}

void test_greedy_and_sampled() {
    for (const bool matches : {false, true}) {
        for (const std::size_t chunk : {std::size_t{16}, std::size_t{0}}) {
            FakeBackend backend(chunk, matches, false);
            for (const std::uint32_t n : {1U, 2U, 4U, 8U}) {
                const auto label = std::string("chunk ") + std::to_string(chunk) + (matches ? " matches" : " differs") +
                                   " N=" + std::to_string(n);
                compare(label + " greedy", backend, {}, cases(n, false), {});
                compare(label + " greedy+sampled", backend, {}, cases(n, true), {});
                compare(label + " stop", backend, {}, cases(n, false), {5U, 9U});
            }
        }
    }
}

// Bounded prompt pieces beside decoding lanes (prefill rows == decode rows): the cut never changes ids.
void test_pieces() {
    FakeBackend backend(64U, true, false);
    auto requests = cases(4, true);
    for (auto& c : requests)
        for (std::uint32_t t = 0; t < 120U; ++t) c.prompt.push_back((t * 13U + 1U) % (kVocab - 2U) + 2U);
    requests[0].prompt.resize(6);  // a short prompt decodes while the long ones are cut into pieces
    compare("pieces N=4", backend, {}, requests, {}, nullptr, 32U);
}

void test_drafted() {
    FakeBackend backend(16U, false, false);
    DraftLog log;
    const engine::DraftFactory drafts = [&log] { return std::make_unique<FakeDraft>(log); };
    for (const std::uint32_t n : {1U, 2U, 4U, 8U}) {
        CohortRun run;
        compare("drafted N=" + std::to_string(n), backend, drafts, cases(n, false), {}, &run);
        if (n == 1U) check(run.drafted > 0U && run.accepted > 0U, "drafted N=1: the lone lane verifies drafts");
        compare("drafted+sampled N=" + std::to_string(n), backend, drafts, cases(n, true), {});
    }
    check(log.errors == 0U, "drafter: every committed row staged once, in order, before the next proposal");
    check(log.proposals > 0U && log.rows > 0U, "drafter used");
}

// A backend whose decode form depends on the lane count bound with the stream: the cohort route binds the solo regime.
void test_solo_regime() {
    FakeBackend backend(16U, false, true);
    for (const std::uint32_t n : {2U, 4U, 8U}) compare("banded N=" + std::to_string(n), backend, {}, cases(n, false), {});
    // The incumbent binds the live lane count: reported, not asserted (the cohort route is the fix).
    engine::Coordinator incumbent(backend);
    const auto requests = cases(4, false);
    for (const auto& c : requests) incumbent.submit(incumbent_request(c, {}));
    incumbent.run();
    std::size_t differ = 0;
    for (std::size_t i = 0; i < requests.size(); ++i)
        differ += incumbent.result(i).ids != solo(backend, {}, requests[i], {}) ? 1U : 0U;
    std::printf("banded backend, incumbent Coordinator N=4: %zu of 4 lanes differ from their solo run\n", differ);
}

// Same work: the cohort route issues the incumbent's rows (prompt rows by the same route, one decode row per token).
void test_work() {
    FakeBackend backend(16U, false, false);
    const auto requests = cases(8, false);
    backend.reset_counts();
    engine::Coordinator incumbent(backend);
    for (const auto& c : requests) incumbent.submit(incumbent_request(c, {}));
    incumbent.run();
    struct Counts {
        std::uint64_t forward_calls, forward_rows_total, prefill_calls, prefill_rows_total, batch_calls;
    };
    const Counts inc{backend.forward_calls, backend.forward_rows_total, backend.prefill_calls, backend.prefill_rows_total,
                     backend.batch_calls};
    backend.reset_counts();
    CohortRun run = cohort(backend, {}, requests, {});
    std::printf("N=8 plain: incumbent forward %llu passes / %llu rows, prefill %llu calls / %llu rows (%llu batched); "
                "cohort forward %llu / %llu, prefill %llu / %llu (%llu batched, %llu grouped prompts)\n",
                static_cast<unsigned long long>(inc.forward_calls), static_cast<unsigned long long>(inc.forward_rows_total),
                static_cast<unsigned long long>(inc.prefill_calls), static_cast<unsigned long long>(inc.prefill_rows_total),
                static_cast<unsigned long long>(inc.batch_calls), static_cast<unsigned long long>(backend.forward_calls),
                static_cast<unsigned long long>(backend.forward_rows_total),
                static_cast<unsigned long long>(backend.prefill_calls),
                static_cast<unsigned long long>(backend.prefill_rows_total),
                static_cast<unsigned long long>(backend.batch_calls), static_cast<unsigned long long>(run.grouped));
    check(inc.prefill_rows_total == backend.prefill_rows_total, "same prompt rows through prefill_rows");
    check(inc.forward_rows_total == backend.forward_rows_total, "same rows through forward_rows");
    // these prompts are longer than one chunk (148 rows / 8 at chunk 16): neither route can join them in one call
    check((run.grouped > 0U) == (inc.batch_calls > 0U), "prompts are grouped exactly when the Coordinator batches them");
}

void test_opt_in_prefill() {
    constexpr auto setting = "STRIX_SERVE_PREFILL_GROUP";
    std::string saved;
    if (const auto* current = std::getenv(setting)) saved = current;
    const auto set = [](const char* value) {
#ifdef _WIN32
        return _putenv_s(setting, value ? value : "");
#else
        return value ? setenv(setting, value, 1) : unsetenv(setting);
#endif
    };
    FakeBackend backend(64U, false, false);
    backend.experimental_prefill = true;
    const auto requests = cases(4U, false);
    const auto run = [&](const char* value, const engine::DraftFactory& drafts = {}) {
        check(set(value) == 0, "set Gemma4 group mode");
        backend.reset_counts();
        engine::Coordinator coordinator(backend, drafts);
        for (const auto& c : requests) coordinator.submit(incumbent_request(c, {}));
        coordinator.run();
        std::vector<std::vector<std::uint32_t>> ids;
        for (std::size_t i = 0U; i < requests.size(); ++i) {
            check(coordinator.result(i).error.empty(), "Gemma4 group mode completes each request");
            ids.push_back(coordinator.result(i).ids);
        }
        return std::tuple{ids, backend.prefill_rows_total, backend.forward_rows_total,
                          backend.prefill_calls, backend.batch_calls};
    };
    const auto baseline = run(nullptr);
    check(run("0") == baseline && run("1") == baseline, "Gemma4 unset, off and alias keep identical calls and IDs");
    const auto grouped = run("auto");
    check(std::get<4>(grouped) > 0U && std::get<3>(grouped) < std::get<3>(baseline) &&
          std::get<0>(grouped) == std::get<0>(baseline) && std::get<1>(grouped) == std::get<1>(baseline),
          "Gemma4 auto groups compatible chunks with the same per-request IDs and prompt rows");
    auto previous_hook = std::exchange(engine::prompt_prefill_hook, {
        [](std::span<const std::uint32_t>) { return true; }, {}, [] { return false; }});
    check(run("auto") == baseline, "Gemma4 pair prompt hook keeps solo geometry");
    engine::prompt_prefill_hook = std::move(previous_hook);

    DraftLog log;
    const engine::DraftFactory drafts = [&log] { return std::make_unique<FakeDraft>(log, HiddenDemand::all_rows); };
    const auto group_hidden = run("auto", drafts);
    check(group_hidden == run("0", drafts), "Gemma4 retains the drafter's hidden rows on solo passes");
    check(set("auto") == 0, "opt in on the Gemma4 shared cohort route");
    backend.reset_counts();
    const auto cohort_grouped = cohort(backend, {}, requests, {});
    check(backend.batch_calls != 0U && cohort_grouped.ids == std::get<0>(baseline),
          "Gemma4 shared cohort groups compatible prompts");
    backend.reset_counts();
    const auto cohort_hidden = cohort(backend, drafts, requests, {});
    check(backend.batch_calls == 0U && cohort_hidden.ids == std::get<0>(group_hidden),
          "Gemma4 shared cohort sends hidden demand to the original solo route");
    check(set(saved.empty() ? nullptr : saved.c_str()) == 0, "restore Gemma4 group mode");
}

void test_round_proposals() {
    using strix::serve::CohortProposal;
    FakeBackend backend(16U, false, false);
    DraftLog log;
    const engine::DraftFactory drafts = [&] { return std::make_unique<FakeDraft>(log, HiddenDemand::none, true); };
    engine::Gemma4CohortDecoder decoder(backend, drafts, 2U);
    decoder.allocate_slots(2U);
    const std::array prompt{3U, 4U, 5U};
    const auto traits = engine::cohort_traits(prompt, 8U, false, engine::DraftMode::automatic);
    for (std::uint32_t lane = 0; lane < 2U; ++lane) {
        decoder.bind_slot(lane, lane + 1U, traits);
        decoder.prefill_slot(lane, std::span(prompt).first(2), true);
    }
    const std::array offers{CohortProposal{0U, 5U, 1U, 2U, prompt.back()}, CohortProposal{1U, 3U, 2U, 2U, prompt.back()}};
    try {
        log.fail_finish = true;
        decoder.propose_slots(offers);
        check(false, "queued draft readback reports its failure");
    } catch (const std::runtime_error&) {
        check(log.queued == 0U, "failed draft readback drains every lane before retry");
    }
    decoder.propose_slots(offers);
    check(log.peak == 2U && log.queued == 0U, "two drafts are submitted before collection");
    std::vector<std::uint32_t> tokens;
    std::vector<double> probabilities;
    for (const auto& offer : offers) {
        decoder.propose_slot(offer.lane, offer.room, tokens, probabilities);
        check(tokens.size() == 2U, "cached proposal honors the configured draft cap");
    }
    check(log.proposals == 2U && log.errors == 0U, "cached offers do not redraft the same committed frontier");

    for (const auto live : {2U, 4U, 8U})
        compare("queued-draft identity N=" + std::to_string(live), backend, drafts, cases(live, false), {5U, 9U});
}

void test_traits() {
    const std::array scores{-0.0F, 0.0F, -1.0F};
    check(strix::serve::select_greedy_row(3U, scores) == 0U &&
          strix::serve::select_greedy_row(3U, {}, 2U) == 2U, "shared target selection preserves ties and device winners");
    const std::uint32_t prompt[] = {3U, 4U, 5U};
    const auto words = engine::cohort_traits(prompt, 9U, true, engine::DraftMode::off);
    check(words.size() == 6U && words[0] == engine::kCohortTraitsTag && words[1] == 9U && words[2] == 1U && words[5] == 5U,
          "traits layout");
    FakeBackend backend(16U, false, false);
    engine::Gemma4CohortDecoder decoder(backend);
    decoder.allocate_slots(2U);
    bool refused = false;
    try {
        decoder.prefill_slot(0U, prompt, true);
    } catch (const std::logic_error&) {
        refused = true;
    }
    check(refused, "a slot without request traits refuses to start");
}

}  // namespace

int main() {
    test_traits();
    test_greedy_and_sampled();
    test_pieces();
    test_drafted();
    test_round_proposals();
    test_solo_regime();
    test_work();
    test_opt_in_prefill();
    if (failures) {
        std::fprintf(stderr, "%d failure(s)\n", failures);
        return 1;
    }
    std::printf("gemma4 cohort tests passed\n");
    return 0;
}
