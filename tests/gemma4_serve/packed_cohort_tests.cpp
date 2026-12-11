#include "../../src/gemma4/engine/cohort_slots.hpp"

#include <bit>
#include <iostream>
#include <map>
#include <set>

namespace g4 = strix::gemma4;
namespace engine = g4::engine;
namespace sv = strix::serve;

namespace {

constexpr std::uint32_t kVocab = 19;
constexpr std::uint32_t kContext = 64;

void require(bool condition, const char* why) {
    if (!condition) throw std::runtime_error(why);
}

struct State final : engine::StreamState {
    std::vector<std::uint32_t> history;

    struct Txn final : g4::KvTxn {
        State& state;
        std::vector<std::uint32_t> staged;
        explicit Txn(State& owner) : state(owner) {}
        std::uint64_t frontier() const override { return state.frontier(); }
        void commit(std::size_t keep) override {
            require(keep <= staged.size(), "wrong fake commit count");
            state.history.insert(state.history.end(), staged.begin(), staged.begin() + static_cast<std::ptrdiff_t>(keep));
        }
    };
    std::unique_ptr<g4::KvTxn> begin() override { return std::make_unique<Txn>(*this); }
    std::uint64_t frontier() const override { return history.size(); }
    std::string digest() const override { return {}; }
};

class Fake final : public engine::Backend {
public:
    Fake() {
        config_.vocab = kVocab;
        config_.max_positions = kContext;
    }
    std::unique_ptr<engine::StreamState> create_stream() override { return std::make_unique<State>(); }
    const g4::ModelConfig& config() const override { return config_; }
    sv::Json identity() const override { return {}; }
    g4::ForwardResult forward_rows(std::span<const g4::RowPlan> rows) override {
        g4::ForwardResult result;
        result.rows = rows.size();
        result.vocab = kVocab;
        std::set<std::uint64_t> streams;
        if (rows.front().export_logits) result.logits.resize(rows.size() * kVocab);
        for (const auto& row : rows) {
            auto& txn = dynamic_cast<State::Txn&>(*row.transaction);
            require(row.position == txn.frontier() + txn.staged.size(), "wrong fake row position");
            require(row.output_row < rows.size(), "wrong fake output row");
            streams.insert(row.stream);
            txn.staged.push_back(row.token);
            if (inject_failure) throw std::runtime_error("fake forward failure");
            if (!row.export_logits) continue;

            std::uint32_t hash = 2166136261U;
            for (auto id : txn.state.history) hash = (hash ^ id) * 16777619U;
            for (auto id : txn.staged) hash = (hash ^ id) * 16777619U;
            const auto winner = hash % kVocab;
            for (std::uint32_t i = 0; i < kVocab; ++i)
                result.logits[row.output_row * kVocab + i] =
                    static_cast<float>((hash >> 24U) + (i == winner ? 64U : i)) * 0.03125F;
        }
        max_members = std::max(max_members, streams.size());
        return result;
    }

    std::size_t max_members = 0;
    bool inject_failure = false;

private:
    g4::ModelConfig config_;
};

using Scores = std::array<std::uint32_t, kVocab>;

Scores check_row(std::uint32_t width) {
    Fake fake;
    engine::CohortSlots slots(fake);
    sv::PackedSlotCohort backend(slots, width, engine::CohortSlots::max_rows, kContext);
    backend.set_prompt_passes({.emits_first = false});
    std::vector<sv::CohortGroup> groups;
    std::vector<std::uint32_t> tokens;
    for (std::uint32_t lane = width; lane-- > 0;) {
        const std::array<std::uint32_t, 2> prompt{3U + lane, 7U};
        backend.prefill(lane, prompt, true);
        groups.push_back({lane, 1U});
        tokens.push_back(4U + lane);
    }
    std::vector<std::uint32_t> picks(width);
    fake.inject_failure = true;
    try {
        backend.verify(groups, tokens, picks);
        require(false, "injected forward failure must propagate");
    } catch (const std::runtime_error& error) {
        require(std::string_view(error.what()) == "fake forward failure", "unexpected verify exception");
    }
    fake.inject_failure = false;
    backend.verify(groups, tokens, picks);
    const auto scores = backend.read_row_logits(0, 0);
    Scores bits{};
    for (std::size_t i = 0; i < bits.size(); ++i) bits[i] = std::bit_cast<std::uint32_t>(scores[i]);
    backend.discard_verify();
    backend.verify(groups, tokens, picks);
    const auto repeated = backend.read_final_logits(0);
    for (std::size_t i = 0; i < bits.size(); ++i)
        require(bits[i] == std::bit_cast<std::uint32_t>(repeated[i]), "discard changed lane logits");
    std::vector<std::uint32_t> keep(width);
    keep.back() = 1U;
    backend.commit(keep);
    require(fake.max_members == width, "did not execute requested physical width");
    for (std::uint32_t lane = 0; lane < width; ++lane) backend.release(lane);
    return bits;
}

using Ids = std::map<std::uint64_t, std::vector<std::uint32_t>>;

Ids generate(std::uint32_t width, std::span<const sv::CohortRequest> requests) {
    Fake fake;
    engine::CohortSlots slots(fake);
    sv::PackedSlotCohort backend(slots, width, engine::CohortSlots::max_rows, kContext);
    backend.set_prompt_passes({.emits_first = false});
    sv::CohortConfig cfg;
    cfg.prompt_slice = 3;
    cfg.forward_prompts = true;
    cfg.context_draft = false;
    cfg.max_draft = 0;
    sv::CohortDecoder decoder(backend, cfg);
    for (const auto& request : requests) decoder.submit(request);
    decoder.run();
    Ids out;
    for (auto& result : decoder.take_finished()) {
        require(result.error.empty(), "cohort request failed");
        const auto request = std::ranges::find(requests, result.id, &sv::CohortRequest::id);
        require(request != requests.end() && result.ids.size() == request->max_tokens, "short or unknown result");
        require(out.emplace(result.id, std::move(result.ids)).second, "duplicate result");
    }
    require(out.size() == requests.size(), "missing cohort result");
    require(fake.max_members == width, "scheduler never filled the physical width");
    return out;
}

} // namespace

int main() {
    try {
        const auto solo_row = check_row(1);
        require(check_row(4) == solo_row && check_row(8) == solo_row, "co-tenant changed lane score bits");

        std::array<sv::CohortRequest, 8> requests;
        Ids solo;
        for (std::uint32_t i = 0; i < requests.size(); ++i) {
            auto& request = requests[i];
            request.id = 10U + i;
            request.prompt = {i, 11U, 7U + i};
            request.prompt.resize(3U + i % 3U, 12U);
            request.max_tokens = 9U + i;
            solo.emplace(request.id, generate(1, std::span(&request, 1)).at(request.id));
        }
        for (const auto width : {4U, 8U}) {
            const auto ids = generate(width, std::span(requests).first(width));
            for (const auto& [id, actual] : ids)
                require(actual == solo.at(id), "shared scheduler changed fake token IDs");
        }
        std::cout << "GEMMA_PACKED_COHORT widths=1,4,8 logits_bitwise=yes ids_equal_solo=yes\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
