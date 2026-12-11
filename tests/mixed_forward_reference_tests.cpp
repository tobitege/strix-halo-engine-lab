#include "cpu/core/backend.hpp"
#include "strix/serve/fixed_kv_cohort.hpp"

#include <array>
#include <bit>
#include <cmath>
#include <iostream>
#include <memory>
#include <numeric>
#include <ranges>

namespace {

using namespace strix::serve;
using Role = ForwardRowRole;
using Kind = MixedForwardStage;

void require(bool ok, const char* message) {
    if (!ok) throw std::runtime_error(message);
}

struct Model {
    static constexpr unsigned width = 2U, layers = 2U;
    using Row = std::array<float, width>;
    struct Stage { unsigned layer; Kind kind; };
    using Image = std::array<Row, width>;
    const std::array<Image, 2> images{{Image{{{0.725F, 0.145F}, {-0.21F, 1.21F}}},
                                       Image{{{-0.725F, 0.82F}, {1.12F, 0.08F}}}}};
    std::vector<Stage> stages;

    Model() {
        for (unsigned layer = 0; layer < layers; ++layer) {
            stages.push_back({layer, Kind::projection});
            stages.push_back({layer, Kind::lane_state});
        }
        stages.push_back({layers, Kind::scores});
    }

    const Image* image(Stage stage, Role role) const {
        return &images[stage.layer != 0U && role == Role::prompt ? 1U : 0U];
    }
};

using Row = Model::Row;
using State = std::array<std::vector<Row>, Model::layers>;

template <class Rows>
void project(const Model::Image& image, std::span<const Row> input, std::span<Row> output, const Rows& rows) {
    for (auto index : rows) output[index] = {};
    for (unsigned out = 0; out < Model::width; ++out)
        for (unsigned in = 0; in < Model::width; ++in) {
            const auto weight = image[out][in];
            for (auto index : rows) output[index][out] = std::fma(weight, input[index][in], output[index][out]);
        }
}

void attend(std::vector<Row>& kv, std::span<Row> rows, Role role) {
    const auto frontier = kv.size();
    kv.insert(kv.end(), rows.begin(), rows.end());
    for (std::size_t row = 0; row < rows.size(); ++row) {
        Row output{};
        // Two incumbent role policies. The prompt path sees its causal chunk
        // and prior KV. Decode/verify queries use the KV view at their position.
        const auto visible = std::span<const Row>(kv).first(frontier + row + 1U);
        for (const auto& value : visible)
            for (unsigned column = 0; column < Model::width; ++column)
                output[column] = std::fma(value[column], rows[row][column], output[column]);
        const Row scale{1.0F, role == Role::prompt ? 0.9F : 1.0F};
        strix::cpu::reference_kernels().rmsnorm_f32(output.data(), scale.data(), Model::width,
                                                   1e-6F, rows[row].data(), 1U, {});
    }
}

Row embed(unsigned token) { return {static_cast<float>(token) / 13.0F, 1.0F - static_cast<float>(token) / 9.0F}; }
unsigned pick(const Row& row) { return row[0] >= row[1] ? 0U : 1U; }

class ReferenceDecoder {
public:
    std::vector<State> states;
    std::vector<Row> scores;
    std::vector<std::vector<std::uint32_t>> projected_rows;
    std::vector<std::vector<Role>> attention_roles;
    unsigned mixed_steps = 0U;
    bool fail = false;

    void allocate_slots(unsigned lanes) { states.resize(lanes); }
    void prefill_slot(unsigned lane, std::span<const unsigned> tokens, bool first) {
        (void)prefill_slot_first(lane, tokens, first);
    }
    unsigned prefill_slot_first(unsigned lane, std::span<const unsigned> tokens, bool first) {
        scores.clear();
        return prefill_slot_piece(lane, tokens, first, true);
    }
    unsigned prefill_slot_piece(unsigned lane, std::span<const unsigned> tokens, bool first, bool final) {
        auto& state = states.at(lane);
        if (first) state = {};
        auto rows = solo(tokens, Role::prompt, state);
        if (final) scores.assign(1U, rows.back());
        return pick(rows.back());
    }
    void decode_slots(std::span<const unsigned> lanes, std::span<const unsigned> tokens, std::span<unsigned> top) {
        scores.clear();
        for (std::size_t row = 0; row < lanes.size(); ++row) {
            scores.push_back(solo(tokens.subspan(row, 1U), Role::decode, states.at(lanes[row])).front());
            top[row] = pick(scores.back());
        }
    }
    void stage_slot_rows(std::span<const strix::session::SlotRows> lanes, std::span<const unsigned> tokens,
                         std::span<unsigned> top) {
        scores.clear();
        staged_.clear();
        std::size_t offset = 0U;
        for (const auto& lane : lanes) {
            auto& stage = staged_.emplace_back(states.at(lane.slot));
            const auto rows = solo(tokens.subspan(offset, lane.rows), lane.rows == 1U ? Role::decode : Role::verify, stage);
            for (const auto& row : rows) {
                scores.push_back(row);
                top[offset++] = pick(row);
            }
        }
    }
    void commit_slot_rows(std::span<const strix::session::SlotRows> lanes, std::span<const unsigned>,
                          std::span<const unsigned> keep) {
        for (std::size_t i = 0; i < lanes.size(); ++i) {
            auto& dest = states.at(lanes[i].slot);
            for (unsigned layer = 0; layer < Model::layers; ++layer)
                staged_[i][layer].resize(dest[layer].size() + keep[i]);
            dest = std::move(staged_[i]);
        }
        staged_.clear();
    }

    unsigned logit_width() const { return Model::width; }
    bool final_logits_supported() const { return true; }
    void read_slot_logits(unsigned row, std::span<float> output) const { std::ranges::copy(scores.at(row), output.begin()); }
    unsigned max_slot_window() const { return 3U; }
    unsigned max_mixed_rows() const { return 8U; }
    bool co_forward_prompt_eligible(const CohortPrefillScope&) const { return true; }
    bool phase_programs = false;
    bool retry_in_phases = false;
    ForwardPromptRows co_forward_limits() const {
        return {.rows = 8U, .prompt_rows = 64U, .co_forward_rows = 12U, .members = 4U,
                .unified_verify_rows = 8U, .phase_programs = phase_programs};
    }
    bool admits_staged_programs(std::span<const CohortPrompt> prompts, std::span<const CohortGroup> target,
                                std::size_t) const {
        return phase_programs && !prompts.empty() && !target.empty();
    }
    bool can_group_co_forward_piece(std::size_t) const { return false; }
    void prefill_group_chunks(std::span<const CohortPrompt>, std::span<unsigned>) {
        throw std::logic_error("unexpected packed prompt in the phase fallback fixture");
    }

    bool forward_slots_mixed(const MixedForwardBatch& batch, std::span<unsigned> top) {
        if (retry_in_phases) return false;
        auto working = states;
        for (const auto& member : batch.members()) if (member.first) working.at(member.lane) = {};
        std::vector<Row> activations;
        for (const auto& row : batch.rows()) activations.push_back(embed(row.token));
        std::vector<Row> projected(activations.size());
        std::vector<Row> next_scores(top.size());
        projected_rows.clear();
        attention_roles.clear();
        run_mixed_forward(batch, std::span<const Model::Stage>(model_.stages),
            [&](const auto& stage, const auto& row, const auto&) { return model_.image(stage, row.role); },
            [&](const auto& stage, const auto&, const Model::Image* image, std::span<const std::uint32_t> indices) {
                projected_rows.emplace_back(indices.begin(), indices.end());
                project(*image, activations, projected, indices);
                for (auto index : indices) {
                    if (stage.kind == Kind::scores) next_scores[batch.rows()[index].score] = projected[index];
                    else activations[index] = projected[index];
                }
            }, [&](const auto& stage, const MixedForwardBatch& state_rows) {
                auto& roles = attention_roles.emplace_back();
                std::size_t offset = 0U;
                state_rows.visit_members([&](const auto& member, auto rows) {
                    for (const auto& row : rows) roles.push_back(row.role);
                    attend(working.at(member.lane)[stage.layer], std::span(activations).subspan(offset, rows.size()), member.role);
                    offset += rows.size();
                });
                if (fail) throw std::runtime_error("injected state-stage failure");
            });

        const auto staged = batch.staged_members();
        staged_.clear();
        for (const auto& member : batch.members().first(staged)) staged_.push_back(std::move(working[member.lane]));
        for (const auto& member : batch.members().subspan(staged)) states[member.lane] = std::move(working[member.lane]);
        scores = std::move(next_scores);
        std::ranges::transform(scores, top.begin(), pick);
        if (batch.rows().front().role != Role::prompt && batch.rows().back().role == Role::prompt) ++mixed_steps;
        return true;
    }

private:
    Model model_;
    std::vector<State> staged_;

    std::vector<Row> solo(std::span<const unsigned> tokens, Role role, State& state) const {
        std::vector<Row> rows(tokens.size());
        std::vector<Row> output(rows.size());
        std::ranges::transform(tokens, rows.begin(), embed);
        for (const auto stage : model_.stages) {
            if (stage.kind == Kind::lane_state) attend(state[stage.layer], rows, role);
            else {
                project(*model_.image(stage, role), rows, output, std::views::iota(std::size_t{0}, rows.size()));
                rows.swap(output);
            }
        }
        return rows;
    }
};

std::vector<std::uint32_t> bytes(std::span<const float> row) {
    std::vector<std::uint32_t> result;
    for (const auto value : row) result.push_back(std::bit_cast<std::uint32_t>(value));
    return result;
}

void scheduled_reference() {
    const auto run = [](bool mixed) {
        auto decoder = std::make_unique<ReferenceDecoder>();
        auto& engine = *decoder;
        FixedKvCohort<ReferenceDecoder> backend(std::move(decoder), 64U, 3U, 3U, {}, 8U);
        CohortConfig config;
        config.forward_prompts = mixed;
        config.prompt_slice = 8U;
        CohortDecoder cohort(backend, config);
        CohortRequest anchor;
        anchor.id = 1U;
        anchor.prompt = {3U, 5U, 7U};
        anchor.max_tokens = 20U;
        cohort.submit(anchor);
        cohort.step();
        CohortRequest late;
        late.id = 2U;
        late.prompt = {11U, 13U, 17U, 19U, 23U};
        late.max_tokens = 6U;
        cohort.submit(late);
        cohort.run();
        std::array<std::vector<unsigned>, 2> result;
        const auto replies = cohort.take_finished();
        require(replies.size() == result.size(), "both staggered requests must finish");
        for (const auto& reply : replies) {
            require(reply.error.empty(), "scheduled reference request failed");
            result.at(reply.id - 1U) = reply.ids;
        }
        require((engine.mixed_steps != 0U) == mixed, "the staggered arrival did not exercise the requested route");
        return result;
    };
    require(run(false) == run(true), "the scheduler changed IDs for a staggered request");
}

void verify_reference() {
    auto decoder = std::make_unique<ReferenceDecoder>();
    auto& engine = *decoder;
    ReferenceDecoder solo;
    solo.allocate_slots(3U);
    FixedKvCohort<ReferenceDecoder> cohort(std::move(decoder), 64U, 3U, 3U, {}, 8U);
    const unsigned seed[] = {7U, 13U};
    for (unsigned lane = 0; lane < 2U; ++lane) {
        cohort.prefill(lane, seed, true);
        solo.prefill_slot(lane, seed, true);
    }
    const unsigned first_piece[] = {11U, 17U, 19U}, final_piece[] = {23U, 29U};
    const unsigned tokens[] = {3U, 5U, 7U, 31U};
    const CohortGroup groups[] = {{0U, 3U}, {1U, 1U}};
    const strix::session::SlotRows lanes[] = {{0U, 3U}, {1U, 1U}};
    const unsigned keep[] = {2U, 1U};
    std::array<unsigned, 4> actual{}, expected{};
    for (const bool first : {true, false}) {
        const CohortPrompt prompt{2U, first ? std::span<const unsigned>(first_piece) : std::span<const unsigned>(final_piece),
            first, 20U, !first, 5U, true};
        if (first) {
            engine.fail = true;
            bool failed = false;
            try { cohort.verify_with_prompts(std::span(&prompt, 1U), groups, tokens, actual); }
            catch (const std::runtime_error&) { failed = true; }
            require(failed && engine.states == solo.states, "failed stage must leave published state alone");
            engine.fail = false;
        }
        cohort.verify_with_prompts(std::span(&prompt, 1U), groups, tokens, actual);
        const auto first_id = solo.prefill_slot_piece(2U, prompt.tokens, first, !first);
        if (!first) {
            require(cohort.prefill_top(2U) == first_id, "terminal prompt id differs");
            require(bytes(cohort.read_final_logits(2U)) == bytes(solo.scores.front()), "terminal prompt logits differ");
        }
        solo.stage_slot_rows(lanes, tokens, expected);
        require(actual == expected, "verify ids differ from solo");
        for (unsigned row = 0; row < expected.size(); ++row)
            require(bytes(engine.scores.at(row)) == bytes(solo.scores.at(row)), "verify logits differ from solo");
        cohort.commit(keep);
        solo.commit_slot_rows(lanes, tokens, keep);
        for (unsigned lane = 0; lane < 3U; ++lane)
            for (unsigned layer = 0; layer < Model::layers; ++layer) {
                const auto& actual_kv = engine.states[lane][layer];
                const auto& sole_kv = solo.states[lane][layer];
                require(actual_kv.size() == sole_kv.size(), "incorrect accepted KV frontier");
                for (std::size_t row = 0; row < actual_kv.size(); ++row)
                    require(bytes(actual_kv[row]) == bytes(sole_kv[row]), "KV bits differ after partial keep");
            }
        const auto physical = static_cast<std::uint32_t>(4U + prompt.tokens.size());
        std::vector<std::uint32_t> all(physical);
        std::iota(all.begin(), all.end(), 0U);
        require(engine.projected_rows.front() == all && engine.projected_rows[1] == std::vector<std::uint32_t>{0, 1, 2, 3},
                "stage 0 must share one image and stage 1 must bind phase images");
        require(engine.projected_rows.size() == (first ? 4U : 5U), "duplicate image sweep or score for a nonterminal prompt");
        require(engine.attention_roles.size() == Model::layers && engine.attention_roles[0] == engine.attention_roles[1] &&
                engine.attention_roles[0][0] == Role::verify && engine.attention_roles[0][3] == Role::decode &&
                engine.attention_roles[0][4] == Role::prompt, "role mask must reach each layer in decode-first order");
    }
}

void phase_packet_fallback() {
    const auto run = [](bool fallback) {
        auto decoder = std::make_unique<ReferenceDecoder>();
        decoder->phase_programs = true;
        decoder->retry_in_phases = fallback;
        FixedKvCohort<ReferenceDecoder> cohort(std::move(decoder), 64U, 3U, 2U, {}, 8U);
        const std::array seed{3U, 5U};
        cohort.prefill(0U, seed, true);
        const std::array prompt_ids{7U, 11U, 13U};
        const CohortPrompt prompts[] = {{1U, prompt_ids, true, 0U, true, prompt_ids.size(), true}};
        const CohortGroup groups[] = {{0U, 1U, true}};
        const unsigned tokens[] = {cohort.prefill_top(0U)}, keep[] = {1U};
        unsigned picks[1]{};
        cohort.verify_with_prompts(prompts, groups, tokens, picks);
        require(cohort.verify_work().passes == (fallback ? 2U : 1U), "mixed retry used the wrong number of programs");
        std::array result{bytes(cohort.read_final_logits(0U)), bytes(cohort.read_final_logits(1U))};
        cohort.commit(keep);
        cohort.release(1U);
        return result;
    };
    require(run(false) == run(true), "the phase retry changed the prompt or decode scores");
}

}  // namespace

int main() {
    try { verify_reference(); scheduled_reference(); phase_packet_fallback(); }
    catch (const std::exception& error) { std::cerr << error.what() << '\n'; return 1; }
    return 0;
}
