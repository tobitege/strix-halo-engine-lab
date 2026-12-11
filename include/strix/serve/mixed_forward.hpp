#pragma once

#include "strix/serve/cohort_decode.hpp"

#include <algorithm>
#include <cstdint>
#include <limits>
#include <span>
#include <stdexcept>
#include <type_traits>
#include <vector>

namespace strix::serve {

// A row owns one state lane and can only see that lane's KV through its own
// position. The backend adds the committed frontier to row_in_member. This
// works for both a prompt chunk and a speculative suffix on an existing lane.
struct MixedForwardRow {
    static constexpr auto no_score = std::numeric_limits<std::uint32_t>::max();
    std::uint32_t member;
    std::uint32_t row_in_member;
    std::uint32_t token;
    std::uint32_t score;
    ForwardRowRole role;
};

// The step owns the member spans. Rows and score order are fixed across all
// layer stages. The staged prefix consists of verify windows and any decode
// anchors staged with them. Stateful stages keep each member in causal order.
class MixedForwardBatch {
public:
    MixedForwardBatch(std::span<const CohortForwardMember> members, std::uint32_t row_limit,
                      std::size_t score_count, std::size_t staged_members)
        : members_(members), staged_members_(staged_members) {
        if (members.empty() || members.size() > row_limit || staged_members > members.size())
            throw std::invalid_argument("mixed forward: invalid member extent");
        std::size_t rows = 0;
        std::size_t scores = 0;
        for (std::size_t index = 0; index < members.size(); ++index) {
            const auto& member = members[index];
            const auto prior = members.first(index);
            const auto count = member.tokens.size();
            const bool prompt = member.role == ForwardRowRole::prompt;
            if ((member.role != ForwardRowRole::decode && member.role != ForwardRowRole::verify && !prompt) ||
                count == 0U || count > row_limit - rows || member.scores > count ||
                (prompt ? (member.scores > 1U || index < staged_members) : (member.first || member.scores != count)) ||
                (member.role == ForwardRowRole::decode && count != 1U) ||
                (member.role == ForwardRowRole::verify && index >= staged_members) ||
                std::ranges::find(prior, member.lane, &CohortForwardMember::lane) != prior.end())
                throw std::invalid_argument("mixed forward: invalid member rows");
            rows += count;
            scores += member.scores;
        }
        if (scores != score_count) throw std::invalid_argument("mixed forward: invalid score extent");

        rows_.reserve(rows);
        std::uint32_t score = 0;
        for (std::uint32_t index = 0; index < members.size(); ++index) {
            const auto& member = members[index];
            const auto first_score = member.tokens.size() - member.scores;
            for (std::uint32_t row = 0; row < member.tokens.size(); ++row)
                rows_.push_back({index, row, member.tokens[row], row >= first_score ? score++ : MixedForwardRow::no_score,
                                 member.role});
        }
    }

    [[nodiscard]] std::span<const CohortForwardMember> members() const noexcept { return members_; }
    [[nodiscard]] std::span<const MixedForwardRow> rows() const noexcept { return rows_; }
    [[nodiscard]] std::size_t staged_members() const noexcept { return staged_members_; }

    template <class Visit>
    void visit_members(Visit visit) const {
        auto remaining = rows();
        for (const auto& member : members_) {
            visit(member, remaining.first(member.tokens.size()));
            remaining = remaining.subspan(member.tokens.size());
        }
    }

private:
    std::span<const CohortForwardMember> members_;
    std::size_t staged_members_;
    std::vector<MixedForwardRow> rows_;
};

// Equality is the model/backend binding's promise of the same installed image,
// operand arithmetic and epilogue for the stage. Shape-sensitive bodies must
// include that distinction and keep their original row geometry. Stable row
// indices let a packed kernel share even a discontiguous image without moving KV.
template <class Binding>
struct MixedStageImage {
    Binding binding;
    std::vector<std::uint32_t> rows;
};

template <class Select>
[[nodiscard]] auto mixed_stage_images(const MixedForwardBatch& batch, Select select, bool scored_only = false) {
    using Binding = std::remove_cvref_t<decltype(select(batch.rows().front(), batch.members().front()))>;
    std::vector<MixedStageImage<Binding>> images;
    for (std::uint32_t index = 0; index < batch.rows().size(); ++index) {
        const auto& row = batch.rows()[index];
        if (scored_only && row.score == MixedForwardRow::no_score) continue;
        const auto binding = select(row, batch.members()[row.member]);
        const auto image = std::ranges::find(images, binding, &MixedStageImage<Binding>::binding);
        if (image == images.end()) images.push_back({binding, {index}});
        else image->rows.push_back(index);
    }
    return images;
}

enum class MixedForwardStage : std::uint8_t { projection, lane_state, scores };

// The descriptor supplies its normal layer visits and stage order. Each
// stage retires for the whole batch before the next stage consumes its rows.
// A lane-state stage binds its incumbent attention/recurrent body by role over
// each member's causal range. A projection shares all compatible rows in one
// launch; different images or arithmetic get their own launch in the stage.
// Device callbacks bind these launches to an ordered stream. Any row indices
// needed past the callback must be copied to submission-owned storage.
template <class Stage, class Select, class Project, class LaneState>
void run_mixed_forward(const MixedForwardBatch& batch, std::span<const Stage> stages,
                       Select select, Project project, LaneState lane_state) {
    for (const auto& stage : stages) {
        if (stage.kind == MixedForwardStage::lane_state) {
            lane_state(stage, batch);
            continue;
        }
        const auto images = mixed_stage_images(batch, [&](const auto& row, const auto& member) {
            return select(stage, row, member);
        }, stage.kind == MixedForwardStage::scores);
        for (const auto& image : images) project(stage, batch, image.binding, std::span(image.rows));
    }
}

}  // namespace strix::serve
