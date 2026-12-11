#include "cuda/core/select_segments.hpp"
#include "strix/model/bind.hpp"
#include "strix/model_data/deepseek_v4_1_flash.hpp"
#include "strix/model_data/ernie_5_5_flash_preview.hpp"
#include "strix/model_data/glm_5_3_flash.hpp"
#include "strix/model_data/minimax_m3_1_flash.hpp"
#include "strix/model_data/qwen3_8_flash_next.hpp"
#include "strix/model_data/qwen4_35b_a3b.hpp"

#include <array>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <type_traits>

namespace {
namespace sel = strix::cuda::core::select;
using Map = sel::SegmentScoreMap<8>;
static_assert(std::is_trivially_copyable_v<Map>);
static_assert(std::is_trivially_copyable_v<sel::SegmentRows<Map>>);
static_assert(std::is_trivially_copyable_v<sel::SegmentRows<const Map*>>);
static_assert(Map::capacity > 2);

void require(bool ok, const char* message) {
    if (ok) return;
    std::fprintf(stderr, "K5B segment producer FAIL: %s\n", message);
    std::exit(EXIT_FAILURE);
}
// Index shapes of every described model with a selected-key index, from the generated model_data headers.
// The descriptor-derived membership must admit and decline exactly as the former literals (ReLU 4x128,
// weighted 32x128 behind the 128 dim gate).
void check_index_shapes() {
    namespace md = strix::model_data;
    namespace shape = strix::attn_core::select_index;
    using strix::model::narrow;
    struct Described {
        const char* name;
        unsigned heads, dim;
        bool relu, weighted;
    };
    const Described models[] = {
        {"qwen3.8-flash-next", narrow<unsigned>(md::qwen3_8_flash_next::indexer::n_heads),
         narrow<unsigned>(md::qwen3_8_flash_next::indexer::head_dim), true, false},
        {"qwen4-35b-a3b", narrow<unsigned>(md::qwen4_35b_a3b::indexer::n_heads),
         narrow<unsigned>(md::qwen4_35b_a3b::indexer::head_dim), true, false},
        {"deepseek-v4.1-flash", narrow<unsigned>(md::deepseek_v4_1_flash::attention::index_n_heads),
         narrow<unsigned>(md::deepseek_v4_1_flash::attention::index_head_dim), false, true},
        {"glm-5.3-flash", narrow<unsigned>(md::glm_5_3_flash::attention::select::heads),
         narrow<unsigned>(md::glm_5_3_flash::attention::select::head_dim), false, true},
        {"minimax-m3.1-flash", narrow<unsigned>(md::minimax_m3_1_flash::dims::index_heads),
         narrow<unsigned>(md::minimax_m3_1_flash::dims::index_q / md::minimax_m3_1_flash::dims::index_heads), true,
         false},
        {"ernie-5.5-flash-preview", narrow<unsigned>(md::ernie_5_5_flash_preview::attention::indexer::index_n_heads),
         narrow<unsigned>(md::ernie_5_5_flash_preview::attention::indexer::index_head_dim), false, false},
    };
    for (const auto& m : models) {
        const sel::ScoreSpec spec{512, m.heads, m.dim, 4};
        const bool relu_before = m.heads == 4 && m.dim == 128;
        const bool weighted_before = m.heads == 32 && m.dim == 128;
        const bool relu = sel::relu_index_spec(spec), weighted = sel::weighted_index_spec(spec);
        std::printf("index shape %-24s %2ux%-3u relu %s weighted %s\n", m.name, m.heads, m.dim,
                    relu ? "admit" : "decline", weighted ? "admit" : "decline");
        require(relu == relu_before && weighted == weighted_before, m.name);
        require(relu == m.relu && weighted == m.weighted, "recorded index shape admission");
        require(sel::detail::tiled_relu_spec(spec) == relu, "segment admission uses the shared predicate");
    }
    require(shape::relu.heads == 4 && shape::relu.dim == 128 && shape::weighted.heads == 32 && shape::dim == 128,
            "compiled index shapes");
}
} // namespace

int main() {
    check_index_shapes();
    constexpr sel::ScoreSpec spec{512, 4, 128, 4};
    constexpr sel::SegmentScoreShape shape{96, 70, 550};
    constexpr sel::RowStrides stride{8, 5, 6};
    std::array<float, 96 * 8> query{};
    std::array<float, 96 * 5> scores{};
    std::array<unsigned, 96 * 6> selected{};
    const std::array<float, 2> keys{};
    const sel::RowBases base{query.data(), nullptr, scores.data(), selected.data()};
    const std::array input{sel::ScoreSegmentInput{3, 2045, nullptr},
                           sel::ScoreSegmentInput{69, 2048, keys.data()},
                           sel::ScoreSegmentInput{5, 2100, keys.data() + 1}};
    Map map;
    require(sel::pack_score_segments(input, shape, spec, map), "pack over 32 rows");
    require(map.count == 3 && map.segments[0].wave_end == 0 && map.segments[1].first_row == 3 &&
            map.segments[1].groups == 529 && map.segments[1].wave_end == 306 &&
            map.segments[2].first_row == 72 && map.segments[2].wave_end == 340,
            "row origins and wave prefixes exclude below-threshold segment");

    const sel::SegmentRows eager{base, stride, map};
    const auto* replay_map = &map;
    const sel::SegmentRows replay{base, stride, replay_map};
    sel::detail::VisibleRow row{};
    require(eager.load(3, row) && row.position == 2048 && row.row.keys == keys.data() &&
            row.row.query == query.data() + 3U * stride.query && row.row.scores == scores.data() + 3U * stride.scores &&
            row.row.selected == selected.data() + 3U * stride.selected, "cohort origins and pitches");
    require(eager.load(72, row) && row.position == 2100 && row.row.keys == keys.data() + 1 &&
            row.score(4).visible == 525 && row.pick(4).tail == 1, "segment boundary and partial tail");
    require(!eager.load(77, row) && !replay.load(95, row), "unused capture rows are inactive");

    auto invalid = input;
    invalid[1].rows = 0;
    require(!sel::pack_score_segments(invalid, shape, spec, map), "empty segment rejected");
    invalid[1].rows = 71;
    require(!sel::pack_score_segments(invalid, shape, spec, map), "segment row overflow");
    invalid = input;
    invalid[1].keys = nullptr;
    require(!sel::pack_score_segments(invalid, shape, spec, map), "missing active pool");
    invalid[1].keys = keys.data();
    invalid[1].first_position = std::numeric_limits<std::uint64_t>::max();
    require(!sel::pack_score_segments(invalid, shape, spec, map), "position overflow");
    require(!sel::pack_score_segments(input, {76, 70, 550}, spec, map), "cohort row overflow");
    require(!sel::pack_score_segments(input, {96, 70, 528}, spec, map), "group overflow");
    require(!sel::pack_score_segments(input, shape, {512, 4, 128, 0}, map), "invalid ratio");
    require(!sel::pack_score_segments(std::array<sel::ScoreSegmentInput, 9>{}, shape, spec, map),
            "descriptor capacity overflow");
    require(!sel::pack_score_segments(std::array{sel::ScoreSegmentInput{65536, 1ULL << 27U, keys.data()}},
                                      {65536, 65536, 1U << 27U}, spec, map), "wave prefix overflow");
    require(replay.load(72, row) && row.position == 2100, "failed packing leaves descriptor unchanged");

    const std::array replacement{sel::ScoreSegmentInput{33, 2070, keys.data() + 1}};
    require(sel::pack_score_segments(replacement, shape, spec, map), "replace replay descriptor");
    require(replay.load(32, row) && row.position == 2102 && row.row.keys == keys.data() + 1 &&
            !replay.load(33, row) && eager.load(72, row), "replay sees update and eager owns its value");
    require(sel::pack_score_segments({}, shape, spec, map) && !replay.load(0, row), "idle replay");
    std::puts("K5B CPU segment packing and replay admission PASS");
}
