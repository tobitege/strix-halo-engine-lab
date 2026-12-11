// Host invariants of the shared block-diffusion drafter (strix::spec::dflash).
#include "strix/spec/dflash/dflash_drafter.hpp"
#include "strix/lowprec/q6p32.hpp"
#include "strix/spec/dflash/linears.hpp"
#include "strix/serve/json.hpp"
#include "strix/env_flags.hpp"
#include "strix/token_sampling.hpp"
#include "../src/spec/dflash/dflash_rows.hpp"
#include "../src/spec/dflash/resident_plan.hpp"
#include "strix/profile/drafter.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <cstdio>
#include <cstdlib>
#include <map>
#include <random>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace {

using namespace strix::spec::dflash;

int failures = 0;
void check(bool ok, const char* what) {
    if (!ok) {
        std::fprintf(stderr, "FAIL %s\n", what);
        ++failures;
    }
}

void resident_selector_path() {
    using namespace strix;
    constexpr unsigned k = 2U;
    const std::array<std::uint32_t, 4> candidates{7U, 1U, 6U, 3U};
    const std::array<float, 8> edges{0.0F, 0.0F, 0.0F, 0.0F, 2.0F, -1.0F, -3.0F, 2.0F};
    TokenSampler sampler(TokenSamplingPolicy{.temperature = 0.6F, .seed = 19U}, {});
    exec::ResidentDraftVerifyInput input{.lease = {1U, 3U, 0U},
        .rng_key = speculation_rng_detail::identity_key(sampler.rng_identity()),
        .frontier = 64U, .anchor = 3U, .context = 80U, .remaining = 3U};
    std::array<std::uint32_t, 2> picks{};
    std::array<std::uint32_t, 4> sorted{};
    std::array<double, 4> probabilities{};
    ResidentTokenDraftBatch batch{};
    unsigned failure = 0U;
    row_ops::SamplePath path{edges.data(), candidates.data(), 2U, k, 8U, 0.6, false, false,
        &input, picks.data(), sorted.data(), probabilities.data(), &batch, &failure};
    path(0U);
    const auto predecessor = sampler.draft_uniform(65U) < 0.5 ? 0U : 1U;
    check(failure == 0U && batch.count == 2U && picks.front() == candidates[predecessor],
          "resident selector uses the request's absolute position draw and selector order");
    const auto offset = (2U + predecessor) * k;
    Draft reference;
    reference.tokens = {picks[1]};
    reference.candidates.assign(candidates.begin() + 2, candidates.end());
    reference.scores.assign(edges.begin() + offset, edges.begin() + offset + k);
    const auto expected = proposal(reference, 0U, k, 0.6);
    check(sorted[2] == expected.tokens[1] && sorted[3] == expected.tokens[0] &&
          std::abs(probabilities[2] - expected.probabilities[1]) < 1e-14 &&
          std::abs(probabilities[3] - expected.probabilities[0]) < 1e-14,
          "resident q is the complete oracle softmax of the predecessor actually sampled");
    path.coupled = true;
    path.argmax = true;
    path(0U);
    check(picks[0] == 7U && probabilities[0] == 0.0 && probabilities[1] == 1.0,
          "coupled argmax follows the first selector column on ties and has delta q");
    const std::array<std::uint32_t, 4> duplicate{7U, 7U, 6U, 3U};
    path.candidates = duplicate.data();
    path(0U);
    check(failure != 0U && batch.count == 0U, "duplicate proposal support cannot be published");
}

// The published DFlash 2 drafter config of Inkling 2 Mini (trimmed to the read keys).
constexpr const char* kInklingConfig = R"({
  "architectures": ["DFlash2DraftModel"],
  "dflash_config": {"block_size": 8, "conv_group_size": 16, "conv_kernel_size": 2, "final_logit_softcapping": 30.0,
    "mask_token_id": 200056, "selector_rank": 256, "selector_softcap_mode": "after_correction", "selector_top_k": 16,
    "target_layer_ids": [5, 23, 41, 48]},
  "head_dim": 128, "hidden_act": "silu", "hidden_size": 2304, "intermediate_size": 6912, "is_causal": false,
  "num_attention_heads": 32, "num_hidden_layers": 5, "num_key_value_heads": 8, "rms_norm_eps": 1e-06,
  "rope_parameters": {"rope_theta": 10000.0, "rope_type": "default"}, "sliding_window": 2048,
  "use_sliding_window": true, "vocab_size": 201024})";

std::string tiny_config(bool conv, bool selector) {
    std::string d = R"("block_size": 4, "mask_token_id": 63, "target_layer_ids": [1, 2])";
    if (conv) d += R"(, "conv_kernel_size": 2, "conv_group_size": 8)";
    if (selector) d += R"(, "selector_rank": 8, "selector_top_k": 4, "final_logit_softcapping": 30.0, "selector_softcap_mode": "after_correction")";
    return R"({"hidden_size": 32, "num_attention_heads": 4, "num_key_value_heads": 2, "head_dim": 8, "intermediate_size": 48,
      "num_hidden_layers": 2, "vocab_size": 64, "rms_norm_eps": 1e-6, "rope_theta": 10000.0, "use_sliding_window": true,
      "sliding_window": 6, "dflash_config": {)" + d + "}}";
}

class TestWeights final : public Weights {
public:
    std::map<std::string, std::vector<float>> t;
    [[nodiscard]] std::span<const float> tensor(const std::string& name) const override { return t.at(name); }
};

std::unique_ptr<TestWeights> copy_weights(const Config& config, std::uint64_t seed) {
    auto source = synthetic_weights(config, seed);
    auto out = std::make_unique<TestWeights>();
    for (const auto& [name, extents] : inventory(config)) {
        const auto v = source->tensor(name);
        out->t[name].assign(v.begin(), v.end());
    }
    return out;
}

class TinyTarget final : public Target {
public:
    explicit TinyTarget(std::uint32_t hidden) : hidden_(hidden), table_(64U * hidden), head_(64U * hidden) {
        std::mt19937_64 rng(7);
        std::uniform_real_distribution<float> d(-1.0F, 1.0F);
        for (auto& x : table_) x = d(rng);
        for (auto& x : head_) x = d(rng);
    }
    void embed(std::uint32_t token, std::span<float> row) override {
        for (std::uint32_t i = 0; i < hidden_; ++i) row[i] = table_[std::size_t{token} * hidden_ + i];
    }
    [[nodiscard]] std::uint32_t vocab_out() const override { return 60U; }  // the padded tail is never proposed
    void head(std::span<const float> rows, std::uint32_t count, std::span<float> logits) override {
        for (std::uint32_t r = 0; r < count; ++r)
            for (std::uint32_t v = 0; v < 60U; ++v) {
                float s = 0.0F;
                for (std::uint32_t i = 0; i < hidden_; ++i) s += rows[std::size_t{r} * hidden_ + i] * head_[std::size_t{v} * hidden_ + i];
                logits[std::size_t{r} * 60U + v] = s;
            }
        head_rows.assign(rows.begin(), rows.end());
        head_logits.assign(logits.begin(), logits.end());
    }

    std::vector<float> head_rows, head_logits;

private:
    std::uint32_t hidden_;
    std::vector<float> table_, head_;
};

std::vector<float> taps_for(const Config& c, std::uint32_t rows, std::uint64_t seed) {
    std::vector<float> taps(std::size_t{rows} * c.tap_width());
    std::mt19937_64 rng(seed);
    std::normal_distribution<float> d(0.0F, 1.0F);
    for (auto& x : taps) x = d(rng);
    return taps;
}

Draft run(const Config& c, std::unique_ptr<Weights> w, Target& target, const std::vector<float>& taps, std::uint32_t rows,
          unsigned threads, Path path = Path::greedy, double temperature = 0.0, std::uint64_t seed = 0) {
    Drafter drafter(c, std::move(w), target, threads);
    drafter.append_context(taps, rows);
    Draft d;
    drafter.draft(5U, c.block - 1U, d, path, temperature, seed);
    return d;
}

void resident_plan_matches_host() {
    using namespace strix::spec;
    const auto c = Config::from_json_text(kInklingConfig);
    const ResidentPlan plan(c, 200058U, 128U, row_ops::kMaxTopK, true);
    check(plan.block == 8U && plan.max_drafts() == 7U && plan.group == 4U && plan.query_width == 4096U &&
          plan.kv_width == 1024U && plan.delta_width == 576U && plan.context_chunk == 128U &&
          plan.top_k == 16U && plan.ring_slots() == 2056U, "resident Inkling DFlash plan");
    check(rows_needed(Drafter::policy(c), 0U, 7U) == plan.block &&
          rows_needed(Drafter::policy(c), 0U, 1U) == plan.block &&
          proposal_row(Drafter::policy(c), 6U) == 7U, "one full bidirectional block for every requested depth");

    using strix::attn_core::mask::block_row_range;
    unsigned projected = 0U;
    std::vector<unsigned> slots(plan.ring_slots());
    for (const auto end : {3U, 4095U, 4095U, 4097U, 4104U, 6200U}) {
        const auto span = plan.context_append(projected, end);
        const auto row0 = block_row_range(end, plan.block, 0U, plan.attention_window());
        check(span.begin == std::max(projected, row0.begin) && span.end == end,
              "project only the newly committed suffix needed by the host mask");
        for (auto i = span.begin; i < span.end; ++i) slots[i % plan.ring_slots()] = i;
        for (auto i = end; i < row0.end; ++i) slots[i % plan.ring_slots()] = ~0U; // transient block K/V
        for (auto i = row0.begin; i < row0.end; ++i)
            check(slots[i % plan.ring_slots()] == (i < end ? i : ~0U),
                  "transient block and ring wrap preserve visible committed rows");
        projected = end;
    }
    try {
        (void)plan.context_append(projected, projected - 1U);
        check(false, "committed tap rollback is rejected");
    } catch (const std::invalid_argument&) {}
    try {
        (void)ResidentPlan(c, 15U, 128U, row_ops::kMaxTopK, true);
        check(false, "selector wider than the target head is rejected");
    } catch (const std::invalid_argument&) {}
    try {
        (void)ResidentPlan(c, 200058U, 7U, row_ops::kMaxTopK, true);
        check(false, "the full bidirectional block must fit one dense launch");
    } catch (const std::invalid_argument&) {}
    auto one = c;
    one.window = 1U;
    const ResidentPlan block_only(one, 200058U, 128U, row_ops::kMaxTopK, false);
    check(block_only.row_window && block_only.context_append(0U, 64U).begin == 64U,
          "a one-position window sees the block and no prior context");

    // GQA=8 (Qwen4-shape 16Q / 2KV, head_dim=128) is admitted alongside GQA=4 (Inkling2 32Q / 8KV).
    auto qwen4 = c;
    qwen4.hidden = 2048U;
    qwen4.heads = 16U;
    qwen4.kv_heads = 2U;
    qwen4.head_dim = 128U;
    qwen4.intermediate = 6144U;
    qwen4.vocab = 248320U;
    qwen4.block = 16U;
    qwen4.window = 2048U;
    qwen4.conv_taps = 0U;
    qwen4.conv_group = 0U;
    qwen4.selector_rank = 0U;
    qwen4.target_layers = {19U, 23U, 27U, 31U, 35U};
    const ResidentPlan plan_gqa8(qwen4, 98304U, 256U, row_ops::kMaxTopK, true);
    check(plan_gqa8.group == 8U && plan_gqa8.block == 16U && plan_gqa8.max_drafts() == 15U &&
              plan_gqa8.query_width == 2048U && plan_gqa8.kv_width == 256U && plan_gqa8.delta_width == 0U &&
              plan_gqa8.top_k == 1U && plan_gqa8.ring_slots() == 2064U,
          "resident GQA=8 (16Q/2KV) DFlash plan");

    // Non-divisible and unsupported GQA ratios are rejected.
    auto bad_div = qwen4;
    bad_div.heads = 15U;
    bad_div.kv_heads = 2U;
    try {
        (void)ResidentPlan(bad_div, 98304U, 256U, row_ops::kMaxTopK, true);
        check(false, "non-divisible GQA head geometry is rejected");
    } catch (const std::invalid_argument&) {}

    auto bad_ratio = qwen4;
    bad_ratio.heads = 12U;
    bad_ratio.kv_heads = 2U;  // group = 6 (unsupported)
    try {
        (void)ResidentPlan(bad_ratio, 98304U, 256U, row_ops::kMaxTopK, true);
        check(false, "unsupported GQA ratio is rejected");
    } catch (const std::invalid_argument&) {}

    auto zero_kv = qwen4;
    zero_kv.kv_heads = 0U;
    try {
        (void)ResidentPlan(zero_kv, 98304U, 256U, row_ops::kMaxTopK, true);
        check(false, "zero kv_heads is rejected");
    } catch (const std::invalid_argument&) {}
}

void resident_selector_matches_host() {
    using namespace row_ops;
    auto c = Config::from_json_text(tiny_config(true, true));
    c.block = 8U;
    c.selector_top_k = 16U;
    c.selector_rank = 11U;  // exercise the tail of the reference dot reduction
    constexpr unsigned vocab = 60U, anchor = 5U;
    const unsigned steps = c.block - 1U, k = c.selector_top_k, rank = c.selector_rank;

    for (const bool cap_after : {false, true}) {
        c.softcap_after_correction = cap_after;
        auto weights = copy_weights(c, 19U);
        // The projection copies a known portion of the host head input, so
        // the device selector can use the same hidden rows as the host oracle.
        auto& projection = weights->t.at("candidate_selector.hidden_projection.weight");
        std::fill(projection.begin(), projection.end(), 0.0F);
        for (unsigned i = 0; i < rank; ++i) projection[std::size_t{i} * c.hidden + i] = 1.0F;
        const auto pack = [&](const char* name) {
            auto& codebook = weights->t.at(name);
            std::vector<std::uint16_t> bf16;
            for (auto& value : codebook) {
                value = bf16_round(value);
                bf16.push_back(static_cast<std::uint16_t>(std::bit_cast<std::uint32_t>(value) >> 16U));
            }
            return bf16;
        };
        const auto pred = pack("candidate_selector.predecessor_codebook");
        const auto succ = pack("candidate_selector.successor_codebook");
        TinyTarget target(c.hidden);
        const auto oracle = run(c, std::move(weights), target, taps_for(c, 17U, 53U), 17U, 1U);
        std::vector<float> unary(std::size_t{steps} * k), hidden(std::size_t{steps} * rank);
        std::vector<std::uint32_t> candidates(unary.size()), picks(steps);
        for (unsigned j = 0; j < steps; ++j) {
            TopList<kMaxTopK> top;
            top.clear();
            for (unsigned id = 0; id < vocab; ++id) top.offer(target.head_logits[std::size_t{j} * vocab + id], id, k);
            std::copy_n(top.id, k, candidates.data() + std::size_t{j} * k);
            std::copy_n(top.value, k, unary.data() + std::size_t{j} * k);
            std::copy_n(target.head_rows.data() + std::size_t{j} * c.hidden, rank, hidden.data() + std::size_t{j} * rank);
        }
        std::vector<float> scores(std::size_t{steps} * k * k);
        unsigned failure = 0U;
        const EdgeScores edge{unary.data(), candidates.data(), hidden.data(), pred.data(), succ.data(),
                              anchor, c.vocab, k, rank, c.softcap, !cap_after, scores.data(), &failure};
        for (std::size_t i = 0; i < scores.size(); ++i) edge(i);
        GreedyPath{scores.data(), candidates.data(), steps, k, picks.data()}(0U);
        check(failure == 0U && candidates == oracle.candidates && picks == oracle.tokens,
              "resident top-16 support and all seven greedy picks match the host drafter");
        unsigned previous = 0U;
        for (unsigned j = 0; j < steps; ++j) {
            const auto offset = std::size_t{j} * k;
            check(std::memcmp(scores.data() + (offset + previous) * k, oracle.scores.data() + offset,
                              k * sizeof(float)) == 0, "resident edge scores match the host drafter bitwise");
            const auto* first = candidates.data() + offset;
            previous = static_cast<unsigned>(std::find(first, first + k, picks[j]) - first);
        }
    }
}

// A drafter directory written from synthetic weights (BF16 safetensors + config.json): the device loader's host half.
std::filesystem::path write_drafter_dir(const Config& c, const std::string& config_text, std::uint64_t seed,
                                        bool embedded = false) {
    const auto dir = std::filesystem::temp_directory_path() / ("strix-dflash-test-" + std::to_string(seed) + (embedded ? "-packed" : ""));
    std::filesystem::create_directories(dir);
    std::ofstream(dir / "config.json", std::ios::binary) << config_text;
    const auto weights = synthetic_weights(c, seed);
    std::string header = "{";
    std::vector<std::uint16_t> data;
    if (embedded) {
        const auto encoded = strix::serve::Json(config_text).dump();
        header += "\"__metadata__\":{\"" + std::string(embedded_config_key) + "\":" + encoded +
                  "},\"target.weight\":{\"dtype\":\"BF16\",\"shape\":[1],\"data_offsets\":[0,2]}";
        data.push_back(0U);
    }
    for (const auto& [name, extents] : inventory(c)) {
        const auto v = weights->tensor(name);
        const auto first = data.size() * 2U;
        for (const float x : v) {
            std::uint32_t u = 0;
            std::memcpy(&u, &x, sizeof(u));
            data.push_back(static_cast<std::uint16_t>((u + 0x7fffU + ((u >> 16U) & 1U)) >> 16U));
        }
        std::string shape;
        for (const auto e : extents) shape += (shape.empty() ? "" : ",") + std::to_string(e);
        header += (header.size() > 1 ? "," : "") + std::string("\"") + (embedded ? std::string(embedded_prefix) : std::string{}) + name + "\":{\"dtype\":\"BF16\",\"shape\":[" + shape +
                  "],\"data_offsets\":[" + std::to_string(first) + "," + std::to_string(data.size() * 2U) + "]}";
    }
    header += "}";
    while (header.size() % 8U) header += ' ';
    std::ofstream file(dir / "model.safetensors", std::ios::binary);
    const std::uint64_t n = header.size();
    file.write(reinterpret_cast<const char*>(&n), sizeof(n));
    file.write(header.data(), static_cast<std::streamsize>(header.size()));
    file.write(reinterpret_cast<const char*>(data.data()), static_cast<std::streamsize>(data.size() * 2U));
    return dir;
}

bool same(const Draft& a, const Draft& b) {
    const auto same_bits = [](std::span<const float> x, std::span<const float> y) {
        return x.size() == y.size() && (x.empty() || std::memcmp(x.data(), y.data(), x.size_bytes()) == 0);
    };
    return a.tokens == b.tokens && a.candidates == b.candidates && same_bits(a.q, b.q) && same_bits(a.scores, b.scores);
}

}  // namespace

// Wide-cohort launch plan of one drafter round: the block K/V store + flash take one launch each per 64 lanes (16, 17
// and 64 lanes: 2 per layer; the 16-lane decode band took 2 / 4 / 8), the committed taps of 255 / 256 / 257 rows take
// 1 / 1 / 2 context passes at the incumbent 256-row pass and one pass under STRIX_DRAFT_CONTEXT_ROWS=512, and each
// pass widens / rotates / stores its slices in one tap launch per 64 slices.
void resident_round_launch_plan() {
    using namespace strix::spec;
    const auto c = Config::from_json_text(kInklingConfig);
    const ResidentPlan incumbent(c, 200058U, 512U, row_ops::kMaxTopK, true);
    const ResidentPlan wide(c, 200058U, 512U, row_ops::kMaxTopK, true, 512U);
    const ResidentPlan bounded(c, 200058U, 384U, row_ops::kMaxTopK, true, 4096U);
    check(incumbent.context_chunk == 256U && wide.context_chunk == 512U && bounded.context_chunk == 384U,
          "context pass rows: incumbent 256, widened up to the target's dense rows");
    check(ResidentPlan(c, 200058U, 128U, row_ops::kMaxTopK, true, 512U).context_chunk == 128U,
          "a widened pass never exceeds the dense rows");
    for (const auto& [lanes, launches] : {std::pair{1U, 2U}, std::pair{16U, 2U}, std::pair{17U, 2U},
                                         std::pair{64U, 2U}, std::pair{65U, 4U}})
        check(ResidentPlan::attention_launches(lanes) == launches, "block store + flash launches per layer");
    // `lanes` lanes share `rows` newly committed rows (first lanes take the remainder), each from its own frontier.
    const auto ranges = [](unsigned lanes, unsigned rows) {
        std::vector<LaneTapRange> out;
        for (unsigned l = 0; l < lanes; ++l) {
            const unsigned take = rows / lanes + (l < rows % lanes ? 1U : 0U);
            const unsigned begin = 1000U + 37U * l;
            out.push_back({begin, begin + take});
        }
        return out;
    };
    struct Case {
        unsigned lanes, rows, passes;
    };
    for (const auto& k : {Case{16U, 255U, 1U}, Case{16U, 256U, 1U}, Case{16U, 257U, 2U}, Case{17U, 255U, 1U},
                          Case{17U, 256U, 1U}, Case{17U, 257U, 2U}, Case{64U, 255U, 1U}, Case{64U, 256U, 1U},
                          Case{64U, 257U, 2U}}) {
        const auto lanes = ranges(k.lanes, k.rows);
        const auto passes = incumbent.context_passes(lanes);
        const auto wide_passes = wide.context_passes(lanes);
        unsigned rows = 0U, wide_rows = 0U, slices = 0U;
        for (const auto& pass : passes) {
            rows += pass.rows;
            slices += pass.slices;
            check(pass.rows <= 256U && pass.tap_launches == (pass.slices + 63U) / 64U, "incumbent pass shape");
        }
        for (const auto& pass : wide_passes) {
            wide_rows += pass.rows;
            check(pass.tap_launches == (pass.slices + 63U) / 64U, "wide pass shape");
        }
        check(passes.size() == k.passes && wide_passes.size() == 1U, "context passes per round");
        check(rows == k.rows && wide_rows == k.rows, "every committed row projects once");
        check(slices == k.lanes + (k.passes - 1U), "a pass boundary splits the last lane's slice");
        check(passes.front().slices == k.lanes, "the first pass opens every lane");
        check(wide_passes.front().slices == k.lanes && wide_passes.front().tap_launches == 1U,
              "one tap launch per 64 slices");
    }
    {  // A full C64 round of block 8: two incumbent passes of 32 lanes, one widened pass of 64.
        const auto lanes = ranges(64U, 512U);
        const auto passes = incumbent.context_passes(lanes);
        const auto wide_passes = wide.context_passes(lanes);
        check(passes.size() == 2U && passes[0].slices == 32U && passes[1].slices == 32U && wide_passes.size() == 1U &&
              wide_passes[0].rows == 512U && wide_passes[0].slices == 64U && wide_passes[0].tap_launches == 1U,
              "C64 block-8 round: 2 passes at 256 rows, 1 at 512");
    }
    // The 16-slice tap band of the incumbent took 4 launches for the 64-lane pass.
    check(strix::attn::lanes::launch_count(64U) == 4U &&
              strix::attn::lanes::launch_count(64U, ResidentPlan::lane_band) == 1U,
          "64 slices: 4 launches at the decode band, 1 at the block band");
}

// STRIX_DRAFT_CONTEXT_ROWS: unset / empty / 0 keep the incumbent; a row count >= 256 under FAST or TURBO; refused
// elsewhere and when malformed or narrower.
void draft_context_rows_lever() {
    namespace drafter = strix::profile::drafter;
    using strix::profile::Name;
    const auto with = [](const char* value) {
        return strix::profile::Lookup([value](const char* key) -> const char* {
            return std::string_view(key) == drafter::kContextRowsEnv ? value : nullptr;
        });
    };
    check(drafter::context_rows(Name::standard, with(nullptr)) == 0U && drafter::context_rows(Name::turbo, with("")) == 0U &&
          drafter::context_rows(Name::standard, with("0")) == 0U, "unset, empty and 0 keep the 256-row pass");
    check(drafter::context_rows(Name::turbo, with("512")) == 512U && drafter::context_rows(Name::fast, with("256")) == 256U,
          "explicit rows under FAST / TURBO");
    for (const char* bad : {"255", "12x", "-1", "99999999999"}) {
        try {
            (void)drafter::context_rows(Name::turbo, with(bad));
            check(false, "malformed or narrow context rows are refused");
        } catch (const std::invalid_argument&) {}
    }
    try {
        (void)drafter::context_rows(Name::standard, with("512"));
        check(false, "explicit context rows outside FAST / TURBO are refused");
    } catch (const std::invalid_argument&) {}
}

int main() {
    resident_selector_path();
    resident_plan_matches_host();
    resident_round_launch_plan();
    draft_context_rows_lever();
    resident_selector_matches_host();
    {  // the published file's geometry and inventory
        const auto c = Config::from_json_text(kInklingConfig);
        check(c.hidden == 2304 && c.heads == 32 && c.kv_heads == 8 && c.head_dim == 128 && c.intermediate == 6912 && c.layers == 5,
              "inkling config geometry");
        check(c.block == 8 && c.window == 2048 && c.mask_token == 200056 && c.vocab == 201024, "inkling config block/window/mask");
        check(c.target_layers == std::vector<std::uint32_t>{5, 23, 41, 48} && c.tap_width() == 9216, "inkling config taps");
        check(c.conv_taps == 2 && c.conv_group == 16 && c.conv_groups() == 144, "inkling config conv");
        check(c.selector_rank == 256 && c.selector_top_k == 16 && c.softcap == 30.0F && c.softcap_after_correction, "inkling config selector");
        check(inventory(c).size() == 81U, "inkling inventory = 81 tensors");
        const auto p = Drafter::policy(c);
        check(p.block == 8 && p.fill_token == 200056 && p.ring == 2048 && p.target_layer_count == 4, "inkling policy");
        bool threw = false;
        try {
            std::string causal = kInklingConfig;
            causal.replace(causal.find("\"is_causal\": false"), 18, "\"is_causal\": true ");
            (void)Config::from_json_text(causal);
        } catch (const std::invalid_argument&) {
            threw = true;
        }
        check(threw, "causal block rows are refused");
    }
    const auto full = Config::from_json_text(tiny_config(true, true));
    TinyTarget target(full.hidden);
    const std::uint32_t rows = 9U;
    const auto taps = taps_for(full, rows, 11);
    const auto base = run(full, copy_weights(full, 3), target, taps, rows, 1U);
    check(base.tokens.size() == 3U && base.q.size() == 3U && base.candidates.size() == 12U, "proposal shape");
    for (std::size_t j = 0; j < base.tokens.size(); ++j) {
        bool in = false;
        for (std::uint32_t i = 0; i < 4U; ++i) in = in || base.candidates[j * 4U + i] == base.tokens[j];
        check(in && base.tokens[j] < 60U, "greedy path stays on the candidates, inside the valid vocabulary");
    }
    check(same(base, run(full, copy_weights(full, 3), target, taps, rows, 4U)), "threads do not change bits");
    {  // per-position context: truncate + re-append = fresh
        Drafter drafter(full, copy_weights(full, 3), target, 2U);
        drafter.append_context(taps, rows);
        drafter.truncate(5U);
        drafter.append_context(std::span<const float>(taps).subspan(std::size_t{5} * full.tap_width()), rows - 5U);
        Draft d;
        drafter.draft(5U, 3U, d);
        check(same(d, base), "truncate + re-append is exact");
    }
    {  // Prompt prefill projects only the live tail, with absolute RoPE positions.
        Drafter drafter(full, copy_weights(full, 3), target, 2U);
        drafter.prefill_context(taps, rows);
        Draft d;
        drafter.draft(5U, 3U, d);
        check(drafter.positions() == rows && same(d, base), "windowed prompt prefill matches full projection bitwise");
        const auto tail = taps_for(full, 2U, 13);
        drafter.append_context(tail, 2U);
        auto extended = taps;
        extended.insert(extended.end(), tail.begin(), tail.end());
        drafter.draft(5U, 3U, d);
        check(same(d, run(full, copy_weights(full, 3), target, extended, rows + 2U, 1U)),
              "append after windowed prefill matches full context");
        drafter.truncate(rows);
        bool threw = false;
        try {
            drafter.truncate(rows - 1U);
        } catch (const std::invalid_argument&) {
            threw = true;
        }
        drafter.draft(5U, 3U, d);
        check(threw && drafter.positions() == rows && same(d, base), "rewind past prompt requires discarded taps");
        drafter.truncate(0U);
        drafter.append_context(taps, rows);
        drafter.draft(5U, 3U, d);
        check(same(d, base), "reset restores full append and truncate semantics");
    }
    {  // window 6 at P = 9: rows see j > 9 + r - 6 >= 3, so position 3 and below are never read; position 8 is
        auto changed = taps;
        for (std::size_t i = 0; i < std::size_t{4} * full.tap_width(); ++i) changed[i] += 3.0F;
        check(same(base, run(full, copy_weights(full, 3), target, changed, rows, 1U)), "out-of-window positions are not read");
        changed = taps;
        for (std::size_t i = std::size_t{8} * full.tap_width(); i < taps.size(); ++i) changed[i] += 3.0F;
        check(!same(base, run(full, copy_weights(full, 3), target, changed, rows, 1U)), "the last context position is read");
    }
    {  // identity convolution (base tap 0 = 1, others 0, no projection) = the drafter without the conv trait
        const auto plain_c = Config::from_json_text(tiny_config(false, true));
        auto with = copy_weights(full, 3);
        auto without = std::make_unique<TestWeights>();
        for (const auto& [name, extents] : inventory(plain_c)) without->t[name] = with->t.at(name);
        for (auto& [name, v] : with->t) {
            if (name.find("kernel_projection") != std::string::npos) std::fill(v.begin(), v.end(), 0.0F);
            if (name.find("base_kernel") != std::string::npos)
                for (std::size_t i = 0; i < v.size(); ++i) v[i] = (i / full.hidden) % full.conv_taps == 0 ? 1.0F : 0.0F;
        }
        check(same(run(full, std::move(with), target, taps, rows, 1U), run(plain_c, std::move(without), target, taps, rows, 1U)),
              "identity convolution = no convolution");
    }
    {  // zero codebooks: the selector reduces to the head's own argmax rows
        const auto noselect = Config::from_json_text(tiny_config(true, false));
        auto with = copy_weights(full, 3);
        auto without = std::make_unique<TestWeights>();
        for (const auto& [name, extents] : inventory(noselect)) without->t[name] = with->t.at(name);
        for (auto& [name, v] : with->t)
            if (name.find("codebook") != std::string::npos) std::fill(v.begin(), v.end(), 0.0F);
        const auto a = run(full, std::move(with), target, taps, rows, 1U);
        const auto b = run(noselect, std::move(without), target, taps, rows, 1U);
        check(a.tokens == b.tokens, "zero codebooks: selector path = argmax rows");
        const auto v = run(full, copy_weights(full, 3), target, taps, rows, 1U, Path::viterbi);
        check(v.tokens.size() == 3U, "viterbi path shape");
    }
    {  // sampled path: q is the selector softmax of the drafted token; first-step frequencies follow q
        std::map<std::uint32_t, int> count;
        std::map<std::uint32_t, double> q0;
        const int draws = 400;
        Drafter drafter(full, copy_weights(full, 3), target, 1U);
        drafter.append_context(taps, rows);
        for (int i = 0; i < draws; ++i) {
            Draft d;
            drafter.draft(5U, 3U, d, Path::greedy, 1.0, static_cast<std::uint64_t>(i) + 1U);
            ++count[d.tokens[0]];
            q0[d.tokens[0]] = d.q[0];
        }
        double chi = 0.0, total_q = 0.0;
        for (const auto& [token, n] : count) {
            const double e = q0[token] * draws;
            chi += (n - e) * (n - e) / e;
            total_q += q0[token];
        }
        check(total_q <= 1.0 + 1e-6 && chi < 30.0, "sampled first step follows q (chi-square)");
        Draft a, b;
        drafter.draft(5U, 3U, a, Path::greedy, 1.0, 99U);
        drafter.draft(5U, 3U, b, Path::greedy, 1.0, 99U);
        check(same(a, b), "a seed reproduces the sampled path");
        // The proposal q of every step: a distribution over the step's candidates whose drafted entry is Draft::q.
        for (std::uint32_t j = 0; j < a.tokens.size(); ++j) {
            const auto q = proposal(a, j, full.selector_top_k, 1.0);
            double sum = 0.0, drafted = -1.0;
            for (std::size_t i = 0; i < q.tokens.size(); ++i) {
                sum += q.probabilities[i];
                if (q.tokens[i] == a.tokens[j]) drafted = q.probabilities[i];
            }
            check(std::abs(sum - 1.0) < 1e-9 && std::abs(drafted - a.q[j]) < 1e-6, "proposal q matches the drafted q");
        }
    }
    {  // The keyed host selector uses the request sampler and the absolute output position.
        Drafter drafter(full, copy_weights(full, 3), target, 1U);
        drafter.append_context(taps, rows);
        const strix::TokenSamplingPolicy policy{.temperature = 0.5F, .top_k = 3U, .seed = 123U,
            .identity = strix::SamplingPolicyIdentity::keyed_race_v3};
        const strix::TokenSamplerOptions options{.acceptance = strix::SampledAcceptance::coupled};
        strix::TokenSampler sampler(policy, options), oracle(policy, options);
        Draft narrow, wide;
        drafter.draft(5U, 1U, narrow, sampler);
        drafter.draft(5U, 3U, wide, sampler);
        check(narrow.tokens[0] == wide.tokens[0] && wide.sampled.size() == wide.tokens.size(),
              "keyed DFlash prefix is independent of width");
        for (std::uint32_t j = 0; j < wide.sampled.size(); ++j) {
            const auto first = std::size_t{j} * full.selector_top_k;
            const std::uint64_t position = std::uint64_t{rows} + 1U + j;
            const auto expected = oracle.draft(std::span(wide.scores).subspan(first, full.selector_top_k),
                std::span(wide.candidates).subspan(first, full.selector_top_k), position);
            check(wide.sampled[j].position == position && wide.sampled[j].token == expected.token &&
                  wide.tokens[j] == expected.token && wide.sampled[j].distribution.probability(expected.token) ==
                      expected.distribution.probability(expected.token), "keyed DFlash proposal matches the shared sampler");
        }
    }
    {  // Lossless: drafts d ~ q (the selector's sparse support) decided by the shared rule give exactly p.
        Drafter drafter(full, copy_weights(full, 3), target, 1U);
        drafter.append_context(taps, rows);
        Draft d;
        drafter.draft(5U, 1U, d, Path::greedy, 0.8, 7U);
        const auto q = proposal(d, 0U, full.selector_top_k, 0.8);
        const auto qd = strix::make_token_distribution_from_probabilities(q.tokens, q.probabilities);
        // A target p over 24 ids that overlaps q's support partly (mass inside and outside it).
        std::vector<float> logits(24U);
        std::mt19937_64 rng(11U);
        std::uniform_real_distribution<float> u(-2.0F, 2.0F);
        for (auto& x : logits) x = u(rng);
        std::vector<std::uint32_t> ids(logits.size());
        for (std::size_t i = 0; i < ids.size(); ++i) ids[i] = i < q.tokens.size() ? q.tokens[i] : 100000U + static_cast<std::uint32_t>(i);
        const strix::TokenSamplingPolicy policy{.temperature = 0.8F};
        const auto p = strix::make_token_distribution(logits, ids, policy);
        std::uniform_real_distribution<double> uniform(0.0, 1.0);
        std::map<std::uint32_t, int> seen;
        const int draws = 200000;
        int accepted = 0;
        for (int n = 0; n < draws; ++n) {
            strix::TokenDraft draft;
            draft.token = qd.sample(uniform(rng));
            draft.distribution = qd;
            const auto decision = strix::decide_token(p, &draft, uniform(rng), uniform(rng), uniform(rng));
            accepted += decision.accepted ? 1 : 0;
            ++seen[decision.token];
        }
        double chi = 0.0;
        for (std::size_t i = 0; i < p.tokens().size(); ++i) {
            const double e = p.probabilities()[i] * draws;
            const double o = seen.count(p.tokens()[i]) ? seen[p.tokens()[i]] : 0.0;
            chi += (o - e) * (o - e) / e;
        }
        std::size_t outside = 0;
        for (const auto& [token, n] : seen)
            if (p.probability(token) == 0.0) outside += static_cast<std::size_t>(n);
        // 23 degrees of freedom: chi-square above 70 has probability < 1e-6 under p.
        check(chi < 70.0 && outside == 0U && accepted > 0 && accepted < draws, "speculative decision with q equals p");
    }
    {  // Device loader's host half: the resident plan built from the drafter directory binds every inventory tensor by
       // name (the names the plan reads live through make(); a dangling view once crashed the device loader).
        const auto text = tiny_config(true, true);
        const auto c = Config::from_json_text(text);
        const auto dir = write_drafter_dir(c, text, 42U);
        const auto loaded = load_config(dir);
        check(loaded.selector_top_k == c.selector_top_k && loaded.conv_taps == c.conv_taps, "load_config reads config.json");
        const auto lookup = open_lookup(c, dir);
        const auto plan = resident_plan(c, lookup, 256U);
        std::vector<std::string> replaced;
        for (unsigned layer = 0U; layer < c.layers; ++layer)
            for (std::size_t role = 0U; role < kLayerLinearNames.size(); ++role)
                replaced.push_back(layer_linear_name(layer, static_cast<LayerLinear>(role)));
        const auto packed_plan = resident_plan(c, lookup, 256U, replaced);
        check(packed_plan.ranges().size() + replaced.size() == plan.ranges().size(), "W6 replaces every layer linear");
        for (const auto& name : replaced) {
            const auto* raw = lookup.find(name);
            check(raw && std::ranges::none_of(packed_plan.ranges(), [&](const auto& range) {
                return range.source.range.offset == raw->payload.range.offset;
            }), "packed drafter carries no BF16 duplicate of a layer linear");
        }
        for (const auto* name : {"fc.weight", "norm.weight", "layers.0.attention_conv.kernel_projection.weight",
                                 "candidate_selector.hidden_projection.weight"}) {
            const auto* raw = lookup.find(name);
            check(raw && std::ranges::any_of(packed_plan.ranges(), [&](const auto& range) {
                return range.source.range.offset == raw->payload.range.offset;
            }), "non-layer-linear BF16 source remains in the resident plan");
        }
        std::vector<std::string> clobber(4096, std::string(96, '#'));  // reuse freed heap before the names are read
        std::vector<std::uint8_t> host(plan.bytes() + 256U);
        const auto misalign = reinterpret_cast<std::uintptr_t>(host.data()) % 256U;
        const auto storage = std::span<const std::uint8_t>(host).subspan(misalign ? 256U - misalign : 0U, plan.bytes());
        const auto slices = strix::weight::ResidentSlices::bind(plan, storage);
        bool all = true;
        for (const auto& [name, extents] : inventory(c)) {
            std::uint64_t count = 1;
            for (const auto e : extents) count *= e;
            try { all = all && slices.bf16(name).size() == count; } catch (...) { all = false; }
        }
        check(all && !clobber.empty(), "resident plan binds every inventory tensor by name");
        const auto host_weights = load_weights(c, dir);
        check(host_weights->tensor("norm.weight").size() == c.hidden, "host loader reads the same directory");
        const auto embedded_dir = write_drafter_dir(c, text, 42U, true);
        const auto packed = embedded_dir / "model.safetensors";
        const auto asset = open_asset(packed);
        const auto packed_weights = load_weights(asset.config, packed);
        for (const auto& [name, shape] : inventory(c))
            check(std::ranges::equal(host_weights->tensor(name), packed_weights->tensor(name)),
                  "embedded BF16 tensor bytes and relative offsets");
        check(!asset.tensors.find("target.weight"), "the drafter cannot bind outside its namespace");
        const auto source = resolve_asset({.speculating = true}, packed, "missing").source;
        check(source == (strix::envcfg::flag("STRIX_DFLASH_EMBEDDED", false, strix::EnvFlagMatch::exact)
                ? strix::spec::DrafterSource::embedded : strix::spec::DrafterSource::absent),
              "automatic embedded discovery follows its startup switch");
        check(resolve_asset({.off = true, .speculating = true}, packed, "missing").source ==
                  strix::spec::DrafterSource::off, "explicit off takes precedence over an embedded drafter");
        std::error_code ignored;
        std::filesystem::remove_all(dir, ignored);
        std::filesystem::remove_all(embedded_dir, ignored);
    }
    {
        namespace lp = strix::lowprec;
        namespace w6 = lp::w6;
        using Tier = strix::profile::Name;
        const auto exact = w6::resolve(Tier::standard, true, true);
        const auto quality = w6::resolve(Tier::quality, true, true);
        const auto fast = w6::resolve(Tier::fast, true, false);
        const auto turbo = w6::resolve(Tier::turbo, false, true);
        const auto default_fast = w6::resolve(Tier::fast, false, false);
        check(!exact.layers && !exact.selector && !quality.layers && !quality.selector &&
                  fast.layers && !fast.selector && !turbo.layers && turbo.selector &&
                  !default_fast.layers && !default_fast.selector, "W6 tier and independent opt-in switches");
        check(w6::supports_wmma(lp::capabilities(lp::Device::rdna35), true) &&
                  !w6::supports_wmma(lp::capabilities(lp::Device::rdna4), false) &&
                  !w6::supports_wmma(lp::capabilities(lp::Device::cdna3), true), "W6 WMMA layout admission");
        check(!w6::rows_admitted(0U) && w6::rows_admitted(1U) && w6::rows_admitted(64U) && !w6::rows_admitted(65U),
              "W6 row window boundaries");
        check(w6::selector_admitted(16U, 30.0F, true) && w6::selector_admitted(16U, 0.0F, false) &&
                  !w6::selector_admitted(16U, 30.0F, false) && !w6::selector_admitted(0U, 0.0F, true),
              "W6 raw selector head only for admitted score ordering");
    }
    if (failures == 0) std::puts("PASS strix-spec-dflash-tests");
    return failures == 0 ? EXIT_SUCCESS : EXIT_FAILURE;
}
