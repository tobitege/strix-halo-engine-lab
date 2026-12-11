#include "attn_core/index_score_band.hpp"
#include "attn_core/index_score_tile.hpp"
#include "attn_core/head_shape_members.hpp"
#include "attn_core/indexed_key_walk.hpp"
#include "attn_core/paged_kv_policy.hpp"
#include "attn_core/select_index_shape.hpp"
#include "strix/model/bind.hpp"
#include "strix/model_data/deepseek_v4_1_flash.hpp"
#include "strix/model_data/ernie_5_5_flash_preview.hpp"
#include "strix/model_data/glm_5_3_flash.hpp"
#include "strix/model_data/inkling2_mini.hpp"
#include "strix/model_data/minimax_m3_1_flash.hpp"
#include "strix/model_data/nemotron_3_5_bolt_e4b.hpp"
#include "strix/model_data/qwen3_8_27b.hpp"
#include "strix/model_data/qwen3_8_flash_next.hpp"
#include "strix/model_data/qwen4_35b_a3b.hpp"
#include "moe_core/grouped_f16_skew.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <numeric>
#include <stdexcept>
#include <vector>

namespace {
namespace idx = strix::attn_core::idx;
using namespace strix::attn_core;

void require(bool ok, const char* message) {
    if (!ok) throw std::runtime_error(message);
}

constexpr unsigned dim = 128U, heads = 4U;
using Key = std::array<float, dim>;
using Query = std::array<Key, heads>;

float sample(unsigned seed) {
    const std::uint32_t bits = (seed ^ (seed >> 16U)) * 0x45d9f3bU;
    return std::ldexp(static_cast<float>(static_cast<int>(bits % 257U) - 128), static_cast<int>(bits % 31U) - 22);
}

template <std::size_t N>
float fold(std::array<float, N>& products) {
    for (std::size_t stride = N / 2U; stride != 0U; stride /= 2U)
        for (std::size_t d = 0; d < stride; ++d) products[d] += products[d + stride];
    return products[0];
}

float reference_score(const Query& query, const Key& key) {
    float sum = 0.0F;
    for (const auto& q : query) {
        Key products{};
        for (unsigned d = 0; d < dim; ++d) products[d] = q[d] * key[d];
        sum += std::fmax(fold(products), 0.0F);
    }
    return sum / std::sqrt(static_cast<float>(dim));
}

float tile_score(const Query& query, const Key& key) {
    float sum = 0.0F;
    for (const auto& q : query) {
        std::array<float, 32U> lanes{};
        for (unsigned d = 0; d < lanes.size(); ++d) {
            lanes[d] = idx::decode_leaf(q[d], q[d + 32U], q[d + 64U], q[d + 96U],
                                        key[d], key[d + 32U], key[d + 64U], key[d + 96U]);
        }
        sum += std::fmax(fold(lanes), 0.0F);
    }
    return sum / std::sqrt(static_cast<float>(dim));
}

std::vector<unsigned> top_blocks(const float* scores, unsigned blocks, unsigned topk) {
    std::vector<unsigned> order(blocks);
    std::iota(order.begin(), order.end(), 0U);
    const auto before = [&](unsigned a, unsigned b) {
        return scores[a] > scores[b] || (scores[a] == scores[b] && a < b);
    };
    const auto keep = std::min(blocks, topk);
    std::partial_sort(order.begin(), order.begin() + keep, order.end(), before);
    order.resize(keep);
    std::sort(order.begin(), order.end());
    return order;
}

template <unsigned Rows>
void scores_and_indices(const unsigned (&blocks)[Rows]) {
    constexpr unsigned columns = 101U, scored = 97U, topk = 17U;
    constexpr float poison = std::bit_cast<float>(0x7fc12345U);
    std::array<Key, columns> keys{};
    std::array<Query, Rows> queries{};
    for (unsigned b = 0; b < keys.size(); ++b)
        for (unsigned d = 0; d < dim; ++d) keys[b][d] = sample(b * 271U + d);
    for (unsigned r = 0; r < Rows; ++r)
        for (unsigned h = 0; h < heads; ++h)
            for (unsigned d = 0; d < dim; ++d) queries[r][h][d] = sample(r * 571U + h * 179U + d + 10201U);
    for (unsigned b = 31U; b <= 64U; ++b) keys[b] = keys[17U];
    std::array<std::array<float, columns>, Rows> reference{}, actual{};
    for (unsigned r = 0; r < Rows; ++r) {
        reference[r].fill(poison);
        actual[r].fill(poison);
        for (unsigned b = 0; b < blocks[r]; ++b) reference[r][b] = reference_score(queries[r], keys[b]);
    }
    // Include one wholly empty tile beyond the graph's live prefix.
    for (unsigned tile = 0; tile <= idx::decode_tiles(scored); ++tile) {
        const unsigned first = tile * idx::kDecodeKeys;
        const unsigned limit = std::min(scored, first + idx::kDecodeKeys);
        const unsigned end = idx::decode_live_end(blocks, first, limit);
        if (end == first) continue;
        for (unsigned step = 0; step < idx::kDecodeKeys / idx::kDecodeWaves; ++step) {
            for (unsigned wave = 0; wave < idx::kDecodeWaves; ++wave) {
                const auto b = idx::decode_wave_key(first, wave, step);
                if (b >= end) continue;
                for (unsigned r = 0; r < Rows; ++r)
                    if (b < blocks[r]) actual[r][b] = tile_score(queries[r], keys[b]);
            }
        }
    }
    for (unsigned r = 0; r < Rows; ++r) {
        require(std::memcmp(actual[r].data(), reference[r].data(), sizeof(actual[r])) == 0, "score or canary bytes");
        const auto want = top_blocks(reference[r].data(), blocks[r], topk), got = top_blocks(actual[r].data(), blocks[r], topk);
        require(got.size() == want.size() && (got.empty() || std::memcmp(got.data(), want.data(), got.size() * sizeof(unsigned)) == 0),
                "selected index bytes");
    }
}

void band_and_double_buffer() {
    constexpr std::array<float, 8> original{16.0F, 4.125F, 4.0F, 4.0625F, 4.0F, 1.0F, 0.0F, 16.0F};
    constexpr std::array<float, 8> approximate{16.0F, 4.0F, 4.125F, 4.0625F, 4.0F, 1.0F, 0.0F, 16.0F};
    constexpr float delta = 0.125F, cut = 4.0625F;
    auto rescored = approximate;
    for (unsigned b = 0; b < rescored.size(); ++b)
        if (idx::in_band(approximate[b], cut, delta)) rescored[b] = original[b];
    require(!idx::in_band(4.0F, cut, 0.0F) && idx::in_band(4.0F, cut, 16.0F), "empty/full band membership");
    require(idx::in_band(cut + 2.0F * delta, cut, delta) && idx::in_band(cut - 2.0F * delta, cut, delta), "inclusive cut crossings");
    require(std::memcmp(rescored.data(), original.data(), sizeof(original)) == 0, "rescored band bytes");
    require(top_blocks(approximate.data(), 8U, 4U) != top_blocks(original.data(), 8U, 4U), "fixture crosses top-k cut");
    require(top_blocks(rescored.data(), 8U, 4U) == top_blocks(original.data(), 8U, 4U), "exact cut selection");

    constexpr unsigned count = 32771U;
    std::vector<unsigned> actual;
    for (unsigned t = 0; t < (count + idx::kWmmaKeys - 1U) / idx::kWmmaKeys; ++t)
        for (unsigned bank = 0; bank < 2U; ++bank)
            for (unsigned k = 0; k < idx::kWmmaBankKeys; ++k) {
                const auto b = idx::wmma_key(t, bank * idx::kWmmaBankKeys + k);
                if (b < count) actual.push_back(b);
            }
    require(actual.size() == count, "WMMA partial tile");
    for (unsigned i = 0; i < count; ++i) require(actual[i] == i, "WMMA bank order");
    require(idx::wmma_use_double_buffer(true, count) && !idx::wmma_use_double_buffer(false, count) &&
            !idx::wmma_use_double_buffer(true, idx::kWmmaLongPrefix - 1U), "WMMA route bounds");
}

void walk() {
    require(!long_key_walk(true, 256U, 16383U) && long_key_walk(true, 256U, 16384U) &&
            !long_key_walk(false, 256U, 32768U) && !long_key_walk(true, 128U, 32768U), "d256 walk admission");
    for (unsigned n = 1; n <= 32U; ++n) {
        constexpr unsigned first = 281U;
        const unsigned end = first + n;
        const unsigned full_end = key_walk_full_end(first, end);
        unsigned next_key = first, loaded = first;
        const auto consume = [&](unsigned key, bool lookahead) {
            require(key == next_key && key == loaded, "lookahead changed selected-key order");
            if (lookahead) {
                require(key + 1U < end, "lookahead out of prefix");
                loaded = key + 1U;
            }
            ++next_key;
        };
        for (unsigned base = first; base < full_end; base += kLongKeyWalkStep)
            for (unsigned j = 0; j < kLongKeyWalkStep; ++j) consume(base + j, true);
        for (unsigned key = full_end; key + 1U < end; ++key) consume(key, true);
        consume(end - 1U, false);
        require(next_key == end, "walk incomplete");
    }
}

// Every described GQA head shape against the compiled shared-attention members (head_shape_members.hpp): the set
// predicate admits exactly the shapes the former literal gates admitted (D128 G3 single-query accumulator, D128 WMMA
// decode and packed HIP KV store, D512 G4 grouped split-K body, D256 long key walk), so no model's route changes.
// GLM (KDA / MLA / selected heads, no KV-head group) and HY4 (no dimension table) describe no GQA shape here.
void descriptor_members() {
    namespace md = strix::model_data;
    namespace hm = strix::attn_core::head_members;
    struct Row {
        const char* name;
        hm::HeadShape shape;
        bool single, wmma, store, split, walk; // admitted by the former literal gates
    };
    const auto gqa = [](std::int64_t head_dim, std::int64_t query_heads, std::int64_t kv_heads) {
        return hm::HeadShape{unsigned(head_dim), unsigned(query_heads / kv_heads)};
    };
    const Row rows[] = {
        {"qwen3.8-flash-next", gqa(md::qwen3_8_flash_next::dims::head_dim, md::qwen3_8_flash_next::dims::n_heads,
                                   md::qwen3_8_flash_next::dims::n_kv_heads), false, false, false, false, true},
        {"qwen4-35b-a3b", gqa(md::qwen4_35b_a3b::dims::head_dim, md::qwen4_35b_a3b::dims::n_heads,
                              md::qwen4_35b_a3b::dims::n_kv_heads), false, false, false, false, true},
        {"qwen3.8-27b", gqa(md::qwen3_8_27b::attention::full::head_dim, md::qwen3_8_27b::attention::full::heads,
                            md::qwen3_8_27b::attention::full::kv_heads), false, false, false, false, true},
        {"inkling2-mini", gqa(md::inkling2_mini::dims::head_dim, md::inkling2_mini::dims::heads,
                              md::inkling2_mini::dims::kv_heads), true, true, true, false, false},
        {"minimax-m3.1-flash", gqa(md::minimax_m3_1_flash::dims::head_dim, md::minimax_m3_1_flash::dims::n_heads,
                                   md::minimax_m3_1_flash::dims::n_kv_heads), false, true, true, false, false},
        {"deepseek-v4.1-flash", gqa(md::deepseek_v4_1_flash::dims::head_dim, md::deepseek_v4_1_flash::dims::n_heads,
                                    md::deepseek_v4_1_flash::dims::n_kv_heads), false, false, false, false, false},
        {"ernie-5.5-flash-preview", gqa(md::ernie_5_5_flash_preview::dims::head_dim,
                                        md::ernie_5_5_flash_preview::dims::n_heads,
                                        md::ernie_5_5_flash_preview::dims::n_kv_heads), false, false, false, false, false},
        {"nemotron-3.5-bolt-e4b sliding", gqa(md::nemotron_3_5_bolt_e4b::dims::head_dim,
                                              md::nemotron_3_5_bolt_e4b::dims::n_heads,
                                              md::nemotron_3_5_bolt_e4b::dims::n_kv_heads), false, false, false, false, true},
        {"nemotron-3.5-bolt-e4b global", {unsigned(md::nemotron_3_5_bolt_e4b::dims::global_head_dim),
                                          unsigned(md::nemotron_3_5_bolt_e4b::attention::group)},
         false, false, false, true, false},
    };
    for (const auto& r : rows) {
        const unsigned d = r.shape.dim, g = r.shape.group;
        const bool single = hm::SingleQueryAccumulator::contains(d, g), wmma = hm::HipDecodeWmma::contains_dim(d);
        const bool store = paged_kv::hip_packed_store(d), split = hm::GroupedSplitDecode::contains(d, g);
        const bool walk = long_key_walk(true, d, kLongKeyWalkContext);
        // The former literals, evaluated on the same descriptor values.
        require(single == (d == 128U && g == 3U) && wmma == (d == 128U) && store == (d == 128U) &&
                    split == (d == 512U && g == 4U) && walk == (d == 256U), "member set differs from the former gate");
        require(single == r.single && wmma == r.wmma && store == r.store && split == r.split && walk == r.walk,
                "descriptor admission changed");
        std::printf("members %s D%u G%u single=%d wmma=%d store=%d split=%d walk=%d\n", r.name, d, g,
                    int(single), int(wmma), int(store), int(split), int(walk));
    }
}

// Index score forms (attn_core/select_index_shape.hpp): the compiled shapes against every described index.
void descriptor_index_shapes() {
    namespace md = strix::model_data;
    namespace si = strix::attn_core::select_index;
    using strix::model::narrow;
    struct Index { const char* name; std::int64_t heads, dim; bool relu, weighted; };
    const Index rows[] = {
        {"qwen3.8-flash-next", md::qwen3_8_flash_next::indexer::n_heads, md::qwen3_8_flash_next::indexer::head_dim, true, false},
        {"qwen4-35b-a3b", md::qwen4_35b_a3b::indexer::n_heads, md::qwen4_35b_a3b::indexer::head_dim, true, false},
        {"deepseek-v4.1-flash", md::deepseek_v4_1_flash::attention::index_n_heads,
         md::deepseek_v4_1_flash::attention::index_head_dim, false, true},
        {"glm-5.3-flash", md::glm_5_3_flash::attention::select::heads, md::glm_5_3_flash::attention::select::head_dim,
         false, true},
    };
    for (const auto& r : rows) {
        const unsigned h = narrow<unsigned>(r.heads), d = narrow<unsigned>(r.dim);
        require(si::relu_member(h, d) == r.relu && si::weighted_member(h, d) == r.weighted, "index form membership");
        std::printf("index %s H%u D%u relu=%d weighted=%d\n", r.name, h, d, int(r.relu), int(r.weighted));
    }
    namespace mm = md::minimax_m3_1_flash::dims;
    require(si::block_max_member(narrow<unsigned>(mm::index_q / mm::index_heads)), "MiniMax block-max key dim");
}

void moe() {
    using strix::moe_core::GroupedF16Skew128;
    using Ring = GroupedF16Skew128::Ring;
    constexpr unsigned rows = GroupedF16Skew128::rows, k = GroupedF16Skew128::k;
    static_assert(GroupedF16Skew128::lds_bytes == 32U * 1024U);
    require(GroupedF16Skew128::admits(128U, 4096U, 512U) &&
            !GroupedF16Skew128::admits(64U, 4096U, 512U) &&
            !GroupedF16Skew128::admits(128U, 4096U, 480U), "MoE candidate admission");
    std::array<float, rows * k> stage{};
    std::array<bool, rows * k> written{};
    for (unsigned row = 0; row < rows; ++row)
        for (unsigned d = 0; d < k; ++d) {
            const auto at = Ring::offset(row, d);
            require(at < stage.size() && !written[at], "skewed LDS aliases");
            written[at] = true;
            stage[at] = sample(row * k + d + 8229U);
        }
    for (unsigned count : {0U, 1U, 15U, 16U, 17U, 63U, 64U, 65U, 127U, 128U}) {
        for (unsigned row = 0; row < count; ++row) {
            float want = 0.0F, got = 0.0F;
            for (unsigned d = 0; d < k; ++d)
                want = std::fma(sample(row * k + d + 8229U), sample(d + 999U), want);
            for (unsigned step = 0; step < k / 16U; ++step)
                for (unsigned lane = 0; lane < 16U; ++lane) {
                    const auto d = step * 16U + lane;
                    got = std::fma(stage[Ring::offset(row, d)], sample(d + 999U), got);
                }
            require(std::bit_cast<unsigned>(want) == std::bit_cast<unsigned>(got), "MoE K16 chain");
        }
    }
}
} // namespace

int main() try {
    scores_and_indices<1>({0U});
    scores_and_indices<1>({97U});
    scores_and_indices<2>({0U, 65U});
    scores_and_indices<4>({0U, 31U, 32U, 97U});
    scores_and_indices<8>({0U, 1U, 31U, 32U, 33U, 63U, 64U, 97U});
    band_and_double_buffer();
    walk();
    descriptor_members();
    descriptor_index_shapes();
    moe();
    std::puts("PASS flash tiles score/index bytes, band cuts, WMMA banks, d256 key walk, descriptor head members, "
              "MoE K16 order");
    return 0;
} catch (const std::exception& e) {
    std::fprintf(stderr, "FAIL flash tiles: %s\n", e.what());
    return 1;
}
