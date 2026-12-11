#include "attn_core/decode_qkv_post.hpp"
#include "core/short_convolution.hpp"
#include "exec/hip_decode_small_ops.hpp"
#include "moe_core/route_wave_split.hpp"
#include "ops/glu/softcapped_projection.hpp"
#include "ops/norm/reference.hpp"
#include "strix/attn/group_indexer.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <iostream>
#include <span>
#include <stdexcept>
#include <string_view>
#include <vector>

namespace {

namespace post = strix::attn_core::decode_qkv_post;
namespace decode = strix::exec::hip_decode;
namespace rope = strix::ops::rope;
namespace norm = strix::ops::norm;
namespace conv = strix::core::causal_conv;
namespace moe = strix::moe;
namespace scalar = strix::weight::scalar_float;
namespace glu = strix::ops::glu;

void expect(bool condition, const char* what) {
    if (!condition) throw std::runtime_error(what);
}

bool same_bits(std::span<const float> lhs, std::span<const float> rhs) {
    return std::ranges::equal(lhs, rhs, [](float a, float b) {
        return std::bit_cast<std::uint32_t>(a) == std::bit_cast<std::uint32_t>(b);
    });
}

void norm_heads(post::Plane plane, float epsilon, bool round_output) {
    std::array<float, post::kLanes> partial{};
    for (unsigned h = 0; h < plane.heads; ++h) {
        float* row = plane.data + std::size_t{h} * plane.width;
        const auto squares =
            norm::lane_strided_square_sum<norm::SquareForm::fma>(row, plane.norm_width, post::kLanes, partial.data());
        const float scale = 1.0F / strix::numeric::declared_sqrt(squares / static_cast<float>(plane.norm_width) + epsilon);
        for (unsigned j = 0; j < plane.norm_width; ++j) {
            const float v = row[j] * scale;
            const float gain = plane.gain ? scalar::u2f(std::uint32_t{plane.gain[j]} << 16U) : 1.0F;
            row[j] = round_output ? norm::finish<norm::OutputForm::bf16_once>(v, gain, plane.gain != nullptr) : v;
        }
    }
}

unsigned qkv_test(bool mla) {
    constexpr unsigned heads = 3U, norm_width = 512U, pairs = 32U;
    const unsigned qw = mla ? 256U : norm_width, kvw = mla ? norm_width + 2U * pairs : norm_width;
    const unsigned qo = qw - 2U * pairs, ko = kvw - 2U * pairs;
    std::vector<float> query(std::size_t{heads} * qw), kv(kvw), cosines(3U * pairs), sines(3U * pairs);
    std::vector<std::uint16_t> gain(norm_width), cache(kvw, 0xABCDU);
    for (std::size_t i = 0; i < query.size(); ++i)
        query[i] = static_cast<float>(static_cast<int>(i % 79U) - 39) / 21.0F;
    for (unsigned i = 0; i < kvw; ++i) {
        kv[i] = static_cast<float>(static_cast<int>(i % 53U) - 26) / 16.0F;
        if (i < norm_width) gain[i] = scalar::bf16_encode(static_cast<float>(i % 23U) / 17.0F);
    }
    query[1] = -0.0F;
    kv[0] = -0.0F;
    rope::build_native_table(10000.0F, pairs, 0U, 3U, rope::Round::none, cosines.data(), sines.data());
    constexpr std::uint32_t position = 2U;

    auto split_query = query, split_kv = kv;
    auto split_cache = cache;
    const post::Args args{{query.data(), heads, qw, mla ? 0U : norm_width, nullptr, qo, !mla},
                          {kv.data(), 1U, kvw, norm_width, gain.data(), ko, false},
                          pairs, cosines.data(), sines.data(), &position, 0.00001F, cache.data()};
    auto split_args = args;
    split_args.query.data = split_query.data();
    split_args.key_value.data = split_kv.data();
    split_args.cache_row = split_cache.data();
    unsigned fused_launches = 0U, split_launches = 0U;
    constexpr int ok = 0;
    const auto fused = [&] {
        ++fused_launches;
        const auto finish_plane = [&](post::Plane plane, std::uint16_t* dst) {
            for (unsigned h = 0; h < plane.heads; ++h) {
                for (unsigned pair = 0; pair < plane.width / 2U; ++pair) {
                    post::finish_pair(plane, pair, pairs, cosines.data() + position * pairs,
                                      sines.data() + position * pairs, plane.data + std::size_t{h} * plane.width, dst);
                }
            }
        };
        if (args.query.norm_width) norm_heads(args.query, args.epsilon, false);
        norm_heads(args.key_value, args.epsilon, true);
        finish_plane(args.query, nullptr);
        finish_plane(args.key_value, args.cache_row);
        return ok;
    };
    const auto split = [&](post::Leaf leaf) {
        ++split_launches;
        switch (leaf) {
        case post::Leaf::query_norm: norm_heads(split_args.query, args.epsilon, false); break;
        case post::Leaf::query_rope:
            rope::reference_apply({split_query.data(), 1U, heads, heads * qw, qw, qo, pairs,
                                   cosines.data(), sines.data(), &position}, rope::Round::bf16);
            break;
        case post::Leaf::query_round:
            for (float& v : split_query) v = scalar::bf16_round(v);
            break;
        case post::Leaf::kv_norm: norm_heads(split_args.key_value, args.epsilon, true); break;
        case post::Leaf::kv_rope:
            rope::reference_apply({split_kv.data(), 1U, 1U, kvw, 0U, ko, pairs,
                                   cosines.data(), sines.data(), &position}, rope::Round::bf16);
            break;
        case post::Leaf::kv_cache:
            std::ranges::transform(split_kv, split_cache.begin(), [](float v) { return strix::attn::cache_rows::encode(v); });
            break;
        }
        return ok;
    };
    expect(post::fits(args), "QKV shape rejected");
    expect(post::submit(args, true, ok, fused, split) == ok && fused_launches == 1U && split_launches == 0U,
           "QKV fused launch count");
    expect(post::submit(split_args, false, ok, fused, split) == ok && split_launches == (mla ? 4U : 6U),
           "QKV split launch count");
    expect(same_bits(query, split_query) && same_bits(kv, split_kv) && cache == split_cache,
           "QKV data and cache bits");
    auto rejected = args;
    rejected.key_value.rotary_offset = kvw - 2U * pairs + 2U;
    expect(!post::fits(rejected), "QKV rotary slice exceeds head");
    rejected = args;
    rejected.key_value.norm_width = 256U;
    expect(!post::fits(rejected), "QKV wave-sized RMS fallback");
    const auto forbidden = []() -> int { throw std::runtime_error("unexpected fused launch"); };
    unsigned failed_leaves = 0U;
    expect(post::submit(rejected, true, ok, forbidden, [&](post::Leaf) { ++failed_leaves; return -1; }) == -1 &&
           failed_leaves == 1U, "QKV decline and split failure short circuit");
    return split_launches - fused_launches;
}

void activation_test() {
    using Math = moe::declared_math::DeclaredGluMath;
    const glu::SoftcappedProjection<Math> activation{3.0F, 5.0F};
    constexpr std::array inputs{0.0F, -0.0F, 1.00390625F, -1.01171875F, 0.1234567F, -6.5F, 7.5F, 1.1e-32F};
    std::array<float, inputs.size()> fused{}, split{};
    namespace gi = strix::attn::group_indexer;
    unsigned launched = 0U;
    const auto count = [&] { ++launched; return 0; };
    std::array<float, inputs.size()> gate{}, up{};
    for (std::size_t i = 0; i < inputs.size(); ++i) {
        const float u = inputs[inputs.size() - 1U - i];
        gate[i] = gi::bf16_round(inputs[i]);
        up[i] = gi::bf16_round(u);
        activation(fused.data(), i, inputs[i], u);
        split[i] = glu::softcapped_swiglu<Math, glu::Round::bf16>(gate[i], up[i], activation.gate_cap,
                                                                  activation.up_cap);
    }
    expect(same_bits(fused, split), "gate/up rounding and activation bits");
    expect(decode::dispatch_small_ops(true, count, [&] { return decode::submit_leaves(0, count, count, count); }) == 0 &&
           launched == 1U, "paired gate/up launch count");
    launched = 0U;
    expect(decode::dispatch_small_ops(false, count, [&] { return decode::submit_leaves(0, count, count, count); }) == 0 &&
           launched == 3U, "split gate/up launch count");
    launched = 0U;
    expect(decode::dispatch_small_ops(true, [] { return -1; }, count) == -1 && launched == 0U,
           "fused failure is not retried");
}

struct RouterMath : glu::DeclaredExp {
    static float sqrt(float x) { return strix::numeric::declared_sqrt(x); }
    static float log1p(float x) { return std::log1p(x); }
};

void router_test() {
    using Math = RouterMath;
    constexpr unsigned experts = 64U, top = 10U;
    const moe::RoutePolicy policy{
        .score = moe::RouteScore::sigmoid, .selection_bias = true, .key = moe::RouteKey::float_serial,
        .order = moe::RouteOrder::selection, .experts = experts, .top_k = top, .n_group = 1U, .topk_group = 1U,
        .renormalize = true, .renorm_single = true, .renorm_eps = 1e-20F, .scale = 2.0F};
    std::array<float, experts> first{}, second{}, scores{}, bias{}, gain{};
    for (unsigned e = 0; e < experts; ++e) {
        first[e] = static_cast<float>(static_cast<int>(e % 5U) - 2) / 2.0F;
        second[e] = static_cast<float>(static_cast<int>(e % 3U) - 1) / 4.0F;
        bias[e] = static_cast<float>(e % 2U) / 4.0F;
        gain[e] = 1.0F + static_cast<float>(e % 7U) / 8.0F;
        strix::moe_core::SplitSummedScoreStore<Math>{}(scores.data(), e, first[e], second[e]);
    }
    std::array<std::uint32_t, top> fused_ids{}, split_ids{};
    std::array<float, top> fused_weights{}, split_weights{};
    constexpr float floor = 1e-20F;
    moe::route_select_split_ref(policy, scores, scores, bias, gain, fused_ids, fused_weights, floor);
    moe::route_split_logits_ref<Math>(policy, first, second, bias, gain, split_ids, split_weights, floor);
    expect(first == scores && fused_ids == split_ids && same_bits(fused_weights, split_weights),
           "router prepared scores, tied expert IDs and weights");
}

void convolution_test() {
    using strix::core::ShortConvolution;
    constexpr unsigned channels = 7U, taps = 4U;
    constexpr ShortConvolution plan{channels, taps, 0U, 1.0F, 4.0F};
    std::array<float, taps * channels> weights{};
    for (unsigned i = 0; i < weights.size(); ++i) weights[i] = static_cast<float>(i % 11U) / 11.0F - 0.5F;
    std::array<float, (taps - 1U) * channels> fused_history{}, split_history{};
    unsigned fused_launches = 0U, split_launches = 0U;
    for (unsigned token = 0; token < 7U; ++token) {
        std::array<float, channels> input{}, fused{}, split{}, residual{};
        for (unsigned i = 0; i < channels; ++i) {
            input[i] = static_cast<float>(token + 1U) / static_cast<float>(i + 1U);
            residual[i] = static_cast<float>(i) / 7.0F - 0.31F;
        }
        const bool round_sum = token % 2U == 0U;
        const auto finish = [&](float value, float addend) {
            const float sum = conv::fp::add(value, addend);
            return round_sum ? strix::attn::group_indexer::bf16_round(sum) : sum;
        };
        const auto split_conv = [&] {
            ++split_launches;
            strix::core::causal_short_convolution(plan, input, weights, {}, split_history, split);
        };
        const auto split_add = [&] {
            ++split_launches;
            for (unsigned c = 0; c < channels; ++c) split[c] = finish(conv::round_output(split[c]), residual[c]);
        };
        decode::submit_convolve_add([] { return false; }, split_conv, split_add);
        decode::submit_convolve_add([&] {
            ++fused_launches;
            for (std::size_t c = 0; c < channels; ++c) {
                const auto sample = [&](std::size_t lag) {
                    return lag == 0U ? input[c] : fused_history[(taps - 1U - lag) * channels + c];
                };
                const auto weight = [&](std::size_t lag) { return weights[lag * channels + c]; };
                const float value = conv::round_output(conv::epilogue(plan, conv::weighted_taps<true>(
                    std::size_t{taps}, sample, weight), input[c]));
                conv::commit_history(std::size_t{taps - 1U}, std::size_t{1U}, std::size_t{channels}, c,
                                     fused_history, input, fused_history.data());
                fused[c] = finish(value, residual[c]);
            }
            return true;
        }, split_conv, split_add);
        expect(same_bits(fused, split) && same_bits(fused_history, split_history), "convolution residual and history bits");
    }
    expect(fused_launches == 7U && split_launches == 14U, "convolution plus residual launches per token");
}

void count_token(unsigned hca_saving, unsigned mla_saving) {
    // Count the affected part of a token with one dense HCA layer and one
    // routed MLA layer. Route selection is one launch in both arms.
    const auto token = [&](bool enabled, unsigned rows) {
        unsigned launches = 0U;
        const auto leaf = [&] { ++launches; return 0; };
        const bool fuse = decode::fuse_small_ops(enabled, rows);
        launches += fuse ? 2U : 2U + hca_saving + mla_saving;  // Same leaves counted by qkv_test.
        for (unsigned layer = 0; layer < 2U; ++layer) {
            decode::dispatch_small_ops(fuse, leaf, [&] { return decode::submit_leaves(0, leaf, leaf, leaf); });
        }
        decode::dispatch_small_ops(fuse,
            [&] { return decode::submit_leaves(0, leaf, leaf); },
            [&] { return decode::submit_leaves(0, leaf, leaf, leaf); });
        decode::dispatch_small_ops(fuse, leaf, [&] { return decode::submit_leaves(0, leaf, leaf); });
        return launches;
    };
    expect(token(true, 1U) == 7U && token(false, 1U) == 21U, "one-token launch budget");
    expect(token(true, 2U) == 21U && !decode::fuse_small_ops(true, 0U), "multirow and empty calls decline fusion");
    std::cout << "One dense HCA + one routed MLA token, affected HIP launches: 21 -> 7\n";
}

}  // namespace

int main(int argc, char** argv) {
    try {
        if (argc == 2) {
            expect(decode::small_ops_enabled() == (std::string_view(argv[1]) == "on"), "decode switch");
            return 0;
        }
        const unsigned hca_saving = qkv_test(false);
        const unsigned mla_saving = qkv_test(true);
        activation_test();
        router_test();
        convolution_test();
        count_token(hca_saving, mla_saving);
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
