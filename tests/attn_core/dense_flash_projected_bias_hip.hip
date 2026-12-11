// The dense flash with the relative bias projected inside it (DenseProjectedBias) against the same flash reading the
// [row][head][distance] image written by the producer (row_transforms::ShortBf16Projection, the stage it replaces):
// outputs bit-identical, and the same failure bit, including a non-finite logit only at a distance no score reads.
#include "strix/hip/legacy_intrinsics.hpp"
#include "strix/hip/legacy_launch.hpp"
#include "attn_core/prepared_bf16_attention.hpp"
#include "core/row_transforms.hpp"

#include <hip/hip_runtime.h>

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <string_view>

namespace {
namespace dense = strix::attn_core::dense;
namespace prep = strix::core::row_transforms;
using strix::attn_core::RelativeBiasProjection;

constexpr unsigned dim = 128, group = 3, kv_heads = 2, heads = kv_heads * group, width = 16, extent = 1024;
constexpr unsigned rows = 200;

using ImageBase = dense::PreparedBf16Policy<dim, group, true, true, 1U, 64U>;
struct ImagePolicy : ImageBase {
    static constexpr float kScaleLog2 = 0.08838834764831845F * 1.4426950408889634F;
};
struct ProjectedPolicy
    : dense::PreparedBf16ProjectedBias<dense::PreparedBf16Policy<dim, group, false, true, 1U, 64U>, width, extent> {
    static constexpr float kScaleLog2 = ImagePolicy::kScaleLog2;
};
static_assert(dense::DenseProjectedBias<ProjectedPolicy> && !dense::DenseScoreBias<ProjectedPolicy>);
static_assert(dense::DenseScoreBias<ImagePolicy> && !dense::DenseProjectedBias<ImagePolicy>);

void require_hip(hipError_t result) {
    if (result != hipSuccess) {
        std::cerr << "HIP error: " << hipGetErrorString(result) << '\n';
        std::exit(2);
    }
}

std::uint32_t mix(std::uint32_t x) {
    x ^= x >> 16U;
    x *= 0x7feb352dU;
    x ^= x >> 15U;
    x *= 0x846ca68bU;
    return x ^ (x >> 16U);
}
float sample(std::uint32_t seed) { return static_cast<float>(mix(seed) & 0xffffU) / 32768.0F - 1.0F; }
std::uint16_t bf16(float x) {
    std::uint32_t bits = 0;
    std::memcpy(&bits, &x, sizeof bits);
    return static_cast<std::uint16_t>((bits + 0x7fffU + ((bits >> 16U) & 1U)) >> 16U);
}

template <class T> T* managed(std::size_t count) {
    void* p = nullptr;
    require_hip(hipMallocManaged(&p, count * sizeof(T)));
    std::memset(p, 0, count * sizeof(T));
    return static_cast<T*>(p);
}

struct Case {
    const char* name;
    unsigned first;
    unsigned window;
    bool unused_infinite_weight;  // W[3][extent - 1] = inf: read by no score of these rows
    float big;                    // all features of one (row, head) set to this when nonzero
    bool flagged;                 // the producer's failure bit expected
};

// The projected policy refuses descriptors it cannot serve (host side of valid()).
bool rejects() {
    alignas(16) static float buffer[64];
    alignas(16) static std::uint16_t words[64];
    const dense::PreparedBf16Args base{buffer, buffer, words, words, words, reinterpret_cast<unsigned*>(buffer), 1U,
                                       kv_heads, 0U, 0U, 1U, false, {nullptr, heads, 0U}, {buffer, heads}};
    const auto with = [&](RelativeBiasProjection p) { return ProjectedPolicy::valid(dense::PreparedBf16ProjectedArgs{base, p}); };
    bool ok = with({buffer, words, heads, extent}) && with({nullptr, nullptr, 0U, 0U});
    ok &= !with({buffer, words, heads, extent + 8U});                                         // past kBiasMaxExtent
    ok &= !with({buffer, words, heads, extent - 4U});                                         // extent % 8
    ok &= !with({buffer, words, heads + 1U, extent});                                         // head count
    ok &= !with({nullptr, words, heads, extent}) && !with({buffer, nullptr, heads, extent});  // missing operand
    ok &= !with({buffer + 1, words, heads, extent}) && !with({buffer, words + 1, heads, extent});  // alignment
    std::cout << "projected policy rejections " << (ok ? "ok" : "FAIL") << '\n';
    return ok;
}

bool run(const Case& c) {
    const unsigned slots = c.first + rows;
    auto* query = managed<float>(std::size_t{rows} * heads * dim);
    auto* out_image = managed<float>(std::size_t{rows} * heads * dim);
    auto* out_projected = managed<float>(std::size_t{rows} * heads * dim);
    auto* keys = managed<std::uint16_t>(std::size_t{slots} * kv_heads * dim);
    auto* values = managed<std::uint16_t>(std::size_t{slots} * kv_heads * dim);
    auto* zeros = managed<std::uint16_t>(dim);
    auto* features = managed<float>(std::size_t{rows} * heads * width);
    auto* weights = managed<std::uint16_t>(std::size_t{width} * extent);
    auto* logits = managed<float>(std::size_t{rows} * heads * extent);
    auto* sinks = managed<float>(std::size_t{rows} * heads);
    auto* failure = managed<unsigned>(3);

    for (std::size_t i = 0; i < std::size_t{rows} * heads * dim; ++i) query[i] = 2.0F * sample(static_cast<std::uint32_t>(i) ^ 0x51U);
    for (std::size_t i = 0; i < std::size_t{slots} * kv_heads * dim; ++i) {
        keys[i] = bf16(sample(static_cast<std::uint32_t>(i) ^ 0x1234U));
        values[i] = bf16(sample(static_cast<std::uint32_t>(i) ^ 0x8765U));
    }
    for (std::size_t i = 0; i < std::size_t{rows} * heads * width; ++i) features[i] = 3.0F * sample(static_cast<std::uint32_t>(i) ^ 0xabcU);
    for (std::size_t i = 0; i < std::size_t{width} * extent; ++i) weights[i] = bf16(0.5F * sample(static_cast<std::uint32_t>(i) ^ 0x77U));
    for (std::size_t i = 0; i < std::size_t{rows} * heads; ++i) sinks[i] = sample(static_cast<std::uint32_t>(i) ^ 0x99U);
    if (c.unused_infinite_weight) weights[3U * extent + extent - 1U] = 0x7f80U;
    if (c.big != 0.0F) {
        for (unsigned k = 0; k < width; ++k) features[(std::size_t{17} * heads + 4U) * width + k] = c.big;
    }

    // The stage the projection replaces: the image, its finite check into failure[0].
    using Wide = prep::ShortBf16Projection<width, true, 4U>;
    if (!Wide::fits(features, weights, logits, extent)) return false;
    require_hip(prep::elements(Wide::launch_size(std::size_t{rows} * heads, extent),
                               Wide{features, weights, logits, extent, failure}, nullptr));
    require_hip(hipDeviceSynchronize());
    const unsigned producer_failure = failure[0];

    const dense::PreparedBf16Args image{query, out_image, keys, values, zeros, failure + 1, rows, kv_heads, c.first,
                                        c.window, slots, false, {logits, heads, extent}, {sinks, heads}};
    dense::PreparedBf16ProjectedArgs projected{image, {features, weights, heads, extent}};
    projected.output = out_projected;
    projected.failure = failure + 2;
    require_hip(dense::launch_prepared_bf16<ImagePolicy>(image, nullptr, {}, 1U));
    require_hip(dense::launch_prepared_bf16<ProjectedPolicy>(projected, nullptr, {}, 1U));
    require_hip(hipDeviceSynchronize());

    const bool equal = std::memcmp(out_image, out_projected, std::size_t{rows} * heads * dim * sizeof(float)) == 0;
    // Image path: the producer's bit plus the flash's own bits; projected path: the flash computes both.
    const unsigned image_bits = producer_failure | failure[1];
    const unsigned projected_bits = failure[2];
    const bool flag_expected = producer_failure == (c.flagged ? 1U : 0U);
    const bool ok = equal && image_bits == projected_bits && flag_expected;
    std::cout << c.name << ": outputs " << (equal ? "EQUAL" : "DIFF") << ", failure image " << image_bits
              << " projected " << projected_bits << (ok ? " ok" : " FAIL") << '\n';
    for (void* p : {static_cast<void*>(query), static_cast<void*>(out_image), static_cast<void*>(out_projected),
                    static_cast<void*>(keys), static_cast<void*>(values), static_cast<void*>(zeros),
                    static_cast<void*>(features), static_cast<void*>(weights), static_cast<void*>(logits),
                    static_cast<void*>(sinks), static_cast<void*>(failure)})
        require_hip(hipFree(p));
    return ok;
}

bool run_groups(unsigned window, bool bench) {
    constexpr unsigned kv_width = kv_heads * dim, query_width = heads * dim;
    const std::array counts = bench ? std::array{4096U, 2048U} : std::array{71U, 129U};
    const std::array first{13U, 1127U};
    const unsigned total = counts[0] + counts[1];
    const unsigned slots = std::max(first[0] + counts[0], first[1] + counts[1]);
    const auto query_size = std::size_t{total} * query_width;
    const auto cache_size = std::size_t{slots} * kv_width * counts.size();
    auto* queries = managed<float>(query_size);
    auto* src_k = managed<float>(std::size_t{total} * kv_width);
    auto* src_v = managed<float>(std::size_t{total} * kv_width);
    auto* features = managed<float>(std::size_t{total} * heads * width);
    auto* weights = managed<std::uint16_t>(std::size_t{width} * extent);
    auto* sinks = managed<float>(std::size_t{total} * heads);
    auto* zeros = managed<std::uint16_t>(dim);
    auto* solo_k = managed<std::uint16_t>(cache_size);
    auto* solo_v = managed<std::uint16_t>(cache_size);
    auto* batch_k = managed<std::uint16_t>(cache_size);
    auto* batch_v = managed<std::uint16_t>(cache_size);
    auto* solo_out = managed<float>(query_size);
    auto* batch_out = managed<float>(query_size);
    auto* flags = managed<unsigned>(2U);

    const auto fill = [](float* data, std::size_t size, std::uint32_t seed) {
        for (std::size_t i = 0; i < size; ++i) data[i] = sample(static_cast<std::uint32_t>(i) ^ seed);
    };
    fill(queries, query_size, 0x11U);
    fill(src_k, std::size_t{total} * kv_width, 0x12U);
    fill(src_v, std::size_t{total} * kv_width, 0x13U);
    fill(features, std::size_t{total} * heads * width, 0x14U);
    fill(sinks, std::size_t{total} * heads, 0x15U);
    for (unsigned i = 0U; i < width * extent; ++i) weights[i] = bf16(sample(i ^ 0x16U));
    for (std::size_t i = 0U; i < cache_size; ++i) {
        solo_k[i] = batch_k[i] = bf16(sample(static_cast<std::uint32_t>(i) ^ 0x17U));
        solo_v[i] = batch_v[i] = bf16(sample(static_cast<std::uint32_t>(i) ^ 0x18U));
    }

    std::array<dense::PreparedBf16PrefillGroup, std::tuple_size_v<decltype(counts)>> batch{};
    const auto append_solo = [&] {
        for (std::size_t i = 0U; i < batch.size(); ++i) {
            auto member = batch[i];
            const auto offset = i == 0U ? 0U : counts[0];
            const auto cache_offset = i * slots * kv_width;
            member.rows.output = solo_out + std::size_t{offset} * query_width;
            member.cache.keys = solo_k + cache_offset;
            member.cache.values = solo_v + cache_offset;
            require_hip(dense::append_prepared_bf16_projected<ProjectedPolicy>(kv_heads, window, member.rows,
                member.cache, member.projection, flags, nullptr));
        }
    };
    std::size_t offset = 0U;
    for (std::size_t i = 0U; i < batch.size(); ++i) {
        const auto cache_offset = i * slots * kv_width;
        batch[i] = {{queries + offset * query_width, src_k + offset * kv_width, src_v + offset * kv_width,
                     nullptr, sinks + offset * heads, batch_out + offset * query_width, first[i], counts[i]},
                    {batch_k + cache_offset, batch_v + cache_offset, zeros, slots, false},
                    {features + offset * heads * width, weights, heads, extent}};
        offset += counts[i];
    }
    const auto append_batch = [&] {
        require_hip(dense::append_prepared_bf16_projected_groups<ProjectedPolicy>(kv_heads, window, batch, flags + 1U, nullptr));
    };
    append_solo();
    append_batch();
    require_hip(hipDeviceSynchronize());
    const bool equal = std::memcmp(solo_out, batch_out, query_size * sizeof(float)) == 0 &&
        std::memcmp(solo_k, batch_k, cache_size * sizeof(std::uint16_t)) == 0 &&
        std::memcmp(solo_v, batch_v, cache_size * sizeof(std::uint16_t)) == 0 && flags[0] == 0U && flags[1] == 0U;
    std::cout << "projected ragged group window " << window << ' ' << (equal ? "EQUAL" : "DIFF") << '\n';

    if (bench && equal) {
        hipEvent_t start{}, end{};
        require_hip(hipEventCreate(&start));
        require_hip(hipEventCreate(&end));
        const auto ms = [&](const auto& append) {
            constexpr unsigned repeats = 7U;
            require_hip(hipEventRecord(start, nullptr));
            for (unsigned i = 0; i < repeats; ++i) append();
            require_hip(hipEventRecord(end, nullptr));
            require_hip(hipEventSynchronize(end));
            float elapsed{};
            require_hip(hipEventElapsedTime(&elapsed, start, end));
            return elapsed / static_cast<float>(repeats);
        };
        std::cout << "projected group rows " << total << " solo_ms " << ms(append_solo)
                  << " grouped_ms " << ms(append_batch) << '\n';
        require_hip(hipEventDestroy(start));
        require_hip(hipEventDestroy(end));
    }
    for (void* p : {static_cast<void*>(queries), static_cast<void*>(src_k), static_cast<void*>(src_v),
                    static_cast<void*>(features), static_cast<void*>(weights), static_cast<void*>(sinks),
                    static_cast<void*>(zeros), static_cast<void*>(solo_k), static_cast<void*>(solo_v),
                    static_cast<void*>(batch_k), static_cast<void*>(batch_v), static_cast<void*>(solo_out),
                    static_cast<void*>(batch_out), static_cast<void*>(flags)})
        require_hip(hipFree(p));
    return equal;
}

}  // namespace

int main(int argc, char** argv) {
    const bool bench = argc == 2 && std::string_view(argv[1]) == "--bench";
    const Case cases[] = {
        {"causal from 0", 0U, 0U, false, 0.0F, false},
        {"sliding 1024 from 1500", 1500U, 1024U, false, 0.0F, false},
        {"causal from 700 (past the extent)", 700U, 0U, false, 0.0F, false},
        {"unused infinite weight", 0U, 0U, true, 0.0F, true},
        // Bound 16 x 1.2e37 x max|w| (~0.5) > 2^126: every distance evaluated, all finite (|logit| < 1e38).
        {"large feature, exhaustive, finite", 0U, 0U, false, 1.2e37F, false},
        // 16 x 3e38 x ~0.5 overflows for the distances whose weights share a sign.
        {"huge feature, overflow", 0U, 0U, false, 3.0e38F, true},
    };
    bool ok = rejects();
    for (const auto& c : cases) ok &= run(c);
    ok &= run_groups(0U, bench);
    ok &= run_groups(1024U, bench);
    if (!ok) {
        std::cerr << "projected relative bias differs from the image\n";
        return 1;
    }
    return 0;
}
