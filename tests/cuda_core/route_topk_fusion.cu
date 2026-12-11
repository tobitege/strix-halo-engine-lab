#include "cuda/core/dflash_ranked_top16.cuh"
#include "exec/cuda_decode_lowering.hpp"
#include "exec/cuda_expert_prefetch.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <vector>

namespace {

using namespace strix;
using namespace strix::exec;
using namespace strix::exec::cuda_decode;
namespace native = strix::device::native;
constexpr unsigned hidden = 2304U, experts = 256U, top_k = 8U;

struct Route {
    static constexpr auto value = moe::route_policy_named("sigmoid", true, "float_serial", "selection",
        experts, top_k, true, true, 1e-20F, 8.0F);
};

struct RouteMathFixture {
    __device__ static float exp(float x) { return expf(x); }
};
using Traits = moe::RouteWaveTraits<true>;

void require(bool ok, const char* message) {
    if (!ok) throw std::runtime_error(message);
}

struct Output {
    native::Buffer<float> logits{experts}, weights{top_k};
    native::Buffer<unsigned> ids{top_k}, status{1U};
};

struct Result {
    std::array<float, experts> logits{};
    std::array<float, top_k> weights{};
    std::array<unsigned, top_k> ids{};
    unsigned status = 0U;
};

template <class T>
void upload(T* to, std::span<const T> values, cudaStream_t stream) {
    native::copy(to, values.data(), values.size_bytes(), native::host_to_device, stream);
}

Result read(const Output& output, cudaStream_t stream) {
    Result result;
    native::copy(result.logits.data(), output.logits.data(), sizeof(result.logits), native::device_to_host, stream);
    native::copy(result.weights.data(), output.weights.data(), sizeof(result.weights), native::device_to_host, stream);
    native::copy(result.ids.data(), output.ids.data(), sizeof(result.ids), native::device_to_host, stream);
    native::copy(&result.status, output.status.data(), sizeof(result.status), native::device_to_host, stream);
    native::synchronize(stream);
    return result;
}

bool same(const Result& a, const Result& b, bool finite) {
    return a.ids == b.ids && a.status == b.status &&
        std::memcmp(a.weights.data(), b.weights.data(), sizeof(a.weights)) == 0 &&
        (!finite || std::memcmp(a.logits.data(), b.logits.data(), sizeof(a.logits)) == 0);
}

void check_dflash_top16(cudaStream_t stream) {
    namespace rank = strix::cuda::core::dflash_top16;
    constexpr unsigned vocab = 157327U;
    constexpr unsigned k = rank::keep;
    constexpr unsigned outputs = rank::rows::kTopChunks * k;
    native::Buffer<float> logits(vocab), values(outputs);
    native::Buffer<unsigned> indices(outputs), failure(1U);
    std::vector<float> input(vocab), actual_values(outputs);
    std::vector<unsigned> actual_indices(outputs);
    for (unsigned pattern = 0U; pattern < 3U; ++pattern) {
        rank::rows::TopList<k> expected;
        expected.clear();
        bool invalid = false;
        for (unsigned i = 0U; i < vocab; ++i) {
            if (pattern == 0U) input[i] = i % 2U != 0U ? -0.0F : 0.0F;
            else if (pattern == 1U) input[i] = std::bit_cast<float>(0x3f800000U + (3U * i) % 2048U);
            else input[i] = i < 10U ? -static_cast<float>(i + 1U) : std::numeric_limits<float>::quiet_NaN();
            if (std::isfinite(input[i])) expected.offer(input[i] == 0.0F ? 0.0F : input[i], i, k);
            else invalid = true;
        }
        upload(logits.data(), std::span<const float>(input), stream);
        native::clear(failure.data(), sizeof(unsigned), stream);
        native::check(rank::enqueue(1U, {logits.data(), vocab, k, values.data(), indices.data(), failure.data()}, stream),
                      "enqueue DFlash radix fixture");
        native::copy(actual_values.data(), values.data(), values.span().size_bytes(), native::device_to_host, stream);
        native::copy(actual_indices.data(), indices.data(), indices.span().size_bytes(), native::device_to_host, stream);
        unsigned status{};
        native::copy(&status, failure.data(), sizeof(status), native::device_to_host, stream);
        native::synchronize(stream);
        rank::rows::TopList<k> actual;
        actual.clear();
        for (unsigned i = 0U; i < outputs; ++i) actual.offer(actual_values[i], actual_indices[i], k);
        require(status == static_cast<unsigned>(invalid) &&
                std::memcmp(actual.value, expected.value, sizeof(actual.value)) == 0 &&
                std::memcmp(actual.id, expected.id, sizeof(actual.id)) == 0,
                "DFlash radix selector changed canonical top-16");
    }
    std::puts("PASS CUDA DFlash radix top-16 exact (FP32, ties, padding and non-finite rows)");
}

}  // namespace

int main() try {
    native::StreamOwner queue;
    const auto stream = queue.get();
    check_dflash_top16(stream);
    native::Buffer<std::uint16_t> matrix(std::size_t{hidden} * experts);
    native::Buffer<float> input(hidden), bias(experts), marker(1U);
    native::Buffer<unsigned> arrivals(1U), history(top_k);
    native::Buffer<ExpertWeights> packed(experts);
    native::Buffer<std::uint8_t> codes(256U), scales(32U);
    native::clear(arrivals.data(), sizeof(unsigned), stream);
    native::clear(marker.data(), sizeof(float), stream);
    const ExpertWeights weight_hint{
        {codes.data(), scales.data(), 1U, 512U}, {codes.data(), scales.data(), 1U, 512U}};
    std::vector<ExpertWeights> descriptions(experts, weight_hint);
    upload(packed.data(), std::span<const ExpertWeights>(descriptions), stream);
    std::array<unsigned, top_k> hint{0U, 1U, 2U, 3U, experts, experts, experts, experts};
    upload(history.data(), std::span<const unsigned>(hint), stream);

    std::array<Output, 3> output;
    const auto lower = [&](std::uint8_t arm) {
        const auto& out = output[arm];
        CudaProgramRecipe recipe;
        recipe.kernel(bind(Bf16Round{input.data(), hidden}));
        if (arm == 2U)
            recipe.prefetch(bind(ExpertPrefetch{packed.data(), history.data(), experts, top_k, MatrixFormat::nvfp4, 2U}));
        if (arm == 0U) {
            Bf16DenseGroup dense{input.data(), hidden, {}, 1U, Bf16DenseMode::fp32};
            dense.projections[0] = {matrix.data(), experts, out.logits.data()};
            recipe.kernel(bind(dense));
            recipe.kernel(bind_checked_wave<Route, RouteMathFixture, Traits>(
                {out.logits.data(), bias.data(), out.ids.data(), out.weights.data(), out.status.data()}, "fixture-wave"));
        } else {
            recipe.kernel(bind_route_topk<Route, RouteMathFixture, Traits>(
                {matrix.data(), input.data(), hidden, experts, out.logits.data(), arrivals.data(), bias.data(),
                 out.ids.data(), out.weights.data(), out.status.data()}, "fixture"));
        }
        recipe.join_prefetch();
        recipe.kernel(bind(Bf16Round{marker.data(), 1U}));
        return recipe.compile({.graph_id = arm}, CudaReadback::resident);
    };
    const std::array programs{lower(0U), lower(1U), lower(2U)};
    CudaExecutor executor(true, true, CudaDescriptorLayout::resident);
    for (const auto& plan : programs) executor.prepare_resident(plan.program, plan.binding);
    const std::array<std::size_t, 3> expected{4U, 3U, 4U};
    for (std::size_t arm = 0; arm < programs.size(); ++arm) {
        const auto stats = executor.graph_stats(programs[arm].program.key);
        require(stats.nodes == expected[arm] && stats.captures == 1U, "router capture node count changed");
    }
    const auto launch = [&](std::size_t arm) {
        const auto& plan = programs[arm];
        executor.submit_resident(plan.program, plan.binding, stream, [] {});
    };
    std::vector<std::uint16_t> host_matrix(matrix.span().size());
    std::vector<float> host_input(hidden), host_bias(experts);
    for (unsigned pattern = 0; pattern < 9U; ++pattern) {
        for (std::size_t i = 0; i < host_matrix.size(); ++i) {
            const auto seed = pattern == 0U ? i % hidden : i;
            host_matrix[i] = static_cast<std::uint16_t>(0x3d00U + (seed * 61U + pattern * 19U) % 256U);
        }
        for (unsigned i = 0; i < hidden; ++i)
            host_input[i] = static_cast<float>(static_cast<int>((i * 13U + pattern) % 89U) - 44) / 137.0F;
        for (unsigned e = 0; e < experts; ++e)
            host_bias[e] = pattern == 0U ? (e % 2U ? -0.0F : 0.0F) :
                static_cast<float>(static_cast<int>(e % 23U) - 11) / 64.0F;
        if (pattern == 7U) host_bias.back() = std::numeric_limits<float>::infinity();
        if (pattern == 8U) host_input.back() = std::numeric_limits<float>::quiet_NaN();
        upload(matrix.data(), std::span<const std::uint16_t>(host_matrix), stream);
        upload(input.data(), std::span<const float>(host_input), stream);
        upload(bias.data(), std::span<const float>(host_bias), stream);
        for (unsigned rep = 0; rep < 8U; ++rep)
            for (std::size_t arm = 0; arm < programs.size(); ++arm) launch(arm);
        const auto a = read(output[0], stream);
        const auto b = read(output[1], stream);
        const auto c = read(output[2], stream);
        require(same(a, b, pattern < 8U) && same(a, c, pattern < 8U), "router logits, expert IDs or weights changed bits");
        require(a.status == (pattern >= 7U ? 1U : 0U), "router invalid-row status changed");
        if (pattern == 0U)
            for (unsigned i = 0; i < top_k; ++i) require(b.ids[i] == i, "tie did not select ascending IDs");
        if (pattern >= 7U)
            for (unsigned e : b.ids) require(e == experts, "checked invalid route lost its sentinel");
    }
    std::puts("PASS CUDA router top-k logits/ids/weights incl. ties and invalid rows; graph nodes split=4 fused=3 sidecar=4");

    host_input.back() = 0.0F;
    upload(input.data(), std::span<const float>(host_input), stream);
    cudaEvent_t start{}, end{};
    native::check(cudaEventCreate(&start), "start event");
    native::check(cudaEventCreate(&end), "end event");
    for (std::size_t arm = 0; arm < programs.size(); ++arm) {
        constexpr unsigned iterations = 256U;
        native::check(cudaEventRecord(start, stream), "record start");
        for (unsigned i = 0; i < iterations; ++i) launch(arm);
        native::check(cudaEventRecord(end, stream), "record end");
        native::check(cudaEventSynchronize(end), "wait timing");
        float ms = 0.0F;
        native::check(cudaEventElapsedTime(&ms, start, end), "read timing");
        std::printf("TIME CUDA router arm=%zu us=%.3f\n", arm, static_cast<double>(ms) * 1000.0 / iterations);
    }
    native::check(cudaEventDestroy(start), "destroy start event");
    native::check(cudaEventDestroy(end), "destroy end event");
    return 0;
} catch (const std::exception& error) {
    std::fprintf(stderr, "FAIL CUDA router top-k: %s\n", error.what());
    return 1;
}
