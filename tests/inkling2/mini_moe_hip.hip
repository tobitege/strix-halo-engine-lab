#include "strix/hip/legacy_intrinsics.hpp"
#include "strix/hip/legacy_launch.hpp"
#include "inkling2/inkling2_mini_moe_hip.hpp"
#include "mini_moe_device_fixture.hpp"

#include <cstdlib>
#include <cstring>
#include <utility>
#include <iostream>
#include <limits>

namespace {

struct Hip {
    using MoeBackend = strix::inkling2::MiniHipMoeBackend;
    using Stream = hipStream_t;
    // A forwarding call keeps the launcher's defaulted trailing arguments (a function pointer would drop them).
    static hipError_t enqueue_resident(auto&&... args) {
        return strix::inkling2::enqueue_mini_hip_resident_moe(std::forward<decltype(args)>(args)...);
    }

    static void require(hipError_t status) {
        if (status == hipSuccess) return;
        std::cerr << hipGetErrorString(status) << '\n';
        std::exit(1);
    }
    static void* allocate(std::size_t bytes) {
        void* memory = nullptr;
        require(hipMallocManaged(&memory, bytes));
        return memory;
    }
    static Stream create_stream() {
        Stream stream{};
        require(hipStreamCreate(&stream));
        return stream;
    }
    static void sync(Stream stream) { require(hipStreamSynchronize(stream)); }
    static void destroy_stream(Stream stream) { require(hipStreamDestroy(stream)); }
    static void release(void* memory) { require(hipFree(memory)); }
};

bool verify_fused_router(hipStream_t stream) {
    using namespace strix;
    using namespace strix::inkling2;
    using Traits = moe::RouteWaveTraits<true, true>;
    namespace dense = core::dense_linear;
    constexpr unsigned width = kHiddenWidth, experts = kExperts, top_k = kExpertsPerToken;
    struct Result {
        float logits[experts], weights[top_k];
        unsigned ids[top_k], status;
    };
    auto* input = static_cast<float*>(Hip::allocate(width * sizeof(float)));
    auto* router = static_cast<std::uint16_t*>(Hip::allocate(std::size_t{experts} * width * sizeof(std::uint16_t)));
    auto* bias = static_cast<float*>(Hip::allocate(experts * sizeof(float)));
    auto* result = static_cast<Result*>(Hip::allocate(2U * sizeof(Result)));
    auto& ref = result[0];
    auto& fused = result[1];
    const auto run_fused = [&](unsigned rows, bool enabled) {
        return moe_core::try_enqueue_bf16_route_topk<MiniRoutePolicy, inkling2::detail::MiniMoeMath, Traits>(
            rows, width, input, router, fused.logits, bias, fused.ids, fused.weights, &fused.status, stream, true, enabled);
    };
    // The fixed WMMA dense candidate declines fusion (the separate router runs its rows).
    bool ok = !run_fused(1U, false) && !run_fused(2U, true) &&
        !moe_core::try_enqueue_bf16_route_topk<MiniRoutePolicy, inkling2::detail::MiniMoeMath, Traits>(
            1U, width, input, router, fused.logits, bias, fused.ids, fused.weights, &fused.status, stream, false, true);
    for (unsigned trial = 0U; trial < 64U; ++trial) {
        for (unsigned i = 0U; i < width; ++i)
            input[i] = static_cast<float>(static_cast<int>((i * 13U + trial) % 37U) - 18) / 32.0F;
        for (unsigned e = 0U; e < experts; ++e) {
            bias[e] = trial == 1U ? 0.0F : static_cast<float>(e % 7U) / 256.0F;
            for (unsigned i = 0U; i < width; ++i)
                router[std::size_t{e} * width + i] = strix::weight::scalar_float::bf16_encode(
                    static_cast<float>(static_cast<int>((i * 19U + (trial == 1U ? 0U : e)) % 53U) - 26) / 64.0F);
        }
        // Independent failure cases exercise the checked selector's existing contract.
        if (trial == 2U) bias[0] = std::numeric_limits<float>::infinity();
        if (trial == 3U) router[0] = 0x7fc0U;
        fused.status = 0U;
        const dense::View view{reinterpret_cast<const std::uint8_t*>(router), width, experts, width * sizeof(*router)};
        Hip::require(dense::enqueue_bf16_tight_rows(view, input, ref.logits, 1U, stream));
        Hip::require(moe_core::enqueue_route_wave<MiniRoutePolicy, inkling2::detail::MiniMoeMath, Traits>(
            ref.logits, bias, ref.ids, ref.weights, &ref.status, 1U, stream));
        const auto status = run_fused(1U, true);
        Hip::require(status.value_or(hipErrorInvalidValue));
        Hip::sync(stream);
        ok = ok && std::memcmp(ref.logits, fused.logits, sizeof(ref.logits)) == 0 &&
             std::memcmp(ref.ids, fused.ids, sizeof(ref.ids)) == 0 &&
             std::memcmp(ref.weights, fused.weights, sizeof(ref.weights)) == 0 && ref.status == fused.status &&
             fused.status == (trial == 2U || trial == 3U ? 1U : 0U) &&
             (trial != 1U || (fused.ids[0] == 0U && fused.ids[top_k - 1U] == top_k - 1U));
    }
    Hip::release(result);
    Hip::release(bias);
    Hip::release(router);
    Hip::release(input);
    return ok;
}

}  // namespace

int main() {
    namespace fixture = strix::tests::mini_moe;
    constexpr auto format = strix::weight::microscaled::MatrixFormat::sp3;
    constexpr unsigned columns = strix::moe_core::microscaled_r1::detail::kGateColumns;
    const auto stream = Hip::create_stream();
    const bool sp3 = fixture::run_r1_dot<Hip, format, float, columns, 2U>(stream, fixture::kHiddenWidth) &&
                     fixture::run_r1_dot<Hip, format, std::uint16_t, 1U, 1U>(stream, fixture::kExpertWidth);
    constexpr auto affine4 = strix::weight::microscaled::MatrixFormat::affine4;
    const bool affine = fixture::run_r1_dot<Hip, affine4, float, columns, 2U>(stream, fixture::kHiddenWidth) &&
                        fixture::run_r1_dot<Hip, affine4, std::uint16_t, 1U, 1U>(stream, fixture::kExpertWidth);
    const bool router = verify_fused_router(stream);
    Hip::destroy_stream(stream);
    std::cout << "SP3 R1 gate_up/down " << (sp3 ? "PASS" : "FAIL") << '\n';
    std::cout << "Affine4 R1 gate_up/down " << (affine ? "PASS" : "FAIL") << '\n';
    std::cout << "HIP fused BF16 router/top-k " << (router ? "PASS" : "FAIL") << '\n';
    return sp3 && affine && router ? fixture::verify<Hip>() : 1;
}
