#include "moe_core/route_validation.hpp"
#include "strix/deferred_moe_status.hpp"

#include <array>
#include <cstdio>
#include <limits>
#include <stdexcept>

namespace {
void require(bool condition, const char* message) {
    if (!condition) throw std::runtime_error(message);
}
}

int main() try {
    using namespace strix::moe_core;
    constexpr std::uint32_t experts = 4;
    std::array<std::uint32_t, 3> ids{1, 1, 3};
    std::array<float, 3> weights{0.25F, 0.25F, 0.5F};
    const auto status = [&] { return route_row_status(ids.data(), weights.data(), 3U, experts); };
    require(status() == 0U, "repeated valid expert contributes twice");
    ids[1] = experts;
    require(status() == invalid_route, "out-of-range expert reports route bit");
    ids[1] = 1U;
    weights[1] = std::numeric_limits<float>::quiet_NaN();
    require(status() == invalid_route, "NaN weight reports route bit");
    weights[1] = std::numeric_limits<float>::infinity();
    require(status() == invalid_route, "infinite weight reports route bit");

    require(!serial_route_validation(true, true, 0U, 1U), "zero rows must not enqueue route selection");
    require(route_row_status(nullptr, nullptr, 0U, experts) == 0U, "empty route performs no reads");
    require(!serial_route_validation(false, true, 1U, 1U), "default disables fused validation");
    require(!serial_route_validation(true, false, 1U, 1U), "serial projection keeps consumer validation");
    require(!serial_route_validation(true, true, 2U, 1U), "multi-row route keeps consumer validation");
    require(!serial_route_validation(true, true, 1U, 2U), "multi-request route keeps consumer validation");
    require(serial_route_validation(true, true, 1U, 1U), "explicit C1 one-row parallel route admits fusion");
    require(route_status_offset(3U) == 16U && route_status_offset(8U) == 32U, "aligned status is disjoint from IDs");

    strix::DeferredMoeFirstError eager{};
    std::uint32_t graph = 4U;
    const auto publish = [&](std::uint32_t local, strix::DeferredMoeDomain domain) {
        strix::merge_deferred_moe_first_error(eager, local, domain);
        if (local & invalid_route) graph |= graph_invalid_route;
    };
    publish(status(), strix::DeferredMoeDomain::legacy);
    require(eager.bits == invalid_route && graph == 20U, "both boundaries retain the route bit");
    const auto saved = eager;
    if (serial_route_validation(true, true, 0U, 1U)) publish(0U, strix::DeferredMoeDomain::legacy);
    weights[1] = 0.25F;
    publish(status(), strix::DeferredMoeDomain::legacy);
    publish(8U, strix::DeferredMoeDomain::q4k_a8);
    require(eager.domain == saved.domain && eager.bits == saved.bits && graph == 20U,
        "empty and later rows cannot overwrite the first error or clear graph status");
    std::puts("MoE route validation PASS");
    return 0;
} catch (const std::exception& error) {
    std::fprintf(stderr, "%s\n", error.what());
    return 1;
}
